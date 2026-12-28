//===- Scheduler.cpp - tspc L3: reservations and the op templates -------------------------------------------===//
//
// A port of tspc/sched.py (the oracle): same templates, same search order, same tie breaks, so
// the two emit the same text. Comments name the Python function each piece mirrors.
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/Sched/Sched.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CRC.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <climits>
#include <numeric>

using namespace tspc::sched;
using llvm::ArrayRef;
using llvm::SmallVector;

// ---------------------------------------------------------------------------------------------- the machine
namespace {

long pymod(long a, long m) { return ((a % m) + m) % m; }

} // namespace

SmallVector<int, 16> tspc::sched::weightGroup(int i, bool allSlices) {
  // Workers share one fixed machine. Derive groups by value so concurrent
  // first use cannot mutate a shared table or invalidate another chip's view.
  const int present = machine().slicesPerHemisphere;
  // Compact arrays also span the seam for a single-bank install.
  const int width = (allSlices || present < 16) ? present : 16 * (present / 16);
  const int count = 2 * width / 16;
  if (count == 0 || i < 0)
    llvm::report_fatal_error("tspc-sched: invalid MXM install group");
  // With two banks a group may span the tail of W and the start of E.
  const int first = 16 * (i % count);
  SmallVector<int, 16> group;
  for (int s = first; s < first + 16; ++s)
    group.push_back(s < width ? s : geometry().SlicesPerHemi + s - width);
  return group;
}

SmallVector<int, 4> tspc::sched::immutableSlices(int width, int &rotation,
                                               llvm::function_ref<int(int)> next) {
  int count = 2 * geometry().Quads, installedSlices = (2 * geometry().PresentPerHemi / 16) * 16;
  int preferredLimit = geometry().ValueBase - std::max(64, geometry().SliceWords / 32);
  int best = -1, bestTop = INT_MAX;
  // Prefer otherwise unused install capacity. If it is exhausted (or absent),
  // balance over every present quad. Both placement and scheduling call this.
  for (bool tailOnly : {true, false}) {
    for (int k = 0; k < count; ++k) {
      int i = (rotation + k) % count, q = i / 2;
      auto sl = quadSlices(i % 2 == 0 ? W : E, q);
      if (tailOnly && llvm::any_of(sl, [&](int s) {
            int linear = (s >= geometry().SlicesPerHemi ? geometry().PresentPerHemi : 0) + s % geometry().SlicesPerHemi;
            return linear < installedSlices;
          }))
        continue;
      int top = 0;
      for (int s : ArrayRef<int>(sl).take_front(width))
        top = std::max(top, next(s));
      if (top < bestTop) {
        best = i;
        bestTop = top;
      }
    }
    if (best >= 0 && bestTop < preferredLimit)
      break;
  }
  rotation = (best + 1) % count;
  auto sl = quadSlices(best % 2 == 0 ? W : E, best / 2);
  sl.resize(width);
  return sl;
}

namespace {
bool overlaps(ArrayRef<int> a, ArrayRef<int> b) {
  for (int x : a)
    if (llvm::is_contained(b, x))
      return true;
  return false;
}



std::vector<uint8_t> f16Bytes(ArrayRef<float> v);
std::vector<uint8_t> f32Bytes(ArrayRef<float> v) {
  std::vector<uint8_t> out(v.size() * 4);
  memcpy(out.data(), v.data(), out.size());
  return out;
}
} // namespace

const QueueInfo *tspc::sched::queueInfo(int id) {
  const auto &byId = machine().queueById;
  return (id >= 0 && id < int(byId.size())) ? byId[id] : nullptr;
}

int tspc::sched::queueId(llvm::StringRef name) {
  for (const auto &q : machine().queues)
    if (name == q.name)
      return q.id;
  return -1;
}

std::string tspc::sched::hex(long v) {
  std::string s;
  llvm::raw_string_ostream os(s);
  os << "0x";
  os.write_hex(v);
  return s;
}

// IEEE binary16 from float, round to nearest even (the values the scheduler makes are exact in f16).
namespace {
std::vector<uint8_t> f16Bytes(ArrayRef<float> v) {
  std::vector<uint8_t> out;
  for (float f : v) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000, mant = x & 0x7FFFFF;
    int exp = int((x >> 23) & 0xFF) - 127 + 15;
    uint16_t h;
    if (((x >> 23) & 0xFF) == 0xFF)
      h = sign | 0x7C00 | (mant ? 0x200 : 0);
    else if (exp >= 31)
      h = sign | 0x7C00;
    else if (exp <= 0) {
      if (exp < -10)
        h = sign;
      else {
        mant |= 0x800000;
        int shift = 14 - exp;
        uint32_t hm = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1)))
          ++hm;
        h = sign | hm;
      }
    } else {
      uint32_t hm = mant >> 13, rem = mant & 0x1FFF;
      uint32_t r = (uint32_t(exp) << 10) | hm;
      if (rem > 0x1000 || (rem == 0x1000 && (hm & 1)))
        ++r;
      h = sign | r;
    }
    out.push_back(h & 0xFF);
    out.push_back(h >> 8);
  }
  return out;
}
} // namespace

// ---------------------------------------------------------------------------------------------- reservations
Resources::Resources() {
  int slots = queueSlotCount();
  queue.resize(slots);
  nextFreeQ_.assign(slots, 0);
}

int Resources::phase(int q) const {
  // MEM slices share phase 0; other queues are spread by the CRC-32 of their id (sched.py Resources.phase)
  if (q < Slices)
    return 0;
  // Cache the hash, independent of the active machine's fetch period.
  static const auto hashes = [] {
    std::array<uint32_t, 256> table;
    for (int i = 0; i < int(table.size()); ++i)
      table[i] = llvm::crc32(llvm::arrayRefFromStringRef(std::to_string(i)));
    return table;
  }();
  auto hash = unsigned(q) < hashes.size() ? hashes[q] : llvm::crc32(llvm::arrayRefFromStringRef(std::to_string(q)));
  return int(hash % geometry().HolePeriod);
}

bool Resources::hole(int q, long c) const {
  // Densified queues get a hole every period >= 8 cycles, all at one phase (MEM slices: phase 0 anyway): a MEM
  // slice's ifetchm reads at h and h + 1, and with 6 free cycles of 8 at a common phase, reads one or two station
  // distances apart (a VXM op's operands) and the fixed-offset SXM templates (distribute + shift) keep common cycles.
  if (q >= 0 && q < (int)dense.size() && dense[q]) {
    int lv = std::min<int>(dense[q], maxDenseFor(q));
    return pymod(c, std::max(8, geometry().HolePeriod >> lv)) == 0;
  }
  return pymod(c + phase(q), geometry().HolePeriod) == 0;
}

int Resources::maxDense() {
  int n = 0;
  while ((geometry().HolePeriod >> (n + 1)) >= 8)
    ++n;
  return n;
}

int Resources::maxDenseFor(int q) {
  // MEM slices block 2 cycles per fetch hole (ifetchm reads at h and h+1) and must leave
  // max(LwPerBlock, Fp8LwPerBlock) consecutive hole-free cycles for matvec/matvec_dyn LW installs.
  int minP = (q >= 0 && q < Slices) ? std::max({8, geometry().LwPerBlock + 2, geometry().Fp8LwPerBlock + 2}) : 8;
  int n = 0;
  while ((geometry().HolePeriod >> (n + 1)) >= minP)
    ++n;
  return n;
}

bool Resources::memFree(int s, long c, char path, int bank) const {
  if (c < notBefore) return false;
  if (hole(s, c) || hole(s, c - 1)) // ifetchm: dispatch at t, reads at t and t + 1
    return false;
  uint8_t u = memByte(s, c);
  bool rT = u & 1, wT = u & 4;
  int rB = (u >> 1) & 1, wB = (u >> 3) & 1;
  if (path == 'R')
    return !rT && !(wT && wB == bank);
  return !wT && !(rT && rB == bank);
}

void Resources::memTake(int s, long c, char path, int bank) {
  assert(c >= 0);
  uint8_t &v = mem[s].ref(c);
  uint8_t old = v;
  if (path == 'R')
    v = (v & ~3) | 1 | (bank << 1);
  else
    v = (v & ~12) | 4 | (bank << 3);
  if (log)
    log->push_back({UndoRec::Mem, s, 0, c, old, {}});
}

bool Resources::qFree(int q, long c) const {
  return c >= notBefore && !qTaken(q, c) && (q >= numQueues() || !hole(q, c));
}

uint64_t Resources::openQ(int q, long word) const {
  uint64_t open = ~queue[q].get(word);
  if (q >= numQueues() || !open)
    return open;
  const long base = word * 64;
  const bool own = q < int(dense.size()) && dense[q];
  const long period = own ? std::max(8, geometry().HolePeriod >> std::min<int>(dense[q], maxDenseFor(q)))
                          : geometry().HolePeriod;
  for (long h = pymod(-(base + (own ? 0 : phase(q))), period); h < 64; h += period)
    open &= ~(1ull << h);
  return open;
}

long Resources::earliestQ(int q, long lo) const {
  long c = std::max({0L, lo, notBefore, nextFreeQ_[q]});
  for (;; c = (c | 63) + 1) {
    if (uint64_t open = openQ(q, c >> 6) & (~0ull << (c & 63))) {
      c = (c & ~63L) + llvm::countr_zero(open);
      break;
    }
  }
  if (notBefore == 0 && lo <= nextFreeQ_[q])
    nextFreeQ_[q] = c;
  return c;
}

long Resources::earliestMem(int s, long lo, char path, int bank) const {
  int slot = (path == 'W' ? 2 : 0) + (bank & 1);
  long c = std::max({0L, lo, notBefore, nextFreeMem_[s][slot]});
  while (!memFree(s, c, path, bank))
    ++c;
  if (notBefore == 0 && lo <= nextFreeMem_[s][slot])
    nextFreeMem_[s][slot] = c;
  return c;
}

long Resources::earliestMem(ArrayRef<int> slices, long lo, char path, int bank) const {
  for (long before = -1; before != lo;) {
    before = lo;
    for (int s : slices)
      lo = earliestMem(s, lo, path, bank);
  }
  return lo;
}

void Resources::qTake(int q, long c) {
  assert(c >= 0);
  queue[q].ref(c >> 6) |= (1ull << (c & 63));
  if (log)
    log->push_back({UndoRec::Queue, q, 0, c, 0, {}});
  if (c == nextFreeQ_[q]) {
    long nxt = c + 1;
    while (qTaken(q, nxt) || (q < numQueues() && hole(q, nxt)))
      ++nxt;
    nextFreeQ_[q] = nxt;
  }
}

long Resources::lastMem() const {
  long m = -1;
  for (const auto &t : mem)
    m = std::max(m, t.top());
  return m;
}

long Resources::lastQueue() const {
  long m = -1;
  for (const auto &t : queue) {
    long w = t.top();
    if (w >= 0)
      m = std::max(m, (w << 6) + (63 - __builtin_clzll(t.get(w))));
  }
  return m;
}

long Resources::lastStream() const {
  long m = -1;
  for (const auto &row : streams)
    for (const auto &t : row) {
      long i = t.top();
      if (i < 0)
        continue;
      for (long j = i; j >= 0 && j > i - 64; --j) // a lower diagonal may reach a later cycle at a higher gap
        if (uint64_t v = t.get(j))
          m = std::max(m, j - DiagOff + 63 - __builtin_clzll(v));
    }
  return m;
}

static uint64_t spanMask(int lo, int hi) {
  assert(0 <= lo && lo <= hi && hi < 64);
  return (hi == 63 ? ~0ull : ((1ull << (hi + 1)) - 1)) & ~((1ull << lo) - 1);
}

bool Resources::streamFree(Row row, int st, long diag, int lo, int hi) const {
  long i = diag + DiagOff;
  assert(i >= 0);
  return !(streams[row][st].get(i) & spanMask(lo, hi));
}

void Resources::streamTake(Row row, int st, long diag, int lo, int hi) {
  long i = diag + DiagOff;
  uint64_t &v = streams[row][st].ref(i);
  uint64_t old = v;
  v |= spanMask(lo, hi);
  if (log)
    log->push_back({UndoRec::Stream, row, st, i, old, {}});
}

std::optional<int> Resources::findGroup(Row row, int width, long diag, int lo, int hi, ArrayRef<int> avoid) const {
  for (int s0 = 0; s0 + width <= geometry().StreamsPerRow; s0 += width) {
    bool skip = false;
    for (int s = s0; s < s0 + width; ++s)
      skip |= llvm::is_contained(avoid, s);
    if (skip)
      continue;
    bool ok = true;
    for (int s = s0; s < s0 + width && ok; ++s)
      ok = streamFree(row, s, diag, lo, hi);
    if (ok)
      return s0;
  }
  return std::nullopt;
}

void Resources::undo(const UndoRec &u) {
  switch (u.kind) {
  case UndoRec::Mem:
    mem[u.a].ref(u.idx) = u.old;
    for (int k = 0; k < 4; ++k)
      nextFreeMem_[u.a][k] = std::min(nextFreeMem_[u.a][k], u.idx);
    break;
  case UndoRec::Queue:
    queue[u.a].ref(u.idx >> 6) &= ~(1ull << (u.idx & 63));
    nextFreeQ_[u.a] = std::min(nextFreeQ_[u.a], u.idx);
    break;
  case UndoRec::Stream:
    streams[u.a][u.b].ref(u.idx) = u.old;
    break;
  default:
    llvm_unreachable("not a reservation");
  }
}

void Resources::clear() {
  for (auto &m : mem)
    m = {};
  for (auto &q : queue)
    q = {};
  for (auto &row : streams)
    for (auto &st : row)
      st = {};
}

// ---------------------------------------------------------------------------------------------- allocation
Allocator::Allocator() {
  for (auto &n : next_)
    n = {0, geometry().ValueBase};
}

void Allocator::pin(const Home &home) {
  for (int s : home.slices)
    pinned[s].insert(home.addr);
}

int Allocator::available(ArrayRef<int> slices, int n, int bank) const {
  int a = 0;
  for (int s : slices)
    a = std::max(a, next_[s][bank]);
  // A continuation inherits sparse, immovable locations. Restart at
  // the end of every collision, including on an earlier slice.
  for (;;) {
    int start = a;
    for (int s : slices) {
      auto hit = pinned[s].lower_bound(a);
      if (hit != pinned[s].end() && *hit < a + n)
        a = *hit + 1;
    }
    if (start == a)
      break;
  }
  return a;
}

int Allocator::words(ArrayRef<int> slices, int n, int bank) {
  int a = available(slices, n, bank);
  UndoRec u{UndoRec::Alloc, bank, 0, 0, 0, valueSlotsUsed, {}};
  for (int s : slices) {
    u.allocOld.push_back({s, next_[s][bank]});
    next_[s][bank] = a + n;
  }
  if (bank == 1)
    valueSlotsUsed += n;
  if (log)
    log->push_back(std::move(u));
  if (a + n > (bank == 0 ? geometry().ValueBase : geometry().TextBase) && !overflow) {
    overflow = true; // the walk stops after this op
    overflowBank = bank;
  }
  if (bank == 1 && valueWordCap > 0 && valueSlotsUsed > valueWordCap && !overflow) {
    overflow = true;
    overflowBank = 1;
  }
  return a;
}

void Allocator::undo(const UndoRec &u) {
  for (auto [s, v] : u.allocOld)
    next_[s][u.a] = v;
  valueSlotsUsed = u.oldValueSlots;
}

Home Allocator::homeAt(DType dt, int bank, Row h, int q) {
  auto sl = quadSlices(h, q);
  sl.resize(widthOf(dt));
  Home home{sl, 0, dt};
  home.addr = words(sl, 1, bank);
  return home;
}

Home Allocator::home(DType dt, int bank) {
  Row h = rr % 2 == 0 ? W : E;
  int q = (rr / 2) % geometry().MapQuad;
  ++rr;
  return homeAt(dt, bank, h, q);
}

Home Allocator::imageHome(DType dt) {
  int count = 2 * geometry().Quads;
  for (int bank : {0, 1}) {
    int limit = bank ? geometry().TextBase : geometry().ValueBase;
    int best = -1, top = limit;
    for (int k = 0; k < count; ++k) {
      int i = (rr + k) % count;
      auto sl = quadSlices(i % 2 ? E : W, i / 2);
      sl.resize(widthOf(dt));
      int addr = available(sl, 1, bank);
      if (addr < top) {
        top = addr;
        best = i;
      }
    }
    if (best >= 0) {
      rr = (best + 1) % count;
      return homeAt(dt, bank, best % 2 ? E : W, best / 2);
    }
  }
  // The caller handles overflow and can retry a smaller interval.
  return homeAt(dt, 0, W, 0);
}

Home Allocator::immutableHome(DType dt) {
  auto sl = immutableSlices(widthOf(dt), rr, [&](int s) { return next(s, 0); });
  return Home{sl, words(sl, 1, 0), dt};
}

// ---------------------------------------------------------------------------------------------- the program
void Program::at(long cycle, int queue, std::string text) {
  if (cycle < 0)
    llvm::report_fatal_error("tspc-sched: an instruction at a negative cycle");
  insns.push_back({int(cycle), queue, std::move(text)});
  if (log)
    log->push_back({UndoRec::Insn, 0, 0, cycle, uint64_t(lastCycle), {}});
  lastCycle = std::max(lastCycle, int(cycle));
}

int Program::last() const {
  return lastCycle;
}

void Program::writeOts(llvm::raw_ostream &os) const {
  std::vector<size_t> idx(insns.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return insns[a].cycle < insns[b].cycle; });
  os << ".arch opentsp-tsa\n.profile " << machine().asmName << "\n.section text\n";
  int cur = -1;
  for (size_t i : idx) {
    const Insn &in = insns[i];
    if (in.cycle != cur) {
      if (cur >= 0)
        os << "}\n";
      os << "bundle @cycle=" << in.cycle << " {\n";
      cur = in.cycle;
    }
    os << "  " << queueInfo(in.queue)->name << ": " << in.text << "\n";
  }
  if (cur >= 0)
    os << "}\n";
}

std::string Program::ots() const {
  std::string out;
  llvm::raw_string_ostream os(out);
  writeOts(os);
  return out;
}

// ---------------------------------------------------------------------------------------------- transactions
namespace tspc::sched {
class Txn {
public:
  explicit Txn(Scheduler &s)
      : s(s), savedOverflow(s.alloc.overflow), savedOverflowBank(s.alloc.overflowBank) {
    assert(!s.res.log && "nested transactions");
    s.res.log = s.prog.log = s.alloc.log = &log;
  }
  ~Txn() { commit(); }
  void commit() { s.res.log = s.prog.log = s.alloc.log = nullptr; }
  void rollback() {
    for (auto it = log.rbegin(); it != log.rend(); ++it) {
      switch (it->kind) {
      case UndoRec::Insn:
        assert(!s.prog.insns.empty() && s.prog.insns.back().cycle == it->idx);
        s.prog.insns.pop_back();
        s.prog.lastCycle = int(it->old);
        break;
      case UndoRec::Alloc:
        s.alloc.undo(*it);
        break;
      case UndoRec::FreePop: {
        auto &fl = s.freeWords[{it->a, it->b}];
        fl.insert(fl.begin() + it->idx, {int(it->old >> 40), long(it->old & ((1ull << 40) - 1))});
        break;
      }
      case UndoRec::Patch:
        s.patchSites.pop_back();
        break;
      case UndoRec::LastRead:
        if (it->old == ~0ull)
          s.lastRead.erase(uint64_t(it->idx));
        else
          s.lastRead[uint64_t(it->idx)] = long(it->old);
        break;
      case UndoRec::Live:
        s.valueHomes.resize(it->idx);
        break;
      default:
        s.res.undo(*it);
      }
    }
    s.alloc.overflow = savedOverflow;
    s.alloc.overflowBank = savedOverflowBank;
    log.clear();
  }

private:
  Scheduler &s;
  bool savedOverflow = false;
  int savedOverflowBank = -1;
  std::vector<UndoRec> log;
};
} // namespace tspc::sched

// ---------------------------------------------------------------------------------------------- helpers
Scheduler::Scheduler() = default;

std::vector<std::pair<Row, int>> Scheduler::quadOrder() {
  // sched.py _quad_order: QUADS = [(h, q) for q in range(MAP_QUAD) for h in ("W", "E")], rotated one step per call
  std::vector<std::pair<Row, int>> quads;
  for (int q = 0; q < (allowAllQuads || weightBanks > 1 || imageBanks ? geometry().Quads : geometry().MapQuad); ++q)
    for (Row h : {W, E})
      quads.push_back({h, q});
  rot = (rot + 1) % int(quads.size());
  std::rotate(quads.begin(), quads.begin() + rot, quads.end());
  return quads;
}

std::vector<std::pair<Row, int>> Scheduler::quadOrder(Row row, int srcGap) {
  // v1: the home nearest downstream of the source first (the write, and so the value's safe cycle, comes earliest);
  // the rotation breaks ties, so equally near quads share the traffic
  auto quads = quadOrder();
  if (!chain)
    return quads;
  auto dist = [&](const std::pair<Row, int> &hq) {
    int g = gap(quadSlices(hq.first, hq.second)[0], row);
    return g > srcGap ? g - srcGap : 1000;
  };
  std::stable_sort(quads.begin(), quads.end(), [&](const auto &a, const auto &b) { return dist(a) < dist(b); });
  return quads;
}

bool Scheduler::hasFreeWord(ArrayRef<int> sl, long firstWrite) const {
  if (!reuse || sl.empty())
    return false;
  auto it = freeWords.find({sl[0], int(sl.size())});
  return it != freeWords.end() &&
         llvm::any_of(it->second, [&](const auto &fw) { return fw.second <= firstWrite; });
}

bool Scheduler::anyFreeWord(int width, int forceRowOut, ArrayRef<int> avoidSlices) const {
  if (!reuse)
    return false;
  int maxOff = avoidSlices.empty() ? 1 : (4 - width + 1);
  for (Row h : {E, W}) {
    if (forceRowOut >= 0 && h != (forceRowOut == 0 ? E : W))
      continue;
    for (int q = 0; q < (allowAllQuads || weightBanks > 1 || imageBanks ? geometry().Quads : geometry().MapQuad); ++q) {
      auto qs = quadSlices(h, q);
      for (int off = 0; off < maxOff; off += std::max(1, width)) {
        SmallVector<int, 4> sl(qs.begin() + off, qs.begin() + off + width);
        if (!avoidSlices.empty() && overlaps(sl, avoidSlices))
          continue;
        auto it = freeWords.find({sl[0], width});
        if (it != freeWords.end() && !it->second.empty())
          return true;
      }
    }
  }
  return false;
}

bool Scheduler::valueRoom(ArrayRef<int> sl, long firstWrite) const {
  if (alloc.valueWordCap > 0)
    return hasFreeWord(sl, firstWrite) ||
           (alloc.valueSlotsUsed < alloc.valueWordCap && alloc.available(sl, 1, 1) < geometry().TextBase);
  // a free word written back before firstWrite, or room in bank 1 short of the last 256 words (other homes need them)
  if (imageBanks ? (alloc.available(sl, 1, 1) < geometry().TextBase ||
                    alloc.available(sl, 1, 0) < geometry().ValueBase)
                 : llvm::all_of(sl, [&](int s) {
                     return alloc.next(s, 1) + 1 <= geometry().TextBase - geometry().SliceWords / 32;
                   }))
    return true;
  return hasFreeWord(sl, firstWrite);
}

bool Scheduler::outOfCappedWords(int width, int forceRowOut, ArrayRef<int> avoidSlices) {
  if (alloc.valueWordCap <= 0 || hasAnyValueRoom(width, forceRowOut, avoidSlices))
    return false;
  alloc.overflow = true;
  alloc.overflowBank = 1;
  error = "SRAM word budget exhausted";
  return true;
}

// With every capped word in use, no result can be written before the first of them is free. `latency` bounds the
// cycles from an operation's start until its result passes the first memory station.
long Scheduler::capStart(long start, int width, long latency) const {
  if (alloc.valueWordCap <= 0 || alloc.valueSlotsUsed < alloc.valueWordCap)
    return start;
  long ready = LONG_MAX;
  for (const auto &[home, words] : freeWords)
    if (home.second == width)
      for (const auto &word : words)
        ready = std::min(ready, long(word.second));
  return ready == LONG_MAX ? start : std::max(start, ready - latency - geometry().MaxMemGap);
}

// Queues, ports and words freed by earlier instructions can hold an operation back up to the end of the program so
// far. Past that nothing changes any more, so 4096 further cycles without a slot mean that there is none.
bool Scheduler::capExhausted(long cycle, long first) {
  if (alloc.valueWordCap <= 0 || cycle <= idleFrom(first) + 4096)
    return false;
  alloc.overflow = true;
  alloc.overflowBank = 1;
  error = "no feasible slot under the SRAM word cap";
  return true;
}

bool Scheduler::hasAnyValueRoom(int width, int forceRowOut, ArrayRef<int> avoidSlices) const {
  if (alloc.valueWordCap > 0)
    return alloc.valueSlotsUsed < alloc.valueWordCap || anyFreeWord(width, forceRowOut, avoidSlices);
  int maxOff = avoidSlices.empty() ? 1 : (4 - width + 1);
  for (Row h : {E, W}) {
    if (forceRowOut >= 0 && h != (forceRowOut == 0 ? E : W))
      continue;
    for (int q = 0; q < (allowAllQuads || weightBanks > 1 || imageBanks ? geometry().Quads : geometry().MapQuad); ++q) {
      auto qs = quadSlices(h, q);
      for (int off = 0; off < maxOff; off += std::max(1, width)) {
        SmallVector<int, 4> sl(qs.begin() + off, qs.begin() + off + width);
        if (!avoidSlices.empty() && overlaps(sl, avoidSlices))
          continue;
        if (alloc.available(sl, 1, 1) < geometry().TextBase ||
            (imageBanks && alloc.available(sl, 1, 0) < geometry().ValueBase))
          return true;
        if (reuse) {
          auto it = freeWords.find({sl[0], width});
          if (it != freeWords.end() && !it->second.empty())
            return true;
        }
      }
    }
  }
  return false;
}

// Pick the bank before testing ports and commit exactly that choice.
// Recycled temporaries are always in bank one with a last-read fence.
// Bank-zero values stay reserved until the next image, since its
// preloads are all installed before any instruction in that image.
int Scheduler::valueBank(ArrayRef<int> sl, long firstWrite) const {
  if (alloc.valueWordCap > 0)
    return 1;
  if (!imageBanks || alloc.available(sl, 1, 1) < geometry().TextBase)
    return 1;
  if (hasFreeWord(sl, firstWrite))
    return 1;
  return alloc.available(sl, 1, 0) < geometry().ValueBase ? 0 : 1;
}

int Scheduler::valueWords(ArrayRef<int> sl, long firstWrite, int bank) {
  if (!bank)
    return alloc.words(sl, 1, 0);
  if (reuse) {
    auto &fl = freeWords[{sl[0], int(sl.size())}];
    for (int i = int(fl.size()) - 1; i >= 0; --i)
      if (fl[i].second <= firstWrite) {
        int addr = fl[i].first;
        if (res.log)
          res.log->push_back({UndoRec::FreePop, sl[0], int(sl.size()), i, (uint64_t(addr) << 40) | uint64_t(fl[i].second), {}});
        fl.erase(fl.begin() + i);
        return addr;
      }
  }
  int addr = alloc.words(sl, 1, 1);
  if (res.log)
    res.log->push_back({UndoRec::Live, 0, 0, long(valueHomes.size()), 0, 0, {}});
  for (int s : sl)
    valueHomes.push_back({s, addr});
  return addr;
}

void Scheduler::notePatch(const Home &h, int slice, long cycle, bool write) {
  if (h.patchArg < 0)
    return;
  patchSites.push_back({slice, cycle, h.addr, h.patchArg, h.patchScale, write, h.patchLimit});
  if (!write) // a read of a state pool: its stores come after it
    for (auto &P : spools)
      for (size_t q = 0; q < P.quads.size(); ++q)
        if (P.quads[q][0] == h.slices[0] && h.addr >= P.bases[q] && h.addr < P.bases[q] + P.rows / P.nq)
          P.lastRead = std::max(P.lastRead, cycle);
  if (res.log)
    res.log->push_back({UndoRec::Patch, 0, 0, 0, 0, {}});
}

namespace {
uint64_t readKey(int slice, int addr) {
  return (uint64_t(uint32_t(slice)) << 32) | uint32_t(addr);
}
} // namespace

void Scheduler::noteRead(int slice, int addr, long cycle) {
  if (!reuse)
    return;
  uint64_t key = readKey(slice, addr);
  auto it = lastRead.find(key);
  if (it != lastRead.end() && it->second >= cycle)
    return;
  if (res.log)
    res.log->push_back({UndoRec::LastRead, 0, 0, long(key), it == lastRead.end() ? ~0ull : uint64_t(it->second), {}});
  lastRead[key] = cycle;
}

std::string Scheduler::homeKey(const Home &h) const {
  if (h.id)
    return "#" + std::to_string(h.id);
  std::string k;
  for (int s : h.slices)
    k += std::to_string(s) + ",";
  return k + "@" + std::to_string(h.addr);
}

void Scheduler::release(const HS &x) {
  if (!reuse || !x.h.id || x.h.bank() != 1)
    return;
  assert(!res.log && "release inside a transaction");
  auto it = copies.find(homeKey(x.h));
  if (it != copies.end()) { // the value's replicas die with it
    std::vector<HS> reps(it->second.begin() + 1, it->second.end());
    copies.erase(it);
    for (const auto &r : reps)
      release(r);
  }
  long last = x.safe;
  for (int s : x.h.slices) {
    auto lr = lastRead.find(readKey(s, x.h.addr));
    if (lr != lastRead.end())
      last = std::max(last, lr->second);
  }
  freeWords[{x.h.slices[0], int(x.h.slices.size())}].push_back({x.h.addr, last + 1});
}

std::optional<int> Scheduler::readOnto(const Home &h, Row row, int arriveGap, long arriveCycle, ArrayRef<int> avoid,
                                       long notBefore) {
  int g = gap(h.slices[0], row);
  if (g >= arriveGap)
    return std::nullopt;
  long d = arriveCycle - geometry().TMem - (arriveGap - g);
  if (d < std::max(0L, notBefore))
    return std::nullopt;
  int bank = h.bank();
  for (int s : h.slices)
    if (!res.memFree(s, d, 'R', bank))
      return std::nullopt;
  long diag = d + geometry().TMem - g;
  auto s0 = res.findGroup(row, h.width(), diag, g + 1, arriveGap, avoid);
  if (!s0)
    return std::nullopt;
  for (int k = 0; k < (int)h.slices.size(); ++k) {
    int s = h.slices[k];
    res.memTake(s, d, 'R', bank);
    res.streamTake(row, *s0 + k, diag, g + 1, arriveGap);
    prog.at(d, s, "read " + hex(h.addr) + ", " + rowChar(row) + ":" + std::to_string(*s0 + k) + ", 0x0");
    notePatch(h, s, d);
    noteRead(s, h.addr, d);
  }
  return s0;
}

std::optional<std::pair<Home, int>> Scheduler::writeFrom(DType dt, Row row, int srcGap, long srcCycle, int s0,
                                                         ArrayRef<int> avoidSlices, bool allowOverflow, int capPhase,
                                                         ArrayRef<int> preferAvoidSlices) {
  int width = widthOf(dt);
  int maxOff = avoidSlices.empty() ? 1 : (4 - width + 1);
  auto liveBank1OnQuad = [&](ArrayRef<int> sl) {
    int mx = 0;
    for (int s : sl)
      mx = std::max(mx, std::max(0, alloc.next(s, 1) - geometry().ValueBase));
    auto flIt = freeWords.find({sl[0], width});
    if (flIt != freeWords.end())
      mx = std::max(0, mx - int(flIt->second.size()));
    return mx;
  };
  auto tryQuadList = [&](ArrayRef<std::pair<Row, int>> order, bool requireFree, bool forbidFree,
                         bool requireCleanBank0, bool requireUnusedBank1, bool requireZeroLive,
                         bool avoidPrefer, bool enforceCap, bool enforceTextBase, bool checkRoom,
                         int &full, int &cand, int pass) -> std::optional<std::pair<Home, int>> {
    for (auto [h, q] : order) {
      auto qs = quadSlices(h, q);
      for (int off = 0; off < maxOff; off += std::max(1, width)) {
        SmallVector<int, 4> sl(qs.begin() + off, qs.begin() + off + width);
        if (!avoidSlices.empty() && overlaps(sl, avoidSlices))
          continue;
        if (avoidPrefer && !preferAvoidSlices.empty() && overlaps(sl, preferAvoidSlices))
          continue;
        int g = gap(sl[0], row);
        if (g <= srcGap)
          continue;
        long w = srcCycle + (g - srcGap);
        bool freeHere = hasFreeWord(sl, w);
        if (requireFree && !freeHere)
          continue;
        if (forbidFree && freeHere)
          continue;
        if (enforceCap && !freeHere && alloc.valueSlotsUsed >= alloc.valueWordCap)
          continue;
        if (requireCleanBank0 && !llvm::all_of(sl, [&](int s) { return alloc.next(s, 0) == 0; }))
          continue;
        if (requireUnusedBank1 && !llvm::all_of(sl, [&](int s) { return alloc.next(s, 1) == geometry().ValueBase; }))
          continue;
        if (requireZeroLive && liveBank1OnQuad(sl) != 0)
          continue;
        if (pass == 0 && !requireFree)
          ++cand;
        if (checkRoom && !valueRoom(sl, w)) {
          if (!requireFree)
            ++full;
          continue; // only the quads downstream of the source qualify: leave a nearly full one to the others
        }
        int bank = valueBank(sl, w);
        if (enforceTextBase && !freeHere && bank == 1 && alloc.available(sl, 1, 1) >= geometry().TextBase) {
          if (pass == 0 && !requireFree)
            ++full;
          continue;
        }
        bool ok = true;
        for (int s : sl)
          ok &= res.memFree(s, w, 'W', bank);
        if (!ok)
          continue;
        long diag = srcCycle - srcGap;
        for (int k = 0; k < width && ok; ++k)
          ok = res.streamFree(row, s0 + k, diag, srcGap + 1, g);
        if (!ok)
          continue;
        Home home{sl, valueWords(sl, w, bank), dt, nextId++};
        for (int k = 0; k < width; ++k) {
          res.memTake(sl[k], w, 'W', bank);
          res.streamTake(row, s0 + k, diag, srcGap + 1, g);
          prog.at(w, sl[k], "write " + hex(home.addr) + ", " + rowChar(row) + ":" + std::to_string(s0 + k) + ", 0x0");
        }
        return std::make_pair(home, int(w));
      }
    }
    return std::nullopt;
  };
  if (alloc.valueWordCap > 0) {
    auto order = quadOrder();
    int dummyFull = 0, dummyCand = 0;
    auto runCapPhase = [&](int phase) -> std::optional<std::pair<Home, int>> {
      if (phase == 1)
        return tryQuadList(order, /*requireFree=*/true, /*forbidFree=*/false, /*requireCleanBank0=*/true,
                           /*requireUnusedBank1=*/false, /*requireZeroLive=*/true, /*avoidPrefer=*/true,
                           /*enforceCap=*/true, /*enforceTextBase=*/true, /*checkRoom=*/false,
                           dummyFull, dummyCand, 0);
      if (phase == 2)
        return tryQuadList(order, /*requireFree=*/false, /*forbidFree=*/true, /*requireCleanBank0=*/true,
                           /*requireUnusedBank1=*/true, /*requireZeroLive=*/false, /*avoidPrefer=*/true,
                           /*enforceCap=*/true, /*enforceTextBase=*/true, /*checkRoom=*/false,
                           dummyFull, dummyCand, 0);
      if (phase == 3) {
        if (!preferAvoidSlices.empty()) {
          if (auto got = tryQuadList(order, /*requireFree=*/true, false, false, false, false,
                                     /*avoidPrefer=*/true, /*enforceCap=*/true, /*enforceTextBase=*/true,
                                     false, dummyFull, dummyCand, 0))
            return got;
        }
        return tryQuadList(order, /*requireFree=*/true, false, false, false, false,
                           /*avoidPrefer=*/false, /*enforceCap=*/true, /*enforceTextBase=*/true,
                           false, dummyFull, dummyCand, 0);
      }
      if (!preferAvoidSlices.empty()) {
        if (auto got = tryQuadList(order, false, false, false, false, false,
                                   /*avoidPrefer=*/true, /*enforceCap=*/true, /*enforceTextBase=*/true,
                                   false, dummyFull, dummyCand, 0))
          return got;
      }
      return tryQuadList(order, false, false, false, false, false,
                         /*avoidPrefer=*/false, /*enforceCap=*/true, /*enforceTextBase=*/true,
                         false, dummyFull, dummyCand, 0);
    };
    if (capPhase > 0)
      return runCapPhase(capPhase);
    for (int phase : {1, 2, 3, 4})
      if (auto got = runCapPhase(phase))
        return got;
    return std::nullopt;
  }
  // VXM results rotate over the value quads (nearest-first piles their writes onto the weight slices and slows the
  // installs); SXM results (storePlanes) go to the nearest quad
  for (int pass = 0, full = 0, cand = 0; pass < (allowOverflow ? 2 : 1); ++pass) {
    // pass 1 (any quad) only when every candidate quad is nearly full; a quad with room but a busy write port
    // means a later cycle (the caller's search)
    if (pass == 1 && !((chain || imageBanks) && cand > 0 && full == cand))
      break;
    auto order = quadOrder();
    bool highB1 = int64_t(valueHomes.size()) > int64_t(geometry().Quads) * 2 * (geometry().TextBase - geometry().ValueBase) / 2;
    // Freed words are near the units that just used them, so taking one is the fastest home for the next value. It
    // also puts more instructions on the same few slices. A small program does not notice; in one whose text must be
    // fetched, fresh words on other slices are better until half of them are gone.
    if (pass == 0 && reuse && !freeWords.empty() && (imageBanks || highB1 || resident)) {
      if (imageBanks) {
        if (auto got = tryQuadList(order, /*requireFree=*/true, false, /*requireCleanBank0=*/true, false,
                                   /*requireZeroLive=*/true, /*avoidPrefer=*/!preferAvoidSlices.empty(),
                                   /*enforceCap=*/false, /*enforceTextBase=*/false, /*checkRoom=*/false,
                                   full, cand, pass))
          return got;
        if (!preferAvoidSlices.empty()) {
          if (auto got = tryQuadList(order, /*requireFree=*/true, false, false, false, false,
                                     /*avoidPrefer=*/true, false, false, false, full, cand, pass))
            return got;
        }
      }
      if (auto got = tryQuadList(order, /*requireFree=*/true, false, false, false, false,
                                 /*avoidPrefer=*/false, /*enforceCap=*/false, /*enforceTextBase=*/false,
                                 /*checkRoom=*/false, full, cand, pass))
        return got;
    }
    bool enforceTB = (reuse && !allowOverflow);
    bool chkRoom = (pass == 0 && (chain || imageBanks));
    if (pass == 0 && imageBanks && reuse && !preferAvoidSlices.empty()) {
      int dummyF = 0, dummyC = 0;
      if (auto got = tryQuadList(order, false, false, false, false, false, /*avoidPrefer=*/true,
                                 false, enforceTB, chkRoom, dummyF, dummyC, pass))
        return got;
    }
    if (auto got = tryQuadList(order, false, false, false, false, false, /*avoidPrefer=*/false,
                               false, enforceTB, chkRoom, full, cand, pass))
      return got;
  }
  return std::nullopt;
}

Home Scheduler::preloadVec(PreKind kind, DType dt) {
  bool hasTailImmutable = 2 * geometry().PresentPerHemi > (2 * geometry().PresentPerHemi / 16) * 16;
  Home h = imageBanks ? alloc.imageHome(dt)
                      : (weightBanks > 1 || (reuse && hasTailImmutable && kind != PreKind::Arg))
                            ? alloc.immutableHome(dt)
                            : alloc.home(dt, 0);
  Preload p;
  p.kind = kind;
  p.home = h;
  prog.preload.push_back(std::move(p));
  return h;
}

std::pair<SmallVector<int, 16>, int> Scheduler::allocGroupWords(int lws) {
  SmallVector<int, 16> g;
  int base = 0;
  if (weightBanks <= 1 && !reuse) {
    g = weightGroup(groupRr++);
    base = alloc.words(g, lws, 0);
  } else if (weightBanks <= 1) {
    int numGroups = std::max(1, 2 * geometry().PresentPerHemi / 16);
    auto groupTop = [&](ArrayRef<int> grp) {
      int m = 0;
      for (int s : grp)
        m = std::max(m, alloc.next(s, 0));
      return m;
    };
    int bestIdx = groupRr % numGroups;
    int bestTop = groupTop(weightGroup(bestIdx, true));
    for (int k = 1; k < numGroups; ++k) {
      int idx = (groupRr + k) % numGroups;
      int t = groupTop(weightGroup(idx, true));
      if (t < bestTop) {
        bestTop = t;
        bestIdx = idx;
      }
    }
    groupRr = (bestIdx + 1) % numGroups;
    g = weightGroup(bestIdx, true);
    base = alloc.words(g, lws, 0);
  } else {
    int numGroups = std::max(1, 2 * geometry().PresentPerHemi / 16);
    int bank0Lim = geometry().ValueBase - std::max(64, geometry().SliceWords / 32);
    auto groupTop = [&](ArrayRef<int> grp, int bank) {
      int m = 0;
      for (int s : grp)
        m = std::max(m, alloc.next(s, bank));
      return m;
    };
    int chosen = -1;
    for (int k = 0; k < numGroups; ++k) {
      int idx = (groupRr + k) % numGroups;
      if (groupTop(weightGroup(idx, true), 0) + lws <= bank0Lim) {
        chosen = idx;
        break;
      }
    }
    if (chosen >= 0) {
      groupRr = (chosen + 1) % numGroups;
      g = weightGroup(chosen, true);
      base = alloc.words(g, lws, 0);
    } else {
      int bestIdx = groupRr % numGroups;
      int bestTop = groupTop(weightGroup(bestIdx, true), 1);
      for (int k = 1; k < numGroups; ++k) {
        int idx = (groupRr + k) % numGroups;
        int t = groupTop(weightGroup(idx, true), 1);
        if (t < bestTop) {
          bestTop = t;
          bestIdx = idx;
        }
      }
      groupRr = (bestIdx + 1) % numGroups;
      g = weightGroup(bestIdx, true);
      base = alloc.words(g, lws, 1);
    }
  }
  return {g, base};
}

std::pair<SmallVector<int, 16>, int> Scheduler::allocGatherGroupWords(int lws) {
  if (geometry().Quads < 2 || 2 * (geometry().Quads - 1) * 4 < 16) {
    error = "profile lacks interior slices for gather_matvec";
    return {{}, 0};
  }
  SmallVector<int, 32> interior;
  for (Row h : {W, E})
    for (int q = 0; q < geometry().Quads - 1; ++q) {
      auto qs = quadSlices(h, q);
      interior.append(qs.begin(), qs.end());
    }
  int numGroups = int(interior.size()) / 16;
  auto groupAt = [&](int idx) {
    int start = 16 * (idx % numGroups);
    SmallVector<int, 16> grp;
    for (int i = 0; i < 16; ++i)
      grp.push_back(interior[start + i]);
    return grp;
  };
  auto groupTop = [&](ArrayRef<int> grp, int bank) {
    int m = 0;
    for (int s : grp)
      m = std::max(m, alloc.next(s, bank));
    return m;
  };
  if (weightBanks > 1) {
    int bank0Lim = geometry().ValueBase - std::max(64, geometry().SliceWords / 32);
    for (int k = 0; k < numGroups; ++k) {
      int idx = (groupRr + k) % numGroups;
      auto g = groupAt(idx);
      if (groupTop(g, 0) + lws <= bank0Lim) {
        groupRr = (idx + 1) % numGroups;
        return {g, alloc.words(g, lws, 0)};
      }
    }
    int bestIdx = groupRr % numGroups;
    int bestTop = groupTop(groupAt(bestIdx), 1);
    for (int k = 1; k < numGroups; ++k) {
      int idx = (groupRr + k) % numGroups;
      int t = groupTop(groupAt(idx), 1);
      if (t < bestTop) {
        bestTop = t;
        bestIdx = idx;
      }
    }
    groupRr = (bestIdx + 1) % numGroups;
    auto g = groupAt(bestIdx);
    return {g, alloc.words(g, lws, 1)};
  }
  int bestIdx = groupRr % numGroups;
  int bestTop = groupTop(groupAt(bestIdx), 0);
  for (int k = 1; k < numGroups; ++k) {
    int idx = (groupRr + k) % numGroups;
    int t = groupTop(groupAt(idx), 0);
    if (t < bestTop) {
      bestTop = t;
      bestIdx = idx;
    }
  }
  groupRr = (bestIdx + 1) % numGroups;
  auto g = groupAt(bestIdx);
  return {g, alloc.words(g, lws, 0)};
}

std::pair<SmallVector<int, 16>, int> Scheduler::block(const std::string &sym, int row, int rows, int col, int cols,
                                                      DType wtType) {
  std::string key = sym + "|" + std::to_string(row) + "|" + std::to_string(rows) + "|" + std::to_string(col) + "|" +
                    std::to_string(cols) + ("|" + std::string(dtypeName(wtType)));
  auto it = blocks.find(key);
  if (it != blocks.end())
    return it->second;
  int rowsPerLw = (wtType == DType::F16) ? 8 : 16;
  int lws = (rows + rowsPerLw - 1) / rowsPerLw;
  auto [g, base] = allocGroupWords(lws);
  blocks[key] = {g, base};
  Preload p;
  p.kind = PreKind::Block;
  p.sym = sym;
  p.row = row, p.rows = rows, p.col = col, p.cols = cols;
  p.group = g;
  p.base = base;
  p.blockDtype = wtType;
  prog.preload.push_back(std::move(p));
  return {g, base};
}

// ---------------------------------------------------------------------------------------------- templates
HS Scheduler::move(const HS &x, ArrayRef<int> avoid) {
  if (alloc.overflow || x.h.slices.empty())
    return {};
  // sched.py move: copy a home to the other hemisphere with no VXM
  const Home &h = x.h;
  Row row = hemi(h.slices[0]) == W ? E : W;
  Row other = row;
  long d = std::max(long(x.safe), res.notBefore);
  bool roomy = chain || imageBanks; // first-fit from quad 0 piles the copies into one quad: pass over nearly full ones
  d = capStart(d, h.width(), geometry().TMem);
  const long firstD = d;
  const int numQ = (allowAllQuads || weightBanks > 1 || imageBanks) ? geometry().Quads : geometry().MapQuad;
  auto liveBank1OnQuad = [&](ArrayRef<int> sl) {
    int mx = 0;
    for (int s : sl)
      mx = std::max(mx, std::max(0, alloc.next(s, 1) - geometry().ValueBase));
    auto flIt = freeWords.find({sl[0], int(sl.size())});
    if (flIt != freeWords.end())
      mx = std::max(0, mx - int(flIt->second.size()));
    return mx;
  };
  while (true) {
    d = res.earliestMem(h.slices, d, 'R', h.bank());
    if (capExhausted(d, firstD))
      return {Home{}, 0};
    int full = 0, tried = 0;
    long nextD = LONG_MAX;
    bool memBlockedOnly = true;
    bool usePrio = (alloc.valueWordCap > 0 || (imageBanks && reuse));
    std::array<int, 4> prioList = usePrio ? std::array<int, 4>{0, 1, 2, 3} : std::array<int, 4>{3, 3, 3, 3};
    int numPrio = usePrio ? 4 : 1;
    for (int pi = 0; pi < numPrio; ++pi) {
      int prio = prioList[pi];
      for (int q = 0; q < numQ; ++q) {
        auto sl = quadSlices(other, q);
        sl.resize(h.width());
        if (overlaps(sl, avoid))
          continue;
        int G = gap(sl[0], row);
        int g = gap(h.slices[0], row);
        long w = d + geometry().TMem + (G - g);
        bool freeHere = hasFreeWord(sl, w);
        if (alloc.valueWordCap > 0 && alloc.valueSlotsUsed >= alloc.valueWordCap && !freeHere) {
          if (prio == 3)
            memBlockedOnly = false;
          continue;
        }
        if (alloc.valueWordCap > 0 && !freeHere && alloc.available(sl, 1, 1) >= geometry().TextBase) {
          if (prio == 3)
            memBlockedOnly = false;
          continue;
        }
        if (prio == 0) {
          if (!freeHere || !llvm::all_of(sl, [&](int s) { return alloc.next(s, 0) == 0; }) ||
              liveBank1OnQuad(sl) != 0)
            continue;
        } else if (prio == 1) {
          if (freeHere || !llvm::all_of(sl, [&](int s) {
                return alloc.next(s, 0) == 0 && alloc.next(s, 1) == geometry().ValueBase;
              }))
            continue;
        } else if (prio == 2) {
          if (!freeHere)
            continue;
        }
        if (prio == 3)
          ++tried;
        if (roomy && !valueRoom(sl, w)) {
          if (prio == 3) {
            ++full;
            memBlockedOnly = false;
          }
          continue; // only the quads downstream of the source qualify: leave a nearly full one to the others
        }
        Txn tx(*this);
        int bank = valueBank(sl, w);
        if (reuse && !freeHere && bank == 1 && alloc.valueWordCap == 0 &&
            alloc.available(sl, 1, 1) >= geometry().TextBase && d < firstD + 4096 &&
            anyFreeWord(h.width(), other == E ? 0 : 1, avoid)) {
          if (prio == 3)
            memBlockedOnly = false;
          tx.rollback();
          continue;
        }
        bool ok = true;
        for (int s : sl)
          if (!res.memFree(s, w, 'W', bank)) {
            ok = false;
            if (prio == 3)
              nextD = std::min(nextD, res.earliestMem(s, w, 'W', bank) - (geometry().TMem + (G - g)));
          }
        if (ok) {
          if (auto s0 = readOnto(h, row, G, w, {}, x.safe)) {
            Home home{sl, valueWords(sl, w, bank), h.dtype, nextId++};
            for (int k = 0; k < (int)sl.size(); ++k) {
              res.memTake(sl[k], w, 'W', bank);
              prog.at(w, sl[k], "write " + hex(home.addr) + ", " + rowChar(row) + ":" + std::to_string(*s0 + k) + ", 0x0");
            }
            stats["move"]++;
            return {home, int(w + lag())};
          }
          if (prio == 3)
            memBlockedOnly = false;
        }
        tx.rollback();
      }
    }
    if (alloc.valueWordCap > 0 && tried == 0 && !anyFreeWord(h.width(), other == E ? 0 : 1, avoid)) {
      alloc.overflow = true;
      alloc.overflowBank = 1;
      return {Home{}, 0};
    }
    if (roomy && tried > 0 && full == tried) {
      if (alloc.valueWordCap == 0 && reuse && d < firstD + 4096 && anyFreeWord(h.width(), other == E ? 0 : 1, avoid))
        ++d;
      else
        roomy = false; // every quad is nearly full: first fit as before
    } else if (memBlockedOnly && nextD > d && nextD < LONG_MAX) {
      d = nextD;
    } else {
      ++d;
    }
  }
}

HS Scheduler::vxm(SmallVector<HS, 3> ins, DType out, llvm::StringRef mnemonic, ArrayRef<int> avoidSlices,
                  int forceRowOut) {
  SmallVector<HS, 3> temps; // copies made so that operands read in one cycle are in distinct slices
  HS r = vxmCore(std::move(ins), out, mnemonic, temps, avoidSlices, forceRowOut);
  for (const auto &t : temps)
    release(t);
  return r;
}

HS Scheduler::vxmCore(SmallVector<HS, 3> ins, DType out, llvm::StringRef mnemonic, SmallVector<HS, 3> &temps,
                      ArrayRef<int> avoidSlices, int forceRowOut) {
  if (alloc.overflow)
    return {};
  for (const auto &x : ins)
    if (x.h.slices.empty())
      return {};
  // sched.py vxm, plus ALU chaining (microarchitecture.md section 5): an operand made by a VXM op dispatched at t
  // can be read as `row:stream.chain` by an op dispatched at t + d_func - d_skew + 1 (the result committed at the
  // VXM station in the cycle before the read), with no SRAM write and read in between
  int widthOut = widthOf(out);
  // this op's d_func, d_skew: for "convert.<src>.<dst>", OpenTSP keys timing by source type ("convert.<src>")
  auto [mnHead, mnRest] = mnemonic.split('.');
  llvm::StringRef mnType = (mnHead == "convert") ? mnRest.split('.').first : mnemonic.rsplit('.').second;
  const auto tt = machine().time(mnHead, mnType);
  const int tf = tt.first, ts = tt.second;
  auto bound = [&](const HS &x) {
    int g = gap(x.h.slices[0], hemi(x.h.slices[0]) == W ? E : W);
    return std::max(long(x.safe), res.notBefore) + geometry().TMem + (geometry().GapVxm - g) - ts;
  };
  // place the op at cycle v on the first free ALU; operand i chained when chained[i]
  auto attempt = [&](long v, ArrayRef<bool> chained, HS &result, bool allowOverflow = true) -> bool {
    int alu = -1;
    for (int k = 0; k < geometry().NumVxm && alu < 0; ++k) {
      int idx = (aluRr + k) % geometry().NumVxm;
      if (res.qFree(geometry().VxmQ[idx], v))
        alu = idx;
    }
    if (alu < 0)
      return false;
    int q = geometry().VxmQ[alu];
    Txn tx(*this);
    SmallVector<std::string, 3> ops;
    bool ok = true;
    for (size_t i = 0; i < ins.size() && ok; ++i) {
      const HS &x = ins[i];
      if (chained[i]) {
        ops.push_back(std::string(1, rowChar(x.chain.row)) + ":" + std::to_string(x.chain.s0) + ".chain");
        continue;
      }
      Row row = hemi(x.h.slices[0]) == W ? E : W;
      auto s0 = readOnto(x.h, row, geometry().GapVxm, v + ts);
      if (!s0) {
        ok = false;
        fail["vxm_read"]++;
        break;
      }
      ops.push_back(std::string(1, rowChar(row)) + ":" + std::to_string(*s0));
    }
    if (ok) {
      SmallVector<int, 12> inputSlices;
      for (size_t i = 0; i < ins.size(); ++i)
        if (!chained[i])
          inputSlices.append(ins[i].h.slices.begin(), ins[i].h.slices.end());
      std::array<Row, 2> rowOrder =
          ((imageBanks || alloc.valueWordCap > 0) && (rowRr & 1)) ? std::array<Row, 2>{W, E} : std::array<Row, 2>{E, W};
      int maxCapPhase = alloc.valueWordCap > 0 ? 4 : 0;
      int startCapPhase = alloc.valueWordCap > 0 ? 1 : 0;
      for (int capPhase = startCapPhase; capPhase <= maxCapPhase; ++capPhase) {
        for (Row rowOut : rowOrder) {
          if (forceRowOut >= 0 && rowOut != (forceRowOut == 0 ? E : W))
            continue;
          long diag = v + tf - geometry().GapVxm;
          auto s0 = res.findGroup(rowOut, widthOut, diag, geometry().GapVxm + 1, geometry().MaxMemGap);
          if (!s0)
            continue;
          if (auto got = writeFrom(out, rowOut, geometry().GapVxm, v + tf, *s0, avoidSlices, allowOverflow,
                                   capPhase, inputSlices)) {
            res.qTake(q, v);
            aluRr = alu + 1;
            if (imageBanks || alloc.valueWordCap > 0)
              ++rowRr;
            std::string text = mnemonic.str() + " " + rowChar(rowOut) + ":" + std::to_string(*s0) + ", " +
                               llvm::join(ops, ", ");
            prog.at(v, q, text);
            stats["vxm"]++;
            result = {got->first, got->second + lag()};
            result.chain = {v + tf, rowOut, *s0};
            return true;
          }
        }
      }
      fail["vxm_write"]++;
    }
    tx.rollback();
    return false;
  };
  HS result;
  if (chain) {
    SmallVector<long, 3> cands;
    for (const auto &x : ins)
      if (x.chain.t >= 0)
        cands.push_back(x.chain.t - ts + 1);
    llvm::sort(cands);
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    for (long c : cands) {
      SmallVector<bool, 3> chained;
      bool ok = true;
      for (size_t i = 0; i < ins.size(); ++i) {
        chained.push_back(ins[i].chain.t >= 0 && ins[i].chain.t - ts + 1 == c);
        if (!chained.back() && bound(ins[i]) > c)
          ok = false; // an operand from SRAM is not ready by then
      }
      for (size_t i = 0; i < ins.size() && ok; ++i) // operands read from SRAM in one cycle need distinct slices
        for (size_t j = 0; j < i && ok; ++j)
          if (!chained[i] && !chained[j] && overlaps(ins[i].h.slices, ins[j].h.slices))
            ok = false;
      bool canWaitFreeChain = (alloc.valueWordCap == 0 && reuse && anyFreeWord(widthOut, forceRowOut, avoidSlices));
      if (ok && attempt(c, chained, result, !imageBanks && !canWaitFreeChain)) {
        stats["vxm_chained"]++;
        return result;
      }
    }
  }
  for (size_t i = 0; i < ins.size(); ++i) { // operands read in one cycle need distinct slices
    SmallVector<int, 12> others;
    for (size_t j = 0; j < ins.size(); ++j)
      if (j != i)
        others.append(ins[j].h.slices.begin(), ins[j].h.slices.end());
    bool clash = false;
    for (size_t j = 0; j < i; ++j)
      clash |= overlaps(ins[i].h.slices, ins[j].h.slices);
    if (clash) {
      ins[i] = move(ins[i], others);
      if (alloc.overflow)
        return {};
      temps.push_back(ins[i]);
    }
  }
  for (size_t i = 0; i < ins.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      assert(!overlaps(ins[i].h.slices, ins[j].h.slices));
  if (outOfCappedWords(widthOut, forceRowOut, avoidSlices))
    return {};
  long v = res.notBefore;
  for (const auto &x : ins)
    v = std::max(v, bound(x));
  // The next cycle with a free ALU queue at which all operands can leave their memory slices
  auto nextVxmCycle = [&](long minV) {
    for (;;) {
      long best = LONG_MAX;
      for (int q : geometry().VxmQ)
        best = std::min(best, res.earliestQ(q, minV));
      minV = best;
      for (const HS &x : ins) {
        const long lead = geometry().TMem + geometry().GapVxm - gap(x.h.slices[0], hemi(x.h.slices[0]) == W ? E : W) - ts;
        if (minV >= lead)
          minV = res.earliestMem(x.h.slices, minV - lead, 'R', x.h.bank()) + lead;
      }
      if (minV == best)
        return best;
    }
  };
  v = capStart(v, widthOut, tf);
  v = nextVxmCycle(v);
  SmallVector<bool, 3> none(ins.size(), false);
  const long v0 = v;
  const long maxV = idleFrom(v0) + 100000L;
  auto allowOverflowAt = [&](long cycle) {
    bool canWaitFree = (alloc.valueWordCap == 0 && reuse && anyFreeWord(widthOut, forceRowOut, avoidSlices));
    return (cycle >= v0 + 1000) || !hasAnyValueRoom(widthOut, forceRowOut, avoidSlices) || (!imageBanks && !canWaitFree);
  };
  while (!attempt(v, none, result, allowOverflowAt(v))) {
    if (capExhausted(v, v0) || outOfCappedWords(widthOut, forceRowOut, avoidSlices))
      return {};
    v = nextVxmCycle(v + 1);
    if (v > maxV) {
      std::string why;
      for (const auto &[k, n] : fail)
        why += " " + k + "=" + std::to_string(n);
      error = "no feasible VXM op " + mnemonic.str() + " (fail counts:" + why + ")";
      return {};
    }
  }
  return result;
}

std::pair<int, bool> Scheduler::pickPlane(const std::string &key) {
  for (int p : {2, 0})
    if (plane(p).key == key)
      return {p, true};
  return {plane(0).lastAbc <= plane(2).lastAbc ? 0 : 2, false};
}

std::optional<int> Scheduler::install(int p, const std::string &key, const std::vector<Words> &lw, int inputReady,
                                      DType wtType) {
  // sched.py install: LWs fill the buffer while the previous matrix serves ABCs; the IW waits for the last of them
  PlaneState &st = plane(p);
  Row rowIn = p == 2 ? E : W;
  int qlw = (p >= 0 && p < 4) ? geometry().MxmQ[p][0] : (geometry().MxmBase + 3 * p);
  int lws = lw.size();
  const bool isFp8 = (wtType == DType::E4M3);
  const char *iwName = isFp8 ? "iw.fp8" : wtType == DType::I8 ? "iw.i8" : "iw.f16";
  const char *lwName = isFp8 ? "lw.fp8" : wtType == DType::I8 ? "lw.i8" : "lw.f16";
  // The fence applies to the SRAM reads, not just the later LW dispatch.
  // A bounded search starting at an idle plane's old cycle can otherwise fail
  // entirely before reaching the first legal cycle of a paged program.
  const long readFloor = std::max(long(inputReady), res.notBefore);
  const long installFloor = readFloor + geometry().TMem + geometry().GapMxmIn - geometry().MinMemGap;
  long L = std::max(installFloor, long(st.bufFree));
  // one LW at cycle c reading the 16 words of `words`: true if placed (sched.py's inner step)
  auto oneLw = [&](long c, const Words &words, bool direct = false) -> bool {
    long diag = c - geometry().GapMxmIn;
    std::optional<int> baseSt;
    for (int b0 = 0; b0 + int(words.size()) <= geometry().StreamsPerRow; b0 += 16) {
      bool good = true;
      for (int i = 0; i < (int)words.size() && good; ++i)
        good = res.streamFree(rowIn, b0 + i, diag, gap(words[i][0], rowIn) + 1, geometry().GapMxmIn);
      for (int i = 0; i < (int)words.size() && good; ++i)
        good = res.memFree(words[i][0], c - geometry().TMem - (geometry().GapMxmIn - gap(words[i][0], rowIn)), 'R', words[i][2]);
      for (int i = 0; i < (int)words.size() && good; ++i)
        good = c - geometry().TMem - (geometry().GapMxmIn - gap(words[i][0], rowIn)) >= readFloor;
      if (good) {
        baseSt = b0;
        break;
      }
    }
    if (!baseSt)
      return false;
    for (int i = 0; i < (int)words.size(); ++i) {
      auto [s, a, bk] = words[i];
      long d = c - geometry().TMem - (geometry().GapMxmIn - gap(s, rowIn));
      res.memTake(s, d, 'R', bk);
      res.streamTake(rowIn, *baseSt + i, diag, gap(s, rowIn) + 1, geometry().GapMxmIn);
      prog.at(d, s, "read " + hex(a) + ", " + rowChar(rowIn) + ":" + std::to_string(*baseSt + i) + ", 0x0");
      noteRead(s, a, d);
    }
    res.qTake(qlw, c);
    prog.at(c, qlw, std::string(direct ? iwName : lwName) + " " + rowChar(rowIn) + ":" + std::to_string(*baseSt));
    return true;
  };
  if (chain) {
    // v1: install from streams (IWS, `iw.f16 src` or `iw.fp8 src`): straight into the array, no buffer and
    // no LW latency; a new matrix starts with the first IWS after an ABC, so it waits for the plane's last ABC on
    // the matrix it replaces; each IWS at its own earliest cycle (in order); the first ABC follows the last IWS's
    // commit (st.iw)
    long c = std::max(installFloor, long(st.lastAbc) + 1) - 1, last = -1;
    const long start = c;
    for (int j = 0; j < lws; ++j) {
      for (c = res.earliestQ(qlw, c + 1);; c = res.earliestQ(qlw, c + 1)) {
        if (c > start + 200000)
          return std::nullopt;
        stats["iws_tries"]++;
        Txn tx(*this);
        if (oneLw(c, lw[j], true))
          break;
        tx.rollback();
      }
      last = c;
    }
    st.key = key;
    st.iw = last;
    st.bufFree = last + 1;
    st.installedType = wtType;
    st.fp8PairOpen = false;
    st.fp8PairCycle = -1;
    stats["install"]++;
    return int(last);
  }
  for (int attempt = 0; attempt < 20000; ++attempt, ++L) {
    L = res.earliestQ(qlw, L);
    long IW = std::max(L + lws - 1 + geometry().TLw, long(st.lastAbc) + 1);
    bool free = res.qFree(qlw, IW);
    for (int j = 0; j < lws && free; ++j)
      free = res.qFree(qlw, L + j);
    if (!free)
      continue;
    Txn tx(*this);
    bool ok = true;
    for (int j = 0; j < lws && ok; ++j) {
      long c = L + j;
      const Words &words = lw[j];
      long diag = c - geometry().GapMxmIn;
      std::optional<int> baseSt;
      for (int b0 = 0; b0 + int(words.size()) <= geometry().StreamsPerRow; b0 += 16) {
        bool good = true;
        for (int i = 0; i < (int)words.size() && good; ++i)
          good = res.streamFree(rowIn, b0 + i, diag, gap(words[i][0], rowIn) + 1, geometry().GapMxmIn);
        for (int i = 0; i < (int)words.size() && good; ++i)
          good = res.memFree(words[i][0], c - geometry().TMem - (geometry().GapMxmIn - gap(words[i][0], rowIn)), 'R', words[i][2]);
        for (int i = 0; i < (int)words.size() && good; ++i)
          good = c - geometry().TMem - (geometry().GapMxmIn - gap(words[i][0], rowIn)) >= readFloor;
        if (good) {
          baseSt = b0;
          break;
        }
      }
      if (!baseSt) {
        ok = false;
        break;
      }
      for (int i = 0; i < (int)words.size(); ++i) {
        auto [s, a, bk] = words[i];
        long d = c - geometry().TMem - (geometry().GapMxmIn - gap(s, rowIn));
        res.memTake(s, d, 'R', bk);
        res.streamTake(rowIn, *baseSt + i, diag, gap(s, rowIn) + 1, geometry().GapMxmIn);
        prog.at(d, s, "read " + hex(a) + ", " + rowChar(rowIn) + ":" + std::to_string(*baseSt + i) + ", 0x0");
        noteRead(s, a, d);
      }
      res.qTake(qlw, c);
      prog.at(c, qlw, std::string(lwName) + " " + rowChar(rowIn) + ":" + std::to_string(*baseSt));
    }
    if (ok) {
      res.qTake(qlw, IW);
      prog.at(IW, qlw, iwName);
      st.key = key;
      st.iw = IW;
      st.bufFree = IW + 1;
      st.installedType = wtType;
      st.fp8PairOpen = false;
      st.fp8PairCycle = -1;
      stats["install"]++;
      return int(IW);
    }
    tx.rollback();
  }
  return std::nullopt;
}

HS Scheduler::abcAcc(int p, const HS &x, DType wtType) {
  // sched.py abc_acc
  PlaneState &st = plane(p);
  Row rowIn = p == 2 ? E : W, rowOut = p == 2 ? W : E;
  int qabc = (p >= 0 && p < 4) ? geometry().MxmQ[p][1] : (geometry().MxmBase + 1 + 3 * p);
  int qacc = (p >= 0 && p < 4) ? geometry().MxmQ[p][2] : (geometry().MxmBase + 2 + 3 * p);
  int gx = gap(x.h.slices[0], rowIn);
  const bool isFp8 = (wtType == DType::E4M3);
  const char *abcInsn = isFp8 ? "abc.e4m3 " : wtType == DType::I8 ? "abc.i8 " : "abc.f16 ";
  const DType outputType = wtType == DType::I8 ? DType::I32 : DType::F32;
  const char *accInsn = wtType == DType::I8 ? "acc.i32 " : "acc.f32 ";
  const int occ = isFp8 ? 1 : machine().abcOccupancyF16;
  const long earliest = std::max(long(st.iw) + geometry().TIw,
      std::max(long(x.safe), res.notBefore) + geometry().TMem + (geometry().GapMxmIn - gx));

  // Under mxm.fp8_rate >= 2, pair a second e4m3 activation on the higher queue (`qacc`) in the same cycle `st.fp8PairCycle`
  // as the first ABC on `qabc`, reading its product via odd accumulator `1` (microarchitecture.md sec. 6).
  if (isFp8 && machine().fp8Rate >= 2 && st.fp8PairOpen) {
    st.fp8PairOpen = false;
    long A = st.fp8PairCycle;
    long C = A + geometry().TAbc;
    if (earliest <= A && res.qFree(qacc, A) && res.qFree(qacc, C)) {
      Txn tx(*this);
      if (auto sx = readOnto(x.h, rowIn, geometry().GapMxmIn, A, {}, x.safe)) {
        long diag = C + geometry().TAcc - geometry().GapAcc;
        auto s0 = res.findGroup(rowOut, 4, diag, geometry().GapAcc + 1, geometry().MaxMemGap);
        std::optional<std::pair<Home, int>> got;
        if (s0)
          got = writeFrom(outputType, rowOut, geometry().GapAcc, C + geometry().TAcc, *s0);
        if (got) {
          res.qTake(qacc, A);
          res.qTake(qacc, C);
          prog.at(A, qacc, std::string(abcInsn) + rowChar(rowIn) + ":" + std::to_string(*sx));
          prog.at(C, qacc, std::string(accInsn) + rowChar(rowOut) + ":" + std::to_string(*s0) + ", replace, 1");
          stats["fp8_pair"]++;
          stats["abc"]++;
          return {got->first, got->second + lag()};
        }
      }
      tx.rollback();
    }
  }

  if (outOfCappedWords(widthOf(outputType)))
    return {};
  const int maccQ = maccQueueBase() + p;
  long A = capStart(earliest, widthOf(outputType), geometry().TAbc + geometry().TAcc);
  if (isFp8 && machine().fp8Rate >= 2)
    A = std::max(A, long(st.lastAbc) + 1);
  while (true) {
    stats["abc_tries"]++;
    long C = A + geometry().TAbc;
    bool macc = true; // the plane's MACCs are free for the ABC's occupancy
    int badMacc = -1;
    for (int i = 0; i < occ && macc; ++i)
      if (!res.qFree(maccQ, A + i)) {
        macc = false;
        badMacc = i;
      }
    // When fp8_rate >= 2, place the primary ABC's ACC (acc 0) on `qabc` (`C = A + TAbc > A`), leaving `qacc` free at
    // both `A` and `C` so a second e4m3 activation can pair cleanly in the same cycle.
    int primaryAccQ = (isFp8 && machine().fp8Rate >= 2) ? qabc : qacc;
    bool qabcOk = macc && res.qFree(qabc, A);
    bool accOk = qabcOk && res.qFree(primaryAccQ, C);
    if (accOk) {
      Txn tx(*this);
      if (auto sx = readOnto(x.h, rowIn, geometry().GapMxmIn, A, {}, x.safe)) {
        long diag = C + geometry().TAcc - geometry().GapAcc;
        auto s0 = res.findGroup(rowOut, 4, diag, geometry().GapAcc + 1, geometry().MaxMemGap);
        std::optional<std::pair<Home, int>> got;
        if (s0)
          got = writeFrom(outputType, rowOut, geometry().GapAcc, C + geometry().TAcc, *s0);
        if (got) {
          res.qTake(qabc, A);
          res.qTake(primaryAccQ, C);
          for (int i = 0; i < occ; ++i)
            res.qTake(maccQ, A + i);
          prog.at(A, qabc, std::string(abcInsn) + rowChar(rowIn) + ":" + std::to_string(*sx));
          prog.at(C, primaryAccQ,
                  std::string(accInsn) + rowChar(rowOut) + ":" + std::to_string(*s0) + ", replace, 0");
          st.lastAbc = std::max(st.lastAbc, int(A));
          st.fp8PairCycle = A;
          st.fp8PairOpen = isFp8 && (machine().fp8Rate >= 2);
          stats["abc"]++;
          return {got->first, got->second + lag()};
        }
      }
      tx.rollback();
    }
    if (alloc.overflow)
      return {};
    if (capExhausted(A, earliest) || outOfCappedWords(widthOf(outputType)))
      return {};
    if (A > idleFrom(earliest) + 200000) {
      error = "no feasible MXM abc/acc";
      return {};
    }
    if (badMacc >= 0)
      A = std::max(A + 1, res.earliestQ(maccQ, A + badMacc));
    else if (!qabcOk)
      A = std::max(A + 1, res.earliestQ(qabc, A));
    else if (!accOk)
      A = std::max(A + 1, res.earliestQ(primaryAccQ, C) - geometry().TAbc);
    else
      ++A;
  }
}

HS Scheduler::zeroMxmTail(const HS &x, int rows) {
  if (x.h.slices.empty() || rows >= geometry().VL)
    return x;
  // Zero-installed/unused matrix rows can still yield NaN for nonfinite x;
  // previously installed rows can also survive partial plane installs. The L1
  // primitive promises canonical +0 beyond `rows`, regardless of plane history.
  // A prefix permutation needs one small cached map, rather than two full f32
  // constants and three simultaneous VXM inputs. That matters on small SRAM/IQ
  // profiles and preserves all bits in the active result lanes.
  std::vector<int> map(geometry().VL, geometry().VL);
  for (int lane = 0; lane < rows; ++lane)
    map[lane] = lane;
  HS result = permute(x, map);
  release(x);
  stats["mxm_tail_mask"]++;
  return result;
}

HS Scheduler::matvecRes(const std::string &sym, int row, int rows, int col, int cols, const HS &x, DType wtType,
                         bool maskTail) {
  auto [g, base] = block(sym, row, rows, col, cols, wtType);
  std::string key = "res|" + sym + "|" + std::to_string(row) + "|" + std::to_string(rows) + "|" +
                    std::to_string(col) + "|" + std::to_string(cols) + ("|" + std::string(dtypeName(wtType)));
  auto [p, hit] = pickPlane(key);
  if (!hit) {
    int bk = (base >> geometry().BankBit) & 1;
    int rowsPerLw = (wtType == DType::F16) ? 8 : 16;
    std::vector<Words> lw((rows + rowsPerLw - 1) / rowsPerLw);
    for (int j = 0; j < (int)lw.size(); ++j)
      for (int s : g)
        lw[j].push_back({s, base + j, bk});
    if (!install(p, key, lw, 0, wtType)) {
      error = "no install for " + key;
      return {};
    }
  }
  stats["matvec"]++;
  HS result = abcAcc(p, x, wtType);
  if (!error.empty() || alloc.overflow || result.h.slices.empty())
    return {};
  return maskTail ? zeroMxmTail(result, rows) : result;
}

std::vector<HS> Scheduler::replicas(const HS &val, int n, ArrayRef<int> avoid) {
  // sched.py replicas: n homes of an f16 value on distinct slice pairs not in `avoid`; one read, several writes
  std::string key = homeKey(val.h);
  auto ins = copies.try_emplace(key, std::vector<HS>{val});
  std::vector<HS> &lst = ins.first->second;
  auto freeOf = [&] {
    std::vector<HS> f;
    for (const auto &c : lst)
      if (!overlaps(c.h.slices, avoid))
        f.push_back(c);
    return f;
  };
  std::vector<HS> free = freeOf();
  while ((int)free.size() < n) {
    // An install can span the seam. If all the opposite pairs are
    // already used, start at a copy on that side and come back. The
    // intermediate may share a slice (but never a word) with a live row.
    HS source = val;
    auto roomOn = [&](Row side) {
      for (int q = 0; q < geometry().Quads; ++q) {
        auto sl = quadSlices(side, q);
        for (int k = 0; k + val.h.width() <= 4; k += val.h.width()) {
          auto part = ArrayRef<int>(sl).slice(k, val.h.width());
          if (!overlaps(part, avoid) &&
              llvm::none_of(lst, [&](const HS &h) { return overlaps(part, h.h.slices); }))
            return true;
        }
      }
      return false;
    };
    Row origin = hemi(val.h.slices[0]);
    if (geometry().PresentPerHemi < 16 && !roomOn(origin == W ? E : W)) {
      if (!roomOn(origin)) {
        error = "no independent MXM replica pair";
        return {};
      }
      auto copy = llvm::find_if(lst, [&](const HS &h) { return hemi(h.h.slices[0]) != origin; });
      if (copy == lst.end()) {
        source = move(val);
        if (source.h.slices.empty() || alloc.overflow || !error.empty())
          return {};
        lst.push_back(source);
      } else {
        source = *copy;
      }
    }
    const Home &h = source.h;
    Row row = hemi(h.slices[0]) == W ? E : W;
    int g = gap(h.slices[0], row);
    long d = std::max(long(source.safe), res.notBefore);
    std::optional<std::vector<HS>> made;
    while (!made) {
      {
        Txn tx(*this);
        SmallVector<int, 32> used(avoid.begin(), avoid.end());
        for (const auto &c : lst)
          used.append(c.h.slices.begin(), c.h.slices.end());
        std::vector<SmallVector<int, 2>> targets;
        for (int q = 0; q < (allowAllQuads || weightBanks > 1 || imageBanks || geometry().PresentPerHemi < 16
                              ? geometry().Quads : geometry().MapQuad); ++q)
          for (int k = 0; k + h.width() <= 4; k += h.width()) {
            auto qs = quadSlices(row, q);
            SmallVector<int, 2> t(qs.begin() + k, qs.begin() + k + h.width());
            if (!overlaps(t, used))
              targets.push_back(t);
          }
        if (chain || imageBanks) { // quads with room first (first fit from quad 0 would pile the replicas into one quad)
          std::stable_partition(targets.begin(), targets.end(),
                                [&](const auto &t) { return valueRoom(t, d + geometry().TMem); });
        }
        targets.resize(std::min<size_t>(targets.size(), std::max<int>(1, n - (int)free.size())));
        if (targets.empty()) {
          tx.rollback();
          error = "no legal MXM replica slice";
          return {};
        }
        int Gmax = 0;
        for (const auto &t : targets)
          Gmax = std::max(Gmax, gap(t[0], row));
        if (auto s0 = readOnto(h, row, Gmax, d + geometry().TMem + (Gmax - g), {}, source.safe)) {
          bool ok = true;
          std::vector<HS> nw;
          for (const auto &t : targets) {
            long w = d + geometry().TMem + (gap(t[0], row) - g);
            int bank = valueBank(t, w);
            bool fr = true;
            for (int x : t)
              fr &= res.memFree(x, w, 'W', bank);
            if (!fr) {
              ok = false;
              break;
            }
            Home home{SmallVector<int, 4>(t.begin(), t.end()), valueWords(t, w, bank), h.dtype, nextId++};
            for (int k = 0; k < h.width(); ++k) {
              res.memTake(t[k], w, 'W', bank);
              prog.at(w, t[k], "write " + hex(home.addr) + ", " + rowChar(row) + ":" + std::to_string(*s0 + k) + ", 0x0");
            }
            nw.push_back({home, int(w + lag())});
          }
          if (ok) {
            made = std::move(nw);
            break;
          }
        }
        tx.rollback();
      }
      ++d;
    }
    lst.insert(lst.end(), made->begin(), made->end());
    stats["replicate"]++;
    free = freeOf();
  }
  free.resize(n);
  return free;
}

HS Scheduler::matvecDyn(ArrayRef<HS> rows, const HS &x, bool maskTail) {
  // sched.py matvec_dyn: weights from value homes, 8 rows per LW from 16 distinct slices
  const DType type = x.h.dtype;
  const int rowsPerLw = type == DType::I8 ? 16 : 8;
  std::string key = "dyn|" + std::string(dtypeName(type));
  for (const auto &r : rows)
    key += "|" + homeKey(r.h);
  auto [p, hit] = pickPlane(key);
  if (!hit) {
    int lws = (rows.size() + rowsPerLw - 1) / rowsPerLw;
    std::vector<Words> plan;
    int nb = 0;
    for (int j = 0; j < lws; ++j) {
      SmallVector<Home, 8> grp;
      SmallVector<int, 16> avoid;
      for (int r = rowsPerLw * j; r < std::min<int>(rows.size(), rowsPerLw * j + rowsPerLw); ++r) {
        auto replica = replicas(rows[r], 1, avoid);
        if (replica.empty())
          return {};
        HS hs = replica.front();
        avoid.append(hs.h.slices.begin(), hs.h.slices.end());
        nb = std::max(nb, hs.safe);
        grp.push_back(hs.h);
      }
      // rows beyond the matrix are zero (L1: lanes past the rows are +0): replicas of a zero vector
      HS zero = constHome(std::vector<float>(geometry().VL, 0.0f), type);
      while (grp.size() < rowsPerLw) {
        auto replica = replicas(zero, 1, avoid);
        if (replica.empty())
          return {};
        HS hs = replica.front();
        nb = std::max(nb, hs.safe);
        avoid.append(hs.h.slices.begin(), hs.h.slices.end());
        grp.push_back(hs.h);
      }
      Words words;
      for (const auto &h : grp) {
        for (int slice : h.slices)
          words.push_back({slice, h.addr, h.bank()});
      }
      plan.push_back(words);
    }
    if (!install(p, key, plan, nb, type)) {
      error = "no install for a matvec_dyn";
      return {};
    }
  }
  stats["matvec_dyn"]++;
  HS result = abcAcc(p, x, type);
  if (!error.empty() || alloc.overflow || result.h.slices.empty())
    return {};
  return maskTail ? zeroMxmTail(result, rows.size()) : result;
}

HS Scheduler::matvecConst(const void *id, ArrayRef<uint8_t> matrix, int rows, const HS &x, bool maskTail) {
  // The block's words: row 8j + i is word j of slices 2i (low bytes) and 2i + 1 (high bytes) of a 16-slice group, the
  // layout of a resident weight block (runtime.install_image), written by the host as byte preloads.
  const int lanes = geometry().VL, lws = (rows + 7) / 8;
  auto it = constBlocks.find(id);
  if (it == constBlocks.end()) {
    auto [g, base] = allocGroupWords(lws);
    for (int j = 0; j < lws; ++j) {
      Preload pl;
      pl.kind = PreKind::Bytes;
      pl.home.slices.assign(g.begin(), g.end());
      pl.home.addr = base + j;
      pl.home.dtype = DType::F16;
      pl.planes.assign(16, std::vector<uint8_t>(lanes, 0));
      for (int i = 0; i < 8 && 8 * j + i < rows; ++i)
        for (int l = 0; l < lanes; ++l) {
          size_t at = (size_t(8 * j + i) * lanes + l) * 2;
          pl.planes[2 * i][l] = matrix[at];
          pl.planes[2 * i + 1][l] = matrix[at + 1];
        }
      prog.preload.push_back(std::move(pl));
    }
    it = constBlocks.emplace(id, std::make_pair(g, base)).first;
  }
  const auto &[g, base] = it->second;
  std::string key = "const|" + std::to_string(reinterpret_cast<uintptr_t>(id));
  auto [p, hit] = pickPlane(key);
  if (!hit) {
    int bk = (base >> geometry().BankBit) & 1;
    std::vector<Words> lw(lws);
    for (int j = 0; j < lws; ++j)
      for (int s : g)
        lw[j].push_back({s, base + j, bk});
    if (!install(p, key, lw, 0, DType::F16)) {
      error = "no install for a constant matrix";
      return {};
    }
  }
  stats["matvec_const"]++;
  HS result = abcAcc(p, x, DType::F16);
  if (!error.empty() || alloc.overflow || result.h.slices.empty())
    return {};
  return maskTail ? zeroMxmTail(result, rows) : result;
}

HS Scheduler::gatherMatvec(const std::string &sym, int expertArg, int expertRows, int row, int rows, int col, int cols,
                           const HS &x, DType wtType, bool maskTail) {
  int totalRows = 0;
  for (const auto &r : residents)
    if (r.sym == sym)
      totalRows = r.rows;
  if (totalRows <= 0 || expertRows <= 0 || totalRows % expertRows != 0)
    llvm::report_fatal_error("tspc-sched: gather_matvec resident shape mismatch for " + llvm::Twine(sym));
  int Eexperts = totalRows / expertRows;
  int rowsPerLw = (wtType == DType::F16) ? 8 : 16;
  int lws = (rows + rowsPerLw - 1) / rowsPerLw;
  std::string blkKey = "gmat|" + sym + "|" + std::to_string(expertRows) + "|" + std::to_string(row) + "|" +
                       std::to_string(rows) + "|" + std::to_string(col) + "|" + std::to_string(cols) +
                       ("|" + std::string(dtypeName(wtType)));
  SmallVector<int, 16> g;
  int base = 0;
  auto bit = blocks.find(blkKey);
  if (bit != blocks.end()) {
    g = bit->second.first;
    base = bit->second.second;
  } else {
    auto allocated = allocGatherGroupWords(Eexperts * lws);
    if (!error.empty() || allocated.first.size() < 16)
      return {};
    g = allocated.first;
    base = allocated.second;
    blocks[blkKey] = {g, base};
    for (int e = 0; e < Eexperts; ++e) {
      Preload p;
      p.kind = PreKind::Block;
      p.sym = sym;
      p.row = e * expertRows + row;
      p.rows = rows;
      p.col = col;
      p.cols = cols;
      p.group = g;
      p.base = base + e * lws;
      p.blockDtype = wtType;
      prog.preload.push_back(std::move(p));
    }
  }
  if (alloc.overflow)
    return {};

  std::string key = blkKey + "|arg" + std::to_string(expertArg);
  auto [p, hit] = pickPlane(key);
  if (!hit) {
    struct ScopedReuseGuard {
      bool &flag, saved;
      explicit ScopedReuseGuard(bool &f) : flag(f), saved(f) { flag = true; }
      ~ScopedReuseGuard() { flag = saved; }
    };
    ScopedReuseGuard reuseGuard(reuse);
    Row rowIn = p == 2 ? E : W;
    Row wantHemi = rowIn == E ? W : E;
    int forceRow = wantHemi == E ? 0 : 1;
    std::vector<Words> lw(lws);
    int nb = 0;
    SmallVector<HS, 64> planeHomes;
    const std::pair<char, int> combos[4] = {{'W', 1}, {'R', 0}, {'R', 1}, {'W', 0}};
    struct AllowAllQuadsGuard {
      bool &flag, saved;
      AllowAllQuadsGuard(bool &f, bool enable) : flag(f), saved(f) { flag |= enable; }
      ~AllowAllQuadsGuard() { flag = saved; }
    };
    for (int j = 0; j < lws; ++j) {
      std::optional<Home> mapH[2];
      auto mapForHemi = [&](Row h) -> const Home & {
        if (!mapH[h]) {
          auto mapSlices = quadSlices(h, geometry().Quads - 1);
          int msl = mapSlices[j % int(mapSlices.size())];
          mapH[h] = Home{{msl}, alloc.words({msl}, 1, 1), DType::U8};
          if (!alloc.overflow)
            runtime.push_back({"gmap", sym, j, 0, 0, *mapH[h], base + j, lws, expertArg, Eexperts});
        }
        return *mapH[h];
      };
      SmallVector<int, 16> usedPlaneSlices;
      for (int idx = 0; idx < 16; ++idx) {
        int s = g[idx];
        Row sHemi = hemi(s);
        Row gatherRow = sHemi == W ? E : W;
        const Home &curMap = mapForHemi(sHemi);
        if (alloc.overflow)
          return {};
        int msl = curMap.slices[0];
        int gSlice = gap(s, gatherRow);
        int gMap = gap(msl, gatherRow);
        long t0 = std::max(res.notBefore, res.notBefore + geometry().TMem + (gSlice - gMap));
        SmallVector<HS, 16> parts;
        long t = t0;
        for (int k = 0; k < 16; ++k) {
          while (true) {
            if (alloc.overflow)
              return {};
            if (t - t0 > 200000) {
              error = "no feasible gather in gather_matvec";
              return {};
            }
            Txn tx(*this);
            bool ok = true;
            for (auto [pt, bk] : combos)
              ok &= res.memFree(s, t, pt, bk);
            std::optional<int> sd;
            if (ok)
              sd = res.findGroup(gatherRow, 1, t + geometry().TMem - gSlice, gSlice + 1, geometry().MaxMemGap);
            std::optional<int> sm;
            if (sd)
              sm = readPlane(curMap, 0, gatherRow, gSlice, t);
            std::optional<std::pair<Home, int>> got;
            if (sm)
              got = writeFrom(DType::U8, gatherRow, gSlice, t + geometry().TMem, *sd);
            if (got) {
              res.memTake(s, t, 'W', 1);
              res.memTake(s, t, 'R', 1);
              prog.at(t, s, "gather " + std::string(1, rowChar(gatherRow)) + ":" + std::to_string(*sd) + ", " +
                                rowChar(gatherRow) + ":" + std::to_string(*sm) + ", " + hex(k) + ", 0x0");
              stats["gather"]++;
              parts.push_back({got->first, got->second + lag()});
              ++t;
              break;
            }
            tx.rollback();
            ++t;
          }
        }
        while (parts.size() > 1) {
          SmallVector<HS, 16> nxt;
          bool finalMerge = (parts.size() == 2);
          for (size_t i = 0; i < parts.size(); i += 2) {
            AllowAllQuadsGuard guard(allowAllQuads, finalMerge);
            HS m = finalMerge ? vxm({parts[i], parts[i + 1]}, DType::U8, "or.u8", usedPlaneSlices, forceRow)
                              : vxm({parts[i], parts[i + 1]}, DType::U8, "or.u8");
            if (!error.empty() || alloc.overflow || m.h.slices.empty())
              return {};
            release(parts[i]);
            release(parts[i + 1]);
            nxt.push_back(std::move(m));
          }
          parts = std::move(nxt);
        }
        HS planeH = parts[0];
        if (planeH.h.slices.empty())
          return {};
        lw[j].push_back({planeH.h.slices[0], planeH.h.addr, planeH.h.bank()});
        nb = std::max(nb, planeH.safe);
        usedPlaneSlices.push_back(planeH.h.slices[0]);
        planeHomes.push_back(planeH);
      }
    }
    if (!install(p, key, lw, nb, wtType)) {
      error = "no install for gather_matvec";
      return {};
    }
    for (const auto &ph : planeHomes)
      release(ph);
  }
  stats["gather_matvec"]++;
  HS result = abcAcc(p, x, wtType);
  if (!error.empty() || alloc.overflow || result.h.slices.empty())
    return {};
  return maskTail ? zeroMxmTail(result, rows) : result;
}

// ---- SXM
std::optional<int> Scheduler::readPlane(const Home &h, int k, Row row, int arriveGap, long arriveCycle,
                                        long notBefore) {
  int s = h.slices[k];
  int g = gap(s, row);
  long d = arriveCycle - geometry().TMem - (arriveGap - g);
  int bank = h.bank();
  if (g >= arriveGap || d < std::max(0L, notBefore) || !res.memFree(s, d, 'R', bank))
    return std::nullopt;
  long diag = d + geometry().TMem - g;
  auto st = res.findGroup(row, 1, diag, g + 1, arriveGap);
  if (!st)
    return std::nullopt;
  res.memTake(s, d, 'R', bank);
  res.streamTake(row, *st, diag, g + 1, arriveGap);
  prog.at(d, s, "read " + hex(h.addr) + ", " + rowChar(row) + ":" + std::to_string(*st) + ", 0x0");
  notePatch(h, s, d);
  noteRead(s, h.addr, d);
  return st;
}

std::optional<HS> Scheduler::storePlanes(DType dt, Row row, ArrayRef<Wave> waves, bool allowOverflow) {
  int width = widthOf(dt);
  int srcGap = 0;
  for (const auto &w : waves)
    srcGap = std::max(srcGap, w.gap);
  auto tryOrder = [&](ArrayRef<std::pair<Row, int>> order, int tier, bool enforceCap, bool checkRoom) -> std::optional<HS> {
    for (auto [h, q] : order) {
      auto sl = quadSlices(h, q);
      sl.resize(width);
      int g = gap(sl[0], row);
      bool skip = false;
      for (const auto &w : waves)
        skip |= g <= w.gap;
      if (skip)
        continue;
      SmallVector<long, 4> ws;
      for (const auto &w : waves)
        ws.push_back(w.cycle + (g - w.gap));
      long firstW = *std::min_element(ws.begin(), ws.end());
      bool freeHere = hasFreeWord(sl, firstW);
      if (enforceCap && !freeHere && alloc.valueSlotsUsed >= alloc.valueWordCap)
        continue;
      if (tier == 0 && !freeHere)
        continue;
      if (tier == 1) {
        bool quadClean = llvm::all_of(sl, [&](int s) {
          return alloc.next(s, 0) == 0 && alloc.next(s, 1) == geometry().ValueBase;
        });
        if (!quadClean)
          continue;
      }
      if (checkRoom && !valueRoom(sl, firstW))
        continue; // nearest-first would pile every SXM result into one quad: leave a nearly full one
      int bank = valueBank(sl, firstW);
      bool ok = true;
      for (int k = 0; k < width && ok; ++k)
        ok = res.memFree(sl[k], ws[k], 'W', bank);
      for (size_t k = 0; k < waves.size() && ok; ++k)
        ok = res.streamFree(row, waves[k].stream, waves[k].cycle - waves[k].gap, waves[k].gap + 1, g);
      if (!ok)
        continue;
      Home home{sl, valueWords(sl, firstW, bank), dt, nextId++};
      long mx = 0;
      for (size_t k = 0; k < waves.size(); ++k) {
        const Wave &w = waves[k];
        res.memTake(sl[k], ws[k], 'W', bank);
        res.streamTake(row, w.stream, w.cycle - w.gap, w.gap + 1, g);
        prog.at(ws[k], sl[k], "write " + hex(home.addr) + ", " + rowChar(row) + ":" + std::to_string(w.stream) + ", 0x0");
        mx = std::max(mx, ws[k]);
      }
      return HS{home, int(mx + lag())};
    }
    return std::nullopt;
  };
  if (alloc.valueWordCap > 0) {
    auto order = quadOrder(row, srcGap);
    for (int tier : {0, 1, 2}) {
      if (auto got = tryOrder(order, tier, /*enforceCap=*/true, /*checkRoom=*/false))
        return got;
    }
    return std::nullopt;
  }
  for (int pass = 0; pass < (allowOverflow ? 2 : 1); ++pass) {
    auto order = quadOrder(row, srcGap);
    if (pass == 0 && reuse && !freeWords.empty()) {
      if (auto got = tryOrder(order, /*tier=*/0, /*enforceCap=*/false, /*checkRoom=*/false))
        return got;
    }
    if (auto got = tryOrder(order, -1, /*enforceCap=*/false, /*checkRoom=*/(pass == 0 && (chain || imageBanks))))
      return got;
  }
  return std::nullopt;
}

std::pair<int, int> Scheduler::mapReady(Row side, ArrayRef<int> entries, bool wide) {
  // sched.py map_ready: load a map into the SXM of `side` once
  std::string key(1, rowChar(side));
  for (int e : entries)
    key += "," + std::to_string(e);
  auto it = maps.find(key);
  if (it != maps.end())
    return it->second;
  int mid = mapIds[side]++;
  if (mid >= 16)
    llvm::report_fatal_error("tspc-sched: 16 maps per SXM");
  Home lo = alloc.home(DType::F16, 0); // two words: low bytes, high bits
  Preload pl;
  pl.kind = PreKind::Bytes;
  pl.home = lo;
  pl.planes.resize(2);
  for (int e : entries) {
    pl.planes[0].push_back(uint16_t(e) & 0xFF);
    pl.planes[1].push_back(uint16_t(e) >> 8);
  }
  prog.preload.push_back(std::move(pl));
  int queue = wide ? geometry().PrmQ[side] : geometry().DstQ[side][0];
  int station = wide ? geometry().GapTurnIn : geometry().GapDst;
  for (long c = res.earliestQ(queue, std::max(60L, res.notBefore + geometry().TMem + station - geometry().MinMemGap));;
       c = res.earliestQ(queue, c + 1)) {
    Txn tx(*this);
    SmallVector<std::optional<int>, 2> sts;
    for (int k = 0; k < (wide ? 2 : 1); ++k)
      sts.push_back(readPlane(lo, k, side, station, c));
    if (llvm::all_of(sts, [](auto &x) { return x.has_value(); })) {
      res.qTake(queue, c);
      std::string sd(1, rowChar(side));
      if (wide)
        prog.at(c, queue, "loadmapwide " + hex(mid) + ", " + sd + ":" + std::to_string(*sts[0]) + ", " + sd + ":" +
                              std::to_string(*sts[1]));
      else
        prog.at(c, queue, "loadmap " + hex(mid) + ", " + sd + ":" + std::to_string(*sts[0]));
      maps[key] = {mid, int(c + (wide ? machine().sxmMapReady : 1))};
      return maps[key];
    }
    tx.rollback();
  }
}

HS Scheduler::turn(const HS &x, bool isPermute, int shiftBy, ArrayRef<int> map) {
  if (alloc.overflow || x.h.slices.empty())
    return {};
  // sched.py turn: plane k read at gap 40 of the input row, written at gap 4 of the other row 20 cycles later
  int width = x.h.width();
  // the prototype started 40 gaps after the read; v1 starts where the nearest plane could first reach the station
  long c0 = std::max(long(x.safe), res.notBefore) + geometry().TMem + (chain ? 1 : geometry().GapTurnIn);
  c0 = capStart(c0, width, (isPermute ? geometry().TSxmCross : geometry().TShift) + width);
  const long first = c0;
  const char *unit = isPermute ? "prm" : "shf";
  std::optional<std::pair<int, int>> sideMap[2];
  // The first cycle from c on at which the queues of this side and all read ports of x are free. A failed attempt
  // rolls its reservations back, so the answer stays valid until the search passes it.
  long open[2] = {-1, -1};
  auto firstOpen = [&](Row side, ArrayRef<int> qs, long c) {
    const int bank = x.h.bank(), arrive = geometry().GapTurnIn;
    for (long before = -1; before != c;) {
      before = c;
      c = std::max(c, res.notBefore);
      for (;; c = (c | 63) + 1) { // all queues at once
        uint64_t all = ~0ull << (c & 63);
        for (int k = 0; k < width && all; ++k) {
          const int q = qs[k % qs.size()], step = k / int(qs.size());
          uint64_t open = res.openQ(q, c >> 6) >> step;
          if (step)
            open |= res.openQ(q, (c >> 6) + 1) << (64 - step);
          all &= open;
        }
        if (all) {
          c = (c & ~63L) + llvm::countr_zero(all);
          break;
        }
      }
      for (int k = 0; k < width; ++k) {
        const long step = k / long(qs.size()), g = gap(x.h.slices[k], side);
        if (g >= arrive)
          return LONG_MAX;
        const long lead = geometry().TMem + arrive - g;
        c = std::max(c, res.earliestMem(x.h.slices[k], std::max(c + step - lead, long(x.safe)), 'R', bank) + lead - step);
      }
    }
    return c;
  };
  while (true) {
    std::array<Row, 2> sideOrder = (imageBanks && (rowRr & 1)) ? std::array<Row, 2>{W, E} : std::array<Row, 2>{E, W};
    bool overflowOk = !imageBanks || c0 >= first + 1000 || !hasAnyValueRoom(width, -1, {});
    long nextC = LONG_MAX;
    for (Row side : sideOrder) {
      Row other = side == E ? W : E;
      SmallVector<int, 2> qs;
      if (isPermute)
        qs = {geometry().PrmQ[side]};
      else
        qs = {geometry().ShfQ[side][0], geometry().ShfQ[side][1]};
      int mid = 0, ready = 0;
      if (isPermute) {
        if (!sideMap[side])
          sideMap[side] = mapReady(side, map, true);
        std::tie(mid, ready) = *sideMap[side];
      }
      if (c0 < ready) {
        nextC = std::min(nextC, long(ready));
        continue;
      }
      if (open[side] < c0)
        open[side] = firstOpen(side, qs, c0);
      if (open[side] > c0) {
        nextC = std::min(nextC, open[side]);
        continue;
      }
      Txn tx(*this);
      SmallVector<Wave, 4> waves;
      SmallVector<std::tuple<int, long, std::string>, 4> used;
      bool ok = true;
      bool qFailedOnly = false;
      for (int k = 0; k < width; ++k) {
        long c = c0 + k / (int)qs.size();
        int q = qs[k % qs.size()];
        if (!res.qFree(q, c)) {
          nextC = std::min(nextC, res.earliestQ(q, c) - k / (int)qs.size());
          qFailedOnly = true;
          ok = false;
          break;
        }
        auto st = readPlane(x.h, k, side, geometry().GapTurnIn, c, x.safe);
        if (!st) {
          ok = false;
          break;
        }
        const int td = isPermute ? geometry().TSxmCross : geometry().TShift; // the turn's d_func (permute and shift may differ)
        long diag = c + td - geometry().GapTurnOut;
        SmallVector<int, 4> taken;
        for (const auto &w : waves)
          if (w.cycle - w.gap == diag)
            taken.push_back(w.stream);
        auto so = res.findGroup(other, 1, diag, geometry().GapTurnOut + 1, geometry().MaxMemGap, taken);
        if (!so) {
          ok = false;
          break;
        }
        waves.push_back({*so, geometry().GapTurnOut, c + td});
        std::string src = std::string(1, rowChar(side)) + ":" + std::to_string(*st);
        std::string dst = std::string(1, rowChar(other)) + ":" + std::to_string(*so);
        std::string text;
        if (isPermute)
          text = "permute " + src + ", " + hex(mid) + ", " + dst;
        else
          text = "shift " + src + ", " + (shiftBy >= 0 ? "up" : "down") + ", " + hex(std::abs(shiftBy)) + ", " + dst;
        used.push_back({q, c, text});
      }
      if (ok) {
        if (auto got = storePlanes(x.h.dtype, other, waves, overflowOk)) {
          if (imageBanks)
            ++rowRr;
          for (auto &[q, c, text] : used) {
            res.qTake(q, c);
            prog.at(c, q, text);
          }
          stats[unit]++;
          return *got;
        }
      }
      if (!qFailedOnly)
        nextC = c0 + 1;
      tx.rollback();
    }
    c0 = (nextC < LONG_MAX) ? std::max(c0 + 1, nextC) : (c0 + 1);
    if (capExhausted(c0, first) || outOfCappedWords(width))
      return {};
    if (c0 > idleFrom(first) + 100000)
      llvm::report_fatal_error("tspc-sched: no feasible SXM turn");
  }
}

HS Scheduler::shift(const HS &x, int n) { return turn(x, false, n, {}); }
HS Scheduler::permute(const HS &x, ArrayRef<int> map) { return turn(x, true, 0, map); }

HS Scheduler::distributeFirst(const HS &x) {
  if (alloc.overflow || x.h.slices.empty())
    return {};
  // sched.py distribute_first: distribute (all-zero map, gap 39, same row) chained into a zero shift (gap 40)
  int width = x.h.width();
  // the prototype started 40 gaps after the read; v1 starts where the nearest plane could first reach the station
  long c0 = std::max(long(x.safe), res.notBefore) + geometry().TMem + (chain ? 1 : geometry().GapTurnIn);
  c0 = capStart(c0, width, geometry().TSxm + 1 + geometry().TShift + width);
  const long first = c0;
  std::vector<int> zeros(geometry().VL, 0);
  std::optional<std::pair<int, int>> sideMap[2];
  while (true) {
    std::array<Row, 2> sideOrder = (imageBanks && (rowRr & 1)) ? std::array<Row, 2>{W, E} : std::array<Row, 2>{E, W};
    bool overflowOk = !imageBanks || c0 >= first + 1000 || !hasAnyValueRoom(width, -1, {});
    long nextC = LONG_MAX;
    for (Row side : sideOrder) {
      Row other = side == E ? W : E;
      if (!sideMap[side])
        sideMap[side] = mapReady(side, zeros, false);
      auto [mid, ready] = *sideMap[side];
      if (c0 < ready) {
        nextC = std::min(nextC, long(ready));
        continue;
      }
      Txn tx(*this);
      SmallVector<Wave, 4> waves;
      SmallVector<std::tuple<int, long, std::string>, 8> used;
      bool ok = true;
      bool qFailedOnly = false;
      for (int k = 0; k < width; ++k) {
        long t = c0 + k / 2;
        int qd = geometry().DstQ[side][k % 4], qs = geometry().ShfQ[side][k % 2];
        long ts = t + geometry().TSxm + 1; // the distribute's result reaches the turn station (gap 40) at t + 6
        if (!res.qFree(qd, t)) {
          nextC = std::min(nextC, res.earliestQ(qd, t) - (k / 2));
          qFailedOnly = true;
          ok = false;
          break;
        }
        if (!res.qFree(qs, ts)) {
          nextC = std::min(nextC, res.earliestQ(qs, ts) - (k / 2 + geometry().TSxm + 1));
          qFailedOnly = true;
          ok = false;
          break;
        }
        auto st = readPlane(x.h, k, side, geometry().GapDst, t, x.safe);
        if (!st) {
          ok = false;
          break;
        }
        long dd = t + geometry().TSxm - geometry().GapDst;
        auto sm = res.findGroup(side, 1, dd, geometry().GapTurnIn, geometry().GapTurnIn);
        long diag = ts + geometry().TShift - geometry().GapTurnOut;
        SmallVector<int, 4> taken;
        for (const auto &w : waves)
          if (w.cycle - w.gap == diag)
            taken.push_back(w.stream);
        auto so = res.findGroup(other, 1, diag, geometry().GapTurnOut + 1, geometry().MaxMemGap, taken);
        if (!sm || !so) {
          ok = false;
          break;
        }
        res.streamTake(side, *sm, dd, geometry().GapTurnIn, geometry().GapTurnIn);
        waves.push_back({*so, geometry().GapTurnOut, ts + geometry().TShift});
        std::string sd(1, rowChar(side)), od(1, rowChar(other));
        used.push_back({qd, t, "distribute " + sd + ":" + std::to_string(*st) + ", " + hex(mid) + ", " + sd + ":" +
                                   std::to_string(*sm)});
        used.push_back({qs, ts, "shift " + sd + ":" + std::to_string(*sm) + ", up, 0x0, " + od + ":" +
                                    std::to_string(*so)});
      }
      if (ok) {
        if (auto got = storePlanes(x.h.dtype, other, waves, overflowOk)) {
          if (imageBanks)
            ++rowRr;
          for (auto &[q, c, text] : used) {
            res.qTake(q, c);
            prog.at(c, q, text);
          }
          stats["dst"]++;
          return *got;
        }
      }
      if (!qFailedOnly)
        nextC = c0 + 1;
      tx.rollback();
    }
    c0 = (nextC < LONG_MAX) ? std::max(c0 + 1, nextC) : (c0 + 1);
    if (capExhausted(c0, first) || outOfCappedWords(width))
      return {};
    if (c0 > idleFrom(first) + 100000)
      llvm::report_fatal_error("tspc-sched: no feasible distribute");
  }
}

HS Scheduler::bcastTail(const HS &x, ArrayRef<int> map) {
  if (alloc.overflow || x.h.slices.empty())
    return {};
  // Plane k, from SRAM on row `side`:
  //   distribute (gap 39) -> its result at gap 40 of the same row -> permute (gap 40) -> row `other` from gap 4
  //   -> up that row to gap 39 -> distribute -> gap 40 -> zero shift -> row `side` from gap 4 -> SRAM.
  // The permute takes one plane a cycle, so the planes leave SRAM a cycle apart; both distributes and the shift
  // then fall at fixed offsets from the permute.
  int width = x.h.width();
  std::vector<int> zeros(geometry().VL, 0);
  long c0 = std::max(long(x.safe), res.notBefore) + geometry().TMem + 1;
  c0 = capStart(c0, width, 2 * (geometry().TSxm + 1) + geometry().TSxmCross + geometry().GapDst - geometry().GapTurnOut +
                               geometry().TShift + width);
  const long first = c0;
  std::optional<std::tuple<int, int, int, int>> sideMaps[2];
  while (true) {
    std::array<Row, 2> sideOrder = (imageBanks && (rowRr & 1)) ? std::array<Row, 2>{W, E} : std::array<Row, 2>{E, W};
    bool overflowOk = !imageBanks || c0 >= first + 1000 || !hasAnyValueRoom(width, -1, {});
    long nextC = LONG_MAX;
    for (Row side : sideOrder) {
      Row other = side == E ? W : E;
      if (!sideMaps[side]) {
        auto [m1, r1] = mapReady(side, zeros, false);
        auto [mp, r2] = mapReady(side, map, true);
        auto [m2, r3] = mapReady(other, zeros, false);
        sideMaps[side] = {m1, mp, m2, std::max({r1, r2, r3})};
      }
      auto [d1, pm, d2, maxReady] = *sideMaps[side];
      if (c0 < maxReady) {
        nextC = std::min(nextC, long(maxReady));
        continue;
      }
      Txn tx(*this);
      SmallVector<Wave, 4> waves;
      SmallVector<std::tuple<int, long, std::string>, 16> used;
      std::string sd(1, rowChar(side)), od(1, rowChar(other));
      bool ok = true;
      bool qFailedOnly = false;
      for (int k = 0; k < width && ok; ++k) {
        long t1 = c0 + k;                         // first distribute
        long tp = t1 + geometry().TSxm + 1;                  // permute: the distribute's result is at gap 40
        long t2 = tp + geometry().TSxmCross + (geometry().GapDst - geometry().GapTurnOut); // second distribute: the permute's result reaches gap 39
        long ts = t2 + geometry().TSxm + 1;                  // zero shift
        int q1 = geometry().DstQ[side][k % 4], qp = geometry().PrmQ[side], q2 = geometry().DstQ[other][k % 4], qs = geometry().ShfQ[other][k % 2];
        if (!res.qFree(q1, t1)) {
          nextC = std::min(nextC, res.earliestQ(q1, t1) - (t1 - c0));
          qFailedOnly = true;
          ok = false;
          break;
        }
        if (!res.qFree(qp, tp)) {
          nextC = std::min(nextC, res.earliestQ(qp, tp) - (tp - c0));
          qFailedOnly = true;
          ok = false;
          break;
        }
        if (!res.qFree(q2, t2)) {
          nextC = std::min(nextC, res.earliestQ(q2, t2) - (t2 - c0));
          qFailedOnly = true;
          ok = false;
          break;
        }
        if (!res.qFree(qs, ts)) {
          nextC = std::min(nextC, res.earliestQ(qs, ts) - (ts - c0));
          qFailedOnly = true;
          ok = false;
          break;
        }
        auto st = readPlane(x.h, k, side, geometry().GapDst, t1, x.safe);
        if (!st) {
          ok = false;
          break;
        }
        long dd1 = t1 + geometry().TSxm - geometry().GapDst, dp = tp + geometry().TSxmCross - geometry().GapTurnOut, dd2 = t2 + geometry().TSxm - geometry().GapDst,
             ds = ts + geometry().TShift - geometry().GapTurnOut;
        auto m1 = res.findGroup(side, 1, dd1, geometry().GapTurnIn, geometry().GapTurnIn);
        if (m1)
          res.streamTake(side, *m1, dd1, geometry().GapTurnIn, geometry().GapTurnIn);
        auto po = m1 ? res.findGroup(other, 1, dp, geometry().GapTurnOut + 1, geometry().GapDst) : std::nullopt;
        if (po)
          res.streamTake(other, *po, dp, geometry().GapTurnOut + 1, geometry().GapDst);
        auto m2 = po ? res.findGroup(other, 1, dd2, geometry().GapTurnIn, geometry().GapTurnIn) : std::nullopt;
        if (m2)
          res.streamTake(other, *m2, dd2, geometry().GapTurnIn, geometry().GapTurnIn);
        SmallVector<int, 4> taken;
        for (const auto &w : waves)
          if (w.cycle - w.gap == ds)
            taken.push_back(w.stream);
        auto so = m2 ? res.findGroup(side, 1, ds, geometry().GapTurnOut + 1, geometry().MaxMemGap, taken) : std::nullopt;
        if (!so) {
          ok = false;
          break;
        }
        waves.push_back({*so, geometry().GapTurnOut, ts + geometry().TShift});
        used.push_back({q1, t1, "distribute " + sd + ":" + std::to_string(*st) + ", " + hex(d1) + ", " + sd + ":" +
                                    std::to_string(*m1)});
        used.push_back({qp, tp, "permute " + sd + ":" + std::to_string(*m1) + ", " + hex(pm) + ", " + od + ":" +
                                    std::to_string(*po)});
        used.push_back({q2, t2, "distribute " + od + ":" + std::to_string(*po) + ", " + hex(d2) + ", " + od + ":" +
                                    std::to_string(*m2)});
        used.push_back({qs, ts, "shift " + od + ":" + std::to_string(*m2) + ", up, 0x0, " + sd + ":" + std::to_string(*so)});
      }
      if (ok) {
        if (auto got = storePlanes(x.h.dtype, side, waves, overflowOk)) {
          if (imageBanks)
            ++rowRr;
          for (auto &[q, c, text] : used) {
            res.qTake(q, c);
            prog.at(c, q, text);
          }
          stats["dst"] += 2;
          stats["prm"]++;
          return *got;
        }
      }
      if (!qFailedOnly)
        nextC = c0 + 1;
      tx.rollback();
    }
    c0 = (nextC < LONG_MAX) ? std::max(c0 + 1, nextC) : (c0 + 1);
    if (capExhausted(c0, first) || outOfCappedWords(width))
      return {};
    if (c0 > idleFrom(first) + 100000)
      llvm::report_fatal_error("tspc-sched: no feasible broadcast");
  }
}

HS Scheduler::constHome(ArrayRef<float> vals, DType dt) {
  std::vector<uint8_t> bytes;
  if (dt == DType::I8 || dt == DType::U8) {
    for (float value : vals)
      bytes.push_back(static_cast<uint8_t>(static_cast<int>(value)));
  } else if (dt == DType::I32) {
    for (float value : vals) {
      uint32_t bits = static_cast<uint32_t>(static_cast<int32_t>(value));
      for (int plane = 0; plane < 4; ++plane) bytes.push_back((bits >> (plane * 8)) & 0xff);
    }
  } else {
    bytes = dt == DType::F32 ? f32Bytes(vals) : f16Bytes(vals);
  }
  std::string key = std::string(dtypeName(dt)) + "|" + llvm::toHex(bytes);
  auto it = consts.find(key);
  if (it != consts.end())
    return it->second;
  Home h = preloadVec(PreKind::Const, dt);
  prog.preload.back().payload = std::move(bytes);
  consts[key] = {h, 0};
  return consts[key];
}

HS Scheduler::reduceBcast(llvm::StringRef kindIn, const HS &x) {
  // sched.py reduce_bcast: the fixed sequence of tile_ref.reduce_bcast, in primitive templates. "maxx": the max over
  // the live lanes only (the lanes the permute fills with zeros are set to -inf before the second fold)
  bool exact = kindIn == "maxx";
  llvm::StringRef kind = exact ? "max" : kindIn;
  std::string op = kind == "add" ? "add.f32" : "max.f32";
  std::string red = ("reduce." + kind + ".f32").str();
  std::vector<int> m1(geometry().VL), spread(geometry().VL, geometry().VL);
  for (int l = 0; l < geometry().VL; ++l)
    m1[l] = l < geometry().VL / 16 ? l * 16 : geometry().VL;
  for (int g = 0; g < geometry().VL / 16; ++g)
    spread[16 * g] = g;
  HS p = vxm({x}, DType::F32, red);
  if (geometry().VL == 16) { // one superlane: its fold is the total (tile_ref.reduce_bcast)
    HS out = distributeFirst(p);
    release(p);
    return out;
  }
  if (geometry().VL > 32 * 16) {
    int count = geometry().VL / 16;
    while (count > 1) {
      std::vector<int> compMap(geometry().VL, geometry().VL);
      for (int i = 0; i < count; ++i)
        compMap[i] = i * 16;
      HS q = permute(p, compMap);
      release(p);
      if (kind == "max") {
        std::vector<float> live(geometry().VL, 0.0f), ninf(geometry().VL, -INFINITY);
        for (int i = 0; i < count; ++i)
          live[i] = 1.0f;
        HS qNext = vxm({q, constHome(ninf, DType::F32), constHome(live, DType::F32)}, DType::F32, "select.f32");
        release(q);
        q = qNext;
      }
      p = vxm({q}, DType::F32, red);
      release(q);
      count = (count + 15) / 16;
    }
    std::vector<int> bcast0(geometry().VL, geometry().VL);
    for (int g = 0; g < geometry().VL / 16; ++g)
      bcast0[16 * g] = 0;
    HS w = permute(p, bcast0);
    release(p);
    HS out = distributeFirst(w);
    release(w);
    return out;
  }
  HS q = permute(p, m1);
  release(p);
  if (exact) {
    std::vector<float> live(geometry().VL, 0.0f), ninf(geometry().VL, -INFINITY);
    for (int l = 0; l < geometry().VL / 16; ++l)
      live[l] = 1.0f;
    HS qNext = vxm({q, constHome(ninf, DType::F32), constHome(live, DType::F32)}, DType::F32, "select.f32");
    release(q);
    q = qNext;
  }
  HS r = vxm({q}, DType::F32, red);
  release(q);
  HS rs = shift(r, -16);
  HS lo = vxm({r, rs}, DType::F32, op);
  release(rs);
  HS rh = shift(r, 16);
  HS hi = vxm({r, rh}, DType::F32, op);
  release(r);
  release(rh);
  std::vector<float> e0(geometry().VL, 0.0f), e16(geometry().VL, 0.0f), z(geometry().VL, 0.0f);
  e0[0] = 1.0f;
  e16[16] = 1.0f;
  HS m0 = constHome(e0, DType::F32);
  if (chain) {
    // only lanes 0 and 16 of t reach the result (the permute takes lanes 0..19 of u, distributed from lanes 0
    // and 16), so t = lane 0 of lo, lane 16 of hi needs one select; then the tail on streams
    HS t = vxm({lo, hi, m0}, DType::F32, "select.f32");
    release(lo);
    release(hi);
    HS out = bcastTail(t, spread);
    release(t);
    return out;
  }
  HS m16 = constHome(e16, DType::F32);
  HS zero = constHome(z, DType::F32);
  HS inner = vxm({hi, zero, m16}, DType::F32, "select.f32");
  release(hi);
  HS t = vxm({lo, inner, m0}, DType::F32, "select.f32");
  release(lo);
  release(inner);
  HS u = distributeFirst(t);
  release(t);
  HS w = permute(u, spread);
  release(u);
  HS out = distributeFirst(w);
  release(w);
  return out;
}

// ---- KV pools
Pool *Scheduler::pool(llvm::StringRef sym) {
  for (auto &p : pools)
    if (p.sym == sym)
      return &p;
  return nullptr;
}

size_t Scheduler::runtimeMap(const std::string &kind, const std::string &sym, int chunk, int lane, Row h, int k) {
  // sched.py runtime_map: a one-word map the host writes before each step, in slice k of the map quad
  int sl = quadSlices(h, geometry().Quads - 1 - (k / 4) % 2)[k % 4];
  Home home{{sl}, 0, DType::U8};
  home.addr = alloc.words({sl}, 1, 1);
  runtime.push_back({kind, sym, chunk, lane, 0, home});
  return runtime.size() - 1;
}

void Scheduler::poolSetup() {
  // sched.py pool_setup: layouts by use (value layout for loads, install layout for matvecs)
  int gi = 0, khv = 0;
  for (auto &P : pools) {
    int chunks = (P.cols + geometry().VL - 1) / geometry().VL;
    bool isKh = P.sym.find("__kh") != std::string::npos;
    for (int k = 0; k < chunks; ++k) {
      if (P.load || (P.write && !P.matvec)) {
        Row h;
        int q, off = 0;
        if (isKh) {
          int slotIdx = khv++;
          h = slotIdx % 2 == 0 ? W : E;
          int pIdx = slotIdx / 2;
          q = geometry().MapQuad - 1 - (pIdx % std::max(1, geometry().MapQuad));
          off = ((pIdx / std::max(1, geometry().MapQuad)) % 2) * 2;
        } else {
          h = k % 2 == 0 ? W : E;
          q = geometry().MapQuad - 1 - (k / 2) % std::min(4, geometry().MapQuad);
        }
        auto qs = quadSlices(h, q);
        PoolV v;
        v.pair = {qs[off], qs[off + 1]};
        v.base = alloc.words(v.pair, P.rows, 1);
        v.sink = alloc.words(v.pair, 1, 1);
        v.map = runtimeMap("vmap", P.sym, k, 0, h == W ? E : W, 0);
        P.v[k] = v;
      }
      if (P.matvec) {
        PoolK kk;
        kk.group = weightGroup(gi++);
        for (int b = 0; b < P.rows; b += geometry().BlockRows)
          kk.bases[b] = alloc.words(kk.group, (std::min(geometry().BlockRows, P.rows - b) + 7) / 8, 0);
        kk.sink = alloc.words(kk.group, 1, 0);
        Row other = hemi(kk.group[0]) == W ? E : W;
        for (int i = 0; i < 8; ++i)
          kk.maps.push_back(runtimeMap("kmap", P.sym, k, i, other, i));
        P.k[k] = kk;
      }
    }
  }
}

int Scheduler::scatterWord(const HS &src, ArrayRef<std::array<int, 2>> pairs, ArrayRef<Home> mapHomes, int kb,
                           int &nextScatter) {
  // sched.py scatter_word: byte kb of the f16 value into every target pair, through its runtime map
  const Home &h = src.h;
  Row row = hemi(pairs[0][0]); // targets downstream on this row
  SmallVector<int, 8> Gs;
  for (auto pr : pairs)
    Gs.push_back(gap(pr[0], row));
  int Gmin = *std::min_element(Gs.begin(), Gs.end()), Gmax = *std::max_element(Gs.begin(), Gs.end());
  int gSrc = gap(h.slices[0], row);
  long t0 = std::max({long(nextScatter), res.notBefore,
      std::max(long(src.safe), res.notBefore) + geometry().TMem + (Gmin - gSrc)});
  const long first = t0;
  const std::pair<char, int> combos[4] = {{'W', 1}, {'R', 0}, {'R', 1}, {'W', 0}};
  while (true) {
    long failJump = t0 + 1;
    bool memWait = false;
    {
      Txn tx(*this);
      bool ok = true;
      for (size_t i = 0; i < pairs.size() && ok; ++i)
        for (int x : pairs[i])
          for (auto [p_, b_] : combos)
            if (!res.memFree(x, t0 + (Gs[i] - Gmin), p_, b_)) {
              ok = false;
              memWait = true;
              failJump = std::max(failJump, res.earliestMem(x, t0 + (Gs[i] - Gmin), p_, b_) - (Gs[i] - Gmin));
            }
      std::optional<int> s0;
      if (ok)
        s0 = readOnto(h, row, Gmax, t0 + (Gmax - Gmin), {}, src.safe);
      if (s0) {
        SmallVector<std::tuple<int, int, int, long>, 8> done;
        for (size_t i = 0; i < pairs.size(); ++i) {
          long t = t0 + (Gs[i] - Gmin);
          auto sm = readPlane(mapHomes[i], 0, row, Gs[i], t);
          if (!sm) {
            ok = false;
            break;
          }
          done.push_back({pairs[i][0], pairs[i][1], *sm, t});
        }
        if (ok) {
          long mx = 0;
          for (auto [lo, hi, sm, t] : done) {
            for (auto [x, st] : {std::pair<int, int>{lo, *s0}, {hi, *s0 + 1}}) {
              res.memTake(x, t, 'W', 1);
              res.memTake(x, t, 'R', 1);
              prog.at(t, x, std::string("scatter ") + rowChar(row) + ":" + std::to_string(st) + ", " + rowChar(row) +
                                ":" + std::to_string(sm) + ", " + hex(kb) + ", 0x0");
            }
            mx = std::max(mx, t);
          }
          stats["scatter"] += 2 * done.size();
          // A later write to this byte can alias this address. All target offsets from t0 are fixed for the layout.
          nextScatter = int(t0 + 1);
          return int(mx);
        }
      }
      tx.rollback();
    }
    t0 = memWait ? failJump : (t0 + 1);
    if (t0 - first > 200000)
      llvm::report_fatal_error("tspc-sched: no feasible KV scatter after 200000 cycles; check source/map slice conflicts");
  }
}

void Scheduler::writeRow(const HS &src, Pool &P, int col, int arg, int row) {
  int k = col / geometry().VL;
  // Scatter maps are shared only by writes using the same address operand. The first wave row can use the
  // preallocated map words; other addresses use additional words on those same slices.
  auto mapFor = [&](size_t base) {
    RuntimeMap &initial = runtime[base];
    if (row == 0 && (initial.arg == -1 || initial.arg == arg)) {
      initial.arg = arg;
      return initial.home;
    }
    auto key = std::make_pair(base, arg);
    auto it = scatterMaps.find(key);
    if (it != scatterMaps.end())
      return it->second;
    RuntimeMap map = initial;
    map.row = row;
    map.arg = arg;
    map.home.addr = alloc.words(map.home.slices, 1, 1);
    auto home = scatterMaps.emplace(key, map.home).first;
    runtime.push_back(std::move(map));
    return home->second;
  };
  struct Job {
    SmallVector<std::array<int, 2>, 8> pairs;
    SmallVector<Home, 8> maps;
    std::array<int, 16> *nextScatter;
  };
  SmallVector<Job, 2> jobs;
  if (auto it = P.v.find(k); it != P.v.end()) {
    PoolV &v = it->second;
    jobs.push_back({{{v.pair[0], v.pair[1]}}, {mapFor(v.map)}, &v.nextScatter});
  }
  if (auto it = P.k.find(k); it != P.k.end()) {
    PoolK &kk = it->second;
    Job j{{}, {}, &kk.nextScatter};
    for (int i = 0; i < 8; ++i) {
      j.pairs.push_back({kk.group[2 * i], kk.group[2 * i + 1]});
      j.maps.push_back(mapFor(kk.maps[i]));
    }
    jobs.push_back(j);
  }
  int last = 0;
  for (const auto &job : jobs) {
    Row th = hemi(job.pairs[0][0]);
    HS v = src;
    v.safe = std::max(v.safe, P.readFence);
    SmallVector<int, 8> mapSlices;
    for (const Home &map : job.maps)
      mapSlices.append(map.slices.begin(), map.slices.end());
    // The scatter map and value arrive together. They cannot read different
    // addresses of the same MEM slice in that cycle, even in different banks.
    // Move to the upstream hemisphere and avoid every map source. If already
    // upstream but aliased, bounce through the other hemisphere first.
    bool moved = hemi(v.h.slices[0]) == th || overlaps(v.h.slices, mapSlices);
    if (hemi(v.h.slices[0]) == th)
      v = move(v, mapSlices);
    else if (overlaps(v.h.slices, mapSlices)) {
      HS intermediate = move(v);
      v = move(intermediate, mapSlices);
      release(intermediate);
    }
    for (int kb = 0; kb < 16; ++kb)
      last = std::max(last, scatterWord(v, job.pairs, job.maps, kb, (*job.nextScatter)[kb]));
    if (moved)
      release(v);
  }
  P.ready = std::max(P.ready, last + lag());
  P.version++;
}

Scheduler::SPool *Scheduler::spool(llvm::StringRef sym) {
  for (auto &P : spools)
    if (P.sym == sym)
      return &P;
  return nullptr;
}

// rows spread over nq quads (the fewest that hold them; nq divides the stride), in bank 1 then bank 0
void tspc::sched::spoolAlloc(Scheduler &s, Scheduler::SPool &P, int S) {
  int width = widthOf(P.dt);
  // as many quads as divide the stride (each quad's write and read ports serve its share of the rows), at most
  // the value quads; fewer when they lack room
  int most = std::min(P.stride, 2 * std::max(1, geometry().MapQuad));
  for (int nq = most; nq >= 1; --nq) {
    if (P.stride % nq)
      continue;
    int per = S * (P.stride / nq);
    std::vector<std::pair<Row, int>> cand;
    for (int q = 0; q < geometry().MapQuad; ++q)
      for (Row h : {W, E})
        cand.push_back({h, q});
    if ((int)cand.size() < nq)
      continue;
    // the quads with the most room in a bank
    for (int bank : {1, 0}) {
      std::vector<std::pair<int, std::pair<Row, int>>> room;
      for (auto hq : cand) {
        auto sl = quadSlices(hq.first, hq.second);
        int lim = bank == 1 ? geometry().TextBase - geometry().SliceWords / 32 : geometry().ValueBase - 64;
        int used = 0;
        for (int k = 0; k < width; ++k)
          used = std::max(used, s.alloc.next(sl[k], bank));
        room.push_back({lim - used, hq});
      }
      std::stable_sort(room.begin(), room.end(), [](auto &a, auto &b) { return a.first > b.first; });
      if (room[nq - 1].first < per)
        continue;
      for (int k = 0; k < nq; ++k) {
        auto sl = quadSlices(room[k].second.first, room[k].second.second);
        sl.resize(width);
        P.quads.push_back(sl);
        P.bases.push_back(s.alloc.words(sl, per, bank));
      }
      P.nq = nq;
      return;
    }
  }
  llvm::report_fatal_error(llvm::Twine("tspc-sched: no SRAM for state pool ") + P.sym);
}

HS Scheduler::stateLoad(SPool &P, int slotArg, int offset) {
  int q = offset % P.nq;
  Home h{P.quads[q], P.bases[q] + offset / P.nq, P.dt};
  h.patchArg = slotArg;
  h.patchScale = P.stride / P.nq;
  h.patchLimit = P.rows / P.stride;
  stats["state_load"]++;
  // a patched read lies in fetched text (the pager): not before the first fetch slots can bring it
  return {h, std::max(P.ready, 2 * geometry().HolePeriod + 16)};
}

void Scheduler::stateStore(const HS &x, SPool &P, int slotArg, int offset, int lanes) {
  int q = offset % P.nq;
  Home t{P.quads[q], P.bases[q] + offset / P.nq, P.dt};
  t.patchArg = slotArg;
  t.patchScale = P.stride / P.nq;
  t.patchLimit = P.rows / P.stride;
  HS src = x;
  if (lanes < P.cols)
    src = selectPrefix(src, stateLoad(P, slotArg, offset), lanes);
  if (src.h.dtype != P.dt)
    llvm::report_fatal_error("tspc-sched: state_store of another element type");
  auto done = storeVector(src, t, std::max<long>({P.lastRead + 1, long(P.ready), 2L * geometry().HolePeriod + 16}), x.h.id);
  if (done < 0)
    llvm::report_fatal_error(llvm::Twine("tspc-sched: no feasible state_store to ") + P.sym);
  P.ready = std::max(P.ready, done);
  stats["state_store"]++;
}

int Scheduler::storeVector(HS src, const Home &t, long earliest, int sourceId) {
  int width = widthOf(t.dtype);
  for (int attempt = 0; attempt < 3; ++attempt) {
    for (Row row : {E, W}) {
      int G = gap(t.slices[0], row), g = gap(src.h.slices[0], row);
      if (G <= g || overlaps(src.h.slices, t.slices))
        continue;
      long w0 = std::max<long>({std::max(long(src.safe), res.notBefore) + geometry().TMem + (G - g),
          earliest});
      for (long w = res.earliestMem(t.slices[0], w0, 'W', t.bank()); w < w0 + 200000;
           w = res.earliestMem(t.slices[0], w + 1, 'W', t.bank())) {
        bool free = true;
        for (int k = 0; k < width && free; ++k)
          free = res.memFree(t.slices[k], w, 'W', t.bank());
        if (!free)
          continue;
        Txn tx(*this);
        if (auto s0 = readOnto(src.h, row, G, w, {}, src.safe)) {
          for (int k = 0; k < width; ++k) {
            res.memTake(t.slices[k], w, 'W', t.bank());
            prog.at(w, t.slices[k], "write " + hex(t.addr) + ", " + rowChar(row) + ":" + std::to_string(*s0 + k) + ", 0x0");
            notePatch(t, t.slices[k], w, true);
          }
          tx.commit();
          if (src.h.id != sourceId) release(src);
          return int(w + lag());
        }
        tx.rollback();
      }
    }
    HS copy = move(src, t.slices); // no row reaches the target from where the value is
    if (src.h.id != sourceId) release(src);
    src = copy;
  }
  return -1;
}

HS Scheduler::poolLoad(Pool &P, int row, int col) {
  const PoolV &v = P.v.at(col / geometry().VL);
  Home h{SmallVector<int, 4>(v.pair.begin(), v.pair.end()), v.base + row, DType::F16};
  return {h, P.ready};
}

HS Scheduler::laneWindow(const HS &x, int first, int lanes) {
  if (first == 0 && lanes == geometry().VL) return x;
  std::vector<int> map(geometry().VL, geometry().VL);
  for (int i = 0; i < lanes; ++i) map[i] = first + i;
  return permute(x, map);
}

HS Scheduler::selectPrefix(const HS &x, const HS &y, int lanes) {
  std::vector<float> mask(geometry().VL, 0.0f);
  for (int i = 0; i < lanes; ++i) mask[i] = 1.0f;
  return vxm({x, y, constHome(mask, x.h.dtype)}, x.h.dtype,
             std::string("select.") + dtypeName(x.h.dtype));
}

HS Scheduler::poolMatvec(Pool &P, int row, int rows, int col, int cols, const HS &x, bool maskTail) {
  const PoolK &kk = P.k.at(col / geometry().VL);
  int base = kk.bases.at(row);
  std::string key = "pool|" + P.sym + "|" + std::to_string(row) + "|" + std::to_string(rows) + "|" +
                    std::to_string(col) + "|" + std::to_string(cols) + "|" + std::to_string(P.version);
  auto [p, hit] = pickPlane(key);
  if (!hit) {
    std::vector<Words> lw((rows + 7) / 8);
    for (int j = 0; j < (int)lw.size(); ++j)
      for (int s : kk.group)
        lw[j].push_back({s, base + j, 0});
    if (!install(p, key, lw, P.ready)) {
      error = "no install for " + key;
      return {};
    }
  }
  stats["matvec"]++;
  HS result = abcAcc(p, {x.h, std::max(x.safe, P.ready)});
  if (!error.empty() || alloc.overflow || result.h.slices.empty())
    return {};
  return maskTail ? zeroMxmTail(result, rows) : result;
}

// ---------------------------------------------------------------------------------------------- C2C
namespace {
// [row read at the TX gap: E, W] -> C2C.E.TX[0..1], C2C.W.TX[0..1]; [row written at the RX gap: E, W] -> C2C.W.RX[0..1],
// C2C.E.RX[0..1] (140, 141 / 126, 127 and 128, 129 / 142, 143 on every profile)
struct C2CQueues {
  int tx[2][2], rx[2][2];
};
C2CQueues c2cQueues() {
  C2CQueues c;
  for (int k = 0; k < 2; ++k) {
    c.tx[0][k] = queueId("C2C.E.TX[" + std::to_string(k) + "]");
    c.tx[1][k] = queueId("C2C.W.TX[" + std::to_string(k) + "]");
    c.rx[0][k] = queueId("C2C.W.RX[" + std::to_string(k) + "]");
    c.rx[1][k] = queueId("C2C.E.RX[" + std::to_string(k) + "]");
  }
  return c;
}
} // namespace

SmallVector<long, 4> Scheduler::send(const HS &x, int dst, int link, long minSend) {
  // One Send per plane, in plane order: the plane is read onto a row so that it is at the TX gap in the Send's
  // execute cycle (`t + d_skew_send`); a link accepts one vector per c2c.cycles_per_vector execute cycles.
  SmallVector<long, 4> out;
  auto &acc = linkAccepts[link];
  const int TxGap = geometry().GapTx, CyclesPerVector = machine().cyclesPerVector;
  const int sendSkew = machine().time("send").second;
  const auto Q = c2cQueues();
  long t = std::max(0L, std::max(std::max(long(x.safe), res.notBefore) + geometry().TMem + 1 - sendSkew,
                                 minSend - sendSkew));
  const long tStart = t;
  for (int k = 0; k < x.h.width(); ++k) {
    long sExec = t + sendSkew;
    for (;; ++t) {
      if (t > tStart + 200000) {
        error = "no feasible C2C send";
        return {};
      }
      long minTx = LONG_MAX;
      for (Row row : {W, E})
        for (int q : Q.tx[row])
          minTx = std::min(minTx, res.earliestQ(q, t));
      t = std::max(t, minTx);
      sExec = t + sendSkew;
      bool linkFree = true;
      for (long a : acc)
        linkFree &= std::abs(a - sExec) >= CyclesPerVector;
      if (!linkFree)
        continue;
      bool done = false;
      for (Row row : {W, E}) {
        if (gap(x.h.slices[k], row) >= TxGap)
          continue;
        for (int q : Q.tx[row]) {
          if (!res.qFree(q, t))
            continue;
          Txn tx(*this);
          if (auto st = readPlane(x.h, k, row, TxGap, sExec, x.safe)) {
            res.qTake(q, t);
            prog.at(t, q, "send " + hex(dst) + ", " + hex(link) + ", " + rowChar(row) + ":" + std::to_string(*st));
            done = true;
            break;
          }
          tx.rollback();
        }
        if (done)
          break;
      }
      if (done)
        break;
    }
    acc.push_back(sExec);
    out.push_back(sExec);
    stats["send"]++;
    t = std::max(0L, sExec + CyclesPerVector - sendSkew);
  }
  return out;
}

HS Scheduler::receive(int src, int link, DType dt, ArrayRef<long> sendExec, int linkLatMax) {
  // One Receive per plane executing at or after sendExec + linkLatencyMax, so it finds its vector at every link
  // latency; receipts on a link keep the order of the sends (the link is a FIFO); the planes are stored in one home.
  auto &pairs = linkPairs[link];
  const int RxGap = geometry().GapRx, DFuncRecv = geometry().TRecv;
  const int LinkLatencyMax = linkLatMax > 0 ? linkLatMax : machine().linkLatencyMax;
  const int recvSkew = machine().time("receive").second;
  const auto Q = c2cQueues();
  auto window = [&](long s, long &lo, long &hi) { // receipts must keep the send order on the link
    lo = s + LinkLatencyMax - recvSkew;
    hi = LONG_MAX;
    for (auto [s2, r2] : pairs) {
      if (s2 < s)
        lo = std::max(lo, r2 + 1);
      else
        hi = std::min(hi, r2 - 1);
    }
  };
  long base = 0;
  while (true) {
    for (Row row : {E, W}) {
      Txn tx(*this);
      SmallVector<Wave, 4> waves;
      SmallVector<std::tuple<int, long, std::string>, 4> used;
      long prev = -1;
      bool ok = true;
      for (size_t k = 0; k < sendExec.size() && ok; ++k) {
        long lo, hi;
        window(sendExec[k], lo, hi);
        lo = std::max({lo, res.notBefore, prev + 1, sendExec[k] + LinkLatencyMax - recvSkew + base});
        ok = false;
        for (long r = lo; r <= hi && r < lo + 4 * geometry().HolePeriod && !ok; ++r) {
          for (int q : Q.rx[row]) {
            if (!res.qFree(q, r))
              continue;
            long diag = r + recvSkew + DFuncRecv - RxGap;
            SmallVector<int, 4> taken;
            for (const auto &w : waves)
              if (w.cycle - w.gap == diag)
                taken.push_back(w.stream);
            auto st = res.findGroup(row, 1, diag, RxGap + 1, geometry().MaxMemGap, taken);
            if (!st)
              continue;
            waves.push_back({*st, RxGap, r + recvSkew + DFuncRecv});
            used.push_back({q, r, "receive " + hex(src) + ", " + hex(link) + ", " + rowChar(row) + ":" + std::to_string(*st)});
            prev = r;
            ok = true;
            break;
          }
        }
      }
      if (ok) {
        if (auto got = storePlanes(dt, row, waves)) {
          for (size_t k = 0; k < used.size(); ++k) {
            auto &[q, c, text] = used[k];
            res.qTake(q, c);
            prog.at(c, q, text);
            pairs.push_back({sendExec[k], c});
          }
          stats["receive"] += used.size();
          return *got;
        }
      }
      tx.rollback();
    }
    base += 1;
    if (capExhausted(sendExec.front() + base, sendExec.front()) || outOfCappedWords(widthOf(dt)))
      return {};
    if (sendExec.front() + base > idleFrom(sendExec.front()) + 100000) {
      error = "no feasible C2C receive";
      return {};
    }
  }
}

// ---------------------------------------------------------------------------------------------- the manifest
static llvm::json::Value homeJson(const Home &h) {
  llvm::json::Array sl;
  for (int s : h.slices)
    sl.push_back(s);
  return llvm::json::Object{{"slices", std::move(sl)}, {"addr", h.addr}, {"dtype", dtypeName(h.dtype)}};
}

int64_t Scheduler::activeCycles() const {
  if (prog.insns.empty())
    return 0;
  SmallVector<int, 256> cycles;
  cycles.reserve(prog.insns.size());
  for (const auto &in : prog.insns)
    cycles.push_back(in.cycle);
  llvm::sort(cycles);
  cycles.erase(std::unique(cycles.begin(), cycles.end()), cycles.end());
  return int64_t(cycles.size());
}

int64_t Scheduler::peakLiveSramBytes() const {
  int64_t b0Words = 0, b1TotalWords = 0;
  for (int sl = 0; sl < Slices; ++sl) {
    if (!machine().present(sl))
      continue;
    b0Words += alloc.next(sl, 0);
    b1TotalWords += std::max(0, alloc.next(sl, 1) - geometry().ValueBase);
  }
  // A value holds its word from the write to the last read before the next write, a result to the end of the program.
  std::set<std::pair<int, int>> values(valueHomes.begin(), valueHomes.end()), kept;
  for (const auto &h : results)
    for (int s : h.slices)
      kept.insert({s, h.addr});
  std::map<std::pair<int, int>, std::vector<std::pair<int, bool>>> uses;
  for (const auto &in : prog.insns) {
    llvm::StringRef text = in.text;
    bool write = text.consume_front("write 0x");
    int addr;
    if (in.queue < Slices && (write || text.consume_front("read 0x")) &&
        !text.take_until([](char c) { return c == ','; }).getAsInteger(16, addr) && values.count({in.queue, addr}))
      uses[{in.queue, addr}].push_back({in.cycle, write});
  }
  std::map<int, int64_t> change;
  for (auto &[home, at] : uses) {
    llvm::stable_sort(at, [](const auto &a, const auto &b) { return a.first < b.first; });
    int from = -1, to = -1;
    auto close = [&] {
      if (from >= 0) {
        ++change[from];
        --change[to + 1];
      }
    };
    for (auto [cycle, write] : at) {
      if (write) {
        close();
        from = cycle;
      }
      to = cycle;
    }
    if (kept.count(home))
      to = std::max(to, prog.last());
    close();
  }
  int64_t live = 0, peak = 0;
  for (auto [cycle, by] : change)
    peak = std::max(peak, live += by);
  return (b0Words + std::max<int64_t>(0, b1TotalWords - int64_t(valueHomes.size())) + peak) * int64_t(geometry().VL);
}

llvm::json::Object Scheduler::manifest() const {
  llvm::json::Array a, r, pre, pl, rt;
  for (const auto &[i, h] : args)
    a.push_back(llvm::json::Object{{"index", i}, {"home", h ? homeJson(*h) : llvm::json::Value(nullptr)}});
  for (const auto &h : results)
    r.push_back(homeJson(h));
  int argNo = 0;
  for (const auto &p : prog.preload) {
    llvm::json::Object o;
    switch (p.kind) {
    case PreKind::Arg:
      o = llvm::json::Object{{"kind", "arg"}, {"home", homeJson(p.home)}, {"index", p.index >= 0 ? p.index : argNo++}};
      break;
    case PreKind::Const:
      o = llvm::json::Object{{"kind", "const"}, {"home", homeJson(p.home)}, {"hex", llvm::toHex(p.payload, true)}};
      break;
    case PreKind::Vec:
      o = llvm::json::Object{{"kind", "vec"}, {"home", homeJson(p.home)}, {"sym", p.sym}, {"row", p.row}, {"col", p.col},
           {"lanes", p.lanes}};
      break;
    case PreKind::Block: {
      llvm::json::Array g;
      for (int s : p.group)
        g.push_back(s);
      o = llvm::json::Object{{"kind", "block"}, {"sym", p.sym}, {"row", p.row}, {"rows", p.rows}, {"col", p.col}, {"cols", p.cols},
           {"group", std::move(g)}, {"base", p.base}};
      if (p.blockDtype != DType::F16)
        o["dtype"] = dtypeName(p.blockDtype);
      break;
    }
    case PreKind::Bytes: {
      llvm::json::Array planes;
      for (const auto &w : p.planes)
        planes.push_back(llvm::toHex(w, true));
      o = llvm::json::Object{{"kind", "bytes"}, {"home", homeJson(p.home)}, {"planes", std::move(planes)}};
      break;
    }
    }
    pre.push_back(std::move(o));
  }
  for (const auto &P : pools) {
    llvm::json::Object v, k;
    for (const auto &[c, pv] : P.v)
      v[std::to_string(c)] = llvm::json::Object{{"pair", llvm::json::Array{pv.pair[0], pv.pair[1]}},
                                                {"base", pv.base}, {"sink", pv.sink}, {"map", homeJson(runtime[pv.map].home)}};
    for (const auto &[c, pk] : P.k) {
      llvm::json::Array g, maps;
      llvm::json::Object bases;
      for (int s : pk.group)
        g.push_back(s);
      for (const auto &[b0, base] : pk.bases)
        bases[std::to_string(b0)] = base;
      for (const auto &m : pk.maps)
        maps.push_back(homeJson(runtime[m].home));
      k[std::to_string(c)] = llvm::json::Object{
          {"group", std::move(g)}, {"bases", std::move(bases)}, {"sink", pk.sink}, {"maps", std::move(maps)}};
    }
    pl.push_back(llvm::json::Object{{"sym", P.sym}, {"rows", P.rows}, {"cols", P.cols}, {"v", std::move(v)},
                                    {"k", std::move(k)}});
  }
  llvm::json::Array sp;
  for (const auto &P : spools) {
    llvm::json::Array qs, bs;
    for (const auto &q : P.quads) {
      llvm::json::Array s;
      for (int x : q)
        s.push_back(x);
      qs.push_back(std::move(s));
    }
    for (int b0 : P.bases)
      bs.push_back(b0);
    sp.push_back(llvm::json::Object{{"sym", P.sym}, {"rows", P.rows}, {"cols", P.cols}, {"stride", P.stride},
                                    {"nq", P.nq}, {"dtype", dtypeName(P.dt)}, {"quads", std::move(qs)},
                                    {"bases", std::move(bs)}});
  }
  for (const auto &m : runtime) {
    llvm::json::Object mo{{"kind", m.kind}, {"sym", m.sym}, {"chunk", m.chunk}, {"lane", m.lane},
                          {"row", m.row}, {"home", homeJson(m.home)}};
    if (m.kind == "gmap") {
      mo["base"] = m.base;
      mo["stride"] = m.stride;
    }
    if (m.arg >= 0)
      mo["arg"] = m.arg;
    rt.push_back(std::move(mo));
  }
  llvm::json::Object st, fl;
  for (const auto &[k, v] : stats)
    st[k] = v;
  for (const auto &[k, v] : fail)
    fl[k] = v;
  return llvm::json::Object{{"args", std::move(a)},     {"results", std::move(r)}, {"preload", std::move(pre)},
          {"pools", std::move(pl)},   {"spools", std::move(sp)}, {"runtime", std::move(rt)}, {"stats", std::move(st)},
          {"fail", std::move(fl)},    {"last", prog.last()},     {"instructions", int64_t(prog.insns.size())}};
}
