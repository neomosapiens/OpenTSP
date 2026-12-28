//===- Pager.cpp - tspc L3: instruction paging --------------------------------------------------------------===//
//
// A queue's IQ holds IqUnits units (320 on ref); a longer queue fetches the rest of its text from SRAM: `ifetchm`
// on a MEM queue (two words of its own slice), `ifetch` elsewhere (two words read by a pair of host slices onto a
// stream). This is the planner of OpenTSP's `opentsp_tools.pager` (its docstring has the front-end model),
// restricted to what L3 emits: no barriers, repeats, AGT loops, SetVL or Config, no externs of the program's own.
// It plans against the scheduler's reservations (the tracker of the Python pager is the same information: its
// stream rule, "no writer inside the new value's span and no downstream read taken over", is exactly interval
// overlap on a diagonal, which is what Resources stores). Per queue: for each block of FetchBlock units, the latest
// fetch cycle at which every parcel of the block is complete by its due cycle and the fetch finds its resources;
// iterated to a fixed point, with smaller initial images when a fetch would overflow the IQ.
//
// Units: a 64-bit instruction (MEM, VXM, SXM) is 2 units, a 32-bit one (MXM, ifetch, ifetchm) 1, a run of up to
// NopMax idle cycles 1 (tsp_as.word_units / lower). The cut takes the lowering from `ots-asm asm --input` and
// checks that it has exactly the units this model counted, queue by queue.
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/Sched/Sched.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/DenseSet.h"

#include <array>
#include <set>

using namespace tspc::sched;
using llvm::SmallVector;

namespace {
constexpr int LastMem = 87;
constexpr uint32_t Pad = 0xFFFFFFFF;

int unitsOf(int q, llvm::StringRef text) {
  llvm::StringRef mn = text.split(' ').first;
  if (mn == "ifetch" || mn == "ifetchm" || mn == "send" || mn == "receive") // 32-bit words
    return 1;
  if (llvm::StringRef(queueInfo(q)->name).starts_with("MXM")) // MXM
    return 1;
  return 2;
}

struct Parcel {
  int units = 0;
  bool nonWrite = false; // an instruction other than `write` in the cycle
};

struct TableRow {
  int cycle, u0, end;
};

struct Extern {
  std::string name;
  int slice, addr, size;
};

struct BlockRec {
  int q, j, t;
  bool local; // ifetchm
  SmallVector<std::tuple<std::string, int, int>, 2> tensors; // (name, slice, addr)
};

struct Candidate {
  int dist;
  Row row;
  int a, b, gw, gr;
  bool operator<(const Candidate &o) const {
    return std::tie(dist, row, a, b, gw, gr) < std::tie(o.dist, o.row, o.a, o.b, o.gw, o.gr);
  }
};

struct StreamPlan {
  Row row;
  int a, b, gw, gr;
  long r;
  int stream;
};

enum class St { Ok, Error, Full };
} // namespace

namespace tspc::sched {
using ParcelList = std::vector<std::pair<int, Parcel>>;

struct PagerState {
  std::map<int, ParcelList> parcels; // queue -> cycle-sorted (cycle, parcel)
  std::map<int, std::vector<bool>> busy; // queue -> whether it has a parcel, by cycle
  std::vector<Insn> added;
  std::set<int> streamFetch;
  std::map<int, int> initialCap;
  std::map<int, std::vector<BlockRec>> blocks;
  std::vector<Extern> externs;
  // Slice IDs are dense. The upper bound moves downward on commitment,
  // while tentative words are cleared after each placement trial.
  std::vector<int> top, bottom, trialWords, spareBase;
  llvm::DenseSet<std::pair<int, long>> fetchSlot, insnSlot;     // pager slots
  llvm::DenseSet<std::tuple<int, long, int>> rSlot;              // (slice, cycle, thread) R taken by the pager
  llvm::DenseSet<std::pair<int, long>> trialSlot;                // host slots of the attempt in progress
  std::map<int, std::vector<Candidate>> hosts;
  std::map<int, long> firstSite; // queue -> the cycle of its first patch site (its initial image ends before it)
  std::map<int, int> capUsed;    // the initial image cap the plan settled on
  std::string message;
};
} // namespace tspc::sched

namespace {
const Parcel *findParcel(const ParcelList &ps, int c) {
  auto it = std::lower_bound(ps.begin(), ps.end(), c,
                             [](const std::pair<int, Parcel> &entry, int cycle) { return entry.first < cycle; });
  return (it != ps.end() && it->first == c) ? &it->second : nullptr;
}

// Restore cycle order after parcels were appended to a sorted list of `sorted` entries, one parcel for each cycle.
void mergeParcels(ParcelList &ps, size_t sorted) {
  auto earlier = [](const std::pair<int, Parcel> &a, const std::pair<int, Parcel> &b) { return a.first < b.first; };
  std::sort(ps.begin() + sorted, ps.end(), earlier);
  std::inplace_merge(ps.begin(), ps.begin() + sorted, ps.end(), earlier);
  size_t kept = 0;
  for (size_t i = 0; i < ps.size(); ++i) {
    if (kept && ps[kept - 1].first == ps[i].first) {
      ps[kept - 1].second.units += ps[i].second.units;
      ps[kept - 1].second.nonWrite |= ps[i].second.nonWrite;
    } else {
      ps[kept++] = ps[i];
    }
  }
  ps.resize(kept);
}

std::vector<TableRow> tableOf(const ParcelList &ps, const std::map<int, int> &extra = {}) {
  // pager._table: (cycle, first unit including its NOP prefix, end unit) of each parcel
  // Both sources are in cycle order. Merge directly, coalescing a
  // fetch with an existing parcel before computing the NOP prefix.
  auto p = ps.begin();
  auto f = extra.begin();
  const int nopMax = machine().nopMax;
  std::vector<TableRow> t;
  t.reserve(ps.size() + extra.size());
  int n = 0, prev = -1;
  while (p != ps.end() || f != extra.end()) {
    int c = p == ps.end() ? f->first : f == extra.end() ? p->first : std::min(p->first, f->first);
    int u = 0;
    if (p != ps.end() && p->first == c)
      u += (p++)->second.units;
    if (f != extra.end() && f->first == c)
      u += (f++)->second;
    int u0 = n, gap = c - prev - 1;
    if (gap > 0)
      n += gap <= nopMax ? 1 : (gap + nopMax - 1) / nopMax;
    n += u;
    t.push_back({c, u0, n});
    prev = c;
  }
  return t;
}

// pager.arrive: delivery cycles of n units of a payload ready at `ready`, behind the payloads before it
std::vector<long> arrive(std::pair<long, int> &state, long ready, int n, int rate) {
  auto [cur, used] = state;
  std::vector<long> out;
  out.reserve(n);
  for (int i = 0; i < n; ++i) {
    long c = std::max(ready, cur);
    if (c == cur && used >= rate)
      c = cur + 1;
    if (c != cur)
      used = 0;
    ++used;
    cur = c;
    out.push_back(c);
  }
  state = {cur, used};
  return out;
}

int bankOf(int addr) { return (addr >> geometry().BankBit) & 1; }
} // namespace

Pager::Pager(Scheduler &s) : s(s), st(std::make_unique<PagerState>()) {
  for (const auto &in : s.prog.insns) {
    Parcel p{unitsOf(in.queue, in.text), llvm::StringRef(in.text).split(' ').first != "write"};
    st->parcels[in.queue].push_back({in.cycle, p});
  }
  for (auto &[q, ps] : st->parcels) {
    mergeParcels(ps, 0);
    auto &busy = st->busy[q];
    busy.resize(ps.empty() ? 0 : size_t(ps.back().first) + 1);
    for (const auto &parcel : ps)
      if (parcel.first >= 0)
        busy[size_t(parcel.first)] = true;
  }
  // A retry can borrow unused bank-1 capacity below the nominal text
  // boundary. The scheduler has committed every data location by now.
  for (int sl = 0; sl < Slices; ++sl) {
    int low = std::max(s.alloc.next(sl, 1), s.alloc.pinnedEnd(sl));
    // On a compact array use actual committed high-water marks on every
    // slice. A stream fetch can run out of space on the supplying queue.
    if (geometry().PresentPerHemi >= 16 && !s.reuse && !(sl < int(s.res.dense.size()) && s.res.dense[sl]))
      low = std::max(low, geometry().TextBase);
    // Once data allocation has ended, local IfetchM may also use
    // the unallocated tail of bank 0. Keep two separate intervals so
    // no page can straddle a bank or cover an inherited data word.
    int spare = geometry().ValueBase;
    if (geometry().PresentPerHemi < 16 && machine().present(sl))
      spare = std::min(spare, std::max(s.alloc.next(sl, 0), s.alloc.pinnedEnd(sl)));
    st->spareBase.push_back(spare);
    st->bottom.push_back(low);
    st->top.push_back(geometry().SliceWords);
    st->trialWords.push_back(0);
  }
  // a patch site must be in fetched text (the host rewrites SRAM words), not in the initial image
  for (const auto &p : s.patchSites) {
    auto it = st->firstSite.find(p.slice);
    if (it == st->firstSite.end() || p.cycle < it->second)
      st->firstSite[p.slice] = p.cycle;
  }
}

Pager::~Pager() = default;

llvm::ArrayRef<Insn> Pager::addedInstructions() const { return st->added; }

std::vector<Pager::PageFragment> Pager::pageFragments() const {
  std::vector<PageFragment> fragments;
  for (const auto &[queue, pages] : st->blocks)
    for (const auto &page : pages)
      for (const auto &[symbol, slice, address] : page.tensors)
        fragments.push_back({symbol, queue, page.j, page.t, slice, address, page.local ? 2 : 1});
  return fragments;
}

int Pager::blocks() const {
  int n = 0;
  for (const auto &[q, b] : st->blocks)
    n += b.size();
  return n;
}

long Pager::textNeeded() const {
  long n = 0;
  for (const auto &[queue, parcels] : st->parcels) {
    long units = -machine().iqUnits;
    for (const auto &[cycle, parcel] : parcels)
      units += parcel.units;
    n += units > 0 ? (units + machine().fetchBlock - 1) / machine().fetchBlock : 0;
  }
  return n;
}

long Pager::textCapacity() {
  const long units = long(geometry().SliceWords - (1 << geometry().BankBit)) * (geometry().VL / 4);
  return Slices * units / machine().fetchBlock;
}

namespace {
class Planner {
public:
  Planner(Scheduler &s, PagerState &st) : s(s), st(st) {}

  bool occupied(int q, long c) const {
    auto it = st.busy.find(q);
    return it != st.busy.end() && c >= 0 && size_t(c) < it->second.size() && it->second[size_t(c)];
  }
  bool rTaken(int q, long c, int th) const {
    if (th == 0 && c >= 0 && (s.res.memByte(q, c) & 1))
      return true;
    return st.rSlot.count({q, c, th});
  }
  // Tracker.free(q, c, "insn"): nothing at all in the slot
  bool insnFree(int q, long c) const {
    if (st.insnSlot.count({q, c}) || st.fetchSlot.count({q, c}))
      return false;
    if (q <= LastMem)
      return !(s.res.memByte(q, c) & 5) && !st.rSlot.count({q, c, 0}) && !st.rSlot.count({q, c, 1});
    return !s.res.qTaken(q, c);
  }
  int size(int q) const {
    auto t = tableOf(st.parcels[q]);
    return t.empty() ? 0 : t.back().end;
  }

  // ---- text words (pager._Words with regions)
  std::optional<int> peek(int sl, int n, int k = 1) const {
    int lo = st.bottom.at(sl), a = st.top.at(sl);
    // Reservations consume aligned, equal-width words from the top.
    // Only the first one can introduce an alignment gap.
    int64_t next = int64_t(a) - a % n - int64_t(k) * n;
    if (next >= lo)
      return int(next);
    if (n != 2 || a < geometry().ValueBase || (a == geometry().ValueBase && lo < a))
      return std::nullopt;
    int first = std::max(0, (a - a % n - lo) / n);
    next = int64_t(geometry().ValueBase) - int64_t(k - first) * n;
    if (next < st.spareBase.at(sl))
      return std::nullopt;
    return int(next);
  }
  std::optional<int> take(int sl, int n) {
    auto a = peek(sl, n);
    if (a) {
      if (*a < geometry().ValueBase)
        st.bottom[sl] = st.spareBase[sl];
      st.top[sl] = *a;
    }
    return a;
  }

  // ---- the resources of one fetch
  bool hostFree(int sl, long c) const {
    // a host read must not take the slice's own fetch hole (an ifetchm at the hole reads at h and h + 1)
    if (c >= 0 && (s.res.memByte(sl, c) & 1))
      return false;
    return !occupied(sl, c) && !st.blocks.count(sl) && !s.res.hole(sl, c) && !s.res.hole(sl, c - 1) &&
           !st.trialSlot.count({sl, c}) && !rTaken(sl, c, 0) && !st.insnSlot.count({sl, c});
  }
  const std::vector<Candidate> &candidates(int q) {
    auto it = st.hosts.find(q);
    if (it != st.hosts.end())
      return it->second;
    std::vector<Candidate> out;
    const QueueInfo *qi = queueInfo(q);
    for (Row row : {E, W}) {
      int gr = qi->gap[row][0];
      if (gr < 0)
        continue;
      for (int base : {0, geometry().SlicesPerHemi})
        for (int quad = 0; quad < (geometry().PresentPerHemi + 3) / 4; ++quad)
          for (int off : {0, 2}) {
            int a = base + 4 * quad + off, b = a + 1;
            if (q == a || q == b || b > LastMem || b >= Slices || !machine().present(a) || !machine().present(b))
              continue;
            int ga = queueInfo(a)->gap[row][1], gb = queueInfo(b)->gap[row][1];
            if (ga >= 0 && ga == gb && ga < gr)
              out.push_back({gr - ga, row, a, b, ga, gr});
          }
    }
    std::sort(out.begin(), out.end());
    return st.hosts[q] = out;
  }

  int streamBlockCapacity(int q) {
    const auto &cands = candidates(q);
    std::array<bool, Slices> seenA{};
    int total = 0;
    for (const Candidate &c : cands) {
      if (c.a < 0 || c.a >= Slices || c.b < 0 || c.b >= Slices || seenA[c.a])
        continue;
      seenA[c.a] = true;
      if (st.blocks.count(c.a) || st.blocks.count(c.b))
        continue;
      int availA = st.top[c.a] - st.bottom[c.a] - st.trialWords[c.a];
      int availB = st.top[c.b] - st.bottom[c.b] - st.trialWords[c.b];
      if (availA > 0 && availB > 0)
        total += std::min(availA, availB);
    }
    return total;
  }

  std::optional<StreamPlan> streamPlan(int q, long t, int j) {
    if (t < 0 || occupied(q, t) || !insnFree(q, t))
      return std::nullopt;
    const auto &cands = candidates(q);
    const long start = t + fetchOffset;
    for (size_t k = 0; k < cands.size(); ++k) {
      const Candidate &c = cands[(j + k) % cands.size()];
      long r = start - c.dist;
      if (r < 0 || st.top[c.a] - st.bottom[c.a] <= st.trialWords[c.a] ||
          st.top[c.b] - st.bottom[c.b] <= st.trialWords[c.b])
        continue;
      if (!(hostFree(c.a, r) && hostFree(c.b, r + 1)))
        continue;
      for (int sm = geometry().StreamsPerRow - 1; sm >= 0; --sm) {
        bool ok = true;
        for (int i = 0; i < 2 && ok; ++i)
          ok = s.res.streamFree(c.row, sm, r + i + geometry().TMem - c.gw, c.gw + 1, c.gr);
        if (ok)
          return StreamPlan{c.row, c.a, c.b, c.gw, c.gr, r, sm};
      }
    }
    return std::nullopt;
  }

  std::optional<int> memPlan(int q, long t, int j) {
    if (t < 0 || occupied(q, t) || st.fetchSlot.count({q, t}) || st.insnSlot.count({q, t}))
      return std::nullopt;
    for (long c : {t, t + 1})
      if (rTaken(q, c, 0) || rTaken(q, c, 1) || st.insnSlot.count({q, c}))
        return std::nullopt;
    auto address = peek(q, 2, j + 1);
    if (!address)
      return std::nullopt;
    int bank = bankOf(*address + 1);
    const Parcel *p = findParcel(st.parcels[q], int(t + 1));
    if (p && p->nonWrite)
      return std::nullopt;
    uint8_t u = s.res.memByte(q, t + 1);
    if ((u & 4) && ((u >> 3) & 1) == bank)
      return std::nullopt;
    return address;
  }

  bool placement(int q, long t, int j) {
    if (q <= LastMem && !st.streamFetch.count(q))
      return memPlan(q, t, j).has_value();
    return streamPlan(q, t, j).has_value();
  }

  St fail(std::string m) {
    st.message = std::move(m);
    return St::Error;
  }

  // pager._times: the fetch cycles of the m blocks of queue q, given its table and initial image of i_len units
  St times(int q, const std::vector<TableRow> &table, int iLen, int m, const std::vector<long> &prev,
           std::vector<long> &out, bool eager) {
    std::vector<UndoRec> trial;
    s.res.log = &trial;
    st.trialSlot.clear();
    std::fill(st.trialWords.begin(), st.trialWords.end(), 0);
    St r = timesIn(q, table, iLen, m, prev, out, eager);
    s.res.log = nullptr;
    for (auto it = trial.rbegin(); it != trial.rend(); ++it)
      s.res.undo(*it);
    st.trialSlot.clear();
    std::fill(st.trialWords.begin(), st.trialWords.end(), 0);
    return r;
  }

  St timesIn(int q, const std::vector<TableRow> &table, int iLen, int m, const std::vector<long> &prev,
             std::vector<long> &out, bool eager) {
    const int n = table.back().end, B = machine().fetchBlock, iqUnits = machine().iqUnits;
    const int rate = machine().fetchRate;
    const int depth = machine().fetchStagingDepth;
    const bool local = q <= LastMem && !st.streamFetch.count(q);
    const long skew = machine().time(local ? "ifetchm" : "ifetch").second;
    const long delay = skew + 1 + machine().fetchLatency;
    std::vector<long> drained(std::min(m, depth));
    std::vector<int> cycles, ends;
    cycles.reserve(table.size());
    ends.reserve(table.size());
    for (const auto &r : table)
      cycles.push_back(r.cycle), ends.push_back(r.end);
    std::pair<long, int> state{-1, 0};
    out.clear();
    std::string qn = queueInfo(q)->name;
    // A block takes one word of a pair of slices, so the count falls by one at most. Count again only when it matters.
    int64_t hostBlocks = -1;
    for (int j = 0; j < m; ++j) {
      int lo = iLen + j * B, hi = std::min(n, lo + B);
      int first = std::upper_bound(ends.begin(), ends.end(), lo) - ends.begin();
      int last = std::upper_bound(ends.begin(), ends.end(), hi) - ends.begin();
      // Unit i arrives at the later of ready + i/rate and
      // previous_cycle + (previous_usage+i)/rate. Intersect the
      // resulting deadlines exactly, including the trailing partial
      // parcel. This is the same serial delivery model as arrive().
      long a = first ? cycles[first - 1] : -1;
      auto require = [&](int i, long due) {
        if (state.first + (state.second + i) / rate > due)
          a = -1;
        else
          a = std::min(a, due - delay - i / rate);
      };
      for (int i = first; i < last; ++i)
        require(ends[i] - 1 - lo, cycles[i]);
      if (last == first || ends[last - 1] != hi)
        require(hi - lo - 1, cycles[last]);
      if (a < 0)
        return fail(qn + ": block " + std::to_string(j) + " cannot arrive in time: no fetch at cycle >= 0");
      long start = j >= (int)prev.size() ? a : std::min(a, prev[j]);
      if (q <= LastMem && !st.streamFetch.count(q)) {
        if (!peek(q, 2, j + 1)) {
          textCapacityEncountered = true;
          if (st.initialCap[q] == machine().iqUnits)
            localTextExhaustedAtMaxCap = true;
          return fail(qn + ": no free word for text in its region");
        }
      } else if (--hostBlocks < m - j && (hostBlocks = streamBlockCapacity(q)) < m - j) {
        textCapacityEncountered = true;
        if (st.initialCap[q] == machine().iqUnits)
          streamTextExhaustedAtMaxCap = true;
        return fail(qn + ": no free host word for stream text in chip SRAM");
      }
      long floor = out.empty() ? 0 : out.back() + 2;
      // IQ space and payload staging are independent. Both capture
      // edges require a free FIFO entry (OTS-E-IQ-003). Wait until
      // the oldest payload has drained, including its padding units.
      // The two-cycle separation excludes an intervening capture.
      if (j >= depth)
        floor = std::max(floor, drained[j % depth] + 1 - skew);
      // On a rescheduled queue a burst can require several fetches before
      // the next reserved hole. Prefer the last slot one base period early.
      // Keep the ordinary latest deadline when no early slot fits the IQ.
      if (!eager && q < int(s.res.dense.size()) && s.res.dense[q]) {
        long early = std::min(start, a - Resources::holePeriod());
        while (early >= floor && !placement(q, early, j))
          --early;
        if (early >= floor) {
          auto copy = state;
          auto delivered = arrive(copy, early + delay, B, rate);
          bool fits = true;
          for (int i = 0; i < hi - lo; ++i) {
            int idx = std::lower_bound(cycles.begin(), cycles.end(), delivered[i]) - cycles.begin();
            int popped = idx ? table[idx - 1].end : 0;
            fits &= lo + i + 1 - popped <= iqUnits;
          }
          if (fits)
            start = early;
        }
      }
      long t = eager ? floor : start;
      if (eager) {
        while (t <= start && !placement(q, t, j)) ++t;
      } else {
        while (t >= floor && !placement(q, t, j)) --t;
      }
      if (t < floor || t > start)
        return fail(qn + ": no legal fetch cycle for block " + std::to_string(j) + " in cycles " +
                    std::to_string(floor) + ".." + std::to_string(start) + " (latest arrival " + std::to_string(a) +
                    "): the queue dispatches there or no stream pair, slice or R path is free");
      auto arr = arrive(state, t + delay, B, rate);
      drained[j % depth] = arr.back();
      for (int i = 0; i < hi - lo; ++i) {
        int idx = std::lower_bound(cycles.begin(), cycles.end(), arr[i]) - cycles.begin();
        int popped = idx ? table[idx - 1].end : 0;
        if (lo + i + 1 - popped > iqUnits) {
          st.message = qn + ": block " + std::to_string(j) + ", fetch at cycle " + std::to_string(t) +
                       ": a unit arrives in a full IQ (OTS-E-IQ-002)";
          return St::Full;
        }
      }
      if (q > LastMem || st.streamFetch.count(q)) {
        auto p = *streamPlan(q, t, j);
        for (int i = 0; i < 2; ++i) {
          int sl = i ? p.b : p.a;
          st.trialSlot.insert({sl, p.r + i});
          st.trialWords[sl]++;
          s.res.streamTake(p.row, p.stream, p.r + i + geometry().TMem - p.gw, p.gw + 1, p.gr);
        }
      }
      out.push_back(t);
    }
    return St::Ok;
  }

  St atCapacity(int q, std::vector<long> &fetches, int &equivalentFrom, bool eager = false) {
    fetches.clear();
    std::string qn = queueInfo(q)->name;
    // When the first parcel is patched, seed the fetch itself as the initial
    // parcel. Without this seed the fixed point has an empty initial image and
    // cannot start. An explicit NOP cannot provide a parcel boundary because
    // the assembler coalesces adjacent idle cycles into one NOP prefix.
    auto firstSite = st.firstSite.find(q);
    if (firstSite != st.firstSite.end() && !st.parcels[q].empty() && st.parcels[q].front().first == firstSite->second) {
      long bootstrap = firstSite->second / 2;
      while (bootstrap >= 0 && !placement(q, bootstrap, 0)) --bootstrap;
      if (bootstrap < 0) return fail(qn + ": no legal bootstrap fetch before the first patch site");
      fetches.push_back(bootstrap);
    }
    // Inserting fetch instructions changes the unit offsets of later fetches.
    // A long queue can propagate that correction through more than forty
    // blocks despite having ample bandwidth and IQ capacity. Convergence is a
    // property of the complete fetch state, not a fixed iteration budget.
    std::set<std::vector<long>> visited;
    while (visited.insert(fetches).second) {
      std::map<int, int> extra;
      for (long t : fetches)
        extra[t] += 1;
      auto table = tableOf(st.parcels[q], extra);
      std::vector<int> ends;
      for (const auto &r : table)
        ends.push_back(r.end);
      int cap = st.initialCap[q];
      auto fs = st.firstSite.find(q);
      if (fs != st.firstSite.end())
        for (const auto &r : table)
          if (r.cycle == fs->second)
            cap = std::min(cap, r.u0);
      int k = std::upper_bound(ends.begin(), ends.end(), cap) - ends.begin();
      if (k == 0)
        return fail(qn + (fs != st.firstSite.end() ? ": no text before the first patch site to hold a fetch"
                                                   : ": the first parcel does not fit the IQ"));
      st.capUsed[q] = cap;
      int iLen = ends[k - 1];
      // Every capacity from iLen to the current cap chooses this same
      // parcel boundary. Intersect these intervals across all fixed point
      // iterations and both placement directions, including patch sites.
      equivalentFrom = std::max(equivalentFrom, iLen);
      int m = (ends.back() - iLen + machine().fetchBlock - 1) / machine().fetchBlock;
      std::vector<long> nw;
      St r = times(q, table, iLen, m, fetches, nw, eager);
      if (r != St::Ok)
        return r;
      if (nw == fetches) {
        std::vector<int> cycles;
        for (const auto &row : table)
          cycles.push_back(row.cycle);
        for (size_t j = 0; j < fetches.size(); ++j) {
          int idx = std::lower_bound(cycles.begin(), cycles.end(), fetches[j]) - cycles.begin();
          if (ends[idx] > iLen + int(j) * machine().fetchBlock)
            return fail(qn + ": the fetch of block " + std::to_string(j) + " lies in its own block");
        }
        return St::Ok;
      }
      fetches = nw;
    }
    return fail(qn + ": the fetch plan repeats a nonconvergent state");
  }

  St initialImage(int q, std::vector<long> &fetches) {
    std::string earlierFailure;
    int errorSteps = 0;
    for (int cap = machine().iqUnits; cap >= 1; --cap) {
      st.initialCap[q] = cap;
      int equivalentFrom = 1;
      St r = atCapacity(q, fetches, equivalentFrom);
      if (r == St::Error) {
        // Latest-feasible placement can consume all slack before a burst and
        // strand a later block. Try prefetching into available IQ capacity;
        // the same arrival, ownership and self-fetch checks still apply.
        std::string latest = st.message;
        r = atCapacity(q, fetches, equivalentFrom, true);
        if (r == St::Full && earlierFailure.empty())
          earlierFailure = latest;
        if (r == St::Error)
          st.message = latest + "; eager fetch: " + st.message;
      }
      if (r == St::Ok)
        return St::Ok;
      if (r == St::Error) {
        if (equivalentFrom <= 1 || equivalentFrom >= cap || ++errorSteps >= 16) {
          if (!earlierFailure.empty())
            st.message = earlierFailure + "; initial-image fallback: " + st.message;
          return St::Error;
        }
        if (earlierFailure.empty())
          earlierFailure = st.message;
      } else if (r != St::Full || equivalentFrom == 1) {
        // An eager overflow may shrink the image below its first parcel. Keep
        // the original fetch-slot failure so the caller can add scheduling
        // holes; the final small-cap diagnostic alone would disable that retry.
        if (!earlierFailure.empty())
          st.message = earlierFailure + "; initial-image fallback: " + st.message;
        return r;
      }
      cap = equivalentFrom;
    }
    return fail("no initial image fits");
  }

  St plan(int q, std::vector<long> &fetches) {
    // A local page always occupies two aligned words on this slice.
    // A fetch inserted in an idle gap replaces at most one NOP unit.
    // Even before inserting any fetches, all text beyond the largest
    // possible initial image therefore gives a lower bound on storage.
    // This excludes only the local route. Stream pages use other slices.
    St r;
    int excess = size(q) - machine().iqUnits;
    int minBlocks = excess > 0 ? 1 + (excess - 1) / machine().fetchBlock : (st.firstSite.count(q) ? 1 : 0);
    bool localExhausted = false;
    if (q <= LastMem) {
      if (excess > 0 && !peek(q, 2, 1 + (excess - 1) / machine().fetchBlock)) {
        textCapacityEncountered = true;
        localExhausted = true;
        r = fail(std::string(queueInfo(q)->name) + ": no free word for text in its region");
      } else {
        localTextExhaustedAtMaxCap = false;
        r = initialImage(q, fetches);
        localExhausted = localTextExhaustedAtMaxCap;
      }
      if (r == St::Ok)
        return r;
      std::string local = st.message; // a dense SRAM schedule can have no two-cycle local-fetch gap
      st.streamFetch.insert(q);
      bool streamExhausted = false;
      if (minBlocks > 0 && streamBlockCapacity(q) < minBlocks) {
        textCapacityEncountered = true;
        streamExhausted = true;
        r = fail(std::string(queueInfo(q)->name) + ": no free host word for stream text in chip SRAM");
      } else {
        streamTextExhaustedAtMaxCap = false;
        r = initialImage(q, fetches);
        streamExhausted = streamTextExhaustedAtMaxCap;
      }
      if (r != St::Ok) {
        if (localExhausted && streamExhausted)
          chipTextExhausted = true;
        st.message = local + "; stream-fetch alternative: " + st.message;
      }
      return r;
    }
    if (minBlocks > 0 && streamBlockCapacity(q) < minBlocks) {
      textCapacityEncountered = true;
      chipTextExhausted = true;
      return fail(std::string(queueInfo(q)->name) + ": no free host word for stream text in chip SRAM");
    }
    streamTextExhaustedAtMaxCap = false;
    r = initialImage(q, fetches);
    if (r != St::Ok && streamTextExhaustedAtMaxCap)
      chipTextExhausted = true;
    return r;
  }

  // The parcels of a queue stay out of order until settle(): an insertion for each fetch is quadratic in a long image.
  void add(long c, int q, std::string text, int units) {
    bool nonWrite = llvm::StringRef(text).split(' ').first != "write";
    auto &parcels = st.parcels[q];
    unsettled.try_emplace(q, parcels.size());
    parcels.push_back({int(c), Parcel{units, nonWrite}});
    auto &busy = st.busy[q];
    if (size_t(c) >= busy.size())
      busy.resize(size_t(c) + 1);
    busy[size_t(c)] = true;
    st.added.push_back({int(c), q, std::move(text)});
  }

  void settle() {
    for (auto [q, sorted] : unsettled)
      mergeParcels(st.parcels[q], sorted);
    unsettled.clear();
  }

  bool commit(int q, const std::vector<long> &fetches) {
    bool ok = takeBlocks(q, fetches);
    settle();
    return ok;
  }

  bool takeBlocks(int q, const std::vector<long> &fetches) {
    std::vector<BlockRec> bl;
    for (size_t j = 0; j < fetches.size(); ++j) {
      long t = fetches[j];
      if (q <= LastMem && !st.streamFetch.count(q)) {
        auto a = take(q, 2);
        if (!a)
          return fail(std::string(queueInfo(q)->name) + ": no free word for text") == St::Ok;
        std::string name = "tx" + std::to_string(q) + "b" + std::to_string(j);
        st.externs.push_back({name, q, *a, 2});
        st.fetchSlot.insert({q, t});
        for (int th : {0, 1})
          for (long c : {t, t + 1})
            st.rSlot.insert({q, c, th});
        s.res.memTake(q, t, 'R', bankOf(*a));
        s.res.memTake(q, t + 1, 'R', bankOf(*a + 1));
        add(t, q, "ifetchm " + name, 1);
        bl.push_back({q, int(j), int(t), true, {{name, q, *a}}});
        continue;
      }
      auto p = streamPlan(q, t, j);
      if (!p)
        return fail(std::string(queueInfo(q)->name) + ": fetch " + std::to_string(j) + " at cycle " +
                    std::to_string(t) + " lost its resources") == St::Ok;
      BlockRec b{q, int(j), int(t), false, {}};
      for (int i = 0; i < 2; ++i) {
        int sl = i ? p->b : p->a;
        std::string nm = "tx" + std::to_string(q) + "b" + std::to_string(j) + (i ? "b" : "a");
        int addr = *take(sl, 1);
        st.externs.push_back({nm, sl, addr, 1});
        st.rSlot.insert({sl, p->r + i, 0});
        s.res.memTake(sl, p->r + i, 'R', bankOf(addr));
        s.res.streamTake(p->row, p->stream, p->r + i + geometry().TMem - p->gw, p->gw + 1, p->gr);
        add(p->r + i, sl, "read " + nm + ", " + rowChar(p->row) + ":" + std::to_string(p->stream) + ", 0x0", 2);
        b.tensors.push_back({nm, sl, addr});
      }
      st.insnSlot.insert({q, t});
      add(t, q, std::string("ifetch ") + rowChar(p->row) + ":" + std::to_string(p->stream), 1);
      bl.push_back(b);
    }
    st.blocks[q] = std::move(bl);
    return true;
  }

  bool run(std::string &error, bool all) {
    std::vector<int> over;
    for (const auto &[q, _] : st.parcels)
      if (size(q) > machine().iqUnits || st.firstSite.count(q))
        over.push_back(q);
    auto one = [&](int q) {
      std::vector<long> f;
      if (plan(q, f) != St::Ok || !commit(q, f)) {
        error = st.message;
        failed = q;
        return false;
      }
      return true;
    };
    std::set<int> skipped;
    auto skip = [&](int q) {
      skipped.insert(q);
      return all && !chipTextExhausted;
    };
    for (int q : over)
      if (q > LastMem && !one(q) && !skip(q))
        return false;
    // a stream fetch for a MEM queue adds host reads to another MEM queue: revisit until none overflows
    while (true) {
      int pending = -1;
      for (const auto &[q, _] : st.parcels)
        if (q <= LastMem && !st.blocks.count(q) && !skipped.count(q) && (size(q) > machine().iqUnits || st.firstSite.count(q))) {
          pending = q;
          break;
        }
      if (pending < 0)
        break;
      if (!one(pending) && !skip(pending))
        return false;
    }
    failures.assign(skipped.begin(), skipped.end());
    return skipped.empty();
  }

  int failed = -1; // the queue whose plan failed
  std::vector<int> failures;
  bool textCapacityEncountered = false;
  bool chipTextExhausted = false;
  bool localTextExhaustedAtMaxCap = false;
  bool streamTextExhaustedAtMaxCap = false;

private:
  Scheduler &s;
  PagerState &st;
  std::map<int, size_t> unsettled; // queue -> entries of its parcels that are in order
  const long fetchOffset = machine().time("ifetch").second - geometry().TMem;
};
} // namespace

bool Pager::plan(std::string &error, bool all) {
  failedQueue = -1;
  failedQueues.clear();
  textCapacityEncountered = false;
  chipTextExhausted = false;
  Planner p(s, *st);
  bool ok = p.run(error, all);
  if (!ok) {
    failedQueues = p.failures;
    failedQueue = p.failed;
    textCapacityEncountered = p.textCapacityEncountered;
    chipTextExhausted = p.chipTextExhausted;
  }
  return ok;
}

static std::string otsText(const std::vector<Insn> &a, const std::vector<Insn> &b, const std::vector<Extern> &ex) {
  std::vector<const Insn *> all;
  for (const auto &i : a)
    all.push_back(&i);
  for (const auto &i : b)
    all.push_back(&i);
  std::stable_sort(all.begin(), all.end(), [](const Insn *x, const Insn *y) { return x->cycle < y->cycle; });
  std::string out = ".arch opentsp-tsa\n.profile " + machine().asmName + "\n";
  for (const auto &e : ex)
    out += ".extern " + e.name + ", slice=" + std::to_string(e.slice) + ", addr=" + hex(e.addr) +
           ", size=" + hex(e.size) + "\n";
  out += ".section text\n";
  int cur = -1;
  for (const Insn *in : all) {
    if (in->cycle != cur) {
      if (cur >= 0)
        out += "}\n";
      out += "bundle @cycle=" + std::to_string(in->cycle) + " {\n";
      cur = in->cycle;
    }
    out += std::string("  ") + queueInfo(in->queue)->name + ": " + in->text + "\n";
  }
  if (cur >= 0)
    out += "}\n";
  return out;
}

std::string Pager::fullOts() const { return otsText(s.prog.insns, st->added, st->externs); }

bool Pager::cut(llvm::StringRef qlines, std::string &ots, std::vector<TextWord> &words, std::string &error) {
  std::map<int, std::vector<uint32_t>> units;
  llvm::SmallVector<llvm::StringRef, 0> lines;
  qlines.split(lines, '\n', -1, false);
  for (llvm::StringRef line : lines) {
    if (!line.consume_front("Q "))
      continue;
    auto [qs, rest] = line.split(' ');
    int q;
    if (qs.getAsInteger(16, q)) { // the queue id is hex
      error = "a Q line without a queue: " + line.str();
      return false;
    }
    llvm::SmallVector<llvm::StringRef, 0> us;
    rest.split(us, ' ', -1, false);
    for (auto u : us) {
      uint32_t v;
      if (u.getAsInteger(16, v)) {
        error = "a Q line unit that is not hex: " + u.str();
        return false;
      }
      units[q].push_back(v);
    }
  }
  // the model's unit counts must be the assembler's
  for (const auto &[q, ps] : st->parcels) {
    auto t = tableOf(ps);
    int n = t.empty() ? 0 : t.back().end;
    if ((int)units[q].size() != n) {
      error = std::string(queueInfo(q)->name) + ": the lowering has " + std::to_string(units[q].size()) +
              " units, the pager counted " + std::to_string(n);
      return false;
    }
  }
  std::map<int, int> cutAt;
  const int B = machine().fetchBlock;
  std::map<int, int> imageLen;
  for (const auto &[q, bl] : st->blocks) {
    auto table = tableOf(st->parcels[q]);
    std::vector<int> ends;
    for (const auto &r : table)
      ends.push_back(r.end);
    int cap = st->capUsed.count(q) ? st->capUsed[q] : st->initialCap[q];
    int k = std::upper_bound(ends.begin(), ends.end(), cap) - ends.begin();
    int iLen = ends[k - 1];
    const auto &u = units[q];
    int tail = u.size() - iLen;
    if ((int)bl.size() != (tail + B - 1) / B) {
      error = std::string(queueInfo(q)->name) + ": " + std::to_string(bl.size()) + " fetches for " +
              std::to_string(tail) + " units of text";
      return false;
    }
    for (size_t j = 0; j < bl.size(); ++j) {
      std::vector<uint8_t> data;
      for (int i = 0; i < B; ++i) {
        size_t at = iLen + j * B + i;
        uint32_t v = at < u.size() ? u[at] : Pad;
        for (int b = 0; b < 4; ++b)
          data.push_back((v >> (8 * b)) & 0xFF);
      }
      const auto &blk = bl[j];
      if (blk.local) {
        auto [nm, sl, addr] = blk.tensors[0];
        words.push_back({sl, addr, data});
      } else {
        auto [na, sa, aa] = blk.tensors[0];
        auto [nb, sb, ab] = blk.tensors[1];
        if (data.size() < size_t(2 * geometry().VL))
          data.resize(size_t(2 * geometry().VL), 0);
        words.push_back({sa, aa, std::vector<uint8_t>(data.begin(), data.begin() + geometry().VL)});
        words.push_back({sb, ab, std::vector<uint8_t>(data.begin() + geometry().VL, data.begin() + 2 * geometry().VL)});
      }
    }
    cutAt[q] = table[k].cycle;
    imageLen[q] = iLen;
  }
  // the patch sites: each read's unit index in its queue's lowering (the text order of otsText: per cycle the
  // scheduled instructions, then the pager's), then its block, word and byte
  patches.clear();
  std::map<std::tuple<int, long, bool>, const Scheduler::PatchSite *> siteAt; // (slice, cycle, write)
  for (const auto &p : s.patchSites)
    siteAt[{p.slice, p.cycle, p.write}] = &p;
  std::map<int, std::vector<const Insn *>> byQueue;
  {
    std::vector<const Insn *> all;
    for (const auto &i : s.prog.insns)
      all.push_back(&i);
    for (const auto &i : st->added)
      all.push_back(&i);
    std::stable_sort(all.begin(), all.end(), [](const Insn *x, const Insn *y) { return x->cycle < y->cycle; });
    for (const Insn *i : all)
      if (st->firstSite.count(i->queue))
        byQueue[i->queue].push_back(i);
  }
  for (auto &[q, list] : byQueue) {
    long n = 0, prev = -1;
    const auto &u = units[q];
    const auto &bl = st->blocks[q];
    for (const Insn *in : list) {
      if (in->cycle != prev) {
        long gap = in->cycle - prev - 1;
        if (gap > 0)
          n += (gap + machine().nopMax - 1) / machine().nopMax;
        prev = in->cycle;
      }
      bool isRead = llvm::StringRef(in->text).starts_with("read "), isWrite = llvm::StringRef(in->text).starts_with("write ");
      auto it = (isRead || isWrite) ? siteAt.find({q, in->cycle, isWrite}) : siteAt.end();
      if (it != siteAt.end()) {
        const auto &p = *it->second;
        // a read's first unit: opcode 0x1000 in bits 31..16 (a write's 0x1040; bit 21: the thread), the 16-bit
        // address field below
        uint32_t op = isWrite ? 0x10400000u : 0x10000000u;
        if (n >= (long)u.size() || (u[n] & 0x7FFF0000u) != op || int(u[n] & 0xFFFF) != p.base) {
          error = std::string(queueInfo(q)->name) + ": patch site at cycle " + std::to_string(p.cycle) +
                  " is not the read the lowering has at unit " + std::to_string(n);
          return false;
        }
        long off = n - imageLen[q];
        if (off < 0) {
          error = std::string(queueInfo(q)->name) + ": patch site at cycle " + std::to_string(p.cycle) + " is in the initial image";
          return false;
        }
        const BlockRec &blk = bl[off / B];
        int w = off % B;
        const int U = geometry().VL / 4; // text units per word
        PatchLoc loc{0, 0, 0, u[n], p.base, p.arg, p.scale};
        if (blk.local) {
          loc.slice = std::get<1>(blk.tensors[0]);
          loc.addr = std::get<2>(blk.tensors[0]) + w / U;
          loc.byte = (w % U) * 4;
        } else {
          const auto &t = blk.tensors[w < U ? 0 : 1];
          loc.slice = std::get<1>(t);
          loc.addr = std::get<2>(t);
          loc.byte = (w % U) * 4;
        }
        patches.push_back(loc);
      }
      n += unitsOf(q, in->text);
    }
  }
  if (patches.size() != s.patchSites.size()) {
    error = "paging: located " + std::to_string(patches.size()) + " of " + std::to_string(s.patchSites.size()) + " patch sites";
    return false;
  }
  std::vector<Insn> keepA, keepB;
  auto kept = [&](const Insn &i) {
    auto it = cutAt.find(i.queue);
    return it == cutAt.end() || i.cycle < it->second;
  };
  for (const auto &i : s.prog.insns)
    if (kept(i))
      keepA.push_back(i);
  for (const auto &i : st->added)
    if (kept(i))
      keepB.push_back(i);
  ots = otsText(keepA, keepB, st->externs);
  return true;
}
