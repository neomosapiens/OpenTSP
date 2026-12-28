// SPDX-License-Identifier: Apache-2.0
// IR-4 scheduling for affine runs of physical vectors. The only inputs to
// instruction selection are the tiled SSA function, its layout and the
// active machine. No framework objects or model weights are evaluated here.
#include "tspc/IR/WindowSchedule.h"
#include "StreamPlacement.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Sched/Sched.h"
#include "tspc/Tile/ScheduleCode.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/bit.h"
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

using namespace mlir;
namespace tspc::ir {
namespace {
using sched::geometry;
using sched::hex;
using sched::machine;
using std::string;
using std::to_string;
using std::vector;
using Code = tile::CodeAttr;
using namespace windows;

struct Unavailable {
  string reason;
};
void need(bool ok, const Twine &why) {
  if (!ok)
    throw Unavailable{why.str()};
}

int latency(StringRef text) {
  auto [op, types] = text.split('.');
  auto [first, second] = types.split('.');
  StringRef type = op == "reduce" || op == "cmp" ? second : first;
  auto time = machine().findTime(op, type);
  need(time && !time->second, "unsupported timing for " + text);
  return time->first;
}
int gapAt(int q, char row, bool write) {
  need(q >= 0 && q < int(machine().queueById.size()) && machine().queueById[q], "unknown station");
  int g = gap(q, row == 'W', write);
  need(g >= 0, "station missing on this row");
  return g;
}
int readDate(int q, char row, int unit) {
  int d = gapAt(unit, row, false) - gapAt(q, row, true);
  need(d > 0, "backwards SRAM operand");
  return -d - geometry().TMem;
}
int writeDate(int q, char row, int unit) {
  int d = gapAt(q, row, false) - gapAt(unit, row, true);
  need(d > 0, "backwards SRAM result");
  return d;
}

struct Axis {
  int n, step, wait = 0;
  auto key() const { return std::tie(n, step, wait); }
  bool operator<(const Axis &z) const { return key() < z.key(); }
  bool operator==(const Axis &z) const { return key() == z.key(); }
};
using Axes = vector<Axis>;
int extent(const Axes &axes) {
  int n = 1;
  for (auto a : axes) {
    need(a.n > 0 && a.n <= std::numeric_limits<int>::max() / n, "invalid iteration extent");
    n *= a.n;
  }
  return n;
}
struct Span {
  int q = -1, addr = 0, width = 0;
  Axes axes;
  Span() = default;
  Span(int q, int a, int w, int n = 1) : q(q), addr(a), width(w), axes{{n, 1}} {}
  int size() const { return extent(axes); }
  Span view(int offset, Axes dims) const {
    Span r = *this;
    r.addr += offset;
    r.axes = std::move(dims);
    return r;
  }
  Span plane(int i, int w) const {
    need(i >= 0 && i + w <= width, "plane overrun");
    Span r = *this;
    r.q += i;
    r.width = w;
    return r;
  }
  bool overlaps(const Span &o) const { return q < o.q + o.width && o.q < q + width; }
  auto key() const { return std::tie(q, addr, width, axes); }
  bool operator<(const Span &s) const { return key() < s.key(); }
  bool operator==(const Span &s) const { return key() == s.key(); }
  bool operator!=(const Span &s) const { return !(*this == s); }
};

// DMA addresses are in native vectors. The two index strides refer to
// the high and low parts of the counter, split at the vector boundary.
struct Transfer {
  int base = -1;
  Axes levels;
  int index = 0, major = 0, minor = 0;
  bool lane = false;
  int count() const { return base < 0 ? 2 : extent(levels); }
  SmallVector<int64_t> encode(int date) const {
    SmallVector<int64_t> a = {date, base, index, major, minor, lane};
    need(levels.size() <= 4 && base < (1 << 25) && major < (1 << 25) && minor < (1 << 25), "DMA field overflow");
    for (auto d : levels) {
      need(d.n > 0 && d.n < (1 << 20) && d.step >= 0 && d.step < 4096, "DMA stride or trip count");
      a.push_back(d.n);
      a.push_back(d.step);
    }
    return a;
  }
};
Transfer words(int a, int count) { return {a, {{count, 1}}}; }
using Event = std::pair<int, string>;
using Events = vector<Event>;

int units(int q, StringRef op) {
  if (op.starts_with("repeat ") || op.starts_with("ifetch ") || op.starts_with("pci_"))
    return 1;
  return q >= geometry().MxmBase && q < geometry().MxmBase + 12 ? 1 : 2;
}
int encodedSize(int q, const Events &ev) {
  int size = 0, last = -1;
  bool repeating = false;
  for (const auto &[t, op] : ev) {
    bool rep = StringRef(op).starts_with("repeat ");
    need(t > last, "collision on queue " + Twine(q));
    if (!rep || !repeating)
      size += (t - last - 1 + machine().nopMax - 1) / machine().nopMax;
    size += units(q, op);
    last = t;
    repeating = rep;
  }
  return size;
}

struct Stage {
  string role;
  std::map<int, Events> code;
  std::map<int, Transfer> in, out;
  int last = 0;
  explicit Stage(string role) : role(std::move(role)) {}
  void at(int q, int t, string op) {
    need(t >= 0 && t < (1 << WordBits), "dispatch outside stage clock");
    last = std::max(last, t);
    code[q].emplace_back(t, std::move(op));
  }
  void repeat(int q, int t, string op, int count, int stride = 1) {
    need(stride > 0 && stride <= 16 && count > 0, "invalid issue repeat");
    at(q, t, std::move(op));
    for (int n = count - 1; n > 0;) {
      int d = std::min(n, 4095);
      at(q, t + 1, "repeat " + hex(d) + ", " + hex(stride - 1));
      t += d * stride;
      n -= d;
    }
    last = std::max(last, t);
  }
  int mem(int q, int t, bool store, int addr, const string &operand, Axes dims) {
    // Fold affine steps into the four carry counters. Adjacent fields
    // distinguish a zero carry from a missing outer loop.
    int lo = addr, hi = addr;
    dims.erase(std::remove_if(dims.begin(), dims.end(), [](Axis a) { return a.n == 1; }), dims.end());
    need(dims.size() <= 4, "address loop rank");
    int next = t, prior = 0, duration = 1;
    at(q, next++, string(store ? "write " : "read ") + hex(addr) + ", " + operand + ", 0x0");
    for (auto a : dims) {
      need(a.n > 1 && a.n <= 65535 && a.wait >= 0 && a.wait <= 65535, "address loop extent");
      if (a.wait)
        at(q, next++, "countdown " + hex(a.wait));
      int inc = a.step - prior;
      need(std::abs(inc) < machine().words, "address loop carry");
      if (inc || dims.size() > 1 || (!a.wait && a.n == 2))
        at(q, next++, "step " + hex(inc & 65535));
      if (a.n != 2)
        at(q, next++, "iterations " + hex(a.n));
      int range = a.step * (a.n - 1);
      hi += std::max(0, range);
      lo += std::min(0, range);
      prior += range;
      need(int64_t(a.n) * (duration + a.wait) <= (1 << WordBits), "address loop time");
      duration = a.n * (duration + a.wait);
    }
    need(lo >= 0 && hi < machine().words && machine().present(q), "invalid SRAM window");
    last = std::max(last, t + duration - 1);
    return next;
  }
  void io(bool write, int t, int count, Transfer desc) {
    auto &channel = write ? out : in;
    need(desc.count() == count && (channel.empty() || channel.rbegin()->first + channel.rbegin()->second.count() <= t),
         "invalid DMA extent or conflict");
    channel.emplace(t, std::move(desc));
  }
  int iq() {
    int peak = 0;
    for (auto &[q, ev] : code) {
      llvm::sort(ev);
      peak = std::max(peak, encodedSize(q, ev));
    }
    return peak;
  }
};

struct Access {
  int q, offset;
  bool write;
  Span ref;
  string stream;
  int period = 1;
};

struct VectorBatch : Stage {
  enum { Input = 256, Output, Alu, Ret, Map, Copy, Channels };
  std::array<int, Channels> after{};
  std::map<std::pair<int, int>, int> loaded;
  explicit VectorBatch(string tag = "vector") : Stage(std::move(tag)) {}
  int earliest(const vector<Access> &jobs) const {
    int t = 0;
    for (const auto &j : jobs)
      t = std::max(t, after[j.q] - j.offset);
    return t;
  }
  void issue(int t, const vector<Access> &jobs) {
    for (auto &j : jobs) {
      Axes dims;
      for (auto a : j.ref.axes)
        if (a.n > 1)
          dims.push_back({a.n, a.step, dims.empty() ? j.period - 1 : 0});
      int date = t + j.offset;
      need(date >= after[j.q], "conflicting vector accesses");
      int end = mem(j.q, date, j.write, j.ref.addr, j.stream, dims);
      after[j.q] = std::max(end, date + j.ref.size() * j.period);
    }
  }
  void receive(Span dst, Transfer desc) {
    constexpr int rx = 128;
    int n = dst.size() * dst.width;
    vector<Access> jobs;
    for (int i = 0; i < dst.width; ++i)
      jobs.push_back({dst.q + i, i + geometry().TRecv + writeDate(dst.q + i, 'E', rx), true, dst, "E:24", dst.width});
    int t = std::max(after[Input], earliest(jobs));
    issue(t, jobs);
    repeat(rx, t, "pci_receive E:24", n);
    after[Input] = t + std::max(2, n);
    io(false, t, n, desc);
  }
  void send(Span src, Transfer desc) {
    constexpr int tx = 126;
    int n = src.size() * src.width;
    vector<Access> jobs;
    for (int i = 0; i < src.width; ++i)
      jobs.push_back({src.q + i, i + readDate(src.q + i, 'W', tx), false, src, "W:30", src.width});
    int t = std::max(after[Output], earliest(jobs));
    issue(t, jobs);
    repeat(tx, t, "pci_send W:30", n);
    after[Output] = t + std::max(2, n);
    io(true, t, n, desc);
  }

  void alu(const string &op, Span result, const vector<Span> &args) {
    const auto &v = geometry().VxmQ;
    auto load = [&](int q) {
      auto i = code.find(q);
      return i == code.end() ? size_t(0) : i->second.size();
    };
    int unit = *std::min_element(v.begin(), v.end(), [&](int a, int b) { return load(a) < load(b); });
    int date = latency(op), n = result.size();
    vector<Access> jobs;
    std::map<Span, string> sources;
    string out = result.q >= Hemisphere ? "E" : "W", text = op + " " + out + ":12";
    for (const auto &x : args) {
      need(x.size() == n, "inconsistent ALU shape for " + op);
      if (!sources.count(x)) {
        char row = x.q >= Hemisphere ? 'W' : 'E';
        int stream = sources.size() * 4;
        sources[x] = string(1, row) + ":" + to_string(stream);
        for (int i = 0; i < x.width; ++i)
          jobs.push_back(
              {x.q + i, readDate(x.q + i, row, unit), false, x, string(1, row) + ":" + to_string(stream + i)});
      }
      text += ", " + sources.at(x);
    }
    for (int i = 0; i < result.width; ++i)
      jobs.push_back(
          {result.q + i, date + writeDate(result.q + i, out[0], unit), true, result, out + ":" + to_string(12 + i)});
    int t = std::max({after[Alu], after[Ret] - date, earliest(jobs)});
    issue(t, jobs);
    repeat(unit, t, text, n);
    after[Alu] = t + n;
    after[Ret] = t + date + n;
  }
  // Direct SRAM-to-SRAM copies use their own stream group. A producer
  // need not pass through a vector ALU to change SRAM banks. Reserve the
  // streams through the last sink to prevent a following wave overtaking.
  void copy(Span src, Span dst) {
    need(src.size() == dst.size() && src.width == dst.width && src.width <= 4, "inconsistent copy extent");
    need(!src.overlaps(dst), "copy requires independent memory queues");
    vector<Access> jobs;
    int travel = 0;
    for (int i = 0; i < src.width; ++i) {
      int a = src.q + i, z = dst.q + i;
      auto distance = [&](char row) { return gapAt(z, row, false) - gapAt(a, row, true); };
      char row = distance('E') > 0 ? 'E' : 'W';
      int flight = distance(row) + geometry().TMem;
      need(flight > geometry().TMem, "unreachable replica");
      string stream = string(1, row) + ":" + to_string(16 + i);
      jobs.push_back({a, 0, false, src, stream});
      jobs.push_back({z, flight, true, dst, stream});
      travel = std::max(travel, flight);
    }
    int t = std::max(after[Copy], earliest(jobs));
    issue(t, jobs);
    after[Copy] = t + src.size() + travel;
  }

  void loadMap(Span src, int id, int unit) {
    vector<Access> jobs = {{src.q, readDate(src.q, 'W', unit), false, src, "W:22"}};
    int t = std::max({after[Map], after[unit], earliest(jobs)});
    issue(t, jobs);
    at(unit, t, "loadmap " + hex(id) + ", W:22");
    after[unit] = after[Map] = t + 1;
    loaded[{unit, id}] = t + latency("loadmap") + 1;
  }
  void turn(Span src, Span dst, bool broadcast, Span map) {
    int n = src.size(), f = broadcast ? 116 : 124, id = broadcast ? 1 : 0;
    need(n == dst.size() && src.width == dst.width, "bad switch shape");
    if (!loaded.count({f, id}))
      loadMap(map, id, f);
    for (int i = 0; i < src.width; ++i) {
      int a = src.q + i, b = dst.q + i, lastUnit = broadcast ? 122 : f;
      int delta = broadcast ? latency("distribute") + gapAt(122, 'W', false) - gapAt(f, 'W', true) : 0;
      vector<Access> jobs = {{a, readDate(a, 'W', f), false, src, broadcast ? "W:28" : "W:20"},
                             {b, delta + latency(broadcast ? "shift" : "permute") + writeDate(b, 'E', lastUnit), true,
                              dst, broadcast ? "E:28" : "E:20"}};
      int t = std::max({after[f], loaded.at({f, id}), after[lastUnit] - delta, earliest(jobs)});
      issue(t, jobs);
      if (broadcast) {
        repeat(f, t, "distribute W:28, 0x1, W:29", n);
        repeat(122, t + delta, "shift W:29, up, 0x0, E:28", n);
      } else
        repeat(f, t, "permute W:20, 0x0, E:20", n);
      after[f] = t + n;
      after[lastUnit] = t + n + delta;
    }
  }
  void column(Span src, Span maps, Transfer desc) {
    int half = geometry().VL / 2;
    need(src.width == 2 && maps.size() == half, "invalid scatter shape");
    after[Map] = std::max(after[Map], after[124] + latency("permute") + 1);
    for (int j = 0; j < half; ++j)
      loadMap(maps.view(j, {{1, 0}}), j, 116);
    int n = src.size() * 2;
    int d = gapAt(122, 'W', false) - gapAt(116, 'W', true) + latency("distribute");
    int tx = d + latency("shift") + gapAt(140, 'E', false) - gapAt(122, 'E', true);
    Axes dims = src.axes;
    dims.push_back({half, 0});
    vector<Access> jobs;
    for (int i = 0; i < 2; ++i) {
      int q = src.q + i;
      jobs.push_back({q, readDate(q, 'W', 116) + i, false, src.view(0, dims), "W:26", 2});
    }
    int t = std::max({earliest(jobs), loaded.at({116, half - 1}), after[Output] - tx});
    issue(t, jobs);
    for (int j = 0; j < half; ++j)
      repeat(116, t + j * n, "distribute W:26, " + hex(j) + ", W:27", n);
    repeat(122, t + d, "shift W:27, up, 0x0, E:26", half * n);
    repeat(140, t + tx, "pci_send E:26", half * n);
    after[116] = t + half * n;
    after[122] = t + d + half * n;
    after[Output] = t + tx + half * n;
    loaded.erase({116, 1});
    io(true, t + tx, half * n, desc);
  }
};

struct Pool {
  int q;
  vector<Events> pages;
  // Key pages by issue offsets from the preceding instruction fetch.
  std::map<vector<Events>, int> offsets;
  int save(const vector<Events> &sequence) {
    if (auto i = offsets.find(sequence); i != offsets.end())
      return i->second;
    int a = pages.size() * 2;
    pages.insert(pages.end(), sequence.begin(), sequence.end());
    need(pages.size() * 2 <= size_t(machine().words), "instruction refill table overflow");
    offsets[sequence] = a;
    return a;
  }
  void deliver(Stage &s, int dest, const vector<int> &dates, const vector<Events> &bodies, int period) {
    need(!dates.empty() && dates.size() == bodies.size(), "invalid page count");
    int travel = gapAt(dest, 'W', false) - gapAt(q, 'W', true);
    need(travel > 0, "upstream refill");
    int base = dates.front() - travel - geometry().TMem, n = bodies.size();
    int step = n > 1 ? dates[1] - dates[0] : 0;
    int cycles = (n - 1) / period, depth = cycles * period;
    for (int i = 0; i < n; ++i) {
      need(dates[i] == dates.front() + step * i, "non-affine page sequence");
      if (i < depth)
        need(bodies[i] == bodies[i % period], "non-periodic page sequence");
    }
    auto emit = [&](int i, int count, int times) {
      if (!count || !times)
        return;
      int address = save(vector<Events>(bodies.begin() + i, bodies.begin() + i + count));
      Axes dims = {{2, 1}};
      if (count > 1)
        dims.push_back({count, 2, step - 2});
      if (times > 1)
        dims.push_back({times, 0, count > 1 ? 0 : step - 2});
      s.mem(q, base + i * step, false, address, "W:18", dims);
    };
    emit(0, period, cycles);
    emit(depth, n - depth, 1);
  }
};

struct Planner {
  ModuleOp module;
  Builder b;
  const sched::Machine &m;
  const sched::Geometry &g;
  DictionaryAttr layout;
  Route route;
  std::array<Pool, 2> pools;
  int delay, phase;
  bool optimize;
  int vl, half, base;
  int prompt = 0;
  std::set<Span> live;
  vector<int> quads;
  vector<Stage> stages;
  VectorBatch current;
  Span exchange, broadcast, masks16, masks32;
  vector<std::pair<Span, Transfer>> boot;
  string constants;
  std::map<string, int> assigned;
  DenseMap<Value, Span> env;
  DenseMap<Value, int> uses;
  DenseMap<Value, int> ddr;
  std::map<std::pair<int, int>, int> ramps;
  bool usesAge = false;
  int peak = 0;

  Planner(ModuleOp mod, Route chosen, int accDelay, int fetchPhase, bool optimized)
      : module(mod), b(mod), m(machine()), g(geometry()), layout(mod->getAttrOfType<DictionaryAttr>("tsp.layout")),
        route(std::move(chosen)), pools{{{route.west + 2}, {route.west + 3}}}, delay(accDelay), phase(fetchPhase),
        optimize(optimized), vl(g.VL), half(vl / 2), base(layout.getAs<StringAttr>("data").size() / vl) {
    for (int q = 0; q < 2 * Hemisphere; q += 4)
      if (m.present(q) && q != route.west && q != route.east)
        quads.push_back(q);
    need(quads.size() >= 4, "insufficient free quads");
    // Reserve fixed registers at the top of the scratch arena. Only
    // words below this area can hold live SSA values.
    int top = m.words - 4;
    exchange = Span(quads[1], top - 2, 1);
    broadcast = Span(quads[0], top - half, 1, half);
    masks16 = Span(quads[2], top - 4, 2, 2);
    masks32 = Span(quads[2], top - 2, 4);
    string swap, maps, mask16, mask32;
    for (int l = 0; l < vl; ++l)
      swap += char(l ^ half);
    for (int i = 0; i < half; ++i)
      maps += string(vl, char(i));
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 2; ++k)
        for (int l = 0; l < vl; ++l)
          mask16 += ((l / half) == j ? char(-1) : 0);
    for (int k = 0; k < 4; ++k)
      for (int l = 0; l < vl; ++l)
        mask32 += l < half ? char(-1) : 0;
    for (auto &[reg, value] :
         vector<std::pair<Span, string>>{{exchange, swap}, {broadcast, maps}, {masks16, mask16}, {masks32, mask32}})
      boot.emplace_back(reg, words(intern(value), reg.size() * reg.width));
  }
  Span x(int n) const { return Span(route.west, 0, 2, n); }
  Span y(int n) const { return Span(route.east, 0, 4, n); }
  int intern(const string &block) {
    need(block.size() % vl == 0, "misaligned vector constant");
    if (auto it = assigned.find(block); it != assigned.end())
      return it->second;
    int addr = base + constants.size() / vl;
    constants += block;
    return assigned[block] = addr;
  }
  int vectors(Value v) const { return cast<VectorType>(v.getType()).getShape()[0]; }
  Span take(int n, int width, const vector<Span> &avoid = {}) {
    std::pair<int, int> best{m.words, -1};
    for (int q : quads) {
      if (llvm::any_of(avoid, [&](auto &p) { return q <= p.q && p.q < q + 4; }))
        continue;
      int a = 0;
      for (const auto &s : live)
        if (s.q == q) {
          if (a + n <= s.addr)
            break;
          a = std::max(a, s.addr + s.size());
        }
      if (a + n <= m.words - 4 - half)
        best = std::min(best, {a, q});
    }
    need(n > 0 && best.second >= 0,
         "no scratch window for " + Twine(n) + " vectors, " + Twine(live.size()) + " live intervals");
    Span r(best.second, best.first, width, n);
    live.insert(r);
    int used = 0;
    for (auto &s : live)
      used += s.size() * s.width;
    peak = std::max(peak, used);
    return r;
  }
  void release(Span s) { live.erase(s); }
  void publish(Stage stage) {
    need(stage.iq() <= m.iqUnits && stage.last < (1 << WordBits), "stage exceeds IQ or time");
    need(stage.in.size() < 256 && stage.out.size() < 256, "too many DMA descriptors");
    stages.push_back(std::move(stage));
  }
  void flush(string role = "vector") {
    if (!current.code.empty())
      publish(std::move(current));
    current = VectorBatch(std::move(role));
  }
  template <class F> void emit(F fn) {
    // Cut only at an SRAM boundary. Switch maps are private to a launch.
    VectorBatch next = current;
    fn(next);
    if (next.iq() > m.iqUnits || next.last >= (1 << WordBits)) {
      auto role = current.role;
      flush(role);
      fn(current);
      need(current.iq() <= m.iqUnits && current.last < (1 << WordBits), "single vector operation overflows IQ");
    } else
      current = std::move(next);
  }

  void receive(Span s, Transfer d) {
    emit([&](auto &v) { v.receive(s, d); });
  }
  Span load(int addr, int n, int w, const vector<Span> &avoid = {}) {
    auto dst = take(n, w, avoid);
    receive(dst, words(addr, n * w));
    return dst;
  }
  string uniform(uint32_t bits, int width = 4) {
    string bytes;
    for (int k = 0; k < width; ++k)
      bytes += string(vl, char(bits >> (8 * k)));
    return bytes;
  }
  Span constant(uint32_t bits, int width = 4, const vector<Span> &avoid = {}) {
    return load(intern(uniform(bits, width)), 1, width, avoid);
  }
  Span indices(int start, int n = 1) {
    string raw;
    for (int j = 0; j < n; ++j)
      for (int p = 0; p < 2; ++p)
        for (int i = 0; i < vl; ++i)
          raw += char((start + vl * j + i) >> (p * 8));
    return load(intern(raw), n, 2);
  }
  Span duplicate(Span src, vector<Span> avoid = {}, Span dst = {}) {
    if (dst.q < 0) {
      avoid.push_back(src);
      dst = take(src.size(), src.width, avoid);
    }
    emit([&](auto &v) { v.copy(src, dst); });
    return dst;
  }
  Span op(const string &name, vector<Span> args, int width = 4, Span dst = {}) {
    int n = 0;
    vector<Span> held, moves;
    if (dst.q >= 0)
      held.push_back(dst);
    std::map<Span, Span> selected;
    // When two sources share a bank, copy the smaller operand before
    // broadcasting it. The logical operand order is unchanged.
    auto byCost = args;
    std::stable_sort(byCost.begin(), byCost.end(),
                     [](const Span &a, const Span &b) { return a.size() * a.width > b.size() * b.width; });
    for (const auto &x : byCost) {
      need(x.q >= 0, "absent vector operand for " + name);
      n = std::max(n, x.size());
      if (selected.count(x))
        continue;
      Span item = x;
      if (llvm::any_of(held, [&](auto &y) { return x.overlaps(y); })) {
        item = duplicate(x, held);
        moves.push_back(item);
      }
      held.push_back(item);
      selected[x] = item;
    }
    if (dst.q < 0)
      dst = take(n, width, held);
    for (auto &x : args) {
      x = selected.at(x);
      if (x.size() == 1 && n != 1)
        x = x.view(0, {{n, 0}});
    }
    emit([&](auto &v) { v.alu(name, dst, args); });
    for (auto &s : moves)
      release(s);
    return dst;
  }
  Span turn(Span src, bool broadcastFirst = false) {
    auto dst = take(src.size(), src.width, {src});
    emit([&](auto &v) { v.turn(src, dst, broadcastFirst, broadcastFirst ? broadcast.view(0, {{1, 0}}) : exchange); });
    return dst;
  }
  Span across(StringRef name, Span value, StringRef type = "f32") {
    auto part = op(("reduce." + name + "." + type).str(), {value});
    auto other = turn(part);
    auto both = op((name + "." + type).str(), {part, other});
    release(part);
    release(other);
    auto answer = turn(both, true);
    release(both);
    return answer;
  }
  // The source tensor is striped into physical columns, batches innermost.
  // This preserves the same binary tree for every independent reduction.
  Span fold(const string &kind, Span input, int rows, const string &type = "f32") {
    auto prev = input;
    need(rows > 0 && prev.size() % rows == 0, "missing fold rows");
    // A paired batched product may still be a transposed address walk.
    // Apply it once before slicing contiguous halves of the reduction.
    if (prev.size() > rows && (prev.axes.size() != 1 || prev.axes.front().step != 1))
      prev = duplicate(input);
    for (int n = prev.size() / rows; n > 1;) {
      need(n % 2 == 0, "non-binary fold");
      n /= 2;
      int k = n * rows;
      auto next = op(kind + "." + type, {prev.view(0, {{k, 1}}), prev.view(k, {{k, 1}})}, input.width);
      if (prev != input)
        release(prev);
      prev = next;
    }
    return prev;
  }
  Span reduce(StringRef kind, Span value, int rows) {
    string alu = kind == "maximum" ? "max" : "add";
    auto v = fold(alu, value, rows);
    auto y = across(alu, v);
    if (v != value)
      release(v);
    if (kind == "mean") {
      float factor = 1.0f / (vl * (value.size() / rows));
      auto scale = constant(llvm::bit_cast<uint32_t>(factor), 4, {y});
      auto z = op("mul.f32", {y, scale});
      release(scale);
      release(y);
      return z;
    }
    return y;
  }

  // Generate instruction pages as relative issue times. Addresses are
  // frozen here. The assembler later resolves only the opcode bits.
  void pages(Stage &s, int q, int blocks, int cols, bool pair, int stride, const Events &ops, Pool &pool) {
    int per = pair ? 4 : 2;
    if (blocks * per <= m.iqUnits) {
      for (auto &[t, op] : ops)
        s.at(q, t, op);
      return;
    }
    int width = (m.fetchBlock - 2) / per;
    need(width > 0, "undersized fetch block");
    // Reduce the period of a phase table if its distinct words would
    // overflow a slice. The power-of-two divisor is a legal fallback.
    if (!optimize || (cols / std::gcd(cols, width)) * 2 > m.words / 8)
      width = llvm::bit_floor(unsigned(width));
    int fetched = blocks / width - 1, prefix = blocks - width * fetched;
    int refill = pair ? 4 : phase;
    need(stride - refill > m.fetchLatency + 1 + (m.fetchBlock + m.fetchRate - 1) / m.fetchRate, "late page");
    vector<int> dates;
    vector<Events> records;
    int prev = -1;
    for (int i = 0; i <= fetched; ++i) {
      int start = i ? prefix + (i - 1) * width : 0, end = prefix + i * width;
      auto first = ops.begin() + start * (pair ? 2 : 1), last = ops.begin() + end * (pair ? 2 : 1);
      Events body(first, last);
      if (i != fetched) {
        int date = ops[(end - 1) * (pair ? 2 : 1)].first + refill;
        dates.push_back(date);
        body.emplace_back(date, "ifetch W:18");
        llvm::sort(body); // An interleaved second accumulator can issue after this fetch.
      }
      appendPage(s, q, body, i, prev, records);
    }
    pool.deliver(s, q, dates, records, q == g.MxmQ[0][1] ? 1 : cols / std::gcd(width, cols));
  }
  void appendPage(Stage &s, int q, const Events &body, int i, int &prev, vector<Events> &records) {
    if (!i) {
      for (auto &[t, op] : body)
        s.at(q, t, op);
    } else {
      Events relative;
      for (auto &[t, op] : body)
        relative.emplace_back(t - prev - 1, op);
      need(encodedSize(q, relative) <= m.fetchBlock, "overfull page");
      records.push_back(std::move(relative));
    }
    prev = body.back().first;
    s.last = std::max(s.last, prev);
  }
  // Interleave two periodic refills on one operand port. The odd page
  // length puts the two issue trains half a block apart.
  void sharedPages(Stage &s, int blocks, int cols, int stride, const std::array<Events, 2> &issue) {
    int width = (m.fetchBlock - 2) / 2;
    need(width >= 3 && width % 2 && blocks % cols == 0, "non-interleavable pages");
    int shift = width / 2, tail = (blocks - 1) % width + 1;
    if (tail <= shift) {
      if (tail + width <= m.fetchBlock / 2)
        tail += width;
      else
        shift -= width;
    }
    int bursts = (blocks - tail) / width;
    int delta = stride / 2 - g.TAbc - delay;
    int a = std::max(phase, 1 - delta);
    vector<int> dates(2 * bursts);
    vector<Events> bodies(2 * bursts);
    for (int k = 0; k < 2; ++k) {
      int begin = 0, prev = -1, q = g.MxmQ[0][k + 1];
      vector<Events> records;
      for (int i = 0; i <= bursts; ++i) {
        int end = i == bursts ? blocks : width * (i + 1) + k * shift;
        need(begin < end && end <= blocks, "refill partition");
        Events body(issue[k].begin() + begin, issue[k].begin() + end);
        if (i != bursts) {
          int f = a + k * delta;
          need(f > 0 && f + m.fetchLatency + (m.fetchBlock + m.fetchRate - 1) / m.fetchRate < stride,
               "late paired page");
          int when = body.back().first + f;
          body.emplace_back(when, "ifetch W:18");
          dates[2 * i + (shift > 0 ? k : 1 - k)] = when;
        }
        appendPage(s, q, body, i, prev, records);
        begin = end;
      }
      for (int i = 0; i < bursts; ++i)
        bodies[2 * i + (shift > 0 ? k : 1 - k)] = std::move(records[i]);
    }
    if (bursts) {
      need(dates[1] - dates[0] == width * stride / 2, "unbalanced paired page");
      pools[0].deliver(s, g.MxmQ[0][1], dates, bodies, 2 * cols / std::gcd(width, cols));
    }
  }

  // A narrow counter is the distance to the last strict improvement.
  // This avoids writing every contraction output to an intermediate tensor.
  void track(Stage &s, int groups, int first, int period) {
    const int alu = g.VxmBase;
    Axes run = {{groups, 0, period - 1}};
    for (int k = 0; k < 4; ++k) {
      int q = route.east + k;
      s.mem(q, first + readDate(q, 'W', alu), false, 0, "W:" + to_string(20 + k), run);
      s.mem(q, first + latency("max.f32") + writeDate(q, 'E', alu), true, 0, "E:" + to_string(4 + k), run);
    }
    int chain = 1 + latency("not.u8"), q = route.west + 3;
    s.mem(q, first - chain + readDate(q, 'E', alu), false, m.words - 4, "E:16", run);
    s.mem(q, first + chain + latency("mask.u8") + writeDate(q, 'W', alu), true, m.words - 4, "W:28", run);
    const Events ops = {{-chain, "not.u8 E:12, E:16"},
                        {0, "neg.i8 E:13, E:12.chain"},
                        {0, "cmp.le.f32 E:8, E:0, W:20"},
                        {0, "max.f32 E:4, E:0, W:20"},
                        {chain, "mask.u8 W:28, E:13.chain, E:8.chain"}};
    int index = 0;
    for (int j = 0; j < groups; ++j)
      for (auto &[off, text] : ops)
        s.at(g.VxmQ[(index++) % g.VxmQ.size()], first + j * period + off, text);
  }

  void matrix(string tag, int address, int groups, int cols, bool pair = false, bool transpose = false,
              bool online = false, int packedRows = 0) {
    Stage s(std::move(tag));
    int burst = route.period, block = burst * g.LwPerBlock;
    int blocks = groups * cols, count = blocks * g.LwPerBlock;
    need(count <= 65535 && groups * (1 + int(pair)) <= m.words && cols <= m.words, "oversized MXM window");
    const int offset = 2;
    s.io(false, offset, count * burst, words(address, count * burst));
    // The physical sequencer has RX slots 2, 3 and 5 (tang_core.load_link).
    auto &pattern = route.rows;
    for (char row : {'E', 'W'}) {
      std::set<int> left;
      for (int j = 0; j < int(pattern.size()); ++j)
        if (pattern[j] == row)
          left.insert(j);
      int rx = row == 'E' ? 128 : 142;
      for (int j = 0; j < (row == 'E' ? 2 : 1) && !left.empty(); ++j) {
        bool covered = false;
        for (int period = 1; period <= int(pattern.size()) && !covered; period *= 2)
          for (int begin = 0; begin < period && !covered; ++begin) {
            covered = true;
            for (int p = begin; p < int(pattern.size()); p += period)
              covered &= left.count(p) > 0;
            if (!covered)
              continue;
            for (int p = begin; p < int(pattern.size()); p += period)
              left.erase(p);
            s.repeat(rx + j, offset + begin, string("pci_receive ") + row + ":24", count * burst / period, period);
          }
      }
      need(left.empty(), "insufficient ingress channels");
    }
    int first = route.first + offset;
    const auto &mx = g.MxmQ[0];
    for (int j = 0; j < Streams; ++j) {
      int q = route.home[j];
      char row = pattern[j % pattern.size()];
      int write = offset + j + g.TRecv + gapAt(q, row, false) - g.GapRx;
      int read = first + readDate(q, 'W', mx[0]);
      need(read - write == route.distance[j], "broken install dependency");
      int ring = 1 + route.distance[j] / burst;
      need(count % ring == 0, "partial weight ring");
      Axes loops = {{ring, 1, burst - 1}, {count / ring, 0, 0}};
      if (ring == 1)
        loops = {{count, 0, burst - 1}};
      s.mem(q, write, true, m.words - 2, string(1, row) + ":24", loops);
      s.mem(q, read, false, m.words - 2, "W:" + to_string(j), loops);
    }
    s.repeat(mx[0], first, "iw.f16 W:0", count, burst);
    int abc = first + block - burst + g.TIw, acc = abc + g.TAbc + (pair ? 0 : delay);
    need(abc + int(pair) < first + block && delay >= 0 && delay < block, "matrix lifetime exceeded");
    Axes walk;
    if (!pair)
      walk = cols > 1 ? Axes{{cols, 1, block - 1}, {groups, 0}} : Axes{{groups, 0, block - 1}};
    else if (transpose)
      walk = {{2, 1}, {blocks, 2, block - 2}};
    else {
      need(packedRows > 0, "missing paired row count");
      int n = groups / packedRows;
      need(n > 0 && n * packedRows == groups && cols == 1, "paired row stride");
      // A singleton middle axis disappears from the address loop.
      // Keep the inter-block wait on the next surviving level.
      walk = n == 1 ? Axes{{2, 1}, {packedRows, 2, block - 2}} : Axes{{2, 1}, {n, 0, block - 2}, {packedRows, 2}};
    }
    for (int k = 0; k < 2; ++k) {
      int q = route.west + k;
      s.mem(q, abc + readDate(q, 'W', mx[1]), false, 0, "W:" + to_string(16 + k), walk);
    }
    std::array<Events, 2> issue;
    for (int j = 0; j < blocks; ++j) {
      for (int z = 0; z <= int(pair); ++z) {
        issue[0].emplace_back(abc + j * block + z, "abc.f16 W:16");
        issue[1].emplace_back(acc + j * block + z * block / 2,
                              string("acc.f32 E:0, ") + (j % cols ? "accumulate" : "replace") + ", " + to_string(z));
      }
    }
    if (online)
      sharedPages(s, blocks, cols, block, issue);
    else
      for (int k = 0; k < 2; ++k)
        pages(s, mx[k + 1], blocks, cols, pair, block, issue[k], pools[k]);
    int store = acc + (cols - 1) * block + g.TAcc;
    if (online)
      track(s, groups, store + gapAt(g.VxmBase, 'E', false) - gapAt(mx[2], 'E', true), cols * block);
    else {
      Axes stride =
          pair ? Axes{{2, 1, block / 2 - 1}, {groups, 2, cols * block - block}} : Axes{{groups, 1, cols * block - 1}};
      for (int k = 0; k < 4; ++k) {
        int q = route.east + k;
        s.mem(q, store + writeDate(q, 'E', mx[2]), true, 0, "E:" + to_string(k), stride);
      }
    }
    publish(std::move(s));
  }

  void stateStore(Span src, int address, int pairs, int length, bool column) {
    need(src.width == 2 && src.size() == pairs, "incorrect state row");
    current.role = "update";
    int pitch = 2 * length * vl;
    if (!column) {
      emit([&](auto &v) { v.send(src, {address, {{pairs, pitch}, {2, 1}}, 1, 2 * vl, 2}); });
    } else {
      auto flipped = turn(src);
      auto replicated = take(2 * pairs, 2, {src, flipped, masks16});
      for (int side = 0; side < 2; ++side)
        op("select.b16", {side ? flipped : src, side ? src : flipped, masks16.view(0, {{1, 0}})}, 2,
           replicated.view(side * pairs, {{pairs, 1}}));
      release(flipped);
      emit([&](auto &v) {
        v.column(replicated, broadcast, {address, {{half, 2}, {2, vl}, {pairs, pitch}, {2, 1}}, 1, 2 * vl, 0, true});
      });
      release(replicated);
    }
    flush();
  }

  Span indexResult(Span best, Span ids) {
    flush("index");
    Span peak = across("max", best);
    auto same = op("cmp.eq.f32", {best, peak});
    release(best);
    release(peak);
    auto wide = op("convert.u16.i32", {ids});
    release(ids);
    auto maxIndex = constant(65535);
    auto valid = op("select.i32", {wide, maxIndex, same});
    release(maxIndex);
    release(wide);
    release(same);
    auto answer = across("min", valid, "i32");
    release(valid);
    return answer;
  }
  void extrema(Span scores, int begin, int n, Span &peak, Span &ids) {
    auto score = fold("max", scores, 1);
    if (n == 1)
      score = duplicate(score);
    auto ordinal = indices(begin * vl, n);
    auto equal = op("cmp.eq.f32", {scores, score});
    auto limit = constant(65535, 2);
    auto candidates = op("select.u16", {ordinal, limit, equal}, 2);
    release(limit);
    release(ordinal);
    release(equal);
    auto index = fold("min", candidates, 1, "u16");
    if (index != candidates)
      release(candidates);
    if (peak.q < 0) {
      ids = index;
      peak = score;
    } else {
      auto wins = op("cmp.gt.f32", {score, peak});
      auto next = op("max.f32", {score, peak});
      release(peak);
      release(score);
      auto chosen = op("select.u16", {index, ids, wins}, 2);
      release(index);
      release(ids);
      release(wins);
      peak = next;
      ids = chosen;
    }
  }

  // Tile any reduced row dimension to the queue, addressing and counter
  // bounds. Narrow recurrence state never crosses a tile boundary.
  Span contractIndex(int addr, int groups, int cols, int limit, int beats) {
    Span peak, ids;
    int cap = std::min({127, limit, int(g.VxmQ.size()) * (m.iqUnits / 3) / 5});
    int pageWidth = (m.fetchBlock - 2) / 2;
    auto online = optimize && cols * beats > 2 * (latency("not.u8") + 1) + latency("mask.u8") + g.TMem &&
                  (4 * cols / std::gcd(pageWidth, cols) + 4) <= m.words;
    flush("rank");
    if (!online) {
      for (int start = 0; start < groups;) {
        int n = llvm::bit_floor(unsigned(std::min({limit, (m.words - 4 - half) / 2, groups - start})));
        need(n > 0, "no materialized reduction tile fits");
        flush("rank");
        matrix("contract", addr + start * cols * beats, n, cols);
        extrema(y(n), start, n, peak, ids);
        start += n;
      }
      return indexResult(peak, ids);
    }
    need(cap > 0, "index reduction cannot fit queues");
    usesAge = true;
    peak = y(1);
    auto age = Span(route.west + 3, m.words - 4, 1);
    receive(peak, words(intern(uniform(0xff800000)), 4));
    ids = indices(0);
    auto scale = constant(vl, 2);
    for (int start = 0; start < groups; start += cap) {
      int n = std::min(cap, groups - start);
      receive(age, words(intern(uniform(0, 1)), 1));
      flush("rank");
      matrix("contract", addr + start * cols * beats, n, cols, false, false, true);
      auto distance = op("convert.u8.u16", {age}, 2);
      auto threshold = constant(n, 2);
      auto changed = op("cmp.lt.u16", {distance, threshold}, 2);
      release(threshold);
      auto delta = op("mul.u16", {distance, scale}, 2);
      release(distance);
      auto end = indices((start + n - 1) * vl);
      auto index = op("sub_mod.u16", {end, delta}, 2);
      release(end);
      release(delta);
      auto next = op("select.u16", {index, ids, changed}, 2);
      release(index);
      release(ids);
      release(changed);
      ids = next;
    }
    release(scale);
    return indexResult(peak, ids);
  }

  Span indexed(int id, int len) {
    // The sequencer can only address by a counter. A table maps the
    // counter to its exact broadcast value without a host patch.
    auto key = std::make_pair(id, len);
    if (!ramps.count(key)) {
      string blob;
      for (int i = 0; i < len; ++i)
        blob += uniform(llvm::bit_cast<uint32_t>(float(i)));
      ramps[key] = intern(blob);
    }
    auto result = take(1, 4);
    receive(result, {ramps.at(key), {{4, 1}}, id ? 1 : 2, vl * 4, 4});
    return result;
  }
  Span ramp(int reg, int n, StringRef kind) {
    string data;
    for (int i = 0; i < n; ++i) {
      for (int p = 0; p < 4; ++p)
        for (int j = 0; j < vl; ++j)
          data += char(llvm::bit_cast<uint32_t>(float(i * vl + j)) >> (p * 8));
    }
    auto axis = load(intern(data), n, 4);
    auto pos = indexed(reg, n * vl);
    auto result = op(kind == "ramp.le" ? "cmp.le.f32" : "cmp.eq.f32", {axis, pos});
    release(axis);
    release(pos);
    return result;
  }

  void spillResult() {
    // An MXM overwrites the output quad. Preserve aliases with future
    // users exactly once before dispatching the next matrix.
    std::set<Span> pending;
    for (auto &p : env)
      if (p.second.q == route.east)
        pending.insert(p.second);
    for (auto &old : pending) {
      auto saved = duplicate(old);
      for (auto &other : env)
        if (other.second == old)
          other.second = saved;
    }
  }
  Span fetch(Value v) {
    auto item = env.lookup(v);
    need(item.q >= 0, "unbound tiled operand");
    return item;
  }
  Span contraction(tile::WindowOp opn, ArrayRef<int64_t> shape) {
    StringRef kind = opn.getOpcode();
    spillResult();
    auto src = fetch(opn.getSources()[0]);
    need(src.width == 2, "requires a half precision operand");
    if (kind == "dot" || kind == "dot.argmax") {
      auto [addr, groups, cols, limit, beats] = std::make_tuple(shape[0], shape[1], shape[2], shape[4], shape[5]);
      need(src.size() == cols, "invalid contraction width");
      if (src != x(cols))
        duplicate(src, {}, x(cols));
      flush();
      if (kind == "dot.argmax")
        return contractIndex(addr, groups, cols, limit, beats);
      // Group contiguous, full-row contractions sharing the same input.
      // Only the physical layout and SSA use list matter. Materialize
      // future siblings as disjoint views of the same MXM result quad.
      std::map<int64_t, tile::WindowOp> siblings;
      for (auto *user : opn.getSources()[0].getUsers()) {
        auto w = dyn_cast<tile::WindowOp>(user);
        if (!w || w.getOpcode() != "dot" || env.count(w.getResult()))
          continue;
        auto dims = w->getAttrOfType<DenseI64ArrayAttr>("window").asArrayRef();
        if (dims[2] == cols && dims[3] == dims[1] * vl && dims[5] == beats)
          siblings.emplace(dims[0], w);
      }
      int begin = addr, end = addr + groups * cols * beats;
      auto first = siblings.find(addr);
      int run = groups;
      if (first != siblings.end()) {
        while (first != siblings.begin()) {
          auto prev = std::prev(first);
          int rows = vectors(prev->second.getResult());
          if (prev->first + rows * cols * beats != begin || run + rows > limit)
            break;
          run += rows;
          first = prev;
          begin = first->first;
        }
        while (siblings.count(end)) {
          int rows = vectors(siblings.at(end).getResult());
          if (run + rows > limit)
            break;
          run += rows;
          end += rows * cols * beats;
        }
      }
      matrix("matvec", begin, run, cols);
      for (auto &[base, sibling] : siblings)
        if (base >= begin && base < end)
          env[sibling.getResult()] = Span(route.east, (base - begin) / (cols * beats), 4, vectors(sibling.getResult()));
      return Span(route.east, (addr - begin) / (cols * beats), 4, groups);
    }
    int addr = shape[0], pairs = shape[1], tiles = shape[2];
    need(pairs > 0 && tiles > 0 && shape[3] == half && 2 * pairs * tiles <= m.words, "batched window size");
    Axes order = {{2, 1}, {pairs, 2 * tiles}, {tiles, 2}};
    if (kind == "dot.rows") {
      need(src.size() == pairs, "batched query extent");
      for (int side = 0; side < 2; ++side)
        op("mask.f16", {src, masks16.view(side, {{1, 0}})}, 2, x(2 * pairs).view(side, {{pairs, 2}}));
      flush();
      matrix("dotrows", addr, pairs * tiles, 1, true, false, false, pairs);
      return y(2 * pairs * tiles).view(0, order);
    }
    need(src.size() == 2 * pairs * tiles, "batched contraction input");
    auto destination = x(2 * pairs * tiles).view(0, order);
    if (src != destination)
      duplicate(src, {}, destination);
    flush();
    matrix("dotcols", addr, pairs, tiles, true, true);
    auto vec = y(2 * pairs);
    auto result = op("select.f32", {vec.view(0, {{pairs, 2}}), vec.view(1, {{pairs, 2}}), masks32});
    return result;
  }

  Span lower(tile::WindowOp ins) {
    StringRef kind = ins.getOpcode();
    auto attrs = ins->getAttrOfType<DenseI64ArrayAttr>("window");
    auto p = attrs ? attrs.asArrayRef() : ArrayRef<int64_t>();
    auto sources = ins.getSources();
    auto v = ins.getResult();
    int n = vectors(v);
    if (kind == "view")
      return fetch(sources.front());
    if (kind == "load")
      return load(p[0], n, 4);
    if (kind == "gather.row" || kind == "gather.tile") {
      bool packed = kind == "gather.tile";
      int ctrl = p[1] ? 1 : 2;
      auto local = take(n, packed ? 2 : 4);
      if (packed)
        receive(local, {int(p[0]), {{n, vl * 2}, {2, 1}}, ctrl, n * vl * 2, 2});
      else
        receive(local, {int(p[0]), {{n * 4, 1}}, ctrl, 4 * n * vl, 4 * n});
      if (!packed)
        return local;
      auto result = op("convert.f16.f32", {local});
      release(local);
      return result;
    }
    if (kind == "ramp.le" || kind == "ramp.eq")
      return ramp(p[0], p[1], kind);
    if (kind == "mean" || kind == "maximum" || kind == "sum")
      return reduce(kind, fetch(sources.front()), p[0]);
    if (kind == "store.row" || kind == "store.column") {
      stateStore(fetch(sources[2]), p[0], p[1], p[2], kind == "store.column");
      prompt = stages.size();
      return {};
    }
    if (kind.starts_with("dot"))
      return contraction(ins, p);
    if (kind == "argmax") {
      auto scores = fetch(sources.front());
      Span peak, ids;
      int total = p[0];
      auto input = scores;
      if (scores.axes.size() != 1 || scores.axes.front().step != 1)
        scores = duplicate(scores);
      flush("rank");
      for (int start = 0; start < total;) {
        int batch = llvm::bit_floor(unsigned(total - start));
        extrema(scores.view(start, {{batch, 1}}), start, batch, peak, ids);
        start += batch;
      }
      if (input != scores)
        release(scores);
      return indexResult(peak, ids);
    }
    vector<Span> inputs;
    auto ext = ins.getExtent();
    int columns = (ext.empty() || ext.back() < vl) ? 1 : ext.back() / vl;
    need(columns > 0 && n % columns == 0, "nonintegral vector lines");
    int rows = n / columns;
    for (auto arg : sources) {
      auto s = fetch(arg);
      if (s.size() != n && s.size() != 1) {
        auto source = arg.getDefiningOp<tile::WindowOp>();
        auto dims = source.getExtent();
        if (s.size() == rows && !dims.empty() && dims.back() == 1)
          s = s.view(0, {{rows, 1}, {columns, 0}});
        else if (s.size() == columns)
          s = s.view(0, {{rows, 0}, {columns, 1}});
        else
          need(false, "unsupported broadcast in " + kind);
      }
      inputs.push_back(s);
    }
    // Color a single-use conversion directly into the next contraction's
    // input quad. No intervening matrix can then overwrite the assignment.
    if (kind == "convert.f32.f16" && v.hasOneUse()) {
      auto next = dyn_cast_or_null<tile::WindowOp>(ins->getNextNode());
      if (next && *v.getUsers().begin() == next.getOperation() && next.getSources().front() == v && n <= m.words) {
        auto name = next.getOpcode();
        if (name == "dot" || name == "dot.argmax")
          return op(kind.str(), inputs, 2, x(n));
        if (name == "dot.columns") {
          auto dims = next->getAttrOfType<DenseI64ArrayAttr>("window").asArrayRef();
          int pairs = dims[1], tiles = dims[2];
          need(n == pairs * tiles * 2, "invalid column layout");
          return op(kind.str(), inputs, 2, x(n).view(0, {{2, 1}, {pairs, 2 * tiles}, {tiles, 2}}));
        }
      }
    }
    return op(kind.str(), inputs, kind == "convert.f32.f16" ? 2 : 4);
  }

  void run() {
    auto fn = module.lookupSymbol<func::FuncOp>("tile");
    auto ret = cast<func::ReturnOp>(fn.front().back());
    for (auto &ins : fn.front())
      for (auto src : ins.getOperands())
        ++uses[src];
    for (auto ins : fn.front().getOps<tile::WindowOp>()) {
      auto val = env.count(ins.getResult()) ? env.at(ins.getResult()) : lower(ins);
      if (val.q >= 0) {
        need(val.size() == vectors(ins.getResult()), "inconsistent physical size for " + ins.getOpcode());
        env[ins.getResult()] = val;
      }
      for (auto arg : ins.getSources()) {
        if (--uses[arg] || !env.count(arg))
          continue;
        auto old = env.at(arg);
        env.erase(arg);
        bool alias = llvm::any_of(env, [&](auto &e) { return e.second == old; });
        if (!alias)
          release(old);
      }
    }
    Value output = ret.getOperand(layout.getAs<IntegerAttr>("index_result").getInt());
    auto answer = fetch(output);
    need(answer.size() == 1 && answer.width == 4, "invalid output shape");
    emit([&](auto &v) { v.send(answer.plane(0, 2), {}); });
    flush();
    // An empty prefill is legal for a stateless step. All other entries
    // stop after the final committed state update.
    // Refill pools also contain pages discovered after a reduction.
    need(!usesAge || pools[1].pages.size() * 2 <= size_t(m.words - 4), "age register overlaps instruction pages");
    VectorBatch init("boot");
    for (auto &[reg, descriptor] : boot)
      init.receive(reg, descriptor);
    for (auto &pool : pools)
      if (!pool.pages.empty()) {
        int n = 2 * pool.pages.size();
        init.receive(Span(pool.q, 0, 1, n), words(base + constants.size() / vl, n));
        constants.resize(constants.size() + vl * n);
      }
    need(init.iq() <= m.iqUnits, "boot IQ overflow");
    need(base + int64_t(constants.size() / vl) <= (1 << 25), "external address range");
    stages.push_back(std::move(init));
  }

  ArrayAttr transfers(const std::map<int, Transfer> &table) {
    SmallVector<Attribute> arr;
    for (auto &[date, desc] : table)
      arr.push_back(b.getDenseI64ArrayAttr(desc.encode(date)));
    return b.getArrayAttr(arr);
  }
  DictionaryAttr freeze(int64_t revision) {
    SmallVector<Attribute> images, refills;
    for (auto &s : stages) {
      Code::Builder code;
      for (auto &[q, events] : s.code) {
        llvm::sort(events);
        for (auto &[t, op] : events)
          code.add(t, q, op);
      }
      images.push_back(b.getDictionaryAttr(
          {b.getNamedAttr("role", b.getStringAttr(s.role)), b.getNamedAttr("iq", b.getI64IntegerAttr(s.iq())),
           b.getNamedAttr("dispatch", code.finish(module.getContext(), s.last)),
           b.getNamedAttr("receive", transfers(s.in)), b.getNamedAttr("send", transfers(s.out))}));
    }
    int total = 0;
    for (auto &pool : pools)
      total += pool.pages.size();
    int next = base + constants.size() / vl - 2 * total;
    for (auto &pool : pools)
      for (auto &page : pool.pages) {
        Code::Builder code;
        // The encoded ABC/ACC/Ifetch words are independent of the
        // origin page. Preserve the actual operation queue on each page.
        int q = StringRef(page[0].second).starts_with("abc.") ? g.MxmQ[0][1] : g.MxmQ[0][2];
        for (auto &[t, text] : page)
          code.add(t, q, text);
        refills.push_back(
            b.getDictionaryAttr({b.getNamedAttr("word", b.getI64IntegerAttr(next)),
                                 b.getNamedAttr("dispatch", code.finish(module.getContext(), page.back().first))}));
        next += 2;
      }
    SmallVector<int64_t> slices(route.home.begin(), route.home.end());
    return b.getDictionaryAttr(
        {b.getNamedAttr("format", b.getStringAttr("indexed-dma-v1")),
         b.getNamedAttr("revision", b.getI64IntegerAttr(revision)), b.getNamedAttr("launches", b.getArrayAttr(images)),
         b.getNamedAttr("refills", b.getArrayAttr(refills)), b.getNamedAttr("pages", b.getI64IntegerAttr(total)),
         b.getNamedAttr("constants", b.getStringAttr(constants)), b.getNamedAttr("prefix", b.getI64IntegerAttr(prompt)),
         b.getNamedAttr("peak_scratch", b.getI64IntegerAttr(peak)),
         b.getNamedAttr("optimized", b.getBoolAttr(optimize)),
         b.getNamedAttr("timing", b.getDenseI64ArrayAttr({route.west, route.east, route.first, delay, phase})),
         b.getNamedAttr("ingress", b.getStringAttr(route.rows)),
         b.getNamedAttr("slices", b.getDenseI64ArrayAttr(slices))});
  }
};
} // namespace

bool hasWindows(ModuleOp module) {
  auto layout = module->getAttrOfType<DictionaryAttr>("tsp.layout");
  auto format = layout ? layout.getAs<StringAttr>("format") : StringAttr();
  return format && format.getValue() == "indexed-dma-v1";
}

FailureOr<DictionaryAttr> scheduleWindows(ModuleOp module, int64_t revision) {
  try {
    auto &g = geometry();
    need(machine().indexedDMA && g.VL == 32 && g.BlockRows == g.VL && g.StreamsPerRow >= 32 &&
             machine().fetchBlock * 4 == 2 * g.VL && machine().fetchRate > 0 && machine().words >= 64 &&
             machine().nopMax > 0 && g.VxmQ.size() == 16 && g.PresentPerHemi % 4 == 0,
         "incompatible DMA engine geometry");
    std::optional<Route> placement;
    int center = (Streams * g.LwPerBlock) / 2 - g.TAbc;
    int delay = std::max(0, center), phase = 4;
    // Optional implementation-specific timing calibration only changes the
    // assignment of streams. Revalidate every edge and all issue constraints.
    const auto &m = machine();
    if (!m.streamPlacement.empty()) {
      const auto &a = m.streamPlacement;
      auto rows = StringRef(m.ingress);
      need(a.size() == 5 + Streams && (rows.size() == 1 || rows.size() == 2 || rows.size() == 4) &&
               rows.find_first_not_of("EW") == StringRef::npos,
           "invalid periodic ingress");
      need(a[0] % 4 == 0 && a[0] < g.PresentPerHemi && a[1] % 4 == 0 && a[1] >= Hemisphere &&
               a[1] < Hemisphere + g.PresentPerHemi,
           "invalid free quad");
      auto checked = match(a[0], a[1], a[2], rows);
      need(bool(checked), "infeasible calibrated ingress");
      std::set<int> used;
      for (int i = 0; i < Streams; i++) {
        int q = a[5 + i];
        need(q < 2 * Hemisphere && m.present(q) && q / 4 != a[0] / 4 && q / 4 != a[1] / 4 && used.insert(q).second,
             "invalid calibrated slice");
        int row = rows[i % rows.size()] == 'W';
        int install = i + g.TRecv + gap(q, row, false) - g.GapRx;
        int read = a[2] - g.TMem - (g.GapMxmIn - gap(q, 1, true));
        int d = read - install;
        need(d > (d < Streams ? 2 : 4) && d < 2 * Streams && d % Streams, "infeasible calibrated ring");
        checked->home[i] = q;
        checked->distance[i] = d;
      }
      placement = checked;
      delay = a[3];
      phase = a[4];
      need(phase > 0 &&
               phase + m.fetchLatency + 1 + (m.fetchBlock + m.fetchRate - 1) / m.fetchRate < Streams * g.LwPerBlock &&
               delay + g.TAbc < Streams * g.LwPerBlock,
           "invalid calibrated issue phase");
    }
    if (!placement)
      placement = place();
    need(placement.has_value(), "no legal periodic ingress");
    // The native optimizer carries its statistics through distribution
    // and tiling. A first-feasible schedule can materialize scores and
    // reduce them separately. Optimized programs may fuse the reduction.
    Planner planner(module, *placement, delay, phase, module->hasAttr("tsp.opt_stats"));
    planner.run();
    return planner.freeze(revision);
  } catch (const Unavailable &why) {
    return mlir::emitError(module.getLoc(), "PlanningUnresolved: window schedule: ") << why.reason;
  }
}

LogicalResult verifyWindows(ModuleOp module, DictionaryAttr actual, int64_t revision) {
  auto expected = scheduleWindows(module, revision);
  if (failed(expected))
    return failure();
  if (*expected != actual)
    return mlir::emitError(module.getLoc(), "inconsistent window dispatch, DMA or instruction page");
  return success();
}
} // namespace tspc::ir
