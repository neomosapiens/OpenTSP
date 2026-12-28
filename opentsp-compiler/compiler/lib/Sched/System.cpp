//===- System.cpp - tspc: the multi-chip schedule -----------------------------------------------------------===//
//
// One Scheduler per chip. The ops are walked once in program order, each on the chip the placement gave it.
// An operand that the op's chip does not hold is made there: a constant or a resident vector load is made again
// (its own preload), a vector argument is written there by the host, and any other value is sent over the C2C
// link from the chip that made it (Scheduler::send / receive: received at send + the longest link latency, so
// the program is right at every latency). If a chip's SRAM overflows, its budget shrinks and the whole system
// is placed and scheduled again.
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/Sched/Place.h"
#include "tspc/Sched/MemoryAccess.h"
#include "tspc/Sched/Collective.h"
#include "tspc/Sched/LinkSchedule.h"
#include "tspc/Sched/Parallel.h"

#include <chrono>
#include <map>
#include "tspc/Tile/TileOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <queue>
#include <set>
#include <thread>

using namespace tspc::sched;
using namespace mlir;
namespace tt = tspc::tile;

namespace {
DType dtypeOf(Type t) {
  auto v = dyn_cast<VectorType>(t);
  if (!v)
    return DType::F32;
  Type e = v.getElementType();
  if (e.isInteger(8))
    return DType::I8;
  if (e.isInteger(32))
    return DType::I32;
  if (e.isF16())
    return DType::F16;
  if (isa<Float8E4M3FNType>(e))
    return DType::E4M3;
  return DType::F32;
}
} // namespace

// ---------------------------------------------------------------------------------------------- the wiring
Topology Topology::dragonfly(int K, int numLinks) {
  Topology t;
  t.K = K;
  t.isDragonfly = true;
  if (K <= 0)
    return t;
  if (K == 1) {
    for (int l = 0; l < std::max(1, numLinks); ++l)
      t.peer[{0, l}] = {0, l}; // one chip: every link loops back
    return t;
  }
  int N = (K + 7) / 8;
  // 1. Intra-node all-to-all (links 0..6) within each 8-chip node.
  for (int m = 0; m < N; ++m) {
    int base = 8 * m, n = std::min(8, K - base);
    for (int i = 0; i < n; ++i)
      for (int l = 0; l < 7; ++l) {
        if (l >= n - 1)
          continue;
        t.peer[{base + i, l}] = {base + (i + l + 1) % n, n - 2 - l};
      }
  }
  // 2. Intra-group all-to-all (links 7..10): single group up to 264 chips (N <= 33), or 32-node (256-chip) racks.
  if (K <= 264) {
    for (int m = 0; m < N; ++m) {
      for (int p = 0; p < 32; ++p) {
        if (p >= N - 1)
          continue;
        int m2 = (m + p + 1) % N, p2 = N - 2 - p;
        int a = 8 * m + p / 4, b = 8 * m2 + p2 / 4;
        if (a < K && b < K)
          t.peer[{a, 7 + p % 4}] = {b, 7 + p2 % 4};
      }
    }
    return t;
  }

  constexpr int NodesPerGroup = 32;
  int R = (N + NodesPerGroup - 1) / NodesPerGroup;
  for (int g = 0; g < R; ++g) {
    int gNodeBase = g * NodesPerGroup;
    int ng = std::min(NodesPerGroup, N - gNodeBase);
    for (int ln = 0; ln < ng; ++ln) {
      int m = gNodeBase + ln;
      for (int p = 0; p < 32; ++p) {
        if (p >= ng - 1)
          continue;
        int m2 = gNodeBase + (ln + p + 1) % ng, p2 = ng - 2 - p;
        int a = 8 * m + p / 4, b = 8 * m2 + p2 / 4;
        if (a < K && b < K)
          t.peer[{a, 7 + p % 4}] = {b, 7 + p2 % 4};
      }
    }
  }
  // 3. Inter-group / multi-rack links (links 11..numLinks-1).
  int extLinks = std::max(0, numLinks - 11);
  if (extLinks > 0 && R > 1) {
    if (R - 1 <= 8 * extLinks) {
      for (int g = 0; g < R; ++g) {
        int ng1 = std::min(NodesPerGroup, N - g * NodesPerGroup);
        for (int g2 = g + 1; g2 < R; ++g2) {
          int ng2 = std::min(NodesPerGroup, N - g2 * NodesPerGroup);
          int sharedNodes = std::min(ng1, ng2);
          int d12 = (g2 - g - 1 + R) % R;
          int d21 = (g - g2 - 1 + R) % R;
          if (R - 1 <= extLinks) {
            for (int ln = 0; ln < sharedNodes; ++ln) {
              int m1 = g * NodesPerGroup + ln;
              int m2 = g2 * NodesPerGroup + ln;
              for (int k = 0; k < 8; ++k) {
                int a = 8 * m1 + k, b = 8 * m2 + k;
                if (a < K && b < K) {
                  t.peer[{a, 11 + d12}] = {b, 11 + d21};
                  t.peer[{b, 11 + d21}] = {a, 11 + d12};
                }
              }
            }
          } else if (R - 1 <= 8 * extLinks) {
            for (int ln = 0; ln < sharedNodes; ++ln) {
              int m1 = g * NodesPerGroup + ln;
              int m2 = g2 * NodesPerGroup + ln;
              int a = 8 * m1 + d12 / extLinks, la = 11 + (d12 % extLinks);
              int b = 8 * m2 + d21 / extLinks, lb = 11 + (d21 % extLinks);
              if (a < K && b < K) {
                t.peer[{a, la}] = {b, lb};
                t.peer[{b, lb}] = {a, la};
              }
            }
          }
        }
      }
    } else {
      auto connectRackPair = [&](int g, int g2, int sharedNodes, int p12, int p21) {
        for (int ln = 0; ln < sharedNodes; ++ln) {
          int m1 = g * NodesPerGroup + ln, m2 = g2 * NodesPerGroup + ln;
          int a = 8 * m1 + p12 / extLinks, la = 11 + (p12 % extLinks);
          int b = 8 * m2 + p21 / extLinks, lb = 11 + (p21 % extLinks);
          if (a < K && b < K) {
            t.peer[{a, la}] = {b, lb};
            t.peer[{b, lb}] = {a, la};
          }
        }
      };
      int W = static_cast<int>(std::ceil(std::sqrt(double(R))));
      int H = (R + W - 1) / W;
      int rowSlots = W - 1;
      if ((W - 1) + (H - 1) <= 8 * extLinks) {
        for (int g = 0; g < R; ++g) {
          int ng1 = std::min(NodesPerGroup, N - g * NodesPerGroup);
          int r1 = g / W, c1 = g % W;
          for (int g2 = g + 1; g2 < R; ++g2) {
            int r2 = g2 / W, c2 = g2 % W;
            if (r1 != r2 && c1 != c2)
              continue;
            int ng2 = std::min(NodesPerGroup, N - g2 * NodesPerGroup);
            int sharedNodes = std::min(ng1, ng2);
            int p12, p21;
            if (r1 == r2) {
              p12 = (c2 - c1 - 1 + W) % W;
              p21 = (c1 - c2 - 1 + W) % W;
            } else {
              p12 = rowSlots + (r2 - r1 - 1 + H) % H;
              p21 = rowSlots + (r1 - r2 - 1 + H) % H;
            }
            connectRackPair(g, g2, sharedNodes, p12, p21);
          }
        }
      } else {
        for (int k = 0, stride = 1; stride < R && 2 * (k + 1) <= 8 * extLinks; ++k, stride <<= 1) {
          for (int g = 0; g < R; ++g) {
            int g2 = (g + stride) % R;
            if (2 * stride == R && g >= g2)
              continue;
            int ng1 = std::min(NodesPerGroup, N - g * NodesPerGroup);
            int ng2 = std::min(NodesPerGroup, N - g2 * NodesPerGroup);
            int sharedNodes = std::min(ng1, ng2);
            int p12 = 2 * k, p21 = 2 * k + 1;
            connectRackPair(g, g2, sharedNodes, p12, p21);
          }
        }
      }
    }
  }
  return t;
}

bool Topology::loadFile(llvm::StringRef path, Topology &out, std::string &error) {
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf) {
    error = "topology " + path.str() + ": cannot read file";
    return false;
  }
  auto parsed = llvm::json::parse((*buf)->getBuffer());
  if (!parsed) {
    error = "topology " + path.str() + ": " + llvm::toString(parsed.takeError());
    return false;
  }
  const auto *root = parsed->getAsObject();
  if (!root) {
    error = "topology " + path.str() + ": root is not a JSON object";
    return false;
  }
  for (const auto &kv : *root) {
    llvm::StringRef k = kv.first;
    if (k != "chips" && k != "links" && k != "latency" && k != "jitter_seed" && k != "cycles_per_vector") {
      error = "topology " + path.str() + ": unknown key '" + k.str() + "'";
      return false;
    }
  }
  auto chipsOpt = root->getInteger("chips");
  if (!chipsOpt || *chipsOpt <= 0) {
    error = "topology " + path.str() + ": invalid or missing 'chips'";
    return false;
  }
  const auto *linksArr = root->getArray("links");
  if (!linksArr) {
    error = "topology " + path.str() + ": missing 'links' array";
    return false;
  }
  if (auto cpv = root->getInteger("cycles_per_vector")) {
    if (*cpv != machine().cyclesPerVector) {
      error = "topology " + path.str() + ": cycles_per_vector " + std::to_string(*cpv) +
              " does not match profile's c2c.cycles_per_vector " + std::to_string(machine().cyclesPerVector);
      return false;
    }
  }
  int defaultLat = int(root->getInteger("latency").value_or(0));
  const int numLinks = machine().links;
  out = Topology{};
  out.K = int(*chipsOpt);
  // Physical chip/port numbering cannot declare a routing cost domain. Only
  // Topology::dragonfly constructs the built-in hierarchy; imported wiring
  // minimizes hop count, independent of physical link latency.
  out.isDragonfly = false;
  for (size_t idx = 0; idx < linksArr->size(); ++idx) {
    const auto *lo = (*linksArr)[idx].getAsObject();
    if (!lo) {
      error = "topology " + path.str() + ": links[" + std::to_string(idx) + "] must be an object";
      return false;
    }
    for (const auto &kv : *lo) {
      if (kv.first != "a" && kv.first != "b" && kv.first != "latency") {
        error = "topology " + path.str() + ": links[" + std::to_string(idx) + "] unknown key '" + kv.first.str() + "'";
        return false;
      }
    }
    auto parseEnd = [&](llvm::StringRef key, int &chip, int &lnk) -> bool {
      const auto *arr = lo->getArray(key);
      if (!arr || arr->size() != 2) {
        error = "topology " + path.str() + ": links[" + std::to_string(idx) + "]." + key.str() + " must be [chip, link]";
        return false;
      }
      auto c = (*arr)[0].getAsInteger();
      auto l = (*arr)[1].getAsInteger();
      if (!c || !l || *c < 0 || *c >= out.K || *l < 0 || *l >= numLinks) {
        error = "topology " + path.str() + ": links[" + std::to_string(idx) + "]." + key.str() + " out of range";
        return false;
      }
      chip = int(*c);
      lnk = int(*l);
      return true;
    };
    int ac = 0, al = 0, bc = 0, bl = 0;
    if (!parseEnd("a", ac, al) || !parseEnd("b", bc, bl))
      return false;
    if (out.peer.count({ac, al})) {
      error = "topology " + path.str() + ": chip " + std::to_string(ac) + " link " + std::to_string(al) +
              " is joined twice";
      return false;
    }
    if (out.peer.count({bc, bl})) {
      error = "topology " + path.str() + ": chip " + std::to_string(bc) + " link " + std::to_string(bl) +
              " is joined twice";
      return false;
    }
    out.peer[{ac, al}] = {bc, bl};
    out.peer[{bc, bl}] = {ac, al};
    int lat = int(lo->getInteger("latency").value_or(defaultLat));
    if (lat > 0) {
      out.linkLatency[{ac, al}] = lat;
      out.linkLatency[{bc, bl}] = lat;
    }
  }
  return true;
}

int Topology::linkTo(int a, int b) const {
  for (auto it = peer.lower_bound({a, 0}); it != peer.end() && it->first.first == a; ++it)
    if (it->second.first == b)
      return it->first.second;
  return -1;
}

std::vector<int> Topology::linksBetween(int a, int b) const {
  std::vector<int> out;
  for (auto it = peer.lower_bound({a, 0}); it != peer.end() && it->first.first == a; ++it)
    if (it->second.first == b)
      out.push_back(it->first.second);
  return out;
}

std::vector<int> Topology::route(int a, int b, const std::set<int> &avoidNodes, int activeLimit) const {
  int lim = activeLimit > 0 ? std::min(K, activeLimit) : K;
  if (a < 0 || a >= lim || b < 0 || b >= lim)
    return {};
  if (a == b)
    return {a};
  // For Dragonfly, prioritize intra-node hops (weight 1), then intra-group hops (weight 100), then inter-group
  // hops (weight 120), so multi-node traffic minimizes global/rack hops and avoids unnecessary detours.
  std::vector<int> dist(lim, INT_MAX), prev(lim, -1);
  using P = std::pair<int, int>;
  std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
  dist[a] = 0;
  prev[a] = a;
  pq.push({0, a});
  while (!pq.empty()) {
    auto [d, u] = pq.top();
    pq.pop();
    if (d != dist[u])
      continue;
    if (u == b)
      break;
    for (auto it = peer.lower_bound({u, 0}); it != peer.end() && it->first.first == u; ++it) {
      int l = it->first.second;
      int v = it->second.first;
      if (v < 0 || v >= lim)
        continue;
      if (isDragonfly && v != b && avoidNodes.count(v / 8))
        continue;
      int w = 1;
      if (isDragonfly) {
        if (u / 8 == v / 8 && l <= 6)
          w = 1;
        else if (l <= 10)
          w = 100;
        else
          w = 120;
      }
      if (d + w < dist[v]) {
        dist[v] = d + w;
        prev[v] = u;
        pq.push({dist[v], v});
      }
    }
  }
  std::vector<int> path;
  if (prev[b] < 0)
    return path;
  for (int x = b; x != a; x = prev[x])
    path.push_back(x);
  path.push_back(a);
  std::reverse(path.begin(), path.end());
  return path;
}

std::vector<int> Topology::order() const {
  if (K <= 0)
    return {};
  if (isDragonfly && K <= 264) {
    // node by node: enter where the previous node's global link arrives, leave from the chip whose global link goes
    // to the next node (chip 8m, port 0), the other chips in between
    std::vector<int> out;
    int N = (K + 7) / 8, entry = -1;
    for (int m = 0; m < N; ++m) {
      int base = 8 * m, n = std::min(8, K - base);
      int exit = m + 1 < N ? base : -1;
      if (entry < 0)
        entry = n > 1 && exit == base ? base + 1 : base;
      std::vector<int> mid;
      for (int i = base; i < base + n; ++i)
        if (i != entry && i != exit)
          mid.push_back(i);
      out.push_back(entry);
      out.insert(out.end(), mid.begin(), mid.end());
      if (exit >= 0 && exit != entry)
        out.push_back(exit);
      if (m + 1 < N) {
        auto it = peer.find({base, 7});
        entry = it != peer.end() ? it->second.first : -1;
      }
    }
    return out;
  }

  std::vector<int> out;
  out.reserve(K);
  std::vector<bool> used(K, false);
  if (isDragonfly) {
    // Walk 8-chip nodes in order, preferring direct intra-group / inter-group links at node transitions.
    int N = (K + 7) / 8, entry = 0;
    for (int m = 0; m < N; ++m) {
      int base = 8 * m, n = std::min(8, K - base);
      if (entry < base || entry >= base + n || used[entry])
        entry = base;
      int exit = -1, nextEntry = -1;
      if (m + 1 < N) {
        int nextBase = 8 * (m + 1), nextN = std::min(8, K - nextBase);
        for (int c = base; c < base + n && exit < 0; ++c)
          for (auto it = peer.lower_bound({c, 7}); it != peer.end() && it->first.first == c; ++it) {
            int d = it->second.first;
            if (d >= nextBase && d < nextBase + nextN && (c != entry || n == 1)) {
              exit = c;
              nextEntry = d;
              break;
            }
          }
      }
      if (!used[entry]) {
        used[entry] = true;
        out.push_back(entry);
      }
      for (int c = base; c < base + n; ++c)
        if (c != entry && c != exit && !used[c]) {
          used[c] = true;
          out.push_back(c);
        }
      if (exit >= 0 && !used[exit]) {
        used[exit] = true;
        out.push_back(exit);
      }
      entry = nextEntry >= 0 ? nextEntry : (base + n);
    }
  }
  for (int c = 0; c < K; ++c)
    if (!used[c]) {
      used[c] = true;
      out.push_back(c);
    }
  return out;
}

std::string Topology::json() const {
  std::string s = "[";
  for (const auto &[end, far] : peer)
    if (end < far || end == far)
      s += (s.size() > 1 ? "," : "") + std::string("[[") + std::to_string(end.first) + "," + std::to_string(end.second) +
           "],[" + std::to_string(far.first) + "," + std::to_string(far.second) + "]]";
  return s + "]";
}

std::string Topology::opentspJson() const {
  llvm::json::Array links;
  for (const auto &[end, far] : peer) {
    if (end <= far) {
      llvm::json::Object o{{"a", llvm::json::Array{int64_t(end.first), int64_t(end.second)}},
                           {"b", llvm::json::Array{int64_t(far.first), int64_t(far.second)}}};
      auto lit = linkLatency.find(end);
      if (lit != linkLatency.end() && lit->second > 0)
        o["latency"] = int64_t(lit->second);
      links.push_back(std::move(o));
    }
  }
  llvm::json::Object root{{"chips", int64_t(K)}, {"links", std::move(links)}};
  std::string out;
  llvm::raw_string_ostream os(out);
  os << llvm::json::Value(std::move(root));
  return out;
}

// ---------------------------------------------------------------------------------------------- the system
bool System::run(ModuleOp module, llvm::StringRef funcName, PlaceOptions opt, int) {
  hasExplicitChips = false;
  overflowChip = -1;
  attempts = 0;
  error.clear();
  chips.clear();
  results.clear();
  transfers.clear();
  collectives.clear();
  physical.clear();
  static const bool progress = getenv("TSPC_PROGRESS") != nullptr;
  static const bool profile = getenv("TSPC_PROFILE") != nullptr;
  // TSPC_OPTRACE=path records one line per scheduled op of the final attempt.
  // index chip kind symbol result-safe-cycle chip-instructions-so-far [operand-producer-index:ready-cycle ...]
  const char *tracePath = getenv("TSPC_OPTRACE");
  std::string trace;
  std::map<std::string, std::pair<double, long>> prof; // op kind -> (seconds, count)
  struct ProfPrint {
    std::map<std::string, std::pair<double, long>> &p;
    ~ProfPrint() {
      for (auto &[k, v] : p)
        llvm::errs() << "tspc-sched: profile " << k << " " << v.second << " ops " << v.first << " s\n";
    }
  } profPrint{prof};
  func::FuncOp fn;
  for (auto f : module.getOps<func::FuncOp>())
    if (f.getSymName() == funcName)
      fn = f;
  if (!fn) {
    error = ("no function @" + funcName).str();
    return false;
  }
  Block &body = fn.getBody().front();
  std::vector<Scheduler::Resident> allResidents;
  std::map<std::string, DType> stateDtypes;
  std::set<std::string> state;
  for (auto r : module.getOps<tt::ResidentOp>()) {
    auto shaped = cast<ShapedType>(r.getType());
    auto shape = shaped.getShape();
    int rows = shape.size() == 2 ? int(shape[0]) : 1, cols = shape.size() == 2 ? int(shape[1]) : int(shape[0]);
    std::string sym = r.getSymName().str();
    std::string role = r.getRole().str();
    auto stride = r->getAttrOfType<IntegerAttr>("tsp_tile.sequence_stride");
    allResidents.push_back({sym, rows, cols, role, stride ? int(stride.getInt()) : 0});
    if (role == "state") {
      state.insert(sym);
      stateDtypes[sym] = shaped.getElementType().isF16() ? DType::F16 : DType::F32;
    }
  }
  auto remat = [&](Operation *op) {
    if (isa<arith::ConstantOp>(op))
      return true;
    if (auto l = dyn_cast<tt::LoadOp>(op))
      return !state.count(l.getTable().str());
    return false;
  };
  llvm::DenseMap<Operation *, int> index;
  std::vector<Operation *> ops;
  auto argRows = waveArgumentRows(body);
  int waveRows = 0;
  for (Operation &op : body) {
    index[&op] = ops.size();
    ops.push_back(&op);
    if (auto w = dyn_cast<tt::WriteRowOp>(op)) {
      waveRows = std::max(waveRows, 1 + argRows.lookup(w.getRow()));
    }
    if (auto w = dyn_cast<tt::StateStoreOp>(op))
      waveRows = std::max(waveRows, 1 + argRows.lookup(w.getSlot()));
  }

    if (!opt.plan) {
      tspc::part::PlanSpec modPlan;
      bool found = false;
      if (!tspc::part::PlanSpec::extractFromModule(module, modPlan, found, error))
        return false;
      if (found)
        opt.plan = std::move(modPlan);
    }

  llvm::DenseSet<llvm::StringRef> writtenSymbols;
  for (Operation *op : ops)
    if (auto acc = memoryAccess(op); acc && acc->write)
      writtenSymbols.insert(acc->symbol);
  auto isMutableMem = [&](Operation *op) {
    auto acc = memoryAccess(op);
    if (!acc)
      return false;
    return acc->write || isa<tt::LoadSlotOp, tt::StateLoadOp>(op) ||
           writtenSymbols.count(acc->symbol) > 0 || state.count(acc->symbol.str()) > 0;
  };

  // Barrier-preserving min-live-width reorder before placement cuts when independent branches
  // inflate cross-stage live width by >= 30% (skipped for plans, groups, or explicit partitions).
  if (opt.allowPreCutReorder && opt.reuse && opt.groups <= 1 && opt.chipOverride.empty() && !opt.plan &&
      llvm::none_of(ops, [](Operation *op) {
        return op->hasAttr("tsp_part.chip") || op->hasAttr("tsp_part.stage");
      })) {
    // A mutable resident cannot span a cut. When paging fails, sinking
    // its first write to its first read can separate otherwise overlapping
    // state lifetimes. Distinct resident symbols do not alias. Never cross
    // another access to the same symbol, a collective, or a commit.
    bool reorderedAny = false;
    if (opt.sinkStateWrites) {
      // Work backwards so multiple writes keep their relative order.
      for (auto *op : llvm::reverse(ops)) {
        auto write = dyn_cast<tt::WriteRowOp>(op);
        if (!write || !state.count(write.getTable().str()))
          continue;
        bool crossed = false;
        for (auto *next = op->getNextNode(); next; next = next->getNextNode()) {
          if (isCollectiveOp(next) || isa<tt::CommitOp, func::ReturnOp>(next) || next->getNumRegions())
            break;
          if (auto access = memoryAccess(next)) {
            if (access->symbol == write.getTable()) {
              if (crossed) {
                op->moveBefore(next);
                reorderedAny = true;
              }
              break;
            }
            crossed |= state.count(access->symbol.str()) != 0;
          } else if (next->getNumResults() == 0) {
            break;
          }
        }
      }
      if (reorderedAny) {
        ops.clear();
        for (Operation &op : body)
          ops.push_back(&op);
      }
    }
    auto prePlanes = [](Type t) -> int {
      auto v = dyn_cast<VectorType>(t);
      if (!v)
        return 0;
      Type e = v.getElementType();
      if (e.isF16())
        return 2;
      if (isa<Float8E4M3FNType>(e) || e.isInteger(8))
        return 1;
      return 4;
    };
    auto isPreBarrier = [&](Operation *op) {
      return isMutableMem(op) || isCollectiveOp(op) || isa<tt::CommitOp, func::ReturnOp>(op) ||
             op->getNumResults() > 1 || op->getNumRegions() > 0;
    };
    llvm::DenseMap<Value, int> preUses;
    llvm::DenseSet<Value> preRetVals;
    for (Operation *op : ops) {
      if (isa<func::ReturnOp>(op)) {
        for (Value v : op->getOperands())
          preRetVals.insert(v);
      } else {
        for (Value v : op->getOperands())
          preUses[v]++;
      }
    }
    const int nOps = int(ops.size());
    int i = 0;
    while (i < nOps) {
      if (isPreBarrier(ops[i])) {
        if (!isa<func::ReturnOp>(ops[i]))
          for (Value v : ops[i]->getOperands())
            preUses[v]--;
        ++i;
        continue;
      }
      int j = i;
      while (j < nOps && !isPreBarrier(ops[j]))
        ++j;
      const int m = j - i;
      if (m >= 8) {
        llvm::DenseMap<Operation *, int> slotOfOp;
        for (int k = 0; k < m; ++k)
          slotOfOp[ops[i + k]] = k;
        std::vector<int> indeg(m, 0);
        std::vector<llvm::SmallVector<int, 4>> adj(m);
        for (int k = 0; k < m; ++k) {
          Operation *op = ops[i + k];
          llvm::SmallVector<int, 4> uniqDeps;
          for (Value v : op->getOperands()) {
            Operation *def = v.getDefiningOp();
            if (!def)
              continue;
            auto it = slotOfOp.find(def);
            if (it != slotOfOp.end()) {
              int p = it->second;
              if (!llvm::is_contained(uniqDeps, p)) {
                uniqDeps.push_back(p);
                adj[p].push_back(k);
                ++indeg[k];
              }
            }
          }
        }

        // Measure original segment internal live vector width (excluding remat).
        llvm::DenseMap<Value, int> simUsesOrig = preUses;
        int origLive = 0, origPeak = 0;
        for (int k = 0; k < m; ++k) {
          Operation *op = ops[i + k];
          llvm::SmallDenseMap<Value, int, 4> opMult;
          for (Value v : op->getOperands())
            opMult[v]++;
          int deadP = 0;
          for (auto &[v, mult] : opMult) {
            if (isa<BlockArgument>(v) || preRetVals.count(v))
              continue;
            Operation *def = v.getDefiningOp();
            if (!def || remat(def) || !slotOfOp.count(def))
              continue;
            if (simUsesOrig.lookup(v) <= mult)
              deadP += prePlanes(v.getType());
          }
          int outP = (!remat(op) && op->getNumResults() && !preRetVals.count(op->getResult(0)))
                         ? prePlanes(op->getResult(0).getType())
                         : 0;
          origLive += outP;
          origPeak = std::max(origPeak, origLive);
          origLive = std::max(0, origLive - deadP);
          for (Value v : op->getOperands())
            simUsesOrig[v]--;
        }

        // Try min-live-width topological order for the segment.
        llvm::DenseMap<Value, int> simUsesCand = preUses;
        std::vector<int> ready;
        for (int k = 0; k < m; ++k)
          if (indeg[k] == 0)
            ready.push_back(k);
        std::vector<int> candOrder;
        candOrder.reserve(m);
        int candLive = 0, candPeak = 0, lastScheduled = -1;
        while (!ready.empty()) {
          int bestPos = 0;
          int bestDelta = INT_MAX, bestHot = 1, bestIdx = INT_MAX;
          for (int rPos = 0; rPos < int(ready.size()); ++rPos) {
            int k = ready[rPos];
            Operation *op = ops[i + k];
            int outP = (!remat(op) && op->getNumResults() && !preRetVals.count(op->getResult(0)))
                           ? prePlanes(op->getResult(0).getType())
                           : 0;
            int deadP = 0, hot = 0;
            llvm::SmallDenseMap<Value, int, 4> opMult;
            for (Value v : op->getOperands())
              opMult[v]++;
            for (auto &[v, mult] : opMult) {
              if (isa<BlockArgument>(v) || preRetVals.count(v))
                continue;
              Operation *def = v.getDefiningOp();
              if (!def || remat(def))
                continue;
              if (simUsesCand.lookup(v) <= mult)
                deadP += prePlanes(v.getType());
              if (lastScheduled >= 0 && def == ops[i + lastScheduled])
                hot = -1;
            }
            int delta = outP - deadP;
            if (std::tie(delta, hot, k) < std::tie(bestDelta, bestHot, bestIdx)) {
              bestDelta = delta;
              bestHot = hot;
              bestIdx = k;
              bestPos = rPos;
            }
          }
          int chosen = ready[bestPos];
          ready[bestPos] = ready.back();
          ready.pop_back();
          candOrder.push_back(chosen);
          Operation *op = ops[i + chosen];
          llvm::SmallDenseMap<Value, int, 4> opMult;
          for (Value v : op->getOperands())
            opMult[v]++;
          int deadP = 0;
          for (auto &[v, mult] : opMult) {
            if (isa<BlockArgument>(v) || preRetVals.count(v))
              continue;
            Operation *def = v.getDefiningOp();
            if (!def || remat(def) || !slotOfOp.count(def))
              continue;
            if (simUsesCand.lookup(v) <= mult)
              deadP += prePlanes(v.getType());
          }
          int outP = (!remat(op) && op->getNumResults() && !preRetVals.count(op->getResult(0)))
                         ? prePlanes(op->getResult(0).getType())
                         : 0;
          candLive += outP;
          candPeak = std::max(candPeak, candLive);
          candLive = std::max(0, candLive - deadP);
          lastScheduled = chosen;
          for (Value v : op->getOperands())
            simUsesCand[v]--;
          for (int nxt : adj[chosen])
            if (--indeg[nxt] == 0)
              ready.push_back(nxt);
        }

        if (j < nOps && int(candOrder.size()) == m && origPeak > 0 && candPeak * 10 <= origPeak * 7) {
          Operation *anchor = ops[j];
          for (int chosen : candOrder)
            ops[i + chosen]->moveBefore(anchor);
          reorderedAny = true;
          preUses = std::move(simUsesCand);
        } else {
          preUses = std::move(simUsesOrig);
        }
      } else {
        for (int k = i; k < j; ++k)
          for (Value v : ops[k]->getOperands())
            preUses[v]--;
      }
      i = j;
    }
    reordered = reorderedAny;
    if (reorderedAny) {
      if (opt.onReordered)
        opt.onReordered();
      index.clear();
      ops.clear();
      for (Operation &op : body) {
        index[&op] = ops.size();
        ops.push_back(&op);
      }
    }
  }

  overflowChip = -1;
  for (attempts = 1; attempts <= 12; ++attempts) {
    chips.clear();
    results.clear();
    transfers.clear();
  collectives.clear();
    std::vector<int> physicalOverride;
    bool explicitChips = false;
    const bool placed = placeWithPlan(module, body, opt, placement, physicalOverride, explicitChips, error);
    if (!placed && !explicitChips) {
      explicitChips = !opt.chipOverride.empty() ||
                      llvm::any_of(ops, [](Operation *op) {
                        return op->hasAttr("tsp_part.chip") || isCollectiveOp(op);
                      });
    }
    hasExplicitChips = explicitChips;
    if (!placed)
      return false;
    int sysK = placement.chips;
    for (int c : physicalOverride)
      sysK = std::max(sysK, c + 1);
    if (opt.topology)
      sysK = std::max(sysK, opt.topology->K);
    if (sysK > opt.maxChips) {
      error = "topology/physical allocation requires " + std::to_string(sysK) +
              " chips, exceeding max-chips=" + std::to_string(opt.maxChips);
      return false;
    }
    const int K = sysK;
    if (opt.topology) {
      if (opt.topology->K < K) {
        error = "topology has " + std::to_string(opt.topology->K) + " chips, but placement requires at least " +
                std::to_string(K);
        return false;
      }
      topology = *opt.topology;
    } else {
      topology = Topology::dragonfly(K, machine().links);
    }
    if (!physicalOverride.empty()) {
      physical = std::move(physicalOverride);
    } else {
      physical = topology.order(); // stage -> chip
      if (opt.identityOrder || explicitChips)
        for (int c = 0; c < K; ++c)
          physical[c] = c;
    }
    std::vector<std::vector<Operation *>> chipOps(K);
    for (size_t i = 0; i < ops.size(); ++i) {
      Operation *op = ops[i];
      if (!isCollectiveOp(op) && !isa<func::ReturnOp>(op))
        chipOps[physical[placement.chipOf[i]]].push_back(op);
    }
    // The bound keeps values from waiting long in the SRAM that a model's weights leave free. A chip without weights
    // has no such pressure, and there the bound only crowds the instruction text past what its fetches can carry.
    auto resolveChipWindow = [&](ArrayRef<Operation *> myOps) -> int {
      if (opt.searchWindow >= 0)
        return opt.searchWindow;
      if (!opt.reuse || opt.fetchGap || myOps.size() < 256)
        return 0;
      std::set<std::tuple<llvm::StringRef, int, int>> seenBlocks;
      int64_t estWeightWords = 0;
      for (Operation *op : myOps) {
        if (auto mv = dyn_cast<tt::MatvecOp>(op)) {
          if (seenBlocks.insert({mv.getWeight(), int(mv.getRow()), int(mv.getCol())}).second)
            estWeightWords += int64_t((mv.getRows() + 7) / 8) * 16;
        } else if (auto gm = dyn_cast<tt::GatherMatvecOp>(op)) {
          if (seenBlocks.insert({gm.getWeight(), -1, int(gm.getCol())}).second)
            estWeightWords += int64_t((gm.getRows() + 7) / 8) * 16;
        }
      }
      return (estWeightWords > 0 && estWeightWords < int64_t(geometry().PresentPerHemi) * 256) ? 512 : 0;
    };
    chips.reserve(K);
    for (int c = 0; c < K; ++c) {
      chips.push_back(std::make_unique<Scheduler>());
      chips.back()->chipId = c;
      chips.back()->reuse = opt.reuse;
      chips.back()->chain = opt.chain;
      chips.back()->weightBanks = opt.weightBanks;
      if (auto it = opt.fetchPace.find(c); it != opt.fetchPace.end())
        chips.back()->fetchPace = it->second;
      chips.back()->fetchGap = opt.fetchGap;
      chips.back()->alloc.valueWordCap = opt.valueWordCap;
      chips.back()->searchWindow = resolveChipWindow(chipOps[c]);
      if (auto it = opt.dense.find(c); it != opt.dense.end())
        chips.back()->res.dense = it->second;
    }
    std::vector<uint8_t> beginOk(K, 1);
    parallelFor(size_t(K), 16, [&](size_t c) {
      beginOk[c] = chips[c]->beginPrepared(allResidents, stateDtypes, argRows, chipOps[c]);
    });
    for (int c = 0; c < K; ++c)
      if (!beginOk[c]) {
        if (chips[c]->alloc.overflow)
          overflowChip = c;
        error = "chip " + std::to_string(c) + ": " + chips[c]->error;
        return false;
      }
    LinkLedger ledger;
    std::vector<llvm::DenseMap<Value, HS>> homes(K);
    llvm::DenseMap<Value, int> owner;
    llvm::DenseMap<Value, llvm::SmallVector<int, 2>> valHolders;
    std::vector<llvm::DenseMap<int, int>> homeRefs(K);
    auto trackHome = [&](int c, Value v) {
      auto it = homes[c].find(v);
      if (it == homes[c].end())
        return;
      auto &holders = valHolders[v];
      if (!llvm::is_contained(holders, c)) {
        holders.push_back(c);
        if (it->second.h.id != 0)
          homeRefs[c][it->second.h.id]++;
      }
    };
    auto releaseHome = [&](int x, const HS &dying) {
      if (dying.h.id == 0) {
        chips[x]->release(dying);
        return;
      }
      auto rit = homeRefs[x].find(dying.h.id);
      if (rit == homeRefs[x].end() || --rit->second <= 0) {
        if (rit != homeRefs[x].end())
          homeRefs[x].erase(rit);
        chips[x]->release(dying);
      }
    };
    auto releaseFromChip = [&](int x, Value v) {
      auto it = homes[x].find(v);
      if (it == homes[x].end())
        return;
      HS dying = it->second;
      homes[x].erase(it);
      releaseHome(x, dying);
    };
    auto releaseDeadValue = [&](Value v) {
      auto it = valHolders.find(v);
      if (it == valHolders.end())
        return;
      for (int x : it->second)
        releaseFromChip(x, v);
      valHolders.erase(it);
    };
    // uses left per value (program order, over all chips): at 0 every chip's copy of it is released
    llvm::DenseMap<Value, int> usesLeft;
    for (Operation *op : ops)
      if (!isa<func::ReturnOp>(op))
        for (Value v : op->getOperands())
          usesLeft[v]++;
    llvm::DenseSet<Value> results_;
    for (Value v : body.getTerminator()->getOperands())
      results_.insert(v); // the host reads them after the run: never released
    // Mutable state arguments committed via tt::CommitOp keep one canonical argHome on their commit chip.
    llvm::DenseMap<Value, int> stateArgChip;
    for (size_t i = 0; i < ops.size(); ++i) {
      if (auto commit = dyn_cast<tt::CommitOp>(ops[i])) {
        int cc = physical[placement.chipOf[i]];
        for (size_t k = 0; k < commit.getPairs().size(); k += 2)
          if (auto ba = dyn_cast<BlockArgument>(commit.getPairs()[k]))
            stateArgChip[ba] = cc;
      }
    }
    int overflow = -1;
    std::function<bool(Value, int)> ensure = [&](Value v, int c) -> bool {
      if (!isa<VectorType>(v.getType()) || homes[c].count(v))
        return true;
      if (auto ba = dyn_cast<BlockArgument>(v)) {
        auto sit = stateArgChip.find(ba);
        if (sit != stateArgChip.end() && sit->second != c) {
          if (!ensure(v, sit->second))
            return false;
        } else {
          homes[c][v] = {chips[c]->argHome(ba.getArgNumber(), dtypeOf(v.getType())), 0};
          if (!owner.count(v))
            owner[v] = c;
          trackHome(c, v);
          return true;
        }
      }
      Operation *def = v.getDefiningOp();
      if (def && remat(def)) {
        if (!chips[c]->op(*def, homes[c]))
          return false;
        trackHome(c, v);
        return true;
      }
      auto it = owner.find(v);
      if (it == owner.end()) {
        error = "a value used before it is made";
        return false;
      }
      // from the chip holding it (its maker, or a relay) nearest to c, hop by hop; each relay keeps its copy
      std::vector<int> path;
      auto holders = valHolders.lookup(v);
      if (holders.size() > 1)
        llvm::sort(holders);
      for (int x : holders)
        if (homes[x].count(v)) {
          auto p = topology.route(x, c, {}, K);
          if (!p.empty() && (path.empty() || p.size() < path.size()))
            path = p;
        }
      if (path.empty()) {
        error = "no route to chip " + std::to_string(c);
        return false;
      }
      HS cur = homes[path[0]].at(v);
      const int recvSkew = machine().time("receive").second;
      std::vector<System::Hop> hopEvents;
      for (size_t h = 0; h + 1 < path.size(); ++h) {
        int x = path[h], y = path[h + 1];
        int lx = topology.linkTo(x, y), ly = topology.peer.at({x, lx}).second;
        long minS = ledger.minNextSend(x, lx, cur.h.width(), topology.linkLatencyMinFor(x, lx));
        auto sends = chips[x]->send(cur, y, lx, minS);
        if (!chips[x]->error.empty() || chips[x]->alloc.overflow) {
          if (!chips[x]->error.empty())
            error = "chip " + std::to_string(x) + ": " + chips[x]->error;
          return false;
        }
        cur = chips[y]->receive(x, ly, cur.h.dtype, sends, topology.linkLatencyMaxFor(x, lx));
        if (!chips[y]->error.empty() || chips[y]->alloc.overflow) {
          if (!chips[y]->error.empty())
            error = "chip " + std::to_string(y) + ": " + chips[y]->error;
          return false;
        }
        System::Hop hopEv{x, lx, y, ly, {}, {}};
        const auto &pairs = chips[y]->linkPairs[ly];
        size_t nS = sends.size();
        for (size_t pi = pairs.size() - nS; pi < pairs.size(); ++pi) {
          ledger.record(x, lx, y, ly, pairs[pi].first, pairs[pi].second + recvSkew);
          hopEv.sendCycles.push_back(pairs[pi].first);
          hopEv.recvCycles.push_back(pairs[pi].second);
        }
        hopEvents.push_back(std::move(hopEv));
        homes[y][v] = cur;
        trackHome(y, v);
      }
      transfers.push_back({path.front(), c, cur.h.width(), int(path.size()) - 1, path, -1, std::move(hopEvents)});
      return true;
    };
    // The walk order. With row groups (opt.groups > 1), each chip's ops go group by group (a group = consecutive
    // wave rows), so that the chip finishes a group's whole stage, the next chip starts on it, and the chips
    // overlap (a pipeline); otherwise program order. Rows are tagged by dataflow from the row arguments,
    // and an op with no row (a constant) keeps its place.
    std::vector<int> order(ops.size());
    for (size_t i = 0; i < ops.size(); ++i)
      order[i] = i;
    if (opt.groups > 1 && !hasExplicitChips) {
      auto rowOfVal = argRows;
      std::vector<int> grp(ops.size(), -1);
      struct AccessGroups {
        int read = 0, write = 0;
      };
      std::map<std::pair<llvm::StringRef, int>, AccessGroups> lastAccessGroup;
      llvm::DenseSet<int> orderedStages;
      for (size_t i = 0; i < ops.size(); ++i) {
        int r = -1;
        for (Value v : ops[i]->getOperands()) {
          auto it = rowOfVal.find(v);
          if (it != rowOfVal.end() && it->second >= 0)
            r = std::max(r, it->second);
        }
        for (Value v : ops[i]->getResults())
          rowOfVal[v] = r;
        grp[i] = r < 0 || waveRows == 0 ? -1 : r * opt.groups / waveRows;
        int group = std::max(grp[i], 0);
        auto noteAccess = [&](llvm::StringRef sym, int col, int lanes, bool write) {
          for (int k = col / geometry().VL; k <= (col + lanes - 1) / geometry().VL; ++k) {
            AccessGroups &previous = lastAccessGroup[{sym, k}];
            if (previous.write > group || (write && previous.read > group))
              orderedStages.insert(placement.chipOf[i]);
            int &last = write ? previous.write : previous.read;
            last = std::max(last, group);
          }
        };
        if (auto access = memoryAccess(ops[i]))
          noteAccess(access->symbol, access->col, access->lanes, access->write);
      }
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (isa<func::ReturnOp>(ops[a]) || isa<func::ReturnOp>(ops[b]))
          return !isa<func::ReturnOp>(ops[a]) && isa<func::ReturnOp>(ops[b]);
        int sa = placement.chipOf[a], sb = placement.chipOf[b];
        if (sa != sb)
          return sa < sb;
        // Keep IR order on stages where grouping would reverse a conflict on the same resident chunk.
        if (orderedStages.contains(sa))
          return false;
        return std::max(grp[a], 0) < std::max(grp[b], 0);
      });
    } else if (!hasExplicitChips && opt.reuse) {
      auto planesOfType = [](Type t) -> int {
        auto v = dyn_cast<VectorType>(t);
        if (!v)
          return 0;
        Type e = v.getElementType();
        if (e.isF16())
          return 2;
        if (isa<Float8E4M3FNType>(e) || e.isInteger(8))
          return 1;
        return 4;
      };
      auto isBarrier = [&](Operation *op) {
        return isMutableMem(op) || isCollectiveOp(op) || isa<tt::CommitOp, func::ReturnOp>(op) ||
               op->getNumResults() > 1;
      };
      llvm::DenseMap<Value, int> simUses = usesLeft;
      const int nOps = int(ops.size());
      int i = 0;
      while (i < nOps) {
        if (isBarrier(ops[i]) || remat(ops[i])) {
          if (!isa<func::ReturnOp>(ops[i]))
            for (Value v : ops[i]->getOperands())
              simUses[v]--;
          ++i;
          continue;
        }
        int chip = placement.chipOf[i];
        int j = i;
        std::vector<int> pureSlots;
        while (j < nOps && !isBarrier(ops[j]) && (remat(ops[j]) || placement.chipOf[j] == chip)) {
          if (!remat(ops[j]))
            pureSlots.push_back(j);
          ++j;
        }
        if (pureSlots.size() >= 3) {
          llvm::DenseMap<Operation *, int> slotOfOp;
          const int m = int(pureSlots.size());
          for (int k = 0; k < m; ++k)
            slotOfOp[ops[pureSlots[k]]] = k;
          std::vector<int> indeg(m, 0);
          std::vector<llvm::SmallVector<int, 4>> adj(m);
          for (int k = 0; k < m; ++k) {
            Operation *op = ops[pureSlots[k]];
            llvm::SmallVector<int, 4> uniqDeps;
            for (Value v : op->getOperands()) {
              Operation *def = v.getDefiningOp();
              if (!def || remat(def))
                continue;
              auto it = slotOfOp.find(def);
              if (it != slotOfOp.end()) {
                int p = it->second;
                if (!llvm::is_contained(uniqDeps, p)) {
                  uniqDeps.push_back(p);
                  adj[p].push_back(k);
                  ++indeg[k];
                }
              }
            }
          }
          llvm::DenseMap<Value, int> simOrig = simUses;
          int origLive = 0, origPeak = 0;
          for (int k = 0; k < m; ++k) {
            Operation *op = ops[pureSlots[k]];
            llvm::SmallDenseMap<Value, int, 4> opMult;
            for (Value v : op->getOperands())
              opMult[v]++;
            int deadP = 0;
            for (auto &[v, mult] : opMult) {
              if (isa<BlockArgument>(v) || results_.count(v))
                continue;
              Operation *def = v.getDefiningOp();
              if (!def || remat(def) || !slotOfOp.count(def))
                continue;
              if (simOrig.lookup(v) <= mult)
                deadP += planesOfType(v.getType());
            }
            int outP = (op->getNumResults() && !results_.count(op->getResult(0)))
                           ? planesOfType(op->getResult(0).getType())
                           : 0;
            origLive += outP;
            origPeak = std::max(origPeak, origLive);
            origLive = std::max(0, origLive - deadP);
            for (Value v : op->getOperands())
              simOrig[v]--;
          }
          llvm::DenseMap<Value, int> simCand = simUses;
          std::vector<int> ready;
          for (int k = 0; k < m; ++k)
            if (indeg[k] == 0)
              ready.push_back(k);
          std::vector<int> candOrder;
          candOrder.reserve(m);
          int candLive = 0, candPeak = 0, lastScheduled = -1;
          for (int step = 0; step < m && !ready.empty(); ++step) {
            int bestPos = 0;
            int bestDelta = INT_MAX, bestHot = 1, bestIdx = INT_MAX;
            for (int rPos = 0; rPos < int(ready.size()); ++rPos) {
              int k = ready[rPos];
              Operation *op = ops[pureSlots[k]];
              int outP = op->getNumResults() ? planesOfType(op->getResult(0).getType()) : 0;
              int deadP = 0;
              int hot = 0;
              llvm::SmallDenseMap<Value, int, 4> opMult;
              for (Value v : op->getOperands())
                opMult[v]++;
              for (auto &[v, mult] : opMult) {
                if (isa<BlockArgument>(v) || results_.count(v))
                  continue;
                Operation *def = v.getDefiningOp();
                if (!def || remat(def))
                  continue;
                if (simCand.lookup(v) <= mult)
                  deadP += planesOfType(v.getType());
                if (lastScheduled >= 0 && def == ops[pureSlots[lastScheduled]])
                  hot = -1;
              }
              int delta = outP - deadP;
              if (std::tie(delta, hot, k) < std::tie(bestDelta, bestHot, bestIdx)) {
                bestDelta = delta;
                bestHot = hot;
                bestIdx = k;
                bestPos = rPos;
              }
            }
            int chosen = ready[bestPos];
            ready[bestPos] = ready.back();
            ready.pop_back();
            candOrder.push_back(chosen);
            Operation *op = ops[pureSlots[chosen]];
            llvm::SmallDenseMap<Value, int, 4> opMult;
            for (Value v : op->getOperands())
              opMult[v]++;
            int deadP = 0;
            for (auto &[v, mult] : opMult) {
              if (isa<BlockArgument>(v) || results_.count(v))
                continue;
              Operation *def = v.getDefiningOp();
              if (!def || remat(def) || !slotOfOp.count(def))
                continue;
              if (simCand.lookup(v) <= mult)
                deadP += planesOfType(v.getType());
            }
            int outP = (op->getNumResults() && !results_.count(op->getResult(0)))
                           ? planesOfType(op->getResult(0).getType())
                           : 0;
            candLive += outP;
            candPeak = std::max(candPeak, candLive);
            candLive = std::max(0, candLive - deadP);
            lastScheduled = chosen;
            for (Value v : op->getOperands())
              simCand[v]--;
            for (int nxt : adj[chosen])
              if (--indeg[nxt] == 0)
                ready.push_back(nxt);
          }
          if (int(candOrder.size()) == m && origPeak >= 24 && candPeak * 10 <= origPeak * 8) {
            for (int step = 0; step < m; ++step)
              order[pureSlots[step]] = pureSlots[candOrder[step]];
          }
        }
        for (int k : pureSlots)
          for (Value v : ops[k]->getOperands())
            simUses[v]--;
        for (int p = i; p < j; ++p)
          if (remat(ops[p]))
            for (Value v : ops[p]->getOperands())
              simUses[v]--;
        i = j;
      }
    }
    bool ok = true;
    int nextLocalProbe = 0;
    int prevChip = -1;
    for (int oi = 0; oi < (int)ops.size() && ok; ++oi) {
      int i = order[oi];
      Operation *op = ops[i];
      int c = physical[placement.chipOf[i]];
      if (remat(op))
        continue; // made where it is used
      if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        for (auto [slot, v] : llvm::enumerate(ret.getOperands())) {
          auto it = owner.find(v);
          int rc = (int(slot) < int(opt.outputChips.size()) && opt.outputChips[slot] >= 0)
                       ? opt.outputChips[slot]
                       : (it == owner.end() ? c : it->second);
          if (!ensure(v, rc)) {
            ok = false;
            break;
          }
          HS value = homes[rc].at(v);
          // The host reads fixed result homes; a runtime-patched resident
          // address must first become an ordinary SSA allocation.
          if (value.h.patchArg >= 0) value = chips[rc]->move(value);
          results.push_back({rc, value.h});
        }
        continue;
      }
      bool collective = isCollectiveOp(op);
      if (collective) {
        if (progress && oi % 100 == 0)
          llvm::errs() << "tspc-sched: op " << oi << " " << op->getName().getStringRef() << " (collective)\n";
        auto tp0 = std::chrono::steady_clock::now();
        ok = expandCollective(op, topology, physical, chips, homes, owner, ledger, transfers, collectives, ensure,
                              error);
        if (ok) {
          for (Value r : op->getResults())
            if (auto it = owner.find(r); it != owner.end())
              trackHome(it->second, r);
        }
        if (profile) {
          auto &e = prof[op->getName().getStringRef().str()];
          e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
          e.second++;
        }
        if (ok && tracePath) {
          int safe = -1;
          if (op->getNumResults()) {
            for (Value r : op->getResults()) {
              int rc = owner.lookup(r);
              if (homes[rc].count(r))
                safe = std::max(safe, homes[rc].at(r).safe);
            }
          }
          trace += std::to_string(i) + " " + std::to_string(c) + " " + op->getName().getStringRef().str() + " - " +
                   std::to_string(safe) + " " + std::to_string(chips[c]->prog.insns.size()) + "\n";
        }
      } else {
        if (oi >= nextLocalProbe && hasExplicitChips && K > 1 && opt.groups <= 1 && !tracePath && !profile && !progress) {
          int segEnd = oi + 1;
          while (segEnd < (int)ops.size()) {
            Operation *sop = ops[order[segEnd]];
            if (isCollectiveOp(sop) || isa<func::ReturnOp>(sop))
              break;
            ++segEnd;
          }
          // A failed locality test falls through to the ordinary ordered
          // scheduler. Rechecking each suffix of the same segment can cost
          // quadratic time on a long pipeline with a cross-chip dependency.
          // Probe once per segment. A collective starts a fresh segment.
          nextLocalProbe = segEnd;
          if (segEnd - oi >= 64) {
            llvm::DenseMap<Value, int> segDefChip;
            std::vector<std::vector<Operation *>> segOps(K);
            bool strictlyLocal = true;
            for (int sj = oi; sj < segEnd; ++sj) {
              Operation *sop = ops[order[sj]];
              if (remat(sop))
                continue;
              int sc = physical[placement.chipOf[order[sj]]];
              for (Value v : sop->getOperands()) {
                if (!isa<VectorType>(v.getType()))
                  continue;
                if (auto ba = dyn_cast<BlockArgument>(v)) {
                  auto sit = stateArgChip.find(ba);
                  if (sit != stateArgChip.end() && sit->second != sc) {
                    strictlyLocal = false;
                    break;
                  }
                  continue;
                }
                if (homes[sc].count(v))
                  continue;
                auto dit = segDefChip.find(v);
                if (dit != segDefChip.end() && dit->second == sc)
                  continue;
                Operation *def = v.getDefiningOp();
                if (def && remat(def) && def->getNumOperands() == 0)
                  continue;
                strictlyLocal = false;
                break;
              }
              if (!strictlyLocal)
                break;
              segOps[sc].push_back(sop);
              for (Value r : sop->getResults())
                segDefChip[r] = sc;
            }
            if (strictlyLocal) {
              std::vector<int> activeChips;
              for (int ac = 0; ac < K; ++ac)
                if (!segOps[ac].empty())
                  activeChips.push_back(ac);
              std::vector<llvm::DenseMap<Value, int>> segLocalUses(K);
              for (int ac : activeChips)
                for (Operation *sop : segOps[ac])
                  for (Value v : sop->getOperands())
                    segLocalUses[ac][v]++;
              std::vector<llvm::DenseMap<Value, int>> chipLocalDead(K);
              for (int ac : activeChips)
                for (auto &[v, cnt] : segLocalUses[ac]) {
                  if (isa<BlockArgument>(v) || results_.count(v))
                    continue;
                  auto uit = usesLeft.find(v);
                  if (uit == usesLeft.end() || uit->second != cnt)
                    continue;
                  auto dit = segDefChip.find(v);
                  bool ownedHere = (dit != segDefChip.end() && dit->second == ac);
                  if (!ownedHere) {
                    auto vhit = valHolders.find(v);
                    ownedHere = (vhit != valHolders.end() && llvm::is_contained(vhit->second, ac));
                  }
                  if (ownedHere)
                    chipLocalDead[ac][v] = cnt;
                }
              std::vector<std::vector<Value>> addedHolders(K);
              std::vector<llvm::DenseSet<Value>> erasedLocal(K);
              std::vector<uint8_t> chipOk(K, 1);
              auto runChipSegment = [&](int ac) {
                auto &chHomes = homes[ac];
                auto &chRefs = homeRefs[ac];
                auto &chSched = *chips[ac];
                auto &chDead = chipLocalDead[ac];
                auto &chAdded = addedHolders[ac];
                auto &chErased = erasedLocal[ac];
                auto trackLocal = [&](Value v) {
                  auto it = chHomes.find(v);
                  if (it == chHomes.end())
                    return;
                  chAdded.push_back(v);
                  if (it->second.h.id != 0)
                    chRefs[it->second.h.id]++;
                };
                for (Operation *sop : segOps[ac]) {
                  for (Value v : sop->getOperands()) {
                    if (!isa<VectorType>(v.getType()) || chHomes.count(v))
                      continue;
                    if (auto ba = dyn_cast<BlockArgument>(v)) {
                      chHomes[v] = {chSched.argHome(ba.getArgNumber(), dtypeOf(v.getType())), 0};
                      trackLocal(v);
                    } else {
                      Operation *def = v.getDefiningOp();
                      if (!def || !remat(def) || !chSched.op(*def, chHomes) || !chHomes.count(v)) {
                        chipOk[ac] = 0;
                        return;
                      }
                      trackLocal(v);
                    }
                  }
                  if (!chSched.op(*sop, chHomes)) {
                    chipOk[ac] = 0;
                    return;
                  }
                  for (Value res : sop->getResults())
                    trackLocal(res);
                  for (Value v : sop->getOperands()) {
                    auto dit = chDead.find(v);
                    if (dit != chDead.end() && --dit->second == 0) {
                      auto hit = chHomes.find(v);
                      if (hit != chHomes.end()) {
                        HS dying = hit->second;
                        chHomes.erase(hit);
                        releaseHome(ac, dying);
                        chErased.insert(v);
                      }
                    }
                  }
                }
              };
              parallelFor(activeChips.size(), 16, [&](size_t i) { runChipSegment(activeChips[i]); });
              int failChip = -1;
              for (int ac : activeChips)
                if (!chipOk[ac]) {
                  failChip = ac;
                  break;
                }
              if (failChip >= 0) {
                ok = false;
                if (error.empty())
                  error = "chip " + std::to_string(failChip) + ": " + chips[failChip]->error;
              } else {
                for (int ac : activeChips) {
                  for (Value v : addedHolders[ac]) {
                    if (erasedLocal[ac].count(v))
                      continue;
                    auto &holders = valHolders[v];
                    if (!llvm::is_contained(holders, ac))
                      holders.push_back(ac);
                    if (isa<BlockArgument>(v) && !owner.count(v))
                      owner[v] = ac;
                  }
                  for (Operation *sop : segOps[ac])
                    for (Value res : sop->getResults())
                      owner[res] = ac;
                }
                for (int sj = oi; sj < segEnd; ++sj) {
                  Operation *sop = ops[order[sj]];
                  if (remat(sop))
                    continue;
                  for (Value v : sop->getOperands())
                    if (--usesLeft[v] == 0 && !isa<BlockArgument>(v) && !results_.count(v))
                      releaseDeadValue(v);
                }
                oi = segEnd - 1;
                continue;
              }
            }
          }
        }
        if (ok && K > 1 && opt.groups <= 1 && !hasExplicitChips && c != prevChip) {
          prevChip = c;
          llvm::DenseSet<Value> seenPending;
          std::vector<std::tuple<int, int, Value>> pending;
          for (int oj = oi; oj < (int)ops.size(); ++oj) {
            Operation *sop = ops[order[oj]];
            if (isa<func::ReturnOp>(sop) || isCollectiveOp(sop))
              break;
            if (!remat(sop) && physical[placement.chipOf[order[oj]]] != c)
              break;
            for (Value v : sop->getOperands()) {
              if (!isa<VectorType>(v.getType()) || homes[c].count(v) || isa<BlockArgument>(v))
                continue;
              if (Operation *def = v.getDefiningOp(); def && remat(def))
                continue;
              if (!seenPending.insert(v).second)
                continue;
              auto oit = owner.find(v);
              if (oit != owner.end() && oit->second != c && homes[oit->second].count(v))
                pending.emplace_back(homes[oit->second].at(v).safe, int(pending.size()), v);
            }
          }
          std::sort(pending.begin(), pending.end(), [](const auto &a, const auto &b) {
            return std::tie(std::get<0>(a), std::get<1>(a)) < std::tie(std::get<0>(b), std::get<1>(b));
          });
          for (const auto &item : pending) {
            if (!ensure(std::get<2>(item), c)) {
              ok = false;
              break;
            }
          }
        }
        if (ok) {
          for (Value v : op->getOperands())
            if (!ensure(v, c)) {
              ok = false;
              break;
            }
          if (progress && oi % 100 == 0)
            llvm::errs() << "tspc-sched: op " << oi << " " << op->getName().getStringRef() << " on chip " << c
                         << " (last cycle " << chips[c]->prog.last() << ")\n";
          auto tp0 = std::chrono::steady_clock::now();
          if (ok && !chips[c]->op(*op, homes[c]))
            ok = false;
          if (profile) {
            auto &e = prof[op->getName().getStringRef().str()];
            e.first += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            e.second++;
            if (oi % 5000 == 4999) { // print as it goes (a run may be cut short)
              for (auto &[k, v] : prof)
                llvm::errs() << "tspc-sched: profile@" << oi << " " << k << " " << v.second << " ops " << v.first
                             << " s\n";
              for (auto &[k, v] : chips[c]->stats)
                llvm::errs() << "tspc-sched: stats@" << oi << " " << k << " " << v << "\n";
            }
          }
          if (ok && tracePath) {
            llvm::StringRef sym = "-";
            if (auto mv = dyn_cast<tt::MatvecOp>(op))
              sym = mv.getWeight();
            else if (auto a = op->getAttrOfType<FlatSymbolRefAttr>("table"))
              sym = a.getValue();
            int safe = -1;
            if (op->getNumResults() && homes[c].count(op->getResult(0)))
              safe = homes[c].at(op->getResult(0)).safe;
            trace += std::to_string(i) + " " + std::to_string(c) + " " + op->getName().getStringRef().str() + " " +
                     sym.str() + " " + std::to_string(safe) + " " + std::to_string(chips[c]->prog.insns.size());
            for (Value v : op->getOperands()) {
              Operation *d = v.getDefiningOp();
              int src = d ? index.lookup(d) : -1 - int(cast<BlockArgument>(v).getArgNumber());
              auto it = homes[c].find(v);
              trace += " " + std::to_string(src) + ":" + std::to_string(it != homes[c].end() ? it->second.safe : -1);
            }
            trace += "\n";
          }
          if (ok && op->getNumResults()) {
            owner[op->getResult(0)] = c;
            trackHome(c, op->getResult(0));
          }
        }
      }
      if (ok)
        for (Value v : op->getOperands())
          if (--usesLeft[v] == 0 && !isa<BlockArgument>(v) && !results_.count(v))
            releaseDeadValue(v);
      if (!ok)
        for (int k = 0; k < K; ++k)
          if (chips[k]->alloc.overflow) {
            overflowChip = k;
            overflow = std::find(physical.begin(), physical.end(), k) - physical.begin(); // its stage
            if (getenv("TSPC_ALLOC_DEBUG")) {
              const auto &al = chips[k]->alloc;
              std::map<int, int> kinds;
              for (const auto &p : chips[k]->prog.preload)
                kinds[int(p.kind)]++;
              llvm::errs() << "alloc: attempt " << attempts << " stage " << overflow << " bank " << al.overflowBank
                           << " overflows at op " << oi << " of " << ops.size() << "; preloads arg/const/vec/block/bytes";
              for (int t = 0; t < 5; ++t)
                llvm::errs() << " " << kinds[t];
              for (int b = 0; b < 2; ++b) {
                std::vector<std::pair<int, int>> top;
                for (int sl = 0; sl < Slices; ++sl)
                  top.push_back({al.next(sl, b), sl});
                std::sort(top.rbegin(), top.rend());
                llvm::errs() << "; bank " << b << " top";
                for (int t = 0; t < 6; ++t)
                  llvm::errs() << " s" << top[t].second << "=" << top[t].first;
                llvm::errs() << " median " << top[Slices / 2].first;
              }
              llvm::errs() << "\n";
            }
          }
      if (!ok && error.empty())
        error = "chip " + std::to_string(c) + ": " + chips[c]->error;
    }
    if (ok) {
      if (!LinkLedger::verify(topology, chips, error))
        return false;
      error.clear();
      if (tracePath) {
        std::error_code ec;
        llvm::raw_fd_ostream os(tracePath, ec);
        os << "# chips " << K << " physical";
        for (int x : physical)
          os << " " << x;
        os << "\n" << trace;
      }
      return true;
    }
    trace.clear();
    if (overflow < 0 || hasExplicitChips)
      return false;
    // the estimate was short for this chip: give it a smaller budget and place again
    if ((int)opt.budgetScale.size() <= overflow)
      opt.budgetScale.resize(overflow + 1, 1.0);
    opt.budgetScale[overflow] *= 0.9;
    error.clear();
  }
  error = "placement: the allocation still overflows after the retries";
  return false;
}
