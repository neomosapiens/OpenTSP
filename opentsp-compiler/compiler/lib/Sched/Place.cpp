//===- Place.cpp - tspc L2 v0: chip placement ---------------------------------------------------------------===//
//
// Assigns every op of an L1 function to a chip, in program order (contiguous ranges). A chip takes ops until its
// estimated SRAM use would pass its budget; the cut then goes at the op boundary before that point with the lowest
// cost: the value planes live across it (what the cut sends over C2C) plus a weight times the share of the chip
// it would leave unused (so a cut is late unless an earlier one sends far less). Constants, resident
// vector loads and vector arguments are not counted as crossing: every chip that uses one makes its own. A cut
// never falls inside the uses of a state tensor (a KV pool lives on one chip).
//
// The estimate mirrors the scheduler's allocation: bank 0 per slice (weight blocks in install layout round robin
// over the four 16-slice groups, preloaded vectors and constants round robin over the value quads, the install
// layout of a K pool), bank 1 per slice (the value layout of a V pool, one word per value plane round robin over
// the value quads). It is an estimate: the driver (System.cpp) reschedules with a smaller budget for a chip whose
// real allocation overflows.
//
//===--------------------------------------------------------------------------------------------------------===//
#include "tspc/Sched/Place.h"
#include "tspc/Sched/MemoryAccess.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Tile/TileOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringExtras.h"

#include <climits>
#include <deque>
#include <set>

using namespace tspc::sched;
using namespace mlir;
namespace tt = tspc::tile;

namespace {
int planesOf(Type t) {
  auto v = dyn_cast<VectorType>(t);
  if (!v)
    return 0;
  Type e = v.getElementType();
  if (e.isF16())
    return 2;
  if (isa<Float8E4M3FNType>(e) || e.isInteger(8))
    return 1;
  return 4; // f32 and i1 masks (stored as f32)
}

bool isRemat(Operation *op, const std::set<std::string> &state) {
  if (isa<arith::ConstantOp>(op))
    return true;
  if (auto l = dyn_cast<tt::LoadOp>(op))
    return !state.count(l.getTable().str());
  return false;
}

bool isCollective(Operation *op) {
  return isa<tspc::part::AllReduceOp, tspc::part::ReduceScatterOp, tspc::part::AllGatherOp, tspc::part::AllToAllOp>(
      op);
}

ArrayRef<int64_t> collectiveChipsOf(Operation *op) {
  if (auto ar = dyn_cast<tspc::part::AllReduceOp>(op))
    return ar.getChips();
  if (auto rs = dyn_cast<tspc::part::ReduceScatterOp>(op))
    return rs.getChips();
  if (auto ag = dyn_cast<tspc::part::AllGatherOp>(op))
    return ag.getChips();
  if (auto a2a = dyn_cast<tspc::part::AllToAllOp>(op))
    return a2a.getChips();
  return {};
}

// The estimated SRAM use of one chip.
struct Load {
  std::array<int, Slices> b0{}, b1{};
  int rr = 0, grr = 0, gi = 0, khv = 0, vrot = 0;
  std::set<std::string> blocks, vecs, consts, pools, khKPools, khVPools;
  std::map<std::pair<int, int>, int> freeWords;  // (value quad, width) -> words freed by values that died
  llvm::DenseMap<Value, std::pair<int, int>> valueQuad;
  void words(ArrayRef<int> sl, int n, int bank) {
    auto &b = bank ? b1 : b0;
    int a = 0;
    for (int s : sl)
      a = std::max(a, b[s]);
    for (int s : sl)
      b[s] = a + n;
  }
  void home(int width, int bank, int &r) {
    Row h = r % 2 == 0 ? W : E;
    int q = (r / 2) % geometry().MapQuad;
    ++r;
    auto sl = quadSlices(h, q);
    sl.resize(width);
    words(sl, 1, bank);
  }
  void immutableHome(int width) {
    auto sl = immutableSlices(width, rr, [&](int s) { return b0[s]; });
    words(sl, 1, 0);
  }
  int max0() const { return *std::max_element(b0.begin(), b0.end()); }
  int max1() const { return *std::max_element(b1.begin(), b1.end()); }
};

struct Estimator {
  std::map<std::string, std::pair<int, int>> shape; // resident -> rows, cols
  std::set<std::string> state;
  std::set<std::string> byteWeightSyms;
  const llvm::DenseMap<Value, int> *lastUse = nullptr; // with value reuse: the op index of each value's last use
  bool reuse = false;
  int weightBanks = 1;

  void addBlockWords(Load &L, int lws) const {
    if (weightBanks <= 1 && !reuse) {
      L.words(weightGroup(L.grr++), lws, 0);
      return;
    }
    int numGroups = std::max(1, 2 * geometry().PresentPerHemi / 16);
    if (weightBanks <= 1) {
      auto groupTop = [&](ArrayRef<int> grp) {
        int top = 0;
        for (int s : grp)
          top = std::max(top, L.b0[s]);
        return top;
      };
      int bestIdx = L.grr % numGroups;
      int bestTop = groupTop(weightGroup(bestIdx, true));
      for (int k = 1; k < numGroups; ++k) {
        int idx = (L.grr + k) % numGroups;
        int t = groupTop(weightGroup(idx, true));
        if (t < bestTop) {
          bestTop = t;
          bestIdx = idx;
        }
      }
      L.grr = (bestIdx + 1) % numGroups;
      L.words(weightGroup(bestIdx, true), lws, 0);
      return;
    }
    int bank0Lim = geometry().ValueBase - std::max(64, geometry().SliceWords / 32);
    auto groupTop = [&](ArrayRef<int> grp, int bank) {
      int top = 0;
      const auto &b = bank ? L.b1 : L.b0;
      for (int s : grp)
        top = std::max(top, b[s]);
      return top;
    };
    int chosen = -1;
    for (int k = 0; k < numGroups; ++k) {
      int idx = (L.grr + k) % numGroups;
      if (groupTop(weightGroup(idx, true), 0) + lws <= bank0Lim) {
        chosen = idx;
        break;
      }
    }
    if (chosen >= 0) {
      L.grr = (chosen + 1) % numGroups;
      L.words(weightGroup(chosen, true), lws, 0);
    } else {
      int bestIdx = L.grr % numGroups;
      int bestTop = groupTop(weightGroup(bestIdx, true), 1);
      for (int k = 1; k < numGroups; ++k) {
        int idx = (L.grr + k) % numGroups;
        int t = groupTop(weightGroup(idx, true), 1);
        if (t < bestTop) {
          bestTop = t;
          bestIdx = idx;
        }
      }
      L.grr = (bestIdx + 1) % numGroups;
      L.words(weightGroup(bestIdx, true), lws, 1);
    }
  }

  void apply(Load &L, Operation *op, int index) const {
    bool useImmutable =
        weightBanks > 1 || (reuse && 2 * geometry().PresentPerHemi > (2 * geometry().PresentPerHemi / 16) * 16);
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      bool doAlloc = true;
      if (reuse) {
        if (auto dense = dyn_cast<DenseElementsAttr>(c.getValue())) {
          auto raw = dense.getRawData();
          ArrayRef<uint8_t> rawBytes(reinterpret_cast<const uint8_t *>(raw.data()), raw.size());
          std::string key =
              std::to_string(planesOf(op->getResult(0).getType())) + "|" + std::to_string(dense.getNumElements()) +
              "|" + (dense.getElementType().isInteger(1) ? "b" : isa<IntegerType>(dense.getElementType()) ? "i" : "f") +
              (dense.isSplat() ? "S|" : "D|") + llvm::toHex(rawBytes);
          doAlloc = L.consts.insert(std::move(key)).second;
        }
      }
      if (doAlloc) {
        if (useImmutable)
          L.immutableHome(planesOf(op->getResult(0).getType()));
        else
          L.home(planesOf(op->getResult(0).getType()), 0, L.rr);
      }
    } else if (auto l = dyn_cast<tt::LoadOp>(op)) {
      if (state.count(l.getTable().str()))
        pool(L, l.getTable().str(), true, false);
      else {
        std::string key = (l.getTable() + "|" + std::to_string(l.getRow()) + "|" + std::to_string(l.getCol())).str();
        if (L.vecs.insert(key).second) {
          if (useImmutable)
            L.immutableHome(planesOf(l.getType()));
          else
            L.home(planesOf(l.getType()), 0, L.rr);
        }
      }
    } else if (auto m = dyn_cast<tt::MatvecOp>(op)) {
      if (state.count(m.getWeight().str()))
        pool(L, m.getWeight().str(), false, true);
      else {
        std::string key = (m.getWeight() + "|" + std::to_string(m.getRow()) + "|" + std::to_string(m.getRows()) + "|" +
                           std::to_string(m.getCol()))
                              .str();
        if (L.blocks.insert(key).second) {
          int rowsPerLw = byteWeightSyms.count(m.getWeight().str()) ? 16 : 8;
          addBlockWords(L, (m.getRows() + rowsPerLw - 1) / rowsPerLw);
        }
      }
    } else if (auto gm = dyn_cast<tt::GatherMatvecOp>(op)) {
      std::string sym = gm.getWeight().str();
      std::string key = "gmat|" + sym + "|" + std::to_string(gm.getRow()) + "|" + std::to_string(gm.getRows()) + "|" +
                        std::to_string(gm.getCol()) + "|" + std::to_string(gm.getCols());
      if (L.blocks.insert(key).second) {
        int E = std::max(1, shape.at(sym).first / int(gm.getExpertRows()));
        int rowsPerLw = byteWeightSyms.count(sym) ? 16 : 8;
        addBlockWords(L, E * ((gm.getRows() + rowsPerLw - 1) / rowsPerLw));
      }
    } else if (auto w = dyn_cast<tt::WriteRowOp>(op)) {
      pool(L, w.getTable().str(), false, false);
    } else if (auto ls = dyn_cast<tt::LoadSlotOp>(op)) {
      pool(L, ls.getTable().str(), true, false);
    } else if (auto sl = dyn_cast<tt::StateLoadOp>(op)) {
      spool(L, sl.getTable().str(), planesOf(sl.getType()));
    } else if (auto ss = dyn_cast<tt::StateStoreOp>(op)) {
      spool(L, ss.getTable().str(), planesOf(ss.getV().getType()));
    }
    if (reuse) // the operands whose last use this is give their words back
      for (Value v : op->getOperands()) {
        auto it = L.valueQuad.find(v);
        if (it != L.valueQuad.end() && lastUse->lookup(v) == index) {
          L.freeWords[it->second]++;
          L.valueQuad.erase(it);
        }
      }
    if (op->getNumResults() && !isRemat(op, state)) // a value: one word per plane in a value quad (bank 1)
      if (int p = planesOf(op->getResult(0).getType())) {
        int valueQuads = weightBanks > 1 ? geometry().Quads : geometry().MapQuad;
        int vq = (L.vrot / 2) % valueQuads * 2 + L.vrot % 2;
        auto [h, q] = std::pair<Row, int>{L.vrot % 2 == 0 ? W : E, (L.vrot / 2) % valueQuads};
        ++L.vrot;
        auto &fr = L.freeWords[{vq, p}];
        if (reuse && fr > 0)
          --fr;
        else {
          auto sl = quadSlices(h, q);
          sl.resize(p);
          L.words(sl, 1, 1);
        }
        if (reuse)
          L.valueQuad[op->getResult(0)] = {vq, p};
      }
  }

  // A state pool (state_load / state_store): its rows spread over the value quads (spoolAlloc), bank 1
  void spool(Load &L, const std::string &sym, int width) const {
    if (!L.pools.insert(sym).second)
      return;
    int rows = shape.at(sym).first, nq = 2 * std::max(1, geometry().MapQuad);
    for (int k = 0; k < nq; ++k) {
      auto sl = quadSlices(k % 2 == 0 ? W : E, (k / 2) % std::max(1, geometry().MapQuad));
      sl.resize(width == 4 ? 4 : 2);
      L.words(sl, (rows + nq - 1) / nq, 1);
    }
  }

  void pool(Load &L, const std::string &sym, bool load, bool matvec) const {
    bool isKh = sym.find("__kh") != std::string::npos;
    if (isKh) {
      if (load) {
        if (!L.khVPools.insert(sym).second)
          return;
      } else if (matvec) {
        if (!L.khKPools.insert(sym).second)
          return;
      } else {
        return;
      }
    } else if (!L.pools.insert(sym).second) {
      return;
    }
    auto [rows, cols] = shape.at(sym);
    int chunks = (cols + geometry().VL - 1) / geometry().VL;
    for (int k = 0; k < chunks; ++k) {
      if (isKh) {
        if (load) {
          int slotIdx = L.khv++;
          Row h = slotIdx % 2 == 0 ? W : E;
          int pIdx = slotIdx / 2;
          int q = geometry().MapQuad - 1 - (pIdx % std::max(1, geometry().MapQuad));
          auto qs = quadSlices(h, q);
          int off = ((pIdx / std::max(1, geometry().MapQuad)) % 2) * 2;
          L.words({qs[off], qs[off + 1]}, rows + 1, 1);
        } else {
          int kw = 1;
          for (int b = 0; b < rows; b += geometry().BlockRows)
            kw += (std::min(geometry().BlockRows, rows - b) + 7) / 8;
          if (reuse && weightBanks <= 1)
            addBlockWords(L, kw);
          else
            L.words(weightGroup(L.gi++), kw, 0);
        }
        continue;
      }
      auto qs = quadSlices(k % 2 == 0 ? W : E, geometry().MapQuad - 1 - (k / 2) % std::min(4, geometry().MapQuad));
      L.words({qs[0], qs[1]}, rows + 1, 1);
      int kw = 1;
      for (int b = 0; b < rows; b += geometry().BlockRows)
        kw += (std::min(geometry().BlockRows, rows - b) + 7) / 8;
      if (reuse && weightBanks <= 1)
        addBlockWords(L, kw);
      else
        L.words(weightGroup(L.gi++), kw, 0);
    }
  }
};

std::string stateSymbol(Operation *op, const std::set<std::string> &state) {
  auto access = memoryAccess(op);
  return access && state.count(access->symbol.str()) ? access->symbol.str() : std::string();
}

struct Prep {
  Estimator est;
  std::vector<Operation *> ops;
  llvm::DenseMap<Operation *, int> index;
  llvm::DenseMap<Value, int> lastUse;
  std::vector<long> crossing;
  std::map<std::string, std::pair<int, int>> span;
  std::vector<int> blocked;

  void build(ModuleOp module, Block &body, bool reuse, int weightBanks) {
    est.weightBanks = weightBanks;
    for (auto r : module.getOps<tt::ResidentOp>()) {
      auto rt = cast<ShapedType>(r.getType());
      auto shp = rt.getShape();
      est.shape[r.getSymName().str()] = shp.size() == 2 ? std::pair<int, int>{int(shp[0]), int(shp[1])}
                                                        : std::pair<int, int>{1, int(shp[0])};
      if (isa<Float8E4M3FNType>(rt.getElementType()) || rt.getElementType().isInteger(8))
        est.byteWeightSyms.insert(r.getSymName().str());
      if (r.getRole() == "state")
        est.state.insert(r.getSymName().str());
    }
    for (Operation &op : body) {
      index[&op] = ops.size();
      ops.push_back(&op);
    }
    const int n = ops.size();
    for (int i = 0; i < n; ++i)
      if (!isa<func::ReturnOp>(ops[i]))
        for (Value v : ops[i]->getOperands())
          lastUse[v] = i;
    est.lastUse = &lastUse;
    est.reuse = reuse;
    // crossing[p]: the planes a cut before op p sends (values made before p and used at or after p)
    std::vector<long> diff(n + 2, 0);
    for (int i = 0; i < n; ++i) {
      Operation *op = ops[i];
      if (!op->getNumResults() || isRemat(op, est.state))
        continue;
      int last = -1;
      for (Operation *u : op->getResult(0).getUsers())
        if (!isa<func::ReturnOp>(u))
          last = std::max(last, index.lookup(u));
      if (last > i) {
        diff[i + 1] += planesOf(op->getResult(0).getType());
        diff[last + 1] -= planesOf(op->getResult(0).getType());
      }
    }
    crossing.assign(n + 1, 0);
    for (int p = 1; p <= n; ++p)
      crossing[p] = crossing[p - 1] + diff[p];
    // forbidden cuts: inside the uses of a state tensor (and of the values loaded from it)
    std::vector<int> forbid(n + 2, 0);
    auto touch = [&](const std::string &sym, int lo, int hi) {
      auto it = span.find(sym);
      if (it == span.end())
        span[sym] = {lo, hi};
      else
        it->second = {std::min(it->second.first, lo), std::max(it->second.second, hi)};
    };
    for (int i = 0; i < n; ++i) {
      std::string sym = stateSymbol(ops[i], est.state);
      if (sym.empty())
        continue;
      int hi = i;
      if (ops[i]->getNumResults())
        for (Operation *u : ops[i]->getResult(0).getUsers())
          if (!isa<func::ReturnOp>(u))
            hi = std::max(hi, index.lookup(u));
      touch(sym, i, hi);
    }
    for (auto &[sym, lh] : span) {
      forbid[lh.first + 1] += 1;
      forbid[lh.second + 1] -= 1;
    }
    blocked.assign(n + 1, 0);
    for (int p = 1, acc = 0; p <= n; ++p)
      blocked[p] = (acc += forbid[p]) > 0;
  }
};

bool cutRangeOnce(const Prep &prep, int start, int end, const PlaceOptions &opt, int chipBase, int &nextChip,
                  Placement &out, std::string &error, bool packCapacity) {
  const int n = int(prep.ops.size());
  int chip = chipBase;
  bool tailImmut = prep.est.reuse && 2 * geometry().PresentPerHemi > (2 * geometry().PresentPerHemi / 16) * 16;
  while (start < end) {
    double f = (chip < (int)opt.budgetScale.size() ? opt.budgetScale[chip] : 1.0) * opt.budget;
    int margin = std::max(2, opt.margin * geometry().SliceWords / 8192); // scaled to the slice (96 words of 8192 on ref)
    int margin0 = tailImmut ? std::max(2, std::min(opt.margin, 16) * geometry().SliceWords / 8192) : margin;
    int cap0 = int((geometry().ValueBase - margin0) * f), cap1 = int((geometry().TextBase - geometry().ValueBase - margin) * f);
    Load L;
    std::vector<double> full; // the chip's fill (the fuller bank) after each op from `start`
    int i = start;
    for (; i < end; ++i) {
      prep.est.apply(L, prep.ops[i], i); // a chip's load is discarded at its cut, so no copy is needed
      if (getenv("TSPC_PLACE_DEBUG") && i - start < 12)
        llvm::errs() << "place: chip " << chip << " op " << i << " " << prep.ops[i]->getName() << " bank0 "
                     << L.max0() << "/" << cap0 << " bank1 " << L.max1() << "/" << cap1 << "\n";
      if (L.max0() > cap0 || L.max1() > cap1) {
        if (getenv("TSPC_PLACE_DEBUG"))
          llvm::errs() << "place: capacity at op " << i << " " << prep.ops[i]->getName()
                       << ": bank0 " << L.max0() << "/" << cap0 << " bank1 " << L.max1() << "/" << cap1
                       << " blocks " << L.blocks.size() << " vectors " << L.vecs.size()
                       << " live values " << L.valueQuad.size() << "\n";
        break;
      }
      full.push_back(std::max(double(L.max0()) / cap0, double(L.max1()) / cap1));
    }
    int cut = end;
    if (i < end) {
      // among the cuts that leave the chip at least `window` as full as it can get, the one that sends the fewest
      // planes (the latest on a tie); if there is none, weigh planes against the unused share of the chip
      cut = -1;
      double fmax = i - 1 - start >= 0 ? full[i - 1 - start] : 0;
      for (int p = i; p > start; --p)
        if (!prep.blocked[p]) {
          if (packCapacity) {
            cut = p; // functional baseline: latest feasible legal boundary
            break;
          }
          if (full[p - 1 - start] >= opt.window * fmax &&
              (cut < 0 || prep.crossing[p] < prep.crossing[cut]))
            cut = p;
        }
      double best = 0;
      if (cut < 0)
        for (int p = i; p > start; --p) {
          if (prep.blocked[p])
            continue;
          double score = prep.crossing[p] + opt.wasteWeight * (1.0 - full[p - 1 - start]);
          if (cut < 0 || score < best)
            cut = p, best = score;
        }
      if (!packCapacity && cut >= 0 && prep.crossing[cut] > 16) {
        int bestClean = -1;
        for (int p = i; p > start; --p) {
          if (prep.blocked[p] || full[p - 1 - start] < 0.50 * fmax)
            continue;
          if (bestClean < 0 || prep.crossing[p] < prep.crossing[bestClean])
            bestClean = p;
        }
        if (bestClean >= 0 && bestClean != cut && prep.crossing[bestClean] * 3 <= prep.crossing[cut]) {
          auto greedyChipsRemaining = [&](int fromIdx) -> int {
            int cur = fromIdx;
            int rem = 0;
            int sChip = chip + 1;
            while (cur < end) {
              double sf = (sChip < (int)opt.budgetScale.size() ? opt.budgetScale[sChip] : 1.0) * opt.budget;
              int sCap0 = int((geometry().ValueBase - margin0) * sf);
              int sCap1 = int((geometry().TextBase - geometry().ValueBase - margin) * sf);
              Load sL;
              std::vector<double> sFull;
              int j = cur;
              for (; j < end; ++j) {
                prep.est.apply(sL, prep.ops[j], j);
                if (sL.max0() > sCap0 || sL.max1() > sCap1)
                  break;
                sFull.push_back(std::max(double(sL.max0()) / sCap0, double(sL.max1()) / sCap1));
              }
              if (j >= end) {
                ++rem;
                break;
              }
              int nextCut = -1;
              double sFmax = j - 1 - cur >= 0 ? sFull[j - 1 - cur] : 0;
              for (int p = j; p > cur; --p)
                if (!prep.blocked[p] && sFull[p - 1 - cur] >= opt.window * sFmax &&
                    (nextCut < 0 || prep.crossing[p] < prep.crossing[nextCut]))
                  nextCut = p;
              if (nextCut < 0) {
                double sBest = 0;
                for (int p = j; p > cur; --p) {
                  if (prep.blocked[p])
                    continue;
                  double sc = prep.crossing[p] + opt.wasteWeight * (1.0 - sFull[p - 1 - cur]);
                  if (nextCut < 0 || sc < sBest)
                    nextCut = p, sBest = sc;
                }
              }
              if (nextCut < 0)
                return INT_MAX;
              cur = nextCut;
              ++rem;
              ++sChip;
              if (sChip > opt.maxChips)
                return INT_MAX;
            }
            return rem;
          };
          int chipsClean = greedyChipsRemaining(bestClean);
          int chipsWin = greedyChipsRemaining(cut);
          if (chipsClean <= chipsWin)
            cut = bestClean;
        }
      }
      if (cut < 0) {
        int nb = 0;
        for (int p = i; p > start; --p)
          nb += prep.blocked[p];
        error = "placement: no legal cut between ops " + std::to_string(start) + " and " +
                std::to_string(i) + " (" + std::to_string(nb) + " of them inside the uses of a KV pool; bank 0 " +
                std::to_string(L.max0()) + "/" + std::to_string(cap0) + ", bank 1 " + std::to_string(L.max1()) + "/" +
                std::to_string(cap1) + " at the op that does not fit)";
        return false;
      }
    }
    for (int k = start; k < cut; ++k)
      out.chipOf[k] = chip;
    out.cuts.push_back({cut, cut < n ? prep.crossing[cut] : 0});
    start = cut;
    ++chip;
    if (chip > opt.maxChips) {
      error = "placement: more than " + std::to_string(opt.maxChips) + " chips";
      return false;
    }
  }
  nextChip = chip;
  return true;
}

static bool tryBalancedCuts(const Prep &prep, int start, int end, int count, const PlaceOptions &opt,
                            bool requireFit, int64_t maxCrossLimit,
                            std::vector<std::pair<int, long>> &chosenCuts, int64_t &chosenCross) {
  chosenCuts.clear();
  chosenCross = 0;
  if (count <= 1 || opt.placeMode != "balanced")
    return false;

  std::vector<int64_t> workCost(end + 1, 0);
  int64_t maxSingleCost = 1;
  for (int i = start; i < end; ++i) {
    Operation *op = prep.ops[i];
    int64_t c = 0;
    if (!isa<func::ReturnOp>(op) && !isRemat(op, prep.est.state)) {
      if (auto mv = dyn_cast<tt::MatvecOp>(op))
        c = std::max<int64_t>(8, (int64_t(mv.getRows()) * std::max<int64_t>(16, mv.getCols())) / 32);
      else if (auto md = dyn_cast<tt::MatvecDynOp>(op))
        c = std::max<int64_t>(12, int64_t(md.getRows().size()) * 4);
      else if (auto mc = dyn_cast<tt::MatvecConstOp>(op))
        c = std::max<int64_t>(8, cast<ShapedType>(mc.getMatrix().getType()).getNumElements() / 32);
      else if (auto gm = dyn_cast<tt::GatherMatvecOp>(op))
        c = std::max<int64_t>(8, (int64_t(gm.getRows()) * std::max<int64_t>(16, gm.getCols())) / 32);
      else if (isa<tt::PermuteOp, tt::ShiftOp, tt::ReduceOp, tt::ReduceBcastOp>(op))
        c = 4;
      else
        c = 2;
      maxSingleCost = std::max(maxSingleCost, c);
    }
    workCost[i + 1] = workCost[i] + c;
  }
  int64_t totalCost = workCost[end] - workCost[start];
  const int N = end - start;
  if (N < count || totalCost <= 0)
    return false;

  constexpr int64_t INF = std::numeric_limits<int64_t>::max() / 4;
  auto solveBalanced = [&](int64_t maxStageCost, std::vector<std::pair<int, long>> &candCuts,
                           int64_t &totalCross) -> bool {
    candCuts.clear();
    std::vector<int64_t> dpPrev(N + 1, INF), dpCur(N + 1, INF);
    std::vector<std::vector<int>> parent(count + 1, std::vector<int>(N + 1, -1));
    dpPrev[0] = 0;
    for (int s = 1; s <= count; ++s) {
      std::fill(dpCur.begin(), dpCur.end(), INF);
      std::deque<int> dq;
      int nextPush = 0;
      for (int p = 1; p <= N; ++p) {
        while (nextPush < p && workCost[start + nextPush] < workCost[start + p]) {
          if (dpPrev[nextPush] < INF) {
            while (!dq.empty() && dpPrev[dq.back()] >= dpPrev[nextPush])
              dq.pop_back();
            dq.push_back(nextPush);
          }
          ++nextPush;
        }
        while (!dq.empty() && workCost[start + p] - workCost[start + dq.front()] > maxStageCost)
          dq.pop_front();
        if (s < count && (p == N || prep.blocked[start + p]))
          continue;
        if (s == count && p != N)
          continue;
        if (!dq.empty()) {
          int bestQ = dq.front();
          int64_t cr = (p < N) ? prep.crossing[start + p] : 0;
          dpCur[p] = dpPrev[bestQ] + cr;
          parent[s][p] = bestQ;
        }
      }
      dpPrev.swap(dpCur);
    }
    if (dpPrev[N] >= INF)
      return false;
    std::vector<int> cutsRev;
    int cur = N;
    for (int s = count; s >= 1; --s) {
      int prev = parent[s][cur];
      if (prev < 0)
        return false;
      if (s > 1)
        cutsRev.push_back(start + prev);
      cur = prev;
    }
    if (cur != 0)
      return false;
    for (int idx = int(cutsRev.size()) - 1; idx >= 0; --idx)
      candCuts.push_back({cutsRev[idx], prep.crossing[cutsRev[idx]]});
    totalCross = dpPrev[N];
    return true;
  };

  auto checkFitsSram = [&](const std::vector<std::pair<int, long>> &candCuts) -> bool {
    if (candCuts.empty())
      return false;
    bool tailImmut = prep.est.reuse && 2 * geometry().PresentPerHemi > (2 * geometry().PresentPerHemi / 16) * 16;
    int margin = std::max(2, opt.margin * geometry().SliceWords / 8192);
    int margin0 = tailImmut ? std::max(2, std::min(opt.margin, 16) * geometry().SliceWords / 8192) : margin;
    int sLo = start;
    for (int r = 0; r < count; ++r) {
      double scale = (r < int(opt.budgetScale.size())) ? opt.budgetScale[r] : 1.0;
      double f = opt.budget * scale;
      int cap0 = int((geometry().ValueBase - margin0) * f);
      int cap1 = int((geometry().TextBase - geometry().ValueBase - margin) * f);
      int sHi = (r < count - 1) ? candCuts[r].first : end;
      Load L;
      for (int k = sLo; k < sHi; ++k)
        prep.est.apply(L, prep.ops[k], k);
      if (L.max0() > cap0 || L.max1() > cap1)
        return false;
      sLo = sHi;
    }
    return true;
  };

  int64_t loCost = maxSingleCost, hiCost = std::max(maxSingleCost, totalCost);
  int64_t minBottleneck = -1;
  std::vector<std::pair<int, long>> cuts0;
  int64_t cross0 = INF;
  while (loCost <= hiCost) {
    int64_t mid = loCost + (hiCost - loCost) / 2;
    std::vector<std::pair<int, long>> trial;
    int64_t trialCross = INF;
    if (solveBalanced(mid, trial, trialCross)) {
      minBottleneck = mid;
      cuts0 = std::move(trial);
      cross0 = trialCross;
      hiCost = mid - 1;
    } else {
      loCost = mid + 1;
    }
  }
  if (minBottleneck <= 0)
    return false;

  std::vector<std::pair<int, long>> bestCuts;
  int64_t bestCross = INF;
  if ((!requireFit || checkFitsSram(cuts0)) && (maxCrossLimit < 0 || cross0 <= maxCrossLimit)) {
    bestCuts = cuts0;
    bestCross = cross0;
  }

  // Pareto sweep over bounded stage-bottleneck slack to snap cuts to low-traffic tensor boundaries.
  for (int slackPct : {5, 8, 12, 16}) {
    std::vector<std::pair<int, long>> cutsS;
    int64_t crossS = INF;
    int64_t slackLim = minBottleneck + std::max<int64_t>(1, (minBottleneck * slackPct) / 100);
    if (!solveBalanced(slackLim, cutsS, crossS))
      continue;
    if (requireFit && !checkFitsSram(cutsS))
      continue;
    if (maxCrossLimit >= 0 && crossS > maxCrossLimit)
      continue;
    if (bestCuts.empty()) {
      bestCuts = std::move(cutsS);
      bestCross = crossS;
      continue;
    }
    bool worthy = (slackPct <= 5 && crossS < bestCross) ||
                  (slackPct <= 8 && crossS * 100 <= cross0 * 95) ||
                  (slackPct <= 12 && crossS * 100 <= cross0 * 88) ||
                  (slackPct <= 16 && crossS * 100 <= cross0 * 80);
    if (worthy && crossS < bestCross) {
      bestCuts = std::move(cutsS);
      bestCross = crossS;
    }
  }
  if (bestCuts.empty())
    return false;
  chosenCuts = std::move(bestCuts);
  chosenCross = bestCross;
  return true;
}

bool cutRange(const Prep &prep, int start, int end, const PlaceOptions &opt, int chipBase, int &nextChip,
              Placement &out, std::string &error) {
  if (opt.pipelineStages) {
    int count = opt.pipelineStages;
    if (count < 1 || count > opt.maxChips || chipBase != 0) {
      error = "placement: invalid pipeline size or insufficient chips";
      return false;
    }
    PlaceOptions bounded = opt;
    bounded.maxChips = count;
    bounded.pipelineStages = 0;
    if (!cutRange(prep, start, end, bounded, chipBase, nextChip, out, error))
      return false;
    if (opt.placeMode == "balanced" && nextChip <= count && count > 1) {
      std::vector<std::pair<int, long>> chosenCuts;
      int64_t chosenCross = 0;
      if (tryBalancedCuts(prep, start, end, count, opt, /*requireFit=*/true, /*maxCrossLimit=*/-1,
                          chosenCuts, chosenCross)) {
        out.cuts = std::move(chosenCuts);
        out.cuts.push_back({end, 0});
        nextChip = count;
        int lo = start;
        for (int r = 0; r < count; ++r) {
          int hi = out.cuts[r].first;
          std::fill(out.chipOf.begin() + lo, out.chipOf.begin() + hi, r);
          lo = hi;
        }
        return true;
      }
    }
    // Keep capacity cuts. Split the largest splittable range near the
    // middle, preferring low traffic. Rematerialized loads and returns
    // alone do not constitute an executable pipeline stage.
    std::vector<int> work(end + 1);
    for (int i = start; i < end; ++i)
      work[i + 1] = work[i] + (!isa<func::ReturnOp>(prep.ops[i]) && !isRemat(prep.ops[i], prep.est.state));
    while (nextChip < count) {
      int split = -1, rank = -1, best = 0, lo = start;
      for (int r = 0; r < nextChip; ++r) {
        int hi = out.cuts[r].first;
        if (work[hi] - work[lo] > best) {
          int candidate = -1;
          auto score = [&](int p) {
            int distance = std::abs(2 * work[p] - work[lo] - work[hi]);
            return std::make_tuple(distance > (work[hi] - work[lo]) / 3, prep.crossing[p], distance);
          };
          for (int p = lo + 1; p < hi; ++p)
            if (!prep.blocked[p] && work[p] > work[lo] && work[p] < work[hi] &&
                (candidate < 0 || score(p) < score(candidate)))
              candidate = p;
          if (candidate >= 0) {
            split = candidate;
            rank = r;
            best = work[hi] - work[lo];
          }
        }
        lo = hi;
      }
      if (rank < 0) {
        error = "placement: too few independent operations for requested pipeline stages";
        return false;
      }
      out.cuts.insert(out.cuts.begin() + rank, {split, prep.crossing[split]});
      ++nextChip;
    }
    int lo = start;
    for (int r = 0; r < count; ++r) {
      int hi = out.cuts[r].first;
      if (work[hi] == work[lo]) {
        error = "placement: pipeline stage has no compute";
        return false;
      }
      std::fill(out.chipOf.begin() + lo, out.chipOf.begin() + hi, r);
      lo = hi;
    }
    return true;
  }
  auto originalChipOf = out.chipOf;
  auto originalCuts = out.cuts;
  bool placedOk = cutRangeOnce(prep, start, end, opt, chipBase, nextChip, out, error, false);
  if (!placedOk) {
    std::string heuristicError = error;
    out.chipOf = std::move(originalChipOf);
    out.cuts = std::move(originalCuts);
    error.clear();
    if (getenv("TSPC_PLACE_DEBUG"))
      llvm::errs() << "place: crossing heuristic failed; retrying capacity packing: " << heuristicError << "\n";
    if (!cutRangeOnce(prep, start, end, opt, chipBase, nextChip, out, error, true)) {
      error = heuristicError + "; capacity packing: " + error;
      return false;
    }
  }
  int spanChips = nextChip - chipBase;
  if (opt.placeMode == "balanced" && chipBase == 0 && start == 0 && spanChips > 1 && spanChips <= opt.maxChips &&
      int(out.cuts.size()) == spanChips) {
    int64_t curCross = 0;
    for (int r = 0; r < spanChips - 1; ++r)
      curCross += out.cuts[r].second;
    int64_t maxCross = std::max<int64_t>(curCross + 32, (curCross * 5) / 4);
    std::vector<std::pair<int, long>> chosenCuts;
    int64_t chosenCross = 0;
    if (tryBalancedCuts(prep, start, end, spanChips, opt, /*requireFit=*/true, maxCross,
                        chosenCuts, chosenCross)) {
      out.cuts = std::move(chosenCuts);
      out.cuts.push_back({end, 0});
      int lo = start;
      for (int r = 0; r < spanChips; ++r) {
        int hi = out.cuts[r].first;
        std::fill(out.chipOf.begin() + lo, out.chipOf.begin() + hi, chipBase + r);
        lo = hi;
      }
    }
  }
  return true;
}

} // namespace

bool tspc::sched::place(ModuleOp module, Block &body, const PlaceOptions &opt, Placement &out, std::string &error) {
  Prep prep;
  prep.build(module, body, opt.reuse, opt.weightBanks);
  const int n = int(prep.ops.size());
  out.chipOf.assign(n, 0);
  out.cuts.clear();
  return cutRange(prep, 0, n, opt, 0, out.chips, out, error);
}

bool tspc::sched::placeWithPlan(ModuleOp module, Block &body, const PlaceOptions &opt, Placement &out,
                                std::vector<int> &physicalOverride, bool &hasExplicitChips, std::string &error) {
  std::set<std::string> state;
  for (auto r : module.getOps<tt::ResidentOp>())
    if (r.getRole() == "state")
      state.insert(r.getSymName().str());
  std::vector<Operation *> ops;
  int withChip = 0, withoutChip = 0, firstMissingChip = -1, withCollective = 0;
  for (Operation &op : body) {
    int i = int(ops.size());
    ops.push_back(&op);
    if (isa<func::ReturnOp>(&op) || isRemat(&op, state))
      continue;
    if (isCollective(&op)) {
      ++withCollective;
      continue;
    }
    if (op.hasAttr("tsp_part.chip"))
      ++withChip;
    else {
      if (firstMissingChip < 0)
        firstMissingChip = i;
      ++withoutChip;
    }
  }
  const int n = int(ops.size());
  out.chipOf.assign(n, 0);
  out.cuts.clear();
  physicalOverride.clear();
  hasExplicitChips = false;

  if (!opt.chipOverride.empty()) {
    if (int(opt.chipOverride.size()) != n) {
      error = "placement: chipOverride length mismatch";
      return false;
    }
    hasExplicitChips = true;
    int maxChip = std::max(0, opt.minChips - 1);
    for (int oc : opt.outputChips)
      if (oc >= 0)
        maxChip = std::max(maxChip, oc);
    std::map<std::string, int> poolChip;
    llvm::DenseMap<Value, int> commitArgChip;
    for (int i = 0; i < n; ++i) {
      if (isa<func::ReturnOp>(ops[i]) || isRemat(ops[i], state)) {
        out.chipOf[i] = 0;
        continue;
      }
      if (isCollective(ops[i])) {
        ArrayRef<int64_t> chips = collectiveChipsOf(ops[i]);
        out.chipOf[i] = chips.empty() ? 0 : int(chips[0]);
        for (int64_t c : chips)
          maxChip = std::max(maxChip, int(c));
        continue;
      }
      int c = opt.chipOverride[i];
      if (c < 0) {
        error = "placement: negative chipOverride on op " + std::to_string(i);
        return false;
      }
      out.chipOf[i] = c;
      maxChip = std::max(maxChip, c);
      std::string sym = stateSymbol(ops[i], state);
      if (!sym.empty()) {
        auto [it, ins] = poolChip.emplace(sym, c);
        if (!ins && it->second != c) {
          error = "placement: state pool '" + sym + "' cannot span chips " + std::to_string(it->second) + " and " +
                  std::to_string(c);
          return false;
        }
      }
      if (auto commit = dyn_cast<tt::CommitOp>(ops[i])) {
        for (size_t k = 0; k < commit.getPairs().size(); k += 2) {
          Value dst = commit.getPairs()[k];
          auto [it, ins] = commitArgChip.try_emplace(dst, c);
          if (!ins && it->second != c) {
            error = "placement: committed state value cannot span chips " + std::to_string(it->second) + " and " +
                    std::to_string(c);
            return false;
          }
        }
      }
    }
    out.chips = std::max(1, maxChip + 1);
    if (out.chips > opt.maxChips) {
      error = "placement: more than " + std::to_string(opt.maxChips) + " chips";
      return false;
    }
    return true;
  }

  // Path 1: explicit tsp_part.chip annotations on L1 ops (or collective ops).
  if (withChip > 0 || withCollective > 0) {
    if (withoutChip > 0) {
      error = withCollective > 0 && withChip == 0
                  ? "placement: collective ops require explicit tsp_part.chip on non-collective ops (op " +
                        std::to_string(firstMissingChip) + " lacks tsp_part.chip)"
                  : "placement: incomplete tsp_part.chip annotations (op " + std::to_string(firstMissingChip) +
                        " lacks tsp_part.chip)";
      return false;
    }
    if (opt.pipelineStages) {
      error = "placement: pipeline stages require an uncut graph";
      return false;
    }
    hasExplicitChips = true;
    int maxChip = -1;
    std::map<std::string, int> poolChip;
    for (int i = 0; i < n; ++i) {
      if (isa<func::ReturnOp>(ops[i]) || isRemat(ops[i], state)) {
        out.chipOf[i] = 0;
        continue;
      }
      if (isCollective(ops[i])) {
        ArrayRef<int64_t> chips = collectiveChipsOf(ops[i]);
        out.chipOf[i] = chips.empty() ? 0 : int(chips[0]);
        for (int64_t c : chips)
          maxChip = std::max(maxChip, int(c));
        continue;
      }
      auto attr = ops[i]->getAttrOfType<IntegerAttr>("tsp_part.chip");
      if (!attr || attr.getInt() < 0) {
        error = "placement: invalid tsp_part.chip on op " + std::to_string(i);
        return false;
      }
      int c = int(attr.getInt());
      out.chipOf[i] = c;
      maxChip = std::max(maxChip, c);
      std::string sym = stateSymbol(ops[i], state);
      if (!sym.empty()) {
        auto [it, ins] = poolChip.emplace(sym, c);
        if (!ins && it->second != c) {
          error = "placement: state pool '" + sym + "' cannot span chips " + std::to_string(it->second) + " and " +
                  std::to_string(c);
          return false;
        }
      }
    }
    out.chips = std::max({1, maxChip + 1, opt.minChips});
    for (int oc : opt.outputChips)
      if (oc >= 0)
        out.chips = std::max(out.chips, oc + 1);
    if (out.chips > opt.maxChips) {
      error = "placement: more than " + std::to_string(opt.maxChips) + " chips";
      return false;
    }
    if (opt.plan) {
      if (opt.plan->stages.size() == 1 && !opt.plan->stages[0].chips.empty()) {
        if (int(opt.plan->stages[0].chips.size()) < out.chips) {
          error = "placement: stage 0 has " + std::to_string(opt.plan->stages[0].chips.size()) +
                  " explicit chips, need " + std::to_string(out.chips);
          return false;
        }
        physicalOverride.assign(opt.plan->stages[0].chips.begin(), opt.plan->stages[0].chips.begin() + out.chips);
      } else if (opt.plan->meshes.size() == 1 && !opt.plan->meshes[0].chips.empty()) {
        if (int(opt.plan->meshes[0].chips.size()) < out.chips) {
          error = "placement: mesh '" + opt.plan->meshes[0].name + "' has " +
                  std::to_string(opt.plan->meshes[0].chips.size()) + " chips, need " + std::to_string(out.chips);
          return false;
        }
        physicalOverride.assign(opt.plan->meshes[0].chips.begin(), opt.plan->meshes[0].chips.begin() + out.chips);
      }
    }
    return true;
  }

  Prep prep;
  prep.build(module, body, opt.reuse, opt.weightBanks);

  // Path 2: stage-bounded cutter (tsp_part.stage on ops, or plan stage [first_op, end_op) spans).
  struct StageRange {
    int64_t id;
    int start, end;
  };
  std::vector<StageRange> ranges;
  int nonRetEnd = n;
  for (int i = 0; i < n; ++i)
    if (isa<func::ReturnOp>(prep.ops[i])) {
      nonRetEnd = i;
      break;
    }

  int withStage = 0, withoutStage = 0, firstMissingStage = -1;
  int64_t firstStageId = 0;
  for (int i = 0; i < nonRetEnd; ++i) {
    if (isRemat(prep.ops[i], prep.est.state))
      continue;
    if (auto sa = prep.ops[i]->getAttrOfType<IntegerAttr>("tsp_part.stage")) {
      if (withStage == 0)
        firstStageId = sa.getInt();
      ++withStage;
    } else {
      if (firstMissingStage < 0)
        firstMissingStage = i;
      ++withoutStage;
    }
  }
  if (withStage > 0) {
    if (withoutStage > 0) {
      error = "placement: incomplete tsp_part.stage annotations (op " + std::to_string(firstMissingStage) +
              " lacks tsp_part.stage)";
      return false;
    }
    std::set<int64_t> seen;
    for (int i = 0; i < nonRetEnd; ++i) {
      int64_t sid = firstStageId;
      if (auto sa = prep.ops[i]->getAttrOfType<IntegerAttr>("tsp_part.stage"))
        sid = sa.getInt();
      else if (!ranges.empty())
        sid = ranges.back().id;
      if (ranges.empty() || ranges.back().id != sid) {
        if (!seen.insert(sid).second) {
          error = "placement: tsp_part.stage " + std::to_string(sid) + " is not contiguous in program order";
          return false;
        }
        if (!ranges.empty())
          ranges.back().end = i;
        ranges.push_back({sid, i, i + 1});
      } else {
        ranges.back().end = i + 1;
      }
    }
    if (!ranges.empty())
      ranges.back().end = n;
  } else if (opt.plan && !opt.plan->stages.empty() && opt.plan->stages[0].firstOp >= 0) {
    for (size_t k = 0; k < opt.plan->stages.size(); ++k) {
      const auto &st = opt.plan->stages[k];
      if (st.firstOp < 0 || st.endOp < st.firstOp) {
        error = "placement: incomplete stage op spans in plan";
        return false;
      }
      int expectedStart = k == 0 ? 0 : int(opt.plan->stages[k - 1].endOp);
      if (st.firstOp != expectedStart) {
        error = "placement: plan stage " + std::to_string(st.id) + " first_op (" + std::to_string(st.firstOp) +
                ") must equal " + std::to_string(expectedStart);
        return false;
      }
      ranges.push_back({st.id, int(st.firstOp), int(st.endOp)});
    }
    if (ranges.back().end != nonRetEnd && ranges.back().end != n) {
      error = "placement: last plan stage end_op (" + std::to_string(ranges.back().end) +
              ") does not cover program body (" + std::to_string(nonRetEnd) + ")";
      return false;
    }
    ranges.back().end = n;
  } else {
    if (opt.plan && opt.plan->stages.size() > 1) {
      error = "placement: multi-stage plan requires tsp_part.stage op attributes or [first_op, end_op) spans";
      return false;
    }
    int64_t sid = (opt.plan && !opt.plan->stages.empty()) ? opt.plan->stages[0].id : 0;
    ranges.push_back({sid, 0, n});
  }

  if (opt.pipelineStages && ranges.size() != 1) {
    error = "placement: pipeline stages require an uncut graph";
    return false;
  }
  if (ranges.size() == 1 && (!opt.plan || opt.plan->stages.empty() || opt.plan->stages[0].chips.empty()))
    return cutRange(prep, 0, n, opt, 0, out.chips, out, error);

  // Validate state pools do not cross stage boundaries.
  for (size_t k = 0; k + 1 < ranges.size(); ++k) {
    int b = ranges[k].end;
    if (b < n && prep.blocked[b]) {
      std::string offender = "unknown";
      for (const auto &[sym, lh] : prep.span)
        if (lh.first < b && b <= lh.second) {
          offender = sym;
          break;
        }
      error = "placement: state pool '" + offender + "' crosses stage boundary at op " + std::to_string(b);
      return false;
    }
  }

  int chipBase = 0;
  std::vector<std::pair<int, int>> stageSpans;
  for (const auto &sr : ranges) {
    int nextChip = chipBase;
    PlaceOptions bounded = opt;
    if (opt.plan)
      for (const auto &stage : opt.plan->stages)
        if (stage.id == sr.id && !stage.chips.empty())
          bounded.maxChips = std::min(bounded.maxChips, chipBase + int(stage.chips.size()));
    if (!cutRange(prep, sr.start, sr.end, bounded, chipBase, nextChip, out, error))
      return false;
    stageSpans.push_back({chipBase, nextChip - chipBase});
    chipBase = nextChip;
  }
  out.chips = chipBase;

  if (opt.plan) {
    std::map<int64_t, const tspc::part::StageSpec *> byId;
    for (const auto &st : opt.plan->stages)
      byId[st.id] = &st;
    bool anyChips = false, allChips = true;
    for (const auto &sr : ranges) {
      auto it = byId.find(sr.id);
      bool has = it != byId.end() && !it->second->chips.empty();
      anyChips |= has;
      allChips &= has;
    }
    if (anyChips && !allChips) {
      error = "placement: either all stages or no stages may specify explicit physical chips";
      return false;
    }
    if (allChips) {
      physicalOverride.resize(out.chips);
      std::set<int> used;
      for (size_t k = 0; k < ranges.size(); ++k) {
        const auto &st = *byId.at(ranges[k].id);
        auto [base, cnt] = stageSpans[k];
        if (int(st.chips.size()) < cnt) {
          error = "placement: stage " + std::to_string(ranges[k].id) + " needs " + std::to_string(cnt) +
                  " chips, plan provides " + std::to_string(st.chips.size());
          return false;
        }
        for (int j = 0; j < cnt; ++j) {
          int pc = int(st.chips[j]);
          if (!used.insert(pc).second) {
            error = "placement: physical chip " + std::to_string(pc) + " assigned to multiple stage slots";
            return false;
          }
          physicalOverride[base + j] = pc;
        }
      }
    }
  }
  return true;
}
