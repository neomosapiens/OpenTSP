#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Schedule.h"
#include "tspc/IR/WindowSchedule.h"
#include "tspc/IR/Feasibility.h"
#include "tspc/IR/Graph.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Sched/Collective.h"
#include "tspc/Sched/Parallel.h"
#include "tspc/Sched/Place.h"
#include "tspc/Sched/Sched.h"
#include "tspc/Sched/Images.h"
#include "tspc/Tile/ScheduleCode.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <atomic>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <thread>

using namespace mlir;
namespace tspc::ir {
namespace {

DenseI64ArrayAttr binding(Builder &b, int64_t slot, const sched::Home &home) {
  SmallVector<int64_t> location{slot, home.addr};
  location.append(home.slices.begin(), home.slices.end());
  return b.getDenseI64ArrayAttr(location);
}

int64_t vectorBytes(Type type) {
  auto vt = dyn_cast<VectorType>(type);
  if (!vt)
    return 0;
  Type elem = vt.getElementType();
  int64_t eb = (elem.isF32() || elem.isInteger(32)) ? 4 : elem.isF16() ? 2 : 1;
  return vt.getNumElements() * eb;
}

int64_t totalChipSramBytes() {
  return 2LL * sched::geometry().PresentPerHemi * sched::geometry().SliceWords * sched::geometry().VL;
}

int64_t usableDataSramBytes() {
  return 2LL * sched::geometry().PresentPerHemi * sched::geometry().TextBase * sched::geometry().VL;
}

// The fewest fetch slots per instruction queue that the density searches of one program start from (option
// `min-fetch-density`, field `min_fetch_density`). It is set while one program is scheduled or verified.
int64_t gFetchFloor = 0;

struct FetchFloorScope {
  int64_t saved;
  explicit FetchFloorScope(int64_t floor) : saved(gFetchFloor) { gFetchFloor = floor; }
  ~FetchFloorScope() { gFetchFloor = saved; }
};

int64_t floorFor(int q) { return std::min<int64_t>(gFetchFloor, sched::Resources::maxDenseFor(q)); }

SmallVector<int64_t> floorDensity() {
  SmallVector<int64_t> density(size_t(sched::numQueues()), 0);
  for (int q = 0; q < sched::numQueues(); ++q)
    density[size_t(q)] = floorFor(q);
  return density;
}

std::vector<uint8_t> floorBytes() {
  std::vector<uint8_t> bytes(size_t(sched::numQueues()), 0);
  for (int q = 0; q < sched::numQueues(); ++q)
    bytes[size_t(q)] = uint8_t(floorFor(q));
  return bytes;
}

// Every fetch density of a schedule, at any depth, has one level per queue and at least the floor.
bool meetsFetchFloor(Attribute attr) {
  if (auto dict = dyn_cast<DictionaryAttr>(attr)) {
    for (NamedAttribute field : dict) {
      if (field.getName().getValue() == "fetch_density") {
        auto check = [](Attribute levels) {
          auto dense = dyn_cast<DenseI64ArrayAttr>(levels);
          if (!dense || dense.size() != sched::numQueues())
            return false;
          for (auto [q, level] : llvm::enumerate(dense.asArrayRef()))
            if (level < floorFor(int(q)))
              return false;
          return true;
        };
        if (auto chips = dyn_cast<ArrayAttr>(field.getValue())) {
          if (chips.empty() || !llvm::all_of(chips, check))
            return false;
        } else if (!check(field.getValue())) {
          return false;
        }
      } else if (!meetsFetchFloor(field.getValue())) {
        return false;
      }
    }
    return true;
  }
  if (auto array = dyn_cast<ArrayAttr>(attr))
    return llvm::all_of(array, meetsFetchFloor);
  return true;
}

struct ScheduleOptions {
  int64_t imageLimit = 0;
  int64_t sramWords = 0;
  std::optional<int64_t> searchBudget; // states to try, zero for unlimited; each search has its own default
  bool mandatoryOnly = false;
  std::string topologyPath;
  std::string causalSpecPath;
};

struct LaunchOptions {
  bool wideBanks = false;
  int64_t fetchGap = 0;
  int64_t sramWords = 0;
  ArrayRef<sched::PlanStep> plan;
  bool chain = false;
};

tile::CodeAttr::Builder codeOf(const sched::Scheduler &scheduler, const sched::Pager &pager) {
  tile::CodeAttr::Builder code;
  for (const auto &insn : scheduler.prog.insns)
    code.add(insn.cycle, insn.queue, insn.text);
  for (const auto &insn : pager.addedInstructions())
    code.add(insn.cycle, insn.queue, insn.text);
  return code;
}

bool matchCode(Attribute actual, const sched::Scheduler &scheduler, const sched::Pager &pager) {
  return codeOf(scheduler, pager).matches(actual, scheduler.prog.last());
}

// The native scheduler and pager own timing and resource allocation. Freeze
// their actual dispatch stream and ABI, including repeated result homes.
FailureOr<DictionaryAttr> freeze(ModuleOp module, int64_t revision, sched::Scheduler &scheduler,
                                 sched::Pager &pager, ArrayRef<int64_t> density,
                                 const LaunchOptions &extra = {}) {
  Builder b(module);
  SmallVector<Attribute> arguments, results;
  for (const auto &[slot, home] : scheduler.args) {
    if (!home)
      return module.emitError("missing vector argument home");
    arguments.push_back(binding(b, slot, *home));
  }
  for (auto [slot, home] : llvm::enumerate(scheduler.results))
    results.push_back(binding(b, slot, home));
  SmallVector<Attribute> fragments;
  for (const auto &part : pager.pageFragments()) {
    auto location = b.getDenseI64ArrayAttr({part.queue, part.block, part.cycle, part.slice, part.addr, part.words});
    fragments.push_back(b.getDictionaryAttr({
        b.getNamedAttr("load", location), b.getNamedAttr("symbol", b.getStringAttr(part.symbol))}));
  }
  NamedAttrList fields;
  fields.set("revision", b.getI64IntegerAttr(revision));
  fields.set("arguments", b.getArrayAttr(arguments));
  fields.set("results", b.getArrayAttr(results));
  fields.set("reuse_values", b.getBoolAttr(scheduler.reuse));
  fields.set("instructions", codeOf(scheduler, pager).finish(module.getContext(), scheduler.prog.last()));
  fields.set("fetch_density", b.getDenseI64ArrayAttr(density));
  fields.set("page_fragments", b.getArrayAttr(fragments));
  fields.set("pages", b.getI64IntegerAttr(pager.blocks()));
  if (extra.wideBanks)
    fields.set("layout_policy", b.getStringAttr("wide_banks"));
  if (extra.fetchGap > 0)
    fields.set("fetch_gap", b.getI64IntegerAttr(extra.fetchGap));
  if (extra.sramWords > 0)
    fields.set("sram_words", b.getI64IntegerAttr(extra.sramWords));
  if (extra.chain)
    fields.set("chain", b.getBoolAttr(true));
  if (!extra.plan.empty()) {
    SmallVector<int64_t> encoded;
    encoded.reserve(extra.plan.size());
    for (const sched::PlanStep &st : extra.plan)
      encoded.push_back(st.isDrop ? -(st.target + 1) : st.target);
    fields.set("execution_plan", b.getDenseI64ArrayAttr(encoded));
  }
  return b.getDictionaryAttr(fields);
}

constexpr int64_t kMaxSingleDenseRounds = 12;
constexpr int64_t kMaxGapDenseRounds = 1;

bool bumpDenseQueues(sched::Scheduler &scheduler, sched::Pager &pager, MutableArrayRef<int64_t> density) {
  int q = pager.failedQueue;
  if (q < 0 || q >= sched::numQueues() || density[q] >= sched::Resources::maxDenseFor(q))
    return false;
  if (llvm::all_of(density, [](int64_t level) { return level == 0; })) {
    SmallVector<int64_t> units(sched::numQueues(), 0);
    for (auto &insn : scheduler.prog.insns)
      if (insn.queue >= 0 && insn.queue < sched::numQueues())
        units[insn.queue] += 2;
    for (int i = 0; i < sched::numQueues(); ++i)
      if (i != q && units[i] >= sched::machine().iqUnits && sched::Resources::maxDenseFor(i))
        density[i] = 1;
  }
  ++density[q];
  return true;
}

bool pageWithBoundedDensity(sched::Scheduler &scheduler, std::unique_ptr<sched::Pager> &outPager,
                            MutableArrayRef<int64_t> density, int64_t maxDensityRounds, int64_t &rounds,
                            bool &pagerStalled, bool &textExhausted, std::string &errorOut) {
  auto pager = std::make_unique<sched::Pager>(scheduler);
  std::string err;
  if (pager->plan(err)) {
    outPager = std::move(pager);
    return true;
  }
  if (pager->chipTextExhausted && (scheduler.reuse || rounds > 0)) {
    pagerStalled = true;
    textExhausted = true;
    errorOut = err;
    return false;
  }
  if (bumpDenseQueues(scheduler, *pager, density)) {
    if (maxDensityRounds >= 0 && ++rounds > maxDensityRounds) {
      pagerStalled = true;
      errorOut = err;
      return false;
    }
    return false;
  }
  pagerStalled = true;
  errorOut = err;
  return false;
}

struct PlacedImage {
  std::unique_ptr<sched::Scheduler> scheduler;
  std::unique_ptr<sched::Pager> pager;
  sched::Retained next;
  SmallVector<int64_t> density;
};

// Plan the text fetches of a placed image. Without a legal plan the pager stays, to name the queues at fault.
bool pageImage(PlacedImage &image, std::string &error, bool allQueues) {
  image.pager = std::make_unique<sched::Pager>(*image.scheduler);
  return image.pager->plan(error, allQueues);
}

void startImage(PlacedImage &image, ArrayRef<int64_t> density) {
  image.scheduler = std::make_unique<sched::Scheduler>();
  image.pager.reset();
  image.density.assign(density.begin(), density.end());
  image.scheduler->res.dense.assign(density.begin(), density.end());
}

// Place operations [begin, end) with the given fetch density.
bool placeImage(const sched::ImageWalk &walk, int64_t begin, int64_t end, const sched::Retained &live,
                ArrayRef<int64_t> density, PlacedImage &image, std::string &error, bool allQueues = false) {
  startImage(image, density);
  if (!walk.place(begin, end, live, *image.scheduler, image.next)) {
    error = image.scheduler->error;
    return false;
  }
  return pageImage(image, error, allQueues);
}

// Reserve more fetch slots on the queues that cannot be paged until all can. Give up when that does not reduce the
// number of these queues. `place` makes one attempt with a given density.
bool placeDense(PlacedImage &image, ArrayRef<int64_t> start, llvm::function_ref<bool(ArrayRef<int64_t>)> place) {
  constexpr int kRounds = 8, kPatience = 4;
  constexpr size_t kFew = 16;
  SmallVector<int64_t> density(start);
  size_t fewest = SIZE_MAX;
  int idle = 0;
  for (int round = 0; round < kRounds; ++round) {
    if (place(density))
      return true;
    if (!image.pager || image.pager->chipTextExhausted)
      return false;
    idle = image.pager->failedQueues.size() < fewest ? 0 : idle + 1;
    fewest = std::min(fewest, image.pager->failedQueues.size());
    if (idle >= (fewest > kFew ? 1 : kPatience))
      return false;
    bool raised = false;
    density.resize(size_t(sched::numQueues()), 0);
    for (int q : image.pager->failedQueues)
      if (density[size_t(q)] < sched::Resources::maxDenseFor(q)) {
        ++density[size_t(q)];
        raised = true;
      }
    if (!raised)
      return false;
  }
  return false;
}

bool checkedIntCap(int64_t val, int &out) {
  if (val < 0 || val > std::numeric_limits<int>::max())
    return false;
  out = int(val);
  return true;
}

bool runConfiguredRaw(ModuleOp module, bool wideBanks, int64_t fetchGap, int64_t sramWords,
                      int64_t maxDensityRounds, std::unique_ptr<sched::Scheduler> &outSched,
                      std::unique_ptr<sched::Pager> &outPager, SmallVectorImpl<int64_t> &outDensity,
                      bool &overflowed, bool &pagerStalled, bool &textExhausted, std::string &errorOut,
                      bool chain = false) {
  outDensity = floorDensity();
  if (chain) {
    PlacedImage image;
    if (!placeDense(image, outDensity, [&](ArrayRef<int64_t> density) {
          startImage(image, density);
          image.scheduler->reuse = image.scheduler->chain = true;
          image.scheduler->imageBanks = wideBanks;
          if (image.scheduler->run(module))
            return pageImage(image, errorOut, /*allQueues=*/true);
          errorOut = image.scheduler->error;
          return false;
        }))
      return false;
    outDensity = image.density;
    outSched = std::move(image.scheduler);
    outPager = std::move(image.pager);
    return true;
  }
  bool reuse = true;
  int64_t rounds = 0;
  for (;;) {
    overflowed = false;
    pagerStalled = false;
    textExhausted = false;
    auto cand = std::make_unique<sched::Scheduler>();
    cand->res.dense.assign(outDensity.begin(), outDensity.end());
    cand->reuse = reuse;
    cand->imageBanks = wideBanks;
    int checkedGap = 0, checkedWords = 0;
    if (!checkedIntCap(fetchGap, checkedGap) || !checkedIntCap(sramWords, checkedWords)) {
      errorOut = "schedule fetch_gap or sram_words exceeds supported 32-bit range";
      return false;
    }
    cand->fetchGap = checkedGap;
    cand->alloc.valueWordCap = checkedWords;
    if (!cand->run(module)) {
      if (cand->alloc.overflow && reuse) {
        reuse = false;
        continue;
      }
      if (cand->alloc.overflow) {
        overflowed = true;
        errorOut = cand->error;
        return false;
      }
      errorOut = cand->error;
      return false;
    }
    if (pageWithBoundedDensity(*cand, outPager, outDensity, maxDensityRounds, rounds, pagerStalled, textExhausted,
                               errorOut)) {
      outSched = std::move(cand);
      return true;
    }
    if (pagerStalled)
      return false;
  }
}

FailureOr<DictionaryAttr> runConfiguredLoop(ModuleOp module, int64_t revision, bool wideBanks, int64_t fetchGap,
                                            int64_t sramWords, bool &overflowed, bool &pagerStalled,
                                            bool &textExhausted, std::string &errorOut,
                                            int64_t maxDensityRounds = kMaxSingleDenseRounds,
                                            bool chain = false) {
  std::unique_ptr<sched::Scheduler> scheduler;
  std::unique_ptr<sched::Pager> pager;
  SmallVector<int64_t> density;
  if (!runConfiguredRaw(module, wideBanks, fetchGap, sramWords, maxDensityRounds, scheduler, pager, density,
                        overflowed, pagerStalled, textExhausted, errorOut, chain)) {
    if (!chain && !overflowed && !pagerStalled)
      return module.emitError("cannot schedule physical program: ") << errorOut;
    return failure();
  }
  LaunchOptions extra{wideBanks, fetchGap, sramWords, {}, chain};
  return freeze(module, revision, *scheduler, *pager, density, extra);
}

bool runPlanRaw(ModuleOp module, ArrayRef<sched::PlanStep> plan, bool wideBanks, int64_t fetchGap,
                int64_t sramWords, int64_t maxDensityRounds, std::unique_ptr<sched::Scheduler> &outSched,
                std::unique_ptr<sched::Pager> &outPager, SmallVectorImpl<int64_t> &outDensity,
                bool &overflowed, bool &pagerStalled, bool &textExhausted, std::string &errorOut,
                bool chain = false) {
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  if (!fn || fn.empty()) {
    overflowed = false;
    pagerStalled = false;
    textExhausted = false;
    errorOut = "missing tile function";
    return false;
  }
  sched::ImageWalk walk(module, fn.front());
  outDensity = floorDensity();
  int64_t rounds = 0;
  for (;;) {
    overflowed = false;
    pagerStalled = false;
    textExhausted = false;
    auto cand = std::make_unique<sched::Scheduler>();
    cand->res.dense.assign(outDensity.begin(), outDensity.end());
    cand->reuse = true;
    cand->imageBanks = wideBanks;
    int checkedGap = 0, checkedWords = 0;
    if (!checkedIntCap(fetchGap, checkedGap) || !checkedIntCap(sramWords, checkedWords)) {
      errorOut = "schedule fetch_gap or sram_words exceeds supported 32-bit range";
      return false;
    }
    cand->fetchGap = checkedGap;
    cand->chain = chain;
    cand->alloc.valueWordCap = checkedWords;
    std::string err;
    if (!walk.placePlan(plan, *cand, err)) {
      overflowed = cand->alloc.overflow;
      errorOut = err.empty() ? cand->error : err;
      return false;
    }
    if (pageWithBoundedDensity(*cand, outPager, outDensity, maxDensityRounds, rounds, pagerStalled, textExhausted,
                               errorOut)) {
      outSched = std::move(cand);
      return true;
    }
    if (pagerStalled)
      return false;
  }
}

FailureOr<DictionaryAttr> runPlanLoop(ModuleOp module, int64_t revision, ArrayRef<sched::PlanStep> plan,
                                      bool wideBanks, int64_t fetchGap, int64_t sramWords, bool &overflowed,
                                      bool &pagerStalled, bool &textExhausted, std::string &errorOut,
                                      int64_t maxDensityRounds = kMaxSingleDenseRounds, bool chain = false) {
  std::unique_ptr<sched::Scheduler> scheduler;
  std::unique_ptr<sched::Pager> pager;
  SmallVector<int64_t> density;
  if (!runPlanRaw(module, plan, wideBanks, fetchGap, sramWords, maxDensityRounds, scheduler, pager, density,
                  overflowed, pagerStalled, textExhausted, errorOut, chain))
    return failure();
  LaunchOptions extra{wideBanks, fetchGap, sramWords, plan, chain};
  return freeze(module, revision, *scheduler, *pager, density, extra);
}

ArrayAttr boundary(Builder &b, const sched::Retained &live) {
  SmallVector<Attribute> homes;
  for (const auto &[id, home] : live)
    homes.push_back(binding(b, id, home));
  return b.getArrayAttr(homes);
}

// Compute a low-frontier post-order execution permutation for oversized pure DAGs
// when source order has high intermediate live pressure (> 64 values, or the word cap).
// Returns empty when source order already has low pressure or cannot improve.
SmallVector<int64_t> computeDemandContinuationOrder(Block &body, int64_t sramWords) {
  SmallVector<Operation *> ops;
  DenseMap<Value, int64_t> prodOp;
  for (Operation &op : body) {
    if (isa<func::ReturnOp>(op))
      continue;
    int64_t idx = int64_t(ops.size());
    ops.push_back(&op);
    for (Value r : op.getResults())
      prodOp[r] = idx;
  }
  const int64_t n = int64_t(ops.size());
  if (n <= 1)
    return {};

  std::vector<SmallVector<int64_t, 4>> preds(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    for (Value v : ops[size_t(i)]->getOperands()) {
      auto it = prodOp.find(v);
      if (it != prodOp.end() && !llvm::is_contained(preds[size_t(i)], it->second))
        preds[size_t(i)].push_back(it->second);
    }
  }
  SmallVector<int64_t> retProds;
  if (auto ret = dyn_cast<func::ReturnOp>(body.back())) {
    for (Value rv : ret.getOperands()) {
      auto it = prodOp.find(rv);
      if (it != prodOp.end() && !llvm::is_contained(retProds, it->second))
        retProds.push_back(it->second);
    }
  }
  auto isTransientOp = [&](int64_t i) -> bool {
    if (isa<arith::ConstantOp>(ops[size_t(i)]))
      return false;
    for (Value r : ops[size_t(i)]->getResults())
      if (isa<VectorType>(r.getType()))
        return true;
    return false;
  };
  auto measurePeak = [&](ArrayRef<int64_t> ord) -> int64_t {
    std::vector<int64_t> pos(size_t(n), 0);
    for (int64_t t = 0; t < n; ++t)
      pos[size_t(ord[size_t(t)])] = t;
    std::vector<int64_t> lastUse(size_t(n), 0);
    for (int64_t i = 0; i < n; ++i)
      lastUse[size_t(i)] = pos[size_t(i)];
    for (int64_t i = 0; i < n; ++i) {
      int64_t useT = pos[size_t(i)];
      for (int64_t p : preds[size_t(i)])
        lastUse[size_t(p)] = std::max(lastUse[size_t(p)], useT);
    }
    for (int64_t r : retProds)
      lastUse[size_t(r)] = n;
    std::vector<int64_t> delta(size_t(n + 2), 0);
    for (int64_t i = 0; i < n; ++i) {
      if (!isTransientOp(i))
        continue;
      int64_t b = pos[size_t(i)];
      int64_t d = lastUse[size_t(i)];
      delta[size_t(b)] += 1;
      delta[size_t(std::min<int64_t>(d, n))] -= 1;
    }
    int64_t cur = 0, peak = 0;
    for (int64_t t = 0; t < n; ++t) {
      cur += delta[size_t(t)];
      peak = std::max(peak, cur);
    }
    return peak;
  };

  std::vector<int64_t> idOrder(static_cast<size_t>(n));
  std::iota(idOrder.begin(), idOrder.end(), 0);
  int64_t origPeak = measurePeak(idOrder);
  if (origPeak <= (sramWords > 0 ? std::min<int64_t>(64, sramWords) : 64))
    return {};

  std::vector<int64_t> weight(size_t(n), 1);
  for (int64_t i = 0; i < n; ++i) {
    int64_t w = 1;
    for (int64_t p : preds[size_t(i)])
      w = std::min<int64_t>(1LL << 28, w + weight[size_t(p)]);
    weight[size_t(i)] = w;
  }

  SmallVector<int64_t> dfsOrder;
  dfsOrder.reserve(size_t(n));
  std::vector<uint8_t> visited(size_t(n), 0);
  std::vector<std::pair<int64_t, uint8_t>> stk;
  auto visitRoot = [&](int64_t root) {
    if (visited[size_t(root)])
      return;
    stk.push_back({root, 0});
    while (!stk.empty()) {
      auto [u, stage] = stk.back();
      stk.pop_back();
      if (visited[size_t(u)])
        continue;
      if (stage == 0) {
        stk.push_back({u, 1});
        SmallVector<int64_t, 4> children(preds[size_t(u)].begin(), preds[size_t(u)].end());
        // Push lighter first so heavier child pops & executes first (Sethi-Ullman min-peak).
        std::stable_sort(children.begin(), children.end(), [&](int64_t a, int64_t b) {
          return weight[size_t(a)] < weight[size_t(b)];
        });
        for (int64_t p : children) {
          if (!visited[size_t(p)])
            stk.push_back({p, 0});
        }
      } else {
        visited[size_t(u)] = 1;
        dfsOrder.push_back(u);
      }
    }
  };
  for (int64_t r : retProds)
    visitRoot(r);
  for (int64_t i = 0; i < n; ++i)
    visitRoot(i);

  if (int64_t(dfsOrder.size()) != n)
    return {};
  int64_t dfsPeak = measurePeak(dfsOrder);
  // Multiple results may share long-lived branches. If even the best
  // order reaches the value bank capacity, try pulling ready
  // consumers forward to release the last use of a shared intermediate.
  const auto &g = sched::geometry();
  if (std::min(dfsPeak, origPeak) >= 2LL * g.Quads * (g.TextBase - g.ValueBase)) {
    // Each operation is enqueued at most once for readiness and once
    // per predecessor on its transition to a single remaining use.
    std::vector<SmallVector<int64_t, 4>> users(static_cast<size_t>(n));
    std::vector<int64_t> pending(size_t(n), 0), uses(size_t(n), 0);
    std::vector<uint8_t> external(size_t(n), 0);
    for (int64_t i = 0; i < n; ++i) {
      pending[i] = preds[i].size();
      external[i] = llvm::any_of(ops[i]->getOperands(), [&](Value v) { return !prodOp.count(v); });
      for (int64_t p : preds[i]) {
        users[p].push_back(i);
        ++uses[p];
      }
    }
    for (int64_t r : retProds)
      ++uses[r];

    SmallVector<int64_t> order, ready;
    order.reserve(size_t(n));
    std::fill(visited.begin(), visited.end(), 0);
    for (int64_t root : dfsOrder) {
      ready.push_back(root);
      while (!ready.empty()) {
        int64_t v = ready.pop_back_val();
        if (visited[v])
          continue;
        // Only the original DFS walk may bring in fresh arguments.
        if (v != root && (external[v] || !llvm::any_of(preds[v], [&](int64_t p) { return uses[p] == 1; })))
          continue;
        visited[v] = 1;
        order.push_back(v);
        for (int64_t p : preds[v])
          if (--uses[p] == 1)
            for (int64_t u : users[p])
              if (!pending[u] && !visited[u])
                ready.push_back(u);
        for (int64_t u : users[v])
          if (--pending[u] == 0)
            ready.push_back(u);
      }
    }
    if (int64_t(order.size()) == n && measurePeak(order) < std::min(origPeak, dfsPeak))
      return order;
  }
  if (dfsPeak >= origPeak)
    return {};
  return dfsOrder;
}

// No image can hold more operations than their text fits in all slices. Measured on the first operations.
int64_t imageBound(const sched::ImageWalk &walk) {
  PlacedImage probe;
  std::string ignored;
  int64_t count = std::min<int64_t>(sched::machine().iqUnits, walk.size());
  placeImage(walk, 0, count, {}, {}, probe, ignored);
  int64_t units = std::max<int64_t>(1, 2 * int64_t(probe.scheduler->prog.insns.size()));
  int64_t words = 2LL * sched::geometry().PresentPerHemi * (sched::geometry().SliceWords - sched::geometry().ValueBase);
  return words * (sched::geometry().VL / 4) / units * count;
}

// Whether the operations from `begin` to the end place no instructions after the values `live`. Only a tail no longer
// than the image before it is examined, so that the question costs at most one more image.
bool endsFree(const sched::ImageWalk &walk, int64_t before, int64_t begin, const sched::Retained &live) {
  if (begin >= walk.size() || walk.size() - begin > begin - before)
    return false;
  sched::Scheduler scheduler;
  sched::Retained next;
  return walk.place(begin, walk.size(), live, scheduler, next) && scheduler.prog.insns.empty();
}

int64_t imageTarget(int64_t limit, bool demandArgs) {
  if (limit)
    return limit;
  int64_t units = sched::machine().iqUnits;
  return demandArgs ? std::clamp<int64_t>(2 * units, 1, 512) : std::max<int64_t>(1, units);
}

// Dispatch is static. Every continuation starts with a clean timing
// ledger and exactly the predecessor's surviving SRAM words. Placement
// failure shrinks a candidate interval without duplicating instructions.
// An image is as long as its text and values allow, because each new image
// drains the machine first. A caller's limit or the mandatory path keep the
// images within one instruction queue.
FailureOr<DictionaryAttr> partitionImages(ModuleOp module, int64_t revision, int64_t limit,
                                          const sched::ImagePolicy &policy, bool quietOnFail = false,
                                          bool demandArgs = false) {
  const bool grow = policy.chain && !demandArgs;
  Builder b(module);
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  SmallVector<int64_t> opOrder = demandArgs ? computeDemandContinuationOrder(fn.front(), policy.sramWords)
                                            : SmallVector<int64_t>{};
  sched::ImageWalk walk(module, fn.front(), demandArgs, opOrder, policy);
  sched::Retained live;
  SmallVector<Attribute> images;
  int64_t pages = 0, begin = 0;
  int64_t target = imageTarget(limit, demandArgs);
  int64_t bound = grow ? std::max(target, imageBound(walk)) : target;
  // An image that had to be shorter lowers the bound for the next one; later images grow back towards the first
  // bound, so that one dense stretch does not cut the rest of the program into short images.
  const int64_t widest = bound;
  SmallVector<int64_t> density; // of the previous image, whose text is usually similar
  // Place [from, end) after `before`, densely where it is longer than one queue holds.
  auto place = [&](PlacedImage &image, int64_t from, int64_t end, const sched::Retained &before,
                   std::string &error) {
    if (end - from > target)
      return placeDense(image, density, [&](ArrayRef<int64_t> levels) {
        return placeImage(walk, from, end, before, levels, image, error, true);
      });
    return placeImage(walk, from, end, before, {}, image, error);
  };
  auto record = [&](PlacedImage &image, int64_t from, int64_t end, const sched::Retained &before)
      -> FailureOr<DictionaryAttr> {
    auto frozen = freeze(module, revision, *image.scheduler, *image.pager, image.density);
    if (failed(frozen))
      return failure();
    NamedAttrList fields(*frozen);
    fields.set("begin_op", b.getI64IntegerAttr(from));
    fields.set("end_op", b.getI64IntegerAttr(end));
    fields.set("live_in", boundary(b, before));
    fields.set("live_out", boundary(b, image.next));
    return fields.getDictionary(module.getContext());
  };
  while (begin < walk.size()) {
    int64_t length = std::min(grow ? bound : target, walk.size() - begin);
    const int64_t first = length;
    std::string error;
    for (;;) {
      PlacedImage image;
      if (place(image, begin, begin + length, live, error)) {
        // Operations without instructions at the end, such as views of results, belong to the last image. An image
        // of their own would return values that it neither loads nor computes. They add no text, so only a caller's
        // limit on the operations of an image keeps them out.
        PlacedImage whole;
        if (endsFree(walk, begin, begin + length, image.next) && (grow || !limit || walk.size() - begin <= target) &&
            place(whole, begin, walk.size(), live, error)) {
          length = walk.size() - begin;
          image = std::move(whole);
        }
        auto fields = record(image, begin, begin + length, live);
        if (failed(fields))
          return failure();
        images.push_back(*fields);
        pages += image.pager->blocks();
        begin += length;
        density = image.density;
        bound = length < first ? std::max(length, target) : std::min(widest, 2 * bound);
        live = std::move(image.next);
        break;
      }
      if (length == 1) {
        // Chaining changes the retained placement across images. A bank
        // can fill even at a single operation. Restart at the first image
        // with the mandatory policy, preserving every caller-supplied cap.
        if (demandArgs && policy.chain) {
          auto unchained = policy;
          unchained.chain = false;
          return partitionImages(module, revision, limit, unchained, quietOnFail, demandArgs);
        }
        if (quietOnFail)
          return failure();
        if (policy.sramWords > 0 || policy.wide)
          return module.emitError("PlanningUnresolved: cannot place continuation at operation ")
                 << begin << " under the requested SRAM limits: " << error;
        return module.emitError("cannot place continuation at operation ") << begin << ": " << error;
      }
      length /= 2;
    }
  }
  if (images.empty())
    return module.emitError("expected a nonempty continuation");
  NamedAttrList top;
  top.set("arguments", demandArgs ? Attribute(b.getArrayAttr({})) : cast<DictionaryAttr>(images.front()).get("arguments"));
  if (demandArgs)
    top.set("demand_args", b.getBoolAttr(true));
  top.set("image_limit", b.getI64IntegerAttr(limit));
  if (policy.sramWords > 0)
    top.set("sram_words", b.getI64IntegerAttr(policy.sramWords));
  if (policy.wide)
    top.set("layout_policy", b.getStringAttr(*policy.wide ? "wide_banks" : "narrow_banks"));
  if (policy.chain)
    top.set("chain", b.getBoolAttr(true));
  top.set("images", b.getArrayAttr(images));
  if (!opOrder.empty())
    top.set("op_order", b.getDenseI64ArrayAttr(opOrder));
  top.set("pages", b.getI64IntegerAttr(pages));
  top.set("results", cast<DictionaryAttr>(images.back()).get("results"));
  top.set("revision", b.getI64IntegerAttr(revision));
  return b.getDictionaryAttr(top);
}

// Lightweight pre-indexed helper storing ReturnOp operand producers directly
// so streaming bisection queries run in O(|cone|) without rescanning @tile.
struct FastCone {
  ModuleOp module;
  func::FuncOp fn;
  Block &body;
  func::ReturnOp ret;
  SmallVector<Operation *> ops;
  SmallVector<SmallVector<int64_t, 4>> parentOps;
  SmallVector<SmallVector<int64_t, 4>> parentArgs;
  SmallVector<int64_t> argBytes;
  SmallVector<int64_t> retProducerOp;  // -1 if arg
  SmallVector<int64_t> retProducerArg; // -1 if op
  mutable SmallVector<uint32_t> opStamp;
  mutable SmallVector<uint32_t> argStamp;
  mutable uint32_t epoch = 0;

  explicit FastCone(ModuleOp mod)
      : module(mod), fn(mod.lookupSymbol<func::FuncOp>("tile")), body(fn.front()),
        ret(cast<func::ReturnOp>(body.back())) {
    DenseMap<Value, int64_t> prodOp;
    for (Value a : body.getArguments())
      argBytes.push_back(vectorBytes(a.getType()));
    for (Operation &op : body) {
      if (isa<func::ReturnOp>(op))
        continue;
      int64_t idx = int64_t(ops.size());
      ops.push_back(&op);
      for (Value r : op.getResults())
        prodOp[r] = idx;
    }
    parentOps.resize(ops.size());
    parentArgs.resize(ops.size());
    for (size_t i = 0; i < ops.size(); ++i) {
      for (Value v : ops[i]->getOperands()) {
        if (auto ba = dyn_cast<BlockArgument>(v)) {
          if (ba.getOwner() == &body && !llvm::is_contained(parentArgs[i], int64_t(ba.getArgNumber())))
            parentArgs[i].push_back(ba.getArgNumber());
        } else {
          auto it = prodOp.find(v);
          if (it != prodOp.end() && !llvm::is_contained(parentOps[i], it->second))
            parentOps[i].push_back(it->second);
        }
      }
    }
    for (Value r : ret.getOperands()) {
      if (auto ba = dyn_cast<BlockArgument>(r)) {
        retProducerArg.push_back(ba.getArgNumber());
        retProducerOp.push_back(-1);
      } else {
        auto it = prodOp.find(r);
        retProducerArg.push_back(-1);
        retProducerOp.push_back(it == prodOp.end() ? -1 : it->second);
      }
    }
    opStamp.assign(ops.size(), 0);
    argStamp.assign(body.getNumArguments(), 0);
  }

  void query(ArrayRef<int64_t> resultIndices, SmallVectorImpl<int64_t> &argIndices,
             SmallVectorImpl<int64_t> &opIndices, int64_t &coneInputBytes) const {
    argIndices.clear();
    opIndices.clear();
    coneInputBytes = 0;
    ++epoch;
    if (epoch == 0) {
      std::fill(opStamp.begin(), opStamp.end(), 0);
      std::fill(argStamp.begin(), argStamp.end(), 0);
      epoch = 1;
    }
    SmallVector<int64_t, 128> work;
    for (int64_t r : resultIndices) {
      if (retProducerArg[r] >= 0) {
        int64_t a = retProducerArg[r];
        if (argStamp[a] != epoch) {
          argStamp[a] = epoch;
          argIndices.push_back(a);
          coneInputBytes += argBytes[a];
        }
      } else if (retProducerOp[r] >= 0) {
        int64_t op = retProducerOp[r];
        if (opStamp[op] != epoch) {
          opStamp[op] = epoch;
          work.push_back(op);
          opIndices.push_back(op);
        }
      }
    }
    while (!work.empty()) {
      int64_t cur = work.pop_back_val();
      for (int64_t a : parentArgs[cur]) {
        if (argStamp[a] != epoch) {
          argStamp[a] = epoch;
          argIndices.push_back(a);
          coneInputBytes += argBytes[a];
        }
      }
      for (int64_t p : parentOps[cur]) {
        if (opStamp[p] != epoch) {
          opStamp[p] = epoch;
          opIndices.push_back(p);
          work.push_back(p);
        }
      }
    }
    llvm::sort(argIndices);
    llvm::sort(opIndices);
  }
};

FailureOr<DictionaryAttr> scheduleStream(ModuleOp module, int64_t revision, const ScheduleOptions &opts,
                                         const sched::ImagePolicy &policy) {
  if (hasTileEffects(module))
    return module.emitError("PlanningUnresolved: cannot stream stateful or effectful program");
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  if (!fn || fn.empty())
    return module.emitError("missing tile function");
  FastCone fc(module);
  const int64_t numResults = int64_t(fc.ret.getNumOperands());
  if (numResults == 0)
    return module.emitError("cannot stream program with zero results");

  const int64_t totalSram = totalChipSramBytes();
  const int64_t usableData = usableDataSramBytes();

  // Check whether any individual output cone exceeds physical data SRAM (or single-output
  // exceeds chip SRAM); if so, execute as demand-loaded continuation image sequence rather than
  // unsoundly rejecting total distinct backward-cone input bytes against SRAM capacity.
  SmallVector<int64_t> tmpArgs, tmpOps;
  int64_t coneBytes = 0;
  bool needsDemandContinuations = false;
  for (int64_t r = 0; r < numResults; ++r) {
    fc.query({r}, tmpArgs, tmpOps, coneBytes);
    if (coneBytes > usableData || (numResults == 1 && coneBytes > totalSram)) {
      needsDemandContinuations = true;
      break;
    }
  }

  Builder b(module);
  SmallVector<Attribute> launches;
  int64_t totalPages = 0;

  // Target <= 35% of data SRAM and <= iqUnits ops (or explicit image-limit) per launch so each closed cone
  // compiles cleanly without exceeding requested bounds.
  const int64_t targetSliceBytes = std::max<int64_t>(4096, (usableData * 35) / 100);
  const int64_t maxSliceOps = opts.imageLimit > 0 ? opts.imageLimit : std::max<int64_t>(64, sched::machine().iqUnits);
  const int64_t mapQuadVecCap =
      2LL * sched::geometry().MapQuad * sched::geometry().ValueBase;

  struct SliceRange {
    int64_t lo = 0, hi = 0;
    SmallVector<int64_t> argIdx, opIdx, resIdx;
    int64_t sliceBytes = 0;
  };
  struct SliceResult {
    bool ok = false;
    bool wideBanks = false;
    bool partitioned = false;
    DictionaryAttr partitionedRec;
    SmallVector<int64_t> density;
    std::unique_ptr<sched::Scheduler> sched;
    std::unique_ptr<sched::Pager> pager;
    std::string err;
  };

  auto solveLeaf = [&](ModuleOp sliceMod, const SliceRange &sr, SliceResult &res) {
    if (opts.imageLimit > 0 && int64_t(sr.opIdx.size()) > opts.imageLimit) {
      sched::ImagePolicy leafPolicy = policy;
      leafPolicy.chain = false;
      auto part = partitionImages(sliceMod, revision, opts.imageLimit, leafPolicy, /*quietOnFail=*/true);
      if (succeeded(part)) {
        res.ok = true;
        res.partitioned = true;
        res.partitionedRec = *part;
      } else {
        res.err = "cannot partition stream leaf under image-limit=" + std::to_string(opts.imageLimit);
      }
      return;
    }
    int64_t retryCap = (sr.hi - sr.lo > 1) ? 2 : kMaxSingleDenseRounds;
    bool skipNarrow = int64_t(sr.argIdx.size()) > (mapQuadVecCap * 85) / 100;
    auto tryPolicy = [&](bool wide) -> bool {
      bool over = false, stalled = false, textExhausted = false;
      std::unique_ptr<sched::Scheduler> candSched;
      std::unique_ptr<sched::Pager> candPager;
      SmallVector<int64_t> candDensity;
      std::string err;
      if (!runConfiguredRaw(sliceMod, wide, 0, opts.sramWords, retryCap, candSched, candPager, candDensity, over,
                            stalled, textExhausted, err)) {
        res.err = err;
        return false;
      }
      res.ok = true;
      res.wideBanks = wide;
      res.density = std::move(candDensity);
      res.sched = std::move(candSched);
      res.pager = std::move(candPager);
      return true;
    };
    if (policy.wide) {
      tryPolicy(*policy.wide);
      return;
    }
    if (!skipNarrow && tryPolicy(false))
      return;
    tryPolicy(true);
  };

  auto collectRange = [&](auto &self, int64_t lo, int64_t hi, SmallVectorImpl<SliceRange> &leaves) -> void {
    SliceRange sr;
    sr.lo = lo;
    sr.hi = hi;
    sr.resIdx.reserve(size_t(hi - lo));
    for (int64_t r = lo; r < hi; ++r)
      sr.resIdx.push_back(r);
    fc.query(sr.resIdx, sr.argIdx, sr.opIdx, sr.sliceBytes);
    if (hi - lo > 1 && (sr.sliceBytes > targetSliceBytes || int64_t(sr.opIdx.size()) > maxSliceOps)) {
      int64_t mid = lo + (hi - lo) / 2;
      self(self, lo, mid, leaves);
      self(self, mid, hi, leaves);
      return;
    }
    leaves.push_back(std::move(sr));
  };

  auto appendFreeze = [&](ModuleOp sliceMod, const SliceRange &sr, const SliceResult &res) -> LogicalResult {
    if (res.partitioned) {
      NamedAttrList launchFields(res.partitionedRec);
      launchFields.set("arg_indices", b.getDenseI64ArrayAttr(sr.argIdx));
      launchFields.set("op_indices", b.getDenseI64ArrayAttr(sr.opIdx));
      launchFields.set("result_indices", b.getDenseI64ArrayAttr(sr.resIdx));
      launches.push_back(b.getDictionaryAttr(launchFields));
      totalPages += cast<IntegerAttr>(res.partitionedRec.get("pages")).getInt();
      return success();
    }
    LaunchOptions extra{res.wideBanks, 0, opts.sramWords, {}};
    auto schedRec = freeze(sliceMod, revision, *res.sched, *res.pager, res.density, extra);
    if (failed(schedRec))
      return failure();
    NamedAttrList launchFields(*schedRec);
    launchFields.set("arg_indices", b.getDenseI64ArrayAttr(sr.argIdx));
    launchFields.set("op_indices", b.getDenseI64ArrayAttr(sr.opIdx));
    launchFields.set("result_indices", b.getDenseI64ArrayAttr(sr.resIdx));
    launches.push_back(b.getDictionaryAttr(launchFields));
    totalPages += cast<IntegerAttr>(schedRec->get("pages")).getInt();
    return success();
  };

  bool retryDemand = false;
  auto fallbackRange = [&](auto &self, int64_t lo, int64_t hi, int64_t demandLimit) -> LogicalResult {
    SliceRange sr;
    sr.lo = lo;
    sr.hi = hi;
    sr.resIdx.reserve(size_t(hi - lo));
    for (int64_t r = lo; r < hi; ++r)
      sr.resIdx.push_back(r);
    fc.query(sr.resIdx, sr.argIdx, sr.opIdx, sr.sliceBytes);
    bool oversized = sr.sliceBytes > targetSliceBytes || int64_t(sr.opIdx.size()) > maxSliceOps;
    if (demandLimit || hi - lo == 1 || !oversized) {
      auto sliceMod = buildStreamSliceModule(fc.module, sr.argIdx, sr.opIdx, sr.resIdx, fc.ops);
      SliceResult res;
      if (demandLimit) {
        auto leafPolicy = policy;
        leafPolicy.chain = false;
        if (!sr.opIdx.empty()) {
          auto part = partitionImages(*sliceMod, revision, demandLimit, leafPolicy, /*quietOnFail=*/true,
                                      /*demandArgs=*/true);
          if (succeeded(part)) {
            res.partitioned = true;
            res.partitionedRec = *part;
            return appendFreeze(*sliceMod, sr, res);
          }
        }
        if (hi - lo == 1 || sr.opIdx.empty())
          return module.emitError("PlanningUnresolved: cannot schedule closed output slice at output ") << lo;
      } else {
        solveLeaf(*sliceMod, sr, res);
        if (res.ok)
          return appendFreeze(*sliceMod, sr, res);
        if (hi - lo == 1) {
          retryDemand = true;
          return failure();
        }
      }
    }
    int64_t mid = lo + (hi - lo) / 2;
    if (failed(self(self, lo, mid, demandLimit)))
      return failure();
    return self(self, mid, hi, demandLimit);
  };

  auto finishStream = [&](int64_t limit) {
    NamedAttrList top;
    top.set("format", b.getStringAttr("stream"));
    if (limit)
      top.set("image_limit", b.getI64IntegerAttr(limit));
    top.set("launches", b.getArrayAttr(launches));
    top.set("pages", b.getI64IntegerAttr(totalPages));
    top.set("revision", b.getI64IntegerAttr(revision));
    return b.getDictionaryAttr(top);
  };

  // A demand-loaded sequence holds all public results until its last
  // image. If the whole sequence cannot place, bisect the pure output
  // cones as for ordinary streams. Keep each sequence's own argument
  // mapping, fetching inputs only at first use. Discard any partial
  // stream before retrying the complete set of outputs.
  auto demandStream = [&]() -> FailureOr<DictionaryAttr> {
    auto whole = partitionImages(module, revision, opts.imageLimit, policy, /*quietOnFail=*/numResults > 1,
                                 /*demandArgs=*/true);
    if (succeeded(whole) || numResults == 1)
      return whole;
    launches.clear();
    totalPages = 0;
    const int64_t limit = imageTarget(opts.imageLimit, /*demandArgs=*/true);
    int64_t mid = numResults / 2;
    if (failed(fallbackRange(fallbackRange, 0, mid, limit)) ||
        failed(fallbackRange(fallbackRange, mid, numResults, limit)))
      return failure();
    return finishStream(limit);
  };
  if (needsDemandContinuations)
    return demandStream();

  // Start with balanced initial chunks sized at 80% of slice limits so shared
  // preambles (e.g. scalar broadcasts) do not force immediate halving per chunk.
  const int64_t targetOpsInit =
      opts.imageLimit > 0 ? opts.imageLimit : std::max<int64_t>(64, (maxSliceOps * 80) / 100);
  const int64_t targetBytesInit = std::max<int64_t>(4096, (targetSliceBytes * 80) / 100);
  int64_t rawInBytes = 0;
  for (int64_t b0 : fc.argBytes)
    rawInBytes += b0;
  int64_t minChunks = std::max<int64_t>(2, (rawInBytes + targetBytesInit - 1) / targetBytesInit);
  minChunks = std::max<int64_t>(minChunks, (int64_t(fc.ops.size()) + targetOpsInit - 1) / targetOpsInit);
  minChunks = std::min<int64_t>(minChunks, numResults);
  int64_t step = std::max<int64_t>(1, numResults / minChunks);

  SmallVector<SliceRange> leaves;
  for (int64_t pos = 0; pos < numResults; pos += step) {
    int64_t hi = std::min(numResults, pos + step);
    collectRange(collectRange, pos, hi, leaves);
  }

  constexpr size_t BatchLimit = 64;
  for (size_t base = 0; base < leaves.size(); base += BatchLimit) {
    size_t count = std::min(BatchLimit, leaves.size() - base);
    SmallVector<OwningOpRef<ModuleOp>> sliceMods;
    sliceMods.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const SliceRange &sr = leaves[base + i];
      sliceMods.push_back(buildStreamSliceModule(fc.module, sr.argIdx, sr.opIdx, sr.resIdx, fc.ops));
    }
    std::deque<SliceResult> results(count);
    sched::parallelFor(count, count <= 2 ? 1 : 12,
                       [&](size_t i) { solveLeaf(*sliceMods[i], leaves[base + i], results[i]); });
    for (size_t i = 0; i < count; ++i) {
      const SliceRange &sr = leaves[base + i];
      if (results[i].ok) {
        if (failed(appendFreeze(*sliceMods[i], sr, results[i])))
          return failure();
      } else if (sr.hi - sr.lo > 1) {
        int64_t mid = sr.lo + (sr.hi - sr.lo) / 2;
        if (failed(fallbackRange(fallbackRange, sr.lo, mid, 0)) || failed(fallbackRange(fallbackRange, mid, sr.hi, 0))) {
          if (retryDemand)
            return demandStream();
          return failure();
        }
      } else {
        return demandStream();
      }
    }
  }
  return finishStream(opts.imageLimit);
}

FailureOr<DictionaryAttr> scheduleSystem(ModuleOp module, DictionaryAttr layout, int64_t revision,
                                        const ScheduleOptions &opts);
FailureOr<DictionaryAttr> scheduleIndependentGroups(ModuleOp module, DictionaryAttr layout, int64_t revision,
                                                   const ScheduleOptions &opts);

// Schedule within the offline Bank layouts that are allowed. At least one must be.
FailureOr<DictionaryAttr> scheduleWithin(ModuleOp module, int64_t revision, const ScheduleOptions &opts,
                                         bool allowNarrow, bool allowWide) {
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  if (!fn || fn.empty() || opts.imageLimit < 0 || opts.sramWords < 0 || opts.sramWords > std::numeric_limits<int>::max() || opts.searchBudget.value_or(0) < 0)
    return module.emitError("missing tile function or invalid schedule option");

  auto layout = module->getAttrOfType<DictionaryAttr>("tsp.layout");
  if (layout && (layout.get("num_chips") || layout.get("timing"))) {
    if (auto t = layout.getAs<StringAttr>("timing"); t && t.getValue() == "independent")
      return scheduleIndependentGroups(module, layout, revision, opts);
    return scheduleSystem(module, layout, revision, opts);
  }

  int64_t size = std::distance(fn.front().begin(), fn.front().end()) - 1;
  bool effects = hasTileEffects(module);

  // Sound class-wide necessary byte bound on mandatory non-evictable pinned persistent state.
  {
    ByteQuery pinned;
    pinned.capacityBytes = totalChipSramBytes();
    DenseSet<int64_t> stateSlots;
    if (layout) {
      if (auto stArr = layout.getAs<ArrayAttr>("state")) {
        for (Attribute a : stArr)
          if (auto pair = dyn_cast<DenseI64ArrayAttr>(a); pair && pair.size() >= 2 && pair[1] > 0)
            stateSlots.insert(pair[0]);
      }
      if (!stateSlots.empty()) {
        if (auto inArr = layout.getAs<ArrayAttr>("inputs")) {
          for (auto [argIdx, a] : llvm::enumerate(inArr)) {
            if (auto desc = dyn_cast<DenseI64ArrayAttr>(a);
                desc && !desc.empty() && stateSlots.contains(desc[0]) &&
                argIdx < fn.front().getNumArguments()) {
              pinned.pinnedBytes.push_back(vectorBytes(fn.front().getArgument(unsigned(argIdx)).getType()));
            }
          }
        }
      }
    }
    for (auto resOp : module.getOps<tile::ResidentOp>()) {
      if (resOp.getRole() != "state")
        continue;
      if (auto st = dyn_cast<ShapedType>(resOp.getType())) {
        Type elem = st.getElementType();
        int64_t eb = (elem.isF32() || elem.isInteger(32)) ? 4 : elem.isF16() ? 2 : 1;
        if (st.getNumElements() > 0)
          pinned.pinnedBytes.push_back(st.getNumElements() * eb);
      }
    }
    if (auto cert = proveByteBound(pinned)) {
      std::string certErr;
      if (!validateCertificate(*cert, /*budgetExhausted=*/false, certErr, nullptr, nullptr, &pinned))
        return module.emitError("PlanningUnresolved: certificate check failed: ") << certErr;
      return module.emitError("PhysicalImpossibility [") << cert->kind << "]: " << cert->detail;
    }
  }

  auto wideCandidates = [&](bool preferWide) -> SmallVector<bool, 2> {
    SmallVector<bool, 2> res;
    if (preferWide) {
      if (allowWide)
        res.push_back(true);
      if (allowNarrow)
        res.push_back(false);
    } else {
      if (allowNarrow)
        res.push_back(false);
      if (allowWide)
        res.push_back(true);
    }
    return res;
  };

  // Every continuation or stream below stays inside these limits.
  sched::ImagePolicy policy;
  policy.sramWords = opts.sramWords;
  if (allowNarrow != allowWide)
    policy.wide = allowWide;
  policy.chain = !opts.mandatoryOnly && !opts.imageLimit;

  // Fast-path physical SRAM check: if pure inputs exceed chip SRAM, use demand-loaded continuations / streaming.
  int64_t rawInBytes = 0;
  for (Value a : fn.front().getArguments())
    rawInBytes += vectorBytes(a.getType());
  if (!effects && rawInBytes > totalChipSramBytes()) {
    if (fn.front().back().getNumOperands() <= 1)
      return partitionImages(module, revision, opts.imageLimit, policy, /*quietOnFail=*/false, /*demandArgs=*/true);
    return scheduleStream(module, revision, opts, policy);
  }

  // An automatic split cannot rematerialize, so a word cap goes through the ladder below first.
  if ((opts.imageLimit && size > opts.imageLimit) ||
      (!opts.imageLimit && opts.sramWords == 0 && size > 4LL * sched::machine().iqUnits)) {
    if (policy.chain && allowNarrow && size <= imageBound(sched::ImageWalk(module, fn.front()))) {
      bool over = false, stalled = false, exhausted = false;
      std::string ignored;
      auto whole = runConfiguredLoop(module, revision, /*wideBanks=*/false, /*fetchGap=*/0, 0, over, stalled,
                                     exhausted, ignored, kMaxSingleDenseRounds, /*chain=*/true);
      if (succeeded(whole))
        return whole;
    }
    auto part = partitionImages(module, revision, opts.imageLimit, policy, /*quietOnFail=*/!effects);
    if (succeeded(part))
      return part;
    if (!effects)
      return scheduleStream(module, revision, opts, policy);
    return failure();
  }

  auto runGapRecovery = [&](bool preferWide, auto &&attemptFn) -> FailureOr<DictionaryAttr> {
    int64_t baseGap = std::max<int64_t>(64, int64_t(sched::machine().fetchLatency) +
                                                2 * int64_t(sched::machine().fetchBlock));
    for (int64_t gap = baseGap; gap <= 4096; gap *= 2) {
      bool anyRecoverableStall = false;
      for (bool wide : wideCandidates(preferWide)) {
        bool gOver = false, gStall = false, gTextExhausted = false;
        auto sg = attemptFn(wide, gap, gOver, gStall, gTextExhausted);
        if (succeeded(sg))
          return sg;
        anyRecoverableStall |= (gStall && !gTextExhausted);
      }
      if (!anyRecoverableStall)
        break;
    }
    return failure();
  };

  // Stage 1: Default single-image schedule (unchanged for all default workloads).
  bool overflowed = false, pagerStalled = false, textExhausted = false;
  std::string lastErr;
  if (!opts.mandatoryOnly) {
    if (allowNarrow) {
      const bool mayChain = opts.sramWords == 0;
      FailureOr<DictionaryAttr> s1 = failure();
      if (mayChain)
        s1 = runConfiguredLoop(module, revision, /*wideBanks=*/false, /*fetchGap=*/0, 0, overflowed, pagerStalled,
                               textExhausted, lastErr, kMaxSingleDenseRounds, /*chain=*/true);
      const bool chained = succeeded(s1);
      if (!chained)
        s1 = runConfiguredLoop(module, revision, /*wideBanks=*/false, /*fetchGap=*/0, opts.sramWords, overflowed,
                               pagerStalled, textExhausted, lastErr, kMaxSingleDenseRounds);
      if (succeeded(s1)) {
        if (opts.sramWords == 0 && !effects && size >= 8 && size <= 128) {
          std::vector<int64_t> minPeakOrd = computeMinPeakOrder(fn.front());
          SmallVector<sched::PlanStep> plan;
          plan.reserve(minPeakOrd.size());
          for (int64_t opIdx : minPeakOrd)
            plan.push_back({/*isDrop=*/false, opIdx});
          bool pOver = false, pStall = false, pTextExhausted = false;
          std::string altErr;
          auto s3 = runPlanLoop(module, revision, plan, /*wideBanks=*/false, 0, 0, pOver, pStall, pTextExhausted,
                                altErr, kMaxSingleDenseRounds, chained);
          if (succeeded(s3)) {
            auto c1 = (*s1).getAs<tile::CodeAttr>("instructions"), c3 = (*s3).getAs<tile::CodeAttr>("instructions");
            if (c1 && c3 && c3.getLast() < c1.getLast())
              return s3;
          }
        }
        return s1;
      }
      if (!overflowed && !pagerStalled)
        return module.emitError("cannot schedule physical program: ") << lastErr;
    }

    // Stage 2: Alternate layout (wide_banks) and conservative fetch-gap rescheduling.
    bool s2Over = false, s2Stall = false, s2TextExhausted = false;
    if (allowWide) {
      auto s2 = runConfiguredLoop(module, revision, /*wideBanks=*/true, /*fetchGap=*/0, opts.sramWords, s2Over,
                                  s2Stall, s2TextExhausted, lastErr, kMaxSingleDenseRounds);
      if (succeeded(s2))
        return s2;
      overflowed |= s2Over;
    }

    if (pagerStalled || s2Stall) {
      auto sg = runGapRecovery(/*preferWide=*/false,
                               [&](bool wide, int64_t gap, bool &gOver, bool &gStall, bool &gTextExhausted) {
        return runConfiguredLoop(module, revision, wide, gap, opts.sramWords, gOver, gStall, gTextExhausted, lastErr,
                                 kMaxGapDenseRounds);
      });
      if (succeeded(sg))
        return sg;
    }
  }

  // Stage 3: Mandatory alternate min-peak topological ordering + mandatory fetch-gap recovery on pager stalls.
  bool s3Over = false, s3Stall = false;
  {
    std::vector<int64_t> minPeakOrd = computeMinPeakOrder(fn.front());
    SmallVector<sched::PlanStep> plan;
    plan.reserve(minPeakOrd.size());
    for (int64_t opIdx : minPeakOrd)
      plan.push_back({/*isDrop=*/false, opIdx});

    for (bool wide : wideCandidates(/*preferWide=*/false)) {
      bool pOver = false, pStall = false, pTextExhausted = false;
      auto s3 = runPlanLoop(module, revision, plan, wide, 0, opts.sramWords, pOver, pStall, pTextExhausted, lastErr,
                            kMaxSingleDenseRounds);
      if (succeeded(s3))
        return s3;
      s3Over |= pOver;
      s3Stall |= pStall;
    }
    if (s3Stall) {
      auto sg = runGapRecovery(/*preferWide=*/false,
                               [&](bool wide, int64_t gap, bool &gOver, bool &gStall, bool &gTextExhausted) {
        return runPlanLoop(module, revision, plan, wide, gap, opts.sramWords, gOver, gStall, gTextExhausted, lastErr,
                           kMaxGapDenseRounds);
      });
      if (succeeded(sg))
        return sg;
    }
  }

  // Stage 4: Mandatory finite-state pure recomputation (rematerialization) under explicit sramWords cap OR
  // physical Bank-1 overflow when sramWords == 0.
  if (!effects && (opts.sramWords > 0 || overflowed || s3Over)) {
    SmallVector<int64_t, 4> rematBudgets;
    if (opts.sramWords > 0) {
      rematBudgets.push_back(opts.sramWords);
    } else {
      int64_t b1PerSlice = std::max<int64_t>(1, int64_t(sched::geometry().TextBase - sched::geometry().ValueBase));
      int64_t wideB1 = 2LL * sched::geometry().Quads * b1PerSlice;
      int64_t narrowB1 = 2LL * sched::geometry().MapQuad * b1PerSlice;
      for (int64_t bCand : {wideB1, std::max<int64_t>(4, (wideB1 * 3) / 4), std::max<int64_t>(4, (wideB1 * 2) / 3),
                            narrowB1, std::max<int64_t>(4, narrowB1 / 2), int64_t(4)}) {
        if (bCand >= 4 && !llvm::is_contained(rematBudgets, bCand))
          rematBudgets.push_back(bCand);
      }
    }

    const int64_t rematSearchBudget = opts.searchBudget.value_or(opts.sramWords == 0 ? 4096 : 0);
    for (int64_t budget : rematBudgets) {
      std::vector<RematPlanStep> rematSteps;
      FeasibilityVerdict verdict = FeasibilityVerdict::PlanningUnresolved;
      std::optional<ImpossibilityCertificate> cert;
      std::string reason;
      SlotQuery slotQuery;
      if (!computeTileRematPlan(fn.front(), module, budget, rematSearchBudget, opts.mandatoryOnly, rematSteps,
                                verdict, cert, reason, nullptr, &slotQuery)) {
        if (opts.sramWords > 0) {
          if (verdict == FeasibilityVerdict::PhysicalImpossibility) {
            std::string certErr;
            if (!cert || !validateCertificate(*cert, false, certErr, &slotQuery))
              return module.emitError("PlanningUnresolved: remat impossibility certificate failed validation: ") << certErr;
            // For pure multi-output programs, a single-launch slot-model refusal does not prove
            // impossibility across legal output-sliced streaming launches (Stage 6).
            if (!effects && fn.front().back().getNumOperands() >= 2) {
              lastErr = "rematerialization within " + std::to_string(budget) + " words: " + cert->detail;
              continue;
            }
            return module.emitError("PhysicalImpossibility [")
                   << cert->kind << "]: " << cert->detail << " (sram-words=" << opts.sramWords
                   << ", one word per operation result)";
          }
          if (opts.searchBudget)
            return module.emitError("PlanningUnresolved: ") << reason;
        }
        lastErr = "rematerialization within " + std::to_string(budget) + " words: " + reason;
        continue;
      }
      SmallVector<sched::PlanStep> plan;
      plan.reserve(rematSteps.size());
      for (const RematPlanStep &st : rematSteps)
        plan.push_back({st.isDrop, st.target});

      // Prefer wide_banks for tight Bank-1 caps so immutable Bank-0 inputs avoid Bank-1 quad aliases.
      bool rStall = false;
      for (bool wide : wideCandidates(/*preferWide=*/true)) {
        bool pOver = false, pStall = false, pTextExhausted = false;
        auto s4 = runPlanLoop(module, revision, plan, wide, 0, opts.sramWords, pOver, pStall, pTextExhausted, lastErr,
                              kMaxSingleDenseRounds);
        if (succeeded(s4))
          return s4;
        rStall |= pStall;
      }
      if (rStall) {
        auto sg = runGapRecovery(/*preferWide=*/true,
                                 [&](bool wide, int64_t gap, bool &gOver, bool &gStall, bool &gTextExhausted) {
          return runPlanLoop(module, revision, plan, wide, gap, opts.sramWords, gOver, gStall, gTextExhausted, lastErr,
                             kMaxGapDenseRounds);
        });
        if (succeeded(sg))
          return sg;
      }
    }
  }

  // Stage 5: Continuation image replacement.
  auto s5 = partitionImages(module, revision, opts.imageLimit, policy, /*quietOnFail=*/!effects);
  if (succeeded(s5))
    return s5;

  // Stage 6: Output-sliced pure streaming fallback.
  if (!effects && fn.front().back().getNumOperands() >= 2)
    return scheduleStream(module, revision, opts, policy);

  return module.emitError("PlanningUnresolved: native joint feasibility search exhausted without valid schedule")
         << (lastErr.empty() ? "" : (": " + lastErr));
}

FailureOr<CausalQuery> readCausalSpec(ModuleOp module, StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return module.emitError("cannot read causal-spec file: ") << path;
  llvm::Expected<llvm::json::Value> parsed = llvm::json::parse((*buffer)->getBuffer());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return module.emitError("invalid causal-spec JSON in ") << path;
  }
  const llvm::json::Object *root = parsed->getAsObject();
  if (!root)
    return module.emitError("invalid causal-spec JSON object in ") << path;
  CausalQuery query;
  query.revealStep = root->getInteger("reveal_step").value_or(1);
  const auto integers = [](const llvm::json::Array *array, int64_t missing) {
    std::vector<int64_t> values;
    if (array)
      for (const llvm::json::Value &v : *array)
        values.push_back(v.getAsInteger().value_or(missing));
    return values;
  };
  if (auto *branches = root->getArray("branches")) {
    for (const llvm::json::Value &value : *branches) {
      auto *object = value.getAsObject();
      if (!object)
        return module.emitError("invalid causal-spec branch in ") << path;
      CausalBranch branch;
      branch.name = object->getString("name").value_or("").str();
      branch.offlineMasks = integers(object->getArray("offline_masks"), 0);
      branch.inputAvailableStep = integers(object->getArray("input_available_step"), 0);
      if (auto *actions = object->getArray("actions"))
        for (const llvm::json::Value &entry : *actions)
          if (auto *action = entry.getAsObject())
            branch.actions.push_back(
                {action->getInteger("step").value_or(0), integers(action->getArray("required_inputs"), -1)});
      query.branches.push_back(std::move(branch));
    }
  }
  return query;
}

// The two offline layouts this machine has. Causal domains name them by these numbers.
constexpr int64_t kNarrowLayout = 1, kWideLayout = 2;

bool usesLayout(DictionaryAttr record, int64_t layout) {
  if (auto launches = record.getAs<ArrayAttr>("launches"))
    return !launches.empty() && llvm::all_of(launches, [&](Attribute launch) {
      auto entry = dyn_cast<DictionaryAttr>(launch);
      return entry && usesLayout(entry, layout);
    });
  auto policy = record.getAs<StringAttr>("layout_policy");
  if (record.get("images"))
    return policy && policy.getValue() == (layout == kWideLayout ? "wide_banks" : "narrow_banks");
  return (policy && policy.getValue() == "wide_banks") == (layout == kWideLayout);
}

// Branches known before launch may need different layouts. Such a program gets one complete schedule per
// layout, and a table from branch to schedule. `tspc-sched --branch` emits the one that was revealed.
FailureOr<DictionaryAttr> schedule(ModuleOp module, int64_t revision, const ScheduleOptions &opts) {
  if (hasWindows(module)) {
    if (opts.imageLimit || opts.sramWords || opts.searchBudget || opts.mandatoryOnly ||
        !opts.topologyPath.empty() || !opts.causalSpecPath.empty() || gFetchFloor > 0)
      return module.emitError("resident schedule constraints cannot apply to external I/O");
    return scheduleWindows(module, revision);
  }
  if (opts.causalSpecPath.empty())
    return scheduleWithin(module, revision, opts, /*allowNarrow=*/true, /*allowWide=*/true);
  if (auto layout = module->getAttrOfType<DictionaryAttr>("tsp.layout");
      layout && (layout.get("num_chips") || layout.get("timing")))
    return module.emitError("PlanningUnresolved: causal-spec needs a single-chip program");
  auto query = readCausalSpec(module, opts.causalSpecPath);
  if (failed(query))
    return failure();
  CausalSolution solution = solveCausalStrategy(*query);
  if (solution.verdict == FeasibilityVerdict::PhysicalImpossibility) {
    std::string error;
    if (!solution.certificate || !validateCertificate(*solution.certificate, false, error, nullptr, &*query))
      return module.emitError("PlanningUnresolved: causal impossibility certificate invalid: ") << error;
    return module.emitError("PhysicalImpossibility [")
           << solution.certificate->kind << "]: " << solution.certificate->detail;
  }
  if (solution.verdict != FeasibilityVerdict::Feasible)
    return module.emitError("PlanningUnresolved: ") << solution.reason;
  std::string error;
  if (!verifyCausalStrategy(*query, solution, error))
    return module.emitError("PlanningUnresolved: causal strategy verification failed: ") << error;
  SmallVector<int64_t, 2> layouts;
  for (int64_t layout : solution.chosenOfflineLayouts) {
    if (layout != kNarrowLayout && layout != kWideLayout)
      return module.emitError("PlanningUnresolved: unknown offline layout ") << layout;
    if (!llvm::is_contained(layouts, layout))
      layouts.push_back(layout);
  }
  if (layouts.size() == 1)
    return scheduleWithin(module, revision, opts, layouts.front() == kNarrowLayout, layouts.front() == kWideLayout);

  Builder b(module);
  SmallVector<Attribute> variants, branches;
  int64_t pages = 0;
  for (int64_t layout : layouts) {
    auto record = scheduleWithin(module, revision, opts, layout == kNarrowLayout, layout == kWideLayout);
    if (failed(record))
      return failure();
    pages += (*record).getAs<IntegerAttr>("pages").getInt();
    variants.push_back(*record);
  }
  llvm::StringSet<> names;
  for (auto [branch, layout] : llvm::zip_equal(query->branches, solution.chosenOfflineLayouts)) {
    if (branch.name.empty() || !names.insert(branch.name).second)
      return module.emitError("PlanningUnresolved: branches with different layouts need distinct names");
    branches.push_back(b.getDictionaryAttr({
        b.getNamedAttr("name", b.getStringAttr(branch.name)),
        b.getNamedAttr("offline_masks", b.getDenseI64ArrayAttr(branch.offlineMasks)),
        b.getNamedAttr("layout", b.getI64IntegerAttr(layout)),
        b.getNamedAttr("variant", b.getI64IntegerAttr(llvm::find(layouts, layout) - layouts.begin())),
    }));
  }
  return b.getDictionaryAttr({
      b.getNamedAttr("format", b.getStringAttr("causal_dispatch")),
      b.getNamedAttr("branches", b.getArrayAttr(branches)),
      b.getNamedAttr("variants", b.getArrayAttr(variants)),
      b.getNamedAttr("pages", b.getI64IntegerAttr(pages)),
      b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
  });
}

struct SchedulePass final : PassWrapper<SchedulePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SchedulePass)
  SchedulePass() = default;
  SchedulePass(const SchedulePass &other) : PassWrapper(other) {}
  Option<int64_t> imageLimit{*this, "image-limit", llvm::cl::desc("maximum operations per static image, zero for automatic"),
                             llvm::cl::init(0)};
  Option<int64_t> sramWords{*this, "sram-words", llvm::cl::desc("transient Bank-1 value word cap for constrained feasibility, zero for full profile"),
                            llvm::cl::init(0)};
  static constexpr int64_t kDefaultBudget = std::numeric_limits<int64_t>::min();
  Option<int64_t> searchBudget{*this, "search-budget",
                               llvm::cl::desc("states each search may try, zero for unlimited (default: 128 placements "
                                              "of a multi-chip program)"),
                               llvm::cl::init(kDefaultBudget)};
  Option<bool> mandatoryOnly{*this, "mandatory-only", llvm::cl::desc("disable optional heuristics and verify mandatory fallback progress"),
                             llvm::cl::init(false)};
  Option<std::string> topology{*this, "topology", llvm::cl::desc("optional external topology JSON path"),
                               llvm::cl::init("")};
  Option<std::string> causalSpec{*this, "causal-spec", llvm::cl::desc("optional causal offline-layout JSON path"),
                                 llvm::cl::init("")};
  Option<int64_t> minFetchDensity{*this, "min-fetch-density",
                                  llvm::cl::desc("fewest extra fetch slots on every instruction queue, as a level of "
                                                 "the fetch density (each queue at most its own maximum), zero for none"),
                                  llvm::cl::init(0)};
  StringRef getArgument() const override { return "tsp-schedule"; }
  StringRef getDescription() const override { return "Freeze native dispatch, pages and SRAM bindings as IR-4"; }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto program = Program::read(module);
    if (failed(program))
      return signalPassFailure();
    if (program->level != Level::Tile || program->revision == std::numeric_limits<int64_t>::max()) {
      module.emitError("expected an IR-3 program with an available successor revision");
      return signalPassFailure();
    }
    const int64_t revision = program->revision + 1;
    ScheduleOptions opts{imageLimit, sramWords, std::nullopt, mandatoryOnly, topology, causalSpec};
    if (searchBudget != kDefaultBudget)
      opts.searchBudget = searchBudget;
    if (minFetchDensity < 0) {
      module.emitError("min-fetch-density must not be negative");
      return signalPassFailure();
    }
    FetchFloorScope floor(minFetchDensity);
    auto record = schedule(module, revision, opts);
    if (failed(record))
      return signalPassFailure();
    Builder b(module);
    if (minFetchDensity > 0) {
      // Programs of several images place their short images without a density, so the floor cannot hold there.
      if (!meetsFetchFloor(*record)) {
        module.emitError("min-fetch-density=")
            << int64_t(minFetchDensity) << " does not apply to this program: it needs a schedule of several images";
        return signalPassFailure();
      }
      NamedAttrList fields(*record);
      fields.set("min_fetch_density", b.getI64IntegerAttr(minFetchDensity));
      record = fields.getDictionary(module.getContext());
    }
    for (StringRef name : {"tsp.program", "tsp.graph", "tsp.layout"}) {
      NamedAttrList attrs(module->getAttrOfType<DictionaryAttr>(name));
      if (name == "tsp.program")
        attrs.set("level", b.getI64IntegerAttr(int64_t(Level::Scheduled)));
      attrs.set("revision", b.getI64IntegerAttr(revision));
      module->setAttr(name, b.getDictionaryAttr(attrs));
    }
    module->setAttr("tsp.schedule", *record);
  }
};

bool matchBinding(Attribute attr, int64_t slot, const sched::Home &home) {
  auto arr = dyn_cast<DenseI64ArrayAttr>(attr);
  if (!arr)
    return false;
  ArrayRef<int64_t> vals = arr.asArrayRef();
  if (vals.size() != 2 + home.slices.size() || vals[0] != slot || vals[1] != home.addr)
    return false;
  for (size_t i = 0; i < home.slices.size(); ++i)
    if (vals[2 + i] != home.slices[i])
      return false;
  return true;
}

bool matchRetained(Attribute attr, const sched::Retained &live) {
  auto arr = dyn_cast_or_null<ArrayAttr>(attr);
  if (!arr || arr.size() != live.size())
    return false;
  size_t idx = 0;
  for (const auto &[id, home] : live)
    if (!matchBinding(arr[idx++], id, home))
      return false;
  return true;
}

bool matchArgs(Attribute attr, const sched::Scheduler &scheduler) {
  auto arr = dyn_cast_or_null<ArrayAttr>(attr);
  if (!arr || arr.size() != scheduler.args.size())
    return false;
  size_t idx = 0;
  for (const auto &[slot, home] : scheduler.args) {
    if (!home || !matchBinding(arr[idx++], slot, *home))
      return false;
  }
  return true;
}

bool matchResults(Attribute attr, const sched::Scheduler &scheduler) {
  auto arr = dyn_cast_or_null<ArrayAttr>(attr);
  if (!arr || arr.size() != scheduler.results.size())
    return false;
  for (size_t idx = 0; idx < scheduler.results.size(); ++idx)
    if (!matchBinding(arr[idx], int64_t(idx), scheduler.results[idx]))
      return false;
  return true;
}

bool matchFragments(Attribute attr, ArrayRef<sched::Pager::PageFragment> frags, StringAttr kLoad,
                    StringAttr kSymbol) {
  auto arr = dyn_cast_or_null<ArrayAttr>(attr);
  if (!arr || arr.size() != frags.size())
    return false;
  for (size_t i = 0; i < frags.size(); ++i) {
    auto d = dyn_cast<DictionaryAttr>(arr[i]);
    if (!d || d.size() != 2)
      return false;
    auto locAttr = dyn_cast_or_null<DenseI64ArrayAttr>(d.get(kLoad));
    auto symAttr = dyn_cast_or_null<StringAttr>(d.get(kSymbol));
    if (!locAttr || !symAttr || symAttr.getValue() != frags[i].symbol)
      return false;
    ArrayRef<int64_t> v = locAttr.asArrayRef();
    const auto &p = frags[i];
    if (v.size() != 6 || v[0] != p.queue || v[1] != p.block || v[2] != p.cycle ||
        v[3] != p.slice || v[4] != p.addr || v[5] != p.words)
      return false;
  }
  return true;
}

struct StreamFieldKeys {
  StringAttr revision, arguments, results, reuseValues, instructions, fetchDensity, pageFragments, pages;
  StringAttr layoutPolicy, fetchGap, sramWords, executionPlan;
  StringAttr load, symbol;

  explicit StreamFieldKeys(Builder &b)
      : revision(b.getStringAttr("revision")), arguments(b.getStringAttr("arguments")),
        results(b.getStringAttr("results")), reuseValues(b.getStringAttr("reuse_values")),
        instructions(b.getStringAttr("instructions")), fetchDensity(b.getStringAttr("fetch_density")),
        pageFragments(b.getStringAttr("page_fragments")), pages(b.getStringAttr("pages")),
        layoutPolicy(b.getStringAttr("layout_policy")),
        fetchGap(b.getStringAttr("fetch_gap")), sramWords(b.getStringAttr("sram_words")),
        executionPlan(b.getStringAttr("execution_plan")), load(b.getStringAttr("load")),
        symbol(b.getStringAttr("symbol")) {}
};

struct ReplayConfig {
  bool wideBanks = false;
  int64_t fetchGap = 0;
  int64_t sramWords = 0;
  bool reuse = true;
  bool chain = false;
  SmallVector<int64_t> density;
  SmallVector<sched::PlanStep> planSteps;
};

bool parseReplayConfig(DictionaryAttr actual, int64_t revision, ReplayConfig &cfg, std::string &err) {
  auto revAttr = actual.getAs<IntegerAttr>("revision");
  if (!revAttr || revAttr.getInt() != revision) {
    err = "inconsistent schedule revision";
    return false;
  }

  cfg.wideBanks = false;
  if (auto lp = actual.getAs<StringAttr>("layout_policy")) {
    if (lp.getValue() != "wide_banks") {
      err = "unknown schedule layout_policy";
      return false;
    }
    cfg.wideBanks = true;
  } else if (actual.get("layout_policy")) {
    err = "invalid schedule layout_policy";
    return false;
  }

  cfg.fetchGap = 0;
  if (auto fg = actual.getAs<IntegerAttr>("fetch_gap")) {
    if (fg.getInt() <= 0) {
      err = "invalid schedule fetch_gap";
      return false;
    }
    cfg.fetchGap = fg.getInt();
  } else if (actual.get("fetch_gap")) {
    err = "invalid schedule fetch_gap";
    return false;
  }

  cfg.sramWords = 0;
  if (auto sw = actual.getAs<IntegerAttr>("sram_words")) {
    if (sw.getInt() <= 0 || sw.getInt() > std::numeric_limits<int>::max()) {
      err = "invalid schedule sram_words";
      return false;
    }
    cfg.sramWords = sw.getInt();
  } else if (actual.get("sram_words")) {
    err = "invalid schedule sram_words";
    return false;
  }

  auto ch = actual.getAs<BoolAttr>("chain");
  if (actual.get("chain") && (!ch || !ch.getValue())) {
    err = "invalid schedule chain";
    return false;
  }
  cfg.chain = bool(ch);

  if (auto rv = actual.getAs<BoolAttr>("reuse_values")) {
    cfg.reuse = rv.getValue();
  } else {
    err = "missing schedule reuse_values";
    return false;
  }

  if (auto fd = actual.getAs<DenseI64ArrayAttr>("fetch_density")) {
    cfg.density.assign(fd.asArrayRef().begin(), fd.asArrayRef().end());
  } else {
    err = "missing schedule fetch_density";
    return false;
  }

  cfg.planSteps.clear();
  if (auto epAttr = actual.get("execution_plan")) {
    auto ep = dyn_cast<DenseI64ArrayAttr>(epAttr);
    if (!ep || ep.empty()) {
      err = "invalid execution_plan attribute";
      return false;
    }
    for (int64_t code : ep.asArrayRef())
      cfg.planSteps.push_back(code < 0 ? sched::PlanStep{true, -(code + 1)} : sched::PlanStep{false, code});
  }
  return true;
}

bool matchSingleScheduleFields(DictionaryAttr actual, int64_t revision, const sched::Scheduler &scheduler,
                               const sched::Pager &pager, ArrayRef<int64_t> density, const LaunchOptions &extra,
                               const StreamFieldKeys &k, bool ignoreConeKeys, std::string &err) {
  auto revAttr = dyn_cast_or_null<IntegerAttr>(actual.get(k.revision));
  if (!revAttr || !revAttr.getType().isSignlessInteger(64) || revAttr.getInt() != revision) {
    err = "inconsistent schedule revision";
    return false;
  }
  for (const auto &[slot, home] : scheduler.args) {
    (void)slot;
    if (!home) {
      err = "missing vector argument home";
      return false;
    }
  }
  if (!matchArgs(actual.get(k.arguments), scheduler)) {
    err = "inconsistent schedule arguments";
    return false;
  }
  if (!matchResults(actual.get(k.results), scheduler)) {
    err = "inconsistent schedule results";
    return false;
  }
  auto reuseAttr = dyn_cast_or_null<BoolAttr>(actual.get(k.reuseValues));
  if (!reuseAttr || reuseAttr.getValue() != scheduler.reuse) {
    err = "inconsistent schedule reuse_values";
    return false;
  }
  if (!matchCode(actual.get(k.instructions), scheduler, pager)) {
    err = "inconsistent schedule instructions";
    return false;
  }
  auto fdAttr = dyn_cast_or_null<DenseI64ArrayAttr>(actual.get(k.fetchDensity));
  if (!fdAttr || fdAttr.asArrayRef() != density) {
    err = "inconsistent schedule fetch_density";
    return false;
  }
  if (!matchFragments(actual.get(k.pageFragments), pager.pageFragments(), k.load, k.symbol)) {
    err = "inconsistent schedule page_fragments";
    return false;
  }
  auto pagesAttr = dyn_cast_or_null<IntegerAttr>(actual.get(k.pages));
  if (!pagesAttr || !pagesAttr.getType().isSignlessInteger(64) || pagesAttr.getInt() != pager.blocks()) {
    err = "inconsistent schedule pages";
    return false;
  }
  size_t expectedSize = 8 + (ignoreConeKeys ? 3 : 0);
  if (extra.wideBanks) {
    auto lp = dyn_cast_or_null<StringAttr>(actual.get(k.layoutPolicy));
    if (!lp || lp.getValue() != "wide_banks") {
      err = "inconsistent schedule layout_policy";
      return false;
    }
    ++expectedSize;
  }
  if (extra.fetchGap > 0) {
    auto fg = dyn_cast_or_null<IntegerAttr>(actual.get(k.fetchGap));
    if (!fg || !fg.getType().isSignlessInteger(64) || fg.getInt() != extra.fetchGap) {
      err = "inconsistent schedule fetch_gap";
      return false;
    }
    ++expectedSize;
  }
  if (extra.sramWords > 0) {
    auto sw = dyn_cast_or_null<IntegerAttr>(actual.get(k.sramWords));
    if (!sw || !sw.getType().isSignlessInteger(64) || sw.getInt() != extra.sramWords) {
      err = "inconsistent schedule sram_words";
      return false;
    }
    ++expectedSize;
  }
  expectedSize += extra.chain;
  if (!extra.plan.empty()) {
    auto ep = dyn_cast_or_null<DenseI64ArrayAttr>(actual.get(k.executionPlan));
    if (!ep || ep.size() != extra.plan.size()) {
      err = "inconsistent schedule execution_plan";
      return false;
    }
    ArrayRef<int64_t> codes = ep.asArrayRef();
    for (size_t i = 0; i < extra.plan.size(); ++i) {
      int64_t expectedCode = extra.plan[i].isDrop ? -(extra.plan[i].target + 1) : extra.plan[i].target;
      if (codes[i] != expectedCode) {
        err = "inconsistent schedule execution_plan";
        return false;
      }
    }
    ++expectedSize;
  }
  if (actual.size() != expectedSize) {
    err = "unknown schedule fields";
    return false;
  }
  return true;
}

bool replayAndMatchSlice(ModuleOp sliceMod, DictionaryAttr entry, int64_t revision, const ReplayConfig &cfg,
                         const StreamFieldKeys &k, bool ignoreConeKeys, std::string &err) {
  const int64_t maxRounds = cfg.fetchGap > 0 ? kMaxGapDenseRounds : kMaxSingleDenseRounds;
  std::unique_ptr<sched::Scheduler> scheduler;
  std::unique_ptr<sched::Pager> pager;
  SmallVector<int64_t> canonicalDensity;
  bool over = false, stalled = false, textExhausted = false;
  std::string replayErr;
  bool ok = cfg.planSteps.empty()
                ? runConfiguredRaw(sliceMod, cfg.wideBanks, cfg.fetchGap, cfg.sramWords, maxRounds, scheduler, pager,
                                   canonicalDensity, over, stalled, textExhausted, replayErr, cfg.chain)
                : runPlanRaw(sliceMod, cfg.planSteps, cfg.wideBanks, cfg.fetchGap, cfg.sramWords, maxRounds, scheduler,
                             pager, canonicalDensity, over, stalled, textExhausted, replayErr, cfg.chain);
  if (!ok) {
    err = replayErr.empty() ? "cannot replay schedule" : ("cannot replay schedule: " + replayErr);
    return false;
  }
  LaunchOptions extra{cfg.wideBanks, cfg.fetchGap, cfg.sramWords, cfg.planSteps, cfg.chain};
  return matchSingleScheduleFields(entry, revision, *scheduler, *pager, canonicalDensity, extra, k, ignoreConeKeys,
                                   err);
}

LogicalResult verifyReplaySingle(ModuleOp module, DictionaryAttr actual, int64_t revision) {
  ReplayConfig cfg;
  std::string err;
  if (!parseReplayConfig(actual, revision, cfg, err))
    return module.emitError(err);

  Builder b(module);
  StreamFieldKeys keys(b);
  if (!replayAndMatchSlice(module, actual, revision, cfg, keys, /*ignoreConeKeys=*/false, err))
    return module.emitError(err);
  return success();
}

LogicalResult verifyPartitionedImages(ModuleOp module, DictionaryAttr actual, int64_t revision, int64_t limit) {
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  if (!fn || fn.empty() || limit < 0)
    return module.emitError("missing tile function or invalid image limit");
  auto actualImages = actual.getAs<ArrayAttr>("images");
  if (!actualImages)
    return module.emitError("inconsistent schedule images");

  size_t n = actualImages.size();
  if (n == 0)
    return module.emitError("expected a nonempty continuation");

  Builder b(module);
  StringAttr kArguments = b.getStringAttr("arguments");
  StringAttr kBeginOp = b.getStringAttr("begin_op");
  StringAttr kEndOp = b.getStringAttr("end_op");
  StringAttr kFetchDensity = b.getStringAttr("fetch_density");
  StringAttr kImageLimit = b.getStringAttr("image_limit");
  StringAttr kInstructions = b.getStringAttr("instructions");
  StringAttr kLiveIn = b.getStringAttr("live_in");
  StringAttr kLiveOut = b.getStringAttr("live_out");
  StringAttr kLoad = b.getStringAttr("load");
  StringAttr kPageFragments = b.getStringAttr("page_fragments");
  StringAttr kPages = b.getStringAttr("pages");
  StringAttr kResults = b.getStringAttr("results");
  StringAttr kReuseValues = b.getStringAttr("reuse_values");
  StringAttr kRevision = b.getStringAttr("revision");
  StringAttr kSymbol = b.getStringAttr("symbol");

  IntegerAttr revAttr = b.getI64IntegerAttr(revision);

  bool demandArgs = false;
  if (auto da = actual.getAs<BoolAttr>("demand_args")) {
    if (!da.getValue())
      return module.emitError("invalid schedule demand_args");
    demandArgs = true;
  } else if (actual.get("demand_args")) {
    return module.emitError("invalid schedule demand_args");
  }
  SmallVector<int64_t> opOrder;
  if (auto oo = actual.getAs<DenseI64ArrayAttr>("op_order")) {
    if (oo.empty())
      return module.emitError("invalid schedule op_order");
    opOrder.assign(oo.asArrayRef().begin(), oo.asArrayRef().end());
  } else if (actual.get("op_order")) {
    return module.emitError("invalid schedule op_order");
  }
  sched::ImagePolicy policy;
  if (!sched::parseImagePolicy(actual, policy))
    return module.emitError("invalid schedule sram_words or layout_policy");
  const bool grow = policy.chain && !demandArgs;
  size_t expectedTopSize = 6 + (demandArgs ? 1 : 0) + (!opOrder.empty() ? 1 : 0) + (policy.sramWords > 0 ? 1 : 0) +
                           (policy.wide ? 1 : 0) + (policy.chain ? 1 : 0);
  if (actual.size() != expectedTopSize)
    return module.emitError("unknown schedule fields");
  if (actual.get(kRevision) != revAttr)
    return module.emitError("inconsistent schedule revision");
  if (actual.get(kImageLimit) != b.getI64IntegerAttr(limit))
    return module.emitError("inconsistent schedule image_limit");
  auto totalPagesAttr = dyn_cast_or_null<IntegerAttr>(actual.get(kPages));
  if (!totalPagesAttr || !totalPagesAttr.getType().isSignlessInteger(64))
    return module.emitError("inconsistent schedule pages");

  sched::ImageWalk walk(module, fn.front(), demandArgs, opOrder, policy);
  if (walk.size() == 0)
    return module.emitError("inconsistent schedule images");
  int64_t target = imageTarget(limit, demandArgs);
  int64_t expectedBegin = 0, sumPages = 0;
  ArrayAttr prevLiveOut = b.getArrayAttr({});
  std::vector<sched::Retained> liveIns(n);
  std::vector<int64_t> begins(n), lengths(n);
  Attribute firstArgs, lastResults;

  for (size_t ordinal = 0; ordinal < n; ++ordinal) {
    auto entry = dyn_cast<DictionaryAttr>(actualImages[ordinal]);
    if (!entry || entry.size() != 12)
      return module.emitError("inconsistent schedule images");
    auto density = dyn_cast_or_null<DenseI64ArrayAttr>(entry.get(kFetchDensity));
    if (entry.get(kRevision) != revAttr || !density ||
        (!density.empty() && (!grow || density.size() != sched::numQueues())))
      return module.emitError("inconsistent schedule images");
    for (auto [q, level] : llvm::enumerate(density.asArrayRef()))
      if (level < 0 || level > sched::Resources::maxDenseFor(int(q)))
        return module.emitError("inconsistent schedule fetch_density");
    auto bAttr = dyn_cast_or_null<IntegerAttr>(entry.get(kBeginOp));
    auto eAttr = dyn_cast_or_null<IntegerAttr>(entry.get(kEndOp));
    auto pAttr = dyn_cast_or_null<IntegerAttr>(entry.get(kPages));
    auto liveInAttr = dyn_cast_or_null<ArrayAttr>(entry.get(kLiveIn));
    auto liveOutAttr = dyn_cast_or_null<ArrayAttr>(entry.get(kLiveOut));
    if (!bAttr || !bAttr.getType().isSignlessInteger(64) || bAttr.getInt() != expectedBegin ||
        !eAttr || !eAttr.getType().isSignlessInteger(64) ||
        !pAttr || !pAttr.getType().isSignlessInteger(64) || !liveInAttr || !liveOutAttr ||
        liveInAttr != prevLiveOut || !sched::parseRetained(liveInAttr, walk, liveIns[ordinal]))
      return module.emitError("inconsistent schedule images");
    int64_t len = eAttr.getInt() - expectedBegin;
    if (len < 1 || len > walk.size() - expectedBegin || (len > target && !grow && (limit || ordinal + 1 != n)))
      return module.emitError("inconsistent schedule images");
    begins[ordinal] = expectedBegin;
    lengths[ordinal] = len;
    expectedBegin += len;
    sumPages += pAttr.getInt();
    prevLiveOut = liveOutAttr;
    if (ordinal == 0)
      firstArgs = entry.get(kArguments);
    if (ordinal + 1 == n)
      lastResults = entry.get(kResults);
  }
  if (expectedBegin != walk.size())
    return module.emitError("inconsistent schedule images");
  if (sumPages != totalPagesAttr.getInt())
    return module.emitError("inconsistent schedule pages");
  if (demandArgs) {
    auto topArgs = dyn_cast_or_null<ArrayAttr>(actual.get(kArguments));
    if (!topArgs || !topArgs.empty())
      return module.emitError("inconsistent schedule arguments");
  } else if (actual.get(kArguments) != firstArgs) {
    return module.emitError("inconsistent schedule arguments");
  }
  if (actual.get(kResults) != lastResults)
    return module.emitError("inconsistent schedule results");

  std::atomic<bool> failed{false};
  auto checkOrdinal = [&](size_t ordinal) -> bool {
    auto entry = cast<DictionaryAttr>(actualImages[ordinal]);
    auto density = cast<DenseI64ArrayAttr>(entry.get(kFetchDensity)).asArrayRef();
    PlacedImage image;
    std::string error;
    if (!grow) { // The longest interval that halving finds
      int64_t longest = std::min(target, walk.size() - begins[ordinal]);
      while (longest > lengths[ordinal] &&
             !placeImage(walk, begins[ordinal], begins[ordinal] + longest, liveIns[ordinal], {}, image, error))
        longest /= 2;
      // The last image also takes the operations after it that place no instructions.
      if (longest != lengths[ordinal]) {
        if (ordinal + 1 != n || longest > lengths[ordinal] ||
            begins[ordinal] + lengths[ordinal] != walk.size() || (limit && lengths[ordinal] > target) ||
            !placeImage(walk, begins[ordinal], begins[ordinal] + longest, liveIns[ordinal], {}, image, error) ||
            !endsFree(walk, begins[ordinal], begins[ordinal] + longest, image.next))
          return false;
      }
    }
    if (!placeImage(walk, begins[ordinal], begins[ordinal] + lengths[ordinal], liveIns[ordinal], density, image, error))
      return false;
    const sched::Scheduler &scheduler = *image.scheduler;
    const sched::Pager &pager = *image.pager;
    auto reuseAttr = dyn_cast_or_null<BoolAttr>(entry.get(kReuseValues));
    auto pagesAttr = cast<IntegerAttr>(entry.get(kPages));
    if (!reuseAttr || reuseAttr.getValue() != scheduler.reuse || pagesAttr.getInt() != pager.blocks() ||
        !matchArgs(entry.get(kArguments), scheduler) || !matchResults(entry.get(kResults), scheduler) ||
        !matchRetained(entry.get(kLiveOut), image.next) ||
        !matchFragments(entry.get(kPageFragments), pager.pageFragments(), kLoad, kSymbol))
      return false;
    return matchCode(entry.get(kInstructions), scheduler, pager);
  };

  sched::parallelFor(n, n < 8 ? 1 : 4, [&](size_t ordinal) {
    if (!failed.load(std::memory_order_relaxed) && !checkOrdinal(ordinal))
      failed.store(true, std::memory_order_relaxed);
  });
  if (failed.load(std::memory_order_relaxed))
    return module.emitError("inconsistent schedule images");
  return success();
}

LogicalResult verifyStream(ModuleOp module, DictionaryAttr actual, int64_t revision) {
  if (hasTileEffects(module))
    return module.emitError("cannot stream effectful or stateful program");
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  if (!fn || fn.empty())
    return module.emitError("missing tile function");
  auto fmt = actual.getAs<StringAttr>("format");
  auto rev = actual.getAs<IntegerAttr>("revision");
  auto totalPagesAttr = actual.getAs<IntegerAttr>("pages");
  auto launches = actual.getAs<ArrayAttr>("launches");
  int64_t headerImageLimit = 0;
  if (Attribute limField = actual.get("image_limit")) {
    auto limAttr = dyn_cast<IntegerAttr>(limField);
    if (!limAttr || !limAttr.getType().isSignlessInteger(64) || limAttr.getInt() <= 0)
      return module.emitError("invalid stream schedule image_limit");
    headerImageLimit = limAttr.getInt();
  }
  const size_t expectedTopSize = headerImageLimit > 0 ? 5 : 4;
  if (!fmt || fmt.getValue() != "stream" || !rev || rev.getInt() != revision ||
      !totalPagesAttr || !launches || launches.empty() || actual.size() != expectedTopSize)
    return module.emitError("inconsistent stream schedule header");

  FastCone fc(module);
  const int64_t numArgs = int64_t(fc.body.getNumArguments());
  const int64_t numResults = int64_t(fc.ret.getNumOperands());
  std::vector<bool> seenResult(size_t(numResults), false);
  int64_t sumPages = 0;
  std::optional<int64_t> expectedSramWords;

  struct VerifyLaunch {
    DictionaryAttr entry;
    DictionaryAttr cleanEntry;
    bool isPartitioned = false;
    SmallVector<int64_t> argIdx, opIdx, resIdx;
    ReplayConfig cfg;
  };
  std::vector<VerifyLaunch> jobs;
  jobs.reserve(launches.size());

  for (Attribute raw : launches) {
    auto entry = dyn_cast<DictionaryAttr>(raw);
    if (!entry)
      return module.emitError("invalid stream launch entry");
    auto argIdxAttr = entry.getAs<DenseI64ArrayAttr>("arg_indices");
    auto opIdxAttr = entry.getAs<DenseI64ArrayAttr>("op_indices");
    auto resIdxAttr = entry.getAs<DenseI64ArrayAttr>("result_indices");
    auto lPages = entry.getAs<IntegerAttr>("pages");
    if (!argIdxAttr || !opIdxAttr || !resIdxAttr || !lPages || resIdxAttr.empty())
      return module.emitError("missing stream launch cone bindings");

    for (int64_t a : argIdxAttr.asArrayRef()) {
      if (a < 0 || a >= numArgs)
        return module.emitError("invalid stream argument index");
    }
    for (int64_t r : resIdxAttr.asArrayRef()) {
      if (r < 0 || r >= numResults || seenResult[size_t(r)])
        return module.emitError("inconsistent stream result coverage");
      seenResult[size_t(r)] = true;
    }

    VerifyLaunch job;
    job.entry = entry;
    job.resIdx.assign(resIdxAttr.asArrayRef().begin(), resIdxAttr.asArrayRef().end());
    int64_t coneBytes = 0;
    fc.query(resIdxAttr.asArrayRef(), job.argIdx, job.opIdx, coneBytes);
    if (argIdxAttr.asArrayRef() != ArrayRef<int64_t>(job.argIdx) ||
        opIdxAttr.asArrayRef() != ArrayRef<int64_t>(job.opIdx))
      return module.emitError("inconsistent stream closed backward cone");

    if (entry.get("images")) {
      if (headerImageLimit <= 0)
        return module.emitError("nested stream images require top-level image_limit");
      auto lLim = entry.getAs<IntegerAttr>("image_limit");
      if (!lLim || !lLim.getType().isSignlessInteger(64) || lLim.getInt() != headerImageLimit)
        return module.emitError("inconsistent stream launch image_limit");
      sched::ImagePolicy lp;
      if (!sched::parseImagePolicy(entry, lp))
        return module.emitError("invalid stream launch sram_words or layout_policy");
      if (expectedSramWords && *expectedSramWords != lp.sramWords)
        return module.emitError("inconsistent stream launch sram_words");
      expectedSramWords = lp.sramWords;
      NamedAttrList stripped(entry);
      stripped.erase("arg_indices");
      stripped.erase("op_indices");
      stripped.erase("result_indices");
      job.cleanEntry = stripped.getDictionary(module.getContext());
      job.isPartitioned = true;
    } else {
      if (headerImageLimit > 0 && int64_t(job.opIdx.size()) > headerImageLimit)
        return module.emitError("stream launch exceeds image_limit");
      std::string cfgErr;
      if (!parseReplayConfig(entry, revision, job.cfg, cfgErr))
        return module.emitError(cfgErr);
      if (expectedSramWords && *expectedSramWords != job.cfg.sramWords)
        return module.emitError("inconsistent stream launch sram_words");
      expectedSramWords = job.cfg.sramWords;
    }

    sumPages += lPages.getInt();
    jobs.push_back(std::move(job));
  }

  for (bool covered : seenResult)
    if (!covered)
      return module.emitError("inconsistent stream result coverage");
  if (sumPages != totalPagesAttr.getInt())
    return module.emitError("inconsistent stream pages");

  Builder b(module);
  StreamFieldKeys keys(b);
  constexpr size_t BatchLimit = 64;
  for (size_t base = 0; base < jobs.size(); base += BatchLimit) {
    size_t count = std::min(BatchLimit, jobs.size() - base);
    SmallVector<OwningOpRef<ModuleOp>> sliceMods;
    sliceMods.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const VerifyLaunch &j = jobs[base + i];
      sliceMods.push_back(buildStreamSliceModule(fc.module, j.argIdx, j.opIdx, j.resIdx, fc.ops));
    }
    std::vector<std::string> errors(count);
    std::atomic<bool> anyFailed{false};
    sched::parallelFor(count, count <= 2 ? 1 : 12, [&](size_t i) {
      if (anyFailed.load(std::memory_order_relaxed))
        return;
      const VerifyLaunch &j = jobs[base + i];
      if (j.isPartitioned) {
        if (failed(verifyPartitionedImages(*sliceMods[i], j.cleanEntry, revision, headerImageLimit))) {
          errors[i] = "inconsistent partitioned stream launch";
          anyFailed.store(true, std::memory_order_relaxed);
        }
        return;
      }
      if (!replayAndMatchSlice(*sliceMods[i], j.entry, revision, j.cfg, keys,
                               /*ignoreConeKeys=*/true, errors[i]))
        anyFailed.store(true, std::memory_order_relaxed);
    });
    if (anyFailed.load(std::memory_order_relaxed)) {
      for (const std::string &error : errors)
        if (!error.empty())
          return module.emitError(error);
      return module.emitError("inconsistent stream schedule");
    }
  }
  return success();
}

DenseSet<StringRef> stateTableNames(ModuleOp module) {
  DenseSet<StringRef> state;
  for (auto r : module.getOps<tile::ResidentOp>())
    if (r.getRole() == "state")
      state.insert(r.getSymName());
  return state;
}

bool isRematTileOp(Operation *op, const DenseSet<StringRef> &state) {
  if (isa<arith::ConstantOp>(op))
    return true;
  if (auto l = dyn_cast<tile::LoadOp>(op))
    return !state.contains(l.getTable());
  return false;
}

LogicalResult parseSystemLayout(ModuleOp module, DictionaryAttr layout, SmallVectorImpl<int> &validChips,
                                std::vector<int> &outputChips, DenseMap<int64_t, int64_t> &hardPins,
                                int64_t &numChips) {
  auto ncAttr = layout.getAs<IntegerAttr>("num_chips");
  auto outChipsAttr = layout.getAs<DenseI64ArrayAttr>("output_chips");
  if (!ncAttr || !outChipsAttr)
    return module.emitError("distributed physical layout missing num_chips or output_chips");
  numChips = ncAttr.getInt();
  if (numChips <= 0 || numChips > 4096)
    return module.emitError("invalid distributed num_chips");
  outputChips.clear();
  for (int64_t oc : outChipsAttr.asArrayRef()) {
    if (oc < 0 || oc >= numChips)
      return module.emitError("invalid output chip id in tsp.layout");
    outputChips.push_back(int(oc));
  }
  validChips.clear();
  DenseSet<int> seen;
  if (auto bindAttr = layout.getAs<DenseI64ArrayAttr>("binding")) {
    for (int64_t c : bindAttr.asArrayRef())
      if (c >= 0 && seen.insert(int(c)).second)
        validChips.push_back(int(c));
  }
  if (validChips.empty()) {
    for (int c = 0; c < int(numChips); ++c)
      validChips.push_back(c);
  }
  llvm::sort(validChips);
  hardPins.clear();
  if (auto pinsAttr = layout.getAs<ArrayAttr>("pins")) {
    for (Attribute raw : pinsAttr) {
      auto pair = dyn_cast<DenseI64ArrayAttr>(raw);
      if (!pair || pair.size() != 2)
        return module.emitError("invalid pin descriptor in tsp.layout");
      hardPins[pair[0]] = pair[1];
    }
  }
  return success();
}

int64_t computeSystemScheduleEndAndHops(const sched::System &sys, int64_t &hopsOut) {
  int64_t schedEnd = 0;
  for (const auto &ch : sys.chips)
    schedEnd = std::max<int64_t>(schedEnd, ch->prog.last() + 1);
  hopsOut = 0;
  for (const auto &t : sys.transfers)
    hopsOut += int64_t(t.planes) * int64_t(t.hops);
  return schedEnd;
}

bool runSystemWithAssignmentAndPage(ModuleOp module, const std::vector<int> &assignment,
                                    const std::vector<int> &outputChips, int64_t numChips, int64_t sramWords,
                                    bool reuse, bool chain, const std::optional<sched::Topology> &extTopo,
                                    std::unique_ptr<sched::System> &sysOut,
                                    std::vector<std::unique_ptr<sched::Pager>> &pagersOut,
                                    SmallVector<SmallVector<int64_t>> &finalDensityOut,
                                    SmallVector<int64_t> &finalPaceOut, int64_t &finalGapOut,
                                    int &overflowChipOut, bool &tooLarge, std::string &errorOut) {
  overflowChipOut = -1;
  tooLarge = false;
  // First slow down only the chips whose text does not arrive in time. A gap runs one operation at a time on all chips.
  struct Step {
    int64_t pace, gap;
  };
  std::map<int, std::vector<uint8_t>> denseMap;
  SmallVector<SmallVector<int64_t>> curDensity;
  std::map<int, int> paces;
  std::vector<int> late;
  bool full = false; // text does not fit the memory of a chip, which no pace changes
  for (auto [pace, gap] : std::initializer_list<Step>{{0, 0}, {2, 0}, {3, 0}, {4, 0}, {6, 0}, {8, 0}, {12, 0}, {16, 0},
                                                      {24, 0}, {32, 0}, {0, 64}, {0, 128}, {0, 256}, {0, 512}}) {
    if (full && !gap)
      continue;
    if (gap) {
      paces.clear();
      denseMap.clear();
      curDensity.clear();
    }
    for (int c : late) {
      if (pace)
        paces[c] = int(pace);
      denseMap.erase(c);
      if (gFetchFloor > 0)
        denseMap[c] = floorBytes();
      if (!curDensity.empty())
        curDensity[size_t(c)] = floorDensity();
    }
    constexpr int kMaxDenseRounds = 24, kPatience = 4;
    size_t fewest = SIZE_MAX;
    int idle = 0;
    for (int round = 0; round <= kMaxDenseRounds; ++round) {
      auto sys = std::make_unique<sched::System>();
      sched::PlaceOptions popt;
      popt.reuse = reuse;
      popt.chain = chain;
      int checkedWords = 0, checkedGap = 0;
      if (!checkedIntCap(sramWords, checkedWords) || !checkedIntCap(gap, checkedGap)) {
        errorOut = "schedule sram_words or fetch_gap exceeds supported 32-bit range";
        return false;
      }
      popt.valueWordCap = checkedWords;
      popt.minChips = int(numChips);
      popt.chipOverride = assignment;
      popt.outputChips = outputChips;
      if (gFetchFloor > 0)
        for (int c = 0; c < int(numChips); ++c)
          denseMap.try_emplace(c, floorBytes());
      popt.dense = denseMap;
      popt.fetchPace = paces;
      popt.fetchGap = checkedGap;
      if (extTopo)
        popt.topology = *extTopo;
      if (!sys->run(module, "tile", popt)) {
        overflowChipOut = sys->overflowChip;
        errorOut = sys->error;
        if (overflowChipOut < 0) {
          for (size_t k = 0; k < sys->chips.size(); ++k)
            if (sys->chips[k]->alloc.overflow) {
              overflowChipOut = int(k);
              break;
            }
        }
        if (overflowChipOut >= 0)
          return false;
        break;
      }
      const size_t K = sys->chips.size();
      if (curDensity.size() != K)
        curDensity.assign(K, floorDensity());
      std::vector<std::unique_ptr<sched::Pager>> pagers(K);
      std::vector<std::string> pageErrs(K);
      size_t failures = 0;
      late.clear();
      for (size_t c = 0; c < K; ++c) {
        pagers[c] = std::make_unique<sched::Pager>(*sys->chips[c]);
        // Every queue that lacks fetches gets more in one round.
        if (!pagers[c]->plan(pageErrs[c], /*all=*/true))
          late.push_back(int(c)), failures += std::max<size_t>(1, pagers[c]->failedQueues.size());
      }
      if (!late.empty()) {
        long needed = 0;
        for (const auto &pager : pagers)
          needed += pager->textNeeded();
        const long room = long(K) * sched::Pager::textCapacity();
        if (needed > room) {
          tooLarge = true;
          errorOut = "program memory: the instructions need " + std::to_string(needed) + " text blocks, and " + std::to_string(K) +
                     " chips hold at most " + std::to_string(room) + ": use more chips or a smaller program per chip";
          return false;
        }
      }
      auto exhausted = [&](int c) { return pagers[size_t(c)]->chipTextExhausted; };
      full = llvm::any_of(late, exhausted);
      idle = failures < fewest ? 0 : idle + 1;
      fewest = std::min(fewest, failures);
      bool allPaged = true;
      bool canBump = false;
      for (size_t c = 0; c < K; ++c) {
        if (!pageErrs[c].empty()) {
          allPaged = false;
          errorOut = "chip " + std::to_string(c) + ": " + pageErrs[c];
          bool raised = false;
          for (int q : pagers[c]->failedQueues)
            if (curDensity[c][q] < sched::Resources::maxDenseFor(q)) {
              ++curDensity[c][q];
              raised = true;
            }
          if (raised) {
            std::vector<uint8_t> d(size_t(sched::numQueues()), 0);
            for (int q = 0; q < sched::numQueues(); ++q)
              d[q] = uint8_t(curDensity[c][q]);
            denseMap[int(c)] = std::move(d);
            canBump = true;
          }
        }
      }
      if (allPaged) {
        sysOut = std::move(sys);
        pagersOut = std::move(pagers);
        finalDensityOut = std::move(curDensity);
        finalPaceOut.clear();
        if (!paces.empty())
          finalPaceOut.assign(K, 0);
        for (auto [c, value] : paces)
          finalPaceOut[size_t(c)] = value;
        finalGapOut = gap;
        return true;
      }
      if (full && gap) {
        // The search for a placement can move work to a chip that has room.
        tooLarge = size_t(llvm::count_if(late, exhausted)) == K;
        if (tooLarge)
          errorOut = "the instructions do not fit the memory of any chip: use more chips or a smaller program per chip (" +
                     errorOut + ")";
        else
          overflowChipOut = *llvm::find_if(late, exhausted);
        return false;
      }
      if (full || !canBump || idle >= kPatience)
        break;
    }
  }
  return false;
}

DictionaryAttr freezeChipSchedule(Builder &b, MLIRContext *ctx, const sched::Scheduler &sc,
                                  const sched::Pager &pager, int chipId) {
  SmallVector<Attribute> args, frags;
  for (const auto &[slot, home] : sc.args) {
    if (home)
      args.push_back(binding(b, slot, *home));
  }
  for (const auto &part : pager.pageFragments()) {
    auto loc = b.getDenseI64ArrayAttr({part.queue, part.block, part.cycle, part.slice, part.addr, part.words});
    frags.push_back(b.getDictionaryAttr({b.getNamedAttr("load", loc), b.getNamedAttr("symbol", b.getStringAttr(part.symbol))}));
  }
  return b.getDictionaryAttr({
      b.getNamedAttr("chip", b.getI64IntegerAttr(chipId)),
      b.getNamedAttr("pages", b.getI64IntegerAttr(pager.blocks())),
      b.getNamedAttr("arguments", b.getArrayAttr(args)),
      b.getNamedAttr("page_fragments", b.getArrayAttr(frags)),
      b.getNamedAttr("instructions", codeOf(sc, pager).finish(ctx, sc.prog.last())),
  });
}

static bool checkNecessaryPhysicalImpossibility(ArrayRef<Operation *> ops, const std::vector<int> &assign,
                                                const std::vector<int> &outputChips, const DenseSet<StringRef> &state,
                                                int64_t sramWords, std::string &certOut, bool checkFixedAssignLive) {
  if (sramWords <= 0)
    return false;
  auto isBank1Transient = [&](Value v) {
    if (!isa<VectorType>(v.getType()) || isa<BlockArgument>(v))
      return false;
    Operation *def = v.getDefiningOp();
    return def && !isRematTileOp(def, state);
  };
  DenseMap<Operation *, size_t> opIdxMap;
  for (size_t i = 0; i < ops.size(); ++i)
    opIdxMap[ops[i]] = i;

  for (size_t i = 0; i < ops.size(); ++i) {
    Operation *op = ops[i];
    if (isa<func::ReturnOp>(op) || isRematTileOp(op, state) || sched::isCollectiveOp(op))
      continue;
    bool writesBank1 = llvm::any_of(op->getResults(), [](Value r) { return isa<VectorType>(r.getType()); });
    if (!writesBank1)
      continue;
    DenseSet<Value> seenOperands;
    int64_t survivingLive = 0;
    bool hasAnyBank1Operand = false;
    const int opChip = i < assign.size() ? assign[i] : 0;
    for (Value v : op->getOperands()) {
      if (!isBank1Transient(v) || !seenOperands.insert(v).second)
        continue;
      hasAnyBank1Operand = true;
      // Only a later user assigned to the SAME chip can keep `v` live in this chip's Bank 1
      // across `op`; a remote user does not impose a local live-after bound once transferred,
      // and alternative placements can separate users before declaring physical impossibility.
      if (checkFixedAssignLive) {
        bool hasSameChipLaterUser = llvm::any_of(v.getUsers(), [&](Operation *u) {
          if (u == op)
            return false;
          auto it = opIdxMap.find(u);
          return it != opIdxMap.end() && it->second > i && it->second < assign.size() &&
                 assign[it->second] == opChip;
        });
        if (hasSameChipLaterUser)
          ++survivingLive;
      }
    }
    int64_t minSimultaneous = 1 + std::max<int64_t>(survivingLive, hasAnyBank1Operand ? 1 : 0);
    if (minSimultaneous > sramWords) {
      certOut = "single_op_exceeds_chip_sram: op " + std::to_string(i) + " requires >= " +
                std::to_string(minSimultaneous) + " simultaneous Bank-1 words > sram-words=" +
                std::to_string(sramWords);
      return true;
    }
  }
  if (auto ret = dyn_cast<func::ReturnOp>(ops.back())) {
    DenseMap<int, DenseSet<Value>> retPerChip;
    for (auto [slot, v] : llvm::enumerate(ret.getOperands())) {
      if (!isBank1Transient(v))
        continue;
      int rc = slot < outputChips.size() ? outputChips[slot] : 0;
      retPerChip[rc].insert(v);
    }
    for (const auto &[rc, vals] : retPerChip) {
      if (int64_t(vals.size()) > sramWords) {
        certOut = "necessary_word_bound: chip " + std::to_string(rc) + " simultaneous return outputs (" +
                  std::to_string(vals.size()) + " words) > sram-words=" + std::to_string(sramWords);
        return true;
      }
    }
  }
  return false;
}

static int findImageLimitViolation(ArrayRef<Operation *> ops, const DenseSet<StringRef> &state,
                                   const std::vector<int> &assign, int64_t numChips, int64_t imageLimit,
                                   std::vector<int64_t> &counts) {
  counts.assign(size_t(numChips), 0);
  if (imageLimit <= 0)
    return -1;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (isa<func::ReturnOp>(ops[i]) || isRematTileOp(ops[i], state))
      continue;
    int c = i < assign.size() ? assign[i] : 0;
    if (c >= 0 && c < numChips)
      ++counts[size_t(c)];
  }
  int worst = -1;
  int64_t maxOps = imageLimit;
  for (int c = 0; c < int(numChips); ++c) {
    if (counts[size_t(c)] > maxOps) {
      maxOps = counts[size_t(c)];
      worst = c;
    }
  }
  return worst;
}

/// The placement, transfers and paging of a coupled system. Planning depends only on the module,
/// its layout, the topology and the options, so verification can repeat it.
struct SystemPlan {
  std::unique_ptr<sched::System> system;
  std::vector<std::unique_ptr<sched::Pager>> pagers;
  SmallVector<SmallVector<int64_t>> density;
  SmallVector<int64_t> fetchPace; // per chip, empty where no chip has one
  int64_t fetchGap = 0, repartitionRounds = 0;
  std::vector<int> assignment, outputChips;
};

LogicalResult planSystem(ModuleOp module, DictionaryAttr layout, const ScheduleOptions &opts,
                         const std::optional<sched::Topology> &extTopo, SystemPlan &plan) {
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  SmallVector<int> validChips;
  std::vector<int> outputChips;
  DenseMap<int64_t, int64_t> hardPins;
  int64_t numChips = 1;
  if (failed(parseSystemLayout(module, layout, validChips, outputChips, hardPins, numChips)))
    return failure();

  DenseSet<StringRef> state = stateTableNames(module);
  std::vector<Operation *> ops;
  DenseMap<Operation *, int> opIndexMap;
  for (Operation &op : fn.front()) {
    opIndexMap[&op] = int(ops.size());
    ops.push_back(&op);
  }
  const int nOps = int(ops.size());
  DenseSet<Value> committedStateArgs;
  for (Operation *op : ops) {
    if (auto commit = dyn_cast<tile::CommitOp>(op)) {
      for (size_t k = 0; k < commit.getPairs().size(); k += 2)
        if (auto ba = dyn_cast<BlockArgument>(commit.getPairs()[k]))
          committedStateArgs.insert(ba);
    }
  }

  std::vector<bool> moveable(nOps, false);
  std::vector<int> initAssign(nOps, 0);
  for (int i = 0; i < nOps; ++i) {
    Operation *op = ops[i];
    if (isa<func::ReturnOp>(op) || isRematTileOp(op, state)) {
      initAssign[i] = 0;
      continue;
    }
    if (sched::isCollectiveOp(op)) {
      auto chips = op->getAttrOfType<DenseI64ArrayAttr>("chips");
      initAssign[i] = (!chips || chips.empty()) ? 0 : int(chips[0]);
      continue;
    }
    auto chipAttr = op->getAttrOfType<IntegerAttr>("tsp_part.chip");
    if (!chipAttr)
      return op->emitOpError("distributed tile operation missing tsp_part.chip");
    initAssign[i] = int(chipAttr.getInt());
    bool touchesState = isa<tile::CommitOp, tile::StateLoadOp, tile::StateStoreOp, tile::WriteRowOp, tile::LoadSlotOp>(op);
    if (auto tbl = op->getAttrOfType<FlatSymbolRefAttr>("table"); tbl && state.contains(tbl.getValue()))
      touchesState = true;
    for (Value v : op->getOperands())
      if (committedStateArgs.contains(v))
        touchesState = true;
    if (!hardPins.count(int64_t(i)) && !touchesState)
      moveable[i] = true;
  }
  for (auto [opIdx, pinChip] : hardPins) {
    if (opIdx < 0 || opIdx >= nOps || initAssign[size_t(opIdx)] != pinChip)
      return module.emitError("placement constraint violated on op ") << opIdx;
  }

  if (extTopo && extTopo->K < numChips)
    return module.emitError("topology has fewer chips than placement requires");

  auto &bestSys = plan.system;
  auto &bestPagers = plan.pagers;
  auto &bestDensity = plan.density;
  auto &bestPace = plan.fetchPace;
  int64_t &bestGap = plan.fetchGap, &repartitionRounds = plan.repartitionRounds;
  std::vector<int> &finalAssign = plan.assignment, &finalOutputChips = plan.outputChips;
  finalAssign = initAssign;
  finalOutputChips = outputChips;
  auto retOp = dyn_cast<func::ReturnOp>(fn.front().getTerminator());
  const bool chain = !opts.mandatoryOnly;
  const bool reuse = true;
  int badChip = -1;
  bool tooLarge = false; // every chip is full, so that no other placement helps
  std::string lastErr;

  auto runCand = [&](const std::vector<int> &cand, const std::vector<int> &candOut, int &candBad) {
    std::vector<int64_t> opCounts;
    int overChip = findImageLimitViolation(ops, state, cand, numChips, opts.imageLimit, opCounts);
    if (overChip >= 0) {
      candBad = overChip;
      lastErr = "chip " + std::to_string(overChip) + " has " + std::to_string(opCounts[size_t(overChip)]) +
                " ops exceeding image-limit=" + std::to_string(opts.imageLimit);
      return false;
    }
    return runSystemWithAssignmentAndPage(module, cand, candOut, numChips, opts.sramWords, reuse, chain, extTopo,
                                          bestSys, bestPagers, bestDensity, bestPace, bestGap, candBad, tooLarge, lastErr);
  };

  if (!runCand(finalAssign, finalOutputChips, badChip)) {
    std::string cert;
    if (checkNecessaryPhysicalImpossibility(ops, finalAssign, finalOutputChips, state, opts.sramWords, cert,
                                            /*checkFixedAssignLive=*/false))
      return module.emitError("PhysicalImpossibility: ") << cert;
    if (tooLarge)
      return module.emitError("PlanningUnresolved: ") << lastErr;
    if (opts.imageLimit > 0) {
      int64_t totalNonRemat = 0;
      for (Operation *op : ops)
        if (!isa<func::ReturnOp>(op) && !isRematTileOp(op, state))
          ++totalNonRemat;
      if (totalNonRemat > int64_t(validChips.size()) * opts.imageLimit)
        return module.emitError("PlanningUnresolved: coupled image-limit=")
               << opts.imageLimit << " infeasible for single-image-per-chip schedule (" << totalNonRemat
               << " ops across " << validChips.size() << " chips): " << lastErr;
    }

    SmallVector<int> searchChips = validChips;
    if (extTopo && !validChips.empty()) {
      DenseSet<int> validSet(validChips.begin(), validChips.end());
      DenseMap<int, SmallVector<int>> adj;
      for (const auto &kv : extTopo->peer) {
        int u = kv.first.first;
        int v = kv.second.first;
        if (u != v && validSet.contains(u) && validSet.contains(v))
          adj[u].push_back(v);
      }
      DenseSet<int> seenComp;
      SmallVector<SmallVector<int>> components;
      for (int c : validChips) {
        if (seenComp.contains(c))
          continue;
        SmallVector<int> comp;
        SmallVector<int> stk{c};
        seenComp.insert(c);
        while (!stk.empty()) {
          int cur = stk.pop_back_val();
          comp.push_back(cur);
          for (int nb : adj[cur])
            if (seenComp.insert(nb).second)
              stk.push_back(nb);
        }
        llvm::sort(comp);
        components.push_back(std::move(comp));
      }
      DenseSet<int> fixedChips;
      for (int i = 0; i < nOps; ++i)
        if (!moveable[i] && !isa<func::ReturnOp>(ops[i]) && !isRematTileOp(ops[i], state))
          fixedChips.insert(initAssign[size_t(i)]);
      bool pickedFixed = false;
      if (!fixedChips.empty()) {
        for (const auto &comp : components) {
          DenseSet<int> compSet(comp.begin(), comp.end());
          if (llvm::all_of(fixedChips, [&](int fc) { return compSet.contains(fc); })) {
            searchChips = comp;
            pickedFixed = true;
            break;
          }
        }
      }
      if (!pickedFixed && !components.empty()) {
        const auto *bestComp = &components.front();
        for (const auto &comp : components) {
          if (comp.size() > bestComp->size() ||
              (comp.size() == bestComp->size() && comp.front() < bestComp->front()))
            bestComp = &comp;
        }
        searchChips = *bestComp;
      }
    }
    DenseSet<int> searchChipSet(searchChips.begin(), searchChips.end());

    if (searchChips.empty() || (badChip < 0 && searchChips.size() == validChips.size() && validChips.size() < 2))
      return module.emitError("PlanningUnresolved: cannot schedule multi-rank system: ") << lastErr;

    auto computeCandOutputs = [&](const std::vector<int> &cand) -> std::vector<int> {
      std::vector<int> out = outputChips;
      if (hardPins.empty() && retOp) {
        for (size_t k = 0; k < out.size() && k < retOp.getNumOperands(); ++k) {
          if (!searchChipSet.contains(out[k])) {
            int mapped = searchChips.front();
            if (Operation *def = retOp.getOperand(k).getDefiningOp()) {
              auto dit = opIndexMap.find(def);
              if (dit != opIndexMap.end() && searchChipSet.contains(cand[dit->second]))
                mapped = cand[dit->second];
            }
            out[k] = mapped;
          }
        }
      }
      return out;
    };

    auto scoreCandidate = [&](const std::vector<int> &cand) -> std::pair<int, int> {
      DenseMap<int, int> counts;
      for (int i = 0; i < nOps; ++i)
        if (!isa<func::ReturnOp>(ops[i]) && !isRematTileOp(ops[i], state) && !sched::isCollectiveOp(ops[i]))
          counts[cand[i]]++;
      int maxLoad = 0;
      int minLoad = nOps;
      for (int c : searchChips) {
        maxLoad = std::max(maxLoad, counts.lookup(c));
        minLoad = std::min(minLoad, counts.lookup(c));
      }
      int cuts = 0;
      DenseMap<Value, int> prodChip;
      for (int i = 0; i < nOps; ++i)
        for (Value r : ops[i]->getResults())
          prodChip[r] = cand[i];
      for (int i = 0; i < nOps; ++i) {
        if (isa<func::ReturnOp>(ops[i]) || isRematTileOp(ops[i], state))
          continue;
        for (Value v : ops[i]->getOperands()) {
          if (auto it = prodChip.find(v); it != prodChip.end() && it->second != cand[i])
            ++cuts;
        }
      }
      return {maxLoad - minLoad, cuts};
    };

    SmallVector<int> allMoveable;
    for (int i = 0; i < nOps; ++i)
      if (moveable[i])
        allMoveable.push_back(i);

    if (allMoveable.empty())
      return module.emitError("PlanningUnresolved: no operation can move to another chip: ") << lastErr;

    // Group NaN-canonicalization cmpf/cmpi/select chains and internal single-use ops into atomic clusters
    // so conflict feedback moves complete expression units without cutting inside i1 masks.
    std::vector<int> uf(nOps);
    std::iota(uf.begin(), uf.end(), 0);
    auto findRoot = [&](int x) {
      while (uf[x] != x) {
        uf[x] = uf[uf[x]];
        x = uf[x];
      }
      return x;
    };
    auto unite = [&](int a, int b) {
      a = findRoot(a);
      b = findRoot(b);
      if (a != b) {
        if (a > b)
          std::swap(a, b);
        uf[b] = a;
      }
    };
    auto sameInitMove = [&](int a, int b) {
      return a >= 0 && b >= 0 && moveable[a] && moveable[b] && initAssign[a] == initAssign[b];
    };
    auto isCmpOrSel = [&](Operation *op) { return isa<arith::SelectOp, arith::CmpFOp, arith::CmpIOp>(op); };
    for (int v = 0; v < nOps; ++v) {
      if (!moveable[v])
        continue;
      if (isa<arith::SelectOp>(ops[v])) {
        for (Value val : ops[v]->getOperands()) {
          if (Operation *def = val.getDefiningOp()) {
            auto dit = opIndexMap.find(def);
            if (dit == opIndexMap.end() || !sameInitMove(dit->second, v))
              continue;
            if (isa<arith::CmpFOp, arith::CmpIOp>(def)) {
              unite(dit->second, v);
              continue;
            }
            bool onlySelectChainUses = true;
            for (Operation *u : val.getUsers()) {
              if (u == ops[v])
                continue;
              if (isa<arith::CmpFOp, arith::CmpIOp>(u) && llvm::all_of(u->getUsers(), [&](Operation *cu) {
                    return cu == ops[v] || isCmpOrSel(cu);
                  }))
                continue;
              onlySelectChainUses = false;
              break;
            }
            if (onlySelectChainUses)
              unite(dit->second, v);
          }
        }
      }
    }
    std::map<int, SmallVector<int, 8>> clusterMap;
    for (int i : allMoveable)
      clusterMap[findRoot(i)].push_back(i);
    std::vector<SmallVector<int, 8>> allClusters;
    allClusters.reserve(clusterMap.size());
    for (auto &kv : clusterMap)
      allClusters.push_back(std::move(kv.second));

    using ScoredState = std::tuple<int, int, std::vector<int>>;
    auto cmp = [](const ScoredState &a, const ScoredState &b) {
      if (std::get<0>(a) != std::get<0>(b))
        return std::get<0>(a) > std::get<0>(b);
      if (std::get<1>(a) != std::get<1>(b))
        return std::get<1>(a) > std::get<1>(b);
      return std::get<2>(a) > std::get<2>(b);
    };
    std::priority_queue<ScoredState, std::vector<ScoredState>, decltype(cmp)> pq(cmp);
    std::set<std::vector<int>> tried;
    tried.insert(finalAssign);

    auto pushCand = [&](const std::vector<int> &cand) {
      if (tried.count(cand))
        return;
      auto [imb, cuts] = scoreCandidate(cand);
      pq.emplace(imb, cuts, cand);
    };
    auto setCluster = [&](std::vector<int> &vec, const SmallVector<int, 8> &cl, int dst) {
      for (int idx : cl)
        vec[idx] = dst;
    };

    // Enqueue cluster-level repaired/balanced/strided splits plus moves off focusChip.
    auto enqueueFrom = [&](const std::vector<int> &base, int focusChip) {
      // 0. If any moveable cluster resides outside searchChipSet, remap onto searchChips first.
      bool hasUnreachable = false;
      for (const auto &cl : allClusters)
        if (!searchChipSet.contains(base[cl.front()])) {
          hasUnreachable = true;
          break;
        }
      if (hasUnreachable) {
        std::vector<int> rep = base;
        for (size_t p = 0; p < allClusters.size(); ++p)
          if (!searchChipSet.contains(rep[allClusters[p].front()]))
            setCluster(rep, allClusters[p], searchChips[p % searchChips.size()]);
        pushCand(rep);
        if (searchChips.size() > 1) {
          std::vector<int> repBack = base;
          for (size_t p = 0; p < allClusters.size(); ++p)
            if (!searchChipSet.contains(repBack[allClusters[p].front()]))
              setCluster(repBack, allClusters[p], searchChips.back());
          pushCand(repBack);
        }
      }
      // 1. Contiguous balanced split of atomic clusters across searchChips.
      {
        std::vector<int> bal = base;
        for (size_t p = 0; p < allClusters.size(); ++p) {
          size_t r = (p * searchChips.size()) / allClusters.size();
          if (r >= searchChips.size())
            r = searchChips.size() - 1;
          setCluster(bal, allClusters[p], searchChips[r]);
        }
        pushCand(bal);
      }
      // 2. Strided alternating cut of atomic clusters across searchChips.
      {
        std::vector<int> alt = base;
        for (size_t p = 0; p < allClusters.size(); ++p)
          setCluster(alt, allClusters[p], searchChips[p % searchChips.size()]);
        pushCand(alt);
      }
      // 3. Single-chip consolidation onto searchChips.front() when routing fails.
      if (focusChip < 0) {
        std::vector<int> single = base;
        for (const auto &cl : allClusters)
          setCluster(single, cl, searchChips.front());
        pushCand(single);
      }
      // 4. Move contiguous half/slice & individual clusters from focusChip (or all clusters) to searchChips.
      SmallVector<const SmallVector<int, 8> *> onFocus;
      for (const auto &cl : allClusters)
        if (focusChip < 0 || base[cl.front()] == focusChip)
          onFocus.push_back(&cl);
      for (int dst : searchChips) {
        if (dst == focusChip)
          continue;
        if (focusChip >= 0 && onFocus.size() >= 2) {
          size_t mid = onFocus.size() / 2;
          std::vector<int> halfTail = base, halfHead = base, halfMid = base;
          for (size_t k = mid; k < onFocus.size(); ++k)
            setCluster(halfTail, *onFocus[k], dst);
          for (size_t k = 0; k < mid; ++k)
            setCluster(halfHead, *onFocus[k], dst);
          pushCand(halfTail);
          pushCand(halfHead);
          if (onFocus.size() >= 3) {
            for (size_t k = 1; k <= mid; ++k)
              setCluster(halfMid, *onFocus[k], dst);
            pushCand(halfMid);
          }
          if (onFocus.size() >= 4) {
            for (size_t frac : {size_t(1), size_t(2)}) {
              size_t cut = (onFocus.size() * frac) / 3;
              std::vector<int> splitC = base;
              for (size_t k = cut; k < onFocus.size(); ++k)
                setCluster(splitC, *onFocus[k], dst);
              pushCand(splitC);
            }
          }
        }
        for (size_t k = 0; k < onFocus.size(); ++k) {
          if (base[onFocus[k]->front()] == dst)
            continue;
          std::vector<int> one = base;
          setCluster(one, *onFocus[k], dst);
          pushCand(one);
          if (focusChip >= 0 && onFocus.size() <= 16 && k + 1 < onFocus.size() &&
              base[onFocus[k + 1]->front()] != dst) {
            std::vector<int> pairC = one;
            setCluster(pairC, *onFocus[k + 1], dst);
            pushCand(pairC);
          }
        }
      }
    };

    enqueueFrom(finalAssign, badChip);
    const int64_t budget = opts.searchBudget.value_or(128);
    const auto withinBudget = [&] { return budget == 0 || repartitionRounds < budget; };
    const auto attempt = [&](std::vector<int> cand, int &candBad) {
      ++repartitionRounds;
      auto candOutputs = computeCandOutputs(cand);
      if (!runCand(cand, candOutputs, candBad))
        return false;
      finalAssign = std::move(cand);
      finalOutputChips = std::move(candOutputs);
      return true;
    };
    bool recovered = false;
    while (!recovered && !pq.empty() && withinBudget()) {
      auto cand = std::get<2>(pq.top());
      pq.pop();
      if (!tried.insert(cand).second)
        continue;
      int candBad = -1;
      recovered = attempt(cand, candBad);
      if (!recovered)
        enqueueFrom(cand, candBad);
    }
    // Conflict feedback found nothing. Count through every placement of the groups, like solveDistributedFeasibility.
    bool exhausted = false;
    SmallVector<size_t> digits(allClusters.size(), 0);
    while (!recovered && !exhausted && withinBudget()) {
      std::vector<int> cand = finalAssign;
      for (auto [cluster, digit] : llvm::zip_equal(allClusters, digits))
        setCluster(cand, cluster, searchChips[digit]);
      size_t p = 0;
      while (p < digits.size() && ++digits[p] == searchChips.size())
        digits[p++] = 0;
      exhausted = p == digits.size();
      int candBad = -1;
      if (!tried.count(cand))
        recovered = attempt(std::move(cand), candBad);
    }
    if (!recovered) {
      std::string postCert;
      if (checkNecessaryPhysicalImpossibility(ops, finalAssign, finalOutputChips, state, opts.sramWords, postCert,
                                              /*checkFixedAssignLive=*/false))
        return module.emitError("PhysicalImpossibility: ") << postCert;
      if (exhausted)
        return module.emitError("PlanningUnresolved: no schedule found for any placement of ")
               << allClusters.size() << " operation groups on " << searchChips.size() << " chips ("
               << repartitionRounds << " rounds): " << lastErr;
      return module.emitError("PlanningUnresolved: conflict feedback exhausted budget (")
             << repartitionRounds << " rounds): " << lastErr;
    }
  }
  return success();
}

FailureOr<DictionaryAttr> scheduleSystem(ModuleOp module, DictionaryAttr layout, int64_t revision,
                                        const ScheduleOptions &opts) {
  std::optional<sched::Topology> extTopo;
  if (!opts.topologyPath.empty()) {
    sched::Topology t;
    std::string terr;
    if (!sched::Topology::loadFile(opts.topologyPath, t, terr))
      return module.emitError("invalid topology file: ") << terr;
    extTopo = std::move(t);
  }
  SmallVector<int> validChips;
  std::vector<int> outputChips;
  DenseMap<int64_t, int64_t> hardPins;
  int64_t numChips = 1;
  if (failed(parseSystemLayout(module, layout, validChips, outputChips, hardPins, numChips)))
    return failure();
  SystemPlan plan;
  if (failed(planSystem(module, layout, opts, extTopo, plan)))
    return failure();

  Builder b(module);
  MLIRContext *ctx = module.getContext();
  int64_t hops = 0;
  int64_t schedEnd = computeSystemScheduleEndAndHops(*plan.system, hops);
  SmallVector<int64_t> assignI64(plan.assignment.begin(), plan.assignment.end());
  SmallVector<Attribute> densityAttrs, resultAttrs, perChipAttrs;
  for (size_t c = 0; c < plan.system->chips.size(); ++c) {
    densityAttrs.push_back(b.getDenseI64ArrayAttr(plan.density[c]));
    perChipAttrs.push_back(freezeChipSchedule(b, ctx, *plan.system->chips[c], *plan.pagers[c], int(c)));
  }
  for (const auto &[rc, home] : plan.system->results) {
    SmallVector<int64_t> row{rc, home.addr};
    row.append(home.slices.begin(), home.slices.end());
    resultAttrs.push_back(b.getDenseI64ArrayAttr(row));
  }
  NamedAttrList fields;
  fields.set("format", b.getStringAttr("system"));
  fields.set("revision", b.getI64IntegerAttr(revision));
  fields.set("chips", b.getI64IntegerAttr(int64_t(plan.system->chips.size())));
  fields.set("repartition_rounds", b.getI64IntegerAttr(plan.repartitionRounds));
  fields.set("schedule_end", b.getI64IntegerAttr(schedEnd));
  fields.set("plane_hops", b.getI64IntegerAttr(hops));
  fields.set("transfers", b.getI64IntegerAttr(int64_t(plan.system->transfers.size())));
  fields.set("reuse_values", b.getBoolAttr(true));
  fields.set("chain", b.getBoolAttr(!opts.mandatoryOnly));
  fields.set("chip_assignment", b.getDenseI64ArrayAttr(assignI64));
  fields.set("fetch_density", b.getArrayAttr(densityAttrs));
  fields.set("results", b.getArrayAttr(resultAttrs));
  fields.set("per_chip", b.getArrayAttr(perChipAttrs));
  if (opts.imageLimit > 0)
    fields.set("image_limit", b.getI64IntegerAttr(opts.imageLimit));
  if (opts.sramWords > 0)
    fields.set("sram_words", b.getI64IntegerAttr(opts.sramWords));
  if (plan.fetchGap > 0)
    fields.set("fetch_gap", b.getI64IntegerAttr(plan.fetchGap));
  if (!plan.fetchPace.empty())
    fields.set("fetch_pace", b.getDenseI64ArrayAttr(plan.fetchPace));
  if (plan.outputChips != outputChips) {
    SmallVector<int64_t> outI64(plan.outputChips.begin(), plan.outputChips.end());
    fields.set("output_chips", b.getDenseI64ArrayAttr(outI64));
  }
  if (extTopo) {
    fields.set("topology_k", b.getI64IntegerAttr(extTopo->K));
    fields.set("topology", encodeTopologyEdges(b, *extTopo));
  }
  return b.getDictionaryAttr(fields);
}

LogicalResult verifySystemSchedule(ModuleOp module, DictionaryAttr actual, int64_t revision) {
  auto layout = module->getAttrOfType<DictionaryAttr>("tsp.layout");
  if (!layout)
    return module.emitError("system schedule requires tsp.layout");
  SmallVector<int> validChips;
  std::vector<int> outputChips;
  DenseMap<int64_t, int64_t> hardPins;
  int64_t numChips = 1;
  if (failed(parseSystemLayout(module, layout, validChips, outputChips, hardPins, numChips)))
    return failure();

  auto fmt = actual.getAs<StringAttr>("format");
  auto rev = actual.getAs<IntegerAttr>("revision");
  auto chipsAttr = actual.getAs<IntegerAttr>("chips");
  auto repAttr = actual.getAs<IntegerAttr>("repartition_rounds");
  auto endAttr = actual.getAs<IntegerAttr>("schedule_end");
  auto hopsAttr = actual.getAs<IntegerAttr>("plane_hops");
  auto xferAttr = actual.getAs<IntegerAttr>("transfers");
  auto reuseAttr = actual.getAs<BoolAttr>("reuse_values");
  auto chainAttr = actual.getAs<BoolAttr>("chain");
  auto assignAttr = actual.getAs<DenseI64ArrayAttr>("chip_assignment");
  auto fdArr = actual.getAs<ArrayAttr>("fetch_density");
  auto resArr = actual.getAs<ArrayAttr>("results");
  auto perChipArr = actual.getAs<ArrayAttr>("per_chip");
  if (!fmt || fmt.getValue() != "system" || !rev || rev.getInt() != revision ||
      !chipsAttr || !repAttr || repAttr.getInt() < 0 || !endAttr || !hopsAttr || !xferAttr ||
      !reuseAttr || !reuseAttr.getValue() || !chainAttr || !assignAttr || !fdArr || !resArr || !perChipArr)
    return module.emitError("missing or invalid system schedule fields");

  int64_t imageLimit = 0, sramWords = 0, fetchGap = 0;
  size_t expectedSize = 13;
  if (auto il = actual.getAs<IntegerAttr>("image_limit")) {
    if (!il.getType().isSignlessInteger(64) || il.getInt() <= 0)
      return module.emitError("invalid schedule image_limit");
    imageLimit = il.getInt();
    ++expectedSize;
  } else if (actual.get("image_limit")) {
    return module.emitError("invalid schedule image_limit");
  }
  if (auto sw = actual.getAs<IntegerAttr>("sram_words")) {
    if (!sw.getType().isSignlessInteger(64) || sw.getInt() <= 0 || sw.getInt() > std::numeric_limits<int>::max())
      return module.emitError("invalid schedule sram_words");
    sramWords = sw.getInt();
    ++expectedSize;
  } else if (actual.get("sram_words")) {
    return module.emitError("invalid schedule sram_words");
  }
  if (auto fg = actual.getAs<IntegerAttr>("fetch_gap")) {
    if (!fg.getType().isSignlessInteger(64) || fg.getInt() <= 0 || fg.getInt() > std::numeric_limits<int>::max())
      return module.emitError("invalid schedule fetch_gap");
    fetchGap = fg.getInt();
    ++expectedSize;
  } else if (actual.get("fetch_gap")) {
    return module.emitError("invalid schedule fetch_gap");
  }
  auto pace = actual.getAs<DenseI64ArrayAttr>("fetch_pace");
  if (pace && !pace.empty())
    ++expectedSize;
  else if (actual.get("fetch_pace"))
    return module.emitError("invalid schedule fetch_pace");
  if (auto oc = actual.getAs<DenseI64ArrayAttr>("output_chips")) {
    if (size_t(oc.size()) != outputChips.size())
      return module.emitError("inconsistent schedule output_chips size");
    std::vector<int> remapped;
    remapped.reserve(oc.size());
    for (int64_t c : oc.asArrayRef()) {
      if (c < 0 || c >= chipsAttr.getInt())
        return module.emitError("schedule output_chips out of bounds");
      remapped.push_back(int(c));
    }
    outputChips = std::move(remapped);
    ++expectedSize;
  } else if (actual.get("output_chips")) {
    return module.emitError("invalid schedule output_chips");
  }
  std::optional<sched::Topology> extTopo;
  if (actual.get("topology") || actual.get("topology_k")) {
    int64_t topoK = 0;
    sched::Topology decodedTopo;
    std::string terr;
    if (!decodeTopologyEdges(actual, topoK, decodedTopo, terr))
      return module.emitError(terr);
    if (topoK != chipsAttr.getInt())
      return module.emitError("inconsistent topology chip count in schedule");
    extTopo = std::move(decodedTopo);
    expectedSize += 2;
  }
  if (actual.size() != expectedSize)
    return module.emitError("unknown system schedule fields");

  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  size_t nOps = size_t(std::distance(fn.front().begin(), fn.front().end()));
  if (assignAttr.size() != nOps)
    return module.emitError("chip_assignment size mismatch");
  std::vector<int> chipAssign;
  chipAssign.reserve(nOps);
  for (int64_t c : assignAttr.asArrayRef()) {
    if (c < 0 || c >= chipsAttr.getInt())
      return module.emitError("chip_assignment out of bounds");
    chipAssign.push_back(int(c));
  }
  for (auto [opIdx, pinChip] : hardPins) {
    if (opIdx < 0 || opIdx >= int64_t(chipAssign.size()) || chipAssign[size_t(opIdx)] != pinChip)
      return module.emitError("placement constraint violated on op ") << opIdx;
  }

  if (fdArr.size() != size_t(chipsAttr.getInt()) || perChipArr.size() != size_t(chipsAttr.getInt()))
    return module.emitError("inconsistent per-chip schedule array size");
  SmallVector<SmallVector<int64_t>> density(fdArr.size());
  for (size_t c = 0; c < fdArr.size(); ++c) {
    auto d = dyn_cast<DenseI64ArrayAttr>(fdArr[c]);
    if (!d || int(d.size()) != sched::numQueues())
      return module.emitError("invalid per-chip fetch_density");
    density[c].assign(d.asArrayRef().begin(), d.asArrayRef().end());
  }

  // Enforce serialized image_limit directly against actual chip_assignment op counts.
  if (imageLimit > 0) {
    DenseSet<StringRef> state = stateTableNames(module);
    SmallVector<Operation *> ops;
    for (Operation &op : fn.front())
      ops.push_back(&op);
    std::vector<int64_t> opCounts;
    int overChip = findImageLimitViolation(ops, state, chipAssign, chipsAttr.getInt(), imageLimit, opCounts);
    if (overChip >= 0)
      return module.emitError("schedule violates image_limit on chip ")
             << overChip << ": " << opCounts[size_t(overChip)] << " > " << imageLimit;
  }

  // Plan again from the module instead of trusting the recorded result. The search stops at its first
  // success, so the recorded number of rounds is exactly the budget it needs.
  ScheduleOptions opts;
  opts.imageLimit = imageLimit;
  opts.mandatoryOnly = !chainAttr.getValue();
  opts.sramWords = sramWords;
  opts.searchBudget = std::max<int64_t>(repAttr.getInt(), 1);
  SystemPlan plan;
  if (failed(planSystem(module, layout, opts, extTopo, plan)))
    return module.emitError("cannot replay system schedule");
  const auto &sys = plan.system;
  const auto &pagers = plan.pagers;
  if (plan.repartitionRounds != repAttr.getInt())
    return module.emitError("inconsistent schedule repartition_rounds");
  if (plan.assignment != chipAssign || plan.outputChips != outputChips)
    return module.emitError("inconsistent schedule chip_assignment");
  if (plan.density != density || plan.fetchGap != fetchGap)
    return module.emitError("inconsistent schedule fetch_density");
  if (ArrayRef<int64_t>(plan.fetchPace) != (pace ? pace.asArrayRef() : ArrayRef<int64_t>()))
    return module.emitError("inconsistent schedule fetch_pace");

  int64_t hops = 0;
  int64_t schedEnd = computeSystemScheduleEndAndHops(*sys, hops);
  if (int64_t(sys->chips.size()) != chipsAttr.getInt() || schedEnd != endAttr.getInt() ||
      hops != hopsAttr.getInt() || int64_t(sys->transfers.size()) != xferAttr.getInt())
    return module.emitError("inconsistent system schedule summary metrics");

  if (resArr.size() != sys->results.size())
    return module.emitError("inconsistent system schedule results");
  for (size_t i = 0; i < sys->results.size(); ++i) {
    if (!matchBinding(resArr[i], sys->results[i].first, sys->results[i].second))
      return module.emitError("inconsistent system schedule results");
  }

  Builder b(module);
  StreamFieldKeys keys(b);
  for (size_t c = 0; c < sys->chips.size(); ++c) {
    auto d = dyn_cast<DictionaryAttr>(perChipArr[c]);
    if (!d || d.size() != 5)
      return module.emitError("inconsistent per-chip schedule entry");
    auto cid = d.getAs<IntegerAttr>("chip");
    auto pages = d.getAs<IntegerAttr>(keys.pages);
    if (!cid || cid.getInt() != int64_t(c) || !pages || pages.getInt() != pagers[c]->blocks() ||
        !matchArgs(d.get(keys.arguments), *sys->chips[c]) ||
        !matchFragments(d.get(keys.pageFragments), pagers[c]->pageFragments(), keys.load, keys.symbol))
      return module.emitError("inconsistent per-chip schedule bindings on chip ") << c;
    if (!matchCode(d.get(keys.instructions), *sys->chips[c], *pagers[c]))
      return module.emitError("inconsistent per-chip instructions on chip ") << c;
  }
  return success();
}

FailureOr<DictionaryAttr> scheduleIndependentGroups(ModuleOp module, DictionaryAttr layout, int64_t revision,
                                                   const ScheduleOptions &opts) {
  auto planOr = partitionIndependentGroups(module);
  if (failed(planOr))
    return failure();
  const IndependentGroupPlan &plan = *planOr;
  Builder b(module);
  SmallVector<Attribute> groupAttrs, transferAttrs, creditAttrs;
  SmallVector<int64_t> epochVals;
  for (const auto &grp : plan.groups) {
    OwningOpRef<ModuleOp> sliceMod = buildGroupSliceModule(module, plan, grp);
    FailureOr<DictionaryAttr> subSched =
        grp.coupled ? scheduleSystem(*sliceMod, (*sliceMod)->getAttrOfType<DictionaryAttr>("tsp.layout"), revision, opts)
                    : schedule(*sliceMod, revision, opts);
    if (failed(subSched))
      return failure();
    NamedAttrList gfields;
    gfields.set("group", b.getI64IntegerAttr(grp.groupIndex));
    gfields.set("chip", b.getI64IntegerAttr(grp.chip));
    if (grp.coupled) {
      gfields.set("chips", b.getDenseI64ArrayAttr(grp.chips));
      gfields.set("output_local_chips", b.getDenseI64ArrayAttr(grp.outputLocalChips));
    }
    gfields.set("state_gen", b.getI64IntegerAttr(grp.stateGen));
    gfields.set("epoch", b.getI64IntegerAttr(grp.epoch));
    gfields.set("op_indices", b.getDenseI64ArrayAttr(grp.opIndices));
    gfields.set("input_global_ids", b.getDenseI64ArrayAttr(grp.inputGlobalIds));
    gfields.set("output_global_ids", b.getDenseI64ArrayAttr(grp.outputGlobalIds));
    gfields.set("schedule", *subSched);
    groupAttrs.push_back(b.getDictionaryAttr(gfields));
    epochVals.push_back(grp.epoch);
  }
  for (const auto &t : plan.transfers) {
    transferAttrs.push_back(b.getDenseI64ArrayAttr({t.globalValue, t.fromGroup, t.toGroup, t.fromChip, t.toChip}));
    creditAttrs.push_back(b.getDenseI64ArrayAttr({t.fromGroup, t.toGroup, t.fromChip, t.toChip, 1}));
  }
  return b.getDictionaryAttr({
      b.getNamedAttr("format", b.getStringAttr("independent_groups")),
      b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
      b.getNamedAttr("chips", b.getI64IntegerAttr(plan.chips)),
      b.getNamedAttr("final_result_ids", b.getDenseI64ArrayAttr(plan.finalResultIds)),
      b.getNamedAttr("transfers", b.getArrayAttr(transferAttrs)),
      b.getNamedAttr("credits", b.getArrayAttr(creditAttrs)),
      b.getNamedAttr("epochs", b.getDenseI64ArrayAttr(epochVals)),
      b.getNamedAttr("groups", b.getArrayAttr(groupAttrs)),
  });
}

LogicalResult verifyIndependentGroups(ModuleOp module, DictionaryAttr actual, int64_t revision) {
  auto planOr = partitionIndependentGroups(module);
  if (failed(planOr))
    return failure();
  const IndependentGroupPlan &plan = *planOr;
  Builder b(module);
  if (actual.size() != 8)
    return module.emitError("inconsistent independent_groups schedule header");
  auto fmt = actual.getAs<StringAttr>("format");
  auto rev = actual.getAs<IntegerAttr>("revision");
  auto chips = actual.getAs<IntegerAttr>("chips");
  auto finals = actual.getAs<DenseI64ArrayAttr>("final_result_ids");
  auto transfers = actual.getAs<ArrayAttr>("transfers");
  auto credits = actual.getAs<ArrayAttr>("credits");
  auto epochs = actual.getAs<DenseI64ArrayAttr>("epochs");
  auto groups = actual.getAs<ArrayAttr>("groups");
  if (!fmt || fmt.getValue() != "independent_groups" || !rev || rev.getInt() != revision ||
      !chips || chips.getInt() != plan.chips || !finals || finals.asArrayRef() != ArrayRef<int64_t>(plan.finalResultIds) ||
      !transfers || transfers.size() != plan.transfers.size() || !credits || credits.size() != plan.transfers.size() ||
      !epochs || !groups || groups.size() != plan.groups.size() || epochs.size() != plan.groups.size())
    return module.emitError("inconsistent independent_groups schedule metadata");

  for (size_t i = 0; i < plan.transfers.size(); ++i) {
    const auto &t = plan.transfers[i];
    auto ta = dyn_cast<DenseI64ArrayAttr>(transfers[i]);
    auto ca = dyn_cast<DenseI64ArrayAttr>(credits[i]);
    if (!ta || ta.asArrayRef() != ArrayRef<int64_t>({t.globalValue, t.fromGroup, t.toGroup, t.fromChip, t.toChip}) ||
        !ca || ca.asArrayRef() != ArrayRef<int64_t>({t.fromGroup, t.toGroup, t.fromChip, t.toChip, 1}))
      return module.emitError("inconsistent independent_groups transfer or credit");
  }

  StreamFieldKeys keys(b);
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto &g = plan.groups[gi];
    auto gd = dyn_cast<DictionaryAttr>(groups[gi]);
    size_t expectedKeys = g.coupled ? 10 : 8;
    if (!gd || gd.size() != expectedKeys || epochs[gi] != g.epoch)
      return module.emitError("inconsistent independent group entry");
    if (gd.get("group") != b.getI64IntegerAttr(g.groupIndex) || gd.get("chip") != b.getI64IntegerAttr(g.chip) ||
        gd.get("state_gen") != b.getI64IntegerAttr(g.stateGen) || gd.get("epoch") != b.getI64IntegerAttr(g.epoch))
      return module.emitError("inconsistent independent group state_gen or epoch");
    if (g.coupled) {
      auto chipsAttr = gd.getAs<DenseI64ArrayAttr>("chips");
      auto olcAttr = gd.getAs<DenseI64ArrayAttr>("output_local_chips");
      if (!chipsAttr || chipsAttr.asArrayRef() != ArrayRef<int64_t>(g.chips) ||
          !olcAttr || olcAttr.asArrayRef() != ArrayRef<int64_t>(g.outputLocalChips))
        return module.emitError("inconsistent coupled independent group chip bindings");
    }
    auto opIdx = gd.getAs<DenseI64ArrayAttr>("op_indices");
    auto inIds = gd.getAs<DenseI64ArrayAttr>("input_global_ids");
    auto outIds = gd.getAs<DenseI64ArrayAttr>("output_global_ids");
    auto subSched = gd.getAs<DictionaryAttr>("schedule");
    if (!opIdx || opIdx.asArrayRef() != ArrayRef<int64_t>(g.opIndices) ||
        !inIds || inIds.asArrayRef() != ArrayRef<int64_t>(g.inputGlobalIds) ||
        !outIds || outIds.asArrayRef() != ArrayRef<int64_t>(g.outputGlobalIds) || !subSched)
      return module.emitError("inconsistent independent group IO bindings");

    OwningOpRef<ModuleOp> sliceMod = buildGroupSliceModule(module, plan, g);
    if (g.coupled) {
      if (failed(verifySystemSchedule(*sliceMod, subSched, revision)))
        return failure();
    } else if (subSched.getAs<ArrayAttr>("images")) {
      auto lim = subSched.getAs<IntegerAttr>("image_limit");
      if (lim && !lim.getType().isSignlessInteger(64))
        return module.emitError("independent group ") << gi << ": invalid image limit";
      if (failed(verifyPartitionedImages(*sliceMod, subSched, revision, lim ? lim.getInt() : 0)))
        return failure();
    } else if (subSched.getAs<ArrayAttr>("launches")) {
      if (failed(verifyStream(*sliceMod, subSched, revision)))
        return failure();
    } else {
      ReplayConfig cfg;
      std::string err;
      if (!parseReplayConfig(subSched, revision, cfg, err) ||
          !replayAndMatchSlice(*sliceMod, subSched, revision, cfg, keys, /*ignoreConeKeys=*/false, err))
        return module.emitError("independent group ") << gi << ": " << err;
    }
  }
  return success();
}

} // namespace

ArrayAttr encodeTopologyEdges(Builder &b, const sched::Topology &topo) {
  SmallVector<Attribute> edges;
  for (const auto &[a, peerB] : topo.peer) {
    if (!(a < peerB))
      continue;
    int lat = 0;
    if (auto it = topo.linkLatency.find(a); it != topo.linkLatency.end())
      lat = it->second;
    edges.push_back(b.getDenseI64ArrayAttr({a.first, a.second, peerB.first, peerB.second, lat}));
  }
  return b.getArrayAttr(edges);
}

bool decodeTopologyEdges(DictionaryAttr schedule, int64_t &chipsOut, sched::Topology &topoOut, std::string &err) {
  auto kAttr = schedule.getAs<IntegerAttr>("topology_k");
  auto edgesAttr = schedule.getAs<ArrayAttr>("topology");
  if (!kAttr || !edgesAttr || kAttr.getInt() <= 0) {
    err = "invalid or missing topology metadata in schedule";
    return false;
  }
  chipsOut = kAttr.getInt();
  topoOut = sched::Topology{};
  topoOut.K = int(chipsOut);
  topoOut.isDragonfly = false;
  const int links = sched::machine().links;
  for (Attribute raw : edgesAttr) {
    auto row = dyn_cast<DenseI64ArrayAttr>(raw);
    if (!row || row.size() < 4 || row.size() > 5) {
      err = "invalid topology edge entry in schedule";
      return false;
    }
    int c0 = int(row[0]), l0 = int(row[1]), c1 = int(row[2]), l1 = int(row[3]);
    int lat = row.size() >= 5 ? int(row[4]) : 0;
    if (c0 < 0 || c0 >= topoOut.K || c1 < 0 || c1 >= topoOut.K || l0 < 0 || l0 >= links || l1 < 0 || l1 >= links) {
      err = "out-of-range topology endpoint in schedule";
      return false;
    }
    if (topoOut.peer.count({c0, l0}) || topoOut.peer.count({c1, l1})) {
      err = "duplicate topology endpoint in schedule";
      return false;
    }
    topoOut.peer[{c0, l0}] = {c1, l1};
    topoOut.peer[{c1, l1}] = {c0, l0};
    if (lat > 0) {
      topoOut.linkLatency[{c0, l0}] = lat;
      topoOut.linkLatency[{c1, l1}] = lat;
    }
  }
  return true;
}

static SmallVector<int64_t> collectiveResultChips(Operation *op) {
  SmallVector<int64_t> res;
  if (auto ar = dyn_cast<part::AllReduceOp>(op)) {
    ArrayRef<int64_t> chips = ar.getChips();
    int64_t G = int64_t(chips.size());
    int64_t V = G > 0 ? int64_t(ar.getOutputs().size()) / G : 0;
    for (int64_t g = 0; g < G; ++g)
      res.append(size_t(V), chips[size_t(g)]);
  } else if (auto rs = dyn_cast<part::ReduceScatterOp>(op)) {
    ArrayRef<int64_t> chips = rs.getChips();
    int64_t G = int64_t(chips.size());
    int64_t V = int64_t(rs.getOutputs().size());
    if (auto cnt = rs.getCounts()) {
      for (int64_t g = 0; g < G; ++g)
        res.append(size_t((*cnt)[size_t(g)]), chips[size_t(g)]);
    } else if (G > 0) {
      int64_t base = V / G, rem = V % G;
      for (int64_t g = 0; g < G; ++g)
        res.append(size_t(base + (g < rem ? 1 : 0)), chips[size_t(g)]);
    }
  } else if (auto ag = dyn_cast<part::AllGatherOp>(op)) {
    ArrayRef<int64_t> chips = ag.getChips();
    int64_t G = int64_t(chips.size());
    int64_t V = G > 0 ? int64_t(ag.getOutputs().size()) / G : 0;
    for (int64_t g = 0; g < G; ++g)
      res.append(size_t(V), chips[size_t(g)]);
  } else if (auto a2a = dyn_cast<part::AllToAllOp>(op)) {
    ArrayRef<int64_t> chips = a2a.getChips();
    int64_t G = int64_t(chips.size());
    if (auto cnt = a2a.getCounts()) {
      for (int64_t dst = 0; dst < G; ++dst)
        for (int64_t src = 0; src < G; ++src)
          res.append(size_t((*cnt)[size_t(src * G + dst)]), chips[size_t(dst)]);
    } else if (G > 0) {
      int64_t K = int64_t(a2a.getOutputs().size()) / (G * G);
      for (int64_t dst = 0; dst < G; ++dst)
        res.append(size_t(G * K), chips[size_t(dst)]);
    }
  }
  return res;
}

FailureOr<IndependentGroupPlan> partitionIndependentGroups(ModuleOp module) {
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  if (!fn || fn.empty())
    return module.emitError("missing tile function");
  Block &body = fn.front();
  auto ret = dyn_cast<func::ReturnOp>(body.back());
  if (!ret)
    return module.emitError("missing tile return");

  DenseSet<StringRef> state = stateTableNames(module);
  IndependentGroupPlan plan;
  DenseMap<Value, int64_t> globalIdOf;
  for (Value arg : body.getArguments()) {
    globalIdOf[arg] = int64_t(plan.globalValues.size());
    plan.globalValues.push_back(arg);
  }
  for (Operation &op : body)
    plan.tileOps.push_back(&op);

  SmallVector<int64_t> opToGroup(plan.tileOps.size(), -1);
  DenseMap<int64_t, int64_t> resultChipOf;
  int64_t maxChip = 0;
  DenseMap<int64_t, int64_t> stateGenOfChip;
  for (size_t i = 0; i < plan.tileOps.size(); ++i) {
    Operation *op = plan.tileOps[i];
    if (isa<func::ReturnOp>(op) || isRematTileOp(op, state))
      continue;
    if (sched::isCollectiveOp(op)) {
      auto chipsAttr = op->getAttrOfType<DenseI64ArrayAttr>("chips");
      if (!chipsAttr || chipsAttr.empty())
        return op->emitOpError("collective op missing chips attribute");
      SmallVector<int64_t> collChips;
      for (int64_t c : chipsAttr.asArrayRef()) {
        maxChip = std::max(maxChip, c);
        if (!llvm::is_contained(collChips, c))
          collChips.push_back(c);
      }
      llvm::sort(collChips);
      auto resChips = collectiveResultChips(op);
      for (auto [ri, res] : llvm::enumerate(op->getResults())) {
        int64_t gid = int64_t(plan.globalValues.size());
        globalIdOf[res] = gid;
        plan.globalValues.push_back(res);
        resultChipOf[gid] = ri < resChips.size() ? resChips[ri] : collChips.front();
      }
      if (collChips.size() >= 2) {
        if (plan.groups.empty() || !plan.groups.back().coupled || plan.groups.back().chips != collChips) {
          IndependentGroupSpec gs;
          gs.groupIndex = int64_t(plan.groups.size());
          gs.chip = collChips.front();
          gs.coupled = true;
          gs.chips = collChips;
          int64_t sg = 0;
          for (int64_t c : collChips)
            sg = std::max(sg, stateGenOfChip[c]++);
          gs.stateGen = sg;
          gs.epoch = gs.groupIndex;
          plan.groups.push_back(std::move(gs));
        }
        opToGroup[i] = plan.groups.back().groupIndex;
        plan.groups.back().opIndices.push_back(int64_t(i));
        continue;
      }
      int64_t ch = collChips.front();
      if (plan.groups.empty() || plan.groups.back().coupled || plan.groups.back().chip != ch) {
        IndependentGroupSpec gs;
        gs.groupIndex = int64_t(plan.groups.size());
        gs.chip = ch;
        gs.chips = {ch};
        gs.stateGen = stateGenOfChip[ch]++;
        gs.epoch = gs.groupIndex;
        plan.groups.push_back(std::move(gs));
      }
      opToGroup[i] = plan.groups.back().groupIndex;
      plan.groups.back().opIndices.push_back(int64_t(i));
      continue;
    }
    auto chipAttr = op->getAttrOfType<IntegerAttr>("tsp_part.chip");
    if (!chipAttr)
      return op->emitOpError("independent timing op missing tsp_part.chip");
    int64_t ch = chipAttr.getInt();
    maxChip = std::max(maxChip, ch);
    for (Value res : op->getResults()) {
      int64_t gid = int64_t(plan.globalValues.size());
      globalIdOf[res] = gid;
      plan.globalValues.push_back(res);
      resultChipOf[gid] = ch;
    }
    if (plan.groups.empty() || plan.groups.back().coupled || plan.groups.back().chip != ch) {
      IndependentGroupSpec gs;
      gs.groupIndex = int64_t(plan.groups.size());
      gs.chip = ch;
      gs.chips = {ch};
      gs.stateGen = stateGenOfChip[ch]++;
      gs.epoch = gs.groupIndex;
      plan.groups.push_back(std::move(gs));
    }
    opToGroup[i] = plan.groups.back().groupIndex;
    plan.groups.back().opIndices.push_back(int64_t(i));
  }
  if (auto layout = module->getAttrOfType<DictionaryAttr>("tsp.layout")) {
    if (auto nc = layout.getAs<IntegerAttr>("num_chips"))
      maxChip = std::max(maxChip, nc.getInt() - 1);
  }
  plan.chips = maxChip + 1;
  if (plan.groups.empty())
    return module.emitError("independent timing requires at least one non-remat operation");

  DenseMap<int64_t, int64_t> defGroupOfVal;
  for (const auto &gs : plan.groups)
    for (int64_t opIdx : gs.opIndices)
      for (Value r : plan.tileOps[opIdx]->getResults())
        defGroupOfVal[globalIdOf.at(r)] = gs.groupIndex;

  auto localChipIndex = [](const IndependentGroupSpec &gs, int64_t physChip) -> int64_t {
    for (auto [idx, c] : llvm::enumerate(gs.chips))
      if (c == physChip)
        return int64_t(idx);
    return 0;
  };

  // Determine inputs per group and inter-group / final outputs.
  DenseMap<int64_t, DenseSet<int64_t>> groupOutSeen, groupInSeen;
  std::set<std::tuple<int64_t, int64_t, int64_t>> seenXfer;
  for (auto &gs : plan.groups) {
    for (int64_t opIdx : gs.opIndices) {
      Operation *op = plan.tileOps[opIdx];
      for (Value v : op->getOperands()) {
        Operation *def = v.getDefiningOp();
        if (def && isRematTileOp(def, state))
          continue;
        int64_t gv = globalIdOf.at(v);
        if (groupInSeen[gs.groupIndex].insert(gv).second) {
          // Only import values defined outside this group (entry args or earlier groups).
          auto it = defGroupOfVal.find(gv);
          if (it == defGroupOfVal.end() || it->second != gs.groupIndex)
            gs.inputGlobalIds.push_back(gv);
        }
        auto it = defGroupOfVal.find(gv);
        if (it != defGroupOfVal.end() && it->second != gs.groupIndex) {
          int64_t fromGrp = it->second;
          auto &srcGrp = plan.groups[fromGrp];
          if (groupOutSeen[fromGrp].insert(gv).second) {
            srcGrp.outputGlobalIds.push_back(gv);
            if (srcGrp.coupled)
              srcGrp.outputLocalChips.push_back(localChipIndex(srcGrp, resultChipOf.at(gv)));
          }
          int64_t fromCh = resultChipOf.count(gv) ? resultChipOf.at(gv) : srcGrp.chip;
          int64_t toCh = gs.coupled ? fromCh : gs.chip;
          if (!llvm::is_contained(gs.chips, toCh))
            toCh = gs.chip;
          if (seenXfer.insert({gv, fromGrp, gs.groupIndex}).second)
            plan.transfers.push_back({gv, fromGrp, gs.groupIndex, fromCh, toCh});
        }
      }
    }
  }
  for (Value v : ret.getOperands()) {
    if (!globalIdOf.count(v))
      return module.emitError("independent timing cannot return unmaterialized remat constant");
    int64_t gv = globalIdOf.at(v);
    plan.finalResultIds.push_back(gv);
    auto it = defGroupOfVal.find(gv);
    if (it != defGroupOfVal.end() && groupOutSeen[it->second].insert(gv).second) {
      auto &srcGrp = plan.groups[it->second];
      srcGrp.outputGlobalIds.push_back(gv);
      if (srcGrp.coupled)
        srcGrp.outputLocalChips.push_back(localChipIndex(srcGrp, resultChipOf.at(gv)));
    }
  }
  return plan;
}

OwningOpRef<ModuleOp> buildGroupSliceModule(ModuleOp orig, const IndependentGroupPlan &plan,
                                            const IndependentGroupSpec &group) {
  auto origFn = orig.lookupSymbol<func::FuncOp>("tile");
  MLIRContext *ctx = orig.getContext();
  Builder b(ctx);
  OwningOpRef<ModuleOp> sub = ModuleOp::create(orig.getLoc());
  if (auto sha = orig->getAttrOfType<StringAttr>("tsp_tile.machine_sha256"))
    (*sub)->setAttr("tsp_tile.machine_sha256", sha);

  SmallVector<Type> argTypes, resTypes;
  for (int64_t gv : group.inputGlobalIds)
    argTypes.push_back(plan.globalValues[gv].getType());
  for (int64_t gv : group.outputGlobalIds)
    resTypes.push_back(plan.globalValues[gv].getType());

  OpBuilder mb((*sub).getBodyRegion());
  for (auto resOp : orig.getOps<tile::ResidentOp>())
    mb.clone(*resOp.getOperation());

  auto subFn = mb.create<func::FuncOp>(origFn.getLoc(), "tile", b.getFunctionType(argTypes, resTypes));
  Block *entry = subFn.addEntryBlock();
  IRMapping mapping;
  for (auto [idx, gv] : llvm::enumerate(group.inputGlobalIds))
    mapping.map(plan.globalValues[gv], entry->getArgument(unsigned(idx)));

  DenseMap<int64_t, int64_t> physToLocal;
  SmallVector<int64_t> localRanks;
  for (auto [idx, c] : llvm::enumerate(group.chips)) {
    physToLocal[c] = int64_t(idx);
    localRanks.push_back(int64_t(idx));
  }
  auto remapAttrs = [&](Operation *cloned) {
    if (!group.coupled) {
      cloned->removeAttr("tsp_part.chip");
      return;
    }
    if (auto ca = cloned->getAttrOfType<DenseI64ArrayAttr>("chips")) {
      SmallVector<int64_t> mapped;
      for (int64_t c : ca.asArrayRef())
        mapped.push_back(physToLocal.count(c) ? physToLocal.at(c) : c);
      cloned->setAttr("chips", b.getDenseI64ArrayAttr(mapped));
    }
    if (auto pc = cloned->getAttrOfType<IntegerAttr>("tsp_part.chip"))
      cloned->setAttr("tsp_part.chip", b.getI64IntegerAttr(physToLocal.count(pc.getInt()) ? physToLocal.at(pc.getInt()) : 0));
  };

  OpBuilder fb(entry, entry->end());
  DenseSet<StringRef> state = stateTableNames(orig);
  auto ensureRemat = [&](auto &self, Value v) -> void {
    if (mapping.contains(v))
      return;
    Operation *def = v.getDefiningOp();
    if (!def || !isRematTileOp(def, state))
      return;
    for (Value operand : def->getOperands())
      self(self, operand);
    Operation *cloned = fb.clone(*def, mapping);
    remapAttrs(cloned);
  };
  for (int64_t opIdx : group.opIndices) {
    Operation *op = plan.tileOps[opIdx];
    for (Value v : op->getOperands())
      ensureRemat(ensureRemat, v);
    Operation *cloned = fb.clone(*op, mapping);
    remapAttrs(cloned);
  }
  SmallVector<Value> rets;
  for (int64_t gv : group.outputGlobalIds)
    rets.push_back(mapping.lookup(plan.globalValues[gv]));
  fb.create<func::ReturnOp>(origFn.front().back().getLoc(), rets);
  if (group.coupled) {
    (*sub)->setAttr("tsp.layout", b.getDictionaryAttr({
        b.getNamedAttr("num_chips", b.getI64IntegerAttr(int64_t(group.chips.size()))),
        b.getNamedAttr("ranks", b.getDenseI64ArrayAttr(localRanks)),
        b.getNamedAttr("binding", b.getDenseI64ArrayAttr(localRanks)),
        b.getNamedAttr("timing", b.getStringAttr("coupled")),
        b.getNamedAttr("output_chips", b.getDenseI64ArrayAttr(group.outputLocalChips)),
    }));
  }
  return sub;
}

static LogicalResult verifyRecord(ModuleOp module, DictionaryAttr actual, int64_t revision);

static LogicalResult verifyCausalDispatch(ModuleOp module, DictionaryAttr actual, int64_t revision) {
  auto branches = actual.getAs<ArrayAttr>("branches");
  auto variants = actual.getAs<ArrayAttr>("variants");
  auto recorded = actual.getAs<IntegerAttr>("revision");
  auto pages = actual.getAs<IntegerAttr>("pages");
  if (actual.size() != 5 || !branches || !variants || variants.size() < 2 || !recorded ||
      recorded.getInt() != revision || !pages)
    return module.emitError("invalid causal dispatch");
  int64_t total = 0;
  for (Attribute value : variants) {
    auto variant = dyn_cast<DictionaryAttr>(value);
    auto count = variant ? variant.getAs<IntegerAttr>("pages") : IntegerAttr();
    auto format = variant ? variant.getAs<StringAttr>("format") : StringAttr();
    if (!count || (format && format.getValue() != "stream"))
      return module.emitError("invalid causal dispatch variant");
    if (failed(verifyRecord(module, variant, revision)))
      return failure();
    total += count.getInt();
  }
  if (total != pages.getInt())
    return module.emitError("causal dispatch page count mismatch");
  llvm::StringSet<> names;
  SmallVector<int64_t> layoutOf(variants.size(), 0);
  for (Attribute value : branches) {
    auto branch = dyn_cast<DictionaryAttr>(value);
    auto name = branch ? branch.getAs<StringAttr>("name") : StringAttr();
    auto masks = branch ? branch.getAs<DenseI64ArrayAttr>("offline_masks") : DenseI64ArrayAttr();
    auto layout = branch ? branch.getAs<IntegerAttr>("layout") : IntegerAttr();
    auto variant = branch ? branch.getAs<IntegerAttr>("variant") : IntegerAttr();
    if (!name || !masks || !layout || !variant || branch.size() != 4 || name.getValue().empty() ||
        !names.insert(name.getValue()).second)
      return module.emitError("invalid causal dispatch branch");
    const int64_t index = variant.getInt(), chosen = layout.getInt();
    if (index < 0 || index >= int64_t(variants.size()) || (chosen != kNarrowLayout && chosen != kWideLayout) ||
        !llvm::is_contained(masks.asArrayRef(), chosen) || (layoutOf[index] && layoutOf[index] != chosen) ||
        !usesLayout(cast<DictionaryAttr>(variants[index]), chosen))
      return module.emitError("causal branch ") << name.getValue() << " is dispatched to a layout it does not allow";
    layoutOf[index] = chosen;
  }
  llvm::sort(layoutOf);
  if (!layoutOf.front() || std::adjacent_find(layoutOf.begin(), layoutOf.end()) != layoutOf.end())
    return module.emitError("causal dispatch has an unused or repeated variant");
  return success();
}

static LogicalResult verifyRecord(ModuleOp module, DictionaryAttr actual, int64_t revision) {
  if (auto fmt = actual.getAs<StringAttr>("format")) {
    if (fmt.getValue() == "system")
      return verifySystemSchedule(module, actual, revision);
    if (fmt.getValue() == "independent_groups")
      return verifyIndependentGroups(module, actual, revision);
    if (fmt.getValue() == "causal_dispatch")
      return verifyCausalDispatch(module, actual, revision);
  }
  if (actual.getAs<ArrayAttr>("launches"))
    return verifyStream(module, actual, revision);
  auto limit = actual.getAs<IntegerAttr>("image_limit");
  if (limit && !limit.getType().isSignlessInteger(64))
    return module.emitError("invalid image limit");
  int64_t limitVal = limit ? limit.getInt() : 0;
  if (actual.getAs<ArrayAttr>("images"))
    return verifyPartitionedImages(module, actual, revision, limitVal);
  return verifyReplaySingle(module, actual, revision);
}

LogicalResult verifySchedule(ModuleOp module, const Program &program) {
  auto actual = module->getAttrOfType<DictionaryAttr>("tsp.schedule");
  if (!actual)
    return module.emitError("IR-4 requires a schedule");
  if (hasWindows(module))
    return verifyWindows(module, actual, program.revision);
  int64_t floor = 0;
  if (Attribute field = actual.get("min_fetch_density")) {
    auto value = dyn_cast<IntegerAttr>(field);
    if (!value || !value.getType().isSignlessInteger(64) || value.getInt() <= 0)
      return module.emitError("invalid schedule min_fetch_density");
    floor = value.getInt();
    NamedAttrList fields(actual);
    fields.erase("min_fetch_density");
    actual = fields.getDictionary(module.getContext());
  }
  FetchFloorScope scope(floor);
  if (floor > 0 && !meetsFetchFloor(actual))
    return module.emitError("inconsistent schedule fetch_density");
  return verifyRecord(module, actual, program.revision);
}
std::unique_ptr<Pass> createSchedulePass() { return std::make_unique<SchedulePass>(); }
void registerSchedulePass() { PassRegistration<SchedulePass>(); }
} // namespace tspc::ir
