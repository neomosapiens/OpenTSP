//===- Feasibility.cpp - Native joint feasibility, causality, and recovery solver -*- C++ -*-===//
#include "tspc/IR/Feasibility.h"
#include "tspc/Tile/TileOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_map>

using namespace mlir;

namespace tspc::ir {

const char *verdictName(FeasibilityVerdict verdict) {
  switch (verdict) {
  case FeasibilityVerdict::Feasible:
    return "Feasible";
  case FeasibilityVerdict::PhysicalImpossibility:
    return "PhysicalImpossibility";
  case FeasibilityVerdict::PlanningUnresolved:
    return "PlanningUnresolved";
  }
  return "PlanningUnresolved";
}

namespace {

std::vector<int64_t> normalizedOutputs(const SlotQuery &query) {
  if (!query.outputs.empty())
    return query.outputs;
  if (query.deps.empty())
    return {};
  return {int64_t(query.deps.size()) - 1};
}

int64_t weightOf(const SlotQuery &query, int64_t node) {
  return query.weights.empty() ? 1 : query.weights[size_t(node)];
}

bool maskAllowsRange(const SlotQuery &query, int64_t v, int64_t startSlot, int64_t w) {
  if (startSlot < 0 || w <= 0 || startSlot > query.slots - w)
    return false;
  if (query.masks.empty())
    return true;
  uint64_t mask = query.masks[size_t(v)];
  for (int64_t k = 0; k < w; ++k) {
    if (startSlot + k >= 64 || ((mask >> (startSlot + k)) & 1ULL) == 0)
      return false;
  }
  return true;
}

bool hasValidPlacement(const SlotQuery &query, int64_t v) {
  int64_t w = weightOf(query, v);
  if (w <= 0)
    return false;
  for (int64_t s = 0; s <= query.slots - w; ++s) {
    if (maskAllowsRange(query, v, s, w))
      return true;
  }
  return false;
}

std::vector<uint8_t> computeNeededCone(const SlotQuery &query, llvm::ArrayRef<int64_t> outputs) {
  const int64_t n = int64_t(query.deps.size());
  std::vector<uint8_t> needed(size_t(n), 0);
  std::vector<int64_t> stack;
  auto push = [&](int64_t v) {
    if (v >= 0 && v < n && !needed[size_t(v)]) {
      needed[size_t(v)] = 1;
      stack.push_back(v);
    }
  };
  for (int64_t o : outputs)
    push(o);
  for (int64_t i = 0; i < int64_t(query.effectful.size()) && i < n; ++i)
    if (query.effectful[size_t(i)])
      push(i);
  while (!stack.empty()) {
    int64_t v = stack.back();
    stack.pop_back();
    for (int64_t p : query.deps[size_t(v)])
      push(p);
  }
  return needed;
}

bool trySerialSlotConstruction(const SlotQuery &query, llvm::ArrayRef<int64_t> outputs,
                               std::vector<SlotStep> &steps) {
  const int64_t n = int64_t(query.deps.size());
  const int64_t slots = query.slots;
  if (n == 0 || slots <= 0)
    return false;
  std::vector<uint8_t> needed = computeNeededCone(query, outputs);
  for (int64_t i = 0; i < n; ++i)
    if (needed[size_t(i)] && !hasValidPlacement(query, i))
      return false;

  std::vector<int64_t> lastUse(n, -1);
  for (int64_t i = 0; i < n; ++i) {
    if (!needed[size_t(i)])
      continue;
    for (int64_t p : query.deps[i]) {
      if (p < 0 || p >= i)
        return false; // non-topological DAG requires reordering first
      lastUse[p] = i;
    }
  }
  std::vector<uint8_t> isOutput(n, 0);
  for (int64_t o : outputs) {
    if (o < 0 || o >= n)
      return false;
    isOutput[o] = 1;
  }

  std::vector<int64_t> slotOf(n, -1);
  std::vector<int64_t> occupant(slots, -1);
  steps.clear();
  steps.reserve(size_t(2 * n));

  for (int64_t i = 0; i < n; ++i) {
    if (!needed[size_t(i)])
      continue;
    int64_t wi = weightOf(query, i);
    int64_t chosen = -1;
    for (int64_t s = 0; s <= slots - wi; ++s) {
      if (!maskAllowsRange(query, i, s, wi))
        continue;
      bool freeRange = true;
      for (int64_t k = 0; k < wi; ++k) {
        if (occupant[s + k] >= 0) {
          freeRange = false;
          break;
        }
      }
      if (freeRange) {
        chosen = s;
        break;
      }
    }
    if (chosen < 0)
      return false;

    for (int64_t k = 0; k < wi; ++k)
      occupant[chosen + k] = i;
    slotOf[i] = chosen;
    steps.push_back({/*isDrop=*/false, i, chosen});

    // Drop dependencies whose last consumer was `i` (sorted/unique to avoid double drops).
    llvm::SmallVector<int64_t, 8> seenParents;
    for (int64_t p : query.deps[i]) {
      if (llvm::is_contained(seenParents, p))
        continue;
      seenParents.push_back(p);
      if (lastUse[p] == i && !isOutput[p]) {
        int64_t s = slotOf[p];
        int64_t wp = weightOf(query, p);
        steps.push_back({/*isDrop=*/true, p, s});
        for (int64_t k = 0; k < wp; ++k)
          occupant[s + k] = -1;
        slotOf[p] = -1;
      }
    }
    if (lastUse[i] < 0 && !isOutput[i]) {
      steps.push_back({/*isDrop=*/true, i, chosen});
      for (int64_t k = 0; k < wi; ++k)
        occupant[chosen + k] = -1;
      slotOf[i] = -1;
    }
  }
  return true;
}

bool tryCheckpointRematConstruction(const SlotQuery &query, llvm::ArrayRef<int64_t> outputs,
                                    std::vector<SlotStep> &steps) {
  const int64_t n = int64_t(query.deps.size());
  const int64_t slots = query.slots;
  if (!query.allowReplay || n <= 0 || slots < 2 || n > 2048)
    return false;
  if (!query.weights.empty()) {
    for (int64_t i = 0; i < n; ++i)
      if (query.weights[size_t(i)] != 1)
        return false;
  }
  for (int64_t i = 0; i < n; ++i) {
    if (i < int64_t(query.effectful.size()) && query.effectful[size_t(i)])
      return false;
    if (!query.masks.empty()) {
      for (int64_t s = 0; s < slots; ++s) {
        if (s >= 64 || ((query.masks[size_t(i)] >> s) & 1ULL) == 0)
          return false;
      }
    }
  }

  // Compute topological order (reject cycles cleanly) and backward-cone size weights.
  std::vector<SmallVector<int64_t, 4>> uniqDeps(static_cast<size_t>(n));
  std::vector<SmallVector<int64_t, 4>> succs(static_cast<size_t>(n));
  std::vector<int64_t> indeg(size_t(n), 0);
  std::vector<int64_t> remOutUses(size_t(n), 0);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t p : query.deps[size_t(i)]) {
      if (p < 0 || p >= n || p == i)
        return false;
      if (!llvm::is_contained(uniqDeps[size_t(i)], p)) {
        uniqDeps[size_t(i)].push_back(p);
        succs[size_t(p)].push_back(i);
        ++indeg[size_t(i)];
        ++remOutUses[size_t(p)];
      }
    }
  }
  std::vector<int64_t> topo;
  topo.reserve(size_t(n));
  std::deque<int64_t> q;
  for (int64_t i = 0; i < n; ++i)
    if (indeg[size_t(i)] == 0)
      q.push_back(i);
  while (!q.empty()) {
    int64_t u = q.front();
    q.pop_front();
    topo.push_back(u);
    for (int64_t v : succs[size_t(u)]) {
      if (--indeg[size_t(v)] == 0)
        q.push_back(v);
    }
  }
  if (int64_t(topo.size()) != n)
    return false;

  std::vector<int64_t> recompCost(size_t(n), 1);
  for (int64_t u : topo) {
    int64_t c = 1;
    for (int64_t p : uniqDeps[size_t(u)])
      c = std::min<int64_t>(1LL << 30, c + recompCost[size_t(p)]);
    recompCost[size_t(u)] = c;
  }

  std::vector<uint8_t> isOutput(size_t(n), 0);
  for (int64_t o : outputs) {
    if (o < 0 || o >= n)
      return false;
    isOutput[size_t(o)] = 1;
  }

  std::vector<int64_t> sortedOutputs(outputs.begin(), outputs.end());
  llvm::sort(sortedOutputs);
  sortedOutputs.erase(std::unique(sortedOutputs.begin(), sortedOutputs.end()), sortedOutputs.end());
  std::stable_sort(sortedOutputs.begin(), sortedOutputs.end(), [&](int64_t a, int64_t b) {
    return recompCost[size_t(a)] > recompCost[size_t(b)];
  });

  std::vector<int64_t> occupant(size_t(slots), -1);
  std::vector<int64_t> slotOf(size_t(n), -1);
  std::vector<int64_t> pinnedCount(size_t(n), 0);
  std::vector<uint8_t> firstEmitted(size_t(n), 0);
  int64_t liveCount = 0;
  const int64_t maxSteps = std::max<int64_t>(20000, 32 * n * n);
  steps.clear();

  auto dropNode = [&](int64_t u) {
    int64_t s = slotOf[size_t(u)];
    steps.push_back({/*isDrop=*/true, u, s});
    occupant[size_t(s)] = -1;
    slotOf[size_t(u)] = -1;
    --liveCount;
  };
  auto evictOne = [&]() -> bool {
    int64_t bestU = -1;
    std::tuple<int, int, int64_t> bestKey{2, 2, std::numeric_limits<int64_t>::max()};
    for (int64_t s = 0; s < slots; ++s) {
      int64_t u = occupant[size_t(s)];
      if (u < 0 || pinnedCount[size_t(u)] > 0)
        continue;
      int outPenalty = isOutput[size_t(u)] ? 1 : 0;
      int usePenalty = remOutUses[size_t(u)] > 0 ? 1 : 0;
      auto key = std::make_tuple(outPenalty, usePenalty, recompCost[size_t(u)]);
      if (key < bestKey) {
        bestKey = key;
        bestU = u;
      }
    }
    if (bestU < 0)
      return false;
    dropNode(bestU);
    return true;
  };

  auto ensureLive = [&](auto &self, int64_t v) -> bool {
    if (slotOf[size_t(v)] >= 0)
      return true;
    if (int64_t(steps.size()) >= maxSteps)
      return false;

    SmallVector<int64_t, 8> deps(uniqDeps[size_t(v)].begin(), uniqDeps[size_t(v)].end());
    std::stable_sort(deps.begin(), deps.end(), [&](int64_t a, int64_t b) {
      return recompCost[size_t(a)] > recompCost[size_t(b)];
    });

    SmallVector<int64_t, 8> myPinned;
    for (int64_t p : deps) {
      if (!self(self, p)) {
        for (int64_t mp : myPinned)
          --pinnedCount[size_t(mp)];
        return false;
      }
      ++pinnedCount[size_t(p)];
      myPinned.push_back(p);
    }
    while (liveCount >= slots) {
      if (int64_t(steps.size()) >= maxSteps || !evictOne()) {
        for (int64_t mp : myPinned)
          --pinnedCount[size_t(mp)];
        return false;
      }
    }
    int64_t freeSlot = -1;
    for (int64_t s = 0; s < slots; ++s) {
      if (occupant[size_t(s)] < 0) {
        freeSlot = s;
        break;
      }
    }
    for (int64_t mp : myPinned)
      --pinnedCount[size_t(mp)];
    if (freeSlot < 0)
      return false;

    steps.push_back({/*isDrop=*/false, v, freeSlot});
    occupant[size_t(freeSlot)] = v;
    slotOf[size_t(v)] = freeSlot;
    ++liveCount;

    if (!firstEmitted[size_t(v)]) {
      firstEmitted[size_t(v)] = 1;
      for (int64_t p : deps)
        if (remOutUses[size_t(p)] > 0)
          --remOutUses[size_t(p)];
    }
    for (int64_t p : deps) {
      if (slotOf[size_t(p)] >= 0 && pinnedCount[size_t(p)] == 0 && !isOutput[size_t(p)] &&
          remOutUses[size_t(p)] == 0) {
        dropNode(p);
      }
    }
    return true;
  };

  for (int64_t o : sortedOutputs) {
    if (!ensureLive(ensureLive, o))
      return false;
    ++pinnedCount[size_t(o)];
  }
  return true;
}

struct PackedKey {
  std::vector<int32_t> live;
  std::vector<uint64_t> done;

  bool operator==(const PackedKey &other) const { return live == other.live && done == other.done; }
};

struct PackedKeyHash {
  size_t operator()(const PackedKey &k) const {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
      h ^= v;
      h *= 1099511628211ULL;
    };
    for (int32_t x : k.live)
      mix(uint64_t(uint32_t(x)));
    for (uint64_t w : k.done)
      mix(w);
    return size_t(h);
  }
};

struct ParentLink {
  int32_t prevState = -1;
  SlotStep action;
};

SlotSolution runBfsSearch(const SlotQuery &query, llvm::ArrayRef<int64_t> outputs, int64_t stateBudget) {
  const int64_t n = int64_t(query.deps.size());
  const int64_t slots = query.slots;
  const int64_t wordCount = (n + 63) / 64;
  std::vector<uint8_t> needed = computeNeededCone(query, outputs);
  std::vector<bool> trackDone(n, false);
  std::vector<int64_t> effOrder;
  for (int64_t i = 0; i < n; ++i) {
    bool eff = i < int64_t(query.effectful.size()) && query.effectful[i];
    if (eff)
      effOrder.push_back(i);
    if (!query.allowReplay || eff)
      trackDone[i] = true;
  }
  std::vector<int64_t> prevEff(n, -1);
  for (size_t k = 1; k < effOrder.size(); ++k)
    prevEff[effOrder[k]] = effOrder[k - 1];

  PackedKey start;
  start.live.assign(size_t(slots), -1);
  start.done.assign(size_t(wordCount), 0);

  std::vector<PackedKey> states;
  std::vector<ParentLink> parents;
  std::unordered_map<PackedKey, int32_t, PackedKeyHash> visited;
  states.reserve(4096);
  parents.reserve(4096);
  visited.reserve(4096);

  states.push_back(start);
  parents.push_back({-1, {}});
  visited.emplace(start, 0);

  std::deque<int32_t> queue;
  queue.push_back(0);
  int64_t explored = 0;

  auto isGoal = [&](const PackedKey &k) {
    for (int64_t o : outputs) {
      if (!llvm::is_contained(k.live, int32_t(o)))
        return false;
    }
    for (int64_t e : effOrder) {
      if (!((k.done[size_t(e) / 64] >> (e % 64)) & 1ULL))
        return false;
    }
    return true;
  };

  auto hasBit = [&](const PackedKey &k, int64_t node) {
    return ((k.done[size_t(node) / 64] >> (node % 64)) & 1ULL) != 0;
  };
  auto setBit = [&](PackedKey &k, int64_t node) { k.done[size_t(node) / 64] |= (1ULL << (node % 64)); };

  // Even an unlimited search ends where the machine would run out of memory. A state is stored twice.
  const size_t stateBytes = 2 * (sizeof(PackedKey) + size_t(slots) * sizeof(int32_t) + size_t(wordCount) * 8) + 64;
  const size_t maxStates = std::max<size_t>(4096, (size_t(1) << 30) / stateBytes);

  while (!queue.empty()) {
    if (states.size() >= maxStates) {
      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::PlanningUnresolved;
      sol.exploredStates = explored;
      sol.budgetExhausted = true;
      sol.reason = "search stopped after storing " + std::to_string(states.size()) + " states (1 GiB)";
      return sol;
    }
    if (stateBudget > 0 && explored >= stateBudget) {
      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::PlanningUnresolved;
      sol.exploredStates = explored;
      sol.budgetExhausted = true;
      sol.reason = "search budget exhausted before exploring complete finite-state space";
      return sol;
    }
    int32_t curIdx = queue.front();
    queue.pop_front();
    ++explored;

    // Copy out by value because appending to `states` may reallocate storage.
    const PackedKey cur = states[curIdx];
    if (isGoal(cur)) {
      std::vector<SlotStep> path;
      for (int32_t p = curIdx; parents[p].prevState >= 0; p = parents[p].prevState)
        path.push_back(parents[p].action);
      std::reverse(path.begin(), path.end());

      std::vector<int64_t> emitCounts(n, 0);
      bool usedReplay = false;
      for (const SlotStep &st : path)
        if (!st.isDrop && ++emitCounts[st.node] > 1)
          usedReplay = true;

      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::Feasible;
      sol.steps = std::move(path);
      sol.exploredStates = explored;
      sol.usedReplay = usedReplay;
      return sol;
    }

    bool memoryExhausted = false;
    auto tryPush = [&](PackedKey next, SlotStep action) {
      if (visited.count(next))
        return;
      if (states.size() >= maxStates) {
        memoryExhausted = true;
        return;
      }
      int32_t nextIdx = int32_t(states.size());
      visited.emplace(next, nextIdx);
      states.push_back(std::move(next));
      parents.push_back({curIdx, action});
      queue.push_back(nextIdx);
    };

    for (int64_t s = 0; s < slots && !memoryExhausted; ++s) {
      int32_t occupant = cur.live[s];
      if (occupant >= 0 && (s == 0 || cur.live[s - 1] != occupant)) {
        int64_t w = weightOf(query, occupant);
        PackedKey next = cur;
        for (int64_t k = 0; k < w && s + k < slots; ++k)
          if (next.live[s + k] == occupant)
            next.live[s + k] = -1;
        tryPush(std::move(next), {/*isDrop=*/true, int64_t(occupant), s});
      }
    }
    for (int64_t v = 0; v < n && !memoryExhausted; ++v) {
      if (!needed[size_t(v)])
        continue;
      if (llvm::is_contained(cur.live, int32_t(v)))
        continue;
      if (trackDone[v] && hasBit(cur, v))
        continue;
      if (prevEff[v] >= 0 && !hasBit(cur, prevEff[v]))
        continue;
      bool depsReady = true;
      for (int64_t p : query.deps[v]) {
        if (!llvm::is_contained(cur.live, int32_t(p))) {
          depsReady = false;
          break;
        }
      }
      if (!depsReady)
        continue;
      int64_t w = weightOf(query, v);
      for (int64_t s = 0; s <= slots - w && !memoryExhausted; ++s) {
        if (!maskAllowsRange(query, v, s, w))
          continue;
        bool rangeFree = true;
        for (int64_t k = 0; k < w; ++k) {
          if (cur.live[s + k] >= 0) {
            rangeFree = false;
            break;
          }
        }
        if (!rangeFree)
          continue;
        PackedKey next = cur;
        for (int64_t k = 0; k < w; ++k)
          next.live[s + k] = int32_t(v);
        if (trackDone[v])
          setBit(next, v);
        tryPush(std::move(next), {/*isDrop=*/false, v, s});
      }
    }
    if (memoryExhausted) {
      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::PlanningUnresolved;
      sol.exploredStates = explored;
      sol.budgetExhausted = true;
      sol.reason = "search stopped after storing " + std::to_string(states.size()) + " states (1 GiB)";
      return sol;
    }
  }

  SlotSolution sol;
  sol.verdict = FeasibilityVerdict::PhysicalImpossibility;
  sol.exploredStates = explored;
  sol.certificate = ImpossibilityCertificate{
      "exhaustive_state_space",
      /*requiredBytes=*/int64_t(outputs.size()),
      /*availableBytes=*/slots,
      explored,
      "unpruned finite-state space exhausted with no valid schedule",
  };
  sol.reason = sol.certificate->detail;
  return sol;
}

} // namespace

bool verifySlotWitness(const SlotQuery &query, llvm::ArrayRef<SlotStep> steps, std::string &error) {
  const int64_t n = int64_t(query.deps.size());
  const int64_t slots = query.slots;
  if (slots < 0 || (!query.masks.empty() && int64_t(query.masks.size()) != n) ||
      (!query.weights.empty() && int64_t(query.weights.size()) != n)) {
    error = "invalid slot query dimensions";
    return false;
  }
  for (int64_t i = 0; i < n; ++i) {
    if (weightOf(query, i) <= 0) {
      error = "invalid non-positive weight in slot query";
      return false;
    }
  }
  auto outputs = normalizedOutputs(query);
  for (int64_t o : outputs) {
    if (o < 0 || o >= n) {
      error = "invalid output index in slot query";
      return false;
    }
  }

  std::vector<int64_t> occupant(size_t(slots), -1);
  std::vector<int64_t> emitCount(size_t(n), 0);
  int64_t lastEffNode = -1;

  for (const SlotStep &st : steps) {
    if (st.node < 0 || st.node >= n) {
      error = "illegal placement";
      return false;
    }
    int64_t w = weightOf(query, st.node);
    if (st.slot < 0 || st.slot > slots - w) {
      error = "illegal placement";
      return false;
    }
    if (st.isDrop) {
      if (st.slot > 0 && occupant[st.slot - 1] == st.node) {
        error = "wrong release";
        return false;
      }
      for (int64_t k = 0; k < w; ++k) {
        if (occupant[st.slot + k] != st.node) {
          error = "wrong release";
          return false;
        }
      }
      for (int64_t k = 0; k < w; ++k)
        occupant[st.slot + k] = -1;
      continue;
    }
    bool eff = st.node < int64_t(query.effectful.size()) && query.effectful[st.node];
    if (eff) {
      if (emitCount[st.node] >= 1) {
        error = "cannot replay effectful operation";
        return false;
      }
      if (st.node < lastEffNode) {
        error = "cannot reorder effectful operations";
        return false;
      }
      lastEffNode = st.node;
    } else if (!query.allowReplay && emitCount[st.node] >= 1) {
      error = "replay disallowed";
      return false;
    }
    if (!maskAllowsRange(query, st.node, st.slot, w)) {
      error = "illegal placement";
      return false;
    }
    for (int64_t k = 0; k < w; ++k) {
      if (occupant[st.slot + k] >= 0) {
        error = "slot overwritten";
        return false;
      }
    }
    if (llvm::is_contained(occupant, st.node)) {
      error = "duplicate live value";
      return false;
    }
    for (int64_t dep : query.deps[st.node]) {
      if (dep < 0 || dep >= n || !llvm::is_contained(occupant, dep)) {
        error = "operand not ready";
        return false;
      }
    }
    for (int64_t k = 0; k < w; ++k)
      occupant[st.slot + k] = st.node;
    ++emitCount[st.node];
  }

  for (int64_t o : outputs) {
    if (!llvm::is_contained(occupant, o)) {
      error = "lost return";
      return false;
    }
  }
  for (int64_t i = 0; i < int64_t(query.effectful.size()) && i < n; ++i) {
    if (query.effectful[i] && emitCount[i] != 1) {
      error = "missing effectful operation";
      return false;
    }
  }
  return true;
}

SlotSolution solveSlotModel(const SlotQuery &query) {
  const int64_t n = int64_t(query.deps.size());
  auto outputs = normalizedOutputs(query);
  if (query.slots < 0) {
    SlotSolution sol;
    sol.verdict = FeasibilityVerdict::PlanningUnresolved;
    sol.reason = "invalid negative slot count";
    return sol;
  }
  if (!query.masks.empty() && int64_t(query.masks.size()) != n) {
    SlotSolution sol;
    sol.verdict = FeasibilityVerdict::PlanningUnresolved;
    sol.reason = "mask vector size mismatch";
    return sol;
  }
  if (!query.weights.empty() && int64_t(query.weights.size()) != n) {
    SlotSolution sol;
    sol.verdict = FeasibilityVerdict::PlanningUnresolved;
    sol.reason = "weight vector size mismatch";
    return sol;
  }
  for (int64_t i = 0; i < n; ++i) {
    if (weightOf(query, i) <= 0) {
      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::PlanningUnresolved;
      sol.reason = "invalid non-positive weight in slot query";
      return sol;
    }
    for (int64_t p : query.deps[i]) {
      if (p < 0 || p >= n || p == i) {
        SlotSolution sol;
        sol.verdict = FeasibilityVerdict::PlanningUnresolved;
        sol.reason = "invalid self or out-of-range dependency";
        return sol;
      }
    }
  }

  SmallVector<int64_t, 8> uniqOutputs(outputs.begin(), outputs.end());
  llvm::sort(uniqOutputs);
  uniqOutputs.erase(std::unique(uniqOutputs.begin(), uniqOutputs.end()), uniqOutputs.end());
  for (int64_t o : uniqOutputs) {
    if (o < 0 || o >= n) {
      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::PlanningUnresolved;
      sol.reason = "invalid out-of-range output index";
      return sol;
    }
  }

  // Restrict necessary placement checks strictly to the needed cone (outputs' ancestors + required effects).
  std::vector<uint8_t> needed = computeNeededCone(query, uniqOutputs);
  for (int64_t i = 0; i < n; ++i) {
    if (!needed[size_t(i)])
      continue;
    if (!hasValidPlacement(query, i)) {
      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::PhysicalImpossibility;
      sol.certificate = ImpossibilityCertificate{
          "empty_placement_domain",
          weightOf(query, i),
          query.slots,
          0,
          "vertex has empty allowed placement mask",
      };
      sol.reason = sol.certificate->detail;
      return sol;
    }
  }

  int64_t totalOutWeight = 0;
  bool overflow = false;
  for (int64_t o : uniqOutputs) {
    int64_t wo = weightOf(query, o);
    if (__builtin_add_overflow(totalOutWeight, wo, &totalOutWeight)) {
      overflow = true;
      break;
    }
  }
  if (overflow || query.slots < totalOutWeight) {
    SlotSolution sol;
    sol.verdict = FeasibilityVerdict::PhysicalImpossibility;
    sol.certificate = ImpossibilityCertificate{
        "output_arity_exceeds_slots",
        overflow ? INT64_MAX : totalOutWeight,
        query.slots,
        0,
        "required live outputs exceed available scratch slots",
    };
    sol.reason = sol.certificate->detail;
    return sol;
  }

  // Optional search phase (bounded when optionalBudget > 0).
  bool optStalled = false;
  if (query.optionalBudget <= 0) {
    std::vector<SlotStep> serialSteps;
    if (trySerialSlotConstruction(query, outputs, serialSteps)) {
      std::string err;
      if (verifySlotWitness(query, serialSteps, err)) {
        SlotSolution sol;
        sol.verdict = FeasibilityVerdict::Feasible;
        sol.steps = std::move(serialSteps);
        sol.exploredStates = 1;
        return sol;
      }
    }
    if (query.hardBudget <= 0 || query.hardBudget >= n) {
      std::vector<SlotStep> ckptSteps;
      if (tryCheckpointRematConstruction(query, outputs, ckptSteps)) {
        std::string err;
        if (verifySlotWitness(query, ckptSteps, err)) {
          SlotSolution sol;
          sol.verdict = FeasibilityVerdict::Feasible;
          sol.steps = std::move(ckptSteps);
          sol.exploredStates = int64_t(sol.steps.size());
          std::vector<int64_t> counts(size_t(n), 0);
          for (const SlotStep &st : sol.steps)
            if (!st.isDrop && ++counts[size_t(st.node)] > 1)
              sol.usedReplay = true;
          return sol;
        }
      }
    }
  } else {
    SlotSolution opt = runBfsSearch(query, outputs, query.optionalBudget);
    if (opt.verdict == FeasibilityVerdict::Feasible)
      return opt;
    if (opt.verdict == FeasibilityVerdict::PhysicalImpossibility)
      return opt;
    optStalled = true;
  }

  if (!query.useMandatory) {
    SlotSolution sol;
    sol.verdict = FeasibilityVerdict::PlanningUnresolved;
    sol.optionalStalled = true;
    sol.reason = "optional search stalled and mandatory route disabled";
    return sol;
  }

  // Mandatory route: try O(N) serial construction and scalable checkpoint remat before bounded/complete BFS.
  std::vector<SlotStep> serialSteps;
  if (trySerialSlotConstruction(query, outputs, serialSteps)) {
    std::string err;
    if (verifySlotWitness(query, serialSteps, err)) {
      SlotSolution sol;
      sol.verdict = FeasibilityVerdict::Feasible;
      sol.steps = std::move(serialSteps);
      sol.optionalStalled = optStalled;
      sol.usedMandatory = true;
      return sol;
    }
  }
  if (query.hardBudget <= 0 || query.hardBudget >= n) {
    std::vector<SlotStep> ckptSteps;
    if (tryCheckpointRematConstruction(query, outputs, ckptSteps)) {
      std::string err;
      if (verifySlotWitness(query, ckptSteps, err)) {
        SlotSolution sol;
        sol.verdict = FeasibilityVerdict::Feasible;
        sol.steps = std::move(ckptSteps);
        sol.optionalStalled = optStalled;
        sol.usedMandatory = true;
        sol.exploredStates = int64_t(sol.steps.size());
        std::vector<int64_t> counts(size_t(n), 0);
        for (const SlotStep &st : sol.steps)
          if (!st.isDrop && ++counts[size_t(st.node)] > 1)
            sol.usedReplay = true;
        return sol;
      }
    }
  }

  SlotSolution mandatory = runBfsSearch(query, outputs, query.hardBudget);
  mandatory.optionalStalled = optStalled;
  if (mandatory.verdict == FeasibilityVerdict::Feasible) {
    mandatory.usedMandatory = true;
    std::string err;
    if (!verifySlotWitness(query, mandatory.steps, err)) {
      SlotSolution invalid;
      invalid.verdict = FeasibilityVerdict::PlanningUnresolved;
      invalid.reason = "internal self-check failed: " + err;
      return invalid;
    }
  }
  return mandatory;
}

bool verifyCausalStrategy(const CausalQuery &query, const CausalSolution &candidate, std::string &error) {
  if (query.branches.empty()) {
    error = "empty causal branch set";
    return false;
  }
  if (candidate.chosenOfflineLayouts.size() != query.branches.size()) {
    error = "chosen offline layout count mismatch";
    return false;
  }

  if (query.revealStep > 0) {
    int64_t first = candidate.chosenOfflineLayouts[0];
    for (size_t b = 1; b < query.branches.size(); ++b) {
      if (candidate.chosenOfflineLayouts[b] != first) {
        error = "non-causal offline layout differs across observationally indistinguishable branches";
        return false;
      }
    }
  }

  for (size_t b = 0; b < query.branches.size(); ++b) {
    const CausalBranch &branch = query.branches[b];
    int64_t layout = candidate.chosenOfflineLayouts[b];
    if (!llvm::is_contained(branch.offlineMasks, layout)) {
      error = "chosen offline layout disallowed by branch " + branch.name;
      return false;
    }
    for (const CausalAction &act : branch.actions) {
      for (int64_t req : act.requiredInputs) {
        if (req < 0 || req >= int64_t(branch.inputAvailableStep.size())) {
          error = "out-of-range input referenced by action in branch " + branch.name;
          return false;
        }
        if (branch.inputAvailableStep[req] > act.step) {
          error = "action at step " + std::to_string(act.step) + " uses future input " + std::to_string(req) +
                  " available at step " + std::to_string(branch.inputAvailableStep[req]);
          return false;
        }
      }
    }
  }
  return true;
}

CausalSolution solveCausalStrategy(const CausalQuery &query) {
  CausalSolution sol;
  if (query.branches.empty()) {
    sol.verdict = FeasibilityVerdict::PlanningUnresolved;
    sol.reason = "no branches provided";
    return sol;
  }

  // First check action causality per branch (cannot read future inputs).
  for (const CausalBranch &branch : query.branches) {
    for (const CausalAction &act : branch.actions) {
      for (int64_t req : act.requiredInputs) {
        if (req < 0 || req >= int64_t(branch.inputAvailableStep.size()) ||
            branch.inputAvailableStep[req] > act.step) {
          sol.verdict = FeasibilityVerdict::PhysicalImpossibility;
          sol.certificate = ImpossibilityCertificate{
              "future_input_dependency",
              act.step,
              req >= 0 && req < int64_t(branch.inputAvailableStep.size()) ? branch.inputAvailableStep[req] : -1,
              0,
              "action depends on future input under causal semantics",
          };
          sol.reason = sol.certificate->detail;
          return sol;
        }
      }
    }
  }

  // One layout for every branch is always causal and needs one schedule.
  for (int64_t candidate : query.branches.front().offlineMasks) {
    bool common = true;
    for (size_t b = 1; b < query.branches.size(); ++b) {
      if (!llvm::is_contained(query.branches[b].offlineMasks, candidate)) {
        common = false;
        break;
      }
    }
    if (common) {
      sol.verdict = FeasibilityVerdict::Feasible;
      sol.commonOfflineLayout = candidate;
      sol.chosenOfflineLayouts.assign(query.branches.size(), candidate);
      return sol;
    }
  }

  // Branches revealed before launch may each have their own. commonOfflineLayout stays -1.
  if (query.revealStep <= 0) {
    for (const CausalBranch &branch : query.branches) {
      if (branch.offlineMasks.empty()) {
        sol.verdict = FeasibilityVerdict::PhysicalImpossibility;
        sol.certificate = ImpossibilityCertificate{
            "no_common_causal_offline_layout", 1, 0, 0, "branch has empty layout domain"};
        sol.reason = sol.certificate->detail;
        return sol;
      }
      sol.chosenOfflineLayouts.push_back(branch.offlineMasks.front());
    }
    sol.verdict = FeasibilityVerdict::Feasible;
    return sol;
  }

  sol.verdict = FeasibilityVerdict::PhysicalImpossibility;
  sol.certificate = ImpossibilityCertificate{
      "no_common_causal_offline_layout",
      int64_t(query.branches.size()),
      0,
      int64_t(query.branches.front().offlineMasks.size()),
      "observationally indistinguishable branches share no common offline layout",
  };
  sol.reason = sol.certificate->detail;
  return sol;
}

std::optional<ImpossibilityCertificate> proveByteBound(const ByteQuery &query) {
  int64_t total = 0;
  for (int64_t bytes : query.pinnedBytes)
    if (bytes <= 0 || llvm::AddOverflow(total, bytes, total))
      return std::nullopt;
  if (query.capacityBytes <= 0 || total <= query.capacityBytes)
    return std::nullopt;
  return ImpossibilityCertificate{
      "necessary_byte_bound",
      total,
      query.capacityBytes,
      0,
      "mandatory pinned persistent state requires " + std::to_string(total) + " input bytes > physical chip SRAM " +
          std::to_string(query.capacityBytes) + " bytes",
  };
}

bool validateCertificate(const ImpossibilityCertificate &cert, bool budgetExhausted, std::string &error,
                         const SlotQuery *slotQuery, const CausalQuery *causalQuery, const ByteQuery *byteQuery) {
  if (budgetExhausted) {
    error = "cannot claim PhysicalImpossibility after budget exhaustion";
    return false;
  }
  if (cert.detail.empty()) {
    error = "impossibility certificate must include non-empty detail";
    return false;
  }
  if (cert.kind == "input_cone_exceeds_sram") {
    error = "unsound impossibility certificate kind: input_cone_exceeds_sram";
    return false;
  }

  std::optional<ImpossibilityCertificate> proof;
  StringRef needed;
  bool supplied = false;
  if (cert.kind == "necessary_byte_bound") {
    needed = "byte_query";
    if ((supplied = byteQuery != nullptr))
      proof = proveByteBound(*byteQuery);
  } else if (cert.kind == "exhaustive_state_space" || cert.kind == "empty_placement_domain" ||
             cert.kind == "output_arity_exceeds_slots") {
    needed = "slot_query";
    if ((supplied = slotQuery != nullptr))
      proof = solveSlotModel(*slotQuery).certificate;
  } else if (cert.kind == "no_common_causal_offline_layout" || cert.kind == "future_input_dependency") {
    needed = "causal_query";
    if ((supplied = causalQuery != nullptr))
      proof = solveCausalStrategy(*causalQuery).certificate;
  } else {
    error = "unknown impossibility certificate kind: " + cert.kind;
    return false;
  }
  if (!supplied) {
    error = cert.kind + " certificate has no " + needed.str() + " to prove it";
    return false;
  }
  if (!proof || proof->kind != cert.kind) {
    error = cert.kind + " certificate contradicted by supplied " + needed.str();
    return false;
  }
  if (std::tie(proof->requiredBytes, proof->availableBytes, proof->exploredStates) !=
      std::tie(cert.requiredBytes, cert.availableBytes, cert.exploredStates)) {
    error = cert.kind + " certificate figures differ from supplied " + needed.str();
    return false;
  }
  return true;
}

bool isEffectfulTileOp(Operation *op, ModuleOp module) {
  if (isa<tile::CommitOp, tile::StateLoadOp, tile::StateStoreOp, tile::WriteRowOp, tile::LoadSlotOp>(op))
    return true;
  StringRef sym;
  if (auto l = dyn_cast<tile::LoadOp>(op))
    sym = l.getTable();
  else if (auto m = dyn_cast<tile::MatvecOp>(op))
    sym = m.getWeight();
  else if (auto g = dyn_cast<tile::GatherMatvecOp>(op))
    sym = g.getWeight();
  if (!sym.empty() && module) {
    if (auto res = module.lookupSymbol<tile::ResidentOp>(sym))
      return res.getRole() == "state";
  }
  return false;
}

bool hasTileEffects(ModuleOp module) {
  for (auto res : module.getOps<tile::ResidentOp>())
    if (res.getRole() == "state")
      return true;
  auto fn = module.lookupSymbol<func::FuncOp>("tile");
  if (!fn || fn.empty())
    return false;
  for (Operation &op : fn.front()) {
    if (isa<func::ReturnOp>(op))
      continue;
    if (isEffectfulTileOp(&op, module))
      return true;
  }
  return false;
}

std::vector<int64_t> computeMinPeakOrder(Block &body) {
  SmallVector<Operation *> ops;
  for (Operation &op : body)
    if (!isa<func::ReturnOp>(op))
      ops.push_back(&op);
  const int64_t n = int64_t(ops.size());
  if (n <= 1) {
    std::vector<int64_t> trivial(size_t(n), 0);
    std::iota(trivial.begin(), trivial.end(), 0);
    return trivial;
  }

  DenseMap<Value, int64_t> producer;
  DenseMap<Operation *, int64_t> opIdx;
  for (int64_t i = 0; i < n; ++i) {
    opIdx[ops[i]] = i;
    for (Value r : ops[i]->getResults())
      producer[r] = i;
  }

  ModuleOp mod = dyn_cast_or_null<ModuleOp>(body.getParentOp()->getParentOp());
  auto isConstOp = [&](int64_t i) { return isa<arith::ConstantOp>(ops[i]); };
  auto isTransient = [&](int64_t i) {
    if (isConstOp(i))
      return false;
    for (Value r : ops[i]->getResults())
      if (isa<VectorType>(r.getType()))
        return true;
    return false;
  };

  std::vector<SmallVector<int64_t, 4>> preds{size_t(n)};
  std::vector<SmallVector<int64_t, 4>> succs{size_t(n)};
  std::vector<int64_t> indeg(size_t(n), 0);
  int64_t prevEff = -1;
  for (int64_t i = 0; i < n; ++i) {
    SmallVector<int64_t, 4> p;
    for (Value v : ops[i]->getOperands()) {
      auto it = producer.find(v);
      if (it != producer.end() && !llvm::is_contained(p, it->second))
        p.push_back(it->second);
    }
    if (isEffectfulTileOp(ops[i], mod)) {
      if (prevEff >= 0 && !llvm::is_contained(p, prevEff))
        p.push_back(prevEff);
      prevEff = i;
    }
    for (int64_t q : p) {
      preds[i].push_back(q);
      succs[q].push_back(i);
    }
    indeg[i] = int64_t(p.size());
  }

  std::vector<uint8_t> isReturned(size_t(n), 0);
  if (auto ret = dyn_cast<func::ReturnOp>(body.back())) {
    for (Value v : ret.getOperands()) {
      auto it = producer.find(v);
      if (it != producer.end())
        isReturned[it->second] = 1;
    }
  }

  // Greedy Sethi-Ullman / minimum-live-pressure priority order.
  std::vector<int64_t> remUses(size_t(n), 0);
  for (int64_t i = 0; i < n; ++i) {
    SmallVector<int64_t, 4> uniq;
    for (Value v : ops[i]->getOperands()) {
      auto it = producer.find(v);
      if (it != producer.end() && !llvm::is_contained(uniq, it->second))
        uniq.push_back(it->second);
    }
    for (int64_t q : uniq)
      ++remUses[q];
  }
  for (int64_t i = 0; i < n; ++i)
    if (isReturned[i])
      ++remUses[i];

  auto runGreedy = [&]() {
    std::vector<int64_t> curIndeg = indeg;
    std::vector<int64_t> curRem = remUses;
    std::vector<int64_t> order;
    order.reserve(size_t(n));
    SmallVector<int64_t, 32> ready;
    for (int64_t i = 0; i < n; ++i)
      if (curIndeg[i] == 0)
        ready.push_back(i);

    std::vector<int64_t> emitTime(size_t(n), -1);
    while (!ready.empty()) {
      // Pick the ready op with highest score:
      // 1) constants first (0 Bank-1 cost)
      // 2) net transient slots freed (= freedTransientParents - producedTransientSlot)
      // 3) most recently produced parent (DFS-like completion of active chains)
      // 4) smaller original index
      auto bestIt = ready.begin();
      auto scoreOf = [&](int64_t idx) {
        if (!isTransient(idx))
          return std::tuple<int64_t, int64_t, int64_t, int64_t>{1, 1000, 0, -idx};
        int64_t freed = 0;
        int64_t latestParent = -1;
        SmallVector<int64_t, 4> uniq;
        for (Value v : ops[idx]->getOperands()) {
          auto it = producer.find(v);
          if (it != producer.end() && !llvm::is_contained(uniq, it->second))
            uniq.push_back(it->second);
        }
        for (int64_t q : uniq) {
          latestParent = std::max(latestParent, emitTime[q]);
          if (isTransient(q) && curRem[q] == 1)
            ++freed;
        }
        int64_t delta = freed - 1; // +freed, -1 for idx itself (unless dead immediately)
        if (curRem[idx] == 0)
          ++delta;
        return std::tuple<int64_t, int64_t, int64_t, int64_t>{0, delta, latestParent, -idx};
      };
      auto bestScore = scoreOf(*bestIt);
      for (auto it = std::next(ready.begin()); it != ready.end(); ++it) {
        auto sc = scoreOf(*it);
        if (sc > bestScore) {
          bestScore = sc;
          bestIt = it;
        }
      }
      int64_t u = *bestIt;
      ready.erase(bestIt);
      emitTime[u] = int64_t(order.size());
      order.push_back(u);

      SmallVector<int64_t, 4> uniq;
      for (Value v : ops[u]->getOperands()) {
        auto it = producer.find(v);
        if (it != producer.end() && !llvm::is_contained(uniq, it->second))
          uniq.push_back(it->second);
      }
      for (int64_t q : uniq)
        --curRem[q];
      for (int64_t v : succs[u])
        if (--curIndeg[v] == 0)
          ready.push_back(v);
    }
    return order;
  };

  auto evalPeak = [&](ArrayRef<int64_t> ord) {
    std::vector<int64_t> pos(size_t(n), 0);
    for (int64_t t = 0; t < n; ++t)
      pos[ord[t]] = t;
    std::vector<int64_t> last(size_t(n), 0);
    for (int64_t i = 0; i < n; ++i) {
      int64_t mx = pos[i];
      if (isReturned[i])
        mx = n;
      for (int64_t v : succs[i])
        mx = std::max(mx, pos[v]);
      last[i] = mx;
    }
    int64_t peak = 0;
    for (int64_t t = 0; t < n; ++t) {
      int64_t u = ord[t];
      // When issuing u at step t, u's result + every value still live (produced <= t and last >= t)
      int64_t cur = isTransient(u) ? 1 : 0;
      for (int64_t i = 0; i < n; ++i) {
        if (i != u && isTransient(i) && pos[i] < t && last[i] >= t)
          ++cur;
      }
      peak = std::max(peak, cur);
    }
    return peak;
  };

  std::vector<int64_t> bestOrder = runGreedy();
  int64_t bestPeak = evalPeak(bestOrder);

  // For small DAGs, run bounded exact branch-and-bound DP to guarantee global min peak.
  int64_t nonConst = 0;
  for (int64_t i = 0; i < n; ++i)
    if (!isa<arith::ConstantOp>(ops[i]))
      ++nonConst;

  if (n <= 64 && nonConst >= 2) {
    std::vector<uint8_t> done(size_t(n), 0);
    std::vector<int64_t> curIndeg = indeg;
    std::vector<int64_t> curRem = remUses;
    std::vector<int64_t> curOrder;
    curOrder.reserve(size_t(n));
    int64_t statesLeft = 50000;
    DenseMap<uint64_t, int64_t> bestAtMask;

    auto dfs = [&](auto &self, int64_t curLiveCount, int64_t curPeak, uint64_t doneMask) -> void {
      if (curPeak >= bestPeak || statesLeft <= 0)
        return;
      if (int64_t(curOrder.size()) == n) {
        bestPeak = curPeak;
        bestOrder = curOrder;
        return;
      }
      auto memoIt = bestAtMask.find(doneMask);
      if (memoIt != bestAtMask.end() && memoIt->second <= curPeak)
        return;
      bestAtMask[doneMask] = curPeak;
      --statesLeft;

      // Always emit ready zero-cost constants eagerly without branching.
      SmallVector<int64_t, 8> forcedConsts;
      for (int64_t i = 0; i < n; ++i) {
        if (!done[i] && curIndeg[i] == 0 && isConstOp(i)) {
          forcedConsts.push_back(i);
          done[i] = 1;
          curOrder.push_back(i);
          for (int64_t v : succs[i])
            --curIndeg[v];
        }
      }
      if (!forcedConsts.empty()) {
        uint64_t nextMask = doneMask;
        for (int64_t c : forcedConsts)
          nextMask |= (1ULL << c);
        self(self, curLiveCount, curPeak, nextMask);
        for (int64_t c : llvm::reverse(forcedConsts)) {
          for (int64_t v : succs[c])
            ++curIndeg[v];
          curOrder.pop_back();
          done[c] = 0;
        }
        return;
      }

      // Rank candidates by net release descending.
      SmallVector<int64_t, 16> cands;
      for (int64_t i = 0; i < n; ++i)
        if (!done[i] && curIndeg[i] == 0)
          cands.push_back(i);
      std::stable_sort(cands.begin(), cands.end(), [&](int64_t a, int64_t b) {
        auto netRelease = [&](int64_t idx) {
          int64_t transOut = isTransient(idx) ? 1 : 0;
          int64_t freed = 0;
          SmallVector<int64_t, 4> uq;
          for (Value v : ops[idx]->getOperands()) {
            auto it = producer.find(v);
            if (it != producer.end() && isTransient(it->second) && !llvm::is_contained(uq, it->second)) {
              uq.push_back(it->second);
              if (curRem[it->second] == 1)
                ++freed;
            }
          }
          if (transOut && curRem[idx] == 0)
            ++freed;
          return freed - transOut;
        };
        return netRelease(a) > netRelease(b);
      });
      for (int64_t u : cands) {
        int64_t transOut = isTransient(u) ? 1 : 0;
        int64_t nextLive = curLiveCount + transOut;
        int64_t peak = std::max(curPeak, nextLive);
        if (peak >= bestPeak)
          continue;

        SmallVector<int64_t, 4> uniq;
        for (Value v : ops[u]->getOperands()) {
          auto it = producer.find(v);
          if (it != producer.end() && isTransient(it->second) && !llvm::is_contained(uniq, it->second))
            uniq.push_back(it->second);
        }
        done[u] = 1;
        curOrder.push_back(u);
        for (int64_t q : uniq) {
          if (--curRem[q] == 0)
            --nextLive;
        }
        if (transOut && curRem[u] == 0)
          --nextLive;
        for (int64_t v : succs[u])
          --curIndeg[v];
        self(self, nextLive, peak, doneMask | (1ULL << u));
        for (int64_t v : succs[u])
          ++curIndeg[v];
        for (int64_t q : uniq)
          ++curRem[q];
        curOrder.pop_back();
        done[u] = 0;
      }
    };
    dfs(dfs, 0, 0, 0);
  }
  return bestOrder;
}

bool computeTileRematPlan(Block &body, ModuleOp module, int64_t sramWords, int64_t searchBudget, bool mandatoryOnly,
                          std::vector<RematPlanStep> &plan, FeasibilityVerdict &verdict,
                          std::optional<ImpossibilityCertificate> &cert, std::string &reason, bool *usedMandatory,
                          SlotQuery *query) {
  plan.clear();
  cert.reset();
  if (usedMandatory)
    *usedMandatory = false;
  if (sramWords <= 0) {
    verdict = FeasibilityVerdict::PlanningUnresolved;
    reason = "sramWords cap must be positive for rematerialization search";
    return false;
  }

  SmallVector<Operation *> ops;
  for (Operation &op : body)
    if (!isa<func::ReturnOp>(op))
      ops.push_back(&op);

  SmallVector<Value> allValues;
  DenseMap<Value, int64_t> valOrdinal;
  for (Value a : body.getArguments()) {
    valOrdinal[a] = int64_t(allValues.size());
    allValues.push_back(a);
  }
  for (Operation *op : ops) {
    for (Value r : op->getResults()) {
      valOrdinal[r] = int64_t(allValues.size());
      allValues.push_back(r);
    }
  }

  // Partition ops into Bank-0 constants (emitted once, zero Bank-1 slots) and transient Bank-1 nodes.
  SmallVector<int64_t> constOpIndices;
  SmallVector<int64_t> nodeToOp;
  DenseMap<Operation *, int64_t> opToNode;
  for (int64_t i = 0; i < int64_t(ops.size()); ++i) {
    if (isa<arith::ConstantOp>(ops[i])) {
      constOpIndices.push_back(i);
      continue;
    }
    if (ops[i]->getNumResults() != 1 || !isa<VectorType>(ops[i]->getResult(0).getType())) {
      verdict = FeasibilityVerdict::PlanningUnresolved;
      reason = "rematerialization only handles single-vector-result operations";
      return false;
    }
    opToNode[ops[i]] = int64_t(nodeToOp.size());
    nodeToOp.push_back(i);
  }

  const int64_t k = int64_t(nodeToOp.size());
  if (k == 0) {
    for (int64_t ci : constOpIndices)
      plan.push_back({false, ci});
    verdict = FeasibilityVerdict::Feasible;
    return true;
  }

  SlotQuery q;
  q.deps.resize(size_t(k));
  q.slots = sramWords;
  if (sramWords <= 64) {
    uint64_t allMask = sramWords == 64 ? ~0ULL : ((1ULL << sramWords) - 1ULL);
    q.masks.assign(size_t(k), allMask);
  }
  q.effectful.resize(size_t(k), false);
  for (int64_t v = 0; v < k; ++v) {
    Operation *op = ops[nodeToOp[v]];
    q.effectful[v] = isEffectfulTileOp(op, module);
    for (Value operand : op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (!def || isa<arith::ConstantOp>(def))
        continue;
      auto it = opToNode.find(def);
      if (it == opToNode.end()) {
        verdict = FeasibilityVerdict::PlanningUnresolved;
        reason = "rematerialization encountered non-vector intermediate";
        return false;
      }
      if (!llvm::is_contained(q.deps[v], it->second))
        q.deps[v].push_back(it->second);
    }
  }

  if (auto ret = dyn_cast<func::ReturnOp>(body.back())) {
    for (Value r : ret.getOperands()) {
      Operation *def = r.getDefiningOp();
      if (!def || isa<arith::ConstantOp>(def))
        continue;
      auto it = opToNode.find(def);
      if (it != opToNode.end() && !llvm::is_contained(q.outputs, it->second))
        q.outputs.push_back(it->second);
    }
  }
  if (q.outputs.empty()) {
    for (int64_t ci : constOpIndices)
      plan.push_back({false, ci});
    for (int64_t v = 0; v < k; ++v)
      plan.push_back({false, nodeToOp[v]});
    verdict = FeasibilityVerdict::Feasible;
    return true;
  }

  q.allowReplay = true;
  q.useMandatory = true;
  q.optionalBudget = mandatoryOnly ? 1 : 0;
  q.hardBudget = searchBudget;

  SlotSolution sol = solveSlotModel(q);
  if (query)
    *query = q;
  verdict = sol.verdict;
  cert = sol.certificate;
  reason = sol.reason;
  if (usedMandatory)
    *usedMandatory = sol.usedMandatory;
  if (sol.verdict != FeasibilityVerdict::Feasible)
    return false;

  for (int64_t ci : constOpIndices)
    plan.push_back({/*isDrop=*/false, ci});
  for (const SlotStep &st : sol.steps) {
    int64_t opIdx = nodeToOp[st.node];
    if (st.isDrop) {
      int64_t valId = valOrdinal.at(ops[opIdx]->getResult(0));
      plan.push_back({/*isDrop=*/true, valId});
    } else {
      plan.push_back({/*isDrop=*/false, opIdx});
    }
  }
  return true;
}

void computeClosedBackwardCone(Block &body, llvm::ArrayRef<int64_t> resultIndices,
                               llvm::SmallVectorImpl<int64_t> &argIndices,
                               llvm::SmallVectorImpl<int64_t> &opIndices) {
  argIndices.clear();
  opIndices.clear();
  auto ret = dyn_cast<func::ReturnOp>(body.back());
  if (!ret)
    return;

  DenseMap<Operation *, int64_t> opIdxMap;
  int64_t idx = 0;
  for (Operation &op : body)
    if (!isa<func::ReturnOp>(op))
      opIdxMap[&op] = idx++;

  DenseSet<int64_t> argSet;
  DenseSet<int64_t> opSet;
  SmallVector<Value> worklist;
  for (int64_t r : resultIndices) {
    if (r >= 0 && r < int64_t(ret.getNumOperands()))
      worklist.push_back(ret.getOperand(unsigned(r)));
  }
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (auto ba = dyn_cast<BlockArgument>(v)) {
      if (ba.getOwner() == &body)
        argSet.insert(ba.getArgNumber());
      continue;
    }
    if (Operation *def = v.getDefiningOp()) {
      auto it = opIdxMap.find(def);
      if (it == opIdxMap.end() || !opSet.insert(it->second).second)
        continue;
      for (Value in : def->getOperands())
        worklist.push_back(in);
    }
  }

  argIndices.assign(argSet.begin(), argSet.end());
  opIndices.assign(opSet.begin(), opSet.end());
  llvm::sort(argIndices);
  llvm::sort(opIndices);
}

OwningOpRef<ModuleOp> buildStreamSliceModule(ModuleOp orig, llvm::ArrayRef<int64_t> argIndices,
                                             llvm::ArrayRef<int64_t> opIndices,
                                             llvm::ArrayRef<int64_t> resultIndices,
                                             llvm::ArrayRef<Operation *> preindexedOps) {
  auto origFn = orig.lookupSymbol<func::FuncOp>("tile");
  Block &origBody = origFn.front();
  auto origRet = cast<func::ReturnOp>(origBody.back());

  SmallVector<Operation *> localOps;
  llvm::ArrayRef<Operation *> origOps = preindexedOps;
  if (origOps.empty()) {
    for (Operation &op : origBody)
      if (!isa<func::ReturnOp>(op))
        localOps.push_back(&op);
    origOps = localOps;
  }

  MLIRContext *ctx = orig.getContext();
  Builder b(ctx);
  OwningOpRef<ModuleOp> sub = ModuleOp::create(orig.getLoc());
  if (auto sha = orig->getAttrOfType<StringAttr>("tsp_tile.machine_sha256"))
    (*sub)->setAttr("tsp_tile.machine_sha256", sha);

  SmallVector<Type> argTypes, resTypes;
  argTypes.reserve(argIndices.size());
  for (int64_t a : argIndices)
    argTypes.push_back(origBody.getArgument(unsigned(a)).getType());
  resTypes.reserve(resultIndices.size());
  for (int64_t r : resultIndices)
    resTypes.push_back(origRet.getOperand(unsigned(r)).getType());

  DenseSet<StringRef> neededSyms;
  for (int64_t opIdx : opIndices) {
    Operation *op = origOps[opIdx];
    if (auto l = dyn_cast<tile::LoadOp>(op))
      neededSyms.insert(l.getTable());
    else if (auto m = dyn_cast<tile::MatvecOp>(op))
      neededSyms.insert(m.getWeight());
    else if (auto g = dyn_cast<tile::GatherMatvecOp>(op))
      neededSyms.insert(g.getWeight());
  }

  OpBuilder mb((*sub).getBodyRegion());
  for (auto resOp : orig.getOps<tile::ResidentOp>()) {
    if (neededSyms.contains(resOp.getSymName()))
      mb.clone(*resOp.getOperation());
  }

  auto subFn = mb.create<func::FuncOp>(origFn.getLoc(), "tile", b.getFunctionType(argTypes, resTypes));
  Block *entry = subFn.addEntryBlock();
  IRMapping mapping;
  for (auto [idx, origArg] : llvm::enumerate(argIndices))
    mapping.map(origBody.getArgument(unsigned(origArg)), entry->getArgument(unsigned(idx)));

  OpBuilder fb(entry, entry->end());
  for (int64_t opIdx : opIndices)
    fb.clone(*origOps[opIdx], mapping);

  SmallVector<Value> rets;
  rets.reserve(resultIndices.size());
  for (int64_t r : resultIndices)
    rets.push_back(mapping.lookup(origRet.getOperand(unsigned(r))));
  fb.create<func::ReturnOp>(origRet.getLoc(), rets);
  return sub;
}

} // namespace tspc::ir
