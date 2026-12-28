//===- Collective.cpp - Static multi-chip collective expander ---------------===//
//
// Implements one_shot, two_phase (ReduceScatter + AllGather), node-aware tree,
// direct reduce_scatter/all_gather/all_to_all, and alpha-beta auto selection.
// Every reduction matches tile_interp.py bit-for-bit across all algorithms.
//
//===----------------------------------------------------------------------===//
#include "tspc/Sched/Collective.h"
#include "tspc/Part/PartOps.h"

#include "llvm/ADT/ArrayRef.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <set>

using namespace tspc::sched;
using namespace mlir;
namespace tp = tspc::part;

namespace {

bool isClique(const Topology &topo, ArrayRef<int> physChips) {
  for (size_t i = 0; i < physChips.size(); ++i)
    for (size_t j = 0; j < physChips.size(); ++j)
      if (i != j && topo.linkTo(physChips[i], physChips[j]) < 0)
        return false;
  return true;
}

std::vector<int> computeOwners(std::optional<ArrayRef<int64_t>> countsOpt, int G, int V) {
  std::vector<int> owners;
  owners.reserve(V);
  if (countsOpt) {
    for (int g = 0; g < G; ++g)
      for (int64_t k = 0; k < (*countsOpt)[g]; ++k)
        owners.push_back(g);
  } else {
    int base = V / G, rem = V % G;
    for (int g = 0; g < G; ++g) {
      int cnt = base + (g < rem ? 1 : 0);
      for (int k = 0; k < cnt; ++k)
        owners.push_back(g);
    }
  }
  return owners;
}

thread_local int gActiveCollectiveId = -1;
struct ScopedCollectiveId {
  int prev;
  explicit ScopedCollectiveId(int id) : prev(gActiveCollectiveId) { gActiveCollectiveId = id; }
  ~ScopedCollectiveId() { gActiveCollectiveId = prev; }
};

bool sendRouted(int srcChip, int dstChip, const HS &val, const Topology &topo,
                std::vector<std::unique_ptr<Scheduler>> &chips, LinkLedger &ledger,
                std::vector<System::Transfer> &transfers, HS &out, std::string &error, int stripeIdx = 0,
                const std::set<int> &avoidNodes = {}, int relayChip = -1) {
  if (srcChip == dstChip) {
    out = val;
    return true;
  }
  std::vector<int> path;
  if (relayChip >= 0 && relayChip != srcChip && relayChip != dstChip) {
    auto p1 = topo.route(srcChip, relayChip);
    auto p2 = topo.route(relayChip, dstChip);
    if (!p1.empty() && !p2.empty()) {
      path = std::move(p1);
      path.insert(path.end(), p2.begin() + 1, p2.end());
    }
  }
  if (path.empty())
    path = topo.route(srcChip, dstChip, avoidNodes);
  if (path.empty())
    path = topo.route(srcChip, dstChip);
  if (path.empty()) {
    error = "collective: no route from chip " + std::to_string(srcChip) + " to chip " + std::to_string(dstChip);
    return false;
  }
  HS cur = val;
  const int recvSkew = machine().time("receive").second;
  std::vector<System::Hop> hopEvents;
  for (size_t h = 0; h + 1 < path.size(); ++h) {
    int x = path[h], y = path[h + 1];
    auto direct = topo.linksBetween(x, y);
    int lx = direct.empty() ? topo.linkTo(x, y) : direct[size_t(stripeIdx) % direct.size()];
    int ly = topo.peer.at({x, lx}).second;
    long minS = ledger.minNextSend(x, lx, cur.h.width(), topo.linkLatencyMinFor(x, lx));
    auto sends = chips[x]->send(cur, y, lx, minS);
    if (!chips[x]->error.empty() || chips[x]->alloc.overflow) {
      error = !chips[x]->error.empty() ? chips[x]->error
                                       : "SRAM bank " + std::to_string(chips[x]->alloc.overflowBank) + " full";
      return false;
    }
    HS next = chips[y]->receive(x, ly, cur.h.dtype, sends, topo.linkLatencyMaxFor(x, lx));
    if (!chips[y]->error.empty() || chips[y]->alloc.overflow) {
      error = !chips[y]->error.empty() ? chips[y]->error
                                       : "SRAM bank " + std::to_string(chips[y]->alloc.overflowBank) + " full";
      return false;
    }
    System::Hop hopEv{x, lx, y, ly, {}, {}};
    const auto &pairs = chips[y]->linkPairs[ly];
    size_t n = sends.size();
    for (size_t i = pairs.size() - n; i < pairs.size(); ++i) {
      ledger.record(x, lx, y, ly, pairs[i].first, pairs[i].second + recvSkew);
      hopEv.sendCycles.push_back(pairs[i].first);
      hopEv.recvCycles.push_back(pairs[i].second);
    }
    hopEvents.push_back(std::move(hopEv));
    if (h > 0)
      chips[x]->release(cur);
    cur = next;
  }
  transfers.push_back({srcChip, dstChip, cur.h.width(), int(path.size()) - 1, path, gActiveCollectiveId,
                       std::move(hopEvents)});
  out = cur;
  return true;
}

bool isPow2Int(int x) { return x > 0 && (x & (x - 1)) == 0; }

// Detects whether physChips partitions cleanly into M >= 2 distinct single-node cliques of equal power-of-2 size
// (e.g., tp=16 across 2x8 nodes, tp=32 across 4x8 nodes), so striped multi-node balanced reduction preserves the exact
// canonical tile_interp balanced binary tree order.
bool detectAlignedPow2Nodes(const Topology &topo, ArrayRef<int> physChips, int &M, int &nodeSize) {
  int G = int(physChips.size());
  if (!topo.isDragonfly || !isPow2Int(G))
    return false;
  std::map<int, int> nodeCounts;
  for (int c : physChips)
    nodeCounts[c / 8]++;
  M = int(nodeCounts.size());
  if (M < 2 || !isPow2Int(M) || G % M != 0)
    return false;
  nodeSize = G / M;
  if (!isPow2Int(nodeSize))
    return false;
  std::set<int> seenNodes;
  for (int m = 0; m < M; ++m) {
    int nid = physChips[m * nodeSize] / 8;
    if (!seenNodes.insert(nid).second)
      return false;
    for (int k = 1; k < nodeSize; ++k)
      if (physChips[m * nodeSize + k] / 8 != nid)
        return false;
    SmallVector<int, 8> sub(physChips.slice(m * nodeSize, nodeSize));
    if (!isClique(topo, sub))
      return false;
  }
  return true;
}

// Level-major striped balanced reduction over [0..N) where power-of-2 N leaves each chunk `v`'s reduced result on
// `ownerAtChunk[v]` while preserving exact canonical left-then-right operand order at every tree node.
bool stripedBalancedReduce(llvm::function_ref<int(int v, int pos)> physOf, ArrayRef<int> order, int N,
                           const std::vector<int> &ownerAtChunk, std::vector<std::vector<HS>> &nodeVals,
                           std::vector<std::vector<bool>> &nodeTemp, StringRef kind, const Topology &topo,
                           std::vector<std::unique_ptr<Scheduler>> &chips, LinkLedger &ledger,
                           std::vector<System::Transfer> &transfers, std::vector<HS> &outVals,
                           std::vector<bool> &outTemp, std::string &error, int relayChip = -1) {
  const int V = int(ownerAtChunk.size());
  int levels = 0;
  while ((1 << levels) < N)
    ++levels;
  std::vector<std::vector<int>> curPos(V, std::vector<int>(N));
  for (int v = 0; v < V; ++v)
    for (int i = 0; i < N; ++i)
      curPos[v][i] = i;

  for (int lvl = 0; lvl < levels; ++lvl) {
    int step = 1 << lvl;
    int span = 2 * step;
    for (int bs = 0; bs < N; bs += span) {
      for (int v : order) {
        int leftPos = curPos[v][bs];
        int rightPos = curPos[v][bs + step];
        int dst = ownerAtChunk[v];
        int winPos = (dst >= bs && dst < bs + span) ? dst : (bs + (dst % span));
        int holderPos = (dst >= bs && dst < bs + step) ? leftPos
                      : (dst >= bs + step && dst < bs + span) ? rightPos
                      : (winPos < bs + step ? leftPos : rightPos);
        int peerPos = (holderPos == leftPos) ? rightPos : leftPos;
        int peerChip = physOf(v, peerPos);
        int holderChip = physOf(v, holderPos);
        DType dt = nodeVals[leftPos][v].h.dtype;
        std::string mn = (kind + "." + dtypeName(dt)).str();
        HS recv;
        int useRelay = (lvl == levels - 1 && relayChip >= 0 && (v & 1)) ? relayChip : -1;
        if (!sendRouted(peerChip, holderChip, nodeVals[peerPos][v], topo, chips, ledger, transfers, recv, error, v, {},
                        useRelay))
          return false;
        if (nodeTemp[peerPos][v])
          chips[peerChip]->release(nodeVals[peerPos][v]);
        HS lhs = (holderPos == leftPos) ? nodeVals[leftPos][v] : recv;
        HS rhs = (holderPos == leftPos) ? recv : nodeVals[rightPos][v];
        HS comb = chips[holderChip]->vxm({lhs, rhs}, dt, mn);
        if (chips[holderChip]->alloc.overflow) {
          error = "SRAM bank " + std::to_string(chips[holderChip]->alloc.overflowBank) + " full";
          return false;
        }
        chips[holderChip]->release(recv);
        if (nodeTemp[holderPos][v])
          chips[holderChip]->release(nodeVals[holderPos][v]);
        nodeVals[holderPos][v] = comb;
        nodeTemp[holderPos][v] = true;
        curPos[v][bs] = holderPos;
      }
    }
  }
  outVals.resize(V);
  outTemp.resize(V, true);
  for (int v : order) {
    int p = curPos[v][0];
    if (p != ownerAtChunk[v]) {
      int srcChip = physOf(v, p);
      int dstChip = physOf(v, ownerAtChunk[v]);
      HS moved;
      if (!sendRouted(srcChip, dstChip, nodeVals[p][v], topo, chips, ledger, transfers, moved, error, v))
        return false;
      if (nodeTemp[p][v])
        chips[srcChip]->release(nodeVals[p][v]);
      outVals[v] = moved;
    } else {
      outVals[v] = nodeVals[p][v];
    }
  }
  return true;
}

// Performs canonical VXM reduction in rank order 0..G-1 matching tile_interp.py.
// Releases only entries marked `isTemp[i] == true` (plus intermediate VXM outputs);
// never releases non-temp operand homes belonging to System.cpp.
bool localReduce(Scheduler &sc, std::vector<HS> vals, std::vector<bool> isTemp, StringRef kind, StringRef tree,
                 DType dt, HS &outVal, bool &outIsTemp, std::string &error) {
  std::string mn = (kind + "." + dtypeName(dt)).str();
  if (vals.size() == 1) {
    outVal = vals[0];
    outIsTemp = isTemp[0];
    return true;
  }
  if (tree == "linear") {
    HS acc = vals[0];
    bool accTemp = isTemp[0];
    for (size_t i = 1; i < vals.size(); ++i) {
      HS next = sc.vxm({acc, vals[i]}, dt, mn);
      if (sc.alloc.overflow) {
        error = "SRAM bank " + std::to_string(sc.alloc.overflowBank) + " full";
        return false;
      }
      if (accTemp)
        sc.release(acc);
      if (isTemp[i])
        sc.release(vals[i]);
      acc = next;
      accTemp = true;
    }
    outVal = acc;
    outIsTemp = accTemp;
    return true;
  }
  // balanced: post-order binary tree matching LowerGeneral.cpp::treeSum & tile_interp.py
  // (enables VXM ALU chaining across reduction levels while eliminating intermediate slice-clash moves).
  std::function<bool(size_t, size_t, HS &, bool &)> reduceBalanced = [&](size_t lo, size_t hi, HS &res,
                                                                         bool &resTemp) -> bool {
    size_t n = hi - lo;
    if (n == 1) {
      res = vals[lo];
      resTemp = isTemp[lo];
      return true;
    }
    size_t mid = 1;
    while (mid * 2 < n)
      mid *= 2;
    HS lhs, rhs;
    bool lhsTemp = false, rhsTemp = false;
    if (!reduceBalanced(lo, lo + mid, lhs, lhsTemp) || !reduceBalanced(lo + mid, hi, rhs, rhsTemp))
      return false;
    HS comb = sc.vxm({lhs, rhs}, dt, mn);
    if (sc.alloc.overflow) {
      error = "SRAM bank " + std::to_string(sc.alloc.overflowBank) + " full";
      return false;
    }
    if (lhsTemp)
      sc.release(lhs);
    if (rhsTemp)
      sc.release(rhs);
    res = comb;
    resTemp = true;
    return true;
  };
  return reduceBalanced(0, vals.size(), outVal, outIsTemp);
}

// Two-level broadcast: first across nodes via closest gateway rank (1 inter-node hop
// per remote node on Dragonfly), then intra-node 1-hop fan-out within every node.
// Stage-major multi-vector broadcast: all vectors in `order` complete srcNode fan-out, then
// 1-hop global sends from srcNode's closest chip to each remote node, then remote intra-node fan-out.
// Keeping `order` inside each stage prevents LinkLedger staircases across consecutive vectors on shared links.
bool nodeAwareBroadcastBatch(int srcRank, ArrayRef<int> order, ArrayRef<HS> srcVals, ArrayRef<int> physChips,
                             const Topology &topo, std::vector<std::unique_ptr<Scheduler>> &chips, LinkLedger &ledger,
                             std::vector<System::Transfer> &transfers, std::vector<std::vector<HS>> &outHS,
                             std::string &error) {
  const int G = int(physChips.size());
  for (int v : order)
    outHS[srcRank][v] = srcVals[v];
  if (G == 1)
    return true;

  if (!topo.isDragonfly) {
    // Imported wiring has no declared eight-chip node structure. Preserve rank
    // order and use generic routes rather than grouping physical IDs by /8.
    // Keep each vector's stripe index when selecting parallel physical links.
    for (int destination = 0; destination < G; ++destination) {
      if (destination == srcRank)
        continue;
      for (int v : order)
        if (!sendRouted(physChips[srcRank], physChips[destination], srcVals[v], topo, chips, ledger,
                        transfers, outHS[destination][v], error, v))
          return false;
    }
    return true;
  }

  const int srcNode = physChips[srcRank] / 8;
  std::map<int, std::vector<int>> nodeRanks;
  for (int g = 0; g < G; ++g)
    nodeRanks[physChips[g] / 8].push_back(g);

  // 1. Intra-node fan-out inside srcNode FIRST (all vectors pipelined per link).
  const auto &srcRanks = nodeRanks[srcNode];
  {
    int repIdx = 0;
    for (size_t i = 0; i < srcRanks.size(); ++i)
      if (srcRanks[i] == srcRank)
        repIdx = int(i);
    for (size_t step = 1; step < srcRanks.size(); ++step) {
      int dst = srcRanks[(repIdx + step) % srcRanks.size()];
      for (int v : order)
        if (!sendRouted(physChips[srcRank], physChips[dst], outHS[srcRank][v], topo, chips, ledger, transfers,
                        outHS[dst][v], error))
          return false;
    }
  }

  // 2. Send once to each remote node from the closest chip on srcNode (all vectors pipelined per link).
  std::map<int, int> nodeRep;
  nodeRep[srcNode] = srcRank;
  for (const auto &[nid, ranks] : nodeRanks) {
    if (nid == srcNode)
      continue;
    int bestSrc = srcRank, bestDst = ranks[0];
    size_t bestHops = topo.route(physChips[bestSrc], physChips[bestDst]).size();
    for (int sr : srcRanks) {
      for (int dr : ranks) {
        size_t hops = topo.route(physChips[sr], physChips[dr]).size();
        if (hops > 0 && (bestHops == 0 || hops < bestHops)) {
          bestHops = hops;
          bestSrc = sr;
          bestDst = dr;
        }
      }
    }
    for (int v : order)
      if (!sendRouted(physChips[bestSrc], physChips[bestDst], outHS[bestSrc][v], topo, chips, ledger, transfers,
                      outHS[bestDst][v], error))
        return false;
    nodeRep[nid] = bestDst;
  }

  // 3. Intra-node fan-out inside each remote node (all vectors pipelined per link).
  for (const auto &[nid, ranks] : nodeRanks) {
    if (nid == srcNode)
      continue;
    int rep = nodeRep[nid];
    int repIdx = 0;
    for (size_t i = 0; i < ranks.size(); ++i)
      if (ranks[i] == rep)
        repIdx = int(i);
    for (size_t step = 1; step < ranks.size(); ++step) {
      int dst = ranks[(repIdx + step) % ranks.size()];
      for (int v : order)
        if (!sendRouted(physChips[rep], physChips[dst], outHS[rep][v], topo, chips, ledger, transfers, outHS[dst][v],
                        error))
          return false;
    }
  }
  return true;
}

bool nodeAwareBroadcast(int srcRank, const HS &srcVal, ArrayRef<int> physChips, const Topology &topo,
                        std::vector<std::unique_ptr<Scheduler>> &chips, LinkLedger &ledger,
                        std::vector<System::Transfer> &transfers, std::vector<HS> &outPerRank, std::string &error) {
  const int G = int(physChips.size());
  std::vector<std::vector<HS>> outHS(G, std::vector<HS>(1));
  int idx = 0;
  HS one[1] = {srcVal};
  if (!nodeAwareBroadcastBatch(srcRank, ArrayRef<int>(&idx, 1), ArrayRef<HS>(one, 1), physChips, topo, chips, ledger,
                               transfers, outHS, error))
    return false;
  outPerRank.resize(G);
  for (int g = 0; g < G; ++g)
    outPerRank[g] = outHS[g][0];
  return true;
}

bool mapPhysicalChips(ArrayRef<int64_t> logicalChips, const std::vector<int> &physical,
                      SmallVector<int, 16> &physOut, std::string &error) {
  physOut.clear();
  std::set<int> used;
  for (int64_t lc : logicalChips) {
    if (lc < 0 || lc >= int64_t(physical.size())) {
      error = "collective: logical chip " + std::to_string(lc) + " out of range (K=" + std::to_string(physical.size()) +
              ")";
      return false;
    }
    int pc = physical[lc];
    if (!used.insert(pc).second) {
      error = "collective: duplicate physical chip " + std::to_string(pc);
      return false;
    }
    physOut.push_back(pc);
  }
  return true;
}

bool expandAllReduce(tp::AllReduceOp op, const Topology &topo, const std::vector<int> &physical,
                     std::vector<std::unique_ptr<Scheduler>> &chips,
                     std::vector<llvm::DenseMap<Value, HS>> &homes, llvm::DenseMap<Value, int> &owner,
                     LinkLedger &ledger, std::vector<System::Transfer> &transfers,
                     std::vector<System::CollectiveRecord> &collectives, int collectiveId,
                     std::function<bool(Value, int)> ensure, std::string &error) {
  ScopedCollectiveId scopeId(collectiveId);
  SmallVector<int, 16> physChips;
  if (!mapPhysicalChips(op.getChips(), physical, physChips, error))
    return false;
  const int G = int(physChips.size());
  const int V = int(op.getInputs().size()) / G;
  StringRef kind = op.getKind(), tree = op.getTree();
  StringRef algo = op.getAlgo().value_or("auto");

  // Materialize inputs on their respective participating chips.
  std::vector<std::vector<HS>> inHS(G, std::vector<HS>(V));
  for (int g = 0; g < G; ++g)
    for (int v = 0; v < V; ++v) {
      Value val = op.getInputs()[g * V + v];
      if (!ensure(val, physChips[g]))
        return false;
      inHS[g][v] = homes[physChips[g]].at(val);
    }

  std::vector<std::vector<HS>> outHS(G, std::vector<HS>(V));
  std::string chosenAlgo = "local";
  if (G == 1) {
    for (int v = 0; v < V; ++v)
      outHS[0][v] = inHS[0][v];
  } else {
    int alignedM = 0, nodeSize = 0;
    bool alignedMultiNode = (tree == "balanced") && detectAlignedPow2Nodes(topo, physChips, alignedM, nodeSize);
    std::string chosen = algo.str();
    if (chosen == "auto") {
      if (!isClique(topo, physChips)) {
        chosen = "tree";
      } else {
        long totalPlanes = 0;
        std::vector<long> ownerPlanes(G, 0);
        for (int v = 0; v < V; ++v) {
          int w = inHS[0][v].h.width();
          totalPlanes += w;
          ownerPlanes[v % G] += w;
        }
        long maxOwnerPlanes = *std::max_element(ownerPlanes.begin(), ownerPlanes.end());
        long L = machine().linkLatencyMax;
        long B = machine().cyclesPerVector;
        long costOneShot = L + std::max(0L, totalPlanes - 1) * B;
        long costTwoPhase = 2 * L + 2 * std::max(0L, maxOwnerPlanes - 1) * B;
        chosen = (V >= 2 && costTwoPhase < costOneShot) ? "two_phase" : "one_shot";
      }
    }
    chosenAlgo = chosen;

    // Order chunks by ascending worst ready cycle across ranks for chunked overlap.
    std::vector<int> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::vector<int> readyKey(V, 0);
    for (int v = 0; v < V; ++v)
      for (int g = 0; g < G; ++g)
        readyKey[v] = std::max(readyKey[v], inHS[g][v].safe);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return readyKey[a] < readyKey[b]; });

    if (chosen == "one_shot") {
      for (int v : order) {
        DType dt = inHS[0][v].h.dtype;
        std::vector<std::vector<HS>> partials(G, std::vector<HS>(G));
        std::vector<std::vector<bool>> isTemp(G, std::vector<bool>(G, true));
        for (int d = 0; d < G; ++d) {
          partials[d][d] = inHS[d][v];
          isTemp[d][d] = false;
        }
        for (int step = 1; step < G; ++step)
          for (int s = 0; s < G; ++s) {
            int d = (s + step) % G;
            if (!sendRouted(physChips[s], physChips[d], inHS[s][v], topo, chips, ledger, transfers, partials[d][s],
                            error, v))
              return false;
          }
        for (int d = 0; d < G; ++d) {
          bool outTemp = false;
          if (!localReduce(*chips[physChips[d]], std::move(partials[d]), isTemp[d], kind, tree, dt, outHS[d][v],
                           outTemp, error))
            return false;
        }
      }
    } else if (chosen == "two_phase") {
      // Phase 1 (ReduceScatter): chunk v reduced in canonical order on owner v % G.
      std::vector<HS> reduced(V);
      for (int v : order) {
        int d = v % G;
        DType dt = inHS[0][v].h.dtype;
        std::vector<HS> partials(G);
        std::vector<bool> isTemp(G, true);
        partials[d] = inHS[d][v];
        isTemp[d] = false;
        for (int step = 1; step < G; ++step) {
          int s = (d + step) % G;
          if (!sendRouted(physChips[s], physChips[d], inHS[s][v], topo, chips, ledger, transfers, partials[s], error, v))
            return false;
        }
        bool redTemp = false;
        if (!localReduce(*chips[physChips[d]], std::move(partials), isTemp, kind, tree, dt, reduced[v], redTemp, error))
          return false;
        outHS[d][v] = reduced[v];
      }
      // Phase 2 (AllGather): broadcast each reduced chunk in ascending ready order.
      std::vector<int> agOrder(order);
      std::stable_sort(agOrder.begin(), agOrder.end(),
                       [&](int a, int b) { return reduced[a].safe < reduced[b].safe; });
      for (int v : agOrder) {
        int s = v % G;
        for (int step = 1; step < G; ++step) {
          int d = (s + step) % G;
          if (!sendRouted(physChips[s], physChips[d], reduced[v], topo, chips, ledger, transfers, outHS[d][v], error,
                          v))
            return false;
        }
      }
    } else if ((chosen == "tree" || chosen == "nonminimal") && alignedMultiNode) {
      // Striped multi-node hierarchical AllReduce (e.g., tp=16 across 2x8 nodes, tp=32 across 4x8 nodes):
      // Level 0: intra-node canonical balanced reduction within each node m onto node gateway rank.
      // Level 1: inter-node canonical balanced reduction across M nodes in exact `order` onto striped root node (v % M),
      // optionally striping odd chunks through an external relay chip when chosen == "nonminimal".
      // Level 2: stage-major broadcast batched per root rank (maximizes global-link concurrency).
      std::vector<int> rootNode(V);
      for (int v = 0; v < V; ++v)
        rootNode[v] = v % alignedM;

      // Pick intra-node gateway offset per node (for M == 2, the direct 1-hop global gateway; else rank 0).
      std::vector<int> gwOffset(alignedM, 0);
      if (alignedM == 2) {
        size_t bestHops = 0;
        for (int a = 0; a < nodeSize; ++a)
          for (int b = 0; b < nodeSize; ++b) {
            size_t hops = topo.route(physChips[a], physChips[nodeSize + b]).size();
            if (hops > 0 && (bestHops == 0 || hops < bestHops)) {
              bestHops = hops;
              gwOffset[0] = a;
              gwOffset[1] = b;
            }
          }
      }

      std::vector<std::vector<HS>> nodeReduced(alignedM, std::vector<HS>(V));
      std::vector<std::vector<bool>> nodeRedTemp(alignedM, std::vector<bool>(V, false));
      for (int m = 0; m < alignedM; ++m) {
        std::vector<int> localOwner(V, gwOffset[m]);
        std::vector<std::vector<HS>> subVals(nodeSize, std::vector<HS>(V));
        std::vector<std::vector<bool>> subTemp(nodeSize, std::vector<bool>(V, false));
        for (int k = 0; k < nodeSize; ++k)
          for (int v : order)
            subVals[k][v] = inHS[m * nodeSize + k][v];
        std::vector<HS> resM;
        std::vector<bool> tempM;
        auto subPhysFn = [&](int, int k) { return physChips[m * nodeSize + k]; };
        if (!stripedBalancedReduce(subPhysFn, order, nodeSize, localOwner, subVals, subTemp, kind, topo, chips, ledger,
                                   transfers, resM, tempM, error))
          return false;
        nodeReduced[m] = std::move(resM);
        nodeRedTemp[m] = std::move(tempM);
      }

      int relayChip = -1;
      if (chosen == "nonminimal" && alignedM == 2 && int(chips.size()) > G) {
        std::set<int> usedNodes;
        for (int c : physChips)
          usedNodes.insert(c / 8);
        for (int c = 0; c < int(chips.size()); ++c)
          if (chips[c] && !usedNodes.count(c / 8)) {
            relayChip = c;
            break;
          }
      }

      std::vector<HS> rootVals;
      std::vector<bool> rootTemps;
      auto interPhysFn = [&](int, int m) { return physChips[m * nodeSize + gwOffset[m]]; };
      if (!stripedBalancedReduce(interPhysFn, order, alignedM, rootNode, nodeReduced, nodeRedTemp, kind, topo, chips,
                                 ledger, transfers, rootVals, rootTemps, error, relayChip))
        return false;

      for (int rm = 0; rm < alignedM; ++rm) {
        std::vector<int> batchOrder;
        for (int v : order)
          if (rootNode[v] == rm)
            batchOrder.push_back(v);
        if (batchOrder.empty())
          continue;
        if (!nodeAwareBroadcastBatch(rm * nodeSize + gwOffset[rm], batchOrder, rootVals, physChips, topo, chips,
                                     ledger, transfers, outHS, error))
          return false;
      }
    } else if (chosen == "tree" || chosen == "nonminimal") {
      // Level-major reduce followed by stage-major broadcast: keeping `order` inside every tree level
      // pipelines all V chunks in tight bursts on each link and prevents false LinkLedger staircases
      // when multiple tree levels traverse a shared link (e.g. entry gateway -> root).
      int root = 0;
      std::vector<HS> rootVals(V);
      if (tree == "linear") {
        std::vector<HS> cur(V);
        std::vector<bool> curTemp(V, false);
        for (int v : order)
          cur[v] = inHS[0][v];
        for (int g = 1; g < G; ++g) {
          for (int v : order) {
            DType dt = inHS[0][v].h.dtype;
            std::string mn = (kind + "." + dtypeName(dt)).str();
            HS recv;
            if (!sendRouted(physChips[g - 1], physChips[g], cur[v], topo, chips, ledger, transfers, recv, error, v))
              return false;
            if (curTemp[v])
              chips[physChips[g - 1]]->release(cur[v]);
            HS comb = chips[physChips[g]]->vxm({recv, inHS[g][v]}, dt, mn);
            if (chips[physChips[g]]->alloc.overflow) {
              error = "SRAM bank " + std::to_string(chips[physChips[g]]->alloc.overflowBank) + " full";
              return false;
            }
            chips[physChips[g]]->release(recv);
            cur[v] = comb;
            curTemp[v] = true;
          }
        }
        root = G - 1;
        rootVals = std::move(cur);
      } else {
        std::vector<int> active(G);
        std::iota(active.begin(), active.end(), 0);
        std::vector<std::vector<HS>> val(G, std::vector<HS>(V));
        std::vector<std::vector<bool>> isTemp(G, std::vector<bool>(V, false));
        for (int g = 0; g < G; ++g)
          for (int v : order)
            val[g][v] = inHS[g][v];
        while (active.size() > 1) {
          std::vector<int> nxt;
          for (size_t i = 0; i + 1 < active.size(); i += 2) {
            int p = active[i], ch = active[i + 1];
            for (int v : order) {
              DType dt = inHS[0][v].h.dtype;
              std::string mn = (kind + "." + dtypeName(dt)).str();
              HS recv;
              if (!sendRouted(physChips[ch], physChips[p], val[ch][v], topo, chips, ledger, transfers, recv, error, v))
                return false;
              if (isTemp[ch][v])
                chips[physChips[ch]]->release(val[ch][v]);
              HS comb = chips[physChips[p]]->vxm({val[p][v], recv}, dt, mn);
              if (chips[physChips[p]]->alloc.overflow) {
                error = "SRAM bank " + std::to_string(chips[physChips[p]]->alloc.overflowBank) + " full";
                return false;
              }
              chips[physChips[p]]->release(recv);
              if (isTemp[p][v])
                chips[physChips[p]]->release(val[p][v]);
              val[p][v] = comb;
              isTemp[p][v] = true;
            }
            nxt.push_back(p);
          }
          if (active.size() % 2 == 1)
            nxt.push_back(active.back());
          active = std::move(nxt);
        }
        root = active[0];
        for (int v : order)
          rootVals[v] = val[root][v];
      }
      if (!nodeAwareBroadcastBatch(root, order, rootVals, physChips, topo, chips, ledger, transfers, outHS, error))
        return false;
    } else {
      error = ("collective: unsupported all_reduce algo '" + algo + "'").str();
      return false;
    }
  }

  for (int g = 0; g < G; ++g)
    for (int v = 0; v < V; ++v) {
      Value res = op.getOutputs()[g * V + v];
      homes[physChips[g]][res] = outHS[g][v];
      owner[res] = physChips[g];
    }
  System::CollectiveRecord rec;
  rec.id = collectiveId;
  rec.op = "all_reduce";
  rec.algorithm = chosenAlgo;
  for (int c : physChips)
    rec.ranks.push_back(c);
  rec.operands = int64_t(op.getInputs().size());
  rec.results = int64_t(op.getOutputs().size());
  rec.reduction = kind.str();
  rec.tree = tree.str();
  collectives.push_back(std::move(rec));
  return true;
}

bool expandReduceScatter(tp::ReduceScatterOp op, const Topology &topo, const std::vector<int> &physical,
                         std::vector<std::unique_ptr<Scheduler>> &chips,
                         std::vector<llvm::DenseMap<Value, HS>> &homes, llvm::DenseMap<Value, int> &owner,
                         LinkLedger &ledger, std::vector<System::Transfer> &transfers,
                         std::vector<System::CollectiveRecord> &collectives, int collectiveId,
                         std::function<bool(Value, int)> ensure, std::string &error) {
  ScopedCollectiveId scopeId(collectiveId);
  SmallVector<int, 16> physChips;
  if (!mapPhysicalChips(op.getChips(), physical, physChips, error))
    return false;
  const int G = int(physChips.size());
  const int V = int(op.getOutputs().size());
  StringRef kind = op.getKind(), tree = op.getTree();
  StringRef algo = op.getAlgo().value_or("auto");
  std::vector<int> owners = computeOwners(op.getCounts(), G, V);

  std::vector<std::vector<HS>> inHS(G, std::vector<HS>(V));
  for (int g = 0; g < G; ++g)
    for (int v = 0; v < V; ++v) {
      Value val = op.getInputs()[g * V + v];
      if (!ensure(val, physChips[g]))
        return false;
      inHS[g][v] = homes[physChips[g]].at(val);
    }

  std::vector<HS> outHS(V);
  std::string chosenAlgo = "local";
  if (G == 1) {
    for (int v = 0; v < V; ++v)
      outHS[v] = inHS[0][v];
  } else {
    int alignedM = 0, nodeSize = 0;
    bool alignedMultiNode = (tree == "balanced") && detectAlignedPow2Nodes(topo, physChips, alignedM, nodeSize);
    std::string chosen = algo.str();
    if (chosen == "auto")
      chosen = isClique(topo, physChips) ? "direct" : "tree";
    chosenAlgo = chosen;

    std::vector<int> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::vector<int> readyKey(V, 0);
    for (int v = 0; v < V; ++v)
      for (int g = 0; g < G; ++g)
        readyKey[v] = std::max(readyKey[v], inHS[g][v].safe);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return readyKey[a] < readyKey[b]; });

    if (chosen == "direct") {
      for (int v : order) {
        int d = owners[v];
        DType dt = inHS[0][v].h.dtype;
        std::vector<HS> partials(G);
        std::vector<bool> isTemp(G, true);
        partials[d] = inHS[d][v];
        isTemp[d] = false;
        for (int step = 1; step < G; ++step) {
          int s = (d + step) % G;
          if (!sendRouted(physChips[s], physChips[d], inHS[s][v], topo, chips, ledger, transfers, partials[s], error, v))
            return false;
        }
        bool outTemp = false;
        if (!localReduce(*chips[physChips[d]], std::move(partials), isTemp, kind, tree, dt, outHS[v], outTemp, error))
          return false;
      }
    } else if (chosen == "tree" && alignedMultiNode) {
      std::vector<int> rootNode(V), localDst(V);
      for (int v = 0; v < V; ++v) {
        rootNode[v] = owners[v] / nodeSize;
        localDst[v] = owners[v] % nodeSize;
      }
      std::vector<std::vector<HS>> nodeReduced(alignedM, std::vector<HS>(V));
      std::vector<std::vector<bool>> nodeRedTemp(alignedM, std::vector<bool>(V, false));
      for (int m = 0; m < alignedM; ++m) {
        std::vector<std::vector<HS>> subVals(nodeSize, std::vector<HS>(V));
        std::vector<std::vector<bool>> subTemp(nodeSize, std::vector<bool>(V, false));
        for (int k = 0; k < nodeSize; ++k)
          for (int v : order)
            subVals[k][v] = inHS[m * nodeSize + k][v];
        std::vector<HS> resM;
        std::vector<bool> tempM;
        auto subPhysFn = [&](int, int k) { return physChips[m * nodeSize + k]; };
        if (!stripedBalancedReduce(subPhysFn, order, nodeSize, localDst, subVals, subTemp, kind, topo, chips, ledger,
                                   transfers, resM, tempM, error))
          return false;
        nodeReduced[m] = std::move(resM);
        nodeRedTemp[m] = std::move(tempM);
      }
      std::vector<HS> rootVals;
      std::vector<bool> rootTemps;
      auto interPhysFn = [&](int v, int m) { return physChips[m * nodeSize + localDst[v]]; };
      if (!stripedBalancedReduce(interPhysFn, order, alignedM, rootNode, nodeReduced, nodeRedTemp, kind, topo, chips,
                                 ledger, transfers, rootVals, rootTemps, error))
        return false;
      for (int v : order)
        outHS[v] = rootVals[v];
    } else if (chosen == "tree") {
      for (int v : order) {
        DType dt = inHS[0][v].h.dtype;
        std::string mn = (kind + "." + dtypeName(dt)).str();
        int root = 0;
        HS rootVal;
        bool rootTemp = false;
        if (tree == "linear") {
          rootVal = inHS[0][v];
          for (int g = 1; g < G; ++g) {
            HS recv;
            if (!sendRouted(physChips[g - 1], physChips[g], rootVal, topo, chips, ledger, transfers, recv, error, v))
              return false;
            if (rootTemp)
              chips[physChips[g - 1]]->release(rootVal);
            HS comb = chips[physChips[g]]->vxm({recv, inHS[g][v]}, dt, mn);
            if (chips[physChips[g]]->alloc.overflow) {
              error = "SRAM bank " + std::to_string(chips[physChips[g]]->alloc.overflowBank) + " full";
              return false;
            }
            chips[physChips[g]]->release(recv);
            rootVal = comb;
            rootTemp = true;
          }
          root = G - 1;
        } else {
          std::vector<int> active(G);
          std::iota(active.begin(), active.end(), 0);
          std::vector<HS> val(G);
          std::vector<bool> isTemp(G, false);
          for (int g = 0; g < G; ++g)
            val[g] = inHS[g][v];
          while (active.size() > 1) {
            std::vector<int> nxt;
            for (size_t i = 0; i + 1 < active.size(); i += 2) {
              int p = active[i], ch = active[i + 1];
              HS recv;
              if (!sendRouted(physChips[ch], physChips[p], val[ch], topo, chips, ledger, transfers, recv, error, v))
                return false;
              if (isTemp[ch])
                chips[physChips[ch]]->release(val[ch]);
              HS comb = chips[physChips[p]]->vxm({val[p], recv}, dt, mn);
              if (chips[physChips[p]]->alloc.overflow) {
                error = "SRAM bank " + std::to_string(chips[physChips[p]]->alloc.overflowBank) + " full";
                return false;
              }
              chips[physChips[p]]->release(recv);
              if (isTemp[p])
                chips[physChips[p]]->release(val[p]);
              val[p] = comb;
              isTemp[p] = true;
              nxt.push_back(p);
            }
            if (active.size() % 2 == 1)
              nxt.push_back(active.back());
            active = std::move(nxt);
          }
          root = active[0];
          rootVal = val[root];
          rootTemp = isTemp[root];
        }
        int dstRank = owners[v];
        if (dstRank == root) {
          outHS[v] = rootVal;
        } else {
          if (!sendRouted(physChips[root], physChips[dstRank], rootVal, topo, chips, ledger, transfers, outHS[v], error, v))
            return false;
          if (rootTemp)
            chips[physChips[root]]->release(rootVal);
        }
      }
    } else {
      error = ("collective: unsupported reduce_scatter algo '" + algo + "'").str();
      return false;
    }
  }

  for (int v = 0; v < V; ++v) {
    Value res = op.getOutputs()[v];
    int dstChip = physChips[owners[v]];
    homes[dstChip][res] = outHS[v];
    owner[res] = dstChip;
  }
  System::CollectiveRecord rec;
  rec.id = collectiveId;
  rec.op = "reduce_scatter";
  rec.algorithm = chosenAlgo;
  for (int c : physChips)
    rec.ranks.push_back(c);
  rec.hasCounts = true;
  if (auto cAttr = op.getCounts())
    rec.counts.assign(cAttr->begin(), cAttr->end());
  else
    for (int g = 0; g < G; ++g)
      rec.counts.push_back(V / G + (g < V % G ? 1 : 0));
  rec.operands = int64_t(op.getInputs().size());
  rec.results = int64_t(op.getOutputs().size());
  rec.reduction = kind.str();
  rec.tree = tree.str();
  collectives.push_back(std::move(rec));
  return true;
}

bool expandAllGather(tp::AllGatherOp op, const Topology &topo, const std::vector<int> &physical,
                     std::vector<std::unique_ptr<Scheduler>> &chips,
                     std::vector<llvm::DenseMap<Value, HS>> &homes, llvm::DenseMap<Value, int> &owner,
                     LinkLedger &ledger, std::vector<System::Transfer> &transfers,
                     std::vector<System::CollectiveRecord> &collectives, int collectiveId,
                     std::function<bool(Value, int)> ensure, std::string &error) {
  ScopedCollectiveId scopeId(collectiveId);
  SmallVector<int, 16> physChips;
  if (!mapPhysicalChips(op.getChips(), physical, physChips, error))
    return false;
  const int G = int(physChips.size());
  const int V = int(op.getInputs().size());
  StringRef algo = op.getAlgo().value_or("auto");
  std::vector<int> owners = computeOwners(op.getCounts(), G, V);

  std::vector<HS> inHS(V);
  for (int v = 0; v < V; ++v) {
    Value val = op.getInputs()[v];
    int sChip = physChips[owners[v]];
    if (!ensure(val, sChip))
      return false;
    inHS[v] = homes[sChip].at(val);
  }

  std::vector<std::vector<HS>> outHS(G, std::vector<HS>(V));
  std::string chosen = algo.str();
  if (chosen == "auto")
    chosen = isClique(topo, physChips) ? "direct" : "tree";

  std::vector<int> order(V);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return inHS[a].safe < inHS[b].safe; });

  std::string chosenAlgo = (G == 1) ? "local" : chosen;
  if (G == 1) {
    for (int v : order)
      outHS[0][v] = inHS[v];
  } else if (chosen == "direct") {
    for (int v : order) {
      int s = owners[v];
      outHS[s][v] = inHS[v];
      for (int step = 1; step < G; ++step) {
        int d = (s + step) % G;
        if (!sendRouted(physChips[s], physChips[d], inHS[v], topo, chips, ledger, transfers, outHS[d][v], error, v))
          return false;
      }
    }
  } else if (chosen == "tree") {
    for (int s = 0; s < G; ++s) {
      std::vector<int> sOrder;
      for (int v : order)
        if (owners[v] == s)
          sOrder.push_back(v);
      if (sOrder.empty())
        continue;
      if (!nodeAwareBroadcastBatch(s, sOrder, inHS, physChips, topo, chips, ledger, transfers, outHS, error))
        return false;
    }
  } else {
    error = ("collective: unsupported all_gather algo '" + algo + "'").str();
    return false;
  }

  for (int g = 0; g < G; ++g)
    for (int v = 0; v < V; ++v) {
      Value res = op.getOutputs()[g * V + v];
      homes[physChips[g]][res] = outHS[g][v];
      owner[res] = physChips[g];
    }
  System::CollectiveRecord rec;
  rec.id = collectiveId;
  rec.op = "all_gather";
  rec.algorithm = chosenAlgo;
  for (int c : physChips)
    rec.ranks.push_back(c);
  rec.hasCounts = true;
  if (auto cAttr = op.getCounts())
    rec.counts.assign(cAttr->begin(), cAttr->end());
  else
    for (int g = 0; g < G; ++g)
      rec.counts.push_back(V / G + (g < V % G ? 1 : 0));
  rec.operands = int64_t(op.getInputs().size());
  rec.results = int64_t(op.getOutputs().size());
  collectives.push_back(std::move(rec));
  return true;
}

bool expandAllToAll(tp::AllToAllOp op, const Topology &topo, const std::vector<int> &physical,
                    std::vector<std::unique_ptr<Scheduler>> &chips,
                    std::vector<llvm::DenseMap<Value, HS>> &homes, llvm::DenseMap<Value, int> &owner,
                    LinkLedger &ledger, std::vector<System::Transfer> &transfers,
                    std::vector<System::CollectiveRecord> &collectives, int collectiveId,
                    std::function<bool(Value, int)> ensure, std::string &error) {
  ScopedCollectiveId scopeId(collectiveId);
  SmallVector<int, 16> physChips;
  if (!mapPhysicalChips(op.getChips(), physical, physChips, error))
    return false;
  const int G = int(physChips.size());
  StringRef algo = op.getAlgo().value_or("auto");
  if (algo != "auto" && algo != "direct") {
    error = ("collective: unsupported all_to_all algo '" + algo + "'").str();
    return false;
  }

  std::vector<int64_t> pairCounts(size_t(G * G));
  int64_t totalVecs = 0;
  if (auto cntAttr = op.getCounts()) {
    ArrayRef<int64_t> c = *cntAttr;
    if (int64_t(c.size()) != G * G) {
      error = "collective: all_to_all counts size mismatch";
      return false;
    }
    for (int idx = 0; idx < G * G; ++idx) {
      pairCounts[size_t(idx)] = c[size_t(idx)];
      totalVecs += c[size_t(idx)];
    }
  } else {
    int64_t K = int64_t(op.getInputs().size()) / (G * G);
    std::fill(pairCounts.begin(), pairCounts.end(), K);
    totalVecs = G * G * K;
  }
  if (int64_t(op.getInputs().size()) != totalVecs || int64_t(op.getOutputs().size()) != totalVecs) {
    error = "collective: all_to_all IO arity mismatch";
    return false;
  }

  std::vector<int64_t> inOff(size_t(G * G), 0), outOff(size_t(G * G), 0);
  int64_t inCursor = 0, outCursor = 0;
  for (int src = 0; src < G; ++src)
    for (int dst = 0; dst < G; ++dst) {
      inOff[size_t(src * G + dst)] = inCursor;
      inCursor += pairCounts[size_t(src * G + dst)];
    }
  for (int dst = 0; dst < G; ++dst)
    for (int src = 0; src < G; ++src) {
      outOff[size_t(dst * G + src)] = outCursor;
      outCursor += pairCounts[size_t(src * G + dst)];
    }

  std::vector<HS> inHS(static_cast<size_t>(totalVecs));
  for (int src = 0; src < G; ++src)
    for (int dst = 0; dst < G; ++dst) {
      int64_t base = inOff[size_t(src * G + dst)];
      int64_t cnt = pairCounts[size_t(src * G + dst)];
      for (int64_t k = 0; k < cnt; ++k) {
        int64_t idx = base + k;
        Value val = op.getInputs()[size_t(idx)];
        if (!ensure(val, physChips[src]))
          return false;
        inHS[size_t(idx)] = homes[physChips[src]].at(val);
      }
    }

  std::vector<HS> outHS(static_cast<size_t>(totalVecs));
  int64_t maxK = 0;
  for (int src = 0; src < G; ++src) {
    int64_t cnt = pairCounts[size_t(src * G + src)];
    int64_t iBase = inOff[size_t(src * G + src)];
    int64_t oBase = outOff[size_t(src * G + src)];
    for (int64_t k = 0; k < cnt; ++k)
      outHS[size_t(oBase + k)] = inHS[size_t(iBase + k)];
    for (int dst = 0; dst < G; ++dst)
      maxK = std::max(maxK, pairCounts[size_t(src * G + dst)]);
  }

  for (int64_t k = 0; k < maxK; ++k)
    for (int step = 1; step < G; ++step)
      for (int src = 0; src < G; ++src) {
        int dst = (src + step) % G;
        if (k >= pairCounts[size_t(src * G + dst)])
          continue;
        int64_t inIdx = inOff[size_t(src * G + dst)] + k;
        int64_t outIdx = outOff[size_t(dst * G + src)] + k;
        if (!sendRouted(physChips[src], physChips[dst], inHS[size_t(inIdx)], topo, chips, ledger, transfers,
                        outHS[size_t(outIdx)], error, int(k)))
          return false;
      }

  for (int dst = 0; dst < G; ++dst)
    for (int src = 0; src < G; ++src) {
      int64_t cnt = pairCounts[size_t(src * G + dst)];
      int64_t oBase = outOff[size_t(dst * G + src)];
      for (int64_t k = 0; k < cnt; ++k) {
        int64_t idx = oBase + k;
        Value res = op.getOutputs()[size_t(idx)];
        homes[physChips[dst]][res] = outHS[size_t(idx)];
        owner[res] = physChips[dst];
      }
    }
  System::CollectiveRecord rec;
  rec.id = collectiveId;
  rec.op = "all_to_all";
  rec.algorithm = (G == 1) ? "local" : "direct";
  for (int c : physChips)
    rec.ranks.push_back(c);
  rec.hasCounts = true;
  rec.counts.assign(pairCounts.begin(), pairCounts.end());
  rec.operands = int64_t(op.getInputs().size());
  rec.results = int64_t(op.getOutputs().size());
  collectives.push_back(std::move(rec));
  return true;
}

} // namespace

bool tspc::sched::isCollectiveOp(Operation *op) {
  return isa<tp::AllReduceOp, tp::ReduceScatterOp, tp::AllGatherOp, tp::AllToAllOp>(op);
}

bool tspc::sched::expandCollective(Operation *op, const Topology &topo, const std::vector<int> &physical,
                                    std::vector<std::unique_ptr<Scheduler>> &chips,
                                    std::vector<llvm::DenseMap<Value, HS>> &homes, llvm::DenseMap<Value, int> &owner,
                                    LinkLedger &ledger, std::vector<System::Transfer> &transfers,
                                    std::vector<System::CollectiveRecord> &collectives,
                                    std::function<bool(Value, int)> ensure, std::string &error) {
  const int cid = int(collectives.size());
  if (auto ar = dyn_cast<tp::AllReduceOp>(op))
    return expandAllReduce(ar, topo, physical, chips, homes, owner, ledger, transfers, collectives, cid,
                           std::move(ensure), error);
  if (auto rs = dyn_cast<tp::ReduceScatterOp>(op))
    return expandReduceScatter(rs, topo, physical, chips, homes, owner, ledger, transfers, collectives, cid,
                               std::move(ensure), error);
  if (auto ag = dyn_cast<tp::AllGatherOp>(op))
    return expandAllGather(ag, topo, physical, chips, homes, owner, ledger, transfers, collectives, cid,
                           std::move(ensure), error);
  if (auto a2a = dyn_cast<tp::AllToAllOp>(op))
    return expandAllToAll(a2a, topo, physical, chips, homes, owner, ledger, transfers, collectives, cid,
                          std::move(ensure), error);
  error = ("collective: unsupported op " + op->getName().getStringRef()).str();
  return false;
}
