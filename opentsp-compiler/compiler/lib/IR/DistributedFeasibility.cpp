//===- DistributedFeasibility.cpp - Native IR-2 distribution, reconstruction, deadlock & feedback -*- C++ -*-===//
#include "tspc/IR/DistributedFeasibility.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <deque>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_set>

namespace tspc::ir {

int64_t DeviceMeshSpec::totalRanks() const {
  if (axes.empty())
    return 1;
  int64_t prod = 1;
  for (const auto &ax : axes) {
    if (ax.size <= 0)
      return 0;
    prod *= ax.size;
  }
  return prod;
}

bool DeviceMeshSpec::validate(std::string &error) const {
  std::set<std::string> names;
  for (const auto &ax : axes) {
    if (ax.name.empty() || !names.insert(ax.name).second) {
      error = "invalid or duplicate mesh axis name '" + ax.name + "'";
      return false;
    }
    if (ax.size <= 0) {
      error = "mesh axis '" + ax.name + "' must have positive size";
      return false;
    }
  }
  int64_t total = totalRanks();
  if (total <= 0) {
    error = "invalid empty or zero-sized mesh";
    return false;
  }
  if (!binding.empty()) {
    if (int64_t(binding.size()) != total) {
      error = "placement constraint: physical binding size " + std::to_string(binding.size()) +
              " differs from mesh total ranks " + std::to_string(total);
      return false;
    }
    std::set<int64_t> seen;
    for (int64_t c : binding) {
      if (c < 0 || !seen.insert(c).second) {
        error = "placement constraint: invalid or duplicate physical chip id " + std::to_string(c);
        return false;
      }
    }
  }
  return true;
}

int64_t DeviceMeshSpec::physicalChip(int64_t logicalRank) const {
  if (!binding.empty() && logicalRank >= 0 && logicalRank < int64_t(binding.size()))
    return binding[size_t(logicalRank)];
  return logicalRank;
}

namespace {

bool isReductionOpKind(llvm::StringRef kind) {
  return kind == "all_reduce" || kind == "reduce_scatter";
}

bool validateCounts(const std::optional<TensorShardingSpec> &sh, const std::vector<int64_t> &ranks,
                    const std::vector<int64_t> &counts, std::string &error, llvm::StringRef opKind = "") {
  if (counts.empty())
    return true;
  if (opKind == "all_to_all") {
    size_t G = ranks.size();
    if (counts.size() != G && counts.size() != G * G) {
      error = "collective counts length mismatches participant ranks or rank pairs";
      return false;
    }
    for (int64_t c : counts) {
      if (c < 0) {
        error = "negative rank ownership count";
        return false;
      }
    }
    return true;
  }
  if (counts.size() != ranks.size()) {
    error = "collective counts length mismatches participant ranks";
    return false;
  }
  int64_t sum = 0;
  for (int64_t c : counts) {
    if (c < 0) {
      error = "negative rank ownership count";
      return false;
    }
    sum += c;
  }
  if (sh && sh->total > 0 && sum != sh->total) {
    error = "sum of uneven rank counts (" + std::to_string(sum) + ") mismatches global extent (" +
            std::to_string(sh->total) + ")";
    return false;
  }
  return true;
}

std::string serializePlacementKey(const std::vector<int64_t> &placement) {
  std::string key;
  key.reserve(placement.size() * 3);
  for (size_t i = 0; i < placement.size(); ++i) {
    if (i)
      key.push_back(',');
    key += std::to_string(placement[i]);
  }
  return key;
}

bool evalPhysicalCandidate(const DistributedFeasibilityQuery &query, const std::vector<int64_t> &placement,
                           int64_t attempt, ConflictFeedback &feedback) {
  const int64_t n = int64_t(query.ops.size());
  const int64_t R = query.numRanks;
  if (int64_t(placement.size()) != n) {
    feedback = {attempt, "B", "placement size mismatch", -1, 0, 0};
    return false;
  }
  for (auto [opId, reqRank] : query.hardPins) {
    if (opId < 0 || opId >= n || placement[size_t(opId)] != reqRank) {
      feedback = {attempt, "B", "placement constraint violation on pinned op " + std::to_string(opId), reqRank, 0, 0};
      return false;
    }
  }
  for (int64_t i = 0; i < n; ++i) {
    if (query.ops[size_t(i)].pinnedRank >= 0 && placement[size_t(i)] != query.ops[size_t(i)].pinnedRank) {
      feedback = {attempt, "B", "placement constraint violation on pinned op " + std::to_string(i),
                  query.ops[size_t(i)].pinnedRank, 0, 0};
      return false;
    }
    if (placement[size_t(i)] < 0 || placement[size_t(i)] >= R) {
      feedback = {attempt, "B", "rank out of range", -1, 0, 0};
      return false;
    }
  }

  for (auto [a, b] : query.sameChipConflicts) {
    if (a >= 0 && a < n && b >= 0 && b < n && placement[size_t(a)] == placement[size_t(b)]) {
      feedback = {attempt, "C",
                  "bank conflict between ops " + std::to_string(a) + " and " + std::to_string(b) + " on chip " +
                      std::to_string(placement[size_t(a)]),
                  placement[size_t(a)], 1, 0};
      return false;
    }
  }

  // Simulate per-chip memory: resident weights of ops mapped to chip `c` + live transient buffers
  // (results produced on chip `c` or received from peers, freed after all local/remote consumers).
  std::vector<int64_t> chipWeights(size_t(R), 0);
  for (int64_t i = 0; i < n; ++i)
    chipWeights[size_t(placement[size_t(i)])] += query.ops[size_t(i)].weightBytes;

  std::vector<int64_t> lastGlobalConsumer(size_t(n), -1);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t p : query.ops[size_t(i)].operands)
      if (p >= 0 && p < i)
        lastGlobalConsumer[size_t(p)] = std::max(lastGlobalConsumer[size_t(p)], i);

  // Per chip: track live value set and verify weight + peak live <= chipSramBytes.
  std::vector<std::set<int64_t>> liveOnChip{static_cast<size_t>(R)};
  std::vector<int64_t> chipPeak(static_cast<size_t>(R), 0);
  std::map<std::pair<int64_t, int64_t>, int64_t> edgeBurst;

  auto chipLiveBytes = [&](int64_t c) {
    int64_t total = chipWeights[size_t(c)];
    for (int64_t vid : liveOnChip[size_t(c)])
      total += query.ops[size_t(vid)].resultBytes;
    return total;
  };

  for (int64_t i = 0; i < n; ++i) {
    int64_t c = placement[size_t(i)];
    for (int64_t p : query.ops[size_t(i)].operands) {
      if (p >= 0 && p < n && !liveOnChip[size_t(c)].count(p)) {
        liveOnChip[size_t(c)].insert(p);
        int64_t src = placement[size_t(p)];
        if (src != c)
          edgeBurst[{src, c}]++;
      }
    }
    liveOnChip[size_t(c)].insert(i);
    int64_t cur = chipLiveBytes(c);
    chipPeak[size_t(c)] = std::max(chipPeak[size_t(c)], cur);
    if (query.chipSramBytes > 0 && cur > query.chipSramBytes) {
      feedback = {attempt,
                  "C",
                  "SRAM overflow on chip " + std::to_string(c) + ": needed " + std::to_string(cur) +
                      " bytes > limit " + std::to_string(query.chipSramBytes),
                  c,
                  cur,
                  query.chipSramBytes};
      return false;
    }
    for (int64_t r = 0; r < R; ++r) {
      std::vector<int64_t> toErase;
      for (int64_t vid : liveOnChip[size_t(r)]) {
        if (lastGlobalConsumer[size_t(vid)] >= 0 && lastGlobalConsumer[size_t(vid)] <= i)
          toErase.push_back(vid);
      }
      for (int64_t vid : toErase)
        liveOnChip[size_t(r)].erase(vid);
    }
  }

  for (const auto &[edge, count] : edgeBurst) {
    if (query.rxDepth > 0 && count > query.rxDepth * 16) {
      feedback = {attempt,
                  "D",
                  "link RX depth overflow on edge (" + std::to_string(edge.first) + "," +
                      std::to_string(edge.second) + ")",
                  edge.first,
                  count,
                  query.rxDepth};
      return false;
    }
  }
  return true;
}

} // namespace

DistributedPlanResult planDistributedGraph(const DistributedGraphSpec &spec) {
  DistributedPlanResult out;
  std::string err;
  if (!spec.mesh.validate(err)) {
    out.verdict = FeasibilityVerdict::PhysicalImpossibility;
    out.diagnostic = err;
    return out;
  }
  const int64_t totalRanks = spec.mesh.totalRanks();
  const int64_t nOps = int64_t(spec.ops.size());
  out.placement.assign(size_t(nOps), 0);

  // Build hard pin map and validate no conflicting pins.
  std::vector<int64_t> fixedRank(size_t(nOps), -1);
  for (auto [opId, r] : spec.hardPins) {
    if (opId < 0 || opId >= nOps || r < 0 || r >= totalRanks) {
      out.verdict = FeasibilityVerdict::PhysicalImpossibility;
      out.diagnostic = "placement constraint: invalid hard pin on op " + std::to_string(opId);
      return out;
    }
    if (fixedRank[size_t(opId)] >= 0 && fixedRank[size_t(opId)] != r) {
      out.verdict = FeasibilityVerdict::PhysicalImpossibility;
      out.diagnostic = "placement constraint conflict on op " + std::to_string(opId);
      return out;
    }
    fixedRank[size_t(opId)] = r;
  }
  for (int64_t i = 0; i < nOps; ++i) {
    int64_t pr = spec.ops[size_t(i)].pinnedRank;
    if (pr >= 0) {
      if (pr >= totalRanks) {
        out.verdict = FeasibilityVerdict::PhysicalImpossibility;
        out.diagnostic = "placement constraint: pinned_rank out of mesh bounds";
        return out;
      }
      if (fixedRank[size_t(i)] >= 0 && fixedRank[size_t(i)] != pr) {
        out.verdict = FeasibilityVerdict::PhysicalImpossibility;
        out.diagnostic = "placement constraint conflict on op " + std::to_string(i);
        return out;
      }
      fixedRank[size_t(i)] = pr;
    }
  }

  for (int64_t i = 0; i < nOps; ++i) {
    if (fixedRank[size_t(i)] >= 0)
      out.placement[size_t(i)] = fixedRank[size_t(i)];
    else
      out.placement[size_t(i)] = (i * totalRanks) / std::max<int64_t>(1, nOps);
  }

  std::set<int64_t> uniquePhys;
  for (int64_t i = 0; i < nOps; ++i) {
    uniquePhys.insert(spec.mesh.physicalChip(out.placement[size_t(i)]));
    if (spec.ops[size_t(i)].collective) {
      for (int64_t r : spec.ops[size_t(i)].collective->ranks)
        uniquePhys.insert(spec.mesh.physicalChip(r));
    }
  }
  for (const auto &ret : spec.outputs)
    uniquePhys.insert(spec.mesh.physicalChip(ret.rank));
  out.usedChips = int64_t(uniquePhys.size());

  // Compute initial available values and required cross-rank transfers.
  std::map<int64_t, std::set<int64_t>> availableOn;
  std::map<int64_t, int64_t> primaryOwner;
  std::map<int64_t, int64_t> valBytes;
  for (const auto &in : spec.inputs) {
    valBytes[in.id] = in.bytes;
    primaryOwner[in.id] = in.owner;
    if (in.replica || (in.sharding && in.sharding->kind == ShardingKind::Replica)) {
      for (int64_t r = 0; r < totalRanks; ++r)
        availableOn[in.id].insert(r);
    } else if (in.sharding && !in.sharding->ranks.empty()) {
      for (int64_t r : in.sharding->ranks)
        availableOn[in.id].insert(r);
    } else {
      availableOn[in.id].insert(in.owner);
    }
  }

  for (int64_t i = 0; i < nOps; ++i) {
    const auto &op = spec.ops[size_t(i)];
    int64_t rank = out.placement[size_t(i)];
    for (size_t slot = 0; slot < op.operands.size(); ++slot) {
      int64_t vid = op.operands[slot];
      auto &holders = availableOn[vid];
      if (!holders.count(rank) && !holders.empty()) {
        int64_t sender = primaryOwner.count(vid) ? primaryOwner[vid] : *holders.begin();
        out.transfers.push_back({vid, sender, rank, i, int64_t(slot), valBytes[vid]});
        holders.insert(rank);
      }
    }
    if (op.collective)
      out.collectives.push_back(*op.collective);
    for (const auto &res : op.results) {
      valBytes[res.id] = res.bytes;
      primaryOwner[res.id] = rank;
      availableOn[res.id].insert(rank);
      if (op.collective) {
        for (int64_t pr : op.collective->ranks)
          availableOn[res.id].insert(pr);
      } else if (res.sharding && res.sharding->kind == ShardingKind::Replica) {
        for (int64_t r = 0; r < totalRanks; ++r)
          availableOn[res.id].insert(r);
      }
    }
  }

  for (const auto &ret : spec.outputs) {
    auto &holders = availableOn[ret.valId];
    if (!holders.count(ret.rank) && !holders.empty()) {
      int64_t sender = primaryOwner.count(ret.valId) ? primaryOwner[ret.valId] : *holders.begin();
      out.transfers.push_back({ret.valId, sender, ret.rank, -1, -1, valBytes[ret.valId]});
      holders.insert(ret.rank);
    }
  }

  out.callSchedule = spec.callSchedule;
  out.reconstructionVerified = verifyDistributedReconstruction(spec, out, err);
  if (!out.reconstructionVerified) {
    out.verdict = FeasibilityVerdict::PhysicalImpossibility;
    out.diagnostic = err;
    out.communicatorVerified = false;
    return out;
  }
  out.communicatorVerified = true;
  out.verdict = FeasibilityVerdict::Feasible;
  out.diagnostic = "verified";
  return out;
}

bool verifyDistributedReconstruction(const DistributedGraphSpec &spec, const DistributedPlanResult &candidate,
                                     std::string &reason) {
  if (!spec.mesh.validate(reason))
    return false;
  const int64_t totalRanks = spec.mesh.totalRanks();
  const int64_t nOps = int64_t(spec.ops.size());
  if (candidate.usedChips > 0 && candidate.usedChips != totalRanks) {
    reason = "placement constraint: unique chip count mismatch";
    return false;
  }
  if (int64_t(candidate.placement.size()) != nOps) {
    reason = "placement size mismatch";
    return false;
  }
  for (auto [opId, reqRank] : spec.hardPins) {
    if (opId < 0 || opId >= nOps || candidate.placement[size_t(opId)] != reqRank) {
      reason = "placement constraint violated on hard-pinned op " + std::to_string(opId);
      return false;
    }
  }
  for (int64_t i = 0; i < nOps; ++i) {
    int64_t r = candidate.placement[size_t(i)];
    if (r < 0 || r >= totalRanks) {
      reason = "placement rank out of range on op " + std::to_string(i);
      return false;
    }
    if (spec.ops[size_t(i)].pinnedRank >= 0 && r != spec.ops[size_t(i)].pinnedRank) {
      reason = "placement constraint violated on op " + std::to_string(i);
      return false;
    }
  }

  // Validate A->B->A call schedule (acyclic call DAG & serialized effect generations per alloc_id).
  if (!candidate.callSchedule.empty()) {
    std::map<int64_t, const CallScheduleEntry *> byId;
    for (const auto &c : candidate.callSchedule) {
      if (!byId.emplace(c.callId, &c).second) {
        reason = "duplicate call_id in call_schedule";
        return false;
      }
    }
    std::map<int64_t, std::set<int64_t>> seenGenByAlloc;
    std::map<int64_t, std::vector<int64_t>> adj;
    std::map<int64_t, int64_t> indeg;
    for (const auto &c : candidate.callSchedule)
      indeg[c.callId] = 0;
    for (const auto &c : candidate.callSchedule) {
      if (!seenGenByAlloc[c.allocId].insert(c.stateGen).second) {
        reason = "concurrent or duplicate state generation on shared allocation " + std::to_string(c.allocId);
        return false;
      }
      std::set<int64_t> uniquePreds;
      for (int64_t pred : c.predecessorCalls) {
        if (!byId.count(pred) || pred == c.callId) {
          reason = "invalid or cyclic call_schedule dependency";
          return false;
        }
        if (uniquePreds.insert(pred).second) {
          adj[pred].push_back(c.callId);
          indeg[c.callId]++;
        }
      }
    }
    std::queue<int64_t> q;
    for (const auto &[cid, deg] : indeg)
      if (deg == 0)
        q.push(cid);
    size_t visited = 0;
    while (!q.empty()) {
      int64_t u = q.front();
      q.pop();
      ++visited;
      for (int64_t v : adj[u]) {
        if (--indeg[v] == 0)
          q.push(v);
      }
    }
    if (visited != byId.size()) {
      reason = "cyclic call_schedule dependency";
      return false;
    }
  }

  // Index transfers by (valId, dstOp, toRank) and also general (valId, toRank) lookup.
  std::multimap<std::tuple<int64_t, int64_t, int64_t>, DistTransferSpec> txBySlot;
  std::multimap<std::pair<int64_t, int64_t>, DistTransferSpec> txByDest;
  for (const auto &t : candidate.transfers) {
    txBySlot.emplace(std::make_tuple(t.valId, t.dstOp, t.toRank), t);
    txByDest.emplace(std::make_pair(t.valId, t.toRank), t);
  }

  std::map<int64_t, std::set<int64_t>> availableOn;
  std::map<int64_t, TensorShardingSpec> shardingOf;
  for (const auto &in : spec.inputs) {
    if (in.sharding) {
      if (!validateCounts(in.sharding, in.sharding->ranks, in.sharding->counts, reason))
        return false;
      shardingOf[in.id] = *in.sharding;
    } else if (in.replica) {
      TensorShardingSpec rep;
      rep.kind = ShardingKind::Replica;
      rep.replicaEqual = true;
      shardingOf[in.id] = std::move(rep);
    } else {
      TensorShardingSpec comp;
      comp.kind = ShardingKind::Complete;
      comp.ranks = {in.owner};
      shardingOf[in.id] = std::move(comp);
    }
    if (in.replica || (in.sharding && in.sharding->kind == ShardingKind::Replica)) {
      for (int64_t r = 0; r < totalRanks; ++r)
        availableOn[in.id].insert(r);
    } else if (in.sharding && !in.sharding->ranks.empty()) {
      for (int64_t r : in.sharding->ranks)
        availableOn[in.id].insert(r);
    } else {
      availableOn[in.id].insert(in.owner);
    }
  }

  // Verify collectives ordering, counts, and rank sequences.
  std::vector<std::vector<CommunicatorCallSpec>> perRankCalls{static_cast<size_t>(totalRanks)};
  size_t collCursor = 0;
  std::map<std::pair<int64_t, int64_t>, int64_t> stateWriter;
  std::map<int64_t, int64_t> maxStateVersion;

  for (int64_t i = 0; i < nOps; ++i) {
    const auto &op = spec.ops[size_t(i)];
    int64_t rank = candidate.placement[size_t(i)];

    bool hasPartialOperand = false;
    bool hasReplicaOperand = false;
    for (int64_t vid : op.operands) {
      if (!shardingOf.count(vid))
        continue;
      if (shardingOf[vid].kind == ShardingKind::Partial)
        hasPartialOperand = true;
      if (shardingOf[vid].kind == ShardingKind::Replica)
        hasReplicaOperand = true;
    }

    bool producesPartial = false;
    for (const auto &res : op.results)
      if (res.sharding && res.sharding->kind == ShardingKind::Partial)
        producesPartial = true;

    // Rule 3 (09-distribution.md): never add replicated X into partial branches before reduction (P + 2X),
    // and never consume an unreduced Partial in a non-reduction / nonlinear op.
    if (op.kind == "add_on_partial" || (producesPartial && hasReplicaOperand)) {
      reason = "duplicated partial: replicated value consumed before partial reduction yields P + 2X at op " +
               std::to_string(i);
      return false;
    }
    if (hasPartialOperand && !isReductionOpKind(op.kind)) {
      reason = "duplicated partial: unreduced partial consumed directly before reduction at op " + std::to_string(i);
      return false;
    }
    if (op.softmaxAxis >= 0 && !op.globalSoftmaxReduced) {
      reason = "local sharded softmax without global maximum/denominator reduction at op " + std::to_string(i);
      return false;
    }

    // State update ownership and version monotonicity.
    if (op.stateResource >= 0) {
      int64_t ver = op.stateVersion;
      auto [wit, inserted] = stateWriter.emplace(std::make_pair(op.stateResource, ver), rank);
      if (!inserted && wit->second != rank) {
        reason = "multiple state owners writing resource " + std::to_string(op.stateResource) + " version " +
                 std::to_string(ver);
        return false;
      }
      if (maxStateVersion.count(op.stateResource) && ver <= maxStateVersion[op.stateResource]) {
        reason = "non-monotonic state version update on resource " + std::to_string(op.stateResource);
        return false;
      }
      maxStateVersion[op.stateResource] = ver;
    }

    // Verify all cross-rank operand uses have a verified transfer or equal local replica.
    // Public return operands route to their per-slot output rank checked in spec.outputs below.
    if (op.kind != "func.return")
      for (size_t slot = 0; slot < op.operands.size(); ++slot) {
        int64_t vid = op.operands[slot];
        int64_t dstRank = rank;
        if (op.collective && slot < op.collective->inputRanks.size()) {
          int64_t ord = op.collective->inputRanks[slot];
          if (ord >= 0 && size_t(ord) < op.collective->ranks.size())
            dstRank = op.collective->ranks[size_t(ord)];
        }
        auto &holders = availableOn[vid];
        if (holders.count(dstRank))
          continue;
        bool matched = false;
        auto range = txBySlot.equal_range(std::make_tuple(vid, i, dstRank));
        for (auto it = range.first; it != range.second; ++it) {
          if (holders.count(it->second.fromRank)) {
            matched = true;
            break;
          }
        }
        if (!matched) {
          auto dRange = txByDest.equal_range(std::make_pair(vid, dstRank));
          for (auto it = dRange.first; it != dRange.second; ++it) {
            if (holders.count(it->second.fromRank)) {
              matched = true;
              break;
            }
          }
        }
        if (!matched) {
          reason = "omitted transfer of value " + std::to_string(vid) + " to op " + std::to_string(i) +
                   " on rank " + std::to_string(dstRank);
          return false;
        }
        holders.insert(dstRank);
      }

    if (op.collective) {
      if (collCursor >= candidate.collectives.size()) {
        reason = "missing collective record for op " + std::to_string(i);
        return false;
      }
      const CollectiveOpSpec &candC = candidate.collectives[collCursor++];
      const CollectiveOpSpec &reqC = *op.collective;
      if (candC.op != reqC.op || candC.communicator != reqC.communicator || candC.sequence != reqC.sequence) {
        reason = "mismatched collective identity at op " + std::to_string(i);
        return false;
      }
      if (candC.ranks != reqC.ranks) {
        reason = "reordered rank list in collective at op " + std::to_string(i);
        return false;
      }
      if (candC.kind != reqC.kind || candC.tree != reqC.tree || candC.counts != reqC.counts) {
        reason = "mismatched collective reduction tree or counts at op " + std::to_string(i);
        return false;
      }
      std::optional<TensorShardingSpec> shHint =
          op.results.empty() ? std::nullopt : op.results[0].sharding;
      if (!validateCounts(shHint, candC.ranks, candC.counts, reason, candC.op))
        return false;
      for (int64_t r : candC.ranks) {
        if (r < 0 || r >= totalRanks) {
          reason = "collective participant rank out of range";
          return false;
        }
        perRankCalls[size_t(r)].push_back(
            {candC.communicator, candC.sequence, candC.op, candC.ranks, 0, -1, 0});
      }
    }

    for (size_t resIdx = 0; resIdx < op.results.size(); ++resIdx) {
      const auto &res = op.results[resIdx];
      int64_t ownerRank = rank;
      if (op.collective && resIdx < op.collective->outputRanks.size()) {
        int64_t ord = op.collective->outputRanks[resIdx];
        if (ord >= 0 && size_t(ord) < op.collective->ranks.size())
          ownerRank = op.collective->ranks[size_t(ord)];
      }
      availableOn[res.id].insert(ownerRank);
      if (res.sharding) {
        if (!validateCounts(res.sharding, res.sharding->ranks, res.sharding->counts, reason))
          return false;
        shardingOf[res.id] = *res.sharding;
      } else {
        shardingOf[res.id] = {ShardingKind::Complete, {ownerRank}, {}, 0, false, "", "", {}};
      }
      if (op.collective && op.collective->outputRanks.empty()) {
        for (int64_t pr : op.collective->ranks)
          availableOn[res.id].insert(pr);
      } else if (res.sharding && res.sharding->kind == ShardingKind::Replica) {
        for (int64_t r = 0; r < totalRanks; ++r)
          availableOn[res.id].insert(r);
      }
    }
  }

  for (const auto &ret : spec.outputs) {
    auto &holders = availableOn[ret.valId];
    if (holders.count(ret.rank))
      continue;
    bool matched = false;
    auto dRange = txByDest.equal_range(std::make_pair(ret.valId, ret.rank));
    for (auto it = dRange.first; it != dRange.second; ++it) {
      if (holders.count(it->second.fromRank)) {
        matched = true;
        break;
      }
    }
    if (!matched) {
      reason = "omitted transfer for output value " + std::to_string(ret.valId) + " on rank " +
               std::to_string(ret.rank);
      return false;
    }
    holders.insert(ret.rank);
  }

  return verifyCommunicatorProgress(totalRanks, perRankCalls, reason);
}

bool verifyCommunicatorProgress(int64_t numRanks, llvm::ArrayRef<std::vector<CommunicatorCallSpec>> perRankPrograms,
                                std::string &reason) {
  if (int64_t(perRankPrograms.size()) != numRanks) {
    reason = "communicator program list size differs from rank count";
    return false;
  }
  using BarrierKey = std::pair<int64_t, int64_t>; // (communicator, sequence)
  std::map<BarrierKey, std::vector<int64_t>> declaredRanks;
  std::map<BarrierKey, std::set<int64_t>> observedRanks;
  std::map<int64_t, std::map<int64_t, int64_t>> rankSeqCursor;

  for (int64_t r = 0; r < numRanks; ++r) {
    for (const auto &call : perRankPrograms[size_t(r)]) {
      if (call.creditCap > 0 && call.creditsNeeded > call.creditCap) {
        reason = "communicator deadlock: credits needed exceed pool capacity";
        return false;
      }
      if (!llvm::is_contained(call.ranks, r)) {
        reason = "reordered rank: rank " + std::to_string(r) + " absent from communicator participant list";
        return false;
      }
      BarrierKey key{call.communicator, call.sequence};
      auto [dit, ins] = declaredRanks.emplace(key, call.ranks);
      if (!ins && dit->second != call.ranks) {
        reason = "reordered rank: mismatched participant order across ranks on communicator " +
                 std::to_string(call.communicator);
        return false;
      }
      observedRanks[key].insert(r);
      int64_t expectedSeq = rankSeqCursor[r][call.communicator]++;
      if (call.sequence != expectedSeq) {
        reason = "communicator sequence mismatch on rank " + std::to_string(r);
        return false;
      }
    }
  }

  // Ensure every participant entered every barrier instance.
  std::vector<BarrierKey> nodes;
  std::map<BarrierKey, size_t> nodeId;
  for (const auto &[key, parts] : declaredRanks) {
    const auto &seen = observedRanks[key];
    for (int64_t r : parts) {
      if (!seen.count(r)) {
        reason = "communicator deadlock: missing participant rank " + std::to_string(r) + " on communicator " +
                 std::to_string(key.first) + " seq " + std::to_string(key.second);
        return false;
      }
    }
    nodeId[key] = nodes.size();
    nodes.push_back(key);
  }

  // Build global barrier-synchronization wait-for graph:
  // If rank `r` calls B_i immediately before B_{i+1}, B_i happens-before B_{i+1}.
  // Any directed cycle in this graph means every collective in the cycle is mutually waiting -> deadlock.
  std::vector<std::set<size_t>> adj(nodes.size());
  std::vector<int64_t> indeg(nodes.size(), 0);
  for (int64_t r = 0; r < numRanks; ++r) {
    const auto &prog = perRankPrograms[size_t(r)];
    for (size_t i = 0; i + 1 < prog.size(); ++i) {
      size_t u = nodeId[{prog[i].communicator, prog[i].sequence}];
      size_t v = nodeId[{prog[i + 1].communicator, prog[i + 1].sequence}];
      if (u == v || adj[u].insert(v).second)
        indeg[v]++;
    }
  }

  std::queue<size_t> q;
  for (size_t i = 0; i < nodes.size(); ++i)
    if (indeg[i] == 0)
      q.push(i);

  size_t visited = 0;
  while (!q.empty()) {
    size_t u = q.front();
    q.pop();
    ++visited;
    for (size_t v : adj[u]) {
      if (--indeg[v] == 0)
        q.push(v);
    }
  }
  if (visited != nodes.size()) {
    reason = "communicator deadlock: circular wait between overlapping communicators";
    return false;
  }
  return true;
}

DistributedFeasibilityResult solveDistributedFeasibility(const DistributedFeasibilityQuery &query) {
  DistributedFeasibilityResult res;
  res.usedMandatory = query.mandatoryOnly;
  const int64_t n = int64_t(query.ops.size());
  const int64_t R = query.numRanks;
  if (n == 0 || R <= 0) {
    res.verdict = FeasibilityVerdict::Feasible;
    res.placement.assign(size_t(n), 0);
    return res;
  }

  std::vector<int64_t> hardPin(size_t(n), -1);
  for (auto [opId, r] : query.hardPins) {
    if (opId < 0 || opId >= n || r < 0 || r >= R) {
      res.verdict = FeasibilityVerdict::PhysicalImpossibility;
      res.reason = "invalid hard pin";
      return res;
    }
    if (hardPin[size_t(opId)] >= 0 && hardPin[size_t(opId)] != r) {
      res.verdict = FeasibilityVerdict::PhysicalImpossibility;
      res.reason = "conflicting hard pins on op " + std::to_string(opId);
      return res;
    }
    hardPin[size_t(opId)] = r;
  }
  for (int64_t i = 0; i < n; ++i) {
    int64_t pr = query.ops[size_t(i)].pinnedRank;
    if (pr >= 0) {
      if (pr >= R || (hardPin[size_t(i)] >= 0 && hardPin[size_t(i)] != pr)) {
        res.verdict = FeasibilityVerdict::PhysicalImpossibility;
        res.reason = "conflicting pinned_rank on op " + std::to_string(i);
        return res;
      }
      hardPin[size_t(i)] = pr;
    }
  }

  // Necessary physical SRAM lower bound: every single op requires at least its own
  // weights + operands + result simultaneously on one chip.
  if (query.chipSramBytes > 0) {
    int64_t totalWeightsAndMax = 0;
    for (int64_t i = 0; i < n; ++i) {
      const auto &op = query.ops[size_t(i)];
      totalWeightsAndMax += op.weightBytes;
      int64_t minOpBytes = op.weightBytes + op.resultBytes;
      for (int64_t p : op.operands)
        if (p >= 0 && p < n)
          minOpBytes += query.ops[size_t(p)].resultBytes;
      if (minOpBytes > query.chipSramBytes) {
        res.verdict = FeasibilityVerdict::PhysicalImpossibility;
        res.certificate = ImpossibilityCertificate{
            "single_op_exceeds_chip_sram",
            minOpBytes,
            query.chipSramBytes,
            0,
            "op " + std::to_string(i) + " minimum live+weight footprint (" + std::to_string(minOpBytes) +
                "B) exceeds chip SRAM (" + std::to_string(query.chipSramBytes) + "B)",
        };
        res.reason = res.certificate->detail;
        return res;
      }
    }
    if (totalWeightsAndMax > R * query.chipSramBytes) {
      res.verdict = FeasibilityVerdict::PhysicalImpossibility;
      res.certificate = ImpossibilityCertificate{
          "cluster_sram_lower_bound",
          totalWeightsAndMax,
          R * query.chipSramBytes,
          0,
          "mandatory resident weight bytes exceed total cluster SRAM",
      };
      res.reason = res.certificate->detail;
      return res;
    }
  }

  std::vector<int64_t> start = query.initialPlacement;
  if (int64_t(start.size()) != n) {
    start.resize(size_t(n), 0);
    for (int64_t i = 0; i < n; ++i)
      start[size_t(i)] = hardPin[size_t(i)] >= 0 ? hardPin[size_t(i)] : (i * R) / n;
  } else {
    for (int64_t i = 0; i < n; ++i)
      if (hardPin[size_t(i)] >= 0)
        start[size_t(i)] = hardPin[size_t(i)];
  }

  std::unordered_set<std::string> visited;
  std::deque<std::vector<int64_t>> worklist;
  visited.insert(serializePlacementKey(start));
  worklist.push_back(std::move(start));

  int64_t attempt = 0;
  while (!worklist.empty()) {
    if (query.searchBudget > 0 && attempt >= query.searchBudget) {
      res.verdict = FeasibilityVerdict::PlanningUnresolved;
      res.budgetExhausted = true;
      res.repartitionRounds = attempt;
      res.memoizedConflicts = int64_t(res.feedbackHistory.size());
      res.certificate = std::nullopt;
      res.reason = "PlanningUnresolved: distributed search budget exhausted (" +
                   std::to_string(query.searchBudget) + ")";
      return res;
    }

    std::vector<int64_t> cur = std::move(worklist.front());
    worklist.pop_front();
    ++attempt;

    ConflictFeedback fb;
    if (evalPhysicalCandidate(query, cur, attempt, fb)) {
      res.verdict = FeasibilityVerdict::Feasible;
      res.placement = std::move(cur);
      res.repartitionRounds = attempt - 1;
      res.memoizedConflicts = int64_t(res.feedbackHistory.size());
      res.reason = "feasible";
      return res;
    }
    res.feedbackHistory.push_back(fb);

    // Conflict-guided neighbor generation first (move unpinned ops off the violated chip),
    // followed by mandatory full single-op move enumeration for guaranteed finite completeness.
    auto pushCand = [&](const std::vector<int64_t> &cand) {
      std::string k = serializePlacementKey(cand);
      if (visited.insert(std::move(k)).second)
        worklist.push_back(cand);
    };

    if (fb.violatedChip >= 0) {
      for (int64_t i = n - 1; i >= 0; --i) {
        if (hardPin[size_t(i)] >= 0 || cur[size_t(i)] != fb.violatedChip)
          continue;
        for (int64_t r = 0; r < R; ++r) {
          if (r == fb.violatedChip)
            continue;
          auto next = cur;
          next[size_t(i)] = r;
          pushCand(next);
        }
      }
    }

    // Mandatory fallback: allow single-op reassignment of every unpinned op so every
    // reachable legal placement can be visited without optional heuristic assumptions.
    res.usedMandatory = true;
    for (int64_t i = 0; i < n; ++i) {
      if (hardPin[size_t(i)] >= 0)
        continue;
      for (int64_t r = 0; r < R; ++r) {
        if (r == cur[size_t(i)])
          continue;
        auto next = cur;
        next[size_t(i)] = r;
        pushCand(next);
      }
    }
  }

  res.verdict = FeasibilityVerdict::PhysicalImpossibility;
  res.repartitionRounds = attempt;
  res.memoizedConflicts = int64_t(res.feedbackHistory.size());
  res.certificate = ImpossibilityCertificate{
      "exhaustive_distributed_state_space",
      0,
      query.chipSramBytes,
      attempt,
      "exhausted all " + std::to_string(attempt) + " legal rank placements without feasible SRAM/link assignment",
  };
  res.reason = res.certificate->detail;
  return res;
}

} // namespace tspc::ir
