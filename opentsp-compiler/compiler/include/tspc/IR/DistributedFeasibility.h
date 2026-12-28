//===- DistributedFeasibility.h - Native IR-2 distribution, reconstruction, deadlock & feedback -*- C++ -*-===//
#ifndef TSPC_IR_DISTRIBUTED_FEASIBILITY_H
#define TSPC_IR_DISTRIBUTED_FEASIBILITY_H

#include "tspc/IR/Feasibility.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tspc::ir {

struct MeshAxisSpec {
  std::string name;
  int64_t size = 1;
};

struct DeviceMeshSpec {
  std::vector<MeshAxisSpec> axes;
  std::vector<int64_t> binding; // optional physical chip mapping (size == totalRanks())

  int64_t totalRanks() const;
  bool validate(std::string &error) const;
  int64_t physicalChip(int64_t logicalRank) const;
};

enum class ShardingKind {
  Complete,
  Replica,
  Partial,
};

struct TensorShardingSpec {
  ShardingKind kind = ShardingKind::Complete;
  std::vector<int64_t> ranks;
  std::vector<int64_t> counts;
  int64_t total = 0;
  bool replicaEqual = false;
  std::string partialCombine; // "add" | "max"
  std::string partialTree;    // "balanced" | "linear"
  std::vector<std::string> remainingAxes;
};

struct CollectiveOpSpec {
  std::string op; // "all_reduce" | "reduce_scatter" | "all_gather" | "all_to_all"
  int64_t communicator = 0;
  int64_t sequence = 0;
  std::vector<int64_t> ranks;
  std::vector<int64_t> counts;
  std::vector<int64_t> inputRanks;
  std::vector<int64_t> outputRanks;
  std::string kind = "add";
  std::string tree = "balanced";
  std::string algo = "auto";
};

struct CallScheduleEntry {
  int64_t callId = 0;
  std::string region;
  int64_t allocId = 0;
  int64_t stateGen = 0;
  std::vector<int64_t> predecessorCalls;
};

struct DistInputSpec {
  int64_t id = 0;
  int64_t bytes = 0;
  int64_t owner = 0;
  bool replica = false;
  std::optional<TensorShardingSpec> sharding;
};

struct DistResultSpec {
  int64_t id = 0;
  int64_t bytes = 0;
  std::optional<TensorShardingSpec> sharding;
};

struct DistOpSpec {
  int64_t id = 0;
  std::string kind;
  std::vector<int64_t> operands;
  std::vector<DistResultSpec> results;
  int64_t pinnedRank = -1;
  bool nonlinear = false;
  int64_t softmaxAxis = -1;
  bool globalSoftmaxReduced = false;
  int64_t stateResource = -1;
  int64_t stateVersion = -1;
  std::optional<CollectiveOpSpec> collective;
};

struct DistOutputSpec {
  int64_t valId = 0;
  int64_t rank = 0;
};

struct DistTransferSpec {
  int64_t valId = 0;
  int64_t fromRank = 0;
  int64_t toRank = 0;
  int64_t dstOp = -1;
  int64_t dstSlot = -1;
  int64_t bytes = 0;
};

struct DistributedGraphSpec {
  DeviceMeshSpec mesh;
  std::vector<DistInputSpec> inputs;
  std::vector<DistOpSpec> ops;
  std::vector<DistOutputSpec> outputs;
  std::vector<std::pair<int64_t, int64_t>> hardPins; // (op_id, rank)
  int64_t stages = 1;
  std::vector<CallScheduleEntry> callSchedule;
};

struct DistributedPlanResult {
  FeasibilityVerdict verdict = FeasibilityVerdict::PlanningUnresolved;
  std::string diagnostic;
  int64_t usedChips = 0;
  std::vector<int64_t> placement;
  std::vector<DistTransferSpec> transfers;
  std::vector<CollectiveOpSpec> collectives;
  std::vector<CallScheduleEntry> callSchedule;
  bool reconstructionVerified = false;
  bool communicatorVerified = false;
};

struct CommunicatorCallSpec {
  int64_t communicator = 0;
  int64_t sequence = 0;
  std::string op = "all_reduce";
  std::vector<int64_t> ranks;
  int64_t creditsNeeded = 0;
  int64_t creditPool = -1;
  int64_t creditCap = 0;
};

struct FeedbackOpSpec {
  int64_t id = 0;
  std::vector<int64_t> operands;
  int64_t resultBytes = 0;
  int64_t weightBytes = 0;
  int64_t pinnedRank = -1;
};

struct ConflictFeedback {
  int64_t attempt = 0;
  std::string owner; // "C" | "D"
  std::string reason;
  int64_t violatedChip = -1;
  int64_t needed = 0;
  int64_t available = 0;
};

struct DistributedFeasibilityQuery {
  std::vector<FeedbackOpSpec> ops;
  int64_t numRanks = 1;
  std::vector<int64_t> initialPlacement;
  int64_t chipSramBytes = 0;
  int64_t rxDepth = 4;
  std::vector<std::pair<int64_t, int64_t>> hardPins;
  std::vector<std::pair<int64_t, int64_t>> sameChipConflicts;
  bool mandatoryOnly = false;
  int64_t searchBudget = 0;
};

struct DistributedFeasibilityResult {
  FeasibilityVerdict verdict = FeasibilityVerdict::PlanningUnresolved;
  std::vector<int64_t> placement;
  int64_t repartitionRounds = 0;
  int64_t memoizedConflicts = 0;
  std::vector<ConflictFeedback> feedbackHistory;
  bool usedMandatory = false;
  bool budgetExhausted = false;
  std::optional<ImpossibilityCertificate> certificate;
  std::string reason;
};

/// Build a verified distributed plan from explicit/constrained/mesh specifications.
DistributedPlanResult planDistributedGraph(const DistributedGraphSpec &spec);

/// Independently verify every operand occurrence, public return, partial sum rule,
/// collective protocol, rank ordering, state version, and hard constraint.
bool verifyDistributedReconstruction(const DistributedGraphSpec &spec, const DistributedPlanResult &candidate,
                                     std::string &reason);

/// Build global barrier/wait-for event graph across rank programs and detect deadlocks.
bool verifyCommunicatorProgress(int64_t numRanks, llvm::ArrayRef<std::vector<CommunicatorCallSpec>> perRankPrograms,
                                std::string &reason);

/// Closed-loop B <-> C/D distributed feasibility search with conflict feedback & memoization.
DistributedFeasibilityResult solveDistributedFeasibility(const DistributedFeasibilityQuery &query);

} // namespace tspc::ir

#endif
