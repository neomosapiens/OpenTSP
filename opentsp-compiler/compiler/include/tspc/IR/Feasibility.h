//===- Feasibility.h - Native joint feasibility, causality, and recovery solver ---*- C++ -*-===//
#ifndef TSPC_IR_FEASIBILITY_H
#define TSPC_IR_FEASIBILITY_H

#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tspc::ir {

enum class FeasibilityVerdict {
  Feasible,
  PhysicalImpossibility,
  PlanningUnresolved,
};

const char *verdictName(FeasibilityVerdict verdict);

struct SlotStep {
  bool isDrop = false;
  int64_t node = 0;
  int64_t slot = 0;
};

struct ImpossibilityCertificate {
  std::string kind;
  int64_t requiredBytes = 0;
  int64_t availableBytes = 0;
  int64_t exploredStates = 0;
  std::string detail;
};

struct SlotQuery {
  std::vector<std::vector<int64_t>> deps;
  int64_t slots = 0;
  std::vector<uint64_t> masks;
  std::vector<bool> effectful;
  std::vector<int64_t> outputs; // empty -> {deps.size() - 1}
  std::vector<int64_t> weights; // empty -> all 1s
  bool allowReplay = true;
  bool useMandatory = true;
  int64_t optionalBudget = 0; // 0 = unlimited
  int64_t hardBudget = 0;     // 0 = unlimited
};

/// Bytes that must be resident together, one entry per pinned object, against the SRAM that can hold them.
struct ByteQuery {
  std::vector<int64_t> pinnedBytes;
  int64_t capacityBytes = 0;
};

struct SlotSolution {
  FeasibilityVerdict verdict = FeasibilityVerdict::PlanningUnresolved;
  std::vector<SlotStep> steps;
  std::optional<ImpossibilityCertificate> certificate;
  int64_t exploredStates = 0;
  bool optionalStalled = false;
  bool usedMandatory = false;
  bool usedReplay = false;
  bool budgetExhausted = false;
  std::string reason;
};

struct CausalAction {
  int64_t step = 0;
  std::vector<int64_t> requiredInputs;
};

struct CausalBranch {
  std::string name;
  std::vector<int64_t> offlineMasks;
  std::vector<CausalAction> actions;
  std::vector<int64_t> inputAvailableStep;
};

struct CausalQuery {
  int64_t revealStep = 1;
  std::vector<CausalBranch> branches;
};

struct CausalSolution {
  FeasibilityVerdict verdict = FeasibilityVerdict::PlanningUnresolved;
  int64_t commonOfflineLayout = -1;
  std::vector<int64_t> chosenOfflineLayouts;
  std::optional<ImpossibilityCertificate> certificate;
  std::string reason;
};

struct RematPlanStep {
  bool isDrop = false;
  int64_t target = 0; // op index in block if !isDrop, SSA value ordinal in block if isDrop
};

/// Finite-state scratch-slot joint feasibility solver with optional search and mandatory complete fallback.
SlotSolution solveSlotModel(const SlotQuery &query);

/// Independently verify a witness against data dependencies, masks, slot disjointness, and effect non-replayability.
bool verifySlotWitness(const SlotQuery &query, llvm::ArrayRef<SlotStep> steps, std::string &error);

/// Causal offline-layout and input-availability strategy solver across observationally indistinguishable branches.
CausalSolution solveCausalStrategy(const CausalQuery &query);

/// Independently verify a candidate causal strategy for branch-indistinguishability and zero future-input usage.
bool verifyCausalStrategy(const CausalQuery &query, const CausalSolution &candidate, std::string &error);

/// The certificate for pinned objects that cannot fit, or none when they fit or the query is malformed.
std::optional<ImpossibilityCertificate> proveByteBound(const ByteQuery &query);

/// Accept a PhysicalImpossibility certificate only with the query it is about. The query is solved again and must
/// give the same kind and figures. A claim without its query, or made after budget exhaustion, is refused.
bool validateCertificate(const ImpossibilityCertificate &cert, bool budgetExhausted, std::string &error,
                         const SlotQuery *slotQuery = nullptr, const CausalQuery *causalQuery = nullptr,
                         const ByteQuery *byteQuery = nullptr);

/// True if an IR-3 @tile operation reads/writes mutable state or commits persistent outputs.
bool isEffectfulTileOp(mlir::Operation *op, mlir::ModuleOp module = nullptr);

/// True if the module contains any mutable state resident or effectful tile operation.
bool hasTileEffects(mlir::ModuleOp module);

/// Compute a minimum-peak topological ordering of operations in @tile respecting data and effect edges.
std::vector<int64_t> computeMinPeakOrder(mlir::Block &body);

/// Compute an IR-3 execution plan (alternate order + optional pure rematerialization) under `sramWords` transient slots.
/// The model gives every operation result one Bank-1 word. `query` receives the problem that was solved.
bool computeTileRematPlan(mlir::Block &body, mlir::ModuleOp module, int64_t sramWords, int64_t searchBudget,
                          bool mandatoryOnly, std::vector<RematPlanStep> &plan, FeasibilityVerdict &verdict,
                          std::optional<ImpossibilityCertificate> &cert, std::string &reason,
                          bool *usedMandatory = nullptr, SlotQuery *query = nullptr);

/// Compute sorted unique @tile argument indices and op indices in the closed backward cone of `resultIndices`.
void computeClosedBackwardCone(mlir::Block &body, llvm::ArrayRef<int64_t> resultIndices,
                               llvm::SmallVectorImpl<int64_t> &argIndices,
                               llvm::SmallVectorImpl<int64_t> &opIndices);

/// Build a standalone @tile module containing only `opIndices` and returning `resultIndices` from `argIndices`.
mlir::OwningOpRef<mlir::ModuleOp> buildStreamSliceModule(
    mlir::ModuleOp orig, llvm::ArrayRef<int64_t> argIndices, llvm::ArrayRef<int64_t> opIndices,
    llvm::ArrayRef<int64_t> resultIndices, llvm::ArrayRef<mlir::Operation *> preindexedOps = {});

} // namespace tspc::ir

#endif
