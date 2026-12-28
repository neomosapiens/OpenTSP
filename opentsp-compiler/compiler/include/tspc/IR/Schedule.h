#ifndef TSPC_IR_SCHEDULE_H
#define TSPC_IR_SCHEDULE_H
#include "tspc/IR/Program.h"
#include "tspc/Sched/Place.h"
#include "mlir/IR/OwningOpRef.h"

namespace tspc::ir {

struct IndependentGroupTransfer {
  int64_t globalValue = 0;
  int64_t fromGroup = 0;
  int64_t toGroup = 0;
  int64_t fromChip = 0;
  int64_t toChip = 0;
};

struct IndependentGroupSpec {
  int64_t groupIndex = 0;
  int64_t chip = 0;
  bool coupled = false;
  llvm::SmallVector<int64_t> chips;
  llvm::SmallVector<int64_t> outputLocalChips;
  int64_t stateGen = 0;
  int64_t epoch = 0;
  llvm::SmallVector<int64_t> opIndices;
  llvm::SmallVector<int64_t> inputGlobalIds;
  llvm::SmallVector<int64_t> outputGlobalIds;
};

struct IndependentGroupPlan {
  int64_t chips = 1;
  llvm::SmallVector<IndependentGroupSpec, 0> groups;
  llvm::SmallVector<IndependentGroupTransfer> transfers;
  llvm::SmallVector<int64_t> finalResultIds;
  llvm::SmallVector<mlir::Operation *> tileOps;
  llvm::SmallVector<mlir::Value> globalValues;
};

mlir::FailureOr<IndependentGroupPlan> partitionIndependentGroups(mlir::ModuleOp module);
mlir::OwningOpRef<mlir::ModuleOp> buildGroupSliceModule(mlir::ModuleOp orig,
                                                        const IndependentGroupPlan &plan,
                                                        const IndependentGroupSpec &group);

mlir::ArrayAttr encodeTopologyEdges(mlir::Builder &b, const sched::Topology &topo);
bool decodeTopologyEdges(mlir::DictionaryAttr schedule, int64_t &chipsOut,
                         sched::Topology &topoOut, std::string &err);

mlir::LogicalResult verifySchedule(mlir::ModuleOp module, const Program &program);
void registerSchedulePass();
} // namespace tspc::ir
#endif
