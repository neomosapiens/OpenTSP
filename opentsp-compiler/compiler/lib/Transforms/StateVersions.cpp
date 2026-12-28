#include "tspc/Transforms/StateVersions.h"
#include "tspc/ServingABI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
namespace shlo = mlir::stablehlo;
namespace {
bool writesState(shlo::CompositeOp op) {
  auto name = tspc::servingName(op.getName());
  return name == "state_write" || name == "kv_write";
}
// Only pure, region-free dependencies can move across an update. Another
// serving composite may itself carry a state version and needs separate proof.
bool dependenciesBefore(Value value, Operation *anchor, llvm::DenseSet<Operation *> &seen,
                         SmallVectorImpl<Operation *> &moves) {
  if (auto argument = dyn_cast<BlockArgument>(value)) return argument.getOwner() == anchor->getBlock();
  Operation *def = value.getDefiningOp();
  if (!def || def->getBlock() != anchor->getBlock() || def == anchor) return false;
  if (def->isBeforeInBlock(anchor)) return true;
  if (!seen.insert(def).second) return true;
  if (isa<shlo::CompositeOp>(def) || def->getNumRegions() || !isMemoryEffectFree(def)) return false;
  for (Value operand : def->getOperands())
    if (!dependenciesBefore(operand, anchor, seen, moves)) return false;
  moves.push_back(def);
  return true;
}
} // namespace

namespace tspc {
LogicalResult legalizeStateVersions(ModuleOp module) {
  auto main = module.lookupSymbol<func::FuncOp>("main");
  if (!main || main.isExternal() || !llvm::hasSingleElement(main.getBody())) return success();
  Block &body = main.getBody().front();
  SmallVector<shlo::CompositeOp> writes;
  llvm::DenseMap<Value, Operation *> consumers;
  for (auto op : body.getOps<shlo::CompositeOp>()) {
    if (!writesState(op) || op.getNumOperands() == 0) continue;
    if (!consumers.try_emplace(op.getOperand(0), op).second)
      return op.emitOpError("divergent state writes require separate resident state arguments");
    writes.push_back(op);
  }
  for (auto write : writes) {
    SmallVector<Operation *> users(write.getOperand(0).getUsers());
    for (Operation *user : users) {
      if (user == write || user->getBlock() != &body || user->isBeforeInBlock(write)) continue;
      auto read = dyn_cast<shlo::CompositeOp>(user);
      if (!read || servingName(read.getName()) != "state_read")
        return user->emitOpError("older state version has an unsupported post-update use; use separate resident state storage");
      auto readStage = read->getAttr("tsp_part.stage"), writeStage = write->getAttr("tsp_part.stage");
      if (readStage && writeStage && readStage != writeStage)
        return read.emitOpError("older state reads must share a stage with the update");
      llvm::DenseSet<Operation *> seen;
      SmallVector<Operation *> moves;
      for (Value operand : read.getOperands())
        if (!dependenciesBefore(operand, write, seen, moves))
          return read.emitOpError("older state read depends on updated state; use separate resident state storage");
      for (Operation *dependency : moves) dependency->moveBefore(write);
      read->moveBefore(write);
    }
  }
  return success();
}
} // namespace tspc
