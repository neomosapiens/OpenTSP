#ifndef TSPC_IR_PHYSICAL_H
#define TSPC_IR_PHYSICAL_H
#include "tspc/IR/Graph.h"

namespace tspc::ir {

struct Window {
  int64_t logicalValue, offset, validLanes;
};

/// Build in a private module. The caller owns the new revision and the
/// original remains valid even when no physical strategy is applicable.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> lowerTile(mlir::ModuleOp source, int64_t sequenceCapacity = -1,
                                                                 int64_t elementCapacity = -1,
                                                                 int64_t stringCapacity = -1,
                                                                 bool approximateF32Matmul = false);
mlir::LogicalResult verifyPhysical(mlir::ModuleOp module, const Program &program);
void registerTilePass();

} // namespace tspc::ir
#endif
