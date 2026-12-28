#ifndef TSPC_IR_TRANSFORM_H
#define TSPC_IR_TRANSFORM_H

#include "tspc/IR/Graph.h"

namespace tspc::ir {
/// An old ordinal maps to exactly one replacement in a value-preserving
/// merge. Multiple old ordinals may map to the same target.
struct TransformMap {
  llvm::SmallVector<int64_t> nodes, values;
};

/// Verify the correspondence against the previous typed revision. Return the
/// origin union expected at every current operation, in source order.
mlir::FailureOr<mlir::ArrayAttr> verifyTransform(mlir::ModuleOp module, const GraphIndex &current);
mlir::LogicalResult mergeProducers(mlir::ModuleOp module);
void registerMergePass();
} // namespace tspc::ir
#endif
