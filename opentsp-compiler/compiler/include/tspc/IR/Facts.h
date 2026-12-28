#ifndef TSPC_IR_FACTS_H
#define TSPC_IR_FACTS_H

#include "tspc/IR/Graph.h"

namespace tspc::ir {

mlir::LogicalResult verifySlots(mlir::Operation *operation, mlir::Attribute attr);
int64_t sourceResult(mlir::Operation *op, int64_t result);

/// One row per dynamic dimension. Equal classes share their smallest flattened
/// dimension ID. Intervals include both endpoints and admit zero-length axes.
struct Dimension {
  int64_t value, axis, representative, min, max, multiple;
};
struct ShapeFacts {
  llvm::SmallVector<Dimension> dimensions;
  /// Each equality class may have several names, e.g. Identity(x[N]) -> y[M].
  llvm::DenseMap<int64_t, llvm::SmallVector<mlir::StringAttr, 1>> names;
  static mlir::FailureOr<ShapeFacts> infer(mlir::ModuleOp module, const GraphIndex &index);
  mlir::DictionaryAttr encode(mlir::MLIRContext *context, int64_t revision) const;
};
mlir::LogicalResult verifyFacts(mlir::ModuleOp module, const GraphIndex &index, const Program &program);

} // namespace tspc::ir
#endif
