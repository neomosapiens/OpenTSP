#ifndef TSPC_IR_DEVICESHAPE_H
#define TSPC_IR_DEVICESHAPE_H
#include "tspc/IR/Graph.h"

namespace tspc::ir {
/// Refine physical sizes from the verified invocation without rewriting
/// the logical program. A fixed element count need not imply fixed axes.
struct DeviceShape {
  mlir::Type type;
  int64_t capacity;
  // The verified integer_values row stores the original SSA id followed
  // by exact signed elements, possibly none for an empty tensor.
  mlir::DenseI64ArrayAttr integers = {};
  int64_t scanLimit = -1;
  bool unreachable = false;
  bool checkGuard = false;
};
mlir::FailureOr<llvm::SmallVector<DeviceShape>> deviceShapes(mlir::ModuleOp source, const GraphIndex &index);
mlir::FailureOr<int64_t> broadcastCapacity(mlir::Operation *op, mlir::RankedTensorType result,
                                            llvm::ArrayRef<DeviceShape> inputs);
llvm::StringRef singleStep(mlir::Operation *op);
} // namespace tspc::ir
#endif
