#ifndef TSPC_IR_DEVICEMAP_H
#define TSPC_IR_DEVICEMAP_H
#include "mlir/IR/Builders.h"

namespace tspc::ir {
/// A logical vector occupies one word or an ordered pair of i32 words.
/// Predicates use canonical i32 0/1 at window boundaries. Machine masks
/// produced by comparisons never escape through the vector ABI.
struct DeviceValue {
  mlir::Value low, high;
  DeviceValue() = default;
  DeviceValue(mlir::Value low, mlir::Value high = {}) : low(low), high(high) {}
};

/// Emit one typed scalar/vector operation step directly.
mlir::FailureOr<DeviceValue> emitDeviceStep(mlir::OpBuilder &b, mlir::Operation *op, llvm::StringRef code,
                                            llvm::ArrayRef<DeviceValue> args, mlir::VectorType result,
                                            mlir::Type source = {}, mlir::Type other = {});

/// Operands have already been projected to the lanes of one result window.
mlir::FailureOr<DeviceValue> emitPointwise(mlir::OpBuilder &b, mlir::Operation *op,
                                          llvm::ArrayRef<DeviceValue> operands, mlir::VectorType result);

mlir::LogicalResult emitLiteral(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                llvm::SmallVectorImpl<DeviceValue> &output);
} // namespace tspc::ir
#endif
