#ifndef TSPC_IR_KERNELBUILDER_H
#define TSPC_IR_KERNELBUILDER_H
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/SourceOps.h"
#include "mlir/IR/Builders.h"
#include <optional>

namespace tspc::ir {
mlir::FailureOr<mlir::Operation *> lowerFramework(mlir::OpBuilder &b, mlir::Operation *op);
mlir::FailureOr<mlir::Operation *> lowerTensor(mlir::OpBuilder &b, source::OnnxOp call);
std::optional<unsigned> scalarArity(llvm::StringRef name);
mlir::FailureOr<mlir::Operation *> scalarMap(mlir::OpBuilder &b, source::OnnxOp call);
} // namespace tspc::ir
#endif
