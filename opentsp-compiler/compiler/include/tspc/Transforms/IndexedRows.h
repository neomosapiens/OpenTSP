#ifndef TSPC_TRANSFORMS_INDEXED_ROWS_H
#define TSPC_TRANSFORMS_INDEXED_ROWS_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

namespace tspc {
// Immutable rank-two row lookup. Each index is an I32 vector replicated across
// lanes. Layout conversion is an offline resident transform; selection is native.
mlir::FailureOr<llvm::SmallVector<llvm::SmallVector<mlir::Value>>>
lowerIndexedResidentRows(mlir::OpBuilder &builder, mlir::ModuleOp module, mlir::Operation *source,
                         llvm::StringRef symbol, int64_t rowStart, int64_t rows,
                         int64_t columnStart, int64_t columns, mlir::ValueRange indices);
}

#endif
