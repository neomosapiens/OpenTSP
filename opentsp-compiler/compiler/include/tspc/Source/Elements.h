#ifndef TSPC_SOURCE_ELEMENTS_H
#define TSPC_SOURCE_ELEMENTS_H
#include "mlir/IR/Types.h"

namespace tspc::source {
/// The element type of an ONNX type code, or null.
mlir::Type elementType(mlir::MLIRContext *ctx, int element);
/// The ONNX code of an element type, or 0.
int elementCode(mlir::Type element);
} // namespace tspc::source
#endif
