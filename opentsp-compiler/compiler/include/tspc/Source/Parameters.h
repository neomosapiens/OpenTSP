#ifndef TSPC_SOURCE_PARAMETERS_H
#define TSPC_SOURCE_PARAMETERS_H
#include "mlir/IR/BuiltinOps.h"
namespace tspc::source {
mlir::FailureOr<mlir::DictionaryAttr> resolvedParameters(mlir::Operation *op);
}
#endif
