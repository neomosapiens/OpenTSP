#ifndef TSPC_TRANSFORMS_STATEVERSIONS_H
#define TSPC_TRANSFORMS_STATEVERSIONS_H
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
namespace tspc {
// Preserve functional source reads before lowering one state-version chain to
// persistent mutable storage. Divergent writable versions require other storage.
mlir::LogicalResult legalizeStateVersions(mlir::ModuleOp module);
}
#endif
