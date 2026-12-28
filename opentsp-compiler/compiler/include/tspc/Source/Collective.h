#ifndef TSPC_SOURCE_COLLECTIVE_H
#define TSPC_SOURCE_COLLECTIVE_H
#include "mlir/IR/BuiltinOps.h"

#include "llvm/Support/JSON.h"

namespace tspc::source {
const llvm::json::Object &collectiveSchemas();
/// Resolve static library syntax into a first-class logical collective.
/// Identifiers are logical ranks in the caller's order. No physical links
/// or launch epochs have been selected at this boundary.
mlir::LogicalResult importCollectives(mlir::ModuleOp module);
mlir::LogicalResult resolveCollectiveOps(mlir::ModuleOp module);
mlir::LogicalResult verifyCollectives(mlir::ModuleOp module);
} // namespace tspc::source
#endif
