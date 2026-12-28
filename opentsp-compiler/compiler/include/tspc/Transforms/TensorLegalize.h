// Shared source legalization before partitioning or Tile layout. Optional expansion
// limits count generated operations per source node, never tensor elements or DAG size.
#ifndef TSPC_TRANSFORMS_TENSORLEGALIZE_H
#define TSPC_TRANSFORMS_TENSORLEGALIZE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include <cstdint>

namespace tspc {
mlir::LogicalResult legalizeStaticTensorOps(mlir::ModuleOp module, int64_t maxExpandedOps = INT64_MAX);
void registerTensorLegalize();
} // namespace tspc
#endif
