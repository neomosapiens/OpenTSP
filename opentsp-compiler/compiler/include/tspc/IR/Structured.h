#ifndef TSPC_IR_STRUCTURED_H
#define TSPC_IR_STRUCTURED_H

#include "tspc/IR/Graph.h"
#include <string>

namespace tspc::ir {

struct InventoryAccounting {
  llvm::StringRef status;
  llvm::StringRef category;
  std::string reason;
};

/// Empty means there is no declared logical traversal. A nonempty domain
/// is a structural decision, separate from target or execution coverage.
llvm::StringRef structuredStrategy(llvm::StringRef name);
llvm::StringRef exportDomain(llvm::StringRef target);
InventoryAccounting structuredAccounting(llvm::StringRef name);
InventoryAccounting exportAccounting(llvm::StringRef target);

/// Check the semantic-to-structured contract on the actual operations.
mlir::LogicalResult verifyStructured(mlir::ModuleOp module, const GraphIndex &index);
/// Recompute structured graph/rules/facts metadata for `module` at `revision`.
mlir::LogicalResult restampStructured(mlir::ModuleOp module, int64_t revision);
void registerStructurePass();

} // namespace tspc::ir
#endif
