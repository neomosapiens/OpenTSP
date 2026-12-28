// Lexical use records for a single revision of an MLIR program.
#ifndef TSPC_IR_GRAPH_H
#define TSPC_IR_GRAPH_H

#include "tspc/IR/Program.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace tspc::ir {

// One capture per crossed region and use slot. A transfer can serve multiple
// captures but must keep all their individual bindings.
struct Capture {
  int64_t parent, region, consumer, slot, value;
};

struct GraphIndex {
  llvm::SmallVector<mlir::Operation *> operations;
  llvm::SmallVector<mlir::Value> values;
  llvm::DenseMap<mlir::Value, int64_t> ids;
  llvm::DenseMap<mlir::Operation *, int64_t> nodes;
  llvm::SmallVector<Capture> captures;

  static mlir::FailureOr<GraphIndex> build(mlir::ModuleOp module);
  /// A view expires on publication of a successor. No analysis handle
  /// may outlive the module. encode returns null for a stale view.
  bool isCurrent() const;
  mlir::DictionaryAttr encode(mlir::MLIRContext *ctx, int64_t revision) const;

private:
  mlir::ModuleOp owner;
  mlir::Attribute stamp;
  std::optional<mlir::OperationFingerPrint> structure;
};

mlir::LogicalResult verifyGraph(mlir::ModuleOp module, mlir::Attribute graph);
void registerIndexPass();
} // namespace tspc::ir
#endif
