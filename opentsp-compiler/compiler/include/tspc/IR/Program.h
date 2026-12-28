// Native, target-independent program contracts shared by compiler passes.
#ifndef TSPC_IR_PROGRAM_H
#define TSPC_IR_PROGRAM_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace tspc::ir {
enum class Level : int64_t { Semantic, Structured, Distributed, Tile, Scheduled };

/// A view of the entry in one immutable module revision. Keep handles local
/// to that revision. Serialized references are always symbols or ordinals.
struct Program {
  mlir::func::FuncOp entry;
  Level level;
  int64_t revision;
  mlir::StringAttr source;

  static mlir::FailureOr<Program> read(mlir::ModuleOp module);
};

/// Load the program verifier whenever a function is read, including bytecode
/// whose only reference to the dialect is in a discardable attribute name.
void registerProgramDialect(mlir::DialectRegistry &registry);
} // namespace tspc::ir

#endif
