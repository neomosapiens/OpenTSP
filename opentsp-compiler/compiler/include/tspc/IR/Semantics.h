// Source-level facts for one IR-0 graph and a possibly partial invocation.
#ifndef TSPC_IR_SEMANTICS_H
#define TSPC_IR_SEMANTICS_H

#include "tspc/IR/Facts.h"

namespace tspc::ir {
using Extents = llvm::SmallVector<int64_t, 4>;
constexpr int64_t unknownExtent = -1;

struct InputShape {
  int64_t ordinal;
  Extents shape;
};

struct IntegerBounds {
  int64_t min, max;
};

struct ValueFacts {
  // Unknown rank is distinct from a scalar, an unknown axis and an empty axis.
  std::optional<Extents> shape;
  std::optional<IntegerBounds> integers;
  // Small, exact integral metadata. The value -1 here is an actual payload,
  // unlike unknownExtent in the shape of the tensor itself.
  std::optional<Extents> constant;
  std::optional<Extents> members;
  bool exact = false;
  bool sensitive = false;
};

struct StateAccess {
  int64_t node, slot, resource, before, after;
};

struct CommunicatorAccess {
  int64_t node, communicator, before, after;
};

struct SemanticFacts {
  llvm::SmallVector<InputShape> bindings;
  llvm::SmallVector<ValueFacts> values;
  llvm::SmallVector<mlir::Attribute> guards;
  llvm::SmallVector<mlir::Attribute> decisions;
  llvm::SmallVector<StateAccess, 4> state;
  llvm::SmallVector<CommunicatorAccess, 2> communicators;
  // Stable source-site identity. Execution advances a stream on each
  // dynamic visit, independently of any remapping of its owning node.
  llvm::SmallVector<int64_t, 2> randomStreams;

  static mlir::FailureOr<SemanticFacts> infer(mlir::ModuleOp module, const GraphIndex &index,
                                              llvm::ArrayRef<InputShape> inputs);
  mlir::DictionaryAttr encode(mlir::MLIRContext *context, int64_t revision) const;
};

/// Whether an operator of the enclosing function writes through a view. If none does, a view and a copy are equal.
bool updatesStorage(mlir::Operation *op);
mlir::FailureOr<Extents> resolveReshape(llvm::ArrayRef<int64_t> input, llvm::ArrayRef<int64_t> request,
                                        bool allowZero);
mlir::LogicalResult solveAffineInputs(mlir::ModuleOp module, mlir::func::FuncOp entry, const GraphIndex &index,
                                      SemanticFacts &facts);
mlir::LogicalResult verifySemantics(mlir::ModuleOp module, const GraphIndex &index, const Program &program);
void registerSemanticPass();
} // namespace tspc::ir

#endif
