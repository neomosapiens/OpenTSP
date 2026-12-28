#ifndef TSPC_SEMANTIC_ANALYSIS_H
#define TSPC_SEMANTIC_ANALYSIS_H
#include "tspc/IR/Semantics.h"
#include "tspc/Source/SourceOps.h"
#include "tspc/Source/Stable.h"

namespace tspc::ir {
struct Propagation {
  mlir::ModuleOp module;
  const GraphIndex &index;
  SemanticFacts facts;
  llvm::DenseSet<mlir::Operation *> active;

  ValueFacts &at(mlir::Value v) { return facts.values[index.ids.at(v)]; }
  mlir::LogicalResult initialize(mlir::func::FuncOp entry, llvm::ArrayRef<InputShape> inputs,
                                 const ShapeFacts &declared);
  mlir::LogicalResult solve(const ShapeFacts &declared);
  mlir::LogicalResult stableShapes(mlir::Operation *op);
  mlir::LogicalResult torchShapes(source::TorchOp op);
  mlir::LogicalResult schema(source::OnnxOp op);
  mlir::LogicalResult refine(mlir::Value result, llvm::ArrayRef<int64_t> derived);
  void guard(mlir::Operation *op, llvm::StringRef kind);
  mlir::LogicalResult broadcast(mlir::Operation *op);
  mlir::LogicalResult transfer(mlir::Operation *op);
  mlir::LogicalResult control(mlir::Operation *op, bool branch);
  mlir::LogicalResult regions(source::OnnxOp op);
  mlir::LogicalResult join(mlir::Value result, mlir::Value left, mlir::Value right);
  mlir::LogicalResult effects(mlir::func::FuncOp entry);
  mlir::LogicalResult serving(mlir::Operation *op, source::ServingCall call);
  void precision();
  mlir::LogicalResult quantization(source::OnnxOp op);
  void integralFacts(source::OnnxOp op);
  void vectorFacts(source::OnnxOp op);
  mlir::LogicalResult metadata(source::OnnxOp op);
  mlir::LogicalResult structuredReshape(mlir::Operation *op, int64_t allowZero);
  mlir::LogicalResult ranking(source::OnnxOp op);
  mlir::LogicalResult copyFacts(mlir::Value result, const ValueFacts &from);
  mlir::LogicalResult instance(mlir::func::CallOp call);
  mlir::LogicalResult container(source::OnnxOp call);
  mlir::LogicalResult concatenate(source::OnnxOp op, mlir::ValueRange items);
  mlir::LogicalResult gather(source::OnnxOp op);
};
} // namespace tspc::ir
#endif
