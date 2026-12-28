#ifndef TSPC_SOURCE_INFERENCE_H
#define TSPC_SOURCE_INFERENCE_H
#include "tspc/Source/SourceOps.h"

namespace tspc::source {
using Payload = llvm::SmallVector<int64_t, 4>;
/// Exact payload of a small, immutable integer tensor. Never reads external data.
std::optional<Payload> integerPayload(mlir::Value value);
std::optional<Payload> integerPayloadFromBytes(mlir::Type type, llvm::StringRef bytes, bool sparse);

/// The element an integer ConstantOfShape repeats, if it repeats an integer.
std::optional<int64_t> integerSplat(OnnxOp call);

/// Null rank and negative dimensions denote unavailable information. Slots
/// are in SSA order. The adapter reintroduces source holes for schema calls.
struct InputFacts {
  std::optional<llvm::ArrayRef<int64_t>> dims, integers;
};
using ResultShapes = llvm::SmallVector<std::optional<Payload>, 2>;
mlir::FailureOr<ResultShapes> inferApplication(OnnxOp call, llvm::ArrayRef<InputFacts> inputs);
/// The same transfer function for a structured operation that keeps its ONNX origin, version, attributes and slots.
/// `problem` receives the text of the operator's refusal.
ResultShapes inferStructured(mlir::Operation *op, llvm::ArrayRef<mlir::Type> elements,
                             llvm::ArrayRef<InputFacts> inputs, std::string &problem);
} // namespace tspc::source
#endif
