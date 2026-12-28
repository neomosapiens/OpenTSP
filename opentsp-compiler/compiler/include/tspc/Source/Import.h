#ifndef TSPC_SOURCE_IMPORT_H
#define TSPC_SOURCE_IMPORT_H

#include "mlir/IR/BuiltinOps.h"

namespace tspc::source {
/// Dimension identifiers in a typed ONNX result, including an empty slot per anonymous axis.
llvm::SmallVector<mlir::StringAttr> dimensionNames(mlir::OpResult result);
/// Read the resolved value, including the schema default when omitted.
std::optional<int64_t> integerAttribute(mlir::Operation *op, llvm::StringRef key);
std::optional<llvm::SmallVector<int64_t>> integerArray(mlir::Operation *op, llvm::StringRef key);
/// A dense fixed I64 scalar or one-element tensor. No defaulted parameter
/// has a literal definition before it is explicitly frozen.
std::optional<int64_t> constantInt64(mlir::Value value);
void registerSourceDialect(mlir::DialectRegistry &registry);
/// Row ordering policy for torch.unique(dim=...).
enum class UniqueDimOrder { PyTorchCpu, LegacyRank };
/// With `constantBuffers`, a buffer that nothing updates is a weight. Otherwise every buffer is state of the caller.
mlir::OwningOpRef<mlir::ModuleOp> importExport(mlir::MLIRContext &context, llvm::StringRef path,
                                               bool constantBuffers = false,
                                               UniqueDimOrder uniqueDimOrder = UniqueDimOrder::PyTorchCpu);
mlir::LogicalResult verifySourceScopes(mlir::ModuleOp module);
mlir::OwningOpRef<mlir::ModuleOp> importOnnx(mlir::MLIRContext &context, llvm::StringRef path,
                                             bool materializeExternal = false, bool expandEstimators = false);
/// Emit a typed JSON sidecar describing entry input defaults directly from verified IR-0 attributes.
mlir::LogicalResult exportDefaultsManifest(mlir::ModuleOp module, llvm::StringRef sourcePath,
                                           llvm::StringRef outPath);
} // namespace tspc::source
#endif
