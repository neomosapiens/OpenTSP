#ifndef TSPC_SOURCE_STABLE_H
#define TSPC_SOURCE_STABLE_H

#include <optional>
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"

namespace tspc::source {
/// Common logical parameters of verified StableHLO and export applications.
struct ServingCall {
  llvm::StringRef name;
  mlir::DictionaryAttr attributes;
  static std::optional<ServingCall> read(mlir::Operation *op);
};

struct Composite {
  llvm::StringLiteral name;
  int version, arity;
};
llvm::ArrayRef<Composite> composites();
mlir::DictionaryAttr compositeEffects(mlir::MLIRContext *context, llvm::StringRef name);
mlir::LogicalResult verifyComposite(mlir::Operation *op);
mlir::LogicalResult verifyCompositeSignature(mlir::Operation *op, mlir::StringAttr id, mlir::IntegerAttr version,
                                           mlir::DictionaryAttr attributes);
llvm::json::Object stablehloSchemas(mlir::MLIRContext &context);
/// `shapes` gives each argument of the entry function a static shape, or is empty. An argument with no value keeps
/// its type.
mlir::OwningOpRef<mlir::ModuleOp> importStablehlo(mlir::MLIRContext &context, llvm::StringRef path,
                                                  llvm::StringRef entry = {},
                                                  llvm::ArrayRef<std::optional<llvm::SmallVector<int64_t>>> shapes = {});
} // namespace tspc::source
#endif
