#ifndef TSPC_SOURCE_EXPORT_H
#define TSPC_SOURCE_EXPORT_H
#include "mlir/IR/BuiltinOps.h"
#include "tspc/Source/SourceOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/Support/JSON.h"

namespace tspc::source {
namespace json = llvm::json;
struct TorchBinding {
  mlir::ArrayAttr parameters;
  mlir::ArrayAttr references;
  mlir::DictionaryAttr effects;
};
/// Resolve the signature in declared parameter order and bind all nested
/// value references. Static parameters are retained as typed attributes.
TorchBinding resolveTorch(mlir::Builder &b, llvm::StringRef target, mlir::ArrayAttr actual, unsigned results);
mlir::DictionaryAttr torchComposite(mlir::Builder &b, llvm::StringRef target, mlir::ArrayAttr parameters);
mlir::StringAttr definitionName(mlir::Value value);
mlir::LogicalResult verifyExport(mlir::ModuleOp module);
mlir::Type torchType(mlir::MLIRContext *context, mlir::DictionaryAttr meta);
mlir::Attribute sourceAttribute(mlir::Builder &b, const json::Value &value);

struct TorchShapes {
  mlir::ArrayAttr constraints, expressions;
};
mlir::ArrayAttr exportRanges(mlir::Builder &b, mlir::DictionaryAttr bounds);
TorchShapes exportShapes(mlir::Builder &b, mlir::ArrayAttr metadata, mlir::ArrayAttr ranges);

struct ExportArchive {
  json::Value program;
  mlir::DictionaryAttr storage;
  std::string digest;
};
ExportArchive readExport(mlir::MLIRContext *context, llvm::StringRef bytes);
} // namespace tspc::source
#endif
