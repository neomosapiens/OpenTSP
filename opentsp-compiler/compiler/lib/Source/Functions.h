// Model-local ONNX function scope. Keys include overload even for the empty one.
#ifndef TSPC_ONNX_FUNCTIONS_H
#define TSPC_ONNX_FUNCTIONS_H

#include "tspc/Source/Import.h"
#include "tspc/Source/Onnx.h"
#include "mlir/IR/BuiltinOps.h"
#include "onnx/shape_inference/implementation.h"
#include <map>

namespace tspc::source {
using VersionMap = std::map<std::string, int>;
using Types = std::map<std::string, onnx::TypeProto>;
using FunctionID = std::tuple<std::string, std::string, std::string>;

VersionMap imports(const google::protobuf::RepeatedPtrField<onnx::OperatorSetIdProto> &list);
mlir::ArrayAttr encodeImports(mlir::Builder &b, const VersionMap &versions);
const onnx::OpSchema &schemaFor(const onnx::NodeProto &node, const VersionMap &versions, std::string path);
std::string pathOf(llvm::StringRef graph, const onnx::NodeProto &node, unsigned ordinal);

struct FunctionTable {
  std::map<FunctionID, const onnx::FunctionProto *> definitions;
  onnx::shape_inference::ModelLocalFunctionsMap forInference;
  explicit FunctionTable(const onnx::ModelProto &model);
  const onnx::FunctionProto *lookup(const onnx::NodeProto &node) const;
  void validate(const google::protobuf::RepeatedPtrField<onnx::NodeProto> &body, const VersionMap &versions,
                const std::string &path) const;
  onnx::GraphProto instantiate(const onnx::NodeProto &call, const onnx::FunctionProto &function,
                               const Types &types, const VersionMap &versions) const;
};
void completeLogicalTypes(onnx::GraphProto &graph, const VersionMap &versions, const FunctionTable &functions);
void inferShapes(onnx::ModelProto &model, const VersionMap &versions, const FunctionTable &functions);
void inferShapes(onnx::GraphProto &graph, const VersionMap &versions, const FunctionTable &functions);
/// Infer and import the nodes of `graph` before an operation. Return the values of the graph's outputs.
llvm::SmallVector<mlir::Value> splice(mlir::Operation *before, onnx::GraphProto graph, mlir::ValueRange actuals,
                                      const VersionMap &versions);
/// Rewrite exported operators that have an exact definition in ONNX operators.
void expandTorch(mlir::ModuleOp module, UniqueDimOrder uniqueDimOrder = UniqueDimOrder::PyTorchCpu);
/// Rewrite the ai.onnx.ml estimators that have a definition in general ONNX operators.
void expandEstimators(mlir::ModuleOp module);
} // namespace tspc::source
#endif
