#ifndef TSPC_SOURCE_ONNX_H
#define TSPC_SOURCE_ONNX_H
#include "tspc/Source/Elements.h"
#include "tspc/Source/Schema.h"
#include "tspc/Source/SourceOps.h"
#include "mlir/IR/Builders.h"

namespace tspc::source {
const onnx::ISchemaRegistry *inferenceRegistry();
mlir::DictionaryAttr bindings(OnnxOp op, const onnx::OpSchema &schema);
mlir::Type convertType(mlir::MLIRContext *ctx, const onnx::TypeProto &proto);
onnx::TypeProto tensorType(int element, const google::protobuf::RepeatedField<int64_t> &shape, bool sparse);
mlir::DictionaryAttr slotMap(mlir::Builder &b, mlir::ArrayAttr inputs, mlir::ArrayAttr outputs);
mlir::DictionaryAttr defaults(mlir::Builder &b, const onnx::OpSchema &schema, mlir::DictionaryAttr attrs);
} // namespace tspc::source
#endif
