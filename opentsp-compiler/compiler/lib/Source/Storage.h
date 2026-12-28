#ifndef TSPC_SOURCE_STORAGE_H
#define TSPC_SOURCE_STORAGE_H
#include "mlir/IR/Builders.h"
#include "onnx/onnx_pb.h"

namespace tspc::source {
struct SourceStorage {
  mlir::DictionaryAttr manifest;
  std::string identity;
};
/// Preserve aliases by tensor occurrence. The identity includes exactly the
/// referenced bytes, in addition to the original model's binary identity.
SourceStorage inspectStorage(mlir::MLIRContext *context, const onnx::ModelProto &model,
                             llvm::StringRef path, llvm::StringRef modelDigest);
/// Fold static Gather(external_initializer, indices) nodes and embed remaining small
/// external initializers into model initializers while leaving SourceStorage identity untouched.
void materializeExternalInitializers(onnx::ModelProto &model, llvm::StringRef path,
                                     mlir::DictionaryAttr manifest);
} // namespace tspc::source
#endif
