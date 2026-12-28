#ifndef TSPC_SOURCE_SCHEMA_H
#define TSPC_SOURCE_SCHEMA_H

#include "llvm/Support/JSON.h"
#include "onnx/defs/schema.h"

namespace tspc::source {
/// Standard operator lookup. A function overload is resolved in the
/// enclosing model's function table, never as a bare standard operator.
const onnx::OpSchema *resolve(llvm::StringRef domain, int opset, llvm::StringRef name, llvm::StringRef overload = {});
llvm::json::Object onnxExtensions();
llvm::json::Array schemas(std::optional<int> opset);
} // namespace tspc::source
#endif
