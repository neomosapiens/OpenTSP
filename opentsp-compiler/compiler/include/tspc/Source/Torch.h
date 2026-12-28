#ifndef TSPC_SOURCE_TORCH_H
#define TSPC_SOURCE_TORCH_H
#include "llvm/Support/JSON.h"

namespace tspc::source {
/// Pinned source declarations, independent of model and target.
const llvm::json::Value &torchSchemas();
const llvm::json::Object &exportPrimitives();
/// Whether the importer itself states the definition of an ATen operator in ONNX operators.
bool definesTorch(llvm::StringRef target);
const llvm::json::Object *torchSchema(llvm::StringRef target);
} // namespace tspc::source
#endif
