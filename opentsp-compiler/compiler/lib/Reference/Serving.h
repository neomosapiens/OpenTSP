#ifndef TSPC_REFERENCE_SERVING_H
#define TSPC_REFERENCE_SERVING_H
#include "Reference.h"
#include "tspc/Source/Stable.h"

namespace tspc::reference {
// Emit each helper at its invocation, including the intermediate bits
// before another stage, row or expert can overwrite them.
struct StageTrace {
  mlir::ArrayAttr program{};
  json::Array *log = nullptr;
  int64_t node = -1;
  const ir::Dispatch *policy = nullptr;
  llvm::StringRef fault{};
  void record(llvm::StringRef name, const Tensor &value, int64_t start = 0, int64_t count = -1) const;
  void integers(llvm::StringRef name, llvm::ArrayRef<int64_t> values) const;
  void floats(llvm::StringRef name, llvm::ArrayRef<float> values) const;
};
float asFloat(const Tensor &x, int64_t i);
void writeFloat(Tensor &x, int64_t i, float value);
float roundHalf(float x);
int64_t asIndex(const Tensor &x, int64_t i);
Tensor serving(source::ServingCall call, llvm::ArrayRef<Tensor> inputs, json::Array &codes, StageTrace trace = {});
Tensor groupedLinear(source::ServingCall call, llvm::ArrayRef<Tensor> args, json::Array &codes, StageTrace trace = {});
Tensor attention(source::ServingCall call, llvm::ArrayRef<Tensor> args, StageTrace trace);
Tensor experts(source::ServingCall call, llvm::ArrayRef<Tensor> args, StageTrace trace);
} // namespace tspc::reference
#endif
