#ifndef TSPC_IR_DEVICEAXES_H
#define TSPC_IR_DEVICEAXES_H
#include "DeviceTensor.h"

namespace tspc::ir {
/// Normalize the complete signed index and test membership once per
/// dimension. A match of k distinct axes in a list of k values proves
/// uniqueness and range without enumerating permutations.
class DeviceAxes {
  mlir::OpBuilder &b;
  mlir::Location loc;
  DeviceWords words;
  llvm::SmallVector<mlir::Value> present;
  int64_t count;

public:
  DeviceAxes(DeviceEmitter &device, mlir::Location loc, int64_t rank, const DeviceTensor &input);
  mlir::Value member(size_t axis) const { return present[axis]; }
  void subsets(llvm::function_ref<void(llvm::ArrayRef<int64_t>, mlir::Value)> visit);
};
} // namespace tspc::ir
#endif
