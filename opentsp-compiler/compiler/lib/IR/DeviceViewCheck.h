#ifndef TSPC_IR_DEVICEVIEWCHECK_H
#define TSPC_IR_DEVICEVIEWCHECK_H
#include "DeviceTensor.h"

namespace tspc::ir {
/// A declared shape fixes the projection but need not fix its runtime
/// parameters. Validate every consistent choice on the device before
/// allowing the output (and any state updates) to become observable.
struct DeviceViewCheck {
  DeviceEmitter &device;
  mlir::OpBuilder &b;
  mlir::Location loc;
  DeviceWords words;
  mlir::Value zero, one;

  DeviceViewCheck(DeviceEmitter &device, mlir::Location loc);
  void validate(mlir::Value ok);
  mlir::LogicalResult units(const DeviceTensor &axes, llvm::ArrayRef<int64_t> larger,
                            llvm::ArrayRef<int64_t> smaller);
  mlir::LogicalResult lengths(const DeviceTensor &input, llvm::ArrayRef<int64_t> expected,
                              llvm::ArrayRef<int64_t> repeat = {});
};
} // namespace tspc::ir
#endif
