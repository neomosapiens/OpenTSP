#ifndef TSPC_IR_DEVICESELECTION_H
#define TSPC_IR_DEVICESELECTION_H
#include "DeviceBlock.h"
namespace tspc::ir {
Lowered selectRows(DeviceEmitter &device, mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                   llvm::ArrayRef<DeviceShape> outputs);
Lowered filterOverlaps(DeviceEmitter &device, mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                       llvm::ArrayRef<DeviceShape> outputs);
} // namespace tspc::ir
#endif
