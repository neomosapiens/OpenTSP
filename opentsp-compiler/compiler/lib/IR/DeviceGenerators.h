#ifndef TSPC_IR_DEVICEGENERATORS_H
#define TSPC_IR_DEVICEGENERATORS_H
#include "DeviceTensor.h"
namespace tspc::ir {
mlir::LogicalResult generateCoordinates(DeviceEmitter &emitter, mlir::Operation *op,
                                         llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                         llvm::SmallVectorImpl<DeviceValue> &output);
} // namespace tspc::ir
#endif
