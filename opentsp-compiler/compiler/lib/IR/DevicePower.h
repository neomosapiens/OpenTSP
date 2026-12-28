#ifndef TSPC_IR_DEVICEPOWER_H
#define TSPC_IR_DEVICEPOWER_H
#include "DeviceMap.h"
namespace tspc::ir {
mlir::FailureOr<DeviceValue> emitPower(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                        mlir::Type baseType, mlir::Type exponentType, DeviceValue x, DeviceValue y);
} // namespace tspc::ir
#endif
