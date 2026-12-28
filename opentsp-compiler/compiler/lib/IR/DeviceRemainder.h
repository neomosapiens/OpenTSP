#ifndef TSPC_IR_DEVICEREMAINDER_H
#define TSPC_IR_DEVICEREMAINDER_H
#include "DeviceMap.h"

namespace tspc::ir {
DeviceValue floatingRemainder(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes,
                              mlir::Type type, DeviceValue x, DeviceValue y, bool truncating);
} // namespace tspc::ir
#endif
