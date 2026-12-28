#ifndef TSPC_KERNEL_OPS_H
#define TSPC_KERNEL_OPS_H
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "tspc/Kernel/KernelOpsDialect.h.inc"
#define GET_OP_CLASSES
#include "tspc/Kernel/KernelOps.h.inc"
#endif
