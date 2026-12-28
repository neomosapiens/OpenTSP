#ifndef TSPC_SOURCE_OPS_H
#define TSPC_SOURCE_OPS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "tspc/Source/SourceOpsDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "tspc/Source/SourceOpsTypes.h.inc"
#define GET_OP_CLASSES
#include "tspc/Source/SourceOps.h.inc"
#endif
