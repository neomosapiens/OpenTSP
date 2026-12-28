#ifndef TSPC_PART_OPS_H
#define TSPC_PART_OPS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "tspc/Part/PartDialect.h"

#define GET_OP_CLASSES
#include "tspc/Part/PartOps.h.inc"

#endif
