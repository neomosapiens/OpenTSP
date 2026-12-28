#ifndef TSPC_TILE_OPS_H
#define TSPC_TILE_OPS_H
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "tspc/Tile/TileDialect.h"
#define GET_OP_CLASSES
#include "tspc/Tile/TileOps.h.inc"
#endif
