//===- PartDialect.td - tsp_part: cross-chip placement metadata -----------===//
// L0-L2 placement metadata including named meshes,
// per-tensor shardings with partial reduction states, MPMD stages, and global-SSA
// chip attributes. All discardable attributes use standard builtin MLIR attribute
// types verified in PartDialect.cpp so generic IR stays parseable by Python bindings.
#ifndef TSPC_PART_DIALECT
#define TSPC_PART_DIALECT

include "mlir/IR/OpBase.td"

def Part_Dialect : Dialect {
  let name = "tsp_part";
  let summary = "OpenTSP cross-chip partitioning and placement metadata (tspc L0-L2)";
  let cppNamespace = "::tspc::part";
  let hasOperationAttrVerify = 1;
  let hasRegionArgAttrVerify = 1;
  let hasRegionResultAttrVerify = 1;
}

class Part_Op<string mnemonic, list<Trait> traits = []> : Op<Part_Dialect, mnemonic, traits>;

#endif
