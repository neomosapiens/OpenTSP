//===- PartOps.td - tsp_part ops ------------------------------------------===//
#ifndef TSPC_PART_OPS
#define TSPC_PART_OPS

include "tspc/Part/PartDialect.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Part_Vec : VectorOfRankAndType<[1], [F32, F16, I32, I8, UI8]>;

def Part_MeshOp : Part_Op<"mesh", [SymbolName, SymbolVisibility, Symbol]> {
  let summary = "a named device mesh with axes and optional physical chip binding";
  let arguments = (ins SymbolNameAttr:$sym_name,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       ArrayAttr:$axes,
                       OptionalAttr<DenseI64ArrayAttr>:$chips);
  let assemblyFormat = "($sym_visibility^)? $sym_name `axes` $axes (`chips` $chips^)? attr-dict";
  let hasVerifier = 1;
}

def Part_AllReduceOp : Part_Op<"all_reduce", [Pure]> {
  let summary = "static multi-chip all-reduce over a list of logical chips";
  let arguments = (ins Variadic<Part_Vec>:$inputs,
                       DenseI64ArrayAttr:$chips,
                       StrAttr:$kind,
                       StrAttr:$tree,
                       OptionalAttr<StrAttr>:$algo);
  let results = (outs Variadic<Part_Vec>:$outputs);
  let assemblyFormat = "($inputs^)? `chips` $chips `kind` $kind `tree` $tree (`algo` $algo^)? attr-dict `:` functional-type($inputs, $outputs)";
  let hasVerifier = 1;
}

def Part_ReduceScatterOp : Part_Op<"reduce_scatter", [Pure]> {
  let summary = "static multi-chip reduce-scatter delivering contiguous reduced slices per rank";
  let arguments = (ins Variadic<Part_Vec>:$inputs,
                       DenseI64ArrayAttr:$chips,
                       StrAttr:$kind,
                       StrAttr:$tree,
                       OptionalAttr<DenseI64ArrayAttr>:$counts,
                       OptionalAttr<StrAttr>:$algo);
  let results = (outs Variadic<Part_Vec>:$outputs);
  let assemblyFormat = "($inputs^)? `chips` $chips `kind` $kind `tree` $tree (`counts` $counts^)? (`algo` $algo^)? attr-dict `:` functional-type($inputs, $outputs)";
  let hasVerifier = 1;
}

def Part_AllGatherOp : Part_Op<"all_gather", [Pure]> {
  let summary = "static multi-chip all-gather replicating per-rank slices to all participating chips";
  let arguments = (ins Variadic<Part_Vec>:$inputs,
                       DenseI64ArrayAttr:$chips,
                       OptionalAttr<DenseI64ArrayAttr>:$counts,
                       OptionalAttr<StrAttr>:$algo);
  let results = (outs Variadic<Part_Vec>:$outputs);
  let assemblyFormat = "($inputs^)? `chips` $chips (`counts` $counts^)? (`algo` $algo^)? attr-dict `:` functional-type($inputs, $outputs)";
  let hasVerifier = 1;
}

def Part_AllToAllOp : Part_Op<"all_to_all", [Pure]> {
  let summary = "static multi-chip all-to-all transposing rank-pair slices";
  let arguments = (ins Variadic<Part_Vec>:$inputs,
                       DenseI64ArrayAttr:$chips,
                       OptionalAttr<DenseI64ArrayAttr>:$counts,
                       OptionalAttr<StrAttr>:$algo);
  let results = (outs Variadic<Part_Vec>:$outputs);
  let assemblyFormat = "($inputs^)? `chips` $chips (`counts` $counts^)? (`algo` $algo^)? attr-dict `:` functional-type($inputs, $outputs)";
  let hasVerifier = 1;
}

#endif
