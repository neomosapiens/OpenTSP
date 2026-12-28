// Structured logical operations. Each program is mandatory and target-neutral.
include "mlir/IR/OpBase.td"
def Kernel_Dialect : Dialect {
  let name = "tsp_struct";
  let cppNamespace = "::tspc::kernel";
}

def Kernel_MapOp : Op<Kernel_Dialect, "map"> {
  let summary = "Evaluate a typed straight-line scalar program at each legal output coordinate";
  let arguments = (ins Variadic<AnyTensor>:$inputs, DictionaryAttr:$program);
  let results = (outs AnyTensor:$output);
  let hasVerifier = 1;
}

def Kernel_LiteralOp : Op<Kernel_Dialect, "literal"> {
  let summary = "Logical immutable tensor or a verified window in a source storage manifest";
  let arguments = (ins StrAttr:$identifier, StrAttr:$payload, BoolAttr:$sparse);
  let results = (outs AnyType:$output);
}

// Tensor steps use a single index space for arguments followed by the
// ordered results of each step. No implicit input, output or accumulator.
class Kernel_TensorOp<string mnemonic, string meaning> : Op<Kernel_Dialect, mnemonic> {
  let summary = meaning;
  let arguments = (ins Variadic<AnyType>:$inputs, DictionaryAttr:$program);
  let results = (outs Variadic<AnyType>:$outputs);
  let hasVerifier = 1;
}
def Kernel_GenerateOp : Kernel_TensorOp<"generate", "Produce values from extents, payloads or a recurrence">;
def Kernel_ReindexOp : Kernel_TensorOp<"reindex", "Project each result coordinate onto logical source coordinates">;
def Kernel_FoldOp : Kernel_TensorOp<"fold", "Ordered reduction or prefix computation">;
def Kernel_IndexedOp : Kernel_TensorOp<"indexed", "Lookup, scatter and ranked selection with full logical indices">;
def Kernel_ContractOp : Kernel_TensorOp<"contract", "Iterate free coordinates and ordered contraction axes">;
def Kernel_WindowOp : Kernel_TensorOp<"window", "Visit the receptive field of each destination coordinate">;
def Kernel_NormalizeOp : Kernel_TensorOp<"normalize", "Normalize tensor slices against explicit or reduced statistics">;
def Kernel_QuantizeOp : Kernel_TensorOp<"quantize", "Convert between logical values and exact codes">;
def Kernel_ContainerOp : Kernel_TensorOp<"container", "Ordered descriptors for sequences, optional and sparse values">;
def Kernel_RandomOp : Kernel_TensorOp<"random", "Draw in logical order with a stream per operation">;
def Kernel_RecurrenceOp : Kernel_TensorOp<"recurrence", "Carry state across sequence steps in the declared direction">;
def Kernel_TransformOp : Kernel_TensorOp<"transform", "Iterate frequency bins, frames and samples">;
def Kernel_TextOp : Kernel_TensorOp<"text", "Construct ragged outputs from variable-length input records">;
def Kernel_EstimatorOp : Kernel_TensorOp<"estimator", "Traverse feature records in example order">;
def Kernel_GradientOp : Kernel_TensorOp<"gradient", "Accumulate derivatives or update optimizer state in parameter order">;

class Kernel_RegionOp<string mnemonic, string meaning> : Op<Kernel_Dialect, mnemonic> {
  let summary = meaning;
  let arguments = (ins Variadic<AnyType>:$inputs, DictionaryAttr:$program, StrArrayAttr:$region_names);
  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region VariadicRegion<SizedRegion<1>>:$bodies);
  let hasRegionVerifier = 1;
}
def Kernel_BranchOp : Kernel_RegionOp<"branch", "Invoke exactly one of the two branches">;
def Kernel_LoopOp : Kernel_RegionOp<"loop", "Iterate a predicate and carry values, collecting per-iteration results">;
def Kernel_ScanOp : Kernel_RegionOp<"scan", "Iterate tensor slices and carry state">;
def Kernel_SequenceMapOp : Kernel_RegionOp<"sequence_map", "Map a region over corresponding sequence elements">;
def Kernel_AttentionOp : Kernel_RegionOp<"attention", "Visit query and key tiles with optional score and probability regions">;
def Kernel_YieldOp : Op<Kernel_Dialect, "yield", [Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

// Export iterations retain the overload, structured argument tree, scalar
// bindings and view semantics after normalization to a traversal.
def Kernel_IterateOp : Op<Kernel_Dialect, "iterate"> {
  let arguments = (ins Variadic<AnyType>:$inputs, DictionaryAttr:$program, ArrayAttr:$bindings,
                       ArrayAttr:$arguments, ArrayAttr:$results_info, DictionaryAttr:$effects);
  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region VariadicRegion<SizedRegion<1>>:$bodies);
}
def Kernel_SpecializeOp : Op<Kernel_Dialect, "specialize"> {
  let arguments = (ins DictionaryAttr:$value);
  let results = (outs AnyType:$output);
}
def Kernel_RankVector : AnyTypeOf<[VectorOfRankAndType<[1], [F16, F32, I32, I8, UI8]>,
                                   TensorOf<[F16, F32, I32, I8, UI8]>]>;
def Kernel_CollectiveOp : Op<Kernel_Dialect, "collective"> {
  let arguments = (ins Variadic<Kernel_RankVector>:$inputs, DictionaryAttr:$request, DictionaryAttr:$protocol,
                       DictionaryAttr:$program);
  let results = (outs Variadic<Kernel_RankVector>:$outputs);
}
def Kernel_ServingOp : Op<Kernel_Dialect, "serving"> {
  let arguments = (ins Variadic<AnyTensor>:$inputs, DictionaryAttr:$program,
                       DictionaryAttr:$effects);
  let results = (outs AnyTensor:$output);
}
