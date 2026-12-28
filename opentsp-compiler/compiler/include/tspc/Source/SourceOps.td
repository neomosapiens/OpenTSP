// Source semantics and logical types. No target storage choices at this level.
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

def Source_Dialect : Dialect {
  let name = "tsp_source";
  let cppNamespace = "::tspc::source";
  let useDefaultTypePrinterParser = 1;
}

class Source_UnaryType<string name, string mnemonicName> : TypeDef<Source_Dialect, name> {
  let mnemonic = mnemonicName;
  let parameters = (ins "::mlir::Type":$elementType);
  let assemblyFormat = "`<` $elementType `>`";
}
def Source_Optional : Source_UnaryType<"Optional", "optional">;
def Source_Sequence : Source_UnaryType<"Sequence", "sequence">;
def Source_Sparse : Source_UnaryType<"Sparse", "sparse">;
def Source_String : TypeDef<Source_Dialect, "String"> {
  let mnemonic = "string";
  let assemblyFormat = "";
}
def Source_Map : TypeDef<Source_Dialect, "Map"> {
  let mnemonic = "map";
  let parameters = (ins "::mlir::Type":$keyType, "::mlir::Type":$valueType);
  let assemblyFormat = "`<` $keyType `,` $valueType `>`";
}

def Source_OnnxOp : Op<Source_Dialect, "onnx"> {
  let summary = "A resolved ONNX application with ordered slots and lexical graph attributes";
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$kind, StrAttr:$domain, StrAttr:$overload,
                       I64Attr:$opset, I64Attr:$since, DictionaryAttr:$attrs, DictionaryAttr:$defaults,
                       StrArrayAttr:$input_names, StrArrayAttr:$output_names, StrArrayAttr:$region_names,
                       StrArrayAttr:$result_protos, I64Attr:$determinism);
  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region VariadicRegion<SizedRegion<1>>:$bodies);
  let hasRegionVerifier = 1;
}
def Source_LiteralOp : Op<Source_Dialect, "literal"> {
  let arguments = (ins StrAttr:$identifier, StrAttr:$value, BoolAttr:$sparse);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}
def Source_YieldOp : Op<Source_Dialect, "yield", [Terminator, HasParent<"OnnxOp">]> {
  let arguments = (ins Variadic<AnyType>:$values, StrArrayAttr:$output_names);
  let hasVerifier = 1;
}

// torch.export arguments can be lists containing repeated references, scalar
// constants, named symbolic values or graph bodies. Retain the full source
// tree alongside its flattened MLIR data dependencies.
def Source_TorchOp : Op<Source_Dialect, "torch"> {
  let summary = "A resolved PyTorch operator, with positional bindings and effects";
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$target, ArrayAttr:$arguments,
                       ArrayAttr:$results_info, StrArrayAttr:$input_names, StrArrayAttr:$output_names,
                       ArrayAttr:$bindings, DictionaryAttr:$effects);
  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region VariadicRegion<SizedRegion<1>>:$bodies);
  let hasRegionVerifier = 1;
}
def Source_TorchYieldOp : Op<Source_Dialect, "torch_yield", [Terminator, HasParent<"TorchOp">]> {
  let arguments = (ins Variadic<AnyType>:$values, StrArrayAttr:$output_names);
  let hasVerifier = 1;
}

def Source_TorchConstantOp : Op<Source_Dialect, "torch_constant"> {
  let summary = "Specialized value at a torch.export result position";
  let arguments = (ins DictionaryAttr:$value);
  let results = (outs AnyType:$output);
  let hasVerifier = 1;
}

// Keep the library request and its logical effect together. The operation
// is deliberately effectful even if a particular result is unused.
def Source_CollectiveVector : AnyTypeOf<[VectorOfRankAndType<[1], [F16, F32, I32, I8, UI8]>,
                                         TensorOf<[F16, F32, I32, I8, UI8]>]>;
def Source_CollectiveOp : Op<Source_Dialect, "collective"> {
  let summary = "Rank-ordered logical collective invocation";
  let arguments = (ins Variadic<Source_CollectiveVector>:$inputs, DictionaryAttr:$request, DictionaryAttr:$protocol);
  let results = (outs Variadic<Source_CollectiveVector>:$outputs);
}
