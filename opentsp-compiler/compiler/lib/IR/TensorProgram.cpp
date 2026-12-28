// A tensor program consists of typed SSA steps. Each leaf has a finite
// iteration space and an explicit progress rule. Region and call edges
// remain in the surrounding MLIR dataflow.
#include "KernelBuilder.h"
#include "tspc/Source/Parameters.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringSwitch.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
struct Template {
  StringRef family;
  StringRef opcode;
  StringRef domain;
  StringRef progress;
};

Template traversal(StringRef name) {
  auto generate = [](StringRef op) -> Template {
    return {"generate", op, "result", "advance-output"};
  };
  auto project = [](StringRef op) -> Template {
    return {"reindex", op, "result", "advance-output"};
  };
  auto fold = [](StringRef op) -> Template {
    return {"fold", op, "slice", "advance-reduction-index"};
  };
  auto indexed = [](StringRef op) -> Template {
    return {"indexed", op, "query", "advance-source-window"};
  };
  auto product = [](StringRef op) -> Template {
    return {"contract", op, "free-and-contracted", "advance-contracted-index"};
  };
  auto window = [](StringRef op) -> Template {
    return {"window", op, "receptive-field", "advance-window-index"};
  };
  if (name == "Constant") return generate("literal");
  if (name == "ConstantOfShape") return generate("splat");
  if (name == "Shape") return generate("extents");
  if (name == "Size") return generate("element_count");
  if (name == "Range") return {"generate", "rounded_recurrence", "ordered-result", "advance-carry"};
  if (name == "Concat") return project("segment");
  if (name == "Expand") return project("broadcast");
  if (name == "Flatten") return project("flatten");
  if (name == "Pad") return project("border");
  if (name == "Reshape") return project("linear");
  if (name == "Resize") return project("resample");
  if (name == "Slice") return project("strided");
  if (name == "Split") return project("partition");
  if (name == "Squeeze") return project("drop_units");
  if (name == "Transpose") return project("permute");
  if (name == "Unsqueeze") return project("insert_units");
  if (name == "ArgMax") return fold("arg_max");
  if (name == "ArgMin") return fold("arg_min");
  if (name == "CumSum") return fold("prefix_sum");
  if (name == "ReduceMax") return fold("maximum");
  if (name == "ReduceMin") return fold("minimum");
  if (name == "ReduceSum") return fold("sum");
  if (name == "ReduceMean") return fold("mean");
  if (name == "Softmax") return fold("softmax");
  if (name == "Gather") return indexed("take");
  if (name == "GatherElements") return indexed("take_elements");
  if (name == "ScatterElements") return {"indexed", "update_elements", "destination", "advance-update"};
  if (name == "TopK") return {"indexed", "rank_pair", "rank-and-slice", "advance-rank-cursor"};
  if (name == "Einsum") return product("labeled_product");
  if (name == "Gemm") return product("affine_product");
  if (name == "MatMul") return product("batch_product");
  if (name == "Conv") return window("cross_correlate");
  if (name == "ConvTranspose") return window("transpose_correlate");
  if (name == "AveragePool") return window("window_mean");
  if (name == "GlobalAveragePool") return window("spatial_mean");
  if (name == "MaxPool") return window("window_max");
  if (name == "BatchNormalization")
    return {"normalize", "batch_stats", "batch-and-channel", "advance-spatial-index"};
  if (name == "QuantizeLinear" || name == "DequantizeLinear")
    return {"quantize", name == "QuantizeLinear" ? "encode" : "decode", "scale-block", "advance-output"};
  if (name == "EyeLike") return generate("diagonal_indicator");
  if (name == "OneHot") return generate("class_indicator");
  if (name == "AffineGrid") return generate("affine_coordinates");
  if (name == "BlackmanWindow") return generate("blackman_coefficients");
  if (name == "HammingWindow") return generate("hamming_coefficients");
  if (name == "HannWindow") return generate("hann_coefficients");
  if (name == "MelWeightMatrix") return generate("mel_triangles");
  if (name == "BitCast") return project("reinterpret_bits");
  if (name == "CenterCropPad") return project("centered_border");
  if (name == "DepthToSpace") return project("channels_to_blocks");
  if (name == "SpaceToDepth") return project("blocks_to_channels");
  if (name == "ReverseSequence") return project("reverse_prefix");
  if (name == "Tile") return project("periodic");
  if (name == "Trilu") return project("triangular_mask");
  if (name == "Upsample") return project("scale_coordinates");
  if (name == "Compress") return indexed("compact_true");
  if (name == "GatherND") return indexed("take_tuples");
  if (name == "NonZero") return indexed("compact_coordinates");
  if (name == "Unique") return indexed("deduplicate");
  if (name == "NonMaxSuppression") return indexed("filter_overlaps");
  if (name == "Scatter") return {"indexed", "update_elements", "destination", "advance-update"};
  if (name == "ScatterND") return {"indexed", "update_tuples", "destination", "advance-update"};
  if (name == "TensorScatter") return {"indexed", "update_cache", "destination", "advance-update"};
  if (name == "MaxUnpool") return {"indexed", "place_maxima", "destination", "advance-update"};
  if (name == "CumProd") return fold("prefix_product");
  if (name == "Hardmax") return fold("mark_first_maximum");
  if (name == "LogSoftmax") return fold("log_probability");
  if (name == "ReduceL1") return fold("absolute_sum");
  if (name == "ReduceL2") return fold("root_sum_squares");
  if (name == "ReduceLogSum") return fold("log_sum");
  if (name == "ReduceLogSumExp") return fold("log_exp_sum");
  if (name == "ReduceProd") return fold("product");
  if (name == "ReduceSumSquare") return fold("sum_squares");
  if (name == "NegativeLogLikelihoodLoss") return fold("indexed_log_loss");
  if (name == "SoftmaxCrossEntropyLoss") return fold("normalized_log_loss");
  if (name == "MatMulInteger") return product("zero_adjusted_product");
  if (name == "QLinearMatMul") return product("rescaled_product");
  if (name == "Det") return {"contract", "pivot_eliminate", "matrix", "advance-pivot"};
  if (name == "Col2Im") return window("overlap_add");
  if (name == "ConvInteger") return window("zero_adjusted_correlate");
  if (name == "QLinearConv") return window("rescaled_correlate");
  if (name == "DeformConv") return window("offset_correlate");
  if (name == "GlobalMaxPool") return window("spatial_max");
  if (name == "GlobalLpPool") return window("spatial_norm");
  if (name == "GridSample") return window("sample_coordinates");
  if (name == "LpPool") return window("window_norm");
  if (name == "MaxRoiPool") return window("roi_max");
  if (name == "RoiAlign") return window("roi_sample");
  if (name == "DynamicQuantizeLinear")
    return {"quantize", "range_encode", "minmax-and-result", "advance-output"};
  auto norm = [](StringRef op) -> Template {
    return {"normalize", op, "statistics-slice", "advance-slice-index"};
  };
  if (name == "GroupNormalization") return norm("group_stats");
  if (name == "InstanceNormalization") return norm("instance_stats");
  if (name == "LayerNormalization") return norm("suffix_stats");
  if (name == "LpNormalization") return norm("axis_norm");
  if (name == "LRN") return norm("channel_neighbors");
  if (name == "MeanVarianceNormalization") return norm("axes_stats");
  if (name == "RMSNormalization") return norm("suffix_rms");
  if (name == "RotaryEmbedding") return project("rotate_pairs");
  if (name == "SwiGLU") return project("swish_gate");
  if (name == "Swish") return project("sigmoid_scale");
  if (name == "If") return {"branch", "conditional", "predicate", "select-one-arm"};
  if (name == "Loop") return {"loop", "while_carry", "iteration-and-condition", "advance-iteration"};
  if (name == "Scan") return {"scan", "slice_carry", "scan-axes", "advance-slice"};
  if (name == "SequenceMap") return {"sequence_map", "element_body", "sequence", "advance-item"};
  auto descriptor = [](StringRef op) -> Template {
    return {"container", op, "descriptor-and-elements", "advance-item"};
  };
  if (name == "Optional") return descriptor("package");
  if (name == "OptionalGetElement") return descriptor("unwrap");
  if (name == "OptionalHasElement") return descriptor("present");
  if (name == "SequenceAt") return descriptor("item");
  if (name == "SequenceConstruct") return descriptor("list");
  if (name == "SequenceEmpty") return descriptor("empty_list");
  if (name == "SequenceErase") return descriptor("remove");
  if (name == "SequenceInsert") return descriptor("insert");
  if (name == "SequenceLength") return descriptor("length");
  if (name == "ConcatFromSequence") return descriptor("pack");
  if (name == "SplitToSequence") return descriptor("unpack");
  auto draw = [](StringRef op) -> Template {
    return {"random", op, "ordered-stream", "advance-draw"};
  };
  if (name == "Bernoulli") return draw("threshold_uniform");
  if (name == "Dropout") return draw("mask_and_scale");
  if (name == "Multinomial") return draw("categorical");
  if (name == "RandomNormal") return draw("gaussian");
  if (name == "RandomNormalLike") return draw("shape_gaussian");
  if (name == "RandomUniform") return draw("uniform");
  if (name == "RandomUniformLike") return draw("shape_uniform");
  auto recurrent = [](StringRef op) -> Template {
    return {"recurrence", op, "batch-direction-time", "advance-time"};
  };
  if (name == "RNN") return recurrent("hidden_step");
  if (name == "GRU") return recurrent("reset_update_step");
  if (name == "LSTM") return recurrent("cell_hidden_step");
  if (name == "CausalConvWithState") return recurrent("shift_correlate");
  if (name == "LinearAttention") return recurrent("linear_key_value");
  if (name == "Attention") return {"attention", "scaled_similarity", "query-key", "advance-key"};
  if (name == "DFT") return {"transform", "fourier_sum", "bin-sample", "advance-sample"};
  if (name == "STFT") return {"transform", "frame_fourier", "frame-bin-sample", "advance-sample"};
  auto record = [](StringRef op) -> Template {
    return {"text", op, "record-bytes", "advance-record"};
  };
  if (name == "StringConcat") return record("append_strings");
  if (name == "StringNormalizer") return record("normalize_words");
  if (name == "StringSplit") return record("split_fields");
  if (name == "RegexFullMatch") return record("match_whole");
  if (name == "TfIdfVectorizer") return record("count_ngrams");
  if (name == "ImageDecoder") return record("decode_pixels");
  return {};
}

Template strategy(source::OnnxOp call) {
  StringRef name = call.getKind();
  if (call.getDomain().empty()) {
    if (name == "Identity" && !isa<TensorType>(call.getOperand(0).getType()))
      return {"container", "copy_descriptor", "descriptor-and-elements", "advance-item"};
    return traversal(name);
  }
  if (call.getDomain() == "ai.onnx.preview" && name == "FlexAttention")
    return {"attention", "modified_similarity", "query-key", "advance-key"};
  if (call.getDomain() == "ai.onnx.ml") {
    auto feature = [](StringRef op) -> Template {
      return {"estimator", op, "example-features", "advance-feature"};
    };
    if (name == "ArrayFeatureExtractor") return feature("select_features");
    if (name == "Binarizer") return feature("threshold_features");
    if (name == "LabelEncoder") return feature("lookup_labels");
    if (name == "TreeEnsemble") return feature("traverse_trees");
    if (name == "TreeEnsembleClassifier") return feature("classify_trees");
    if (name == "TreeEnsembleRegressor") return feature("regress_trees");
    if (name == "LinearClassifier") return feature("classify_linear");
    if (name == "LinearRegressor") return feature("regress_linear");
    if (name == "SVMClassifier") return feature("classify_support_vectors");
    if (name == "SVMRegressor") return feature("regress_support_vectors");
    if (name == "CategoryMapper") return feature("lookup_categories");
    if (name == "FeatureVectorizer") return feature("concatenate_features");
    if (name == "DictVectorizer") return feature("lookup_features");
    if (name == "Imputer") return feature("replace_missing");
    if (name == "Normalizer") return feature("normalize_row");
    if (name == "OneHotEncoder") return feature("encode_categories");
    if (name == "Scaler") return feature("scale_features");
    if (name == "CastMap") return feature("map_to_tensor");
    if (name == "ZipMap") return feature("label_columns");
  }
  if (call.getDomain() == "ai.onnx.preview.training") {
    auto update = [](StringRef op) -> Template {
      return {"gradient", op, "ordered-parameters", "advance-parameter"};
    };
    if (name == "Adam") return update("moment_pair");
    if (name == "Adagrad") return update("gradient_square");
    if (name == "Momentum") return update("accumulate_velocity");
    if (name == "Gradient") return update("reverse_accumulate");
  }
  return {};
}

struct BuilderState {
  OpBuilder &b;
  int64_t cursor;
  SmallVector<Attribute> steps;
  SmallVector<int64_t> results;

  int64_t emit(StringRef opcode, ArrayRef<int64_t> args, TypeRange types) {
    auto index = cursor;
    SmallVector<Attribute> outputs;
    results.clear();
    for (Type t : types) {
      outputs.push_back(TypeAttr::get(t));
      results.push_back(cursor++);
    }
    steps.push_back(b.getDictionaryAttr({
        b.getNamedAttr("args", b.getDenseI64ArrayAttr(args)),
        b.getNamedAttr("opcode", b.getStringAttr(opcode)),
        b.getNamedAttr("types", b.getArrayAttr(outputs))}));
    return index;
  }

  LogicalResult softmax(source::OnnxOp op) {
    Type full = op.getResult(0).getType();
    Type reduced = full;
    if (auto tensor = dyn_cast<RankedTensorType>(full)) {
      int64_t rank = tensor.getRank();
      int64_t axis = source::integerAttribute(op, "axis").value_or(op.getSince() < 13 ? 1 : -1);
      if (axis < 0)
        axis += rank;
      if (axis < 0 || axis >= rank)
        return op.emitOpError("invalid structured softmax axis");
      SmallVector<int64_t> dims(tensor.getShape());
      std::fill(dims.begin() + axis, op.getSince() < 13 ? dims.end() : dims.begin() + axis + 1, 1);
      reduced = tensor.clone(dims);
    }
    auto max = emit("maximum", {0}, {reduced});
    auto exp = emit("subtract_exp", {0, max}, {full});
    auto sum = emit("sum", {exp}, {reduced});
    emit("divide", {exp, sum}, {full});
    return success();
  }
};
} // namespace

FailureOr<Operation *> lowerTensor(OpBuilder &b, source::OnnxOp call) {
  auto spec = strategy(call);
  if (spec.family.empty() && !call.getDomain().empty())
    return call.emitOpError("unknown domain for structured tensor program");
  if (spec.family.empty())
    return scalarMap(b, call);
  auto params = source::resolvedParameters(call);
  if (failed(params))
    return failure();
  BuilderState body{b, int64_t(call.getNumOperands()), {}, {}};
  if (spec.opcode == "softmax") {
    if (failed(body.softmax(call)))
      return failure();
  } else {
    SmallVector<int64_t> args(call.getNumOperands());
    std::iota(args.begin(), args.end(), 0);
    body.emit(spec.opcode, args, call.getResultTypes());
  }
  auto program = b.getDictionaryAttr({
      b.getNamedAttr("domain", b.getStringAttr(spec.domain)),
      b.getNamedAttr("guard", b.getStringAttr("all")),
      b.getNamedAttr("index_type", TypeAttr::get(b.getI64Type())),
      b.getNamedAttr("parameters", *params),
      b.getNamedAttr("progress", b.getStringAttr(spec.progress)),
      b.getNamedAttr("results", b.getDenseI64ArrayAttr(body.results)),
      b.getNamedAttr("revision", b.getI64IntegerAttr(call.getSince())),
      b.getNamedAttr("steps", b.getArrayAttr(body.steps))});
  OperationState state(call.getLoc(), ("tsp_struct." + spec.family).str());
  state.addOperands(call.getOperands());
  state.addTypes(call.getResultTypes());
  state.addAttribute("program", program);
  if (spec.family == "branch" || spec.family == "loop" || spec.family == "scan" ||
      spec.family == "sequence_map" || spec.family == "attention") {
    state.addAttribute("region_names", call.getRegionNames());
    for (auto &region : call->getRegions())
      state.addRegion()->takeBody(region);
  } else if (call->getNumRegions()) {
    return call.emitOpError("structured conversion would discard a region");
  }
  return b.create(state);
}
} // namespace tspc::ir

namespace tspc::kernel {
namespace {
bool validOpcodeForFamily(StringRef family, StringRef opcode) {
  if (family == "generate")
    return llvm::is_contained<StringRef>(
        {"literal", "splat", "extents", "element_count", "rounded_recurrence",
         "diagonal_indicator", "class_indicator", "affine_coordinates",
         "blackman_coefficients", "hamming_coefficients", "hann_coefficients",
         "mel_triangles"},
        opcode);
  if (family == "reindex")
    return llvm::is_contained<StringRef>(
        {"segment", "broadcast", "flatten", "border", "linear", "resample", "strided",
         "partition", "drop_units", "permute", "insert_units", "reinterpret_bits",
         "centered_border", "channels_to_blocks", "blocks_to_channels", "reverse_prefix",
         "periodic", "triangular_mask", "scale_coordinates", "rotate_pairs",
         "swish_gate", "sigmoid_scale"},
        opcode);
  if (family == "fold")
    return llvm::is_contained<StringRef>(
        {"arg_max", "arg_min", "prefix_sum", "maximum", "minimum", "sum", "mean",
         "subtract_exp", "divide", "prefix_product", "mark_first_maximum",
         "log_probability", "absolute_sum", "root_sum_squares", "log_sum",
         "log_exp_sum", "product", "sum_squares", "indexed_log_loss",
         "normalized_log_loss"},
        opcode);
  if (family == "indexed")
    return llvm::is_contained<StringRef>(
        {"take", "take_elements", "update_elements", "rank_pair", "compact_true",
         "take_tuples", "compact_coordinates", "deduplicate", "filter_overlaps",
         "update_tuples", "update_cache", "place_maxima"},
        opcode);
  if (family == "contract")
    return llvm::is_contained<StringRef>(
        {"labeled_product", "affine_product", "batch_product",
         "zero_adjusted_product", "rescaled_product", "pivot_eliminate"},
        opcode);
  if (family == "window")
    return llvm::is_contained<StringRef>(
        {"cross_correlate", "transpose_correlate", "window_mean", "spatial_mean",
         "window_max", "overlap_add", "zero_adjusted_correlate", "rescaled_correlate",
         "offset_correlate", "spatial_max", "spatial_norm", "sample_coordinates",
         "window_norm", "roi_max", "roi_sample"},
        opcode);
  if (family == "normalize")
    return llvm::is_contained<StringRef>(
        {"batch_stats", "group_stats", "instance_stats", "suffix_stats",
         "axis_norm", "channel_neighbors", "axes_stats", "suffix_rms"},
        opcode);
  if (family == "quantize")
    return llvm::is_contained<StringRef>({"encode", "decode", "range_encode"}, opcode);
  if (family == "branch") return opcode == "conditional";
  if (family == "loop") return opcode == "while_carry";
  if (family == "scan") return opcode == "slice_carry";
  if (family == "sequence_map") return opcode == "element_body";
  if (family == "container")
    return llvm::is_contained<StringRef>(
        {"copy_descriptor", "package", "unwrap", "present", "item", "list",
         "empty_list", "remove", "insert", "length", "pack", "unpack"},
        opcode);
  if (family == "random")
    return llvm::is_contained<StringRef>(
        {"threshold_uniform", "mask_and_scale", "categorical", "gaussian",
         "shape_gaussian", "uniform", "shape_uniform"},
        opcode);
  if (family == "recurrence")
    return llvm::is_contained<StringRef>(
        {"hidden_step", "reset_update_step", "cell_hidden_step",
         "shift_correlate", "linear_key_value"},
        opcode);
  if (family == "attention")
    return opcode == "scaled_similarity" || opcode == "modified_similarity";
  if (family == "transform")
    return opcode == "fourier_sum" || opcode == "frame_fourier";
  if (family == "text")
    return llvm::is_contained<StringRef>(
        {"append_strings", "normalize_words", "split_fields", "match_whole",
         "count_ngrams", "decode_pixels"},
        opcode);
  if (family == "estimator")
    return llvm::is_contained<StringRef>(
        {"select_features", "threshold_features", "lookup_labels", "traverse_trees",
         "classify_trees", "regress_trees", "classify_linear", "regress_linear",
         "classify_support_vectors", "regress_support_vectors",
         "lookup_categories", "concatenate_features", "lookup_features",
         "replace_missing", "normalize_row", "encode_categories", "scale_features",
         "map_to_tensor", "label_columns"},
        opcode);
  if (family == "gradient")
    return llvm::is_contained<StringRef>(
        {"moment_pair", "gradient_square", "accumulate_velocity", "reverse_accumulate"},
        opcode);
  return false;
}

LogicalResult verifyProgram(Operation *op, DictionaryAttr program) {
  auto guard = program.getAs<StringAttr>("guard");
  auto index = program.getAs<TypeAttr>("index_type");
  auto domain = program.getAs<StringAttr>("domain");
  auto progress = program.getAs<StringAttr>("progress");
  auto results = program.getAs<DenseI64ArrayAttr>("results");
  auto revision = program.getAs<IntegerAttr>("revision");
  auto steps = program.getAs<ArrayAttr>("steps");
  if (guard != "all" || !index || !index.getValue().isSignlessInteger(64) ||
      !domain || domain.empty() || !progress || progress.empty() || !results ||
      !revision || !revision.getType().isSignlessInteger(64) || revision.getInt() < 1 ||
      !program.getAs<DictionaryAttr>("parameters") || !steps || steps.empty())
    return op->emitOpError("incomplete structured tensor program");
  StringRef family = op->getName().getStringRef();
  family.consume_front("tsp_struct.");
  if (steps.size() > 1 && family != "fold")
    return op->emitOpError("multi-step tensor program only permitted for fold");
  SmallVector<Type> values(op->getOperandTypes());
  for (auto item : steps) {
    auto step = dyn_cast<DictionaryAttr>(item);
    auto args = step ? step.getAs<DenseI64ArrayAttr>("args") : DenseI64ArrayAttr();
    auto types = step ? step.getAs<ArrayAttr>("types") : ArrayAttr();
    auto opcode = step ? step.getAs<StringAttr>("opcode") : StringAttr();
    if (!args || !opcode || opcode.empty() || !types || step.size() != 3)
      return op->emitOpError("invalid structured tensor helper");
    if (!validOpcodeForFamily(family, opcode.getValue()))
      return op->emitOpError("invalid structured opcode ") << opcode << " for family " << family;
    for (auto id : args.asArrayRef())
      if (id < 0 || size_t(id) >= values.size())
        return op->emitOpError("undefined or cyclic structured helper reference");
    for (auto t : types) {
      auto type = dyn_cast<TypeAttr>(t);
      if (!type)
        return op->emitOpError("untyped structured tensor result");
      values.push_back(type.getValue());
    }
  }
  if (results.size() != op->getNumResults())
    return op->emitOpError("incomplete structured result binding");
  for (auto [pos, type] : llvm::zip(results.asArrayRef(), op->getResultTypes()))
    if (pos < int64_t(op->getNumOperands()) || size_t(pos) >= values.size() || values[pos] != type)
      return op->emitOpError("invalid structured result reference");
  return success();
}
} // namespace

LogicalResult GenerateOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult ReindexOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult FoldOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult IndexedOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult ContractOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult WindowOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult NormalizeOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult QuantizeOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult ContainerOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult RandomOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult RecurrenceOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult TransformOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult TextOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult EstimatorOp::verify() { return verifyProgram(*this, getProgram()); }
LogicalResult GradientOp::verify() { return verifyProgram(*this, getProgram()); }

namespace {
LogicalResult verifyBodies(Operation *op, DictionaryAttr program, ArrayAttr labels) {
  if (failed(verifyProgram(op, program)))
    return failure();
  if (labels.size() != op->getNumRegions())
    return op->emitOpError("missing structured region binding");
  for (auto &region : op->getRegions()) {
    if (!llvm::hasSingleElement(region) || region.front().empty() || !isa<YieldOp>(region.front().back()))
      return op->emitOpError("missing structured yield");
  }
  if (isa<AttentionOp>(op)) {
    if (labels.size() > 2)
      return op->emitOpError("invalid structured attention region count");
    bool seenScore = false, seenProb = false;
    for (auto [labelAttr, region] : llvm::zip(labels, op->getRegions())) {
      auto label = dyn_cast<StringAttr>(labelAttr);
      if (!label || (label.getValue() != "score_mod" && label.getValue() != "prob_mod"))
        return op->emitOpError("invalid structured attention region name");
      if (label.getValue() == "score_mod") {
        if (seenScore)
          return op->emitOpError("duplicate score_mod structured attention region");
        seenScore = true;
      } else {
        if (seenProb)
          return op->emitOpError("duplicate prob_mod structured attention region");
        seenProb = true;
      }
      Block &body = region.front();
      if (body.getNumArguments() != 1 || !isa<TensorType>(body.getArgument(0).getType()) ||
          body.back().getNumOperands() != 1 || !isa<TensorType>(body.back().getOperand(0).getType()))
        return op->emitOpError("invalid structured attention modifier signature or yield arity");
      Type inTy = body.getArgument(0).getType(), outTy = body.back().getOperand(0).getType();
      if (getElementTypeOrSelf(inTy) != getElementTypeOrSelf(outTy))
        return op->emitOpError("structured attention modifier element type mismatch");
      auto rIn = dyn_cast<RankedTensorType>(inTy), rOut = dyn_cast<RankedTensorType>(outTy);
      if (rIn && rOut && rIn.getRank() != rOut.getRank())
        return op->emitOpError("structured attention modifier rank mismatch");
    }
    return success();
  }
  if (isa<BranchOp>(op)) {
    if (labels.size() != 2 || cast<StringAttr>(labels[0]) != "else_branch" ||
        cast<StringAttr>(labels[1]) != "then_branch" || op->getNumOperands() != 1)
      return op->emitOpError("invalid structured branch bindings");
    for (auto &region : op->getRegions())
      if (region.front().getNumArguments() || region.front().back().getNumOperands() != op->getNumResults())
        return op->emitOpError("structured branch result arity mismatch");
    return success();
  }
  if (labels.size() != 1 || cast<StringAttr>(labels[0]) != "body")
    return op->emitOpError("expected a single structured iteration body");
  Block &body = op->getRegion(0).front();
  auto slots = op->getAttrOfType<DictionaryAttr>("tsp.slots");
  auto inputs = slots ? slots.getAs<DenseI64ArrayAttr>("inputs") : DenseI64ArrayAttr();
  if (!inputs)
    return op->emitOpError("missing structured iteration slots");
  unsigned skip = isa<ScanOp>(op) && program.getAs<IntegerAttr>("revision").getInt() < 9;
  if (body.getNumArguments() + skip != unsigned(inputs.size()) ||
      body.back().getNumOperands() != op->getNumResults() + unsigned(isa<LoopOp>(op)))
    return op->emitOpError("structured iteration binding arity mismatch");
  return success();
}
} // namespace
LogicalResult BranchOp::verifyRegions() { return verifyBodies(*this, getProgram(), getRegionNames()); }
LogicalResult LoopOp::verifyRegions() { return verifyBodies(*this, getProgram(), getRegionNames()); }
LogicalResult ScanOp::verifyRegions() { return verifyBodies(*this, getProgram(), getRegionNames()); }
LogicalResult SequenceMapOp::verifyRegions() { return verifyBodies(*this, getProgram(), getRegionNames()); }
LogicalResult AttentionOp::verifyRegions() { return verifyBodies(*this, getProgram(), getRegionNames()); }
} // namespace tspc::kernel
