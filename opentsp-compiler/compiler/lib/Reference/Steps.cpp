// Test interpreter for tensor instructions. Resolve arguments and returned
// values from the step table, including ordered multi-result instructions.
#include "Operators.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>
#include <limits>

using namespace mlir;
namespace tspc::reference {
namespace {
StringRef primitive(StringRef code) {
  return llvm::StringSwitch<StringRef>(code)
      .Case("literal", "Constant").Case("splat", "ConstantOfShape")
      .Case("extents", "Shape").Case("element_count", "Size").Case("rounded_recurrence", "Range")
      .Case("segment", "Concat").Case("broadcast", "Expand").Case("flatten", "Flatten")
      .Case("border", "Pad").Case("linear", "Reshape").Case("resample", "Resize")
      .Case("strided", "Slice").Case("partition", "Split").Case("drop_units", "Squeeze")
      .Case("permute", "Transpose").Case("insert_units", "Unsqueeze")
      .Case("arg_max", "ArgMax").Case("arg_min", "ArgMin").Case("prefix_sum", "CumSum")
      .Case("maximum", "ReduceMax").Case("minimum", "ReduceMin").Case("sum", "ReduceSum")
      .Case("mean", "ReduceMean").Case("take", "Gather").Case("take_elements", "GatherElements")
      .Case("update_elements", "ScatterElements").Case("rank_pair", "TopK")
      .Case("labeled_product", "Einsum").Case("affine_product", "Gemm").Case("batch_product", "MatMul")
      .Case("cross_correlate", "Conv").Case("transpose_correlate", "ConvTranspose")
      .Case("window_mean", "AveragePool").Case("spatial_mean", "GlobalAveragePool")
      .Case("window_max", "MaxPool").Case("batch_stats", "BatchNormalization")
      .Case("encode", "QuantizeLinear").Case("decode", "DequantizeLinear")
      .Case("compact_coordinates", "NonZero").Case("conditional", "If")
      .Case("while_carry", "Loop").Case("slice_carry", "Scan")
      .Case("package", "Optional").Case("unwrap", "OptionalGetElement").Case("present", "OptionalHasElement")
      .Case("copy_descriptor", "Identity").Case("item", "SequenceAt").Case("list", "SequenceConstruct")
      .Case("empty_list", "SequenceEmpty").Case("remove", "SequenceErase").Case("insert", "SequenceInsert")
      .Case("length", "SequenceLength").Case("pack", "ConcatFromSequence")
      .Case("prefix_product", "CumProd")
      .Case("mark_first_maximum", "Hardmax")
      .Case("log_probability", "LogSoftmax")
      .Case("absolute_sum", "ReduceL1")
      .Case("root_sum_squares", "ReduceL2")
      .Case("log_sum", "ReduceLogSum")
      .Case("log_exp_sum", "ReduceLogSumExp")
      .Case("product", "ReduceProd")
      .Case("sum_squares", "ReduceSumSquare")

      .Case("indexed_log_loss", "NegativeLogLikelihoodLoss")
      .Case("normalized_log_loss", "SoftmaxCrossEntropyLoss")

      .Case("suffix_stats", "LayerNormalization")
      .Case("suffix_rms", "RMSNormalization")
      .Case("axis_norm", "LpNormalization")
      .Case("instance_stats", "InstanceNormalization")
      .Case("group_stats", "GroupNormalization")
      .Case("channel_neighbors", "LRN")
      .Case("axes_stats", "MeanVarianceNormalization")

      .Case("diagonal_indicator", "EyeLike")
      .Case("class_indicator", "OneHot")
      .Case("centered_border", "CenterCropPad")
      .Case("channels_to_blocks", "DepthToSpace")
      .Case("blocks_to_channels", "SpaceToDepth")
      .Case("reverse_prefix", "ReverseSequence")
      .Case("periodic", "Tile")
      .Case("triangular_mask", "Trilu")
      .Case("compact_true", "Compress")

      .Case("take_tuples", "GatherND")
      .Case("update_tuples", "ScatterND")
      .Case("update_cache", "TensorScatter")
      .Case("place_maxima", "MaxUnpool")

      .Case("deduplicate", "Unique")
      .Case("filter_overlaps", "NonMaxSuppression")

      .Case("spatial_max", "GlobalMaxPool")
      .Case("spatial_norm", "GlobalLpPool")
      .Case("window_norm", "LpPool")
      .Case("zero_adjusted_correlate", "ConvInteger")
      .Case("rescaled_correlate", "QLinearConv")

      .Case("zero_adjusted_product", "MatMulInteger")
      .Case("rescaled_product", "QLinearMatMul")
      .Case("pivot_eliminate", "Det")
      .Case("range_encode", "DynamicQuantizeLinear")

      .Case("scale_coordinates", "Upsample")
      .Case("sample_coordinates", "GridSample")

      .Case("unpack", "SplitToSequence")
      .Case("element_body", "SequenceMap")

      .Case("hidden_step", "RNN")
      .Case("reset_update_step", "GRU")
      .Case("cell_hidden_step", "LSTM")

      .Case("rotate_pairs", "RotaryEmbedding")
      .Case("swish_gate", "SwiGLU")
      .Case("sigmoid_scale", "Swish")
      .Case("shift_correlate", "CausalConvWithState")
      .Case("linear_key_value", "LinearAttention")

      .Case("scaled_similarity", "Attention")
      .Case("modified_similarity", "FlexAttention")

      .Case("fourier_sum", "DFT")
      .Case("frame_fourier", "STFT")
      .Case("blackman_coefficients", "BlackmanWindow")
      .Case("hamming_coefficients", "HammingWindow")
      .Case("hann_coefficients", "HannWindow")
      .Case("mel_triangles", "MelWeightMatrix")

      .Case("count_ngrams", "TfIdfVectorizer")
      .Case("decode_pixels", "ImageDecoder")

      .Case("affine_coordinates", "AffineGrid")
      .Case("roi_sample", "RoiAlign").Case("roi_max", "MaxRoiPool")
      .Case("offset_correlate", "DeformConv")
      .Case("overlap_add", "Col2Im")

      .Case("threshold_uniform", "Bernoulli")
      .Case("mask_and_scale", "Dropout")
      .Case("categorical", "Multinomial")
      .Case("gaussian", "RandomNormal")
      .Case("shape_gaussian", "RandomNormalLike")
      .Case("uniform", "RandomUniform")
      .Case("shape_uniform", "RandomUniformLike")

      .Case("append_strings", "StringConcat")
      .Case("normalize_words", "StringNormalizer")
      .Case("split_fields", "StringSplit")
      .Case("match_whole", "RegexFullMatch")

      .Case("moment_pair", "Adam")
      .Case("gradient_square", "Adagrad")
      .Case("accumulate_velocity", "Momentum")

      .Case("select_features", "ArrayFeatureExtractor")
      .Case("threshold_features", "Binarizer")
      .Case("lookup_labels", "LabelEncoder")
      .Case("traverse_trees", "TreeEnsemble")
      .Case("classify_trees", "TreeEnsembleClassifier").Case("regress_trees", "TreeEnsembleRegressor")
      .Case("classify_support_vectors", "SVMClassifier").Case("regress_support_vectors", "SVMRegressor")
      .Case("classify_linear", "LinearClassifier").Case("regress_linear", "LinearRegressor")
      .Case("lookup_categories", "CategoryMapper").Case("concatenate_features", "FeatureVectorizer")
      .Case("lookup_features", "DictVectorizer").Case("replace_missing", "Imputer")
      .Case("normalize_row", "Normalizer").Case("encode_categories", "OneHotEncoder")
      .Case("scale_features", "Scaler").Case("map_to_tensor", "CastMap").Case("label_columns", "ZipMap")
      .Default("");
}

// A pre-13 normalization collapses the entire suffix. The reduced
// intermediates retain those dimensions as units for the next broadcast.
Tensor normalizeStep(Application call, StringRef opcode, Args args) {
  auto &x = args[0];
  if (opcode == "divide")
    return elementwise("Div", args, x.element);
  if (opcode == "subtract_exp") {
    auto centered = elementwise("Sub", args, x.element);
    return elementwise("Exp", {centered}, x.element);
  }
  if (opcode != "maximum" && opcode != "sum")
    throw Error("unknown normalization helper");
  auto k = axis(call.integer("axis").value_or(call.revision < 13 ? 1 : -1), x.shape.size());
  auto dims = x.shape;
  std::fill(dims.begin() + k, call.revision < 13 ? dims.end() : dims.begin() + k + 1, 1);
  Tensor out(x.element, dims);
  if (!x.count())
    return out;
  int64_t stride = elements(Dims(dims).drop_front(k + 1));
  int64_t length = x.count() / out.count();
  for (int64_t row = 0; row < out.count(); ++row) {
    auto start = (row / stride) * stride * length + row % stride;
    Real v = number(x, start);
    for (int64_t i = 1; i < length; ++i) {
      Real next = number(x, start + i * stride);
      v = opcode == "sum" ? v + next
                          : ((std::isnan(v) || std::isnan(next)) ? std::numeric_limits<Real>::quiet_NaN()
                                                                 : std::max(v, next));
      if (opcode == "sum" && x.element.isBF16()) {
        put(out, row, v);
        v = number(out, row);
      }
    }
    put(out, row, v);
  }
  return out;
}

// The same steps for contiguous binary32 inputs in one pass over the memory, without the general tensor kernels.
bool contiguousNormalize(const ir::Permit &, Application call, StringRef opcode, Args args, Tensor &out) {
  auto plain = [](const Tensor &t) { return t.element.isF32() && !t.addresses && t.data; };
  if (args.empty() || !llvm::all_of(args, plain))
    return false;
  auto &x = args[0];
  int64_t count = x.count();
  if (args.size() == 1) {
    if ((opcode != "maximum" && opcode != "sum") || !count)
      return false;
    int64_t first = axis(call.integer("axis").value_or(call.revision < 13 ? 1 : -1), x.shape.size());
    int64_t last = call.revision < 13 ? int64_t(x.shape.size()) : first + 1;
    auto dims = x.shape;
    std::fill(dims.begin() + first, dims.begin() + last, 1);
    out = Tensor(x.element, dims);
    int64_t width = elements(Dims(x.shape).drop_front(last)), block = count / out.count() * width;
    // Whole rows of memory at a time. Each position still sees its members in ascending order.
    std::vector<Real> row(width);
    for (int64_t start = 0; start < count; start += block) {
      for (int64_t i = 0; i < block; ++i) {
        Real next = x.read<float>(start + i), &v = row[i % width];
        if (i < width)
          v = next;
        else if (opcode == "sum")
          v += next;
        else if (std::isnan(v) || std::isnan(next))
          v = std::numeric_limits<Real>::quiet_NaN();
        else if (v < next)
          v = next;
      }
      for (int64_t i = 0; i < width; ++i)
        out.write<float>(start / block * width + i, float(row[i]));
    }
    return true;
  }
  if (args.size() != 2 || (opcode != "divide" && opcode != "subtract_exp") || x.shape.size() != args[1].shape.size())
    return false;
  // The second operand has extent one on a contiguous group of dimensions and matches the first elsewhere.
  auto &y = args[1];
  int64_t inner = 1, length = 1, k = x.shape.size();
  while (k && x.shape[k - 1] == y.shape[k - 1])
    inner *= x.shape[--k];
  while (k && y.shape[k - 1] == 1)
    length *= x.shape[--k];
  while (k && x.shape[k - 1] == y.shape[k - 1])
    --k;
  if (k)
    return false;
  out = Tensor(x.element, x.shape);
  for (int64_t i = 0; i < count; ++i) {
    float a = x.read<float>(i), b = y.read<float>(i / (inner * length) * inner + i % inner);
    out.write<float>(i, opcode == "divide" ? a / b : float(std::exp(Real(a - b))));
  }
  return true;
}
} // namespace

Results Evaluator::steps(Operation *op, Args inputs) {
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  auto code = program ? program.getAs<ArrayAttr>("steps") : ArrayAttr();
  auto resultsAttr = program ? program.getAs<DenseI64ArrayAttr>("results") : DenseI64ArrayAttr();
  if (!program || !code || !resultsAttr)
    throw Error("missing or malformed program fields on tsp_struct step op");
  Results terms(inputs);
  for (auto [i, item] : llvm::enumerate(code)) {
    auto step = dyn_cast<DictionaryAttr>(item);
    if (!step)
      throw Error("malformed step entry on tsp_struct step op");
    auto opcodeAttr = step.getAs<StringAttr>("opcode");
    auto argsAttr = step.getAs<DenseI64ArrayAttr>("args");
    if (!opcodeAttr || opcodeAttr.getValue().empty() || !argsAttr)
      throw Error("missing or malformed opcode/args on tsp_struct step");
    auto opcode = opcodeAttr.getValue();
    Results args;
    for (auto ref : argsAttr.asArrayRef()) {
      if (ref < 0 || size_t(ref) >= terms.size())
        throw Error("out-of-bounds step arg reference on tsp_struct step");
      args.push_back(terms[ref]);
    }
    Application application(op, primitive(opcode), program);
    Results values;
    bool applied = false;
    std::string provider = "mandatory";
    std::string stepFault = "optional:step:" + std::to_string(i);
    if (opcode == "reinterpret_bits") {
      if (fault == stepFault) {
        if (policy.request([](const ir::Permit &) { return false; }) == ir::Attempt::Disabled)
          throw Error("disabled provider step-" + opcode.str() + " at step " + std::to_string(i));
      }
      auto type = getElementTypeOrSelf(op->getResult(0));
      auto bitWidth = [](Type t) -> unsigned {
        if (!t)
          return 0;
        if (auto c = dyn_cast<ComplexType>(t))
          return c.getElementType().isIntOrFloat() ? 2u * c.getElementType().getIntOrFloatBitWidth() : 0;
        return t.isIntOrFloat() ? t.getIntOrFloatBitWidth() : 0;
      };
      unsigned srcBits = bitWidth(args.front().element);
      unsigned dstBits = bitWidth(type);
      if (!srcBits || !dstBits ||
          (srcBits != dstBits && !(srcBits == 1 && dstBits == 8) && !(dstBits == 1 && srcBits == 8)))
        throw Error("invalid BitCast widths");
      Tensor value = args[0];
      value.element = type;
      values.push_back(std::move(value));
    } else if (code.size() > 1) {
      if (policy.selected() || fault == stepFault) {
        Tensor fast;
        auto result = policy.request([&](const ir::Permit &permit) {
          return contiguousNormalize(permit, application, opcode, args, fast);
        });
        if (result == ir::Attempt::Disabled)
          throw Error("disabled provider normalize-" + opcode.str() + " at step " + std::to_string(i));
        if (result == ir::Attempt::Applied) {
          applied = true;
          provider = "normalize-" + opcode.str();
          values = {std::move(fast)};
        }
      }
      if (!applied)
        values = {normalizeStep(application, opcode, args)};
    } else if (!application.kind.empty()) {
      if (fault == stepFault) {
        if (policy.request([](const ir::Permit &) { return false; }) == ir::Attempt::Disabled)
          throw Error("disabled provider step-" + opcode.str() + " at step " + std::to_string(i));
      }
      values = apply(application, args);
    } else {
      throw Error("unknown tensor instruction " + opcode.str());
    }
    auto types = step.getAs<ArrayAttr>("types");
    if (!types || values.size() != types.size())
      throw Error("incorrect tensor step arity");
    json::Array encoded;
    for (auto [value, type] : llvm::zip(values, types)) {
      auto expected = cast<TypeAttr>(type).getValue();
      if (!compatible(value.element, expected))
        throw Error("tensor step precision mismatch");
      if (auto t = dyn_cast<RankedTensorType>(expected)) {
        if (size_t(t.getRank()) != value.shape.size())
          throw Error("tensor step rank mismatch");
        for (auto [want, got] : llvm::zip(t.getShape(), value.shape))
          if (!ShapedType::isDynamic(want) && want != got)
            throw Error("tensor step shape mismatch");
      }
      encoded.push_back(value.encode());
      terms.push_back(std::move(value));
    }
    dispatch.push_back(json::Object{{"node", index.nodes.at(op)}, {"step", int64_t(i)},
                                    {"opcode", opcode}, {"results", std::move(encoded)},
                                    {"provider", provider}, {"optional", applied}});
  }
  Results outputs;
  for (auto ref : resultsAttr.asArrayRef()) {
    if (ref < 0 || size_t(ref) >= terms.size())
      throw Error("out-of-bounds result reference on tsp_struct step op");
    outputs.push_back(terms[ref]);
  }
  return outputs;
}
} // namespace tspc::reference
