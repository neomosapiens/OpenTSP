// Observe verified IR, independent of the source framework and runtime.
#include "Operators.h"
#include "Events.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/Import.h"
#include "Serving.h"
#include "TorchArguments.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"

using namespace mlir;
namespace tspc::reference {
namespace {
json::Array encode(ArrayRef<Tensor> values) {
  json::Array rows;
  for (auto &value : values)
    rows.push_back(value.encode());
  return rows;
}
} // namespace

void Evaluator::assign(Value v, Tensor t) {
  if (!compatible(t.element, v.getType()))
    throw Error("IR tensor element type mismatch");
  auto &fact = facts.values[index.ids.at(v)];
  if (fact.shape) {
    if (fact.shape->size() != t.shape.size())
      throw Error("IR tensor rank mismatch");
    for (auto [d, actual] : llvm::zip(*fact.shape, t.shape))
      if (d != ir::unknownExtent && d != actual)
        throw Error("IR tensor shape mismatch");
  }
  if (fact.constant && t.element.isInteger(64)) {
    if (int64_t(fact.constant->size()) != t.count())
      throw Error("IR constant payload size mismatch");
    for (auto [i, expected] : llvm::enumerate(*fact.constant))
      if (t.read<int64_t>(i) != expected)
        throw Error("IR constant value mismatch");
  }
  if (fact.integers && t.element.isInteger(64))
    for (int64_t i = 0; i < t.count(); ++i) {
      auto k = t.read<int64_t>(i);
      if (k < fact.integers->min || k > fact.integers->max)
        throw Error("IR integer interval violated");
    }
  values[v] = std::move(t);
}

Results Evaluator::apply(Application call, ArrayRef<Tensor> args) {
  StringRef kind = call.getKind();
  if (kind == "SequenceMap") {
    Results result;
    for (auto type : call->getResultTypes())
      result.emplace_back().element = type;
    auto n = args.front().members.size();
    for (size_t i = 0; i < n; ++i) {
      Results actual;
      for (auto &arg : args) {
        if (!isa<source::SequenceType>(arg.element))
          actual.push_back(arg);
        else if (arg.members.size() == n)
          actual.push_back(arg.members[i]);
        else
          throw Error("mismatched SequenceMap input lengths");
      }
      auto terms = run(call.getRegion(0).front(), actual);
      if (terms.size() != result.size())
        throw Error("wrong SequenceMap item count");
      for (auto [out, value] : llvm::zip(result, terms))
        out.members.push_back(value);
    }
    return result;
  }
  if (kind == "SplitToSequence" || kind.starts_with("Optional") || kind.starts_with("Sequence") || kind == "ConcatFromSequence")
    return {container(call, args)};
  if (kind == "Identity")
    return {args.front()};
  if (kind == "If" || kind == "Loop" || kind == "Scan")
    return control(call, args);
  if (kind == "QuantizeLinear" || kind == "DequantizeLinear")
    return {quantize(call, args)};
  if (kind == "Reshape" || kind == "Shape" || kind == "Size" || kind == "NonZero")
    return {metadata(call, args)};
  if (kind == "Concat")
    return {concatenate(args, call.integer("axis").value_or(1))};
  if (call.getKind() == "Gather")
    return {gather(call, args[0], args[1])};
  if (call.getKind() == "TopK")
    return rank(call, args);
  if (kind == "RandomUniform" || kind == "RandomUniformLike" || kind == "RandomNormal" ||
      kind == "RandomNormalLike" || kind == "Multinomial" || kind == "Bernoulli" || kind == "Dropout")
    return draw(call, args);
  Call application(call, args);
  if (kind == "CategoryMapper" || kind == "FeatureVectorizer" || kind == "DictVectorizer" ||
      kind == "Imputer" || kind == "Normalizer" || kind == "OneHotEncoder" || kind == "Scaler" ||
      kind == "CastMap" || kind == "ZipMap")
    return {features(application)};
  if (kind == "LinearClassifier" || kind == "LinearRegressor" || kind == "SVMClassifier" ||
      kind == "SVMRegressor" || kind == "TreeEnsembleClassifier" || kind == "TreeEnsembleRegressor")
    return predict(application);
  if (kind == "ArrayFeatureExtractor" ||
      kind == "Binarizer" ||
      kind == "LabelEncoder" ||
      kind == "TreeEnsemble")
    return estimator(application);
  if (kind == "Adam" ||
      kind == "Adagrad" ||
      kind == "Momentum")
    return training(application);
  if (kind == "StringConcat" ||
      kind == "StringNormalizer" ||
      kind == "StringSplit" ||
      kind == "RegexFullMatch")
    return textRecords(application);
  if (kind == "AffineGrid" ||
      kind == "RoiAlign" ||
      kind == "DeformConv" ||
      kind == "Col2Im")
    return spatial(application);
  if (kind == "TfIdfVectorizer" ||
      kind == "ImageDecoder")
    return records(application);
  if (kind == "DFT" ||
      kind == "STFT" ||
      kind == "BlackmanWindow" ||
      kind == "HammingWindow" ||
      kind == "HannWindow" ||
      kind == "MelWeightMatrix")
    return spectrum(application);
  if (kind == "FlexAttention")
    return modifiedAttention(call, args);
  if (kind == "Attention")
    return attention(application);
  if (kind == "RotaryEmbedding" ||
      kind == "SwiGLU" ||
      kind == "Swish" ||
      kind == "CausalConvWithState" ||
      kind == "LinearAttention")
    return stream(application);
  if (kind == "RNN" ||
      kind == "GRU" ||
      kind == "LSTM")
    return recurrent(application);
  if (kind == "Resize" || kind == "Upsample" ||
      kind == "GridSample")
    return sample(application);
  if (kind == "MatMulInteger" ||
      kind == "QLinearMatMul" ||
      kind == "Det" ||
      kind == "DynamicQuantizeLinear")
    return products(application);
  if (kind == "Unique" ||
      kind == "NonMaxSuppression")
    return selection(application);
  if (kind == "GatherND" ||
      kind == "ScatterND" ||
      kind == "TensorScatter" ||
      kind == "MaxUnpool")
    return indexed(application);
  if (kind == "EyeLike" ||
      kind == "OneHot" ||
      kind == "CenterCropPad" ||
      kind == "DepthToSpace" ||
      kind == "SpaceToDepth" ||
      kind == "ReverseSequence" ||
      kind == "Tile" ||
      kind == "Trilu" ||
      kind == "Compress")
    return projection(application);
  if (kind == "BatchNormalization" || kind == "LayerNormalization" ||
      kind == "RMSNormalization" ||
      kind == "LpNormalization" ||
      kind == "InstanceNormalization" ||
      kind == "GroupNormalization" ||
      kind == "LRN" ||
      kind == "MeanVarianceNormalization")
    return normalize(application);
  if (kind == "NegativeLogLikelihoodLoss" ||
      kind == "SoftmaxCrossEntropyLoss")
    return loss(application);
  if (kind == "Conv" || kind == "ConvTranspose" || kind == "ConvInteger" ||
      kind == "QLinearConv" || kind.ends_with("Pool"))
    return window(application);
  if (kind == "Einsum" || kind == "MatMul" || kind == "Gemm")
    return {contraction(application)};
  if (kind.starts_with("Reduce") || kind == "ArgMax" || kind == "ArgMin" ||
      kind == "Softmax" || kind == "LogSoftmax" || kind == "Hardmax" ||
      kind == "CumSum" || kind == "CumProd")
    return {reduction(application)};
  if (kind == "Transpose" || kind == "Expand" || kind == "Flatten" ||
      kind == "Squeeze" || kind == "Unsqueeze" || kind == "Slice" || kind == "Split" ||
      kind == "Pad" || kind == "GatherElements" || kind == "Scatter" || kind == "ScatterElements")
    return transform(application);
  return {numeric(application)};
}

Results Evaluator::run(Block &block, ArrayRef<Tensor> arguments) {
  if (arguments.size() != block.getNumArguments())
    throw Error("block argument count mismatch");
  for (auto [arg, t] : llvm::zip(block.getArguments(), arguments))
    assign(arg, t);
  for (Operation &op : block) {
    Results inputs;
    for (Value operand : op.getOperands()) {
      auto it = values.find(operand);
      if (it == values.end())
        throw Error("missing dynamic definition");
      inputs.push_back(it->second);
    }
    auto reads = events ? events->begin(&op, index, inputs) : Events::Reads{};
    if (isa<func::ReturnOp, source::YieldOp, source::TorchYieldOp, kernel::YieldOp>(op) ||
        op.getName().getStringRef() == "stablehlo.return") {
      if (events)
        events->finish(&op, index.nodes.at(&op), std::move(reads), inputs, {});
      return inputs;
    }
    if (auto literal = dyn_cast<source::LiteralOp>(op)) {
      assign(literal.getResult(), Tensor::literal(literal, literal.getValue(), literal.getSparse(), root));
      continue;
    }
    if (auto literal = dyn_cast<kernel::LiteralOp>(op)) {
      assign(literal.getResult(), Tensor::literal(literal, literal.getPayload(), literal.getSparse(), root));
      continue;
    }
    StringRef name;
    Results outputs;
    json::Array codes;
    if (isa<source::TorchConstantOp, kernel::SpecializeOp>(op)) {
      name = "constant";
      outputs = {torchConstant(op.getResult(0).getType(), op.getAttrOfType<DictionaryAttr>("value"))};
    } else if (isa<kernel::MapOp>(op)) {
      if (auto rawOrigin = op.getAttr("tsp_struct.origin")) {
        auto origin = dyn_cast<StringAttr>(rawOrigin);
        if (!origin || origin.getValue().empty())
          throw Error("malformed tsp_struct.origin on tsp_struct.map");
        name = origin.getValue();
      } else {
        auto program = cast<kernel::MapOp>(op).getProgram();
        if (!program)
          throw Error("missing program on tsp_struct.map");
        auto steps = program.getAs<ArrayAttr>("steps");
        if (!steps || steps.empty())
          throw Error("missing or empty steps on tsp_struct.map");
        name = "fused_map";
      }
      outputs = {map(&op, inputs)};
    } else if (op.getName().getDialectNamespace() == "tsp_struct" && op.hasAttr("tsp_struct.origin")) {
      auto origin = op.getAttrOfType<StringAttr>("tsp_struct.origin");
      if (!origin || origin.getValue().empty())
        throw Error("malformed tsp_struct.origin on tsp_struct op");
      name = origin.getValue();
      outputs = steps(&op, inputs);
    } else if (auto loop = dyn_cast<kernel::IterateOp>(op)) {
      auto program = loop.getProgram();
      auto opAttr = program ? program.getAs<StringAttr>("operator") : StringAttr();
      if (!opAttr || opAttr.getValue().empty())
        throw Error("missing or malformed operator on tsp_struct.iterate");
      name = opAttr.getValue();
      outputs = iterate(&op, name, loop.getBindings(), inputs);
    } else if (auto composite = dyn_cast<kernel::ServingOp>(op)) {
      auto program = composite.getProgram();
      auto kernelAttr = program ? program.getAs<StringAttr>("kernel") : StringAttr();
      auto stagesAttr = program ? program.getAs<ArrayAttr>("stages") : ArrayAttr();
      auto attrsDict = program ? program.getAs<DictionaryAttr>("attributes") : DictionaryAttr();
      if (!kernelAttr || kernelAttr.getValue().empty() || !stagesAttr || !attrsDict)
        throw Error("missing or malformed program fields on serving op");
      name = kernelAttr.getValue();
      StageTrace stages{stagesAttr, &dispatch, index.nodes.at(&op), &policy, fault};
      outputs = {serving({name, attrsDict}, inputs, codes, stages)};
    } else if (auto group = dyn_cast<kernel::CollectiveOp>(op)) {
      auto request = group.getRequest();
      auto nameAttr = request ? request.getAs<StringAttr>("name") : StringAttr();
      if (!nameAttr || nameAttr.getValue().empty())
        throw Error("missing or malformed name on collective op");
      name = nameAttr.getValue();
      outputs = collective(request, inputs);
    } else if (auto contract = source::ServingCall::read(&op)) {
      name = contract->name;
      outputs = {serving(*contract, inputs, codes)};
    } else if (auto call = dyn_cast<func::CallOp>(op)) {
      auto target = module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (!target || target.isExternal())
        throw Error("missing local function");
      name = call.getCallee();
      outputs = run(target.front(), inputs);
    } else if (auto onnx = dyn_cast<source::OnnxOp>(op)) {
      name = onnx.getKind();
      outputs = apply(onnx, inputs);
    } else if (op.getName().getDialectNamespace() == "stablehlo") {
      name = op.getName().getStringRef();
      outputs = stable(op, inputs);
    } else if (auto communication = dyn_cast<source::CollectiveOp>(op)) {
      auto request = communication.getRequest();
      auto nameAttr = request ? request.getAs<StringAttr>("name") : StringAttr();
      if (!nameAttr || nameAttr.getValue().empty())
        throw Error("missing or malformed name on source collective op");
      name = nameAttr.getValue();
      outputs = collective(request, inputs);
    } else if (op.getName().getStringRef() == "arith.addf") {
      name = op.getName().getStringRef();
      outputs = {pointwise("Add", getElementTypeOrSelf(op.getResult(0)), inputs)};
    } else if (auto torch = dyn_cast<source::TorchOp>(op)) {
      name = torch.getTarget();
      outputs = iterate(&op, name, torch.getBindings(), inputs);
    } else {
      throw Error("missing IR observer for " + op.getName().getStringRef().str());
    }
    if (outputs.size() != op.getNumResults())
      throw Error("result count mismatch");
    if (events)
      events->finish(&op, index.nodes.at(&op), std::move(reads), inputs, outputs);
    for (auto [result, t] : llvm::zip(op.getResults(), outputs))
      assign(result, t);
    if (!op.hasAttr("tsp_struct.origin") && !isa<func::CallOp, kernel::MapOp>(op)) {
      dispatch.push_back(json::Object{{"node", index.nodes.at(&op)}, {"step", 0}, {"opcode", name},
                                      {"results", encode(outputs)}, {"provider", "mandatory"}, {"optional", false}});
    }
    json::Object observation{{"node", index.nodes.at(&op)}, {"op", name}, {"results", encode(outputs)}};
    if (!codes.empty())
      observation["codes"] = std::move(codes);
    trace.push_back(std::move(observation));
  }
  throw Error("block did not return");
}

json::Object Evaluator::observe(const json::Array &feeds) {
  auto program = ir::Program::read(module);
  auto graph = ir::GraphIndex::build(module);
  if (failed(program) || failed(graph) || program->level > ir::Level::Structured)
    throw Error("expected IR-0 or IR-1");
  index = std::move(*graph);
  auto entry = program->entry;
  if (entry.getNumArguments() != feeds.size())
    throw Error("incorrect number of inputs");
  SmallVector<ir::InputShape> shapes;
  Results args;
  for (auto [i, item] : llvm::enumerate(feeds)) {
    args.push_back(Tensor::decode(entry.getArgument(i).getType(), item));
    if (isa<ShapedType>(entry.getArgument(i).getType()))
      shapes.push_back({int64_t(i), args.back().shape});
  }
  auto specialized = ir::SemanticFacts::infer(module, index, shapes);
  if (failed(specialized))
    throw Error("invalid invocation shapes");
  facts = std::move(*specialized);
  if (program->level == ir::Level::Structured)
    events = std::make_shared<Events>(entry, args);
  auto output = run(entry.front(), args);
  json::Object observations{{"trace", std::move(trace)}, {"outputs", encode(output)}};
  if (!outfeed.empty())
    observations["outfeed"] = std::move(outfeed);
  if (!regionArguments.empty())
    observations["region_arguments"] = std::move(regionArguments);
  if (program->level == ir::Level::Structured) {
    observations["mode"] = policy.selected() ? "selected" : "mandatory";
    observations["level"] = int64_t(program->level);
    observations["dispatch"] = std::move(dispatch);
    if (auto lowering = module->getAttrOfType<DictionaryAttr>("tsp.lowering"))
      if (auto parent = lowering.getAs<StringAttr>("parent"))
        observations["parent"] = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(parent.getValue())),
                                             /*LowerCase=*/true);
    observations["events"] = events->take();
  }
  if (entry->hasAttr("tsp_source.inputs"))
    observations["state"] = state(entry, args, output);
  return observations;
}
} // namespace tspc::reference
