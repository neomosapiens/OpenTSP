#include "DeviceSelection.h"
#include "DeviceArithmetic.h"
#include "tspc/IR/ElementStorage.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Source/SourceOps.h"
#include "DeviceBlock.h"
#include "DeviceMap.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "DeviceParameters.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::ir {
VectorType deviceVector(OpBuilder &b, int64_t lanes, Type logical) {
  auto type = getElementTypeOrSelf(logical);
  if (auto q = dyn_cast<quant::QuantizedType>(type))
    type = q.getStorageType();
  if (isa<source::StringType>(type))
    return VectorType::get({lanes}, b.getI32Type());
  return VectorType::get({lanes}, encodedElement(type) ? b.getI32Type() : type);
}

void DeviceBlock::bind(Value v, const DeviceTensor &tensor) {
  auto &info = shapes[index.ids.at(v)];
  // Preserve the largest instantiated lexical window in the layout
  // witness. Uses resolve through the current occurrence, never this max.
  info.capacity = std::max(info.capacity, tensor.capacity);
  bound[v] = tensor;
  for (const auto *values : {&tensor.low, &tensor.high})
    for (Value value : *values)
      if (Operation *def = value ? value.getDefiningOp() : nullptr)
        sourceResults.insert(def);
  if (info.integers)
    bound[v].integers = info.integers;
  if (newStorage.contains(v)) {
    bound[v].storage.clear();
    bound[v].dynamicPerm.clear();
  }
  if (info.checkGuard && info.integers &&
      static_cast<int64_t>(info.integers.size()) - 1 == tensor.capacity &&
      !tensor.high.empty()) {
    Location loc = v.getLoc();
    DeviceWords words(device.b, loc, device.lanes);
    Value one = words.constant(1);
    auto i32Vec = VectorType::get({device.lanes}, device.b.getI32Type());
    for (int64_t start = 0; start < tensor.capacity; start += device.lanes) {
      size_t chunk = static_cast<size_t>(start / device.lanes);
      if (chunk >= tensor.low.size() || chunk >= tensor.high.size())
        break;
      int64_t width = std::min<int64_t>(device.lanes, tensor.capacity - start);
      SmallVector<int32_t> lo(device.lanes, 0), hi(device.lanes, 0);
      for (int64_t j = 0; j < width; ++j) {
        int64_t val = info.integers[start + j + 1];
        lo[j] = static_cast<int32_t>(val);
        hi[j] = static_cast<int32_t>(static_cast<uint64_t>(val) >> 32);
      }
      DeviceValue expected(
          arith::ConstantOp::create(
              device.b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(lo))),
          arith::ConstantOp::create(
              device.b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(hi))));
      DeviceValue actual(tensor.low[chunk], tensor.high[chunk]);
      Value same = words.equal(actual, expected);
      Value mismatch = arith::SubIOp::create(device.b, loc, one, same);
      device.status.include(device.b, loc, mismatch, width, 2);
    }
  }
}

Lowered DeviceBlock::apply(Operation *op, ArrayRef<DeviceTensor> inputs) {
  return isa<kernel::BranchOp>(op)      ? branch(op, inputs)
                  : isa<kernel::LoopOp>(op)      ? loop(op, inputs)
                  : isa<kernel::ScanOp>(op)      ? scan(op, inputs)
                  : isa<kernel::SequenceMapOp>(op) ? sequenceMap(op, inputs)
                  : isa<kernel::AttentionOp>(op) ? attention(op, inputs)
                    : isa<kernel::RecurrenceOp>(op) ? recurrence(op, inputs)
                    : isa<kernel::TransformOp>(op)  ? transform(op, inputs)
                    : isa<kernel::TextOp>(op)       ? text(op, inputs)
                    : isa<kernel::GradientOp>(op)   ? gradient(op, inputs)
                    : isa<kernel::EstimatorOp>(op)  ? estimator(op, inputs)
                    : isa<kernel::SpecializeOp>(op) ? torchSpecialize(op)
                    : isa<kernel::IterateOp>(op)    ? torchIterate(op, inputs)
                    : isa<kernel::CollectiveOp>(op) ? collective(op, inputs)
                    : (isa<kernel::RandomOp>(op) ||
                       op->getName().getStringRef() == "stablehlo.rng" ||
                       op->getName().getStringRef() == "stablehlo.rng_bit_generator")
                                                    ? random(op, inputs)
                    : (op->getName().getDialectNamespace() == "stablehlo" || isa<func::CallOp>(op))
                                                    ? stableHlo(op, inputs)
                                                    : leaf(op, inputs);
}

Lowered DeviceBlock::run(Block &block, ArrayRef<DeviceTensor> arguments, Value condition) {
  if (arguments.size() != block.getNumArguments() || block.empty())
    return block.getParentOp()->emitOpError("unbound physical body arguments");
  Value parent = device.status.enabled;
  if (condition && parent)
    condition = arith::MulIOp::create(b, block.getParentOp()->getLoc(), condition, parent);
  device.status.enabled = condition ? condition : parent;
  struct ControlScope {
    int &depth;
    bool active;
    ControlScope(int &d, bool a) : depth(d), active(a) {
      if (active)
        ++depth;
    }
    ~ControlScope() {
      if (active)
        --depth;
    }
  } scope(controlDepth, bool(condition));
  for (auto [value, argument] : llvm::zip_equal(block.getArguments(), arguments))
    bind(value, argument);
  llvm::DenseSet<Operation *> deadOps;
  auto isSkippablePure = [&](Operation &op) -> bool {
    if (op.getNumResults() != 1 || op.getNumRegions() != 0 || op.hasTrait<OpTrait::IsTerminator>())
      return false;
    if (accesses.contains(&op))
      return false;
    Value res = op.getResult(0);
    auto idIt = index.ids.find(res);
    if (idIt == index.ids.end() || shapes[idIt->second].checkGuard)
      return false;
    if (isa<kernel::LiteralOp>(op) || op.getName().getStringRef() == "stablehlo.constant")
      return true;
    if (isa<kernel::MapOp>(op)) {
      auto staticTensor = [](Type t) {
        auto rt = dyn_cast<RankedTensorType>(t);
        return rt && rt.hasStaticShape() && !isa<source::StringType>(rt.getElementType());
      };
      return staticTensor(res.getType()) && llvm::all_of(op.getOperandTypes(), staticTensor);
    }
    return false;
  };
  for (Operation &op : llvm::reverse(block)) {
    if (isSkippablePure(op) &&
        llvm::all_of(op.getResult(0).getUsers(), [&](Operation *u) { return deadOps.contains(u); }))
      deadOps.insert(&op);
  }
  for (Operation &op : block) {
    if (deadOps.contains(&op))
      continue;
    if (onBeginOp)
      activeChip = onBeginOp(&op);
    if (opSharding.contains(&op)) {
      auto result = lowerSharded(&op);
      if (failed(result))
        return failure();
      if (result->size() != op.getNumResults())
        return op.emitOpError("missing or unexpected sharded physical result");
      for (auto [v, tensor] : llvm::zip_equal(op.getResults(), *result)) {
        if (shardedBound.contains(v) && tensor.low.empty() && !tensor.aggregate) {
          const auto &sb = shardedBound.at(v);
          for (const auto &sh : sb.shards) {
            auto expected = deviceVector(b, lanes, sh.logical);
            int64_t count = sh.capacity / lanes + (sh.capacity % lanes != 0);
            if (sh.capacity < 0 || int64_t(sh.low.size()) != count ||
                llvm::any_of(sh.low, [&](Value lv) { return !lv || lv.getType() != expected; }))
              return op.emitOpError("invalid sharded vector result binding");
          }
          shapes[index.ids.at(v)].capacity = std::max(shapes[index.ids.at(v)].capacity, sb.fullCapacity());
          bound[v] = tensor;
          continue;
        }
        auto expected = deviceVector(b, lanes, tensor.logical);
        int64_t count = tensor.capacity / lanes + (tensor.capacity % lanes != 0);
        if (tensor.capacity < 0 || int64_t(tensor.low.size()) != count || !tensor.high.empty() ||
            llvm::any_of(tensor.low, [&](Value lv) { return !lv || lv.getType() != expected; }))
          return op.emitOpError("invalid vector result binding");
        bind(v, tensor);
      }
      continue;
    }
    DeviceResults inputs;
    bool isRetOp = isa<func::ReturnOp>(op);
    for (auto [slot, operand] : llvm::enumerate(op.getOperands())) {
      if (isRetOp && slot < distOutputChips.size() && setActiveChip) {
        setActiveChip(distOutputChips[slot], false);
        activeChip = distOutputChips[slot];
      }
      auto sbIt = shardedBound.find(operand);
      if (sbIt != shardedBound.end()) {
        inputs.push_back(materializeSharded(op.getLoc(), operand));
        continue;
      }
      auto it = bound.find(operand);
      if (it == bound.end())
        return op.emitOpError("unbound physical operand");
      inputs.push_back(it->second);
    }
    if (failed(readState(&op, inputs)))
      return failure();
    if (op.hasTrait<OpTrait::IsTerminator>()) {
      if (failed(writeState(&op, inputs, {})))
        return failure();
      device.status.enabled = parent;
      return inputs;
    }
    auto result = needsVariants(&op, inputs) ? variants(&op, inputs) : apply(&op, inputs);
    if (failed(result))
      return failure();
    if (result->size() != op.getNumResults())
      return op.emitOpError("missing or unexpected physical result");
    boundExtents(&op, inputs, *result);
    boundValues(&op, inputs, *result);
    if (failed(writeState(&op, inputs, *result)))
      return failure();
    for (auto [v, tensor] : llvm::zip_equal(op.getResults(), *result)) {
      if (tensor.aggregate) {
        if (!tensor.aggregate->count.high ||
            (!compatibleContainerType(tensor.logical, v.getType()) && !isa<TupleType>(v.getType())))
          return op.emitOpError("inconsistent device container descriptor");
        bind(v, tensor);
        continue;
      }
      auto elem = getElementTypeOrSelf(tensor.logical);
      if (auto q = dyn_cast<quant::QuantizedType>(elem))
        elem = q.getStorageType();
      if (isa<NoneType>(elem)) {
        if (tensor.capacity != 0 || !tensor.low.empty() || !tensor.high.empty())
          return op.emitOpError("invalid none result binding");
        bind(v, tensor);
        continue;
      }
      if (isa<source::StringType>(elem)) {
        int64_t strCap = tensor.stringCapacity;
        if (tensor.capacity < 0 || strCap < 1 || (tensor.capacity > 0 && strCap > INT64_MAX / tensor.capacity))
          return op.emitOpError("invalid string vector result binding");
        int64_t totalBytes = tensor.capacity * strCap;
        int64_t byteCount = totalBytes / lanes + (totalBytes % lanes != 0);
        int64_t lenCount = tensor.capacity / lanes + (tensor.capacity % lanes != 0);
        auto i32Vec = VectorType::get({lanes}, b.getI32Type());
        if (int64_t(tensor.low.size()) != byteCount || !tensor.high.empty() ||
            int64_t(tensor.stringLengths.size()) != lenCount ||
            llvm::any_of(tensor.low, [&](Value w) { return !w || w.getType() != i32Vec; }) ||
            llvm::any_of(tensor.stringLengths, [&](Value w) { return !w || w.getType() != i32Vec; }))
          return op.emitOpError("invalid string vector result binding");
        bind(v, tensor);
        continue;
      }
      auto expected = deviceVector(b, lanes, tensor.logical);
      int64_t count = tensor.capacity / lanes + (tensor.capacity % lanes != 0);
      int64_t high = elem.isInteger(64) || elem.isF64() ? count : 0;
      if (tensor.capacity < 0 || int64_t(tensor.low.size()) != count || int64_t(tensor.high.size()) != high ||
          llvm::any_of(tensor.low, [&](Value v) { return !v || v.getType() != expected; }) ||
          llvm::any_of(tensor.high, [&](Value v) { return !v || v.getType() != expected; }))
        return op.emitOpError("invalid vector result binding");
      bind(v, tensor);
    }
  }
  return block.getParentOp()->emitOpError("missing physical body terminator");
}

FailureOr<DeviceShape> DeviceBlock::resultShape(Operation *op, Value v, ArrayRef<DeviceTensor> inputs) {
  auto result = shapes[index.ids.at(v)];
  auto code = singleStep(op);
  // Unary shape-preserving MapOp on an unranked input with a proved finite rank envelope.
  if (isa<kernel::MapOp>(op) && inputs.size() == 1 &&
      isa<UnrankedTensorType>(inputs.front().logical) && inputs.front().rank.high &&
      isa<UnrankedTensorType>(result.type)) {
    result.capacity = inputs.front().capacity;
    return result;
  }
  auto type = dyn_cast<RankedTensorType>(result.type);
  if (!type || type.hasStaticShape())
    return result;
  if (isa<kernel::GenerateOp>(op) && code == "extents" && inputs.size() == 1 &&
      isa<UnrankedTensorType>(inputs.front().logical) && inputs.front().rank.high) {
    result.capacity = int64_t(inputs.front().dimensions.size());
    result.type = RankedTensorType::get({ShapedType::kDynamic}, type.getElementType());
    return result;
  }
  if ((isa<kernel::ReindexOp>(op) && code == "linear") || (isa<kernel::IndexedOp>(op) && code == "rank_pair")) {
    result.capacity = inputs.front().capacity;
  } else if (isa<kernel::FoldOp>(op)) {
    auto source = dyn_cast<RankedTensorType>(inputs.front().logical);
    if (!source || !source.hasStaticShape())
      return op->emitOpError("unresolved reduction input bounds");
    // Reducing a zero extent can still return a nonempty tensor.
    result.capacity = 1;
    for (int64_t d : source.getShape()) {
      if (d && result.capacity > INT64_MAX / d)
        return op->emitOpError("reduction output capacity overflow");
      result.capacity *= std::max<int64_t>(1, d);
    }
  } else if (isa<kernel::IndexedOp>(op) && code == "compact_coordinates") {
    int64_t rank = cast<RankedTensorType>(inputs.front().logical).getRank();
    if (rank && inputs.front().capacity > INT64_MAX / rank)
      return op->emitOpError("coordinate capacity overflow");
    result.capacity = rank * inputs.front().capacity;
  } else if (isa<kernel::GenerateOp>(op) && (code == "rounded_recurrence" || code == "splat")) {
    if (int64_t capacity = requestedCapacity(op, inputs); capacity >= 0)
      result.capacity = capacity;
    if (result.capacity < 0)
      return op->emitOpError("unresolved sequence capacity for runtime recurrence");
  } else if (isa<kernel::MapOp>(op)) {
    SmallVector<DeviceShape> sources;
    for (auto &c : inputs)
      sources.push_back({c.logical, c.capacity});
    auto capacity = broadcastCapacity(op, type, sources);
    if (failed(capacity))
      return failure();
    result.capacity = std::min(*capacity, broadcastBound(op, type.getRank(), inputs).capacity);
  } else if (isa<kernel::ReindexOp>(op) && code == "segment" && !inputs.empty()) {
    int64_t axis = DeviceParameters(op).integer("axis", 0);
    if (axis < 0)
      axis += type.getRank();
    if (axis < 0 || axis >= type.getRank())
      return op->emitOpError("invalid concatenation axis");
    auto first = cast<RankedTensorType>(inputs.front().logical);
    if (!first.hasStaticShape() || first.getRank() != type.getRank())
      return op->emitOpError("unresolved concatenation input");
    SmallVector<int64_t> dims(first.getShape());
    result.capacity = dims[axis] = 0;
    for (const auto &input : inputs) {
      auto t = cast<RankedTensorType>(input.logical);
      if (t.getRank() != type.getRank() || !t.hasStaticShape() || t.getDimSize(axis) > INT64_MAX - dims[axis] ||
          input.capacity > INT64_MAX - result.capacity)
        return op->emitOpError("unresolved or oversized concatenation input");
      result.capacity += input.capacity;
      dims[axis] += t.getDimSize(axis);
    }
    result.type = RankedTensorType::get(dims, type.getElementType());
  } else if (isa<kernel::RandomOp>(op) &&
             (code == "threshold_uniform" || code == "mask_and_scale" ||
              code == "shape_uniform" || code == "shape_gaussian")) {
    result.capacity = inputs.front().capacity;
    if (auto inType = dyn_cast<RankedTensorType>(inputs.front().logical))
      result.type = RankedTensorType::get(inType.getShape(), type.getElementType());
  } else {
    return op->emitOpError("variable extent requires an IR-3 shape strategy");
  }
  return result;
}

Lowered DeviceBlock::leaf(Operation *op, ArrayRef<DeviceTensor> inputs) {
  if (isa<kernel::ContainerOp>(op))
    return container(op, inputs);
  if (llvm::any_of(inputs, [](const auto &x) { return bool(x.aggregate); }))
    return op->emitOpError("missing device traversal for aggregate operand");
  auto unranked = [](Type t) { return isa<UnrankedTensorType>(t); };
  const bool unrankedShapeQuery =
      isa<kernel::GenerateOp>(op) &&
      (singleStep(op) == "extents" || singleStep(op) == "element_count") &&
      inputs.size() == 1 && unranked(inputs.front().logical) && inputs.front().rank.high &&
      llvm::none_of(op->getResults(), [&](Value v) { return unranked(shapes[index.ids.at(v)].type); });
  const bool unrankedUnaryMap =
      isa<kernel::MapOp>(op) && op->getNumResults() == 1 && inputs.size() == 1 &&
      unranked(inputs.front().logical) && inputs.front().rank.high &&
      unranked(shapes[index.ids.at(op->getResult(0))].type) &&
      !isa<source::StringType>(getElementTypeOrSelf(inputs.front().logical)) &&
      !isa<source::StringType>(getElementTypeOrSelf(shapes[index.ids.at(op->getResult(0))].type));
  const bool unrankedReshapeToRanked =
      isa<kernel::ReindexOp>(op) && singleStep(op) == "linear" && op->getNumResults() == 1 &&
      inputs.size() == 2 && unranked(inputs[0].logical) && inputs[0].rank.high &&
      !unranked(inputs[1].logical) &&
      !unranked(shapes[index.ids.at(op->getResult(0))].type);
  if (!unrankedShapeQuery && !unrankedUnaryMap && !unrankedReshapeToRanked &&
      (llvm::any_of(inputs, [&](const auto &v) { return unranked(v.logical); }) ||
       llvm::any_of(op->getResults(), [&](Value v) { return unranked(shapes[index.ids.at(v)].type); })))
    return op->emitOpError("has a value whose shape depends on input data and has no declared bound: "
                           "declare its shape in value_info, or make the shape operand a constant");
  if (isa<kernel::ReindexOp>(op) && singleStep(op) != "linear") {
    auto dynamic = [](Type t) { return !cast<RankedTensorType>(t).hasStaticShape(); };
    // A region-wide result type can vary between loop iterations. When
    // all current segments are static, resultShape derives this occurrence
    // exactly. A live dimension on any operand still requires a guard.
    bool live = llvm::any_of(inputs, [&](const auto &v) { return dynamic(v.logical); });
    if (live || (singleStep(op) != "segment" &&
                 llvm::any_of(op->getResults(), [&](Value v) { return dynamic(shapes[index.ids.at(v)].type); })))
      return projectRuntime(op, inputs);
  }
  if (isa<kernel::IndexedOp>(op) && (singleStep(op) == "compact_true" || singleStep(op) == "deduplicate")) {
    SmallVector<DeviceShape> outputs;
    for (auto v : op->getResults())
      outputs.push_back(shapes[index.ids.at(v)]);
    return selectRows(device, op, inputs, outputs);
  }
  if (isa<kernel::IndexedOp>(op) && singleStep(op) == "filter_overlaps") {
    SmallVector<DeviceShape> outputs;
    for (auto v : op->getResults())
      outputs.push_back(shapes[index.ids.at(v)]);
    return filterOverlaps(device, op, inputs, outputs);
  }
  bool ranking = isa<kernel::IndexedOp>(op) && singleStep(op) == "rank_pair";
  bool loss = isa<kernel::FoldOp>(op) &&
              (singleStep(op) == "indexed_log_loss" || singleStep(op) == "normalized_log_loss");
  bool multiple = isa<kernel::ReindexOp, kernel::WindowOp, kernel::QuantizeOp, kernel::NormalizeOp>(op);
  if (!op->getNumResults() || (op->getNumResults() != 1 && !multiple && !ranking && !loss) || op->getNumRegions())
    return op->emitOpError("requires an additional tile strategy");
  SmallVector<DeviceShape> results;
  for (auto v : op->getResults()) {
    auto shape = resultShape(op, v, inputs);
    if (failed(shape))
      return failure();
    if (shape->capacity < 0 || shape->capacity / lanes >= INT_MAX)
      return op->emitOpError("unresolved or oversized result storage");
    results.push_back(*shape);
  }
  SmallVector<DeviceValue> vectors, dims;
  auto first = results.front();
  if (!unrankedUnaryMap && !isa<RankedTensorType, VectorType, IntegerType, FloatType>(first.type))
    return op->emitOpError("unresolved device result type");
  if (isa<kernel::LiteralOp>(op) || (isa<kernel::GenerateOp>(op) && singleStep(op) == "literal")) {
    if (isa<source::StringType>(getElementTypeOrSelf(first.type)))
      return stringLiteral(op, first);
  }
  if (isa<kernel::MapOp>(op) &&
      (isa<source::StringType>(getElementTypeOrSelf(first.type)) ||
       llvm::any_of(inputs, [](const auto &c) { return isa<source::StringType>(getElementTypeOrSelf(c.logical)); })))
    return stringMap(op, inputs, first);
  auto type = deviceVector(b, lanes, first.type);
  auto emit = [&]() -> LogicalResult {
    if (isa<kernel::LiteralOp>(op) || (isa<kernel::GenerateOp>(op) && singleStep(op) == "literal") ||
        op->getName().getStringRef() == "stablehlo.constant")
      return emitLiteral(b, op, lanes, vectors);
    if ((isa<kernel::GenerateOp>(op) && singleStep(op) == "diagonal_indicator") ||
        (isa<kernel::ReindexOp>(op) && singleStep(op) == "triangular_mask"))
      return device.diagonal(op, inputs, first, vectors);
    if (isa<kernel::NormalizeOp>(op))
      return device.emitNormalization(op, inputs, results, vectors);
    if (isa<kernel::QuantizeOp>(op))
      return device.quantize(op, inputs, results, vectors);
    if (ranking)
      return device.rank(op, inputs, results, vectors, dims);
    if (isa<kernel::ReindexOp>(op)) {
      if (singleStep(op) == "linear" && results.size() == 1)
        return device.reshape(op, inputs, first, vectors, dims);
      return device.project(op, inputs, results, vectors);
    }
    if (loss)
      return device.loss(op, inputs, results, vectors);
    if (isa<kernel::FoldOp>(op))
      return device.fold(op, inputs, first, vectors, dims);
    if (isa<kernel::WindowOp>(op))
      return device.window(op, inputs, results, vectors);
    if (isa<kernel::ContractOp>(op))
      return device.contract(op, inputs, first, vectors);
    if (isa<kernel::GenerateOp>(op)) {
      if (singleStep(op) == "splat")
        return device.splat(op, inputs, first, vectors, dims);
      if (singleStep(op) == "rounded_recurrence")
        return device.range(op, inputs, first, vectors, dims);
      return device.generate(op, inputs, first, vectors, &dims);
    }
    if (isa<kernel::IndexedOp>(op)) {
      if (singleStep(op) == "compact_coordinates")
        return device.compact(op, inputs, first, vectors, dims);
      return device.lookup(op, inputs, first, vectors);
    }
    if (auto serving = dyn_cast<kernel::ServingOp>(op)) {
      auto name = serving.getProgram().getAs<StringAttr>("kernel");
      if (name == "paged_attention" || name == "paged_attention_masked" || name == "attn_pool_sink" ||
          name == "dual_attn_pool_sink")
        return device.attention(op, inputs, first, vectors);
      if (name == "moe_ffn")
        return device.experts(op, inputs, first, vectors);
      if (name == "quantized_linear" || name == "quantized_linear_dynamic" || name == "quantized_linear_groupwise")
        return device.quantized(op, inputs, first, vectors);
      if (name == "topk_mask" || name == "vocab_argmax")
        return device.selectRows(op, inputs.front(), first, vectors);
      if (name == "rope" || name == "rope_partial" || name == "rope_interleaved")
        return device.rotary(op, inputs, first, vectors);
      if (name == "state_read" || name == "read_rows" || name == "state_write" || name == "kv_write")
        return device.lookup(op, inputs, first, vectors);
    }
    if (isa<kernel::MapOp>(op)) {
      if (unrankedUnaryMap) {
        for (size_t i = 0; i < inputs.front().low.size(); ++i) {
          auto value = emitPointwise(b, op, {inputs.front().at(i)}, type);
          if (failed(value))
            return failure();
          vectors.push_back(*value);
        }
        return success();
      }
      auto isDynamic = [](Type t) {
        if (auto rt = dyn_cast<RankedTensorType>(t))
          return !rt.hasStaticShape();
        return !isa<VectorType, IntegerType, FloatType>(t);
      };
      if (isDynamic(first.type) ||
          llvm::any_of(inputs, [&](const auto &c) { return isDynamic(c.logical); }))
        return device.dynamicMap(op, inputs, first, type, vectors, dims);
    }
    for (int64_t start = 0; start < first.capacity; start += lanes) {
      SmallVector<DeviceValue> operands;
      for (auto [slot, column] : llvm::enumerate(inputs)) {
        if (slot == 1 && isa<kernel::MapOp>(op) &&
            cast<kernel::MapOp>(op).getProgram().getAs<StringAttr>("projection") == "value-only") {
          operands.emplace_back();
          continue;
        }
        auto project = [&](ArrayRef<Value> values) {
          return device.moves.project(op, slot, values, column.logical, first.type, start,
                                      std::min(lanes, first.capacity - start));
        };
        auto low = project(column.low);
        if (failed(low))
          return failure();
        DeviceValue operand(*low);
        if (!column.high.empty()) {
          auto high = project(column.high);
          if (failed(high))
            return failure();
          operand.high = *high;
        }
        operands.push_back(operand);
      }
      auto value = emitPointwise(b, op, operands, type);
      if (failed(value))
        return failure();
      vectors.push_back(*value);
    }
    return success();
  };
  if (failed(emit()))
    return failure();
  if (unrankedShapeQuery && singleStep(op) == "extents" && dims.empty())
    dims = {inputs.front().rank};
  DeviceResults columns;
  size_t offset = 0;
  for (auto shape : results) {
    auto &column = columns.emplace_back();
    column.logical = shape.type;
    column.capacity = shape.capacity;
    column.dimensions.assign(dims.begin(), dims.end());
    if (unrankedUnaryMap) {
      // Preserve the exact finite rank envelope across unary shape-preserving ops.
      column.rank = inputs.front().rank;
      column.dimensions = inputs.front().dimensions;
      column.dimBounds = inputs.front().dimBounds;
    }
    if (unrankedShapeQuery && singleStep(op) == "extents")
      column.dimBounds.push_back({0, int64_t(inputs.front().dimensions.size())});
    for (int64_t start = 0; start < shape.capacity; start += lanes) {
      if (offset >= vectors.size())
        return op->emitOpError("missing output window");
      column.append(vectors[offset++]);
    }
  }
  if (offset != vectors.size())
    return op->emitOpError("unexpected output window");
  return columns;
}

DeviceTensor DeviceBlock::sliceMatrix(Location loc, const DeviceTensor &src, int64_t row, int64_t rows, int64_t col,
                                      int64_t cols) {
  auto type = cast<RankedTensorType>(src.logical);
  const int64_t width = type.getRank() ? type.getDimSize(type.getRank() - 1) : 1;
  DeviceTensor out;
  out.logical = RankedTensorType::get({rows, cols}, type.getElementType());
  out.capacity = rows * cols;
  // Preserve exact dense floating-point constant provenance across matrix slices so downstream
  // matrixUnitSums recognizes column-cut constant weights identically to uncut constants.
  if (src.high.empty() && src.storage.empty() && !src.low.empty() &&
      isa<FloatType>(type.getElementType()) && src.low.size() * size_t(lanes) >= size_t(src.capacity)) {
    SmallVector<llvm::APFloat> srcVals;
    srcVals.reserve(src.low.size() * size_t(lanes));
    bool allConstFP = true;
    for (Value v : src.low) {
      auto c = v.getDefiningOp<arith::ConstantOp>();
      auto dense = c ? dyn_cast<DenseFPElementsAttr>(c.getValue()) : DenseFPElementsAttr();
      if (!dense || dense.getNumElements() != lanes || dense.getElementType() != type.getElementType()) {
        allConstFP = false;
        break;
      }
      for (llvm::APFloat f : dense.getValues<llvm::APFloat>())
        srcVals.push_back(f);
    }
    if (allConstFP) {
      auto vecTy = VectorType::get({lanes}, type.getElementType());
      llvm::APFloat zero =
          llvm::APFloat::getZero(cast<FloatType>(type.getElementType()).getFloatSemantics(), /*Negative=*/false);
      for (int64_t start = 0; start < out.capacity; start += lanes) {
        SmallVector<llvm::APFloat> sliceVals;
        sliceVals.reserve(size_t(lanes));
        for (int64_t i = start; i < std::min(start + lanes, out.capacity); ++i) {
          const int64_t srcIdx = (row + i / cols) * width + col + i % cols;
          sliceVals.push_back(srcVals[size_t(srcIdx)]);
        }
        while (int64_t(sliceVals.size()) < lanes)
          sliceVals.push_back(zero);
        auto attr = DenseElementsAttr::get(vecTy, ArrayRef<llvm::APFloat>(sliceVals));
        out.append(DeviceValue(arith::ConstantOp::create(device.b, loc, attr)));
      }
      return out;
    }
  }
  for (int64_t start = 0; start < out.capacity; start += lanes) {
    SmallVector<std::pair<int64_t, int64_t>> refs;
    for (int64_t i = start; i < std::min(start + lanes, out.capacity); ++i)
      refs.emplace_back(0, (row + i / cols) * width + col + i % cols);
    out.append(device.assemble(loc, {src}, refs));
  }
  return out;
}

DeviceTensor DeviceBlock::materializeSharded(Location loc, Value v) {
  const auto &st = shardedBound.at(v);
  // For every global row or column, its piece and its position in that piece.
  const auto locate = [](ArrayRef<int64_t> pieces) {
    SmallVector<std::pair<int64_t, int64_t>> at;
    for (auto [piece, count] : llvm::enumerate(pieces))
      for (int64_t i = 0; i < count; ++i)
        at.emplace_back(int64_t(piece), i);
    return at;
  };
  const auto rowAt = locate(st.rows), colAt = locate(st.cols);
  const int64_t width = int64_t(colAt.size());
  DeviceTensor out;
  out.logical = st.fullType;
  out.capacity = st.fullCapacity();
  for (int64_t start = 0; start < out.capacity; start += lanes) {
    SmallVector<std::pair<int64_t, int64_t>> refs;
    for (int64_t i = start; i < std::min(start + lanes, out.capacity); ++i) {
      auto [pieceRow, row] = rowAt[i / width];
      auto [pieceCol, col] = colAt[i % width];
      refs.emplace_back(pieceRow * int64_t(st.cols.size()) + pieceCol, row * st.cols[pieceCol] + col);
    }
    out.append(device.assemble(loc, st.shards, refs));
  }
  return out;
}

Lowered DeviceBlock::lowerSharded(Operation *op) {
  const OpShardingPlan &plan = opSharding.at(op);
  Location loc = op->getLoc();
  Value result = op->getResult(0);
  auto type = cast<RankedTensorType>(result.getType());
  Type element = type.getElementType();
  const int64_t rowPieces = int64_t(plan.rows.size()), colPieces = int64_t(plan.cols.size());

  // An operand cut the same way is used piece by piece. Any other cut operand is put together first, once.
  const auto cutAs = [&](Value v, ArrayRef<int64_t> rows, ArrayRef<int64_t> cols) -> const ShardedDeviceTensor * {
    auto it = shardedBound.find(v);
    return it != shardedBound.end() && ArrayRef<int64_t>(it->second.rows) == rows &&
                   ArrayRef<int64_t>(it->second.cols) == cols
               ? &it->second
               : nullptr;
  };
  const auto whole = [&](Value v) { return shardedBound.contains(v) ? materializeSharded(loc, v) : bound.at(v); };
  const auto onChip = [&](int64_t piece) {
    activeChip = plan.physChips[size_t(piece)];
    if (setActiveChip)
      setActiveChip(activeChip, plan.pinned);
  };
  ShardedDeviceTensor cut{type, plan.rows, plan.cols, {}};

  if (isa<kernel::ContractOp>(op)) {
    Value lhs = op->getOperand(0), rhs = op->getOperand(1);
    const int64_t inner = cast<RankedTensorType>(rhs.getType()).getDimSize(0), width = type.getDimSize(1);
    const auto multiply = [&](const DeviceTensor &a, const DeviceTensor &b, int64_t rows, int64_t cols,
                              DeviceTensor &out, bool finishResult = true) -> LogicalResult {
      out.logical = RankedTensorType::get({rows, cols}, element);
      out.capacity = rows * cols;
      SmallVector<DeviceValue> vectors;
      DeviceShape shape{out.logical, out.capacity, {}, -1, false, false};
      if (failed(device.contractMatrix(op, {a, b}, nullptr, 1.0, 1.0, shape, vectors,
                                       /*transposed=*/false, finishResult)))
        return failure();
      for (const DeviceValue &v : vectors)
        out.append(v);
      return success();
    };

    if (plan.terms == 1) {
      const ShardedDeviceTensor *pieces = cutAs(lhs, plan.rows, {inner});
      DeviceTensor left = pieces ? DeviceTensor() : whole(lhs);
      DeviceTensor right = whole(rhs);
      int64_t row = 0;
      for (int64_t i = 0; i < rowPieces; row += plan.rows[i++]) {
        int64_t col = 0;
        for (int64_t j = 0; j < colPieces; col += plan.cols[j++]) {
          onChip(i * colPieces + j);
          DeviceTensor a = pieces           ? pieces->shards[size_t(i)]
                           : rowPieces == 1 ? left
                                            : sliceMatrix(loc, left, row, plan.rows[i], 0, inner);
          DeviceTensor b = colPieces == 1 ? right : sliceMatrix(loc, right, 0, inner, col, plan.cols[j]);
          if (failed(multiply(a, b, plan.rows[i], plan.cols[j], cut.shards.emplace_back())))
            return failure();
        }
      }
    } else {
      auto it = shardedBound.find(lhs);
      if (it == shardedBound.end() || it->second.rows != plan.rows || int64_t(it->second.cols.size()) != plan.terms)
        return op->emitOpError("partial products need a first factor with the same cut");
      const ShardedDeviceTensor &left = it->second;
      auto reductions = opCollectives.find(op);
      if (reductions == opCollectives.end() || int64_t(reductions->second.size()) != rowPieces)
        return op->emitOpError("partial sharded op missing synthesized collective");
      DeviceTensor right = whole(rhs);
      // Keep narrowed-float (F16/BF16) tensor-parallel partial sums in F32 across the all_reduce so internal
      // partial boundaries do not introduce extra rounding or overflow; narrow once at the reduced result.
      const bool widePartial = element.isF16() || element.isBF16();
      DeviceArithmetic math(b, loc, lanes, element);
      Type partialVec = widePartial ? VectorType::get({lanes}, b.getF32Type()) : deviceVector(b, lanes, element);
      auto isDenseConstFactor = [&](const DeviceTensor &factor) {
        if (!factor.high.empty() || !factor.storage.empty() || factor.low.empty())
          return false;
        return llvm::all_of(factor.low, [&](Value v) {
          auto c = v.getDefiningOp<arith::ConstantOp>();
          auto dense = c ? dyn_cast<DenseFPElementsAttr>(c.getValue()) : DenseFPElementsAttr();
          return dense && dense.getNumElements() == lanes;
        });
      };
      bool cutInsideMxmBlock = false;
      {
        int64_t off = 0;
        for (int64_t k = 0; k + 1 < plan.terms; ++k) {
          off += left.cols[size_t(k)];
          if (off % lanes != 0) {
            cutInsideMxmBlock = true;
            break;
          }
        }
      }
      const bool gatherForMxmBlock =
          element.isF16() && cutInsideMxmBlock && plan.terms >= 2 && sched::hasActiveTarget() &&
          sched::geometry().BlockRows > 0 && sched::geometry().BlockCols == lanes && isDenseConstFactor(right);
      for (int64_t i = 0; i < rowPieces; ++i) {
        const OpCollectivePlan &reduce = reductions->second[size_t(i)];
        StringAttr algo = (!reduce.algo.empty() && reduce.algo != "auto") ? b.getStringAttr(reduce.algo) : StringAttr();
        bool shardsPlain = gatherForMxmBlock && reduce.kind == "add" && reduce.tree == "balanced";
        if (shardsPlain) {
          for (int64_t k = 0; k < plan.terms; ++k) {
            const DeviceTensor &sh = left.shards[size_t(i * plan.terms + k)];
            if (!sh.high.empty() || !sh.storage.empty() || sh.low.empty()) {
              shardsPlain = false;
              break;
            }
          }
        }
        if (shardsPlain) {
          // Keep indivisible F16 constant-weight MXM blocks intact: each rank promotes its own
          // disjoint activation shard exactly to F32 inside full-sized vectors padded with -0.0f
          // (exact additive identity for both +0.0 and -0.0), exchanges via a typed F32 all_reduce,
          // narrows once back to F16, and executes the uncut matrixUnitSums contraction on owner 0.
          const int64_t fullCap = plan.rows[i] * inner;
          const int64_t nFullVec = (fullCap + lanes - 1) / lanes;
          auto f32VecType = VectorType::get({lanes}, b.getF32Type());
          auto i1VecType = VectorType::get({lanes}, b.getI1Type());
          auto negZeroAttr = DenseElementsAttr::get(
              f32VecType, llvm::APFloat::getZero(llvm::APFloat::IEEEsingle(), /*Negative=*/true));
          SmallVector<Value> flatIn;
          flatIn.reserve(size_t(plan.terms) * size_t(nFullVec));
          int64_t colOff = 0;
          for (int64_t k = 0; k < plan.terms; colOff += left.cols[size_t(k++)]) {
            onChip(i * plan.terms + k);
            const int64_t shardCols = left.cols[size_t(k)];
            const DeviceTensor &sh = left.shards[size_t(i * plan.terms + k)];
            Value negZero = arith::ConstantOp::create(b, loc, negZeroAttr);
            for (int64_t gv = 0; gv < nFullVec; ++gv) {
              const int64_t base = gv * lanes;
              const int64_t live = std::min(lanes, fullCap - base);
              bool anyOwned = false;
              bool allOwned = (live == lanes);
              SmallVector<std::pair<int64_t, int64_t>> refs;
              SmallVector<bool> maskVals(size_t(lanes), false);
              for (int64_t lane = 0; lane < live; ++lane) {
                const int64_t gIdx = base + lane;
                const int64_t r = gIdx / inner, c = gIdx % inner;
                if (c >= colOff && c < colOff + shardCols) {
                  anyOwned = true;
                  maskVals[size_t(lane)] = true;
                  refs.emplace_back(0, r * shardCols + (c - colOff));
                } else {
                  allOwned = false;
                  refs.emplace_back(0, 0);
                }
              }
              if (!anyOwned) {
                flatIn.push_back(negZero);
              } else {
                Value raw = device.assemble(loc, {sh}, refs).low;
                Value ext = arith::ExtFOp::create(b, loc, f32VecType, raw);
                if (allOwned) {
                  flatIn.push_back(ext);
                } else {
                  Value mask = arith::ConstantOp::create(
                      b, loc, DenseElementsAttr::get(i1VecType, ArrayRef<bool>(maskVals)));
                  flatIn.push_back(arith::SelectOp::create(b, loc, mask, ext, negZero));
                }
              }
            }
          }
          SmallVector<Type> types(flatIn.size(), partialVec);
          auto sum = part::AllReduceOp::create(b, loc, types, flatIn, b.getDenseI64ArrayAttr(reduce.physChips),
                                               b.getStringAttr(reduce.kind), b.getStringAttr(reduce.tree), algo);
          activeChip = reduce.physChips[0];
          if (setActiveChip)
            setActiveChip(activeChip, plan.pinned);
          DeviceTensor gathered;
          gathered.logical = RankedTensorType::get({plan.rows[i], inner}, element);
          gathered.capacity = fullCap;
          for (int64_t gv = 0; gv < nFullVec; ++gv)
            gathered.low.push_back(math.finish(DeviceValue(sum.getResult(unsigned(gv)))).low);
          if (failed(multiply(gathered, right, plan.rows[i], width, cut.shards.emplace_back(), /*finishResult=*/true)))
            return failure();
          continue;
        }
        SmallVector<SmallVector<Value>> perRank;
        int64_t offset = 0;
        for (int64_t k = 0; k < plan.terms; offset += left.cols[k++]) {
          onChip(i * plan.terms + k);
          DeviceTensor b = sliceMatrix(loc, right, offset, left.cols[k], 0, width), term;
          if (failed(multiply(left.shards[size_t(i * plan.terms + k)], b, plan.rows[i], width, term,
                              /*finishResult=*/!widePartial)))
            return failure();
          perRank.push_back(term.low);
        }
        const size_t nVec = perRank[0].size();
        // Build the exact BalancedFold parenthesization over leaf weights and compare with a uniform balanced
        // tree over plan.terms leaves. When non-aligned splits (e.g. K=5 tp=4 -> [1,1,2,1], K=6 tp=4 -> [1,1,2,2],
        // K=8 tp=5 -> [1,1,2,2,2]) reorder the uniform tree relative to BalancedFold, replay the exact subtree
        // merges on their left-child owners and finish the root pair via a typed F32/elem all_reduce.
        struct Merge {
          int lhs, rhs;
        };
        auto buildFoldTree = [](ArrayRef<int64_t> weights, SmallVectorImpl<Merge> &merges) {
          struct Entry {
            int64_t weight;
            int id;
            std::string shape;
          };
          SmallVector<Entry, 16> stack;
          int nextId = int(weights.size());
          for (size_t idx = 0; idx < weights.size(); ++idx) {
            Entry cur{weights[idx], int(idx), std::to_string(idx)};
            while (!stack.empty() && stack.back().weight == cur.weight) {
              Entry lhs = stack.pop_back_val();
              merges.push_back({lhs.id, cur.id});
              cur = {lhs.weight + cur.weight, nextId++, "(" + lhs.shape + "+" + cur.shape + ")"};
            }
            stack.push_back(std::move(cur));
          }
          Entry res = stack.pop_back_val();
          while (!stack.empty()) {
            Entry lhs = stack.pop_back_val();
            merges.push_back({lhs.id, res.id});
            res = {lhs.weight + res.weight, nextId++, "(" + lhs.shape + "+" + res.shape + ")"};
          }
          return res.shape;
        };
        SmallVector<Merge> weightedMerges, uniformMerges;
        SmallVector<int64_t> unitWeights(size_t(plan.terms), 1);
        const bool exactUniform = reduce.kind != "add" || reduce.tree != "balanced" || plan.terms < 2 ||
                                  buildFoldTree(left.cols, weightedMerges) == buildFoldTree(unitWeights, uniformMerges);
        SmallVector<Value> reducedVecs;
        if (exactUniform) {
          SmallVector<Value> flatIn;
          for (const auto &rv : perRank)
            llvm::append_range(flatIn, rv);
          SmallVector<Type> types(flatIn.size(), partialVec);
          auto sum = part::AllReduceOp::create(b, loc, types, flatIn, b.getDenseI64ArrayAttr(reduce.physChips),
                                               b.getStringAttr(reduce.kind), b.getStringAttr(reduce.tree), algo);
          for (size_t v = 0; v < nVec; ++v)
            reducedVecs.push_back(sum.getResult(unsigned(v)));
        } else {
          struct Node {
            int64_t chip;
            SmallVector<Value> vecs;
          };
          SmallVector<Node> nodes;
          nodes.reserve(size_t(plan.terms) + weightedMerges.size());
          for (int64_t k = 0; k < plan.terms; ++k)
            nodes.push_back({reduce.physChips[size_t(k)], perRank[size_t(k)]});
          const bool isFloat = isa<FloatType>(cast<VectorType>(partialVec).getElementType());
          for (size_t mIdx = 0; mIdx + 1 < weightedMerges.size(); ++mIdx) {
            const Merge mg = weightedMerges[mIdx];
            const Node &lhsNode = nodes[size_t(mg.lhs)];
            const Node &rhsNode = nodes[size_t(mg.rhs)];
            activeChip = lhsNode.chip;
            if (setActiveChip)
              setActiveChip(activeChip, plan.pinned);
            Node out{lhsNode.chip, {}};
            out.vecs.reserve(nVec);
            for (size_t v = 0; v < nVec; ++v) {
              Value s = isFloat ? Value(arith::AddFOp::create(b, loc, lhsNode.vecs[v], rhsNode.vecs[v]))
                                : Value(arith::AddIOp::create(b, loc, lhsNode.vecs[v], rhsNode.vecs[v]));
              out.vecs.push_back(s);
            }
            nodes.push_back(std::move(out));
          }
          const Merge rootMg = weightedMerges.back();
          const Node &lhsRoot = nodes[size_t(rootMg.lhs)];
          const Node &rhsRoot = nodes[size_t(rootMg.rhs)];
          SmallVector<Value> flatIn;
          llvm::append_range(flatIn, lhsRoot.vecs);
          llvm::append_range(flatIn, rhsRoot.vecs);
          SmallVector<Type> types(flatIn.size(), partialVec);
          auto sum = part::AllReduceOp::create(b, loc, types, flatIn,
                                               b.getDenseI64ArrayAttr({lhsRoot.chip, rhsRoot.chip}),
                                               b.getStringAttr(reduce.kind), b.getStringAttr(reduce.tree), algo);
          for (size_t v = 0; v < nVec; ++v)
            reducedVecs.push_back(sum.getResult(unsigned(v)));
        }
        // Every participant gets the sum. Continue from the first one's copy and narrow on that owning chip.
        if (widePartial) {
          activeChip = reduce.physChips[0];
          if (setActiveChip)
            setActiveChip(activeChip, plan.pinned);
        }
        DeviceTensor &piece = cut.shards.emplace_back();
        piece.logical = RankedTensorType::get({plan.rows[i], width}, element);
        piece.capacity = plan.rows[i] * width;
        for (size_t v = 0; v < nVec; ++v) {
          Value reduced = reducedVecs[v];
          piece.low.push_back(widePartial ? math.finish(DeviceValue(reduced)).low : reduced);
        }
      }
      if (rowPieces == 1)
        return DeviceResults{std::move(cut.shards.front())};
    }
  } else if (isa<kernel::MapOp>(op)) {
    struct Operand {
      const ShardedDeviceTensor *pieces;
      DeviceTensor full;
      int64_t height, width;
    };
    SmallVector<Operand, 0> operands;
    for (Value v : op->getOperands()) {
      auto shape = cast<RankedTensorType>(v.getType()).getShape();
      const ShardedDeviceTensor *pieces = shape == type.getShape() ? cutAs(v, plan.rows, plan.cols) : nullptr;
      operands.push_back({pieces, pieces ? DeviceTensor() : whole(v), shape.size() > 1 ? shape[shape.size() - 2] : 1,
                          shape.empty() ? 1 : shape.back()});
    }
    int64_t row = 0;
    for (int64_t i = 0; i < rowPieces; row += plan.rows[i++]) {
      int64_t col = 0;
      for (int64_t j = 0; j < colPieces; col += plan.cols[j++]) {
        const int64_t piece = i * colPieces + j;
        onChip(piece);
        // A broadcast dimension of size one belongs to every piece.
        DeviceResults inputs;
        for (const Operand &operand : operands) {
          const bool rows = rowPieces > 1 && operand.height > 1, cols = colPieces > 1 && operand.width > 1;
          if (operand.pieces)
            inputs.push_back(operand.pieces->shards[size_t(piece)]);
          else if (!rows && !cols)
            inputs.push_back(operand.full);
          else
            inputs.push_back(sliceMatrix(loc, operand.full, rows ? row : 0, rows ? plan.rows[i] : operand.height,
                                         cols ? col : 0, cols ? plan.cols[j] : operand.width));
        }
        auto pieceType = RankedTensorType::get({plan.rows[i], plan.cols[j]}, element);
        DeviceTensor out;
        out.logical = pieceType;
        out.capacity = pieceType.getNumElements();
        for (int64_t start = 0; start < out.capacity; start += lanes) {
          SmallVector<DeviceValue> args;
          for (auto [slot, input] : llvm::enumerate(inputs)) {
            const auto project = [&](ArrayRef<Value> vectors) {
              return device.moves.project(op, slot, vectors, input.logical, pieceType, start,
                                          std::min(lanes, out.capacity - start));
            };
            auto low = project(input.low);
            if (failed(low))
              return failure();
            DeviceValue operand(*low);
            if (!input.high.empty()) {
              auto high = project(input.high);
              if (failed(high))
                return failure();
              operand.high = *high;
            }
            args.push_back(operand);
          }
          auto value = emitPointwise(b, op, args, deviceVector(b, lanes, element));
          if (failed(value))
            return failure();
          out.append(*value);
        }
        cut.shards.push_back(std::move(out));
      }
    }
  } else {
    return op->emitOpError("unsupported sharded operation");
  }

  DeviceTensor placeholder;
  placeholder.logical = type;
  placeholder.capacity = type.getNumElements();
  shardedBound[result] = std::move(cut);
  return DeviceResults{std::move(placeholder)};
}
} // namespace tspc::ir
