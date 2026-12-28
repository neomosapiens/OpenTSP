// Semantic transfer over logical values. No target index-width assumptions.
#include "SemanticAnalysis.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/Inference.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Builders.h"

using namespace mlir;
namespace tspc::ir {
namespace {

void exact(ValueFacts &fact, Extents payload) {
  fact.constant = std::move(payload);
  auto &data = *fact.constant;
  if (!data.empty()) {
    auto [lo, hi] = std::minmax_element(data.begin(), data.end());
    fact.integers = IntegerBounds{*lo, *hi};
  }
}

std::optional<size_t> axisOf(source::OnnxOp op, int64_t rank) {
  auto axis = source::integerAttribute(op, "axis");
  if (!axis || *axis < -rank || *axis >= rank)
    return std::nullopt;
  return *axis < 0 ? rank + *axis : *axis;
}

bool fits(IntegerBounds bounds, Type type) {
  auto integer = dyn_cast<IntegerType>(type);
  if (!integer)
    return false;
  unsigned width = integer.getWidth();
  if (integer.isUnsigned() || width == 1)
    return bounds.min >= 0 && llvm::isUIntN(width, bounds.max);
  return llvm::isIntN(width, bounds.min) && llvm::isIntN(width, bounds.max);
}

std::optional<IntegerBounds> hull(Propagation &p, ValueRange values) {
  std::optional<IntegerBounds> range;
  for (Value v : values) {
    const auto &fact = p.at(v);
    if (fact.shape && llvm::is_contained(*fact.shape, 0))
      continue;
    if (!fact.integers)
      return std::nullopt;
    if (!range)
      range = fact.integers;
    else {
      range->min = std::min(range->min, fact.integers->min);
      range->max = std::max(range->max, fact.integers->max);
    }
  }
  return range;
}
} // namespace

LogicalResult Propagation::ranking(source::OnnxOp op) {
  bool topK = op.getKind() == "TopK";
  auto order = topK ? "value-then-lower-index"
                    : source::integerAttribute(op, "select_last_index").value_or(0) ? "last" : "first";
  Builder b(module);
  facts.decisions.push_back(b.getDictionaryAttr({
      b.getNamedAttr("node", b.getI64IntegerAttr(index.nodes.at(op))),
      b.getNamedAttr("order", b.getStringAttr(order)),
      b.getNamedAttr("largest", b.getBoolAttr(topK ? source::integerAttribute(op, "largest").value_or(1)
                                                  : op.getKind() == "ArgMax"))}));
  std::optional<int64_t> count;
  if (topK && op.getNumOperands() == 2) {
    const auto &kFact = at(op.getOperand(1));
    if (kFact.constant && kFact.constant->size() == 1)
      count = kFact.constant->front();
    else
      count = source::constantInt64(op.getOperand(1));
  } else {
    count = source::integerAttribute(op, "k");
  }
  if (topK && !count)
    guard(op, "topk-length");
  const auto &input = at(op.getOperand(0)).shape;
  if (!input) {
    guard(op, "rank-axis");
    return success();
  }
  auto axis = axisOf(op, input->size());
  if (!axis)
    return op.emitError("ranking axis outside input rank");
  Extents out = *input;
  int64_t size = out[*axis];
  if (size > 0)
    at(op.getResult(topK ? 1 : 0)).integers = IntegerBounds{0, size - 1};
  else
    guard(op, "rank-nonempty");
  if (topK) {
    if (count && (*count < 1 || (size >= 0 && *count > size)))
      return op.emitError("invalid TopK length");
    out[*axis] = count.value_or(unknownExtent);
    if (failed(refine(op.getResult(0), out)))
      return failure();
    return refine(op.getResult(1), out);
  }
  if (source::integerAttribute(op, "keepdims").value_or(1))
    out[*axis] = 1;
  else
    out.erase(out.begin() + *axis);
  return refine(op.getResult(0), out);
}

LogicalResult Propagation::concatenate(source::OnnxOp op, ValueRange items) {
  Value result = op.getResult(0);
  at(result).integers = hull(*this, items);
  const auto &first = at(items.front()).shape;
  if (!first) {
    guard(op, "concat");
    return success();
  }
  if (source::integerAttribute(op, "new_axis").value_or(0)) {
    auto axis = axisOf(op, first->size() + 1);
    if (!axis)
      return op.emitError("new axis outside stacked rank");
    Extents shape = *first;
    bool open = false;
    for (auto v : items) {
      const auto &item = at(v).shape;
      if (!item || item->size() != shape.size()) {
        guard(op, "equal-sequence-shapes");
        return success();
      }
      // Two unknown extents are not known to be equal.
      for (auto [mine, other] : llvm::zip(shape, *item)) {
        open |= other == unknownExtent;
        if (mine == unknownExtent)
          mine = other;
        else if (other != unknownExtent && other != mine) {
          guard(op, "equal-sequence-shapes");
          return success();
        }
      }
    }
    if (open && items.size() > 1)
      guard(op, "equal-sequence-shapes");
    shape.insert(shape.begin() + *axis, items.size());
    return refine(result, shape);
  }
  auto axis = axisOf(op, first->size());
  if (!axis)
    return op.emitError("concat axis outside input rank");
  Extents out = *first;
  __int128 sum = 0;
  bool unresolved = false;
  for (Value v : items) {
    const auto &shape = at(v).shape;
    if (!shape) {
      guard(op, "concat");
      return success();
    }
    if (shape->size() != out.size())
      return op.emitError("inconsistent Concat ranks");
    for (auto [i, d] : llvm::enumerate(*shape)) {
      unresolved |= d == unknownExtent;
      if (i == *axis) {
        if (d == unknownExtent)
          sum = -1;
        else if (sum >= 0)
          sum += d;
      } else if (out[i] == unknownExtent)
        out[i] = d;
      else if (d >= 0 && out[i] != d)
        return op.emitError("inconsistent Concat dimensions");
    }
  }
  if (sum > INT64_MAX)
    return op.emitError("Concat dimension exceeds i64");
  out[*axis] = int64_t(sum);
  if (*axis == 0 && out.size() == 1 && llvm::all_of(items, [&](Value v) {
        return at(v).constant.has_value();
      })) {
    auto &joined = at(result).constant.emplace();
    for (Value v : items)
      llvm::append_range(joined, *at(v).constant);
  }
  if (unresolved)
    guard(op, "concat");
  return refine(result, out);
}

LogicalResult Propagation::gather(source::OnnxOp op) {
  const auto &table = at(op.getOperand(0));
  const auto &indices = at(op.getOperand(1));
  at(op.getResult(0)).integers = table.integers;
  if (!table.shape || !indices.shape) {
    guard(op, "gather-index");
    guard(op, "gather-shape");
    return success();
  }
  auto axis = axisOf(op, table.shape->size());
  if (!axis)
    return op.emitError("gather axis outside input rank");
  int64_t width = (*table.shape)[*axis];
  if (!llvm::is_contained(*indices.shape, 0) &&
      (width <= 0 || !indices.integers || indices.integers->min < -width || indices.integers->max >= width))
    guard(op, "gather-index");
  if (table.constant && indices.constant && table.shape->size() == 1 && width >= 0 &&
      size_t(width) == table.constant->size()) {
    Extents result;
    for (int64_t i : *indices.constant) {
      if (i < -width || i >= width)
        break; // Leave a possibly untaken invalid access guarded.
      result.push_back((*table.constant)[i < 0 ? width + i : i]);
    }
    if (result.size() == indices.constant->size())
      exact(at(op.getResult(0)), std::move(result));
  }
  Extents out = *table.shape;
  out.erase(out.begin() + *axis);
  out.insert(out.begin() + *axis, indices.shape->begin(), indices.shape->end());
  return refine(op.getResult(0), out);
}

LogicalResult Propagation::schema(source::OnnxOp call) {
  // The import already ran the schema over the declared types. Revisit it
  // with refined shapes and computed metadata, preserving optional holes.
  bool specialized = false;
  SmallVector<source::InputFacts> input;
  for (Value v : call.getOperands()) {
    auto &value = at(v);
    auto &spec = input.emplace_back();
    if (value.shape) {
      spec.dims = *value.shape;
      auto t = dyn_cast<RankedTensorType>(v.getType());
      if (!t)
        specialized = true;
      else
        for (auto [i, d] : llvm::enumerate(*value.shape))
          specialized |= d >= 0 && t.isDynamicDim(i);
    }
    if (value.constant) {
      spec.integers = *value.constant;
      specialized |= !v.getDefiningOp<source::LiteralOp>();
    }
  }
  if (!specialized)
    return success();
  auto inferred = source::inferApplication(call, input);
  if (failed(inferred))
    return failure();
  for (auto [v, shape] : llvm::zip(call.getResults(), *inferred))
    if (shape && failed(refine(v, *shape)))
      return failure();
  return success();
}

LogicalResult Propagation::transfer(Operation *op) {
  if (auto lit = dyn_cast<kernel::LiteralOp>(op)) {
    if (auto payload = source::integerPayloadFromBytes(
            lit.getResult().getType(), lit.getPayload(), lit.getSparse()))
      exact(at(lit.getResult()), std::move(*payload));
    return success();
  }
  if (auto map = dyn_cast<kernel::MapOp>(op)) {
    auto proj = map.getProgram().getAs<StringAttr>("projection");
    if (proj && (proj.getValue() == "value-only" || proj.getValue() == "unidirectional" ||
                 proj.getValue() == "axis")) {
      if (op->getNumOperands() >= 1 && at(op->getOperand(0)).shape)
        return refine(op->getResult(0), *at(op->getOperand(0)).shape);
      return success();
    }
    return broadcast(op);
  }
  if (auto reindex = dyn_cast<kernel::ReindexOp>(op)) {
    auto program = reindex.getProgram();
    auto steps = program ? program.getAs<ArrayAttr>("steps") : ArrayAttr();
    if (steps && steps.size() == 1) {
      auto step = cast<DictionaryAttr>(steps[0]);
      if (step.getAs<StringAttr>("opcode") == "linear" && op->getNumOperands() >= 2) {
        int64_t allowZero = 0;
        if (auto params = program.getAs<DictionaryAttr>("parameters"))
          if (auto az = params.getAs<IntegerAttr>("allowzero"))
            allowZero = az.getInt();
        return structuredReshape(op, allowZero);
      }
    }
    return success();
  }
  if (auto call = source::ServingCall::read(op))
    return serving(op, *call);
  if (auto function = dyn_cast<func::CallOp>(op))
    return instance(function);
  auto call = dyn_cast<source::OnnxOp>(op);
  if (call && !call.getDomain().empty())
    return op->getNumRegions() ? regions(call) : schema(call);
  if (call && call.getNumResults() == 1 && (call.getKind().starts_with("Optional") ||
      call.getKind().starts_with("Sequence") || call.getKind() == "ConcatFromSequence"))
    return container(call);
  if (isa<source::LiteralOp>(op) || (call && call.getKind() == "Constant" && call.getNumResults() == 1)) {
    if (auto payload = source::integerPayload(op->getResult(0)))
      exact(at(op->getResult(0)), std::move(*payload));
    return success();
  }
  if (op->getNumRegions()) {
    auto torch = dyn_cast<source::TorchOp>(op);
    auto name = torch ? torch.getTarget() : op->getName().getStringRef();
    if (name == "torch.ops.higher_order.cond" || name == "stablehlo.if")
      return control(op, true);
    if (name == "torch.ops.higher_order.while_loop" || name == "stablehlo.while")
      return control(op, false);
  }
  if (!op->getNumRegions() && op->getName().getDialectNamespace() == "stablehlo")
    return stableShapes(op);
  if (auto torch = dyn_cast<source::TorchOp>(op); torch && !op->getNumRegions())
    return torchShapes(torch);
  if (call && op->getNumRegions())
    return regions(call);
  if (call && call.getKind() == "TopK")
    return ranking(call);
  if (!call || !op->getNumOperands())
    return success();
  if (call.getKind() == "Split") {
    if (failed(schema(call)))
      return failure();
    const auto &inputShape = at(call.getOperand(0)).shape;
    if (!inputShape)
      return success();
    int64_t axis = source::integerAttribute(call, "axis").value_or(0);
    if (axis < 0)
      axis += inputShape->size();
    if (axis < 0 || size_t(axis) >= inputShape->size())
      return call.emitError("partition axis outside input rank");
    auto shape = *inputShape;
    shape[axis] = unknownExtent;
    for (Value v : op->getResults())
      if (failed(refine(v, shape)))
        return failure();
    return success();
  }
  if (op->getNumResults() != 1)
    return schema(call);
  StringRef kind = call.getKind();
  Value result = op->getResult(0);
  if (kind == "QuantizeLinear" || kind == "DequantizeLinear")
    return quantization(call);
  if (kind == "Shape" || kind == "Size" || kind == "NonZero" || kind == "Reshape" || kind == "Range" ||
      kind == "ConstantOfShape")
    return metadata(call);
  if (kind == "Squeeze" || kind == "Unsqueeze") {
    if (failed(schema(call)))
      return failure();
    const auto &in = at(call.getOperand(0));
    at(result).integers = in.integers;
    at(result).constant = in.constant; // Unit axes preserve row-major payload order.
    return success();
  }
  if (kind == "Identity" || kind == "Cast") {
    const auto &input = at(op->getOperand(0));
    if (kind == "Identity")
      return copyFacts(result, input);
    if (input.integers && fits(*input.integers, getElementTypeOrSelf(result))) {
      at(result).integers = input.integers;
      at(result).constant = input.constant;
    }
    return input.shape ? refine(result, *input.shape) : success();
  }
  if (kind == "ArgMax" || kind == "ArgMin")
    return ranking(call);
  if (kind.starts_with("Reduce") && call.getNumOperands() == 2) {
    if (failed(schema(call)))
      return failure();
    const auto &in = at(call.getOperand(0)).shape;
    const auto &axes = at(call.getOperand(1)).shape;
    if (!in)
      return success();
    // A runtime choice of distinct axes does not erase their count.
    // Compute the common shape information across every legal choice.
    int64_t rank = in->size();
    int64_t count = axes && axes->size() == 1 ? axes->front() : unknownExtent;
    bool keep = source::integerAttribute(call, "keepdims").value_or(1);
    if (count == 0) {
      if (source::integerAttribute(call, "noop_with_empty_axes").value_or(0))
        return refine(result, *in);
      count = rank;
    }
    if (count > rank || (count < 0 && !keep))
      return success();
    Extents out(keep ? rank : rank - count, unknownExtent);
    for (auto [i, dim] : llvm::enumerate(out)) {
      if (keep) {
        if (count == rank || (*in)[i] == 1)
          dim = 1;
      } else {
        // Surviving position i can come from any axis in [i,i+count].
        auto choices = ArrayRef<int64_t>(*in).slice(i, count + 1);
        if (llvm::all_equal(choices))
          dim = choices.front();
      }
    }
    return refine(result, out);
  }
  if (kind == "Concat")
    return concatenate(call, call.getOperands());
  if (kind == "Gather")
    return gather(call);
  if (kind == "Where")
    at(result).integers = hull(*this, op->getOperands().drop_front());
  if (call.getOpset() >= 7 &&
      (kind == "Add" || kind == "Sub" || kind == "Mul" || kind == "Div" || kind == "Mod" ||
       kind == "Equal" || kind == "Greater" || kind == "GreaterOrEqual" || kind == "Less" ||
       kind == "LessOrEqual" || kind == "Not" || kind == "And" || kind == "Or" ||
       kind == "Xor" || kind == "Where")) {
    if (failed(broadcast(op)))
      return failure();
    integralFacts(call);
    return success();
  }
  if (kind == "Neg" || kind == "Abs" || (kind == "Slice" && call.getOpset() >= 10)) {
    if (failed(schema(call)))
      return failure();
    integralFacts(call);
    return success();
  }
  return schema(call);
}
} // namespace tspc::ir
