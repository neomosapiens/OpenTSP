#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"
#include "tspc/Source/SourceOps.h"

using namespace mlir;
namespace tspc::ir {
namespace {
// A candidate covers a contiguous range of the split axis in each outer
// block. Only statically in-bounds offsets are ever sent to the projector.
struct Slice {
  int64_t start, width;
  Value active;
};

struct Containers : DeviceVectors {
  using DeviceVectors::DeviceVectors;
  FailureOr<DeviceTensor> slice(Operation *op, const DeviceTensor &x, int64_t axis, bool drop,
                                 bool variable, ArrayRef<Slice> choices) {
    auto type = cast<RankedTensorType>(x.logical);
    int64_t extent = type.getDimSize(axis), stride = 1;
    if (x.capacity)
      for (int64_t size : type.getShape().drop_front(axis + 1))
        stride *= size;
    SmallVector<int64_t> dims(type.getShape());
    if (drop)
      dims.erase(dims.begin() + axis);
    else
      dims[axis] = variable ? ShapedType::kDynamic : 1;
    DeviceTensor result;
    result.logical = RankedTensorType::get(dims, type.getElementType());
    result.capacity = variable ? x.capacity : x.capacity / extent;
    auto zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, x.logical)));
    DeviceValue pad(zero, x.high.empty() ? Value() : zero.getResult());
    if (variable) {
      DeviceValue length = words.integer(0);
      for (auto choice : choices)
        length = words.select(choice.active, words.integer(choice.width), length);
      for (auto [i, d] : llvm::enumerate(dims))
        result.dimensions.push_back(int64_t(i) == axis ? length : words.integer(d));
    }
    for (int64_t first = 0; first < result.capacity; first += lanes) {
      DeviceValue column = pad;
      for (auto choice : choices) {
        int64_t count = x.capacity / extent * choice.width;
        if (count <= first)
          continue;
        int64_t end = std::min(first + lanes, count);
        auto part = take(x, first, end, [&](int64_t i) {
          int64_t block = choice.width * stride;
          return (i / block * extent + choice.start) * stride + i % block;
        });
        if (end - first < lanes)
          part = words.select(e.laneMask(loc, 0, end - first), part, pad);
        column = choice.active ? words.select(choice.active, part, column) : part;
      }
      result.append(column);
    }
    return result;
  }

  FailureOr<DeviceTensor> unpack(Operation *op, ArrayRef<DeviceTensor> inputs) {
    if (inputs.empty() || inputs.size() > 2 || op->getNumResults() != 1)
      return op->emitOpError("invalid split arity");
    DeviceParameters p(op);
    const auto &x = inputs[0];
    auto data = dyn_cast<RankedTensorType>(x.logical);
    auto output = dyn_cast<source::SequenceType>(op->getResult(0).getType());
    if (!data || !data.hasStaticShape() || !output)
      return op->emitOpError("unresolved split source");
    int64_t axis = p.integer("axis", 0);
    if (axis < 0)
      axis += data.getRank();
    if (axis < 0 || axis >= data.getRank())
      return op->emitOpError("invalid split axis");
    int64_t n = data.getDimSize(axis);
    bool variable = inputs.size() == 2;
    bool drop = !variable && !p.integer("keepdims", 1);
    int64_t slots = n;
    DeviceValue size = words.integer(n), zero = words.integer(0);
    auto members = std::make_shared<DeviceAggregate>();
    SmallVector<DeviceValue> lengths;
    bool uniform = false;
    if (variable) {
      auto type = dyn_cast<RankedTensorType>(inputs[1].logical);
      if (!type || !type.hasStaticShape() || type.getRank() > 1 || !type.getElementType().isInteger())
        return op->emitOpError("invalid split descriptor");
      uniform = type.getRank() == 0;
      if (!uniform)
        slots = inputs[1].capacity;
      for (int64_t j = 0; j < inputs[1].capacity; ++j) {
        auto word = inputs[1].read(e.moves, loc, SmallVector<int64_t>(lanes, j));
        auto length = words.convert(op, type.getElementType(), b.getI64Type(), word);
        if (failed(length))
          return failure();
        lengths.push_back(*length);
      }
    }
    members->count = words.integer(slots);
    SmallVector<std::pair<int64_t, Value>> widths;
    if (uniform) {
      members->fixed = false;
      auto width = lengths.front();
      e.status.include(b, loc, words.less(width, words.integer(1)), 1, 2);
      for (int64_t k = 1; k <= n; ++k) {
        // Every width >= n selects the single whole tensor. Compare
        // both words before reducing to this finite set of cuts.
        Value match = k < n ? words.equal(width, words.integer(k))
                            : words.less(words.integer(k - 1), width);
        Value active = words.mask(match);
        widths.emplace_back(k, active);
        members->count = words.select(active, words.integer(1 + (n - 1) / k), members->count);
      }
    }
    DeviceValue cursor = zero;
    for (int64_t j = 0; j < slots; ++j) {
      SmallVector<Slice> choices;
      if (!variable) {
        choices.push_back({j, 1, {}});
      } else if (uniform) {
        for (auto [k, mask] : widths)
          if (j <= (n - 1) / k)
            choices.push_back({j * k, std::min(k, n - j * k), mask});
      } else {
        DeviceValue length = lengths[j];
        Value negative = words.less(length, zero);
        Value excess = words.less(words.plus(size, words.negate(cursor)), length);
        Value invalid = select(words.mask(negative), negative, excess);
        e.status.include(b, loc, invalid, 1, 2);
        for (int64_t start = 0; start < n; ++start) {
          if (j == 0 && start)
            break;
          auto at = words.mask(words.equal(cursor, words.integer(start)));
          for (int64_t k = 1; k <= n - start; ++k) {
            auto match = select(at, words.equal(length, words.integer(k)), words.constant(0));
            choices.push_back({start, k, words.mask(match)});
          }
        }
        // Invalid prefixes never enter later index calculations.
        cursor = words.select(words.mask(invalid), cursor, words.plus(cursor, length));
      }
      auto item = slice(op, x, axis, drop, variable, choices);
      if (failed(item))
        return failure();
      members->items.push_back(std::move(*item));
    }
    if (variable && !uniform)
      e.status.include(b, loc, words.less(cursor, size), 1, 2);
    DeviceTensor result;
    result.logical = output;
    result.aggregate = std::move(members);
    return result;
  }
};
} // namespace

bool compatibleContainerType(Type actual, Type expected) {
  if (actual == expected)
    return true;
  if (auto sa = dyn_cast<source::SequenceType>(actual))
    if (auto se = dyn_cast<source::SequenceType>(expected))
      return compatibleContainerType(sa.getElementType(), se.getElementType());
  if (auto oa = dyn_cast<source::OptionalType>(actual))
    if (auto oe = dyn_cast<source::OptionalType>(expected))
      return compatibleContainerType(oa.getElementType(), oe.getElementType());
  auto ta = dyn_cast<TensorType>(actual);
  auto te = dyn_cast<TensorType>(expected);
  return ta && te && ta.getElementType() == te.getElementType();
}

Type commonTensorType(Type a, Type b) {
  if (a == b)
    return a;
  if (isa<source::SequenceType>(a) && isa<source::SequenceType>(b))
    return source::SequenceType::get(a.getContext(),
                                     commonTensorType(cast<source::SequenceType>(a).getElementType(),
                                                      cast<source::SequenceType>(b).getElementType()));
  if (isa<source::OptionalType>(a) && isa<source::OptionalType>(b))
    return source::OptionalType::get(a.getContext(),
                                     commonTensorType(cast<source::OptionalType>(a).getElementType(),
                                                      cast<source::OptionalType>(b).getElementType()));
  auto ta = dyn_cast<RankedTensorType>(a);
  auto tb = dyn_cast<RankedTensorType>(b);
  if (!ta || !tb || ta.getRank() != tb.getRank())
    return UnrankedTensorType::get(getElementTypeOrSelf(a));
  SmallVector<int64_t> dims;
  for (int64_t d = 0; d < ta.getRank(); ++d) {
    int64_t da = ta.getDimSize(d), db = tb.getDimSize(d);
    dims.push_back(!ta.isDynamicDim(d) && !tb.isDynamicDim(d) && da == db ? da : ShapedType::kDynamic);
  }
  return RankedTensorType::get(dims, ta.getElementType());
}

DeviceTensor coerceContainer(DeviceTensor tensor, Type targetType, DeviceWords &words) {
  if (isa<UnrankedTensorType>(targetType)) {
    if (isa<UnrankedTensorType>(tensor.logical) && tensor.rank.high) {
      while (tensor.dimensions.size() < DeviceTensor::kMaxUnrankedRank)
        tensor.dimensions.push_back(words.integer(1));
      return tensor;
    }
    if (auto rt = dyn_cast<RankedTensorType>(tensor.logical)) {
      int64_t r = rt.getRank();
      int64_t envRank = std::max<int64_t>(r, DeviceTensor::kMaxUnrankedRank);
      tensor.rank = words.integer(r);
      SmallVector<DeviceValue, 4> dims;
      for (int64_t d = 0; d < envRank; ++d) {
        if (d < r)
          dims.push_back(!tensor.dimensions.empty() ? tensor.dimensions[d] : words.integer(rt.getDimSize(d)));
        else
          dims.push_back(words.integer(1));
      }
      tensor.dimensions = std::move(dims);
      tensor.logical = UnrankedTensorType::get(rt.getElementType());
    }
    return tensor;
  }
  if (!tensor.aggregate)
    return tensor;
  Type elemTarget;
  if (auto seq = dyn_cast<source::SequenceType>(targetType))
    elemTarget = seq.getElementType();
  else if (auto opt = dyn_cast<source::OptionalType>(targetType))
    elemTarget = opt.getElementType();
  else
    return tensor;
  auto agg = std::make_shared<DeviceAggregate>(*tensor.aggregate);
  for (auto &item : agg->items)
    item = coerceContainer(std::move(item), elemTarget, words);
  bool hasUnrankedChild = isa<UnrankedTensorType>(elemTarget) ||
                          llvm::any_of(agg->items, [](const DeviceTensor &x) {
                            return isa<UnrankedTensorType>(x.logical);
                          });
  if (hasUnrankedChild) {
    Type unranked = UnrankedTensorType::get(getElementTypeOrSelf(elemTarget));
    if (isa<source::SequenceType>(targetType) || isa<source::OptionalType>(targetType)) {
      for (auto &item : agg->items)
        item = coerceContainer(std::move(item), unranked, words);
      tensor.logical = isa<source::SequenceType>(targetType)
                           ? Type(source::SequenceType::get(targetType.getContext(), unranked))
                           : Type(source::OptionalType::get(targetType.getContext(), unranked));
    }
  }
  tensor.aggregate = std::move(agg);
  return tensor;
}

Lowered DeviceBlock::container(Operation *op, ArrayRef<DeviceTensor> inputs) {
  Containers impl(device, op->getLoc());
  if (singleStep(op) == "unpack") {
    auto value = impl.unpack(op, inputs);
    if (failed(value))
      return failure();
    return DeviceResults{*value};
  }
  if (op->getNumResults() != 1)
    return op->emitOpError("unexpected descriptor result count");
  auto code = singleStep(op);
  auto type = op->getResult(0).getType();
  auto target = shapes[index.ids.at(op->getResult(0))];
  auto loc = op->getLoc();
  auto &words = impl.words;
  auto bundle = [&](ArrayRef<DeviceTensor> items, bool fixed = true, DeviceValue count = {},
                    Type logical = {}) -> Lowered {
    auto members = std::make_shared<DeviceAggregate>();
    members->items.assign(items.begin(), items.end());
    members->fixed = fixed;
    members->count = count.high ? count : words.integer(items.size());
    DeviceTensor output;
    output.logical = logical ? logical : type;
    output.aggregate = std::move(members);
    return DeviceResults{std::move(output)};
  };
  if (code == "list" || code == "empty_list" || code == "package")
    return bundle(inputs);
  auto scalar = [&](DeviceValue value, int64_t upper = -1, DenseI64ArrayAttr integers = {}) -> Lowered {
    DeviceTensor tensor;
    tensor.logical = type;
    tensor.capacity = 1;
    tensor.upperBound = upper;
    tensor.integers = integers;
    tensor.append(value);
    return DeviceResults{std::move(tensor)};
  };
  if (code == "copy_descriptor") {
    if (inputs.empty())
      return op->emitOpError("missing container operand");
    return DeviceResults{coerceContainer(inputs[0], type, words)};
  }
  if (code == "present") {
    if (inputs.empty())
      return scalar(words.constant(0));
    if (!isa<source::OptionalType>(inputs[0].logical))
      return scalar(words.constant(1));
    Value isZero = words.mask(words.equal(inputs[0].aggregate->count, words.integer(0)));
    return scalar(DeviceValue(arith::SelectOp::create(b, loc, isZero, words.constant(0), words.constant(1))));
  }
  if (inputs.empty())
    return op->emitOpError("missing container operand");
  if (code == "unwrap" && !isa<source::OptionalType>(inputs[0].logical))
    return DeviceResults{coerceContainer(inputs[0], type, words)};
  if (!inputs[0].aggregate)
    return op->emitOpError("unbound container operand");
  const auto &source = *inputs[0].aggregate;
  auto &items = source.items;
  int64_t n = items.size();
  if (code == "length")
    return scalar(source.count, n, source.fixed ? b.getDenseI64ArrayAttr({1, n}) : DenseI64ArrayAttr{});
  auto absent = [&](int32_t status) -> Lowered {
    device.status.include(b, loc, words.constant(1), 1, status);
    if (!isa<TensorType>(target.type))
      return op->emitOpError("unknown result layout for invalid container access");
    DeviceTensor output;
    output.logical = target.type;
    if (isa<UnrankedTensorType>(target.type)) {
      output.capacity = std::max<int64_t>(0, target.capacity);
      output.rank = words.integer(0);
      output.dimensions.assign(DeviceTensor::kMaxUnrankedRank, words.integer(1));
    } else {
      if (target.capacity < 0)
        return op->emitOpError("unknown result layout for invalid container access");
      output.capacity = target.capacity;
    }
    auto element = cast<TensorType>(target.type).getElementType();
    auto zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, target.type)));
    for (int64_t i = 0; i < output.capacity; i += lanes)
      output.append({zero, element.isInteger(64) || element.isF64() ? zero.getResult() : Value()});
    return DeviceResults{std::move(output)};
  };
  if (code == "unwrap") {
    if (items.empty())
      return absent(2);
    if (!source.fixed)
      device.status.include(b, loc, words.equal(source.count, words.integer(0)), 1, 2);
    return Lowered(DeviceResults{coerceContainer(items.front(), type, words)});
  }

  if (code == "pack") {
    auto dest = dyn_cast<RankedTensorType>(target.type);
    if (!dest || !source.fixed)
      return op->emitOpError("unresolved sequence packing domain");
    DeviceParameters params(op);
    int64_t axis = params.integer("axis", 0);
    if (axis < 0)
      axis += dest.getRank();
    if (params.integer("new_axis", 0)) {
      auto value = stack(op, dest, items, axis, false);
      if (failed(value))
        return failure();
      return DeviceResults{*value};
    }
    SmallVector<DeviceValue> output;
    if (failed(device.project(op, items, {target}, output)))
      return failure();
    DeviceTensor column;
    column.logical = dest;
    column.capacity = target.capacity;
    for (auto v : output)
      column.append(v);
    return DeviceResults{std::move(column)};
  }

  bool insert = code == "insert", erase = code == "remove";
  if (!insert && !erase && code != "item")
    return op->emitOpError("missing device container step ") << code;
  int64_t slot = insert ? 2 : 1;
  if (int64_t(inputs.size()) < slot)
    return op->emitOpError("unresolved sequence edit");
  std::optional<int64_t> known;
  if (int64_t(inputs.size()) == slot && source.fixed) {
    known = n - int64_t(erase);
  } else if (int64_t(inputs.size()) > slot) {
    if (inputs[slot].integers && inputs[slot].integers.size() == 2)
      known = inputs[slot].integers[1];
    else {
      auto constant = DeviceParameters(op).integers(slot);
      if (succeeded(constant) && constant->size() == 1)
        known = constant->front();
    }
  }
  if (source.fixed && known && *known < 0)
    *known += n;
  if (known && *known >= 0 && *known < n + int64_t(insert)) {
    if (code == "item") {
      if (!source.fixed) {
        Value oob = impl.select(words.mask(words.less(words.integer(*known), source.count)), words.constant(0),
                                words.constant(1));
        device.status.include(b, loc, oob, 1, 1);
      }
      if (source.fixed || *known < n)
        return DeviceResults{coerceContainer(items[*known], target.type, words)};
    } else if (source.fixed) {
      DeviceResults result(items);
      if (insert)
        result.insert(result.begin() + *known, inputs[1]);
      else
        result.erase(result.begin() + *known);
      Type seqElem = cast<source::SequenceType>(type).getElementType();
      Type unifiedElem = seqElem;
      if (!result.empty()) {
        unifiedElem = result.front().logical;
        for (size_t i = 1; i < result.size(); ++i)
          unifiedElem = commonTensorType(unifiedElem, result[i].logical);
        if (isa<UnrankedTensorType>(seqElem))
          unifiedElem = UnrankedTensorType::get(getElementTypeOrSelf(seqElem));
        for (auto &it : result)
          it = coerceContainer(std::move(it), unifiedElem, words);
      }
      return bundle(result, true, words.integer(result.size()), source::SequenceType::get(b.getContext(), unifiedElem));
    }
  }
  if (n == 0 && !insert) {
    if (erase) {
      device.status.include(b, loc, words.constant(1), 1);
      return bundle({}, source.fixed, words.integer(0));
    }
    return absent(1);
  }

  DeviceValue at;
  if (int64_t(inputs.size()) == slot) {
    // Unindexed insert appends at source.count; unindexed erase pops the last item.
    if (insert) {
      at = source.count;
    } else {
      at = words.plus(source.count, words.integer(-1));
      device.status.include(b, loc, words.less(at, words.integer(0)), 1, 1);
    }
  } else {
    if (inputs[slot].capacity != 1)
      return op->emitOpError("missing scalar sequence index");
    auto raw = inputs[slot].read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
    auto word = words.convert(op, cast<RankedTensorType>(inputs[slot].logical).getElementType(), b.getI64Type(), raw);
    if (failed(word))
      return failure();
    at = words.select(words.mask(words.less(*word, words.integer(0))), words.plus(*word, source.count), *word);
    Value overflow = insert ? words.less(source.count, at)
                            : impl.select(words.mask(words.less(at, source.count)), words.constant(0), words.constant(1));
    device.status.include(b, loc, overflow, 1, 1);
    device.status.include(b, loc, words.less(at, words.integer(0)), 1, 1);
  }
  if (code == "item") {
    DeviceTensor selected = coerceContainer(items.front(), target.type, words);
    for (int64_t i = 1; i < n; ++i) {
      auto value = join(op, target.type, words.equal(at, words.integer(i)), items[i], selected);
      if (failed(value))
        return failure();
      selected = std::move(*value);
    }
    return DeviceResults{std::move(selected)};
  }

  Type joinElem = insert ? inputs[1].logical : items.front().logical;
  for (const auto &it : items)
    joinElem = commonTensorType(joinElem, it.logical);
  if (isa<UnrankedTensorType>(cast<source::SequenceType>(type).getElementType()))
    joinElem = UnrankedTensorType::get(getElementTypeOrSelf(joinElem));

  // Before the cut, keep the old item. At and after it, select the
  // inserted element or the adjacent source item. Preserve both words.
  DeviceResults result;
  for (int64_t i = 0; i < n + (insert ? 1 : -1); ++i) {
    DeviceValue position = words.integer(i);
    if (erase) {
      auto value = join(op, joinElem, words.less(position, at), items[i], items[i + 1]);
      if (failed(value))
        return failure();
      result.push_back(*value);
    } else {
      auto value = coerceContainer(inputs[1], joinElem, words);
      if (i > 0) {
        auto shifted = join(op, joinElem, words.less(at, position), items[i - 1], value);
        if (failed(shifted))
          return failure();
        value = std::move(*shifted);
      }
      if (i < n) {
        auto original = join(op, joinElem, words.less(position, at), items[i], value);
        if (failed(original))
          return failure();
        value = std::move(*original);
      }
      result.push_back(std::move(value));
    }
  }
  DeviceValue nextCount =
      source.fixed ? words.integer(result.size()) : words.plus(source.count, words.integer(insert ? 1 : -1));
  return bundle(result, source.fixed, nextCount, source::SequenceType::get(b.getContext(), joinElem));
}
} // namespace tspc::ir
