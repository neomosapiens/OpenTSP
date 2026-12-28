#include "DeviceBounds.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include <map>

using namespace mlir;
namespace tspc::ir {
namespace {
struct Projection {
  int64_t start;
  bool carrier;
};

Projection projection(Operation *op, size_t slot, int64_t rank, int64_t inputRank) {
  auto rule = cast<kernel::MapOp>(op).getProgram().getAs<StringAttr>("projection").getValue();
  int64_t start = rank - inputRank;
  if (slot == 1 && rule == "axis")
    start = DeviceParameters(op).integer("axis", start);
  return {start, slot == 1 && rule == "value-only"};
}

// Follow maps with one shape-supplying input. A type carrier cannot
// change the shape. Stop at a join, region, state or address transform
// so independently varying dimensions never share a bound by accident.
Value extentSource(Value value) {
  while (auto map = value.getDefiningOp<kernel::MapOp>()) {
    if (map->getNumOperands() != 1 &&
        !(map->getNumOperands() == 2 && projection(map, 1, 0, 0).carrier))
      break;
    value = map->getOperand(0);
  }
  return value;
}

DeviceValue volume(DeviceWords &words, ArrayRef<DeviceValue> dims, int64_t bound) {
  if (!bound)
    return words.integer(0);
  DeviceValue size(words.constant(1));
  if (bound > UINT32_MAX)
    size.high = words.constant(0);
  for (auto dim : dims)
    size = words.product(size, size.high ? dim : DeviceValue(dim.low));
  if (!size.high)
    size.high = words.constant(0);
  return size;
}

} // namespace

// A mapped dimension is either 1 or the corresponding result dimension.
// Consequently even a zero result axis permits one element at its producer.
// Keep this as an upper bound. Setting the logical shape to the output
// shape would discard the legal singleton case and its live broadcast.
void boundMapProducers(const GraphIndex &index, MutableArrayRef<DeviceShape> shapes) {
  SmallVector<SmallVector<int64_t, 4>> upper(shapes.size());
  for (auto [i, shape] : llvm::enumerate(shapes))
    if (auto tensor = dyn_cast<RankedTensorType>(shape.type))
      upper[i].assign(tensor.getShape());
  // SSA definitions precede users within a block. A conditional use in
  // a nested block cannot restrict its enclosing producer's other paths.
  for (Value v : llvm::reverse(index.values)) {
    auto map = v.getDefiningOp<kernel::MapOp>();
    if (!map)
      continue;
    ArrayRef<int64_t> dims = upper[index.ids.at(v)];
    for (auto [slot, input] : llvm::enumerate(map->getOperands())) {
      if (input.getParentBlock() != v.getParentBlock())
        continue;
      auto &incoming = upper[index.ids.at(input)];
      auto p = projection(map, slot, dims.size(), incoming.size());
      if (p.carrier || p.start < 0 || p.start + incoming.size() > dims.size())
        continue;
      for (auto [axis, limit] : llvm::enumerate(incoming)) {
        int64_t extent = dims[p.start + axis];
        if (extent >= 0) {
          // A shape-preserving map with one supplier must preserve
          // even a zero extent. With other suppliers 1 is still legal.
          bool only = map->getNumOperands() == 1 ||
                      (map->getNumOperands() == 2 && projection(map, 1, 0, 0).carrier);
          int64_t bound = only ? extent : std::max<int64_t>(1, extent);
          if (limit < 0 || bound < limit)
            limit = bound;
        }
      }
    }
  }
  for (auto [i, v] : llvm::enumerate(index.values)) {
    if (v.getDefiningOp<kernel::LoopOp>() && !upper[i].empty())
      shapes[i].scanLimit = upper[i].front();
    auto op = v.getDefiningOp<kernel::GenerateOp>();
    if (!op || shapes[i].capacity >= 0)
      continue;
    auto code = singleStep(op);
    if (code != "rounded_recurrence" && code != "splat")
      continue;
    int64_t bound = 1;
    for (auto n : upper[i]) {
      if (n < 0 || (n && bound > INT64_MAX / n)) {
        bound = -1;
        break;
      }
      bound *= n;
    }
    shapes[i].capacity = bound;
  }
}

// Split nonnegative lane offsets by a splatted runtime radix. Saturate
// oversized multiples so doubling cannot wrap and create a false digit.
// A zero radix implies an empty domain. No quotient is observable there.
std::pair<Value, Value> splitOffset(OpBuilder &b, Location loc, DeviceWords &words, Value x, Value radix,
                              int64_t bound) {
  SmallVector<Value> multiples{radix};
  for (int64_t bit = 2; bit < bound; bit *= 2) {
    Value y = multiples.back();
    Value large = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant((bound - 1) / 2), y);
    Value twice = arith::AddIOp::create(b, loc, y, y);
    multiples.push_back(arith::SelectOp::create(b, loc, large, words.constant(bound), twice));
  }
  Value q = words.constant(0);
  for (auto [i, d] : llvm::enumerate(llvm::reverse(multiples))) {
    Value below = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, d);
    Value next = arith::SubIOp::create(b, loc, x, d);
    Value add = arith::AddIOp::create(b, loc, q, words.constant(1u << (multiples.size() - 1 - i)));
    x = arith::SelectOp::create(b, loc, below, x, next);
    q = arith::SelectOp::create(b, loc, below, q, add);
  }
  return {q, x};
}

DeviceValue DeviceTensor::volume(DeviceWords &words) const {
  if (dimensions.empty())
    return words.integer(capacity);
  if (!rank.low)
    return ir::volume(words, dimensions, capacity);
  llvm::SmallVector<DeviceValue, 4> active;
  active.reserve(dimensions.size());
  for (int64_t axis = 0; axis < static_cast<int64_t>(dimensions.size()); ++axis)
    active.push_back(words.select(words.mask(words.less(words.integer(axis), rank, /*isUnsigned=*/true)),
                                  dimensions[axis], words.integer(1)));
  return ir::volume(words, active, capacity);
}

// A dynamic axis can be supplied by a non-unit input. Group axes with
// one common supplier before multiplying bounds. This retains the volume
// constraint on an arbitrary runtime Reshape, including repeated uses.
FailureOr<int64_t> broadcastCapacity(Operation *op, RankedTensorType result, ArrayRef<DeviceShape> inputs) {
  int64_t rank = result.getRank();
  SmallVector<std::map<unsigned, int64_t>, 4> suppliers(rank);
  DenseMap<Value, unsigned> origins;
  for (auto [slot, input] : llvm::enumerate(inputs)) {
    auto type = cast<RankedTensorType>(input.type);
    auto p = projection(op, slot, rank, type.getRank());
    if (p.carrier)
      continue;
    if (p.start < 0 || p.start + type.getRank() > rank)
      return op->emitOpError("invalid runtime projection");
    if (!input.capacity)
      return 0;
    int64_t variable = input.capacity;
    for (int64_t size : type.getShape())
      if (size > 0)
        variable /= size;
    auto source = extentSource(op->getOperand(slot));
    unsigned origin = origins.try_emplace(source, slot).first->second;
    for (int64_t j = 0; j < type.getRank(); ++j) {
      if (type.isDynamicDim(j))
        suppliers[p.start + j][origin] = variable;
      else if (type.getDimSize(j) != 1)
        suppliers[p.start + j][origin + inputs.size() * (j + 1)] = type.getDimSize(j);
    }
  }
  int64_t total = 1;
  llvm::SmallDenseSet<unsigned, 4> covered;
  for (int64_t i = 0; i < rank; ++i) {
    int64_t factor = result.getDimSize(i);
    if (result.isDynamicDim(i)) {
      factor = 1;
      if (suppliers[i].size() == 1 && !covered.insert(suppliers[i].begin()->first).second)
        continue;
      for (auto [_, bound] : suppliers[i])
        factor = std::max(factor, bound);
    }
    if (factor && total > INT64_MAX / factor)
      return op->emitOpError("broadcast capacity overflow");
    total *= factor;
  }
  return total;
}

// The extents of the operands themselves bound the result further: each axis by its longest supplier, and all of them
// by one operand that has the extents of the result.
BroadcastBound broadcastBound(Operation *op, int64_t rank, ArrayRef<DeviceTensor> inputs) {
  BroadcastBound out;
  SmallVector<int64_t> longest(rank, 1);
  auto unit = [](const DeviceTensor &x, int64_t d) {
    return cast<RankedTensorType>(x.logical).getDimSize(d) == 1;
  };
  auto alike = [](const DeviceTensor &x, int64_t d, const DeviceTensor &y, int64_t e) {
    auto a = cast<RankedTensorType>(x.logical), c = cast<RankedTensorType>(y.logical);
    if (a.isDynamicDim(d) != c.isDynamicDim(e))
      return false;
    return a.isDynamicDim(d) ? x.dimensions[d].low == y.dimensions[e].low && x.dimensions[d].high == y.dimensions[e].high
                             : a.getDimSize(d) == c.getDimSize(e);
  };
  SmallVector<std::pair<const DeviceTensor *, int64_t>> suppliers;
  for (auto [i, x] : llvm::enumerate(inputs)) {
    auto type = dyn_cast_if_present<RankedTensorType>(x.logical);
    if (!type)
      return out;
    auto p = projection(op, i, rank, type.getRank());
    if (p.carrier)
      continue;
    if (p.start < 0 || p.start + type.getRank() > rank ||
        (!type.hasStaticShape() && int64_t(x.dimensions.size()) != type.getRank()))
      return out;
    suppliers.push_back({&x, p.start});
    for (int64_t d = 0; d < type.getRank(); ++d)
      longest[p.start + d] = std::max(longest[p.start + d], x.limit(d));
  }
  out.capacity = 1;
  for (int64_t n : longest)
    if (llvm::MulOverflow(out.capacity, n, out.capacity))
      out.capacity = INT64_MAX;
  // Whether every axis of `y` is one axis of `x` with the same extent, or a unit.
  auto covers = [&](std::pair<const DeviceTensor *, int64_t> x, std::pair<const DeviceTensor *, int64_t> y) {
    const int64_t n = cast<RankedTensorType>(y.first->logical).getRank(), m = cast<RankedTensorType>(x.first->logical).getRank();
    return llvm::all_of(llvm::seq<int64_t>(0, n), [&](int64_t d) {
      const int64_t e = d + y.second - x.second;
      return unit(*y.first, d) || (e >= 0 && e < m && alike(*x.first, e, *y.first, d));
    });
  };
  for (auto x : suppliers)
    if (llvm::all_of(suppliers, [&](auto y) { return covers(x, y); }))
      out.capacity = std::min(out.capacity, x.first->capacity);
  for (auto y : suppliers)
    if (y.first->capacity > 1 &&
        !llvm::all_of(suppliers, [&](auto x) { return x.first->capacity <= 1 || covers(y, x); }))
      out.searched += y.first->capacity;
  return out;
}

LogicalResult DeviceEmitter::dynamicMap(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                        VectorType type, SmallVectorImpl<DeviceValue> &output,
                                        SmallVectorImpl<DeviceValue> &dimensions) {
  auto loc = op->getLoc();
  auto declared = cast<RankedTensorType>(result.type);
  int64_t rank = declared.getRank();
  DeviceWords words(b, loc, lanes);
  auto one = words.integer(1);
  dimensions.assign(rank, one);
  std::map<int64_t, DeviceValue> fixed{{1, one}};
  SmallVector<Projection> plans;
  SmallVector<SmallVector<DeviceValue, 4>, 4> extents;
  Value invalid = words.constant(0);
  for (auto [i, input] : llvm::enumerate(inputs)) {
    auto shape = cast<RankedTensorType>(input.logical);
    auto p = projection(op, i, rank, shape.getRank());
    plans.push_back(p);
    auto &dims = extents.emplace_back();
    if (p.carrier)
      continue;
    if (p.start < 0 || p.start + shape.getRank() > rank || input.capacity > INT32_MAX)
      return op->emitOpError("broadcast input requires a wider address space");
    for (int64_t j = 0; j < shape.getRank(); ++j) {
      if (shape.isDynamicDim(j) && int64_t(input.dimensions.size()) != shape.getRank())
        return op->emitOpError("missing broadcast input extent");
      DeviceValue incoming;
      if (shape.isDynamicDim(j)) {
        incoming = input.dimensions[j];
      } else { // One value for one size, so that equal shapes are recognized.
        auto [it, first] = fixed.try_emplace(shape.getDimSize(j));
        if (first)
          it->second = words.integer(shape.getDimSize(j));
        incoming = it->second;
      }
      dims.push_back(incoming);
      DeviceValue &current = dimensions[p.start + j];
      if (current.low == one.low) {
        current = incoming;
        continue;
      }
      if (shape.getDimSize(j) == 1 || (current.low == incoming.low && current.high == incoming.high))
        continue;
      Value singleton = words.mask(words.equal(current, one));
      Value accept = arith::SelectOp::create(b, loc, singleton, one.low, words.equal(current, incoming));
      accept = arith::SelectOp::create(b, loc, words.mask(words.equal(incoming, one)), one.low, accept);
      invalid = arith::SelectOp::create(b, loc, words.mask(accept), invalid, one.low);
      current = words.select(singleton, incoming, current);
    }
  }
  for (int64_t j = 0; j < rank; ++j)
    if (!declared.isDynamicDim(j)) {
      Value equal = words.mask(words.equal(dimensions[j], words.integer(declared.getDimSize(j))));
      invalid = arith::SelectOp::create(b, loc, equal, invalid, one.low);
    }
  status.include(b, loc, invalid, 1, 2);
  if (!result.capacity)
    return success();
  if (result.capacity > INT32_MAX)
    return op->emitOpError("broadcast output requires a wider address space");
  Value count = ir::volume(words, dimensions, result.capacity).low;
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    SmallVector<int32_t> offsets;
    for (int64_t i = 0; i < lanes; ++i)
      offsets.push_back(std::min(start + i, result.capacity));
    auto axisType = VectorType::get({lanes}, b.getI32Type());
    Value linear = arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(axisType, ArrayRef<int32_t>(offsets)));
    Value active = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, linear, count);
    SmallVector<Value> coords;
    SmallVector<DeviceValue> operands;
    for (auto [slot, input] : llvm::enumerate(inputs)) {
      auto p = plans[slot];
      if (p.carrier) {
        operands.emplace_back();
        continue;
      }
      if (!input.capacity)
        return op->emitOpError("empty broadcast operand with nonempty destination");
      if (input.capacity == 1) {
        operands.push_back(input.read(moves, loc, SmallVector<int64_t>(lanes, 0)));
        continue;
      }
      bool direct = input.capacity >= result.capacity && extents[slot].size() == dimensions.size();
      for (auto [axis, dim] : llvm::enumerate(extents[slot]))
        direct &= dim.low == dimensions[p.start + axis].low && dim.high == dimensions[p.start + axis].high;
      if (direct) {
        operands.push_back(input.at(start / lanes));
        continue;
      }
      if (coords.empty()) {
        coords.resize(rank);
        Value rest = linear;
        for (int64_t d = rank - 1; d > 0; --d)
          std::tie(rest, coords[d]) = splitOffset(b, loc, words, rest, dimensions[d].low, result.capacity);
        coords[0] = rest;
      }
      Value address = words.constant(0);
      for (auto [axis, dim] : llvm::enumerate(extents[slot])) {
        Value singleton = words.mask(words.equal(dim, one));
        Value digit = arith::SelectOp::create(b, loc, singleton, words.constant(0), coords[p.start + axis]);
        Value base = arith::MulIOp::create(b, loc, address, dim.low);
        address = arith::AddIOp::create(b, loc, base, digit);
      }
      DeviceValue chosen;
      for (int64_t i = 0; i < input.capacity; ++i) {
        auto sample = input.read(moves, loc, SmallVector<int64_t>(lanes, i));
        if (i) {
          Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, address, words.constant(i));
          sample = words.select(hit, sample, chosen);
        }
        chosen = sample;
      }
      operands.push_back(chosen);
    }
    auto value = emitPointwise(b, op, operands, type);
    if (failed(value))
      return failure();
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    output.push_back(words.select(active, *value, {zero, value->high ? zero : Value()}));
  }
  return success();
}
} // namespace tspc::ir
