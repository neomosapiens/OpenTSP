#include "DeviceSelection.h"
#include "DeviceArithmetic.h"
#include "DeviceCompact.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"
#include "tspc/IR/Facts.h"

using namespace mlir;
namespace tspc::ir {
namespace {
// An indexed result has its own rank, capacity and runtime extent vector.
// In particular the inverse map has the input width even when the list of
// first occurrences has a much smaller live count.
struct Selection : DeviceVectors {
  Operation *op;
  const DeviceTensor &x;
  DeviceParameters params;
  DeviceValue zero;
  Value no, yes;
  SmallVector<int64_t> dims;
  int64_t axis = 0, n = 0, outer = 1, inner = 1;
  DeviceValue count;
  SmallVector<Value> keep;
  SmallVector<DeviceValue> ranks, counts;
  // The results by field, if they were moved as whole arrays.
  bool compacted = false;
  std::map<int64_t, DeviceTensor> flat;

  Selection(DeviceEmitter &e, Operation *op, const DeviceTensor &x)
      : DeviceVectors(e, op->getLoc()), op(op), x(x), params(op), zero(words.integer(0)),
        no(zero.low), yes(words.constant(1)), count(zero) {}

  Value pick(Value condition, Value a, Value d) { return select(words.mask(condition), a, d); }
  DeviceValue pick(Value condition, DeviceValue a, DeviceValue d) { return words.select(words.mask(condition), a, d); }
  DeviceValue test(Value predicate) { return {predicate, no}; }
  Value negate(Value predicate) { return arith::SubIOp::create(b, loc, yes, predicate); }
  DeviceValue read(const DeviceTensor &source, int64_t i) {
    return source.read(e.moves, loc, SmallVector<int64_t>(lanes, i));
  }

  LogicalResult domain() {
    auto t = cast<RankedTensorType>(x.logical);
    if (!t.hasStaticShape())
      return op->emitOpError("selection needs bounded input rows");
    axis = params.integer("axis", INT64_MIN);
    if (axis == INT64_MIN) {
      axis = 0;
      dims = {x.capacity};
    } else {
      dims.assign(t.getShape());
      if (axis < 0)
        axis += t.getRank();
      if (axis < 0 || axis >= t.getRank())
        return op->emitOpError("invalid selection axis");
    }
    n = dims[axis];
    if (x.capacity) {
      for (int64_t i = 0; i < axis; ++i)
        outer *= dims[i];
      for (size_t i = axis + 1; i < dims.size(); ++i)
        inner *= dims[i];
    } else {
      outer = 0;
    }
    return success();
  }

  // The elements of the kept rows keep their order in the flat result.
  void compress(const DeviceTensor &condition) {
    const int64_t given = std::min(n, condition.capacity);
    n = given;
    compacted = true;
    if (!given)
      return;
    SmallVector<Value> rows = flattened(condition, given).low;
    DeviceArrays(e, loc, given).count(DeviceArrays(e, loc, given).inside(rows), &count.low);
    if (!x.capacity)
      return;
    SmallVector<Value> flags;
    for (int64_t start = 0; start < x.capacity; start += lanes) {
      SmallVector<int64_t> offsets;
      SmallVector<bool> known(lanes, false);
      for (int64_t i = start; i < std::min(start + lanes, x.capacity); ++i) {
        int64_t row = i / inner % dims[axis];
        known[i - start] = row < given;
        offsets.push_back(std::min(row, given - 1));
      }
      Value flag = condition.read(e.moves, loc, offsets).low;
      if (llvm::is_contained(known, false)) {
        Value valid = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()),
                                                                              ArrayRef<bool>(known)));
        flag = select(valid, flag, no);
      }
      flags.push_back(flag);
    }
    DeviceCompaction front(e, loc, flags, x.capacity);
    flat[0] = packed(front, flattened(x, x.capacity));
  }

  DeviceTensor flattened(const DeviceTensor &from, int64_t size) {
    DeviceTensor all;
    for (int64_t start = 0; start < size; start += lanes)
      all.append(take(from, start, std::min(start + lanes, size), [](int64_t i) { return i; }));
    return all;
  }
  static DeviceTensor packed(DeviceCompaction &front, DeviceTensor x) {
    x.low = front.apply(std::move(x.low));
    if (!x.high.empty())
      x.high = front.apply(std::move(x.high));
    return x;
  }
  // A monotone integer key per component orders finite floats, ties
  // signed zeros, and puts NaNs after +inf. Select payloads separately
  // so the first occurrence retains its representation.
  DeviceValue key(DeviceValue v) {
    auto t = cast<ShapedType>(x.logical).getElementType();
    if (t.isInteger())
      return v;
    if (t.isF64()) {
      Value magnitude = arith::AndIOp::create(b, loc, v.high, words.constant(INT32_MAX));
      DeviceValue a(v.low, magnitude);
      auto signedKey = pick(words.less(v.high, no), words.negate(a), a);
      return pick(words.less(words.integer(INT64_C(0x7ff0000000000000)), a), words.integer(INT64_MAX), signedKey);
    }
    Value data = DeviceArithmetic(b, loc, lanes, t).extend(v).low;
    Value raw = arith::BitcastOp::create(b, loc, no.getType(), data);
    Value mag = arith::AndIOp::create(b, loc, raw, words.constant(INT32_MAX));
    Value signedKey = pick(words.less(raw, no), words.negate(mag).low, mag);
    return pick(words.less(words.constant(0x7f800000), mag), words.constant(INT32_MAX), signedKey);
  }

  // Sort the elements. The first of each run of equal keys is the first occurrence, because equal keys keep the
  // order of their positions.
  void uniqueElements(bool wantInverse) {
    compacted = true;
    if (!n)
      return;
    const bool isUnsigned = cast<ShapedType>(x.logical).getElementType().isUnsignedInteger();
    const bool sorted = params.integer("sorted", 1);
    DeviceArrays all(e, loc, n);
    using Array = DeviceArrays::Array;
    auto tensorOf = [](ArrayRef<Value> low) {
      DeviceTensor t;
      t.low.assign(low.begin(), low.end());
      return t;
    };
    // The elements of `values` in the order of the distinct positions `at`.
    auto routed = [&](ArrayRef<Value> at, ArrayRef<Value> values) -> Array {
      return sortByKey(e, loc, tensorOf(at), tensorOf(values), n, false).values.low;
    };
    DeviceTensor source = flattened(x, n), keys;
    for (size_t v = 0; v < source.low.size(); ++v)
      keys.append(key(source.at(v)));
    DeviceOrder order = sortByKey(e, loc, keys, source, n, isUnsigned);
    Array before = all.moved(order.keys.low, -1), beforeHigh, first, here = all.positions();
    if (!order.keys.high.empty())
      beforeHigh = all.moved(order.keys.high, -1);
    for (size_t v = 0; v < before.size(); ++v) {
      Value same = words.equal(order.keys.at(v), {before[v], beforeHigh.empty() ? Value() : beforeHigh[v]});
      if (!v)
        same = select(e.laneMask(loc, 0, 1), no, same);
      first.push_back(negate(same));
    }
    first = all.inside(first);
    // The end of a run is the start of the next one.
    Array ends;
    for (auto [flag, start] : llvm::zip_equal(first, here))
      ends.push_back(pick(flag, start, no));
    ends = all.fill(all.moved(ends, 1), /*fromRight=*/true);
    Array frequency;
    for (auto [flag, start, end] : llvm::zip_equal(first, here, ends)) {
      Value none = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, end, no);
      Value stop = select(none, words.constant(int32_t(n)), end);
      frequency.push_back(pick(flag, arith::SubIOp::create(b, loc, stop, start), no));
    }
    Array flags = first, firsts = order.positions;
    DeviceTensor values = order.values;
    if (!sorted) {
      frequency = routed(order.positions, frequency);
      flags.clear();
      for (Value f : frequency)
        flags.push_back(negate(words.equal(f, no)));
      firsts = here;
      values = source;
    }
    DeviceCompaction front(e, loc, flags, n);
    count = {front.total, no};
    flat[0] = packed(front, values);
    flat[1] = tensorOf(front.apply(firsts));
    flat[3] = tensorOf(front.apply(frequency));
    if (!wantInverse)
      return;
    Array numbers = all.count(all.inside(flags)); // from 1
    if (!sorted) {
      // Bring the number of each first occurrence to the start of its run, and copy it to the rest of the run.
      for (auto [number, flag] : llvm::zip_equal(numbers, flags))
        number = pick(flag, number, no);
      numbers = all.fill(routed(routed(order.positions, here), numbers), /*fromRight=*/false);
    }
    for (Value &number : numbers)
      number = arith::SubIOp::create(b, loc, number, yes);
    flat[2] = tensorOf(routed(order.positions, numbers));
  }

  void unique() {
    bool isUnsigned = cast<ShapedType>(x.logical).getElementType().isUnsignedInteger();
    bool sorted = params.integer("sorted", 1);
    SmallVector<DeviceValue> keys;
    for (int64_t i = 0; i < x.capacity; ++i)
      keys.push_back(key(read(x, i)));
    // Lexicographic comparison traverses the complete slice on both
    // sides of the axis. The last comparison emitted is the first
    // differing component in source order.
    SmallVector<SmallVector<Value, 4>> before(n, SmallVector<Value, 4>(n, no));
    SmallVector<SmallVector<Value, 4>> same(n, SmallVector<Value, 4>(n, yes));
    for (int64_t a = 0; a < n; ++a) {
      Value first = yes;
      for (int64_t d = 0; d < a; ++d) {
        auto compare = [&](int64_t p, int64_t q) {
          auto u = keys[p], v = keys[q];
          Value equal = words.equal(u, v);
          if (sorted) {
            before[a][d] = pick(equal, before[a][d], words.less(u, v, isUnsigned));
            before[d][a] = pick(equal, before[d][a], words.less(v, u, isUnsigned));
          }
          same[a][d] = pick(equal, same[a][d], no);
        };
        for (int64_t j = outer; j--;)
          for (int64_t k = inner; k--;)
            compare((j * n + a) * inner + k, (j * n + d) * inner + k);
        same[d][a] = same[a][d];
        first = pick(same[a][d], no, first);
      }
      keep.push_back(first);
      count = words.plus(count, test(first));
    }
    for (int64_t i = 0; i < n; ++i) {
      DeviceValue rank = zero, frequency = zero;
      for (int64_t j = 0; j < n; ++j) {
        Value earlier = sorted ? before[j][i] : (j < i ? yes : no);
        rank = words.plus(rank, test(pick(earlier, keep[j], no)));
        frequency = words.plus(frequency, test(same[j][i]));
      }
      if (!sorted)
        for (int64_t j = 0; j < i; ++j)
          rank = pick(same[j][i], ranks[j], rank);
      ranks.push_back(rank);
      counts.push_back(frequency);
    }
  }

  // In a compact result the outer stride is live. Address only known
  // source slices and select by their destination ordinal on the device.
  LogicalResult emit(DeviceTensor &dest, RankedTensorType t, int64_t field) {
    bool data = field == 0, inverse = field == 2;
    int64_t selected = data ? axis : 0;
    auto shape = data ? dims : SmallVector<int64_t>{n};
    if (t.getRank() != int64_t(shape.size()))
      return op->emitOpError("invalid filter result rank");
    shape[selected] = n;
    dest.logical = t;
    for (auto [d, extent] : llvm::enumerate(t.getShape())) {
      auto actual = int64_t(d) == selected && !inverse ? count : words.integer(shape[d]);
      if (!t.hasStaticShape())
        dest.dimensions.push_back(actual);
      if (extent < 0)
        continue;
      if (int64_t(d) == selected && !inverse) {
        e.status.include(b, loc, negate(words.equal(count, words.integer(extent))), 1, 2);
        shape[d] = extent;
      } else if (shape[d] != extent) {
        return op->emitOpError("inconsistent filter result dimension");
      }
    }
    dest.capacity = llvm::is_contained(shape, 0) ? 0 : 1;
    for (auto size : shape) {
      if (size && dest.capacity > INT64_MAX / size)
        return op->emitOpError("filter result volume overflow");
      dest.capacity *= size;
    }
    Value blank = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, t)));
    const DeviceValue nothing(blank, t.getElementType().isInteger(64) || t.getElementType().isF64() ? blank : Value());
    if (compacted) {
      const DeviceTensor &made = flat[field];
      for (size_t v = 0; int64_t(v) * lanes < dest.capacity; ++v) {
        DeviceValue item = v < made.low.size() ? made.at(v) : nothing;
        if (nothing.high && !item.high)
          item.high = no;
        dest.append(item);
      }
      return success();
    }
    for (int64_t start = 0; start < dest.capacity; start += lanes) {
      int64_t end = std::min(start + lanes, dest.capacity);
      if (inverse) {
        auto item = ranks[start];
        for (int64_t j = start + 1; j < end; ++j)
          item = words.select(e.laneMask(loc, j - start, j - start + 1), ranks[j], item);
        dest.append(item);
        continue;
      }
      int64_t stride = data ? inner : 1;
      auto part = [&](unsigned shift) -> Value {
        SmallVector<int32_t> values(lanes);
        for (int64_t i = start; i < end; ++i)
          values[i - start] = int32_t((i / stride) >> shift);
        return arith::ConstantOp::create(b, loc,
            DenseIntElementsAttr::get(cast<VectorType>(no.getType()), ArrayRef<int32_t>(values)));
      };
      DeviceValue target(part(0), part(32));
      DeviceValue item = nothing;
      auto base = zero;
      for (int64_t row = 0; row < (data ? outer : 1); ++row) {
        for (int64_t i = 0; i < n; ++i) {
          auto match = pick(keep[i], words.equal(words.plus(base, ranks[i]), target), no);
          DeviceValue source;
          if (data)
            source = take(x, start, end, [&](int64_t j) { return (row * dims[axis] + i) * stride + j % stride; });
          else
            source = field == 1 ? words.integer(i) : counts[i];
          item = pick(match, source, item);
        }
        base = words.plus(base, count);
      }
      dest.append(item);
    }
    return success();
  }
};
} // namespace

Lowered selectRows(DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs,
                   ArrayRef<DeviceShape> outputs) {
  bool unique = singleStep(op) == "deduplicate";
  if (inputs.size() != (unique ? 1u : 2u) ||
      (!unique && !cast<ShapedType>(inputs[1].logical).hasStaticShape()))
    return op->emitOpError("invalid selection inputs");
  Selection select(device, op, inputs[0]);
  if (failed(select.domain()))
    return failure();
  bool wantInverse = false;
  for (size_t i = 0; i < outputs.size(); ++i)
    wantInverse |= sourceResult(op, i) == 2;
  if (unique && select.outer * select.inner == 1)
    select.uniqueElements(wantInverse);
  else if (unique)
    select.unique();
  else
    select.compress(inputs[1]);
  DeviceResults result;
  for (auto [i, shape] : llvm::enumerate(outputs)) {
    auto slot = sourceResult(op, i);
    if (slot < 0 || slot > (unique ? 3 : 0) ||
        failed(select.emit(result.emplace_back(), cast<RankedTensorType>(shape.type), slot)))
      return failure();
  }
  return result;
}
} // namespace tspc::ir
