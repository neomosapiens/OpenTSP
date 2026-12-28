#include "DeviceCompact.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
// A row is padded to a power of two. Small rows share a vector, and a
// larger row occupies a power-of-two number of vectors. Every comparator
// can therefore find its partner with one XOR, even on non-power-of-two
// machine widths.
struct Item {
  DeviceValue value, key;
  Value index;
};

struct RankNetwork {
  DeviceEmitter &e;
  OpBuilder &b;
  Location loc;
  DeviceWords words;
  int64_t width, inner, rows, padded = 1, chunk;
  bool largest, unsignedKey, floating, nanLast = false;
  bool carried; // The value is not its own key.
  SmallVector<Item, 4> parts;

  RankNetwork(DeviceEmitter &e, Location loc, Type type, int64_t width, int64_t inner,
              int64_t rows, bool largest)
      : e(e), b(e.b), loc(loc), words(b, loc, e.lanes), width(width), inner(inner), rows(rows),
        largest(largest), unsignedKey(type.isUnsignedInteger()), floating(isa<FloatType>(type)), carried(floating) {
    while (padded < width)
      padded *= 2;
    if (padded <= e.lanes)
      chunk = e.lanes / padded * padded;
    else {
      chunk = 1;
      while (chunk * 2 <= e.lanes)
        chunk *= 2;
    }
  }

  Value vector(ArrayRef<int32_t> values) {
    auto type = VectorType::get({e.lanes}, b.getI32Type());
    return arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(type, values));
  }

  // Compare floating values through a monotone signed key. Both zero
  // encodings tie. NaNs form one class above +inf. Preserve original bits
  // separately so a tie never canonicalizes the chosen result.
  DeviceValue key(DeviceValue x) {
    if (!floating)
      return x;
    if (x.high) {
      Value zero = words.constant(0), one = words.constant(1);
      Value limit = words.constant(INT32_MAX), infHi = words.constant(0x7ff00000);
      Value magHi = arith::AndIOp::create(b, loc, x.high, limit);
      Value magLo = x.low;
      Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, zero);
      Value loZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, magLo, zero);
      Value borrow = arith::SelectOp::create(b, loc, loZero, zero, one);
      Value negLo = arith::SubIOp::create(b, loc, zero, magLo);
      Value negHi = arith::SubIOp::create(b, loc, arith::SubIOp::create(b, loc, zero, magHi), borrow);
      Value signedLo = arith::SelectOp::create(b, loc, negative, negLo, magLo);
      Value signedHi = arith::SelectOp::create(b, loc, negative, negHi, magHi);
      Value hiGtInf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, infHi, magHi);
      Value hiEqInf = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, magHi, infHi));
      Value hiEqInfAndLoNz = arith::SelectOp::create(b, loc, loZero, zero, hiEqInf);
      Value isNaN = words.mask(arith::SelectOp::create(b, loc, hiGtInf, one, hiEqInfAndLoNz));
      Value nanLo = nanLast ? zero : words.constant(-1);
      Value nanHi = nanLast ? words.constant(INT32_MIN) : limit;
      Value outLo = arith::SelectOp::create(b, loc, isNaN, nanLo, signedLo);
      Value outHi = arith::SelectOp::create(b, loc, isNaN, nanHi, signedHi);
      return {outLo, outHi};
    }
    Value v = x.low;
    if (cast<VectorType>(v.getType()).getElementType().isF16())
      v = arith::ExtFOp::create(b, loc, VectorType::get({e.lanes}, b.getF32Type()), v);
    Value bits = arith::BitcastOp::create(b, loc, VectorType::get({e.lanes}, b.getI32Type()), v);
    Value zero = words.constant(0), limit = words.constant(INT32_MAX);
    Value magnitude = arith::AndIOp::create(b, loc, bits, limit);
    Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, bits, zero);
    Value negated = arith::SubIOp::create(b, loc, zero, magnitude);
    Value signedKey = arith::SelectOp::create(b, loc, negative, negated, magnitude);
    Value nan = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(0x7f800000), magnitude);
    return DeviceValue(arith::SelectOp::create(b, loc, nan, nanLast ? words.constant(INT32_MIN) : limit, signedKey));
  }

  void pack(const DeviceTensor &x, const DeviceTensor *keys = nullptr) {
    for (int64_t base = 0; base < rows * padded; base += chunk) {
      SmallVector<int32_t> index(e.lanes, INT32_MAX);
      SmallVector<int64_t> offsets;
      for (int64_t i = base; i < std::min(base + chunk, rows * padded); ++i) {
        int64_t row = i / padded, pos = i % padded;
        if (pos < width)
          index[i - base] = pos;
        offsets.push_back((row / inner * width + std::min(pos, width - 1)) * inner + row % inner);
      }
      DeviceValue x0 = x.read(e.moves, loc, offsets);
      Item item{x0, keys ? keys->read(e.moves, loc, offsets) : key(x0), vector(index)};
      if (width != padded) {
        // A genuine extremum beats padding by its smaller original index.
        Value hi = words.constant(unsignedKey ? (largest ? 0 : -1) : (largest ? INT32_MIN : INT32_MAX));
        DeviceValue worst(hi);
        if (item.key.high)
          worst = {words.constant(largest ? 0 : -1), hi};
        Value invalid = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, item.index, words.constant(INT32_MAX));
        item.key = words.select(invalid, worst, item.key);
        if (!carried)
          item.value = item.key;
      }
      parts.push_back(item);
    }
  }

  Item partner(const Item &item, int64_t distance, int64_t count) {
    SmallVector<int64_t> offsets;
    for (int64_t i = 0; i < count; ++i)
      offsets.push_back(i ^ distance);
    auto move = [&](Value v) { return e.moves.take(loc, ArrayRef<Value>(v), offsets); };
    DeviceValue k(move(item.key.low));
    if (item.key.high)
      k.high = move(item.key.high);
    DeviceValue val = k;
    if (carried) {
      val = DeviceValue(move(item.value.low));
      if (item.value.high)
        val.high = move(item.value.high);
    }
    return {val, k, move(item.index)};
  }

  Value better(Item a, Item c) {
    Value tie = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a.index, c.index);
    Value order = largest ? words.less(c.key, a.key, unsignedKey) : words.less(a.key, c.key, unsignedKey);
    Value same = words.mask(words.equal(a.key, c.key));
    return arith::SelectOp::create(b, loc, same, words.predicate(tie), order);
  }

  Item choose(Value mask, Item a, Item c) {
    DeviceValue k = words.select(mask, a.key, c.key);
    Value index = arith::SelectOp::create(b, loc, mask, a.index, c.index);
    return {carried ? words.select(mask, a.value, c.value) : k, k, index};
  }

  void sort() {
    for (int64_t span = 2; span <= padded; span *= 2) {
      for (int64_t distance = span / 2; distance; distance /= 2) {
        for (auto [slot, item] : llvm::enumerate(parts)) {
          int64_t base = slot * chunk;
          if (distance >= chunk) {
            if (base & distance)
              continue;
            Item &other = parts[slot ^ (distance / chunk)];
            Value mask = words.mask(better(item, other));
            Item first = choose(mask, item, other), last = choose(mask, other, item);
            // The final merge in each row must have the same direction.
            bool reverse = (base % padded) & span;
            item = reverse ? last : first;
            other = reverse ? first : last;
            continue;
          }
          int64_t count = std::min(chunk, rows * padded - base);
          Item other = partner(item, distance, count);
          SmallVector<int32_t> direction(e.lanes, 0);
          for (int64_t i = 0; i < count; ++i)
            direction[i] = bool(((base + i) % padded) & span) == bool((base + i) & distance);
          Value mask = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, better(item, other), vector(direction));
          item = choose(mask, item, other);
        }
      }
    }
  }

  void unpack(DeviceValue k, int64_t fixed, int64_t capacity, SmallVectorImpl<DeviceValue> &output) {
    DeviceTensor values, indices;
    for (Item item : parts) {
      values.append(item.value);
      indices.append(item.index);
    }
    SmallVector<DeviceValue> positions;
    Value zero = words.constant(0);
    for (int64_t start = 0; start < capacity; start += e.lanes) {
      DeviceValue data;
      Value idx;
      for (int64_t n = fixed ? fixed : width; n >= (fixed ? fixed : 1) && start < rows * n; --n) {
        SmallVector<int64_t> offsets;
        for (int64_t pos = start; pos < std::min(start + e.lanes, rows * n); ++pos) {
          int64_t row = pos / (n * inner) * inner + pos % inner;
          int64_t logical = row * padded + pos / inner % n;
          offsets.push_back(logical / chunk * e.lanes + logical % chunk);
        }
        DeviceValue v = values.read(e.moves, loc, offsets);
        Value i = indices.read(e.moves, loc, offsets).low;
        if (!fixed) {
          Value active = words.mask(words.equal(k, words.integer(n)));
          if (int64_t(offsets.size()) < e.lanes)
            active = arith::SelectOp::create(b, loc, e.laneMask(loc, 0, offsets.size()), active, e.laneMask(loc, 0, 0));
          if (!idx) {
            idx = zero;
            auto type = cast<VectorType>(v.low.getType());
            Value empty = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
            data = {empty, v.high ? zero : Value()};
          }
          v = words.select(active, v, data);
          i = arith::SelectOp::create(b, loc, active, i, idx);
        }
        data = v;
        idx = i;
      }
      output.push_back(data);
      positions.emplace_back(idx, zero);
    }
    llvm::append_range(output, positions);
  }
};
} // namespace

DeviceOrder sortByKey(DeviceEmitter &e, Location loc, const DeviceTensor &keys, const DeviceTensor &values, int64_t size,
                      bool unsignedKey) {
  auto kind = unsignedKey ? IntegerType::Unsigned : IntegerType::Signless;
  RankNetwork net(e, loc, IntegerType::get(e.b.getContext(), 32, kind), size, 1, 1, /*largest=*/false);
  net.carried = true;
  net.pack(values, &keys);
  net.sort();
  DeviceTensor by, carried, at;
  for (const Item &item : net.parts) {
    by.append(item.key);
    carried.append(item.value);
    at.append(item.index);
  }
  DeviceOrder result;
  for (int64_t start = 0; start < size; start += e.lanes) {
    SmallVector<int64_t> offsets;
    for (int64_t i = start; i < std::min(start + e.lanes, size); ++i)
      offsets.push_back(i / net.chunk * e.lanes + i % net.chunk);
    result.keys.append(by.read(e.moves, loc, offsets));
    result.values.append(carried.read(e.moves, loc, offsets));
    result.positions.push_back(at.read(e.moves, loc, offsets).low);
  }
  return result;
}

LogicalResult DeviceEmitter::selectRows(Operation *op, const DeviceTensor &x, DeviceShape dest,
                                       SmallVectorImpl<DeviceValue> &output) {
  auto type = cast<RankedTensorType>(x.logical);
  auto program = cast<kernel::ServingOp>(op).getProgram();
  bool mask = program.getAs<StringAttr>("kernel") == "topk_mask";
  int64_t k = mask ? program.getAs<DictionaryAttr>("attributes").getAs<IntegerAttr>("k").getInt() : 1;
  if (!type.hasStaticShape() || type.getRank() != 2 || !type.getElementType().isF32())
    return op->emitOpError("invalid ranking operand");
  int64_t width = type.getDimSize(1), rows = type.getDimSize(0);
  if (k < 1 || k > width || width > INT32_MAX || dest.capacity != rows * (mask ? width : 2))
    return op->emitOpError("invalid serving rank domain");
  if (!rows)
    return success();
  Location loc = op->getLoc();
  RankNetwork network(*this, loc, b.getF32Type(), width, 1, rows, true);
  if (rows > INT64_MAX / network.padded)
    return op->emitOpError("padded ranking capacity overflow");
  network.nanLast = mask;
  network.pack(x);
  network.sort();
  SmallVector<DeviceValue> ranked;
  network.unpack({}, k, k * rows, ranked);
  DeviceTensor selected[2];
  auto fp = VectorType::get({lanes}, b.getF32Type());
  for (size_t i = 0; i < ranked.size() / 2; ++i) {
    selected[0].append(ranked[i]);
    Value index = ranked[i + ranked.size() / 2].low;
    selected[1].append(mask ? index : Value(arith::SIToFPOp::create(b, loc, fp, index)));
  }
  for (int64_t start = 0; start < dest.capacity; start += lanes) {
    auto end = std::min(dest.capacity, start + lanes);
    if (!mask) {
      SmallVector<std::pair<int64_t, int64_t>> parts;
      for (int64_t i = start; i < end; ++i)
        parts.emplace_back(i % 2, i / 2);
      output.push_back(assemble(loc, selected, parts));
      continue;
    }
    SmallVector<int32_t> positions(lanes);
    for (int64_t i = start; i < end; ++i)
      positions[i - start] = i % width;
    Value axis = network.vector(positions);
    Value found = network.words.constant(0);
    for (int64_t j = 0; j < k; ++j) {
      SmallVector<int64_t> offsets;
      for (int64_t i = start; i < end; ++i)
        offsets.push_back(i / width * k + j);
      Value idx = selected[1].read(moves, loc, offsets).low;
      Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, idx, axis);
      found = arith::SelectOp::create(b, loc, hit, network.words.constant(1), found);
    }
    output.emplace_back(Value(arith::SIToFPOp::create(b, loc, fp, found)));
  }
  return success();
}

LogicalResult DeviceEmitter::rank(Operation *op, ArrayRef<DeviceTensor> inputs, ArrayRef<DeviceShape> results,
                                  SmallVectorImpl<DeviceValue> &output, SmallVectorImpl<DeviceValue> &dimensions) {
  if (inputs.empty() || inputs.size() > 2 || results.size() != 2)
    return op->emitOpError("expected ranking data, length and two results");
  DeviceParameters p(op);
  auto x = cast<RankedTensorType>(inputs.front().logical);
  int64_t axis = p.integer("axis", -1);
  if (axis < 0)
    axis += x.getRank();
  if (!x.hasStaticShape() || axis < 0 || axis >= x.getRank())
    return op->emitOpError("ranking requires a resolved input domain");
  int64_t width = x.getDimSize(axis);
  if (!width || width > INT32_MAX)
    return op->emitOpError("ranking requires a nonempty addressable row");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  int64_t fixed = 0;
  DeviceValue k;
  if (inputs.size() == 2) {
    auto length = cast<RankedTensorType>(inputs[1].logical);
    if (length.getShape() != ArrayRef<int64_t>{1} || !length.getElementType().isInteger(64))
      return op->emitOpError("expected one signed ranking length");
    k = inputs[1].read(moves, loc, SmallVector<int64_t>(lanes, 0));
    if (auto v = p.integers(1); succeeded(v) && v->size() == 1)
      fixed = v->front();
  } else {
    fixed = p.integer("k", 0);
    k = words.integer(fixed);
  }
  Value below = words.less(k, words.integer(1)), above = words.less(words.integer(width), k);
  Value invalid = arith::AddIOp::create(b, loc, below, above);
  int64_t rows = inputs.front().capacity / width;
  for (auto result : results) {
    auto type = cast<RankedTensorType>(result.type);
    if (type.getRank() != x.getRank())
      return op->emitOpError("ranking result rank mismatch");
    for (int64_t d = 0; d < x.getRank(); ++d) {
      if (type.isDynamicDim(d))
        continue;
      if (d != axis) {
        if (type.getDimSize(d) != x.getDimSize(d))
          return op->emitOpError("ranking result shape mismatch");
      } else {
        fixed = type.getDimSize(d);
        Value same = words.mask(words.equal(k, words.integer(fixed)));
        invalid = arith::SelectOp::create(b, loc, same, invalid, words.constant(1));
      }
    }
  }
  status.include(b, loc, invalid, 1, 2);
  for (int64_t d = 0; d < x.getRank(); ++d)
    dimensions.push_back(d == axis ? k : words.integer(x.getDimSize(d)));
  if (fixed < 0 || fixed > width || results.front().capacity != results.back().capacity ||
      results.front().capacity != rows * (fixed ? fixed : width))
    return op->emitOpError("ranking capacity mismatch");
  if (!rows)
    return success();
  auto tail = x.getShape().drop_front(axis + 1);
  int64_t inner = std::accumulate(tail.begin(), tail.end(), int64_t{1}, std::multiplies<>());
  RankNetwork net(*this, loc, x.getElementType(), width, inner, rows, p.integer("largest", 1));
  if (rows > INT64_MAX / net.padded)
    return op->emitOpError("padded ranking capacity overflow");
  net.pack(inputs.front());
  net.sort();
  net.unpack(k, fixed, results.front().capacity, output);
  return success();
}
} // namespace tspc::ir
