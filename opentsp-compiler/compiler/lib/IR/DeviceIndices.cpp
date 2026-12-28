#include "DeviceArithmetic.h"
#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"

using namespace mlir;
namespace tspc::ir {
namespace {
using Dims = SmallVector<int64_t>;
using Shape = ArrayRef<int64_t>;

FailureOr<int64_t> product(Shape shape) {
  if (llvm::is_contained(shape, 0))
    return 0;
  int64_t count = 1;
  for (int64_t n : shape) {
    if (n <= 0 || count > INT64_MAX / n)
      return failure();
    count *= n;
  }
  return count;
}

// Exact IEEE-754 ordered less-than (x < y) for binary64 word pairs (low, high),
// returning an i1 mask directly (avoiding i1<->i32 predicate boxing).
// Matches DeviceDouble::compare("lt", x, y) bit-for-bit on every IEEE-754 input:
// - finite values and +/-inf via a signed 64-bit monotonic order key (sub/select)
// - +/-0.0 compare equal (0 when |x| == 0 && |y| == 0)
// - any NaN (quiet or signaling, either sign, any payload) returns 0
static Value orderedLessF64(OpBuilder &b, Location loc, DeviceWords &words, DeviceValue x, DeviceValue y) {
  Value zero = words.constant(0);
  Value negOne = words.constant(-1);
  Value signBit = words.constant(INT32_MIN);
  Value magMask = words.constant(INT32_MAX);
  Value infHi = words.constant(0x7ff00000);

  Value negX = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, zero);
  Value negY = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, y.high, zero);
  Value axHi = arith::AndIOp::create(b, loc, x.high, magMask);
  Value ayHi = arith::AndIOp::create(b, loc, y.high, magMask);

  // Sign-magnitude -> strictly monotonic signed 64-bit order key per lane.
  Value kxHi = arith::SelectOp::create(b, loc, negX, arith::SubIOp::create(b, loc, negOne, axHi), axHi);
  Value kyHi = arith::SelectOp::create(b, loc, negY, arith::SubIOp::create(b, loc, negOne, ayHi), ayHi);
  Value kxLo = arith::SelectOp::create(b, loc, negX, arith::SubIOp::create(b, loc, negOne, x.low), x.low);
  Value kyLo = arith::SelectOp::create(b, loc, negY, arith::SubIOp::create(b, loc, negOne, y.low), y.low);

  Value hiEq = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, kxHi, kyHi);
  Value hiLt = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, kxHi, kyHi);
  Value loLt = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                     arith::AddIOp::create(b, loc, kxLo, signBit),
                                     arith::AddIOp::create(b, loc, kyLo, signBit));
  Value keyLt = arith::OrIOp::create(b, loc, hiLt, arith::AndIOp::create(b, loc, hiEq, loLt));

  // +/-0.0 compare equal (OLT(-0.0, +0.0) == false).
  Value anyNz = arith::OrIOp::create(b, loc, arith::OrIOp::create(b, loc, axHi, ayHi),
                                     arith::OrIOp::create(b, loc, x.low, y.low));
  Value notBothZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, anyNz, zero);

  // Unordered when either operand has |x| > 0x7ff00000_00000000 (any NaN sign/payload).
  Value maxHi = arith::MaxSIOp::create(b, loc, axHi, ayHi);
  Value notNanHi = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, maxHi, infHi);
  Value nanLoX = arith::SelectOp::create(
      b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, axHi, infHi), x.low, zero);
  Value nanLoY = arith::SelectOp::create(
      b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ayHi, infHi), y.low, zero);
  Value notNanLo = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                         arith::OrIOp::create(b, loc, nanLoX, nanLoY), zero);

  return arith::AndIOp::create(b, loc, arith::AndIOp::create(b, loc, keyLt, notBothZero),
                               arith::AndIOp::create(b, loc, notNanHi, notNanLo));
}

// A tuple addresses a contiguous suffix of the data. An element index
// substitutes one axis, retaining the other coordinates of the query.
// Reads and writes use the same normalized keys and validity checks.
struct Indices : DeviceVectors {
  Operation *op;
  const DeviceTensor &data;
  const DeviceTensor &index;
  const DeviceTensor *updates;
  DeviceParameters p;
  Shape dims, queries;
  int64_t axis = 0, count = 0, width = 0, inner = 0, combinations = 0, perBatch = 0;
  bool tuple;
  DeviceResults columns;

  Indices(DeviceEmitter &emitter, Operation *op, ArrayRef<DeviceTensor> inputs)
      : DeviceVectors(emitter, op->getLoc()), op(op), data(inputs[0]), index(inputs[1]),
        updates(inputs.size() == 3 ? &inputs[2] : nullptr), p(op), tuple(singleStep(op).ends_with("tuples")) {}

  LogicalResult bind(DeviceShape result) {
    auto a = cast<RankedTensorType>(data.logical), k = cast<RankedTensorType>(index.logical);
    auto out = cast<RankedTensorType>(result.type);
    auto dest = updates ? cast<RankedTensorType>(updates->logical) : out;
    if (!a.hasStaticShape() || !k.hasStaticShape() || !dest.hasStaticShape() || (updates && a != out) ||
        a.getElementType() != dest.getElementType())
      return op->emitOpError("unresolved data, index or update domain");
    dims = a.getShape();
    queries = k.getShape();
    if (tuple) {
      axis = p.integer("batch_dims", 0);
      if (queries.empty() || axis < 0 || axis >= k.getRank() || axis >= a.getRank() ||
          queries.take_front(axis) != dims.take_front(axis))
        return op->emitOpError("inconsistent tuple batch prefix");
      width = queries.back();
      if (width < 1 || width > a.getRank() - axis)
        return op->emitOpError("invalid index tuple width");
      queries = queries.drop_back();
      Dims expected(queries);
      llvm::append_range(expected, dims.drop_front(axis + width));
      if (dest.getShape() != Shape(expected))
        return op->emitOpError("invalid indexed suffix shape");
      auto batch = product(queries.drop_front(axis));
      if (failed(batch))
        return op->emitOpError("oversized query batch");
      perBatch = *batch;
    } else {
      axis = p.integer("axis", 0);
      if (axis < 0)
        axis += a.getRank();
      width = 1;
      if (axis < 0 || axis >= a.getRank() || k.getRank() != a.getRank() || queries != dest.getShape())
        return op->emitOpError("invalid element index domain");
      for (int64_t i = 0; i < a.getRank(); ++i)
        if (i != axis && queries[i] > dims[i])
          return op->emitOpError("element index exceeds preserved axis");
    }
    count = index.capacity / width;
    auto suffix = product(dims.drop_front(axis + width));
    auto domain = product(dims.slice(axis, width));
    if (failed(suffix) || failed(domain))
      return op->emitOpError("oversized tuple address");
    inner = *suffix;
    combinations = *domain;
    for (int64_t component = 0; component < width; ++component) {
      auto &column = columns.emplace_back();
      int64_t n = dims[axis + component];
      for (int64_t first = 0; first < count; first += lanes) {
        int64_t end = std::min(first + lanes, count);
        auto v = take(index, first, end, [&](int64_t j) { return j * width + component; });
        auto key = words.convert(op, k.getElementType(), b.getI64Type(), v);
        if (failed(key))
          return failure();
        auto negative = words.mask(words.less(*key, words.integer(0)));
        auto normalized = words.select(negative, words.plus(*key, words.integer(n)), *key);
        Value valid = words.less(normalized, words.integer(n), true);
        Value invalid = arith::SubIOp::create(b, loc, words.constant(1), valid);
        e.status.include(b, loc, invalid, end - first);
        column.append(normalized);
      }
    }
    return success();
  }

  LogicalResult gather(DeviceShape result, SmallVectorImpl<DeviceValue> &output) {
    auto vector = deviceVector(b, lanes, data.logical);
    auto elem = cast<RankedTensorType>(data.logical).getElementType();
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(vector));
    for (int64_t first = 0; first < result.capacity; first += lanes) {
      DeviceValue selected(zero, elem.isF64() || elem.isInteger(64) ? zero : Value());
      Dims keys, addresses;
      for (int64_t i = first; i < std::min(first + lanes, result.capacity); ++i) {
        int64_t q = tuple ? i / inner : i;
        keys.push_back(q);
        if (tuple) {
          addresses.push_back(q / perBatch * combinations * inner + i % inner);
        } else if (combinations) {
          auto where = coordinates(i, queries);
          where[axis] = 0;
          auto base = flatten(where, dims);
          if (failed(base))
            return op->emitOpError("invalid element projection");
          addresses.push_back(*base);
        }
      }
      SmallVector<DeviceValue> indices;
      for (auto &column : columns)
        indices.push_back(column.read(e.moves, loc, keys));
      for (int64_t choice = 0; choice < combinations; ++choice) {
        auto point = coordinates(choice, dims.slice(axis, width));
        Value match = words.constant(1);
        for (auto [key, coordinate] : llvm::zip_equal(indices, point)) {
          auto equal = words.equal(key, words.integer(coordinate));
          match = arith::MulIOp::create(b, loc, match, equal);
        }
        Dims offsets;
        for (auto base : addresses)
          offsets.push_back(base + choice * inner);
        selected = words.select(words.mask(match), data.read(e.moves, loc, offsets), selected);
      }
      output.push_back(selected);
    }
    return success();
  }

  DeviceValue coordinate(ArrayRef<Dims> positions, int64_t axis) {
    auto type = VectorType::get({lanes}, b.getI32Type());
    SmallVector<int32_t> low(lanes), high(lanes);
    for (auto [j, pos] : llvm::enumerate(positions)) {
      low[j] = int32_t(pos[axis]);
      high[j] = int32_t(uint64_t(pos[axis]) >> 32);
    }
    auto word = [&](ArrayRef<int32_t> data) -> Value {
      return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, data));
    };
    return {word(low), word(high)};
  }

  LogicalResult scatter(SmallVectorImpl<DeviceValue> &output) {
    auto reduction = p.text("reduction", "none");
    auto type = cast<RankedTensorType>(data.logical).getElementType();
    DeviceArithmetic math(b, loc, lanes, type);
    for (int64_t first = 0; first < data.capacity; first += lanes) {
      auto value = data.at(first / lanes);
      SmallVector<Dims> positions;
      for (int64_t i = first; i < std::min(first + lanes, data.capacity); ++i)
        positions.push_back(coordinates(i, dims));
      SmallVector<DeviceValue> destination;
      for (int64_t j = 0; j < width; ++j)
        destination.push_back(coordinate(positions, axis + j));
      // Consume updates in lexical order, including repeated destinations.
      for (int64_t q = 0; q < count; ++q) {
        SmallVector<int32_t> live(lanes, 0);
        Dims indices;
        auto where = coordinates(q, queries);
        for (auto [j, pos] : llvm::enumerate(positions)) {
          bool matches = true;
          for (int64_t k = 0; k < int64_t(dims.size()); ++k)
            if ((k < axis || (!tuple && k != axis)) && pos[k] != where[k])
              matches = false;
          live[j] = matches;
          indices.push_back(tuple ? q * inner + (first + j) % inner : q);
        }
        if (!llvm::is_contained(live, 1))
          continue;
        auto vec = VectorType::get({lanes}, b.getI32Type());
        Value active = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vec, ArrayRef<int32_t>(live)));
        for (auto [col, dest] : llvm::zip_equal(columns, destination)) {
          auto key = col.read(e.moves, loc, SmallVector<int64_t>(lanes, q));
          active = arith::MulIOp::create(b, loc, active, words.equal(key, dest));
        }
        auto update = updates->read(e.moves, loc, indices);
        if (reduction == "add" || reduction == "mul") {
          auto a = math.extend(value), u = math.extend(update);
          update = math.finish(reduction == "add" ? math.add(a, u) : math.mul(a, u));
          if (auto integer = dyn_cast<IntegerType>(type))
            update = words.truncate(integer, update);
        } else if (reduction == "max" || reduction == "min") {
          if (type.isF64()) {
            Value takeMask = reduction == "max" ? orderedLessF64(b, loc, words, value, update)
                                                : orderedLessF64(b, loc, words, update, value);
            update = words.select(takeMask, update, value);
          } else {
            Value take;
            if (type.isBF16()) {
              DeviceFloat fp(b, loc, lanes);
              Value lhsF32 = fp.unpackBFloat(value.low);
              Value rhsF32 = fp.unpackBFloat(update.low);
              Value cmp = reduction == "max"
                              ? arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, lhsF32, rhsF32)
                              : arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, rhsF32, lhsF32);
              take = words.predicate(cmp);
            } else {
              bool isUnsigned = type.isUnsignedInteger();
              take = reduction == "max" ? words.less(value, update, isUnsigned)
                                        : words.less(update, value, isUnsigned);
            }
            update = words.select(words.mask(take), update, value);
          }
        } else if (reduction != "none") {
          return op->emitOpError("unknown indexed reduction");
        }
        value = words.select(words.mask(active), update, value);
      }
      output.push_back(value);
    }
    return success();
  }
};
} // namespace

LogicalResult DeviceEmitter::indices(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                     SmallVectorImpl<DeviceValue> &output) {
  bool write = singleStep(op).starts_with("update");
  if (inputs.size() != (write ? 3 : 2))
    return op->emitOpError("inconsistent indexed arity");
  Indices domain(*this, op, inputs);
  if (failed(domain.bind(result)))
    return failure();
  return write ? domain.scatter(output) : domain.gather(result, output);
}
} // namespace tspc::ir
