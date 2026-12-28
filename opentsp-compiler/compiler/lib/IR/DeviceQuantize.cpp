#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"
#include "tspc/IR/ElementStorage.h"
#include "tspc/Source/Elements.h"
#include "tspc/Tile/TileOps.h"

using namespace mlir;
namespace tspc::ir {
namespace {
// A scale grid has one position per tensor, per axis coordinate, or
// per block along one axis with all other coordinates unchanged.
struct ScaleGrid {
  int64_t width = 1, inner = 0, groups = 1, block = 0;

  LogicalResult resolve(Operation *op, RankedTensorType source, RankedTensorType scale) {
    if (!scale.getRank() || (scale.getRank() == 1 && scale.getDimSize(0) == 1))
      return success();
    DeviceParameters p(op);
    int64_t axis = p.integer("axis", 1);
    if (axis < 0)
      axis += source.getRank();
    if (axis < 0 || axis >= source.getRank())
      return op->emitOpError("invalid scale axis");
    width = source.getDimSize(axis);
    block = p.integer("block_size", 0);
    inner = 1;
    if (source.getNumElements())
      for (int64_t n : source.getShape().drop_front(axis + 1))
        inner *= n;
    if (!block)
      return success(scale.getRank() == 1 && scale.getDimSize(0) == width);
    if (block < 0 || scale.getRank() != source.getRank())
      return op->emitOpError("invalid scale block");
    groups = width / block + (width % block != 0);
    for (int64_t i = 0; i < source.getRank(); ++i)
      if (scale.getDimSize(i) != (i == axis ? groups : source.getDimSize(i)))
        return op->emitOpError("inconsistent scale grid");
    return success();
  }
  int64_t operator()(int64_t i) const {
    if (!inner)
      return 0;
    auto outer = i / inner;
    if (!block)
      return outer % width;
    return (outer / width * groups + outer % width / block) * inner + i % inner;
  }
};
} // namespace

LogicalResult DeviceEmitter::quantize(Operation *op, ArrayRef<DeviceTensor> inputs, ArrayRef<DeviceShape> results,
                                       SmallVectorImpl<DeviceValue> &output) {
  auto step = singleStep(op);
  bool dynamic = step == "range_encode", encode = dynamic || step == "encode";
  if ((!encode && step != "decode") || results.size() != (dynamic ? 3u : 1u) ||
      (dynamic ? inputs.size() != 1 : (inputs.size() != 2 && inputs.size() != 3)))
    return op->emitOpError("invalid quantization bindings");
  auto type = [&](int i) { return cast<RankedTensorType>(inputs[i].logical); };
  auto source = type(0), dest = cast<RankedTensorType>(results[0].type);
  if (!source.hasStaticShape() || !dest.hasStaticShape() || source.getShape() != dest.getShape())
    return op->emitOpError("unresolved quantization iteration space");
  Type code = (encode ? dest : source).getElementType();
  Type data = (encode ? source : dest).getElementType();
  auto integral = dyn_cast<IntegerType>(code);
  auto real = [](Type t) { return t.isF32() || t.isF16() || t.isBF16(); };
  // The caller can name the type of the division. Without it, a quotient with
  // an integer operand is formed in double, which holds both operands exactly.
  Type quotient;
  if (int64_t named = encode && !dynamic ? DeviceParameters(op).integer("precision", 0) : 0) {
    quotient = source::elementType(op->getContext(), int(named));
    if (!quotient || !real(quotient))
      return op->emitOpError("unhandled precision of quantization");
  }
  Type ratio = dynamic ? data : type(1).getElementType();
  bool intQuant = encode && !dynamic && !quotient && (data.isInteger(32) || ratio.isInteger(32));
  if (!(real(data) || (encode && !dynamic && data.isInteger(32))) ||
      !(compactFloat(code) || (integral && integral.getWidth() <= (encode ? 16u : 32u))))
    return op->emitOpError("unresolved quantization precision");
  Location loc = op->getLoc();
  DeviceVectors v(*this, loc);
  auto word = VectorType::get({lanes}, b.getI32Type());
  auto toReal = [&](Value x) -> Value { return arith::SIToFPOp::create(b, loc, v.fp, x); };
  auto toWord = [&](Value x) -> Value { return tile::ConvertOp::create(b, loc, word, x); };
  auto decode = [&](Value x) { return integral ? toReal(x) : v.real.unpackCompact(code, x); };
  DeviceArithmetic precision(b, loc, lanes, quotient ? quotient : intQuant ? b.getF32Type() : data);
  ScaleGrid grid;
  Value scale, zero;
  if (dynamic) {
    if (!data.isF32() || !code.isUnsignedInteger(8) || results[1].capacity != 1 || results[2].capacity != 1)
      return op->emitOpError("invalid dynamic quantization ABI");
    Value lo = v.c(0), hi = v.c(0);
    for (int64_t first = 0; first < inputs[0].capacity; first += lanes) {
      auto count = std::min(lanes, inputs[0].capacity - first);
      Value x = inputs[0].low[first / lanes];
      if (count < lanes)
        x = v.select(laneMask(loc, 0, count), x, v.c(0));
      lo = v.min(lo, x);
      hi = v.max(hi, x);
    }
    // Halve the active prefix until the first lane contains both
    // extrema. Unpaired lanes compare with themselves.
    for (int64_t n = std::min(lanes, inputs[0].capacity); n > 1; n = (n+1)/2) {
      SmallVector<int64_t> other;
      for (int64_t i = 0; i < (n+1)/2; ++i)
        other.push_back(std::min(n-1, i + (n+1)/2));
      lo = v.min(lo, moves.take(loc, {lo}, other));
      hi = v.max(hi, moves.take(loc, {hi}, other));
    }
    SmallVector<int64_t> first(lanes, 0);
    lo = moves.take(loc, {lo}, first);
    hi = moves.take(loc, {hi}, first);
    scale = v.real.divide(v.sub(hi, lo), v.c(255));
    scale = v.select(v.words.mask(v.words.equal(scale, v.c(0))), v.c(1), scale);
    Value offset = v.real.divide(v.sub(v.c(0), lo), scale);
    zero = toWord(v.min(v.max(offset, v.c(0)), v.c(255)));
  } else {
    auto st = type(1);
    bool validScale = real(ratio) || isa<Float8E8M0FNUType>(ratio) || (encode && ratio.isInteger(32));
    if (!st.hasStaticShape() || !validScale || failed(grid.resolve(op, source, st)))
      return op->emitOpError("invalid scale type or grid");
    if (inputs.size() == 3 && (type(2).getElementType() != code ||
        (type(2).getShape() != st.getShape() && !(inputs[2].capacity == 1 && inputs[1].capacity == 1))))
      return op->emitOpError("inconsistent zero point grid");
  }
  bool saturate = DeviceParameters(op).integer("saturate", 1);
  // An operand as F32, after rounding to the type of the division if one is named.
  auto operand = [&](Type from, Value x) -> FailureOr<Value> {
    if (!from.isInteger(32)) {
      x = compactFloat(from) ? v.real.unpackCompact(from, x) : DeviceArithmetic(b, loc, lanes, from).extend(x).low;
      if (!quotient || from == quotient)
        return x;
      from = b.getF32Type();
    }
    auto rounded = v.words.convert(op, from, quotient, DeviceValue(x));
    if (failed(rounded))
      return failure();
    return precision.extend(rounded->low).low;
  };
  for (int64_t first = 0; first < inputs[0].capacity; first += lanes) {
    auto end = std::min(first + lanes, inputs[0].capacity);
    Value rawScale;
    if (!dynamic) {
      rawScale = v.take(inputs[1], first, end, grid).low;
      if (!intQuant) {
        auto extended = operand(ratio, rawScale);
        if (failed(extended))
          return failure();
        scale = *extended;
      }
      if (inputs.size() == 3)
        zero = v.take(inputs[2], first, end, grid).low;
    }
    Value x = inputs[0].low[first / lanes];
    if (!encode) {
      if (integral && integral.getWidth() == 32) {
        auto xf = v.words.convert(op, code, b.getF32Type(), DeviceValue(x));
        if (failed(xf))
          return failure();
        if (zero) {
          DeviceDouble dbl(b, loc, lanes);
          auto z64 = v.words.convert(op, code, b.getF64Type(), DeviceValue(zero));
          if (failed(z64))
            return failure();
          DeviceValue dx = dbl.add(dbl.extend(xf->low), *z64, /*subtract=*/true);
          DeviceValue prod = dbl.product(dx, dbl.extend(scale));
          output.push_back(precision.finish(dbl.narrow(prod, /*intermediate=*/!data.isF32())));
        } else {
          output.push_back(precision.finish(v.mul(xf->low, scale)));
        }
      } else {
        Value offset = zero ? decode(zero) : v.c(0);
        output.push_back(precision.finish(v.mul(v.sub(decode(x), offset), scale)));
      }
      continue;
    }
    if (intQuant) {
      DeviceDouble dbl(b, loc, lanes);
      auto widen = [&](Type from, Value x) -> FailureOr<DeviceValue> {
        if (from.isInteger(32))
          return v.words.convert(op, from, b.getF64Type(), DeviceValue(x));
        auto extended = operand(from, x);
        if (failed(extended))
          return failure();
        return dbl.extend(*extended);
      };
      auto x64 = widen(data, x), s64 = widen(ratio, rawScale);
      if (failed(x64) || failed(s64))
        return failure();
      DeviceValue scaled64 = dbl.product(*x64, *s64, /*divide=*/true);
      if (!integral) {
        DeviceValue sum64 = zero ? dbl.add(scaled64, dbl.extend(decode(zero))) : scaled64;
        output.push_back(v.real.packCompact(code, dbl.narrow(sum64, /*intermediate=*/true), saturate, "up"));
        continue;
      }
      int range = 1 << integral.getWidth();
      int lo = integral.isUnsigned() ? 0 : -range / 2;
      Value zeroI32 = zero ? zero : v.words.constant(0);
      Value minOff = arith::SubIOp::create(b, loc, v.words.constant(lo), zeroI32);
      Value maxOff = arith::SubIOp::create(b, loc, v.words.constant(lo + range - 1), zeroI32);
      auto min64 = v.words.convert(op, b.getI32Type(), b.getF64Type(), DeviceValue(minOff));
      auto max64 = v.words.convert(op, b.getI32Type(), b.getF64Type(), DeviceValue(maxOff));
      if (failed(min64) || failed(max64))
        return failure();
      DeviceValue rounded64 = dbl.round(scaled64, "round");
      auto geMin = dbl.scalar(op, "max", {rounded64, *min64});
      if (failed(geMin))
        return failure();
      auto leMax = dbl.scalar(op, "min", {*geMin, *max64});
      if (failed(leMax))
        return failure();
      auto roundedI32 = v.words.convert(op, b.getF64Type(), b.getI32Type(), *leMax);
      if (failed(roundedI32))
        return failure();
      Value rounded = roundedI32->low;
      if (zero)
        rounded = arith::AddIOp::create(b, loc, rounded, zero);
      output.push_back(rounded);
      continue;
    }
    Value offset = zero ? decode(zero) : v.c(0);
    auto dividend = operand(data, x);
    if (failed(dividend))
      return failure();
    Value scaled = v.real.divide(*dividend, scale);
    if (quotient ? !quotient.isF32() : !dynamic && data == ratio && !data.isF32())
      scaled = precision.extend(precision.finish(scaled)).low;
    if (!integral) {
      output.push_back(v.real.packCompact(code, v.add(scaled, offset), saturate, "up"));
      continue;
    }
    // Offset after nearest-even. Adding an odd zero point before the
    // rounding decision reverses the parity of every exact midpoint.
    int range = 1 << integral.getWidth();
    int lo = integral.isUnsigned() ? 0 : -range / 2;
    Value clipped = v.min(v.max(scaled, v.sub(v.c(lo), offset)), v.sub(v.c(lo + range - 1), offset));
    Value rounded = toWord(clipped);
    if (zero)
      rounded = arith::AddIOp::create(b, loc, rounded, zero);
    output.push_back(rounded);
  }
  if (dynamic) {
    output.push_back(scale);
    output.push_back(zero);
  }
  return success();
}
} // namespace tspc::ir
