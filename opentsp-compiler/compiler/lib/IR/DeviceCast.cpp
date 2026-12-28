#include "DeviceWords.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "tspc/Tile/TileOps.h"

using namespace mlir;
namespace tspc::ir {
DeviceValue DeviceWords::truncate(IntegerType target, DeviceValue value) {
  unsigned width = target.getWidth();
  if (width == 64)
    return value;
  if (width == 32)
    return value.low;
  int32_t sign = int32_t(1u << (width - 1));
  Value low = arith::AndIOp::create(b, loc, value.low, constant(int32_t((1u << width) - 1)));
  if (target.isUnsigned() || width == 1)
    return low;
  Value positive = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, low, constant(sign));
  return Value(arith::SelectOp::create(b, loc, positive, low, sub(low, constant(2 * sign))));
}

FailureOr<DeviceValue> DeviceWords::convert(Operation *op, Type source, Type target, DeviceValue value) {
  if (source == target)
    return value;
  if (source.isF64() || target.isF64()) {
    DeviceDouble fp(b, loc, type.getDimSize(0));
    if (target.isF64() && source.isInteger()) {
      Value zero = constant(0);
      bool signedValue = !source.isUnsignedInteger() && !source.isInteger(1);
      Value sign = signedValue ? Value(arith::AndIOp::create(
          b, loc, value.high ? value.high : value.low, constant(INT32_MIN))) : zero;
      Value negative = mask(less(sign, zero));
      if (!value.high)
        value.high = arith::SelectOp::create(b, loc, negative, constant(-1), zero);
      auto [left, position] = normalize(select(negative, negate(value), value));
      // Keep all 53 significand bits. Carry out of the fraction
      // advances the encoded exponent, including uint64_max -> 2^64.
      auto q = shift(left, 11, false);
      Value tail = arith::AndIOp::create(b, loc, left.low, constant(2047));
      Value odd = arith::AndIOp::create(b, loc, q.low, constant(1));
      Value inc = arith::SelectOp::create(b, loc, mask(equal(tail, constant(1024))), odd, less(constant(1024), tail));
      auto rounded = plus(q, {inc, zero});
      auto base = mul(add(position, constant(1022)), constant(1 << 20));
      rounded.high = add(rounded.high, add(base, sign));
      return select(mask(equal(value, integer(0))), integer(0), rounded);
    }
    if (source.isF64() && target.isInteger()) {
      Value magnitude = arith::AndIOp::create(b, loc, value.high, constant(INT32_MAX));
      if (target.isInteger(1))
        return DeviceValue(sub(constant(1), equal({value.low, magnitude}, integer(0))));
      Value exponent = right(magnitude, 20);
      Value fraction = arith::AndIOp::create(b, loc, magnitude, constant(0xfffff));
      DeviceValue sig(value.low, add(fraction, constant(1 << 20)));
      auto bits = shiftBy(shift(sig, 11, true), sub(constant(63 + 1023), exponent), false);
      return truncate(cast<IntegerType>(target), select(mask(less(value.high, constant(0))), negate(bits), bits));
    }
    if (target.isF64() && (source.isF16() || source.isF32()))
      return fp.extend(widen(value.low));
    if (source.isF64() && target.isF16()) {
      auto half = VectorType::get(type.getShape(), target);
      return DeviceValue(arith::TruncFOp::create(b, loc, half, fp.narrow(value, true)));
    }
    if (source.isF64() && target.isBF16())
      return DeviceValue(DeviceFloat(b, loc, type.getDimSize(0)).packBFloat(fp.narrow(value, true)));
    if (source.isF64() && target.isF32())
      return DeviceValue(fp.narrow(value));
    return op->emitOpError("missing binary64 conversion");
  }
  if (target.isBF16()) {
    Value real;
    if (source.isInteger()) {
      bool isUnsigned = source.isUnsignedInteger() || source.isInteger(1);
      if (!value.high && !isUnsigned)
        value.high = arith::SelectOp::create(b, loc, mask(less(value.low, constant(0))), constant(-1), constant(0));
      real = toFloat(value, isUnsigned, true);
    } else {
      real = widen(value.low);
    }
    return DeviceValue(DeviceFloat(b, loc, type.getDimSize(0)).packBFloat(real));
  }
  if (target.isInteger(1)) {
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(value.low.getType()));
    Value isZero = equal(value, {zero, value.high ? zero : Value()});
    return DeviceValue(sub(constant(1), isZero));
  }
  if (auto integer = dyn_cast<IntegerType>(target)) {
    if (source.isInteger()) {
      if (integer.getWidth() == 64 && !value.high) {
        Value zero = constant(0);
        if (source.isUnsignedInteger() || source.isInteger(1))
          value.high = zero;
        else
          value.high = arith::SelectOp::create(b, loc, mask(less(value, zero)), constant(-1), zero);
      }
      return truncate(integer, value);
    }
    if (integer.getWidth() > 32 || integer.isUnsignedInteger(32))
      return truncate(integer, fromFloat(widen(value.low)));
    // VXM rounds to nearest. ONNX discards the fractional part. An
    // inexact integer is within the exact f32 integer range, so the
    // comparison below detects precisely a round away from zero.
    Value fp = widen(value.low);
    Value rounded = tile::ConvertOp::create(b, loc, type, fp);
    Value back = arith::SIToFPOp::create(b, loc, fp.getType(), rounded);
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(fp.getType()));
    Value negative = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, fp, zero);
    Value pos = sub(rounded, less(fp, back));
    Value neg = add(rounded, less(back, fp));
    Value result = arith::SelectOp::create(b, loc, negative, neg, pos);
    return truncate(integer, result);
  }
  if (target.isF16() || target.isF32()) {
    auto fp = VectorType::get(type.getShape(), b.getF32Type());
    Value converted;
    if (source.isInteger()) {
      if (value.high || source.isUnsignedInteger(32))
        converted = toFloat(value, source.isUnsignedInteger());
      else
        converted = arith::SIToFPOp::create(b, loc, fp, value.low);
    } else {
      converted = widen(value.low);
    }
    if (target.isF16())
      converted = arith::TruncFOp::create(b, loc, VectorType::get(type.getShape(), target), converted);
    return DeviceValue(converted);
  }
  return op->emitOpError("unknown device cast target ") << target;
}
// Keep all discarded bits until the single nearest-even decision. In
// particular the low word distinguishes a midpoint from its successor.
// An intermediate result is rounded to odd, so that a further narrowing rounds the integer itself.
Value DeviceWords::toFloat(DeviceValue value, bool isUnsigned, bool intermediate) {
  if (!value.high)
    value.high = constant(0);
  Value sign = isUnsigned ? constant(0) : Value(arith::AndIOp::create(b, loc, value.high, constant(INT32_MIN)));
  if (!isUnsigned) {
    Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, sign, constant(0));
    value = select(negative, negate(value), value);
  }
  auto [sig, exponent] = normalize(value);
  Value q = right(sig.high, 8);
  Value tail = arith::AndIOp::create(b, loc, sig.high, constant(255));
  Value odd = arith::AndIOp::create(b, loc, q, constant(1));
  Value lowZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, sig.low, constant(0));
  Value beyond = arith::SelectOp::create(b, loc, lowZero, odd, constant(1));
  Value halfway = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, tail, constant(128));
  Value inc = arith::SelectOp::create(b, loc, halfway, beyond, less(constant(128), tail));
  if (intermediate) {
    Value exact = arith::AndIOp::create(b, loc, lowZero,
                                        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, tail, constant(0)));
    inc = arith::SelectOp::create(b, loc, exact, constant(0), sub(constant(1), odd));
  }
  Value bits = add(add(mul(add(exponent, constant(126)), constant(1 << 23)), add(q, inc)), sign);
  Value zero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, sig.high, constant(0));
  bits = arith::SelectOp::create(b, loc, zero, constant(0), bits);
  return arith::BitcastOp::create(b, loc, VectorType::get(type.getShape(), b.getF32Type()), bits);
}

DeviceValue DeviceWords::fromFloat(Value x) {
  Value bits = arith::BitcastOp::create(b, loc, type, x);
  Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, bits, constant(0));
  Value biased = arith::AndIOp::create(b, loc, right(bits, 23), constant(255));
  Value fraction = arith::AndIOp::create(b, loc, bits, constant(0x7fffff));
  Value head = mul(add(fraction, constant(1 << 23)), constant(256));
  // Shifting by 64 or more maps a magnitude below one to zero.
  auto magnitude = shiftBy({constant(0), head}, sub(constant(63 + 127), biased), false);
  return select(negative, negate(magnitude), magnitude);
}
} // namespace tspc::ir
