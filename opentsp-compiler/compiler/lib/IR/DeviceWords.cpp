#include "DeviceWords.h"
#include "tspc/Tile/TileOps.h"

using namespace mlir;
namespace tspc::ir {
Value DeviceWords::constant(int32_t x) {
  return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getI32IntegerAttr(x)));
}
DeviceValue DeviceWords::integer(int64_t x) {
  Value low = constant(int32_t(x));
  return {low, constant(int32_t(uint64_t(x) >> 32))};
}
DeviceValue DeviceWords::integers(ArrayRef<int64_t> x) {
  auto part = [&](unsigned by) -> Value {
    SmallVector<int32_t> bits;
    for (int64_t value : x)
      bits.push_back(int32_t(uint64_t(value) >> by));
    auto type = VectorType::get({int64_t(bits.size())}, b.getI32Type());
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, ArrayRef<int32_t>(bits)));
  };
  Value low = part(0);
  return {low, part(32)};
}
Value DeviceWords::equal(DeviceValue x, DeviceValue y) {
  if (isa<FloatType>(cast<VectorType>(x.low.getType()).getElementType()))
    return predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, widen(x.low), widen(y.low)));
  Value same = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x.low, y.low);
  if (!x.high)
    return predicate(same);
  Value upper = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x.high, y.high);
  return arith::SelectOp::create(b, loc, upper, predicate(same), constant(0));
}
Value DeviceWords::add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
Value DeviceWords::sub(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
Value DeviceWords::mul(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }

Value DeviceWords::mask(Value predicate) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, predicate, constant(1));
}
Value DeviceWords::predicate(Value mask) {
  return arith::SelectOp::create(b, loc, mask, constant(1), constant(0));
}
DeviceValue DeviceWords::select(Value mask, DeviceValue x, DeviceValue y) {
  Value low = arith::SelectOp::create(b, loc, mask, x.low, y.low);
  if (!x.high)
    return low;
  Value high = arith::SelectOp::create(b, loc, mask, x.high, y.high);
  return {low, high};
}
Value DeviceWords::unsignedLess(Value x, Value y) {
  // Rotate both unsigned ranges by the sign bit before signed comparison.
  Value sign = constant(INT32_MIN);
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, add(x, sign), add(y, sign));
}
Value DeviceWords::widen(Value v) {
  if (cast<VectorType>(v.getType()).getElementType().isF16())
    return arith::ExtFOp::create(b, loc, VectorType::get(type.getShape(), b.getF32Type()), v);
  return v;
}
Value DeviceWords::less(DeviceValue x, DeviceValue y, bool isUnsigned) {
  if (x.high) {
    Value tied = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x.high, y.high);
    Value upper = isUnsigned ? unsignedLess(x.high, y.high)
                             : Value(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, y.high));
    return arith::SelectOp::create(b, loc, tied, predicate(unsignedLess(x.low, y.low)), predicate(upper));
  }
  if (isUnsigned)
    return predicate(unsignedLess(x.low, y.low));
  if (cast<VectorType>(x.low.getType()).getElementType().isInteger())
    return predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.low, y.low));
  return predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, widen(x.low), widen(y.low)));
}

Value DeviceWords::lowHalf(Value x) {
  return arith::AndIOp::create(b, loc, x, constant(0xffff));
}

Value DeviceWords::highHalf(Value x) {
  // After clearing 16 low bits the signed integer has at most 16
  // significant bits. Both conversions and the power-of-two scale are
  // exact, including INT32_MIN. Mask away the resulting sign extension.
  Value top = arith::AndIOp::create(b, loc, x, constant(int32_t(0xffff0000u)));
  auto fp = VectorType::get(type.getShape(), b.getF32Type());
  Value factor = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(fp, b.getF32FloatAttr(0x1p-16f)));
  Value exact = arith::SIToFPOp::create(b, loc, fp, top);
  Value scaled = arith::MulFOp::create(b, loc, exact, factor);
  return lowHalf(tile::ConvertOp::create(b, loc, type, scaled));
}

Value DeviceWords::highProduct(Value x, Value y) {
  // Unsigned 16-bit partial products. The two intermediate sums are
  // bounded by (2^16-1)^2 + (2^16-1), so neither loses a carry.
  Value a = lowHalf(x), b1 = highHalf(x);
  Value c = lowHalf(y), d = highHalf(y);
  Value first = add(mul(b1, c), highHalf(mul(a, c)));
  Value second = add(mul(a, d), lowHalf(first));
  return add(mul(b1, d), add(highHalf(first), highHalf(second)));
}

DeviceValue DeviceWords::fullProductHalves(Value x, Value a, Value b1, Value y, Value c, Value d) {
  Value first = add(mul(b1, c), highHalf(mul(a, c)));
  Value second = add(mul(a, d), lowHalf(first));
  return {mul(x, y), add(mul(b1, d), add(highHalf(first), highHalf(second)))};
}

DeviceValue DeviceWords::product(DeviceValue x, DeviceValue y) {
  Value low = mul(x.low, y.low);
  if (!x.high)
    return DeviceValue(low);
  Value cross = add(mul(x.high, y.low), mul(x.low, y.high));
  return DeviceValue(low, add(highProduct(x.low, y.low), cross));
}

DeviceValue DeviceWords::plus(DeviceValue x, DeviceValue y) {
  Value sum = add(x.low, y.low);
  if (!x.high)
    return DeviceValue(sum);
  Value carry = predicate(unsignedLess(sum, x.low));
  return DeviceValue(sum, add(add(x.high, y.high), carry));
}

DeviceValue DeviceWords::divide(DeviceValue x, DeviceValue y, IntegerType target, bool remainder, bool fmod) {
  const bool wide = bool(x.high), sign = !target.isUnsigned();
  auto z = constant(0), one = constant(1);
  DeviceValue zero(z, wide ? z : Value());
  auto neg = [&](DeviceValue value) -> Value {
    return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, wide ? value.high : value.low, z);
  };
  Value sx, sy;
  if (sign) {
    sx = neg(x);
    sy = neg(y);
    x = select(sx, negate(x), x);
    y = select(sy, negate(y), y);
  }
  DeviceValue r = zero, q = zero;
  auto minus = negate(y);
  // At each step r is the unsigned remainder of a prefix of |x|.
  // Appending the next bit fits even at the maximum unsigned value.
  for (int i = target.getWidth() - 1; i >= 0; --i) {
    Value maskBit = constant(int32_t(1u << (i % 32)));
    Value bit = arith::AndIOp::create(b, loc, i < 32 ? x.low : x.high, maskBit);
    Value present = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, bit, maskBit);
    if (wide) {
      auto carry = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, r.low, z);
      r.high = add(add(r.high, r.high), arith::SelectOp::create(b, loc, carry, one, z));
    }
    r.low = add(add(r.low, r.low), arith::SelectOp::create(b, loc, present, one, z));
    Value below = wide ? mask(less(r, y, true)) : unsignedLess(r.low, y.low);
    r = select(below, r, plus(r, minus));
    if (!remainder) {
      Value &part = i < 32 ? q.low : q.high;
      part = add(part, arith::SelectOp::create(b, loc, below, z, maskBit));
    }
  }
  if (sign) {
    Value same = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, predicate(sx), predicate(sy));
    if (!remainder)
      q = select(same, q, negate(q));
    else if (fmod)
      r = select(sx, negate(r), r);
    else {
      // A floor remainder has the divisor's sign. Zero stays zero.
      auto adjusted = select(mask(equal(r, zero)), zero, plus(y, negate(r)));
      r = select(same, r, adjusted);
      r = select(sy, negate(r), r);
    }
  }
  return truncate(target, remainder ? r : q);
}

FailureOr<DeviceValue> DeviceWords::wide(Operation *op, StringRef code, ArrayRef<DeviceValue> args) {
  DeviceValue x = args[0];
  auto subtract = [&](DeviceValue a, DeviceValue c) {
    Value borrow = predicate(unsignedLess(a.low, c.low));
    return DeviceValue(sub(a.low, c.low), sub(sub(a.high, c.high), borrow));
  };
  if (code == "neg" || code == "abs") {
    Value zero = constant(0);
    auto negated = subtract({zero, zero}, x);
    if (code == "neg")
      return negated;
    Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, zero);
    return select(negative, negated, x);
  }
  if (args.size() == 2 && args[1].high) {
    DeviceValue y = args[1];
    if (code == "sub")
      return subtract(x, y);
    if (code == "add")
      return plus(x, y);
    if (code == "mul")
      return product(x, y);
  }
  return op->emitOpError("missing double word scalar instruction for ") << code;
}
} // namespace tspc::ir
