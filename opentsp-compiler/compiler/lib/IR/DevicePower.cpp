#include "DevicePower.h"
#include "DeviceArithmetic.h"
#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;
namespace tspc::ir {
namespace {
// With an integer base and integral exponent no conversion to floating
// point is needed. Each multiplication keeps the destination's low bits.
// A negative exponent truncates to zero except for bases of magnitude 1.
DeviceValue integralPower(DeviceWords &w, OpBuilder &b, Location loc, IntegerType base,
                          DeviceValue x, IntegerType type, DeviceValue y) {
  auto zero = w.constant(0);
  auto unit = base.getWidth() == 64 ? w.integer(1) : DeviceValue(w.constant(1));
  auto z = base.getWidth() == 64 ? w.integer(0) : DeviceValue(zero);
  auto result = unit;
  for (unsigned i = 0; i < type.getWidth(); ++i) {
    Value bit = w.constant(int32_t(1u << (i % 32)));
    Value value = arith::AndIOp::create(b, loc, i < 32 ? y.low : y.high, bit);
    result = w.select(w.mask(w.equal(value, bit)), w.product(result, x), result);
    if (i + 1 < type.getWidth())
      x = w.product(x, x);
  }
  if (!type.isUnsigned()) {
    // For negative exponents the modular product above is not a test
    // of the original magnitude. The caller keeps the original base.
    result = w.select(w.mask(w.less(y.high ? y.high : y.low, zero)), z, result);
  }
  return w.truncate(base, result);
}
} // namespace

FailureOr<DeviceValue> emitPower(OpBuilder &b, Operation *op, int64_t lanes, Type baseType,
                                  Type exponentType, DeviceValue x, DeviceValue y) {
  auto loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  auto c = [&](int v) { return w.constant(v); };
  Value zero = c(0), one = c(1);
  auto bit = [&](Value value) -> Value { return arith::AndIOp::create(b, loc, value, one); };
  auto pick = [&](Value predicate, DeviceValue yes, DeviceValue no) {
    return w.select(w.mask(predicate), yes, no);
  };
  auto integerBase = dyn_cast<IntegerType>(baseType);
  auto integerExponent = dyn_cast<IntegerType>(exponentType);
  auto integer = [&](DeviceValue x, DeviceValue e, IntegerType t) {
    auto result = integralPower(w, b, loc, integerBase, x, t, e);
    auto unit = x.high ? w.integer(1) : DeviceValue(one);
    if (!integerBase.isUnsigned())
      result = pick(w.equal(x, w.negate(unit)), pick(bit(e.low), x, unit), result);
    return pick(w.equal(x, unit), unit, result);
  };
  if (integerBase && integerExponent)
    return integer(x, y, integerExponent);

  const bool wide = integerBase || baseType.isF64() || exponentType.isF64();
  auto calc = wide ? Type(b.getF64Type()) : Type(b.getF32Type());
  auto ax = w.convert(op, baseType, calc, x);
  auto ey = w.convert(op, exponentType, calc, y);
  if (failed(ax) || failed(ey))
    return failure();
  auto bits = [&](DeviceValue v) -> DeviceValue {
    return wide ? v : DeviceValue(arith::BitcastOp::create(b, loc, zero.getType(), v.low));
  };
  auto real = [&](DeviceValue v) -> DeviceValue {
    return wide ? v : DeviceValue(arith::BitcastOp::create(b, loc, ax->low.getType(), v.low));
  };
  auto word = [&](DeviceValue &v) -> Value & { return wide ? v.high : v.low; };
  auto a = bits(*ax), e = bits(*ey);
  auto magnitude = [&](DeviceValue v) {
    word(v) = arith::AndIOp::create(b, loc, word(v), c(INT32_MAX));
    return v;
  };
  auto ma = magnitude(a), me = magnitude(e);
  auto encoded = [&](int32_t hi, int32_t lo) -> DeviceValue {
    return wide ? DeviceValue(zero, c(hi)) : DeviceValue(c(lo));
  };
  auto z = encoded(0, 0), unit = encoded(0x3ff00000, 0x3f800000);
  auto inf = encoded(0x7ff00000, 0x7f800000);
  auto nan = encoded(0x7ff80000, 0x7fc00000);
  auto two = encoded(0x40000000, 0x40000000);
  auto three = encoded(0x40080000, 0x40400000);
  auto four = encoded(0x40100000, 0x40800000);

  // Extract parity before any lossy integer-to-float conversion. For
  // floating exponents all finite values above the last fractional
  // binade are integral, and none beyond 2^precision are odd.
  Value integral, odd;
  DeviceValue whole;
  if (integerExponent) {
    integral = one;
    odd = bit(y.low);
  } else {
    const int fraction = wide ? 52 : 23, bias = wide ? 1023 : 127;
    Value field = w.right(word(me), fraction % 32);
    Value shift = w.plus(c(bias + fraction), w.negate(field)).low;
    auto sig = me;
    const int hidden = 1 << (fraction % 32);
    Value tail = arith::AndIOp::create(b, loc, word(me), c(hidden - 1));
    word(sig) = w.plus(tail, c(hidden)).low;
    auto truncated = w.shiftBy(sig, shift, false);
    odd = bit(truncated.low);
    integral = pick(w.less(shift, zero), one, w.equal(sig, w.shiftBy(truncated, shift, true))).low;
    integral = pick(w.equal(me, z), one, integral).low;
    if (integerBase) {
      auto n = w.convert(op, calc, b.getI64Type(), *ey);
      if (failed(n))
        return failure();
      // Huge positive integral exponents eliminate every even base.
      // Odd bases have period dividing 2^62 modulo 2^64.
      auto large = w.less(c(1023 + 62), field);
      auto left = w.shiftBy(sig, w.negate(shift), true);
      Value high = arith::AndIOp::create(b, loc, left.high, c(0x3fffffff));
      left.high = w.plus(high, c(0x40000000)).low;
      auto huge = pick(w.less(word(e), zero), w.integer(INT64_MIN), left);
      auto exponent = pick(large, huge, *n);
      DeviceValue factor = x;
      // Every finite floating exponent is a dyadic rational. If its
      // reduced denominator is 2^k, an integer result for a base > 1
      // requires k successive exact square roots. For a 64-bit base
      // k <= 5. For a unit numerator even the inexact root's floor
      // is exact after each step. Never take a rounded log to decide
      // whether an integer lies one unit below a perfect power.
      auto unsignedX = x.high ? x : DeviceValue(x.low, zero);
      auto value = unsignedX;
      auto exact = one;
      auto eligible = w.equal(w.less(word(e), zero), zero);
      if (!integerBase.isUnsigned())
        eligible = pick(w.less(x.high ? x.high : x.low, zero), zero, eligible).low;
      unsigned width = integerBase.getWidth();
      for (unsigned depth = 1; depth <= 5; ++depth) {
        auto root = w.integer(0);
        width = (width + 1) / 2;
        for (unsigned i = width; i--;) {
          auto trial = w.plus(root, w.integer(INT64_C(1) << i));
          root = pick(w.less(value, w.product(trial, trial), true), root, trial);
        }
        exact = pick(w.equal(value, w.product(root, root)), exact, zero).low;
        value = root;
        auto distance = w.plus(shift, c(-int(depth)));
        auto numerator = w.shiftBy(sig, distance, false);
        auto matches = w.equal(sig, w.shiftBy(numerator, distance, true));
        auto reducible = pick(w.equal(numerator, w.integer(1)), one, exact);
        reducible = pick(bit(numerator.low), reducible, zero);
        reducible = pick(matches, reducible, zero);
        Value take = pick(eligible, reducible, zero).low;
        factor = pick(take, w.truncate(integerBase, root), factor);
        exponent = pick(take, numerator, exponent);
        integral = pick(take, one, integral).low;
      }
      whole = integer(factor, exponent, b.getI64Type());
    }
  }

  DeviceArithmetic math(b, loc, lanes, calc);
  auto base = real(ma);
  DeviceValue power;
  if (wide) {
    DeviceDouble fp(b, loc, lanes);
    power = fp.exp(fp.product(fp.log(base), *ey));
  } else {
    DeviceFloat fp(b, loc, lanes);
    Value product = arith::MulFOp::create(b, loc, fp.log(base.low), ey->low);
    power = Value(math::ExpOp::create(b, loc, product));
  }
  auto square = math.mul(base, base);
  power = pick(w.equal(e, two), square, power);
  power = pick(w.equal(e, three), math.mul(square, base), power);
  power = pick(w.equal(e, four), math.mul(square, square), power);
  auto answer = bits(pick(w.equal(e, unit), base, power));
  auto negative = w.less(word(a), zero);
  auto reciprocal = w.less(word(e), zero);
  auto infiniteExponent = pick(w.less(ma, unit), pick(reciprocal, inf, z), pick(reciprocal, z, inf));
  answer = pick(negative, pick(integral, answer, nan), answer);
  answer = pick(w.equal(ma, z), pick(reciprocal, inf, z), answer);
  answer = pick(w.equal(ma, inf), pick(reciprocal, z, inf), answer);
  answer = pick(w.equal(me, inf), pick(w.equal(ma, unit), unit, infiniteExponent), answer);
  auto signedResult = answer;
  word(signedResult) = w.plus(word(answer), c(INT32_MIN)).low;
  answer = pick(negative, pick(odd, signedResult, answer), answer);
  answer = pick(w.less(inf, ma), nan, answer);
  answer = pick(w.less(inf, me), nan, answer);
  answer = pick(w.equal(me, z), unit, pick(w.equal(a, unit), unit, answer));
  auto result = w.convert(op, calc, baseType, real(answer));
  if (failed(result))
    return failure();
  return integerBase ? pick(integral, whole, *result) : *result;
}
} // namespace tspc::ir
