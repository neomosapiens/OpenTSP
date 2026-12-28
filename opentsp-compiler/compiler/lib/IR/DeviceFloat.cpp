#include "DeviceFloat.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "tspc/Tile/TileOps.h"

using namespace mlir;
namespace tspc::ir {
namespace {
constexpr int32_t unit = 1 << 23;
constexpr int32_t infinity = 0x7f800000;
} // namespace

Value DeviceFloat::constant(float x) {
  return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(fp, b.getF32FloatAttr(x)));
}
Value DeviceFloat::add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
Value DeviceFloat::sub(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
Value DeviceFloat::mul(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
Value DeviceFloat::lt(Value x, Value y) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, y); }
Value DeviceFloat::eq(Value x, Value y) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x, y); }
Value DeviceFloat::pick(Value test, Value x, Value y) { return arith::SelectOp::create(b, loc, test, x, y); }
Value DeviceFloat::bits(Value x) { return arith::BitcastOp::create(b, loc, word, x); }
Value DeviceFloat::real(Value x) { return arith::BitcastOp::create(b, loc, fp, x); }
Value DeviceFloat::keep(Value x, int32_t mask) { return arith::AndIOp::create(b, loc, x, c(mask)); }

Value DeviceFloat::unpackBFloat(Value code) {
  return real(mul(code, c(65536)));
}

// Round the discarded half word exactly once. Inspect the payload before
// rounding so that even the smallest signaling NaN cannot become infinity.
Value DeviceFloat::packBFloat(Value value) {
  Value raw = bits(value);
  Value upper = words.right(raw, 16);
  Value tail = keep(raw, 65535);
  Value increment = lt(c(32768), add(tail, keep(upper, 1)));
  Value rounded = pick(increment, add(upper, c(1)), upper);
  Value nan = add(keep(upper, 0x8000), c(0x7fc0));
  return pick(lt(c(infinity), keep(raw, INT32_MAX)), nan, rounded);
}

Value DeviceFloat::isInf(Value x, bool negative, bool positive) {
  if (!negative && !positive)
    return c(0);
  Value v = bits(x);
  if (negative && positive)
    v = keep(v, INT32_MAX);
  return words.predicate(eq(v, c(positive ? infinity : INT32_MIN + infinity)));
}
Value DeviceFloat::isNaN(Value x) { return words.predicate(lt(c(infinity), keep(bits(x), INT32_MAX))); }

Value DeviceFloat::round(Value x, StringRef mode) {
  // Above the last fractional binade the input is already integral.
  // Mask nonfinite lanes before conversion and preserve a negative zero.
  Value raw = bits(x);
  Value small = lt(keep(raw, INT32_MAX), c(150 * unit));
  Value arg = pick(small, x, constant(0));
  Value nearest = tile::ConvertOp::create(b, loc, word, arg);
  Value result = arith::SIToFPOp::create(b, loc, fp, nearest);
  if (mode == "floor" || mode == "ceil") {
    bool down = mode == "floor";
    Value adjust = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, down ? arg : result, down ? result : arg);
    Value next = arith::AddFOp::create(b, loc, result, constant(down ? -1.0f : 1.0f));
    result = pick(adjust, next, result);
  }
  Value out = bits(result);
  return real(pick(small, pick(eq(out, c(0)), keep(raw, INT32_MIN), out), raw));
}

// Return the 24-bit significand and unbiased exponent. The conversion of a
// subnormal to binary32 is exact and gives the position of its first bit.
// The isolated exponent field has only eight significant bits, so scaling
// it by 2^-23 is exact. A zero gives an exponent below all others.
std::pair<Value, Value> DeviceFloat::normalize(Value magnitude) {
  Value subnormal = lt(magnitude, c(unit));
  Value coded = pick(subnormal, bits(arith::SIToFPOp::create(b, loc, fp, magnitude)), magnitude);
  Value field = arith::SIToFPOp::create(b, loc, fp, keep(coded, infinity));
  Value exp = tile::ConvertOp::create(b, loc, word, arith::MulFOp::create(b, loc, field, constant(0x1p-23f)));
  return {add(keep(coded, unit - 1), c(unit)), sub(exp, pick(subnormal, c(276), c(127)))};
}

Value DeviceFloat::sqrt(Value x) {
  Value raw = bits(x), ax = keep(raw, INT32_MAX);
  auto [sig, exponent] = normalize(ax);
  Value odd = keep(exponent, 1);
  Value bias = words.right(add(sub(exponent, odd), c(252)), 1);
  // Let N = sig * 2^(23 + odd). VXM has a correctly rounded rsqrt but no
  // sqrt. With s = N * 2^-46 in [1, 4), s * rsqrt(s) has a significand q
  // that differs by at most one from the rounded root of N. This holds for
  // each of the 2^24 values of N (test_quantize_precision.py checks them).
  Value scaled = real(add(add(sig, mul(odd, c(unit))), c(126 * unit)));
  Value estimate = arith::MulFOp::create(b, loc, scaled, math::RsqrtOp::create(b, loc, scaled));
  Value q = sub(bits(estimate), c(126 * unit));
  // N - q^2 fits in 27 bits, so the wrapped difference is exact. The root
  // rounds to q if -q < N - q^2 <= q. N is never half way between them.
  sig = pick(eq(odd, c(1)), add(sig, sig), sig);
  Value rem = sub(mul(sig, c(unit)), mul(q, q));
  Value rounded = sub(add(q, words.predicate(lt(q, rem))), words.predicate(lt(rem, sub(c(1), q))));
  Value result = add(mul(bias, c(unit)), rounded);
  result = pick(eq(ax, c(infinity)), raw, result);
  result = pick(lt(raw, c(0)), c(int32_t(0xffc00000u)), result);
  result = pick(eq(ax, c(0)), raw, result);
  Value quiet = add(keep(raw, ~int32_t(unit / 2)), c(unit / 2));
  return real(pick(lt(c(infinity), ax), quiet, result));
}

Value DeviceFloat::divide(Value a, Value d) {
  auto propagate = [&](Value v) { return add(keep(v, ~int32_t(unit / 2)), c(unit / 2)); };
  // By a power of two, the product with the inverse is the same number and is rounded once as well.
  if (DenseElementsAttr by; matchPattern(d, m_Constant(&by)) && by.isSplat() && by.getElementType().isF32()) {
    llvm::APFloat inverse(0.0f);
    if (by.getSplatValue<llvm::APFloat>().getExactInverse(&inverse)) {
      Value product = arith::MulFOp::create(b, loc, a, constant(inverse.convertToFloat())), x = bits(a);
      return real(pick(lt(c(infinity), keep(x, INT32_MAX)), propagate(x), bits(product)));
    }
  }
  Value x = bits(a), y = bits(d);
  Value sign = add(keep(x, INT32_MIN), keep(y, INT32_MIN));
  Value ax = keep(x, INT32_MAX), ay = keep(y, INT32_MAX);
  auto [mx, ex] = normalize(ax);
  auto [my, ey] = normalize(ay);
  Value smaller = lt(mx, my);
  Value exp = sub(sub(ex, ey), words.predicate(smaller));
  Value numerator = pick(smaller, add(mx, mx), mx);
  auto product = [&](Value u, Value v) -> Value { return arith::MulFOp::create(b, loc, u, v); };
  auto single = [&](Value v) -> Value { return arith::SIToFPOp::create(b, loc, fp, v); };
  auto nearest = [&](Value v) -> Value { return tile::ConvertOp::create(b, loc, word, v); };
  // Estimate the 24-bit quotient q of numerator * 2^23 by my. The root, its
  // square and two products are each rounded once, so q is wrong by less than
  // ten. The remainder then has less than 29 bits and the wrapped difference is
  // exact. The second estimate is wrong by at most one, which its sign shows.
  Value root = math::RsqrtOp::create(b, loc, real(add(my, c(126 * unit))));
  Value inverse = product(product(root, root), constant(0x1p-23f));
  Value q = sub(bits(product(single(numerator), inverse)), c(126 * unit));
  Value rem = sub(mul(numerator, c(unit)), mul(q, my));
  Value change = nearest(product(single(rem), inverse));
  q = add(q, change);
  rem = sub(rem, mul(change, my));
  Value negative = lt(rem, c(0));
  q = sub(q, words.predicate(negative));
  rem = pick(negative, add(rem, my), rem);
  // A tie needs a divisor with a factor of 2^24, so there is none. The hidden
  // bit supplies one exponent unit. A carry from rounding crosses an exponent
  // boundary, including the boundary at infinity.
  Value packed = add(mul(add(exp, c(126)), c(unit)), add(q, words.predicate(lt(my, add(rem, rem)))));
  // A subnormal result drops the last bits of q. The conversion rounds them to
  // even, which is wrong only for a tie that it rounded down before a remainder.
  Value drop = arith::MaxSIOp::create(b, loc, c(0), sub(c(-126), exp));
  drop = mul(arith::MinSIOp::create(b, loc, drop, c(25)), c(unit));
  Value kept = nearest(product(single(q), real(sub(c(127 * unit), drop))));
  Value half = nearest(real(add(c(126 * unit), drop)));
  Value tie = eq(q, add(mul(kept, add(half, half)), half));
  kept = add(kept, pick(tie, words.predicate(lt(c(0), rem)), c(0)));
  packed = pick(lt(exp, c(-126)), kept, packed);
  packed = pick(lt(c(127), exp), c(infinity), packed);
  Value quiet = c(int32_t(0xffc00000u));
  Value out = add(packed, sign), inf = add(sign, c(infinity));
  out = pick(eq(ay, c(0)), inf, out);
  out = pick(eq(ay, c(infinity)), sign, out);
  out = pick(eq(ax, c(0)), pick(eq(ay, c(0)), quiet, sign), out);
  out = pick(eq(ax, c(infinity)), pick(eq(ay, c(infinity)), quiet, inf), out);
  out = pick(lt(c(infinity), ay), propagate(y), out);
  return real(pick(lt(c(infinity), ax), propagate(x), out));
}
} // namespace tspc::ir
