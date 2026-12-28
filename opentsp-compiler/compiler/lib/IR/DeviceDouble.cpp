#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include <array>
#include <cmath>
#include <cstring>

using namespace mlir;
namespace tspc::ir {
namespace {
constexpr int32_t hidden = 1 << 20;
constexpr int32_t inf = 0x7ff00000;
constexpr int64_t infinity = INT64_C(0x7ff0000000000000);
} // namespace

Value DeviceDouble::plus(V x, V y) { return arith::AddIOp::create(b, loc, x, y); }
Value DeviceDouble::minus(V x, V y) { return arith::SubIOp::create(b, loc, x, y); }
Value DeviceDouble::keep(V x, int32_t mask) { return arith::AndIOp::create(b, loc, x, c(mask)); }
Value DeviceDouble::lt(V x, V y) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, y); }
Value DeviceDouble::eq(V x, V y) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x, y); }
Value DeviceDouble::pick(V test, V x, V y) { return arith::SelectOp::create(b, loc, test, x, y); }
DeviceValue DeviceDouble::constant(double v) {
  int64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return w.integer(bits);
}
DeviceValue DeviceDouble::magnitude(DeviceValue x) { return {x.low, keep(x.high, INT32_MAX)}; }
DeviceValue DeviceDouble::negateSign(DeviceValue x) { return {x.low, plus(x.high, c(INT32_MIN))}; }
DeviceValue DeviceDouble::applySign(DeviceValue mag, DeviceValue src) {
  return {mag.low, plus(keep(mag.high, INT32_MAX), keep(src.high, INT32_MIN))};
}
Value DeviceDouble::nan(DeviceValue absolute) { return w.mask(w.less(w.integer(infinity), absolute)); }
DeviceValue DeviceDouble::quiet(DeviceValue x) {
  return {x.low, plus(keep(x.high, ~(hidden / 2)), c(hidden / 2))};
}

// Right shift with a sticky low bit in a single bit-test pass.
DeviceValue DeviceDouble::shiftSticky(DeviceValue x, V places, bool smallHigh) {
  DeviceValue orig = x;
  V lost = c(0);
  for (int n : {1, 2, 4, 8, 16, 32}) {
    V present = eq(keep(places, n), c(n));
    V discarded = n == 32 ? x.low : keep(x.low, (1 << n) - 1);
    V anyBit = pick(eq(discarded, c(0)), lost, c(1));
    lost = pick(present, anyBit, lost);
    x = w.select(present, (smallHigh && n < 32) ? w.shiftRightSmallHigh(x, n) : w.shift(x, n, false), x);
  }
  V inRange = w.mask(w.less(places, c(64), true));
  x = w.select(inRange, x, w.integer(0));
  lost = pick(inRange, lost, minus(c(1), w.equal(orig, w.integer(0))));
  x.low = pick(eq(lost, c(0)), x.low, plus(keep(x.low, -2), c(1)));
  return x;
}

DeviceValue DeviceDouble::rounded(DeviceValue x, unsigned places, bool smallHigh) {
  auto q = (smallHigh && places < 8) ? w.shiftRightSmallHigh(x, places) : w.shift(x, places, false);
  V tail = keep(x.low, (1 << places) - 1), half = c(1 << (places - 1));
  V inc = pick(eq(tail, half), keep(q.low, 1), w.predicate(lt(half, tail)));
  return w.plus(q, {inc, c(0)});
}

DeviceValue DeviceDouble::extend(V x) {
  DeviceFloat single(b, loc, lanes);
  V raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), x);
  V absolute = keep(raw, INT32_MAX);
  auto [sig, exp] = single.normalize(absolute);
  V biased = pick(lt(absolute, c(0x7f800000)), plus(exp, c(1023)), c(2047));
  V frac = keep(sig, 0x7fffff);
  V low = arith::MulIOp::create(b, loc, frac, c(1 << 29));
  V exponent = arith::MulIOp::create(b, loc, biased, c(hidden));
  V high = plus(keep(raw, INT32_MIN), pick(eq(absolute, c(0)), c(0), plus(exponent, w.right(frac, 3))));
  return {low, high};
}

Value DeviceDouble::narrow(DeviceValue x, bool intermediate) {
  auto absolute = magnitude(x);
  V exponent = w.right(absolute.high, 20);
  V subnormal = lt(exponent, c(897));
  V gap = pick(subnormal, minus(c(897), exponent), c(0));
  DeviceValue sig(x.low, plus(keep(x.high, hidden - 1), c(hidden)));
  // Drop 29 fraction bits, plus any displacement into the binary32
  // subnormal binade. Keep guard and sticky until the final rounding.
  // For a further narrowing, round to odd instead. The surviving low
  // bit distinguishes a true midpoint from any neighboring value.
  auto aligned = shiftSticky(sig, plus(gap, c(intermediate ? 29 : 27)), true);
  auto q = intermediate ? aligned : rounded(aligned, 2, true);
  V base = arith::MulIOp::create(b, loc, minus(exponent, c(897)), c(1 << 23));
  V out = plus(pick(subnormal, c(0), base), q.low);
  out = pick(lt(c(1150), exponent), c(0x7f800000), out);
  V payload = plus(keep(w.shift(sig, 29, false).low, 0x003fffff), c(0x7fc00000));
  out = plus(pick(nan(absolute), payload, out), keep(x.high, INT32_MIN));
  return arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), out);
}

DeviceValue DeviceDouble::add(DeviceValue x, DeviceValue y, bool subtract) {
  auto ax = magnitude(x), ay = magnitude(y);
  V swap = w.mask(w.less(ax, ay));
  auto large = w.select(swap, ay, ax), small = w.select(swap, ax, ay);
  V sx = keep(x.high, INT32_MIN), sy = keep(y.high, INT32_MIN);
  if (subtract)
    sy = plus(sy, c(INT32_MIN));
  V sign = pick(swap, sy, sx), same = eq(sx, sy);
  // Subnormal numbers share the exponent of the least normal binade
  // and omit the hidden bit. Reserve three low positions for rounding.
  auto decode = [&](DeviceValue value) {
    V exponent = w.right(value.high, 20);
    V denorm = eq(exponent, c(0));
    value.high = plus(keep(value.high, hidden - 1), pick(denorm, c(0), c(hidden)));
    return std::make_pair(w.shift(value, 3, true), pick(denorm, c(1), exponent));
  };
  auto [a, exp] = decode(large);
  auto [d, other] = decode(small);
  auto aligned = shiftSticky(d, minus(exp, other), true);
  DeviceValue sum = w.plus(a, w.select(same, aligned, w.negate(aligned)));
  V carry = lt(c((1 << 24) - 1), sum.high);
  auto half = w.shiftRightSmallHigh(sum, 1);
  half.low = pick(eq(keep(sum.low, 1), c(0)), half.low, plus(keep(half.low, -2), c(1)));
  sum = w.select(carry, half, sum);
  exp = plus(exp, w.predicate(carry));
  // Cancellation can require every remaining leading position. Stop
  // the normalization at exponent one to support gradual underflow.
  for (int n : {32, 16, 8, 4, 2, 1}) {
    V move;
    if (n == 32) {
      V fits = pick(eq(sum.high, c(0)), w.predicate(eq(keep(sum.low, int32_t(0xff000000u)), c(0))), c(0));
      move = w.mask(pick(lt(c(32), exp), fits, c(0)));
    } else {
      V gated = pick(lt(c(n), exp), sum.high, c(1 << 24));
      move = lt(gated, c(1 << (24 - n)));
    }
    sum = w.select(move, w.shift(sum, n, true), sum);
    exp = pick(move, minus(exp, c(n)), exp);
  }
  auto result = rounded(sum, 3, true);
  V base = arith::MulIOp::create(b, loc, minus(exp, c(1)), c(hidden));
  result.high = plus(result.high, base);
  result = w.select(lt(c(2046), exp), w.integer(infinity), result);
  V zero = w.mask(w.equal(sum, w.integer(0)));
  result = w.select(zero, w.integer(0), result);
  sign = pick(zero, pick(same, sign, c(0)), sign);
  // Infinities dominate finite data. Opposite infinities are invalid.
  V isInf = w.mask(w.equal(large, w.integer(infinity)));
  result = w.select(isInf, w.integer(infinity), result);
  result.high = plus(result.high, sign);
  V invalid = pick(same, c(0), w.equal(small, w.integer(infinity)));
  result = w.select(w.mask(invalid), {c(0), c(int32_t(0xfff80000u))}, result);
  result = w.select(nan(ay), quiet(y), result);
  return w.select(nan(ax), quiet(x), result);
}


// Normalize both operands to 53 bits. Keep at least three extra bits
// including sticky through the last gradual-underflow alignment.
DeviceValue DeviceDouble::product(DeviceValue x, DeviceValue y, bool divide) {
  auto ax = magnitude(x), ay = magnitude(y);
  auto unpack = [&](DeviceValue v) {
    V e = w.right(v.high, 20);
    V denorm = eq(e, c(0));
    v.high = plus(keep(v.high, hidden - 1), pick(denorm, c(0), c(hidden)));
    V exp = pick(denorm, c(1), e);
    {
      V m = eq(pick(eq(v.high, c(0)), keep(v.low, int32_t(0xffe00000u)), c(1)), c(0));
      v = w.select(m, w.shift(v, 32, true), v);
      exp = pick(m, minus(exp, c(32)), exp);
    }
    for (auto [n, mask] : std::array<std::pair<unsigned, int32_t>, 5>{
             {{16, 0x1fffe0}, {8, 0x1fe000}, {4, 0x1e0000}, {2, 0x180000}, {1, 0x100000}}}) {
      V m = eq(keep(v.high, mask), c(0));
      v = w.select(m, w.shift(v, n, true), v);
      exp = pick(m, minus(exp, c(n)), exp);
    }
    return std::make_pair(v, exp);
  };
  auto [a, ex] = unpack(ax);
  auto [d, ey] = unpack(ay);
  V sign = plus(keep(x.high, INT32_MIN), keep(y.high, INT32_MIN));
  auto doubleWord = [&](DeviceValue v) -> DeviceValue {
    V carry = w.predicate(lt(v.low, c(0)));
    return {plus(v.low, v.low), plus(plus(v.high, v.high), carry)};
  };
  auto sticky = [&](DeviceValue &v, V exact) {
    v.low = pick(exact, v.low, plus(keep(v.low, -2), c(1)));
  };
  DeviceValue sig;
  V e;
  if (divide) {
    V smaller = w.mask(w.less(a, d));
    e = minus(plus(minus(ex, ey), c(1023)), w.predicate(smaller));
    auto neg = w.negate(d);
    auto rem = w.plus(w.select(smaller, doubleWord(a), a), neg);
    sig = w.integer(1);
    for (int i = 0; i < 55; ++i) {
      auto next = doubleWord(rem);
      V below = w.mask(w.less(next, d));
      rem = w.select(below, next, w.plus(next, neg));
      sig = doubleWord(sig);
      sig.low = plus(sig.low, pick(below, c(0), c(1)));
    }
    sticky(sig, w.mask(w.equal(rem, w.integer(0))));
  } else {
    // Form the exact 106-bit product as four little-endian limbs. The
    // cross term plus carry fits in 54 bits. Keep bits 49..105 and sticky.
    V a0 = w.lowHalf(a.low), a1 = w.highHalf(a.low), a2 = w.lowHalf(a.high), a3 = w.rightNonNeg(a.high, 16);
    V d0 = w.lowHalf(d.low), d1 = w.highHalf(d.low), d2 = w.lowHalf(d.high), d3 = w.rightNonNeg(d.high, 16);
    auto lo = w.fullProductHalves(a.low, a0, a1, d.low, d0, d1);
    auto mid = w.plus(w.plus(w.fullProductHalves(a.high, a2, a3, d.low, d0, d1),
                             w.fullProductHalves(a.low, a0, a1, d.high, d2, d3)),
                      {lo.high, c(0)});
    V h0 = w.highHalf(arith::MulIOp::create(b, loc, a2, d2));
    V cross = plus(plus(arith::MulIOp::create(b, loc, a3, d2), arith::MulIOp::create(b, loc, a2, d3)), h0);
    DeviceValue hiProd(arith::MulIOp::create(b, loc, a.high, d.high),
                       plus(arith::MulIOp::create(b, loc, a3, d3), w.rightNonNeg(cross, 16)));
    auto hi = w.plus(hiProd, {mid.high, c(0)});
    sig = w.shift(hi, 15, true);
    sig.low = plus(sig.low, w.right(mid.low, 17));
    V tail = pick(eq(lo.low, c(0)), keep(mid.low, 0x1ffff), c(1));
    sticky(sig, eq(tail, c(0)));
    V carry = lt(c((1 << 24) - 1), sig.high);
    auto half = w.shiftRightSmallHigh(sig, 1);
    sticky(half, eq(keep(sig.low, 1), c(0)));
    sig = w.select(carry, half, sig);
    e = plus(minus(plus(ex, ey), c(1023)), w.predicate(carry));
  }
  V subnormal = lt(e, c(1));
  auto aligned = shiftSticky(sig, pick(subnormal, minus(c(1), e), c(0)), true);
  auto result = rounded(aligned, 3, true);
  V base = arith::MulIOp::create(b, loc, pick(subnormal, c(0), minus(e, c(1))), c(hidden));
  result.high = plus(result.high, base);
  auto zero = w.integer(0), maximum = w.integer(infinity);
  result = w.select(lt(c(2046), e), maximum, result);
  auto is = [&](DeviceValue v, DeviceValue value) { return w.mask(w.equal(v, value)); };
  auto invalid = DeviceValue(c(0), c(0x7ff80000));
  V specialY = is(ay, divide ? zero : maximum), zeroY = is(ay, divide ? maximum : zero);
  V zeroX = is(ax, zero), infX = is(ax, maximum);
  result = w.select(specialY, maximum, w.select(zeroY, zero, result));
  sign = pick(zeroX, pick(specialY, c(INT32_MIN), sign),
              pick(infX, pick(zeroY, c(INT32_MIN), sign), sign));
  result = w.select(zeroX, w.select(specialY, invalid, zero), result);
  result = w.select(infX, w.select(zeroY, invalid, maximum), result);
  result.high = plus(result.high, sign);
  result = w.select(nan(ay), quiet(y), result);
  return w.select(nan(ax), quiet(x), result);
}

// Correctly rounded IEEE-754 RN-even fused multiply-add: x * y + z.
// Uses a single exact 106-bit product and a 128-bit accumulator with sticky bit
// (MSB of larger operand at bit 125, leaving 2 headroom bits and exact low bits
// across cancellation, subnormals, midpoint ties, infinities, NaNs, and +/-0.0).
DeviceValue DeviceDouble::fma(DeviceValue x, DeviceValue y, DeviceValue z) {
  struct U128 {
    DeviceValue lo, hi;
  };
  auto pickD = [&](V mask, DeviceValue t, DeviceValue f) { return w.select(mask, t, f); };
  auto pick128 = [&](V mask, U128 t, U128 f) -> U128 { return {pickD(mask, t.lo, f.lo), pickD(mask, t.hi, f.hi)}; };
  auto isZeroD = [&](DeviceValue v) { return w.mask(w.equal(v, w.integer(0))); };
  auto eq128 = [&](U128 a, U128 b1) {
    return arith::AndIOp::create(b, loc, w.mask(w.equal(a.lo, b1.lo)), w.mask(w.equal(a.hi, b1.hi)));
  };
  auto lt128 = [&](U128 a, U128 b1) {
    V hiEq = w.mask(w.equal(a.hi, b1.hi));
    V hiLt = w.mask(w.less(a.hi, b1.hi, /*isUnsigned=*/true));
    V loLt = w.mask(w.less(a.lo, b1.lo, /*isUnsigned=*/true));
    return pick(hiEq, loLt, hiLt);
  };
  auto add128 = [&](U128 a, U128 b1) -> U128 {
    DeviceValue lo = w.plus(a.lo, b1.lo);
    V carry = w.less(lo, a.lo, /*isUnsigned=*/true);
    DeviceValue hi = w.plus(w.plus(a.hi, b1.hi), {carry, c(0)});
    return {lo, hi};
  };
  auto neg128 = [&](U128 a) -> U128 {
    auto notV = [&](V v) { return arith::XOrIOp::create(b, loc, v, c(-1)); };
    U128 inv{{notV(a.lo.low), notV(a.lo.high)}, {notV(a.hi.low), notV(a.hi.high)}};
    return add128(inv, {w.integer(1), w.integer(0)});
  };
  auto shl128Const = [&](U128 v, unsigned n) -> U128 {
    if (n == 0)
      return v;
    if (n >= 64)
      return {w.integer(0), w.shift(v.lo, n - 64, true)};
    DeviceValue hi = w.shift(v.hi, n, true);
    DeviceValue carry = w.shift(v.lo, 64 - n, false);
    hi = {arith::OrIOp::create(b, loc, hi.low, carry.low), arith::OrIOp::create(b, loc, hi.high, carry.high)};
    return {w.shift(v.lo, n, true), hi};
  };
  auto shl128Dyn1 = [&](U128 v) -> U128 { return shl128Const(v, 1); };
  auto shrSticky128 = [&](U128 v, V places) -> U128 {
    U128 orig = v;
    V lost = c(0);
    for (int n : {1, 2, 4, 8, 16, 32, 64}) {
      V present = eq(keep(places, n), c(n));
      V discLo;
      if (n == 64) {
        discLo = arith::OrIOp::create(b, loc, v.lo.low, v.lo.high);
      } else if (n == 32) {
        discLo = v.lo.low;
      } else {
        discLo = keep(v.lo.low, (1 << n) - 1);
      }
      V anyBit = pick(eq(discLo, c(0)), lost, c(1));
      lost = pick(present, anyBit, lost);
      U128 shifted;
      if (n == 64) {
        shifted = {v.hi, w.integer(0)};
      } else {
        DeviceValue lo = w.shift(v.lo, n, false);
        DeviceValue carry = w.shift(v.hi, 64 - n, true);
        lo = {arith::OrIOp::create(b, loc, lo.low, carry.low), arith::OrIOp::create(b, loc, lo.high, carry.high)};
        shifted = {lo, w.shift(v.hi, n, false)};
      }
      v = pick128(present, shifted, v);
    }
    V inRange = lt(places, c(128));
    // Keep non-zero flag in lost when shifted >= 128.
    V notZero = pick(eq(arith::OrIOp::create(b, loc, arith::OrIOp::create(b, loc, orig.lo.low, orig.lo.high),
                                             arith::OrIOp::create(b, loc, orig.hi.low, orig.hi.high)),
                        c(0)),
                     c(0), c(1));
    v = pick128(inRange, v, {w.integer(0), w.integer(0)});
    lost = pick(inRange, lost, notZero);
    v.lo.low = pick(eq(lost, c(0)), v.lo.low, arith::OrIOp::create(b, loc, v.lo.low, c(1)));
    return v;
  };
  auto unpack53 = [&](DeviceValue v) {
    V e = w.right(v.high, 20);
    V denorm = eq(e, c(0));
    v.high = plus(keep(v.high, hidden - 1), pick(denorm, c(0), c(hidden)));
    V exp = pick(denorm, c(1), e);
    {
      V m = eq(pick(eq(v.high, c(0)), keep(v.low, int32_t(0xffe00000u)), c(1)), c(0));
      v = w.select(m, w.shift(v, 32, true), v);
      exp = pick(m, minus(exp, c(32)), exp);
    }
    for (auto [n, mask] : std::array<std::pair<unsigned, int32_t>, 5>{
             {{16, 0x1fffe0}, {8, 0x1fe000}, {4, 0x1e0000}, {2, 0x180000}, {1, 0x100000}}}) {
      V m = eq(keep(v.high, mask), c(0));
      v = w.select(m, w.shift(v, n, true), v);
      exp = pick(m, minus(exp, c(n)), exp);
    }
    return std::make_pair(v, exp);
  };

  auto ax = magnitude(x), ay = magnitude(y), az = magnitude(z);
  V sx = keep(x.high, INT32_MIN), sy = keep(y.high, INT32_MIN), sz = keep(z.high, INT32_MIN);
  V sp = plus(sx, sy);

  auto [a, ex] = unpack53(ax);
  auto [d, ey] = unpack53(ay);
  auto [cSig, ez] = unpack53(az);

  // Exact 106-bit product a * d -> U128 (MSB at bit 104 or 105).
  V a0 = w.lowHalf(a.low), a1 = w.highHalf(a.low), a2 = w.lowHalf(a.high), a3 = w.rightNonNeg(a.high, 16);
  V d0 = w.lowHalf(d.low), d1 = w.highHalf(d.low), d2 = w.lowHalf(d.high), d3 = w.rightNonNeg(d.high, 16);
  auto loP = w.fullProductHalves(a.low, a0, a1, d.low, d0, d1);
  auto midP = w.plus(w.plus(w.fullProductHalves(a.high, a2, a3, d.low, d0, d1),
                            w.fullProductHalves(a.low, a0, a1, d.high, d2, d3)),
                     {loP.high, c(0)});
  V h0 = w.highHalf(arith::MulIOp::create(b, loc, a2, d2));
  V cross = plus(plus(arith::MulIOp::create(b, loc, a3, d2), arith::MulIOp::create(b, loc, a2, d3)), h0);
  DeviceValue hiProd(arith::MulIOp::create(b, loc, a.high, d.high),
                     plus(arith::MulIOp::create(b, loc, a3, d3), w.rightNonNeg(cross, 16)));
  auto hiP = w.plus(hiProd, {midP.high, c(0)});
  U128 pRaw{{loP.low, midP.low}, hiP};

  // Normalize product so MSB is at bit 105, then place at bit 125 (shift left 20).
  V pCarry = lt(c((1 << 9) - 1), pRaw.hi.high);
  U128 p105 = pick128(pCarry, pRaw, shl128Dyn1(pRaw));
  V ep = plus(minus(plus(ex, ey), c(1023)), w.predicate(pCarry));
  U128 p125 = shl128Const(p105, 20);
  U128 c125 = shl128Const({cSig, w.integer(0)}, 73);

  // Choose larger operand (exponent first, then 128-bit magnitude).
  V zeroX = isZeroD(ax), zeroY = isZeroD(ay), zeroZ = isZeroD(az);
  V zeroP = arith::OrIOp::create(b, loc, zeroX, zeroY);
  V bTrue = w.mask(w.constant(1)), bFalse = w.mask(w.constant(0));
  V swap = pick(zeroP, bTrue, pick(zeroZ, bFalse, pick(eq(ep, ez), lt128(p125, c125), lt(ep, ez))));
  U128 large = pick128(swap, c125, p125);
  U128 small = pick128(swap, p125, c125);
  V exp = pick(swap, ez, ep);
  V otherExp = pick(swap, ep, ez);
  V sign = pick(swap, sz, sp);
  V same = eq(sp, sz);

  U128 aligned = shrSticky128(small, minus(exp, otherExp));
  // Handle zeroP or zeroZ cleanly without polluting sticky.
  aligned = pick128(arith::OrIOp::create(b, loc, zeroP, zeroZ), {w.integer(0), w.integer(0)}, aligned);
  U128 sum = pick128(same, add128(large, aligned), add128(large, neg128(aligned)));

  // Normalize carry out (bit 126) or cancellation (bits 125..0).
  V carryOut = lt(c((1 << 30) - 1), sum.hi.high);
  U128 halfSum = shrSticky128(sum, c(1));
  sum = pick128(carryOut, halfSum, sum);
  exp = plus(exp, w.predicate(carryOut));

  // Shift left by {64, 32, 16, 8, 4, 2, 1} while top bit < 125 (hi.high < 2^29).
  for (int n : {64, 32, 16, 8, 4, 2, 1}) {
    V move;
    if (n == 64) {
      V hiZero = arith::OrIOp::create(b, loc, sum.hi.low, sum.hi.high);
      V loTop = keep(sum.lo.high, int32_t(0xc0000000u));
      move = eq(arith::OrIOp::create(b, loc, hiZero, loTop), c(0));
    } else if (n == 32) {
      V hiTop = keep(sum.hi.low, int32_t(0xc0000000u));
      move = eq(arith::OrIOp::create(b, loc, sum.hi.high, hiTop), c(0));
    } else {
      move = lt(sum.hi.high, c(1 << (30 - n)));
    }
    sum = pick128(move, shl128Const(sum, static_cast<unsigned>(n)), sum);
    exp = pick(move, minus(exp, c(n)), exp);
  }
  // Exact zero after cancellation (x*y + z == 0).
  V sumIsZero = eq128(sum, {w.integer(0), w.integer(0)});

  // Gradual underflow: when exp < 1, shift right by (1 - exp) with sticky.
  V subnormal = lt(exp, c(1));
  U128 rndIn = shrSticky128(sum, pick(subnormal, minus(c(1), exp), c(0)));
  // Extract 53-bit significand at bits 125..73 (hi >> 9), guard at bit 72 (hi bit 8),
  // round/sticky from hi bits 7..0 and all of lo.
  DeviceValue sig53 = w.shift(rndIn.hi, 9, false);
  V guard = keep(w.right(rndIn.hi.low, 8), 1);
  V rest = arith::OrIOp::create(b, loc, keep(rndIn.hi.low, 0xff),
                                arith::OrIOp::create(b, loc, rndIn.lo.low, rndIn.lo.high));
  V inc = pick(eq(guard, c(0)), c(0), pick(eq(rest, c(0)), keep(sig53.low, 1), c(1)));
  DeviceValue mag = w.plus(sig53, {inc, c(0)});
  // Check if rounding carried out of bit 52 (into bit 53, i.e., mag.high >= 2^21).
  V rndCarry = lt(c((1 << 21) - 1), mag.high);
  // For subnormals, exponent is stored as 0 and rounding carry naturally sets exponent=1 (bit 20)!
  V base = arith::MulIOp::create(b, loc, pick(subnormal, c(0), minus(exp, c(1))), c(hidden));
  DeviceValue out = pickD(subnormal, mag, {mag.low, plus(mag.high, base)});
  out = pickD(lt(c(2046), pick(rndCarry, plus(exp, c(1)), exp)), w.integer(infinity), out);
  // Exact zero result sign: (+0) + (-0) = +0, (-0) + (-0) = -0; cancellation = +0.
  out = pickD(sumIsZero, w.integer(0), out);
  sign = pick(sumIsZero, pick(arith::AndIOp::create(b, loc, zeroP, zeroZ), pick(same, sign, c(0)), c(0)), sign);
  // Attach sign for finite/zero/overflow.
  out.high = plus(out.high, sign);

  // Special values: Inf and NaN.
  auto infMask = w.integer(infinity);
  V infX = w.mask(w.equal(ax, infMask)), infY = w.mask(w.equal(ay, infMask)), infZ = w.mask(w.equal(az, infMask));
  V infP = arith::OrIOp::create(b, loc, infX, infY);
  V invalidXY = arith::OrIOp::create(b, loc, arith::AndIOp::create(b, loc, infX, zeroY),
                                     arith::AndIOp::create(b, loc, zeroX, infY));
  V notSame = eq(pick(same, c(1), c(0)), c(0));
  V invalidSum = arith::AndIOp::create(b, loc, arith::AndIOp::create(b, loc, infP, infZ), notSame);
  // Compute signed inf results.
  DeviceValue pInfVal(c(0), plus(c(inf), sp));
  DeviceValue zInfVal(c(0), plus(c(inf), sz));
  DeviceValue qnanInvalid(c(0), c(int32_t(0xfff80000u)));
  out = pickD(infP, pInfVal, out);
  out = pickD(infZ, zInfVal, out);
  out = pickD(invalidSum, qnanInvalid, out);
  out = pickD(invalidXY, DeviceValue(c(0), c(0x7ff80000)), out);
  out = pickD(nan(az), quiet(z), out);
  out = pickD(nan(ay), quiet(y), out);
  return pickD(nan(ax), quiet(x), out);
}

Value DeviceDouble::compare(StringRef code, DeviceValue x, DeviceValue y) {
  if (code == "gt" || code == "ge")
    std::swap(x, y);
  auto ax = magnitude(x), ay = magnitude(y);
  V zero = pick(w.mask(w.equal(ax, w.integer(0))), w.equal(ay, w.integer(0)), c(0));
  V equal = pick(w.mask(zero), c(1), w.equal(x, y));
  V sx = keep(x.high, INT32_MIN), sy = keep(y.high, INT32_MIN);
  V before = pick(lt(sx, c(0)), w.less(ay, ax), w.less(ax, ay));
  before = pick(eq(sx, sy), before, w.predicate(lt(sx, sy)));
  before = pick(w.mask(zero), c(0), before);
  V result = code == "eq" ? equal : code == "le" || code == "ge" ? plus(equal, before) : before;
  return pick(nan(ax), c(0), pick(nan(ay), c(0), result));
}

DeviceValue DeviceDouble::round(DeviceValue x, StringRef mode) {
  auto ax = magnitude(x);
  V sign = keep(x.high, INT32_MIN);
  V isNeg = lt(x.high, c(0));
  V e = minus(w.right(ax.high, 20), c(1023));
  V alreadyInt = lt(c(51), e);
  V subOne = lt(e, c(0));
  V isZero = w.mask(w.equal(ax, w.integer(0)));

  V fracBits = minus(c(52), e);
  DeviceValue ulp = w.shiftBy(w.integer(1), {fracBits, c(0)}, /*left=*/true);
  DeviceValue fracMask = w.plus(ulp, w.integer(-1));
  DeviceValue frac{arith::AndIOp::create(b, loc, ax.low, fracMask.low),
                   arith::AndIOp::create(b, loc, ax.high, fracMask.high)};
  DeviceValue truncMag{minus(ax.low, frac.low), minus(ax.high, frac.high)};
  V hasFrac = w.mask(minus(c(1), w.equal(frac, w.integer(0))));
  V incMask;
  if (mode == "floor") {
    incMask = w.mask(pick(isNeg, w.predicate(hasFrac), c(0)));
  } else if (mode == "ceil") {
    incMask = w.mask(pick(isNeg, c(0), w.predicate(hasFrac)));
  } else {
    DeviceValue half = w.shift(ulp, 1, /*left=*/false);
    V gtHalf = w.mask(w.less(half, frac, /*isUnsigned=*/true));
    V eqHalf = w.mask(w.equal(frac, half));
    DeviceValue oddBit{arith::AndIOp::create(b, loc, truncMag.low, ulp.low),
                       arith::AndIOp::create(b, loc, truncMag.high, ulp.high)};
    V isOdd = minus(c(1), w.equal(oddBit, w.integer(0)));
    incMask = w.mask(pick(gtHalf, c(1), pick(eqHalf, isOdd, c(0))));
  }
  DeviceValue magOut = w.select(incMask, w.plus(truncMag, ulp), truncMag);
  DeviceValue midRes(magOut.low, plus(magOut.high, sign));

  DeviceValue signedZero(c(0), sign);
  DeviceValue signedOne(c(0), plus(c(0x3ff00000), sign));
  DeviceValue subRes;
  if (mode == "floor") {
    subRes = w.select(isZero, x, w.select(isNeg, constant(-1.0), w.integer(0)));
  } else if (mode == "ceil") {
    subRes = w.select(isZero, x, w.select(isNeg, DeviceValue(c(0), c(INT32_MIN)), constant(1.0)));
  } else {
    V gtHalf0 = w.mask(w.less(constant(0.5), ax, /*isUnsigned=*/true));
    subRes = w.select(gtHalf0, signedOne, signedZero);
  }
  DeviceValue out = w.select(subOne, subRes, midRes);
  out = w.select(alreadyInt, x, out);
  return w.select(nan(ax), quiet(x), out);
}

DeviceValue DeviceDouble::sqrt(DeviceValue x) {
  auto ax = magnitude(x);
  V e = w.right(ax.high, 20);
  V denorm = eq(e, c(0));
  DeviceValue rawSig(ax.low, plus(keep(ax.high, hidden - 1), pick(denorm, c(0), c(hidden))));
  auto [bits, pos] = w.normalize(rawSig);
  DeviceValue sig = w.shift(bits, 11, /*left=*/false);
  V unbiased = plus(pick(denorm, c(1), e), minus(pos, c(1023 + 52)));
  V odd = keep(unbiased, 1);
  sig = w.select(eq(odd, c(1)), w.shift(sig, 1, /*left=*/true), sig);
  V resExp = w.right(plus(minus(unbiased, odd), c(2046)), 1);

  DeviceValue root = w.integer(0), rem = w.integer(0);
  auto extractBit = [&](int bitPos) -> V {
    V word = bitPos >= 32 ? sig.high : sig.low;
    V mask = c(int32_t(1u << (bitPos % 32)));
    return w.predicate(eq(arith::AndIOp::create(b, loc, word, mask), mask));
  };
  for (int step = 0; step < 54; ++step) {
    V digit = c(0);
    if (step < 27) {
      V hiBit = extractBit(53 - 2 * step), loBit = extractBit(52 - 2 * step);
      digit = plus(plus(hiBit, hiBit), loBit);
    }
    rem = w.plus(w.shift(rem, 2, /*left=*/true), {digit, c(0)});
    DeviceValue trial = w.plus(w.shift(root, 2, /*left=*/true), w.integer(1));
    V below = w.mask(w.less(rem, trial));
    rem = w.select(below, rem, w.plus(rem, w.negate(trial)));
    root = w.shift(root, 1, /*left=*/true);
    root.low = plus(root.low, pick(below, c(0), c(1)));
  }
  DeviceValue q53 = w.shiftRightSmallHigh(root, 1);
  DeviceValue res = w.plus(q53, {keep(root.low, 1), c(0)});
  res.high = plus(res.high, arith::MulIOp::create(b, loc, minus(resExp, c(1)), c(hidden)));
  res = w.select(w.mask(w.equal(ax, w.integer(infinity))), x, res);
  res = w.select(lt(x.high, c(0)), DeviceValue(c(0), c(int32_t(0xfff80000u))), res);
  res = w.select(w.mask(w.equal(ax, w.integer(0))), x, res);
  return w.select(nan(ax), quiet(x), res);
}

FailureOr<DeviceValue> DeviceDouble::scalar(Operation *op, StringRef code, ArrayRef<DeviceValue> inputs) {
  auto x = inputs.front();
  if (code == "exp")
    return exp(x);
  if (code == "log")
    return log(x);
  if (code == "tanh")
    return tanh(x);
  if (code == "sqrt")
    return sqrt(x);
  if (code == "floor" || code == "ceil" || code == "round")
    return round(x, code);
  if (code == "sin" || code == "cos" || code == "tan")
    return sinCosTan(x, code);
  if (code == "atan")
    return atan(x);
  if (code == "asin" || code == "acos")
    return asinAcos(x, code == "acos");
  if (code == "erf")
    return erf(x);
  if (code == "sigmoid")
    return sigmoid(x);
  if (code == "abs")
    return magnitude(x);
  if (code == "neg")
    return negateSign(x);
  if (code == "clip") {
    auto program = op ? op->getAttrOfType<DictionaryAttr>("program") : DictionaryAttr{};
    auto params = program ? program.getAs<DictionaryAttr>("parameters") : DictionaryAttr{};
    auto loAttr = params ? params.getAs<FloatAttr>("min") : FloatAttr{};
    auto hiAttr = params ? params.getAs<FloatAttr>("max") : FloatAttr{};
    DeviceValue res = x;
    if (loAttr) {
      double lo = loAttr.getValueAsDouble();
      if (std::isnan(lo))
        return constant(lo);
      DeviceValue loVec = constant(lo);
      V takeLo = compare("lt", res, loVec);
      if (!std::signbit(lo))
        takeLo = plus(takeLo, compare("eq", res, loVec));
      res = w.select(w.mask(takeLo), loVec, res);
    }
    if (hiAttr) {
      double hi = hiAttr.getValueAsDouble();
      if (std::isnan(hi))
        return constant(hi);
      DeviceValue hiVec = constant(hi);
      V takeHi = compare("gt", res, hiVec);
      if (std::signbit(hi))
        takeHi = plus(takeHi, compare("eq", res, hiVec));
      res = w.select(w.mask(takeHi), hiVec, res);
    }
    return res;
  }
  if (code == "isnan")
    return DeviceValue(w.predicate(nan(magnitude(x))));
  if (code == "isinf") {
    DeviceParameters p(op);
    bool detNeg = p.integer("detect_negative", 1);
    bool detPos = p.integer("detect_positive", 1);
    if (!detNeg && !detPos)
      return DeviceValue(c(0));
    V isInfMag = w.mask(w.equal(magnitude(x), w.integer(infinity)));
    if (detNeg && detPos)
      return DeviceValue(w.predicate(isInfMag));
    V signMatch = detNeg ? lt(x.high, c(0)) : eq(keep(x.high, INT32_MIN), c(0));
    return DeviceValue(pick(isInfMag, w.predicate(signMatch), c(0)));
  }
  if (code == "relu") {
    auto ax = magnitude(x);
    V isPos = pick(lt(x.high, c(0)), c(0), minus(c(1), w.equal(ax, w.integer(0))));
    auto out = w.select(w.mask(isPos), x, w.integer(0));
    return w.select(nan(ax), quiet(x), out);
  }
  if (code == "sign") {
    auto ax = magnitude(x);
    V isZero = w.mask(w.equal(ax, w.integer(0)));
    auto out = w.select(isZero, w.integer(0), w.select(lt(x.high, c(0)), constant(-1.0), constant(1.0)));
    return w.select(nan(ax), quiet(x), out);
  }
  if (code == "div_count")
    return product(x, constant(double(DeviceParameters(op).integer("count", 1))), /*divide=*/true);
  if (code == "sinh" || code == "cosh") {
    auto ax = magnitude(x);
    auto e = exp(add(ax, constant(0.693147180559945309417232121458176568), /*subtract=*/true));
    auto d = product(constant(0.5), exp(negateSign(ax)));
    if (code == "cosh")
      return w.select(nan(ax), quiet(x), add(e, d));
    static constexpr int64_t sinhCoeffs[] = {
        3526632,
        740592679,
        115532457973,
        12708570377060,
        915017067148291,
        38430716820228233,
        768614336404564651,
        INT64_C(1) << 62,
    };
    DeviceValue af = toFixed(ax, 62);
    DeviceValue near = product(ax, fromFixed(evalFixedPoly(fixedMultiply(af, af), sinhCoeffs), 62));
    DeviceValue far = add(e, d, /*subtract=*/true);
    DeviceValue mag = w.select(w.mask(w.less(ax, constant(0.5), /*isUnsigned=*/true)), near, far);
    return w.select(nan(ax), quiet(x), applySign(mag, x));
  }
  if (code == "asinh") {
    auto ax = magnitude(x);
    auto one = constant(1.0);
    auto a2 = product(ax, ax);
    auto root = sqrt(add(one, a2));
    auto reduced = add(ax, product(a2, add(one, root), /*divide=*/true));
    auto smallRes = log1pSmall(reduced);
    auto midRes = log(add(ax, root));
    auto largeRes = add(log(ax), constant(0.693147180559945309417232121458176568));
    auto mag = w.select(w.mask(w.less(constant(1.0e150), ax, /*isUnsigned=*/true)), largeRes,
                        w.select(w.mask(w.less(ax, constant(0.25), /*isUnsigned=*/true)), smallRes, midRes));
    return w.select(nan(ax), quiet(x), applySign(mag, x));
  }
  if (code == "acosh") {
    auto ax = magnitude(x);
    auto one = constant(1.0);
    auto dm = add(x, one, /*subtract=*/true);
    auto dp = add(x, one);
    auto root = sqrt(product(dm, dp));
    auto reduced = add(dm, root);
    auto smallRes = log1pSmall(reduced);
    auto midRes = log(add(x, root));
    auto largeRes = add(log(x), constant(0.693147180559945309417232121458176568));
    auto res = w.select(w.mask(w.less(constant(1.0e150), x)), largeRes,
                        w.select(w.mask(w.less(reduced, constant(0.5))), smallRes, midRes));
    res = w.select(w.mask(compare("lt", x, one)), DeviceValue(c(0), c(int32_t(0xfff80000u))), res);
    return w.select(nan(ax), quiet(x), res);
  }
  if (code == "atanh") {
    auto ax = magnitude(x);
    auto one = constant(1.0);
    auto oneMinusA = add(one, ax, /*subtract=*/true);
    auto smallRes = product(constant(0.5), log1pSmall(product(add(ax, ax), oneMinusA, /*divide=*/true)));
    auto midRes = product(constant(0.5), add(log(add(one, ax)), log(oneMinusA), /*subtract=*/true));
    auto mag = w.select(w.mask(w.less(ax, constant(0.2), /*isUnsigned=*/true)), smallRes, midRes);
    mag = w.select(w.mask(w.equal(ax, one)), w.integer(infinity), mag);
    auto res = applySign(mag, x);
    res = w.select(w.mask(w.less(one, ax, /*isUnsigned=*/true)), DeviceValue(c(0), c(int32_t(0xfff80000u))), res);
    return w.select(nan(ax), quiet(x), res);
  }
  if (code == "softplus") {
    auto ax = magnitude(x);
    auto one = constant(1.0);
    auto e = exp(negateSign(ax));
    auto corr = w.select(w.mask(w.less(e, constant(0.5), /*isUnsigned=*/true)), log1pSmall(e), log(add(one, e)));
    auto base = w.select(lt(x.high, c(0)), w.integer(0), x);
    return w.select(nan(ax), quiet(x), add(base, corr));
  }
  if (code == "elu" || code == "selu") {
    DeviceParameters p(op);
    auto alpha = constant(p.floating64("alpha", code == "elu" ? 1.0 : double(1.67326319f)));
    auto v = w.select(lt(x.high, c(0)), product(alpha, expm1(x)), x);
    if (code == "selu")
      v = product(constant(p.floating64("gamma", double(1.05070099f))), v);
    return w.select(nan(magnitude(x)), quiet(x), v);
  }
  if (code == "celu") {
    auto alpha = constant(DeviceParameters(op).floating64("alpha", 1.0));
    auto v = w.select(lt(x.high, c(0)), product(alpha, expm1(product(x, alpha, /*divide=*/true))), x);
    return w.select(nan(magnitude(x)), quiet(x), v);
  }
  if (code == "leakyrelu") {
    auto alpha = constant(DeviceParameters(op).floating64("alpha", double(0.01f)));
    auto v = w.select(lt(x.high, c(0)), product(alpha, x), x);
    return w.select(nan(magnitude(x)), quiet(x), v);
  }
  if (code == "hardsigmoid") {
    DeviceParameters p(op);
    auto z = add(product(constant(p.floating64("alpha", double(0.2f))), x), constant(p.floating64("beta", 0.5)));
    auto zero = w.integer(0);
    auto one = constant(1.0);
    return w.select(w.mask(compare("lt", z, zero)), zero,
                    w.select(w.mask(compare("lt", one, z)), one, z));
  }
  if (code == "thresholdedrelu") {
    auto alpha = constant(DeviceParameters(op).floating64("alpha", 1.0));
    return w.select(w.mask(compare("gt", x, alpha)), x, w.integer(0));
  }
  if (code == "shrink") {
    DeviceParameters p(op);
    auto limit = constant(p.floating64("lambd", 0.5));
    auto bias = constant(p.floating64("bias", 0.0));
    return w.select(w.mask(compare("lt", x, negateSign(limit))), add(x, bias),
                    w.select(w.mask(compare("gt", x, limit)), add(x, bias, /*subtract=*/true), w.integer(0)));
  }
  if (code == "gelu") {
    DeviceParameters p(op);
    if (p.text("approximate", "none") == "tanh") {
      auto x3 = product(product(x, x), x);
      auto inner = add(x, product(constant(0.044715), x3));
      auto u = product(constant(0.79788456080286535587989211986876), inner);
      auto twoU = add(u, u);
      return w.select(nan(magnitude(x)), quiet(x), product(x, sigmoid(twoU)));
    }
    auto [center, tail] =
        gaussian(product(magnitude(x), constant(1.4142135623730950488016887242097), /*divide=*/true));
    auto scale = w.select(lt(x.high, c(0)), tail, add(constant(1.0), center));
    return w.select(nan(magnitude(x)), quiet(x), product(product(x, constant(0.5)), scale));
  }
  if (inputs.size() != 2)
    return op->emitOpError("missing binary64 instruction ") << code;
  auto y = inputs[1];
  if (code == "prelu") {
    auto v = w.select(lt(x.high, c(0)), product(y, x), x);
    return w.select(nan(magnitude(x)), quiet(x), v);
  }
  if (code == "add" || code == "sub")
    return add(x, y, code == "sub");
  if (code == "mul" || code == "div")
    return product(x, y, code == "div");
  if (code == "max" || code == "min") {
    V strictTakeY = compare(code == "max" ? "gt" : "lt", y, x);
    V yNeg = w.predicate(lt(y.high, c(0)));
    V tieSign = code == "min" ? yNeg : minus(c(1), yNeg);
    V tieTakeY = arith::AndIOp::create(b, loc, compare("eq", x, y), tieSign);
    V takeY = arith::OrIOp::create(b, loc, strictTakeY, tieTakeY);
    auto chosen = w.select(w.mask(takeY), y, x);
    return w.select(nan(magnitude(y)), y, chosen);
  }
  if (code != "lt" && code != "le" && code != "eq" && code != "gt" && code != "ge")
    return op->emitOpError("missing binary64 comparison ") << code;
  return DeviceValue(compare(code, x, y));
}
} // namespace tspc::ir
