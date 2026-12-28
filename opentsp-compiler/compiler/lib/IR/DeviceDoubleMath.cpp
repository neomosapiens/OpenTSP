// Binary64 elementary operations on word pairs. Range reduction keeps
// 62 fractional bits. No data-dependent lookup or host transcendental.
#include "DeviceDouble.h"
#include "llvm/ADT/APInt.h"

using namespace mlir;
namespace tspc::ir {
namespace {
constexpr int64_t unit = INT64_C(1) << 62;
constexpr int64_t ln2 = INT64_C(3196577161300663915);
constexpr int64_t infinity = INT64_C(0x7ff0000000000000);
constexpr int32_t hidden = 1 << 20;
} // namespace

std::pair<DeviceValue, DeviceValue> DeviceDouble::unsignedMul128(DeviceValue x, DeviceValue y) {
  V x0 = w.lowHalf(x.low), x1 = w.highHalf(x.low), x2 = w.lowHalf(x.high), x3 = w.highHalf(x.high);
  V y0 = w.lowHalf(y.low), y1 = w.highHalf(y.low), y2 = w.lowHalf(y.high), y3 = w.highHalf(y.high);
  auto low = w.fullProductHalves(x.low, x0, x1, y.low, y0, y1);
  auto a = w.plus(w.fullProductHalves(x.high, x2, x3, y.low, y0, y1), {low.high, c(0)});
  auto d = w.plus(w.fullProductHalves(x.low, x0, x1, y.high, y2, y3), {a.low, c(0)});
  auto high = w.plus(w.fullProductHalves(x.high, x2, x3, y.high, y2, y3), {a.high, c(0)});
  high = w.plus(high, {d.high, c(0)});
  return {{low.low, d.low}, high};
}

// Return bits [62,125] of the signed 128-bit product plus rounding.
// Complete each cross term before adding the next, so a carry from
// two full-width partial products can never be lost.
DeviceValue DeviceDouble::fixedMultiplyHalves(DeviceValue x, DeviceValue y, V y0, V y1, V y2, V y3) {
  V x0 = w.lowHalf(x.low), x1 = w.highHalf(x.low), x2 = w.lowHalf(x.high), x3 = w.highHalf(x.high);
  auto zero = w.integer(0);
  auto low = w.fullProductHalves(x.low, x0, x1, y.low, y0, y1);
  auto a = w.plus(w.fullProductHalves(x.high, x2, x3, y.low, y0, y1), {low.high, c(0)});
  auto d = w.plus(w.fullProductHalves(x.low, x0, x1, y.high, y2, y3), {a.low, c(0)});
  auto high = w.plus(w.fullProductHalves(x.high, x2, x3, y.high, y2, y3), {a.high, c(0)});
  high = w.plus(high, {d.high, c(0)});
  high = w.plus(high, w.select(lt(x.high, c(0)), w.negate(y), zero));
  high = w.plus(high, w.select(lt(y.high, c(0)), w.negate(x), zero));
  V tail = w.right(plus(w.right(d.low, 29), c(1)), 1);
  return w.plus(w.shift(high, 2, true), {tail, c(0)});
}

DeviceValue DeviceDouble::fixedMultiply(DeviceValue x, DeviceValue y) {
  return fixedMultiplyHalves(x, y, w.lowHalf(y.low), w.highHalf(y.low), w.lowHalf(y.high), w.highHalf(y.high));
}

DeviceValue DeviceDouble::fromFixed(DeviceValue x, int fractional) {
  V negative = lt(x.high, c(0));
  auto [bits, pos] = w.normalize(w.select(negative, w.negate(x), x));
  auto sig = rounded(bits, 11);
  V bias = plus(c(1022 - fractional), pos);
  V exponent = arith::MulIOp::create(b, loc, bias, c(hidden));
  sig.high = plus(plus(sig.high, exponent), keep(x.high, INT32_MIN));
  auto zero = w.integer(0);
  return w.select(w.mask(w.equal(x, zero)), zero, sig);
}

DeviceValue DeviceDouble::toFixed(DeviceValue x, int fractional) {
  auto ax = magnitude(x);
  V biased = w.right(ax.high, 20);
  V shift = minus(biased, c(1023 + 52 - fractional));
  DeviceValue sig(ax.low, plus(keep(ax.high, hidden - 1), c(hidden)));
  DeviceValue shifted = w.select(lt(shift, c(0)),
                                 w.shiftBy(sig, {minus(c(0), shift), c(0)}, /*left=*/false),
                                 w.shiftBy(sig, {shift, c(0)}, /*left=*/true));
  DeviceValue mag = w.select(w.mask(w.equal(ax, w.integer(0))), w.integer(0), shifted);
  return w.select(lt(x.high, c(0)), w.negate(mag), mag);
}

DeviceValue DeviceDouble::evalFixedPoly(DeviceValue x, ArrayRef<int64_t> descendingCoeffs) {
  V x0 = w.lowHalf(x.low), x1 = w.highHalf(x.low), x2 = w.lowHalf(x.high), x3 = w.highHalf(x.high);
  DeviceValue acc = w.integer(descendingCoeffs.front());
  for (int64_t coeff : descendingCoeffs.drop_front())
    acc = w.plus(w.integer(coeff), fixedMultiplyHalves(acc, x, x0, x1, x2, x3));
  return acc;
}

DeviceValue DeviceDouble::evalFixedClenshaw(DeviceValue s, ArrayRef<int64_t> coeffs) {
  V s0 = w.lowHalf(s.low), s1 = w.highHalf(s.low), s2 = w.lowHalf(s.high), s3 = w.highHalf(s.high);
  DeviceValue b1 = w.integer(0), b2 = w.integer(0);
  for (size_t k = coeffs.size() - 1; k >= 1; --k) {
    DeviceValue prod = fixedMultiplyHalves(b1, s, s0, s1, s2, s3);
    DeviceValue b0 = w.plus(w.integer(coeffs[k]), w.plus(w.plus(prod, prod), w.negate(b2)));
    b2 = b1;
    b1 = b0;
  }
  return w.plus(w.integer(coeffs[0]), w.plus(fixedMultiplyHalves(b1, s, s0, s1, s2, s3), w.negate(b2)));
}

DeviceValue DeviceDouble::exp(DeviceValue x) {
  auto ax = magnitude(x);
  V negative = lt(x.high, c(0));
  V e = minus(w.right(ax.high, 20), c(1023));
  DeviceValue sig(x.low, plus(keep(x.high, hidden - 1), c(hidden)));
  auto scaled = [&](int extra) {
    V shift = plus(e, c(extra));
    return w.select(lt(shift, c(0)), w.shiftBy(sig, minus(c(0), shift), false), w.shiftBy(sig, shift, true));
  };
  // Choose n using a coarser quotient, then form abs(x)-n*log(2)
  // modulo 2^64 with the original significand. A tie in the first
  // step can select either adjacent binade without losing the residual.
  constexpr int64_t coarse = INT64_C(6243314768165359);
  auto amount = w.plus(scaled(1), w.integer(coarse / 2));
  V count = c(0);
  for (int bit = 10; bit >= 0; --bit) {
    auto step = w.integer(coarse << bit);
    V below = w.mask(w.less(amount, step));
    amount = w.select(below, amount, w.plus(amount, w.negate(step)));
    count = pick(below, count, plus(count, c(1 << bit)));
  }
  auto residue = w.plus(scaled(10), w.product({count, c(0)}, w.integer(-ln2)));
  residue = w.select(negative, w.negate(residue), residue);
  count = pick(negative, minus(c(0), count), count);

  // round(2^62 / k!), k = 16 .. 0. On [-ln(2)/2, ln(2)/2]
  // the omitted terms contribute less than 2^-73.
  auto a = w.integer(220414);
  constexpr int64_t terms[] = {3526632, 52899477, 740592679, 9627704831, 115532457973,
      1270857037706, 12708570377060, 114377133393536, 915017067148291, 6405119470038039,
      38430716820228233, 192153584101141163, 768614336404564651, unit / 2, unit, unit};
  V r0 = w.lowHalf(residue.low), r1 = w.highHalf(residue.low), r2 = w.lowHalf(residue.high), r3 = w.highHalf(residue.high);
  for (int64_t term : terms)
    a = w.plus(w.integer(term), fixedMultiplyHalves(a, residue, r0, r1, r2, r3));
  V lower = w.mask(w.less(a, w.integer(unit)));
  a = w.select(lower, w.shift(a, 1, true), a);
  V base = minus(plus(count, c(1022)), w.predicate(lower));
  V small = lt(base, c(0));
  auto out = rounded(shiftSticky(a, pick(small, minus(c(0), base), c(0))), 10);
  V exponent = arith::MulIOp::create(b, loc, pick(small, c(0), base), c(hidden));
  out.high = plus(out.high, exponent);
  auto inf = w.integer(infinity);
  out = w.select(lt(c(2045), base), inf, out);
  out = w.select(lt(c(9), e), w.select(negative, w.integer(0), inf), out);
  return w.select(nan(ax), quiet(x), out);
}

DeviceValue DeviceDouble::log(DeviceValue x) {
  auto ax = magnitude(x);
  V biased = w.right(ax.high, 20);
  V denorm = eq(biased, c(0));
  DeviceValue sig(x.low, plus(keep(ax.high, hidden - 1), pick(denorm, c(0), c(hidden))));
  auto [bits, pos] = w.normalize(sig);
  // x = 2^k (1+u), with 1+u in [sqrt(1/2),sqrt(2)].
  V lower = w.mask(w.less(w.shift(bits, 1, false), w.integer(INT64_C(6521908912666391106))));
  V k = plus(pick(denorm, c(1), biased), minus(pos, c(1023 + 52)));
  k = pick(lower, k, plus(k, c(1)));
  auto u = w.plus(w.select(lower, w.shift(bits, 1, false), w.shift(bits, 2, false)), w.integer(-unit));
  auto one = w.integer(unit);
  auto denom = w.plus(one, fixedMultiply(u, w.integer(unit / 2)));
  auto r = one;
  // Newton's relative error starts below 0.208 and squares five times.
  for (int i = 0; i < 5; ++i) {
    auto error = w.plus(one, w.negate(fixedMultiply(denom, r)));
    r = w.plus(r, fixedMultiply(r, error));
  }
  // log(1+u) = u*r * (1 + v^2/3 + v^4/5 + ...), v = u*r/2.
  // Keeping u factored preserves relative precision near x = 1.
  auto v = fixedMultiply(fixedMultiply(u, r), w.integer(unit / 2));
  auto square = fixedMultiply(v, v);
  auto series = w.integer((unit + 12) / 25);
  V s0 = w.lowHalf(square.low), s1 = w.highHalf(square.low), s2 = w.lowHalf(square.high), s3 = w.highHalf(square.high);
  for (int i = 23; i > 0; i -= 2)
    series = w.plus(w.integer((unit + i / 2) / i), fixedMultiplyHalves(series, square, s0, s1, s2, s3));
  auto local = product(fromFixed(u, 62), fromFixed(fixedMultiply(r, series), 62));
  auto multiple = fromFixed({k, pick(lt(k, c(0)), c(-1), c(0))}, 0);
  auto out = add(product(multiple, w.integer(INT64_C(0x3fe62e42fefa39ef))), local);
  auto inf = w.integer(infinity);
  out = w.select(w.mask(w.equal(ax, inf)), inf, out);
  out = w.select(lt(x.high, c(0)), quiet(inf), out);
  out = w.select(w.mask(w.equal(ax, w.integer(0))), w.integer(INT64_MIN + infinity), out);
  return w.select(nan(ax), quiet(x), out);
}

DeviceValue DeviceDouble::tanh(DeviceValue x) {
  auto ax = magnitude(x);
  auto twoAx = add(ax, ax);
  DeviceValue negTwoAx(twoAx.low, plus(twoAx.high, c(INT32_MIN)));
  auto e = exp(negTwoAx);
  auto one = w.integer(INT64_C(0x3ff0000000000000));
  auto generalMag = product(add(one, e, true), add(one, e, false), true);
  auto sq = product(ax, ax);
  auto p = w.integer(INT64_C(0x3f9664f4882c10fa));
  for (int64_t coeff : {INT64_C(0x3faba1ba1ba1ba1c), INT64_C(0x3fc1111111111111),
                        INT64_C(0x3fd5555555555555), INT64_C(0x3ff0000000000000)})
    p = add(w.integer(coeff), product(sq, p), true);
  auto smallMag = product(ax, p);
  V isSmall = w.mask(w.less(ax, w.integer(INT64_C(0x3fa0000000000000))));
  auto mag = w.select(isSmall, smallMag, generalMag);
  DeviceValue out(mag.low, plus(keep(mag.high, INT32_MAX), keep(x.high, INT32_MIN)));
  return w.select(nan(ax), quiet(x), out);
}

DeviceValue DeviceDouble::expm1(DeviceValue x) {
  auto ax = magnitude(x);
  static constexpr int64_t terms[] = {
      52899477,
      740592679,
      9627704831,
      115532457973,
      1270857037706,
      12708570377060,
      114377133393536,
      915017067148291,
      6405119470038039,
      38430716820228233,
      192153584101141163,
      768614336404564651,
      unit / 2,
      unit,
  };
  DeviceValue near = product(x, fromFixed(evalFixedPoly(toFixed(x, 62), terms), 62));
  DeviceValue far = add(exp(x), constant(1.0), /*subtract=*/true);
  DeviceValue out = w.select(w.mask(w.less(ax, constant(0.25), /*isUnsigned=*/true)), near, far);
  return w.select(nan(ax), quiet(x), out);
}

DeviceValue DeviceDouble::log1pSmall(DeviceValue x) {
  DeviceValue u = product(x, add(constant(2.0), x), /*divide=*/true);
  DeviceValue uf = toFixed(u, 62);
  DeviceValue u2 = fixedMultiply(uf, uf);
  V s0 = w.lowHalf(u2.low), s1 = w.highHalf(u2.low), s2 = w.lowHalf(u2.high), s3 = w.highHalf(u2.high);
  DeviceValue series = w.integer((unit + 15) / 31);
  for (int i = 29; i > 0; i -= 2)
    series = w.plus(w.integer((unit + i / 2) / i), fixedMultiplyHalves(series, u2, s0, s1, s2, s3));
  return product(add(u, u), fromFixed(series, 62));
}

std::pair<DeviceValue, Value> DeviceDouble::reduceAngle(DeviceValue x) {
  auto ax = magnitude(x);
  V e = minus(w.right(ax.high, 20), c(1023));
  V shiftIdx = plus(e, c(1));
  APInt fixed(1344,
              "0000000000000000A2F9836E4E441529FC2757D1F534DDC0DB6295993C439041"
              "FE5163ABDEBBC561B7246E3A424DD2E006492EEA09D1921CFE1DEB1CB129A73E"
              "E88235F52EBB4484E99C7026B45F7E413991D639835339F49C845F8BBDF9283B"
              "1FF897FFDE05980FEF2F118B5A0A6D1F6D367ECF27CB09B74F463F669E5FEA2D"
              "7527BAC7EBE5F17B3D0739F78A5292EA6BFB5FB11F8D5D0856033046FC7B6BAB"
              "0000000000000000",
              16);
  auto test = [&](int bit) { return eq(keep(shiftIdx, 1 << bit), c(1 << bit)); };
  SmallVector<V, 8> parts;
  for (int i = 0; i < 8; ++i) {
    SmallVector<V, 32> choices;
    for (int group = 0; group < 32; ++group) {
      int g = std::min(group, 16);
      unsigned offset = unsigned(1079 - 64 * g + 32 * i);
      choices.push_back(c(int32_t(fixed.extractBitsAsZExtValue(32, offset))));
    }
    for (int j = 0; j < 5; ++j) {
      V use = test(j + 6);
      for (int k = 0; k < (16 >> j); ++k)
        choices[k] = pick(use, choices[2 * k + 1], choices[2 * k]);
    }
    parts.push_back(choices.front());
  }
  {
    V use32 = test(5);
    for (int k = 7; k >= 1; --k)
      parts[k] = pick(use32, parts[k - 1], parts[k]);
    parts[0] = pick(use32, c(0), parts[0]);
  }
  for (int j : {4, 3, 2, 1, 0}) {
    V use = test(j);
    unsigned count = 1u << j;
    for (int k = 7; k >= 0; --k) {
      V shifted = arith::MulIOp::create(b, loc, parts[k], c(1 << count));
      if (k > 0)
        shifted = plus(shifted, w.right(parts[k - 1], 32 - count));
      parts[k] = pick(use, shifted, parts[k]);
    }
  }
  DeviceValue u0(parts[2], parts[3]);
  DeviceValue u1(parts[4], parts[5]);
  DeviceValue u2(parts[6], parts[7]);
  DeviceValue m(ax.low, plus(keep(ax.high, hidden - 1), c(hidden)));
  auto [p0Lo, p0Hi] = unsignedMul128(m, u0);
  (void)p0Lo;
  auto [p1Lo, p1Hi] = unsignedMul128(m, u1);
  DeviceValue p2Lo = w.product(m, u2);
  DeviceValue lo = w.plus(p0Hi, p1Lo);
  V carryMid = w.less(lo, p0Hi, /*isUnsigned=*/true);
  DeviceValue hi = w.plus(w.plus(p1Hi, {carryMid, c(0)}), p2Lo);

  V carry = w.right(keep(hi.high, 1 << 29), 29);
  V quadrant = keep(plus(w.right(hi.high, 30), carry), 3);
  DeviceValue fHi(hi.low, keep(hi.high, (1 << 30) - 1));
  DeviceValue fLo = lo;
  // Negate 126-bit (fHi, fLo) when rounding quadrant up (carry == 1).
  V loIsZero = w.equal(fLo, w.integer(0));
  DeviceValue loNeg = w.negate(fLo);
  V borrowMask = arith::SubIOp::create(b, loc, loIsZero, c(1)); // -1 when lo != 0 else 0
  DeviceValue hiNeg = w.plus(w.negate(fHi), {borrowMask, borrowMask});
  hiNeg.high = keep(hiNeg.high, (1 << 30) - 1);
  V carryMask = w.mask(carry);
  fHi = w.select(carryMask, hiNeg, fHi);
  fLo = w.select(carryMask, loNeg, fLo);

  V hiZero = w.mask(w.equal(fHi, w.integer(0)));
  auto [bHi, pHi] = w.normalize(fHi);
  DeviceValue loShift = w.shiftBy(fLo, {plus(pHi, c(1)), c(0)}, /*left=*/false);
  DeviceValue top64(plus(bHi.low, loShift.low), plus(bHi.high, loShift.high));
  auto [bLo, pLo] = w.normalize(fLo);
  DeviceValue normVal = w.select(hiZero, bLo, top64);
  V pos = pick(hiZero, minus(pLo, c(64)), pHi);
  DeviceValue fracSig = rounded(normVal, 11);
  V bias = plus(c(1022 - 62), pos);
  fracSig.high = plus(fracSig.high, arith::MulIOp::create(b, loc, bias, c(hidden)));
  fracSig.high = plus(fracSig.high, pick(carryMask, c(INT32_MIN), c(0)));
  V allZero = pick(hiZero, w.equal(fLo, w.integer(0)), c(0));
  DeviceValue fracF64 = w.select(w.mask(allZero), w.integer(0), fracSig);
  DeviceValue rad = product(fracF64, constant(1.5707963267948966192313216916398));

  V small = w.mask(w.less(ax, constant(0.78539816339744830962), /*isUnsigned=*/true));
  return {w.select(small, ax, rad), pick(small, c(0), quadrant)};
}

DeviceValue DeviceDouble::sinCosTan(DeviceValue x, StringRef code) {
  auto ax = magnitude(x);
  auto [r, quadrant] = reduceAngle(x);
  DeviceValue rf = toFixed(r, 62);
  DeviceValue r2 = fixedMultiply(rf, rf);
  static constexpr int64_t sinCoeffs[] = {
      -38,
      12966,
      -3526632,
      740592679,
      -115532457973,
      12708570377060,
      -915017067148291,
      38430716820228233,
      -768614336404564651,
      unit,
  };
  static constexpr int64_t cosCoeffs[] = {
      -720,
      220414,
      -52899477,
      9627704831,
      -1270857037706,
      114377133393536,
      -6405119470038039,
      192153584101141163,
      -2305843009213693952,
      unit,
  };
  DeviceValue sinVal = product(r, fromFixed(evalFixedPoly(r2, sinCoeffs), 62));
  DeviceValue cosVal = fromFixed(evalFixedPoly(r2, cosCoeffs), 62);
  V odd = eq(keep(quadrant, 1), c(1));
  DeviceValue s = w.select(odd, cosVal, sinVal);
  DeviceValue d = w.select(odd, sinVal, cosVal);
  s = w.select(lt(c(1), quadrant), negateSign(s), s);
  s = w.select(lt(x.high, c(0)), negateSign(s), s);
  d = w.select(eq(keep(plus(quadrant, c(1)), 2), c(2)), negateSign(d), d);
  DeviceValue val = code == "sin" ? s : code == "cos" ? d : product(s, d, /*divide=*/true);
  val = w.select(w.mask(w.equal(ax, w.integer(infinity))), DeviceValue(c(0), c(int32_t(0xfff80000u))), val);
  return w.select(nan(ax), quiet(x), val);
}

DeviceValue DeviceDouble::atan(DeviceValue x) {
  auto ax = magnitude(x);
  auto seg0 = w.mask(w.less(ax, constant(0.26794919243112270647), /*isUnsigned=*/true));
  auto seg1 = w.mask(w.less(ax, constant(1.0), /*isUnsigned=*/true));
  auto seg2 = w.mask(w.less(ax, constant(3.73205080756887729353), /*isUnsigned=*/true));
  auto s3 = constant(1.73205080756887729353);
  auto one = constant(1.0);
  DeviceValue num = w.select(seg1, add(product(ax, s3), one, /*subtract=*/true),
                             w.select(seg2, add(ax, s3, /*subtract=*/true), one));
  DeviceValue den = w.select(seg1, add(s3, ax), w.select(seg2, add(one, product(ax, s3)), ax));
  DeviceValue t = w.select(seg0, ax, product(num, den, /*divide=*/true));
  DeviceValue tf = toFixed(t, 62);
  DeviceValue t2f = fixedMultiply(tf, tf);
  static constexpr int64_t atanCoeffs[] = {
      -(unit + 13) / 27,
      (unit + 12) / 25,
      -(unit + 11) / 23,
      (unit + 10) / 21,
      -(unit + 9) / 19,
      (unit + 8) / 17,
      -(unit + 7) / 15,
      (unit + 6) / 13,
      -(unit + 5) / 11,
      (unit + 4) / 9,
      -(unit + 3) / 7,
      (unit + 2) / 5,
      -(unit + 1) / 3,
      unit,
  };
  DeviceValue y = product(t, fromFixed(evalFixedPoly(t2f, atanCoeffs), 62));
  DeviceValue r = w.select(seg0, y,
                           w.select(seg1, add(constant(0.52359877559829887308), y),
                                    w.select(seg2, add(constant(1.04719755119659774615), y),
                                             add(constant(1.57079632679489661923), y, /*subtract=*/true))));
  return w.select(nan(ax), quiet(x), applySign(r, x));
}

DeviceValue DeviceDouble::asinAcos(DeviceValue x, bool cosine) {
  auto ax = magnitude(x);
  auto one = constant(1.0);
  auto half = constant(0.5);
  V large = w.mask(w.less(half, ax, /*isUnsigned=*/true));
  auto dm = add(one, ax, /*subtract=*/true);
  auto dp = add(one, ax);
  auto rad = w.select(large, product(dm, dp, /*divide=*/true), product(dm, dp));
  auto rt = sqrt(rad);
  auto t = w.select(large, rt, product(ax, rt, /*divide=*/true));
  auto ang = atan(t);
  auto twoAng = add(ang, ang);
  DeviceValue res;
  if (!cosine) {
    res = applySign(w.select(large, add(constant(1.57079632679489661923), twoAng, /*subtract=*/true), ang), x);
  } else {
    auto direct = add(constant(1.57079632679489661923), applySign(ang, x), /*subtract=*/true);
    auto largeRes = w.select(lt(x.high, c(0)), add(constant(3.14159265358979323846), twoAng, /*subtract=*/true), twoAng);
    res = w.select(large, largeRes, direct);
  }
  res = w.select(w.mask(w.less(one, ax, /*isUnsigned=*/true)), DeviceValue(c(0), c(int32_t(0xfff80000u))), res);
  return w.select(nan(ax), quiet(x), res);
}

std::pair<DeviceValue, DeviceValue> DeviceDouble::gaussian(DeviceValue a) {
  auto one = constant(1.0);
  static constexpr int64_t erf0Coeffs[] = {
      -1, 22, -418, 7537, -128367, 2058299, -30950717, 434548062, -5668018204, 68286124081, -754741371423,
      7591810265492, -68832413073798, 555954105596059, -3942220021499331, 24091344575829244, -123898343532836110,
      520373042837911661, -1734576809459705538, 5203730428379116615,
  };
  static constexpr int64_t erfc1Coeffs[] = {
      1391409729205569478, -487685340359990865, 78882190556740706, -11933578103809149, 1704546145468153,
      -231500000088033, 30058670495096, -3747663480965, 450270739778, -52287925866, 5883528720, -642868327,
      68339008, -7079325, 715686, -70701, 6833, -647, 60, -5,
  };
  static constexpr int64_t erfc2Coeffs[] = {
      646376080064694990, -261833313349851520, 51694525074336447, -9966391287250314, 1879158993540599,
      -346972721169029, 62811402896805, -11159410510160, 1947620214119, -334185806681, 56418116294, -9377620498,
      1535611203, -247875253, 39461853, -6199062, 961336, -147234, 22279, -3332, 493, -72, 10, -1,
  };
  static constexpr int64_t erfc3Coeffs[] = {
      431450626929931043, -2907834276042115, -701801377325669, 14011214616425, 1479756909961,
      -78327449331, -3849389560, 491307398, 3940568, -3203013, 110372, 19175, -1883, -69,
  };
  DeviceValue af = toFixed(a, 62);
  DeviceValue a2f = fixedMultiply(af, af);
  DeviceValue center0 = product(a, fromFixed(evalFixedPoly(a2f, erf0Coeffs), 62));
  DeviceValue tail0 = add(one, center0, /*subtract=*/true);

  DeviceValue aHi(keep(a.low, int32_t(0xf8000000u)), a.high);
  DeviceValue aLo = add(a, aHi, /*subtract=*/true);
  DeviceValue aHi2 = product(aHi, aHi);
  DeviceValue t = product(add(add(aHi, aHi), aLo), aLo);
  DeviceValue p1 = add(one, product(t, constant(1.0 / 3.0)), /*subtract=*/true);
  DeviceValue p2 = add(one, product(product(constant(0.5), t), p1), /*subtract=*/true);
  DeviceValue corr = add(one, product(t, p2), /*subtract=*/true);
  DeviceValue expNegA2 = product(exp(negateSign(aHi2)), corr);
  DeviceValue s1 = product(add(a, constant(1.75), /*subtract=*/true), constant(4.0 / 3.0));
  DeviceValue tail1 = product(expNegA2, fromFixed(evalFixedClenshaw(toFixed(s1, 62), erfc1Coeffs), 62));
  DeviceValue s2 = product(add(a, constant(4.25), /*subtract=*/true), constant(4.0 / 7.0));
  DeviceValue tail2 = product(expNegA2, fromFixed(evalFixedClenshaw(toFixed(s2, 62), erfc2Coeffs), 62));
  DeviceValue invA = product(constant(6.0), a, /*divide=*/true);
  DeviceValue s3 = add(add(invA, invA), one, /*subtract=*/true);
  DeviceValue tail3 = product(expNegA2, product(invA, fromFixed(evalFixedClenshaw(toFixed(s3, 62), erfc3Coeffs), 62)));
  DeviceValue tail = w.select(
      w.mask(w.less(a, constant(2.5), /*isUnsigned=*/true)), tail1,
      w.select(w.mask(w.less(a, constant(6.0), /*isUnsigned=*/true)), tail2,
               w.select(w.mask(w.less(a, constant(27.5), /*isUnsigned=*/true)), tail3, w.integer(0))));
  V in0 = w.mask(w.less(a, one, /*isUnsigned=*/true));
  return {w.select(in0, center0, add(one, tail, /*subtract=*/true)), w.select(in0, tail0, tail)};
}

DeviceValue DeviceDouble::erf(DeviceValue x) {
  auto ax = magnitude(x);
  auto [center, tail] = gaussian(ax);
  (void)tail;
  return w.select(nan(ax), quiet(x), applySign(center, x));
}

DeviceValue DeviceDouble::sigmoid(DeviceValue x) {
  auto ax = magnitude(x);
  auto one = constant(1.0);
  auto e = exp(negateSign(ax));
  auto scale = product(one, add(one, e), /*divide=*/true);
  auto res = w.select(lt(x.high, c(0)), product(e, scale), scale);
  return w.select(nan(ax), quiet(x), res);
}
} // namespace tspc::ir
