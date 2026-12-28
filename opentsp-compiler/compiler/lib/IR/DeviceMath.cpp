#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;
namespace tspc::ir {
namespace {
struct ScalarMath {
  OpBuilder &b;
  Location loc;
  DeviceFloat &fp;
  Value c(float v) { return fp.constant(v); }
  Value add(Value a, Value d) { return arith::AddFOp::create(b, loc, a, d); }
  Value sub(Value a, Value d) { return arith::SubFOp::create(b, loc, a, d); }
  Value mul(Value a, Value d) { return arith::MulFOp::create(b, loc, a, d); }
  Value neg(Value a) { return arith::NegFOp::create(b, loc, a); }
  Value abs(Value a) { return math::AbsFOp::create(b, loc, a); }
  Value exp(Value a) { return math::ExpOp::create(b, loc, a); }
  Value lt(Value a, Value d) { return arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, a, d); }
  Value pick(Value test, Value a, Value d) { return arith::SelectOp::create(b, loc, test, a, d); }
  Value poly(Value x, ArrayRef<float> coefficients) {
    Value p = c(coefficients.back());
    for (float v : llvm::reverse(coefficients.drop_back()))
      p = add(c(v), mul(p, x));
    return p;
  }

  // The relative error of the affine seed is at most 1/17 on [1, 2].
  // Three Newton steps square the error three times before f32 rounding.
  Value unitReciprocal(Value x) {
    Value inv = sub(c(24.f / 17), mul(c(8.f / 17), x));
    for (int i = 0; i < 3; ++i)
      inv = mul(inv, sub(c(2), mul(x, inv)));
    return inv;
  }
  Value sigmoid(Value x) {
    Value e = exp(neg(abs(x)));
    Value scale = unitReciprocal(add(c(1), e));
    return pick(lt(x, c(0)), mul(e, scale), scale);
  }
  Value log1pSmall(Value x) {
    // With |x| <= sqrt(2)-1, the atanh series has |t| < 0.18.
    Value d = add(c(1), mul(c(.5f), x));
    Value upper = lt(d, c(1));
    Value inv = unitReciprocal(pick(upper, add(d, d), d));
    Value t = mul(x, pick(upper, inv, mul(inv, c(.5f))));
    Value p = poly(mul(t, t), {1, 1.f/3, 1.f/5, 1.f/7, 1.f/9, 1.f/11});
    return mul(add(t, t), p);
  }
  Value expm1(Value x) {
    auto p = poly(x, {1, .5f, 1.f/6, 1.f/24, 1.f/120, 1.f/720, 1.f/5040, 1.f/40320});
    return pick(lt(abs(x), c(.375f)), mul(x, p), sub(exp(x), c(1)));
  }
  // Evaluate erf(x)/x on [0,1] in x^2 and erfc(x)*exp(x^2) on [1,6].
  // Coefficients are least squares fits on 1024 first-kind Chebyshev
  // nodes in the indicated variable, scaled to [-1,1] before evaluation.
  std::pair<Value, Value> gaussian(Value a) {
    Value square = mul(a, a);
    Value center = mul(a, poly(sub(add(square, square), c(1)),
        {0.9654687643f, -0.1405360848f, 0.01985249668f, -0.002285485622f,
         0.0002175171685f, -1.753682409e-05f, 1.223362574e-06f, -7.55749312e-08f, 4.138780874e-09f}));
    Value scaled = mul(c(.4f), sub(a, c(3.5f)));
    Value tail = mul(exp(neg(square)), poly(scaled,
        {0.1552936584f, -0.1033089384f, 0.06663206965f, -0.04176701978f, 0.025495857f, -0.01517931651f,
         0.008830423467f, -0.005047636107f, 0.002818357665f, -0.001469582203f, 0.0007803838234f,
         -0.0005462192348f, 0.0002918556274f, -3.080022452e-06f, -3.499054401e-06f,
         -8.170881483e-05f, 4.096613338e-05f}));
    tail = pick(lt(c(6), a), c(0), tail);
    auto small = lt(a, c(1));
    return {pick(small, center, sub(c(1), tail)), pick(small, sub(c(1), center), tail)};
  }
};
} // namespace

// A nonempty sum of exp(score - maximum) has at least one exact
// unit term, or is nonfinite. Extract the normal exponent directly
// and retain the ordinary logarithm's approximation and order.
Value DeviceFloat::logMass(Value x) {
  ScalarMath m{b, loc, *this};
  Value raw = bits(x), field = keep(raw, 0x7f800000);
  Value mantissa = real(add(keep(raw, 0x7fffff), c(127 << 23)));
  Value reduce = m.lt(constant(1.41421356237f), mantissa);
  Value fraction = pick(reduce, m.mul(mantissa, constant(.5f)), mantissa);
  Value scale = m.mul(arith::SIToFPOp::create(b, loc, fp, field), constant(0x1p-23f));
  Value e = m.sub(scale, pick(reduce, constant(126), constant(127)));
  Value result = m.add(m.mul(e, constant(0.69314718056f)), m.log1pSmall(m.sub(fraction, constant(1))));
  return pick(eq(field, c(0x7f800000)), x, result);
}

Value DeviceFloat::log(Value x) {
  ScalarMath m{b, loc, *this};
  Value raw = bits(x), ax = keep(raw, INT32_MAX);
  auto [sig, exponent] = normalize(ax);
  Value mantissa = real(add(sig, c(126 << 23)));
  Value reduce = m.lt(constant(1.41421356237f), mantissa);
  Value fraction = pick(reduce, m.mul(mantissa, constant(.5f)), mantissa);
  Value e = arith::SIToFPOp::create(b, loc, fp, add(exponent, words.predicate(reduce)));
  Value result = m.add(m.mul(e, constant(0.69314718056f)), m.log1pSmall(m.sub(fraction, constant(1))));
  result = pick(eq(raw, c(0x7f800000)), x, result);
  result = pick(lt(raw, c(0)), real(c(int32_t(0xffc00000u))), result);
  result = pick(eq(ax, c(0)), real(c(int32_t(0xff800000u))), result);
  return pick(words.mask(isNaN(x)), x, result);
}

Value DeviceFloat::activation(Operation *op, StringRef code, Value x, Value y) {
  ScalarMath m{b, loc, *this};
  DeviceParameters params(op);
  auto param = [&](StringRef key, float fallback) { return constant(params.floating(key, fallback)); };
  if (code == "exp") return m.exp(x);
  if (code == "log") return log(x);
  if (code == "tanh") return math::TanhOp::create(b, loc, x);
  if (code == "sigmoid") return m.sigmoid(x);
  if (code == "div_count") return divide(x, constant(params.integer("count", 1)));
  Value zero = constant(0), one = constant(1);
  Value negative = m.lt(x, zero);
  if (code == "sin" || code == "cos" || code == "tan") {
    auto [r, quadrant] = reduceAngle(x);
    Value square = m.mul(r, r);
    Value sine = m.mul(r, m.poly(square, {1, -1.f/6, 1.f/120, -1.f/5040, 1.f/362880, -1.f/39916800}));
    Value cosine = m.poly(square, {1, -.5f, 1.f/24, -1.f/720, 1.f/40320, -1.f/3628800, 1.f/479001600});
    Value odd = eq(keep(quadrant, 1), c(1));
    Value s = pick(odd, cosine, sine), d = pick(odd, sine, cosine);
    s = pick(lt(c(1), quadrant), m.neg(s), s);
    s = pick(lt(bits(x), c(0)), m.neg(s), s);
    d = pick(eq(keep(add(quadrant, c(1)), 2), c(2)), m.neg(d), d);
    Value value = code == "sin" ? s : code == "cos" ? d : divide(s, d);
    return pick(lt(keep(bits(x), INT32_MAX), c(0x7f800000)), value, real(c(0x7fc00000)));
  }
  constexpr float pi = 3.14159265358979323846f;
  auto sign = [&](Value y) { return pick(lt(bits(x), c(0)), m.neg(y), y); };
  if (code == "asin" || code == "acos") {
    // Half-angle reduction keeps the power series inside [-.5, .5]
    // and avoids cancellation in acos near the positive endpoint.
    Value a = m.abs(x);
    Value large = m.lt(constant(.5f), a);
    Value r = pick(large, sqrt(m.mul(constant(.5f), m.sub(one, a))), a);
    Value y = m.mul(r, m.poly(m.mul(r, r),
        {1, 1.f/6, 3.f/40, 5.f/112, 35.f/1152, 63.f/2816, 231.f/13312,
         143.f/10240, 6435.f/557056, 12155.f/1245184, 46189.f/5505024}));
    if (code == "asin")
      return sign(pick(large, m.sub(constant(pi/2), m.add(y, y)), y));
    Value direct = m.sub(constant(pi/2), sign(y));
    return pick(large, pick(negative, m.sub(constant(pi), m.add(y, y)), m.add(y, y)), direct);
  }
  if (code == "atan") {
    Value a = m.abs(x);
    Value large = m.lt(constant(2.41421356237f), a);
    Value small = m.lt(a, constant(.41421356237f));
    Value num = pick(large, one, m.sub(a, one)), den = pick(large, a, m.add(a, one));
    Value t = pick(small, a, divide(num, den));
    Value y = m.mul(t, m.poly(m.mul(t, t),
        {1, -1.f/3, 1.f/5, -1.f/7, 1.f/9, -1.f/11, 1.f/13, -1.f/15, 1.f/17}));
    return sign(pick(small, y, pick(large, m.sub(constant(pi/2), y), m.add(constant(pi/4), y))));
  }
  if (code == "sinh" || code == "cosh") {
    Value a = m.abs(x);
    Value e = m.exp(m.sub(a, constant(.69314718056f)));
    Value d = m.mul(constant(.5f), m.exp(m.neg(a)));
    if (code == "cosh")
      return m.add(e, d);
    Value near = m.mul(a, m.poly(m.mul(a, a), {1, 1.f/6, 1.f/120, 1.f/5040, 1.f/362880}));
    return sign(pick(m.lt(a, constant(.5f)), near, m.sub(e, d)));
  }
  if (code == "atanh") {
    Value a = m.abs(x);
    Value near = m.mul(a, m.poly(m.mul(a, a), {1, 1.f/3, 1.f/5, 1.f/7, 1.f/9, 1.f/11, 1.f/13}));
    Value far = m.mul(constant(.5f), m.sub(log(m.add(one, a)), log(m.sub(one, a))));
    return sign(pick(m.lt(a, constant(.25f)), near, far));
  }
  if (code == "acosh" || code == "asinh") {
    bool cosine = code == "acosh";
    Value a = cosine ? x : m.abs(x);
    Value sum = cosine ? m.mul(m.sub(a, one), m.add(a, one)) : m.add(one, m.mul(a, a));
    Value root = sqrt(sum);
    Value reduced = cosine ? m.add(m.sub(a, one), root) : m.add(a, m.sub(root, one));
    Value y = pick(m.lt(reduced, constant(.375f)), m.log1pSmall(reduced), log(m.add(a, root)));
    y = pick(m.lt(constant(1.e18f), a), m.add(log(a), constant(.69314718056f)), y);
    if (cosine)
      return pick(m.lt(x, one), real(c(0x7fc00000)), y);
    Value near = m.mul(a, m.poly(m.mul(a, a), {1, -1.f/6, 3.f/40, -5.f/112, 35.f/1152, -63.f/2816}));
    return sign(pick(m.lt(a, constant(.25f)), near, y));
  }
  if (code == "sign")
    return pick(negative, constant(-1), pick(m.lt(zero, x), one, pick(words.mask(isNaN(x)), x, zero)));
  if (code == "hardsigmoid") {
    auto z = m.add(m.mul(param("alpha", .2f), x), param("beta", .5f));
    return pick(m.lt(z, zero), zero, pick(m.lt(one, z), one, z));
  }
  if (code == "thresholdedrelu")
    return pick(m.lt(param("alpha", 1), x), x, zero);
  if (code == "shrink") {
    Value limit = param("lambd", .5f), bias = param("bias", 0);
    return pick(m.lt(x, m.neg(limit)), m.add(x, bias), pick(m.lt(limit, x), m.sub(x, bias), zero));
  }
  if (code == "leakyrelu" || code == "prelu")
    return pick(negative, m.mul(code == "prelu" ? y : param("alpha", .01f), x), x);
  if (code == "erf")
    return sign(m.gaussian(m.abs(x)).first);
  if (code == "celu") {
    auto alpha = param("alpha", 1);
    return pick(negative, m.mul(alpha, m.expm1(divide(x, alpha))), x);
  }
  if (code == "elu" || code == "selu") {
    auto alpha = param("alpha", code == "elu" ? 1 : 1.67326319f);
    Value v = pick(negative, m.mul(alpha, m.expm1(x)), x);
    return code == "elu" ? v : m.mul(param("gamma", 1.05070099f), v);
  }
  if (code == "softplus") {
    auto e = m.exp(m.neg(m.abs(x)));
    auto correction = pick(m.lt(e, constant(.4f)), m.log1pSmall(e), log(m.add(one, e)));
    return m.add(pick(negative, zero, x), correction);
  }
  if (code == "gelu" && params.text("approximate", "none") == "tanh") {
    Value term = m.mul(x, m.add(one, m.mul(constant(.044715f), m.mul(x, x))));
    return m.mul(x, m.sigmoid(m.mul(constant(1.5957691216f), term)));
  }
  auto [center, tail] = m.gaussian(m.mul(m.abs(x), constant(.7071067812f)));
  return m.mul(m.mul(x, constant(.5f)), pick(negative, tail, m.add(one, center)));
}
} // namespace tspc::ir
