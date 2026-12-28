// The remainder of two floating operands is an integer operation on
// significands. Dividing in floating point first loses the quotient's
// low bits and may even overflow for finite operands.
#include "DeviceRemainder.h"
#include "DeviceArithmetic.h"
#include "tspc/Tile/TileOps.h"

using namespace mlir;
namespace tspc::ir {
namespace {
class Remainder {
  OpBuilder &b;
  Location loc;
  int64_t lanes;
  DeviceWords w;
  DeviceFloat fp;
  using V = Value;
  V c(int32_t i) { return w.constant(i); }
  V add(V x, V y) { return arith::AddIOp::create(b, loc, x, y); }
  V sub(V x, V y) { return arith::SubIOp::create(b, loc, x, y); }
  V mul(V x, V y) { return arith::MulIOp::create(b, loc, x, y); }
  V keep(V x, int32_t bits) { return arith::AndIOp::create(b, loc, x, c(bits)); }
  V lt(V x, V y) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, y); }
  V pick(V test, V t, V f) { return arith::SelectOp::create(b, loc, test, t, f); }
  V real(V x) { return arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), x); }

  // Given normalized significands a,d and exponent gap g, compute
  // a * 2^g mod d. First reduce a to [0,d). Each full digit step
  // chooses a signed quotient and updates the residue *exactly*.
  DeviceValue residue(DeviceValue a, DeviceValue d, V gap, unsigned fraction, int maxGap) {
    constexpr int bits = 14, radix = 1 << bits;
    auto zero = w.integer(0);
    auto negative = w.negate(d);
    auto initial = w.select(w.mask(w.less(a, d)), a, w.plus(a, negative));
    const unsigned digits = fraction == 52 ? 4 : 2;
    auto split = [&](DeviceValue x) {
      SmallVector<V, 4> parts;
      for (unsigned i = 0; i < digits; ++i)
        parts.push_back(keep(w.shift(x, bits * i, false).low, radix - 1));
      return parts;
    };
    auto r = split(initial), m = split(d);
    auto top = [&](ArrayRef<V> v) { return add(mul(v.back(), c(radix)), v[digits - 2]); };
    auto word = c(0).getType();
    auto floating = VectorType::get({lanes}, b.getF32Type());
    auto asFloat = [&](V x) -> V { return arith::SIToFPOp::create(b, loc, floating, x); };
    auto scaled = [&](V x, V scale) -> V {
      V product = arith::MulFOp::create(b, loc, asFloat(x), scale);
      return tile::ConvertOp::create(b, loc, word, product);
    };
    // The leading pair contains at least 24 significant bits of d.
    // Dropping the suffix of r and d costs < 2^-22 in the ratio.
    // Including f32 conversions, reciprocal and product, the error
    // after scaling by 2^14 is < .02. Nearest integer conversion
    // therefore leaves |r'| < .52*d. Either adjacent quotient works.
    // The carry is an exact multiple of the radix with < 17 bits left.
    V inverse = fp.divide(fp.constant(radix), asFloat(top(m)));
    V unit = fp.constant(0x1p-14f);
    for (int end = bits; end <= maxGap; end += bits) {
      V take = lt(c(bits - 1), gap);
      V high = top(r);
      V q = scaled(high, inverse);
      V carry = c(0), previous = c(0);
      for (unsigned i = 0; i < digits; ++i) {
        V shifted = i + 1 == digits ? high : previous;
        V v = add(sub(shifted, mul(q, m[i])), carry);
        previous = r[i];
        if (i + 1 != digits) {
          V low = keep(v, radix - 1);
          carry = scaled(sub(v, low), unit);
          v = low;
        }
        r[i] = pick(take, v, previous);
      }
      gap = pick(take, sub(gap, c(bits)), gap);
    }
    auto value = w.select(lt(r.back(), c(0)), {r.back(), c(-1)}, {r.back(), c(0)});
    for (unsigned i = digits - 1; i--;)
      value = w.plus(w.shift(value, bits, true), {r[i], zero.high});
    value = w.select(lt(value.high, c(0)), w.plus(value, d), value);
    // The remaining gap is at most 13. The subtraction fits a signed
    // pair even when twice the residue has 54 significant bits.
    for (int i = 0; i < bits - 1; ++i) {
      auto twice = w.plus(value, value);
      auto next = w.plus(twice, negative);
      value = w.select(lt(c(i), gap), w.select(lt(next.high, c(0)), twice, next), value);
    }
    return value;
  }

public:
  Remainder(OpBuilder &b, Location loc, int64_t lanes)
      : b(b), loc(loc), lanes(lanes), w(b, loc, lanes), fp(b, loc, lanes) {}

  DeviceValue evaluate(Type type, DeviceValue x, DeviceValue y, bool truncating) {
    bool wide = type.isF64();
    const int frac = wide ? 52 : 23, bias = wide ? 1023 : 127;
    const int unit = 1 << (frac % 32);
    const int64_t infinity = int64_t(2 * bias + 1) << frac;
    DeviceArithmetic math(b, loc, lanes, type);
    auto bits = [&](DeviceValue v) -> DeviceValue {
      if (wide)
        return v;
      V raw = arith::BitcastOp::create(b, loc, c(0).getType(), math.extend(v).low);
      return {raw, c(0)};
    };
    auto top = [&](DeviceValue &v) -> V & { return wide ? v.high : v.low; };
    auto ax = bits(x), ay = bits(y);
    V sx = keep(top(ax), INT32_MIN), sy = keep(top(ay), INT32_MIN);
    top(ax) = keep(top(ax), INT32_MAX);
    top(ay) = keep(top(ay), INT32_MAX);
    auto unpack = [&](DeviceValue v) {
      V field = w.right(top(v), frac % 32);
      V normal = lt(c(0), field);
      top(v) = add(keep(top(v), unit - 1), pick(normal, c(unit), c(0)));
      auto [normalized, position] = w.normalize(v);
      auto sig = w.shift(normalized, 63 - frac, false);
      return std::make_pair(sig, add(pick(normal, field, c(1)), sub(position, c(frac))));
    };
    auto [a, ex] = unpack(ax);
    auto [d, ey] = unpack(ay);
    auto zero = w.integer(0);
    auto invalidY = w.mask(w.equal(ay, zero));
    d = w.select(invalidY, w.integer(INT64_C(1) << frac), d);
    auto r = residue(a, d, sub(ex, ey), frac, wide ? 2097 : type.isF16() ? 39 : 276);
    auto [normalized, position] = w.normalize(r);
    V exponent = add(ey, sub(position, c(frac)));
    V displacement = pick(lt(exponent, c(1)), sub(c(1), exponent), c(0));
    auto mag = w.shiftBy(normalized, add(displacement, c(63 - frac)), false);
    V base = mul(pick(lt(c(0), exponent), sub(exponent, c(1)), c(0)), c(unit));
    top(mag) = add(top(mag), base);
    mag = w.select(w.mask(w.equal(r, zero)), zero, mag);
    mag = w.select(w.mask(w.less(ax, ay)), ax, mag);
    if (!truncating) {
      DeviceValue complement;
      if (wide) {
        complement = DeviceDouble(b, loc, lanes).add(ay, mag, true);
      } else {
        V diff = arith::SubFOp::create(b, loc, real(ay.low), real(mag.low));
        complement = {arith::BitcastOp::create(b, loc, c(0).getType(), diff), c(0)};
      }
      complement = w.select(w.mask(w.equal(mag, zero)), zero, complement);
      mag = w.select(w.mask(w.equal(sx, sy)), mag, complement);
    }
    top(mag) = add(top(mag), truncating ? sx : sy);
    auto nan = w.integer(infinity + (INT64_C(1) << (frac - 1)));
    top(nan) = add(top(nan), c(INT32_MIN));
    mag = w.select(invalidY, nan, mag);
    mag = w.select(w.mask(w.less(ax, w.integer(infinity))), mag, nan);
    mag = w.select(w.mask(w.less(w.integer(infinity), ay)), nan, mag);
    return wide ? mag : math.finish(real(mag.low));
  }
};
} // namespace

DeviceValue floatingRemainder(OpBuilder &b, Location loc, int64_t lanes, Type type, DeviceValue x,
                              DeviceValue y, bool truncating) {
  return Remainder(b, loc, lanes).evaluate(type, x, y, truncating);
}
} // namespace tspc::ir
