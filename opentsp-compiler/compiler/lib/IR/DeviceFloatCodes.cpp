#include "DeviceFloat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <cmath>

using namespace mlir;
namespace tspc::ir {
namespace {
constexpr int32_t unit = 1 << 23;
constexpr int32_t infinity = 0x7f800000;
struct Format {
  int fraction, bias, sign, largest, overflow, nan;
  bool unsignedZero;
};
Format format(Type type) {
  if (isa<Float4E2M1FNType>(type))
    return {1, 1, 8, 7, 7, 8, false};
  if (isa<Float8E4M3FNType>(type))
    return {3, 7, 128, 126, 127, 127, false};
  if (isa<Float8E4M3FNUZType>(type))
    return {3, 8, 128, 127, 128, 128, true};
  if (isa<Float8E5M2Type>(type))
    return {2, 15, 128, 123, 124, 126, false};
  assert(isa<Float8E5M2FNUZType>(type));
  return {2, 16, 128, 127, 128, 128, true};
}
} // namespace

Value DeviceFloat::unpackCompact(Type type, Value code) {
  if (isa<Float8E8M0FNUType>(type)) {
    // Exponent zero denotes 2^-127. Exponent 255 is the only NaN.
    Value normal = mul(code, c(unit));
    return real(pick(eq(code, c(255)), c(0x7fc00000), pick(eq(code, c(0)), c(unit / 2), normal)));
  }
  auto f = format(type);
  Value mag = keep(code, f.sign - 1);
  Value sign = pick(lt(mag, code), c(INT32_MIN), c(0));
  Value normal = add(mul(mag, c(unit >> f.fraction)), c((127 - f.bias) * unit));
  Value denorm = arith::SIToFPOp::create(b, loc, fp, mag);
  denorm = arith::MulFOp::create(b, loc, denorm, constant(std::ldexp(1.f, 1 - f.bias - f.fraction)));
  Value result = pick(lt(mag, c(1 << f.fraction)), bits(denorm), normal);
  if (isa<Float8E5M2Type>(type)) {
    Value payload = mul(keep(code, 3), c(unit / 4));
    result = pick(lt(c(f.largest), mag), add(c(infinity), payload), result);
  } else if (isa<Float8E4M3FNType>(type)) {
    result = pick(eq(mag, c(f.nan)), c(0x7fc00000), result);
  }
  Value raw = add(sign, result);
  return real(f.unsignedZero ? pick(eq(code, c(f.nan)), c(0x7fc00000), raw) : raw);
}

Value DeviceFloat::packCompact(Type type, Value value, bool saturate, StringRef mode) {
  Value raw = bits(value), mag = keep(raw, INT32_MAX);
  if (isa<Float8E8M0FNUType>(type)) {
    // ONNX Cast-24 FLOAT8E8M0: saturate=1 maps +0/underflow->0x00 and +Inf/overflow->0xfe;
    // saturate=0 maps +0/underflow/+Inf/overflow->0xff (NaN). Negative inputs remain unspecified (0xff).
    Value origExp = words.right(mag, 23);
    Value tail = keep(mag, unit - 1);
    Value exp = origExp;
    if (mode != "down") {
      bool nearest = mode == "nearest";
      Value threshold = pick(eq(origExp, c(0)), c(nearest ? 3 * unit / 4 : unit / 2 + 1),
                             c(nearest ? unit / 2 : 1));
      exp = pick(lt(tail, threshold), exp, add(exp, c(1)));
    }
    Value subUnder = mode == "down" ? lt(tail, c(unit / 2))
                     : mode == "nearest" ? lt(tail, c(3 * unit / 8))
                                         : lt(tail, c(unit / 4 + 1));
    Value oob = lt(c(254), exp);
    Value code = pick(oob, c(saturate ? 254 : 255), exp);
    code = pick(eq(origExp, c(0)), pick(subUnder, c(saturate ? 0 : 255), code), code);
    code = pick(eq(mag, c(0)), c(saturate ? 0 : 255), code);
    code = pick(eq(mag, c(infinity)), c(saturate ? 254 : 255), code);
    code = pick(lt(c(infinity), mag), c(255), code);
    return pick(lt(raw, c(0)), c(255), code);
  }
  auto f = format(type);
  // Normal values share the high mantissa bits with binary32. Bias
  // adjustment changes only exponent bits. Keep the parity of the retained
  // bit to decide exact halfway cases, including carries between binades.
  int quantum = unit >> f.fraction;
  Value high = words.right(mag, 23 - f.fraction);
  Value normal = sub(high, c((127 - f.bias) << f.fraction));
  Value above = lt(c(quantum / 2), add(keep(mag, quantum - 1), keep(high, 1)));
  normal = pick(above, add(normal, c(1)), normal);
  // Subnormals use a fixed spacing. At the selected power of two the
  // binary32 adder rounds directly to that spacing, including a carry to
  // the first normal. Mask large lanes before adding the bias.
  Value small = lt(mag, c((128 - f.bias) * unit));
  int scale = (127 + 24 - f.bias - f.fraction) * unit;
  Value offset = real(c(scale));
  Value shifted = arith::AddFOp::create(b, loc, offset, real(pick(small, mag, c(0))));
  Value code = pick(small, sub(bits(shifted), c(scale)), normal);
  code = pick(lt(c(f.largest), code), c(saturate ? f.largest : f.overflow), code);
  Value sign = pick(lt(raw, c(0)), c(f.sign), c(0));
  if (f.unsignedZero) {
    sign = pick(eq(code, c(0)), c(0), sign);
    sign = pick(eq(code, c(f.nan)), c(0), sign);
  }
  Value nan = f.unsignedZero || f.sign == 8 ? c(f.nan) : add(sign, c(f.nan));
  return pick(lt(c(infinity), mag), nan, add(sign, code));
}
} // namespace tspc::ir
