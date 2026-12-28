#include "DeviceParameters.h"
#include "DeviceWords.h"
#include "tspc/Tile/TileOps.h"
#include <cmath>

using namespace mlir;
namespace tspc::ir {
Value DeviceWords::right(Value x, unsigned bits) {
  if (!bits)
    return x;
  if (bits >= 32)
    return constant(0);
  if (bits == 31)
    return predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, constant(0)));
  // Divide by an exact power of two after clearing the discarded bits.
  // If there are more than 24 remaining bits, split the input into two
  // exact terms. Mask off sign extension after recombining in I32.
  auto fp = VectorType::get(type.getShape(), b.getF32Type());
  Value scale = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(
      fp, b.getF32FloatAttr(std::ldexp(1.f, -int(bits)))));
  auto part = [&](uint32_t mask) -> Value {
    Value integral = arith::AndIOp::create(b, loc, x, constant(int32_t(mask)));
    Value exact = arith::SIToFPOp::create(b, loc, fp, integral);
    Value divided = arith::MulFOp::create(b, loc, exact, scale);
    return tile::ConvertOp::create(b, loc, type, divided);
  };
  uint32_t kept = UINT32_MAX << bits;
  Value result = bits >= 8 ? part(kept) : add(part(0xffff0000u), part(0xffffu & kept));
  return arith::AndIOp::create(b, loc, result, constant(UINT32_MAX >> bits));
}

Value DeviceWords::rightNonNeg(Value x, unsigned bits) {
  if (!bits)
    return x;
  if (bits >= 31)
    return constant(0);
  // Precondition: 0 <= x < (1 << min(31u, 24u + bits)), so x & kept fits in
  // [0, 2^31) with at most 24 significant bits and zero sign extension.
  auto fp = VectorType::get(type.getShape(), b.getF32Type());
  Value scale = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(
      fp, b.getF32FloatAttr(std::ldexp(1.f, -int(bits)))));
  Value integral = arith::AndIOp::create(b, loc, x, constant(int32_t(UINT32_MAX << bits)));
  Value exact = arith::SIToFPOp::create(b, loc, fp, integral);
  Value divided = arith::MulFOp::create(b, loc, exact, scale);
  return tile::ConvertOp::create(b, loc, type, divided);
}

DeviceValue DeviceWords::shiftRightSmallHigh(DeviceValue x, unsigned n) {
  if (n >= 1 && n < 32 && x.high)
    return {add(right(x.low, n), mul(x.high, constant(int32_t(1u << (32 - n))))),
            rightNonNeg(x.high, n)};
  return shift(x, n, false);
}

DeviceValue DeviceWords::shift(DeviceValue x, unsigned n, bool left) {
  if (!n)
    return x;
  auto up = [&](Value word, unsigned amount) {
    return amount ? mul(word, constant(int32_t(1u << amount))) : word;
  };
  if (!x.high)
    return n >= 32 ? constant(0) : (left ? up(x.low, n) : right(x.low, n));
  if (n >= 64)
    return integer(0);
  if (n >= 32)
    return left ? DeviceValue(constant(0), up(x.low, n - 32)) : DeviceValue(right(x.high, n - 32), constant(0));
  if (left)
    return {up(x.low, n), add(up(x.high, n), right(x.low, 32 - n))};
  return {add(right(x.low, n), up(x.high, 32 - n)), right(x.high, n)};
}

DeviceValue DeviceWords::shiftBy(DeviceValue x, DeviceValue count, bool left) {
  int width = x.high ? 64 : 32;
  for (int n = 1; n < width; n *= 2) {
    Value test = arith::AndIOp::create(b, loc, count.low, constant(n));
    Value present = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, test, constant(n));
    x = select(present, shift(x, n, left), x);
  }
  auto limit = count.high ? integer(width) : DeviceValue(constant(width));
  return select(mask(less(count, limit, true)), x, x.high ? integer(0) : DeviceValue(constant(0)));
}

DeviceValue DeviceWords::negate(DeviceValue value) {
  Value zero = constant(0);
  Value lo = sub(zero, value.low);
  if (!value.high)
    return lo;
  Value borrow = predicate(unsignedLess(zero, value.low));
  return {lo, sub(sub(zero, value.high), borrow)};
}

// Normalize a nonzero unsigned magnitude to a leading one at bit 63.
// The second result is the original leading-bit position.
std::pair<DeviceValue, Value> DeviceWords::normalize(DeviceValue x) {
  Value exponent = constant(63);
  for (unsigned n : {32, 16, 8, 4, 2, 1}) {
    Value head = n == 32 ? x.high : Value(arith::AndIOp::create(b, loc, x.high, constant(UINT32_MAX << (32 - n))));
    Value move = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, head, constant(0));
    x = select(move, shift(x, n, true), x);
    exponent = arith::SelectOp::create(b, loc, move, sub(exponent, constant(n)), exponent);
  }
  return {x, exponent};
}

FailureOr<DeviceValue> DeviceWords::bitwise(Operation *op, StringRef code, ArrayRef<DeviceValue> args,
                                           IntegerType logical) {
  if (code == "bitshift") {
    auto direction = DeviceParameters(op).text("direction", "");
    if (direction != "LEFT" && direction != "RIGHT")
      return op->emitOpError("invalid word shift direction");
    bool left = direction == "LEFT";
    int width = int(logical.getWidth());
    bool isSigned = !logical.isUnsigned() && width > 1;
    DeviceValue x = args[0], count = args[1];
    DeviceValue zero = x.high ? integer(0) : DeviceValue(constant(0));
    auto limit = count.high ? integer(width) : DeviceValue(constant(width));
    Value inRange = mask(less(count, limit, /*isUnsigned=*/true));
    if (left || !isSigned) {
      DeviceValue shifted = shiftBy(x, count, left);
      return truncate(logical, select(inRange, shifted, zero));
    }
    Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                        x.high ? x.high : x.low, constant(0));
    auto invert = [&](DeviceValue v) {
      return DeviceValue(sub(constant(-1), v.low), v.high ? sub(constant(-1), v.high) : Value());
    };
    DeviceValue magShifted = shiftBy(select(isNeg, invert(x), x), count, false);
    DeviceValue arithShifted = select(isNeg, invert(magShifted), magShifted);
    DeviceValue minusOne = x.high ? integer(-1) : DeviceValue(constant(-1));
    DeviceValue overflow = select(isNeg, minusOne, zero);
    return truncate(logical, select(inRange, arithShifted, overflow));
  }
  if (code != "bitwisenot" && code != "bitwiseand" && code != "bitwiseor" && code != "bitwisexor")
    return op->emitOpError("unknown bit operation ") << code;
  auto apply = [&](Value a, Value c) -> Value {
    if (code == "bitwisenot")
      return sub(constant(-1), a);
    Value both = arith::AndIOp::create(b, loc, a, c);
    if (code == "bitwiseand")
      return both;
    Value either = sub(add(a, c), both);
    return code == "bitwiseor" ? either : sub(either, both);
  };
  auto other = args.size() > 1 ? args[1] : DeviceValue();
  DeviceValue out(apply(args[0].low, other.low));
  if (args[0].high)
    out.high = apply(args[0].high, other.high);
  return truncate(logical, out);
}
} // namespace tspc::ir
