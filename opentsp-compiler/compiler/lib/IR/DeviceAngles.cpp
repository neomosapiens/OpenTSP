#include "DeviceFloat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;
namespace tspc::ir {
// For a positive binary32 value x = M * 2^(E-23), keep x*2/pi
// modulo four, with 62 fractional bits. The whole quotient never
// passes through binary32 or an integer conversion. This also works
// when a unit in x is many quadrants wide.
std::pair<Value, Value> DeviceFloat::reduceAngle(Value x) {
  constexpr int unit = 1 << 23;
  Value raw = keep(bits(x), INT32_MAX);
  Value exponent = sub(raw, c(127 * unit));
  auto test = [&](int bit) { return eq(keep(exponent, unit << bit), c(unit << bit)); };
  // First 256 fractional bits of 2/pi. Select the window at the start
  // of a sixteen-binade group, then shift it by the low exponent bits.
  APInt fixed(288, "A2F9836E4E441529FC2757D1F534DDC0DB6295993C439041FE5163ABDEBBC561", 16);
  SmallVector<Value, 3> parts;
  for (int i = 0; i < 3; ++i) {
    SmallVector<Value, 8> choices;
    for (int group = 0; group < 8; ++group) {
      auto offset = 256 - (16 * group + 39 + 32) + 32 * i;
      choices.push_back(c(int32_t(fixed.extractBitsAsZExtValue(32, offset))));
    }
    for (int j = 0; j < 3; ++j) {
      Value use = test(j + 4);
      for (int k = 0; k < (4 >> j); ++k)
        choices[k] = pick(use, choices[2*k+1], choices[2*k]);
    }
    parts.push_back(choices.front());
  }
  for (int j = 0; j < 4; ++j) {
    Value use = test(j);
    int count = 1 << j;
    for (int k = 2; k >= 0; --k) {
      Value shifted = mul(parts[k], c(1 << count));
      if (k)
        shifted = add(shifted, words.right(parts[k-1], 32-count));
      parts[k] = pick(use, shifted, parts[k]);
    }
  }
  DeviceValue sig(add(keep(raw, unit - 1), c(unit)), c(0));
  auto multiple = words.product({parts[1], parts[2]}, sig);
  // Carry the high word of the remaining fraction into the product.
  auto extra = words.product({parts[0], c(0)}, sig);
  multiple = words.plus(multiple, {extra.high, c(0)});
  Value carry = words.right(keep(multiple.high, 1 << 29), 29);
  Value quadrant = keep(add(words.right(multiple.high, 30), carry), 3);
  Value integer = sub(keep(multiple.high, (1 << 30)-1), mul(carry, c(1 << 30)));
  auto asFloat = [&](Value v) -> Value { return arith::SIToFPOp::create(b, loc, fp, v); };
  Value tail = arith::MulFOp::create(b, loc, asFloat(words.right(multiple.low, 8)), constant(0x1p-24f));
  Value residual = arith::AddFOp::create(b, loc, asFloat(integer), tail);
  Value angle = arith::MulFOp::create(b, loc, residual, constant(0x1.921fb6p-30f));
  Value small = lt(raw, c(127 * unit));
  return {pick(small, real(raw), angle), pick(small, c(0), quadrant)};
}
} // namespace tspc::ir
