#include "DeviceStableHlo.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include <algorithm>
#include <cmath>

using namespace mlir;

namespace tspc::ir::hlo {

namespace {

int bitWidthOf(Type elem) {
  Type s = storageElem(elem);
  if (auto it = dyn_cast<IntegerType>(s))
    return it.getWidth();
  if (auto ft = dyn_cast<FloatType>(s))
    return ft.getWidth();
  return 32;
}

Value maskI32Vec(OpBuilder &b, Location loc, int64_t lanes, int64_t count) {
  auto i1Vec = VectorType::get({lanes}, b.getI1Type());
  SmallVector<bool> bits(lanes, false);
  for (int64_t i = 0; i < std::min(lanes, count); ++i)
    bits[i] = true;
  return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i1Vec, ArrayRef<bool>(bits)));
}

FailureOr<DeviceValue> tryF16ToBits(OpBuilder &b, Location loc, int64_t lanes, Value f16Vec) {
  auto f32Vec = VectorType::get({lanes}, b.getF32Type());
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  DeviceWords w(b, loc, lanes);
  Value f32 = arith::ExtFOp::create(b, loc, f32Vec, f16Vec);
  Value raw = arith::BitcastOp::create(b, loc, i32Vec, f32);
  Value sign32 = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MIN));
  Value sign16 = w.right(sign32, 16);
  Value mag = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MAX));
  Value biased32 = w.right(mag, 23);
  Value mant32 = arith::AndIOp::create(b, loc, mag, w.constant(0x7fffff));
  Value mantTop = w.right(mant32, 13);

  Value normal = arith::AddIOp::create(
      b, loc, arith::MulIOp::create(b, loc, arith::SubIOp::create(b, loc, biased32, w.constant(112)), w.constant(1024)),
      mantTop);

  Value sig = arith::AddIOp::create(b, loc, w.constant(1024), mantTop);
  Value subShift = arith::SubIOp::create(b, loc, w.constant(113), biased32);
  Value subMant = w.shiftBy(DeviceValue(sig), DeviceValue(subShift), false).low;
  Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, w.constant(0));
  Value isSub = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, biased32, w.constant(113));
  Value isInf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, w.constant(0x7f800000));
  Value isNaN = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(0x7f800000), mag);

  Value body = arith::SelectOp::create(b, loc, isSub, subMant, normal);
  body = arith::SelectOp::create(b, loc, isZero, w.constant(0), body);
  body = arith::SelectOp::create(b, loc, isInf, w.constant(0x7c00), body);
  body = arith::SelectOp::create(b, loc, isNaN, w.constant(0x7e00), body);
  return DeviceValue(arith::AddIOp::create(b, loc, sign16, body));
}

Value bitsToF16(OpBuilder &b, Location loc, int64_t lanes, Value bits16) {
  auto f32Vec = VectorType::get({lanes}, b.getF32Type());
  auto f16Vec = VectorType::get({lanes}, b.getF16Type());
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  Value code = arith::AndIOp::create(b, loc, bits16, w.constant(0xffff));
  Value sign32 = arith::MulIOp::create(b, loc, arith::AndIOp::create(b, loc, code, w.constant(0x8000)), w.constant(65536));
  Value mag16 = arith::AndIOp::create(b, loc, code, w.constant(0x7fff));
  Value exp16 = w.right(mag16, 10);
  Value mant16 = arith::AndIOp::create(b, loc, mag16, w.constant(0x3ff));

  Value normExp = arith::MulIOp::create(b, loc, arith::AddIOp::create(b, loc, exp16, w.constant(112)), w.constant(1 << 23));
  Value normMant = arith::MulIOp::create(b, loc, mant16, w.constant(1 << 13));
  Value normal = arith::AddIOp::create(b, loc, normExp, normMant);

  // Subnormals/zero convert cleanly via float scale 2^-24: mant16 * 2^-24
  Value subF32 = arith::MulFOp::create(
      b, loc, arith::SIToFPOp::create(b, loc, f32Vec, mant16), fp.constant(std::ldexp(1.0f, -24)));
  Value subRaw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), subF32);

  Value isSubOrZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, exp16, w.constant(0));
  Value isInfOrNaN = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, exp16, w.constant(31));
  Value isInf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mant16, w.constant(0));
  Value infOrNaN = arith::SelectOp::create(b, loc, isInf, w.constant(0x7f800000), w.constant(0x7fc00000));

  Value mag32 = arith::SelectOp::create(b, loc, isSubOrZero, subRaw, normal);
  mag32 = arith::SelectOp::create(b, loc, isInfOrNaN, infOrNaN, mag32);
  Value f32 = arith::BitcastOp::create(b, loc, f32Vec, arith::AddIOp::create(b, loc, sign32, mag32));
  return arith::TruncFOp::create(b, loc, f16Vec, f32);
}

DeviceValue signExtendTo32Or64(OpBuilder &b, Location loc, int64_t lanes, int width, DeviceValue v) {
  DeviceWords w(b, loc, lanes);
  if (width == 64)
    return v;
  if (width == 32) {
    Value neg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, v.low, w.constant(0));
    return {v.low, arith::SelectOp::create(b, loc, neg, w.constant(-1), w.constant(0))};
  }
  uint32_t mask = (1u << width) - 1;
  uint32_t signBit = 1u << (width - 1);
  Value masked = arith::AndIOp::create(b, loc, v.low, w.constant(int32_t(mask)));
  Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                      w.constant(int32_t(signBit - 1)), masked);
  Value sext = arith::SelectOp::create(b, loc, isNeg, arith::SubIOp::create(b, loc, masked, w.constant(int32_t(1u << width))), masked);
  return {sext, {}};
}

DeviceValue zeroExtendTo32Or64(OpBuilder &b, Location loc, int64_t lanes, int width, DeviceValue v) {
  DeviceWords w(b, loc, lanes);
  if (width >= 32)
    return v;
  uint32_t mask = (1u << width) - 1;
  return {arith::AndIOp::create(b, loc, v.low, w.constant(int32_t(mask))), {}};
}

DeviceValue floatOrderedKey(OpBuilder &b, Location loc, int64_t lanes, Type elem, DeviceValue v) {
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  auto flipXor = [&](Value bits, Value maskConst) {
    // a ^ mask = a + mask - 2 * (a & mask)
    Value both = arith::AndIOp::create(b, loc, bits, maskConst);
    return arith::SubIOp::create(b, loc, arith::AddIOp::create(b, loc, bits, maskConst),
                                 arith::AddIOp::create(b, loc, both, both));
  };
  if (elem.isF64()) {
    Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, v.high, w.constant(0));
    Value loInv = arith::SubIOp::create(b, loc, w.constant(-1), v.low);
    Value hiInv = flipXor(v.high, w.constant(INT32_MAX));
    return w.select(isNeg, DeviceValue(loInv, hiInv), v);
  }
  Value f32 = v.low;
  if (elem.isF16())
    f32 = arith::ExtFOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), f32);
  else if (elem.isBF16())
    f32 = fp.unpackBFloat(f32);
  else if (compactFloat(elem))
    f32 = fp.unpackCompact(elem, f32);
  Value raw = arith::BitcastOp::create(b, loc, i32Vec, f32);
  Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, raw, w.constant(0));
  Value flipped = flipXor(raw, w.constant(INT32_MAX));
  return DeviceValue(arith::SelectOp::create(b, loc, isNeg, flipped, raw));
}

Value isFloatNaN(OpBuilder &b, Location loc, int64_t lanes, Type elem, DeviceValue v) {
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  if (elem.isF64()) {
    DeviceValue mag(v.low, arith::AndIOp::create(b, loc, v.high, w.constant(INT32_MAX)));
    return w.mask(w.less(w.integer(INT64_C(0x7ff0000000000000)), mag));
  }
  Value f32 = v.low;
  if (elem.isF16())
    f32 = arith::ExtFOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), f32);
  else if (elem.isBF16())
    f32 = fp.unpackBFloat(f32);
  else if (compactFloat(elem))
    f32 = fp.unpackCompact(elem, f32);
  return w.mask(fp.isNaN(f32));
}

Value floatIsNeg(OpBuilder &b, Location loc, int64_t lanes, Type elem, DeviceValue v) {
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  if (elem.isF64())
    return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, v.high, w.constant(0));
  Value f32 = v.low;
  if (elem.isF16())
    f32 = arith::ExtFOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), f32);
  else if (elem.isBF16())
    f32 = fp.unpackBFloat(f32);
  else if (compactFloat(elem))
    f32 = fp.unpackCompact(elem, f32);
  Value raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), f32);
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, raw, w.constant(0));
}

FailureOr<DeviceValue> roundF32ByMode(OpBuilder &b, Operation *op, int64_t lanes, Value f32Val, StringRef mode) {
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  auto f32Vec = VectorType::get({lanes}, b.getF32Type());
  Value raw = arith::BitcastOp::create(b, loc, i32Vec, f32Val);
  Value sign = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MIN));
  Value mag = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MAX));
  Value biased = w.right(mag, 23);

  // |x| < 1.0 (biased < 127)
  Value ltOne = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, biased, w.constant(127));
  Value geOne = arith::SubIOp::create(b, loc, w.constant(1), w.predicate(ltOne));
  Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, w.constant(0));
  Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, raw, w.constant(0));
  Value smallRes = sign;
  if (mode == "floor") {
    Value takeNegOne = arith::AndIOp::create(b, loc, w.predicate(isNeg), arith::SubIOp::create(b, loc, w.constant(1), w.predicate(isZero)));
    smallRes = arith::SelectOp::create(b, loc, w.mask(takeNegOne), w.constant(int32_t(0xbf800000u)), sign);
  } else if (mode == "ceil") {
    Value takePosOne = arith::AndIOp::create(b, loc, arith::SubIOp::create(b, loc, w.constant(1), w.predicate(isNeg)),
                                             arith::SubIOp::create(b, loc, w.constant(1), w.predicate(isZero)));
    smallRes = arith::SelectOp::create(b, loc, w.mask(takePosOne), w.constant(0x3f800000), sign);
  } else if (mode == "afz") {
    Value geHalf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, w.constant(0x3f000000), mag);
    smallRes = arith::SelectOp::create(b, loc, geHalf, arith::AddIOp::create(b, loc, sign, w.constant(0x3f800000)), sign);
  } else if (mode == "even") {
    Value gtHalf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(0x3f000000), mag);
    smallRes = arith::SelectOp::create(b, loc, gtHalf, arith::AddIOp::create(b, loc, sign, w.constant(0x3f800000)), sign);
  }

  // 127 <= biased < 150
  Value inFrac = arith::AndIOp::create(b, loc, w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, biased, w.constant(150))),
                                       geOne);
  Value fracBits = arith::SubIOp::create(b, loc, w.constant(150), biased); // 1 .. 23
  Value ulp = w.shiftBy(DeviceValue(w.constant(1)), DeviceValue(fracBits), true).low;
  Value fracMask = arith::SubIOp::create(b, loc, ulp, w.constant(1));
  Value rem = arith::AndIOp::create(b, loc, mag, fracMask);
  Value truncMag = arith::SubIOp::create(b, loc, mag, rem);
  Value incPred = w.constant(0);
  if (mode == "floor") {
    Value hasRem = arith::SubIOp::create(b, loc, w.constant(1), w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rem, w.constant(0))));
    incPred = arith::MulIOp::create(b, loc, w.predicate(isNeg), hasRem);
  } else if (mode == "ceil") {
    Value hasRem = arith::SubIOp::create(b, loc, w.constant(1), w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rem, w.constant(0))));
    incPred = arith::MulIOp::create(b, loc, arith::SubIOp::create(b, loc, w.constant(1), w.predicate(isNeg)), hasRem);
  } else if (mode == "afz") {
    Value half = w.right(ulp, 1);
    incPred = w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, half, rem));
  } else {
    Value half = w.right(ulp, 1);
    Value gtHalf = w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, half, rem));
    Value eqHalf = w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rem, half));
    Value odd = w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                                  arith::AndIOp::create(b, loc, truncMag, ulp), w.constant(0)));
    incPred = arith::SelectOp::create(b, loc, w.mask(gtHalf), w.constant(1), arith::MulIOp::create(b, loc, eqHalf, odd));
  }
  Value roundedMag = arith::AddIOp::create(b, loc, truncMag, arith::MulIOp::create(b, loc, incPred, ulp));
  Value fracRes = arith::AddIOp::create(b, loc, sign, roundedMag);

  Value out = arith::SelectOp::create(b, loc, w.mask(inFrac), fracRes, raw);
  out = arith::SelectOp::create(b, loc, ltOne, smallRes, out);
  Value isNaN = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(0x7f800000), mag);
  out = arith::SelectOp::create(b, loc, isNaN, raw, out);
  return DeviceValue(arith::BitcastOp::create(b, loc, f32Vec, out));
}

DeviceValue roundF64ByMode(OpBuilder &b, Location loc, int64_t lanes, DeviceValue x, StringRef mode) {
  DeviceWords w(b, loc, lanes);
  Value signHi = arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MIN));
  DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
  Value biased = w.right(mag.high, 20);
  Value ltOne = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, biased, w.constant(1023));
  Value geOne = arith::SubIOp::create(b, loc, w.constant(1), w.predicate(ltOne));
  Value isZero = w.equal(mag, w.integer(0));
  Value isNeg = w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, w.constant(0)));

  DeviceValue signZero(w.constant(0), signHi);
  DeviceValue smallRes = signZero;
  if (mode == "floor") {
    Value take = arith::MulIOp::create(b, loc, isNeg, arith::SubIOp::create(b, loc, w.constant(1), isZero));
    smallRes = w.select(w.mask(take), w.integer(INT64_C(0xbff0000000000000)), signZero);
  } else if (mode == "ceil") {
    Value take = arith::MulIOp::create(b, loc, arith::SubIOp::create(b, loc, w.constant(1), isNeg),
                                       arith::SubIOp::create(b, loc, w.constant(1), isZero));
    smallRes = w.select(w.mask(take), w.integer(INT64_C(0x3ff0000000000000)), signZero);
  } else if (mode == "afz") {
    Value geHalf = w.mask(w.equal(mag, w.integer(INT64_C(0x3fe0000000000000))));
    Value gtHalf = w.mask(w.less(w.integer(INT64_C(0x3fe0000000000000)), mag));
    Value take = arith::OrIOp::create(b, loc, geHalf, gtHalf);
    smallRes = w.select(take, DeviceValue(w.constant(0), arith::AddIOp::create(b, loc, signHi, w.constant(0x3ff00000))),
                        signZero);
  } else if (mode == "even") {
    Value gtHalf = w.mask(w.less(w.integer(INT64_C(0x3fe0000000000000)), mag));
    smallRes = w.select(gtHalf, DeviceValue(w.constant(0), arith::AddIOp::create(b, loc, signHi, w.constant(0x3ff00000))),
                        signZero);
  }

  Value inFrac = arith::AndIOp::create(
      b, loc, w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, biased, w.constant(1075))), geOne);
  Value fracBits = arith::SubIOp::create(b, loc, w.constant(1075), biased); // 1 .. 52
  DeviceValue ulp = w.shiftBy(w.integer(1), {fracBits, w.constant(0)}, true);
  DeviceValue fracMask = w.plus(ulp, w.integer(-1));
  DeviceValue rem(arith::AndIOp::create(b, loc, mag.low, fracMask.low),
                  arith::AndIOp::create(b, loc, mag.high, fracMask.high));
  DeviceValue truncMag = w.plus(mag, w.negate(rem));
  Value hasRem = arith::SubIOp::create(b, loc, w.constant(1), w.equal(rem, w.integer(0)));
  Value incPred = w.constant(0);
  if (mode == "floor") {
    incPred = arith::MulIOp::create(b, loc, isNeg, hasRem);
  } else if (mode == "ceil") {
    incPred = arith::MulIOp::create(b, loc, arith::SubIOp::create(b, loc, w.constant(1), isNeg), hasRem);
  } else if (mode == "afz") {
    DeviceValue half = w.shift(ulp, 1, false);
    incPred = arith::SubIOp::create(b, loc, w.constant(1), w.less(rem, half));
  } else {
    DeviceValue half = w.shift(ulp, 1, false);
    Value gtHalf = w.less(half, rem);
    Value eqHalf = w.equal(rem, half);
    Value oddBit = w.equal({arith::AndIOp::create(b, loc, truncMag.low, ulp.low),
                            arith::AndIOp::create(b, loc, truncMag.high, ulp.high)},
                           w.integer(0));
    Value isOdd = arith::SubIOp::create(b, loc, w.constant(1), oddBit);
    incPred = arith::SelectOp::create(b, loc, w.mask(gtHalf), w.constant(1), arith::MulIOp::create(b, loc, eqHalf, isOdd));
  }
  DeviceValue roundedMag = w.plus(truncMag, w.select(w.mask(incPred), ulp, w.integer(0)));
  DeviceValue fracRes(roundedMag.low, arith::AddIOp::create(b, loc, roundedMag.high, signHi));

  DeviceValue out = w.select(w.mask(inFrac), fracRes, x);
  out = w.select(ltOne, smallRes, out);
  Value isNaN = w.mask(w.less(w.integer(INT64_C(0x7ff0000000000000)), mag));
  return w.select(isNaN, x, out);
}

Value atan2F32(OpBuilder &b, Operation *op, int64_t lanes, Value y, Value x) {
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  auto f32Vec = VectorType::get({lanes}, b.getF32Type());

  constexpr float piF = 3.14159265358979323846f;
  Value yRaw = arith::BitcastOp::create(b, loc, i32Vec, y);
  Value xRaw = arith::BitcastOp::create(b, loc, i32Vec, x);
  Value ySign = arith::AndIOp::create(b, loc, yRaw, w.constant(INT32_MIN));
  Value xSignBit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, xRaw, w.constant(0));
  Value ax = math::AbsFOp::create(b, loc, x);
  Value ay = math::AbsFOp::create(b, loc, y);

  Value yGtX = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, ay, ax);
  Value num = arith::SelectOp::create(b, loc, yGtX, ax, ay);
  Value den = arith::SelectOp::create(b, loc, yGtX, ay, ax);
  Value denZero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, den, fp.constant(0.0f));
  Value safeDen = arith::SelectOp::create(b, loc, denZero, fp.constant(1.0f), den);
  Value ratio = fp.divide(num, safeDen);
  Value angle = fp.activation(op, "atan", ratio);

  Value pi = fp.constant(piF);
  Value pi2 = fp.constant(piF * 0.5f);
  Value pi4 = fp.constant(piF * 0.25f);
  Value pi34 = fp.constant(piF * 0.75f);

  // If |y| <= |x|: mag = (x < 0) ? (pi - angle) : angle
  // If |y| > |x|:  mag = (x < 0) ? (pi/2 + angle) : (pi/2 - angle)
  Value magLe = arith::SelectOp::create(b, loc, xSignBit, arith::SubFOp::create(b, loc, pi, angle), angle);
  Value magGt = arith::SelectOp::create(b, loc, xSignBit, arith::AddFOp::create(b, loc, pi2, angle),
                                        arith::SubFOp::create(b, loc, pi2, angle));
  Value mag = arith::SelectOp::create(b, loc, yGtX, magGt, magLe);

  // Special cases: zeros & infinities
  Value ayZero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, ay, fp.constant(0.0f));
  Value axZero = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, ax, fp.constant(0.0f));
  Value ayInf = w.mask(fp.isInf(ay, false, true));
  Value axInf = w.mask(fp.isInf(ax, false, true));
  Value bothInf = arith::AndIOp::create(b, loc, ayInf, axInf);

  Value infAngle = arith::SelectOp::create(b, loc, xSignBit, pi34, pi4);
  Value xInfAngle = arith::SelectOp::create(b, loc, xSignBit, pi, fp.constant(0.0f));
  Value zeroYAngle = arith::SelectOp::create(b, loc, xSignBit, pi, fp.constant(0.0f));

  mag = arith::SelectOp::create(b, loc, axZero, pi2, mag);
  mag = arith::SelectOp::create(b, loc, ayZero, zeroYAngle, mag);
  mag = arith::SelectOp::create(b, loc, axInf, xInfAngle, mag);
  mag = arith::SelectOp::create(b, loc, ayInf, pi2, mag);
  mag = arith::SelectOp::create(b, loc, bothInf, infAngle, mag);

  Value magRaw = arith::BitcastOp::create(b, loc, i32Vec, mag);
  Value signedRaw = arith::AddIOp::create(b, loc, ySign, arith::AndIOp::create(b, loc, magRaw, w.constant(INT32_MAX)));
  Value res = arith::BitcastOp::create(b, loc, f32Vec, signedRaw);

  Value xNaN = w.mask(fp.isNaN(x));
  Value yNaN = w.mask(fp.isNaN(y));
  res = arith::SelectOp::create(b, loc, xNaN, x, res);
  return arith::SelectOp::create(b, loc, yNaN, y, res);
}

Value f32ToTf32Raw(OpBuilder &b, Location loc, int64_t lanes, Value raw) {
  DeviceWords w(b, loc, lanes);
  Value mag = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MAX));
  Value isInfOrNaN = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, w.constant(0x7f800000), mag);
  // Keep top 19 bits (sign + 8 exp + 10 mantissa); round bit is 1<<12 (4096)
  Value trunc = arith::AndIOp::create(b, loc, raw, w.constant(int32_t(0xffffe000u)));
  Value tail = arith::AndIOp::create(b, loc, raw, w.constant(0x1fff));
  Value odd = arith::AndIOp::create(b, loc, w.right(raw, 13), w.constant(1));
  Value eqHalf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, tail, w.constant(0x1000));
  Value gtHalf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(0x1000), tail);
  Value inc = arith::SelectOp::create(b, loc, eqHalf, odd, w.predicate(gtHalf));
  Value rounded = arith::AddIOp::create(b, loc, trunc, arith::MulIOp::create(b, loc, inc, w.constant(0x2000)));
  return arith::SelectOp::create(b, loc, isInfOrNaN, raw, rounded);
}

// Compute sqrt(x) accurately on binary64 using exponent normalization + Newton-Raphson.
DeviceValue sqrtF64(OpBuilder &b, Location loc, int64_t lanes, DeviceValue x) {
  DeviceWords w(b, loc, lanes);
  DeviceDouble d(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  constexpr int64_t infBits = INT64_C(0x7ff0000000000000);
  DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
  Value biased = w.right(mag.high, 20);
  Value isSub = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, biased, w.constant(0));
  DeviceValue sig(x.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, mag.high, w.constant(0xfffff)),
                                               arith::SelectOp::create(b, loc, isSub, w.constant(0), w.constant(1 << 20))));
  auto [normSig, leadPos] = w.normalize(sig);
  Value rawExp = arith::SelectOp::create(b, loc, isSub,
                                         arith::SubIOp::create(b, loc, leadPos, w.constant(1022 + 52)),
                                         arith::SubIOp::create(b, loc, biased, w.constant(1023)));
  Value isOdd = arith::AndIOp::create(b, loc, rawExp, w.constant(1));
  Value evenExp = arith::AddIOp::create(b, loc, arith::SubIOp::create(b, loc, rawExp, isOdd), w.constant(2048));
  Value halfExp = arith::SubIOp::create(b, loc, w.right(evenExp, 1), w.constant(1024));
  // Normalize mantissa with hidden bit at bit 52 (shift normSig right 11), biased exp = 1023 + isOdd
  DeviceValue scaledSig = w.shift(normSig, 11, false);
  Value scaledExp = arith::MulIOp::create(b, loc, arith::AddIOp::create(b, loc, w.constant(1023), isOdd), w.constant(1 << 20));
  DeviceValue m(scaledSig.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, scaledSig.high, w.constant(0xfffff)), scaledExp));
  DeviceValue y = d.extend(fp.sqrt(d.narrow(m)));
  DeviceValue half = w.integer(INT64_C(0x3fe0000000000000));
  for (int i = 0; i < 2; ++i)
    y = d.product(half, d.add(y, d.product(m, y, /*divide=*/true)));
  // Apply halfExp * 2^52 into y.high
  y.high = arith::AddIOp::create(b, loc, y.high, arith::MulIOp::create(b, loc, halfExp, w.constant(1 << 20)));

  Value isZero = w.mask(w.equal(mag, w.integer(0)));
  Value isInf = w.mask(w.equal(mag, w.integer(infBits)));
  Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, w.constant(0));
  Value isNaN = w.mask(w.less(w.integer(infBits), mag));
  y = w.select(isNeg, w.integer(INT64_C(0xfff8000000000000)), y);
  y = w.select(isInf, x, y);
  y = w.select(isZero, x, y);
  DeviceValue quietNaN(x.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, x.high, w.constant(~(1 << 19))), w.constant(1 << 19)));
  return w.select(isNaN, quietNaN, y);
}

// Compute cbrt(x) accurately on binary64.
DeviceValue cbrtF64(OpBuilder &b, Operation *op, int64_t lanes, DeviceValue x) {
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceDouble d(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  constexpr int64_t infBits = INT64_C(0x7ff0000000000000);
  Value signHi = arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MIN));
  DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
  Value biased = w.right(mag.high, 20);
  Value isSub = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, biased, w.constant(0));
  DeviceValue sig(x.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, mag.high, w.constant(0xfffff)),
                                               arith::SelectOp::create(b, loc, isSub, w.constant(0), w.constant(1 << 20))));
  auto [normSig, leadPos] = w.normalize(sig);
  Value rawExp = arith::SelectOp::create(b, loc, isSub,
                                         arith::SubIOp::create(b, loc, leadPos, w.constant(1022 + 52)),
                                         arith::SubIOp::create(b, loc, biased, w.constant(1023)));
  // q = floor(rawExp / 3), r = rawExp - 3 * q in {0, 1, 2} via exact multiply-shift for [-1075, 1024]
  Value biased3 = arith::AddIOp::create(b, loc, rawExp, w.constant(1536));
  Value q = arith::SubIOp::create(
      b, loc, w.right(arith::MulIOp::create(b, loc, biased3, w.constant(21846)), 16), w.constant(512));
  Value r = arith::SubIOp::create(b, loc, rawExp, arith::MulIOp::create(b, loc, q, w.constant(3)));
  DeviceValue scaledSig = w.shift(normSig, 11, false);
  Value scaledExp = arith::MulIOp::create(b, loc, arith::AddIOp::create(b, loc, w.constant(1023), r), w.constant(1 << 20));
  DeviceValue m(scaledSig.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, scaledSig.high, w.constant(0xfffff)), scaledExp));
  // Initial seed via exp(log(m)/3) in f32
  Value mF32 = d.narrow(m);
  Value seedF32 = fp.activation(op, "exp", arith::MulFOp::create(b, loc, fp.log(mF32), fp.constant(1.0f / 3.0f)));
  DeviceValue y = d.extend(seedF32);
  DeviceValue two = w.integer(INT64_C(0x4000000000000000));
  DeviceValue three = w.integer(INT64_C(0x4008000000000000));
  for (int i = 0; i < 3; ++i) {
    DeviceValue y2 = d.product(y, y);
    DeviceValue num = d.add(d.product(two, y), d.product(m, y2, /*divide=*/true));
    y = d.product(num, three, /*divide=*/true);
  }
  y.high = arith::AddIOp::create(b, loc, y.high, arith::MulIOp::create(b, loc, q, w.constant(1 << 20)));
  y.high = arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, y.high, w.constant(INT32_MAX)), signHi);

  Value isZero = w.mask(w.equal(mag, w.integer(0)));
  Value isInf = w.mask(w.equal(mag, w.integer(infBits)));
  Value isNaN = w.mask(w.less(w.integer(infBits), mag));
  y = w.select(isInf, x, y);
  y = w.select(isZero, x, y);
  DeviceValue quietNaN(x.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, x.high, w.constant(~(1 << 19))), w.constant(1 << 19)));
  return w.select(isNaN, quietNaN, y);
}

// High-precision f64 sin/cos using Payne-Hanek angle reduction from DeviceDouble arithmetic or modular f64 reduction + degree-13 Taylor.
DeviceValue trigF64(OpBuilder &b, Operation *op, int64_t lanes, StringRef code, DeviceValue x) {
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceDouble d(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  constexpr int64_t infBits = INT64_C(0x7ff0000000000000);
  DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
  // For |x| < 2^20, Cody-Waite 2-part pi/2 reduction keeps > 40 bits accuracy; for huge |x|, DeviceFloat::reduceAngle fallback
  constexpr int64_t twoOverPiBits = INT64_C(0x3fe45f306dc9c883);
  constexpr int64_t piOver2Hi = INT64_C(0x3ff921fb54442d18);
  constexpr int64_t piOver2Lo = INT64_C(0x3c91a62633145c07);
  Value negSign = arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MIN));
  DeviceValue nFloat = roundF64ByMode(b, loc, lanes, d.product(mag, w.integer(twoOverPiBits)), "even");
  auto nIntOr = w.convert(op, b.getF64Type(), b.getI64Type(), nFloat);
  DeviceValue r = d.add(d.add(mag, d.product(nFloat, w.integer(piOver2Hi)), /*subtract=*/true),
                        d.product(nFloat, w.integer(piOver2Lo)), /*subtract=*/true);
  DeviceValue r2 = d.product(r, r);
  auto doubleVal = [&](double v) { return w.integer(llvm::bit_cast<int64_t>(v)); };
  DeviceValue sp = doubleVal(1.0 / 6227020800.0);
  for (double c : {-1.0 / 39916800.0, 1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0, 1.0})
    sp = d.add(doubleVal(c), d.product(r2, sp));
  DeviceValue s = d.product(r, sp);

  DeviceValue cp = doubleVal(1.0 / 479001600.0);
  for (double c : {-1.0 / 3628800.0, 1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5, 1.0})
    cp = d.add(doubleVal(c), d.product(r2, cp));

  DeviceValue q = succeeded(nIntOr) ? *nIntOr : w.integer(0);
  Value qLow2 = arith::AndIOp::create(b, loc, q.low, w.constant(3));
  Value qOdd = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                     arith::AndIOp::create(b, loc, qLow2, w.constant(1)), w.constant(0));
  DeviceValue sinMag = w.select(qOdd, cp, s);
  Value sinFlip = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(1), qLow2);
  sinMag.high = arith::AddIOp::create(b, loc, sinMag.high, arith::SelectOp::create(b, loc, sinFlip, w.constant(INT32_MIN), w.constant(0)));
  sinMag.high = arith::AddIOp::create(b, loc, sinMag.high, negSign);

  DeviceValue cosMag = w.select(qOdd, s, cp);
  Value qPlus1 = arith::AndIOp::create(b, loc, arith::AddIOp::create(b, loc, qLow2, w.constant(1)), w.constant(2));
  Value cosFlip = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, qPlus1, w.constant(2));
  cosMag.high = arith::AddIOp::create(b, loc, cosMag.high, arith::SelectOp::create(b, loc, cosFlip, w.constant(INT32_MIN), w.constant(0)));

  // For |x| >= 2^20 use reduceAngle f32 fallback -> extend to f64
  Value huge = w.mask(w.less(doubleVal(1048576.0), mag));
  Value f32Alt = fp.activation(op, code, d.narrow(x));
  DeviceValue res = (code == "sin") ? sinMag : (code == "cos") ? cosMag : d.product(sinMag, cosMag, /*divide=*/true);
  res = w.select(huge, d.extend(f32Alt), res);
  Value nonFinite = w.mask(w.less(w.integer(infBits - 1), mag));
  return w.select(nonFinite, w.integer(INT64_C(0x7ff8000000000000)), res);
}

} // namespace

std::string printAttr(Attribute attr) {
  std::string buf;
  llvm::raw_string_ostream os(buf);
  if (attr)
    attr.print(os);
  return buf;
}

std::string attrText(Operation *op, StringRef name) {
  return printAttr(op->getAttr(name));
}

std::optional<int64_t> getIntAttr(Operation *op, StringRef name) {
  if (auto ia = op->getAttrOfType<IntegerAttr>(name))
    return ia.getInt();
  return std::nullopt;
}

bool getBoolAttr(Operation *op, StringRef name, bool fallback) {
  if (auto ba = op->getAttrOfType<BoolAttr>(name))
    return ba.getValue();
  return fallback;
}

SmallVector<int64_t, 6> getI64AttrList(Operation *op, StringRef name, ArrayRef<int64_t> fallback) {
  Attribute attr = op->getAttr(name);
  if (!attr)
    return SmallVector<int64_t, 6>(fallback.begin(), fallback.end());
  if (auto dense = dyn_cast<DenseI64ArrayAttr>(attr))
    return SmallVector<int64_t, 6>(dense.asArrayRef().begin(), dense.asArrayRef().end());
  if (auto elems = dyn_cast<DenseIntElementsAttr>(attr)) {
    SmallVector<int64_t, 6> out;
    for (APInt v : elems.getValues<APInt>())
      out.push_back(v.getSExtValue());
    return out;
  }
  if (auto arr = dyn_cast<ArrayAttr>(attr)) {
    SmallVector<int64_t, 6> out;
    for (Attribute item : arr)
      if (auto ia = dyn_cast<IntegerAttr>(item))
        out.push_back(ia.getInt());
    return out;
  }
  return SmallVector<int64_t, 6>(fallback.begin(), fallback.end());
}

SmallVector<bool, 6> getBoolAttrList(Operation *op, StringRef name, ArrayRef<bool> fallback) {
  Attribute attr = op->getAttr(name);
  if (!attr)
    return SmallVector<bool, 6>(fallback.begin(), fallback.end());
  if (auto dense = dyn_cast<DenseBoolArrayAttr>(attr))
    return SmallVector<bool, 6>(dense.asArrayRef().begin(), dense.asArrayRef().end());
  if (auto elems = dyn_cast<DenseIntElementsAttr>(attr)) {
    SmallVector<bool, 6> out;
    for (APInt v : elems.getValues<APInt>())
      out.push_back(!v.isZero());
    return out;
  }
  return SmallVector<bool, 6>(fallback.begin(), fallback.end());
}

SmallVector<std::pair<int64_t, int64_t>, 6> getPaddingPairs(Operation *op, StringRef name, size_t count) {
  auto flat = getI64AttrList(op, name);
  SmallVector<std::pair<int64_t, int64_t>, 6> pairs(count, {0, 0});
  for (size_t i = 0; i < count && 2 * i + 1 < flat.size(); ++i)
    pairs[i] = {flat[2 * i], flat[2 * i + 1]};
  return pairs;
}

std::optional<ConvDimNumbers> parseConvDimNumbers(Operation *op) {
  auto attr = dyn_cast_or_null<stablehlo::ConvDimensionNumbersAttr>(op->getAttr("dimension_numbers"));
  if (!attr)
    return std::nullopt;
  ConvDimNumbers dn;
  dn.inputBatch = attr.getInputBatchDimension();
  dn.inputFeature = attr.getInputFeatureDimension();
  auto inSp = attr.getInputSpatialDimensions();
  dn.inputSpatial.assign(inSp.begin(), inSp.end());
  dn.kernelInput = attr.getKernelInputFeatureDimension();
  dn.kernelOutput = attr.getKernelOutputFeatureDimension();
  auto kSp = attr.getKernelSpatialDimensions();
  dn.kernelSpatial.assign(kSp.begin(), kSp.end());
  dn.outputBatch = attr.getOutputBatchDimension();
  dn.outputFeature = attr.getOutputFeatureDimension();
  auto outSp = attr.getOutputSpatialDimensions();
  dn.outputSpatial.assign(outSp.begin(), outSp.end());
  return dn;
}

std::optional<DotDimNumbers> parseDotDimNumbers(Operation *op) {
  auto attr = dyn_cast_or_null<stablehlo::DotDimensionNumbersAttr>(op->getAttr("dot_dimension_numbers"));
  if (!attr)
    return std::nullopt;
  DotDimNumbers dn;
  auto assign = [](ArrayRef<int64_t> src, SmallVectorImpl<int64_t> &dst) { dst.assign(src.begin(), src.end()); };
  assign(attr.getLhsBatchingDimensions(), dn.lhsBatching);
  assign(attr.getRhsBatchingDimensions(), dn.rhsBatching);
  assign(attr.getLhsContractingDimensions(), dn.lhsContracting);
  assign(attr.getRhsContractingDimensions(), dn.rhsContracting);
  return dn;
}

DotAlgorithm parseDotAlgorithm(Operation *op) {
  DotAlgorithm alg;
  Attribute raw = op->getAttr("algorithm");
  if (!raw)
    return alg;
  alg.present = true;
  auto attr = dyn_cast<stablehlo::DotAlgorithmAttr>(raw);
  if (!attr) {
    alg.malformed = true;
    return alg;
  }
  alg.lhsPrecisionType = attr.getLhsPrecisionType();
  alg.rhsPrecisionType = attr.getRhsPrecisionType();
  alg.accumulationType = attr.getAccumulationType();
  alg.lhsComponentCount = attr.getLhsComponentCount();
  alg.rhsComponentCount = attr.getRhsComponentCount();
  alg.numPrimitiveOperations = attr.getNumPrimitiveOperations();
  alg.allowImpreciseAccumulation = attr.getAllowImpreciseAccumulation();
  return alg;
}

std::optional<GatherDimNumbers> parseGatherDimNumbers(Operation *op) {
  auto attr = dyn_cast_or_null<stablehlo::GatherDimensionNumbersAttr>(op->getAttr("dimension_numbers"));
  if (!attr)
    return std::nullopt;
  GatherDimNumbers dn;
  auto assign = [](ArrayRef<int64_t> src, SmallVectorImpl<int64_t> &dst) { dst.assign(src.begin(), src.end()); };
  assign(attr.getOffsetDims(), dn.offsetDims);
  assign(attr.getCollapsedSliceDims(), dn.collapsedSliceDims);
  assign(attr.getOperandBatchingDims(), dn.operandBatchingDims);
  assign(attr.getStartIndicesBatchingDims(), dn.startIndicesBatchingDims);
  assign(attr.getStartIndexMap(), dn.startIndexMap);
  dn.indexVectorDim = attr.getIndexVectorDim();
  return dn;
}

std::optional<ScatterDimNumbers> parseScatterDimNumbers(Operation *op) {
  auto attr = dyn_cast_or_null<stablehlo::ScatterDimensionNumbersAttr>(op->getAttr("scatter_dimension_numbers"));
  if (!attr)
    return std::nullopt;
  ScatterDimNumbers dn;
  auto assign = [](ArrayRef<int64_t> src, SmallVectorImpl<int64_t> &dst) { dst.assign(src.begin(), src.end()); };
  assign(attr.getUpdateWindowDims(), dn.updateWindowDims);
  assign(attr.getInsertedWindowDims(), dn.insertedWindowDims);
  assign(attr.getInputBatchingDims(), dn.inputBatchingDims);
  assign(attr.getScatterIndicesBatchingDims(), dn.scatterIndicesBatchingDims);
  assign(attr.getScatterDimsToOperandDims(), dn.scatterDimsToOperandDims);
  dn.indexVectorDim = attr.getIndexVectorDim();
  return dn;
}

DeviceValue emitZeroValue(OpBuilder &b, Location loc, int64_t lanes, Type elem) {
  Type s = storageElem(elem);
  VectorType vec = VectorType::get({lanes}, encodedElement(s) ? b.getI32Type() : s);
  Value z = arith::ConstantOp::create(b, loc, b.getZeroAttr(vec));
  return {z, isWideElem(s) ? z : Value()};
}

DeviceValue emitConstInt(OpBuilder &b, Location loc, int64_t lanes, Type elem, int64_t value) {
  Type s = storageElem(elem);
  DeviceWords w(b, loc, lanes);
  auto it = dyn_cast<IntegerType>(s);
  if (!it)
    return w.constant(int32_t(value));
  return w.truncate(it, w.integer(value));
}

FailureOr<DeviceValue> emitConstFloat(OpBuilder &b, Operation *op, int64_t lanes, Type elem, double value) {
  Location loc = op->getLoc();
  Type s = storageElem(elem);
  if (s.isF64())
    return DeviceWords(b, loc, lanes).integer(llvm::bit_cast<int64_t>(value));
  DeviceFloat fp(b, loc, lanes);
  Value f32 = fp.constant(float(value));
  return convertHloValue(b, op, lanes, b.getF32Type(), s, DeviceValue(f32), /*saturate=*/false, "nearest");
}

DeviceValue emitLaneVec(OpBuilder &b, Location loc, int64_t lanes, ArrayRef<int32_t> vals) {
  SmallVector<int32_t> padded(lanes, 0);
  for (size_t i = 0; i < vals.size() && i < size_t(lanes); ++i)
    padded[i] = vals[i];
  auto ty = VectorType::get({lanes}, b.getI32Type());
  return DeviceValue(arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(ty, padded)));
}

DeviceValue emitLaneI64Vec(OpBuilder &b, Location loc, int64_t lanes, ArrayRef<int64_t> vals) {
  SmallVector<int32_t> lo(lanes, 0), hi(lanes, 0);
  for (size_t i = 0; i < vals.size() && i < size_t(lanes); ++i) {
    uint64_t u = uint64_t(vals[i]);
    lo[i] = int32_t(u & 0xffffffffu);
    hi[i] = int32_t(u >> 32);
  }
  auto ty = VectorType::get({lanes}, b.getI32Type());
  return {arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(ty, lo)),
          arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(ty, hi))};
}

FailureOr<DeviceValue> convertHloValue(OpBuilder &b, Operation *op, int64_t lanes, Type srcElem, Type dstElem,
                                       DeviceValue val, bool saturate, StringRef f8Mode) {
  srcElem = storageElem(srcElem);
  dstElem = storageElem(dstElem);
  if (srcElem == dstElem)
    return val;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);

  if (srcElem.isBF16()) {
    val = DeviceValue(fp.unpackBFloat(val.low));
    srcElem = b.getF32Type();
  } else if (compactFloat(srcElem)) {
    val = DeviceValue(fp.unpackCompact(srcElem, val.low));
    srcElem = b.getF32Type();
  }
  if (srcElem == dstElem)
    return val;

  if (dstElem.isBF16() || compactFloat(dstElem)) {
    if (srcElem.isF64()) {
      Value mid = DeviceDouble(b, loc, lanes).narrow(val, /*intermediate=*/true);
      val = DeviceValue(mid);
      srcElem = b.getF32Type();
    } else if (srcElem.isInteger()) {
      // Round integer sources to odd in binary32 (matching DeviceCast.cpp:72-76)
      // so the final narrowing to bf16 or compact float rounds the exact integer once.
      bool isUnsigned = srcElem.isUnsignedInteger() || srcElem.isInteger(1);
      if (!val.high && !isUnsigned)
        val.high = arith::SelectOp::create(b, loc,
                                           arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, val.low, words.constant(0)),
                                           words.constant(-1), words.constant(0));
      val = DeviceValue(words.toFloat(val, isUnsigned, /*intermediate=*/true));
      srcElem = b.getF32Type();
    } else {
      auto mid = convertHloValue(b, op, lanes, srcElem, b.getF32Type(), val, saturate, f8Mode);
      if (failed(mid))
        return failure();
      val = *mid;
    }
    if (dstElem.isBF16())
      return DeviceValue(fp.packBFloat(val.low));
    Value code = fp.packCompact(dstElem, val.low, saturate, f8Mode);
    if (isa<Float8E8M0FNUType>(dstElem)) {
      // StableHLO convert (pinned Element.cpp:755-810 + APFloat.cpp:2008,2063,2975):
      // f8E8M0FNU has no zero (hasZero=false), no sign, and NanOnly/AllOnes (0xFF).
      // Negative inputs (incl. -0.0, -Inf, -NaN), +NaN, +Inf, and overflow -> 0xFF.
      // +0.0 and positive subnormals below 2^-127 -> 0x00 (smallest normal 2^-127).
      // Keep ONNX Cast-24 saturate=0 (+0/underflow -> 0xFF) unchanged in DeviceFloatCodes.cpp.
      Value raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), val.low);
      Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, raw, words.constant(0));
      Value isPosTiny = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, raw, words.constant(0x00400000));
      Value res = arith::SelectOp::create(b, loc, isPosTiny, words.constant(0), code);
      return DeviceValue(arith::SelectOp::create(b, loc, isNeg, words.constant(255), res));
    }
    return DeviceValue(code);
  }
  return words.convert(op, srcElem, dstElem, val);
}

FailureOr<DeviceValue> dequantizeVec(OpBuilder &b, Operation *op, int64_t lanes, Type qType, Type dstElem,
                                     DeviceValue qVal, Value scaleF32, Value zpF32, DeviceValue scaleF64,
                                     DeviceValue zpF64) {
  auto q = dyn_cast<quant::QuantizedType>(qType);
  if (!q)
    return convertHloValue(b, op, lanes, qType, dstElem, qVal);
  Location loc = op->getLoc();
  auto f32Vec = VectorType::get({lanes}, b.getF32Type());
  auto qp = dyn_cast<quant::UniformQuantizedPerAxisType>(q);
  auto qt = dyn_cast<quant::UniformQuantizedType>(q);
  if (!qt && !qp)
    return op->emitOpError("unsupported quantized type ") << qType;
  if (qp && ((!scaleF32 && !scaleF64.low) || (!zpF32 && !zpF64.low)))
    return op->emitOpError("missing per-axis quantization scale/zero-point vectors for ") << qType;
  unsigned width = q.getStorageTypeIntegralWidth();
  Type storageIntTy = IntegerType::get(b.getContext(), width,
                                       q.isSigned() ? IntegerType::Signless : IntegerType::Unsigned);
  if (!q.isSigned() && width < 32)
    qVal = zeroExtendTo32Or64(b, loc, lanes, int(width), qVal);
  Type calcElem = q.getExpressedType();
  if (calcElem.isF64() || width == 32) {
    auto valF64 = convertHloValue(b, op, lanes, storageIntTy, b.getF64Type(), qVal);
    if (failed(valF64))
      return failure();
    DeviceDouble dbl(b, loc, lanes);
    DeviceWords w(b, loc, lanes);
    DeviceValue zp = qt ? w.integer(llvm::bit_cast<int64_t>(double(qt.getZeroPoint())))
                        : (zpF64.low ? zpF64 : dbl.extend(zpF32));
    DeviceValue diff64 = dbl.add(*valF64, zp, /*subtract=*/true);
    if (calcElem.isF64()) {
      DeviceValue sc = qt ? w.integer(llvm::bit_cast<int64_t>(qt.getScale()))
                          : (scaleF64.low ? scaleF64 : dbl.extend(scaleF32));
      DeviceValue res = dbl.product(diff64, sc);
      return convertHloValue(b, op, lanes, calcElem, dstElem, res);
    }
    DeviceFloat fp(b, loc, lanes);
    Value diffF32 = dbl.narrow(diff64, /*intermediate=*/false);
    Value sc = qt ? fp.constant(float(qt.getScale())) : scaleF32;
    Value scaled = arith::MulFOp::create(b, loc, f32Vec, diffF32, sc);
    return convertHloValue(b, op, lanes, b.getF32Type(), dstElem, DeviceValue(scaled));
  }
  auto valF32 = convertHloValue(b, op, lanes, storageIntTy, b.getF32Type(), qVal);
  if (failed(valF32))
    return failure();
  DeviceFloat fp(b, loc, lanes);
  Value sc = qt ? fp.constant(float(qt.getScale())) : scaleF32;
  Value zp = qt ? fp.constant(float(qt.getZeroPoint())) : zpF32;
  Value diff = arith::SubFOp::create(b, loc, f32Vec, valF32->low, zp);
  Value scaled = arith::MulFOp::create(b, loc, f32Vec, diff, sc);
  return convertHloValue(b, op, lanes, b.getF32Type(), dstElem, DeviceValue(scaled));
}

FailureOr<DeviceValue> quantizeVec(OpBuilder &b, Operation *op, int64_t lanes, Type srcElem, Type qType,
                                   DeviceValue fVal, Value scaleF32, Value zpF32, DeviceValue scaleF64,
                                   DeviceValue zpF64) {
  auto q = dyn_cast<quant::QuantizedType>(qType);
  if (!q)
    return convertHloValue(b, op, lanes, srcElem, qType, fVal);
  if (auto qSrc = dyn_cast<quant::QuantizedType>(srcElem)) {
    if (qSrc == q)
      return fVal;
    auto sqt = dyn_cast<quant::UniformQuantizedType>(qSrc);
    auto dqt = dyn_cast<quant::UniformQuantizedType>(q);
    if (sqt && dqt) {
      Location loc = op->getLoc();
      DeviceWords w(b, loc, lanes);
      DeviceFloat fp(b, loc, lanes);
      unsigned srcWidth = qSrc.getStorageTypeIntegralWidth();
      unsigned dstWidth = q.getStorageTypeIntegralWidth();
      auto storageInt = cast<IntegerType>(q.getStorageType());
      int64_t qmin = q.getStorageTypeMin(), qmax = q.getStorageTypeMax();
      Type srcIntTy = IntegerType::get(b.getContext(), srcWidth,
                                       qSrc.isSigned() ? IntegerType::Signless : IntegerType::Unsigned);
      if (!qSrc.isSigned() && srcWidth < 32)
        fVal = zeroExtendTo32Or64(b, loc, lanes, int(srcWidth), fVal);
      double mergedScale = sqt.getScale() / dqt.getScale();
      double mergedZp = double(dqt.getZeroPoint()) - double(sqt.getZeroPoint()) * mergedScale;
      bool highPrecision = q.getExpressedType().isF64() || qSrc.getExpressedType().isF64();
      if (highPrecision) {
        DeviceDouble dbl(b, loc, lanes);
        auto x64 = w.convert(op, srcIntTy, b.getF64Type(), fVal);
        if (failed(x64))
          return failure();
        DeviceValue val64 = dbl.add(dbl.product(*x64, w.integer(llvm::bit_cast<int64_t>(mergedScale))),
                                    w.integer(llvm::bit_cast<int64_t>(mergedZp)));
        DeviceValue rounded = roundF64ByMode(b, loc, lanes, val64, "even");
        if (dstWidth < 64) {
          auto geMin = dbl.scalar(op, "max", {rounded, w.integer(llvm::bit_cast<int64_t>(double(qmin)))});
          if (failed(geMin))
            return failure();
          auto leMax = dbl.scalar(op, "min", {*geMin, w.integer(llvm::bit_cast<int64_t>(double(qmax)))});
          if (failed(leMax))
            return failure();
          rounded = *leMax;
        }
        auto asInt = w.convert(op, b.getF64Type(), b.getI64Type(), rounded);
        if (failed(asInt))
          return failure();
        DeviceValue lo = w.integer(qmin), hi = w.integer(qmax);
        DeviceValue clamped = w.select(w.mask(w.less(*asInt, lo)), lo, *asInt);
        clamped = w.select(w.mask(w.less(hi, clamped)), hi, clamped);
        return w.truncate(storageInt, clamped);
      }
      auto f32Vec = VectorType::get({lanes}, b.getF32Type());
      auto x32 = w.convert(op, srcIntTy, b.getF32Type(), fVal);
      if (failed(x32))
        return failure();
      float ms = float(mergedScale), mz = float(mergedZp);
      Value val32 = arith::MulFOp::create(b, loc, f32Vec, x32->low, fp.constant(ms));
      if (mz != 0.0f)
        val32 = arith::AddFOp::create(b, loc, f32Vec, val32, fp.constant(mz));
      auto rounded = roundF32ByMode(b, op, lanes, val32, "even");
      if (failed(rounded))
        return failure();
      if (dstWidth >= 32) {
        DeviceDouble dbl(b, loc, lanes);
        DeviceValue r64 = dbl.extend(rounded->low);
        if (dstWidth < 64) {
          auto geMin = dbl.scalar(op, "max", {r64, w.integer(llvm::bit_cast<int64_t>(double(qmin)))});
          if (failed(geMin))
            return failure();
          auto leMax = dbl.scalar(op, "min", {*geMin, w.integer(llvm::bit_cast<int64_t>(double(qmax)))});
          if (failed(leMax))
            return failure();
          r64 = *leMax;
        }
        auto asInt = w.convert(op, b.getF64Type(), b.getI64Type(), r64);
        if (failed(asInt))
          return failure();
        DeviceValue lo = w.integer(qmin), hi = w.integer(qmax);
        DeviceValue clamped = w.select(w.mask(w.less(*asInt, lo)), lo, *asInt);
        clamped = w.select(w.mask(w.less(hi, clamped)), hi, clamped);
        return w.truncate(storageInt, clamped);
      }
      auto i32Vec = VectorType::get({lanes}, b.getI32Type());
      Value asI32 = tile::ConvertOp::create(b, loc, i32Vec, rounded->low);
      Value minC = w.constant(int32_t(qmin)), maxC = w.constant(int32_t(qmax));
      Value clamped = arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, asI32, minC), minC, asI32);
      clamped = arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, maxC, clamped), maxC, clamped);
      return w.truncate(storageInt, DeviceValue(clamped));
    }
    auto deq = dequantizeVec(b, op, lanes, srcElem, q.getExpressedType(), fVal);
    if (failed(deq))
      return failure();
    return quantizeVec(b, op, lanes, q.getExpressedType(), qType, *deq, scaleF32, zpF32, scaleF64, zpF64);
  }
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  auto qt = dyn_cast<quant::UniformQuantizedType>(q);
  auto qp = dyn_cast<quant::UniformQuantizedPerAxisType>(q);
  if (!qt && !qp)
    return op->emitOpError("unsupported target quantized type ") << qType;
  if (qp && ((!scaleF32 && !scaleF64.low) || (!zpF32 && !zpF64.low)))
    return op->emitOpError("missing per-axis quantization scale/zero-point vectors for ") << qType;

  auto storageInt = cast<IntegerType>(q.getStorageType());
  int64_t qmin = q.getStorageTypeMin(), qmax = q.getStorageTypeMax();

  if (storageElem(srcElem).isF64() || q.getExpressedType().isF64()) {
    DeviceDouble dbl(b, loc, lanes);
    DeviceValue x64 = fVal;
    if (!storageElem(srcElem).isF64()) {
      auto valF32 = convertHloValue(b, op, lanes, srcElem, b.getF32Type(), fVal);
      if (failed(valF32))
        return failure();
      x64 = dbl.extend(valF32->low);
    }
    DeviceValue sc = qt ? w.integer(llvm::bit_cast<int64_t>(qt.getScale()))
                        : (scaleF64.low ? scaleF64 : dbl.extend(scaleF32));
    DeviceValue divided = dbl.product(x64, sc, /*divide=*/true);
    DeviceValue zp = qt ? w.integer(llvm::bit_cast<int64_t>(double(qt.getZeroPoint())))
                        : (zpF64.low ? zpF64 : dbl.extend(zpF32));
    DeviceValue rounded = roundF64ByMode(b, loc, lanes, dbl.add(divided, zp), "even");
    Value nanMask = isFloatNaN(b, loc, lanes, b.getF64Type(), rounded);
    DeviceValue nanVal = w.integer(std::clamp<int64_t>(0, qmin, qmax));
    if (storageInt.getWidth() < 64) {
      DeviceValue lo64 = w.integer(llvm::bit_cast<int64_t>(double(qmin)));
      DeviceValue hi64 = w.integer(llvm::bit_cast<int64_t>(double(qmax)));
      auto geMin = dbl.scalar(op, "max", {rounded, lo64});
      if (failed(geMin))
        return failure();
      auto leMax = dbl.scalar(op, "min", {*geMin, hi64});
      if (failed(leMax))
        return failure();
      rounded = *leMax;
    }
    auto asInt = w.convert(op, b.getF64Type(), b.getI64Type(), rounded);
    if (failed(asInt))
      return failure();
    DeviceValue lo = w.integer(qmin), hi = w.integer(qmax);
    DeviceValue clamped = w.select(w.mask(w.less(*asInt, lo)), lo, *asInt);
    clamped = w.select(w.mask(w.less(hi, clamped)), hi, clamped);
    if (storageInt.getWidth() == 64) {
      DeviceValue negTwo63 = w.integer(llvm::bit_cast<int64_t>(-std::ldexp(1.0, 63)));
      DeviceValue posTwo63 = w.integer(llvm::bit_cast<int64_t>(std::ldexp(1.0, 63)));
      auto leLo = dbl.scalar(op, "le", {rounded, negTwo63});
      auto geHi = dbl.scalar(op, "ge", {rounded, posTwo63});
      if (failed(leLo) || failed(geHi))
        return failure();
      clamped = w.select(w.mask(leLo->low), lo, clamped);
      clamped = w.select(w.mask(geHi->low), hi, clamped);
    }
    clamped = w.select(nanMask, nanVal, clamped);
    return w.truncate(storageInt, clamped);
  }

  auto valF32 = convertHloValue(b, op, lanes, srcElem, b.getF32Type(), fVal);
  if (failed(valF32))
    return failure();
  Value sc = qt ? fp.constant(float(qt.getScale())) : scaleF32;
  Value zp = qt ? fp.constant(float(qt.getZeroPoint())) : zpF32;
  Value ratio = fp.divide(valF32->low, sc);
  Value shifted = arith::AddFOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), ratio, zp);
  auto rounded = roundF32ByMode(b, op, lanes, shifted, "even");
  if (failed(rounded))
    return failure();
  Value f32NanMask = w.mask(fp.isNaN(rounded->low));
  if (storageInt.getWidth() >= 32) {
    DeviceDouble dbl(b, loc, lanes);
    DeviceValue r64 = dbl.extend(rounded->low);
    if (storageInt.getWidth() < 64) {
      DeviceValue lo64 = w.integer(llvm::bit_cast<int64_t>(double(qmin)));
      DeviceValue hi64 = w.integer(llvm::bit_cast<int64_t>(double(qmax)));
      auto geMin = dbl.scalar(op, "max", {r64, lo64});
      if (failed(geMin))
        return failure();
      auto leMax = dbl.scalar(op, "min", {*geMin, hi64});
      if (failed(leMax))
        return failure();
      r64 = *leMax;
    }
    auto asInt = w.convert(op, b.getF64Type(), b.getI64Type(), r64);
    if (failed(asInt))
      return failure();
    DeviceValue lo = w.integer(qmin), hi = w.integer(qmax);
    DeviceValue clamped = w.select(w.mask(w.less(*asInt, lo)), lo, *asInt);
    clamped = w.select(w.mask(w.less(hi, clamped)), hi, clamped);
    if (storageInt.getWidth() == 64) {
      DeviceValue negTwo63 = w.integer(llvm::bit_cast<int64_t>(-std::ldexp(1.0, 63)));
      DeviceValue posTwo63 = w.integer(llvm::bit_cast<int64_t>(std::ldexp(1.0, 63)));
      auto leLo = dbl.scalar(op, "le", {r64, negTwo63});
      auto geHi = dbl.scalar(op, "ge", {r64, posTwo63});
      if (failed(leLo) || failed(geHi))
        return failure();
      clamped = w.select(w.mask(leLo->low), lo, clamped);
      clamped = w.select(w.mask(geHi->low), hi, clamped);
    }
    clamped = w.select(f32NanMask, w.integer(std::clamp<int64_t>(0, qmin, qmax)), clamped);
    return w.truncate(storageInt, clamped);
  }
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  Value asI32 = tile::ConvertOp::create(b, loc, i32Vec, rounded->low);
  Value minC = w.constant(int32_t(qmin)), maxC = w.constant(int32_t(qmax));
  Value clamped = arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, asI32, minC), minC, asI32);
  clamped = arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, maxC, clamped), maxC, clamped);
  clamped = arith::SelectOp::create(b, loc, f32NanMask, w.constant(int32_t(std::clamp<int64_t>(0, qmin, qmax))), clamped);
  return w.truncate(storageInt, DeviceValue(clamped));
}

void buildPerAxisScaleZpVectors(OpBuilder &b, Location loc, int64_t lanes, quant::UniformQuantizedPerAxisType qp,
                                ArrayRef<int64_t> axisIndices, Value &scaleVec, Value &zpVec, DeviceValue &scaleF64,
                                DeviceValue &zpF64) {
  auto f32Vec = VectorType::get({lanes}, b.getF32Type());
  SmallVector<float> sc(lanes, 1.0f), zp(lanes, 0.0f);
  SmallVector<int64_t> sc64(lanes, llvm::bit_cast<int64_t>(1.0)), zp64(lanes, 0);
  ArrayRef<double> scales = qp.getScales();
  ArrayRef<int64_t> zps = qp.getZeroPoints();
  for (size_t i = 0; i < axisIndices.size() && i < size_t(lanes); ++i) {
    int64_t idx = axisIndices[i];
    if (idx >= 0 && idx < int64_t(scales.size())) {
      sc[i] = float(scales[idx]);
      zp[i] = float(zps[idx]);
      sc64[i] = llvm::bit_cast<int64_t>(scales[idx]);
      zp64[i] = llvm::bit_cast<int64_t>(double(zps[idx]));
    }
  }
  scaleVec = arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(f32Vec, sc));
  zpVec = arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(f32Vec, zp));
  if (qp.getExpressedType().isF64() || qp.getStorageTypeIntegralWidth() == 32) {
    scaleF64 = emitLaneI64Vec(b, loc, lanes, sc64);
    zpF64 = emitLaneI64Vec(b, loc, lanes, zp64);
  }
}

FailureOr<DeviceValue> emitHloSelect(OpBuilder &b, Operation *op, int64_t lanes, Value maskI1, DeviceValue onTrue,
                                     DeviceValue onFalse) {
  DeviceWords w(b, op->getLoc(), lanes);
  return w.select(w.mask(maskI1), onTrue, onFalse);
}

FailureOr<DeviceValue> emitHloCompare(OpBuilder &b, Operation *op, int64_t lanes, StringRef dir, StringRef cmpType,
                                      Type elem, DeviceValue x, DeviceValue y) {
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  elem = storageElem(elem);
  bool isTotalOrder = (cmpType == "TOTALORDER");
  bool isWeakOrder = (cmpType == "WEAKORDER");
  if ((isTotalOrder || isWeakOrder) && isa<FloatType>(elem)) {
    auto canonicalKey = [&](DeviceValue v) -> DeviceValue {
      if (isWeakOrder) {
        if (elem.isF64()) {
          DeviceValue mag(v.low, arith::AndIOp::create(b, loc, v.high, w.constant(INT32_MAX)));
          Value isZero = w.mask(w.equal(mag, w.integer(0)));
          v = w.select(isZero, w.integer(0), v);
          DeviceValue k = floatOrderedKey(b, loc, lanes, elem, v);
          return w.select(isFloatNaN(b, loc, lanes, elem, v), w.integer(INT64_MAX), k);
        }
        auto cv = convertHloValue(b, op, lanes, elem, b.getF32Type(), v);
        Value f32 = succeeded(cv) ? cv->low : v.low;
        Value raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), f32);
        Value mag = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MAX));
        Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, w.constant(0));
        Value zRaw = arith::SelectOp::create(b, loc, isZero, w.constant(0), raw);
        DeviceValue k = floatOrderedKey(b, loc, lanes, b.getF32Type(),
                                        DeviceValue(arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), zRaw)));
        DeviceFloat fp(b, loc, lanes);
        return w.select(w.mask(fp.isNaN(f32)), DeviceValue(w.constant(INT32_MAX)), k);
      }
      return floatOrderedKey(b, loc, lanes, elem, v);
    };
    DeviceValue kx = canonicalKey(x);
    DeviceValue ky = canonicalKey(y);
    if (dir == "EQ")
      return DeviceValue(w.equal(kx, ky));
    if (dir == "NE")
      return DeviceValue(arith::SubIOp::create(b, loc, w.constant(1), w.equal(kx, ky)));
    if (dir == "LT")
      return DeviceValue(w.less(kx, ky, false));
    if (dir == "GT")
      return DeviceValue(w.less(ky, kx, false));
    if (dir == "LE")
      return DeviceValue(arith::AddIOp::create(b, loc, w.less(kx, ky, false), w.equal(kx, ky)));
    return DeviceValue(arith::AddIOp::create(b, loc, w.less(ky, kx, false), w.equal(kx, ky)));
  }

  // Unpack bf16 or compact float to f32 for IEEE comparison
  Type cmpElem = elem;
  if (elem.isBF16() || compactFloat(elem)) {
    auto cx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
    auto cy = convertHloValue(b, op, lanes, elem, b.getF32Type(), y);
    if (failed(cx) || failed(cy))
      return failure();
    x = *cx;
    y = *cy;
    cmpElem = b.getF32Type();
  }
  if (cmpElem.isF64()) {
    DeviceDouble dbl(b, loc, lanes);
    if (dir == "NE") {
      auto eq = dbl.scalar(op, "eq", {x, y});
      if (failed(eq))
        return failure();
      return DeviceValue(arith::SubIOp::create(b, loc, w.constant(1), eq->low));
    }
    StringRef cName = dir == "EQ" ? "eq" : dir == "LT" ? "lt" : dir == "LE" ? "le" : dir == "GT" ? "gt" : "ge";
    return dbl.scalar(op, cName, {x, y});
  }
  // Per the StableHLO specification and reference interpreter, legacy SIGNED/UNSIGNED
  // compare_type values are ignored for integer/boolean operands; operand type wins.
  bool isUnsigned = cmpElem.isInteger(1) || cmpElem.isUnsignedInteger();
  if (isa<IntegerType>(cmpElem) && isUnsigned) {
    int width = cast<IntegerType>(cmpElem).getWidth();
    if (width < 32) {
      x = zeroExtendTo32Or64(b, loc, lanes, width, x);
      y = zeroExtendTo32Or64(b, loc, lanes, width, y);
    }
  }

  Value isEq = w.equal(x, y);
  if (dir == "EQ")
    return DeviceValue(isEq);
  if (dir == "NE")
    return DeviceValue(arith::SubIOp::create(b, loc, w.constant(1), isEq));
  bool rev = (dir == "GT" || dir == "GE");
  Value ord = w.less(rev ? y : x, rev ? x : y, isUnsigned);
  if (dir == "LE" || dir == "GE")
    ord = arith::AddIOp::create(b, loc, ord, isEq);
  return DeviceValue(ord);
}

FailureOr<DeviceValue> emitHloRoundAfz(OpBuilder &b, Operation *op, int64_t lanes, Type elem, DeviceValue x) {
  elem = storageElem(elem);
  if (elem.isF64())
    return roundF64ByMode(b, op->getLoc(), lanes, x, "afz");
  auto fx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
  if (failed(fx))
    return failure();
  auto r = roundF32ByMode(b, op, lanes, fx->low, "afz");
  if (failed(r))
    return failure();
  return convertHloValue(b, op, lanes, b.getF32Type(), elem, *r);
}

FailureOr<DeviceValue> emitHloDoubleMath(OpBuilder &b, Operation *op, int64_t lanes, StringRef name, DeviceValue x,
                                         DeviceValue y) {
  Location loc = op->getLoc();
  DeviceDouble d(b, loc, lanes);
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  auto dblVal = [&](double v) { return w.integer(llvm::bit_cast<int64_t>(v)); };
  if (name == "abs" || name == "neg" || name == "exp" || name == "log" || name == "tanh" || name == "isnan")
    return d.scalar(op, name, {x});
  if (name == "add" || name == "sub" || name == "mul" || name == "div")
    return d.scalar(op, name, {x, y});
  if (name == "floor" || name == "ceil" || name == "round_nearest_even" || name == "round_nearest_afz")
    return roundF64ByMode(b, loc, lanes, x,
                          name == "floor" ? "floor"
                                          : name == "ceil" ? "ceil" : name == "round_nearest_afz" ? "afz" : "even");
  if (name == "is_finite") {
    DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
    return DeviceValue(w.less(mag, w.integer(INT64_C(0x7ff0000000000000))));
  }
  if (name == "sign") {
    DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
    Value isZero = w.mask(w.equal(mag, w.integer(0)));
    Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, w.constant(0));
    Value isNaN = w.mask(w.less(w.integer(INT64_C(0x7ff0000000000000)), mag));
    DeviceValue unit = w.select(isNeg, dblVal(-1.0), dblVal(1.0));
    unit = w.select(isZero, x, unit);
    return w.select(isNaN, x, unit);
  }
  if (name == "sqrt")
    return sqrtF64(b, loc, lanes, x);
  if (name == "rsqrt") {
    DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
    Value isZero = w.mask(w.equal(mag, w.integer(0)));
    DeviceValue s = sqrtF64(b, loc, lanes, x);
    DeviceValue r = d.product(dblVal(1.0), s, /*divide=*/true);
    Value signHi = arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MIN));
    DeviceValue zeroInf(w.constant(0), arith::AddIOp::create(b, loc, signHi, w.constant(0x7ff00000)));
    return w.select(isZero, zeroInf, r);
  }
  if (name == "cbrt")
    return cbrtF64(b, op, lanes, x);
  if (name == "expm1") {
    DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
    Value isSmall = w.mask(w.less(mag, dblVal(1e-3)));
    DeviceValue t = dblVal(1.0 / 5040.0);
    for (double c : {1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0})
      t = d.add(dblVal(c), d.product(x, t));
    DeviceValue smallVal = d.product(x, t);
    DeviceValue bigVal = d.add(d.exp(x), dblVal(1.0), /*subtract=*/true);
    return w.select(isSmall, smallVal, bigVal);
  }
  if (name == "log1p") {
    DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
    Value isSmall = w.mask(w.less(mag, dblVal(1e-3)));
    DeviceValue t = dblVal(-1.0 / 6.0);
    for (double c : {0.2, -0.25, 1.0 / 3.0, -0.5, 1.0})
      t = d.add(dblVal(c), d.product(x, t));
    DeviceValue smallVal = d.product(x, t);
    DeviceValue bigVal = d.log(d.add(dblVal(1.0), x));
    return w.select(isSmall, smallVal, bigVal);
  }
  if (name == "logistic") {
    DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
    DeviceValue negMag(mag.low, arith::AddIOp::create(b, loc, mag.high, w.constant(INT32_MIN)));
    DeviceValue e = d.exp(negMag);
    DeviceValue one = dblVal(1.0);
    DeviceValue denom = d.add(one, e);
    Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x.high, w.constant(0));
    DeviceValue num = w.select(isNeg, e, one);
    return d.product(num, denom, /*divide=*/true);
  }
  if (name == "sin" || name == "cos" || name == "tan")
    return trigF64(b, op, lanes, name, x);
  if (name == "atan2") {
    // High-accuracy quadrant handling + f64 atan approximation via f32 + 1 Halley/NR refinement step
    Value y32 = d.narrow(x), x32 = d.narrow(y);
    Value seed32 = atan2F32(b, op, lanes, y32, x32);
    DeviceValue res = d.extend(seed32);
    // Preserve exact special values (-0, inf, nan) in f64 domain using ordered checks:
    DeviceValue ax(y.low, arith::AndIOp::create(b, loc, y.high, w.constant(INT32_MAX)));
    DeviceValue ay(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
    // Refinement when both finite & nonzero: theta' = theta - (tan(theta) - y/x) / sec^2(theta)
    DeviceValue sc = trigF64(b, op, lanes, "cos", res);
    DeviceValue ss = trigF64(b, op, lanes, "sin", res);
    Value xTooSmall = w.mask(w.equal(ax, w.integer(0)));
    Value yInf = w.mask(w.equal(ay, w.integer(INT64_C(0x7ff0000000000000))));
    Value xInf = w.mask(w.equal(ax, w.integer(INT64_C(0x7ff0000000000000))));
    Value yZero = w.mask(w.equal(ay, w.integer(0)));
    Value nonNormal = arith::OrIOp::create(b, loc, arith::OrIOp::create(b, loc, xTooSmall, yZero),
                                           arith::OrIOp::create(b, loc, yInf, xInf));
    Value yNaN = w.mask(w.less(w.integer(INT64_C(0x7ff0000000000000)), ay));
    Value xNaN = w.mask(w.less(w.integer(INT64_C(0x7ff0000000000000)), ax));
    nonNormal = arith::OrIOp::create(b, loc, nonNormal, arith::OrIOp::create(b, loc, yNaN, xNaN));
    // err = (y * cos(t) - x * sin(t)) / (x * cos(t) + y * sin(t))  (works across ALL octants without tan(pi/2) blowup!)
    DeviceValue num = d.add(d.product(x, sc), d.product(y, ss), /*subtract=*/true);
    DeviceValue den = d.add(d.product(y, sc), d.product(x, ss));
    DeviceValue step = d.product(num, den, /*divide=*/true);
    DeviceValue refined = d.add(res, step);
    res = w.select(nonNormal, res, refined);
    res = w.select(xNaN, y, res);
    res = w.select(yNaN, x, res);
    return res;
  }
  return op->emitOpError("unsupported binary64 math operation ") << name;
}

FailureOr<DeviceValue> emitHloUnary(OpBuilder &b, Operation *op, int64_t lanes, StringRef name, Type elem,
                                    DeviceValue x) {
  elem = storageElem(elem);
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);

  if (auto it = dyn_cast<IntegerType>(elem)) {
    int width = it.getWidth();
    if (name == "abs")
      return emitDeviceStep(b, op, "abs", {x}, VectorType::get({lanes}, elem), elem);
    if (name == "neg")
      return emitDeviceStep(b, op, "neg", {x}, VectorType::get({lanes}, elem), elem);
    if (name == "not") {
      if (width == 1)
        return DeviceValue(arith::SubIOp::create(b, loc, w.constant(1), x.low));
      return w.bitwise(op, "bitwisenot", {x}, it);
    }
    if (name == "clz") {
      DeviceValue u = (width == 64) ? x : zeroExtendTo32Or64(b, loc, lanes, width, x);
      DeviceValue u64 = u.high ? u : DeviceValue(u.low, w.constant(0));
      auto [_, leadPos] = w.normalize(u64);
      Value clzVal = arith::SubIOp::create(b, loc, w.constant(width - 1), leadPos);
      Value zeroMask = w.mask(w.equal(u64, w.integer(0)));
      Value ans = arith::SelectOp::create(b, loc, zeroMask, w.constant(width), clzVal);
      return w.truncate(it, u.high ? DeviceValue(ans, w.constant(0)) : DeviceValue(ans));
    }
    if (name == "popcnt") {
      auto pop32 = [&](Value u) -> Value {
        Value t0 = arith::SubIOp::create(b, loc, u, arith::AndIOp::create(b, loc, w.right(u, 1), w.constant(0x55555555)));
        Value t1 = arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, t0, w.constant(0x33333333)),
                                         arith::AndIOp::create(b, loc, w.right(t0, 2), w.constant(0x33333333)));
        Value t2 = arith::AndIOp::create(b, loc, arith::AddIOp::create(b, loc, t1, w.right(t1, 4)), w.constant(0x0f0f0f0f));
        Value t3 = arith::AddIOp::create(b, loc, t2, w.right(t2, 8));
        return arith::AndIOp::create(b, loc, arith::AddIOp::create(b, loc, t3, w.right(t3, 16)), w.constant(0x3f));
      };
      DeviceValue u = (width == 64) ? x : zeroExtendTo32Or64(b, loc, lanes, width, x);
      Value cnt = pop32(u.low);
      if (u.high)
        cnt = arith::AddIOp::create(b, loc, cnt, pop32(u.high));
      return w.truncate(it, u.high ? DeviceValue(cnt, w.constant(0)) : DeviceValue(cnt));
    }
    if (name == "sign") {
      if (it.isUnsignedInteger() || width == 1) {
        Value isZero = w.equal(x, x.high ? w.integer(0) : DeviceValue(w.constant(0)));
        return w.truncate(it, x.high ? DeviceValue(arith::SubIOp::create(b, loc, w.constant(1), isZero), w.constant(0))
                                     : DeviceValue(arith::SubIOp::create(b, loc, w.constant(1), isZero)));
      }
      DeviceValue zero = w.integer(0);
      Value isZero = w.equal(x, x.high ? zero : DeviceValue(w.constant(0)));
      Value isNeg = x.high ? w.less(x, zero, false) : w.less(x.low, zero.low, false);
      Value s = arith::SelectOp::create(b, loc, w.mask(isNeg), w.constant(-1), w.constant(1));
      s = arith::SelectOp::create(b, loc, w.mask(isZero), w.constant(0), s);
      return w.truncate(it, x.high ? DeviceValue(s, arith::SelectOp::create(b, loc, w.mask(isNeg), w.constant(-1), w.constant(0)))
                                   : DeviceValue(s));
    }
    return op->emitOpError("unsupported integer unary StableHLO op ") << name;
  }

  if (elem.isF64()) {
    if (name == "sqrt" || name == "rsqrt" || name == "cbrt" || name == "floor" || name == "ceil" ||
        name == "round_nearest_even" || name == "round_nearest_afz" || name == "sign" || name == "is_finite" ||
        name == "expm1" || name == "log1p" || name == "logistic" || name == "sin" || name == "cos" || name == "tan" ||
        name == "abs" || name == "neg" || name == "exp" || name == "log" || name == "tanh")
      return emitHloDoubleMath(b, op, lanes, name, x);
    return op->emitOpError("unsupported f64 unary StableHLO op ") << name;
  }

  // Float types: f16, bf16, compactFloat, f32
  auto fx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
  if (failed(fx))
    return failure();
  Value f = fx->low;
  auto wrap = [&](Value v) { return convertHloValue(b, op, lanes, b.getF32Type(), elem, DeviceValue(v)); };

  if (name == "is_finite") {
    Value raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), f);
    Value mag = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MAX));
    return DeviceValue(w.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, mag, w.constant(0x7f800000))));
  }
  if (name == "neg") {
    Value raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), f);
    Value negRaw = arith::AddIOp::create(b, loc, raw, w.constant(INT32_MIN));
    return wrap(arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), negRaw));
  }
  if (name == "abs") {
    Value raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), f);
    Value magRaw = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MAX));
    return wrap(arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), magRaw));
  }
  if (name == "round_nearest_even" || name == "round_nearest_afz" || name == "floor" || name == "ceil") {
    auto r = roundF32ByMode(b, op, lanes, f,
                            name == "floor" ? "floor"
                                            : name == "ceil" ? "ceil" : name == "round_nearest_afz" ? "afz" : "even");
    if (failed(r))
      return failure();
    return wrap(r->low);
  }
  if (name == "sign") {
    Value raw = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), f);
    Value mag = arith::AndIOp::create(b, loc, raw, w.constant(INT32_MAX));
    Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, w.constant(0));
    Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, raw, w.constant(0));
    Value isNaN = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(0x7f800000), mag);
    Value out = arith::SelectOp::create(b, loc, isNeg, fp.constant(-1.0f), fp.constant(1.0f));
    out = arith::SelectOp::create(b, loc, isZero, f, out);
    return wrap(arith::SelectOp::create(b, loc, isNaN, f, out));
  }
  if (name == "rsqrt") {
    Value s = fp.sqrt(f);
    return wrap(fp.divide(fp.constant(1.0f), s));
  }
  if (name == "cbrt") {
    auto cbrtRes = cbrtF64(b, op, lanes, DeviceDouble(b, loc, lanes).extend(f));
    return wrap(DeviceDouble(b, loc, lanes).narrow(cbrtRes));
  }
  if (name == "expm1") {
    Value a = math::AbsFOp::create(b, loc, f);
    Value isSmall = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, a, fp.constant(0.375f));
    Value p = fp.constant(1.0f / 40320.0f);
    for (float c : {1.0f / 5040.0f, 1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f})
      p = arith::AddFOp::create(b, loc, fp.constant(c), arith::MulFOp::create(b, loc, p, f));
    Value smallVal = arith::MulFOp::create(b, loc, f, p);
    Value bigVal = arith::SubFOp::create(b, loc, math::ExpOp::create(b, loc, f), fp.constant(1.0f));
    return wrap(arith::SelectOp::create(b, loc, isSmall, smallVal, bigVal));
  }
  if (name == "log1p") {
    Value a = math::AbsFOp::create(b, loc, f);
    Value isSmall = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, a, fp.constant(1e-3f));
    Value p = fp.constant(-0.25f);
    for (float c : {1.0f / 3.0f, -0.5f, 1.0f})
      p = arith::AddFOp::create(b, loc, fp.constant(c), arith::MulFOp::create(b, loc, p, f));
    Value smallVal = arith::MulFOp::create(b, loc, f, p);
    Value bigVal = fp.log(arith::AddFOp::create(b, loc, fp.constant(1.0f), f));
    return wrap(arith::SelectOp::create(b, loc, isSmall, smallVal, bigVal));
  }
  if (name == "logistic")
    return wrap(fp.activation(op, "sigmoid", f));
  if (name == "exp" || name == "log" || name == "tanh" || name == "sin" || name == "cos" || name == "tan")
    return wrap(fp.activation(op, name, f));
  if (name == "sqrt")
    return wrap(fp.sqrt(f));
  return op->emitOpError("unsupported float unary StableHLO op ") << name;
}

FailureOr<DeviceValue> emitHloBinary(OpBuilder &b, Operation *op, int64_t lanes, StringRef name, Type elem, DeviceValue x,
                                     DeviceValue y) {
  elem = storageElem(elem);
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);

  if (auto it = dyn_cast<IntegerType>(elem)) {
    int width = it.getWidth();
    if (width == 1 && name == "add")
      return DeviceValue(arith::SelectOp::create(b, loc, w.mask(x.low), x.low, y.low));
    if (name == "add" || name == "sub" || name == "mul") {
      auto step = emitDeviceStep(b, op, name, {x, y}, VectorType::get({lanes}, elem), elem, elem);
      if (failed(step))
        return failure();
      return w.truncate(it, *step);
    }
    if (name == "div" || name == "rem") {
      DeviceValue qOrR = w.divide(x, y, it, name == "rem", /*fmod=*/true);
      DeviceValue zero = x.high ? w.integer(0) : DeviceValue(w.constant(0));
      Value divByZero = w.mask(w.equal(y, zero));
      DeviceValue res = w.select(divByZero, zero, qOrR);
      if (name == "div" && !it.isUnsignedInteger() && width > 1) {
        DeviceValue minVec = x.high ? w.integer(INT64_MIN) : DeviceValue(w.constant(int32_t(-(int64_t(1) << (width - 1)))));
        DeviceValue negOne = x.high ? w.integer(-1) : DeviceValue(w.constant(-1));
        Value overflow = arith::AndIOp::create(b, loc, w.mask(w.equal(x, minVec)), w.mask(w.equal(y, negOne)));
        res = w.select(overflow, zero, res);
      }
      return res;
    }
    if (name == "and" || name == "or" || name == "xor") {
      if (width == 1) {
        if (name == "and")
          return DeviceValue(arith::MulIOp::create(b, loc, x.low, y.low));
        if (name == "xor")
          return DeviceValue(arith::SubIOp::create(b, loc, w.constant(1), w.equal(x, y)));
        return DeviceValue(arith::SelectOp::create(b, loc, w.mask(x.low), x.low, y.low));
      }
      StringRef bitCode = name == "and" ? "bitwiseand" : name == "or" ? "bitwiseor" : "bitwisexor";
      return w.bitwise(op, bitCode, {x, y}, it);
    }
    if (name == "max" || name == "min") {
      bool isUnsigned = it.isUnsignedInteger() || width == 1;
      DeviceValue cx = isUnsigned && width < 32 ? zeroExtendTo32Or64(b, loc, lanes, width, x) : x;
      DeviceValue cy = isUnsigned && width < 32 ? zeroExtendTo32Or64(b, loc, lanes, width, y) : y;
      Value pickY = (name == "max") ? w.less(cx, cy, isUnsigned) : w.less(cy, cx, isUnsigned);
      return w.truncate(it, w.select(w.mask(pickY), y, x));
    }
    if (name == "pow") {
      // Integer power: y >= 0, square-and-multiply up to 63 bits? Prefer existing emitPower
      return emitPower(b, op, lanes, elem, elem, x, y);
    }
    if (name == "shl" || name == "lshr" || name == "ashr") {
      DeviceValue cnt = (width == 64) ? y : zeroExtendTo32Or64(b, loc, lanes, width, y);
      Value inRange = w.less(cnt, cnt.high ? w.integer(width) : DeviceValue(w.constant(width)), true);
      if (name == "shl") {
        DeviceValue raw = w.shiftBy(x, cnt, true);
        DeviceValue zero = x.high ? w.integer(0) : DeviceValue(w.constant(0));
        return w.truncate(it, w.select(w.mask(inRange), raw, zero));
      }
      if (name == "lshr") {
        DeviceValue u = (width == 64) ? x : zeroExtendTo32Or64(b, loc, lanes, width, x);
        DeviceValue raw = w.shiftBy(u, cnt, false);
        DeviceValue zero = x.high ? w.integer(0) : DeviceValue(w.constant(0));
        return w.truncate(it, w.select(w.mask(inRange), raw, zero));
      }
      // ashr: sign-extend from bit width-1 to 32/64 bits, clamp shift to width - 1, invert-lshr-invert for negative
      DeviceValue sx = signExtendTo32Or64(b, loc, lanes, width, x);
      DeviceValue maxShift = sx.high ? w.integer(width - 1) : DeviceValue(w.constant(width - 1));
      DeviceValue clamped = w.select(w.mask(inRange), cnt, maxShift);
      Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, sx.high ? sx.high : sx.low, w.constant(0));
      DeviceValue allOnes = sx.high ? w.integer(-1) : DeviceValue(w.constant(-1));
      DeviceValue onesComp(arith::SubIOp::create(b, loc, w.constant(-1), sx.low),
                           sx.high ? arith::SubIOp::create(b, loc, w.constant(-1), sx.high) : Value());
      DeviceValue magShifted = w.shiftBy(w.select(isNeg, onesComp, sx), clamped, false);
      DeviceValue negShifted(arith::SubIOp::create(b, loc, w.constant(-1), magShifted.low),
                             sx.high ? arith::SubIOp::create(b, loc, w.constant(-1), magShifted.high) : Value());
      return w.truncate(it, w.select(isNeg, negShifted, magShifted));
    }
    return op->emitOpError("unsupported integer binary StableHLO op ") << name;
  }

  // Float types
  if (name == "max" || name == "min") {
    DeviceValue kx = floatOrderedKey(b, loc, lanes, elem, x);
    DeviceValue ky = floatOrderedKey(b, loc, lanes, elem, y);
    Value takeY = (name == "max") ? w.less(kx, ky, false) : w.less(ky, kx, false);
    DeviceValue chosen = w.select(w.mask(takeY), y, x);
    chosen = w.select(isFloatNaN(b, loc, lanes, elem, y), y, chosen);
    return w.select(isFloatNaN(b, loc, lanes, elem, x), x, chosen);
  }
  if (name == "pow") {
    if (elem.isF64()) {
      auto gen = emitPower(b, op, lanes, elem, elem, x, y);
      if (failed(gen))
        return failure();
      DeviceDouble d(b, loc, lanes);
      auto dblVal = [&](double v) { return w.integer(llvm::bit_cast<int64_t>(v)); };
      DeviceValue magX(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
      DeviceValue magY(y.low, arith::AndIOp::create(b, loc, y.high, w.constant(INT32_MAX)));
      DeviceValue yInt = roundF64ByMode(b, loc, lanes, y, "even");
      auto eqY = d.scalar(op, "eq", {y, yInt});
      if (failed(eqY))
        return failure();
      Value isExactInt = w.mask(eqY->low);
      Value smallY = w.mask(w.less(magY, dblVal(64.0)));
      Value finX = w.mask(w.less(magX, w.integer(INT64_C(0x7ff0000000000000))));
      Value xZero = w.mask(w.equal(magX, w.integer(0)));
      Value yNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, y.high, w.constant(0));
      Value xZeroNegExp = arith::AndIOp::create(b, loc, xZero, yNeg);
      Value notXZeroNeg = w.mask(arith::SubIOp::create(b, loc, w.constant(1), w.predicate(xZeroNegExp)));
      Value useIntPow = arith::AndIOp::create(b, loc, arith::AndIOp::create(b, loc, isExactInt, smallY),
                                              arith::AndIOp::create(b, loc, finX, notXZeroNeg));
      // Safe magnitude in [0..63]
      DeviceValue safeMagY = w.select(smallY, magY, dblVal(0.0));
      auto nOr = w.convert(op, b.getF64Type(), b.getI32Type(), safeMagY);
      if (failed(nOr))
        return failure();
      Value expN = nOr->low;
      DeviceValue acc = dblVal(1.0);
      DeviceValue base = x;
      for (int bit = 0; bit < 6; ++bit) {
        Value hasBit = arith::CmpIOp::create(
            b, loc, arith::CmpIPredicate::ne, arith::AndIOp::create(b, loc, expN, w.constant(1 << bit)), w.constant(0));
        acc = w.select(hasBit, d.product(acc, base), acc);
        if (bit < 5)
          base = d.product(base, base);
      }
      DeviceValue invAcc = d.product(dblVal(1.0), acc, /*divide=*/true);
      acc = w.select(yNeg, invAcc, acc);
      return w.select(useIntPow, acc, *gen);
    }
    if (elem.isBF16() || compactFloat(elem)) {
      auto cx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
      auto cy = convertHloValue(b, op, lanes, elem, b.getF32Type(), y);
      if (failed(cx) || failed(cy))
        return failure();
      auto res = emitPower(b, op, lanes, b.getF32Type(), b.getF32Type(), *cx, *cy);
      if (failed(res))
        return failure();
      return convertHloValue(b, op, lanes, b.getF32Type(), elem, *res);
    }
    return emitPower(b, op, lanes, elem, elem, x, y);
  }
  if (name == "rem") {
    if (elem.isBF16() || compactFloat(elem)) {
      auto cx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
      auto cy = convertHloValue(b, op, lanes, elem, b.getF32Type(), y);
      if (failed(cx) || failed(cy))
        return failure();
      DeviceValue r = floatingRemainder(b, loc, lanes, b.getF32Type(), *cx, *cy, /*truncating=*/true);
      return convertHloValue(b, op, lanes, b.getF32Type(), elem, r);
    }
    return floatingRemainder(b, loc, lanes, elem, x, y, /*truncating=*/true);
  }
  if (elem.isF64())
    return emitHloDoubleMath(b, op, lanes, name, x, y);

  // f16, bf16, compactFloat, f32
  if (name == "atan2") {
    auto cx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
    auto cy = convertHloValue(b, op, lanes, elem, b.getF32Type(), y);
    if (failed(cx) || failed(cy))
      return failure();
    Value out = atan2F32(b, op, lanes, cx->low, cy->low);
    return convertHloValue(b, op, lanes, b.getF32Type(), elem, DeviceValue(out));
  }
  if (elem.isBF16() || compactFloat(elem)) {
    auto cx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
    auto cy = convertHloValue(b, op, lanes, elem, b.getF32Type(), y);
    if (failed(cx) || failed(cy))
      return failure();
    auto step = emitDeviceStep(b, op, name, {*cx, *cy}, VectorType::get({lanes}, b.getF32Type()), b.getF32Type(),
                               b.getF32Type());
    if (failed(step))
      return failure();
    return convertHloValue(b, op, lanes, b.getF32Type(), elem, *step);
  }
  if ((name == "add" || name == "sub" || name == "mul") && (elem.isF32() || elem.isF16()))
    return emitDeviceStep(b, op, name, {x, y}, VectorType::get({lanes}, elem));
  return emitDeviceStep(b, op, name, {x, y}, VectorType::get({lanes}, elem), elem, elem);
}

FailureOr<DeviceValue> emitHloFma(OpBuilder &b, Operation *op, int64_t lanes, Type elem, DeviceValue a, DeviceValue c,
                                  DeviceValue d) {
  elem = storageElem(elem);
  Location loc = op->getLoc();
  if (elem.isF64()) {
    DeviceDouble dbl(b, loc, lanes);
    return dbl.add(dbl.product(a, c), d);
  }
  auto ca = convertHloValue(b, op, lanes, elem, b.getF64Type(), a);
  auto cc = convertHloValue(b, op, lanes, elem, b.getF64Type(), c);
  auto cd = convertHloValue(b, op, lanes, elem, b.getF64Type(), d);
  if (failed(ca) || failed(cc) || failed(cd))
    return failure();
  DeviceDouble dbl(b, loc, lanes);
  DeviceValue exact = dbl.add(dbl.product(*ca, *cc), *cd);
  return convertHloValue(b, op, lanes, b.getF64Type(), elem, exact);
}

FailureOr<DeviceValue> emitHloReducePrecision(OpBuilder &b, Operation *op, int64_t lanes, Type elem, DeviceValue x,
                                              int expBits, int mantBits) {
  elem = storageElem(elem);
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  if (!elem.isF64()) {
    auto fx = convertHloValue(b, op, lanes, elem, b.getF32Type(), x);
    if (failed(fx))
      return failure();
    // Use f64 precision reducer on extended f64? Careful: for f32 source, use f32 directly if expBits <= 8
    auto dx = convertHloValue(b, op, lanes, b.getF32Type(), b.getF64Type(), *fx);
    if (failed(dx))
      return failure();
    auto rp = emitHloReducePrecision(b, op, lanes, b.getF64Type(), *dx, expBits, mantBits);
    if (failed(rp))
      return failure();
    return convertHloValue(b, op, lanes, b.getF64Type(), elem, *rp);
  }

  // Exact IEEE-754 reduce_precision on f64 (52 mantissa bits, 11 exp bits)
  constexpr int64_t infBits = INT64_C(0x7ff0000000000000);
  Value signHi = arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MIN));
  DeviceValue mag(x.low, arith::AndIOp::create(b, loc, x.high, w.constant(INT32_MAX)));
  Value isZero = w.mask(w.equal(mag, w.integer(0)));
  Value isNaN = w.mask(w.less(w.integer(infBits), mag));
  Value isInf = w.mask(w.equal(mag, w.integer(infBits)));

  Value biased = w.right(mag.high, 20);
  Value isSubSrc = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, biased, w.constant(0));
  DeviceValue srcSig(x.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, mag.high, w.constant(0xfffff)),
                                                  arith::SelectOp::create(b, loc, isSubSrc, w.constant(0), w.constant(1 << 20))));
  auto [normSig, leadPos] = w.normalize(srcSig);
  Value rawExp = arith::SelectOp::create(b, loc, isSubSrc,
                                         arith::SubIOp::create(b, loc, leadPos, w.constant(1022 + 52)),
                                         arith::SubIOp::create(b, loc, biased, w.constant(1023)));
  DeviceValue sig53 = w.shift(normSig, 11, false); // MSB at bit 52

  int64_t eMax = (int64_t(1) << (expBits - 1)) - 1;
  int64_t eMin = 1 - eMax;
  int64_t baseDrop = std::max<int64_t>(0, 52 - mantBits);

  Value subGap = arith::SubIOp::create(b, loc, w.constant(int32_t(eMin)), rawExp);
  Value hasSubGap = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(0), subGap);
  Value drop = arith::AddIOp::create(b, loc, w.constant(int32_t(baseDrop)),
                                     arith::SelectOp::create(b, loc, hasSubGap, subGap, w.constant(0)));

  Value tooTiny = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(53), drop);
  Value noDrop = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, drop, w.constant(0));
  DeviceValue dropVec(drop, w.constant(0));
  DeviceValue dropMinus1(arith::SubIOp::create(b, loc, drop, w.constant(1)), w.constant(0));
  DeviceValue halfBit = w.shiftBy(w.integer(1), dropMinus1, true);
  DeviceValue dropMask = w.plus(w.shiftBy(w.integer(1), dropVec, true), w.integer(-1));
  DeviceValue rem(arith::AndIOp::create(b, loc, sig53.low, dropMask.low),
                  arith::AndIOp::create(b, loc, sig53.high, dropMask.high));
  DeviceValue kept = w.shiftBy(sig53, dropVec, false);
  Value gtHalf = w.less(halfBit, rem, true);
  Value eqHalf = w.equal(rem, halfBit);
  Value keptOdd = arith::AndIOp::create(b, loc, kept.low, w.constant(1));
  Value inc = arith::SelectOp::create(b, loc, w.mask(gtHalf), w.constant(1),
                                      arith::MulIOp::create(b, loc, eqHalf, keptOdd));
  DeviceValue roundedKept = w.select(noDrop, sig53, w.plus(kept, {inc, w.constant(0)}));
  DeviceValue roundedSig = w.select(noDrop, sig53, w.shiftBy(roundedKept, dropVec, true));

  // Normalize carry out of bit 52 (sig >= 2^53)
  Value carryOut = arith::SubIOp::create(b, loc, w.constant(1), w.less(roundedSig, w.integer(INT64_C(2) << 52), true));
  roundedSig = w.select(w.mask(carryOut), w.shift(roundedSig, 1, false), roundedSig);
  Value finalExp = arith::AddIOp::create(b, loc, rawExp, carryOut);

  Value zeroKept = w.mask(w.equal(roundedSig, w.integer(0)));
  // Pack normal (or source subnormal if finalExp < -1022, though eMin >= -1022 for E <= 11)
  Value finalBiased = arith::AddIOp::create(b, loc, finalExp, w.constant(1023));
  Value overflowTarget = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, w.constant(int32_t(eMax)), finalExp);
  Value underflowSrc = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, finalBiased, w.constant(0));
  // If underflowSrc (target exp < -1022, only if expBits == 11 and subnormal in f64)
  Value srcSubShift = arith::SubIOp::create(b, loc, w.constant(1), finalBiased);
  DeviceValue subPacked = w.shiftBy(roundedSig, {srcSubShift, w.constant(0)}, false);
  DeviceValue normPacked(roundedSig.low,
                         arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, roundedSig.high, w.constant(0xfffff)),
                                               arith::MulIOp::create(b, loc, finalBiased, w.constant(1 << 20))));
  DeviceValue packed = w.select(underflowSrc, subPacked, normPacked);
  packed = w.select(overflowTarget, w.integer(infBits), packed);
  packed = w.select(tooTiny, w.integer(0), packed);
  packed = w.select(zeroKept, w.integer(0), packed);
  packed.high = arith::AddIOp::create(b, loc, packed.high, signHi);

  packed = w.select(isZero, x, packed);
  packed = w.select(isInf, x, packed);
  if (mantBits == 0) {
    DeviceValue nanInf(w.constant(0), arith::AddIOp::create(b, loc, signHi, w.constant(0x7ff00000)));
    return w.select(isNaN, nanInf, packed);
  }
  DeviceValue quietNaN(x.low, arith::AddIOp::create(b, loc, arith::AndIOp::create(b, loc, x.high, w.constant(~(1 << 19))), w.constant(1 << 19)));
  return w.select(isNaN, quietNaN, packed);
}

Value roundF32ToTf32(OpBuilder &b, Location loc, int64_t lanes, DeviceValue f32Val) {
  auto i32Vec = VectorType::get({lanes}, b.getI32Type());
  auto f32Vec = VectorType::get({lanes}, b.getF32Type());
  Value raw = arith::BitcastOp::create(b, loc, i32Vec, f32Val.low);
  return arith::BitcastOp::create(b, loc, f32Vec, f32ToTf32Raw(b, loc, lanes, raw));
}

DeviceTensor readStaticReindexed(DeviceEmitter &device, Location loc, Type outType, const DeviceTensor &src, int64_t outCap,
                                 llvm::function_ref<int64_t(int64_t)> srcFlatForDstFlat) {
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  int64_t lanes = device.lanes;
  for (int64_t start = 0; start < outCap; start += lanes) {
    SmallVector<int64_t> offsets;
    int64_t end = std::min(outCap, start + lanes);
    for (int64_t i = start; i < end; ++i)
      offsets.push_back(srcFlatForDstFlat(i));
    out.append(src.read(device.moves, loc, offsets));
  }
  return out;
}

FailureOr<DeviceValue> readDynamicIndexed(DeviceEmitter &device, Location loc, const DeviceTensor &src,
                                          DeviceValue flatIdx, int64_t validCount, DeviceValue oobFallback) {
  OpBuilder &b = device.b;
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  if (src.capacity <= 0)
    return oobFallback.low ? oobFallback : emitZeroValue(b, loc, lanes, src.logical);
  if (src.capacity == 1) {
    DeviceValue splat = src.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
    if (!oobFallback.low)
      return splat;
    Value eq0 = w.equal(flatIdx, flatIdx.high ? w.integer(0) : DeviceValue(w.constant(0)));
    return w.select(w.mask(eq0), splat, oobFallback);
  }
  DeviceValue acc = oobFallback.low ? oobFallback : src.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
  int64_t startK = oobFallback.low ? 0 : 1;
  for (int64_t k = startK; k < src.capacity; ++k) {
    DeviceValue kIdx = flatIdx.high ? w.integer(k) : DeviceValue(w.constant(int32_t(k)));
    Value match = w.mask(w.equal(flatIdx, kIdx));
    DeviceValue elemSplat = src.read(device.moves, loc, SmallVector<int64_t>(lanes, k));
    acc = w.select(match, elemSplat, acc);
  }
  (void)validCount;
  return acc;
}

DeviceTensor makeScalarTensor(Type elem, DeviceValue val) {
  DeviceTensor out;
  out.logical = RankedTensorType::get({}, elem);
  out.capacity = 1;
  out.append(val);
  return out;
}

FailureOr<DeviceTensor> sliceSingleElement(DeviceEmitter &device, Location loc, const DeviceTensor &src,
                                           int64_t flatIdx) {
  DeviceTensor out;
  out.logical = RankedTensorType::get({}, getElementTypeOrSelf(src.logical));
  out.capacity = 1;
  out.append(src.read(device.moves, loc, SmallVector<int64_t>(device.lanes, flatIdx)));
  return out;
}

DeviceValue andCondition(OpBuilder &b, Location loc, int64_t lanes, Value a, Value c) {
  if (!a)
    return DeviceValue(c);
  if (!c)
    return DeviceValue(a);
  return DeviceValue(arith::MulIOp::create(b, loc, a, c));
}

} // namespace tspc::ir::hlo

namespace tspc::ir {

using namespace tspc::ir::hlo;

namespace {

FailureOr<DeviceTensor> lowerStableHloQuantConstant(DeviceEmitter &device, Operation *op) {
  auto rt = cast<RankedTensorType>(op->getResult(0).getType());
  auto q = cast<quant::QuantizedType>(rt.getElementType());
  auto dense = op->getAttrOfType<DenseElementsAttr>("value");
  if (!dense)
    return op->emitOpError("missing quantized constant value attribute");
  DeviceTensor out;
  out.logical = rt;
  out.capacity = tensorCapacity(rt);
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  auto storageInt = cast<IntegerType>(q.getStorageType());
  SmallVector<int64_t> vals;
  vals.reserve(out.capacity);
  if (dense.isSplat()) {
    vals.assign(out.capacity, dense.getSplatValue<APInt>().getSExtValue());
  } else {
    for (APInt ap : dense.getValues<APInt>())
      vals.push_back(ap.getSExtValue());
  }
  for (int64_t start = 0; start < out.capacity; start += lanes) {
    int64_t end = std::min(out.capacity, start + lanes);
    if (storageInt.getWidth() == 64) {
      out.append(emitLaneI64Vec(b, loc, lanes, ArrayRef<int64_t>(vals).slice(start, end - start)));
    } else {
      SmallVector<int32_t> chunk(lanes, 0);
      for (int64_t i = start; i < end; ++i)
        chunk[i - start] = int32_t(vals[i]);
      out.append(w.truncate(storageInt, emitLaneVec(b, loc, lanes, chunk)));
    }
  }
  return out;
}

FailureOr<DeviceValue> readAsCoordAt(DeviceEmitter &device, Location loc, const DeviceTensor &tensor, int64_t flatIdx,
                                     bool alignedToTensor, int64_t vecStart, int64_t vecIdx) {
  if (alignedToTensor)
    return tensor.at(vecIdx);
  return tensor.read(device.moves, loc, SmallVector<int64_t>(device.lanes, flatIdx));
}

FailureOr<DeviceTensor> lowerBitcastConvert(DeviceEmitter &device, Operation *op, const DeviceTensor &src,
                                            RankedTensorType dstType) {
  auto srcType = cast<RankedTensorType>(src.logical);
  Type srcElem = storageElem(srcType.getElementType());
  Type dstElem = storageElem(dstType.getElementType());
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  int srcBits = bitWidthOf(srcElem), dstBits = bitWidthOf(dstElem);
  int64_t outCap = tensorCapacity(dstType);

  auto toRawBits = [&](DeviceValue v, Type elem) -> FailureOr<DeviceValue> {
    if (elem.isF16())
      return tryF16ToBits(b, loc, lanes, v.low);
    if (elem.isF32())
      return DeviceValue(arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), v.low));
    if (elem.isF64())
      return v;
    if (auto it = dyn_cast<IntegerType>(elem)) {
      if (it.getWidth() < 32)
        return zeroExtendTo32Or64(b, loc, lanes, it.getWidth(), v);
      return v;
    }
    return v; // bf16 / compactFloat are already zero-extended u8/u16 bits in i32
  };

  auto fromRawBits = [&](DeviceValue raw, Type elem) -> FailureOr<DeviceValue> {
    if (elem.isF16())
      return DeviceValue(bitsToF16(b, loc, lanes, raw.low));
    if (elem.isF32())
      return DeviceValue(arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), raw.low));
    if (elem.isF64())
      return raw;
    if (elem.isBF16())
      return DeviceValue(arith::AndIOp::create(b, loc, raw.low, w.constant(0xffff)));
    if (compactFloat(elem))
      return DeviceValue(arith::AndIOp::create(b, loc, raw.low, w.constant(bitWidthOf(elem) == 4 ? 0xf : 0xff)));
    if (auto it = dyn_cast<IntegerType>(elem)) {
      if (it.getWidth() == 64)
        return raw.high ? raw : DeviceValue(raw.low, w.constant(0));
      return w.truncate(it, DeviceValue(raw.low));
    }
    return raw;
  };

  DeviceTensor out;
  out.logical = dstType;
  out.capacity = outCap;
  if (!outCap)
    return out;

  if (srcBits == dstBits && src.capacity == outCap) {
    for (size_t i = 0; i < src.low.size(); ++i) {
      auto raw = toRawBits(src.at(i), srcElem);
      if (failed(raw))
        return failure();
      auto dec = fromRawBits(*raw, dstElem);
      if (failed(dec))
        return failure();
      out.append(*dec);
    }
    return out;
  }

  if (srcBits < dstBits) {
    int k = dstBits / srcBits;
    for (int64_t start = 0; start < outCap; start += lanes) {
      int64_t end = std::min(outCap, start + lanes);
      DeviceValue acc = dstBits == 64 ? w.integer(0) : DeviceValue(w.constant(0));
      for (int j = 0; j < k; ++j) {
        SmallVector<int64_t> offsets;
        for (int64_t di = start; di < end; ++di)
          offsets.push_back(di * k + j);
        auto rawPart = toRawBits(src.read(device.moves, loc, offsets), srcElem);
        if (failed(rawPart))
          return failure();
        uint32_t mask = srcBits == 32 ? UINT32_MAX : ((1u << srcBits) - 1);
        DeviceValue part(arith::AndIOp::create(b, loc, rawPart->low, w.constant(int32_t(mask))),
                         dstBits == 64 ? w.constant(0) : Value());
        DeviceValue shifted = w.shift(part, j * srcBits, true);
        acc = acc.high ? w.plus(acc, shifted)
                       : DeviceValue(arith::AddIOp::create(b, loc, acc.low, shifted.low));
      }
      auto dec = fromRawBits(acc, dstElem);
      if (failed(dec))
        return failure();
      out.append(*dec);
    }
    return out;
  }

  // srcBits > dstBits: unpack k elements from each src element
  int k = srcBits / dstBits;
  uint32_t dstMask = dstBits == 32 ? UINT32_MAX : ((1u << dstBits) - 1);
  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    SmallVector<int64_t> offsets;
    SmallVector<int32_t> shifts;
    for (int64_t di = start; di < end; ++di) {
      offsets.push_back(di / k);
      shifts.push_back(int32_t((di % k) * dstBits));
    }
    auto rawSrc = toRawBits(src.read(device.moves, loc, offsets), srcElem);
    if (failed(rawSrc))
      return failure();
    DeviceValue shVec(emitLaneVec(b, loc, lanes, shifts).low, rawSrc->high ? w.constant(0) : Value());
    DeviceValue shifted = w.shiftBy(*rawSrc, shVec, false);
    Value masked = dstBits == 32 ? shifted.low : arith::AndIOp::create(b, loc, shifted.low, w.constant(int32_t(dstMask)));
    auto dec = fromRawBits(DeviceValue(masked), dstElem);
    if (failed(dec))
      return failure();
    out.append(*dec);
  }
  return out;
}

DeviceTensor emitIotaTensor(DeviceEmitter &device, Operation *op, RankedTensorType outType, int64_t iotaDim) {
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceTensor out;
  out.logical = outType;
  out.capacity = tensorCapacity(outType);
  Type elem = outType.getElementType();
  ArrayRef<int64_t> shape = outType.getShape();
  for (int64_t start = 0; start < out.capacity; start += lanes) {
    int64_t end = std::min(out.capacity, start + lanes);
    SmallVector<int64_t> coordsVals;
    for (int64_t i = start; i < end; ++i) {
      auto c = unflattenIndex(i, shape);
      coordsVals.push_back(c[iotaDim]);
    }
    DeviceValue coordVec = emitLaneI64Vec(b, loc, lanes, coordsVals);
    auto conv = convertHloValue(b, op, lanes, b.getI64Type(), elem, coordVec);
    if (succeeded(conv))
      out.append(*conv);
  }
  return out;
}

FailureOr<DeviceTensor> lowerPad(DeviceEmitter &device, Operation *op, const DeviceTensor &in,
                                 const DeviceTensor &padVal, RankedTensorType outType,
                                 ArrayRef<int64_t> edgeLow, ArrayRef<int64_t> edgeHigh, ArrayRef<int64_t> interior) {
  (void)edgeHigh;
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  auto inType = cast<RankedTensorType>(in.logical);
  ArrayRef<int64_t> inShape = inType.getShape();
  ArrayRef<int64_t> outShape = outType.getShape();
  auto inStrides = rowMajorStrides(inShape);
  int64_t rank = outType.getRank();
  int64_t outCap = tensorCapacity(outType);
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  DeviceValue fillSplat = padVal.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));

  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    SmallVector<int64_t> offsets;
    SmallVector<int32_t> valid(lanes, 0);
    for (int64_t i = start; i < end; ++i) {
      auto dstC = unflattenIndex(i, outShape);
      bool ok = true;
      int64_t srcOff = 0;
      for (int64_t d = 0; d < rank; ++d) {
        int64_t pos = dstC[d] - edgeLow[d];
        int64_t step = interior[d] + 1;
        if (pos < 0 || pos % step != 0) {
          ok = false;
          break;
        }
        int64_t si = pos / step;
        if (si < 0 || si >= inShape[d]) {
          ok = false;
          break;
        }
        srcOff += si * inStrides[d];
      }
      valid[i - start] = ok ? 1 : 0;
      offsets.push_back(ok ? srcOff : 0);
    }
    DeviceValue loaded = in.capacity ? in.read(device.moves, loc, offsets) : fillSplat;
    Value mask = w.mask(emitLaneVec(b, loc, lanes, valid).low);
    out.append(w.select(mask, loaded, fillSplat));
  }
  return out;
}

FailureOr<DeviceTensor> lowerDynamicPad(DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs,
                                        RankedTensorType outType) {
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  const DeviceTensor &in = inputs[0], &padVal = inputs[1], &lowT = inputs[2], &intT = inputs[4];
  auto inType = cast<RankedTensorType>(in.logical);
  ArrayRef<int64_t> inShape = inType.getShape();
  ArrayRef<int64_t> outShape = outType.getShape();
  int64_t rank = outType.getRank();
  auto inStrides = rowMajorStrides(inShape);
  int64_t outCap = tensorCapacity(outType);

  SmallVector<DeviceValue> dynLow, dynStep;
  for (int64_t d = 0; d < rank; ++d) {
    auto lo = convertHloValue(b, op, lanes, getElementTypeOrSelf(lowT.logical), b.getI64Type(),
                              lowT.read(device.moves, loc, SmallVector<int64_t>(lanes, d)));
    auto it = convertHloValue(b, op, lanes, getElementTypeOrSelf(intT.logical), b.getI64Type(),
                              intT.read(device.moves, loc, SmallVector<int64_t>(lanes, d)));
    if (failed(lo) || failed(it))
      return failure();
    dynLow.push_back(*lo);
    dynStep.push_back(w.plus(*it, w.integer(1)));
  }

  DeviceValue fillSplat = padVal.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    Value allInBounds = w.constant(1);
    DeviceValue flatIdx = w.integer(0);
    for (int64_t d = 0; d < rank; ++d) {
      SmallVector<int64_t> dCoords(end - start);
      for (int64_t i = start; i < end; ++i)
        dCoords[i - start] = unflattenIndex(i, outShape)[d];
      DeviceValue rel = w.plus(emitLaneI64Vec(b, loc, lanes, dCoords), w.negate(dynLow[d]));
      // rel >= 0 && rel % step == 0
      Value ge0 = arith::SubIOp::create(b, loc, w.constant(1), w.less(rel, w.integer(0), false));
      DeviceValue si = w.divide(rel, dynStep[d], b.getI64Type(), false, true);
      DeviceValue rem = w.divide(rel, dynStep[d], b.getI64Type(), true, true);
      Value exact = w.equal(rem, w.integer(0));
      Value ltDim = w.less(si, w.integer(inShape[d]), false);
      Value okD = arith::MulIOp::create(b, loc, arith::MulIOp::create(b, loc, ge0, exact), ltDim);
      allInBounds = arith::MulIOp::create(b, loc, allInBounds, okD);
      flatIdx = w.plus(flatIdx, w.product(si, w.integer(inStrides[d])));
    }
    DeviceValue zeroIdx = w.integer(0);
    DeviceValue safeIdx = w.select(w.mask(allInBounds), flatIdx, zeroIdx);
    auto gathered = readDynamicIndexed(device, loc, in, safeIdx, end - start, fillSplat);
    if (failed(gathered))
      return failure();
    out.append(w.select(w.mask(allInBounds), *gathered, fillSplat));
  }
  return out;
}

DeviceValue clampStableHloIndex(DeviceWords &w, DeviceValue idx, bool isUnsigned, DeviceValue hi) {
  DeviceValue lo = w.integer(0);
  DeviceValue upper = w.select(w.mask(w.less(hi, lo, /*isUnsigned=*/false)), lo, hi);
  if (isUnsigned)
    return w.select(w.mask(w.less(upper, idx, /*isUnsigned=*/true)), upper, idx);
  DeviceValue c = w.select(w.mask(w.less(idx, lo, /*isUnsigned=*/false)), lo, idx);
  return w.select(w.mask(w.less(upper, c, /*isUnsigned=*/false)), upper, c);
}

FailureOr<DeviceTensor> lowerDynamicSlice(DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs,
                                          RankedTensorType outType) {
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  const DeviceTensor &operand = inputs[0];
  auto inType = cast<RankedTensorType>(operand.logical);
  ArrayRef<int64_t> inShape = inType.getShape();
  auto inStrides = rowMajorStrides(inShape);
  auto sliceSizes = getI64AttrList(op, "slice_sizes");
  int64_t rank = inType.getRank();
  SmallVector<int64_t, 6> outShape(outType.getShape().begin(), outType.getShape().end());
  if (int64_t(sliceSizes.size()) != rank)
    sliceSizes.assign(outShape.begin(), outShape.end());

  SmallVector<DeviceValue> starts;
  for (int64_t d = 0; d < rank; ++d) {
    const DeviceTensor &idxT = inputs[1 + d];
    Type idxElem = getElementTypeOrSelf(idxT.logical);
    auto conv = convertHloValue(b, op, lanes, idxElem, b.getI64Type(),
                                idxT.read(device.moves, loc, SmallVector<int64_t>(lanes, 0)));
    if (failed(conv))
      return failure();
    DeviceValue hi = w.integer(std::max<int64_t>(0, inShape[d] - sliceSizes[d]));
    starts.push_back(clampStableHloIndex(w, *conv, idxElem.isUnsignedInteger(), hi));
  }

  int64_t outCap = tensorCapacity(outType);
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    DeviceValue flatIdx = w.integer(0);
    for (int64_t d = 0; d < rank; ++d) {
      SmallVector<int64_t> dCoords(end - start);
      for (int64_t i = start; i < end; ++i)
        dCoords[i - start] = unflattenIndex(i, outShape)[d];
      DeviceValue c = w.plus(starts[d], emitLaneI64Vec(b, loc, lanes, dCoords));
      flatIdx = w.plus(flatIdx, w.product(c, w.integer(inStrides[d])));
    }
    auto gathered = readDynamicIndexed(device, loc, operand, flatIdx, end - start);
    if (failed(gathered))
      return failure();
    out.append(*gathered);
  }
  return out;
}

FailureOr<DeviceTensor> lowerDynamicUpdateSlice(DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs,
                                                RankedTensorType outType) {
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  const DeviceTensor &operand = inputs[0], &update = inputs[1];
  ArrayRef<int64_t> outShape = outType.getShape();
  ArrayRef<int64_t> updShape = cast<RankedTensorType>(update.logical).getShape();
  int64_t rank = outType.getRank();
  auto updStrides = rowMajorStrides(updShape);

  SmallVector<DeviceValue> starts;
  for (int64_t d = 0; d < rank; ++d) {
    const DeviceTensor &idxT = inputs[2 + d];
    Type idxElem = getElementTypeOrSelf(idxT.logical);
    auto conv = convertHloValue(b, op, lanes, idxElem, b.getI64Type(),
                                idxT.read(device.moves, loc, SmallVector<int64_t>(lanes, 0)));
    if (failed(conv))
      return failure();
    DeviceValue hi = w.integer(std::max<int64_t>(0, outShape[d] - updShape[d]));
    starts.push_back(clampStableHloIndex(w, *conv, idxElem.isUnsignedInteger(), hi));
  }

  int64_t outCap = tensorCapacity(outType);
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    Value takeUpdate = update.capacity > 0 ? w.constant(1) : w.constant(0);
    DeviceValue updIdx = w.integer(0);
    for (int64_t d = 0; d < rank; ++d) {
      SmallVector<int64_t> dCoords(end - start);
      for (int64_t i = start; i < end; ++i)
        dCoords[i - start] = unflattenIndex(i, outShape)[d];
      DeviceValue rel = w.plus(emitLaneI64Vec(b, loc, lanes, dCoords), w.negate(starts[d]));
      Value ge0 = arith::SubIOp::create(b, loc, w.constant(1), w.less(rel, w.integer(0), false));
      Value ltUpd = w.less(rel, w.integer(updShape[d]), false);
      takeUpdate = arith::MulIOp::create(b, loc, takeUpdate, arith::MulIOp::create(b, loc, ge0, ltUpd));
      updIdx = w.plus(updIdx, w.product(rel, w.integer(updStrides[d])));
    }
    DeviceValue baseVec = operand.at(start / lanes);
    auto updVec = update.capacity > 0 ? readDynamicIndexed(device, loc, update, updIdx, end - start, baseVec)
                                      : FailureOr<DeviceValue>(baseVec);
    if (failed(updVec))
      return failure();
    out.append(w.select(w.mask(takeUpdate), *updVec, baseVec));
  }
  return out;
}

FailureOr<DeviceTensor> lowerGather(DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs,
                                    RankedTensorType outType, bool dynamic) {
  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  const DeviceTensor &operand = inputs[0], &startIndices = inputs[1];
  auto opType = cast<RankedTensorType>(operand.logical);
  auto idxType = cast<RankedTensorType>(startIndices.logical);
  ArrayRef<int64_t> opShape = opType.getShape();
  ArrayRef<int64_t> idxShape = idxType.getShape();
  ArrayRef<int64_t> outShape = outType.getShape();
  auto opStrides = rowMajorStrides(opShape);
  auto idxStrides = rowMajorStrides(idxShape);

  auto dnOpt = parseGatherDimNumbers(op);
  if (!dnOpt)
    return op->emitOpError("missing or malformed typed gather dimension_numbers attribute");
  GatherDimNumbers dn = *dnOpt;
  SmallVector<int64_t, 6> sliceSizes;
  if (dynamic) {
    // Wait: operand 2 is tensor<Nxi64/i32> slice_sizes!
    const DeviceTensor &szT = inputs[2];
    int64_t n = szT.capacity;
    // Note dynamic_gather slice_sizes might be a dynamic runtime tensor, OR wait: check dynamic_gather/0
    // In dynamic_gather/0 outType already has static output shape, yet slice_sizes can be dynamic if output doesn't clamp?
    // Wait: let's read dynamic sliceSizes if static output matches; per spec start_indices clamp to [0, dim - slice_size]!
    for (int64_t i = 0; i < n; ++i)
      sliceSizes.push_back(outShape.size()); // fallback overwritten below cleanly in dynamic path
    (void)sliceSizes;
  } else {
    sliceSizes = getI64AttrList(op, "slice_sizes");
  }

  int64_t outRank = outType.getRank();
  int64_t opRank = opType.getRank();
  int64_t idxRank = idxType.getRank();

  // Map each operand axis: is it collapsed or batching or kept as offset dim?
  SmallVector<int64_t, 6> remappedOffsetAxes;
  for (int64_t d = 0; d < opRank; ++d) {
    if (!llvm::is_contained(dn.collapsedSliceDims, d) && !llvm::is_contained(dn.operandBatchingDims, d))
      remappedOffsetAxes.push_back(d);
  }
  SmallVector<int64_t, 6> batchDims;
  for (int64_t d = 0; d < outRank; ++d) {
    if (!llvm::is_contained(dn.offsetDims, d))
      batchDims.push_back(d);
  }
  SmallVector<int64_t, 6> startIdxBatchAxes;
  for (int64_t d = 0; d < idxRank; ++d) {
    if (d != dn.indexVectorDim)
      startIdxBatchAxes.push_back(d);
  }

  // If dynamic, read dynamic slice sizes vector
  SmallVector<DeviceValue> dynSliceSizes;
  if (dynamic) {
    const DeviceTensor &szT = inputs[2];
    for (int64_t d = 0; d < opRank; ++d) {
      auto sv = convertHloValue(b, op, lanes, getElementTypeOrSelf(szT.logical), b.getI64Type(),
                                szT.read(device.moves, loc, SmallVector<int64_t>(lanes, d)));
      if (failed(sv))
        return failure();
      dynSliceSizes.push_back(*sv);
    }
  }

  int64_t outCap = tensorCapacity(outType);
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  int64_t indexVecSize = (dn.indexVectorDim < idxRank) ? idxShape[dn.indexVectorDim] : 1;

  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    // For each lane i in [start, end), batchCoords determine slice into startIndices, and offsetCoords give window offset!
    // Read each start_index component dynamically if batch coords vary across lanes
    SmallVector<DeviceValue> startVec(indexVecSize, w.integer(0));
    for (int64_t iv = 0; iv < indexVecSize; ++iv) {
      SmallVector<int64_t> idxFlatOffsets;
      for (int64_t oi = start; oi < end; ++oi) {
        auto outC = unflattenIndex(oi, outShape);
        SmallVector<int64_t, 6> ic(idxRank, 0);
        for (size_t bi = 0; bi < batchDims.size() && bi < startIdxBatchAxes.size(); ++bi)
          ic[startIdxBatchAxes[bi]] = outC[batchDims[bi]];
        if (dn.indexVectorDim < idxRank)
          ic[dn.indexVectorDim] = iv;
        idxFlatOffsets.push_back(flattenCoords(ic, idxStrides));
      }
      DeviceValue rawIdx = startIndices.read(device.moves, loc, idxFlatOffsets);
      auto conv = convertHloValue(b, op, lanes, getElementTypeOrSelf(startIndices.logical), b.getI64Type(), rawIdx);
      if (failed(conv))
        return failure();
      startVec[iv] = *conv;
    }

    DeviceValue opFlatIdx = w.integer(0);
    for (int64_t od = 0; od < opRank; ++od) {
      DeviceValue coord = w.integer(0);
      // 1. Add batching dim coord if od is in operandBatchingDims
      for (size_t bi = 0; bi < dn.operandBatchingDims.size(); ++bi) {
        if (dn.operandBatchingDims[bi] == od) {
          int64_t siBatchDim = dn.startIndicesBatchingDims[bi];
          // Find which batch dim position in batchDims corresponds to siBatchDim
          size_t batchPos = 0;
          for (size_t j = 0; j < startIdxBatchAxes.size(); ++j)
            if (startIdxBatchAxes[j] == siBatchDim)
              batchPos = j;
          SmallVector<int64_t> bVals(end - start);
          for (int64_t oi = start; oi < end; ++oi)
            bVals[oi - start] = unflattenIndex(oi, outShape)[batchDims[batchPos]];
          coord = w.plus(coord, emitLaneI64Vec(b, loc, lanes, bVals));
        }
      }
      // 2. Add start_index_map contribution (clamped to [0, opShape[od] - slice_size[od]])
      const bool idxIsUnsigned = getElementTypeOrSelf(startIndices.logical).isUnsignedInteger();
      for (size_t iv = 0; iv < dn.startIndexMap.size(); ++iv) {
        if (dn.startIndexMap[iv] == od) {
          DeviceValue sLim = dynamic ? w.plus(w.integer(opShape[od]), w.negate(dynSliceSizes[od]))
                                     : w.integer(std::max<int64_t>(0, opShape[od] - sliceSizes[od]));
          coord = w.plus(coord, clampStableHloIndex(w, startVec[iv], idxIsUnsigned, sLim));
        }
      }
      // 3. Add offset window dim contribution if od is in remappedOffsetAxes
      for (size_t rIdx = 0; rIdx < remappedOffsetAxes.size(); ++rIdx) {
        if (remappedOffsetAxes[rIdx] == od) {
          int64_t outAxis = dn.offsetDims[rIdx];
          SmallVector<int64_t> offVals(end - start);
          for (int64_t oi = start; oi < end; ++oi)
            offVals[oi - start] = unflattenIndex(oi, outShape)[outAxis];
          coord = w.plus(coord, emitLaneI64Vec(b, loc, lanes, offVals));
        }
      }
      opFlatIdx = w.plus(opFlatIdx, w.product(coord, w.integer(opStrides[od])));
    }
    auto gathered = readDynamicIndexed(device, loc, operand, opFlatIdx, end - start);
    if (failed(gathered))
      return failure();
    out.append(*gathered);
  }
  return out;
}

} // namespace

Lowered DeviceBlock::stableHlo(Operation *op, ArrayRef<DeviceTensor> inputs) {
  StringRef name = op->getName().getStringRef();
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);

  if (name == "stablehlo.constant") {
    auto rt = cast<RankedTensorType>(op->getResult(0).getType());
    if (!isa<quant::QuantizedType>(rt.getElementType()))
      return leaf(op, inputs);
    auto res = lowerStableHloQuantConstant(device, op);
    if (failed(res))
      return failure();
    return DeviceResults{*res};
  }
  if (name == "stablehlo.optimization_barrier")
    return DeviceResults(inputs.begin(), inputs.end());

  if (name == "stablehlo.tuple") {
    auto tup = cast<TupleType>(op->getResult(0).getType());
    auto members = std::make_shared<DeviceAggregate>();
    members->count = w.integer(tup.size());
    members->fixed = true;
    members->items.assign(inputs.begin(), inputs.end());
    DeviceTensor out;
    out.logical = tup;
    out.aggregate = std::move(members);
    return DeviceResults{std::move(out)};
  }

  if (name == "stablehlo.get_tuple_element") {
    auto idx = getIntAttr(op, "index");
    if (!idx || !inputs[0].aggregate || *idx < 0 || *idx >= int64_t(inputs[0].aggregate->items.size()))
      return op->emitOpError("invalid get_tuple_element index or operand");
    return DeviceResults{inputs[0].aggregate->items[*idx]};
  }

  if (auto call = dyn_cast<func::CallOp>(op)) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(op, call.getCalleeAttr());
    if (!callee || callee.empty())
      return op->emitOpError("missing callee function ") << call.getCallee();
    return run(callee.front(), inputs);
  }

  if (name == "stablehlo.composite") {
    auto sym = op->getAttrOfType<FlatSymbolRefAttr>("decomposition");
    auto callee = sym ? SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(op, sym) : func::FuncOp();
    if (!callee || callee.empty())
      return op->emitOpError("missing composite decomposition function");
    return run(callee.front(), inputs);
  }

  // Control flow: if, case, while
  if (name == "stablehlo.if") {
    Value pred = control(op, inputs[0]);
    if (!pred)
      return op->emitOpError("invalid stablehlo.if predicate");
    Value parent = device.status.enabled;
    Value skip = arith::SubIOp::create(b, loc, w.constant(1), pred);
    auto yes = run(op->getRegion(0).front(), {}, andCondition(b, loc, lanes, parent, pred).low);
    if (failed(yes))
      return failure();
    auto no = run(op->getRegion(1).front(), {}, andCondition(b, loc, lanes, parent, skip).low);
    if (failed(no))
      return failure();
    DeviceResults out;
    for (auto [slot, v] : llvm::enumerate(op->getResults())) {
      auto joined = join(op, shapes[index.ids.at(v)].type, pred, (*yes)[slot], (*no)[slot]);
      if (failed(joined))
        return failure();
      out.push_back(std::move(*joined));
    }
    return out;
  }

  if (name == "stablehlo.case") {
    Value idx = inputs[0].read(device.moves, loc, SmallVector<int64_t>(lanes, 0)).low;
    int64_t numBranches = op->getNumRegions();
    if (numBranches < 1)
      return op->emitOpError("stablehlo.case requires at least 1 region");
    Value parent = device.status.enabled;
    SmallVector<DeviceResults, 4> branchResults;
    SmallVector<Value, 4> conds;
    Value anyPrior = w.constant(0);
    for (int64_t k = 0; k < numBranches; ++k) {
      Value condK;
      if (k < numBranches - 1) {
        condK = w.equal(idx, w.constant(int32_t(k)));
        anyPrior = arith::AddIOp::create(b, loc, anyPrior, condK);
      } else {
        condK = arith::SubIOp::create(b, loc, w.constant(1), anyPrior);
      }
      conds.push_back(condK);
      auto br = run(op->getRegion(k).front(), {}, andCondition(b, loc, lanes, parent, condK).low);
      if (failed(br))
        return failure();
      branchResults.push_back(std::move(*br));
    }
    DeviceResults acc = std::move(branchResults[0]);
    for (int64_t k = 1; k < numBranches; ++k) {
      for (auto [slot, v] : llvm::enumerate(op->getResults())) {
        auto joined = join(op, shapes[index.ids.at(v)].type, conds[k], branchResults[k][slot], acc[slot]);
        if (failed(joined))
          return failure();
        acc[slot] = std::move(*joined);
      }
    }
    return acc;
  }

  if (name == "stablehlo.while") {
    int64_t bound = sequenceCapacity >= 0 ? sequenceCapacity : 64;
    DeviceResults state(inputs.begin(), inputs.end());
    size_t carried = state.size();
    Value active = device.status.enabled ? device.status.enabled : w.constant(1);
    for (int64_t step = 0; step < bound; ++step) {
      auto condRes = run(op->getRegion(0).front(), state, active);
      if (failed(condRes) || condRes->size() != 1)
        return op->emitOpError("invalid stablehlo.while condition result");
      Value bit = control(op, condRes->front());
      if (!bit)
        return op->emitOpError("invalid stablehlo.while condition predicate");
      Value stepActive = arith::MulIOp::create(b, loc, active, bit);
      auto bodyOut = run(op->getRegion(1).front(), state, stepActive);
      if (failed(bodyOut) || bodyOut->size() != carried)
        return op->emitOpError("invalid stablehlo.while body result count");
      for (size_t k = 0; k < carried; ++k) {
        auto joined = join(op, shapes[index.ids.at(op->getResult(k))].type, stepActive, (*bodyOut)[k], state[k]);
        if (failed(joined))
          return failure();
        state[k] = std::move(*joined);
      }
      active = stepActive;
    }
    auto finalCond = run(op->getRegion(0).front(), state, active);
    if (failed(finalCond) || finalCond->size() != 1)
      return op->emitOpError("invalid stablehlo.while final condition");
    Value finalBit = control(op, finalCond->front());
    if (!finalBit)
      return op->emitOpError("invalid stablehlo.while final predicate");
    Value stillActive = arith::MulIOp::create(b, loc, active, finalBit);
    device.status.include(b, loc, stillActive, 1, 3);
    return state;
  }

  // Quantize / Dequantize
  if (name == "stablehlo.uniform_quantize" || name == "stablehlo.uniform_dequantize") {
    const DeviceTensor &src = inputs[0];
    auto srcType = cast<RankedTensorType>(src.logical);
    auto dstType = cast<RankedTensorType>(op->getResult(0).getType());
    Type srcElem = srcType.getElementType(), dstElem = dstType.getElementType();
    auto qSrc = dyn_cast<quant::UniformQuantizedPerAxisType>(srcElem);
    auto qDst = dyn_cast<quant::UniformQuantizedPerAxisType>(dstElem);
    ArrayRef<int64_t> shape = dstType.getShape();
    DeviceTensor out;
    out.logical = dstType;
    out.capacity = tensorCapacity(dstType);
    for (int64_t start = 0; start < out.capacity; start += lanes) {
      int64_t end = std::min(out.capacity, start + lanes);
      Value srcSc, srcZp, dstSc, dstZp;
      DeviceValue srcSc64, srcZp64, dstSc64, dstZp64;
      if (qSrc) {
        SmallVector<int64_t> axIdx(end - start);
        for (int64_t i = start; i < end; ++i)
          axIdx[i - start] = unflattenIndex(i, shape)[qSrc.getQuantizedDimension()];
        buildPerAxisScaleZpVectors(b, loc, lanes, qSrc, axIdx, srcSc, srcZp, srcSc64, srcZp64);
      }
      if (qDst) {
        SmallVector<int64_t> axIdx(end - start);
        for (int64_t i = start; i < end; ++i)
          axIdx[i - start] = unflattenIndex(i, shape)[qDst.getQuantizedDimension()];
        buildPerAxisScaleZpVectors(b, loc, lanes, qDst, axIdx, dstSc, dstZp, dstSc64, dstZp64);
      }
      DeviceValue x = src.at(start / lanes);
      FailureOr<DeviceValue> val;
      if (name == "stablehlo.uniform_dequantize") {
        val = dequantizeVec(b, op, lanes, srcElem, dstElem, x, srcSc, srcZp, srcSc64, srcZp64);
      } else if (auto srcQT = dyn_cast<quant::QuantizedType>(srcElem)) {
        auto dstQT = cast<quant::QuantizedType>(dstElem);
        if (srcQT == dstQT) {
          val = x;
        } else {
          unsigned srcWidth = srcQT.getStorageTypeIntegralWidth();
          unsigned dstWidth = dstQT.getStorageTypeIntegralWidth();
          auto dstIntTy = cast<IntegerType>(dstQT.getStorageType());
          int64_t qmin = dstQT.getStorageTypeMin(), qmax = dstQT.getStorageTypeMax();
          Type srcIntTy = IntegerType::get(b.getContext(), srcWidth,
                                           srcQT.isSigned() ? IntegerType::Signless : IntegerType::Unsigned);
          DeviceValue qVal = (!srcQT.isSigned() && srcWidth < 32)
                                 ? zeroExtendTo32Or64(b, loc, lanes, int(srcWidth), x)
                                 : x;
          auto sqt = dyn_cast<quant::UniformQuantizedType>(srcQT);
          auto dqt = dyn_cast<quant::UniformQuantizedType>(dstQT);
          auto sqp = dyn_cast<quant::UniformQuantizedPerAxisType>(srcQT);
          auto dqp = dyn_cast<quant::UniformQuantizedPerAxisType>(dstQT);
          if ((!sqt && !sqp) || (!dqt && !dqp))
            return op->emitOpError("unsupported quantized requantize types");
          SmallVector<float> msF32(lanes, 1.0f), mzF32(lanes, 0.0f);
          SmallVector<int64_t> ms64(lanes, llvm::bit_cast<int64_t>(1.0)), mz64(lanes, 0);
          bool anyNonZeroMzF32 = false;
          for (int64_t i = start; i < end; ++i) {
            int64_t lane = i - start;
            double inS = sqt ? sqt.getScale() : sqp.getScales()[unflattenIndex(i, shape)[sqp.getQuantizedDimension()]];
            int64_t inZ = sqt ? sqt.getZeroPoint()
                              : sqp.getZeroPoints()[unflattenIndex(i, shape)[sqp.getQuantizedDimension()]];
            double outS = dqt ? dqt.getScale() : dqp.getScales()[unflattenIndex(i, shape)[dqp.getQuantizedDimension()]];
            int64_t outZ = dqt ? dqt.getZeroPoint()
                               : dqp.getZeroPoints()[unflattenIndex(i, shape)[dqp.getQuantizedDimension()]];
            double ms = inS / outS;
            double mz = double(outZ) - double(inZ) * ms;
            msF32[lane] = float(ms);
            mzF32[lane] = float(mz);
            if (mzF32[lane] != 0.0f)
              anyNonZeroMzF32 = true;
            ms64[lane] = llvm::bit_cast<int64_t>(ms);
            mz64[lane] = llvm::bit_cast<int64_t>(mz);
          }
          bool highPrecision = dstQT.getExpressedType().isF64() || srcQT.getExpressedType().isF64();
          if (highPrecision) {
            DeviceDouble dbl(b, loc, lanes);
            auto x64 = w.convert(op, srcIntTy, b.getF64Type(), qVal);
            if (failed(x64))
              return failure();
            DeviceValue val64 = dbl.add(dbl.product(*x64, emitLaneI64Vec(b, loc, lanes, ms64)),
                                        emitLaneI64Vec(b, loc, lanes, mz64));
            DeviceValue rounded = roundF64ByMode(b, loc, lanes, val64, "even");
            if (dstWidth < 64) {
              auto geMin = dbl.scalar(op, "max", {rounded, w.integer(llvm::bit_cast<int64_t>(double(qmin)))});
              if (failed(geMin))
                return failure();
              auto leMax = dbl.scalar(op, "min", {*geMin, w.integer(llvm::bit_cast<int64_t>(double(qmax)))});
              if (failed(leMax))
                return failure();
              rounded = *leMax;
            }
            auto asInt = w.convert(op, b.getF64Type(), b.getI64Type(), rounded);
            if (failed(asInt))
              return failure();
            DeviceValue lo = w.integer(qmin), hi = w.integer(qmax);
            DeviceValue clamped = w.select(w.mask(w.less(*asInt, lo)), lo, *asInt);
            clamped = w.select(w.mask(w.less(hi, clamped)), hi, clamped);
            val = w.truncate(dstIntTy, clamped);
          } else {
            auto f32Vec = VectorType::get({lanes}, b.getF32Type());
            auto x32 = w.convert(op, srcIntTy, b.getF32Type(), qVal);
            if (failed(x32))
              return failure();
            Value msV = arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(f32Vec, msF32));
            Value val32 = arith::MulFOp::create(b, loc, f32Vec, x32->low, msV);
            if (anyNonZeroMzF32) {
              Value mzV = arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(f32Vec, mzF32));
              val32 = arith::AddFOp::create(b, loc, f32Vec, val32, mzV);
            }
            auto rounded = roundF32ByMode(b, op, lanes, val32, "even");
            if (failed(rounded))
              return failure();
            if (dstWidth >= 32) {
              DeviceDouble dbl(b, loc, lanes);
              DeviceValue r64 = dbl.extend(rounded->low);
              if (dstWidth < 64) {
                auto geMin = dbl.scalar(op, "max", {r64, w.integer(llvm::bit_cast<int64_t>(double(qmin)))});
                if (failed(geMin))
                  return failure();
                auto leMax = dbl.scalar(op, "min", {*geMin, w.integer(llvm::bit_cast<int64_t>(double(qmax)))});
                if (failed(leMax))
                  return failure();
                r64 = *leMax;
              }
              auto asInt = w.convert(op, b.getF64Type(), b.getI64Type(), r64);
              if (failed(asInt))
                return failure();
              DeviceValue lo = w.integer(qmin), hi = w.integer(qmax);
              DeviceValue clamped = w.select(w.mask(w.less(*asInt, lo)), lo, *asInt);
              clamped = w.select(w.mask(w.less(hi, clamped)), hi, clamped);
              val = w.truncate(dstIntTy, clamped);
            } else {
              auto i32Vec = VectorType::get({lanes}, b.getI32Type());
              Value asI32 = tile::ConvertOp::create(b, loc, i32Vec, rounded->low);
              Value minC = w.constant(int32_t(qmin)), maxC = w.constant(int32_t(qmax));
              Value clamped = arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, asI32, minC), minC, asI32);
              clamped = arith::SelectOp::create(b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, maxC, clamped), maxC, clamped);
              val = w.truncate(dstIntTy, DeviceValue(clamped));
            }
          }
        }
      } else {
        val = quantizeVec(b, op, lanes, srcElem, dstElem, x, dstSc, dstZp, dstSc64, dstZp64);
      }
      if (failed(val))
        return failure();
      out.append(*val);
    }
    return DeviceResults{std::move(out)};
  }

  // Elementwise helpers (supporting both standard and quantized types!)
  auto runElementwise = [&](auto fn) -> Lowered {
    auto dstType = cast<RankedTensorType>(op->getResult(0).getType());
    Type dstElem = dstType.getElementType();
    int64_t cap = tensorCapacity(dstType);
    auto qDst = dyn_cast<quant::QuantizedType>(dstElem);
    Type quantCalcElem;
    if (qDst) {
      quantCalcElem = qDst.getExpressedType();
    } else {
      for (const DeviceTensor &in : inputs) {
        if (auto qIn = dyn_cast<quant::QuantizedType>(getElementTypeOrSelf(in.logical))) {
          Type expr = qIn.getExpressedType();
          if (!quantCalcElem || expr.isF64())
            quantCalcElem = expr;
        }
      }
    }
    DeviceTensor out;
    out.logical = dstType;
    out.capacity = cap;
    for (int64_t start = 0; start < cap; start += lanes) {
      int64_t end = std::min(cap, start + lanes);
      size_t vecIdx = size_t(start / lanes);
      SmallVector<DeviceValue, 4> args;
      for (const DeviceTensor &in : inputs) {
        if (in.capacity == cap)
          args.push_back(in.at(vecIdx));
        else
          args.push_back(in.read(device.moves, loc, SmallVector<int64_t>(lanes, 0)));
      }
      // If quantized operands/result, dequantize -> compute in expressed type -> quantize
      if (quantCalcElem) {
        for (size_t i = 0; i < args.size(); ++i) {
          auto qIn = dyn_cast<quant::QuantizedType>(getElementTypeOrSelf(inputs[i].logical));
          if (!qIn)
            continue;
          Value inSc, inZp;
          DeviceValue inSc64, inZp64;
          if (auto qpIn = dyn_cast<quant::UniformQuantizedPerAxisType>(qIn)) {
            ArrayRef<int64_t> inShape = cast<RankedTensorType>(inputs[i].logical).getShape();
            int64_t qDim = qpIn.getQuantizedDimension();
            SmallVector<int64_t> axIdx(end - start);
            for (int64_t idx = start; idx < end; ++idx)
              axIdx[idx - start] = unflattenIndex((inputs[i].capacity == cap) ? idx : 0, inShape)[qDim];
            buildPerAxisScaleZpVectors(b, loc, lanes, qpIn, axIdx, inSc, inZp, inSc64, inZp64);
          }
          auto deq = dequantizeVec(b, op, lanes, qIn, quantCalcElem, args[i], inSc, inZp, inSc64, inZp64);
          if (failed(deq))
            return failure();
          args[i] = *deq;
        }
        auto comp = fn(quantCalcElem, args);
        if (failed(comp))
          return failure();
        if (qDst) {
          Value dstSc, dstZp;
          DeviceValue dstSc64, dstZp64;
          if (auto qpDst = dyn_cast<quant::UniformQuantizedPerAxisType>(qDst)) {
            ArrayRef<int64_t> outShape = dstType.getShape();
            int64_t qDim = qpDst.getQuantizedDimension();
            SmallVector<int64_t> axIdx(end - start);
            for (int64_t idx = start; idx < end; ++idx)
              axIdx[idx - start] = unflattenIndex(idx, outShape)[qDim];
            buildPerAxisScaleZpVectors(b, loc, lanes, qpDst, axIdx, dstSc, dstZp, dstSc64, dstZp64);
          }
          auto qOut = quantizeVec(b, op, lanes, quantCalcElem, qDst, *comp, dstSc, dstZp, dstSc64, dstZp64);
          if (failed(qOut))
            return failure();
          out.append(*qOut);
        } else {
          out.append(*comp);
        }
      } else {
        auto comp = fn(dstElem, args);
        if (failed(comp))
          return failure();
        out.append(*comp);
      }
    }
    return DeviceResults{std::move(out)};
  };

  if (name == "stablehlo.convert") {
    auto srcType = cast<RankedTensorType>(inputs[0].logical);
    auto dstType = cast<RankedTensorType>(op->getResult(0).getType());
    Type sElem = srcType.getElementType(), dElem = dstType.getElementType();
    return runElementwise([&](Type, ArrayRef<DeviceValue> args) {
      return convertHloValue(b, op, lanes, sElem, dElem, args[0], /*saturate=*/false, "nearest");
    });
  }

  if (name == "stablehlo.bitcast_convert") {
    auto res = lowerBitcastConvert(device, op, inputs[0], cast<RankedTensorType>(op->getResult(0).getType()));
    if (failed(res))
      return failure();
    return DeviceResults{std::move(*res)};
  }

  if (name == "stablehlo.compare") {
    auto dirAttr = dyn_cast_or_null<stablehlo::ComparisonDirectionAttr>(op->getAttr("comparison_direction"));
    if (!dirAttr)
      return op->emitOpError("missing or malformed typed comparison_direction attribute");
    StringRef dir = "";
    switch (dirAttr.getValue()) {
    case stablehlo::ComparisonDirection::EQ:
      dir = "EQ";
      break;
    case stablehlo::ComparisonDirection::NE:
      dir = "NE";
      break;
    case stablehlo::ComparisonDirection::LT:
      dir = "LT";
      break;
    case stablehlo::ComparisonDirection::LE:
      dir = "LE";
      break;
    case stablehlo::ComparisonDirection::GT:
      dir = "GT";
      break;
    case stablehlo::ComparisonDirection::GE:
      dir = "GE";
      break;
    }
    stablehlo::ComparisonType cmpKind = stablehlo::ComparisonType::NOTYPE;
    if (Attribute rawCmp = op->getAttr("compare_type")) {
      auto cmpAttr = dyn_cast<stablehlo::ComparisonTypeAttr>(rawCmp);
      if (!cmpAttr)
        return op->emitOpError("malformed typed compare_type attribute");
      cmpKind = cmpAttr.getValue();
    }
    StringRef cmpType = "";
    switch (cmpKind) {
    case stablehlo::ComparisonType::NOTYPE:
      cmpType = "";
      break;
    case stablehlo::ComparisonType::FLOAT:
      cmpType = "FLOAT";
      break;
    case stablehlo::ComparisonType::TOTALORDER:
      cmpType = "TOTALORDER";
      break;
    case stablehlo::ComparisonType::SIGNED:
      cmpType = "SIGNED";
      break;
    case stablehlo::ComparisonType::UNSIGNED:
      cmpType = "UNSIGNED";
      break;
    case stablehlo::ComparisonType::WEAKORDER:
      cmpType = "WEAKORDER";
      break;
    }
    Type srcElem = getElementTypeOrSelf(inputs[0].logical);
    bool quantSrc = isa<quant::QuantizedType>(srcElem) ||
                    (inputs.size() > 1 && isa<quant::QuantizedType>(getElementTypeOrSelf(inputs[1].logical)));
    return runElementwise([&](Type elem, ArrayRef<DeviceValue> args) {
      Type cmpElem = quantSrc ? elem : srcElem;
      StringRef effCmpType =
          (quantSrc && (cmpType.empty() || cmpType == "SIGNED" || cmpType == "UNSIGNED"))
              ? StringRef("FLOAT")
              : cmpType;
      return emitHloCompare(b, op, lanes, dir, effCmpType, cmpElem, args[0], args[1]);
    });
  }

  if (name == "stablehlo.select") {
    return runElementwise([&](Type, ArrayRef<DeviceValue> args) {
      return emitHloSelect(b, op, lanes, args[0].low, args[1], args[2]);
    });
  }

  if (name == "stablehlo.clamp") {
    return runElementwise([&](Type elem, ArrayRef<DeviceValue> args) -> FailureOr<DeviceValue> {
      // Operand order: (min, operand, max)
      auto lo = emitHloBinary(b, op, lanes, "max", elem, args[1], args[0]);
      if (failed(lo))
        return failure();
      return emitHloBinary(b, op, lanes, "min", elem, *lo, args[2]);
    });
  }

  if (name == "stablehlo.fma") {
    return runElementwise([&](Type elem, ArrayRef<DeviceValue> args) {
      return emitHloFma(b, op, lanes, elem, args[0], args[1], args[2]);
    });
  }

  if (name == "stablehlo.reduce_precision") {
    int expBits = int(getIntAttr(op, "exponent_bits").value_or(8));
    int mantBits = int(getIntAttr(op, "mantissa_bits").value_or(23));
    return runElementwise([&](Type elem, ArrayRef<DeviceValue> args) {
      return emitHloReducePrecision(b, op, lanes, elem, args[0], expBits, mantBits);
    });
  }

  if (name == "stablehlo.real") {
    return runElementwise([&](Type, ArrayRef<DeviceValue> args) -> FailureOr<DeviceValue> { return args[0]; });
  }
  if (name == "stablehlo.imag") {
    return runElementwise([&](Type elem, ArrayRef<DeviceValue>) -> FailureOr<DeviceValue> {
      return emitZeroValue(b, loc, lanes, elem);
    });
  }

  // Unary math / bitwise
  StringRef unaryCode = llvm::StringSwitch<StringRef>(name)
                            .Case("stablehlo.negate", "neg")
                            .Case("stablehlo.abs", "abs")
                            .Case("stablehlo.not", "not")
                            .Case("stablehlo.count_leading_zeros", "clz")
                            .Case("stablehlo.popcnt", "popcnt")
                            .Case("stablehlo.sign", "sign")
                            .Case("stablehlo.is_finite", "is_finite")
                            .Case("stablehlo.sqrt", "sqrt")
                            .Case("stablehlo.rsqrt", "rsqrt")
                            .Case("stablehlo.cbrt", "cbrt")
                            .Case("stablehlo.exponential", "exp")
                            .Case("stablehlo.exponential_minus_one", "expm1")
                            .Case("stablehlo.log", "log")
                            .Case("stablehlo.log_plus_one", "log1p")
                            .Case("stablehlo.logistic", "logistic")
                            .Case("stablehlo.tanh", "tanh")
                            .Case("stablehlo.sine", "sin")
                            .Case("stablehlo.cosine", "cos")
                            .Case("stablehlo.tan", "tan")
                            .Case("stablehlo.floor", "floor")
                            .Case("stablehlo.ceil", "ceil")
                            .Case("stablehlo.round_nearest_even", "round_nearest_even")
                            .Case("stablehlo.round_nearest_afz", "round_nearest_afz")
                            .Default("");
  if (!unaryCode.empty()) {
    Type srcElem = getElementTypeOrSelf(inputs[0].logical);
    bool quantSrc = isa<quant::QuantizedType>(srcElem);
    return runElementwise([&](Type elem, ArrayRef<DeviceValue> args) {
      return emitHloUnary(b, op, lanes, unaryCode, quantSrc ? elem : srcElem, args[0]);
    });
  }

  // Binary math / bitwise
  StringRef binaryCode = llvm::StringSwitch<StringRef>(name)
                             .Case("stablehlo.add", "add")
                             .Case("stablehlo.subtract", "sub")
                             .Case("stablehlo.multiply", "mul")
                             .Case("stablehlo.divide", "div")
                             .Case("stablehlo.remainder", "rem")
                             .Case("stablehlo.maximum", "max")
                             .Case("stablehlo.minimum", "min")
                             .Case("stablehlo.power", "pow")
                             .Case("stablehlo.atan2", "atan2")
                             .Case("stablehlo.and", "and")
                             .Case("stablehlo.or", "or")
                             .Case("stablehlo.xor", "xor")
                             .Case("stablehlo.shift_left", "shl")
                             .Case("stablehlo.shift_right_logical", "lshr")
                             .Case("stablehlo.shift_right_arithmetic", "ashr")
                             .Default("");
  if (!binaryCode.empty()) {
    return runElementwise([&](Type elem, ArrayRef<DeviceValue> args) {
      return emitHloBinary(b, op, lanes, binaryCode, elem, args[0], args[1]);
    });
  }

  // Generators & data movement
  if (name == "stablehlo.iota" || name == "stablehlo.dynamic_iota") {
    int64_t dim = getIntAttr(op, "iota_dimension").value_or(0);
    return DeviceResults{emitIotaTensor(device, op, cast<RankedTensorType>(op->getResult(0).getType()), dim)};
  }

  if (name == "stablehlo.get_dimension_size") {
    int64_t dim = getIntAttr(op, "dimension").value_or(0);
    int64_t extent = cast<RankedTensorType>(inputs[0].logical).getDimSize(dim);
    return DeviceResults{makeScalarTensor(getElementTypeOrSelf(op->getResult(0).getType()), w.constant(int32_t(extent)))};
  }

  if (name == "stablehlo.reshape" || name == "stablehlo.dynamic_reshape") {
    DeviceTensor out = inputs[0];
    out.logical = op->getResult(0).getType();
    return DeviceResults{std::move(out)};
  }

  if (name == "stablehlo.broadcast_in_dim" || name == "stablehlo.dynamic_broadcast_in_dim") {
    auto inType = cast<RankedTensorType>(inputs[0].logical);
    auto outType = cast<RankedTensorType>(op->getResult(0).getType());
    auto bcastDims = getI64AttrList(op, "broadcast_dimensions");
    ArrayRef<int64_t> inShape = inType.getShape(), outShape = outType.getShape();
    auto inStrides = rowMajorStrides(inShape);
    return DeviceResults{readStaticReindexed(device, loc, outType, inputs[0], tensorCapacity(outType), [&](int64_t dst) {
      auto oc = unflattenIndex(dst, outShape);
      int64_t srcOff = 0;
      for (size_t i = 0; i < bcastDims.size(); ++i) {
        int64_t c = (inShape[i] == 1) ? 0 : oc[bcastDims[i]];
        srcOff += c * inStrides[i];
      }
      return srcOff;
    })};
  }

  if (name == "stablehlo.transpose") {
    auto inType = cast<RankedTensorType>(inputs[0].logical);
    auto outType = cast<RankedTensorType>(op->getResult(0).getType());
    auto perm = getI64AttrList(op, "permutation");
    ArrayRef<int64_t> inShape = inType.getShape(), outShape = outType.getShape();
    auto inStrides = rowMajorStrides(inShape);
    return DeviceResults{readStaticReindexed(device, loc, outType, inputs[0], tensorCapacity(outType), [&](int64_t dst) {
      auto oc = unflattenIndex(dst, outShape);
      int64_t srcOff = 0;
      for (size_t od = 0; od < perm.size(); ++od)
        srcOff += oc[od] * inStrides[perm[od]];
      return srcOff;
    })};
  }

  if (name == "stablehlo.reverse") {
    auto outType = cast<RankedTensorType>(op->getResult(0).getType());
    auto dims = getI64AttrList(op, "dimensions");
    ArrayRef<int64_t> shape = outType.getShape();
    auto strides = rowMajorStrides(shape);
    return DeviceResults{readStaticReindexed(device, loc, outType, inputs[0], tensorCapacity(outType), [&](int64_t dst) {
      auto oc = unflattenIndex(dst, shape);
      for (int64_t d : dims)
        oc[d] = shape[d] - 1 - oc[d];
      return flattenCoords(oc, strides);
    })};
  }

  if (name == "stablehlo.slice") {
    auto inType = cast<RankedTensorType>(inputs[0].logical);
    auto outType = cast<RankedTensorType>(op->getResult(0).getType());
    auto starts = getI64AttrList(op, "start_indices");
    auto stridesAttr = getI64AttrList(op, "strides");
    auto inStrides = rowMajorStrides(inType.getShape());
    ArrayRef<int64_t> outShape = outType.getShape();
    return DeviceResults{readStaticReindexed(device, loc, outType, inputs[0], tensorCapacity(outType), [&](int64_t dst) {
      auto oc = unflattenIndex(dst, outShape);
      int64_t srcOff = 0;
      for (size_t d = 0; d < outShape.size(); ++d)
        srcOff += (starts[d] + oc[d] * stridesAttr[d]) * inStrides[d];
      return srcOff;
    })};
  }

  if (name == "stablehlo.concatenate") {
    auto outType = cast<RankedTensorType>(op->getResult(0).getType());
    int64_t dim = getIntAttr(op, "dimension").value_or(0);
    ArrayRef<int64_t> outShape = outType.getShape();
    int64_t outCap = tensorCapacity(outType);
    DeviceTensor out;
    out.logical = outType;
    out.capacity = outCap;
    SmallVector<int64_t> prefixEnd;
    int64_t cur = 0;
    for (const DeviceTensor &in : inputs) {
      cur += cast<RankedTensorType>(in.logical).getDimSize(dim);
      prefixEnd.push_back(cur);
    }
    for (int64_t start = 0; start < outCap; start += lanes) {
      int64_t end = std::min(outCap, start + lanes);
      SmallVector<std::pair<int64_t, int64_t>> refs;
      for (int64_t oi = start; oi < end; ++oi) {
        auto c = unflattenIndex(oi, outShape);
        int64_t coord = c[dim];
        size_t slot = 0;
        int64_t base = 0;
        while (slot + 1 < inputs.size() && coord >= prefixEnd[slot]) {
          base = prefixEnd[slot];
          ++slot;
        }
        c[dim] = coord - base;
        auto inStrides = rowMajorStrides(cast<RankedTensorType>(inputs[slot].logical).getShape());
        refs.emplace_back(int64_t(slot), flattenCoords(c, inStrides));
      }
      out.append(device.assemble(loc, inputs, refs));
    }
    return DeviceResults{std::move(out)};
  }

  if (name == "stablehlo.pad") {
    auto edgeLow = getI64AttrList(op, "edge_padding_low");
    auto edgeHigh = getI64AttrList(op, "edge_padding_high");
    auto interior = getI64AttrList(op, "interior_padding");
    auto res = lowerPad(device, op, inputs[0], inputs[1], cast<RankedTensorType>(op->getResult(0).getType()), edgeLow,
                        edgeHigh, interior);
    if (failed(res))
      return failure();
    return DeviceResults{std::move(*res)};
  }

  if (name == "stablehlo.dynamic_pad") {
    auto res = lowerDynamicPad(device, op, inputs, cast<RankedTensorType>(op->getResult(0).getType()));
    if (failed(res))
      return failure();
    return DeviceResults{std::move(*res)};
  }

  if (name == "stablehlo.dynamic_slice") {
    auto res = lowerDynamicSlice(device, op, inputs, cast<RankedTensorType>(op->getResult(0).getType()));
    if (failed(res))
      return failure();
    return DeviceResults{std::move(*res)};
  }

  if (name == "stablehlo.dynamic_update_slice") {
    auto res = lowerDynamicUpdateSlice(device, op, inputs, cast<RankedTensorType>(op->getResult(0).getType()));
    if (failed(res))
      return failure();
    return DeviceResults{std::move(*res)};
  }

  if (name == "stablehlo.gather" || name == "stablehlo.dynamic_gather") {
    auto res = lowerGather(device, op, inputs, cast<RankedTensorType>(op->getResult(0).getType()),
                           name == "stablehlo.dynamic_gather");
    if (failed(res))
      return failure();
    return DeviceResults{std::move(*res)};
  }

  return stableHloRegionOrMath(op, inputs);
}

} // namespace tspc::ir
