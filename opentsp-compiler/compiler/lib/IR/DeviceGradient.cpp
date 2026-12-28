#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceWords.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <cmath>
#include <cstring>

using namespace mlir;
namespace tspc::ir {
namespace {

bool isSupportedFloat(Type t) { return t.isF16() || t.isBF16() || t.isF32() || t.isF64(); }

DeviceValue constF64(DeviceWords &words, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return words.integer(int64_t(bits));
}

// Compute binary64 square root for nonnegative finite inputs using exponent
// normalization into [1, 4), an f32 seed, and three Newton-Raphson updates.
DeviceValue sqrtF64(OpBuilder &b, Location loc, int64_t lanes, DeviceWords &words, DeviceFloat &fp, DeviceDouble &dp,
                    DeviceValue x) {
  DeviceValue zero64 = words.integer(0);
  DeviceValue one64 = constF64(words, 1.0);
  DeviceValue half64 = constF64(words, 0.5);
  Value isZero = dp.scalar(nullptr, "eq", {x, zero64})->low;
  DeviceValue safeX = words.select(words.mask(isZero), one64, x);

  Value magHigh = arith::AndIOp::create(b, loc, safeX.high, words.constant(INT32_MAX));
  Value biased = words.right(magHigh, 20);
  Value odd = arith::AndIOp::create(b, loc, arith::AddIOp::create(b, loc, biased, words.constant(1)), words.constant(1));
  Value mExp = arith::MulIOp::create(b, loc, arith::AddIOp::create(b, loc, words.constant(1023), odd),
                                     words.constant(1 << 20));
  Value frac = arith::AndIOp::create(b, loc, magHigh, words.constant(0x000fffff));
  DeviceValue m(safeX.low, arith::AddIOp::create(b, loc, frac, mExp));

  DeviceValue s = dp.extend(fp.sqrt(dp.narrow(m)));
  Value kBiased = words.right(
      arith::SubIOp::create(b, loc, arith::AddIOp::create(b, loc, biased, words.constant(1023)), odd), 1);
  Value kOffset = arith::MulIOp::create(
      b, loc, arith::SubIOp::create(b, loc, kBiased, words.constant(1023)), words.constant(1 << 20));
  DeviceValue y(s.low, arith::AddIOp::create(b, loc, s.high, kOffset));

  for (int iter = 0; iter < 3; ++iter) {
    DeviceValue q = dp.product(safeX, y, /*divide=*/true);
    y = dp.product(half64, dp.add(y, q));
  }
  return words.select(words.mask(isZero), zero64, y);
}

struct GradOps {
  OpBuilder &b;
  Location loc;
  bool is64;
  VectorType fpVec, f16Vec;
  DeviceWords words;
  DeviceFloat fp;
  DeviceDouble dp;

  GradOps(OpBuilder &b, Location loc, int64_t lanes, bool is64)
      : b(b), loc(loc), is64(is64), fpVec(VectorType::get({lanes}, b.getF32Type())),
        f16Vec(VectorType::get({lanes}, b.getF16Type())), words(b, loc, lanes), fp(b, loc, lanes), dp(b, loc, lanes) {}

  DeviceValue constant(double v) {
    return is64 ? constF64(words, v) : DeviceValue(fp.constant(float(v)));
  }

  DeviceValue add(DeviceValue x, DeviceValue y) {
    return is64 ? dp.add(x, y) : DeviceValue(arith::AddFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue sub(DeviceValue x, DeviceValue y) {
    return is64 ? dp.add(x, y, /*subtract=*/true) : DeviceValue(arith::SubFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue mul(DeviceValue x, DeviceValue y) {
    return is64 ? dp.product(x, y) : DeviceValue(arith::MulFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue div(DeviceValue x, DeviceValue y) {
    return is64 ? dp.product(x, y, /*divide=*/true) : DeviceValue(fp.divide(x.low, y.low));
  }
  DeviceValue sqrt(DeviceValue x, int64_t lanes) {
    return is64 ? sqrtF64(b, loc, lanes, words, fp, dp, x) : DeviceValue(fp.sqrt(x.low));
  }

  DeviceValue toCompute(DeviceValue raw, Type srcElem) {
    if (srcElem.isF64())
      return is64 ? raw : DeviceValue(dp.narrow(raw));
    Value f32Val = srcElem.isF32()   ? raw.low
                   : srcElem.isF16() ? Value(arith::ExtFOp::create(b, loc, Type(fpVec), raw.low))
                                     : fp.unpackBFloat(raw.low);
    return is64 ? dp.extend(f32Val) : DeviceValue(f32Val);
  }

  DeviceValue roundTo(Type elem, DeviceValue v) {
    if (is64 || elem.isF32() || elem.isF64())
      return v;
    if (elem.isF16()) {
      Value half = arith::TruncFOp::create(b, loc, f16Vec, v.low);
      return DeviceValue(arith::ExtFOp::create(b, loc, fpVec, half));
    }
    return DeviceValue(fp.unpackBFloat(fp.packBFloat(v.low)));
  }

  DeviceValue packTo(DeviceValue v, Type dstElem) {
    if (dstElem.isF64())
      return is64 ? v : dp.extend(v.low);
    bool narrowOdd = dstElem.isF16() || dstElem.isBF16();
    Value f32Val = is64 ? dp.narrow(v, narrowOdd) : v.low;
    if (dstElem.isF32())
      return DeviceValue(f32Val);
    if (dstElem.isF16())
      return DeviceValue(arith::TruncFOp::create(b, loc, f16Vec, f32Val));
    return DeviceValue(fp.packBFloat(f32Val));
  }
};

} // namespace

/// Lower preview training optimizer updates (Adam, Adagrad, Momentum) over
/// variadic parameter groups with runtime scalar step bias/decay control.
Lowered DeviceBlock::gradient(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto code = singleStep(op);
  bool isAdam = code == "moment_pair", isAdagrad = code == "gradient_square",
       isMomentum = code == "accumulate_velocity";
  if (!isAdam && !isAdagrad && !isMomentum)
    return op->emitOpError("missing gradient strategy for ") << code;

  size_t groups = isAdam ? 4 : 3;
  if (inputs.size() < 2 + groups || (inputs.size() - 2) % groups != 0)
    return op->emitOpError("invalid optimizer group signature");
  size_t count = (inputs.size() - 2) / groups;
  if (op->getNumResults() != (groups - 1) * count)
    return op->emitOpError("invalid optimizer result count");

  const DeviceTensor &rT = inputs[0], &tT = inputs[1];
  auto rType = dyn_cast<RankedTensorType>(rT.logical);
  auto tType = dyn_cast<RankedTensorType>(tT.logical);
  if (!rType || !rType.hasStaticShape() || rT.capacity != 1 || !isSupportedFloat(rType.getElementType()) ||
      !tType || !tType.hasStaticShape() || tT.capacity != 1 ||
      (!tType.getElementType().isInteger(32) && !tType.getElementType().isInteger(64)))
    return op->emitOpError("invalid optimizer scalar rate or step type");

  DeviceParameters p(op);
  float alpha = p.floating("alpha", 0.9f);
  float beta = p.floating("beta", 0.999f);
  float normCoeff = p.floating("norm_coefficient", 0.0f);
  float postCoeff = p.floating("norm_coefficient_post", 0.0f);
  float epsilon = p.floating("epsilon", 1e-6f);
  float decayFactor = p.floating("decay_factor", 0.0f);
  StringRef mode = p.text("mode", "standard");
  if (isMomentum && mode != "standard" && mode != "nesterov")
    return op->emitOpError("unsupported Momentum mode ") << mode;
  bool nesterov = mode == "nesterov";
  if (isAdam && (alpha < 0.0f || alpha >= 1.0f || beta < 0.0f || beta >= 1.0f))
    return op->emitOpError("invalid Adam smoothing factor");

  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  DeviceDouble dp(b, loc, lanes);
  VectorType fpVec = VectorType::get({lanes}, b.getF32Type());

  auto rElem = rType.getElementType();
  DeviceValue rawR = rT.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
  Value r32 = rElem.isF64()   ? dp.narrow(rawR)
              : rElem.isF32() ? rawR.low
              : rElem.isF16() ? Value(arith::ExtFOp::create(b, loc, Type(fpVec), rawR.low))
                              : fp.unpackBFloat(rawR.low);
  DeviceValue r64 = rElem.isF64() ? rawR : dp.extend(r32);

  DeviceValue stepVec = tT.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
  if (!stepVec.high) {
    Value neg = words.mask(words.less(stepVec.low, words.constant(0)));
    stepVec.high = arith::SelectOp::create(b, loc, neg, words.constant(-1), words.constant(0));
  }
  Value stepPos = words.less(words.integer(0), stepVec);
  auto step64OrErr = words.convert(op, b.getI64Type(), b.getF64Type(), stepVec);
  if (failed(step64OrErr))
    return failure();
  DeviceValue step64 = *step64OrErr;
  DeviceValue one64 = constF64(words, 1.0), zero64 = words.integer(0);

  // Evaluate runtime-step-dependent rate adjustments in binary64.
  DeviceValue rate64 = r64;
  if (isAdagrad) {
    DeviceValue denom = dp.add(one64, dp.product(step64, constF64(words, double(decayFactor))));
    rate64 = dp.product(r64, denom, /*divide=*/true);
  } else if (isAdam) {
    DeviceValue safeStep64 = words.select(words.mask(stepPos), step64, one64);
    auto powScalar = [&](double base) -> DeviceValue {
      if (base == 0.0)
        return zero64;
      return dp.exp(dp.product(safeStep64, constF64(words, std::log(base))));
    };
    DeviceValue oneMinusA = dp.add(one64, powScalar(double(alpha)), /*subtract=*/true);
    DeviceValue oneMinusB = dp.add(one64, powScalar(double(beta)), /*subtract=*/true);
    DeviceValue sqrtB = sqrtF64(b, loc, lanes, words, fp, dp, oneMinusB);
    DeviceValue safeDenom = words.select(words.mask(stepPos), oneMinusA, one64);
    DeviceValue corrRate = dp.product(dp.product(r64, sqrtB), safeDenom, /*divide=*/true);
    rate64 = words.select(words.mask(stepPos), corrRate, r64);
  }

  DeviceResults outputs((groups - 1) * count);
  for (size_t j = 0; j < count; ++j) {
    SmallVector<RankedTensorType, 4> inTypes;
    for (size_t k = 0; k < groups; ++k) {
      auto t = dyn_cast<RankedTensorType>(inputs[2 + j + k * count].logical);
      if (!t || !t.hasStaticShape() || !isSupportedFloat(t.getElementType()))
        return op->emitOpError("unresolved or unsupported optimizer parameter type");
      inTypes.push_back(t);
    }
    ArrayRef<int64_t> paramShape = inTypes[0].getShape();
    for (size_t k = 1; k < groups; ++k) {
      if (inTypes[k].getShape() != paramShape)
        return op->emitOpError("optimizer group shape mismatch");
    }

    SmallVector<RankedTensorType, 3> outTypes;
    for (size_t k = 0; k < groups - 1; ++k) {
      Value res = op->getResult(j + k * count);
      auto outShape = shapes[index.ids.at(res)];
      auto outT = dyn_cast<RankedTensorType>(outShape.type);
      Type expectedElem = inTypes[k ? k + 1 : 0].getElementType();
      if (!outT || !outT.hasStaticShape() || outT.getShape() != paramShape || outT.getElementType() != expectedElem)
        return op->emitOpError("optimizer group output type mismatch");
      outTypes.push_back(outT);
      outputs[j + k * count].logical = outT;
      outputs[j + k * count].capacity = outShape.capacity;
    }

    int64_t cap = outputs[j].capacity;
    if (cap == 0)
      continue;

    bool groupIs64 = rElem.isF64() || llvm::any_of(inTypes, [](RankedTensorType t) { return t.getElementType().isF64(); });
    GradOps math(b, loc, lanes, groupIs64);
    DeviceValue rateVal = groupIs64 ? rate64 : DeviceValue(dp.narrow(rate64));
    DeviceValue alphaVal = math.constant(double(alpha));
    DeviceValue oneMinusAlpha = math.constant(1.0 - double(alpha));
    DeviceValue betaVal = math.constant(double(beta));
    DeviceValue oneMinusBeta = math.constant(1.0 - double(beta));
    DeviceValue normVal = math.constant(double(normCoeff));
    DeviceValue oneMinusPost = math.constant(1.0 - double(postCoeff));
    DeviceValue epsVal = math.constant(double(epsilon));
    DeviceValue momGradCoeff = isMomentum ? math.constant(double(beta)) : DeviceValue();
    DeviceValue momOne = math.constant(1.0);
    if (isMomentum) {
      Value cond = words.mask(stepPos);
      momGradCoeff = groupIs64 ? words.select(cond, momGradCoeff, momOne)
                               : DeviceValue(arith::SelectOp::create(b, loc, cond, momGradCoeff.low, momOne.low));
    }

    const DeviceTensor &xT = inputs[2 + j];
    const DeviceTensor &gT = inputs[2 + j + count];
    const DeviceTensor &vT = inputs[2 + j + 2 * count];
    const DeviceTensor *hT = isAdam ? &inputs[2 + j + 3 * count] : nullptr;

    Type xElem = inTypes[0].getElementType(), gElem = inTypes[1].getElementType(), vElem = inTypes[2].getElementType(),
         hElem = isAdam ? inTypes[3].getElementType() : Type();

    int64_t windows = xT.low.size();
    for (int64_t w = 0; w < windows; ++w) {
      DeviceValue val = math.toCompute(xT.at(w), xElem);
      DeviceValue gVal = math.toCompute(gT.at(w), gElem);
      DeviceValue vVal = math.toCompute(vT.at(w), vElem);
      DeviceValue grad = normCoeff == 0.0f ? gVal : math.add(gVal, math.mul(normVal, val));

      DeviceValue xOut, firstOut, secondOut;
      if (isAdam) {
        DeviceValue hVal = math.toCompute(hT->at(w), hElem);
        DeviceValue firstRaw = math.add(math.mul(alphaVal, vVal), math.mul(oneMinusAlpha, grad));
        firstOut = math.roundTo(vElem, firstRaw);
        DeviceValue gradSq = math.mul(grad, grad);
        DeviceValue secondRaw = math.add(math.mul(betaVal, hVal), math.mul(oneMinusBeta, gradSq));
        secondOut = math.roundTo(hElem, secondRaw);
        DeviceValue denom = math.add(math.sqrt(secondOut, lanes), epsVal);
        DeviceValue stepUpdate = math.mul(rateVal, math.div(firstOut, denom));
        xOut = math.sub(val, stepUpdate);
        if (postCoeff != 0.0f)
          xOut = math.mul(oneMinusPost, xOut);
      } else if (isAdagrad) {
        DeviceValue firstRaw = math.add(vVal, math.mul(grad, grad));
        firstOut = math.roundTo(vElem, firstRaw);
        DeviceValue denom = math.add(math.sqrt(firstOut, lanes), epsVal);
        xOut = math.sub(val, math.mul(rateVal, math.div(grad, denom)));
      } else {
        DeviceValue firstRaw = math.add(math.mul(alphaVal, vVal), math.mul(momGradCoeff, grad));
        firstOut = math.roundTo(vElem, firstRaw);
        DeviceValue eff = nesterov ? math.add(grad, math.mul(alphaVal, firstOut)) : firstOut;
        xOut = math.sub(val, math.mul(rateVal, eff));
      }

      outputs[j].append(math.packTo(xOut, outTypes[0].getElementType()));
      outputs[j + count].append(math.packTo(firstOut, outTypes[1].getElementType()));
      if (isAdam)
        outputs[j + 2 * count].append(math.packTo(secondOut, outTypes[2].getElementType()));
    }
  }
  return outputs;
}
} // namespace tspc::ir
