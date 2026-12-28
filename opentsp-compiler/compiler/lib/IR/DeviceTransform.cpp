#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceWords.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include <cmath>
#include <cstring>

using namespace mlir;
namespace tspc::ir {
namespace {

bool isFloatSupported(Type t) { return t.isF16() || t.isBF16() || t.isF32() || t.isF64(); }

bool isValidIntType(Type t) { return t.isInteger(32) || t.isInteger(64); }

struct FloatOps {
  OpBuilder &b;
  Location loc;
  int64_t lanes;
  bool is64;
  VectorType fpVec, f16Vec, i32Vec;
  DeviceWords words;
  DeviceFloat fp;
  DeviceDouble dp;

  FloatOps(OpBuilder &b, Location loc, int64_t lanes, bool is64)
      : b(b), loc(loc), lanes(lanes), is64(is64), fpVec(VectorType::get({lanes}, b.getF32Type())),
        f16Vec(VectorType::get({lanes}, b.getF16Type())), i32Vec(VectorType::get({lanes}, b.getI32Type())),
        words(b, loc, lanes), fp(b, loc, lanes), dp(b, loc, lanes) {}

  DeviceValue zero() { return is64 ? words.integer(0) : DeviceValue(fp.constant(0.0f)); }

  DeviceValue constantRaw(double v) {
    if (is64) {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      return words.integer(int64_t(bits));
    }
    return DeviceValue(fp.constant(float(v)));
  }

  DeviceValue constantPerLane(ArrayRef<double> vals) {
    if (is64) {
      SmallVector<int32_t> lo(lanes, 0), hi(lanes, 0);
      for (size_t i = 0; i < vals.size(); ++i) {
        uint64_t bits = 0;
        std::memcpy(&bits, &vals[i], sizeof(bits));
        lo[i] = int32_t(bits);
        hi[i] = int32_t(bits >> 32);
      }
      Value vLo = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(lo)));
      Value vHi = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(hi)));
      return {vLo, vHi};
    }
    SmallVector<float> fvals(lanes, 0.0f);
    for (size_t i = 0; i < vals.size(); ++i)
      fvals[i] = float(vals[i]);
    return DeviceValue(arith::ConstantOp::create(b, loc, DenseElementsAttr::get(fpVec, ArrayRef<float>(fvals))));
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
  DeviceValue neg(DeviceValue x) {
    return is64 ? *dp.scalar(nullptr, "neg", {x}) : DeviceValue(arith::NegFOp::create(b, loc, x.low));
  }

  Value andPred(Value a, Value c) { return arith::AndIOp::create(b, loc, a, c); }
  Value orPred(Value a, Value c) { return arith::SelectOp::create(b, loc, words.mask(a), words.constant(1), c); }
  Value notPred(Value a) { return arith::SelectOp::create(b, loc, words.mask(a), words.constant(0), words.constant(1)); }

  DeviceValue select(Value cond, DeviceValue x, DeviceValue y) {
    return is64 ? words.select(cond, x, y) : DeviceValue(arith::SelectOp::create(b, loc, cond, x.low, y.low));
  }

  DeviceValue selectPred(Value pred, DeviceValue x, DeviceValue y) {
    return select(words.mask(pred), x, y);
  }

  DeviceValue selectPacked(Value pred, DeviceValue x, DeviceValue y) {
    Value cond = words.mask(pred);
    return x.high ? words.select(cond, x, y) : DeviceValue(arith::SelectOp::create(b, loc, cond, x.low, y.low));
  }

  DeviceValue toCompute(DeviceValue raw, Type srcElem) {
    if (srcElem.isF64())
      return is64 ? raw : DeviceValue(dp.narrow(raw));
    Value f32Val = srcElem.isF32()   ? raw.low
                   : srcElem.isF16() ? Value(arith::ExtFOp::create(b, loc, fpVec, raw.low))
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

DeviceValue loadScalarI64Splat(OpBuilder &b, Location loc, DeviceWords &words, DeviceLanes &moves,
                               const DeviceTensor &src, int64_t lanes) {
  DeviceValue raw = src.read(moves, loc, SmallVector<int64_t>(lanes, 0));
  if (!raw.high) {
    Value neg = words.mask(words.less(raw.low, words.constant(0)));
    raw.high = arith::SelectOp::create(b, loc, neg, words.constant(-1), words.constant(0));
  }
  return raw;
}

DeviceTensor assembleMatrix(DeviceEmitter &device, Location loc, int64_t lanes, ArrayRef<DeviceTensor> columns,
                            int64_t totalElems, Type logicalType,
                            llvm::function_ref<std::pair<int64_t, int64_t>(int64_t)> mapFn) {
  DeviceTensor out;
  out.logical = logicalType;
  out.capacity = totalElems;
  for (int64_t first = 0; first < totalElems; first += lanes) {
    SmallVector<std::pair<int64_t, int64_t>> refs;
    int64_t end = std::min(first + lanes, totalElems);
    for (int64_t i = first; i < end; ++i)
      refs.push_back(mapFn(i));
    out.append(device.assemble(loc, columns, refs));
  }
  return out;
}

int64_t productOf(ArrayRef<int64_t> dims) {
  int64_t n = 1;
  for (int64_t d : dims)
    n *= d;
  return n;
}

Lowered lowerDft(DeviceEmitter &device, OpBuilder &b, const GraphIndex &index, MutableArrayRef<DeviceShape> shapes,
                 Operation *op, ArrayRef<DeviceTensor> inputs) {
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceParameters p(op, inputs);
  int64_t xSlot = p.slot(0), lenSlot = p.slot(1), axisSlot = p.slot(2);
  if (xSlot < 0 || op->getNumResults() != 1)
    return op->emitOpError("invalid DFT signature");

  const DeviceTensor &xT = inputs[xSlot];
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto outType = dyn_cast<RankedTensorType>(shapes[index.ids.at(op->getResult(0))].type);
  if (!xType || !xType.hasStaticShape() || !outType || !outType.hasStaticShape())
    return op->emitOpError("unresolved DFT shape");
  Type elem = xType.getElementType();
  auto xDims = xType.getShape(), outDims = outType.getShape();
  int64_t R = xDims.size();
  if (!isFloatSupported(elem) || outType.getElementType() != elem || R < 2 || outDims.size() != size_t(R) ||
      (xDims.back() != 1 && xDims.back() != 2))
    return op->emitOpError("invalid DFT operand or output type");

  bool inverse = p.integer("inverse", 0) != 0;
  bool onesided = p.integer("onesided", 0) != 0;
  bool real = inverse && onesided;
  int64_t outComp = real ? 1 : 2;
  if (outDims.back() != outComp)
    return op->emitOpError("invalid DFT output component dimension");
  int64_t xComp = xDims.back();

  bool runtimeAxis = false;
  int64_t fixedAxis = p.integer("axis", -2);
  if (axisSlot >= 0) {
    auto at = dyn_cast<RankedTensorType>(inputs[axisSlot].logical);
    if (!at || !at.hasStaticShape() || !isValidIntType(at.getElementType()) || inputs[axisSlot].capacity != 1)
      return op->emitOpError("invalid DFT axis scalar");
    auto constAxes = p.integers(2);
    if (succeeded(constAxes))
      fixedAxis = (*constAxes)[0];
    else
      runtimeAxis = true;
  }

  bool runtimeLen = false;
  int64_t constLenVal = -1;
  if (lenSlot >= 0) {
    auto lt = dyn_cast<RankedTensorType>(inputs[lenSlot].logical);
    if (!lt || !lt.hasStaticShape() || !isValidIntType(lt.getElementType()) || inputs[lenSlot].capacity != 1)
      return op->emitOpError("invalid DFT length scalar");
    auto constLens = p.integers(1);
    if (succeeded(constLens))
      constLenVal = (*constLens)[0];
    else
      runtimeLen = true;
  }

  struct DftCandidate {
    int64_t axis, length;
  };
  SmallVector<DftCandidate> candidates;
  int64_t axisLo = 0, axisHi = R - 2;
  if (!runtimeAxis) {
    if (fixedAxis < 0)
      fixedAxis += R;
    if (fixedAxis < 0 || fixedAxis >= R - 1)
      return op->emitOpError("DFT axis out of range or targets component axis");
    axisLo = axisHi = fixedAxis;
  }
  for (int64_t k = axisLo; k <= axisHi; ++k) {
    bool sameOtherDims = true;
    for (int64_t m = 0; m < R - 1; ++m)
      if (m != k && xDims[m] != outDims[m])
        sameOtherDims = false;
    if (!sameOtherDims)
      continue;
    int64_t bins = outDims[k];
    if (bins <= 0)
      continue;
    SmallVector<int64_t, 2> lengths;
    if (real || !onesided) {
      if (lenSlot < 0)
        lengths.push_back(real ? 2 * (xDims[k] - 1) : xDims[k]);
      else if (!runtimeLen)
        lengths.push_back(constLenVal);
      else
        lengths.push_back(bins);
    } else {
      if (lenSlot < 0) {
        lengths.push_back(xDims[k]);
      } else if (!runtimeLen) {
        lengths.push_back(constLenVal);
      } else {
        if (2 * (bins - 1) > 0)
          lengths.push_back(2 * (bins - 1));
        lengths.push_back(2 * (bins - 1) + 1);
      }
    }
    for (int64_t L : lengths) {
      if (L <= 0)
        continue;
      int64_t expectedBins = (onesided && !inverse) ? (L / 2 + 1) : L;
      if (expectedBins == bins)
        candidates.push_back({k, L});
    }
  }
  if (candidates.empty())
    return op->emitOpError("no compatible DFT axis and transform length for output shape");

  FloatOps math(b, loc, lanes, elem.isF64());
  DeviceWords &words = math.words;
  bool hasRuntime = runtimeAxis || runtimeLen;

  SmallVector<Value> candMatch;
  if (hasRuntime) {
    DeviceValue normAxis, lenVec;
    if (runtimeAxis) {
      DeviceValue rawAx = loadScalarI64Splat(b, loc, words, device.moves, inputs[axisSlot], lanes);
      Value isNeg = words.less(rawAx, words.integer(0));
      normAxis = words.select(words.mask(isNeg), words.plus(rawAx, words.integer(R)), rawAx);
    }
    if (runtimeLen)
      lenVec = loadScalarI64Splat(b, loc, words, device.moves, inputs[lenSlot], lanes);

    Value anyMatch = words.constant(0);
    for (const auto &cand : candidates) {
      Value pred = words.constant(1);
      if (runtimeAxis)
        pred = math.andPred(pred, words.equal(normAxis, words.integer(cand.axis)));
      if (runtimeLen)
        pred = math.andPred(pred, words.equal(lenVec, words.integer(cand.length)));
      candMatch.push_back(pred);
      anyMatch = math.orPred(anyMatch, pred);
    }
    device.status.include(b, loc, math.notPred(anyMatch), 1, 2);
  }

  int64_t totalBins = productOf(outDims.drop_back());
  if (totalBins == 0)
    return DeviceResults{DeviceTensor{outType, 0}};

  constexpr double twoPi = 6.283185307179586476925286766559;
  DeviceTensor outRe, outIm;
  outRe.logical = RankedTensorType::get(outDims.drop_back(), elem);
  outRe.capacity = totalBins;
  if (!real) {
    outIm.logical = outRe.logical;
    outIm.capacity = totalBins;
  }

  for (int64_t base = 0; base < totalBins; base += lanes) {
    int64_t n = std::min(lanes, totalBins - base);
    DeviceValue finalRe, finalIm;
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
      int64_t k = candidates[ci].axis, L = candidates[ci].length;
      int64_t innerStride = productOf(outDims.slice(k + 1, R - 2 - k));
      int64_t bins = outDims[k];
      int64_t xInner = productOf(xDims.slice(k + 1, R - 2 - k));
      int64_t xAxisStride = xDims[k] * xInner;

      SmallVector<int64_t> binIdx(n), outerBase(n);
      for (int64_t l = 0; l < n; ++l) {
        int64_t pFlat = base + l;
        int64_t rem = pFlat % innerStride;
        int64_t tmp = pFlat / innerStride;
        binIdx[l] = tmp % bins;
        int64_t outer = tmp / bins;
        outerBase[l] = outer * xAxisStride + rem;
      }

      DeviceValue sumRe = math.zero(), sumIm = math.zero();
      double angleSign = inverse ? twoPi : -twoPi;
      if (!onesided && xComp == 2) {
        SmallVector<DeviceValue> curRe(L, math.zero()), curIm(L, math.zero());
        for (int64_t t = 0; t < std::min(xDims[k], L); ++t) {
          SmallVector<int64_t> reOff(n), imOff(n);
          for (int64_t l = 0; l < n; ++l) {
            int64_t baseEl = (outerBase[l] + t * xInner) * xComp;
            reOff[l] = baseEl;
            imOff[l] = baseEl + 1;
          }
          curRe[t] = math.toCompute(xT.read(device.moves, loc, reOff), elem);
          curIm[t] = math.toCompute(xT.read(device.moves, loc, imOff), elem);
        }

        int64_t curN = L;
        SmallVector<int64_t> curBin(binIdx.begin(), binIdx.end());
        while (curN % 2 == 0) {
          int64_t half = curN / 2;
          double angle = angleSign / double(curN);
          SmallVector<bool> isOdd(lanes, false);
          bool anyOdd = false, allOdd = true;
          for (int64_t l = 0; l < n; ++l) {
            bool odd = (curBin[l] % 2 != 0);
            isOdd[l] = odd;
            anyOdd |= odd;
            allOdd &= odd;
          }
          Value oddMask = (anyOdd && !allOdd)
                              ? Value(arith::ConstantOp::create(
                                    b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()), isOdd)))
                              : Value();

          SmallVector<DeviceValue> nextRe(half), nextIm(half);
          for (int64_t j = 0; j < half; ++j) {
            DeviceValue sRe = math.roundTo(elem, math.add(curRe[j], curRe[j + half]));
            DeviceValue sIm = math.roundTo(elem, math.add(curIm[j], curIm[j + half]));
            DeviceValue rotRe = sRe, rotIm = sIm;
            if (anyOdd) {
              DeviceValue dRe = math.roundTo(elem, math.sub(curRe[j], curRe[j + half]));
              DeviceValue dIm = math.roundTo(elem, math.sub(curIm[j], curIm[j + half]));
              DeviceValue cRoot = math.constantRaw(math.is64 ? std::cos(j * angle) : double(float(std::cos(j * angle))));
              DeviceValue sRoot = math.constantRaw(math.is64 ? std::sin(j * angle) : double(float(std::sin(j * angle))));
              rotRe = math.roundTo(elem, math.sub(math.mul(dRe, cRoot), math.mul(dIm, sRoot)));
              rotIm = math.roundTo(elem, math.add(math.mul(dRe, sRoot), math.mul(dIm, cRoot)));
            }
            nextRe[j] = allOdd ? rotRe : !anyOdd ? sRe : math.select(oddMask, rotRe, sRe);
            nextIm[j] = allOdd ? rotIm : !anyOdd ? sIm : math.select(oddMask, rotIm, sIm);
          }
          curRe = std::move(nextRe);
          curIm = std::move(nextIm);
          curN = half;
          for (int64_t l = 0; l < n; ++l)
            curBin[l] /= 2;
        }

        DeviceValue evenRe = curRe[0], evenIm = curIm[0], oddRe = math.zero(), oddIm = math.zero();
        double baseAngle = angleSign / double(curN);
        for (int64_t j = 1; j <= curN / 2; ++j) {
          SmallVector<double> cosVals(n), sinVals(n);
          for (int64_t l = 0; l < n; ++l) {
            double phase = baseAngle * double(j) * double(curBin[l]);
            cosVals[l] = math.is64 ? std::cos(phase) : double(float(std::cos(phase)));
            sinVals[l] = math.is64 ? std::sin(phase) : double(float(std::sin(phase)));
          }
          DeviceValue cVec = math.constantPerLane(cosVals), sVec = math.constantPerLane(sinVals);
          DeviceValue pRe = math.roundTo(elem, math.add(curRe[j], curRe[curN - j]));
          DeviceValue pIm = math.roundTo(elem, math.add(curIm[j], curIm[curN - j]));
          DeviceValue mRe = math.roundTo(elem, math.sub(curRe[j], curRe[curN - j]));
          DeviceValue mIm = math.roundTo(elem, math.sub(curIm[j], curIm[curN - j]));
          evenRe = math.roundTo(elem, math.add(evenRe, math.mul(pRe, cVec)));
          evenIm = math.roundTo(elem, math.add(evenIm, math.mul(pIm, cVec)));
          oddRe = math.roundTo(elem, math.add(oddRe, math.mul(mRe, sVec)));
          oddIm = math.roundTo(elem, math.add(oddIm, math.mul(mIm, sVec)));
        }
        sumRe = math.roundTo(elem, math.sub(evenRe, oddIm));
        sumIm = math.roundTo(elem, math.add(evenIm, oddRe));
        if (inverse) {
          DeviceValue invScale = math.constantRaw(math.is64 ? (1.0 / double(L)) : double(1.0f / float(L)));
          sumRe = math.mul(sumRe, invScale);
          sumIm = math.mul(sumIm, invScale);
        }
      } else {
        for (int64_t t = 0; t < L; ++t) {
          bool mirror = real && t > L / 2;
          int64_t srcT = mirror ? (L - t) : t;
          if (srcT >= xDims[k])
            continue;

          SmallVector<int64_t> reOff(n), imOff(n);
          for (int64_t l = 0; l < n; ++l) {
            int64_t baseEl = (outerBase[l] + srcT * xInner) * xComp;
            reOff[l] = baseEl;
            imOff[l] = baseEl + 1;
          }
          DeviceValue reVal = math.toCompute(xT.read(device.moves, loc, reOff), elem);
          bool hasIm = (xComp == 2) && !(real && (t == 0 || t == L - t));
          DeviceValue imVal;
          if (hasIm) {
            imVal = math.toCompute(xT.read(device.moves, loc, imOff), elem);
            if (mirror)
              imVal = math.neg(imVal);
          }

          SmallVector<double> cosVals(n), sinVals(n);
          for (int64_t l = 0; l < n; ++l) {
            double phase = angleSign * double(binIdx[l]) * double(t) / double(L);
            cosVals[l] = std::cos(phase);
            sinVals[l] = std::sin(phase);
          }
          DeviceValue cVec = math.constantPerLane(cosVals), sVec = math.constantPerLane(sinVals);
          DeviceValue termRe = math.mul(reVal, cVec);
          if (hasIm)
            termRe = math.sub(termRe, math.mul(imVal, sVec));
          sumRe = math.add(sumRe, termRe);
          if (!real) {
            DeviceValue termIm = math.mul(reVal, sVec);
            if (hasIm)
              termIm = math.add(termIm, math.mul(imVal, cVec));
            sumIm = math.add(sumIm, termIm);
          }
        }
        if (inverse) {
          DeviceValue scaleDiv = math.constantRaw(double(L));
          sumRe = math.div(sumRe, scaleDiv);
          if (!real)
            sumIm = math.div(sumIm, scaleDiv);
        }
      }
      DeviceValue packRe = math.packTo(sumRe, elem);
      DeviceValue packIm = real ? DeviceValue() : math.packTo(sumIm, elem);
      if (ci == 0) {
        finalRe = packRe;
        if (!real)
          finalIm = packIm;
      } else {
        finalRe = math.selectPacked(candMatch[ci], packRe, finalRe);
        if (!real)
          finalIm = math.selectPacked(candMatch[ci], packIm, finalIm);
      }
    }
    outRe.append(finalRe);
    if (!real)
      outIm.append(finalIm);
  }

  if (real) {
    outRe.logical = outType;
    return DeviceResults{outRe};
  }
  SmallVector<DeviceTensor, 2> cols{outRe, outIm};
  DeviceTensor result = assembleMatrix(device, loc, lanes, cols, totalBins * 2, outType,
                                       [&](int64_t flat) { return std::make_pair(flat % 2, flat / 2); });
  return DeviceResults{result};
}

Lowered lowerStft(DeviceEmitter &device, OpBuilder &b, const GraphIndex &index, MutableArrayRef<DeviceShape> shapes,
                  Operation *op, ArrayRef<DeviceTensor> inputs) {
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceParameters p(op, inputs);
  int64_t sigSlot = p.slot(0), stepSlot = p.slot(1), winSlot = p.slot(2), lenSlot = p.slot(3);
  if (sigSlot < 0 || stepSlot < 0 || op->getNumResults() != 1)
    return op->emitOpError("invalid STFT signature");

  const DeviceTensor &sigT = inputs[sigSlot], &stepT = inputs[stepSlot];
  const DeviceTensor *winT = winSlot >= 0 ? &inputs[winSlot] : nullptr;
  auto sigType = dyn_cast<RankedTensorType>(sigT.logical);
  auto stepType = dyn_cast<RankedTensorType>(stepT.logical);
  auto outType = dyn_cast<RankedTensorType>(shapes[index.ids.at(op->getResult(0))].type);
  if (!sigType || !sigType.hasStaticShape() || !stepType || !stepType.hasStaticShape() || !outType ||
      !outType.hasStaticShape())
    return op->emitOpError("unresolved STFT shape");

  Type elem = sigType.getElementType();
  auto sigDims = sigType.getShape(), outDims = outType.getShape();
  int64_t S = sigDims.size();
  if (!isFloatSupported(elem) || outType.getElementType() != elem || !isValidIntType(stepType.getElementType()) ||
      stepT.capacity != 1 || S < 2 || outDims.size() != size_t(S + 1) ||
      (sigDims.back() != 1 && sigDims.back() != 2) || outDims.back() != 2)
    return op->emitOpError("invalid STFT operand or output layout");
  for (int64_t m = 0; m < S - 2; ++m)
    if (sigDims[m] != outDims[m])
      return op->emitOpError("mismatched STFT batch dims");

  int64_t signalLen = sigDims[S - 2], sigComp = sigDims.back();
  int64_t numFrames = outDims[S - 2], bins = outDims[S - 1];
  int64_t winLen = -1;
  if (winT) {
    auto wt = dyn_cast<RankedTensorType>(winT->logical);
    if (!wt || !wt.hasStaticShape() || wt.getRank() != 1 || wt.getElementType() != elem || wt.getDimSize(0) <= 0)
      return op->emitOpError("invalid STFT window tensor");
    winLen = wt.getDimSize(0);
  }

  bool onesided = p.integer("onesided", 1) != 0;
  bool runtimeHop = false;
  int64_t fixedHop = -1;
  auto constHops = p.integers(1);
  if (succeeded(constHops))
    fixedHop = (*constHops)[0];
  else
    runtimeHop = true;

  bool runtimeLen = false;
  int64_t fixedLen = -1;
  if (lenSlot >= 0) {
    auto lt = dyn_cast<RankedTensorType>(inputs[lenSlot].logical);
    if (!lt || !lt.hasStaticShape() || !isValidIntType(lt.getElementType()) || inputs[lenSlot].capacity != 1)
      return op->emitOpError("invalid STFT frame_length scalar");
    auto constLens = p.integers(3);
    if (succeeded(constLens))
      fixedLen = (*constLens)[0];
    else
      runtimeLen = true;
  }

  SmallVector<int64_t, 2> rawLengths;
  if (lenSlot >= 0 && !runtimeLen) {
    rawLengths.push_back(fixedLen);
  } else if (winT) {
    rawLengths.push_back(winLen);
  } else if (lenSlot < 0) {
    rawLengths.push_back(signalLen);
  } else {
    if (onesided) {
      if (2 * (bins - 1) > 0)
        rawLengths.push_back(2 * (bins - 1));
      rawLengths.push_back(2 * (bins - 1) + 1);
    } else {
      rawLengths.push_back(bins);
    }
  }

  struct StftCandidate {
    int64_t length, loHop, hiHop;
    bool openUpper = false;
  };
  SmallVector<StftCandidate> candidates;
  for (int64_t L : rawLengths) {
    if (L <= 0 || (winT && L != winLen))
      continue;
    int64_t expectedBins = onesided ? (L / 2 + 1) : L;
    if (expectedBins != bins)
      continue;
    int64_t loHop = 1, hiHop = 1;
    bool openUpper = false;
    if (numFrames == 0) {
      if (L <= signalLen)
        continue;
      loHop = 1;
      openUpper = true;
    } else if (numFrames == 1) {
      if (L > signalLen)
        continue;
      loHop = (signalLen - L) + 1;
      openUpper = true;
    } else {
      if (L > signalLen)
        continue;
      loHop = std::max<int64_t>(1, (signalLen - L) / numFrames + 1);
      hiHop = (signalLen - L) / (numFrames - 1);
      if (loHop > hiHop)
        continue;
    }
    if (!runtimeHop) {
      if (fixedHop <= 0 || fixedHop < loHop || (!openUpper && fixedHop > hiHop))
        continue;
      loHop = hiHop = fixedHop;
      openUpper = false;
    }
    candidates.push_back({L, loHop, hiHop, openUpper});
  }
  if (candidates.empty())
    return op->emitOpError("no compatible STFT frame_length and frame_step for output shape");

  FloatOps math(b, loc, lanes, elem.isF64());
  DeviceWords &words = math.words;
  bool hasRuntime = runtimeHop || runtimeLen;

  DeviceValue hopVec, lenVec;
  SmallVector<Value> candMatch;
  if (hasRuntime) {
    if (runtimeHop)
      hopVec = loadScalarI64Splat(b, loc, words, device.moves, stepT, lanes);
    if (runtimeLen)
      lenVec = loadScalarI64Splat(b, loc, words, device.moves, inputs[lenSlot], lanes);

    Value anyMatch = words.constant(0);
    for (const auto &cand : candidates) {
      Value pred = words.constant(1);
      if (runtimeLen)
        pred = math.andPred(pred, words.equal(lenVec, words.integer(cand.length)));
      if (runtimeHop) {
        Value geLo = math.notPred(words.less(hopVec, words.integer(cand.loHop)));
        pred = math.andPred(pred, geLo);
        if (!cand.openUpper) {
          Value leHi = math.notPred(words.less(words.integer(cand.hiHop), hopVec));
          pred = math.andPred(pred, leHi);
        }
      }
      candMatch.push_back(pred);
      anyMatch = math.orPred(anyMatch, pred);
    }
    device.status.include(b, loc, math.notPred(anyMatch), 1, 2);
  }

  int64_t totalBins = productOf(outDims.drop_back());
  if (totalBins == 0)
    return DeviceResults{DeviceTensor{outType, 0}};

  constexpr double twoPi = 6.283185307179586476925286766559;
  DeviceTensor outRe, outIm;
  outRe.logical = RankedTensorType::get(outDims.drop_back(), elem);
  outRe.capacity = totalBins;
  outIm.logical = outRe.logical;
  outIm.capacity = totalBins;

  int64_t batchCount = productOf(sigDims.drop_back(2));
  for (int64_t base = 0; base < totalBins; base += lanes) {
    int64_t n = std::min(lanes, totalBins - base);
    SmallVector<int64_t> batchIdx(n), frameIdx(n), binIdx(n);
    for (int64_t l = 0; l < n; ++l) {
      int64_t pFlat = base + l;
      binIdx[l] = pFlat % bins;
      int64_t tmp = pFlat / bins;
      frameIdx[l] = tmp % numFrames;
      batchIdx[l] = tmp / numFrames;
    }

    DeviceValue finalRe, finalIm;
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
      const auto &cand = candidates[ci];
      int64_t L = cand.length;
      DeviceValue sumRe = math.zero(), sumIm = math.zero();

      for (int64_t t = 0; t < L; ++t) {
        auto readAtHop = [&](int64_t hop) -> std::pair<DeviceValue, DeviceValue> {
          SmallVector<int64_t> reOff(n), imOff(n);
          for (int64_t l = 0; l < n; ++l) {
            int64_t pos = frameIdx[l] * hop + t;
            int64_t flat = (batchIdx[l] * signalLen + pos) * sigComp;
            reOff[l] = flat;
            imOff[l] = flat + 1;
          }
          DeviceValue rVal = math.toCompute(sigT.read(device.moves, loc, reOff), elem);
          DeviceValue iVal = sigComp == 2 ? math.toCompute(sigT.read(device.moves, loc, imOff), elem) : math.zero();
          return {rVal, iVal};
        };

        DeviceValue reVal, imVal;
        if (numFrames <= 1 || !runtimeHop || cand.loHop == cand.hiHop) {
          int64_t useHop = (numFrames <= 1) ? 0 : cand.loHop;
          std::tie(reVal, imVal) = readAtHop(useHop);
        } else {
          std::tie(reVal, imVal) = readAtHop(cand.loHop);
          for (int64_t h = cand.loHop + 1; h <= cand.hiHop; ++h) {
            auto [hRe, hIm] = readAtHop(h);
            Value eqH = words.equal(hopVec, words.integer(h));
            reVal = math.selectPred(eqH, hRe, reVal);
            if (sigComp == 2)
              imVal = math.selectPred(eqH, hIm, imVal);
          }
        }

        if (winT) {
          DeviceValue wVal = math.toCompute(winT->read(device.moves, loc, SmallVector<int64_t>(n, t)), elem);
          reVal = math.roundTo(elem, math.mul(reVal, wVal));
          if (sigComp == 2)
            imVal = math.roundTo(elem, math.mul(imVal, wVal));
        }

        SmallVector<double> cosVals(n), sinVals(n);
        for (int64_t l = 0; l < n; ++l) {
          double phase = -twoPi * double(binIdx[l]) * double(t) / double(L);
          cosVals[l] = std::cos(phase);
          sinVals[l] = std::sin(phase);
        }
        DeviceValue cVec = math.constantPerLane(cosVals), sVec = math.constantPerLane(sinVals);
        DeviceValue termRe = math.mul(reVal, cVec);
        DeviceValue termIm = math.mul(reVal, sVec);
        if (sigComp == 2) {
          termRe = math.sub(termRe, math.mul(imVal, sVec));
          termIm = math.add(termIm, math.mul(imVal, cVec));
        }
        sumRe = math.add(sumRe, termRe);
        sumIm = math.add(sumIm, termIm);
      }

      DeviceValue packRe = math.packTo(sumRe, elem);
      DeviceValue packIm = math.packTo(sumIm, elem);
      if (ci == 0) {
        finalRe = packRe;
        finalIm = packIm;
      } else {
        finalRe = math.selectPacked(candMatch[ci], packRe, finalRe);
        finalIm = math.selectPacked(candMatch[ci], packIm, finalIm);
      }
    }
    outRe.append(finalRe);
    outIm.append(finalIm);
  }
  (void)batchCount;

  SmallVector<DeviceTensor, 2> cols{outRe, outIm};
  DeviceTensor result = assembleMatrix(device, loc, lanes, cols, totalBins * 2, outType,
                                       [&](int64_t flat) { return std::make_pair(flat % 2, flat / 2); });
  return DeviceResults{result};
}
} // namespace

Lowered DeviceBlock::transform(Operation *op, ArrayRef<DeviceTensor> inputs) {
  StringRef code = singleStep(op);
  if (code == "fourier_sum")
    return lowerDft(device, b, index, shapes, op, inputs);
  if (code == "frame_fourier")
    return lowerStft(device, b, index, shapes, op, inputs);
  return op->emitOpError("unsupported transform kernel ") << code;
}

} // namespace tspc::ir
