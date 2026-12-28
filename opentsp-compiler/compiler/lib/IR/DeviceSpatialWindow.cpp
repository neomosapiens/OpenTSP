#include "DeviceArithmetic.h"
#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "DeviceSampling.h"
#include <cmath>
#include <limits>
#include <vector>

using namespace mlir;
namespace tspc::ir {
namespace {
// Returns an i32 0/1 mask for v in [-1, limit] using only ordered comparisons
// supported by the scheduler (OEQ, OLT, OGT).
Value inDomain(OpBuilder &b, Location loc, DeviceWords &words, DeviceVectors &v, Value coord, float limit) {
  Value zero = words.constant(0), one = words.constant(1);
  Value notNaN = arith::SelectOp::create(
      b, loc, arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, coord, coord), one, zero);
  Value tooLow = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, coord, v.c(-1.0f));
  Value tooHigh = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, coord, v.c(limit));
  return arith::SelectOp::create(b, loc, tooLow, zero,
                                 arith::SelectOp::create(b, loc, tooHigh, zero, notNaN));
}

DeviceValue readBatchSpatial(DeviceEmitter &e, OpBuilder &b, Location loc, DeviceWords &words,
                             const DeviceTensor &src, DeviceValue batchIdx, int64_t batches, int64_t batchStride,
                             ArrayRef<int64_t> baseNoBatch, int64_t spatialOffset) {
  SmallVector<int64_t> offsets(baseNoBatch.size());
  for (size_t l = 0; l < baseNoBatch.size(); ++l)
    offsets[l] = baseNoBatch[l] + spatialOffset;
  DeviceValue val = src.read(e.moves, loc, offsets);
  for (int64_t nb = 1; nb < batches; ++nb) {
    SmallVector<int64_t> nextOffsets(offsets.size());
    for (size_t l = 0; l < offsets.size(); ++l)
      nextOffsets[l] = offsets[l] + nb * batchStride;
    DeviceValue cand = src.read(e.moves, loc, nextOffsets);
    val = words.select(words.mask(words.equal(batchIdx, words.integer(nb))), cand, val);
  }
  return val;
}

Value sampleLinearF32(DeviceEmitter &e, OpBuilder &b, Location loc, DeviceVectors &v, const DeviceTensor &src,
                      DeviceArithmetic &num, ArrayRef<int64_t> base, ArrayRef<int64_t> spatial,
                      ArrayRef<SmallVector<Value, 4>> weights) {
  Value sum = v.c(0);
  int64_t size = 1;
  for (int64_t n : spatial)
    size *= n;
  for (int64_t i = 0; i < size; ++i) {
    auto p = coordinates(i, spatial);
    Value weight;
    for (auto [axis, k] : llvm::enumerate(p)) {
      Value term = weights[axis][k];
      weight = weight ? v.mul(weight, term) : term;
    }
    SmallVector<int64_t> offsets(base.begin(), base.end());
    for (auto &at : offsets)
      at += i;
    Value x = num.extend(src.read(e.moves, loc, offsets)).low;
    auto absent = v.words.mask(v.words.equal(weight, v.c(0)));
    sum = v.select(absent, sum, v.add(sum, v.mul(x, weight)));
  }
  return sum;
}
} // namespace

LogicalResult DeviceEmitter::col2im(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                    SmallVectorImpl<DeviceValue> &output) {
  DeviceParameters p(op, inputs);
  if (inputs.size() != 3)
    return op->emitOpError("Col2Im expects input, image_shape and block_shape");
  const auto &x = inputs[0], &imageTensor = inputs[1], &blockTensor = inputs[2];
  auto xType = dyn_cast<RankedTensorType>(x.logical);
  auto imgType = dyn_cast<RankedTensorType>(imageTensor.logical);
  auto blkType = dyn_cast<RankedTensorType>(blockTensor.logical);
  auto outType = dyn_cast<RankedTensorType>(result.type);
  if (!xType || !imgType || !blkType || !outType || !xType.hasStaticShape() || !imgType.hasStaticShape() ||
      !blkType.hasStaticShape() || !outType.hasStaticShape() || xType.getRank() != 3 || outType.getRank() < 3 ||
      imgType.getRank() != 1 || blkType.getRank() != 1 || !imgType.getElementType().isInteger() ||
      !blkType.getElementType().isInteger() || xType.getElementType() != outType.getElementType())
    return op->emitOpError("invalid Col2Im shapes or types");

  int64_t rank = outType.getRank() - 2;
  ArrayRef<int64_t> xShape = xType.getShape(), outShape = outType.getShape();
  ArrayRef<int64_t> image = outShape.drop_front(2);
  int64_t batches = xShape[0], c = outShape[1], blocks = xShape[2];
  if (imgType.getDimSize(0) != rank || blkType.getDimSize(0) != rank || outShape[0] != batches || c <= 0 ||
      xShape[1] % c != 0)
    return op->emitOpError("inconsistent Col2Im channel or spatial rank");
  int64_t volume = xShape[1] / c;
  if (volume <= 0)
    return op->emitOpError("invalid Col2Im kernel volume");

  Type elem = outType.getElementType();
  bool isInt = elem.isInteger();
  DeviceArithmetic num(b, op->getLoc(), lanes, elem);
  if (!isInt && !elem.isF16() && !elem.isBF16() && !elem.isF32() && !elem.isF64())
    return op->emitOpError("unsupported Col2Im element type");
  if (isInt && cast<IntegerType>(elem).getWidth() > 64)
    return op->emitOpError("unsupported Col2Im integer width");

  auto getAttrList = [&](StringRef key, SmallVectorImpl<int64_t> &dst, size_t expectedLen, int64_t fill) {
    dst.assign(expectedLen, fill);
    if (auto field = p.list(key)) {
      if (size_t(field.size()) != expectedLen)
        return false;
      dst.assign(field.asArrayRef().begin(), field.asArrayRef().end());
    }
    return true;
  };
  SmallVector<int64_t> dilations, strides, pads;
  if (!getAttrList("dilations", dilations, rank, 1) || !getAttrList("strides", strides, rank, 1) ||
      !getAttrList("pads", pads, 2 * rank, 0))
    return op->emitOpError("invalid Col2Im spatial attributes");
  for (int64_t d = 0; d < rank; ++d)
    if (dilations[d] <= 0 || strides[d] <= 0)
      return op->emitOpError("invalid Col2Im stride or dilation");

  auto computeBlockOut = [&](ArrayRef<int64_t> block) -> std::optional<SmallVector<int64_t>> {
    SmallVector<int64_t> bOut;
    int64_t prod = 1;
    for (int64_t d = 0; d < rank; ++d) {
      __int128 span = __int128(block[d] - 1) * dilations[d] + 1;
      __int128 left = __int128(image[d]) + pads[d] + pads[rank + d] - span;
      __int128 outD = left < 0 ? 0 : left / strides[d] + 1;
      if (outD < 0 || outD > INT64_MAX || (outD && prod > INT64_MAX / int64_t(outD)))
        return std::nullopt;
      bOut.push_back(int64_t(outD));
      prod *= int64_t(outD);
    }
    if (prod != blocks)
      return std::nullopt;
    return bOut;
  };

  struct Candidate {
    SmallVector<int64_t> block;
    SmallVector<int64_t> blockOut;
  };
  SmallVector<Candidate> candidates;
  auto constImage = p.integers(1);
  auto constBlock = p.integers(2);
  if (succeeded(constBlock)) {
    if (int64_t(constBlock->size()) == rank) {
      int64_t prod = 1;
      bool valid = true;
      for (int64_t d : *constBlock) {
        if (d <= 0 || prod > INT64_MAX / d) {
          valid = false;
          break;
        }
        prod *= d;
      }
      if (valid && prod == volume)
        if (auto bOut = computeBlockOut(*constBlock))
          candidates.push_back({SmallVector<int64_t>(constBlock->begin(), constBlock->end()), std::move(*bOut)});
    }
  } else {
    SmallVector<int64_t> cur(rank, 1);
    auto enumerate = [&](auto &self, int64_t axis, int64_t rem) -> void {
      if (axis == rank - 1) {
        cur[axis] = rem;
        if (auto bOut = computeBlockOut(cur))
          candidates.push_back({cur, std::move(*bOut)});
        return;
      }
      for (int64_t f = 1; f <= rem; ++f) {
        if (rem % f == 0) {
          cur[axis] = f;
          self(self, axis + 1, rem / f);
        }
      }
    };
    enumerate(enumerate, 0, volume);
  }

  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  Value zero = words.constant(0), one = words.constant(1);

  if (succeeded(constImage)) {
    bool same = int64_t(constImage->size()) == rank && ArrayRef<int64_t>(*constImage) == image;
    if (!same)
      status.include(b, loc, one, 1, 2);
  } else {
    Value ok = one;
    for (int64_t d = 0; d < rank; ++d) {
      DeviceValue raw = imageTensor.read(moves, loc, SmallVector<int64_t>(lanes, d));
      auto val = words.convert(op, imgType.getElementType(), b.getI64Type(), raw);
      if (failed(val))
        return failure();
      ok = arith::MulIOp::create(b, loc, ok, words.equal(*val, words.integer(image[d])));
    }
    status.include(b, loc, arith::SubIOp::create(b, loc, one, ok), 1, 2);
  }

  SmallVector<Value> candMatch;
  if (succeeded(constBlock)) {
    if (candidates.empty())
      status.include(b, loc, one, 1, 2);
  } else {
    SmallVector<DeviceValue> blkDims;
    for (int64_t d = 0; d < rank; ++d) {
      DeviceValue raw = blockTensor.read(moves, loc, SmallVector<int64_t>(lanes, d));
      auto val = words.convert(op, blkType.getElementType(), b.getI64Type(), raw);
      if (failed(val))
        return failure();
      blkDims.push_back(*val);
    }
    Value anyMatch = zero;
    for (const auto &cand : candidates) {
      Value match = one;
      for (int64_t d = 0; d < rank; ++d)
        match = arith::MulIOp::create(b, loc, match, words.equal(blkDims[d], words.integer(cand.block[d])));
      candMatch.push_back(match);
      anyMatch = arith::SelectOp::create(b, loc, words.mask(match), one, anyMatch);
    }
    status.include(b, loc, arith::SubIOp::create(b, loc, one, anyMatch), 1, 2);
  }

  if (!result.capacity)
    return success();

  Value emptyVec = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, outType)));
  DeviceValue zeroOut(emptyVec, (elem.isInteger(64) || elem.isF64()) ? emptyVec : Value());
  DeviceValue zeroAcc = isInt ? DeviceValue(zero, elem.isInteger(64) ? zero : Value()) : num.zero();

  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t end = std::min(start + lanes, result.capacity);
    if (candidates.empty()) {
      output.push_back(zeroOut);
      continue;
    }
    SmallVector<DeviceValue> candResults;
    for (const auto &cand : candidates) {
      DeviceValue acc = zeroAcc;
      for (int64_t tapFlat = 0; tapFlat < volume; ++tapFlat) {
        auto tap = coordinates(tapFlat, cand.block);
        SmallVector<int64_t> offsets(end - start, 0);
        SmallVector<bool> active(lanes, false);
        for (int64_t pos = start; pos < end; ++pos) {
          auto dstCoord = coordinates(pos, outShape);
          int64_t l = pos - start;
          bool valid = true;
          int64_t bIdx = 0;
          for (int64_t d = 0; d < rank; ++d) {
            int64_t numer = dstCoord[2 + d] + pads[d] - tap[d] * dilations[d];
            if (numer < 0 || numer % strides[d] != 0) {
              valid = false;
              break;
            }
            int64_t bc = numer / strides[d];
            if (bc >= cand.blockOut[d]) {
              valid = false;
              break;
            }
            bIdx = bIdx * cand.blockOut[d] + bc;
          }
          if (valid) {
            active[l] = true;
            offsets[l] = (dstCoord[0] * xShape[1] + dstCoord[1] * volume + tapFlat) * blocks + bIdx;
          }
        }
        if (!llvm::is_contained(active, true))
          continue;
        DeviceValue contrib = x.read(moves, loc, offsets);
        if (!isInt)
          contrib = num.extend(contrib);
        else if (elem.isInteger(64) && !contrib.high) {
          Value neg = words.mask(words.less(contrib.low, zero));
          contrib.high = arith::SelectOp::create(b, loc, neg, words.constant(-1), zero);
        }
        auto maskAttr = DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()), ArrayRef<bool>(active));
        Value mask = arith::ConstantOp::create(b, loc, maskAttr);
        contrib = words.select(mask, contrib, zeroAcc);
        acc = isInt ? words.plus(acc, contrib) : num.add(acc, contrib);
      }
      DeviceValue finished = isInt ? words.truncate(cast<IntegerType>(elem), acc) : num.finish(acc);
      candResults.push_back(finished);
    }
    if (candidates.size() == 1 || succeeded(constBlock)) {
      output.push_back(candResults.front());
    } else {
      DeviceValue chosen = zeroOut;
      for (size_t ci = 0; ci < candResults.size(); ++ci)
        chosen = words.select(words.mask(candMatch[ci]), candResults[ci], chosen);
      output.push_back(chosen);
    }
  }
  return success();
}

LogicalResult DeviceEmitter::roiAlign(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                      SmallVectorImpl<DeviceValue> &output) {
  DeviceParameters p(op, inputs);
  if (inputs.size() != 3)
    return op->emitOpError("RoiAlign expects X, rois and batch_indices");
  const auto &x = inputs[0], &rois = inputs[1], &batches = inputs[2];
  auto xType = dyn_cast<RankedTensorType>(x.logical);
  auto roisType = dyn_cast<RankedTensorType>(rois.logical);
  auto batchType = dyn_cast<RankedTensorType>(batches.logical);
  auto outType = dyn_cast<RankedTensorType>(result.type);
  if (!xType || !roisType || !batchType || !outType || !xType.hasStaticShape() || !roisType.hasStaticShape() ||
      !batchType.hasStaticShape() || !outType.hasStaticShape() || xType.getRank() != 4 || roisType.getRank() != 2 ||
      batchType.getRank() != 1 || outType.getRank() != 4 || roisType.getDimSize(1) != 4 ||
      batchType.getDimSize(0) != roisType.getDimSize(0) || outType.getDimSize(0) != roisType.getDimSize(0) ||
      outType.getDimSize(1) != xType.getDimSize(1) || !batchType.getElementType().isInteger() ||
      xType.getElementType() != outType.getElementType())
    return op->emitOpError("invalid RoiAlign shapes or types");

  Type elem = outType.getElementType(), roisElem = roisType.getElementType();
  auto isFloat = [](Type t) { return t.isF16() || t.isBF16() || t.isF32(); };
  if (!isFloat(elem) || !isFloat(roisElem))
    return op->emitOpError("unsupported RoiAlign floating type");

  int64_t N = xType.getDimSize(0), C = xType.getDimSize(1), H = xType.getDimSize(2), W = xType.getDimSize(3);
  int64_t R = roisType.getDimSize(0);
  int64_t outH = p.integer("output_height", 1), outW = p.integer("output_width", 1);
  int64_t samplingRatio = p.integer("sampling_ratio", 0);
  float spatialScale = p.floating("spatial_scale", 1.0f);
  StringRef mode = p.text("mode", "avg");
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  int64_t revision = 16;
  if (auto rev = program ? program.getAs<IntegerAttr>("revision") : IntegerAttr{})
    revision = rev.getInt();
  StringRef coordMode =
      p.text("coordinate_transformation_mode", revision < 16 ? "output_half_pixel" : "half_pixel");
  bool half = coordMode == "half_pixel";
  if ((mode != "avg" && mode != "max") ||
      (coordMode != "half_pixel" && coordMode != "output_half_pixel") || samplingRatio < 0 ||
      outH <= 0 || outW <= 0 || outH != outType.getDimSize(2) || outW != outType.getDimSize(3))
    return op->emitOpError("invalid RoiAlign attributes");

  Location loc = op->getLoc();
  DeviceVectors v(*this, loc);
  DeviceWords &words = v.words;
  DeviceArithmetic numX(b, loc, lanes, elem);
  DeviceArithmetic numRois(b, loc, lanes, roisElem);
  Value zero = words.constant(0), one = words.constant(1);

  for (int64_t r = 0; r < R; ++r) {
    DeviceValue raw = batches.read(moves, loc, SmallVector<int64_t>(lanes, r));
    auto bIdx = words.convert(op, batchType.getElementType(), b.getI64Type(), raw);
    if (failed(bIdx))
      return failure();
    Value ok = words.less(*bIdx, words.integer(N), /*isUnsigned=*/true);
    status.include(b, loc, arith::SubIOp::create(b, loc, one, ok), 1, 1);
  }

  if (!result.capacity)
    return success();
  if (H <= 0 || W <= 0) {
    DeviceValue z = numX.finish(numX.zero());
    for (int64_t start = 0; start < result.capacity; start += lanes)
      output.push_back(z);
    return success();
  }

  int64_t batchStride = C * H * W;
  bool maxMode = mode == "max";

  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t end = std::min(start + lanes, result.capacity);
    SmallVector<int64_t> roisOff0(end - start), roisOff1(end - start), roisOff2(end - start), roisOff3(end - start);
    SmallVector<int64_t> batchOff(end - start), baseNoBatch(end - start);
    SmallVector<float> ohVals(lanes, 0.0f), owVals(lanes, 0.0f);
    for (int64_t pos = start; pos < end; ++pos) {
      int64_t l = pos - start;
      int64_t ow = pos % outW;
      int64_t oh = (pos / outW) % outH;
      int64_t ch = (pos / (outW * outH)) % C;
      int64_t r = pos / (C * outW * outH);
      roisOff0[l] = 4 * r;
      roisOff1[l] = 4 * r + 1;
      roisOff2[l] = 4 * r + 2;
      roisOff3[l] = 4 * r + 3;
      batchOff[l] = r;
      baseNoBatch[l] = ch * H * W;
      ohVals[l] = float(oh);
      owVals[l] = float(ow);
    }
    auto fVecType = VectorType::get({lanes}, b.getF32Type());
    Value ohVec = arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(fVecType, ArrayRef<float>(ohVals)));
    Value owVec = arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(fVecType, ArrayRef<float>(owVals)));

    auto readRoiCoord = [&](ArrayRef<int64_t> off) -> Value {
      Value raw = numRois.extend(rois.read(moves, loc, off)).low;
      Value scaled = v.mul(raw, v.c(spatialScale));
      return half ? v.sub(scaled, v.c(0.5f)) : scaled;
    };
    Value x0 = readRoiCoord(roisOff0), y0 = readRoiCoord(roisOff1);
    Value x1 = readRoiCoord(roisOff2), y1 = readRoiCoord(roisOff3);

    auto batchIdxOr = words.convert(op, batchType.getElementType(), b.getI64Type(),
                                    batches.read(moves, loc, batchOff));
    if (failed(batchIdxOr))
      return failure();
    DeviceValue batchIdx = *batchIdxOr;

    Value dx = v.sub(x1, x0), dy = v.sub(y1, y0);
    Value binW = v.mul(half ? dx : v.max(dx, v.c(1.0f)), v.c(1.0f / float(outW)));
    Value binH = v.mul(half ? dy : v.max(dy, v.c(1.0f)), v.c(1.0f / float(outH)));

    int64_t maxNy = samplingRatio > 0 ? samplingRatio : std::max<int64_t>(1, H);
    int64_t maxNx = samplingRatio > 0 ? samplingRatio : std::max<int64_t>(1, W);
    Value nyF, nxF;
    if (samplingRatio > 0) {
      nyF = v.c(float(samplingRatio));
      nxF = v.c(float(samplingRatio));
    } else {
      nyF = v.max(v.real.round(binH, "ceil"), v.c(0.0f));
      nxF = v.max(v.real.round(binW, "ceil"), v.c(0.0f));
      Value overY = arith::SelectOp::create(
          b, loc, arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, binH, binH),
          words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, nyF, v.c(float(maxNy)))), one);
      Value overX = arith::SelectOp::create(
          b, loc, arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, binW, binW),
          words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, nxF, v.c(float(maxNx)))), one);
      Value over = arith::SelectOp::create(b, loc, words.mask(overY), one, overX);
      status.include(b, loc, over, end - start, 3);
    }
    Value safeNy = arith::SelectOp::create(
        b, loc, arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, nyF, v.c(0.0f)), nyF, v.c(1.0f));
    Value safeNx = arith::SelectOp::create(
        b, loc, arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, nxF, v.c(0.0f)), nxF, v.c(1.0f));

    std::vector<Value> xGrid(H * W);
    for (int64_t ty = 0; ty < H; ++ty)
      for (int64_t tx = 0; tx < W; ++tx)
        xGrid[ty * W + tx] = numX.extend(
            readBatchSpatial(*this, b, loc, words, x, batchIdx, N, batchStride, baseNoBatch, ty * W + tx)).low;

    if (!maxMode) {
      SmallVector<Value> wyAcc(H, v.c(0)), wxAcc(W, v.c(0));
      for (int64_t j = 0; j < maxNy; ++j) {
        Value jFrac = v.real.divide(v.c(float(j) + 0.5f), safeNy);
        Value yv = v.add(y0, v.mul(v.add(ohVec, jFrac), binH));
        Value domY = inDomain(b, loc, words, v, yv, float(H));
        Value activeJ = samplingRatio > 0
                            ? domY
                            : Value(arith::SelectOp::create(
                                  b, loc, arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, v.c(float(j)), nyF),
                                  domY, zero));
        Value py = v.min(v.max(yv, v.c(0.0f)), v.c(float(H - 1)));
        Value mJ = words.mask(activeJ);
        for (int64_t ty = 0; ty < H; ++ty) {
          Value w = v.max(v.c(0.0f), v.sub(v.c(1.0f), math::AbsFOp::create(b, loc, v.sub(py, v.c(float(ty))))));
          wyAcc[ty] = v.add(wyAcc[ty], v.select(mJ, w, v.c(0.0f)));
        }
      }
      for (int64_t k = 0; k < maxNx; ++k) {
        Value kFrac = v.real.divide(v.c(float(k) + 0.5f), safeNx);
        Value xv = v.add(x0, v.mul(v.add(owVec, kFrac), binW));
        Value domX = inDomain(b, loc, words, v, xv, float(W));
        Value activeK = samplingRatio > 0
                            ? domX
                            : Value(arith::SelectOp::create(
                                  b, loc, arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, v.c(float(k)), nxF),
                                  domX, zero));
        Value px = v.min(v.max(xv, v.c(0.0f)), v.c(float(W - 1)));
        Value mK = words.mask(activeK);
        for (int64_t tx = 0; tx < W; ++tx) {
          Value w = v.max(v.c(0.0f), v.sub(v.c(1.0f), math::AbsFOp::create(b, loc, v.sub(px, v.c(float(tx))))));
          wxAcc[tx] = v.add(wxAcc[tx], v.select(mK, w, v.c(0.0f)));
        }
      }
      Value sum = v.c(0);
      for (int64_t ty = 0; ty < H; ++ty) {
        for (int64_t tx = 0; tx < W; ++tx) {
          Value wt = v.mul(wyAcc[ty], wxAcc[tx]);
          Value absent = words.mask(words.equal(wt, v.c(0.0f)));
          sum = v.select(absent, sum, v.add(sum, v.mul(wt, xGrid[ty * W + tx])));
        }
      }
      Value avg = v.real.divide(sum, v.mul(safeNy, safeNx));
      output.push_back(numX.finish(DeviceValue(avg)));
    } else {
      Value best = v.c(-std::numeric_limits<float>::infinity());
      Value anySample = zero;
      for (int64_t j = 0; j < maxNy; ++j) {
        Value jFrac = v.real.divide(v.c(float(j) + 0.5f), safeNy);
        Value yv = v.add(y0, v.mul(v.add(ohVec, jFrac), binH));
        Value domY = inDomain(b, loc, words, v, yv, float(H));
        Value activeJ = samplingRatio > 0
                            ? one
                            : Value(words.predicate(
                                  arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, v.c(float(j)), nyF)));
        Value py = v.min(v.max(yv, v.c(0.0f)), v.c(float(H - 1)));
        Value ly = v.real.round(py, "floor"), ly1 = v.add(ly, v.c(1.0f));
        SmallVector<Value> wy(H), matchY(H);
        for (int64_t ty = 0; ty < H; ++ty) {
          Value ct = v.c(float(ty));
          wy[ty] = v.max(v.c(0.0f), v.sub(v.c(1.0f), math::AbsFOp::create(b, loc, v.sub(py, ct))));
          Value m0 = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, ct, ly);
          Value m1 = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, ct, ly1);
          matchY[ty] = arith::SelectOp::create(b, loc, m0, one, words.predicate(m1));
        }
        Value yTopEdge = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, ly, v.c(float(H - 1)));
        for (int64_t k = 0; k < maxNx; ++k) {
          Value kFrac = v.real.divide(v.c(float(k) + 0.5f), safeNx);
          Value xv = v.add(x0, v.mul(v.add(owVec, kFrac), binW));
          Value domX = inDomain(b, loc, words, v, xv, float(W));
          Value activeK = samplingRatio > 0
                              ? one
                              : Value(words.predicate(
                                    arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, v.c(float(k)), nxF)));
          Value activeJK = arith::MulIOp::create(b, loc, activeJ, activeK);
          Value px = v.min(v.max(xv, v.c(0.0f)), v.c(float(W - 1)));
          Value lx = v.real.round(px, "floor"), lx1 = v.add(lx, v.c(1.0f));
          SmallVector<Value> wx(W), matchX(W);
          for (int64_t tx = 0; tx < W; ++tx) {
            Value ct = v.c(float(tx));
            wx[tx] = v.max(v.c(0.0f), v.sub(v.c(1.0f), math::AbsFOp::create(b, loc, v.sub(px, ct))));
            Value m0 = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, ct, lx);
            Value m1 = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, ct, lx1);
            matchX[tx] = arith::SelectOp::create(b, loc, m0, one, words.predicate(m1));
          }
          Value sampleVal = v.c(-std::numeric_limits<float>::infinity());
          for (int64_t ty = 0; ty < H; ++ty) {
            for (int64_t tx = 0; tx < W; ++tx) {
              Value inCell = arith::MulIOp::create(b, loc, matchY[ty], matchX[tx]);
              Value wt = v.mul(wy[ty], wx[tx]);
              Value term = v.select(words.mask(words.equal(wt, v.c(0.0f))), v.c(0.0f),
                                    v.mul(wt, xGrid[ty * W + tx]));
              sampleVal = v.select(words.mask(inCell), v.max(sampleVal, term), sampleVal);
            }
          }
          Value xTopEdge = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, lx, v.c(float(W - 1)));
          Value oobZero = v.max(sampleVal, v.c(0.0f));
          sampleVal = arith::SelectOp::create(b, loc, yTopEdge, oobZero,
                                              arith::SelectOp::create(b, loc, xTopEdge, oobZero, sampleVal));
          Value inDom = words.mask(arith::MulIOp::create(b, loc, domY, domX));
          sampleVal = v.select(inDom, sampleVal, v.c(0.0f));
          if (samplingRatio > 0) {
            best = v.max(best, sampleVal);
          } else {
            Value mJK = words.mask(activeJK);
            best = v.select(mJK, v.max(best, sampleVal), best);
            anySample = arith::SelectOp::create(b, loc, mJK, one, anySample);
          }
        }
      }
      if (samplingRatio == 0)
        best = v.select(words.mask(anySample), best, v.c(0.0f));
      output.push_back(numX.finish(DeviceValue(best)));
    }
  }
  return success();
}

LogicalResult DeviceEmitter::deformConv(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                        SmallVectorImpl<DeviceValue> &output) {
  DeviceParameters p(op, inputs);
  auto inputAt = [&](unsigned formal) -> const DeviceTensor * {
    int64_t pos = p.slot(formal);
    return pos >= 0 && size_t(pos) < inputs.size() ? &inputs[pos] : nullptr;
  };
  const DeviceTensor *xPtr = inputAt(0), *wPtr = inputAt(1), *offPtr = inputAt(2),
                     *bPtr = inputAt(3), *mPtr = inputAt(4);
  if (!xPtr || !wPtr || !offPtr)
    return op->emitOpError("DeformConv expects X, W and offset operands");
  const auto &x = *xPtr, &w = *wPtr, &off = *offPtr;
  auto xType = dyn_cast<RankedTensorType>(x.logical);
  auto wType = dyn_cast<RankedTensorType>(w.logical);
  auto offType = dyn_cast<RankedTensorType>(off.logical);
  auto outType = dyn_cast<RankedTensorType>(result.type);
  if (!xType || !wType || !offType || !outType || !xType.hasStaticShape() || !wType.hasStaticShape() ||
      !offType.hasStaticShape() || !outType.hasStaticShape() || xType.getRank() < 3 ||
      wType.getRank() != xType.getRank() || offType.getRank() != xType.getRank() ||
      outType.getRank() != xType.getRank())
    return op->emitOpError("invalid DeformConv ranks or dynamic shapes");

  Type elem = outType.getElementType();
  if (!elem.isF16() && !elem.isBF16() && !elem.isF32())
    return op->emitOpError("unsupported DeformConv element type");
  if (xType.getElementType() != elem || wType.getElementType() != elem || offType.getElementType() != elem)
    return op->emitOpError("inconsistent DeformConv operand element types");

  int64_t rank = xType.getRank() - 2;
  ArrayRef<int64_t> xShape = xType.getShape(), wShape = wType.getShape(),
                    offShape = offType.getShape(), outShape = outType.getShape();
  int64_t groups = p.integer("group", 1), offGroups = p.integer("offset_group", 1);
  if (groups <= 0 || offGroups <= 0 || xShape[1] % groups != 0 || xShape[1] % offGroups != 0 ||
      wShape[1] != xShape[1] / groups || wShape[0] % groups != 0 ||
      outShape[0] != xShape[0] || outShape[1] != wShape[0] || offShape[0] != xShape[0])
    return op->emitOpError("invalid DeformConv group or channel geometry");

  auto getAttrList = [&](StringRef key, SmallVectorImpl<int64_t> &dst, ArrayRef<int64_t> fallback) {
    dst.assign(fallback.begin(), fallback.end());
    if (auto field = p.list(key)) {
      if (size_t(field.size()) != fallback.size())
        return false;
      dst.assign(field.asArrayRef().begin(), field.asArrayRef().end());
    }
    return true;
  };
  SmallVector<int64_t> kernelFallback(wShape.drop_front(2));
  SmallVector<int64_t> unitFallback(rank, 1), padFallback(2 * rank, 0);
  SmallVector<int64_t> kernel, strides, dilations, pads;
  if (!getAttrList("kernel_shape", kernel, kernelFallback) || !getAttrList("strides", strides, unitFallback) ||
      !getAttrList("dilations", dilations, unitFallback) || !getAttrList("pads", pads, padFallback) ||
      ArrayRef<int64_t>(kernel) != wShape.drop_front(2))
    return op->emitOpError("invalid DeformConv spatial attributes");

  int64_t kVol = 1, sVol = 1, sites = 1;
  ArrayRef<int64_t> xSpatial = xShape.drop_front(2), outSpatial = outShape.drop_front(2);
  for (int64_t d = 0; d < rank; ++d) {
    if (kernel[d] <= 0 || strides[d] <= 0 || dilations[d] <= 0 ||
        kVol > INT64_MAX / kernel[d] || (xSpatial[d] && sVol > INT64_MAX / xSpatial[d]) ||
        (outSpatial[d] && sites > INT64_MAX / outSpatial[d]))
      return op->emitOpError("invalid DeformConv kernel or extent");
    kVol *= kernel[d];
    sVol *= xSpatial[d];
    sites *= outSpatial[d];
    __int128 span = __int128(kernel[d] - 1) * dilations[d] + 1;
    __int128 left = __int128(xSpatial[d]) + pads[d] + pads[rank + d] - span;
    __int128 expOut = left < 0 ? 0 : left / strides[d] + 1;
    if (expOut != outSpatial[d] || offShape[2 + d] != outSpatial[d])
      return op->emitOpError("inconsistent DeformConv output or offset extent");
  }
  if (offShape[1] != offGroups * kVol * rank)
    return op->emitOpError("invalid DeformConv offset channel count");

  if (bPtr) {
    auto bt = dyn_cast<RankedTensorType>(bPtr->logical);
    if (!bt || !bt.hasStaticShape() || bt.getRank() != 1 || bt.getDimSize(0) != outShape[1] ||
        bt.getElementType() != elem)
      return op->emitOpError("invalid DeformConv bias");
  }
  if (mPtr) {
    auto mt = dyn_cast<RankedTensorType>(mPtr->logical);
    if (!mt || !mt.hasStaticShape() || mt.getRank() != xType.getRank() || mt.getElementType() != elem ||
        mt.getDimSize(0) != xShape[0] || mt.getDimSize(1) != offGroups * kVol ||
        mt.getShape().drop_front(2) != outSpatial)
      return op->emitOpError("invalid DeformConv mask");
  }

  if (!result.capacity)
    return success();

  Location loc = op->getLoc();
  DeviceVectors v(*this, loc);
  DeviceWords &words = v.words;
  DeviceArithmetic num(b, loc, lanes, elem);
  auto fVecType = VectorType::get({lanes}, b.getF32Type());
  int64_t cIn = xShape[1], cOut = wShape[0], cPerG = wShape[1];
  int64_t cOutPerG = cOut / groups, cInPerOffG = cIn / offGroups;

  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t end = std::min(start + lanes, result.capacity);
    SmallVector<int64_t> nVals(end - start), coVals(end - start), siteVals(end - start), bOffsets(end - start);
    SmallVector<SmallVector<int64_t>> outCoords(end - start);
    for (int64_t pos = start; pos < end; ++pos) {
      int64_t l = pos - start;
      outCoords[l] = coordinates(pos, outShape);
      nVals[l] = outCoords[l][0];
      coVals[l] = outCoords[l][1];
      siteVals[l] = pos % sites;
      bOffsets[l] = outCoords[l][1];
    }

    Value acc = bPtr ? num.extend(bPtr->read(moves, loc, bOffsets)).low : v.c(0.0f);
    for (int64_t c = 0; c < cPerG; ++c) {
      for (int64_t j = 0; j < kVol; ++j) {
        auto tap = coordinates(j, kernel);
        SmallVector<int64_t> baseX(end - start), wOff(end - start), maskOff(end - start);
        SmallVector<int64_t> offBase(end - start);
        for (int64_t l = 0; l < end - start; ++l) {
          int64_t ci = (coVals[l] / cOutPerG) * cPerG + c;
          int64_t og = ci / cInPerOffG;
          baseX[l] = (nVals[l] * cIn + ci) * sVol;
          wOff[l] = (coVals[l] * cPerG + c) * kVol + j;
          offBase[l] = (nVals[l] * offGroups + og) * kVol + j;
          maskOff[l] = offBase[l] * sites + siteVals[l];
        }
        SmallVector<DeviceSampling::Weights> weights;
        for (int64_t d = 0; d < rank; ++d) {
          SmallVector<int64_t> offRead(end - start);
          SmallVector<float> anchors(lanes, 0.0f);
          for (int64_t l = 0; l < end - start; ++l) {
            offRead[l] = (offBase[l] * rank + d) * sites + siteVals[l];
            anchors[l] = float(outCoords[l][2 + d] * strides[d] - pads[d] + tap[d] * dilations[d]);
          }
          Value shift = num.extend(off.read(moves, loc, offRead)).low;
          Value anchor = arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(fVecType, ArrayRef<float>(anchors)));
          Value coord = v.add(anchor, shift);
          Value domMask = words.mask(inDomain(b, loc, words, v, coord, float(xSpatial[d])));
          DeviceSampling::Weights wAxis;
          for (int64_t t = 0; t < xSpatial[d]; ++t) {
            Value wt = v.max(v.c(0.0f), v.sub(v.c(1.0f), math::AbsFOp::create(b, loc, v.sub(coord, v.c(float(t))))));
            wAxis.push_back(v.select(domMask, wt, v.c(0.0f)));
          }
          weights.push_back(std::move(wAxis));
        }
        Value pix = xSpatial.empty() ? v.c(0.0f) : sampleLinearF32(*this, b, loc, v, x, num, baseX, xSpatial, weights);
        Value weight = num.extend(w.read(moves, loc, wOff)).low;
        if (mPtr) {
          Value maskVal = num.extend(mPtr->read(moves, loc, maskOff)).low;
          weight = v.mul(weight, maskVal);
        }
        acc = v.add(acc, v.mul(weight, pix));
      }
    }
    output.push_back(num.finish(DeviceValue(acc)));
  }
  return success();
}
} // namespace tspc::ir
