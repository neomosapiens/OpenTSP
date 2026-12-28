#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include <limits>

using namespace mlir;
namespace tspc::ir {
namespace {
FailureOr<int64_t> checkedVolume(ArrayRef<int64_t> dims) {
  if (llvm::is_contained(dims, 0))
    return int64_t(0);
  int64_t vol = 1;
  for (int64_t d : dims) {
    if (d < 0 || vol > std::numeric_limits<int64_t>::max() / d)
      return failure();
    vol *= d;
  }
  return vol;
}
} // namespace

LogicalResult DeviceEmitter::unpool(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                                    SmallVectorImpl<DeviceValue> &output) {
  DeviceParameters p(op, inputs);
  auto inputAt = [&](unsigned formal) -> const DeviceTensor * {
    int64_t pos = p.slot(formal);
    return pos >= 0 && size_t(pos) < inputs.size() ? &inputs[pos] : nullptr;
  };
  const DeviceTensor *xPtr = inputAt(0), *idxPtr = inputAt(1), *outShapePtr = inputAt(2);
  if (!xPtr || !idxPtr)
    return op->emitOpError("MaxUnpool requires data and index operands");
  const DeviceTensor &x = *xPtr, &idx = *idxPtr;
  auto xType = dyn_cast<RankedTensorType>(x.logical);
  auto idxType = dyn_cast<RankedTensorType>(idx.logical);
  auto outType = dyn_cast<RankedTensorType>(shape.type);
  if (!xType || !idxType || !outType || !xType.hasStaticShape() || !idxType.hasStaticShape() ||
      !outType.hasStaticShape() || xType.getRank() < 3 || xType.getShape() != idxType.getShape() ||
      !idxType.getElementType().isSignlessInteger(64) || outType.getRank() != xType.getRank() ||
      outType.getElementType() != xType.getElementType())
    return op->emitOpError("invalid MaxUnpool tensor shapes or types");

  ArrayRef<int64_t> inShape = xType.getShape(), outShape = outType.getShape();
  int64_t rank = xType.getRank(), spatialRank = rank - 2;
  auto kernelAttr = p.list("kernel_shape");
  if (!kernelAttr || int64_t(kernelAttr.size()) != spatialRank)
    return op->emitOpError("MaxUnpool requires kernel_shape matching spatial rank");
  SmallVector<int64_t> kernel(kernelAttr.asArrayRef());
  SmallVector<int64_t> strides(spatialRank, 1), pads(2 * spatialRank, 0);
  if (auto sAttr = p.list("strides")) {
    if (int64_t(sAttr.size()) != spatialRank)
      return op->emitOpError("invalid MaxUnpool strides");
    strides.assign(sAttr.asArrayRef().begin(), sAttr.asArrayRef().end());
  }
  if (auto pAttr = p.list("pads")) {
    if (int64_t(pAttr.size()) != 2 * spatialRank)
      return op->emitOpError("invalid MaxUnpool pads");
    pads.assign(pAttr.asArrayRef().begin(), pAttr.asArrayRef().end());
  }

  SmallVector<int64_t> inferred(inShape);
  for (int64_t d = 0; d < spatialRank; ++d) {
    if (kernel[d] <= 0 || strides[d] <= 0)
      return op->emitOpError("invalid MaxUnpool kernel or stride");
    __int128 extent = __int128(inShape[2 + d] - 1) * strides[d] + kernel[d] - pads[d] - pads[spatialRank + d];
    if (extent < 0 || extent > std::numeric_limits<int64_t>::max())
      return op->emitOpError("invalid inferred MaxUnpool extent");
    inferred[2 + d] = int64_t(extent);
  }
  auto inferredVolOr = checkedVolume(inferred);
  if (failed(inferredVolOr))
    return op->emitOpError("inferred MaxUnpool volume overflow");
  int64_t inferredVol = *inferredVolOr;
  if (!outShapePtr && ArrayRef<int64_t>(inferred) != outShape)
    return op->emitOpError("inconsistent inferred MaxUnpool output shape");

  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  Value no = words.constant(0), yes = words.constant(1);
  if (outShapePtr) {
    auto st = dyn_cast<RankedTensorType>(outShapePtr->logical);
    if (!st || !st.hasStaticShape() || st.getRank() != 1 || outShapePtr->capacity != rank ||
        !st.getElementType().isInteger())
      return op->emitOpError("invalid MaxUnpool output_shape operand");
    for (int64_t d = 0; d < rank; ++d) {
      DeviceValue dimVal = outShapePtr->read(moves, loc, SmallVector<int64_t>(lanes, d));
      if (!dimVal.high) {
        Value neg = words.less(dimVal.low, no);
        dimVal.high = arith::SelectOp::create(b, loc, words.mask(neg), words.constant(-1), no);
      }
      Value mismatch = arith::SubIOp::create(b, loc, yes, words.equal(dimVal, words.integer(outShape[d])));
      status.include(b, loc, mismatch, 1, 2);
    }
  }

  SmallVector<int64_t> outStrides(rank, 1);
  for (int64_t d = rank - 2; d >= 0; --d)
    outStrides[d] = outStrides[d + 1] * outShape[d + 1];

  bool sameGrid = (ArrayRef<int64_t>(inferred) == outShape);
  bool fastSplit = inferredVol <= std::numeric_limits<int32_t>::max() / 2;
  IntegerType i64Type = b.getI64Type();

  SmallVector<DeviceValue> destOffsets;
  SmallVector<Value> validIndices;
  destOffsets.reserve(x.capacity);
  validIndices.reserve(x.capacity);

  for (int64_t i = 0; i < x.capacity; ++i) {
    DeviceValue key = idx.read(moves, loc, SmallVector<int64_t>(lanes, i));
    Value valid = words.less(key, words.integer(inferredVol), /*isUnsigned=*/true);
    Value invalid = arith::SubIOp::create(b, loc, yes, valid);

    DeviceValue dest = key;
    if (!sameGrid) {
      dest = words.integer(0);
      if (fastSplit) {
        Value rem = key.low;
        for (int64_t d = rank - 1; d >= 0; --d) {
          Value coord;
          if (inferred[d] == 1) {
            coord = no;
          } else {
            std::tie(rem, coord) =
                splitOffset(b, loc, words, rem, words.constant(int32_t(inferred[d])), inferredVol + 1);
          }
          Value inAxis = words.less({coord, no}, words.integer(outShape[d]), /*isUnsigned=*/true);
          valid = arith::AndIOp::create(b, loc, valid, inAxis);
          dest = words.plus(dest, words.product({coord, no}, words.integer(outStrides[d])));
        }
      } else {
        DeviceValue rem = key;
        for (int64_t d = rank - 1; d >= 0; --d) {
          DeviceValue coord = words.integer(0);
          if (inferred[d] > 1) {
            DeviceValue radix = words.integer(inferred[d]);
            coord = words.divide(rem, radix, i64Type, /*remainder=*/true, /*fmod=*/false);
            rem = words.divide(rem, radix, i64Type, /*remainder=*/false, /*fmod=*/false);
          }
          Value inAxis = words.less(coord, words.integer(outShape[d]), /*isUnsigned=*/true);
          valid = arith::AndIOp::create(b, loc, valid, inAxis);
          dest = words.plus(dest, words.product(coord, words.integer(outStrides[d])));
        }
      }
      invalid = arith::SubIOp::create(b, loc, yes, valid);
    }
    status.include(b, loc, invalid, 1, 1);
    destOffsets.push_back(dest);
    validIndices.push_back(valid);
  }

  Type elem = outType.getElementType();
  Value blank = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, outType)));
  DeviceValue zeroOut(blank, elem.isInteger(64) || elem.isF64() ? blank : Value());
  auto i32Vec = cast<VectorType>(no.getType());

  for (int64_t start = 0; start < shape.capacity; start += lanes) {
    int64_t end = std::min(start + lanes, shape.capacity);
    SmallVector<int32_t> posLo(lanes, -1), posHi(lanes, -1);
    for (int64_t pos = start; pos < end; ++pos) {
      posLo[pos - start] = int32_t(pos);
      posHi[pos - start] = int32_t(uint64_t(pos) >> 32);
    }
    DeviceValue targetPos(
        arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(posLo))),
        arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(posHi))));

    DeviceValue acc = zeroOut;
    for (int64_t i = 0; i < x.capacity; ++i) {
      Value match = arith::AndIOp::create(b, loc, validIndices[i], words.equal(destOffsets[i], targetPos));
      DeviceValue val = x.read(moves, loc, SmallVector<int64_t>(lanes, i));
      acc = words.select(words.mask(match), val, acc);
    }
    output.push_back(acc);
  }
  return success();
}

LogicalResult DeviceEmitter::scatterCache(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                                          SmallVectorImpl<DeviceValue> &output) {
  DeviceParameters p(op, inputs);
  auto inputAt = [&](unsigned formal) -> const DeviceTensor * {
    int64_t pos = p.slot(formal);
    return pos >= 0 && size_t(pos) < inputs.size() ? &inputs[pos] : nullptr;
  };
  const DeviceTensor *pastPtr = inputAt(0), *updPtr = inputAt(1), *wiPtr = inputAt(2);
  if (!pastPtr || !updPtr)
    return op->emitOpError("TensorScatter requires past_cache and update operands");
  const DeviceTensor &past = *pastPtr, &upd = *updPtr;
  auto pastType = dyn_cast<RankedTensorType>(past.logical);
  auto updType = dyn_cast<RankedTensorType>(upd.logical);
  auto outType = dyn_cast<RankedTensorType>(shape.type);
  if (!pastType || !updType || !outType || !pastType.hasStaticShape() || !updType.hasStaticShape() ||
      !outType.hasStaticShape() || pastType != outType || pastType.getRank() < 2 ||
      updType.getRank() != pastType.getRank() || updType.getElementType() != pastType.getElementType())
    return op->emitOpError("invalid TensorScatter tensor shapes or types");

  int64_t rank = pastType.getRank();
  int64_t axis = p.integer("axis", -2);
  if (axis < 0)
    axis += rank;
  if (axis <= 0 || axis >= rank)
    return op->emitOpError("invalid TensorScatter axis");
  StringRef mode = p.text("mode", "linear");
  if (mode != "linear" && mode != "circular")
    return op->emitOpError("invalid TensorScatter mode");
  bool circular = mode == "circular";

  ArrayRef<int64_t> pShape = pastType.getShape(), uShape = updType.getShape();
  int64_t batches = pShape[0], axisLen = pShape[axis], updLen = uShape[axis];
  if (updLen > axisLen)
    return op->emitOpError("TensorScatter update exceeds cache extent");
  for (int64_t d = 0; d < rank; ++d)
    if (d != axis && pShape[d] != uShape[d])
      return op->emitOpError("inconsistent TensorScatter dimensions");

  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  Value no = words.constant(0), yes = words.constant(1);
  DeviceValue zero64 = words.integer(0);

  DeviceTensor startTable;
  if (wiPtr) {
    auto wt = dyn_cast<RankedTensorType>(wiPtr->logical);
    if (!wt || !wt.hasStaticShape() || wiPtr->capacity != batches || !wt.getElementType().isInteger())
      return op->emitOpError("invalid TensorScatter write_indices");
    IntegerType i64Type = b.getI64Type();
    for (int64_t first = 0; first < batches; first += lanes) {
      int64_t end = std::min(first + lanes, batches);
      DeviceValue s = wiPtr->at(first / lanes);
      if (!s.high) {
        Value neg = words.less(s.low, no);
        s.high = arith::SelectOp::create(b, loc, words.mask(neg), words.constant(-1), no);
      }
      Value bad = words.less(s, zero64);
      if (!circular)
        bad = arith::SelectOp::create(b, loc, words.mask(bad), yes, words.less(words.integer(axisLen - updLen), s));
      status.include(b, loc, bad, end - first, 1);
      if (circular) {
        if (axisLen <= 1) {
          s = zero64;
        } else if ((axisLen & (axisLen - 1)) == 0 && axisLen <= std::numeric_limits<int32_t>::max()) {
          s = {arith::AndIOp::create(b, loc, s.low, words.constant(int32_t(axisLen - 1))), no};
        } else {
          s = words.divide(s, words.integer(axisLen), i64Type, /*remainder=*/true, /*fmod=*/false);
        }
      }
      startTable.append(s);
    }
  } else {
    for (int64_t first = 0; first < batches; first += lanes)
      startTable.append(zero64);
  }

  if (!shape.capacity)
    return success();

  int64_t inner = 1;
  for (int64_t d = axis + 1; d < rank; ++d)
    inner *= pShape[d];
  int64_t batchStride = shape.capacity / batches;
  int64_t axisStride = axisLen * inner;
  int64_t updAxisStride = updLen * inner;
  auto i32Vec = cast<VectorType>(no.getType());

  for (int64_t start = 0; start < shape.capacity; start += lanes) {
    int64_t end = std::min(start + lanes, shape.capacity);
    DeviceValue acc = past.at(start / lanes);
    if (updLen == 0) {
      output.push_back(acc);
      continue;
    }
    SmallVector<int64_t> batchOffsets, kCoords, updBases;
    for (int64_t pos = start; pos < end; ++pos) {
      batchOffsets.push_back(pos / batchStride);
      kCoords.push_back((pos / inner) % axisLen);
      updBases.push_back((pos / axisStride) * updAxisStride + (pos % inner));
    }
    DeviceValue laneStart = startTable.read(moves, loc, batchOffsets);
    for (int64_t u = 0; u < updLen; ++u) {
      SmallVector<int32_t> wantLo(lanes, -1), wantHi(lanes, -1);
      SmallVector<int64_t> updOffsets;
      for (size_t l = 0; l < batchOffsets.size(); ++l) {
        updOffsets.push_back(updBases[l] + u * inner);
        int64_t k = kCoords[l];
        int64_t want = -1;
        if (circular)
          want = (k - u % axisLen + axisLen) % axisLen;
        else if (k >= u && k - u <= axisLen - updLen)
          want = k - u;
        wantLo[l] = int32_t(want);
        wantHi[l] = int32_t(uint64_t(want) >> 32);
      }
      DeviceValue wantStart(
          arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(wantLo))),
          arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(wantHi))));
      Value match = words.mask(words.equal(laneStart, wantStart));
      DeviceValue cand = upd.read(moves, loc, updOffsets);
      acc = words.select(match, cand, acc);
    }
    output.push_back(acc);
  }
  return success();
}
} // namespace tspc::ir
