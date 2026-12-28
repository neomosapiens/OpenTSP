#include "DeviceStableHlo.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/StringSwitch.h"
#include <algorithm>

using namespace mlir;

namespace tspc::ir {

using namespace tspc::ir::hlo;

namespace {

// Dynamic flat write into an array of DeviceTensor elements stored chunk-by-chunk
void updateDynamicChunked(DeviceEmitter &device, Location loc, DeviceTensor &buf, DeviceValue targetFlatIdx,
                          Value activePred, DeviceValue newVal) {
  OpBuilder &b = device.b;
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  DeviceTensor updated;
  updated.logical = buf.logical;
  updated.capacity = buf.capacity;
  for (int64_t start = 0; start < buf.capacity; start += lanes) {
    int64_t end = std::min(buf.capacity, start + lanes);
    SmallVector<int64_t> laneCoords(end - start);
    for (int64_t i = start; i < end; ++i)
      laneCoords[i - start] = i;
    DeviceValue laneIdx = emitLaneI64Vec(b, loc, lanes, laneCoords);
    Value hit = arith::MulIOp::create(b, loc, activePred, w.equal(laneIdx, targetFlatIdx));
    updated.append(w.select(w.mask(hit), newVal, buf.at(start / lanes)));
  }
  buf = std::move(updated);
}

Type selectContractCalcElem(OpBuilder &b, Type outElem, Type lhsElem, Type rhsElem, bool forceF32) {
  auto qOut = dyn_cast<quant::QuantizedType>(outElem);
  auto qLhs = dyn_cast<quant::QuantizedType>(lhsElem);
  auto qRhs = dyn_cast<quant::QuantizedType>(rhsElem);
  bool anyQuantF64 = (qOut && qOut.getExpressedType().isF64()) ||
                     (qLhs && qLhs.getExpressedType().isF64()) ||
                     (qRhs && qRhs.getExpressedType().isF64());
  if (qOut)
    return anyQuantF64 ? b.getF64Type() : qOut.getExpressedType();
  if (qLhs || qRhs)
    return (anyQuantF64 || outElem.isF64())
               ? b.getF64Type()
               : (qLhs ? qLhs.getExpressedType() : qRhs.getExpressedType());
  Type calcElem = storageElem(outElem);
  if (calcElem.isBF16() || compactFloat(calcElem) || forceF32)
    return b.getF32Type();
  if (auto it = dyn_cast<IntegerType>(calcElem); it && it.getWidth() < 32)
    return IntegerType::get(b.getContext(), 32, it.isUnsigned() ? IntegerType::Unsigned : IntegerType::Signed);
  return calcElem;
}

FailureOr<DeviceValue> dequantizeOrConvert(OpBuilder &b, Operation *op, int64_t lanes, Type srcElem, Type calcElem,
                                           DeviceValue val, ArrayRef<int64_t> axIdx = {}) {
  if (auto qp = dyn_cast<quant::UniformQuantizedPerAxisType>(srcElem)) {
    Value sc, zp;
    DeviceValue sc64, zp64;
    buildPerAxisScaleZpVectors(b, op->getLoc(), lanes, qp, axIdx, sc, zp, sc64, zp64);
    return dequantizeVec(b, op, lanes, srcElem, calcElem, val, sc, zp, sc64, zp64);
  }
  if (isa<quant::QuantizedType>(srcElem))
    return dequantizeVec(b, op, lanes, srcElem, calcElem, val);
  return convertHloValue(b, op, lanes, srcElem, calcElem, val);
}

FailureOr<DeviceValue> quantizeOrConvert(OpBuilder &b, Operation *op, int64_t lanes, Type calcElem, Type outElem,
                                         DeviceValue val, int64_t start, int64_t end, ArrayRef<int64_t> outShape) {
  if (auto qp = dyn_cast<quant::UniformQuantizedPerAxisType>(outElem)) {
    SmallVector<int64_t> axIdx(end - start);
    int64_t qDim = qp.getQuantizedDimension();
    for (int64_t oi = start; oi < end; ++oi)
      axIdx[oi - start] = unflattenIndex(oi, outShape)[qDim];
    Value sc, zp;
    DeviceValue sc64, zp64;
    buildPerAxisScaleZpVectors(b, op->getLoc(), lanes, qp, axIdx, sc, zp, sc64, zp64);
    return quantizeVec(b, op, lanes, calcElem, outElem, val, sc, zp, sc64, zp64);
  }
  if (isa<quant::QuantizedType>(outElem))
    return quantizeVec(b, op, lanes, calcElem, outElem, val);
  return convertHloValue(b, op, lanes, calcElem, outElem, val);
}

void buildDynamicPerAxisScaleZp(OpBuilder &b, Location loc, int64_t lanes, quant::UniformQuantizedPerAxisType qp,
                                DeviceValue coord, int64_t dimExtent, Value &scaleVec, Value &zpVec,
                                DeviceValue &scaleF64, DeviceValue &zpF64) {
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  ArrayRef<double> scales = qp.getScales();
  ArrayRef<int64_t> zps = qp.getZeroPoints();
  bool need64 = qp.getExpressedType().isF64() || qp.getStorageTypeIntegralWidth() == 32;
  scaleVec = fp.constant(scales.empty() ? 1.0f : float(scales[0]));
  zpVec = fp.constant(zps.empty() ? 0.0f : float(zps[0]));
  if (need64) {
    scaleF64 = w.integer(llvm::bit_cast<int64_t>(scales.empty() ? 1.0 : scales[0]));
    zpF64 = w.integer(llvm::bit_cast<int64_t>(zps.empty() ? 0.0 : double(zps[0])));
  }
  int64_t bound = std::min<int64_t>({dimExtent, int64_t(scales.size()), int64_t(zps.size())});
  for (int64_t k = 1; k < bound; ++k) {
    Value hit = w.mask(w.equal(coord, w.integer(k)));
    scaleVec = arith::SelectOp::create(b, loc, hit, fp.constant(float(scales[k])), scaleVec);
    zpVec = arith::SelectOp::create(b, loc, hit, fp.constant(float(zps[k])), zpVec);
    if (need64) {
      scaleF64 = w.select(hit, w.integer(llvm::bit_cast<int64_t>(scales[k])), scaleF64);
      zpF64 = w.select(hit, w.integer(llvm::bit_cast<int64_t>(double(zps[k]))), zpF64);
    }
  }
}

static bool isSupportedDotPrecisionType(Type t) {
  if (!t)
    return false;
  if (t.isF16() || t.isBF16() || t.isF32() || t.isF64() || isa<FloatTF32Type>(t))
    return true;
  if (isa<Float8E4M3FNType, Float8E5M2Type, Float8E4M3FNUZType, Float8E5M2FNUZType>(t))
    return true;
  if (auto it = dyn_cast<IntegerType>(t))
    return it.getWidth() == 32 || it.getWidth() == 64;
  return false;
}

static bool isSupportedDotAccumType(Type t) {
  if (!t || isa<FloatTF32Type>(t))
    return false;
  if (t.isF16() || t.isBF16() || t.isF32() || t.isF64())
    return true;
  if (auto it = dyn_cast<IntegerType>(t))
    return it.getWidth() == 32 || it.getWidth() == 64;
  return false;
}

static FailureOr<DeviceValue> roundDotOperand(OpBuilder &b, Operation *op, int64_t lanes, Type srcElem,
                                              Type precType, Type calcElem, DeviceValue val,
                                              ArrayRef<int64_t> axIdx = {}) {
  bool isTf32 = isa<FloatTF32Type>(precType);
  Type targetType = isTf32 ? Type(b.getF32Type()) : precType;
  if (!isSupportedDotPrecisionType(precType))
    return op->emitOpError("unsupported dot_general precision type ") << precType;
  if (isa<quant::QuantizedType>(srcElem)) {
    auto dq = dequantizeOrConvert(b, op, lanes, srcElem, targetType, val, axIdx);
    if (failed(dq))
      return failure();
    if (isTf32)
      dq->low = roundF32ToTf32(b, op->getLoc(), lanes, *dq);
    if (targetType == calcElem)
      return *dq;
    return convertHloValue(b, op, lanes, targetType, calcElem, *dq);
  }
  auto narrowed = convertHloValue(b, op, lanes, srcElem, targetType, val);
  if (failed(narrowed))
    return failure();
  if (isTf32)
    narrowed->low = roundF32ToTf32(b, op->getLoc(), lanes, *narrowed);
  if (targetType == calcElem)
    return *narrowed;
  return convertHloValue(b, op, lanes, targetType, calcElem, *narrowed);
}

static Value nonFinitePredF32(OpBuilder &b, Location loc, int64_t lanes, Value f32) {
  DeviceFloat fp(b, loc, lanes);
  return arith::AddIOp::create(b, loc, fp.isInf(f32, /*negative=*/true, /*positive=*/true), fp.isNaN(f32));
}

static FailureOr<SmallVector<DeviceValue, 3>> splitDotComponents(OpBuilder &b, Operation *op, int64_t lanes,
                                                                 Type srcElem, Type precType, DeviceValue val,
                                                                 int64_t count, ArrayRef<int64_t> axIdx = {}) {
  Location loc = op->getLoc();
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  DeviceValue zeroF32(fp.constant(0.0f));
  bool isTf32 = isa<FloatTF32Type>(precType);
  SmallVector<DeviceValue, 3> comps;
  auto cur = dequantizeOrConvert(b, op, lanes, srcElem, b.getF32Type(), val, axIdx);
  if (failed(cur))
    return failure();
  DeviceValue rem = *cur;
  for (int64_t i = 0; i < count; ++i) {
    DeviceValue hi;
    if (isTf32) {
      hi = DeviceValue(roundF32ToTf32(b, loc, lanes, rem));
    } else {
      auto bf = convertHloValue(b, op, lanes, b.getF32Type(), b.getBF16Type(), rem);
      if (failed(bf))
        return failure();
      auto unpacked = convertHloValue(b, op, lanes, b.getBF16Type(), b.getF32Type(), *bf);
      if (failed(unpacked))
        return failure();
      hi = *unpacked;
    }
    comps.push_back(hi);
    if (i + 1 < count) {
      Value nonFin = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, nonFinitePredF32(b, loc, lanes, rem.low), w.constant(0));
      auto nextRem = emitHloBinary(b, op, lanes, "sub", b.getF32Type(), rem, hi);
      if (failed(nextRem))
        return failure();
      rem = w.select(nonFin, zeroF32, *nextRem);
    }
  }
  return comps;
}

Lowered lowerDotGeneral(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  (void)blk;
  const DeviceTensor &lhs = inputs[0], &rhs = inputs[1];
  auto lhsType = cast<RankedTensorType>(lhs.logical);
  auto rhsType = cast<RankedTensorType>(rhs.logical);
  auto outType = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> lhsShape = lhsType.getShape(), rhsShape = rhsType.getShape(), outShape = outType.getShape();
  auto lhsStrides = rowMajorStrides(lhsShape), rhsStrides = rowMajorStrides(rhsShape);

  DotDimNumbers dn;
  DotAlgorithm alg;
  if (op->getName().getStringRef() == "stablehlo.dot") {
    int64_t r = lhsType.getRank();
    dn.lhsContracting.push_back(r - 1);
    dn.rhsContracting.push_back(0);
  } else {
    auto dnOpt = parseDotDimNumbers(op);
    if (!dnOpt)
      return op->emitOpError("missing or malformed typed dot_dimension_numbers attribute");
    dn = *dnOpt;
    alg = parseDotAlgorithm(op);
  }

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  Type outElem = outType.getElementType();
  Type lhsElem = lhsType.getElementType(), rhsElem = rhsType.getElementType();

  bool splitX3 = false, splitX6 = false, splitX9 = false;
  Type calcElem;
  if (alg.present) {
    if (alg.malformed)
      return op->emitOpError("malformed dot_general algorithm attribute (expected stablehlo.dot_algorithm)");
    if (!isSupportedDotPrecisionType(alg.lhsPrecisionType) || !isSupportedDotPrecisionType(alg.rhsPrecisionType))
      return op->emitOpError("unsupported dot_general algorithm precision types: ")
             << alg.lhsPrecisionType << ", " << alg.rhsPrecisionType;
    if (!isSupportedDotAccumType(alg.accumulationType))
      return op->emitOpError("unsupported dot_general algorithm accumulation_type: ") << alg.accumulationType;
    calcElem = alg.accumulationType;
    bool isBf16Pair = alg.lhsPrecisionType.isBF16() && alg.rhsPrecisionType.isBF16();
    bool isTf32Pair = isa<FloatTF32Type>(alg.lhsPrecisionType) && isa<FloatTF32Type>(alg.rhsPrecisionType);
    if (alg.lhsComponentCount == 1 && alg.rhsComponentCount == 1 && alg.numPrimitiveOperations == 1) {
      // Single-primitive path supported directly for all resolved precision/accumulation types (incl. FP8).
    } else if ((isBf16Pair || isTf32Pair) && alg.accumulationType.isF32() &&
               ((alg.lhsComponentCount == 2 && alg.rhsComponentCount == 2) ||
                (alg.lhsComponentCount == 1 && alg.rhsComponentCount == 1)) &&
               alg.numPrimitiveOperations == 3) {
      splitX3 = true;
    } else if (isBf16Pair && alg.accumulationType.isF32() &&
               ((alg.lhsComponentCount == 3 && alg.rhsComponentCount == 3) ||
                (alg.lhsComponentCount == 1 && alg.rhsComponentCount == 1)) &&
               alg.numPrimitiveOperations == 6) {
      splitX6 = true;
    } else if (isBf16Pair && alg.accumulationType.isF32() &&
               ((alg.lhsComponentCount == 3 && alg.rhsComponentCount == 3) ||
                (alg.lhsComponentCount == 1 && alg.rhsComponentCount == 1)) &&
               alg.numPrimitiveOperations == 9) {
      splitX9 = true;
    } else {
      return op->emitOpError("unsupported dot_general algorithm decomposition: lhs_components=")
             << alg.lhsComponentCount << " rhs_components=" << alg.rhsComponentCount
             << " num_primitive_operations=" << alg.numPrimitiveOperations;
    }
  } else {
    calcElem = selectContractCalcElem(b, outElem, lhsElem, rhsElem, /*forceF32=*/false);
  }

  SmallVector<int64_t, 4> lhsFree, rhsFree;
  for (int64_t d = 0; d < lhsType.getRank(); ++d)
    if (!llvm::is_contained(dn.lhsBatching, d) && !llvm::is_contained(dn.lhsContracting, d))
      lhsFree.push_back(d);
  for (int64_t d = 0; d < rhsType.getRank(); ++d)
    if (!llvm::is_contained(dn.rhsBatching, d) && !llvm::is_contained(dn.rhsContracting, d))
      rhsFree.push_back(d);

  SmallVector<int64_t, 4> contractShape;
  int64_t kTotal = 1;
  for (int64_t d : dn.lhsContracting) {
    contractShape.push_back(lhsShape[d]);
    kTotal *= lhsShape[d];
  }

  auto qpLhs = dyn_cast<quant::UniformQuantizedPerAxisType>(lhsElem);
  auto qpRhs = dyn_cast<quant::UniformQuantizedPerAxisType>(rhsElem);

  int64_t outCap = tensorCapacity(outType);
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  if (!outCap)
    return DeviceResults{std::move(out)};

  size_t numBatch = dn.lhsBatching.size();
  size_t numLhsFree = lhsFree.size();

  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    DeviceValue acc = emitZeroValue(b, loc, lanes, calcElem);
    for (int64_t k = 0; k < kTotal; ++k) {
      auto kCoords = unflattenIndex(k, contractShape);
      SmallVector<int64_t> lOff, rOff, lAxIdx, rAxIdx;
      for (int64_t oi = start; oi < end; ++oi) {
        auto oc = unflattenIndex(oi, outShape);
        SmallVector<int64_t, 6> lc(lhsShape.size(), 0), rc(rhsShape.size(), 0);
        for (size_t i = 0; i < numBatch; ++i) {
          lc[dn.lhsBatching[i]] = oc[i];
          rc[dn.rhsBatching[i]] = oc[i];
        }
        for (size_t i = 0; i < numLhsFree; ++i)
          lc[lhsFree[i]] = oc[numBatch + i];
        for (size_t i = 0; i < rhsFree.size(); ++i)
          rc[rhsFree[i]] = oc[numBatch + numLhsFree + i];
        for (size_t i = 0; i < dn.lhsContracting.size(); ++i) {
          lc[dn.lhsContracting[i]] = kCoords[i];
          rc[dn.rhsContracting[i]] = kCoords[i];
        }
        lOff.push_back(flattenCoords(lc, lhsStrides));
        rOff.push_back(flattenCoords(rc, rhsStrides));
        if (qpLhs)
          lAxIdx.push_back(lc[qpLhs.getQuantizedDimension()]);
        if (qpRhs)
          rAxIdx.push_back(rc[qpRhs.getQuantizedDimension()]);
      }
      DeviceValue lv = lhs.read(device.moves, loc, lOff);
      DeviceValue rv = rhs.read(device.moves, loc, rOff);
      if (splitX3 || splitX6 || splitX9) {
        int64_t count = (splitX6 || splitX9) ? 3 : 2;
        auto ls = splitDotComponents(b, op, lanes, lhsElem, alg.lhsPrecisionType, lv, count, lAxIdx);
        auto rs = splitDotComponents(b, op, lanes, rhsElem, alg.rhsPrecisionType, rv, count, rAxIdx);
        if (failed(ls) || failed(rs))
          return failure();
        DeviceWords w(b, loc, lanes);
        DeviceFloat fp(b, loc, lanes);
        DeviceValue zeroF32(fp.constant(0.0f));
        Value anyNonFinPred = arith::AddIOp::create(
            b, loc, nonFinitePredF32(b, loc, lanes, (*ls)[0].low), nonFinitePredF32(b, loc, lanes, (*rs)[0].low));
        Value anyNonFin = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, anyNonFinPred, w.constant(0));
        SmallVector<std::pair<int64_t, int64_t>, 9> terms;
        if (splitX9)
          terms = {{0, 0}, {0, 1}, {1, 0}, {0, 2}, {2, 0}, {1, 1}, {1, 2}, {2, 1}, {2, 2}};
        else if (splitX6)
          terms = {{0, 0}, {0, 1}, {1, 0}, {0, 2}, {2, 0}, {1, 1}};
        else
          terms = {{0, 0}, {0, 1}, {1, 0}};
        for (auto [li, ri] : terms) {
          auto prod = emitHloBinary(b, op, lanes, "mul", calcElem, (*ls)[li], (*rs)[ri]);
          if (failed(prod))
            return failure();
          DeviceValue term = (li == 0 && ri == 0) ? *prod : w.select(anyNonFin, zeroF32, *prod);
          auto sum = emitHloBinary(b, op, lanes, "add", calcElem, acc, term);
          if (failed(sum))
            return failure();
          acc = *sum;
        }
      } else if (alg.present) {
        auto lc = roundDotOperand(b, op, lanes, lhsElem, alg.lhsPrecisionType, calcElem, lv, lAxIdx);
        auto rc = roundDotOperand(b, op, lanes, rhsElem, alg.rhsPrecisionType, calcElem, rv, rAxIdx);
        if (failed(lc) || failed(rc))
          return failure();
        auto prod = emitHloBinary(b, op, lanes, "mul", calcElem, *lc, *rc);
        if (failed(prod))
          return failure();
        auto sum = emitHloBinary(b, op, lanes, "add", calcElem, acc, *prod);
        if (failed(sum))
          return failure();
        acc = *sum;
      } else {
        FailureOr<DeviceValue> lc = dequantizeOrConvert(b, op, lanes, lhsElem, calcElem, lv, lAxIdx);
        FailureOr<DeviceValue> rc = dequantizeOrConvert(b, op, lanes, rhsElem, calcElem, rv, rAxIdx);
        if (failed(lc) || failed(rc))
          return failure();
        auto prod = emitHloBinary(b, op, lanes, "mul", calcElem, *lc, *rc);
        if (failed(prod))
          return failure();
        auto sum = emitHloBinary(b, op, lanes, "add", calcElem, acc, *prod);
        if (failed(sum))
          return failure();
        acc = *sum;
      }
    }
    FailureOr<DeviceValue> finalVal = quantizeOrConvert(b, op, lanes, calcElem, outElem, acc, start, end, outShape);
    if (failed(finalVal))
      return failure();
    out.append(*finalVal);
  }
  return DeviceResults{std::move(out)};
}

Lowered lowerConvolution(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs,
                         bool dynamic) {
  (void)blk;
  const DeviceTensor &lhs = inputs[0], &rhs = inputs[1];
  auto lhsType = cast<RankedTensorType>(lhs.logical);
  auto rhsType = cast<RankedTensorType>(rhs.logical);
  auto outType = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> lhsShape = lhsType.getShape(), rhsShape = rhsType.getShape(), outShape = outType.getShape();
  auto lhsStrides = rowMajorStrides(lhsShape), rhsStrides = rowMajorStrides(rhsShape);

  auto dnOpt = parseConvDimNumbers(op);
  if (!dnOpt)
    return op->emitOpError("missing or malformed convolution dimension_numbers");
  ConvDimNumbers dn = *dnOpt;
  size_t sRank = dn.inputSpatial.size();
  SmallVector<int64_t, 6> ones(sRank, 1);
  auto strides = getI64AttrList(op, "window_strides", ones);
  auto lhsDil = getI64AttrList(op, "lhs_dilation", ones);
  auto rhsDil = getI64AttrList(op, "rhs_dilation", ones);
  SmallVector<bool, 6> falseList(sRank, false);
  auto reversal = getBoolAttrList(op, "window_reversal", falseList);
  int64_t featGroups = getIntAttr(op, "feature_group_count").value_or(1);
  int64_t batchGroups = getIntAttr(op, "batch_group_count").value_or(1);

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);

  SmallVector<std::pair<int64_t, int64_t>, 6> staticPads;
  SmallVector<DeviceValue> dynPadLow;
  if (dynamic) {
    const DeviceTensor &pT = inputs[2];
    for (size_t s = 0; s < sRank; ++s) {
      auto pVal = convertHloValue(b, op, lanes, getElementTypeOrSelf(pT.logical), b.getI64Type(),
                                  pT.read(device.moves, loc, SmallVector<int64_t>(lanes, int64_t(2 * s))));
      if (failed(pVal))
        return failure();
      dynPadLow.push_back(*pVal);
    }
  } else {
    staticPads = getPaddingPairs(op, "padding", sRank);
  }

  SmallVector<int64_t, 6> kShape;
  int64_t kVol = 1;
  for (size_t s = 0; s < sRank; ++s) {
    int64_t dim = rhsShape[dn.kernelSpatial[s]];
    kShape.push_back(dim);
    kVol *= dim;
  }
  int64_t kInChan = rhsShape[dn.kernelInput];
  int64_t outChan = outShape[dn.outputFeature];
  int64_t outBatches = outShape[dn.outputBatch];
  int64_t outChanPerFeatGrp = featGroups ? (outChan / featGroups) : outChan;
  int64_t outChanPerBatchGrp = batchGroups ? (outChan / batchGroups) : outChan;

  Type outElem = outType.getElementType();
  Type lhsElem = lhsType.getElementType(), rhsElem = rhsType.getElementType();
  Type calcElem = selectContractCalcElem(b, outElem, lhsElem, rhsElem, false);
  auto qpLhs = dyn_cast<quant::UniformQuantizedPerAxisType>(lhsElem);
  auto qpRhs = dyn_cast<quant::UniformQuantizedPerAxisType>(rhsElem);

  int64_t outCap = tensorCapacity(outType);
  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  if (!outCap)
    return DeviceResults{std::move(out)};

  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    DeviceValue acc = emitZeroValue(b, loc, lanes, calcElem);
    for (int64_t ki = 0; ki < kVol; ++ki) {
      auto kc = unflattenIndex(ki, kShape);
      for (int64_t cIn = 0; cIn < kInChan; ++cIn) {
        if (!dynamic) {
          SmallVector<int64_t> lOff, rOff, lAxIdx, rAxIdx;
          SmallVector<int32_t> valid(lanes, 0);
          for (int64_t oi = start; oi < end; ++oi) {
            auto oc = unflattenIndex(oi, outShape);
            int64_t co = oc[dn.outputFeature];
            int64_t bo = oc[dn.outputBatch];
            int64_t bg = (batchGroups > 1) ? (co / outChanPerBatchGrp) : 0;
            int64_t fg = (featGroups > 1) ? (co / outChanPerFeatGrp) : 0;

            SmallVector<int64_t, 6> lc(lhsShape.size(), 0), rc(rhsShape.size(), 0);
            lc[dn.inputBatch] = bg * outBatches + bo;
            lc[dn.inputFeature] = fg * kInChan + cIn;
            rc[dn.kernelOutput] = co;
            rc[dn.kernelInput] = cIn;

            bool ok = true;
            for (size_t s = 0; s < sRank; ++s) {
              int64_t ks = reversal[s] ? (kShape[s] - 1 - kc[s]) : kc[s];
              rc[dn.kernelSpatial[s]] = ks;
              int64_t pos = oc[dn.outputSpatial[s]] * strides[s] - staticPads[s].first + kc[s] * rhsDil[s];
              if (pos < 0 || pos % lhsDil[s] != 0) {
                ok = false;
                break;
              }
              int64_t si = pos / lhsDil[s];
              int64_t inDim = lhsShape[dn.inputSpatial[s]];
              if (si < 0 || si >= inDim) {
                ok = false;
                break;
              }
              lc[dn.inputSpatial[s]] = si;
            }
            valid[oi - start] = ok ? 1 : 0;
            lOff.push_back(ok ? flattenCoords(lc, lhsStrides) : 0);
            rOff.push_back(flattenCoords(rc, rhsStrides));
            if (qpLhs)
              lAxIdx.push_back(ok ? lc[qpLhs.getQuantizedDimension()] : 0);
            if (qpRhs)
              rAxIdx.push_back(rc[qpRhs.getQuantizedDimension()]);
          }
          DeviceValue lv = lhs.read(device.moves, loc, lOff);
          DeviceValue rv = rhs.read(device.moves, loc, rOff);
          auto lc = dequantizeOrConvert(b, op, lanes, lhsElem, calcElem, lv, lAxIdx);
          auto rc = dequantizeOrConvert(b, op, lanes, rhsElem, calcElem, rv, rAxIdx);
          if (failed(lc) || failed(rc))
            return failure();
          auto prod = emitHloBinary(b, op, lanes, "mul", calcElem, *lc, *rc);
          if (failed(prod))
            return failure();
          Value vMask = w.mask(emitLaneVec(b, loc, lanes, valid).low);
          DeviceValue zero = emitZeroValue(b, loc, lanes, calcElem);
          auto sum = emitHloBinary(b, op, lanes, "add", calcElem, acc, w.select(vMask, *prod, zero));
          if (failed(sum))
            return failure();
          acc = *sum;
        } else {
          // Dynamic padding path: compute flat input offset dynamically per spatial dim
          DeviceValue lFlat = w.integer(0);
          SmallVector<int64_t> rOff, lAxIdx, rAxIdx;
          SmallVector<int64_t> fixedBase(end - start, 0);
          for (int64_t oi = start; oi < end; ++oi) {
            auto oc = unflattenIndex(oi, outShape);
            int64_t co = oc[dn.outputFeature];
            int64_t bo = oc[dn.outputBatch];
            int64_t bg = (batchGroups > 1) ? (co / outChanPerBatchGrp) : 0;
            int64_t fg = (featGroups > 1) ? (co / outChanPerFeatGrp) : 0;
            SmallVector<int64_t, 6> rc(rhsShape.size(), 0);
            rc[dn.kernelOutput] = co;
            rc[dn.kernelInput] = cIn;
            for (size_t s = 0; s < sRank; ++s)
              rc[dn.kernelSpatial[s]] = reversal[s] ? (kShape[s] - 1 - kc[s]) : kc[s];
            rOff.push_back(flattenCoords(rc, rhsStrides));
            int64_t lBatch = bg * outBatches + bo;
            int64_t lFeat = fg * kInChan + cIn;
            fixedBase[oi - start] = lBatch * lhsStrides[dn.inputBatch] + lFeat * lhsStrides[dn.inputFeature];
            if (qpLhs && (qpLhs.getQuantizedDimension() == dn.inputBatch ||
                          qpLhs.getQuantizedDimension() == dn.inputFeature)) {
              lAxIdx.push_back(qpLhs.getQuantizedDimension() == dn.inputBatch ? lBatch : lFeat);
            }
            if (qpRhs)
              rAxIdx.push_back(rc[qpRhs.getQuantizedDimension()]);
          }
          lFlat = emitLaneI64Vec(b, loc, lanes, fixedBase);
          Value inBounds = w.constant(1);
          DeviceValue dynQCoord;
          bool hasDynSpatialQ = false;
          for (size_t s = 0; s < sRank; ++s) {
            SmallVector<int64_t> posNoPad(end - start);
            for (int64_t oi = start; oi < end; ++oi)
              posNoPad[oi - start] = unflattenIndex(oi, outShape)[dn.outputSpatial[s]] * strides[s] + kc[s] * rhsDil[s];
            DeviceValue pos = w.plus(emitLaneI64Vec(b, loc, lanes, posNoPad), w.negate(dynPadLow[s]));
            DeviceValue dil = w.integer(lhsDil[s]);
            Value ge0 = arith::SubIOp::create(b, loc, w.constant(1), w.less(pos, w.integer(0), false));
            DeviceValue si = lhsDil[s] == 1 ? pos : w.divide(pos, dil, b.getI64Type(), false, true);
            Value exact = lhsDil[s] == 1 ? w.constant(1) : w.equal(w.divide(pos, dil, b.getI64Type(), true, true), w.integer(0));
            Value ltDim = w.less(si, w.integer(lhsShape[dn.inputSpatial[s]]), false);
            inBounds = arith::MulIOp::create(b, loc, inBounds, arith::MulIOp::create(b, loc, arith::MulIOp::create(b, loc, ge0, exact), ltDim));
            lFlat = w.plus(lFlat, w.product(si, w.integer(lhsStrides[dn.inputSpatial[s]])));
            if (qpLhs && qpLhs.getQuantizedDimension() == dn.inputSpatial[s]) {
              dynQCoord = si;
              hasDynSpatialQ = true;
            }
          }
          DeviceValue zero = emitZeroValue(b, loc, lanes, lhsElem);
          auto lv = readDynamicIndexed(device, loc, lhs, w.select(w.mask(inBounds), lFlat, w.integer(0)), end - start, zero);
          if (failed(lv))
            return failure();
          DeviceValue rv = rhs.read(device.moves, loc, rOff);
          FailureOr<DeviceValue> lc;
          if (hasDynSpatialQ) {
            DeviceValue safeCoord = w.select(w.mask(inBounds), dynQCoord, w.integer(0));
            Value lSc, lZp;
            DeviceValue lSc64, lZp64;
            buildDynamicPerAxisScaleZp(b, loc, lanes, qpLhs, safeCoord, lhsShape[qpLhs.getQuantizedDimension()],
                                       lSc, lZp, lSc64, lZp64);
            lc = dequantizeVec(b, op, lanes, lhsElem, calcElem, *lv, lSc, lZp, lSc64, lZp64);
          } else {
            lc = dequantizeOrConvert(b, op, lanes, lhsElem, calcElem, *lv, lAxIdx);
          }
          auto rc = dequantizeOrConvert(b, op, lanes, rhsElem, calcElem, rv, rAxIdx);
          if (failed(lc) || failed(rc))
            return failure();
          auto prod = emitHloBinary(b, op, lanes, "mul", calcElem, *lc, *rc);
          if (failed(prod))
            return failure();
          DeviceValue zeroCalc = emitZeroValue(b, loc, lanes, calcElem);
          auto sum = emitHloBinary(b, op, lanes, "add", calcElem, acc, w.select(w.mask(inBounds), *prod, zeroCalc));
          if (failed(sum))
            return failure();
          acc = *sum;
        }
      }
    }
    auto finalVal = quantizeOrConvert(b, op, lanes, calcElem, outElem, acc, start, end, outShape);
    if (failed(finalVal))
      return failure();
    out.append(*finalVal);
  }
  return DeviceResults{std::move(out)};
}

Lowered lowerTriangularSolve(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  (void)blk;
  const DeviceTensor &aT = inputs[0], &bT = inputs[1];
  auto aType = cast<RankedTensorType>(aT.logical), bType = cast<RankedTensorType>(bT.logical);
  auto outType = cast<RankedTensorType>(op->getResult(0).getType());
  bool leftSide = getBoolAttr(op, "left_side", true);
  bool lower = getBoolAttr(op, "lower", true);
  bool unitDiag = getBoolAttr(op, "unit_diagonal", false);
  bool isTransposed = false;
  if (Attribute rawT = op->getAttr("transpose_a")) {
    auto tAttr = dyn_cast<stablehlo::TransposeAttr>(rawT);
    if (!tAttr)
      return op->emitOpError("malformed typed transpose_a attribute");
    switch (tAttr.getValue()) {
    case stablehlo::Transpose::NO_TRANSPOSE:
      isTransposed = false;
      break;
    case stablehlo::Transpose::TRANSPOSE:
    case stablehlo::Transpose::ADJOINT:
      isTransposed = true;
      break;
    case stablehlo::Transpose::TRANSPOSE_INVALID:
      return op->emitOpError("invalid transpose_a value TRANSPOSE_INVALID");
    }
  }
  bool opLower = (lower != isTransposed);

  ArrayRef<int64_t> aShape = aType.getShape(), bShape = bType.getShape();
  int64_t rank = bType.getRank();
  int64_t rows = bShape[rank - 2], cols = bShape[rank - 1];
  int64_t n = leftSide ? rows : cols;
  int64_t numRhs = leftSide ? cols : rows;
  int64_t batches = 1;
  for (int64_t d = 0; d < rank - 2; ++d)
    batches *= bShape[d];
  int64_t totalSystems = batches * numRhs;

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  Type elem = outType.getElementType();
  Type calcElem = elem.isF64() ? elem : b.getF32Type();
  int64_t outCap = tensorCapacity(outType);

  DeviceTensor out;
  out.logical = outType;
  out.capacity = outCap;
  if (!outCap)
    return DeviceResults{std::move(out)};

  // Store temporary solved values per (batch, rhs) batched across lanes!
  SmallVector<SmallVector<DeviceValue>> solvedChunks;
  int64_t numSysChunks = totalSystems / lanes + (totalSystems % lanes != 0);
  solvedChunks.resize(numSysChunks, SmallVector<DeviceValue>(n));

  for (int64_t sc = 0; sc < numSysChunks; ++sc) {
    int64_t sStart = sc * lanes, sEnd = std::min(totalSystems, sStart + lanes);
    auto getA = [&](int64_t i, int64_t j) -> FailureOr<DeviceValue> {
      int64_t ai = isTransposed ? j : i, aj = isTransposed ? i : j;
      SmallVector<int64_t> offsets;
      for (int64_t sys = sStart; sys < sEnd; ++sys) {
        int64_t bi = sys / numRhs;
        offsets.push_back((bi * n + ai) * n + aj);
      }
      return convertHloValue(b, op, lanes, elem, calcElem, aT.read(device.moves, loc, offsets));
    };
    auto getB = [&](int64_t stepIdx) -> FailureOr<DeviceValue> {
      SmallVector<int64_t> offsets;
      for (int64_t sys = sStart; sys < sEnd; ++sys) {
        int64_t bi = sys / numRhs, rhsIdx = sys % numRhs;
        int64_t r = leftSide ? stepIdx : rhsIdx;
        int64_t c = leftSide ? rhsIdx : stepIdx;
        offsets.push_back((bi * rows + r) * cols + c);
      }
      return convertHloValue(b, op, lanes, elem, calcElem, bT.read(device.moves, loc, offsets));
    };

    // Solve order:
    // leftSide == true: opLower -> forward (0..N-1), !opLower -> backward (N-1..0)
    // leftSide == false: opLower -> backward (N-1..0), !opLower -> forward (0..N-1)
    bool forward = (leftSide == opLower);
    for (int64_t step = 0; step < n; ++step) {
      int64_t cur = forward ? step : (n - 1 - step);
      auto bVal = getB(cur);
      if (failed(bVal))
        return failure();
      DeviceValue rhsAcc = *bVal;
      for (int64_t prev = 0; prev < step; ++prev) {
        int64_t k = forward ? prev : (n - 1 - prev);
        auto aVal = getA(leftSide ? cur : k, leftSide ? k : cur);
        if (failed(aVal))
          return failure();
        auto prod = emitHloBinary(b, op, lanes, "mul", calcElem, *aVal, solvedChunks[sc][k]);
        if (failed(prod))
          return failure();
        auto sub = emitHloBinary(b, op, lanes, "sub", calcElem, rhsAcc, *prod);
        if (failed(sub))
          return failure();
        rhsAcc = *sub;
      }
      if (!unitDiag) {
        auto diag = getA(cur, cur);
        if (failed(diag))
          return failure();
        auto div = emitHloBinary(b, op, lanes, "div", calcElem, rhsAcc, *diag);
        if (failed(div))
          return failure();
        rhsAcc = *div;
      }
      solvedChunks[sc][cur] = rhsAcc;
    }
  }

  // Reassemble [batches, rows, cols] from solvedChunks[sysChunk][step]!
  SmallVector<DeviceTensor, 4> chunkTensors(numSysChunks);
  // Actually each chunk holds n scalars? Wait: solvedChunks[sc][cur] holds (sEnd - sStart) lanes.
  // Flatten into linear DeviceTensors of capacity (numSysChunks * lanes * n) or use direct assemble per output window!
  SmallVector<DeviceTensor, 4> stepTensors(n);
  for (int64_t k = 0; k < n; ++k) {
    stepTensors[k].logical = RankedTensorType::get({totalSystems}, elem);
    stepTensors[k].capacity = totalSystems;
    for (int64_t sc = 0; sc < numSysChunks; ++sc) {
      auto v = convertHloValue(b, op, lanes, calcElem, elem, solvedChunks[sc][k]);
      if (failed(v))
        return failure();
      stepTensors[k].append(*v);
    }
  }
  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t end = std::min(outCap, start + lanes);
    SmallVector<std::pair<int64_t, int64_t>> refs;
    for (int64_t oi = start; oi < end; ++oi) {
      int64_t bi = oi / (rows * cols);
      int64_t rem = oi % (rows * cols);
      int64_t r = rem / cols, c = rem % cols;
      int64_t stepIdx = leftSide ? r : c;
      int64_t rhsIdx = leftSide ? c : r;
      refs.emplace_back(stepIdx, bi * numRhs + rhsIdx);
    }
    out.append(device.assemble(loc, stepTensors, refs));
  }
  return DeviceResults{std::move(out)};
}

Lowered lowerMap(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto outType = cast<RankedTensorType>(op->getResult(0).getType());
  int64_t cap = tensorCapacity(outType);
  Location loc = op->getLoc();
  auto &body = op->getRegion(0).front();
  DeviceResults elemTensors;
  for (int64_t i = 0; i < cap; ++i) {
    DeviceResults args;
    for (const DeviceTensor &in : inputs) {
      auto s = sliceSingleElement(device, loc, in, i);
      if (failed(s))
        return failure();
      args.push_back(std::move(*s));
    }
    auto res = blk.run(body, args, device.status.enabled);
    if (failed(res) || res->size() != 1)
      return op->emitOpError("invalid stablehlo.map body result");
    elemTensors.push_back(std::move(res->front()));
  }
  DeviceTensor out;
  out.logical = outType;
  out.capacity = cap;
  for (int64_t start = 0; start < cap; start += device.lanes) {
    int64_t end = std::min(cap, start + device.lanes);
    SmallVector<std::pair<int64_t, int64_t>> refs;
    for (int64_t i = start; i < end; ++i)
      refs.emplace_back(i, 0);
    out.append(device.assemble(loc, elemTensors, refs));
  }
  return DeviceResults{std::move(out)};
}

Lowered lowerReduce(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  size_t numOutputs = op->getNumResults();
  if (inputs.size() != 2 * numOutputs || numOutputs == 0)
    return op->emitOpError("invalid variadic reduce arity");
  auto dims = getI64AttrList(op, "dimensions");
  auto inType = cast<RankedTensorType>(inputs[0].logical);
  auto outType0 = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> inShape = inType.getShape(), outShape = outType0.getShape();
  auto inStrides = rowMajorStrides(inShape);

  SmallVector<int64_t, 6> redShape, keepAxes;
  int64_t redVol = 1;
  for (int64_t d : dims) {
    redShape.push_back(inShape[d]);
    redVol *= inShape[d];
  }
  for (int64_t d = 0; d < inType.getRank(); ++d)
    if (!llvm::is_contained(dims, d))
      keepAxes.push_back(d);

  int64_t outCap = tensorCapacity(outType0);
  Location loc = op->getLoc();
  auto &body = op->getRegion(0).front();
  SmallVector<DeviceResults, 2> buckets(numOutputs);

  for (int64_t oi = 0; oi < outCap; ++oi) {
    auto oc = unflattenIndex(oi, outShape);
    DeviceResults acc;
    for (size_t n = 0; n < numOutputs; ++n) {
      auto initS = sliceSingleElement(device, loc, inputs[numOutputs + n], 0);
      if (failed(initS))
        return failure();
      acc.push_back(std::move(*initS));
    }
    for (int64_t ri = 0; ri < redVol; ++ri) {
      auto rc = unflattenIndex(ri, redShape);
      SmallVector<int64_t, 6> ic(inShape.size(), 0);
      for (size_t i = 0; i < keepAxes.size(); ++i)
        ic[keepAxes[i]] = oc[i];
      for (size_t i = 0; i < dims.size(); ++i)
        ic[dims[i]] = rc[i];
      int64_t inFlat = flattenCoords(ic, inStrides);
      DeviceResults args(acc.begin(), acc.end());
      for (size_t n = 0; n < numOutputs; ++n) {
        auto s = sliceSingleElement(device, loc, inputs[n], inFlat);
        if (failed(s))
          return failure();
        args.push_back(std::move(*s));
      }
      auto next = blk.run(body, args, device.status.enabled);
      if (failed(next) || next->size() != numOutputs)
        return op->emitOpError("invalid stablehlo.reduce body result");
      acc = std::move(*next);
    }
    for (size_t n = 0; n < numOutputs; ++n)
      buckets[n].push_back(std::move(acc[n]));
  }

  DeviceResults results;
  for (size_t n = 0; n < numOutputs; ++n) {
    DeviceTensor out;
    out.logical = op->getResult(n).getType();
    out.capacity = outCap;
    for (int64_t start = 0; start < outCap; start += device.lanes) {
      int64_t end = std::min(outCap, start + device.lanes);
      SmallVector<std::pair<int64_t, int64_t>> refs;
      for (int64_t i = start; i < end; ++i)
        refs.emplace_back(i, 0);
      out.append(device.assemble(loc, buckets[n], refs));
    }
    results.push_back(std::move(out));
  }
  return results;
}

Lowered lowerReduceWindow(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  size_t numOutputs = op->getNumResults();
  if (inputs.size() != 2 * numOutputs || numOutputs == 0)
    return op->emitOpError("invalid variadic reduce_window arity");
  auto inType = cast<RankedTensorType>(inputs[0].logical);
  auto outType0 = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> inShape = inType.getShape(), outShape = outType0.getShape();
  auto inStrides = rowMajorStrides(inShape);
  int64_t rank = inType.getRank();
  SmallVector<int64_t, 6> ones(rank, 1);
  auto winDims = getI64AttrList(op, "window_dimensions", ones);
  auto winStrides = getI64AttrList(op, "window_strides", ones);
  auto baseDil = getI64AttrList(op, "base_dilations", ones);
  auto winDil = getI64AttrList(op, "window_dilations", ones);
  auto pads = getPaddingPairs(op, "padding", rank);

  int64_t winVol = 1;
  for (int64_t d : winDims)
    winVol *= d;
  int64_t outCap = tensorCapacity(outType0);
  Location loc = op->getLoc();
  auto &body = op->getRegion(0).front();
  SmallVector<DeviceResults, 2> buckets(numOutputs);

  for (int64_t oi = 0; oi < outCap; ++oi) {
    auto oc = unflattenIndex(oi, outShape);
    DeviceResults acc;
    for (size_t n = 0; n < numOutputs; ++n) {
      auto initS = sliceSingleElement(device, loc, inputs[numOutputs + n], 0);
      if (failed(initS))
        return failure();
      acc.push_back(std::move(*initS));
    }
    for (int64_t wi = 0; wi < winVol; ++wi) {
      auto wc = unflattenIndex(wi, winDims);
      SmallVector<int64_t, 6> ic(rank, 0);
      bool ok = true;
      for (int64_t d = 0; d < rank; ++d) {
        int64_t pos = oc[d] * winStrides[d] - pads[d].first + wc[d] * winDil[d];
        if (pos < 0 || pos % baseDil[d] != 0) {
          ok = false;
          break;
        }
        int64_t si = pos / baseDil[d];
        if (si < 0 || si >= inShape[d]) {
          ok = false;
          break;
        }
        ic[d] = si;
      }
      if (!ok)
        continue;
      int64_t inFlat = flattenCoords(ic, inStrides);
      DeviceResults args(acc.begin(), acc.end());
      for (size_t n = 0; n < numOutputs; ++n) {
        auto s = sliceSingleElement(device, loc, inputs[n], inFlat);
        if (failed(s))
          return failure();
        args.push_back(std::move(*s));
      }
      auto next = blk.run(body, args, device.status.enabled);
      if (failed(next) || next->size() != numOutputs)
        return op->emitOpError("invalid reduce_window body result");
      acc = std::move(*next);
    }
    for (size_t n = 0; n < numOutputs; ++n)
      buckets[n].push_back(std::move(acc[n]));
  }

  DeviceResults results;
  for (size_t n = 0; n < numOutputs; ++n) {
    DeviceTensor out;
    out.logical = op->getResult(n).getType();
    out.capacity = outCap;
    for (int64_t start = 0; start < outCap; start += device.lanes) {
      int64_t end = std::min(outCap, start + device.lanes);
      SmallVector<std::pair<int64_t, int64_t>> refs;
      for (int64_t i = start; i < end; ++i)
        refs.emplace_back(i, 0);
      out.append(device.assemble(loc, buckets[n], refs));
    }
    results.push_back(std::move(out));
  }
  return results;
}

Lowered lowerSelectAndScatter(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  const DeviceTensor &operand = inputs[0], &source = inputs[1], &initVal = inputs[2];
  auto opType = cast<RankedTensorType>(operand.logical);
  auto srcType = cast<RankedTensorType>(source.logical);
  auto outType = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> opShape = opType.getShape(), srcShape = srcType.getShape();
  auto opStrides = rowMajorStrides(opShape);
  int64_t rank = opType.getRank();
  SmallVector<int64_t, 6> ones(rank, 1);
  auto winDims = getI64AttrList(op, "window_dimensions", ones);
  auto winStrides = getI64AttrList(op, "window_strides", ones);
  auto pads = getPaddingPairs(op, "padding", rank);
  int64_t winVol = 1;
  for (int64_t d : winDims)
    winVol *= d;

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  int64_t outCap = tensorCapacity(outType);

  // Initialize output tensor with init_value broadcast across all outCap elements
  DeviceValue initSplat = initVal.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
  DeviceTensor outBuf;
  outBuf.logical = outType;
  outBuf.capacity = outCap;
  for (int64_t start = 0; start < outCap; start += lanes)
    outBuf.append(initSplat);

  auto &selectRegion = op->getRegion(0).front();
  auto &scatterRegion = op->getRegion(1).front();
  int64_t srcCap = tensorCapacity(srcType);

  for (int64_t si = 0; si < srcCap; ++si) {
    auto sc = unflattenIndex(si, srcShape);
    SmallVector<int64_t> validOffs;
    for (int64_t wi = 0; wi < winVol; ++wi) {
      auto wc = unflattenIndex(wi, winDims);
      SmallVector<int64_t, 6> ic(rank, 0);
      bool ok = true;
      for (int64_t d = 0; d < rank; ++d) {
        int64_t pos = sc[d] * winStrides[d] - pads[d].first + wc[d];
        if (pos < 0 || pos >= opShape[d]) {
          ok = false;
          break;
        }
        ic[d] = pos;
      }
      if (ok)
        validOffs.push_back(flattenCoords(ic, opStrides));
    }
    if (validOffs.empty())
      continue;
    auto bestVal = sliceSingleElement(device, loc, operand, validOffs[0]);
    if (failed(bestVal))
      return failure();
    DeviceValue bestIdx = w.integer(validOffs[0]);
    for (size_t k = 1; k < validOffs.size(); ++k) {
      auto candVal = sliceSingleElement(device, loc, operand, validOffs[k]);
      if (failed(candVal))
        return failure();
      auto cmp = blk.run(selectRegion, {*bestVal, *candVal}, device.status.enabled);
      if (failed(cmp) || cmp->size() != 1)
        return op->emitOpError("invalid select_and_scatter select result");
      Value keepBest = blk.control(op, cmp->front());
      if (!keepBest)
        return op->emitOpError("invalid select_and_scatter select predicate");
      auto joined = blk.join(op, bestVal->logical, keepBest, *bestVal, *candVal);
      if (failed(joined))
        return failure();
      bestVal = std::move(*joined);
      bestIdx = w.select(w.mask(keepBest), bestIdx, w.integer(validOffs[k]));
    }
    auto curTarget = readDynamicIndexed(device, loc, outBuf, bestIdx, 1);
    if (failed(curTarget))
      return failure();
    auto srcElem = sliceSingleElement(device, loc, source, si);
    if (failed(srcElem))
      return failure();
    auto curTensor = makeScalarTensor(outType.getElementType(), *curTarget);
    auto upd = blk.run(scatterRegion, {curTensor, *srcElem}, device.status.enabled);
    if (failed(upd) || upd->size() != 1)
      return op->emitOpError("invalid select_and_scatter scatter result");
    DeviceValue newVal = upd->front().at(0);
    Value always = device.status.enabled ? device.status.enabled : w.constant(1);
    updateDynamicChunked(device, loc, outBuf, bestIdx, always, newVal);
  }
  return DeviceResults{std::move(outBuf)};
}

Lowered lowerScatter(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  size_t numOutputs = op->getNumResults();
  if (inputs.size() != 2 * numOutputs + 1 || numOutputs == 0)
    return op->emitOpError("invalid variadic scatter arity");
  const DeviceTensor &indices = inputs[numOutputs];
  auto opType0 = cast<RankedTensorType>(inputs[0].logical);
  auto idxType = cast<RankedTensorType>(indices.logical);
  auto updType0 = cast<RankedTensorType>(inputs[numOutputs + 1].logical);
  ArrayRef<int64_t> opShape = opType0.getShape(), idxShape = idxType.getShape(), updShape = updType0.getShape();
  auto opStrides = rowMajorStrides(opShape), idxStrides = rowMajorStrides(idxShape);
  auto updStrides = rowMajorStrides(updShape);
  int64_t opRank = opType0.getRank(), idxRank = idxType.getRank(), updRank = updType0.getRank();

  auto dnOpt = parseScatterDimNumbers(op);
  if (!dnOpt)
    return op->emitOpError("missing or malformed typed scatter_dimension_numbers attribute");
  ScatterDimNumbers dn = *dnOpt;
  SmallVector<int64_t, 6> updWinOperandAxes;
  for (int64_t d = 0; d < opRank; ++d)
    if (!llvm::is_contained(dn.insertedWindowDims, d) && !llvm::is_contained(dn.inputBatchingDims, d))
      updWinOperandAxes.push_back(d);

  SmallVector<int64_t, 6> scatterBatchShape, updBatchAxes, idxBatchAxes;
  for (int64_t d = 0; d < idxRank; ++d) {
    if (d != dn.indexVectorDim) {
      idxBatchAxes.push_back(d);
      scatterBatchShape.push_back(idxShape[d]);
    }
  }
  for (int64_t d = 0; d < updRank; ++d)
    if (!llvm::is_contained(dn.updateWindowDims, d))
      updBatchAxes.push_back(d);

  SmallVector<int64_t, 6> updWinShape;
  int64_t winVol = 1;
  for (int64_t d : dn.updateWindowDims) {
    updWinShape.push_back(updShape[d]);
    winVol *= updShape[d];
  }
  int64_t scatterCount = 1;
  for (int64_t d : scatterBatchShape)
    scatterCount *= d;
  int64_t indexVecLen = (dn.indexVectorDim < idxRank) ? idxShape[dn.indexVectorDim] : 1;

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords w(b, loc, lanes);
  auto &body = op->getRegion(0).front();

  SmallVector<DeviceTensor, 2> outBufs;
  for (size_t n = 0; n < numOutputs; ++n)
    outBufs.push_back(inputs[n]);

  if (!scatterCount || !winVol)
    return DeviceResults(outBufs.begin(), outBufs.end());

  Type idxElem = getElementTypeOrSelf(indices.logical);
  for (int64_t si = 0; si < scatterCount; ++si) {
    auto sc = unflattenIndex(si, scatterBatchShape);
    SmallVector<DeviceValue> idxParts;
    for (int64_t iv = 0; iv < indexVecLen; ++iv) {
      SmallVector<int64_t, 6> ic(idxRank, 0);
      for (size_t bi = 0; bi < idxBatchAxes.size(); ++bi)
        ic[idxBatchAxes[bi]] = sc[bi];
      if (dn.indexVectorDim < idxRank)
        ic[dn.indexVectorDim] = iv;
      DeviceValue raw = indices.read(device.moves, loc, SmallVector<int64_t>(lanes, flattenCoords(ic, idxStrides)));
      auto conv = convertHloValue(b, op, lanes, idxElem, b.getI64Type(), raw);
      if (failed(conv))
        return failure();
      idxParts.push_back(*conv);
    }

    for (int64_t wi = 0; wi < winVol; ++wi) {
      auto wc = unflattenIndex(wi, updWinShape);
      SmallVector<int64_t, 6> uc(updRank, 0);
      for (size_t bi = 0; bi < updBatchAxes.size() && bi < sc.size(); ++bi)
        uc[updBatchAxes[bi]] = sc[bi];
      for (size_t wj = 0; wj < dn.updateWindowDims.size(); ++wj)
        uc[dn.updateWindowDims[wj]] = wc[wj];
      int64_t updFlat = flattenCoords(uc, updStrides);

      const bool idxIsUnsigned = idxElem.isUnsignedInteger();
      DeviceValue targetFlat = w.integer(0);
      Value inBounds = w.constant(1);
      for (int64_t od = 0; od < opRank; ++od) {
        int64_t staticOffset = 0;
        for (size_t bi = 0; bi < dn.inputBatchingDims.size(); ++bi) {
          if (dn.inputBatchingDims[bi] == od) {
            int64_t sib = dn.scatterIndicesBatchingDims[bi];
            for (size_t k = 0; k < idxBatchAxes.size(); ++k)
              if (idxBatchAxes[k] == sib)
                staticOffset += sc[k];
          }
        }
        for (size_t wj = 0; wj < updWinOperandAxes.size(); ++wj)
          if (updWinOperandAxes[wj] == od)
            staticOffset += wc[wj];

        bool hasStart = false;
        DeviceValue startVal;
        for (size_t iv = 0; iv < dn.scatterDimsToOperandDims.size(); ++iv) {
          if (dn.scatterDimsToOperandDims[iv] == od) {
            if (hasStart)
              return op->emitOpError("duplicate operand dimension in scatter_dims_to_operand_dims");
            hasStart = true;
            startVal = idxParts[iv];
          }
        }

        const int64_t dim = opShape[od];
        DeviceValue coord;
        Value dimOk;
        if (!hasStart) {
          dimOk = w.constant((staticOffset >= 0 && staticOffset < dim) ? 1 : 0);
          coord = w.integer(staticOffset);
        } else if (staticOffset < 0 || staticOffset >= dim) {
          dimOk = w.constant(0);
          coord = w.integer(0);
        } else if (idxIsUnsigned) {
          // Exact in Z: 0 <= startVal + staticOffset < dim <=> startVal <_{unsigned} (dim - staticOffset).
          dimOk = w.less(startVal, w.integer(dim - staticOffset), /*isUnsigned=*/true);
          coord = w.plus(startVal, w.integer(staticOffset));
        } else {
          // Exact in Z: 0 <= startVal + staticOffset < dim <=> -staticOffset <= startVal < dim - staticOffset.
          Value geLo = arith::SubIOp::create(
              b, loc, w.constant(1), w.less(startVal, w.integer(-staticOffset), /*isUnsigned=*/false));
          Value ltHi = w.less(startVal, w.integer(dim - staticOffset), /*isUnsigned=*/false);
          dimOk = arith::MulIOp::create(b, loc, geLo, ltHi);
          coord = w.plus(startVal, w.integer(staticOffset));
        }
        inBounds = arith::MulIOp::create(b, loc, inBounds, dimOk);
        targetFlat = w.plus(targetFlat, w.product(coord, w.integer(opStrides[od])));
      }

      DeviceValue safeTarget = w.select(w.mask(inBounds), targetFlat, w.integer(0));
      DeviceResults args;
      for (size_t n = 0; n < numOutputs; ++n) {
        auto cur = readDynamicIndexed(device, loc, outBufs[n], safeTarget, 1);
        if (failed(cur))
          return failure();
        args.push_back(makeScalarTensor(cast<RankedTensorType>(outBufs[n].logical).getElementType(), *cur));
      }
      for (size_t n = 0; n < numOutputs; ++n) {
        auto u = sliceSingleElement(device, loc, inputs[numOutputs + 1 + n], updFlat);
        if (failed(u))
          return failure();
        args.push_back(std::move(*u));
      }
      Value callActive = andCondition(b, loc, lanes, device.status.enabled, inBounds).low;
      auto next = blk.run(body, args, callActive);
      if (failed(next) || next->size() != numOutputs)
        return op->emitOpError("invalid scatter update computation result");
      Value writePred = callActive ? callActive : inBounds;
      for (size_t n = 0; n < numOutputs; ++n)
        updateDynamicChunked(device, loc, outBufs[n], safeTarget, writePred, (*next)[n].at(0));
    }
  }
  return DeviceResults(outBufs.begin(), outBufs.end());
}

Lowered lowerSort(DeviceBlock &blk, DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs) {
  size_t numOutputs = inputs.size();
  auto outType0 = cast<RankedTensorType>(inputs[0].logical);
  int64_t rank = outType0.getRank();
  int64_t dim = getIntAttr(op, "dimension").value_or(-1);
  if (dim < 0)
    dim += rank;
  ArrayRef<int64_t> shape = outType0.getShape();
  auto strides = rowMajorStrides(shape);
  int64_t sortLen = shape[dim];

  SmallVector<int64_t, 6> otherAxes, otherShape;
  int64_t sliceCount = 1;
  for (int64_t d = 0; d < rank; ++d) {
    if (d != dim) {
      otherAxes.push_back(d);
      otherShape.push_back(shape[d]);
      sliceCount *= shape[d];
    }
  }

  int64_t outCap = tensorCapacity(outType0);
  if (!outCap || sortLen <= 1)
    return DeviceResults(inputs.begin(), inputs.end());

  Location loc = op->getLoc();
  auto &body = op->getRegion(0).front();
  SmallVector<DeviceResults, 2> outElemBuckets(numOutputs, DeviceResults(outCap));

  for (int64_t si = 0; si < sliceCount; ++si) {
    auto oc = unflattenIndex(si, otherShape);
    SmallVector<int64_t> lineFlat(sortLen);
    SmallVector<DeviceResults, 2> elems(numOutputs);
    for (int64_t p = 0; p < sortLen; ++p) {
      SmallVector<int64_t, 6> c(rank, 0);
      for (size_t j = 0; j < otherAxes.size(); ++j)
        c[otherAxes[j]] = oc[j];
      c[dim] = p;
      lineFlat[p] = flattenCoords(c, strides);
      for (size_t n = 0; n < numOutputs; ++n) {
        auto s = sliceSingleElement(device, loc, inputs[n], lineFlat[p]);
        if (failed(s))
          return failure();
        elems[n].push_back(std::move(*s));
      }
    }

    // Insertion-order adjacent compare-and-swap network (preserves stability for equal elements)
    for (int64_t i = 1; i < sortLen; ++i) {
      for (int64_t j = i; j >= 1; --j) {
        DeviceResults args;
        for (size_t n = 0; n < numOutputs; ++n) {
          args.push_back(elems[n][j]);
          args.push_back(elems[n][j - 1]);
        }
        auto cmp = blk.run(body, args, device.status.enabled);
        if (failed(cmp) || cmp->size() != 1)
          return op->emitOpError("invalid sort comparator result");
        Value swapPred = blk.control(op, cmp->front());
        if (!swapPred)
          return op->emitOpError("invalid sort comparator predicate");
        for (size_t n = 0; n < numOutputs; ++n) {
          DeviceTensor left = elems[n][j - 1], right = elems[n][j];
          auto newLeft = blk.join(op, left.logical, swapPred, right, left);
          auto newRight = blk.join(op, left.logical, swapPred, left, right);
          if (failed(newLeft) || failed(newRight))
            return failure();
          elems[n][j - 1] = std::move(*newLeft);
          elems[n][j] = std::move(*newRight);
        }
      }
    }
    for (size_t n = 0; n < numOutputs; ++n)
      for (int64_t p = 0; p < sortLen; ++p)
        outElemBuckets[n][lineFlat[p]] = std::move(elems[n][p]);
  }

  DeviceResults results;
  for (size_t n = 0; n < numOutputs; ++n) {
    DeviceTensor out;
    out.logical = op->getResult(n).getType();
    out.capacity = outCap;
    for (int64_t start = 0; start < outCap; start += device.lanes) {
      int64_t end = std::min(outCap, start + device.lanes);
      SmallVector<std::pair<int64_t, int64_t>> refs;
      for (int64_t i = start; i < end; ++i)
        refs.emplace_back(i, 0);
      out.append(device.assemble(loc, outElemBuckets[n], refs));
    }
    results.push_back(std::move(out));
  }
  return results;
}

static Lowered lowerBatchNormInference(DeviceBlock &blk, DeviceEmitter &device, Operation *op,
                                       ArrayRef<DeviceTensor> inputs) {
  (void)blk;
  if (inputs.size() != 5)
    return op->emitOpError("batch_norm_inference expects 5 operands");
  auto outType = cast<RankedTensorType>(op->getResult(0).getType());
  auto outShape = outType.getShape();
  int64_t rank = outType.getRank();
  auto featAttr = getIntAttr(op, "feature_index");
  if (!featAttr || *featAttr < 0 || *featAttr >= rank)
    return op->emitOpError("invalid feature_index in batch_norm_inference");
  int64_t featIdx = *featAttr;
  auto epsAttr = dyn_cast_or_null<FloatAttr>(op->getAttr("epsilon"));
  if (!epsAttr)
    return op->emitOpError("missing epsilon attribute in batch_norm_inference");
  double epsVal = epsAttr.getValueAsDouble();

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  Type outElem = outType.getElementType();
  Type srcElem = getElementTypeOrSelf(inputs[0].logical);
  bool anyQuant = isa<quant::QuantizedType>(outElem) ||
                  llvm::any_of(inputs, [](const DeviceTensor &t) {
                    return isa<quant::QuantizedType>(getElementTypeOrSelf(t.logical));
                  });
  // Per StableHLO spec (batch_norm_inference), floating-point operands execute
  // constant(epsilon, element_type(operand)) and sub/add/sqrt/div/mul/add in the
  // operand element type. Only quantized inputs dequantize to f32/f64.
  Type calcElem = anyQuant
                      ? ((storageElem(outElem).isF64() || storageElem(srcElem).isF64()) ? Type(b.getF64Type())
                                                                                      : Type(b.getF32Type()))
                      : storageElem(srcElem);

  int64_t cap = tensorCapacity(outType);
  DeviceTensor out;
  out.logical = outType;
  out.capacity = cap;
  if (!cap)
    return DeviceResults{std::move(out)};

  auto epsVec = emitConstFloat(b, op, lanes, calcElem, epsVal);
  if (failed(epsVec))
    return failure();

  const DeviceTensor &operand = inputs[0], &scale = inputs[1], &offset = inputs[2], &mean = inputs[3], &var = inputs[4];
  for (int64_t start = 0; start < cap; start += lanes) {
    int64_t end = std::min(cap, start + lanes);
    SmallVector<int64_t> fOff;
    fOff.reserve(end - start);
    for (int64_t i = start; i < end; ++i)
      fOff.push_back(unflattenIndex(i, outShape)[featIdx]);

    DeviceValue xv = operand.at(size_t(start / lanes));
    DeviceValue sv = scale.read(device.moves, loc, fOff);
    DeviceValue ov = offset.read(device.moves, loc, fOff);
    DeviceValue mv = mean.read(device.moves, loc, fOff);
    DeviceValue vv = var.read(device.moves, loc, fOff);

    auto xc = dequantizeOrConvert(b, op, lanes, getElementTypeOrSelf(operand.logical), calcElem, xv);
    auto sc = dequantizeOrConvert(b, op, lanes, getElementTypeOrSelf(scale.logical), calcElem, sv);
    auto oc = dequantizeOrConvert(b, op, lanes, getElementTypeOrSelf(offset.logical), calcElem, ov);
    auto mc = dequantizeOrConvert(b, op, lanes, getElementTypeOrSelf(mean.logical), calcElem, mv);
    auto vc = dequantizeOrConvert(b, op, lanes, getElementTypeOrSelf(var.logical), calcElem, vv);
    if (failed(xc) || failed(sc) || failed(oc) || failed(mc) || failed(vc))
      return failure();

    auto diff = emitHloBinary(b, op, lanes, "sub", calcElem, *xc, *mc);
    auto vEps = emitHloBinary(b, op, lanes, "add", calcElem, *vc, *epsVec);
    if (failed(diff) || failed(vEps))
      return failure();
    auto denom = emitHloUnary(b, op, lanes, "sqrt", calcElem, *vEps);
    if (failed(denom))
      return failure();
    auto normed = emitHloBinary(b, op, lanes, "div", calcElem, *diff, *denom);
    if (failed(normed))
      return failure();
    auto scaled = emitHloBinary(b, op, lanes, "mul", calcElem, *normed, *sc);
    if (failed(scaled))
      return failure();
    auto res = emitHloBinary(b, op, lanes, "add", calcElem, *scaled, *oc);
    if (failed(res))
      return failure();
    auto finalVal = quantizeOrConvert(b, op, lanes, calcElem, outElem, *res, start, end, outShape);
    if (failed(finalVal))
      return failure();
    out.append(*finalVal);
  }
  return DeviceResults{std::move(out)};
}

} // namespace

Lowered DeviceBlock::stableHloRegionOrMath(Operation *op, ArrayRef<DeviceTensor> inputs) {
  StringRef name = op->getName().getStringRef();
  if (name == "stablehlo.dot_general" || name == "stablehlo.dot")
    return lowerDotGeneral(*this, device, op, inputs);
  if (name == "stablehlo.convolution" || name == "stablehlo.dynamic_conv")
    return lowerConvolution(*this, device, op, inputs, name == "stablehlo.dynamic_conv");
  if (name == "stablehlo.batch_norm_inference")
    return lowerBatchNormInference(*this, device, op, inputs);
  if (name == "stablehlo.triangular_solve")
    return lowerTriangularSolve(*this, device, op, inputs);
  if (name == "stablehlo.map")
    return lowerMap(*this, device, op, inputs);
  if (name == "stablehlo.reduce")
    return lowerReduce(*this, device, op, inputs);
  if (name == "stablehlo.reduce_window")
    return lowerReduceWindow(*this, device, op, inputs);
  if (name == "stablehlo.select_and_scatter")
    return lowerSelectAndScatter(*this, device, op, inputs);
  if (name == "stablehlo.scatter")
    return lowerScatter(*this, device, op, inputs);
  if (name == "stablehlo.sort")
    return lowerSort(*this, device, op, inputs);
  return op->emitOpError("unsupported StableHLO operation ") << name;
}

} // namespace tspc::ir
