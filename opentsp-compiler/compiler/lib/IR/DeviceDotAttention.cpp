#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceWords.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/APFloat.h"
#include <cmath>
#include <cstring>
#include <limits>

using namespace mlir;
namespace tspc::ir {
namespace {

bool isFloatSupported(Type t) { return t.isF16() || t.isBF16() || t.isF32() || t.isF64(); }

Type softmaxFloatType(MLIRContext *ctx, int64_t code) {
  Builder b(ctx);
  switch (code) {
  case 1: return b.getF32Type();
  case 10: return b.getF16Type();
  case 11: return b.getF64Type();
  case 16: return b.getBF16Type();
  default: return {};
  }
}

struct FloatOps {
  OpBuilder &b;
  Location loc;
  int64_t lanes;
  bool is64;
  VectorType fpVec, f16Vec, i32Vec, i1Vec;
  DeviceWords words;
  DeviceFloat fp;
  DeviceDouble dp;

  FloatOps(OpBuilder &b, Location loc, int64_t lanes, bool is64)
      : b(b), loc(loc), lanes(lanes), is64(is64), fpVec(VectorType::get({lanes}, b.getF32Type())),
        f16Vec(VectorType::get({lanes}, b.getF16Type())), i32Vec(VectorType::get({lanes}, b.getI32Type())),
        i1Vec(VectorType::get({lanes}, b.getI1Type())), words(b, loc, lanes), fp(b, loc, lanes), dp(b, loc, lanes) {}

  DeviceValue zero() { return is64 ? words.integer(0) : DeviceValue(fp.constant(0.0f)); }
  DeviceValue one() { return is64 ? words.integer(INT64_C(0x3ff0000000000000)) : DeviceValue(fp.constant(1.0f)); }
  DeviceValue negInf() {
    return is64 ? words.integer(INT64_C(0xfff0000000000000))
                : DeviceValue(fp.constant(-std::numeric_limits<float>::infinity()));
  }

  DeviceValue constant(Type elem, double v) {
    APFloat ap(v);
    bool ignored = false;
    ap.convert(cast<FloatType>(elem).getFloatSemantics(), APFloat::rmNearestTiesToEven, &ignored);
    if (is64) {
      double rounded = ap.convertToDouble();
      uint64_t bits = 0;
      std::memcpy(&bits, &rounded, sizeof(bits));
      return words.integer(int64_t(bits));
    }
    return DeviceValue(fp.constant(float(ap.convertToDouble())));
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
  DeviceValue max(DeviceValue x, DeviceValue y) {
    return is64 ? *dp.scalar(nullptr, "max", {x, y}) : DeviceValue(arith::MaxNumFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue exp(DeviceValue x) { return is64 ? dp.exp(x) : DeviceValue(math::ExpOp::create(b, loc, x.low)); }
  DeviceValue tanh(DeviceValue x) { return is64 ? dp.tanh(x) : DeviceValue(math::TanhOp::create(b, loc, x.low)); }

  Value eqPred(DeviceValue x, DeviceValue y) {
    if (is64)
      return dp.scalar(nullptr, "eq", {x, y})->low;
    return words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, x.low, y.low));
  }
  Value andPred(Value a, Value c) { return arith::AndIOp::create(b, loc, a, c); }
  Value orPred(Value a, Value c) {
    return arith::SelectOp::create(b, loc, words.mask(a), words.constant(1), c);
  }
  DeviceValue select(Value cond, DeviceValue x, DeviceValue y) {
    return is64 ? words.select(cond, x, y) : DeviceValue(arith::SelectOp::create(b, loc, cond, x.low, y.low));
  }
  DeviceValue selectPred(Value pred, DeviceValue x, DeviceValue y) { return select(words.mask(pred), x, y); }

  DeviceValue roundTo(Type elem, DeviceValue v) {
    if (is64 || elem.isF32())
      return v;
    if (elem.isF16()) {
      Value half = arith::TruncFOp::create(b, loc, f16Vec, v.low);
      return DeviceValue(arith::ExtFOp::create(b, loc, fpVec, half));
    }
    return DeviceValue(fp.unpackBFloat(fp.packBFloat(v.low)));
  }

  DeviceValue toCompute(DeviceValue raw, Type srcElem, Type roundElem) {
    if (srcElem.isF64()) {
      if (is64)
        return raw;
      bool narrowOdd = roundElem.isF16() || roundElem.isBF16();
      return roundTo(roundElem, DeviceValue(dp.narrow(raw, narrowOdd)));
    }
    Value f32Val = srcElem.isF32()   ? raw.low
                   : srcElem.isF16() ? Value(arith::ExtFOp::create(b, loc, fpVec, raw.low))
                                     : fp.unpackBFloat(raw.low);
    if (is64)
      return dp.extend(f32Val);
    return srcElem == roundElem ? DeviceValue(f32Val) : roundTo(roundElem, DeviceValue(f32Val));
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

  DeviceValue convertPrec(DeviceValue v, FloatOps &dst, Type dstElem) {
    if (is64 == dst.is64)
      return dst.roundTo(dstElem, v);
    if (!is64)
      return dst.dp.extend(v.low);
    bool narrowOdd = dstElem.isF16() || dstElem.isBF16();
    return dst.roundTo(dstElem, DeviceValue(dp.narrow(v, narrowOdd)));
  }
};

struct HeadedTensor {
  const DeviceTensor &tensor;
  Type elem;
  int64_t batches = 0, heads = 0, time = 0, depth = 0;
  bool packed3d = false;

  int64_t offset(int64_t batch, int64_t head, int64_t t, int64_t d) const {
    if (packed3d)
      return ((batch * time + t) * heads + head) * depth + d;
    return ((batch * heads + head) * time + t) * depth + d;
  }
};

FailureOr<HeadedTensor> unpackTensor(Operation *op, const DeviceTensor &tensor, int64_t numHeads) {
  auto ranked = dyn_cast<RankedTensorType>(tensor.logical);
  if (!ranked || !ranked.hasStaticShape() || !isFloatSupported(ranked.getElementType()))
    return op->emitOpError("unresolved or unsupported attention tensor type");
  auto dims = ranked.getShape();
  HeadedTensor res{tensor, ranked.getElementType()};
  if (dims.size() == 4) {
    res.batches = dims[0];
    res.heads = dims[1];
    res.time = dims[2];
    res.depth = dims[3];
    res.packed3d = false;
    return res;
  }
  if (dims.size() == 3 && numHeads > 0 && dims[2] % numHeads == 0) {
    res.batches = dims[0];
    res.heads = numHeads;
    res.time = dims[1];
    res.depth = dims[2] / numHeads;
    res.packed3d = true;
    return res;
  }
  return op->emitOpError("invalid packed attention head layout");
}

int64_t broadcastMaskOffset(ArrayRef<int64_t> maskDims, int64_t b, int64_t h, int64_t t, int64_t j) {
  int64_t padded[4] = {1, 1, 1, 1};
  for (size_t i = 0; i < maskDims.size(); ++i)
    padded[4 - maskDims.size() + i] = maskDims[i];
  int64_t coords[4] = {b, h, t, j};
  int64_t flat = 0;
  for (int i = 0; i < 4; ++i)
    flat = flat * padded[i] + (padded[i] == 1 ? 0 : coords[i]);
  return flat;
}

DeviceTensor scaleTensor(const DeviceTensor &src, Type srcElem, DeviceValue scaleVec, FloatOps &math) {
  DeviceTensor out;
  out.logical = src.logical;
  out.capacity = src.capacity;
  for (size_t w = 0; w < src.low.size(); ++w) {
    DeviceValue val = math.toCompute(src.at(w), srcElem, srcElem);
    out.append(math.roundTo(srcElem, math.mul(val, scaleVec)));
  }
  return out;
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

DeviceTensor assembleCacheKV(DeviceEmitter &device, Location loc, int64_t lanes, const DeviceTensor *pastT,
                             int64_t past, const HeadedTensor &cur, int64_t batches, int64_t groups, int64_t keys,
                             Type targetType) {
  int64_t depth = cur.depth;
  int64_t totalElems = batches * groups * keys * depth;
  SmallVector<DeviceTensor, 2> srcs;
  if (pastT)
    srcs.push_back(*pastT);
  int64_t curIdx = srcs.size();
  srcs.push_back(cur.tensor);

  return assembleMatrix(device, loc, lanes, srcs, totalElems, targetType, [&](int64_t flat) {
    int64_t d = flat % depth;
    int64_t tmp = flat / depth;
    int64_t j = tmp % keys;
    tmp /= keys;
    int64_t g = tmp % groups;
    int64_t batch = tmp / groups;
    if (pastT && j < past)
      return std::make_pair<int64_t, int64_t>(0, ((batch * groups + g) * past + j) * depth + d);
    return std::make_pair(curIdx, cur.offset(batch, g, j - past, d));
  });
}

std::pair<SmallVector<DeviceValue>, Value> softmaxRowChunk(FloatOps &softMath, Type softElem,
                                                           ArrayRef<DeviceValue> scores, DeviceValue maximum,
                                                           Value allMasked, bool roundEachSum) {
  DeviceValue zero = softMath.zero(), one = softMath.one(), negInf = softMath.negInf();
  Value maxNegInf = softMath.eqPred(maximum, negInf);
  Value rowDead = allMasked ? softMath.orPred(allMasked, maxNegInf) : maxNegInf;
  SmallVector<DeviceValue> exps(scores.size());
  DeviceValue sum = zero;
  for (size_t j = 0; j < scores.size(); ++j) {
    Value skip = softMath.orPred(rowDead, softMath.eqPred(scores[j], negInf));
    DeviceValue diff = softMath.selectPred(skip, zero, softMath.roundTo(softElem, softMath.sub(scores[j], maximum)));
    DeviceValue e = softMath.selectPred(skip, zero, softMath.roundTo(softElem, softMath.exp(diff)));
    exps[j] = e;
    sum = softMath.add(sum, e);
    if (roundEachSum)
      sum = softMath.roundTo(softElem, sum);
  }
  sum = softMath.roundTo(softElem, sum);
  Value sumIsZero = softMath.eqPred(sum, zero);
  DeviceValue safeDenom = softMath.selectPred(sumIsZero, one, sum);
  DeviceValue invDenom = softMath.div(one, safeDenom);
  SmallVector<DeviceValue> probs(scores.size());
  for (size_t j = 0; j < scores.size(); ++j)
    probs[j] = softMath.selectPred(sumIsZero, zero, softMath.roundTo(softElem, softMath.mul(exps[j], invDenom)));
  return {probs, softMath.orPred(rowDead, sumIsZero)};
}

std::pair<DeviceTensor, DeviceTensor> flatSoftmax(DeviceEmitter &device, FloatOps &softMath, Location loc,
                                                  Type softElem, const DeviceTensor &softScores, int64_t rows,
                                                  int64_t keys, bool roundEachSum) {
  int64_t lanes = device.lanes;
  DeviceLanes &moves = device.moves;
  DeviceValue softZero = softMath.zero(), softOne = softMath.one(), softNegInf = softMath.negInf();
  int64_t totalScores = rows * keys;

  // Pass 1: per-row maximum and dead-row check across rows.
  DeviceTensor rowMax, rowDead;
  rowMax.capacity = rows;
  rowDead.capacity = rows;
  for (int64_t base = 0; base < rows; base += lanes) {
    int64_t n = std::min(lanes, rows - base);
    DeviceValue maximum = softNegInf;
    for (int64_t j = 0; j < keys; ++j) {
      SmallVector<int64_t> offsets(n);
      for (int64_t l = 0; l < n; ++l) {
        int64_t pos = (base + l) * keys + j;
        offsets[l] = softScores.storage.empty() ? pos : softScores.storage[pos];
      }
      DeviceValue s = softMath.toCompute(softScores.read(moves, loc, offsets), softElem, softElem);
      maximum = softMath.max(maximum, s);
    }
    Value dead = softMath.eqPred(maximum, softNegInf);
    rowMax.append(maximum);
    rowDead.append(DeviceValue(dead));
  }

  // Pass 2: flat elementwise exp(s - max) across all rows * keys.
  DeviceTensor expTensor;
  expTensor.capacity = totalScores;
  for (int64_t start = 0; start < totalScores; start += lanes) {
    int64_t n = std::min(lanes, totalScores - start);
    SmallVector<int64_t> rowOffsets(n);
    for (int64_t l = 0; l < n; ++l)
      rowOffsets[l] = (start + l) / keys;
    DeviceValue m = rowMax.read(moves, loc, rowOffsets);
    Value dead = rowDead.read(moves, loc, rowOffsets).low;

    DeviceValue sRaw;
    if (softScores.storage.empty()) {
      sRaw = softScores.at(start / lanes);
    } else {
      SmallVector<int64_t> stOffsets(n);
      for (int64_t l = 0; l < n; ++l)
        stOffsets[l] = softScores.storage[start + l];
      sRaw = softScores.read(moves, loc, stOffsets);
    }
    DeviceValue s = softMath.toCompute(sRaw, softElem, softElem);
    Value skip = softMath.orPred(dead, softMath.eqPred(s, softNegInf));
    DeviceValue diff = softMath.selectPred(skip, softZero, softMath.roundTo(softElem, softMath.sub(s, m)));
    DeviceValue e = softMath.selectPred(skip, softZero, softMath.roundTo(softElem, softMath.exp(diff)));
    expTensor.append(e);
  }

  // Pass 3: per-row sum and reciprocal preparation.
  DeviceTensor rowInvDenom, rowSumZero, rowDeadFinal;
  rowInvDenom.capacity = rows;
  rowSumZero.capacity = rows;
  rowDeadFinal.capacity = rows;
  for (int64_t base = 0; base < rows; base += lanes) {
    int64_t n = std::min(lanes, rows - base);
    DeviceValue sum = softZero;
    for (int64_t j = 0; j < keys; ++j) {
      SmallVector<int64_t> offsets(n);
      for (int64_t l = 0; l < n; ++l)
        offsets[l] = (base + l) * keys + j;
      DeviceValue e = expTensor.read(moves, loc, offsets);
      sum = (j == 0) ? e : softMath.add(sum, e);
      if (roundEachSum)
        sum = softMath.roundTo(softElem, sum);
    }
    sum = softMath.roundTo(softElem, sum);
    Value sumIsZero = softMath.eqPred(sum, softZero);
    DeviceValue safeDenom = softMath.selectPred(sumIsZero, softOne, sum);
    DeviceValue invDenom = softMath.div(softOne, safeDenom);
    Value dead = softMath.orPred(rowDead.at(base / lanes).low, sumIsZero);
    rowInvDenom.append(invDenom);
    rowSumZero.append(DeviceValue(sumIsZero));
    rowDeadFinal.append(DeviceValue(dead));
  }

  // Pass 4: flat elementwise multiply by reciprocal row sum.
  DeviceTensor probSoftTensor;
  probSoftTensor.capacity = totalScores;
  for (int64_t start = 0; start < totalScores; start += lanes) {
    int64_t n = std::min(lanes, totalScores - start);
    SmallVector<int64_t> rowOffsets(n);
    for (int64_t l = 0; l < n; ++l)
      rowOffsets[l] = (start + l) / keys;
    DeviceValue e = expTensor.at(start / lanes);
    DeviceValue inv = rowInvDenom.read(moves, loc, rowOffsets);
    Value sumZero = rowSumZero.read(moves, loc, rowOffsets).low;
    DeviceValue prob = softMath.selectPred(sumZero, softZero, softMath.roundTo(softElem, softMath.mul(e, inv)));
    probSoftTensor.append(prob);
  }

  return {probSoftTensor, rowDeadFinal};
}

DeviceValue loadLengthsI64(OpBuilder &b, Location loc, DeviceWords &words, DeviceLanes &moves,
                           const DeviceTensor &lengths, ArrayRef<int64_t> offsets) {
  DeviceValue raw = lengths.read(moves, loc, offsets);
  if (!raw.high) {
    Value neg = words.mask(words.less(raw.low, words.constant(0)));
    raw.high = arith::SelectOp::create(b, loc, neg, words.constant(-1), words.constant(0));
  }
  return raw;
}

Value boolConstantVec(OpBuilder &b, Location loc, int64_t lanes, ArrayRef<bool> bits) {
  return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()), bits));
}

DeviceValue constantI64PerLane(OpBuilder &b, Location loc, int64_t lanes, ArrayRef<int64_t> values) {
  SmallVector<int32_t> lo(lanes, 0), hi(lanes, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    lo[i] = int32_t(values[i]);
    hi[i] = int32_t(uint64_t(values[i]) >> 32);
  }
  auto vecType = VectorType::get({lanes}, b.getI32Type());
  Value vLo = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vecType, ArrayRef<int32_t>(lo)));
  Value vHi = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vecType, ArrayRef<int32_t>(hi)));
  return {vLo, vHi};
}

Lowered scaledSimilarity(DeviceEmitter &device, OpBuilder &b, const GraphIndex &index,
                         MutableArrayRef<DeviceShape> shapes, Operation *op, ArrayRef<DeviceTensor> inputs) {
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceParameters p(op, inputs);
  int64_t qSlot = p.slot(0), kSlot = p.slot(1), vSlot = p.slot(2);
  int64_t maskSlot = p.slot(3), pastKSlot = p.slot(4), pastVSlot = p.slot(5), lenSlot = p.slot(6);
  if (qSlot < 0 || kSlot < 0 || vSlot < 0 || (pastKSlot >= 0) != (pastVSlot >= 0))
    return op->emitOpError("invalid Attention operand slots");

  auto qInfo = unpackTensor(op, inputs[qSlot], p.integer("q_num_heads", -1));
  auto kInfo = unpackTensor(op, inputs[kSlot], p.integer("kv_num_heads", -1));
  auto vInfo = unpackTensor(op, inputs[vSlot], p.integer("kv_num_heads", -1));
  if (failed(qInfo) || failed(kInfo) || failed(vInfo))
    return failure();

  int64_t batches = qInfo->batches, heads = qInfo->heads, time = qInfo->time, dim = qInfo->depth;
  int64_t groups = kInfo->heads, curKeys = kInfo->time, values = vInfo->depth;
  if (!groups || heads % groups || kInfo->batches != batches || kInfo->depth != dim ||
      vInfo->batches != batches || vInfo->heads != groups || vInfo->time != curKeys ||
      qInfo->elem != kInfo->elem || qInfo->elem != vInfo->elem)
    return op->emitOpError("inconsistent Attention tensor shapes or element types");

  const DeviceTensor *pastK = pastKSlot >= 0 ? &inputs[pastKSlot] : nullptr;
  const DeviceTensor *pastV = pastVSlot >= 0 ? &inputs[pastVSlot] : nullptr;
  int64_t past = 0;
  if (pastK) {
    auto pkType = dyn_cast<RankedTensorType>(pastK->logical);
    auto pvType = dyn_cast<RankedTensorType>(pastV->logical);
    if (!pkType || !pvType || !pkType.hasStaticShape() || !pvType.hasStaticShape() || pkType.getRank() != 4 ||
        pvType.getRank() != 4 || pkType.getElementType() != qInfo->elem || pvType.getElementType() != qInfo->elem)
      return op->emitOpError("invalid Attention cache tensor");
    past = pkType.getDimSize(2);
    if (pkType.getDimSize(0) != batches || pkType.getDimSize(1) != groups || pkType.getDimSize(3) != dim ||
        pvType.getShape() != ArrayRef<int64_t>{batches, groups, past, values})
      return op->emitOpError("Attention cache shape mismatch");
  }
  int64_t keys = past + curKeys;

  const DeviceTensor *mask = maskSlot >= 0 ? &inputs[maskSlot] : nullptr;
  Type maskElem;
  SmallVector<int64_t> maskDims;
  if (mask) {
    auto maskType = dyn_cast<RankedTensorType>(mask->logical);
    if (!maskType || !maskType.hasStaticShape() || maskType.getRank() < 1 || maskType.getRank() > 4)
      return op->emitOpError("invalid Attention mask rank or dynamic shape");
    maskElem = maskType.getElementType();
    if (!maskElem.isInteger(1) && !isFloatSupported(maskElem))
      return op->emitOpError("unsupported Attention mask element type");
    maskDims.assign(maskType.getShape().begin(), maskType.getShape().end());
    int64_t padded[4] = {1, 1, 1, 1};
    for (size_t i = 0; i < maskDims.size(); ++i)
      padded[4 - maskDims.size() + i] = maskDims[i];
    int64_t targets[3] = {batches, heads, time};
    for (int i = 0; i < 3; ++i)
      if (padded[i] != 1 && padded[i] != targets[i])
        return op->emitOpError("incompatible Attention mask broadcast dimension");
  }

  const DeviceTensor *lengths = lenSlot >= 0 ? &inputs[lenSlot] : nullptr;
  if (lengths) {
    auto lenType = dyn_cast<RankedTensorType>(lengths->logical);
    if (!lenType || !lenType.hasStaticShape() || lenType.getRank() != 1 || lenType.getDimSize(0) != batches ||
        (!lenType.getElementType().isSignlessInteger(64) && !lenType.getElementType().isSignlessInteger(32)))
      return op->emitOpError("invalid nonpad_kv_seqlen tensor");
  }

  Type inElem = qInfo->elem;
  int64_t prec = p.integer("softmax_precision", 0);
  Type softElem = prec ? softmaxFloatType(b.getContext(), prec) : inElem;
  if (!softElem || !isFloatSupported(softElem))
    return op->emitOpError("unsupported Attention softmax_precision");

  auto programParams = op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters");
  auto scaleAttr = programParams.getAs<FloatAttr>("scale");
  double rawScale = scaleAttr ? scaleAttr.getValueAsDouble()
                              : (inElem.isF64() ? 1.0 / std::sqrt(double(dim)) : float(1.0 / std::sqrt(double(dim))));
  if (rawScale < 0.0 || std::isnan(rawScale))
    return op->emitOpError("invalid Attention scale attribute");
  auto capAttr = programParams.getAs<FloatAttr>("softcap");
  double capVal = capAttr ? capAttr.getValueAsDouble() : 0.0;
  bool hasCap = capVal != 0.0;

  int64_t mode = p.integer("qk_matmul_output_mode", 0);
  int64_t left = p.integer("left_window_size", -1), right = p.integer("right_window_size", -1);
  if (p.integer("is_causal", 0))
    right = 0;

  DenseI64ArrayAttr outSlots;
  if (auto binding = op->getAttrOfType<DictionaryAttr>("tsp.slots"))
    outSlots = binding.getAs<DenseI64ArrayAttr>("outputs");
  auto outAt = [&](unsigned slot) -> int64_t {
    if (outSlots)
      return slot < outSlots.size() ? outSlots[slot] : -1;
    return slot < op->getNumResults() ? int64_t(slot) : -1;
  };
  int64_t outY = outAt(0), outPK = outAt(1), outPV = outAt(2), outScores = outAt(3);

  auto checkOut = [&](int64_t ordinal, Type expectedType) -> LogicalResult {
    if (ordinal < 0)
      return success();
    if (ordinal >= int64_t(op->getNumResults()))
      return op->emitOpError("invalid Attention output slot mapping");
    DeviceShape &declared = shapes[index.ids.at(op->getResult(ordinal))];
    auto actual = dyn_cast<RankedTensorType>(declared.type);
    auto expected = cast<RankedTensorType>(expectedType);
    // The operands have fixed extents here, which can be more than the declaration knows.
    if (actual && !actual.hasStaticShape() && actual.getElementType() == expected.getElementType() &&
        succeeded(verifyCompatibleShape(actual, expected))) {
      declared.type = expected;
      declared.capacity = expected.getNumElements();
    }
    if (declared.type != expectedType)
      return op->emitOpError("Attention output type mismatch at slot ") << ordinal;
    return success();
  };
  Type yType = qInfo->packed3d ? RankedTensorType::get({batches, time, heads * values}, inElem)
                               : RankedTensorType::get({batches, heads, time, values}, inElem);
  Type pkType = RankedTensorType::get({batches, groups, keys, dim}, inElem);
  Type pvType = RankedTensorType::get({batches, groups, keys, values}, inElem);
  Type qkOutElem = inElem;
  if (outScores >= 0) {
    if (outScores >= int64_t(op->getNumResults()))
      return op->emitOpError("invalid Attention qk_matmul_output slot");
    qkOutElem = cast<RankedTensorType>(shapes[index.ids.at(op->getResult(outScores))].type).getElementType();
    if (!isFloatSupported(qkOutElem))
      return op->emitOpError("unsupported Attention qk_matmul_output element type");
  }
  Type qkType = RankedTensorType::get({batches, heads, time, keys}, qkOutElem);
  if (failed(checkOut(outY, yType)) || failed(checkOut(outPK, pkType)) || failed(checkOut(outPV, pvType)) ||
      failed(checkOut(outScores, qkType)))
    return failure();

  DeviceResults results(op->getNumResults());
  DeviceTensor presentK, presentV;
  if (pastK || outPK >= 0) {
    presentK = assembleCacheKV(device, loc, lanes, pastK, past, *kInfo, batches, groups, keys, pkType);
    if (outPK >= 0)
      results[outPK] = presentK;
  }
  if (pastV || outPV >= 0) {
    presentV = assembleCacheKV(device, loc, lanes, pastV, past, *vInfo, batches, groups, keys, pvType);
    if (outPV >= 0)
      results[outPV] = presentV;
  }

  FloatOps inMath(b, loc, lanes, inElem.isF64());
  FloatOps softMath(b, loc, lanes, softElem.isF64());
  DeviceWords words(b, loc, lanes);

  int64_t rows = batches * heads * time;
  std::vector<DeviceTensor> yCols(outY >= 0 ? values : 0);
  std::vector<DeviceTensor> scoreCols(outScores >= 0 ? keys : 0);

  if (outY >= 0 || outScores >= 0) {
    DeviceValue scaleVec = inMath.constant(inElem, std::sqrt(rawScale));
    DeviceValue capVec = hasCap ? inMath.constant(inElem, capVal) : DeviceValue();
    DeviceValue invCapVec =
        !hasCap ? DeviceValue()
                : (inMath.is64 ? inMath.constant(b.getF64Type(), 1.0 / capVal)
                               : DeviceValue(inMath.fp.constant(float(1.0 / capVal))));
    DeviceValue inZero = inMath.zero(), inNegInf = inMath.negInf(), softNegInf = softMath.negInf();

    DeviceTensor qScaled = scaleTensor(qInfo->tensor, inElem, scaleVec, inMath);
    const DeviceTensor &kSource = pastK ? presentK : kInfo->tensor;
    DeviceTensor kScaled = scaleTensor(kSource, inElem, scaleVec, inMath);
    auto kOffset = [&](int64_t batch, int64_t g, int64_t j, int64_t i) -> int64_t {
      return pastK ? (((batch * groups + g) * keys + j) * dim + i) : kInfo->offset(batch, g, j, i);
    };
    const DeviceTensor &vSource = pastV ? presentV : vInfo->tensor;
    auto vOffset = [&](int64_t batch, int64_t g, int64_t j, int64_t d) -> int64_t {
      return pastV ? (((batch * groups + g) * keys + j) * values + d) : vInfo->offset(batch, g, j, d);
    };

    for (int64_t base = 0; base < rows; base += lanes) {
      int64_t n = std::min(lanes, rows - base);
      SmallVector<DeviceValue> qRow(dim);
      for (int64_t i = 0; i < dim; ++i) {
        SmallVector<int64_t> qOff(n);
        for (int64_t l = 0; l < n; ++l) {
          int64_t row = base + l;
          qOff[l] = qInfo->offset(row / (heads * time), (row / time) % heads, row % time, i);
        }
        qRow[i] = qScaled.read(device.moves, loc, qOff);
      }

      DeviceValue valid, posVec;
      if (lengths) {
        SmallVector<int64_t> batchOffsets(n), deltas(n);
        for (int64_t l = 0; l < n; ++l) {
          int64_t row = base + l;
          batchOffsets[l] = row / (heads * time);
          deltas[l] = (row % time) - time;
        }
        valid = loadLengthsI64(b, loc, words, device.moves, *lengths, batchOffsets);
        posVec = words.plus(valid, constantI64PerLane(b, loc, lanes, deltas));
      }

      Value allMasked = words.constant(1);
      DeviceValue maximum = softNegInf;
      SmallVector<DeviceValue> logits(keys);

      for (int64_t j = 0; j < keys; ++j) {
        DeviceValue dot = inZero;
        for (int64_t i = 0; i < dim; ++i) {
          SmallVector<int64_t> kOff(n);
          for (int64_t l = 0; l < n; ++l) {
            int64_t row = base + l;
            int64_t batch = row / (heads * time), g = ((row / time) % heads) / (heads / groups);
            kOff[l] = kOffset(batch, g, j, i);
          }
          dot = inMath.add(dot, inMath.mul(qRow[i], kScaled.read(device.moves, loc, kOff)));
        }
        dot = inMath.roundTo(inElem, dot);
        DeviceValue capped =
            hasCap ? inMath.roundTo(inElem, inMath.mul(capVec, inMath.tanh(inMath.mul(dot, invCapVec)))) : dot;

        DeviceValue bias = inZero;
        if (mask) {
          int64_t width = maskDims.back();
          if (j >= width) {
            bias = inNegInf;
          } else {
            SmallVector<int64_t> mOff(n);
            for (int64_t l = 0; l < n; ++l) {
              int64_t row = base + l;
              mOff[l] = broadcastMaskOffset(maskDims, row / (heads * time), (row / time) % heads, row % time, j);
            }
            DeviceValue rawMask = mask->read(device.moves, loc, mOff);
            bias = maskElem.isInteger(1) ? inMath.select(words.mask(rawMask.low), inZero, inNegInf)
                                         : inMath.toCompute(rawMask, maskElem, inElem);
          }
        }

        if (lengths) {
          Value maskedByPos = words.less(valid, words.integer(j + 1));
          if (left >= 0 && j <= INT64_MAX - left)
            maskedByPos = inMath.orPred(maskedByPos, words.less(words.integer(j + left), posVec));
          if (right >= 0)
            maskedByPos = inMath.orPred(maskedByPos, words.less(posVec, words.integer(j - right)));
          bias = inMath.selectPred(maskedByPos, inNegInf, bias);
        } else if (left >= 0 || right >= 0) {
          SmallVector<bool> winMask(lanes, false);
          bool anyTrue = false, allTrue = true;
          for (int64_t l = 0; l < n; ++l) {
            int64_t pos = ((base + l) % time) + past;
            bool blocked = (left >= 0 && pos - j > left) || (right >= 0 && j - pos > right);
            winMask[l] = blocked;
            anyTrue |= blocked;
            allTrue &= blocked;
          }
          if (allTrue)
            bias = inNegInf;
          else if (anyTrue)
            bias = inMath.select(boolConstantVec(b, loc, lanes, winMask), inNegInf, bias);
        }

        Value biasNegInf = inMath.eqPred(bias, inNegInf);
        allMasked = inMath.andPred(allMasked, biasNegInf);
        DeviceValue combined =
            inMath.selectPred(biasNegInf, inNegInf, inMath.roundTo(inElem, inMath.add(capped, bias)));
        if (outScores >= 0 && mode != 3) {
          DeviceValue chosen = mode == 0 ? dot : mode == 1 ? capped : combined;
          scoreCols[j].append(inMath.packTo(chosen, qkOutElem));
        }
        logits[j] = inMath.convertPrec(combined, softMath, softElem);
        maximum = softMath.max(maximum, logits[j]);
      }

      auto [probsSoft, rowDead] = softmaxRowChunk(softMath, softElem, logits, maximum, allMasked, softElem.isBF16());
      SmallVector<DeviceValue> probsIn(keys);
      for (int64_t j = 0; j < keys; ++j) {
        probsIn[j] = softMath.convertPrec(probsSoft[j], inMath, inElem);
        if (outScores >= 0 && mode == 3)
          scoreCols[j].append(inMath.packTo(probsIn[j], qkOutElem));
      }

      if (outY >= 0) {
        for (int64_t d = 0; d < values; ++d) {
          DeviceValue acc = inZero;
          for (int64_t j = 0; j < keys; ++j) {
            SmallVector<int64_t> vOff(n);
            for (int64_t l = 0; l < n; ++l) {
              int64_t row = base + l;
              int64_t batch = row / (heads * time), g = ((row / time) % heads) / (heads / groups);
              vOff[l] = vOffset(batch, g, j, d);
            }
            DeviceValue vVal = inMath.toCompute(vSource.read(device.moves, loc, vOff), inElem, inElem);
            Value skipTerm = inMath.orPred(rowDead, inMath.eqPred(probsIn[j], inZero));
            DeviceValue term = inMath.selectPred(skipTerm, inZero, inMath.mul(probsIn[j], vVal));
            acc = inMath.add(acc, term);
          }
          acc = inMath.selectPred(rowDead, inZero, acc);
          yCols[d].append(inMath.packTo(acc, inElem));
        }
      }
    }
  }

  if (outY >= 0) {
    results[outY] = assembleMatrix(device, loc, lanes, yCols, batches * heads * time * values, yType, [&](int64_t flat) {
      if (!qInfo->packed3d)
        return std::make_pair(flat % values, flat / values);
      int64_t tmp = flat;
      int64_t d = tmp % values;
      tmp /= values;
      int64_t h = tmp % heads;
      tmp /= heads;
      int64_t t = tmp % time;
      int64_t batch = tmp / time;
      return std::make_pair(d, (batch * heads + h) * time + t);
    });
  }
  if (outScores >= 0) {
    results[outScores] = assembleMatrix(device, loc, lanes, scoreCols, rows * keys, qkType, [&](int64_t flat) {
      return std::make_pair(flat % keys, flat / keys);
    });
  }
  return results;
}

Lowered modifiedSimilarity(
    DeviceEmitter &device, OpBuilder &b, const GraphIndex &index, MutableArrayRef<DeviceShape> shapes,
    Operation *op, ArrayRef<DeviceTensor> inputs,
    llvm::function_ref<Lowered(Block &, ArrayRef<DeviceTensor>)> runRegion) {
  auto attnOp = cast<kernel::AttentionOp>(op);
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  if (inputs.size() != 3 || op->getNumResults() != 1)
    return op->emitOpError("expected three FlexAttention operands and one result");
  auto qInfo = unpackTensor(op, inputs[0], -1), kInfo = unpackTensor(op, inputs[1], -1),
       vInfo = unpackTensor(op, inputs[2], -1);
  if (failed(qInfo) || failed(kInfo) || failed(vInfo) || qInfo->packed3d || kInfo->packed3d || vInfo->packed3d)
    return op->emitOpError("expected rank-four FlexAttention operands");

  int64_t batches = qInfo->batches, heads = qInfo->heads, time = qInfo->time, dim = qInfo->depth;
  int64_t groups = kInfo->heads, keys = kInfo->time, values = vInfo->depth;
  if (!groups || heads % groups || kInfo->batches != batches || kInfo->depth != dim ||
      vInfo->batches != batches || vInfo->heads != groups || vInfo->time != keys ||
      qInfo->elem != kInfo->elem)
    return op->emitOpError("inconsistent FlexAttention inputs");

  Type inElem = qInfo->elem, outElem = vInfo->elem;
  Type outType = RankedTensorType::get({batches, heads, time, values}, outElem);
  if (shapes[index.ids.at(op->getResult(0))].type != outType)
    return op->emitOpError("FlexAttention output type mismatch");

  DeviceParameters p(op, inputs);
  int64_t prec = p.integer("softmax_precision", inElem.isF64() ? 11 : 1);
  Type softElem = softmaxFloatType(b.getContext(), prec);
  if (!softElem || !isFloatSupported(softElem))
    return op->emitOpError("invalid FlexAttention softmax_precision");

  auto programParams = op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters");
  auto scaleAttr = programParams.getAs<FloatAttr>("scale");
  double rawScale = scaleAttr ? scaleAttr.getValueAsDouble()
                              : (inElem.isF64() ? 1.0 / std::sqrt(double(dim)) : float(1.0 / std::sqrt(double(dim))));
  if (rawScale < 0.0 || std::isnan(rawScale))
    return op->emitOpError("invalid FlexAttention scale attribute");

  FloatOps inMath(b, loc, lanes, inElem.isF64());
  FloatOps softMath(b, loc, lanes, softElem.isF64());
  int64_t rows = batches * heads * time;
  Type scoresType = RankedTensorType::get({batches, heads, time, keys}, softElem);
  int64_t totalScores = rows * keys;

  auto applyModifier = [&](StringRef key, DeviceTensor argument) -> FailureOr<DeviceTensor> {
    for (auto [idx, nameAttr] : llvm::enumerate(attnOp.getRegionNames())) {
      if (cast<StringAttr>(nameAttr).getValue() != key)
        continue;
      Block &regionBlock = attnOp.getRegion(idx).front();
      if (regionBlock.getNumArguments() != 1)
        return op->emitOpError("invalid FlexAttention modifier signature");
      auto argShape = shapes[index.ids.at(regionBlock.getArgument(0))];
      if (argShape.type != argument.logical || argShape.capacity != argument.capacity)
        return op->emitOpError("mismatched FlexAttention modifier domain");
      auto res = runRegion(regionBlock, {argument});
      if (failed(res))
        return failure();
      if (res->size() != 1 || (*res)[0].logical != argument.logical || (*res)[0].capacity != argument.capacity)
        return op->emitOpError("invalid FlexAttention modifier result");
      return std::move((*res)[0]);
    }
    return argument;
  };

  DeviceTensor qScaled, kScaled;
  if (!inElem.isF64()) {
    DeviceValue scaleVec = inMath.constant(inElem, std::sqrt(rawScale));
    qScaled = scaleTensor(qInfo->tensor, inElem, scaleVec, inMath);
    kScaled = scaleTensor(kInfo->tensor, inElem, scaleVec, inMath);
  }

  if (inElem.isF64() || softElem.isF64()) {
    // Wide-vector flat path for binary64 where scalar ops dwarf move instructions.
    const bool postScale = inElem.isF64();
    const DeviceTensor &qSrc = postScale ? qInfo->tensor : qScaled;
    const DeviceTensor &kSrc = postScale ? kInfo->tensor : kScaled;
    DeviceValue postScaleVec = (postScale && rawScale != 1.0) ? inMath.constant(inElem, rawScale) : DeviceValue();
    DeviceTensor scoresTensor;
    scoresTensor.logical = scoresType;
    scoresTensor.capacity = totalScores;
    for (int64_t start = 0; start < totalScores; start += lanes) {
      int64_t n = std::min(lanes, totalScores - start);
      DeviceValue dot = inMath.zero();
      for (int64_t i = 0; i < dim; ++i) {
        SmallVector<int64_t> qOff(n), kOff(n);
        for (int64_t l = 0; l < n; ++l) {
          int64_t flat = start + l, row = flat / keys, j = flat % keys;
          int64_t batch = row / (heads * time), h = (row / time) % heads, t = row % time;
          qOff[l] = qInfo->offset(batch, h, t, i);
          kOff[l] = kInfo->offset(batch, h / (heads / groups), j, i);
        }
        DeviceValue prod = inMath.mul(qSrc.read(device.moves, loc, qOff), kSrc.read(device.moves, loc, kOff));
        dot = (i == 0) ? prod : inMath.add(dot, prod);
      }
      if (postScaleVec.low)
        dot = inMath.mul(dot, postScaleVec);
      dot = inMath.roundTo(inElem, dot);
      scoresTensor.append(softMath.packTo(inMath.convertPrec(dot, softMath, softElem), softElem));
    }

    auto modScores = applyModifier("score_mod", std::move(scoresTensor));
    if (failed(modScores))
      return failure();
    scoresTensor = std::move(*modScores);

    auto [probSoftTensor, rowDead] = flatSoftmax(device, softMath, loc, softElem, scoresTensor, rows, keys, true);
    (void)rowDead;
    DeviceTensor probTensor;
    probTensor.logical = scoresType;
    probTensor.capacity = totalScores;
    for (size_t w = 0; w < probSoftTensor.low.size(); ++w)
      probTensor.append(softMath.packTo(probSoftTensor.at(w), softElem));

    auto modProbs = applyModifier("prob_mod", std::move(probTensor));
    if (failed(modProbs))
      return failure();
    probTensor = std::move(*modProbs);

    DeviceTensor yTensor;
    yTensor.logical = outType;
    yTensor.capacity = rows * values;
    DeviceValue softZero = softMath.zero();
    for (int64_t start = 0; start < yTensor.capacity; start += lanes) {
      int64_t n = std::min(lanes, yTensor.capacity - start);
      DeviceValue acc = softZero;
      for (int64_t j = 0; j < keys; ++j) {
        SmallVector<int64_t> pOff(n), vOff(n);
        for (int64_t l = 0; l < n; ++l) {
          int64_t flat = start + l, row = flat / values, d = flat % values;
          int64_t pos = row * keys + j;
          pOff[l] = probTensor.storage.empty() ? pos : probTensor.storage[pos];
          int64_t batch = row / (heads * time), h = (row / time) % heads;
          vOff[l] = vInfo->offset(batch, h / (heads / groups), j, d);
        }
        DeviceValue probVal = softMath.toCompute(probTensor.read(device.moves, loc, pOff), softElem, softElem);
        DeviceValue vSoft = softMath.toCompute(vInfo->tensor.read(device.moves, loc, vOff), outElem, softElem);
        DeviceValue prod = softMath.mul(probVal, vSoft);
        acc = (j == 0) ? prod : softMath.add(acc, prod);
      }
      acc = softMath.roundTo(softElem, acc);
      yTensor.append(softMath.packTo(acc, outElem));
    }
    return DeviceResults{std::move(yTensor)};
  }

  // Row-across-lanes path for f16/f32 to avoid scattered shift/select fanout on mini.
  std::vector<DeviceTensor> scoreCols(keys);
  DeviceValue inZero = inMath.zero();
  for (int64_t base = 0; base < rows; base += lanes) {
    int64_t n = std::min(lanes, rows - base);
    SmallVector<DeviceValue> qRow(dim);
    for (int64_t i = 0; i < dim; ++i) {
      SmallVector<int64_t> qOff(n);
      for (int64_t l = 0; l < n; ++l) {
        int64_t row = base + l;
        qOff[l] = qInfo->offset(row / (heads * time), (row / time) % heads, row % time, i);
      }
      qRow[i] = qScaled.read(device.moves, loc, qOff);
    }
    for (int64_t j = 0; j < keys; ++j) {
      DeviceValue dot = inZero;
      for (int64_t i = 0; i < dim; ++i) {
        SmallVector<int64_t> kOff(n);
        for (int64_t l = 0; l < n; ++l) {
          int64_t row = base + l;
          int64_t batch = row / (heads * time), g = ((row / time) % heads) / (heads / groups);
          kOff[l] = kInfo->offset(batch, g, j, i);
        }
        dot = inMath.add(dot, inMath.mul(qRow[i], kScaled.read(device.moves, loc, kOff)));
      }
      dot = inMath.roundTo(inElem, dot);
      scoreCols[j].append(softMath.packTo(inMath.convertPrec(dot, softMath, softElem), softElem));
    }
  }
  DeviceTensor scoresTensor = assembleMatrix(device, loc, lanes, scoreCols, totalScores, scoresType,
                                             [&](int64_t flat) { return std::make_pair(flat % keys, flat / keys); });

  auto modScores = applyModifier("score_mod", std::move(scoresTensor));
  if (failed(modScores))
    return failure();
  scoresTensor = std::move(*modScores);

  std::vector<DeviceTensor> probCols(keys);
  DeviceValue softNegInf = softMath.negInf();
  for (int64_t base = 0; base < rows; base += lanes) {
    int64_t n = std::min(lanes, rows - base);
    SmallVector<DeviceValue> rowScores(keys);
    DeviceValue maximum = softNegInf;
    for (int64_t j = 0; j < keys; ++j) {
      SmallVector<int64_t> offsets(n);
      for (int64_t l = 0; l < n; ++l) {
        int64_t pos = (base + l) * keys + j;
        offsets[l] = scoresTensor.storage.empty() ? pos : scoresTensor.storage[pos];
      }
      rowScores[j] = softMath.toCompute(scoresTensor.read(device.moves, loc, offsets), softElem, softElem);
      maximum = softMath.max(maximum, rowScores[j]);
    }
    auto [probs, rowDead] = softmaxRowChunk(softMath, softElem, rowScores, maximum, Value(), true);
    (void)rowDead;
    for (int64_t j = 0; j < keys; ++j)
      probCols[j].append(softMath.packTo(probs[j], softElem));
  }
  DeviceTensor probTensor = assembleMatrix(device, loc, lanes, probCols, totalScores, scoresType,
                                           [&](int64_t flat) { return std::make_pair(flat % keys, flat / keys); });

  auto modProbs = applyModifier("prob_mod", std::move(probTensor));
  if (failed(modProbs))
    return failure();
  probTensor = std::move(*modProbs);

  std::vector<DeviceTensor> yCols(values);
  DeviceValue softZero = softMath.zero();
  for (int64_t base = 0; base < rows; base += lanes) {
    int64_t n = std::min(lanes, rows - base);
    SmallVector<DeviceValue> rowProbs(keys);
    for (int64_t j = 0; j < keys; ++j) {
      SmallVector<int64_t> pOff(n);
      for (int64_t l = 0; l < n; ++l) {
        int64_t pos = (base + l) * keys + j;
        pOff[l] = probTensor.storage.empty() ? pos : probTensor.storage[pos];
      }
      rowProbs[j] = softMath.toCompute(probTensor.read(device.moves, loc, pOff), softElem, softElem);
    }
    for (int64_t d = 0; d < values; ++d) {
      DeviceValue acc = softZero;
      for (int64_t j = 0; j < keys; ++j) {
        SmallVector<int64_t> vOff(n);
        for (int64_t l = 0; l < n; ++l) {
          int64_t row = base + l;
          int64_t batch = row / (heads * time), h = (row / time) % heads;
          vOff[l] = vInfo->offset(batch, h / (heads / groups), j, d);
        }
        DeviceValue vSoft = softMath.toCompute(vInfo->tensor.read(device.moves, loc, vOff), outElem, softElem);
        acc = softMath.add(acc, softMath.mul(rowProbs[j], vSoft));
      }
      acc = softMath.roundTo(softElem, acc);
      yCols[d].append(softMath.packTo(acc, outElem));
    }
  }
  DeviceTensor yTensor = assembleMatrix(device, loc, lanes, yCols, rows * values, outType,
                                        [&](int64_t flat) { return std::make_pair(flat % values, flat / values); });
  return DeviceResults{std::move(yTensor)};
}

} // namespace

Lowered DeviceBlock::attention(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto code = singleStep(op);
  if (code == "scaled_similarity")
    return scaledSimilarity(device, b, index, shapes, op, inputs);
  if (code == "modified_similarity")
    return modifiedSimilarity(device, b, index, shapes, op, inputs,
                              [&](Block &block, ArrayRef<DeviceTensor> args) { return run(block, args); });
  return op->emitOpError("unsupported attention kernel ") << code;
}

} // namespace tspc::ir
