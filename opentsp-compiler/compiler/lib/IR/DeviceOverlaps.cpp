#include "DeviceArithmetic.h"
#include "DeviceDouble.h"
#include "DeviceParameters.h"
#include "DeviceSelection.h"
#include "DeviceVectors.h"
#include <limits>

using namespace mlir;
namespace tspc::ir {
namespace {
bool isSupportedFloat(Type type) { return type.isF16() || type.isBF16() || type.isF32() || type.isF64(); }

struct Overlaps : DeviceVectors {
  Operation *op;
  DeviceDouble dbl;
  Value no, yes;
  DeviceValue zero;

  Overlaps(DeviceEmitter &e, Operation *op)
      : DeviceVectors(e, op->getLoc()), op(op), dbl(b, loc, lanes), no(words.constant(0)), yes(words.constant(1)),
        zero(words.integer(0)) {}

  Value splat(Value vec, int64_t offset) {
    return e.moves.take(loc, ArrayRef<Value>(vec), SmallVector<int64_t>(lanes, offset));
  }

  DeviceValue splatScalar(const DeviceTensor &tensor) { return tensor.read(e.moves, loc, SmallVector<int64_t>(lanes, 0)); }

  DeviceValue pick(Value pred, DeviceValue a, DeviceValue d) { return words.select(words.mask(pred), a, d); }
  Value pick(Value pred, Value a, Value d) { return select(words.mask(pred), a, d); }
  Value negate(Value pred) { return arith::SubIOp::create(b, loc, yes, pred); }

  DeviceValue toDouble(Type elem, DeviceValue val) {
    if (elem.isF64())
      return val;
    Value f32 = DeviceArithmetic(b, loc, lanes, elem).extend(val).low;
    return dbl.extend(f32);
  }

  FailureOr<DeviceValue> dblCompare(StringRef code, DeviceValue lhs, DeviceValue rhs) {
    return dbl.scalar(op, code, {lhs, rhs});
  }

  // Monotone integer key preserving IEEE float ordering (-0 == +0) and placing
  // NaNs below -inf so ordered scores beat NaNs while ties retain lower indices.
  DeviceValue scoreKey(Type elem, DeviceValue val) {
    if (elem.isF64()) {
      Value mag = arith::AndIOp::create(b, loc, val.high, words.constant(INT32_MAX));
      DeviceValue absVal(val.low, mag);
      Value neg = words.less(val.high, no);
      auto signedKey = pick(neg, words.negate(absVal), absVal);
      Value isNan = words.less(words.integer(INT64_C(0x7ff0000000000000)), absVal);
      return pick(isNan, words.integer(INT64_MIN), signedKey);
    }
    Value f32 = DeviceArithmetic(b, loc, lanes, elem).extend(val).low;
    Value raw = arith::BitcastOp::create(b, loc, no.getType(), f32);
    Value mag = arith::AndIOp::create(b, loc, raw, words.constant(INT32_MAX));
    Value neg = words.less(raw, no);
    Value signedKey = pick(neg, words.negate(mag).low, mag);
    Value isNan = words.less(words.constant(0x7f800000), mag);
    return DeviceValue(pick(isNan, words.constant(INT32_MIN), signedKey));
  }

  // Compare score > floor safely across f16/bf16/f32/f64 inputs.
  FailureOr<Value> scoreAboveFloor(Type scoreElem, DeviceValue scores, Type floorElem, DeviceValue floorVal) {
    if (scoreElem.isF64() || floorElem.isF64()) {
      auto cmp = dblCompare("lt", toDouble(floorElem, floorVal), toDouble(scoreElem, scores));
      if (failed(cmp))
        return failure();
      return cmp->low;
    }
    Value s = DeviceArithmetic(b, loc, lanes, scoreElem).extend(scores).low;
    Value f = DeviceArithmetic(b, loc, lanes, floorElem).extend(floorVal).low;
    return words.less(f, s);
  }
};
} // namespace

Lowered filterOverlaps(DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs,
                       ArrayRef<DeviceShape> outputs) {
  if (outputs.size() != 1)
    return op->emitOpError("NonMaxSuppression produces one output");
  DeviceParameters params(op, inputs);
  auto inputAt = [&](unsigned formal) -> FailureOr<const DeviceTensor *> {
    int64_t pos = params.slot(formal);
    if (pos < 0)
      return static_cast<const DeviceTensor *>(nullptr);
    if (size_t(pos) >= inputs.size())
      return op->emitOpError("invalid NonMaxSuppression operand slot");
    return &inputs[pos];
  };
  auto boxesOpt = inputAt(0), scoresOpt = inputAt(1);
  auto limitOpt = inputAt(2), iouOpt = inputAt(3), floorOpt = inputAt(4);
  if (failed(boxesOpt) || failed(scoresOpt) || failed(limitOpt) || failed(iouOpt) || failed(floorOpt) || !*boxesOpt ||
      !*scoresOpt)
    return op->emitOpError("NonMaxSuppression requires boxes and scores");
  const DeviceTensor &boxes = **boxesOpt;
  const DeviceTensor &scores = **scoresOpt;

  auto boxesType = dyn_cast<RankedTensorType>(boxes.logical);
  auto scoresType = dyn_cast<RankedTensorType>(scores.logical);
  if (!boxesType || !scoresType || !boxesType.hasStaticShape() || !scoresType.hasStaticShape() ||
      boxesType.getRank() != 3 || scoresType.getRank() != 3 || boxesType.getDimSize(2) != 4 ||
      boxesType.getDimSize(0) != scoresType.getDimSize(0) || boxesType.getDimSize(1) != scoresType.getDimSize(2) ||
      !isSupportedFloat(boxesType.getElementType()) || !isSupportedFloat(scoresType.getElementType()))
    return op->emitOpError("invalid NonMaxSuppression box or score tensor shape/type");

  int64_t centerPointBox = params.integer("center_point_box", 0);
  if (centerPointBox != 0 && centerPointBox != 1)
    return op->emitOpError("invalid NonMaxSuppression center_point_box attribute");

  int64_t B = boxesType.getDimSize(0);
  int64_t C = scoresType.getDimSize(1);
  int64_t N = boxesType.getDimSize(1);
  if (B > 0 && C > 0 && N > 0) {
    if (B > std::numeric_limits<int64_t>::max() / C || B * C > std::numeric_limits<int64_t>::max() / N)
      return op->emitOpError("NonMaxSuppression selection capacity overflow");
  }
  int64_t maxBoxes = B * C * N;

  auto outType = dyn_cast<RankedTensorType>(outputs[0].type);
  if (!outType || outType.getRank() != 2 || !outType.getElementType().isSignlessInteger(64) ||
      (!outType.isDynamicDim(1) && outType.getDimSize(1) != 3))
    return op->emitOpError("invalid NonMaxSuppression output shape or type");

  Overlaps o(device, op);
  auto &b = o.b;
  auto loc = o.loc;
  int64_t lanes = o.lanes;
  auto &words = o.words;
  auto &dbl = o.dbl;

  // Resolve optional scalar inputs (slots 2, 3, 4).
  DeviceValue limit = o.zero;
  if (*limitOpt && (*limitOpt)->capacity > 0) {
    const DeviceTensor &t = **limitOpt;
    auto lt = dyn_cast<RankedTensorType>(t.logical);
    if (t.capacity != 1 || !lt || !lt.getElementType().isInteger())
      return op->emitOpError("invalid NonMaxSuppression max_output_boxes_per_class");
    limit = o.splatScalar(t);
    if (!limit.high) {
      Value neg = words.less(limit.low, o.no);
      limit.high = arith::SelectOp::create(b, loc, words.mask(neg), words.constant(-1), o.no);
    }
  }

  DeviceValue zero64 = o.zero;
  DeviceValue half64 = words.integer(INT64_C(0x3fe0000000000000));
  DeviceValue iou64 = zero64;
  bool iouIsF32 = true;
  if (*iouOpt && (*iouOpt)->capacity > 0) {
    const DeviceTensor &t = **iouOpt;
    auto it = dyn_cast<RankedTensorType>(t.logical);
    if (t.capacity != 1 || !it || !isSupportedFloat(it.getElementType()))
      return op->emitOpError("invalid NonMaxSuppression iou_threshold");
    iouIsF32 = !it.getElementType().isF64();
    iou64 = o.toDouble(it.getElementType(), o.splatScalar(t));
  }

  bool hasFloor = *floorOpt && (*floorOpt)->capacity > 0;
  Type floorElem;
  DeviceValue floorVal;
  if (hasFloor) {
    const DeviceTensor &t = **floorOpt;
    auto ft = dyn_cast<RankedTensorType>(t.logical);
    if (t.capacity != 1 || !ft || !isSupportedFloat(ft.getElementType()))
      return op->emitOpError("invalid NonMaxSuppression score_threshold");
    floorElem = ft.getElementType();
    floorVal = o.splatScalar(t);
  }

  SmallVector<Value> emitFlag, emitBox;
  SmallVector<DeviceValue> emitSlot;
  SmallVector<int64_t> emitBatch, emitClass;
  DeviceValue totalCount = o.zero;

  if (maxBoxes > 0) {
    Type boxElem = boxesType.getElementType();
    Type scoreElem = scoresType.getElementType();
    int64_t totalBoxRows = B * N;

    // Step 1: Decode boxes to canonical [xMin, yMin, xMax, yMax] and area in binary64
    // when pairwise overlap comparisons can occur (N > 1).
    DeviceTensor boxXMin, boxYMin, boxXMax, boxYMax, boxArea;
    SmallVector<Value> boxPos;
    SmallVector<Value> pairConflicts;
    int64_t pairsPerBatch = N * (N - 1) / 2;

    if (N > 1) {
      for (int64_t start = 0; start < totalBoxRows; start += lanes) {
        int64_t end = std::min(start + lanes, totalBoxRows);
        auto coord = [&](int64_t k) {
          SmallVector<int64_t> offsets;
          for (int64_t idx = start; idx < end; ++idx)
            offsets.push_back(idx * 4 + k);
          return o.toDouble(boxElem, boxes.read(device.moves, loc, offsets));
        };
        DeviceValue c0 = coord(0), c1 = coord(1), c2 = coord(2), c3 = coord(3);
        FailureOr<DeviceValue> xMin, yMin, xMax, yMax;
        if (centerPointBox == 0) {
          yMin = o.dblCompare("min", c0, c2);
          yMax = o.dblCompare("max", c0, c2);
          xMin = o.dblCompare("min", c1, c3);
          xMax = o.dblCompare("max", c1, c3);
        } else {
          DeviceValue halfW = dbl.product(c2, half64), halfH = dbl.product(c3, half64);
          xMin = dbl.add(c0, halfW, /*subtract=*/true);
          xMax = dbl.add(c0, halfW, /*subtract=*/false);
          yMin = dbl.add(c1, halfH, /*subtract=*/true);
          yMax = dbl.add(c1, halfH, /*subtract=*/false);
        }
        if (failed(xMin) || failed(yMin) || failed(xMax) || failed(yMax))
          return failure();
        DeviceValue width = dbl.add(*xMax, *xMin, /*subtract=*/true);
        DeviceValue height = dbl.add(*yMax, *yMin, /*subtract=*/true);
        DeviceValue area = dbl.product(width, height);
        auto wPos = o.dblCompare("gt", width, zero64);
        auto hPos = o.dblCompare("gt", height, zero64);
        auto aPos = o.dblCompare("gt", area, zero64);
        if (failed(wPos) || failed(hPos) || failed(aPos))
          return failure();
        Value valid = arith::AndIOp::create(b, loc, wPos->low, arith::AndIOp::create(b, loc, hPos->low, aPos->low));
        boxXMin.append(*xMin);
        boxYMin.append(*yMin);
        boxXMax.append(*xMax);
        boxYMax.append(*yMax);
        boxArea.append(area);
        boxPos.push_back(valid);
      }

      // Step 2: Evaluate upper-triangle pairwise IoU conflicts in binary64.
      SmallVector<std::pair<int64_t, int64_t>> pairs;
      pairs.reserve(B * pairsPerBatch);
      for (int64_t bIdx = 0; bIdx < B; ++bIdx)
        for (int64_t i = 0; i < N; ++i)
          for (int64_t j = i + 1; j < N; ++j)
            pairs.emplace_back(bIdx * N + i, bIdx * N + j);

      Value topMask = words.constant(int32_t(0xf8000000u));
      for (size_t start = 0; start < pairs.size(); start += size_t(lanes)) {
        size_t end = std::min(start + size_t(lanes), pairs.size());
        SmallVector<int64_t> left, right;
        for (size_t p = start; p < end; ++p) {
          left.push_back(pairs[p].first);
          right.push_back(pairs[p].second);
        }
        auto gather = [&](const DeviceTensor &t) {
          return std::make_pair(t.read(device.moves, loc, left), t.read(device.moves, loc, right));
        };
        auto [xMin1, xMin2] = gather(boxXMin);
        auto [yMin1, yMin2] = gather(boxYMin);
        auto [xMax1, xMax2] = gather(boxXMax);
        auto [yMax1, yMax2] = gather(boxYMax);
        auto [area1, area2] = gather(boxArea);
        Value pos1 = device.moves.take(loc, boxPos, left);
        Value pos2 = device.moves.take(loc, boxPos, right);

        auto ixMin = o.dblCompare("max", xMin1, xMin2);
        auto ixMax = o.dblCompare("min", xMax1, xMax2);
        auto iyMin = o.dblCompare("max", yMin1, yMin2);
        auto iyMax = o.dblCompare("min", yMax1, yMax2);
        if (failed(ixMin) || failed(ixMax) || failed(iyMin) || failed(iyMax))
          return failure();
        DeviceValue dx = dbl.add(*ixMax, *ixMin, /*subtract=*/true);
        DeviceValue dy = dbl.add(*iyMax, *iyMin, /*subtract=*/true);
        DeviceValue inter = dbl.product(dx, dy);
        DeviceValue unionArea = dbl.add(dbl.add(area1, area2), inter, /*subtract=*/true);

        auto dxPos = o.dblCompare("gt", dx, zero64);
        auto dyPos = o.dblCompare("gt", dy, zero64);
        auto uPos = o.dblCompare("gt", unionArea, zero64);
        if (failed(dxPos) || failed(dyPos) || failed(uPos))
          return failure();

        Value exceeds;
        if (iouIsF32) {
          // Split unionArea into 26+27 significand bits so each product with an f32/f16/bf16
          // iou_threshold (<= 24 bits) fits exactly in 53 binary64 bits without rounding.
          DeviceValue uHi(arith::AndIOp::create(b, loc, unionArea.low, topMask), unionArea.high);
          Value sameSplit = words.mask(words.equal(uHi, unionArea));
          DeviceValue uLo = words.select(sameSplit, zero64, dbl.add(unionArea, uHi, /*subtract=*/true));
          DeviceValue pHi = dbl.product(iou64, uHi);
          Value zeroLo = words.mask(words.equal(uLo, zero64));
          DeviceValue pLo = words.select(zeroLo, zero64, dbl.product(iou64, uLo));
          DeviceValue rem = dbl.add(inter, pHi, /*subtract=*/true);
          auto cmp = o.dblCompare("gt", rem, pLo);
          if (failed(cmp))
            return failure();
          exceeds = cmp->low;
        } else {
          auto cmp = o.dblCompare("gt", inter, dbl.product(iou64, unionArea));
          if (failed(cmp))
            return failure();
          exceeds = cmp->low;
        }

        Value conflict = arith::AndIOp::create(
            b, loc, arith::AndIOp::create(b, loc, pos1, pos2),
            arith::AndIOp::create(
                b, loc, arith::AndIOp::create(b, loc, dxPos->low, dyPos->low),
                arith::AndIOp::create(b, loc, uPos->low, exceeds)));
        pairConflicts.push_back(conflict);
      }
    }

    // Step 3: Materialize lane-packed conflict rows [B][N][W] including self-suppression on diagonal.
    int64_t W = (N + lanes - 1) / lanes;
    auto pairIndex = [&](int64_t bIdx, int64_t i, int64_t j) {
      if (i > j)
        std::swap(i, j);
      return bIdx * pairsPerBatch + i * (2 * N - i - 1) / 2 + (j - i - 1);
    };
    SmallVector<SmallVector<SmallVector<Value>>> conflictRows(B, SmallVector<SmallVector<Value>>(N));
    for (int64_t bIdx = 0; bIdx < B; ++bIdx) {
      for (int64_t i = 0; i < N; ++i) {
        for (int64_t w = 0; w < W; ++w) {
          int64_t chunkStart = w * lanes;
          int64_t chunkLen = std::min(lanes, N - chunkStart);
          Value rowVec;
          if (chunkLen == 1 && chunkStart == i) {
            SmallVector<int32_t> unit(lanes, 0);
            unit[0] = 1;
            rowVec = arith::ConstantOp::create(
                b, loc, DenseIntElementsAttr::get(cast<VectorType>(o.no.getType()), ArrayRef<int32_t>(unit)));
          } else {
            SmallVector<int64_t> offsets;
            for (int64_t k = 0; k < chunkLen; ++k) {
              int64_t j = chunkStart + k;
              offsets.push_back(j == i ? 0 : pairIndex(bIdx, i, j));
            }
            rowVec = device.moves.take(loc, pairConflicts, offsets);
            if (i / lanes == w)
              rowVec = arith::SelectOp::create(
                  b, loc, device.laneMask(loc, i % lanes, i % lanes + 1), o.yes, rowVec);
            if (chunkLen < lanes)
              rowVec = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, chunkLen), rowVec, o.no);
          }
          conflictRows[bIdx][i].push_back(rowVec);
        }
      }
    }

    // Step 4: Greedy score-ordered selection per (batch, class).
    for (int64_t bIdx = 0; bIdx < B; ++bIdx) {
      for (int64_t cIdx = 0; cIdx < C; ++cIdx) {
        SmallVector<DeviceValue> keys;
        SmallVector<Value> active;
        keys.reserve(N);
        active.reserve(W);
        for (int64_t w = 0; w < W; ++w) {
          int64_t chunkStart = w * lanes;
          int64_t chunkLen = std::min(lanes, N - chunkStart);
          SmallVector<int64_t> offsets;
          for (int64_t k = 0; k < chunkLen; ++k)
            offsets.push_back((bIdx * C + cIdx) * N + chunkStart + k);
          DeviceValue chunkScores = scores.read(device.moves, loc, offsets);
          DeviceValue chunkKeys = o.scoreKey(scoreElem, chunkScores);
          for (int64_t k = 0; k < chunkLen; ++k) {
            Value lo = o.splat(chunkKeys.low, k);
            Value hi = chunkKeys.high ? o.splat(chunkKeys.high, k) : Value();
            keys.emplace_back(lo, hi);
          }
          Value initActive = o.yes;
          if (hasFloor) {
            auto above = o.scoreAboveFloor(scoreElem, chunkScores, floorElem, floorVal);
            if (failed(above))
              return failure();
            initActive = *above;
          }
          if (chunkLen < lanes)
            initActive = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, chunkLen), initActive, o.no);
          active.push_back(initActive);
        }

        DeviceValue classCount = o.zero;
        for (int64_t step = 0; step < N; ++step) {
          SmallVector<Value> actI;
          actI.reserve(N);
          for (int64_t i = 0; i < N; ++i)
            actI.push_back(o.splat(active[i / lanes], i % lanes));

          Value found = o.no;
          DeviceValue bestKey = keys[0];
          Value bestIdx = o.no;
          for (int64_t i = 0; i < N; ++i) {
            Value better = words.less(bestKey, keys[i]);
            Value pick = arith::AndIOp::create(
                b, loc, actI[i], arith::SelectOp::create(b, loc, words.mask(found), better, o.yes));
            Value takeMask = words.mask(pick);
            found = arith::SelectOp::create(b, loc, takeMask, o.yes, found);
            bestKey = words.select(takeMask, keys[i], bestKey);
            bestIdx = arith::SelectOp::create(b, loc, takeMask, words.constant(int32_t(i)), bestIdx);
          }

          Value underLimit = words.less(classCount, limit);
          Value canPick = arith::AndIOp::create(b, loc, found, underLimit);
          emitFlag.push_back(canPick);
          emitSlot.push_back(totalCount);
          emitBatch.push_back(bIdx);
          emitClass.push_back(cIdx);
          emitBox.push_back(bestIdx);
          DeviceValue inc(canPick, o.no);
          classCount = words.plus(classCount, inc);
          totalCount = words.plus(totalCount, inc);

          if (step + 1 < N) {
            SmallVector<Value> eqMask;
            eqMask.reserve(N);
            for (int64_t i = 0; i < N; ++i)
              eqMask.push_back(arith::CmpIOp::create(
                  b, loc, arith::CmpIPredicate::eq, bestIdx, words.constant(int32_t(i))));
            Value canPickMask = words.mask(canPick);
            for (int64_t w = 0; w < W; ++w) {
              Value killVec = conflictRows[bIdx][0][w];
              for (int64_t i = 1; i < N; ++i)
                killVec = arith::SelectOp::create(b, loc, eqMask[i], conflictRows[bIdx][i][w], killVec);
              Value suppressed = arith::SelectOp::create(b, loc, words.mask(killVec), o.no, active[w]);
              active[w] = arith::SelectOp::create(b, loc, canPickMask, suppressed, active[w]);
            }
          }
        }
      }
    }
  }

  // Step 5: Materialize [count, 3] i64 output and enforce static shape declarations.
  DeviceTensor dest;
  dest.logical = outType;
  if (!outType.hasStaticShape()) {
    dest.dimensions.push_back(totalCount);
    dest.dimensions.push_back(words.integer(3));
  }
  int64_t outBoxes = outType.isDynamicDim(0) ? maxBoxes : outType.getDimSize(0);
  if (outBoxes < 0 || outBoxes > std::numeric_limits<int64_t>::max() / 3)
    return op->emitOpError("NonMaxSuppression output capacity overflow");
  if (!outType.isDynamicDim(0))
    device.status.include(b, loc, o.negate(words.equal(totalCount, words.integer(outBoxes))), 1, 2);
  dest.capacity = outBoxes * 3;

  auto i1Vec = VectorType::get({lanes}, b.getI1Type());
  auto i32Vec = cast<VectorType>(o.no.getType());
  for (int64_t start = 0; start < dest.capacity; start += lanes) {
    int64_t end = std::min(start + lanes, dest.capacity);
    SmallVector<int32_t> rowLo(lanes, -1), rowHi(lanes, -1);
    SmallVector<bool> col0(lanes, false), col1(lanes, false);
    for (int64_t pos = start; pos < end; ++pos) {
      int64_t r = pos / 3, c = pos % 3;
      rowLo[pos - start] = int32_t(r);
      rowHi[pos - start] = int32_t(uint64_t(r) >> 32);
      col0[pos - start] = (c == 0);
      col1[pos - start] = (c == 1);
    }
    DeviceValue targetRow(arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(rowLo))),
                          arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(rowHi))));
    Value isCol0 = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i1Vec, ArrayRef<bool>(col0)));
    Value isCol1 = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i1Vec, ArrayRef<bool>(col1)));

    DeviceValue item = o.zero;
    for (size_t s = size_t(start / 3); s < emitFlag.size(); ++s) {
      Value match = o.pick(emitFlag[s], words.equal(emitSlot[s], targetRow), o.no);
      DeviceValue batchVal = words.integer(emitBatch[s]), classVal = words.integer(emitClass[s]);
      Value valLow = arith::SelectOp::create(
          b, loc, isCol0, batchVal.low, arith::SelectOp::create(b, loc, isCol1, classVal.low, emitBox[s]));
      Value valHigh = arith::SelectOp::create(
          b, loc, isCol0, batchVal.high, arith::SelectOp::create(b, loc, isCol1, classVal.high, o.no));
      item = o.pick(match, DeviceValue(valLow, valHigh), item);
    }
    dest.append(item);
  }
  return DeviceResults{std::move(dest)};
}
} // namespace tspc::ir
