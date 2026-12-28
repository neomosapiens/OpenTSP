#include "DeviceArithmetic.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceTensor.h"
#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::determinant(Operation *op, const DeviceTensor &input, DeviceShape result,
                                         SmallVectorImpl<DeviceValue> &output) {
  auto inType = dyn_cast<RankedTensorType>(input.logical);
  auto outType = dyn_cast<RankedTensorType>(result.type);
  if (!inType || !outType || !inType.hasStaticShape() || !outType.hasStaticShape() || inType.getRank() < 2)
    return op->emitOpError("unresolved determinant matrix shape");
  int64_t m = inType.getShape().back();
  if (inType.getDimSize(inType.getRank() - 2) != m || outType.getShape() != inType.getShape().drop_back(2))
    return op->emitOpError("invalid square matrix or batch shape for determinant");
  Type elem = inType.getElementType();
  if (outType.getElementType() != elem || !(elem.isF16() || elem.isBF16() || elem.isF32() || elem.isF64()))
    return op->emitOpError("unsupported determinant element type");
  if (!result.capacity)
    return success();

  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  DeviceDouble dbl(b, loc, lanes);
  DeviceArithmetic math(b, loc, lanes, elem);
  bool isF64 = elem.isF64();
  DeviceValue zeroVal = math.zero();
  DeviceValue oneVal = isF64 ? math.one() : math.constant(1.0f);
  Value no = words.constant(0), yes = words.constant(1);

  auto absVal = [&](DeviceValue v) -> FailureOr<DeviceValue> {
    if (isF64)
      return dbl.scalar(op, "abs", {v});
    return DeviceValue(math::AbsFOp::create(b, loc, v.low));
  };
  auto negVal = [&](DeviceValue v) -> FailureOr<DeviceValue> {
    if (isF64)
      return dbl.scalar(op, "neg", {v});
    return DeviceValue(arith::NegFOp::create(b, loc, v.low));
  };
  auto gtVal = [&](DeviceValue lhs, DeviceValue rhs) -> FailureOr<Value> {
    if (isF64) {
      auto cmp = dbl.scalar(op, "gt", {lhs, rhs});
      if (failed(cmp))
        return failure();
      return cmp->low;
    }
    return words.less(rhs.low, lhs.low);
  };
  auto eqZero = [&](DeviceValue v) -> FailureOr<Value> {
    if (isF64) {
      auto cmp = dbl.scalar(op, "eq", {v, zeroVal});
      if (failed(cmp))
        return failure();
      return cmp->low;
    }
    return words.equal(v, zeroVal);
  };
  auto divVal = [&](DeviceValue num, DeviceValue den) -> FailureOr<DeviceValue> {
    if (isF64)
      return dbl.product(num, den, /*divide=*/true);
    return DeviceValue(fp.divide(num.low, den.low));
  };
  auto subMul = [&](DeviceValue dst, DeviceValue ratio, DeviceValue src) -> FailureOr<DeviceValue> {
    DeviceValue prod = math.mul(ratio, src);
    if (isF64)
      return dbl.add(dst, prod, /*subtract=*/true);
    return DeviceValue(arith::SubFOp::create(b, loc, dst.low, prod.low));
  };

  for (int64_t start = 0; start < result.capacity; start += lanes) {
    if (m == 0) {
      output.push_back(math.finish(oneVal));
      continue;
    }
    if (m == 1) {
      output.push_back(input.at(start / lanes));
      continue;
    }
    int64_t end = std::min(start + lanes, result.capacity);
    SmallVector<SmallVector<DeviceValue>> a(m, SmallVector<DeviceValue>(m));
    for (int64_t r = 0; r < m; ++r) {
      for (int64_t c = 0; c < m; ++c) {
        SmallVector<int64_t> offsets;
        for (int64_t batch = start; batch < end; ++batch)
          offsets.push_back((batch * m + r) * m + c);
        a[r][c] = math.extend(input.read(moves, loc, offsets));
      }
    }

    DeviceValue det = oneVal;
    Value singular = no;
    for (int64_t k = 0; k < m; ++k) {
      auto bestAbs = absVal(a[k][k]);
      if (failed(bestAbs))
        return failure();
      Value pivotIdx = words.constant(int32_t(k));
      for (int64_t r = k + 1; r < m; ++r) {
        auto candAbs = absVal(a[r][k]);
        if (failed(candAbs))
          return failure();
        auto better = gtVal(*candAbs, *bestAbs);
        if (failed(better))
          return failure();
        Value take = words.mask(*better);
        bestAbs = words.select(take, *candAbs, *bestAbs);
        pivotIdx = arith::SelectOp::create(b, loc, take, words.constant(int32_t(r)), pivotIdx);
      }

      auto zeroPivot = eqZero(*bestAbs);
      if (failed(zeroPivot))
        return failure();
      Value zeroMask = words.mask(*zeroPivot);
      singular = arith::SelectOp::create(b, loc, zeroMask, yes, singular);

      for (int64_t r = k + 1; r < m; ++r) {
        Value swapMask =
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, pivotIdx, words.constant(int32_t(r)));
        for (int64_t c = k; c < m; ++c) {
          DeviceValue top = a[k][c];
          a[k][c] = words.select(swapMask, a[r][c], top);
          a[r][c] = words.select(swapMask, top, a[r][c]);
        }
      }
      Value notSwapped =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, pivotIdx, words.constant(int32_t(k)));
      auto negDet = negVal(det);
      if (failed(negDet))
        return failure();
      det = words.select(notSwapped, det, *negDet);
      det = math.mul(det, a[k][k]);

      if (k + 1 < m) {
        // Guard against 0/0 -> NaN on singular matrices; singularMask zeroes det at exit.
        DeviceValue safePivot = words.select(zeroMask, oneVal, a[k][k]);
        for (int64_t r = k + 1; r < m; ++r) {
          auto ratio = divVal(a[r][k], safePivot);
          if (failed(ratio))
            return failure();
          for (int64_t c = k + 1; c < m; ++c) {
            auto updated = subMul(a[r][c], *ratio, a[k][c]);
            if (failed(updated))
              return failure();
            a[r][c] = *updated;
          }
        }
      }
    }
    det = words.select(words.mask(singular), zeroVal, det);
    output.push_back(math.finish(det));
  }
  return success();
}
} // namespace tspc::ir
