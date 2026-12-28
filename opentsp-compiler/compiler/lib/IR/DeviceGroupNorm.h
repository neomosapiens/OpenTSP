// Native device lowering for PyTorch float64 group_norm / native_group_norm.
// Matches PyTorch 2.13.0+cu130 CPU RowwiseMoments (AVX2 Vec<double> width 4, chunk 16, cascading Welford
// with exact IEEE-754 FMA via Boldo-Melquiond TwoProd + TwoSum + round-to-odd) and fused affine ordering.
// Does not alter ONNX GroupNormalization (DeviceNormalize.cpp / Reference/Normalize.cpp).
#ifndef TSPC_IR_DEVICE_GROUP_NORM_H
#define TSPC_IR_DEVICE_GROUP_NORM_H

#include "DeviceDouble.h"
#include "DeviceTensor.h"
#include "DeviceWords.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace tspc::ir {
namespace group_norm_detail {

inline DeviceValue f64Const(DeviceWords &w, double v) {
  int64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return w.integer(bits);
}

inline DeviceValue f64Neg(DeviceWords &w, mlir::OpBuilder &b, mlir::Location loc, DeviceValue x) {
  return {x.low, mlir::arith::XOrIOp::create(b, loc, x.high, w.constant(INT32_MIN))};
}

// Exact IEEE-754 round-to-nearest-even FMA(a, c1, c) delegated directly to DeviceDouble::fma.
inline DeviceValue f64Fma(DeviceDouble &dp, DeviceWords &, mlir::OpBuilder &, mlir::Location,
                          DeviceValue a, DeviceValue c1, DeviceValue c) {
  return dp.fma(a, c1, c);
}

inline void addMomentsScalar(DeviceDouble &dp, DeviceWords &w, mlir::OpBuilder &b, mlir::Location loc,
                             int64_t m0Add, DeviceValue m1Add, DeviceValue m2Add,
                             int64_t &m0, DeviceValue &m1, DeviceValue &m2) {
  int64_t n = m0 + m0Add;
  double cVal = n == 0 ? 0.0 : double(m0Add) / double(n);
  DeviceValue c = f64Const(w, cVal);
  DeviceValue delta = dp.add(m1Add, m1, true);
  m1 = f64Fma(dp, w, b, loc, c, delta, m1);
  m2 = dp.add(m2, f64Fma(dp, w, b, loc, dp.product(dp.product(delta, delta), c), f64Const(w, double(m0)), m2Add));
  m0 = n;
}

inline void addMomentsVec4(DeviceDouble &dp, DeviceWords &w, mlir::OpBuilder &b, mlir::Location loc,
                           int64_t m0Add,
                           const std::array<DeviceValue, 4> &m1Add,
                           const std::array<DeviceValue, 4> &m2Add,
                           int64_t &m0,
                           std::array<DeviceValue, 4> &m1,
                           std::array<DeviceValue, 4> &m2) {
  int64_t n = m0 + m0Add;
  double cVal = n == 0 ? 0.0 : double(m0Add) / double(n);
  DeviceValue c = f64Const(w, cVal);
  DeviceValue m0Val = f64Const(w, double(m0));
  for (int k = 0; k < 4; ++k) {
    DeviceValue delta = dp.add(m1Add[k], m1[k], true);
    DeviceValue m2Tmp = dp.add(m2[k], m2Add[k]);
    DeviceValue cDelta = dp.product(c, delta);
    DeviceValue m0Delta = dp.product(delta, m0Val);
    m1[k] = dp.add(m1[k], cDelta);
    m2[k] = f64Fma(dp, w, b, loc, m0Delta, cDelta, m2Tmp);
  }
  m0 = n;
}

inline DeviceValue readTensorOffsets(DeviceEmitter &e, mlir::Location loc, const DeviceTensor &t,
                                     llvm::ArrayRef<int64_t> logicalOffsets) {
  llvm::SmallVector<int64_t> backing;
  backing.reserve(logicalOffsets.size());
  for (int64_t off : logicalOffsets)
    backing.push_back(t.storage.empty() ? off : t.storage[static_cast<size_t>(off)]);
  return t.read(e.moves, loc, backing);
}

inline DeviceValue readTensorScalar(DeviceEmitter &e, mlir::Location loc, const DeviceTensor &t, int64_t logicalIdx) {
  int64_t phys = t.storage.empty() ? logicalIdx : t.storage[static_cast<size_t>(logicalIdx)];
  llvm::SmallVector<int64_t> rep(static_cast<size_t>(e.lanes), phys);
  return t.read(e.moves, loc, rep);
}

inline mlir::Value lanePosVec(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes) {
  llvm::SmallVector<int32_t> vals;
  vals.reserve(static_cast<size_t>(lanes));
  for (int64_t k = 0; k < lanes; ++k)
    vals.push_back(static_cast<int32_t>(k));
  auto ty = mlir::VectorType::get({lanes}, b.getI32Type());
  return mlir::arith::ConstantOp::create(b, loc, mlir::DenseElementsAttr::get(ty, llvm::ArrayRef<int32_t>(vals)));
}

inline mlir::FailureOr<mlir::RankedTensorType> validateConcreteOutput(
    mlir::Operation *op, mlir::ArrayRef<DeviceShape> outputShapes, size_t slot,
    llvm::ArrayRef<int64_t> concreteDims, mlir::Type elemType, mlir::StringRef label) {
  using namespace mlir;
  if (slot >= outputShapes.size())
    return op->emitOpError("group_norm missing output descriptor for ") << label;
  Type declType = outputShapes[slot].type;
  if (!declType)
    return op->emitOpError("group_norm null output descriptor for ") << label;
  if (auto decl = dyn_cast<RankedTensorType>(declType)) {
    if (decl.getElementType() != elemType)
      return op->emitOpError("group_norm output element type mismatch for ") << label;
    if (decl.getRank() != int64_t(concreteDims.size()))
      return op->emitOpError("group_norm output rank mismatch for ") << label;
    for (int64_t d = 0; d < decl.getRank(); ++d) {
      if (!decl.isDynamicDim(d) && decl.getDimSize(d) != concreteDims[static_cast<size_t>(d)])
        return op->emitOpError("group_norm output static dimension mismatch for ") << label;
    }
  } else if (auto unranked = dyn_cast<UnrankedTensorType>(declType)) {
    if (unranked.getElementType() != elemType)
      return op->emitOpError("group_norm unranked output element type mismatch for ") << label;
  } else {
    return op->emitOpError("group_norm non-tensor output descriptor for ") << label;
  }
  return RankedTensorType::get(concreteDims, elemType);
}

} // namespace group_norm_detail

template <typename TorchArgsT>
inline mlir::FailureOr<DeviceResults> lowerTorchGroupNorm(
    DeviceEmitter &e, mlir::Operation *op, mlir::StringRef name,
    const TorchArgsT &args, mlir::ArrayRef<DeviceShape> outputShapes, bool trustInt) {
  using namespace mlir;
  using namespace group_norm_detail;
  bool native = name == "native_group_norm";
  auto findArg = [&](StringRef key, size_t fallbackIdx) -> int64_t {
    for (size_t i = 0; ; ++i) {
      auto d = args.field(i);
      if (!d)
        break;
      if (auto n = d.template getAs<StringAttr>("name"))
        if (n.getValue() == key)
          return static_cast<int64_t>(i);
    }
    return args.field(fallbackIdx) ? static_cast<int64_t>(fallbackIdx) : -1;
  };
  int64_t inputIdx = findArg("input", 0);
  int64_t weightIdx = findArg("weight", native ? 1 : 2);
  int64_t biasIdx = findArg("bias", native ? 2 : 3);
  int64_t groupsIdx = findArg(native ? "group" : "num_groups", native ? 6 : 1);
  int64_t epsIdx = findArg("eps", native ? 7 : 4);

  auto xs = args.operands(static_cast<size_t>(inputIdx));
  if (failed(xs) || xs->size() != 1)
    return op->emitOpError("group_norm requires one input tensor");
  const DeviceTensor &x = xs->front();
  auto rt = dyn_cast<RankedTensorType>(x.logical);
  if (!rt || !rt.hasStaticShape() || rt.getRank() < 2)
    return op->emitOpError("group_norm requires static rank >= 2 input");
  Type elemType = rt.getElementType();
  int64_t N = rt.getDimSize(0);
  int64_t C = rt.getDimSize(1);
  if (N < 0 || C < 0)
    return op->emitOpError("group_norm negative batch or channel extent");
  int64_t HxW = 1;
  for (int64_t d = 2; d < rt.getRank(); ++d) {
    int64_t ext = rt.getDimSize(d);
    if (ext < 0)
      return op->emitOpError("group_norm negative spatial extent");
    if (ext == 0 || HxW == 0) {
      HxW = 0;
    } else if (ext > std::numeric_limits<int64_t>::max() / HxW) {
      return op->emitOpError("group_norm spatial extent product overflows int64");
    } else {
      HxW *= ext;
    }
  }
  auto gOrErr = groupsIdx >= 0 ? args.integer(static_cast<size_t>(groupsIdx), 1, trustInt) : FailureOr<int64_t>(1);
  if (failed(gOrErr))
    return failure();
  int64_t groups = *gOrErr;
  if (groups <= 0 || C % groups != 0)
    return op->emitOpError("group_norm channels must be divisible by num_groups");
  if (native) {
    auto checkStaticInt = [&](StringRef key, size_t idx, int64_t expected) -> LogicalResult {
      int64_t slot = findArg(key, idx);
      if (slot < 0)
        return success();
      if (auto lit = args.literalAt(static_cast<size_t>(slot))) {
        if (lit->kind == decltype(lit->kind)::Int && lit->ival != expected)
          return op->emitOpError("native_group_norm ") << key << " mismatches input shape";
      }
      return success();
    };
    if (failed(checkStaticInt("N", 3, N)) || failed(checkStaticInt("C", 4, C)) ||
        failed(checkStaticInt("HxW", 5, HxW)))
      return failure();
  }
  double eps = 1e-5;
  if (epsIdx >= 0) {
    if (auto lit = args.literalAt(static_cast<size_t>(epsIdx)))
      eps = lit->asDouble();
  }
  int64_t D = C / groups;
  if (D > 0 && HxW > std::numeric_limits<int64_t>::max() / D)
    return op->emitOpError("group_norm group element count overflows int64");
  int64_t G = D * HxW;
  if (groups > 0 && N > std::numeric_limits<int64_t>::max() / groups)
    return op->emitOpError("group_norm N * num_groups overflows int64");
  int64_t numGroupsTotal = N * groups;
  int64_t xVol = 0;
  if (N == 0 || G == 0) {
    xVol = 0;
  } else if (numGroupsTotal > std::numeric_limits<int64_t>::max() / G) {
    return op->emitOpError("group_norm input element count overflows int64");
  } else {
    xVol = numGroupsTotal * G;
  }
  if (x.capacity < xVol)
    return op->emitOpError("group_norm input capacity smaller than concrete shape volume");

  auto yTypeOrErr = validateConcreteOutput(op, outputShapes, 0, rt.getShape(), elemType, "y");
  if (failed(yTypeOrErr))
    return failure();
  SmallVector<int64_t, 2> statDims{N, groups};
  FailureOr<RankedTensorType> mTypeOrErr = failure(), rTypeOrErr = failure();
  if (native) {
    mTypeOrErr = validateConcreteOutput(op, outputShapes, 1, statDims, elemType, "mean");
    if (failed(mTypeOrErr))
      return failure();
    rTypeOrErr = validateConcreteOutput(op, outputShapes, 2, statDims, elemType, "rstd");
    if (failed(rTypeOrErr))
      return failure();
  }

  bool hasW = false, hasB = false;
  DeviceTensor wTensor, bTensor;
  if (weightIdx >= 0) {
    auto ws = args.operands(static_cast<size_t>(weightIdx));
    if (succeeded(ws) && ws->size() == 1) {
      hasW = true;
      wTensor = ws->front();
      auto wRt = dyn_cast<RankedTensorType>(wTensor.logical);
      if (!wRt || !wRt.hasStaticShape() || wRt.getRank() != 1 || wRt.getDimSize(0) != C ||
          wRt.getElementType() != elemType)
        return op->emitOpError("group_norm weight must be 1D matching channel count and element type");
    }
  }
  if (biasIdx >= 0) {
    auto bs = args.operands(static_cast<size_t>(biasIdx));
    if (succeeded(bs) && bs->size() == 1) {
      hasB = true;
      bTensor = bs->front();
      auto bRt = dyn_cast<RankedTensorType>(bTensor.logical);
      if (!bRt || !bRt.hasStaticShape() || bRt.getRank() != 1 || bRt.getDimSize(0) != C ||
          bRt.getElementType() != elemType)
        return op->emitOpError("group_norm bias must be 1D matching channel count and element type");
    }
  }
  bool affine = hasW || hasB;

  OpBuilder &b = e.b;
  Location loc = op->getLoc();
  int64_t lanes = e.lanes;
  DeviceWords words(b, loc, lanes);
  if (native) {
    auto checkRuntimeInt = [&](StringRef key, size_t idx, int64_t expected) -> LogicalResult {
      int64_t slot = findArg(key, idx);
      if (slot < 0 || args.literalAt(static_cast<size_t>(slot)))
        return success();
      auto ops = args.operands(static_cast<size_t>(slot));
      if (failed(ops) || ops->empty())
        return success();
      if (ops->size() != 1)
        return op->emitOpError("native_group_norm ") << key << " must be a single scalar";
      const DeviceTensor &st = ops->front();
      auto intTy = dyn_cast_if_present<IntegerType>(st.logical);
      if (!intTy || st.capacity != 1 || st.low.empty())
        return op->emitOpError("native_group_norm ") << key << " must be a scalar integer";
      DeviceValue val = st.at(0);
      DeviceValue expVal = words.integer(expected);
      Value eq;
      if (val.high) {
        eq = words.equal(val, expVal);
      } else {
        if (intTy.getWidth() > 32 || expected < INT32_MIN || expected > INT32_MAX)
          return op->emitOpError("native_group_norm ") << key << " exceeds 32-bit scalar range";
        eq = words.equal({val.low, Value()}, {expVal.low, Value()});
      }
      Value bad = arith::SubIOp::create(b, loc, words.constant(1), eq);
      e.status.include(b, loc, bad, 1, 2);
      return success();
    };
    if (failed(checkRuntimeInt("N", 3, N)) || failed(checkRuntimeInt("C", 4, C)) ||
        failed(checkRuntimeInt("HxW", 5, HxW)))
      return failure();
  }
  DeviceDouble dp(b, loc, lanes);
  DeviceValue zero = f64Const(words, 0.0);
  DeviceValue one = f64Const(words, 1.0);
  DeviceValue epsVal = f64Const(words, eps);
  Value lanePos = lanePosVec(b, loc, lanes);

  std::vector<DeviceValue> groupMeans(static_cast<size_t>(numGroupsTotal), zero);
  std::vector<DeviceValue> groupRstds(static_cast<size_t>(numGroupsTotal), zero);

  constexpr int64_t kVec = 4;
  constexpr int64_t kChunk = 16;
  const int64_t nVec = G / kVec;
  const int64_t mChunks = (nVec + kChunk - 1) / kChunk;
  int64_t depth = 0;
  for (int64_t t = 1; t < mChunks; t <<= 1)
    ++depth;
  const int64_t stkLen = depth > 0 ? depth : 1;
  std::array<DeviceValue, kChunk> cVecs;
  for (int64_t j = 0; j < kChunk; ++j)
    cVecs[static_cast<size_t>(j)] = f64Const(words, 1.0 / double(j + 1));

  for (int64_t ng = 0; ng < numGroupsTotal; ++ng) {
    int64_t ni = ng / groups, g = ng % groups;
    int64_t baseOff = (ni * C + g * D) * HxW;
    if (G == 0) {
      // PyTorch CPU RowwiseMoments divides m2 (0.0) by N (0) -> NaN variance/rstd, mean=0.0.
      groupMeans[static_cast<size_t>(ng)] = zero;
      groupRstds[static_cast<size_t>(ng)] = f64Const(words, std::numeric_limits<double>::quiet_NaN());
      continue;
    }
    std::vector<int64_t> m0Stk(static_cast<size_t>(stkLen), 0);
    std::vector<std::array<DeviceValue, 4>> m1Stk(static_cast<size_t>(stkLen), {zero, zero, zero, zero});
    std::vector<std::array<DeviceValue, 4>> m2Stk(static_cast<size_t>(stkLen), {zero, zero, zero, zero});

    for (int64_t i = 0; i < mChunks; ++i) {
      int64_t base = baseOff + i * kChunk * kVec;
      int64_t m0c = std::min<int64_t>(kChunk, nVec - i * kChunk);
      std::array<DeviceValue, 4> m1v{zero, zero, zero, zero};
      std::array<DeviceValue, 4> m2v{zero, zero, zero, zero};
      for (int64_t j = 0; j < m0c; ++j) {
        DeviceValue cv = cVecs[static_cast<size_t>(j)];
        for (int k = 0; k < 4; ++k) {
          DeviceValue xv = readTensorScalar(e, loc, x, base + j * kVec + k);
          DeviceValue dv = dp.add(xv, m1v[k], true);
          m1v[k] = f64Fma(dp, words, b, loc, cv, dv, m1v[k]);
          m2v[k] = f64Fma(dp, words, b, loc, dv, dp.add(xv, m1v[k], true), m2v[k]);
        }
      }
      addMomentsVec4(dp, words, b, loc, m0c, m1v, m2v, m0Stk[0], m1Stk[0], m2Stk[0]);
      int64_t mask = i + 1;
      for (int64_t j = 1; j < depth && (mask & 1) == 0; ++j) {
        addMomentsVec4(dp, words, b, loc, m0Stk[j - 1], m1Stk[j - 1], m2Stk[j - 1], m0Stk[j], m1Stk[j], m2Stk[j]);
        m0Stk[j - 1] = 0;
        m1Stk[j - 1] = {zero, zero, zero, zero};
        m2Stk[j - 1] = {zero, zero, zero, zero};
        mask >>= 1;
      }
    }
    for (int64_t i = 1; i < depth; ++i)
      addMomentsVec4(dp, words, b, loc, m0Stk[i], m1Stk[i], m2Stk[i], m0Stk[0], m1Stk[0], m2Stk[0]);

    int64_t m0 = 0;
    DeviceValue m1 = zero, m2 = zero;
    for (int64_t i = nVec * kVec; i < G; ++i) {
      DeviceValue xv = readTensorScalar(e, loc, x, baseOff + i);
      DeviceValue d = dp.add(xv, m1, true);
      ++m0;
      m1 = dp.add(m1, dp.product(d, f64Const(words, double(m0)), true));
      m2 = dp.add(m2, dp.product(d, dp.add(xv, m1, true)));
    }
    for (int k = 0; k < 4; ++k)
      addMomentsScalar(dp, words, b, loc, nVec, m1Stk[0][k], m2Stk[0][k], m0, m1, m2);

    DeviceValue var = dp.product(m2, f64Const(words, double(G)), true);
    DeviceValue rstd = dp.product(one, dp.sqrt(dp.add(var, epsVal)), true);
    groupMeans[static_cast<size_t>(ng)] = m1;
    groupRstds[static_cast<size_t>(ng)] = rstd;
  }

  DeviceResults results(outputShapes.size());
  DeviceTensor &yOut = results[0];
  yOut.logical = *yTypeOrErr;
  yOut.capacity = xVol;

  auto groupOf = [&](int64_t i) -> int64_t {
    int64_t ni = i / (C * HxW);
    int64_t c = (i / HxW) % C;
    return ni * groups + c / D;
  };
  for (int64_t begin = 0; begin < xVol; begin += lanes) {
    int64_t end = std::min(begin + lanes, xVol);
    llvm::SmallVector<int64_t> xOffs, cOffs;
    for (int64_t i = begin; i < end; ++i) {
      xOffs.push_back(i);
      cOffs.push_back((i / HxW) % C);
    }
    DeviceValue xv = readTensorOffsets(e, loc, x, xOffs);
    DeviceValue mv = groupMeans[static_cast<size_t>(groupOf(begin))];
    DeviceValue rv = groupRstds[static_cast<size_t>(groupOf(begin))];
    for (int64_t i = begin + 1; i < end; ++i) {
      int64_t ng = groupOf(i);
      if (ng != groupOf(begin)) {
        Value mLane = arith::CmpIOp::create(
            b, loc, arith::CmpIPredicate::eq, lanePos, words.constant(static_cast<int32_t>(i - begin)));
        mv = words.select(mLane, groupMeans[static_cast<size_t>(ng)], mv);
        rv = words.select(mLane, groupRstds[static_cast<size_t>(ng)], rv);
      }
    }
    DeviceValue yv;
    if (!affine) {
      yv = dp.product(dp.add(xv, mv, true), rv);
    } else {
      DeviceValue wv = hasW ? readTensorOffsets(e, loc, wTensor, cOffs) : one;
      DeviceValue bv = hasB ? readTensorOffsets(e, loc, bTensor, cOffs) : zero;
      DeviceValue sv = dp.product(rv, wv);
      DeviceValue shv = f64Fma(dp, words, b, loc, f64Neg(words, b, loc, mv), sv, bv);
      yv = f64Fma(dp, words, b, loc, sv, xv, shv);
    }
    yOut.append(yv);
  }
  if (native && results.size() >= 3) {
    DeviceTensor &mOut = results[1], &rOut = results[2];
    mOut.logical = *mTypeOrErr;
    rOut.logical = *rTypeOrErr;
    mOut.capacity = numGroupsTotal;
    rOut.capacity = numGroupsTotal;
    for (int64_t begin = 0; begin < numGroupsTotal; begin += lanes) {
      int64_t end = std::min(begin + lanes, numGroupsTotal);
      DeviceValue mv = groupMeans[static_cast<size_t>(begin)];
      DeviceValue rv = groupRstds[static_cast<size_t>(begin)];
      for (int64_t i = begin + 1; i < end; ++i) {
        Value mLane = arith::CmpIOp::create(
            b, loc, arith::CmpIPredicate::eq, lanePos, words.constant(static_cast<int32_t>(i - begin)));
        mv = words.select(mLane, groupMeans[static_cast<size_t>(i)], mv);
        rv = words.select(mLane, groupRstds[static_cast<size_t>(i)], rv);
      }
      mOut.append(mv);
      rOut.append(rv);
    }
  }
  return results;
}

} // namespace tspc::ir
#endif
