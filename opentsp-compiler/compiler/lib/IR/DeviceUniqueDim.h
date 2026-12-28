// Straight-line single-word i32 device lowering for native torch.ops.aten.unique_dim.default.
// Zero hardware loops/repeats (matches L3/L4 ISA in Sched/Pager.cpp:6), zero ONNX SSA expansion,
// zero host sorting. Reuses DeviceArrays, DeviceCompaction, DeviceWords, DeviceFloat, DeviceDouble.
//
// Cost-optimized (dimcost10 + unative11):
// - Native i1 predicates (eliminates i1<->i32 extui/trunci churn inside loops).
// - O(log n) readScalar via binary arrs.moved(a, +step) shifts; O(V) writeScalar (no delta/readVec).
// - Direct O(C*n) typed column gathers when !legacyRank && C <= n/2 (skips O(n^2) lessRows matrix).
// - Depth-0 heapsort compacts disjoint active segments (at most floor(n/17)) via DeviceCompaction,
//   running GCC 13.3 __make_heap/__sort_heap on scalar indices: O(C*log n) cmp, O(log n) read, O(V) write.
// - Final insertion uses order directly + arrs.moved(order, -1) (zero readVec in shift/keep).
// - Adjacent == merge and values output run in O(C*n) via vectorized column gathers.
#ifndef TSPC_IR_DEVICE_UNIQUE_DIM_H
#define TSPC_IR_DEVICE_UNIQUE_DIM_H

#include "DeviceCompact.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceTensor.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace tspc::ir {

inline mlir::FailureOr<DeviceResults> lowerTorchUniqueDim(
    DeviceEmitter &e, mlir::Operation *op, const DeviceTensor &x, int64_t along, bool legacyRank,
    mlir::ArrayRef<DeviceShape> outputShapes) {
  using namespace mlir;
  auto rt = dyn_cast<RankedTensorType>(x.logical);
  if (!rt || !rt.hasStaticShape() || rt.getRank() < 1 || !rt.getNumElements())
    return op->emitOpError("unique_dim requires static nonempty input");
  if (outputShapes.size() != 3)
    return op->emitOpError("unique_dim expects 3 results");
  if (along < 0) along += rt.getRank();
  if (along < 0 || along >= rt.getRank())
    return op->emitOpError("invalid unique_dim axis");
  int64_t n = rt.getDimSize(along);
  if (n > (1 << 22) / rt.getNumElements())
    return op->emitOpError("unique_dim comparison volume exceeds 2^22 guard");
  int64_t outer = 1, inner = 1;
  for (int64_t i = 0; i < along; ++i) outer *= rt.getDimSize(i);
  for (int64_t i = along + 1; i < rt.getRank(); ++i) inner *= rt.getDimSize(i);
  int64_t colsCount = outer * inner;
  bool directCols = !legacyRank && (colsCount <= std::max<int64_t>(1, n / 2));

  OpBuilder &b = e.b;
  Location loc = op->getLoc();
  int64_t lanes = e.lanes;
  DeviceWords words(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  DeviceArrays arrs(e, loc, n);
  using Vec = DeviceArrays::Array;
  int64_t V = arrs.vectors();
  Vec pos = arrs.positions();

  Type elem = rt.getElementType();
  bool isFloat = isa<FloatType>(elem);
  bool isF64 = elem.isF64();
  bool wide = isF64 || elem.isInteger(64);
  bool isUnsigned = elem.isUnsignedInteger();
  auto i1VecTy = VectorType::get({lanes}, b.getI1Type());
  auto i32VecTy = VectorType::get({lanes}, b.getI32Type());

  Value zero = words.constant(0), one = words.constant(1);
  Value cTrue = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i1VecTy, b.getBoolAttr(true)));
  Value cFalse = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i1VecTy, b.getBoolAttr(false)));
  Value zeroElem = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, rt)));
  Value zeroWord = wide ? arith::ConstantOp::create(b, loc, b.getZeroAttr(i32VecTy)) : Value();

  // Cache frequently used integer constants so IR-0 stays compact.
  DenseMap<int32_t, Value> constCache;
  auto cI32 = [&](int32_t val) -> Value {
    auto it = constCache.find(val);
    if (it != constCache.end()) return it->second;
    Value c = words.constant(val);
    constCache.try_emplace(val, c);
    return c;
  };
  auto splat = [&](int32_t c) { return Vec(static_cast<size_t>(V), cI32(c)); };
  auto splatB = [&](bool c) { return Vec(static_cast<size_t>(V), c ? cTrue : cFalse); };

  // Integer arithmetic helpers.
  auto addI = [&](Value a, Value c) { return arith::AddIOp::create(b, loc, a, c); };
  auto subI = [&](Value a, Value c) { return arith::SubIOp::create(b, loc, a, c); };
  auto andI = [&](Value a, Value c) { return arith::AndIOp::create(b, loc, a, c); };
  auto orI = [&](Value a, Value c) { return arith::OrIOp::create(b, loc, a, c); };
  auto eq1 = [&](Value a, Value c) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, a, c); };
  auto ne1 = [&](Value a, Value c) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, a, c); };
  auto lt1 = [&](Value a, Value c) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a, c); };
  auto gt1 = [&](Value a, Value c) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, a, c); };
  auto le1 = [&](Value a, Value c) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, a, c); };
  auto sel = [&](Value cond1, Value t, Value f) { return arith::SelectOp::create(b, loc, cond1, t, f); };
  // Pure cmp/and/or on i1 masks (Sched/Walk.cpp:513 allows and/or on i1, rejects xor and i1-valued select).
  auto b2i = [&](Value cond1) { return sel(cond1, one, zero); };
  auto i2b = [&](Value x01) { return ne1(x01, zero); };
  auto notB1 = [&](Value a) { return eq1(b2i(a), zero); };
  auto minI = [&](Value a, Value c) { return sel(lt1(a, c), a, c); };
  auto maxI = [&](Value a, Value c) { return sel(gt1(a, c), a, c); };
  auto clamp = [&](Value a) { return maxI(minI(a, cI32(int32_t(n - 1))), zero); };
  auto div2 = [&](Value a) { return words.rightNonNeg(a, 1); };
  // Sched/Walk.cpp has no arith.shli lowering; doubling uses addI(a, a) (exact modular i32).
  auto shl1 = [&](Value a) { return addI(a, a); };

  auto andVec = [&](const Vec &a, const Vec &c) {
    Vec r(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) r[size_t(v)] = andI(a[size_t(v)], c[size_t(v)]);
    return r;
  };
  auto notVec1 = [&](const Vec &a) {
    Vec r(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) r[size_t(v)] = notB1(a[size_t(v)]);
    return r;
  };
  auto pickVec = [&](const Vec &m1, const Vec &t, const Vec &f) {
    Vec r(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) r[size_t(v)] = sel(m1[size_t(v)], t[size_t(v)], f[size_t(v)]);
    return r;
  };
  auto addVec = [&](const Vec &a, const Vec &c) {
    Vec r(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) r[size_t(v)] = addI(a[size_t(v)], c[size_t(v)]);
    return r;
  };
  auto subVec = [&](const Vec &a, const Vec &c) {
    Vec r(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) r[size_t(v)] = subI(a[size_t(v)], c[size_t(v)]);
    return r;
  };
  auto inside1 = [&](Vec flags1) -> Vec {
    if (n % lanes)
      flags1.back() = andI(flags1.back(), e.laneMask(loc, 0, n % lanes));
    return flags1;
  };

  auto broadcastLane = [&](Value vec, int64_t li) {
    return e.moves.take(loc, {vec}, SmallVector<int64_t>(lanes, li));
  };
  auto readConst = [&](const Vec &a, int64_t k) -> Value {
    return broadcastLane(a[size_t(k / lanes)], k % lanes);
  };
  // O(log n) scalar index gather via binary arrs.moved(a, +step) shifts (lane 0 receives lane idx).
  // All intermediate partial sums stay <= idx < n, so valid lanes are never clipped.
  auto readScalar = [&](Vec a, Value idx) -> Value {
    if (n == 1) return broadcastLane(a.front(), 0);
    for (int64_t step = 1; step < n; step *= 2) {
      Value stays = eq1(andI(idx, cI32(int32_t(step))), zero);
      Vec shifted = arrs.moved(a, step);
      for (int64_t v = 0; v < V; ++v)
        a[size_t(v)] = sel(stays, a[size_t(v)], shifted[size_t(v)]);
    }
    return broadcastLane(a.front(), 0);
  };
  // O(V) single-target scalar write (no delta, no readVec).
  auto writeScalar = [&](Vec a, Value tgt, Value val, Value active1) -> Vec {
    for (int64_t v = 0; v < V; ++v)
      a[size_t(v)] = sel(andI(active1, eq1(pos[size_t(v)], tgt)), val, a[size_t(v)]);
    return a;
  };

  // Pre-broadcasted vector gather (reused across all comparisons on the same source array).
  auto readRawVec = [&](const Vec &a, const Vec &idx, Value initVal) -> Vec {
    bool isBool = cast<VectorType>(a.front().getType()).getElementType().isInteger(1);
    Vec out(static_cast<size_t>(V), initVal);
    for (int64_t sv = 0; sv < V; ++sv) {
      Value src = isBool ? b2i(a[size_t(sv)]) : a[size_t(sv)];
      for (int64_t sl = 0; sl < lanes && sv * lanes + sl < n; ++sl) {
        Value key = cI32(int32_t(sv * lanes + sl));
        Value val = broadcastLane(src, sl);
        if (isBool) val = i2b(val);
        for (int64_t dv = 0; dv < V; ++dv) {
          Value hit = eq1(idx[size_t(dv)], key);
          if (isBool)
            out[size_t(dv)] = orI(out[size_t(dv)], andI(hit, val));
          else
            out[size_t(dv)] = sel(hit, val, out[size_t(dv)]);
        }
      }
    }
    return out;
  };
  auto readVec = [&](const Vec &a, const Vec &idx) -> Vec { return readRawVec(a, idx, zero); };

  // Pre-broadcast helper for typed element arrays so readColVec reuses broadcast shuffles.
  struct ElemArray {
    Vec low, high; // high empty unless wide (f64/i64)
  };
  auto readRawVecCached = [&](ArrayRef<Value> bcast, const Vec &idx, Value initVal) -> Vec {
    Vec out(static_cast<size_t>(V), initVal);
    for (int64_t r = 0; r < n; ++r) {
      Value key = cI32(int32_t(r));
      Value val = bcast[size_t(r)];
      for (int64_t dv = 0; dv < V; ++dv)
        out[size_t(dv)] = sel(eq1(idx[size_t(dv)], key), val, out[size_t(dv)]);
    }
    return out;
  };
  auto scatterAdd = [&](const Vec &targets, const Vec &vals, const Vec &mask1) -> Vec {
    Vec out(static_cast<size_t>(V), zero);
    for (int64_t sv = 0; sv < V; ++sv) {
      for (int64_t sl = 0; sl < lanes && sv * lanes + sl < n; ++sl) {
        Value m = broadcastLane(b2i(mask1[size_t(sv)]), sl);
        Value t = broadcastLane(targets[size_t(sv)], sl);
        Value val = sel(i2b(m), broadcastLane(vals[size_t(sv)], sl), zero);
        for (int64_t dv = 0; dv < V; ++dv)
          out[size_t(dv)] = addI(out[size_t(dv)], sel(eq1(pos[size_t(dv)], t), val, zero));
      }
    }
    return out;
  };
  auto scatterSwap = [&](const Vec &a, const Vec &idx1, const Vec &idx2, const Vec &mask1) -> Vec {
    Vec delta(static_cast<size_t>(V), zero);
    for (int64_t sv = 0; sv < V; ++sv) {
      for (int64_t sl = 0; sl < lanes && sv * lanes + sl < n; ++sl) {
        Value u = broadcastLane(idx1[size_t(sv)], sl);
        Value w = broadcastLane(idx2[size_t(sv)], sl);
        Value m = andI(i2b(broadcastLane(b2i(mask1[size_t(sv)]), sl)), ne1(u, w));
        Value d1 = sel(m, subI(w, u), zero);
        Value d2 = sel(m, subI(u, w), zero);
        for (int64_t dv = 0; dv < V; ++dv) {
          delta[size_t(dv)] = addI(delta[size_t(dv)], sel(eq1(pos[size_t(dv)], u), d1, zero));
          delta[size_t(dv)] = addI(delta[size_t(dv)], sel(eq1(pos[size_t(dv)], w), d2, zero));
        }
      }
    }
    return readVec(a, addVec(pos, delta));
  };
  auto localCumsum = [&](const Vec &vals, const Vec &sid) -> Vec {
    Vec gp = arrs.count(vals);
    Vec prevIdx(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) prevIdx[size_t(v)] = maxI(subI(sid[size_t(v)], one), zero);
    Vec prev = readVec(gp, prevIdx);
    Vec out(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v)
      out[size_t(v)] = subI(gp[size_t(v)], sel(gt1(sid[size_t(v)], zero), prev[size_t(v)], zero));
    return out;
  };

  // Element comparison helpers returning i1 vector directly (exact IEEE NaN/signed-zero semantics).
  auto toF32 = [&](DeviceValue v) -> Value {
    if (elem.isF32()) return v.low;
    if (elem.isF16()) return arith::ExtFOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), v.low);
    return fp.unpackBFloat(v.low);
  };
  auto cmpPair1 = [&](DeviceValue u, DeviceValue v, bool wantEq) -> Value {
    if (isFloat && !isF64) {
      auto pred = wantEq ? arith::CmpFPredicate::OEQ : arith::CmpFPredicate::OLT;
      return arith::CmpFOp::create(b, loc, pred, toF32(u), toF32(v));
    }
    if (isF64) {
      DeviceDouble dd(b, loc, lanes);
      return i2b(dd.compare(wantEq ? "eq" : "lt", u, v));
    }
    return i2b(wantEq ? words.equal(u, v) : words.less(u, v, isUnsigned));
  };

  // Load typed columns once when directCols is active (used for O(C*n) / O(C*log n) comparisons,
  // adjacent == merge, and values output).
  SmallVector<ElemArray> cols;
  SmallVector<SmallVector<Value>> colBcastLow, colBcastHigh;
  if (directCols) {
    cols.resize(static_cast<size_t>(colsCount));
    colBcastLow.resize(static_cast<size_t>(colsCount));
    if (wide) colBcastHigh.resize(static_cast<size_t>(colsCount));
    for (int64_t j = 0; j < outer; ++j) {
      for (int64_t i = 0; i < inner; ++i) {
        int64_t c = j * inner + i;
        cols[size_t(c)].low.resize(static_cast<size_t>(V));
        if (wide) cols[size_t(c)].high.resize(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v) {
          SmallVector<int64_t> offs;
          for (int64_t l = 0; l < lanes; ++l) {
            int64_t r = std::min<int64_t>(v * lanes + l, n - 1);
            offs.push_back((j * n + r) * inner + i);
          }
          DeviceValue dv = x.read(e.moves, loc, offs);
          cols[size_t(c)].low[size_t(v)] = dv.low;
          if (wide) cols[size_t(c)].high[size_t(v)] = dv.high;
        }
        colBcastLow[size_t(c)].reserve(static_cast<size_t>(n));
        if (wide) colBcastHigh[size_t(c)].reserve(static_cast<size_t>(n));
        for (int64_t r = 0; r < n; ++r) {
          colBcastLow[size_t(c)].push_back(broadcastLane(cols[size_t(c)].low[size_t(r / lanes)], r % lanes));
          if (wide)
            colBcastHigh[size_t(c)].push_back(broadcastLane(cols[size_t(c)].high[size_t(r / lanes)], r % lanes));
        }
      }
    }
  }

  // Pairwise matrix ONLY for legacyRank or wide rows (colsCount > n / 2).
  SmallVector<Vec> lessRows;
  if (!directCols) {
    lessRows.assign(static_cast<size_t>(n), Vec(static_cast<size_t>(V), cFalse));
    for (int64_t r1 = 0; r1 < n; ++r1) {
      for (int64_t v = 0; v < V; ++v) {
        Value undecided = cTrue, isLt = cFalse;
        for (int64_t j = 0; j < outer; ++j) {
          for (int64_t i = 0; i < inner; ++i) {
            DeviceValue u = x.read(e.moves, loc, SmallVector<int64_t>(lanes, (j * n + r1) * inner + i));
            SmallVector<int64_t> r2Off;
            for (int64_t l = 0; l < lanes; ++l) {
              int64_t r2 = std::min<int64_t>(v * lanes + l, n - 1);
              r2Off.push_back((j * n + r2) * inner + i);
            }
            DeviceValue w = x.read(e.moves, loc, r2Off);
            Value lt = cmpPair1(u, w, false);
            Value gt = cmpPair1(w, u, false);
            isLt = orI(isLt, andI(undecided, lt));
            undecided = andI(undecided, notB1(orI(lt, gt)));
          }
        }
        if (v * lanes + lanes > n)
          isLt = andI(isLt, e.laneMask(loc, 0, n - v * lanes));
        lessRows[size_t(r1)][size_t(v)] = isLt;
      }
    }
  }

  // Vector comparison: returns i1 Vec of less(u[p], w[p]).
  auto cmpLessVec1 = [&](const Vec &u, const Vec &w) -> Vec {
    if (directCols) {
      Vec undecided = splatB(true), isLt = splatB(false);
      for (int64_t c = 0; c < colsCount; ++c) {
        Vec uLow = readRawVecCached(colBcastLow[size_t(c)], u, zeroElem);
        Vec wLow = readRawVecCached(colBcastLow[size_t(c)], w, zeroElem);
        Vec uHigh, wHigh;
        if (wide) {
          uHigh = readRawVecCached(colBcastHigh[size_t(c)], u, zeroWord);
          wHigh = readRawVecCached(colBcastHigh[size_t(c)], w, zeroWord);
        }
        for (int64_t v = 0; v < V; ++v) {
          DeviceValue uv(uLow[size_t(v)], wide ? uHigh[size_t(v)] : Value());
          DeviceValue wv(wLow[size_t(v)], wide ? wHigh[size_t(v)] : Value());
          Value lt = cmpPair1(uv, wv, false);
          Value gt = cmpPair1(wv, uv, false);
          isLt[size_t(v)] = orI(isLt[size_t(v)], andI(undecided[size_t(v)], lt));
          undecided[size_t(v)] = andI(undecided[size_t(v)], notB1(orI(lt, gt)));
        }
      }
      return isLt;
    }
    Vec out = splatB(false);
    for (int64_t r1 = 0; r1 < n; ++r1) {
      Vec row = readRawVec(lessRows[size_t(r1)], w, cFalse);
      Value key = cI32(int32_t(r1));
      for (int64_t v = 0; v < V; ++v)
        out[size_t(v)] = orI(out[size_t(v)], andI(eq1(u[size_t(v)], key), row[size_t(v)]));
    }
    return out;
  };
  // Scalar comparison: returns splatted i1 vector of less(u, w). O(C * log n) for directCols!
  auto cmpLessScalar1 = [&](Value u, Value w) -> Value {
    if (directCols) {
      Value undecided = cTrue, isLt = cFalse;
      for (int64_t c = 0; c < colsCount; ++c) {
        DeviceValue uv(readScalar(cols[size_t(c)].low, u), wide ? readScalar(cols[size_t(c)].high, u) : Value());
        DeviceValue wv(readScalar(cols[size_t(c)].low, w), wide ? readScalar(cols[size_t(c)].high, w) : Value());
        Value lt = cmpPair1(uv, wv, false);
        Value gt = cmpPair1(wv, uv, false);
        isLt = orI(isLt, andI(undecided, lt));
        undecided = andI(undecided, notB1(orI(lt, gt)));
      }
      return isLt;
    }
    Value out = cFalse;
    for (int64_t r1 = 0; r1 < n; ++r1) {
      Vec rowI(static_cast<size_t>(V));
      for (int64_t v = 0; v < V; ++v) rowI[size_t(v)] = b2i(lessRows[size_t(r1)][size_t(v)]);
      Value bit = i2b(readScalar(rowI, w));
      out = orI(out, andI(eq1(u, cI32(int32_t(r1))), bit));
    }
    return out;
  };
  // Row-scalar vs vector comparison: O(C * n) for directCols, O(n) for lessRows!
  auto cmpLessRowScalar1 = [&](Value u, const Vec &w) -> Vec {
    if (directCols) {
      Vec undecided = splatB(true), isLt = splatB(false);
      for (int64_t c = 0; c < colsCount; ++c) {
        DeviceValue uv(readScalar(cols[size_t(c)].low, u), wide ? readScalar(cols[size_t(c)].high, u) : Value());
        Vec wLow = readRawVecCached(colBcastLow[size_t(c)], w, zeroElem);
        Vec wHigh;
        if (wide) wHigh = readRawVecCached(colBcastHigh[size_t(c)], w, zeroWord);
        for (int64_t v = 0; v < V; ++v) {
          DeviceValue wv(wLow[size_t(v)], wide ? wHigh[size_t(v)] : Value());
          Value lt = cmpPair1(uv, wv, false);
          Value gt = cmpPair1(wv, uv, false);
          isLt[size_t(v)] = orI(isLt[size_t(v)], andI(undecided[size_t(v)], lt));
          undecided[size_t(v)] = andI(undecided[size_t(v)], notB1(orI(lt, gt)));
        }
      }
      return isLt;
    }
    // Select the single row lessRows[u] FIRST across r1 (O(n*V)), THEN readVec by w ONCE (O(n*V))!
    Vec selected(static_cast<size_t>(V), cFalse);
    for (int64_t r1 = 0; r1 < n; ++r1) {
      Value eq = eq1(u, cI32(int32_t(r1)));
      for (int64_t v = 0; v < V; ++v)
        selected[size_t(v)] = orI(selected[size_t(v)], andI(eq, lessRows[size_t(r1)][size_t(v)]));
    }
    return readRawVec(selected, w, cFalse);
  };

  Vec order = pos, place(static_cast<size_t>(V), zero);
  if (legacyRank) {
    Vec lower(static_cast<size_t>(V), zero);
    for (int64_t r1 = 0; r1 < n; ++r1) {
      for (int64_t v = 0; v < V; ++v)
        lower[size_t(v)] = addI(lower[size_t(v)], b2i(lessRows[size_t(r1)][size_t(v)]));
    }
    for (int64_t r1 = 0; r1 < n; ++r1) {
      Value li = readConst(lower, r1);
      Value key = cI32(int32_t(r1));
      Value cnt = zero;
      for (int64_t v = 0; v < V; ++v) {
        Value ahead = orI(lt1(lower[size_t(v)], li), andI(eq1(lower[size_t(v)], li), lt1(pos[size_t(v)], key)));
        Value aheadI = b2i(ahead);
        if (v * lanes + lanes > n)
          aheadI = sel(e.laneMask(loc, 0, n - v * lanes), aheadI, zero);
        DeviceArrays laneArr(e, loc, lanes);
        Value part = zero;
        laneArr.count({aheadI}, &part);
        cnt = addI(cnt, part);
      }
      for (int64_t v = 0; v < V; ++v)
        place[size_t(v)] = sel(eq1(pos[size_t(v)], key), cnt, place[size_t(v)]);
    }
    order = scatterAdd(place, pos, splatB(true));
  } else {
    // PyTorch 2.13.0 CPU (GCC 13.3 libstdc++ std::sort): shrink5 parallel Hoare + scalar-compacted depth-0 heapsort + moved insertion.
    if (n > 16) {
      int64_t rawDepth = 0;
      for (int64_t t = n; t > 1; t >>= 1) rawDepth += 2;
      int64_t maxDepth = std::min(rawDepth, n - 16);
      Vec segId = splat(0), segEnd = splat(int32_t(n));
      for (int64_t lvl = 0; lvl < maxDepth; ++lvl) {
        Vec segLen = subVec(segEnd, segId);
        Vec active(static_cast<size_t>(V)), isHead(static_cast<size_t>(V));
        Vec ia(static_cast<size_t>(V)), ib(static_cast<size_t>(V)), ic(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v) {
          active[size_t(v)] = gt1(segLen[size_t(v)], cI32(16));
          isHead[size_t(v)] = andI(active[size_t(v)], eq1(pos[size_t(v)], segId[size_t(v)]));
          ia[size_t(v)] = clamp(addI(segId[size_t(v)], one));
          ib[size_t(v)] = clamp(addI(segId[size_t(v)], div2(segLen[size_t(v)])));
          ic[size_t(v)] = clamp(subI(segEnd[size_t(v)], one));
        }
        active = inside1(active);
        isHead = inside1(isHead);
        Vec ea = readVec(order, ia), eb = readVec(order, ib), ec = readVec(order, ic);
        Vec ab = cmpLessVec1(ea, eb), bc = cmpLessVec1(eb, ec), ac = cmpLessVec1(ea, ec);
        Vec pickIdx(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v)
          pickIdx[size_t(v)] = sel(ab[size_t(v)],
                                   sel(bc[size_t(v)], ib[size_t(v)], sel(ac[size_t(v)], ic[size_t(v)], ia[size_t(v)])),
                                   sel(ac[size_t(v)], ia[size_t(v)], sel(bc[size_t(v)], ic[size_t(v)], ib[size_t(v)])));
        order = scatterSwap(order, pos, pickIdx, isHead);

        Vec piv = readVec(order, segId);
        Vec opL = cmpLessVec1(order, piv), opR = cmpLessVec1(piv, order);
        Vec isL(static_cast<size_t>(V)), isR(static_cast<size_t>(V));
        Vec isLI(static_cast<size_t>(V)), isRI(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v) {
          isL[size_t(v)] = andI(active[size_t(v)], andI(gt1(pos[size_t(v)], segId[size_t(v)]), notB1(opL[size_t(v)])));
          isR[size_t(v)] = andI(active[size_t(v)], notB1(opR[size_t(v)]));
          isLI[size_t(v)] = b2i(isL[size_t(v)]);
          isRI[size_t(v)] = b2i(isR[size_t(v)]);
        }
        Vec lp = localCumsum(isLI, segId), rp = localCumsum(isRI, segId);
        Vec endIdx(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v) endIdx[size_t(v)] = clamp(subI(segEnd[size_t(v)], one));
        Vec lCnt = readVec(lp, endIdx), rCnt = readVec(rp, endIdx);
        Vec lSlot(static_cast<size_t>(V)), rSlot(static_cast<size_t>(V));
        Vec lPos(static_cast<size_t>(V)), rPos(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v) {
          lSlot[size_t(v)] = sel(isL[size_t(v)], addI(segId[size_t(v)], subI(lp[size_t(v)], one)), zero);
          rSlot[size_t(v)] = sel(isR[size_t(v)], addI(segId[size_t(v)], subI(rCnt[size_t(v)], rp[size_t(v)])), zero);
          lPos[size_t(v)] = sel(isL[size_t(v)], pos[size_t(v)], zero);
          rPos[size_t(v)] = sel(isR[size_t(v)], pos[size_t(v)], zero);
        }
        Vec lIdx = scatterAdd(lSlot, lPos, isL);
        Vec rIdx = scatterAdd(rSlot, rPos, isR);
        Vec hasL = scatterAdd(lSlot, splat(1), isL);
        Vec hasR = scatterAdd(rSlot, splat(1), isR);
        Vec doSwap(static_cast<size_t>(V)), doSwapI(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v) {
          doSwap[size_t(v)] = andI(active[size_t(v)],
                                   andI(gt1(hasL[size_t(v)], zero),
                                        andI(gt1(hasR[size_t(v)], zero), lt1(lIdx[size_t(v)], rIdx[size_t(v)]))));
          doSwapI[size_t(v)] = b2i(doSwap[size_t(v)]);
        }
        order = scatterSwap(order, lIdx, rIdx, doSwap);

        Vec swpCnt = readVec(localCumsum(doSwapI, segId), endIdx);
        Vec iNS(static_cast<size_t>(V)), jPS(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v) {
          iNS[size_t(v)] = clamp(addI(segId[size_t(v)], swpCnt[size_t(v)]));
          jPS[size_t(v)] = clamp(addI(segId[size_t(v)], subI(swpCnt[size_t(v)], one)));
        }
        Vec iNG = readVec(lIdx, iNS), jPG = readVec(rIdx, jPS);
        for (int64_t v = 0; v < V; ++v) {
          Value iNext = sel(lt1(swpCnt[size_t(v)], lCnt[size_t(v)]), iNG[size_t(v)], segEnd[size_t(v)]);
          Value jPrev = sel(gt1(swpCnt[size_t(v)], zero), jPG[size_t(v)], segEnd[size_t(v)]);
          Value cut = minI(iNext, jPrev);
          Value shrink = andI(active[size_t(v)], andI(gt1(cut, segId[size_t(v)]), lt1(cut, segEnd[size_t(v)])));
          Value goLeft = lt1(pos[size_t(v)], cut);
          segId[size_t(v)] = sel(shrink, sel(goLeft, segId[size_t(v)], cut), segId[size_t(v)]);
          segEnd[size_t(v)] = sel(shrink, sel(goLeft, cut, segEnd[size_t(v)]), segEnd[size_t(v)]);
        }
      }
      // Depth-0 heapsort fallback ONLY when n > 16 + 2*floor(log2(n)).
      // Tightened active-leaf theorem at depth D = maxDepth:
      // Every active leaf has width >= 17. Along any surviving path, at most m-1 sibling branches
      // can contain another of the m active leaves, leaving >= max(0, D - m + 1) disjoint nonempty
      // siblings (guaranteed by median-of-3 sentinel theorem). Hence n >= 17*m + max(0, D - m + 1),
      // so m <= min(n / 17, max(0, (n - D - 1) / 16)). For n=37, D=10: m <= min(2, 1) = 1.
      if (n > 16 + rawDepth) {
        Vec segLen = subVec(segEnd, segId);
        Vec hHeadI(static_cast<size_t>(V));
        for (int64_t v = 0; v < V; ++v)
          hHeadI[size_t(v)] = b2i(andI(gt1(segLen[size_t(v)], cI32(16)), eq1(pos[size_t(v)], segId[size_t(v)])));
        DeviceCompaction activeSegs(e, loc, hHeadI, n);
        Vec compId = activeSegs.apply(segId);
        Vec compEnd = activeSegs.apply(segEnd);
        int64_t maxActiveSegs = std::min<int64_t>(n / 17, std::max<int64_t>(0, (n - maxDepth - 1) / 16));
        int64_t maxLen = n - maxDepth;
        auto floorLog2 = [](int64_t x) -> int64_t {
          int64_t k = 0;
          while (x > 1) { x >>= 1; ++k; }
          return k;
        };

        auto adjustHeapScalar = [&](Vec a, Value sId, Value holeInit, Value lenS, Value valS, Value actS,
                                    int64_t stepBound) -> Vec {
          Value top = holeInit, hole = holeInit, sc = holeInit;
          Value halfM1 = div2(maxI(subI(lenS, one), zero));
          Value halfM2 = div2(maxI(subI(lenS, cI32(2)), zero));
          Value lenEven = eq1(andI(lenS, one), zero);
          for (int64_t step = 0; step < stepBound; ++step) {
            Value can = andI(actS, lt1(sc, halfM1));
            Value nxtR = shl1(addI(sc, one));
            Value nxtL = subI(nxtR, one);
            Value rIdx = clamp(addI(sId, nxtR));
            Value lIdx = clamp(addI(sId, nxtL));
            Value rVal = readScalar(a, rIdx);
            Value lVal = readScalar(a, lIdx);
            Value rLess = cmpLessScalar1(rVal, lVal);
            Value nxt = sel(rLess, nxtL, nxtR);
            Value nxtVal = sel(rLess, lVal, rVal);
            Value tgt = clamp(addI(sId, hole));
            a = writeScalar(a, tgt, nxtVal, can);
            hole = sel(can, nxt, hole);
            sc = sel(can, nxt, sc);
          }
          if (stepBound > 0) {
            Value single = andI(actS, andI(lenEven, eq1(sc, halfM2)));
            Value scS = subI(shl1(addI(sc, one)), one);
            Value srcS = readScalar(a, clamp(addI(sId, scS)));
            Value tgtS = clamp(addI(sId, hole));
            a = writeScalar(a, tgtS, srcS, single);
            hole = sel(single, scS, hole);
          }
          for (int64_t step = 0; step < stepBound; ++step) {
            Value parent = div2(maxI(subI(hole, one), zero));
            Value pVal = readScalar(a, clamp(addI(sId, parent)));
            Value push = andI(actS, andI(gt1(hole, top), cmpLessScalar1(pVal, valS)));
            Value tgtP = clamp(addI(sId, hole));
            a = writeScalar(a, tgtP, pVal, push);
            hole = sel(push, parent, hole);
          }
          return writeScalar(a, clamp(addI(sId, hole)), valS, actS);
        };

        for (int64_t s = 0; s < maxActiveSegs; ++s) {
          Value sLive = lt1(cI32(int32_t(s)), activeSegs.total);
          Value sId = readConst(compId, s);
          Value sEnd = readConst(compEnd, s);
          Value sLen = subI(sEnd, sId);
          Value sHalfM2 = div2(maxI(subI(sLen, cI32(2)), zero));
          // Per-parent exact worst-case depth: floor(log2(maxLen / (p + 1))).
          for (int64_t p = (maxLen - 2) / 2; p >= 0; --p) {
            Value pC = cI32(int32_t(p));
            Value act = andI(sLive, le1(pC, sHalfM2));
            Value val = readScalar(order, clamp(addI(sId, pC)));
            int64_t stepBound = floorLog2(maxLen / (p + 1));
            order = adjustHeapScalar(order, sId, pC, sLen, val, act, stepBound);
          }
          // Per-curLen exact worst-case depth: floor(log2(curLen - 1)).
          for (int64_t curLen = maxLen; curLen > 1; --curLen) {
            Value clC = cI32(int32_t(curLen));
            Value act = andI(sLive, le1(clC, sLen));
            Value lastIdx = clamp(addI(sId, cI32(int32_t(curLen - 1))));
            Value val = readScalar(order, lastIdx);
            Value firstVal = readScalar(order, clamp(sId));
            order = writeScalar(order, lastIdx, firstVal, act);
            int64_t stepBound = floorLog2(curLen - 1);
            order = adjustHeapScalar(order, sId, zero, cI32(int32_t(curLen - 1)), val, act, stepBound);
          }
        }
      }
    }
    // Final insertion sort using order directly (keep) and arrs.moved(order, -1) (shift).
    for (int64_t i = 1; i < n; ++i) {
      Value iC = cI32(int32_t(i));
      Value val = readConst(order, i);
      Vec ltRow = cmpLessRowScalar1(val, order);
      Value pred = cI32(-1);
      for (int64_t v = 0; v < V; ++v) {
        Value notLt = andI(notB1(ltRow[size_t(v)]), lt1(pos[size_t(v)], iC));
        if (v * lanes + lanes > n)
          notLt = andI(notLt, e.laneMask(loc, 0, n - v * lanes));
        Value notLtI = b2i(notLt);
        for (int64_t l = 0; l < lanes && v * lanes + l < i; ++l) {
          Value nl = i2b(broadcastLane(notLtI, l));
          pred = sel(nl, cI32(int32_t(v * lanes + l)), pred);
        }
      }
      Value ins = addI(pred, one);
      if (i < 16)
        ins = sel(i2b(broadcastLane(b2i(ltRow.front()), 0)), zero, ins);
      Vec shiftV = arrs.moved(order, -1);
      for (int64_t v = 0; v < V; ++v) {
        Value upd = sel(lt1(pos[size_t(v)], ins), order[size_t(v)],
                        sel(eq1(pos[size_t(v)], ins), val, shiftV[size_t(v)]));
        order[size_t(v)] = sel(gt1(pos[size_t(v)], iC), order[size_t(v)], upd);
      }
    }
    place = scatterAdd(order, pos, splatB(true));
  }

  // Merge adjacent sorted rows equal by == (NaN != anything; -0.0 == +0.0).
  Vec startsI(static_cast<size_t>(V), zero);
  if (directCols) {
    Vec sameAll = splatB(true);
    for (int64_t c = 0; c < colsCount; ++c) {
      Vec sLow = readRawVecCached(colBcastLow[size_t(c)], order, zeroElem);
      Vec pLow = arrs.moved(sLow, -1);
      Vec sHigh, pHigh;
      if (wide) {
        sHigh = readRawVecCached(colBcastHigh[size_t(c)], order, zeroWord);
        pHigh = arrs.moved(sHigh, -1);
      }
      for (int64_t v = 0; v < V; ++v) {
        DeviceValue sv(sLow[size_t(v)], wide ? sHigh[size_t(v)] : Value());
        DeviceValue pv(pLow[size_t(v)], wide ? pHigh[size_t(v)] : Value());
        sameAll[size_t(v)] = andI(sameAll[size_t(v)], cmpPair1(sv, pv, true));
      }
    }
    for (int64_t v = 0; v < V; ++v)
      startsI[size_t(v)] = b2i(orI(eq1(pos[size_t(v)], zero), notB1(sameAll[size_t(v)])));
  } else {
    for (int64_t k = 0; k < n; ++k) {
      Value isStart = one;
      if (k > 0) {
        Value curR = readConst(order, k);
        Value prevR = readConst(order, k - 1);
        Value sameRow = cTrue;
        for (int64_t j = 0; j < outer; ++j) {
          for (int64_t c = 0; c < inner; ++c) {
            DeviceValue u(zeroElem, wide ? zeroElem : Value());
            DeviceValue w = u;
            for (int64_t r = 0; r < n; ++r) {
              DeviceValue rx = x.read(e.moves, loc, SmallVector<int64_t>(lanes, (j * n + r) * inner + c));
              Value key = cI32(int32_t(r));
              u = words.select(eq1(curR, key), rx, u);
              w = words.select(eq1(prevR, key), rx, w);
            }
            sameRow = andI(sameRow, cmpPair1(u, w, true));
          }
        }
        isStart = b2i(notB1(sameRow));
      }
      int64_t v = k / lanes, l = k % lanes;
      startsI[size_t(v)] = sel(e.laneMask(loc, l, l + 1), isStart, startsI[size_t(v)]);
    }
  }
  startsI = arrs.inside(startsI);

  // Compaction, counts, and inverse (skip unused count/inverse paths).
  DeviceCompaction front(e, loc, startsI, n);
  Value uniqueCount = front.total;
  Vec keepOrig = front.apply(order);
  Vec ranked = subVec(arrs.count(startsI), splat(1));

  auto asked = [&](size_t idx) { return outputShapes[idx].capacity != 0; };
  DeviceResults results(3);
  // res[0]: values (when outer > 1, compact live rOut < uniqueCount slices contiguously at runtime stride uniqueCount * inner)
  {
    auto t0 = cast<RankedTensorType>(outputShapes[0].type);
    DeviceTensor &out = results[0];
    out.logical = t0;
    if (!t0.hasStaticShape())
      for (int64_t d = 0; d < t0.getRank(); ++d)
        out.dimensions.push_back(d == along ? DeviceValue(uniqueCount, zero) : words.integer(t0.getDimSize(d)));
    out.capacity = rt.getNumElements();
    int64_t outVecs = (out.capacity + lanes - 1) / lanes;
    Vec unpackedLow(static_cast<size_t>(outVecs));
    Vec unpackedHigh(wide ? static_cast<size_t>(outVecs) : 0);
    Value blank = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, t0)));
    DeviceValue nothing(blank, wide ? blank : Value());
    if (directCols) {
      SmallVector<Vec> outLow(static_cast<size_t>(colsCount)), outHigh(static_cast<size_t>(colsCount));
      for (int64_t c = 0; c < colsCount; ++c) {
        outLow[size_t(c)] = readRawVecCached(colBcastLow[size_t(c)], keepOrig, zeroElem);
        if (wide) outHigh[size_t(c)] = readRawVecCached(colBcastHigh[size_t(c)], keepOrig, zeroWord);
      }
      for (int64_t start = 0; start < out.capacity; start += lanes) {
        int64_t vi = start / lanes;
        int64_t end = std::min(start + lanes, out.capacity);
        DeviceValue item = nothing;
        for (int64_t li = 0; li < end - start; ++li) {
          int64_t p = start + li;
          int64_t o = p / (n * inner), rOut = (p / inner) % n, c = p % inner;
          int64_t colIdx = o * inner + c;
          DeviceValue rowElem(readConst(outLow[size_t(colIdx)], rOut),
                              wide ? readConst(outHigh[size_t(colIdx)], rOut) : Value());
          item = words.select(e.laneMask(loc, li, li + 1), rowElem, item);
        }
        unpackedLow[size_t(vi)] = item.low;
        if (wide) unpackedHigh[size_t(vi)] = item.high;
      }
    } else {
      for (int64_t start = 0; start < out.capacity; start += lanes) {
        int64_t vi = start / lanes;
        int64_t end = std::min(start + lanes, out.capacity);
        DeviceValue item = nothing;
        for (int64_t li = 0; li < end - start; ++li) {
          int64_t p = start + li;
          int64_t o = p / (n * inner), rOut = (p / inner) % n, c = p % inner;
          Value srcRow = readConst(keepOrig, rOut);
          DeviceValue rowElem = nothing;
          for (int64_t r = 0; r < n; ++r) {
            DeviceValue rx = x.read(e.moves, loc, SmallVector<int64_t>(lanes, (o * n + r) * inner + c));
            rowElem = words.select(eq1(srcRow, cI32(int32_t(r))), rx, rowElem);
          }
          item = words.select(e.laneMask(loc, li, li + 1), rowElem, item);
        }
        unpackedLow[size_t(vi)] = item.low;
        if (wide) unpackedHigh[size_t(vi)] = item.high;
      }
    }
    if (outer > 1) {
      Vec liveI(static_cast<size_t>(outVecs), zero);
      for (int64_t start = 0; start < out.capacity; start += lanes) {
        int64_t vi = start / lanes;
        int64_t end = std::min(start + lanes, out.capacity);
        Value flag = zero;
        for (int64_t li = 0; li < end - start; ++li) {
          int64_t p = start + li;
          int64_t rOut = (p / inner) % n;
          Value live = b2i(lt1(cI32(int32_t(rOut)), uniqueCount));
          flag = sel(e.laneMask(loc, li, li + 1), live, flag);
        }
        liveI[size_t(vi)] = flag;
      }
      DeviceCompaction pack(e, loc, liveI, out.capacity);
      unpackedLow = pack.apply(unpackedLow);
      if (wide) unpackedHigh = pack.apply(unpackedHigh);
    }
    for (int64_t vi = 0; vi < outVecs; ++vi)
      out.append(DeviceValue(unpackedLow[size_t(vi)], wide ? unpackedHigh[size_t(vi)] : Value()));
  }
  // res[1]: inverse (i64, widened only at output boundary)
  {
    auto t1 = cast<RankedTensorType>(outputShapes[1].type);
    DeviceTensor &out = results[1];
    out.logical = t1;
    out.capacity = asked(1) ? n : 0;
    if (asked(1)) {
      Vec inv = readVec(ranked, place);
      for (int64_t v = 0; v < V; ++v) out.append(DeviceValue(inv[size_t(v)], zero));
    }
  }
  // res[2]: counts (i64, widened only at output boundary)
  {
    auto t2 = cast<RankedTensorType>(outputShapes[2].type);
    DeviceTensor &out = results[2];
    out.logical = t2;
    if (!t2.hasStaticShape()) out.dimensions.push_back(DeviceValue(uniqueCount, zero));
    out.capacity = asked(2) ? n : 0;
    if (asked(2)) {
      Vec runMarks(static_cast<size_t>(V));
      for (int64_t v = 0; v < V; ++v) runMarks[size_t(v)] = sel(i2b(startsI[size_t(v)]), pos[size_t(v)], zero);
      Vec ends = arrs.fill(arrs.moved(runMarks, 1), /*fromRight=*/true);
      Vec freq(static_cast<size_t>(V));
      for (int64_t v = 0; v < V; ++v) {
        Value stop = sel(eq1(ends[size_t(v)], zero), cI32(int32_t(n)), ends[size_t(v)]);
        freq[size_t(v)] = sel(i2b(startsI[size_t(v)]), subI(stop, pos[size_t(v)]), zero);
      }
      Vec cnts = front.apply(freq);
      for (int64_t v = 0; v < V; ++v) out.append(DeviceValue(cnts[size_t(v)], zero));
    }
  }
  return results;
}

} // namespace tspc::ir
#endif
