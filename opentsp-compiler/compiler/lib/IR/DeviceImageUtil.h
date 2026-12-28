#ifndef TSPC_IR_DEVICEIMAGEUTIL_H
#define TSPC_IR_DEVICEIMAGEUTIL_H
#include "DeviceBlock.h"
#include "DeviceWords.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/DenseMap.h"
#include <cmath>
#include <cstring>

namespace tspc::ir::img {

/// Cached constant/vector builder restricted strictly to legal OpenTSP scheduled
/// instructions (`cmpi eq/ne/slt/sle/sgt/sge` on i32, `select` on i32/f32/i1,
/// `andi`/`ori` on i32/i1, `add`/`sub`/`mul`/`minsi`/`maxsi` i32, `absi`,
/// `sitofp`, `tile.convert`, `tile.reduce` i32/f32, `tile.distribute_first`,
/// `tile.reduce_bcast` f32, `tile.shift`).
struct ImgCtx {
  DeviceEmitter &device;
  mlir::OpBuilder &b;
  mlir::Location loc;
  int64_t lanes;
  DeviceWords words;
  mlir::VectorType i32Ty, f32Ty, i1Ty;
  mlir::Value zero, one, fZero, trueM, falseM;
  mlir::Value laneIds, laneIds1, laneIds2, laneIds4, lane0Mask, lt16Mask, lt256Mask;

  llvm::DenseMap<int32_t, mlir::Value> i32Cache;
  llvm::DenseMap<uint32_t, mlir::Value> f32Cache;
  llvm::DenseMap<std::pair<mlir::Value, int64_t>, mlir::Value> rb0Cache;

  mlir::Value pow2VecI32, pow2Inv16VecI32, pow2L16Vec, revMaskVec, revWeightVecI32;

  ImgCtx(DeviceEmitter &device, mlir::OpBuilder &b, mlir::Location loc, int64_t lanes)
      : device(device), b(b), loc(loc), lanes(lanes), words(b, loc, lanes),
        i32Ty(mlir::VectorType::get({lanes}, b.getI32Type())),
        f32Ty(mlir::VectorType::get({lanes}, b.getF32Type())),
        i1Ty(mlir::VectorType::get({lanes}, b.getI1Type())) {
    zero = cI32(0);
    one = cI32(1);
    fZero = cF32(0.0f);
    trueM = mlir::arith::ConstantOp::create(
        b, loc, mlir::DenseElementsAttr::get(i1Ty, b.getBoolAttr(true)));
    falseM = mlir::arith::ConstantOp::create(
        b, loc, mlir::DenseElementsAttr::get(i1Ty, b.getBoolAttr(false)));

    llvm::SmallVector<int32_t> ids(lanes), ids1(lanes, -1), ids2(lanes, -1), ids4(lanes, -1), lt16(lanes, 0),
        lt256(lanes, 0);
    llvm::SmallVector<bool> l0(lanes, false);
    l0[0] = true;
    for (int64_t i = 0; i < lanes; ++i) {
      ids[i] = int32_t(i);
      if (i < 16) {
        ids1[i] = int32_t(i + 1);
        ids2[i] = int32_t(i * 2);
        ids4[i] = int32_t(i * 4);
        lt16[i] = 1;
      }
      if (i < 256)
        lt256[i] = 1;
    }
    laneIds = cI32Vec(ids);
    laneIds1 = cI32Vec(ids1);
    laneIds2 = cI32Vec(ids2);
    laneIds4 = cI32Vec(ids4);
    lane0Mask = mlir::arith::ConstantOp::create(
        b, loc, mlir::DenseElementsAttr::get(i1Ty, llvm::ArrayRef<bool>(l0)));
    lt16Mask = eqM(cI32Vec(lt16), one);
    lt256Mask = (lanes <= 256) ? trueM : eqM(cI32Vec(lt256), one);

    llvm::SmallVector<int32_t> p2(lanes, 0), p2i(lanes, 0), p2L(lanes, 0), revM(lanes, 0), revW(lanes, 0);
    for (int64_t i = 0; i < 16 && i < lanes; ++i) {
      p2[i] = int32_t(1u << i);
      p2i[i] = int32_t(1u << (16 - i));
      p2L[i] = int32_t(1u << (i + 1));
      revM[i] = int32_t(1u << i);
      revW[i] = int32_t(1u << (15 - i));
    }
    pow2VecI32 = cI32Vec(p2);
    pow2Inv16VecI32 = cI32Vec(p2i);
    pow2L16Vec = cI32Vec(p2L);
    revMaskVec = cI32Vec(revM);
    revWeightVecI32 = cI32Vec(revW);
  }

  mlir::Value cI32(int32_t v) {
    if (auto it = i32Cache.find(v); it != i32Cache.end())
      return it->second;
    mlir::Value c = mlir::arith::ConstantOp::create(
        b, loc, mlir::DenseElementsAttr::get(i32Ty, b.getI32IntegerAttr(v)));
    return i32Cache[v] = c;
  }

  mlir::Value cI32Fresh(int32_t v) {
    return mlir::arith::ConstantOp::create(
        b, loc, mlir::DenseElementsAttr::get(i32Ty, b.getI32IntegerAttr(v)));
  }

  mlir::Value cF32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if (auto it = f32Cache.find(bits); it != f32Cache.end())
      return it->second;
    mlir::Value c = mlir::arith::ConstantOp::create(
        b, loc, mlir::DenseElementsAttr::get(f32Ty, b.getF32FloatAttr(v)));
    return f32Cache[bits] = c;
  }

  mlir::Value cI32Vec(llvm::ArrayRef<int32_t> vals) {
    return mlir::arith::ConstantOp::create(b, loc, mlir::DenseElementsAttr::get(i32Ty, vals));
  }

  mlir::Value cI1Vec(llvm::ArrayRef<bool> vals) {
    return mlir::arith::ConstantOp::create(b, loc, mlir::DenseElementsAttr::get(i1Ty, vals));
  }

  mlir::Value add(mlir::Value a, mlir::Value c) { return mlir::arith::AddIOp::create(b, loc, a, c); }
  mlir::Value sub(mlir::Value a, mlir::Value c) { return mlir::arith::SubIOp::create(b, loc, a, c); }
  mlir::Value mul(mlir::Value a, mlir::Value c) { return mlir::arith::MulIOp::create(b, loc, a, c); }
  mlir::Value band(mlir::Value a, mlir::Value c) { return mlir::arith::AndIOp::create(b, loc, a, c); }
  mlir::Value band(mlir::Value a, int32_t mask) { return band(a, cI32(mask)); }
  mlir::Value bor(mlir::Value a, mlir::Value c) { return mlir::arith::OrIOp::create(b, loc, a, c); }

  mlir::Value eqM(mlir::Value a, mlir::Value c) {
    return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::eq, a, c);
  }
  mlir::Value neM(mlir::Value a, mlir::Value c) {
    return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::ne, a, c);
  }
  mlir::Value ltM(mlir::Value a, mlir::Value c) {
    return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::slt, a, c);
  }
  mlir::Value leM(mlir::Value a, mlir::Value c) {
    return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::sle, a, c);
  }
  mlir::Value gtM(mlir::Value a, mlir::Value c) {
    return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::sgt, a, c);
  }
  mlir::Value geM(mlir::Value a, mlir::Value c) {
    return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::sge, a, c);
  }
  mlir::Value andM(mlir::Value a, mlir::Value c) { return mlir::arith::AndIOp::create(b, loc, a, c); }
  mlir::Value orM(mlir::Value a, mlir::Value c) { return mlir::arith::OrIOp::create(b, loc, a, c); }
  mlir::Value notM(mlir::Value m) { return selM(m, falseM, trueM); }
  mlir::Value selM(mlir::Value i1Mask, mlir::Value t, mlir::Value f) {
    return mlir::arith::SelectOp::create(b, loc, i1Mask, t, f);
  }

  mlir::Value predI32(mlir::Value i1Mask) { return selM(i1Mask, one, zero); }
  mlir::Value minI32(mlir::Value a, mlir::Value c) { return mlir::arith::MinSIOp::create(b, loc, a, c); }
  mlir::Value maxI32(mlir::Value a, mlir::Value c) { return mlir::arith::MaxSIOp::create(b, loc, a, c); }
  mlir::Value absI32(mlir::Value x) { return mlir::math::AbsIOp::create(b, loc, x); }
  mlir::Value clamp255(mlir::Value x) { return minI32(maxI32(x, zero), cI32(255)); }

  mlir::Value shiftLanes(mlir::Value v, int64_t by) {
    if (by == 0)
      return v;
    return tspc::tile::ShiftOp::create(b, loc, v.getType(), v, by);
  }

  /// Put element `idx` (in VL-width array) into lane 0 of the returned vector.
  mlir::Value rb0(llvm::ArrayRef<mlir::Value> vecs, int64_t idx) {
    mlir::Value src = vecs[idx / lanes];
    int64_t off = idx % lanes;
    if (off == 0)
      return src;
    auto key = std::make_pair(src, off);
    if (auto it = rb0Cache.find(key); it != rb0Cache.end())
      return it->second;
    return rb0Cache[key] = shiftLanes(src, -off);
  }

  /// Put element `idx` (in 16-lane superlane-0 array) into lane 0 of the returned vector.
  mlir::Value rb0_s0(llvm::ArrayRef<mlir::Value> s0Vecs, int64_t idx) {
    mlir::Value src = s0Vecs[idx >> 4];
    int64_t off = idx & 15;
    if (off == 0)
      return src;
    auto key = std::make_pair(src, off);
    if (auto it = rb0Cache.find(key); it != rb0Cache.end())
      return it->second;
    return rb0Cache[key] = shiftLanes(src, -off);
  }

  /// Broadcast lane 0 of every superlane (exact superlane-0 broadcast for lanes 0..15 in 1 op).
  mlir::Value bcast0_16(mlir::Value v) {
    return tspc::tile::DistributeFirstOp::create(b, loc, v.getType(), v);
  }

  /// Broadcast scalar `i32` in lane 0 of `vI32` (|v[0]| < 2^24) as `f32` to ALL VL lanes.
  mlir::Value bcastAllF32(mlir::Value vI32) {
    if (lanes == 16)
      return mlir::arith::SIToFPOp::create(b, loc, f32Ty, bcast0_16(vI32));
    mlir::Value iso = selM(lane0Mask, vI32, zero);
    mlir::Value f = mlir::arith::SIToFPOp::create(b, loc, f32Ty, iso);
    return tspc::tile::ReduceBcastOp::create(b, loc, f32Ty, b.getStringAttr("add"), f);
  }

  /// Broadcast scalar lane 0 of `v` (|v[0]| < 2^24) to ALL VL lanes (`1` op on mini, `4` ops on ref).
  mlir::Value bcastAll(mlir::Value v) {
    if (lanes == 16)
      return bcast0_16(v);
    return tspc::tile::ConvertOp::create(b, loc, i32Ty, bcastAllF32(v));
  }

  /// Broadcast scalar `i1` flag in lane 0 / superlane 0 to all `VL` lanes.
  mlir::Value bcastAllM(mlir::Value s0Mask) {
    if (lanes == 16)
      return s0Mask;
    return neM(bcastAll(predI32(s0Mask)), zero);
  }

  /// Fold 32-bit integer sum across lanes 0..15 and broadcast i32 result across lanes 0..15 (`2` ops).
  mlir::Value reduceSum16_I32(mlir::Value vI32) {
    mlir::Value red = tspc::tile::ReduceOp::create(b, loc, i32Ty, b.getStringAttr("add"), vI32);
    return bcast0_16(red);
  }

  /// Fold f32 sum across ALL VL lanes and broadcast i32 across all VL lanes.
  mlir::Value reduceSumAllToI32(mlir::Value vF32) {
    if (lanes == 16) {
      mlir::Value red = tspc::tile::ReduceOp::create(b, loc, f32Ty, b.getStringAttr("add"), vF32);
      return bcast0_16(tspc::tile::ConvertOp::create(b, loc, i32Ty, red));
    }
    mlir::Value red = tspc::tile::ReduceBcastOp::create(b, loc, f32Ty, b.getStringAttr("add"), vF32);
    return tspc::tile::ConvertOp::create(b, loc, i32Ty, red);
  }

  /// Superlane-0 scalar read from VL-width array in 2 ops (`shift` + `distribute_first`).
  mlir::Value rb16(llvm::ArrayRef<mlir::Value> vecs, int64_t idx) { return bcast0_16(rb0(vecs, idx)); }

  /// Superlane-0 scalar read from 16-lane superlane-0 array in 2 ops.
  mlir::Value rb16_s0(llvm::ArrayRef<mlir::Value> s0Vecs, int64_t idx) { return bcast0_16(rb0_s0(s0Vecs, idx)); }

  /// Unsigned (uint32_t(x) >> 16) across all 32-bit patterns.
  mlir::Value highHalfU(mlir::Value x) {
    mlir::Value top = band(x, int32_t(0xffff0000u));
    mlir::Value f = mlir::arith::SIToFPOp::create(b, loc, f32Ty, top);
    mlir::Value scaled = mlir::arith::MulFOp::create(b, loc, f, cF32(0x1p-16f));
    return band(tspc::tile::ConvertOp::create(b, loc, i32Ty, scaled), 0xffff);
  }

  /// Arithmetic right shift `(x >> n)` for `1 <= n <= 31`.
  /// Exact for all i32 when n >= 8, and exact for |x| < 2^(24 + n) when 1 <= n <= 7.
  mlir::Value shrSignedExact(mlir::Value x, unsigned n) {
    int32_t lowMask = n == 31 ? INT32_MIN : int32_t(-(1LL << n));
    mlir::Value cleared = band(x, lowMask);
    mlir::Value f = mlir::arith::SIToFPOp::create(b, loc, f32Ty, cleared);
    mlir::Value scaled = mlir::arith::MulFOp::create(b, loc, f, cF32(std::ldexp(1.0f, -int(n))));
    return tspc::tile::ConvertOp::create(b, loc, i32Ty, scaled);
  }

  mlir::Value assembleLe16(mlir::Value b0, mlir::Value b1) { return add(b0, mul(b1, cI32(256))); }
  mlir::Value assembleBe16(mlir::Value b0, mlir::Value b1) { return add(mul(b0, cI32(256)), b1); }
  mlir::Value assembleLe32(mlir::Value b0, mlir::Value b1, mlir::Value b2, mlir::Value b3) {
    return add(add(b0, mul(b1, cI32(256))), add(mul(b2, cI32(65536)), mul(b3, cI32(16777216))));
  }
  mlir::Value assembleBe32(mlir::Value b0, mlir::Value b1, mlir::Value b2, mlir::Value b3) {
    return assembleLe32(b3, b2, b1, b0);
  }

  /// Extract arbitrary 32-bit `i32` from `vec[laneIdx]` (`0 <= laneIdx < 16`) into superlane 0.
  mlir::Value extract16(mlir::Value vec, mlir::Value laneIdx) {
    return reduceSum16_I32(selM(eqM(laneIds, laneIdx), vec, zero));
  }

  /// Broadcast `(1 << k)` to superlane 0 for `0 <= k <= 15` in 4 integer ops.
  mlir::Value pow2Lookup(mlir::Value k0to15) { return extract16(pow2VecI32, k0to15); }

  /// Broadcast `(1 << (16 - k))` to superlane 0 for `0 <= k <= 15` in 4 integer ops.
  mlir::Value pow2Inv16Lookup(mlir::Value k0to15) { return extract16(pow2Inv16VecI32, k0to15); }

  /// Bit-reverse low 16 bits of superlane-0 `x` into superlane 0 in 5 integer ops.
  mlir::Value rev16(mlir::Value x) {
    mlir::Value bitsZero = eqM(band(x, revMaskVec), zero);
    return reduceSum16_I32(selM(bitsZero, zero, revWeightVecI32));
  }

  /// Vectorized bit-reversal of each byte in `vec`.
  mlir::Value rev8Bytes(mlir::Value vec) {
    mlir::Value acc = zero;
    for (int bit = 0; bit < 8; ++bit)
      acc = add(acc, selM(eqM(band(vec, 1 << bit), zero), zero, cI32(1 << (7 - bit))));
    return acc;
  }

  /// Binary tree mux selecting `vecs[(vIdx / startBit)]`.
  mlir::Value muxVecs(llvm::ArrayRef<mlir::Value> vecs, mlir::Value vIdx, int64_t startBit = 1) {
    assert(!vecs.empty());
    llvm::SmallVector<mlir::Value> cur(vecs.begin(), vecs.end());
    int64_t bit = startBit;
    while (cur.size() > 1) {
      llvm::SmallVector<mlir::Value> next;
      next.reserve((cur.size() + 1) / 2);
      mlir::Value isOdd = eqM(band(vIdx, int32_t(bit)), zero);
      for (size_t i = 0; i < cur.size(); i += 2) {
        if (i + 1 < cur.size())
          next.push_back(selM(isOdd, cur[i], cur[i + 1]));
        else
          next.push_back(cur[i]);
      }
      cur = std::move(next);
      bit <<= 1;
    }
    return cur.front();
  }

  /// Split index for 16-lane superlane-0 vectors (`vIdx = idx >> 4, lIdx = idx & 15`).
  std::pair<mlir::Value, mlir::Value> splitBy16(mlir::Value idx) {
    return {shrSignedExact(idx, 4), band(idx, 15)};
  }

  struct StreamWindow {
    mlir::Value w0, w1, w2, w3, win256, baseChunk;
  };

  /// Pack byte array `byteVecs` (`VL`-width) into little-endian halfword stream vectors:
  /// `256` halfwords/vec (lanes `0..255`, +2 zero pads) when `lanes >= 256`, else
  /// `16` halfwords/vec (lanes `0..15`, padded to even length >= `nVecs + 4`).
  llvm::SmallVector<mlir::Value, 0> packHalfsStream(llvm::ArrayRef<mlir::Value> byteVecs, int64_t numBytes) {
    int64_t numHalfs = (numBytes + 1) / 2;
    int64_t perVec = (lanes >= 256) ? 256 : 16;
    int64_t nVecs = std::max<int64_t>(1, (numHalfs + perVec - 1) / perVec);
    llvm::SmallVector<mlir::Value, 0> out;
    int64_t totalVecs = (lanes >= 256) ? (nVecs + 2) : (((nVecs + 4) + 1) & ~int64_t(1));
    out.reserve(totalVecs);
    mlir::Value c256 = cI32(256);
    for (int64_t v = 0; v < nVecs; ++v) {
      llvm::SmallVector<int64_t> o0(lanes, 0), o1(lanes, 0);
      llvm::SmallVector<bool> m0(lanes, false), m1(lanes, false);
      for (int64_t l = 0; l < perVec; ++l) {
        int64_t b0Idx = (v * perVec + l) * 2;
        if (b0Idx < numBytes) {
          o0[l] = b0Idx;
          m0[l] = true;
        }
        if (b0Idx + 1 < numBytes) {
          o1[l] = b0Idx + 1;
          m1[l] = true;
        }
      }
      auto takeMasked = [&](llvm::ArrayRef<int64_t> offs, llvm::ArrayRef<bool> maskArr) {
        mlir::Value raw = device.moves.take(loc, byteVecs, offs);
        if (llvm::all_of(maskArr, [](bool x) { return x; }))
          return raw;
        return selM(cI1Vec(maskArr), raw, zero);
      };
      mlir::Value w = takeMasked(o0, m0);
      if (llvm::any_of(m1, [](bool x) { return x; }))
        w = add(w, mul(takeMasked(o1, m1), c256));
      out.push_back(w);
    }
    while (int64_t(out.size()) < totalVecs)
      out.push_back(zero);
    return out;
  }

  /// Shift 16-lane limb vector `cur` (zeros in lanes >= 16) right by `k in 0..15` bits.
  mlir::Value shiftLimbsRight(mlir::Value cur, mlir::Value k0to15) {
    mlir::Value s = pow2Inv16Lookup(k0to15);
    mlir::Value prod = mul(cur, s);
    mlir::Value hi = highHalfU(prod);
    mlir::Value loNext = shiftLanes(band(prod, 0xffff), -1);
    return add(hi, loNext);
  }

  /// Shift 16-lane limb vector `cur` right by constant `k in 1..15` bits (`8` ops total!).
  mlir::Value shiftLimbsRightConst(mlir::Value cur, unsigned k) {
    if (k == 0)
      return cur;
    mlir::Value prod = mul(cur, cI32(1 << (16 - k)));
    mlir::Value hi = shrSignedExact(prod, 16);
    mlir::Value loNext = shiftLanes(band(prod, 0xffff), -1);
    return add(hi, loNext);
  }

  /// Shift 16-lane limb vector `cur` right by `k in 0..16` bits.
  mlir::Value shiftLimbsRight16(mlir::Value cur, mlir::Value k0to16) {
    mlir::Value s0_15 = shiftLimbsRight(cur, band(k0to16, 15));
    return selM(eqM(k0to16, cI32(16)), shiftLanes(cur, -1), s0_15);
  }

  /// Shift 16-lane limb vector `cur` right by `k in 0..33` bits.
  mlir::Value shiftLimbsRight33(mlir::Value cur, mlir::Value k0to33) {
    mlir::Value c16 = selM(geM(k0to33, cI32(32)), shiftLanes(cur, -2),
                      selM(geM(k0to33, cI32(16)), shiftLanes(cur, -1), cur));
    return shiftLimbsRight(c16, band(k0to33, 15));
  }

  /// Cache a 1024+ bit stream window aligned to 256-bit chunk `baseChunk = bitPos >> 8`.
  void refreshStreamWindow(llvm::ArrayRef<mlir::Value> hVecs, mlir::Value bitPos, StreamWindow &win) {
    if (lanes >= 256) {
      int64_t n = hVecs.size();
      assert(n >= 3);
      int64_t maxBig = std::max<int64_t>(0, n - 2);
      mlir::Value baseChunk = minI32(maxI32(shrSignedExact(bitPos, 8), zero), cI32(int32_t(maxBig * 16)));
      mlir::Value bigIdx = shrSignedExact(baseChunk, 4);
      mlir::Value sub16 = band(baseChunk, 15);
      mlir::Value bigIdxAll = bcastAll(bigIdx);
      mlir::Value b0 = muxVecs(hVecs.drop_back(1), bigIdxAll);
      mlir::Value b1 = muxVecs(hVecs.drop_front(1), bigIdxAll);
      mlir::Value sub16All = bcastAll(sub16);
      for (int bit : {8, 4, 2, 1}) {
        int64_t s = bit * 16;
        mlir::Value skip = eqM(band(sub16All, bit), zero);
        mlir::Value b0Sh = selM(lt256Mask, add(shiftLanes(b0, -s), shiftLanes(b1, 256 - s)), zero);
        b0 = selM(skip, b0, b0Sh);
        if (bit > 1)
          b1 = selM(skip, b1, shiftLanes(b1, -s));
      }
      win.win256 = b0;
      win.baseChunk = baseChunk;
      return;
    }

    int64_t n = hVecs.size();
    assert(n >= 6 && (n % 2) == 0);
    int64_t maxChunk = std::max<int64_t>(0, n - 4);
    mlir::Value baseChunk = minI32(maxI32(shrSignedExact(bitPos, 8), zero), cI32(int32_t(maxChunk)));
    mlir::Value pair = shrSignedExact(baseChunk, 1);
    mlir::Value isOddM = neM(band(baseChunk, 1), zero);

    llvm::SmallVector<mlir::Value, 0> evens, odds;
    evens.reserve(n / 2);
    odds.reserve(n / 2);
    for (int64_t i = 0; i < n; i += 2) {
      evens.push_back(hVecs[i]);
      odds.push_back(hVecs[i + 1]);
    }
    mlir::Value maxPair = cI32(int32_t(evens.size() - 1));
    mlir::Value pair1 = minI32(add(pair, one), maxPair);
    mlir::Value pair2 = minI32(add(pair, cI32(2)), maxPair);
    mlir::Value e0 = muxVecs(evens, pair), o0 = muxVecs(odds, pair);
    mlir::Value e1 = muxVecs(evens, pair1), o1 = muxVecs(odds, pair1);
    mlir::Value e2 = muxVecs(evens, pair2);
    win.w0 = selM(isOddM, o0, e0);
    win.w1 = selM(isOddM, e1, o0);
    win.w2 = selM(isOddM, o1, e1);
    win.w3 = selM(isOddM, e2, o1);
    win.baseChunk = baseChunk;
  }

  /// Load bit-aligned 16-limb window (`240+` bits) starting at `bitPos` from cached `win`.
  mlir::Value loadAligned64(const StreamWindow &win, mlir::Value bitPos) {
    mlir::Value rel = sub(shrSignedExact(bitPos, 4), mul(win.baseChunk, cI32(16)));
    if (lanes >= 256) {
      mlir::Value relAll = bcastAll(rel);
      mlir::Value p = win.win256;
      for (int s : {32, 16, 8, 4, 2, 1})
        p = selM(eqM(band(relAll, s), zero), p, shiftLanes(p, -s));
      p = selM(lt16Mask, p, zero);
      return shiftLimbsRight(p, band(bitPos, 15));
    }
    mlir::Value in0 = ltM(rel, cI32(16)), in1 = ltM(rel, cI32(32));
    mlir::Value p0 = selM(in0, win.w0, selM(in1, win.w1, win.w2));
    mlir::Value p1 = selM(in0, win.w1, selM(in1, win.w2, win.w3));
    mlir::Value rem = band(rel, 15);
    for (int s : {8, 4, 2, 1}) {
      mlir::Value skip = eqM(band(rem, s), zero);
      mlir::Value p0Sh = add(shiftLanes(p0, -s), shiftLanes(p1, 16 - s));
      if (lanes > 16)
        p0Sh = selM(lt16Mask, p0Sh, zero);
      p0 = selM(skip, p0, p0Sh);
      if (s > 1)
        p1 = selM(skip, p1, shiftLanes(p1, -s));
    }
    return shiftLimbsRight(p0, band(bitPos, 15));
  }

  /// Read `count <= 24` consecutive bytes starting at runtime `bytePos` from `inHalfs`
  /// in one barrel shift.
  llvm::SmallVector<mlir::Value, 0> readWindowBytes(llvm::ArrayRef<mlir::Value> inHalfs,
                                                    mlir::Value bytePos, int64_t count) {
    StreamWindow win{};
    mlir::Value bitPos = mul(bytePos, cI32(8));
    refreshStreamWindow(inHalfs, bitPos, win);
    mlir::Value cur = loadAligned64(win, bitPos);
    mlir::Value lo = band(cur, 0xff);
    mlir::Value hi = shrSignedExact(cur, 8);
    llvm::SmallVector<mlir::Value, 0> out;
    out.reserve(count);
    for (int64_t i = 0; i < count; ++i) {
      mlir::Value src = (i & 1) ? hi : lo;
      out.push_back(bcast0_16(shiftLanes(src, -(i >> 1))));
    }
    return out;
  }

  /// Build symbol table: single unpacked `VL`-width vector when `lanes >= 288` (`ref`),
  /// or packed 2 uint16/word 16-lane superlane-0 vectors when `lanes < 288` (`mini`).
  llvm::SmallVector<mlir::Value, 0> packConstantSymTable(llvm::ArrayRef<int32_t> syms) {
    if (lanes >= 288) {
      llvm::SmallVector<int32_t> vals(lanes, 0);
      for (size_t i = 0; i < syms.size() && int64_t(i) < lanes; ++i)
        vals[i] = syms[i];
      return {cI32Vec(vals)};
    }
    int64_t words = (syms.size() + 1) / 2;
    int64_t nVecs = std::max<int64_t>(1, (words + 15) / 16);
    llvm::SmallVector<mlir::Value, 0> out;
    out.reserve(nVecs);
    for (int64_t v = 0; v < nVecs; ++v) {
      llvm::SmallVector<int32_t> vals(lanes, 0);
      for (int64_t l = 0; l < 16; ++l) {
        int64_t idx0 = (v * 16 + l) * 2;
        int32_t lo = idx0 < int64_t(syms.size()) ? syms[idx0] : 0;
        int32_t hi = (idx0 + 1) < int64_t(syms.size()) ? syms[idx0 + 1] : 0;
        vals[l] = lo | (hi << 16);
      }
      out.push_back(cI32Vec(vals));
    }
    return out;
  }

  /// Read uint16 symbol at `idx` from symbol table created for current machine geometry.
  mlir::Value readSym(llvm::ArrayRef<mlir::Value> tbl, mlir::Value idx) {
    if (lanes >= 288) {
      mlir::Value idxAll = bcastAll(idx);
      mlir::Value iso = selM(eqM(laneIds, idxAll), tbl[0], zero);
      return reduceSumAllToI32(mlir::arith::SIToFPOp::create(b, loc, f32Ty, iso));
    }
    mlir::Value vec = tbl.size() == 1 ? tbl[0] : muxVecs(tbl, idx, 32);
    mlir::Value word = reduceSum16_I32(selM(eqM(laneIds2, band(idx, 30)), vec, zero));
    return selM(eqM(band(idx, 1), zero), band(word, 0xffff), highHalfU(word));
  }

  /// Extract byte `byteIdx` from a full-width 4-bytes/word packed array (`packed`).
  mlir::Value readPackedByte(llvm::ArrayRef<mlir::Value> packed, mlir::Value byteIdx) {
    if (lanes == 16) {
      mlir::Value vec = packed.size() == 1 ? packed[0] : muxVecs(packed, byteIdx, 64);
      mlir::Value word = reduceSum16_I32(selM(eqM(laneIds4, band(byteIdx, 60)), vec, zero));
      mlir::Value bOff = band(byteIdx, 3);
      mlir::Value half = selM(ltM(bOff, cI32(2)), band(word, 0xffff), highHalfU(word));
      return selM(eqM(band(bOff, 1), zero), band(half, 0xff), shrSignedExact(half, 8));
    }
    mlir::Value sbAll = bcastAll(byteIdx);
    mlir::Value wAll = shrSignedExact(sbAll, 2);
    mlir::Value vec = packed[0];
    mlir::Value lIdx = wAll;
    for (size_t v = 1; v < packed.size(); ++v) {
      mlir::Value base = cI32(int32_t(v * lanes));
      mlir::Value inTail = geM(wAll, base);
      vec = selM(inTail, packed[v], vec);
      lIdx = selM(inTail, sub(wAll, base), lIdx);
    }
    mlir::Value hitWord = selM(eqM(laneIds, lIdx), vec, zero);
    mlir::Value bOff = band(sbAll, 3);
    mlir::Value halfHit = selM(ltM(bOff, cI32(2)), band(hitWord, 0xffff), highHalfU(hitWord));
    mlir::Value hScalar = reduceSumAllToI32(mlir::arith::SIToFPOp::create(b, loc, f32Ty, halfHit));
    return selM(eqM(band(bOff, 1), zero), band(hScalar, 0xff), shrSignedExact(hScalar, 8));
  }

  /// Unpack a full-width 4-bytes/word array (`packed`) into `VL`-width byte vectors.
  llvm::SmallVector<mlir::Value, 0> unpackBytes4(llvm::ArrayRef<mlir::Value> packed, int64_t numBytes) {
    int64_t wordVecs = packed.size();
    llvm::SmallVector<mlir::Value> qVecs;
    qVecs.reserve(wordVecs * 4);
    for (int64_t wv = 0; wv < wordVecs; ++wv) {
      mlir::Value w = packed[wv];
      mlir::Value lo16 = band(w, 0xffff);
      mlir::Value hi16 = highHalfU(w);
      qVecs.push_back(band(lo16, 0xff));
      qVecs.push_back(shrSignedExact(lo16, 8));
      qVecs.push_back(band(hi16, 0xff));
      qVecs.push_back(shrSignedExact(hi16, 8));
    }
    int64_t outVecs = std::max<int64_t>(1, (numBytes + lanes - 1) / lanes);
    llvm::SmallVector<mlir::Value, 0> out;
    out.reserve(outVecs);
    for (int64_t ov = 0; ov < outVecs; ++ov) {
      llvm::SmallVector<int64_t> offs(lanes, 0);
      for (int64_t l = 0; l < lanes; ++l) {
        int64_t bIdx = ov * lanes + l;
        if (bIdx < numBytes) {
          int64_t wIdx = bIdx >> 2;
          int64_t wVec = wIdx / lanes;
          int64_t wLane = wIdx % lanes;
          int64_t q = bIdx & 3;
          offs[l] = (wVec * 4 + q) * lanes + wLane;
        }
      }
      mlir::Value v = device.moves.take(loc, qVecs, offs);
      if (ov * lanes + lanes > numBytes) {
        int64_t live = std::max<int64_t>(0, numBytes - ov * lanes);
        v = selM(device.laneMask(loc, 0, live), v, zero);
      }
      out.push_back(v);
    }
    return out;
  }

  /// Barrel-shift a vector of byte-per-lane elements left by ALL-lane `offVec` (0 <= off <= maxOff).
  llvm::SmallVector<mlir::Value, 0> barrelShiftBytes(llvm::ArrayRef<mlir::Value> srcVecs, int64_t srcLen,
                                                     int64_t outLen, mlir::Value offVec, int64_t maxOff) {
    int64_t outVecs = std::max<int64_t>(1, (outLen + lanes - 1) / lanes);
    if (maxOff <= 0) {
      llvm::SmallVector<mlir::Value, 0> out(outVecs, zero);
      for (int64_t v = 0; v < std::min<int64_t>(outVecs, srcVecs.size()); ++v)
        out[v] = srcVecs[v];
      return out;
    }
    int64_t topPow = 1;
    while ((topPow * 2) <= maxOff)
      topPow *= 2;
    int64_t initLen = std::min<int64_t>(srcLen, outLen + maxOff);
    int64_t initVecs = std::max<int64_t>(1, (initLen + lanes - 1) / lanes);
    llvm::SmallVector<mlir::Value, 0> cur(srcVecs.begin(),
                                          srcVecs.begin() + std::min<int64_t>(initVecs, srcVecs.size()));

    for (int64_t step = topPow; step >= 1; step /= 2) {
      int64_t keepBytes = std::min<int64_t>(srcLen, outLen + step - 1);
      int64_t nextVecs = std::max<int64_t>(1, (keepBytes + lanes - 1) / lanes);
      mlir::Value bitM = eqM(band(offVec, int32_t(step)), cI32(int32_t(step)));

      int64_t vecStep = step / lanes;
      int64_t remStep = step % lanes;
      llvm::SmallVector<mlir::Value, 0> next(nextVecs, zero);
      for (int64_t v = 0; v < nextVecs; ++v) {
        mlir::Value unshifted = v < int64_t(cur.size()) ? cur[v] : zero;
        mlir::Value shifted = zero;
        if (remStep == 0) {
          if (v + vecStep < int64_t(cur.size()))
            shifted = cur[v + vecStep];
        } else {
          mlir::Value lo =
              (v + vecStep < int64_t(cur.size())) ? shiftLanes(cur[v + vecStep], -remStep) : zero;
          mlir::Value hi =
              (v + vecStep + 1 < int64_t(cur.size())) ? shiftLanes(cur[v + vecStep + 1], lanes - remStep) : zero;
          shifted = add(lo, hi);
        }
        next[v] = selM(bitM, shifted, unshifted);
      }
      cur = std::move(next);
    }
    cur.resize(outVecs, zero);
    return cur;
  }
};

/// Unified 16-lane canonical Huffman decoder in superlane 0.
struct CanonHuff16 {
  mlir::Value mPrev, mCurr, firstSym;

  static mlir::Value prefixSum16(ImgCtx &c, mlir::Value v) {
    mlir::Value x = (c.lanes > 16) ? c.selM(c.lt16Mask, v, c.zero) : v;
    for (int s : {1, 2, 4, 8}) {
      mlir::Value acc = c.add(x, c.shiftLanes(x, s));
      x = (c.lanes > 16) ? c.selM(c.lt16Mask, acc, c.zero) : acc;
    }
    return x;
  }

  /// Build canonical bounds from `countVec` (`count[l]` at lane `l - 1`, `l = 1..16`).
  /// Returns `{table, totalSyms, firstSymVec, overSubscribed (i1)}`.
  static std::tuple<CanonHuff16, mlir::Value, mlir::Value, mlir::Value>
  buildFromCounts(ImgCtx &c, mlir::Value countVec) {
    mlir::Value masked = (c.lanes > 16) ? c.selM(c.lt16Mask, countVec, c.zero) : countVec;
    mlir::Value incl = prefixSum16(c, masked);
    mlir::Value totalSyms = c.bcast0_16(c.shiftLanes(incl, -15));
    mlir::Value firstSym = c.shiftLanes(incl, 1);
    if (c.lanes > 16)
      firstSym = c.selM(c.lt16Mask, firstSym, c.zero);

    llvm::SmallVector<int32_t> w16(c.lanes, 0);
    for (int64_t l = 0; l < 16 && l < c.lanes; ++l)
      w16[l] = int32_t(1u << (15 - l));
    mlir::Value weighted = c.mul(masked, c.cI32Vec(w16));
    mlir::Value mCurr = prefixSum16(c, weighted);
    mlir::Value mPrev = c.shiftLanes(mCurr, 1);
    if (c.lanes > 16)
      mPrev = c.selM(c.lt16Mask, mPrev, c.zero);

    mlir::Value over = c.gtM(c.bcast0_16(c.shiftLanes(mCurr, -15)), c.cI32(65536));
    return {{mPrev, mCurr, firstSym}, totalSyms, firstSym, over};
  }

  static CanonHuff16 fromStaticCounts(ImgCtx &c, llvm::ArrayRef<int32_t> counts16) {
    llvm::SmallVector<int32_t> cnt(c.lanes, 0);
    for (size_t i = 0; i < 16 && i < counts16.size(); ++i)
      cnt[i] = counts16[i];
    return std::get<0>(buildFromCounts(c, c.cI32Vec(cnt)));
  }

  static CanonHuff16 select(ImgCtx &c, mlir::Value condM, const CanonHuff16 &t, const CanonHuff16 &f) {
    return {c.selM(condM, t.mPrev, f.mPrev), c.selM(condM, t.mCurr, f.mCurr),
            c.selM(condM, t.firstSym, f.firstSym)};
  }

  /// Decode 16-bit MSB-aligned pattern `rev16Val` (`0..65535`) in superlane 0.
  /// Returns `{len (0 if unmatched), symIdx}` in superlane 0.
  std::pair<mlir::Value, mlir::Value> decode(ImgCtx &c, mlir::Value rev16Val) const {
    mlir::Value inBin = c.andM(c.geM(rev16Val, mPrev), c.ltM(rev16Val, mCurr));
    mlir::Value off = c.highHalfU(c.mul(c.sub(rev16Val, mPrev), c.pow2L16Vec));
    mlir::Value len = c.reduceSum16_I32(c.selM(inBin, c.laneIds1, c.zero));
    mlir::Value symIdx = c.reduceSum16_I32(c.selM(inBin, c.add(firstSym, off), c.zero));
    return {len, symIdx};
  }
};

} // namespace tspc::ir::img
#endif
