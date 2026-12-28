#include "DeviceImageCodec.h"

using namespace mlir;
namespace tspc::ir::img {
namespace {

constexpr int kInvZigZag[64] = {
    0,  1,  5,  6,  14, 15, 27, 28, 2,  4,  7,  13, 16, 26, 29, 42,
    3,  8,  12, 17, 25, 30, 41, 43, 9,  11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
};

SmallVector<Value, 0> idct1d8(ImgCtx &c, ArrayRef<Value> x, int32_t roundBias, unsigned descaleShift) {
  Value F0298 = c.cI32(2446), F0390 = c.cI32(-3196), F0541 = c.cI32(4433), F0765 = c.cI32(6270);
  Value F0899 = c.cI32(-7373), F1175 = c.cI32(9633), F1501 = c.cI32(12299), F1847 = c.cI32(-15137);
  Value F1961 = c.cI32(-16069), F2053 = c.cI32(16819), F2562 = c.cI32(-20995), F3072 = c.cI32(25172);
  Value c8192 = c.cI32(8192), bias = c.cI32(roundBias);

  Value z2 = x[2], z3 = x[6];
  Value z1 = c.mul(c.add(z2, z3), F0541);
  Value tmp2 = c.add(z1, c.mul(z3, F1847));
  Value tmp3 = c.add(z1, c.mul(z2, F0765));
  Value tmp0 = c.mul(c.add(x[0], x[4]), c8192);
  Value tmp1 = c.mul(c.sub(x[0], x[4]), c8192);
  Value tmp10 = c.add(tmp0, tmp3), tmp13 = c.sub(tmp0, tmp3);
  Value tmp11 = c.add(tmp1, tmp2), tmp12 = c.sub(tmp1, tmp2);

  Value o0 = x[7], o1 = x[5], o2 = x[3], o3 = x[1];
  Value oz1 = c.add(o0, o3), oz2 = c.add(o1, o2), oz3 = c.add(o0, o2), oz4 = c.add(o1, o3);
  Value oz5 = c.mul(c.add(oz3, oz4), F1175);
  Value ot0 = c.mul(o0, F0298), ot1 = c.mul(o1, F2053), ot2 = c.mul(o2, F3072), ot3 = c.mul(o3, F1501);
  oz1 = c.mul(oz1, F0899);
  oz2 = c.mul(oz2, F2562);
  oz3 = c.add(c.mul(oz3, F1961), oz5);
  oz4 = c.add(c.mul(oz4, F0390), oz5);
  ot0 = c.add(ot0, c.add(oz1, oz3));
  ot1 = c.add(ot1, c.add(oz2, oz4));
  ot2 = c.add(ot2, c.add(oz2, oz3));
  ot3 = c.add(ot3, c.add(oz1, oz4));

  auto descale = [&](Value v) { return c.shrSignedExact(c.add(v, bias), descaleShift); };
  SmallVector<Value, 0> out(8);
  out[0] = descale(c.add(tmp10, ot3));
  out[7] = descale(c.sub(tmp10, ot3));
  out[1] = descale(c.add(tmp11, ot2));
  out[6] = descale(c.sub(tmp11, ot2));
  out[2] = descale(c.add(tmp12, ot1));
  out[5] = descale(c.sub(tmp12, ot1));
  out[3] = descale(c.add(tmp13, ot0));
  out[4] = descale(c.sub(tmp13, ot0));
  return out;
}

SmallVector<Value, 0> transpose8x8(ImgCtx &c, ArrayRef<Value> vecs) {
  SmallVector<Value, 0> out(8);
  for (int col = 0; col < 8; ++col) {
    SmallVector<int64_t> offs(c.lanes, 0);
    for (int row = 0; row < 8; ++row)
      offs[row] = row * c.lanes + col;
    out[col] = c.device.moves.take(c.loc, vecs, offs);
  }
  return out;
}

/// Emit exact libjpeg jidctint on 4 16-lane superlane-0 coefficient vectors.
SmallVector<Value, 0> emitIdct8x8(ImgCtx &c, ArrayRef<Value> coefS0) {
  SmallVector<Value, 0> inRows(8);
  for (int row = 0; row < 8; ++row) {
    SmallVector<int64_t> offs(c.lanes, 0);
    for (int col = 0; col < 8; ++col) {
      int k = kInvZigZag[row * 8 + col];
      offs[col] = (k >> 4) * c.lanes + (k & 15);
    }
    inRows[row] = c.device.moves.take(c.loc, coefS0, offs);
  }
  auto wsRows = idct1d8(c, inRows, /*roundBias=*/1024, /*descaleShift=*/11);
  auto wsCols = transpose8x8(c, wsRows);
  auto outCols = idct1d8(c, wsCols, /*roundBias=*/131072, /*descaleShift=*/18);
  auto outRows = transpose8x8(c, outCols);
  Value c128 = c.cI32(128);
  for (int r = 0; r < 8; ++r)
    outRows[r] = c.clamp255(c.add(outRows[r], c128));
  return outRows;
}

/// Decode JPEG VLI given precomputed `shEx = 1 << sz` (`rawLsb == 0 && shEx == 1` produces `0`).
Value decodeJpegVliRev(ImgCtx &c, Value rawLsb, Value shEx) {
  Value rev = c.rev16(rawLsb);
  Value v = c.highHalfU(c.mul(rev, shEx));
  return c.selM(c.ltM(c.add(v, v), shEx), c.sub(v, c.sub(shEx, c.one)), v);
}

/// Pack `bytesVecs` (VL-width) into `SymTable` (1 VL vector when `lanes >= 288`, else 16-lane packed u16/word).
SmallVector<Value, 0> packSymBytesVecs(ImgCtx &c, ArrayRef<Value> bytesVecs, int64_t maxSyms) {
  if (c.lanes >= 288) {
    if (maxSyms >= c.lanes)
      return {bytesVecs[0]};
    return {c.selM(c.device.laneMask(c.loc, 0, maxSyms), bytesVecs[0], c.zero)};
  }
  int64_t nWords = (maxSyms + 1) / 2;
  int64_t nVecs = std::max<int64_t>(1, (nWords + 15) / 16);
  SmallVector<Value, 0> out;
  out.reserve(nVecs);
  Value c65536 = c.cI32(65536);
  for (int64_t v = 0; v < nVecs; ++v) {
    SmallVector<int64_t> oLo(c.lanes, 0), oHi(c.lanes, 0);
    for (int64_t l = 0; l < 16; ++l) {
      int64_t i0 = (v * 16 + l) * 2;
      int64_t i1 = i0 + 1;
      oLo[l] = i0 < maxSyms ? i0 : 0;
      oHi[l] = i1 < maxSyms ? i1 : 0;
    }
    Value lo = c.device.moves.take(c.loc, bytesVecs, oLo);
    Value hi = c.device.moves.take(c.loc, bytesVecs, oHi);
    Value word = c.add(lo, c.mul(hi, c65536));
    out.push_back(word);
  }
  return out;
}

/// Reshape `64` bytes from `barrelShiftBytes` (VL-width) into 4 16-lane superlane-0 vectors.
SmallVector<Value, 0> toS0Vecs4(ImgCtx &c, ArrayRef<Value> byteVecs64) {
  SmallVector<Value, 0> out(4);
  for (int v = 0; v < 4; ++v) {
    int64_t start = v * 16;
    SmallVector<int64_t> offs(c.lanes, 0);
    for (int64_t l = 0; l < 16; ++l)
      offs[l] = start + l;
    Value vec = c.device.moves.take(c.loc, byteVecs64, offs);
    out[v] = (c.lanes > 16) ? c.selM(c.lt16Mask, vec, c.zero) : vec;
  }
  return out;
}

void writeIdctBlockToPlane(ImgCtx &c, MutableArrayRef<Value> plane, int64_t outH, int64_t outW,
                           int64_t blkRow, int64_t blkCol, ArrayRef<Value> pixRows, Value condMask, int comp) {
  int64_t rEnd = std::min<int64_t>(8, outH - blkRow * 8);
  int64_t cEnd = std::min<int64_t>(8, outW - blkCol * 8);
  if (rEnd <= 0 || cEnd <= 0)
    return;

  int32_t keepMask =
      (comp == 0) ? int32_t(0xffffff00u) : (comp == 1) ? int32_t(0xffff00ffu) : int32_t(0xff00ffffu);

  std::map<int64_t, SmallVector<int64_t>> touched;
  for (int64_t r = 0; r < rEnd; ++r) {
    for (int64_t col = 0; col < cEnd; ++col) {
      int64_t flat = (blkRow * 8 + r) * outW + (blkCol * 8 + col);
      int64_t v = flat / c.lanes;
      auto &offs = touched[v];
      if (offs.empty())
        offs.assign(c.lanes, -1);
      offs[flat % c.lanes] = r * c.lanes + col;
    }
  }
  for (auto &[v, offs] : touched) {
    SmallVector<bool> laneHit(c.lanes, false);
    SmallVector<int64_t> gather(c.lanes, 0);
    for (int64_t l = 0; l < c.lanes; ++l) {
      if (offs[l] >= 0) {
        laneHit[l] = true;
        gather[l] = offs[l];
      }
    }
    Value gathered = c.device.moves.take(c.loc, pixRows, gather);
    Value shifted = (comp == 0) ? gathered : c.mul(gathered, c.cI32(comp == 1 ? 256 : 65536));
    Value lMask = c.cI1Vec(laneHit);
    Value updated = c.add(c.band(plane[v], keepMask), shifted);
    plane[v] = c.selM(c.andM(condMask, lMask), updated, plane[v]);
  }
}

struct JpegBlockCoord {
  int comp, blkRow, blkCol;
};

std::optional<JpegBlockCoord> coordForBlock(int mode, int64_t blockIdx, int64_t outH, int64_t outW) {
  int64_t bx8 = (outW + 7) / 8, by8 = (outH + 7) / 8;
  int64_t mcuW = (mode == 0 || mode == 1) ? (outW + 15) / 16 : bx8;
  int64_t mcuH = (mode == 0) ? (outH + 15) / 16 : by8;
  int64_t perMcu = mode == 0 ? 6 : (mode == 1 ? 4 : (mode == 2 ? 3 : 1));
  if (blockIdx >= mcuW * mcuH * perMcu)
    return std::nullopt;
  int64_t mcu = blockIdx / perMcu;
  int64_t sub = blockIdx % perMcu;
  int64_t my = mcu / mcuW, mx = mcu % mcuW;
  if (mode == 0) {
    if (sub < 4)
      return JpegBlockCoord{0, int(my * 2 + sub / 2), int(mx * 2 + sub % 2)};
    return JpegBlockCoord{sub == 4 ? 1 : 2, int(my), int(mx)};
  }
  if (mode == 1) {
    if (sub < 2)
      return JpegBlockCoord{0, int(my), int(mx * 2 + sub)};
    return JpegBlockCoord{sub == 2 ? 1 : 2, int(my), int(mx)};
  }
  if (mode == 2)
    return JpegBlockCoord{int(sub), int(my), int(mx)};
  return JpegBlockCoord{0, int(my), int(mx)};
}

} // namespace

JpegDecodeState initJpegDecoder(ImgCtx &c, const DeviceTensor &input, ArrayRef<Value> inHalfs,
                                int64_t outH, int64_t outW) {
  JpegDecodeState s;
  s.outH = outH;
  s.outW = outW;
  int64_t L = input.capacity;
  int64_t bx8 = (outW + 7) / 8, by8 = (outH + 7) / 8;
  int64_t mcuW420 = (outW + 15) / 16, mcuH420 = (outH + 15) / 16;
  int64_t b420 = mcuW420 * mcuH420 * 6;
  int64_t b422 = mcuW420 * by8 * 4;
  int64_t b444 = bx8 * by8 * 3;
  int64_t bGray = bx8 * by8;
  s.maxBlocks = std::max({b420, b422, b444, bGray});

  auto rb = [&](int64_t idx) { return c.rb16(input.low, idx); };
  Value soiOkM = c.andM(c.eqM(rb(0), c.cI32(0xff)), c.eqM(rb(1), c.cI32(0xd8)));

  // Marker parser using one 20-byte window read per step in superlane 0.
  Value pos = c.cI32(2), inMode = c.zero, segEnd = c.zero;
  Value foundSofM = c.falseM, foundSosM = c.falseM, errM = c.notM(soiOkM);
  Value nComp = c.zero, ecsStart = c.zero;
  Value compId[3] = {c.zero, c.zero, c.zero};
  Value compH[3] = {c.zero, c.zero, c.zero};
  Value compV[3] = {c.zero, c.zero, c.zero};
  Value compTq[3] = {c.zero, c.zero, c.zero};
  Value compTd[3] = {c.zero, c.zero, c.zero};
  Value compTa[3] = {c.zero, c.zero, c.zero};

  Value hasDqtM[2] = {c.falseM, c.falseM};
  Value dqtOff[2] = {c.zero, c.zero};
  Value hasDhtM[4] = {c.falseM, c.falseM, c.falseM, c.falseM};
  Value dhtCntOff[4] = {c.zero, c.zero, c.zero, c.zero};
  Value dhtSymOff[4] = {c.zero, c.zero, c.zero, c.zero};

  for (int step = 0; step < 24; ++step) {
    Value actM = c.andM(c.notM(foundSosM), c.andM(c.notM(errM), c.ltM(pos, c.cI32(int32_t(L)))));
    Value isM0M = c.andM(actM, c.eqM(inMode, c.zero));
    Value isM1M = c.andM(actM, c.eqM(inMode, c.one));
    Value isM2M = c.andM(actM, c.eqM(inMode, c.cI32(2)));

    Value safePos = c.selM(actM, c.minI32(c.maxI32(pos, c.zero), c.cI32(int32_t(L - 1))), c.zero);
    auto w = c.readWindowBytes(inHalfs, safePos, 20);

    // Mode 0: top-level 0xFF marker.
    Value m0Has2M = c.andM(isM0M, c.leM(c.add(pos, c.cI32(2)), c.cI32(int32_t(L))));
    errM = c.orM(errM, c.andM(isM0M, c.notM(m0Has2M)));
    Value b0 = w[0], b1 = w[1];
    Value prefixOkM = c.eqM(b0, c.cI32(0xff));
    Value isFillM = c.eqM(b1, c.cI32(0xff));
    errM = c.orM(errM, c.andM(m0Has2M, c.notM(prefixOkM)));

    Value needLenM = c.andM(m0Has2M, c.andM(prefixOkM, c.notM(isFillM)));
    Value noLenMarkerM = c.orM(c.eqM(b1, c.zero), c.orM(c.eqM(b1, c.cI32(0xd8)), c.eqM(b1, c.cI32(0xd9))));
    Value hasLenBytesM = c.andM(needLenM, c.andM(c.notM(noLenMarkerM), c.leM(c.add(pos, c.cI32(4)), c.cI32(int32_t(L)))));
    errM = c.orM(errM, c.andM(needLenM, c.orM(noLenMarkerM, c.notM(hasLenBytesM))));

    Value segLen = c.assembleBe16(w[2], w[3]);
    Value endOff = c.add(pos, c.add(c.cI32(2), segLen));
    Value spanOkM = c.andM(c.geM(segLen, c.cI32(2)), c.leM(endOff, c.cI32(int32_t(L))));
    errM = c.orM(errM, c.andM(hasLenBytesM, c.notM(spanOkM)));

    Value mActM = c.andM(hasLenBytesM, spanOkM);
    Value isDqtM = c.andM(mActM, c.eqM(b1, c.cI32(0xdb)));
    Value isDhtM = c.andM(mActM, c.eqM(b1, c.cI32(0xc4)));
    Value isSof0M = c.andM(mActM, c.eqM(b1, c.cI32(0xc0)));
    Value isSosM = c.andM(mActM, c.eqM(b1, c.cI32(0xda)));
    Value isDriM = c.andM(mActM, c.eqM(b1, c.cI32(0xdd)));
    Value isMetaM = c.andM(mActM, c.orM(c.andM(c.geM(b1, c.cI32(0xe0)), c.leM(b1, c.cI32(0xef))),
                                        c.eqM(b1, c.cI32(0xfe))));
    errM = c.orM(errM, c.andM(mActM, c.notM(c.orM(isDqtM, c.orM(isDhtM, c.orM(isSof0M, c.orM(isSosM, c.orM(isDriM, isMetaM))))))));

    // SOF0 check
    Value prec = w[4], sofH = c.assembleBe16(w[5], w[6]), sofW = c.assembleBe16(w[7], w[8]), nc = w[9];
    Value ncOkM = c.orM(c.eqM(nc, c.one), c.eqM(nc, c.cI32(3)));
    Value sofOkM = c.andM(c.notM(foundSofM),
                   c.andM(c.eqM(prec, c.cI32(8)),
                   c.andM(c.eqM(sofH, c.cI32(int32_t(outH))),
                   c.andM(c.eqM(sofW, c.cI32(int32_t(outW))),
                   c.andM(ncOkM, c.eqM(segLen, c.add(c.cI32(8), c.mul(nc, c.cI32(3)))))))));
    errM = c.orM(errM, c.andM(isSof0M, c.notM(sofOkM)));
    for (int i = 0; i < 3; ++i) {
      Value hasCM = c.andM(isSof0M, c.ltM(c.cI32(i), nc));
      Value samp = w[11 + 3 * i], tq = w[12 + 3 * i];
      errM = c.orM(errM, c.andM(hasCM, c.gtM(tq, c.one)));
      compId[i] = c.selM(hasCM, w[10 + 3 * i], compId[i]);
      compH[i] = c.selM(hasCM, c.shrSignedExact(samp, 4), compH[i]);
      compV[i] = c.selM(hasCM, c.band(samp, 15), compV[i]);
      compTq[i] = c.selM(hasCM, tq, compTq[i]);
    }
    nComp = c.selM(isSof0M, nc, nComp);
    foundSofM = c.orM(foundSofM, isSof0M);

    // DRI check
    errM = c.orM(errM, c.andM(isDriM, c.orM(c.neM(segLen, c.cI32(4)), c.neM(c.assembleBe16(w[4], w[5]), c.zero))));

    // SOS check
    Value ns = w[4];
    Value ns1M = c.eqM(ns, c.one);
    Value ss = c.selM(ns1M, w[7], w[11]);
    Value se = c.selM(ns1M, w[8], w[12]);
    Value ahal = c.selM(ns1M, w[9], w[13]);
    Value sosHdrOkM = c.andM(foundSofM,
                      c.andM(c.eqM(ns, nComp),
                      c.andM(c.eqM(segLen, c.add(c.cI32(6), c.mul(ns, c.cI32(2)))),
                      c.andM(c.eqM(ss, c.zero), c.andM(c.eqM(se, c.cI32(63)), c.eqM(ahal, c.zero))))));
    errM = c.orM(errM, c.andM(isSosM, c.notM(sosHdrOkM)));
    for (int j = 0; j < 3; ++j) {
      Value hasSM = c.andM(isSosM, c.andM(sosHdrOkM, c.ltM(c.cI32(j), ns)));
      Value cs = w[5 + 2 * j], tdTa = w[6 + 2 * j];
      Value td = c.shrSignedExact(tdTa, 4), ta = c.band(tdTa, 15);
      errM = c.orM(errM, c.andM(hasSM, c.orM(c.gtM(td, c.one), c.gtM(ta, c.one))));
      Value matchedAnyM = c.falseM;
      for (int comp = 0; comp < 3; ++comp) {
        Value hitM = c.andM(hasSM, c.andM(c.ltM(c.cI32(comp), nComp), c.eqM(cs, compId[comp])));
        matchedAnyM = c.orM(matchedAnyM, hitM);
        compTd[comp] = c.selM(hitM, td, compTd[comp]);
        compTa[comp] = c.selM(hitM, ta, compTa[comp]);
      }
      errM = c.orM(errM, c.andM(hasSM, c.notM(matchedAnyM)));
    }
    ecsStart = c.selM(isSosM, endOff, ecsStart);
    foundSosM = c.orM(foundSosM, isSosM);

    Value enterDqtM = c.andM(isDqtM, c.ltM(c.add(pos, c.cI32(4)), endOff));
    Value enterDhtM = c.andM(isDhtM, c.ltM(c.add(pos, c.cI32(4)), endOff));
    Value nextPosM0 = c.selM(c.andM(m0Has2M, c.andM(prefixOkM, isFillM)), c.add(pos, c.one),
                      c.selM(c.orM(enterDqtM, enterDhtM), c.add(pos, c.cI32(4)),
                      c.selM(c.andM(mActM, c.notM(isSosM)), endOff, pos)));
    Value nextModeM0 = c.selM(enterDqtM, c.one, c.selM(enterDhtM, c.cI32(2), c.zero));
    Value nextEndM0 = c.selM(c.orM(enterDqtM, enterDhtM), endOff, segEnd);

    // Mode 1: DQT sub-table.
    Value dqtFitM = c.leM(c.add(pos, c.cI32(65)), segEnd);
    errM = c.orM(errM, c.andM(isM1M, c.notM(dqtFitM)));
    Value pq = c.shrSignedExact(w[0], 4), tq = c.band(w[0], 15);
    Value dqtOkM = c.andM(dqtFitM, c.andM(c.eqM(pq, c.zero), c.leM(tq, c.one)));
    errM = c.orM(errM, c.andM(isM1M, c.notM(dqtOkM)));
    for (int q = 0; q < 2; ++q) {
      Value hitM = c.andM(isM1M, c.andM(dqtOkM, c.eqM(tq, c.cI32(q))));
      hasDqtM[q] = c.orM(hasDqtM[q], hitM);
      dqtOff[q] = c.selM(hitM, c.add(pos, c.one), dqtOff[q]);
    }
    Value nextPosM1 = c.add(pos, c.cI32(65));
    Value nextModeM1 = c.selM(c.eqM(nextPosM1, segEnd), c.zero, c.one);

    // Mode 2: DHT sub-table.
    Value dhtHdrFitM = c.leM(c.add(pos, c.cI32(17)), segEnd);
    errM = c.orM(errM, c.andM(isM2M, c.notM(dhtHdrFitM)));
    Value tc = c.shrSignedExact(w[0], 4), th = c.band(w[0], 15);
    Value symSum = c.zero;
    for (int l = 1; l <= 16; ++l)
      symSum = c.add(symSum, w[l]);
    Value dhtSpanFitM = c.leM(c.add(c.add(pos, c.cI32(17)), symSum), segEnd);
    Value slot = c.add(c.mul(tc, c.cI32(2)), th);
    Value dhtOkM = c.andM(dhtHdrFitM, c.andM(dhtSpanFitM,
                          c.andM(c.leM(tc, c.one), c.andM(c.leM(th, c.one), c.leM(symSum, c.cI32(256))))));
    errM = c.orM(errM, c.andM(isM2M, c.notM(dhtOkM)));
    for (int sl = 0; sl < 4; ++sl) {
      Value hitM = c.andM(isM2M, c.andM(dhtOkM, c.eqM(slot, c.cI32(sl))));
      hasDhtM[sl] = c.orM(hasDhtM[sl], hitM);
      dhtCntOff[sl] = c.selM(hitM, c.add(pos, c.one), dhtCntOff[sl]);
      dhtSymOff[sl] = c.selM(hitM, c.add(pos, c.cI32(17)), dhtSymOff[sl]);
    }
    Value nextPosM2 = c.add(c.add(pos, c.cI32(17)), symSum);
    Value nextModeM2 = c.selM(c.eqM(nextPosM2, segEnd), c.zero, c.cI32(2));

    pos = c.selM(isM0M, nextPosM0, c.selM(isM1M, nextPosM1, c.selM(isM2M, nextPosM2, pos)));
    inMode = c.selM(isM0M, nextModeM0, c.selM(isM1M, nextModeM1, c.selM(isM2M, nextModeM2, inMode)));
    segEnd = c.selM(isM0M, nextEndM0, segEnd);
  }

  // Classify sampling mode.
  Value c2 = c.cI32(2), c3 = c.cI32(3);
  Value c1Is11M = c.andM(c.eqM(compH[1], c.one), c.andM(c.eqM(compV[1], c.one),
                  c.andM(c.eqM(compH[2], c.one), c.eqM(compV[2], c.one))));
  Value is420M = c.andM(c.eqM(nComp, c3), c.andM(c.eqM(compH[0], c2), c.andM(c.eqM(compV[0], c2), c1Is11M)));
  Value is422M = c.andM(c.eqM(nComp, c3), c.andM(c.eqM(compH[0], c2), c.andM(c.eqM(compV[0], c.one), c1Is11M)));
  Value is444M = c.andM(c.eqM(nComp, c3), c.andM(c.eqM(compH[0], c.one), c.andM(c.eqM(compV[0], c.one), c1Is11M)));
  Value isGrayM = c.andM(c.eqM(nComp, c.one), c.andM(c.eqM(compH[0], c.one), c.eqM(compV[0], c.one)));
  Value modeOkM = c.orM(is420M, c.orM(is422M, c.orM(is444M, isGrayM)));
  s.mode = c.selM(is420M, c.zero, c.selM(is422M, c.one, c.selM(is444M, c2, c3)));
  s.activeBlocks = c.selM(is420M, c.cI32(int32_t(b420)),
                   c.selM(is422M, c.cI32(int32_t(b422)),
                   c.selM(is444M, c.cI32(int32_t(b444)), c.cI32(int32_t(bGray)))));

  Value tablesOkM = c.trueM;
  for (int comp = 0; comp < 3; ++comp) {
    Value actCM = c.ltM(c.cI32(comp), nComp);
    Value needQM = c.selM(c.eqM(compTq[comp], c.zero), hasDqtM[0], hasDqtM[1]);
    Value needDM = c.selM(c.eqM(compTd[comp], c.zero), hasDhtM[0], hasDhtM[1]);
    Value needAM = c.selM(c.eqM(compTa[comp], c.zero), hasDhtM[2], hasDhtM[3]);
    tablesOkM = c.andM(tablesOkM, c.orM(c.notM(actCM), c.andM(needQM, c.andM(needDM, needAM))));
  }

  Value hdrValidM = c.andM(soiOkM, c.andM(foundSofM, c.andM(foundSosM, c.andM(c.notM(errM), c.andM(modeOkM, tablesOkM)))));

  // Materialize DQT0 and DQT1 in 4 16-lane superlane-0 vectors each.
  int64_t maxDqtOff = std::max<int64_t>(0, L - 64);
  for (int q = 0; q < 2; ++q) {
    Value off = c.minI32(c.maxI32(c.selM(hasDqtM[q], dqtOff[q], c.zero), c.zero), c.cI32(int32_t(maxDqtOff)));
    auto raw = c.barrelShiftBytes(input.low, L, 64, c.bcastAll(off), maxDqtOff);
    auto vecs4 = toS0Vecs4(c, raw);
    if (q == 0)
      s.dqt0 = std::move(vecs4);
    else
      s.dqt1 = std::move(vecs4);
  }

  // Materialize 4 DHT tables (DC0/1, AC0/1) reading 16-byte counts directly via readWindowBytes.
  Value dhtOverBadM = c.falseM;
  int64_t maxCntOff = std::max<int64_t>(0, L - 16);
  int64_t maxSymOff = std::max<int64_t>(0, L - 1);
  for (int sl = 0; sl < 4; ++sl) {
    Value cOff = c.minI32(c.maxI32(c.selM(hasDhtM[sl], dhtCntOff[sl], c.zero), c.zero), c.cI32(int32_t(maxCntOff)));
    auto cntBytes = c.readWindowBytes(inHalfs, cOff, 16);
    Value cntVec = c.zero;
    for (int l = 0; l < 16; ++l)
      cntVec = c.selM(c.eqM(c.laneIds, c.cI32(l)), cntBytes[l], cntVec);
    auto [huff, tot, firstVec, overM] = CanonHuff16::buildFromCounts(c, cntVec);
    (void)firstVec;
    int64_t symCap = sl < 2 ? 16 : 256;
    dhtOverBadM = c.orM(dhtOverBadM, c.andM(hasDhtM[sl], c.orM(overM, c.gtM(tot, c.cI32(int32_t(symCap))))));
    Value sOff = c.minI32(c.maxI32(c.selM(hasDhtM[sl], dhtSymOff[sl], c.zero), c.zero), c.cI32(int32_t(maxSymOff)));
    auto symBytes = c.barrelShiftBytes(input.low, L, symCap, c.bcastAll(sOff), maxSymOff);
    auto symTbl = packSymBytesVecs(c, symBytes, symCap);
    if (sl < 2) {
      s.dcHuff[sl] = huff;
      s.dcSymTbl[sl] = std::move(symTbl);
    } else {
      s.acHuff[sl - 2] = huff;
      s.acSymTbl[sl - 2] = std::move(symTbl);
    }
  }

  // Extract ECS, unstuff FF 00 -> FF, stop at FF D9, compact, bit-reverse bytes, pack into HalfStream16.
  int64_t maxEcs = std::max<int64_t>(8, L - 64);
  int64_t maxEcsOff = std::max<int64_t>(0, L - 2);
  Value safeEcsOff = c.minI32(c.maxI32(c.selM(hdrValidM, ecsStart, c.zero), c.zero), c.cI32(int32_t(maxEcsOff)));
  auto ecsRaw = c.barrelShiftBytes(input.low, L, maxEcs, c.bcastAll(safeEcsOff), maxEcsOff);
  int64_t E = ecsRaw.size();
  Value validSpan = c.bcastAll(c.sub(c.cI32(int32_t(L)), safeEcsOff));

  SmallVector<Value, 0> drop1(E);
  Value prevEcs = c.zero, stopCarry = c.zero, dropCarry = c.zero;
  Value goodEoiF = c.fZero, badStopF = c.fZero, keptSumF = c.fZero, fOne = c.cF32(1.0f);
  for (int64_t v = 0; v < E; ++v) {
    Value curEcs = ecsRaw[v];
    Value idV = c.add(c.cI32Fresh(int32_t(v * c.lanes)), c.laneIds);
    Value pHi = c.shiftLanes(curEcs, 1);
    Value pLo = (v > 0) ? c.shiftLanes(prevEcs, -(c.lanes - 1)) : c.zero;
    Value prevBV = c.add(pHi, pLo);
    Value nLo = c.shiftLanes(curEcs, -1);
    Value nHi = (v + 1 < E) ? c.shiftLanes(ecsRaw[v + 1], c.lanes - 1) : c.zero;
    Value nextBV = c.add(nLo, nHi);

    Value inBufM = c.ltM(idV, validSpan);
    Value nextInBufM = c.ltM(c.add(idV, c.one), validSpan);
    Value isStuff00M = c.andM(inBufM, c.andM(c.eqM(prevBV, c.cI32(0xff)), c.eqM(curEcs, c.zero)));
    Value stopMarkM = c.andM(nextInBufM, c.andM(c.eqM(curEcs, c.cI32(0xff)), c.neM(nextBV, c.zero)));

    Value sm = c.predI32(stopMarkM);
    Value inclStop = sm;
    for (int64_t st = 1; st < c.lanes; st *= 2)
      inclStop = c.add(inclStop, c.shiftLanes(inclStop, st));
    inclStop = c.add(inclStop, stopCarry);
    Value pastEndM = c.gtM(inclStop, c.zero);
    Value pastBeforeM = c.orM(c.neM(stopCarry, c.zero), c.gtM(c.sub(inclStop, sm), c.zero));
    stopCarry = c.bcastAll(c.shiftLanes(c.predI32(pastEndM), -(c.lanes - 1)));

    Value firstStopM = c.andM(stopMarkM, c.notM(pastBeforeM));
    Value goodM = c.andM(firstStopM, c.eqM(nextBV, c.cI32(0xd9)));
    Value badM = c.andM(firstStopM, c.neM(nextBV, c.cI32(0xd9)));
    goodEoiF = arith::AddFOp::create(c.b, c.loc, goodEoiF, c.selM(goodM, fOne, c.fZero));
    badStopF = arith::AddFOp::create(c.b, c.loc, badStopF, c.selM(badM, fOne, c.fZero));

    Value isStuffI = c.predI32(isStuff00M);
    Value keepM = c.andM(inBufM, c.andM(c.notM(isStuff00M), c.notM(pastEndM)));
    Value inclDrop = isStuffI;
    for (int64_t st = 1; st < c.lanes; st *= 2)
      inclDrop = c.add(inclDrop, c.shiftLanes(inclDrop, st));
    inclDrop = c.add(inclDrop, dropCarry);
    dropCarry = c.bcastAll(c.shiftLanes(inclDrop, -(c.lanes - 1)));
    drop1[v] = c.selM(keepM, c.add(c.sub(inclDrop, isStuffI), c.one), c.zero);
    ecsRaw[v] = c.selM(keepM, curEcs, c.zero);
    keptSumF = arith::AddFOp::create(c.b, c.loc, keptSumF, c.selM(keepM, fOne, c.fZero));
    prevEcs = curEcs;
  }
  Value foundEoiM = c.gtM(c.reduceSumAllToI32(goodEoiF), c.zero);
  Value noBadStopM = c.eqM(c.reduceSumAllToI32(badStopF), c.zero);
  s.streamTotalBits = c.mul(c.reduceSumAllToI32(keptSumF), c.cI32(8));

  // In-place LSB-to-MSB parallel butterfly compaction directly on ecsRaw.
  for (int64_t st = 1; st < maxEcs; st *= 2) {
    int64_t vStep = st / c.lanes, rem = st % c.lanes;
    auto shiftAt = [&](ArrayRef<Value> arr, int64_t v) -> Value {
      if (rem == 0)
        return (v + vStep < E) ? arr[v + vStep] : c.zero;
      Value lo = (v + vStep < E) ? c.shiftLanes(arr[v + vStep], -rem) : c.zero;
      Value hi = (v + vStep + 1 < E) ? c.shiftLanes(arr[v + vStep + 1], c.lanes - rem) : c.zero;
      return c.add(lo, hi);
    };
    for (int64_t v = 0; v < E; ++v) {
      Value valR = shiftAt(ecsRaw, v);
      Value drop1R = shiftAt(drop1, v);
      Value stayM = c.andM(c.gtM(drop1[v], c.zero), c.eqM(c.band(c.sub(drop1[v], c.one), int32_t(st)), c.zero));
      Value takeRM = c.andM(c.gtM(drop1R, c.zero), c.neM(c.band(c.sub(drop1R, c.one), int32_t(st)), c.zero));
      ecsRaw[v] = c.selM(takeRM, valR, c.selM(stayM, ecsRaw[v], c.zero));
      drop1[v] = c.selM(takeRM, c.sub(drop1R, c.cI32(int32_t(st))), c.selM(stayM, drop1[v], c.zero));
    }
  }

  for (int64_t v = 0; v < E; ++v)
    ecsRaw[v] = c.rev8Bytes(ecsRaw[v]);
  s.streamHalfs = c.packHalfsStream(ecsRaw, maxEcs);

  s.hdrOk = c.andM(hdrValidM, c.andM(c.notM(dhtOverBadM), c.andM(foundEoiM, noBadStopM)));
  s.bad = c.notM(s.hdrOk);

  s.compTq = {compTq[0], compTq[1], compTq[2]};
  s.compTd = {compTd[0], compTd[1], compTd[2]};
  s.compTa = {compTa[0], compTa[1], compTa[2]};
  for (int i = 0; i < 3; ++i)
    s.dcPrev[i] = c.zero;
  s.curTq = s.curComp = c.zero;
  s.curActiveM = c.falseM;
  s.blockDoneM = c.trueM;
  s.acPos = c.one;
  s.blkDqt.assign(4, c.zero);
  s.blkAcHuff = s.acHuff[0];
  s.blkAcSymTbl = s.acSymTbl[0];

  s.laneIdsOff.resize(4);
  for (int v = 0; v < 4; ++v) {
    SmallVector<int32_t> offs(c.lanes, -2);
    for (int l = 0; l < 16 && l < c.lanes; ++l)
      offs[l] = v * 16 + l;
    s.laneIdsOff[v] = c.cI32Vec(offs);
  }

  s.coef.assign(4, c.zero);
  int64_t planeVecs = std::max<int64_t>(1, (outH * outW + c.lanes - 1) / c.lanes);
  s.ycbcrPlane.assign(planeVecs, c.zero);
  return s;
}

void setupJpegStep(ImgCtx &c, JpegDecodeState &s, Value activeJpegM, int64_t blockIdx, int64_t slot,
                   CanonHuff16 &outHuff, SmallVectorImpl<Value> &outSymTbl, Value &outDoHuffM) {
  if (slot == 0) {
    Value comp = c.zero;
    for (int m = 0; m < 4; ++m) {
      if (auto coord = coordForBlock(m, blockIdx, s.outH, s.outW))
        comp = c.selM(c.eqM(s.mode, c.cI32(m)), c.cI32(coord->comp), comp);
    }
    Value comp0M = c.eqM(comp, c.zero), comp1M = c.eqM(comp, c.one);
    s.curComp = comp;
    s.curTq = c.selM(comp0M, s.compTq[0], c.selM(comp1M, s.compTq[1], s.compTq[2]));
    Value curTd = c.selM(comp0M, s.compTd[0], c.selM(comp1M, s.compTd[1], s.compTd[2]));
    Value curTa = c.selM(comp0M, s.compTa[0], c.selM(comp1M, s.compTa[1], s.compTa[2]));
    s.curActiveM = c.andM(activeJpegM, c.ltM(c.cI32(int32_t(blockIdx)), s.activeBlocks));

    // Hoist per-block DQT & AC table selection once per block (`slot == 0`).
    Value useTq1M = c.eqM(s.curTq, c.one);
    for (int v = 0; v < 4; ++v)
      s.blkDqt[v] = c.selM(useTq1M, s.dqt1[v], s.dqt0[v]);

    Value useAc1M = c.eqM(curTa, c.one);
    Value useAc1AllM = c.bcastAllM(useAc1M);
    s.blkAcHuff = CanonHuff16::select(c, useAc1M, s.acHuff[1], s.acHuff[0]);
    s.blkAcSymTbl.resize(s.acSymTbl[0].size());
    for (size_t i = 0; i < s.acSymTbl[0].size(); ++i)
      s.blkAcSymTbl[i] = c.selM(useAc1AllM, s.acSymTbl[1][i], s.acSymTbl[0][i]);

    Value useDc1M = c.eqM(curTd, c.one);
    Value useDc1AllM = c.bcastAllM(useDc1M);
    outHuff = CanonHuff16::select(c, useDc1M, s.dcHuff[1], s.dcHuff[0]);
    outSymTbl.assign(1, c.selM(useDc1AllM, s.dcSymTbl[1][0], s.dcSymTbl[0][0]));
    outDoHuffM = s.curActiveM;
  } else {
    outHuff = s.blkAcHuff;
    outSymTbl = s.blkAcSymTbl;
    outDoHuffM = c.andM(activeJpegM, c.andM(s.curActiveM, c.notM(s.blockDoneM)));
  }
}

std::pair<Value, Value> jpegExtraSpec(ImgCtx &c, JpegDecodeState &s, Value doHuffM, int64_t slot,
                                      Value primarySym) {
  (void)s;
  Value sz = (slot == 0) ? primarySym : c.band(primarySym, 15);
  Value wantM = c.andM(doHuffM, c.andM(c.gtM(sz, c.zero), c.leM(sz, c.cI32(11))));
  return {c.selM(wantM, sz, c.zero), wantM};
}

void finishJpegStep(ImgCtx &c, JpegDecodeState &s, Value activeJpegM, int64_t blockIdx, int64_t slot,
                    Value primaryLen, Value primarySym, Value rawExtra, Value shEx) {
  Value activeBlkM = c.andM(activeJpegM, s.curActiveM);
  if (slot == 0) {
    Value dcSize = primarySym;
    s.bad = c.orM(s.bad, c.andM(activeBlkM, c.orM(c.eqM(primaryLen, c.zero), c.gtM(dcSize, c.cI32(11)))));
    Value dcDiff = decodeJpegVliRev(c, rawExtra, shEx);
    Value prevDc = c.selM(c.eqM(s.curComp, c.zero), s.dcPrev[0],
                   c.selM(c.eqM(s.curComp, c.one), s.dcPrev[1], s.dcPrev[2]));
    Value newDc = c.selM(activeBlkM, c.add(prevDc, dcDiff), prevDc);
    for (int comp = 0; comp < 3; ++comp)
      s.dcPrev[comp] = c.selM(c.andM(activeBlkM, c.eqM(s.curComp, c.cI32(comp))), newDc, s.dcPrev[comp]);

    for (Value &cv : s.coef)
      cv = c.zero;
    s.coef[0] = c.selM(c.eqM(c.laneIds, c.zero), newDc, c.zero);
    s.acPos = c.one;
    s.blockDoneM = c.notM(activeBlkM);
  } else {
    Value doingAcM = c.andM(activeBlkM, c.notM(s.blockDoneM));
    s.bad = c.orM(s.bad, c.andM(doingAcM, c.eqM(primaryLen, c.zero)));
    Value isEobM = c.andM(doingAcM, c.eqM(primarySym, c.zero));
    Value isZrlM = c.andM(doingAcM, c.eqM(primarySym, c.cI32(0xf0)));
    Value isValM = c.andM(doingAcM, c.andM(c.notM(isEobM), c.notM(isZrlM)));

    Value run = c.shrSignedExact(primarySym, 4);
    Value acSize = c.band(primarySym, 15);
    s.bad = c.orM(s.bad, c.andM(isValM, c.gtM(acSize, c.cI32(11))));

    Value posZrl = c.add(s.acPos, c.cI32(16));
    s.bad = c.orM(s.bad, c.andM(isZrlM, c.gtM(posZrl, c.cI32(64))));

    Value posVal = c.add(s.acPos, run);
    Value valBadM = c.andM(isValM, c.geM(posVal, c.cI32(64)));
    s.bad = c.orM(s.bad, valBadM);

    Value safePos = c.minI32(c.maxI32(posVal, c.one), c.cI32(63));
    Value acVal = decodeJpegVliRev(c, rawExtra, shEx);
    Value writePos = c.selM(c.andM(isValM, c.notM(valBadM)), safePos, c.cI32(-1));
    for (int v = 0; v < 4; ++v)
      s.coef[v] = c.selM(c.eqM(s.laneIdsOff[v], writePos), acVal, s.coef[v]);

    Value nextPosZ = c.minI32(posZrl, c.cI32(64));
    Value nextPosV = c.add(safePos, c.one);
    s.acPos = c.selM(isZrlM, nextPosZ, c.selM(isValM, nextPosV, s.acPos));
    Value finishedByPosM = c.andM(doingAcM, c.eqM(s.acPos, c.cI32(64)));
    s.blockDoneM = c.orM(s.blockDoneM, c.orM(isEobM, finishedByPosM));
  }

  if (slot == 63) {
    for (int v = 0; v < 4; ++v)
      s.coef[v] = c.mul(s.coef[v], s.blkDqt[v]);
    auto pixRows = emitIdct8x8(c, s.coef);
    Value actAllM = c.bcastAllM(activeBlkM);
    Value modeAll = c.bcastAll(s.mode);
    for (int m = 0; m < 4; ++m) {
      auto coord = coordForBlock(m, blockIdx, s.outH, s.outW);
      if (!coord)
        continue;
      Value condM = c.andM(actAllM, c.eqM(modeAll, c.cI32(m)));
      writeIdctBlockToPlane(c, s.ycbcrPlane, s.outH, s.outW, coord->blkRow, coord->blkCol, pixRows, condM,
                            coord->comp);
    }
  }
}

PlanarRgb finalizeJpegPixels(ImgCtx &c, JpegDecodeState &s, Value finalBitPos, Value activeJpegM,
                             int64_t outH, int64_t outW) {
  s.bad = c.orM(s.bad, c.andM(activeJpegM, c.gtM(finalBitPos, s.streamTotalBits)));
  int64_t nPix = outH * outW;
  int64_t nVecs = s.ycbcrPlane.size();
  int64_t cW2 = (outW + 1) / 2, cH2 = (outH + 1) / 2;

  SmallVector<Value, 0> yPlane(nVecs), cbPlane(nVecs), crPlane(nVecs);
  for (int64_t v = 0; v < nVecs; ++v) {
    Value p = s.ycbcrPlane[v];
    yPlane[v] = c.band(p, 0xff);
    cbPlane[v] = c.band(c.shrSignedExact(p, 8), 0xff);
    crPlane[v] = c.shrSignedExact(p, 16);
  }

  auto upsampleVec = [&](ArrayRef<Value> plane, int64_t first) -> std::pair<Value, Value> {
    int64_t live = std::min(c.lanes, nPix - first);
    SmallVector<int64_t> cOff21(c.lanes, 0), nbOff21(c.lanes, 0);
    SmallVector<int32_t> bias21(c.lanes, 1);
    SmallVector<int64_t> rcOff(c.lanes, 0), nrOff(c.lanes, 0), lcOff(c.lanes, 0), nlcOff(c.lanes, 0);
    SmallVector<int32_t> bias22(c.lanes, 8);

    for (int64_t l = 0; l < c.lanes; ++l) {
      int64_t p = first + std::min(l, live - 1);
      int64_t y = p / outW, x = p % outW;
      int64_t cx = x >> 1, dx = x & 1;
      int64_t nx = (dx == 0) ? std::max<int64_t>(0, cx - 1) : std::min<int64_t>(cW2 - 1, cx + 1);
      cOff21[l] = y * outW + cx;
      nbOff21[l] = y * outW + nx;
      bias21[l] = (dx == 0) ? 1 : 2;
      int64_t ry = y >> 1, dy = y & 1;
      int64_t nry = (dy == 0) ? std::max<int64_t>(0, ry - 1) : std::min<int64_t>(cH2 - 1, ry + 1);
      rcOff[l] = ry * outW + cx;
      nrOff[l] = nry * outW + cx;
      lcOff[l] = ry * outW + nx;
      nlcOff[l] = nry * outW + nx;
      bias22[l] = (dx == 0) ? 8 : 7;
    }

    Value pC21 = c.device.moves.take(c.loc, plane, cOff21);
    Value pN21 = c.device.moves.take(c.loc, plane, nbOff21);
    Value sum21 = c.add(c.add(c.mul(pC21, c.cI32(3)), pN21), c.cI32Vec(bias21));
    Value v422 = c.shrSignedExact(sum21, 2);

    Value vCenter = c.add(c.mul(c.device.moves.take(c.loc, plane, rcOff), c.cI32(3)),
                          c.device.moves.take(c.loc, plane, nrOff));
    Value vSide = c.add(c.mul(c.device.moves.take(c.loc, plane, lcOff), c.cI32(3)),
                        c.device.moves.take(c.loc, plane, nlcOff));
    Value sum22 = c.add(c.add(c.mul(vCenter, c.cI32(3)), vSide), c.cI32Vec(bias22));
    Value v420 = c.shrSignedExact(sum22, 4);
    return {v420, v422};
  };

  Value modeAll = c.bcastAll(s.mode);
  Value is420M = c.eqM(modeAll, c.zero);
  Value is422M = c.eqM(modeAll, c.one);
  Value isGrayM = c.eqM(modeAll, c.cI32(3));
  Value c128 = c.cI32(128);
  Value cR = c.cI32(91881), cB = c.cI32(116130), cGr = c.cI32(-46802), cGb = c.cI32(-22554), cHalf = c.cI32(32768);

  PlanarRgb out;
  out.r.reserve(nVecs);
  out.g.reserve(nVecs);
  out.b.reserve(nVecs);
  for (int64_t v = 0; v < nVecs; ++v) {
    int64_t first = v * c.lanes;
    auto [cb420, cb422] = upsampleVec(cbPlane, first);
    auto [cr420, cr422] = upsampleVec(crPlane, first);
    Value y = yPlane[v];
    Value cb = c.selM(is420M, cb420, c.selM(is422M, cb422, cbPlane[v]));
    Value cr = c.selM(is420M, cr420, c.selM(is422M, cr422, crPlane[v]));
    Value cbS = c.sub(cb, c128);
    Value crS = c.sub(cr, c128);
    Value rColor = c.clamp255(c.add(y, c.shrSignedExact(c.add(c.mul(cR, crS), cHalf), 16)));
    Value gColor = c.clamp255(c.add(y, c.shrSignedExact(c.add(c.add(c.mul(cGb, cbS), c.mul(cGr, crS)), cHalf), 16)));
    Value bColor = c.clamp255(c.add(y, c.shrSignedExact(c.add(c.mul(cB, cbS), cHalf), 16)));
    out.r.push_back(c.selM(isGrayM, y, rColor));
    out.g.push_back(c.selM(isGrayM, y, gColor));
    out.b.push_back(c.selM(isGrayM, y, bColor));
  }
  return out;
}

} // namespace tspc::ir::img
