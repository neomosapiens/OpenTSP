#include "DeviceImageCodec.h"
#include <array>

using namespace mlir;
namespace tspc::ir::img {
namespace {

constexpr int kClOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

constexpr int kLenBase[29] = {
    3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
};
constexpr int kLenExtra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
};
constexpr int kDistBase[30] = {
    1,    2,    3,    4,     5,     7,     9,     13,    17,   25,   33,   49,   65,   97,   129,
    193,  257,  385,  513,   769,   1025,  1537,  2049,  3073, 4097, 6145, 8193, 12289, 16385, 24577,
};
constexpr int kDistExtra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
};

SmallVector<Value, 0> buildPackedTableVecs16(ImgCtx &c, ArrayRef<int32_t> entries) {
  int64_t nVecs = std::max<int64_t>(1, (int64_t(entries.size()) + 15) / 16);
  SmallVector<Value, 0> out;
  out.reserve(nVecs);
  for (int64_t v = 0; v < nVecs; ++v) {
    SmallVector<int32_t> vals(c.lanes, 0);
    for (int64_t l = 0; l < 16; ++l) {
      int64_t i = v * 16 + l;
      if (i < int64_t(entries.size()))
        vals[l] = entries[i];
    }
    out.push_back(c.cI32Vec(vals));
  }
  return out;
}

/// Barrel-shift a 16-lane superlane-0 array `srcVecs` left by `offVec` (0 <= off <= maxOff).
SmallVector<Value, 0> barrelShift16(ImgCtx &c, ArrayRef<Value> srcVecs, int64_t outLen, Value offVec,
                                    int64_t maxOff) {
  int64_t outVecs = std::max<int64_t>(1, (outLen + 15) / 16);
  SmallVector<Value, 0> cur(srcVecs.begin(), srcVecs.end());
  int64_t topPow = 1;
  while ((topPow * 2) <= maxOff)
    topPow *= 2;
  for (int64_t step = topPow; step >= 1; step /= 2) {
    int64_t vStep = step / 16, rem = step % 16;
    Value bitM = c.eqM(c.band(offVec, int32_t(step)), c.cI32(int32_t(step)));
    SmallVector<Value, 0> next(cur.size(), c.zero);
    for (size_t v = 0; v < cur.size(); ++v) {
      Value unshifted = cur[v];
      Value shifted = c.zero;
      if (rem == 0) {
        if (v + vStep < cur.size())
          shifted = cur[v + vStep];
      } else {
        Value lo = (v + vStep < cur.size()) ? c.shiftLanes(cur[v + vStep], -rem) : c.zero;
        Value hi = (v + vStep + 1 < cur.size()) ? c.shiftLanes(cur[v + vStep + 1], 16 - rem) : c.zero;
        shifted = c.add(lo, hi);
        if (c.lanes > 16)
          shifted = c.selM(c.lt16Mask, shifted, c.zero);
      }
      next[v] = c.selM(bitM, shifted, unshifted);
    }
    cur = std::move(next);
  }
  cur.resize(outVecs, c.zero);
  return cur;
}

/// Build canonical symbol table (single VL vector when `lanes >= 288`, else packed 2 uint16/word 16-lane vecs).
SmallVector<Value, 0> buildDynamicSymTable(ImgCtx &c, ArrayRef<Value> lensVecs, int64_t maxSyms,
                                           Value firstSymVec, int64_t outWords) {
  Value nextSym = firstSymVec;
  if (c.lanes >= 288) {
    Value tbl = c.zero;
    for (int64_t s = 0; s < maxSyms; ++s) {
      Value l = c.rb16(lensVecs, s);
      Value hasLen = c.gtM(l, c.zero);
      Value lane = c.selM(hasLen, c.sub(l, c.one), c.zero);
      Value slot = c.extract16(nextSym, lane);
      nextSym = c.add(nextSym, c.selM(c.andM(hasLen, c.eqM(c.laneIds, lane)), c.one, c.zero));
      Value safeSlot = c.selM(hasLen, slot, c.cI32(-1));
      tbl = c.selM(c.eqM(c.laneIds, c.bcastAll(safeSlot)), c.cI32(int32_t(s)), tbl);
    }
    return {tbl};
  }
  int64_t outVecs = std::max<int64_t>(1, (outWords + 15) / 16);
  SmallVector<Value, 0> tbl(outVecs, c.zero);
  for (int64_t s = 0; s < maxSyms; ++s) {
    Value l = c.rb16_s0(lensVecs, s);
    Value hasLen = c.gtM(l, c.zero);
    Value lane = c.selM(hasLen, c.sub(l, c.one), c.zero);
    Value slot = c.extract16(nextSym, lane);
    nextSym = c.add(nextSym, c.selM(c.andM(hasLen, c.eqM(c.laneIds, lane)), c.one, c.zero));

    Value vIdx = c.shrSignedExact(slot, 5);
    Value lIdx2 = c.band(slot, 30);
    Value isHi = c.eqM(c.band(slot, 1), c.one);
    Value shiftedS = c.selM(isHi, c.cI32(int32_t(s << 16)), c.cI32(int32_t(s)));
    Value elem = c.selM(hasLen, c.selM(c.eqM(c.laneIds2, lIdx2), shiftedS, c.zero), c.zero);
    if (outVecs == 1) {
      tbl[0] = c.add(tbl[0], elem);
    } else {
      for (int64_t v = 0; v < outVecs; ++v)
        tbl[v] = c.add(tbl[v], c.selM(c.eqM(vIdx, c.cI32(int32_t(v))), elem, c.zero));
    }
  }
  return tbl;
}

/// Count occurrences of each length `l = 1..maxBits` across `lensVecs`.
Value countLengthsVec(ImgCtx &c, ArrayRef<Value> lensVecs, int maxBits, int64_t maxSyms) {
  Value cntVec = c.zero;
  if (c.lanes >= 288 && lensVecs.size() == 1) {
    if (maxSyms <= 32) {
      for (int l = 1; l <= maxBits; ++l) {
        Value hit = c.selM(c.eqM(lensVecs[0], c.cI32(l)), c.one, c.zero);
        Value red = tspc::tile::ReduceOp::create(c.b, c.loc, c.i32Ty, c.b.getStringAttr("add"), hit);
        Value cnt = c.bcast0_16(c.add(red, c.shiftLanes(red, -16)));
        cntVec = c.selM(c.eqM(c.laneIds, c.cI32(l - 1)), cnt, cntVec);
      }
      return cntVec;
    }
    Value fOne = c.cF32(1.0f);
    for (int l = 1; l <= maxBits; ++l) {
      Value hitF = c.selM(c.eqM(lensVecs[0], c.cI32(l)), fOne, c.fZero);
      Value cnt = c.reduceSumAllToI32(hitF);
      cntVec = c.selM(c.eqM(c.laneIds, c.cI32(l - 1)), cnt, cntVec);
    }
    return cntVec;
  }
  for (int l = 1; l <= maxBits; ++l) {
    Value lc = c.cI32(l);
    Value sumI = c.zero;
    for (Value v : lensVecs) {
      Value hitM = c.eqM(v, lc);
      if (c.lanes > 16)
        hitM = c.andM(c.lt16Mask, hitM);
      Value red = tspc::tile::ReduceOp::create(
          c.b, c.loc, c.i32Ty, c.b.getStringAttr("add"), c.selM(hitM, c.one, c.zero));
      sumI = c.add(sumI, red);
    }
    Value cnt = c.bcast0_16(sumI);
    cntVec = c.selM(c.eqM(c.laneIds, c.cI32(l - 1)), cnt, cntVec);
  }
  return cntVec;
}

std::pair<Value, Value> decodeFixedHuffLitRev(ImgCtx &c, Value rev16Val) {
  Value r9 = c.shrSignedExact(rev16Val, 7);
  Value c256 = c.cI32(256), c48 = c.cI32(48), c88 = c.cI32(88);
  Value lt96 = c.ltM(r9, c.cI32(96));
  Value lt384 = c.ltM(r9, c.cI32(384));
  Value lt400 = c.ltM(r9, c.cI32(400));
  Value r9s2 = c.shrSignedExact(r9, 2), r9s1 = c.shrSignedExact(r9, 1);
  Value len = c.selM(lt96, c.cI32(7), c.selM(lt400, c.cI32(8), c.cI32(9)));
  Value sym = c.selM(lt96, c.add(r9s2, c256),
              c.selM(lt384, c.sub(r9s1, c48),
              c.selM(lt400, c.add(r9s1, c88), c.sub(r9, c256))));
  return {len, sym};
}

void packOutputByteMini(ImgCtx &c, PngDecodeState &s, int64_t t, Value outByte) {
  int bOff = int(t & 3);
  int64_t wIdx = (t >> 2) % c.lanes;
  Value term = bOff == 0 ? outByte : c.mul(outByte, c.cI32(1 << (bOff * 8)));
  s.curWord = bOff == 0 ? term : c.add(s.curWord, term);
  if (bOff == 3 || t + 1 == s.maxRawLen) {
    Value ins = c.selM(c.eqM(c.laneIds, c.cI32(int32_t(wIdx))), s.curWord, c.zero);
    s.curVec = (wIdx == 0) ? ins : c.add(s.curVec, ins);
    if (wIdx == c.lanes - 1 || t + 1 == s.maxRawLen) {
      s.rawPacked.push_back(s.curVec);
      s.curVec = c.zero;
    }
  }
}

void storeOutputByteRef(ImgCtx &c, PngDecodeState &s, int64_t t, Value outByte) {
  int64_t lIdx = t % c.lanes;
  Value ins = c.shiftLanes(c.selM(c.lane0Mask, outByte, c.zero), lIdx);
  s.curVec = (lIdx == 0) ? ins : c.add(s.curVec, ins);
  if (lIdx == c.lanes - 1 || t + 1 == s.maxRawLen) {
    s.rawVecs.push_back(s.curVec);
    s.curVec = c.zero;
  }
}

} // namespace

Value decodeFixedLitSymFromIdx(ImgCtx &c, Value symIdx) {
  return c.selM(c.ltM(symIdx, c.cI32(24)), c.add(symIdx, c.cI32(256)),
         c.selM(c.ltM(symIdx, c.cI32(168)), c.sub(symIdx, c.cI32(24)),
         c.selM(c.ltM(symIdx, c.cI32(176)), c.add(symIdx, c.cI32(112)),
                c.sub(symIdx, c.cI32(32)))));
}

PngDecodeState initPngDecoder(ImgCtx &c, const DeviceTensor &input, ArrayRef<Value> inHalfs,
                              int64_t outH, int64_t outW) {
  PngDecodeState s;
  int64_t L = input.capacity;
  s.grayRawLen = outH * (1 + outW);
  s.rgbRawLen = outH * (1 + 3 * outW);
  s.maxRawLen = s.rgbRawLen;

  s.lenBaseVecs = buildPackedTableVecs16(c, ArrayRef<int32_t>(kLenBase, 29));
  s.lenExVecs = buildPackedTableVecs16(c, ArrayRef<int32_t>(kLenExtra, 29));
  {
    SmallVector<int32_t> fdb(32, 0), fdx(32, 0);
    for (int i = 0; i < 30; ++i) {
      fdb[i] = kDistBase[i];
      fdx[i] = kDistExtra[i];
    }
    auto fb = buildPackedTableVecs16(c, fdb);
    auto fx = buildPackedTableVecs16(c, fdx);
    s.fixDistBase0 = fb[0];
    s.fixDistBase1 = fb[1];
    s.fixDistEx0 = fx[0];
    s.fixDistEx1 = fx[1];
  }
  s.fixLitHuff = CanonHuff16::fromStaticCounts(c, {0, 0, 0, 0, 0, 0, 24, 152, 112, 0, 0, 0, 0, 0, 0, 0});
  s.fixDistHuff = CanonHuff16::fromStaticCounts(c, {0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});

  auto rb = [&](int64_t idx) { return c.rb16(input.low, idx); };
  constexpr uint8_t kSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  Value sigOkM = c.trueM;
  for (int i = 0; i < 8; ++i)
    sigOkM = c.andM(sigOkM, c.eqM(rb(i), c.cI32(kSig[i])));

  Value ihdrLen = c.assembleBe32(rb(8), rb(9), rb(10), rb(11));
  Value ihdrType = c.assembleBe32(rb(12), rb(13), rb(14), rb(15));
  Value ihdrW = c.assembleBe32(rb(16), rb(17), rb(18), rb(19));
  Value ihdrH = c.assembleBe32(rb(20), rb(21), rb(22), rb(23));
  Value bd = rb(24), ct = rb(25), comp = rb(26), filt = rb(27), inter = rb(28);
  Value isGrayM = c.eqM(ct, c.zero);
  Value ihdrOkM = c.andM(c.eqM(ihdrLen, c.cI32(13)),
                  c.andM(c.eqM(ihdrType, c.cI32(0x49484452)),
                  c.andM(c.eqM(ihdrW, c.cI32(int32_t(outW))),
                  c.andM(c.eqM(ihdrH, c.cI32(int32_t(outH))),
                  c.andM(c.eqM(bd, c.cI32(8)),
                  c.andM(c.orM(isGrayM, c.eqM(ct, c.cI32(2))),
                  c.andM(c.eqM(comp, c.zero),
                  c.andM(c.eqM(filt, c.zero), c.eqM(inter, c.zero)))))))));

  // Chunk scanner starting after IHDR using 1 window fetch per chunk step.
  Value pos = c.cI32(33);
  Value seenIdatM = c.falseM, seenAfterIdatM = c.falseM, seenIendM = c.falseM, chunkErrM = c.falseM;
  Value idatStart = c.zero, idatTotalLen = c.zero, numIdats = c.zero;
  Value idatCuts[3] = {c.zero, c.zero, c.zero};

  for (int step = 0; step < 10; ++step) {
    Value canReadM = c.andM(sigOkM, c.andM(ihdrOkM, c.andM(c.notM(seenIendM), c.notM(chunkErrM))));
    Value hasHdrM = c.leM(pos, c.cI32(int32_t(L - 12)));
    Value safePos = c.selM(c.andM(canReadM, hasHdrM), pos, c.zero);

    auto w = c.readWindowBytes(inHalfs, safePos, 8);
    Value cLen = c.assembleBe32(w[0], w[1], w[2], w[3]);
    Value cType = c.assembleBe32(w[4], w[5], w[6], w[7]);
    Value spanOkM = c.andM(c.geM(cLen, c.zero), c.leM(cLen, c.sub(c.cI32(int32_t(L - 12)), safePos)));
    chunkErrM = c.orM(chunkErrM, c.andM(canReadM, c.notM(c.andM(hasHdrM, spanOkM))));

    Value actM = c.andM(canReadM, c.andM(hasHdrM, spanOkM));
    Value isIdatM = c.andM(actM, c.eqM(cType, c.cI32(0x49444154)));
    Value isIendM = c.andM(actM, c.eqM(cType, c.cI32(0x49454E44)));
    Value nonIdatAfterM = c.andM(actM, c.andM(c.notM(isIdatM), c.notM(isIendM)));

    chunkErrM = c.orM(chunkErrM, c.andM(isIdatM, seenAfterIdatM));
    chunkErrM = c.orM(chunkErrM, c.andM(isIdatM, c.geM(numIdats, c.cI32(4))));
    chunkErrM = c.orM(chunkErrM, c.andM(isIendM, c.neM(cLen, c.zero)));

    seenAfterIdatM = c.orM(seenAfterIdatM, c.andM(nonIdatAfterM, seenIdatM));
    idatStart = c.selM(c.andM(isIdatM, c.eqM(numIdats, c.zero)), c.add(safePos, c.cI32(8)), idatStart);
    idatCuts[0] = c.selM(c.andM(isIdatM, c.eqM(numIdats, c.one)), idatTotalLen, idatCuts[0]);
    idatCuts[1] = c.selM(c.andM(isIdatM, c.eqM(numIdats, c.cI32(2))), idatTotalLen, idatCuts[1]);
    idatCuts[2] = c.selM(c.andM(isIdatM, c.eqM(numIdats, c.cI32(3))), idatTotalLen, idatCuts[2]);
    idatTotalLen = c.selM(isIdatM, c.add(idatTotalLen, cLen), idatTotalLen);
    numIdats = c.selM(isIdatM, c.add(numIdats, c.one), numIdats);
    seenIdatM = c.orM(seenIdatM, isIdatM);
    seenIendM = c.orM(seenIendM, isIendM);
    pos = c.selM(actM, c.add(safePos, c.add(c.cI32(12), cLen)), pos);
  }

  int64_t maxZ = std::max<int64_t>(8, L - 57);
  Value chunkOkM = c.andM(sigOkM, c.andM(ihdrOkM, c.andM(seenIdatM, c.andM(seenIendM, c.notM(chunkErrM)))));
  Value zLenOkM = c.andM(c.geM(idatTotalLen, c.cI32(6)), c.leM(idatTotalLen, c.cI32(int32_t(maxZ))));
  chunkOkM = c.andM(chunkOkM, zLenOkM);

  Value safeIdatStart = c.minI32(c.maxI32(c.selM(chunkOkM, idatStart, c.zero), c.zero),
                                 c.cI32(int32_t(std::max<int64_t>(0, L - 1))));
  int64_t zbufRawLen = std::min<int64_t>(L, maxZ + 36);
  auto zbuf = c.barrelShiftBytes(input.low, L, zbufRawLen, c.bcastAll(safeIdatStart),
                                 std::max<int64_t>(0, L - 1));

  // Splice up to 3 subsequent IDAT boundaries cleanly in-place.
  for (int cut = 0; cut < 3; ++cut) {
    Value hasCutM = c.bcastAllM(c.ltM(c.cI32(cut + 1), numIdats));
    Value cutOff = c.bcastAll(idatCuts[cut]);
    for (size_t v = 0; v < zbuf.size(); ++v) {
      Value idV = c.add(c.cI32Fresh(int32_t(v * c.lanes)), c.laneIds);
      Value lo = c.shiftLanes(zbuf[v], -12);
      Value hi = (v + 1 < zbuf.size()) ? c.shiftLanes(zbuf[v + 1], c.lanes - 12) : c.zero;
      Value afterCut = c.selM(c.ltM(idV, cutOff), zbuf[v], c.add(lo, hi));
      zbuf[v] = c.selM(hasCutM, afterCut, zbuf[v]);
    }
  }
  zbuf.resize(std::max<int64_t>(1, (maxZ + c.lanes - 1) / c.lanes), c.zero);

  // Zlib header, then extract DEFLATE bitstream from zbuf[2..] in-place.
  Value cmf = c.rb16(zbuf, 0), flg = c.rb16(zbuf, 1);
  Value cmfFlg = c.assembleBe16(cmf, flg);
  auto divRes = c.words.divide(cmfFlg, c.cI32(31), c.b.getIntegerType(32), /*remainder=*/true, /*fmod=*/false);
  Value zHdrOkM = c.andM(c.eqM(c.band(cmf, 15), c.cI32(8)),
                  c.andM(c.leM(c.shrSignedExact(cmf, 4), c.cI32(7)),
                  c.andM(c.eqM(c.band(flg, 32), c.zero), c.eqM(divRes.low, c.zero))));

  int64_t dLen = std::max<int64_t>(4, maxZ - 2);
  int64_t dVecs = std::max<int64_t>(1, (dLen + c.lanes - 1) / c.lanes);
  int64_t zSize = int64_t(zbuf.size());
  for (int64_t v = 0; v < dVecs; ++v) {
    Value lo = v < zSize ? c.shiftLanes(zbuf[v], -2) : c.zero;
    Value hi = v + 1 < zSize ? c.shiftLanes(zbuf[v + 1], c.lanes - 2) : c.zero;
    zbuf[v] = c.add(lo, hi);
  }
  zbuf.resize(dVecs, c.zero);
  s.streamHalfs = c.packHalfsStream(zbuf, dLen);

  // Adler-32 sits at idatTotalLen - 4 in zbuf, which is idatTotalLen - 6 in streamHalfs.
  Value safeAdlerOff = c.selM(chunkOkM, c.sub(idatTotalLen, c.cI32(6)), c.zero);
  auto ad = c.readWindowBytes(s.streamHalfs, safeAdlerOff, 4);
  s.expectedAdlerHi = c.assembleBe16(ad[0], ad[1]);
  s.expectedAdlerLo = c.assembleBe16(ad[2], ad[3]);
  s.streamTotalBits = c.mul(c.sub(idatTotalLen, c.cI32(6)), c.cI32(8));

  s.hdrOk = c.andM(chunkOkM, zHdrOkM);
  s.isGray = isGrayM;
  s.activeRawLen = c.selM(isGrayM, c.cI32(int32_t(s.grayRawLen)), c.cI32(int32_t(s.rgbRawLen)));
  Value badM = c.notM(s.hdrOk);

  // Parse Block 0 DEFLATE header (0=Stored, 1=Fixed, 2=Dynamic) via superlane-0 bitPos/cur.
  ImgCtx::StreamWindow win{};
  c.refreshStreamWindow(s.streamHalfs, c.zero, win);
  Value cur0 = c.loadAligned64(win, c.zero);
  Value w0First = c.bcast0_16(cur0);
  Value bfinal0M = c.neM(c.band(w0First, 1), c.zero);
  Value btype0 = c.band(c.shrSignedExact(w0First, 1), 3);
  s.isFinal = bfinal0M;
  s.blockType = btype0;
  badM = c.orM(badM, c.eqM(btype0, c.cI32(3)));

  // Candidate A: Stored (BTYPE == 0)
  Value len0 = c.add(c.shrSignedExact(w0First, 8),
                     c.mul(c.band(c.bcast0_16(c.shiftLanes(cur0, -1)), 255), c.cI32(256)));
  Value nlen0 = c.add(c.shrSignedExact(c.bcast0_16(c.shiftLanes(cur0, -1)), 8),
                      c.mul(c.band(c.bcast0_16(c.shiftLanes(cur0, -2)), 255), c.cI32(256)));
  Value storedBadM = c.andM(c.eqM(btype0, c.zero), c.neM(c.add(len0, nlen0), c.cI32(65535)));

  // Candidate C: Dynamic (BTYPE == 2)
  Value isDynM = c.andM(s.hdrOk, c.eqM(btype0, c.cI32(2)));
  Value curD = c.shiftLimbsRightConst(cur0, 3);
  Value hdr14 = c.bcast0_16(curD);
  Value hlit = c.add(c.band(hdr14, 31), c.cI32(257));
  Value hdist = c.add(c.band(c.shrSignedExact(hdr14, 5), 31), c.one);
  Value hclen = c.add(c.band(c.shrSignedExact(hdr14, 10), 15), c.cI32(4));
  Value bitPosD = c.cI32(17);
  Value dynBadM = c.andM(isDynM, c.orM(c.gtM(hlit, c.cI32(286)), c.gtM(hdist, c.cI32(32))));

  SmallVector<Value, 0> clLens(19, c.zero);
  for (int k = 0; k < 19; ++k) {
    if (k == 0) {
      c.refreshStreamWindow(s.streamHalfs, bitPosD, win);
      curD = c.loadAligned64(win, bitPosD);
    }
    Value actKM = c.andM(isDynM, c.ltM(c.cI32(k), hclen));
    clLens[kClOrder[k]] = c.selM(actKM, c.band(c.bcast0_16(curD), 7), c.zero);
    Value cK = c.selM(actKM, c.cI32(3), c.zero);
    bitPosD = c.add(bitPosD, cK);
    curD = c.shiftLimbsRight(curD, cK);
  }
  Value clCntVec = c.zero;
  for (int l = 1; l <= 7; ++l) {
    Value sum = c.zero;
    Value lc = c.cI32(l);
    for (int j = 0; j < 19; ++j)
      sum = c.add(sum, c.predI32(c.eqM(clLens[j], lc)));
    clCntVec = c.selM(c.eqM(c.laneIds, c.cI32(l - 1)), sum, clCntVec);
  }
  auto [clHuff, clTotalSyms, clFirstSymVec, clOverM] = CanonHuff16::buildFromCounts(c, clCntVec);
  (void)clTotalSyms;
  dynBadM = c.orM(dynBadM, c.andM(isDynM, clOverM));

  // Unpacked 2 x 16-lane superlane-0 CL symbol table (`19` entries).
  SmallVector<Value, 0> clSymTbl(2, c.zero);
  {
    Value nextSym = clFirstSymVec;
    for (int64_t sym = 0; sym < 19; ++sym) {
      Value l = clLens[sym];
      Value hasLen = c.gtM(l, c.zero);
      Value lane = c.selM(hasLen, c.sub(l, c.one), c.zero);
      Value slot = c.extract16(nextSym, lane);
      nextSym = c.add(nextSym, c.selM(c.andM(hasLen, c.eqM(c.laneIds, lane)), c.one, c.zero));
      Value inHiM = c.geM(slot, c.cI32(16));
      Value lMask = c.andM(hasLen, c.eqM(c.laneIds, c.band(slot, 15)));
      clSymTbl[0] = c.selM(c.andM(c.notM(inHiM), lMask), c.cI32(int32_t(sym)), clSymTbl[0]);
      clSymTbl[1] = c.selM(c.andM(inHiM, lMask), c.cI32(int32_t(sym)), clSymTbl[1]);
    }
  }

  int64_t nAllVecs = (318 + c.lanes - 1) / c.lanes;
  SmallVector<Value, 0> allLens(nAllVecs, c.zero), allIdx(nAllVecs);
  for (int64_t v = 0; v < nAllVecs; ++v)
    allIdx[v] = c.add(c.cI32(int32_t(v * c.lanes)), c.laneIds);

  Value totalCodes = c.add(hlit, hdist);
  Value ci = c.zero, prevLen = c.zero;
  for (int step = 0; step < 318; ++step) {
    if (step % 12 == 0) {
      c.refreshStreamWindow(s.streamHalfs, bitPosD, win);
      curD = c.loadAligned64(win, bitPosD);
    }
    Value actM = c.andM(isDynM, c.andM(c.notM(dynBadM), c.ltM(ci, totalCodes)));
    auto [cLen, cSymIdx] = clHuff.decode(c, c.rev16(c.bcast0_16(curD)));
    Value clTblVec = c.selM(c.ltM(cSymIdx, c.cI32(16)), clSymTbl[0], clSymTbl[1]);
    Value clSym = c.extract16(clTblVec, c.band(cSymIdx, 15));
    dynBadM = c.orM(dynBadM, c.andM(actM, c.eqM(cLen, c.zero)));
    Value cCons = c.selM(actM, cLen, c.zero);

    Value isSpecialM = c.andM(actM, c.geM(clSym, c.cI32(16)));
    Value is16M = c.eqM(clSym, c.cI32(16));
    Value is17M = c.eqM(clSym, c.cI32(17));
    dynBadM = c.orM(dynBadM, c.andM(isSpecialM, c.andM(is16M, c.eqM(ci, c.zero))));
    Value exBits = c.selM(is16M, c.cI32(2), c.selM(is17M, c.cI32(3), c.cI32(7)));
    Value exCons = c.selM(isSpecialM, exBits, c.zero);
    // All `cLen <= 7` and `exCons <= 7` bits (`<= 14` total) fit inside limb 0 of `curD`.
    Value wD0 = c.bcast0_16(curD);
    Value afterC = c.highHalfU(c.mul(wD0, c.pow2Inv16Lookup(cCons)));
    Value exVal = c.band(afterC, c.sub(c.pow2Lookup(exCons), c.one));
    Value totCons = c.add(cCons, exCons);
    bitPosD = c.add(bitPosD, totCons);
    curD = c.shiftLimbsRight(curD, totCons);

    Value repSpec = c.selM(is16M, c.add(exVal, c.cI32(3)),
                    c.selM(is17M, c.add(exVal, c.cI32(3)), c.add(exVal, c.cI32(11))));
    Value rep = c.selM(isSpecialM, repSpec, c.one);
    Value val = c.selM(isSpecialM, c.selM(is16M, prevLen, c.zero), clSym);
    Value rawEnd = c.add(ci, rep);
    dynBadM = c.orM(dynBadM, c.andM(actM, c.gtM(rawEnd, totalCodes)));
    Value safeEnd = c.selM(actM, c.minI32(rawEnd, totalCodes), ci);

    if (nAllVecs == 1) {
      Value ciAll = c.bcastAll(ci);
      Value endAll = c.bcastAll(safeEnd);
      Value valAll = c.bcastAll(val);
      allLens[0] = c.selM(c.andM(c.geM(allIdx[0], ciAll), c.ltM(allIdx[0], endAll)), valAll, allLens[0]);
    } else {
      for (int64_t v = step / c.lanes; v < nAllVecs; ++v) {
        Value inSpanM = c.andM(c.geM(allIdx[v], ci), c.ltM(allIdx[v], safeEnd));
        allLens[v] = c.selM(inSpanM, val, allLens[v]);
      }
    }
    prevLen = c.selM(actM, val, prevLen);
    ci = safeEnd;
  }
  dynBadM = c.orM(dynBadM, c.andM(isDynM, c.neM(ci, totalCodes)));

  SmallVector<Value, 0> litLens, distLens;
  if (nAllVecs == 1) {
    litLens.push_back(c.selM(c.ltM(allIdx[0], c.bcastAll(hlit)), allLens[0], c.zero));
    distLens = c.barrelShiftBytes(allLens, 318, 32, c.bcastAll(c.minI32(hlit, c.cI32(286))), 286);
    distLens[0] = c.selM(c.ltM(allIdx[0], c.bcastAll(hdist)), distLens[0], c.zero);
  } else {
    litLens.assign(18, c.zero);
    for (int v = 0; v < 18; ++v)
      litLens[v] = c.selM(c.ltM(allIdx[v], hlit), allLens[v], c.zero);
    distLens = barrelShift16(c, allLens, 32, c.minI32(hlit, c.cI32(286)), 286);
    for (size_t v = 0; v < distLens.size(); ++v) {
      Value idxV = c.add(c.cI32(int32_t(v * 16)), c.laneIds);
      distLens[v] = c.selM(c.ltM(idxV, hdist), distLens[v], c.zero);
    }
  }

  Value litCntVec = countLengthsVec(c, litLens, 15, 286);
  auto [dynLitHuff, litTot, litFirstVec, litOverM] = CanonHuff16::buildFromCounts(c, litCntVec);
  (void)litTot;
  Value lit256 = (c.lanes >= 288) ? c.rb16(litLens, 256) : c.rb16_s0(litLens, 256);
  dynBadM = c.orM(dynBadM, c.andM(isDynM, c.orM(litOverM, c.eqM(lit256, c.zero))));
  s.dynLitSymTbl = buildDynamicSymTable(c, litLens, 286, litFirstVec, 144);

  Value distCntVec = countLengthsVec(c, distLens, 15, 32);
  auto [dynDistHuff, distTot, distFirstVec, distOverM] = CanonHuff16::buildFromCounts(c, distCntVec);
  (void)distTot;
  dynBadM = c.orM(dynBadM, c.andM(isDynM, distOverM));

  // Build direct-indexed distance base/extra tables in superlane 0 (zero dynDistSymTbl).
  Value dynDistBase0 = c.zero, dynDistBase1 = c.zero, dynDistEx0 = c.zero, dynDistEx1 = c.zero;
  {
    Value nextSym = distFirstVec;
    for (int64_t sym = 0; sym < 32; ++sym) {
      Value l = (c.lanes >= 288) ? c.rb16(distLens, sym) : c.rb16_s0(distLens, sym);
      Value hasLen = c.gtM(l, c.zero);
      Value lane = c.selM(hasLen, c.sub(l, c.one), c.zero);
      Value slot = c.extract16(nextSym, lane);
      nextSym = c.add(nextSym, c.selM(c.andM(hasLen, c.eqM(c.laneIds, lane)), c.one, c.zero));
      Value inHiM = c.geM(slot, c.cI32(16));
      Value lMask = c.andM(hasLen, c.eqM(c.laneIds, c.band(slot, 15)));
      int32_t bVal = (sym < 30) ? kDistBase[sym] : 0;
      int32_t eVal = (sym < 30) ? kDistExtra[sym] : 0;
      Value loM = c.andM(c.notM(inHiM), lMask);
      Value hiM = c.andM(inHiM, lMask);
      dynDistBase0 = c.selM(loM, c.cI32(bVal), dynDistBase0);
      dynDistBase1 = c.selM(hiM, c.cI32(bVal), dynDistBase1);
      dynDistEx0 = c.selM(loM, c.cI32(eVal), dynDistEx0);
      dynDistEx1 = c.selM(hiM, c.cI32(eVal), dynDistEx1);
    }
  }

  s.curLitHuff = CanonHuff16::select(c, isDynM, dynLitHuff, s.fixLitHuff);
  s.curDistHuff = CanonHuff16::select(c, isDynM, dynDistHuff, s.fixDistHuff);
  s.curDistBase0 = c.selM(isDynM, dynDistBase0, s.fixDistBase0);
  s.curDistBase1 = c.selM(isDynM, dynDistBase1, s.fixDistBase1);
  s.curDistEx0 = c.selM(isDynM, dynDistEx0, s.fixDistEx0);
  s.curDistEx1 = c.selM(isDynM, dynDistEx1, s.fixDistEx1);

  Value isStoredM = c.eqM(btype0, c.zero);
  s.bad = c.orM(badM, c.orM(storedBadM, dynBadM));
  s.initBitPos = c.selM(isStoredM, c.cI32(40), c.selM(isDynM, bitPosD, c.cI32(3)));
  s.storedRem = c.selM(isStoredM, len0, c.zero);
  s.useDynM = isDynM;

  s.matchRem = c.zero;
  s.matchDist = c.one;
  s.s1 = c.one;
  s.s2 = c.zero;
  s.endedCleanly = c.falseM;
  s.prev1 = s.prev2 = s.prev3 = c.zero;
  s.curWord = c.zero;
  s.curVec = c.zero;

  if (c.lanes >= 256) {
    int64_t nRawVecs = std::max<int64_t>(1, (s.maxRawLen + c.lanes - 1) / c.lanes);
    s.rawIdVecsF.resize(nRawVecs);
    for (int64_t v = 0; v < nRawVecs; ++v) {
      Value idVec = c.add(c.cI32(int32_t(v * c.lanes)), c.laneIds);
      s.rawIdVecsF[v] = arith::SIToFPOp::create(c.b, c.loc, c.f32Ty, idVec);
    }
  }
  return s;
}

void handlePngBlockHdr(ImgCtx &c, PngDecodeState &s, Value &cur, Value &bitPos, Value liveTM,
                       Value doingHuffM, Value &primaryLen, Value &primarySym) {
  Value storedExhM = c.andM(liveTM, c.andM(c.eqM(s.blockType, c.zero), c.eqM(s.storedRem, c.zero)));
  s.bad = c.orM(s.bad, c.andM(doingHuffM, c.eqM(primaryLen, c.zero)));
  Value midEobM = c.andM(doingHuffM, c.eqM(primarySym, c.cI32(256)));
  Value needHdrM = c.orM(storedExhM, midEobM);

  Value cur0 = c.bcast0_16(cur);
  Value cur1 = c.bcast0_16(c.shiftLanes(cur, -1));
  Value hdr3 = c.band(cur0, 7);
  Value nfM = c.neM(c.band(hdr3, 1), c.zero);
  Value bt1M = c.neM(c.band(hdr3, 2), c.zero);
  Value btBadM = c.neM(c.band(hdr3, 4), c.zero);
  s.bad = c.orM(s.bad, c.andM(needHdrM, c.orM(s.isFinal, btBadM)));

  Value goStoredM = c.andM(needHdrM, c.andM(c.notM(btBadM), c.notM(bt1M)));
  Value goFixedM = c.andM(needHdrM, c.andM(c.notM(btBadM), bt1M));

  Value curHdr0 = c.add(c.shrSignedExact(cur0, 3), c.mul(c.band(cur1, 7), c.cI32(8192)));
  auto [newLen, newSym] = decodeFixedHuffLitRev(c, c.rev16(curHdr0));
  s.bad = c.orM(s.bad, c.andM(goFixedM, c.eqM(newSym, c.cI32(256))));

  Value skip = c.band(c.sub(c.cI32(8), c.band(c.add(bitPos, c.cI32(3)), 7)), 7);
  Value shAmtTotal = c.selM(goStoredM, c.add(c.cI32(3), skip),
                            c.selM(goFixedM, c.add(c.cI32(3), newLen), c.zero));
  Value curShifted = c.shiftLimbsRight(cur, shAmtTotal);

  Value sLen = c.bcast0_16(curShifted);
  Value sNlen = c.bcast0_16(c.shiftLanes(curShifted, -1));
  s.bad = c.orM(s.bad, c.andM(goStoredM, c.orM(c.neM(c.add(sLen, sNlen), c.cI32(65535)), c.eqM(sLen, c.zero))));
  Value curStored = c.shiftLanes(curShifted, -2);
  Value storedCons = c.add(c.cI32(35), skip);
  Value fixedCons = c.add(c.cI32(3), newLen);

  s.isFinal = c.selM(needHdrM, nfM, s.isFinal);
  s.blockType = c.selM(needHdrM, c.selM(bt1M, c.one, c.zero), s.blockType);
  s.useDynM = c.selM(needHdrM, c.falseM, s.useDynM);
  s.storedRem = c.selM(goStoredM, sLen, s.storedRem);
  s.curLitHuff = CanonHuff16::select(c, goFixedM, s.fixLitHuff, s.curLitHuff);
  s.curDistHuff = CanonHuff16::select(c, goFixedM, s.fixDistHuff, s.curDistHuff);
  s.curDistBase0 = c.selM(goFixedM, s.fixDistBase0, s.curDistBase0);
  s.curDistBase1 = c.selM(goFixedM, s.fixDistBase1, s.curDistBase1);
  s.curDistEx0 = c.selM(goFixedM, s.fixDistEx0, s.curDistEx0);
  s.curDistEx1 = c.selM(goFixedM, s.fixDistEx1, s.curDistEx1);

  Value cons = c.selM(goStoredM, storedCons, c.selM(goFixedM, fixedCons, c.zero));
  bitPos = c.add(bitPos, cons);
  cur = c.selM(goStoredM, curStored, c.selM(goFixedM, curShifted, cur));
  primaryLen = c.selM(goFixedM, newLen, primaryLen);
  primarySym = c.selM(goFixedM, newSym, primarySym);
}

std::pair<Value, Value> pngLenExtraSpec(ImgCtx &c, PngDecodeState &s, Value doingHuffM, Value litSym) {
  Value inRangeM = c.gtM(litSym, c.cI32(256));
  Value lIdx = c.minI32(c.maxI32(c.sub(litSym, c.cI32(257)), c.zero), c.cI32(28));
  Value hiM = c.geM(lIdx, c.cI32(16));
  Value lane = c.band(lIdx, 15);
  Value lenBase = c.extract16(c.selM(hiM, s.lenBaseVecs[1], s.lenBaseVecs[0]), lane);
  Value lenEx = c.extract16(c.selM(hiM, s.lenExVecs[1], s.lenExVecs[0]), lane);
  Value wantM = c.andM(doingHuffM, c.andM(inRangeM, c.leM(litSym, c.cI32(285))));
  s.bad = c.orM(s.bad, c.andM(doingHuffM, c.gtM(litSym, c.cI32(285))));
  return {c.selM(wantM, lenEx, c.zero), lenBase};
}

Value consumePngByte(ImgCtx &c, PngDecodeState &s, Value cur0, Value cur1, Value cur2, Value liveTM,
                     int64_t t, Value primarySym, Value exCons, Value rawExtra, Value lenBase) {
  Value isStoredM = c.andM(liveTM, c.eqM(s.blockType, c.zero));
  Value isHuffNewM = c.andM(liveTM, c.andM(c.neM(s.blockType, c.zero), c.eqM(s.matchRem, c.zero)));
  Value isLitM = c.andM(isHuffNewM, c.ltM(primarySym, c.cI32(256)));
  Value isMatchStartM = c.andM(isHuffNewM, c.gtM(primarySym, c.cI32(256)));

  Value storedByte = c.band(cur0, 255);
  s.storedRem = c.selM(isStoredM, c.sub(s.storedRem, c.one), s.storedRem);

  // Match start distance decode + validation using (cur0, cur1, cur2) + exCons (0..5).
  Value matchLen = c.add(lenBase, rawExtra);
  Value sEx = c.pow2Inv16Lookup(exCons);
  Value afterEx0 = c.add(c.highHalfU(c.mul(cur0, sEx)), c.band(c.mul(cur1, sEx), 0xffff));
  auto [dLen, dSymIdx] = s.curDistHuff.decode(c, c.rev16(afterEx0));
  Value hiD = c.geM(dSymIdx, c.cI32(16));
  Value laneD = c.band(dSymIdx, 15);
  Value distBase = c.extract16(c.selM(hiD, s.curDistBase1, s.curDistBase0), laneD);
  Value distEx = c.extract16(c.selM(hiD, s.curDistEx1, s.curDistEx0), laneD);
  s.bad = c.orM(s.bad, c.andM(isMatchStartM, c.orM(c.eqM(dLen, c.zero), c.eqM(distBase, c.zero))));

  Value kDist = c.add(exCons, dLen);
  Value ge16M = c.geM(kDist, c.cI32(16));
  Value wA = c.selM(ge16M, cur1, cur0);
  Value wB = c.selM(ge16M, cur2, cur1);
  Value sK = c.pow2Inv16Lookup(c.band(kDist, 15));
  Value afterDist = c.add(c.highHalfU(c.mul(wA, sK)), c.band(c.mul(wB, sK), 0xffff));
  Value distExVal = c.band(afterDist, c.sub(c.pow2Lookup(distEx), c.one));

  Value endCons = c.selM(isStoredM, c.cI32(8), c.selM(isMatchStartM, c.add(dLen, distEx), c.zero));

  Value dist = c.add(distBase, distExVal);
  Value tVec = c.cI32Fresh(int32_t(t));
  Value distBadM = c.orM(c.leM(dist, c.zero),
                         c.orM(c.gtM(dist, tVec),
                               c.gtM(c.add(tVec, matchLen), s.activeRawLen)));
  s.bad = c.orM(s.bad, c.andM(isMatchStartM, distBadM));
  Value safeDist = c.selM(distBadM, c.one, dist);
  s.matchDist = c.selM(isMatchStartM, safeDist, s.matchDist);
  s.matchRem = c.selM(isMatchStartM, matchLen, s.matchRem);

  // Emit outByte.
  Value copyingM = c.andM(liveTM, c.gtM(s.matchRem, c.zero));
  Value backByte = c.zero;
  if (t > 0) {
    Value safeBack = c.minI32(c.maxI32(c.sub(tVec, s.matchDist), c.zero), c.cI32Fresh(int32_t(t - 1)));
    if (c.lanes >= 256) {
      SmallVector<Value, 0> snap = s.rawVecs;
      if ((t % c.lanes) != 0)
        snap.push_back(s.curVec);
      Value sbF = c.bcastAllF32(safeBack);
      Value hit = c.zero;
      for (size_t v = 0; v < snap.size(); ++v)
        hit = c.selM(arith::CmpFOp::create(c.b, c.loc, arith::CmpFPredicate::OEQ, s.rawIdVecsF[v], sbF),
                     snap[v], hit);
      backByte = c.reduceSumAllToI32(arith::SIToFPOp::create(c.b, c.loc, c.f32Ty, hit));
    } else {
      Value bLong = c.zero;
      if (t >= 4) {
        SmallVector<Value, 0> snap = s.rawPacked;
        if (((t >> 2) % c.lanes) != 0)
          snap.push_back(s.curVec);
        bLong = c.readPackedByte(snap, safeBack);
      }
      backByte = c.selM(c.eqM(s.matchDist, c.one), s.prev1,
                 c.selM(c.eqM(s.matchDist, c.cI32(2)), s.prev2,
                 c.selM(c.eqM(s.matchDist, c.cI32(3)), s.prev3, bLong)));
    }
  }
  s.matchRem = c.selM(copyingM, c.sub(s.matchRem, c.one), s.matchRem);

  Value outByte = c.selM(copyingM, backByte, c.selM(isStoredM, storedByte, c.selM(isLitM, primarySym, c.zero)));
  if (c.lanes < 256) {
    s.prev3 = c.selM(liveTM, s.prev2, s.prev3);
    s.prev2 = c.selM(liveTM, s.prev1, s.prev2);
    s.prev1 = c.selM(liveTM, outByte, s.prev1);
  }

  Value c65521 = c.cI32(65521);
  Value s1Raw = c.add(s.s1, outByte);
  Value s1Next = c.selM(c.ltM(s1Raw, c65521), s1Raw, c.sub(s1Raw, c65521));
  Value s2Raw = c.add(s.s2, s1Next);
  Value s2Next = c.selM(c.ltM(s2Raw, c65521), s2Raw, c.sub(s2Raw, c65521));
  s.s1 = c.selM(liveTM, s1Next, s.s1);
  s.s2 = c.selM(liveTM, s2Next, s.s2);

  if (c.lanes >= 256)
    storeOutputByteRef(c, s, t, outByte);
  else
    packOutputByteMini(c, s, t, outByte);

  return endCons;
}

void checkPngEndOfStream(ImgCtx &c, PngDecodeState &s, Value cur, Value bitPos, Value activeThisEndM) {
  Value isStoredM = c.eqM(s.blockType, c.zero);
  Value huffEndM = c.andM(activeThisEndM, c.notM(isStoredM));
  Value rev = c.rev16(c.bcast0_16(cur));
  auto [eLen, eSymIdx] = s.curLitHuff.decode(c, rev);
  Value dynSym = c.readSym(s.dynLitSymTbl, eSymIdx);
  Value fixSym = decodeFixedLitSymFromIdx(c, eSymIdx);
  Value eSym = c.selM(s.useDynM, dynSym, fixSym);

  Value eobOkM = c.andM(c.gtM(eLen, c.zero), c.eqM(eSym, c.cI32(256)));
  Value endBitPos = c.add(bitPos, c.selM(huffEndM, eLen, c.zero));

  Value blockEndOkM = c.selM(isStoredM, c.eqM(s.storedRem, c.zero), eobOkM);
  Value noOverReadM = c.leM(endBitPos, s.streamTotalBits);
  Value adlerOkM = c.andM(c.eqM(s.s2, s.expectedAdlerHi), c.eqM(s.s1, s.expectedAdlerLo));
  Value cleanM = c.andM(c.andM(s.isFinal, c.eqM(s.matchRem, c.zero)),
                        c.andM(blockEndOkM, c.andM(noOverReadM, adlerOkM)));
  s.endedCleanly = c.selM(activeThisEndM, cleanM, s.endedCleanly);
}

PlanarRgb finalizePngPixels(ImgCtx &c, PngDecodeState &s, int64_t outH, int64_t outW) {
  int64_t cachedRgbWv = -1, cachedGrayWv = -1;
  std::array<Value, 4> cachedRgbQ{}, cachedGrayQ{};
  auto rawByte0 = [&](int64_t byteIdx, bool isGray) -> Value {
    if (c.lanes >= 256)
      return c.rb0(s.rawVecs, byteIdx);
    int64_t wIdx = byteIdx >> 2;
    int64_t wv = wIdx / c.lanes;
    int64_t wLane = wIdx % c.lanes;
    int64_t q = byteIdx & 3;
    int64_t &cachedWv = isGray ? cachedGrayWv : cachedRgbWv;
    std::array<Value, 4> &cacheQ = isGray ? cachedGrayQ : cachedRgbQ;
    if (cachedWv != wv) {
      Value w = s.rawPacked[wv];
      Value lo16 = c.band(w, 0xffff);
      Value hi16 = c.highHalfU(w);
      cacheQ[0] = c.band(lo16, 0xff);
      cacheQ[1] = c.shrSignedExact(lo16, 8);
      cacheQ[2] = c.band(hi16, 0xff);
      cacheQ[3] = c.shrSignedExact(hi16, 8);
      cachedWv = wv;
    }
    return c.shiftLanes(cacheQ[q], -wLane);
  };

  int64_t nPix = outH * outW;
  int64_t outVecs = (nPix + c.lanes - 1) / c.lanes;
  PlanarRgb out;
  out.r.reserve(outVecs);
  out.g.reserve(outVecs);
  out.b.reserve(outVecs);

  SmallVector<Value, 0> prevRow(outW, c.zero);
  SmallVector<Value, 0> batchPix;
  batchPix.reserve(c.lanes);
  auto flushBatch = [&]() {
    if (batchPix.empty())
      return;
    int64_t live = batchPix.size();
    SmallVector<int64_t> rOff(c.lanes, 0), gOff(c.lanes, 1), bOff(c.lanes, 2);
    for (int64_t l = 0; l < c.lanes; ++l) {
      int64_t p = std::min(l, live - 1);
      rOff[l] = p * c.lanes + 0;
      gOff[l] = p * c.lanes + 1;
      bOff[l] = p * c.lanes + 2;
    }
    out.r.push_back(c.device.moves.take(c.loc, batchPix, rOff));
    out.g.push_back(c.device.moves.take(c.loc, batchPix, gOff));
    out.b.push_back(c.device.moves.take(c.loc, batchPix, bOff));
    batchPix.clear();
  };

  for (int64_t r = 0; r < outH; ++r) {
    Value f = c.selM(s.isGray, c.bcast0_16(rawByte0(r * (1 + outW), true)),
                     c.bcast0_16(rawByte0(r * (1 + 3 * outW), false)));
    s.bad = c.orM(s.bad, c.andM(s.hdrOk, c.orM(c.ltM(f, c.zero), c.gtM(f, c.cI32(4)))));

    Value isF1 = c.eqM(f, c.one);
    Value isF2 = c.eqM(f, c.cI32(2));
    Value isF3 = c.eqM(f, c.cI32(3));
    Value isF4 = c.eqM(f, c.cI32(4));

    Value aVec = c.zero, cVec = c.zero;
    SmallVector<Value, 0> curRow(outW);
    for (int64_t x = 0; x < outW; ++x) {
      int64_t offRgb = r * (1 + 3 * outW) + 1 + 3 * x;
      int64_t offG = r * (1 + outW) + 1 + x;
      Value rRaw = rawByte0(offRgb, false);
      Value gRaw = rawByte0(offRgb + 1, false);
      Value bRaw = rawByte0(offRgb + 2, false);
      Value rgbVec = c.selM(c.eqM(c.laneIds, c.zero), rRaw,
                     c.selM(c.eqM(c.laneIds, c.one), c.shiftLanes(gRaw, 1),
                            c.shiftLanes(bRaw, 2)));
      Value g0Only = c.selM(c.lane0Mask, rawByte0(offG, true), c.zero);
      Value grayVec = c.add(g0Only, c.add(c.shiftLanes(g0Only, 1), c.shiftLanes(g0Only, 2)));
      Value rawVec = c.selM(s.isGray, grayVec, rgbVec);

      Value bVec = prevRow[x];
      Value avg = c.shrSignedExact(c.add(aVec, bVec), 1);
      Value p = c.sub(c.add(aVec, bVec), cVec);
      Value pa = c.absI32(c.sub(p, aVec));
      Value pb = c.absI32(c.sub(p, bVec));
      Value pc = c.absI32(c.sub(p, cVec));
      Value takeA = c.andM(c.leM(pa, pb), c.leM(pa, pc));
      Value takeB = c.ltM(pc, pb);
      Value paeth = c.selM(takeA, aVec, c.selM(takeB, cVec, bVec));

      Value pred = c.selM(isF1, aVec, c.selM(isF2, bVec, c.selM(isF3, avg, c.selM(isF4, paeth, c.zero))));
      Value recon = c.band(c.add(rawVec, pred), 0xff);
      curRow[x] = recon;
      batchPix.push_back(recon);
      if (int64_t(batchPix.size()) == c.lanes)
        flushBatch();
      cVec = bVec;
      aVec = recon;
    }
    prevRow = std::move(curRow);
  }
  flushBatch();
  return out;
}

} // namespace tspc::ir::img