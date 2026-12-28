#include "DeviceBlock.h"
#include "DeviceImageCodec.h"
#include "DeviceParameters.h"

using namespace mlir;
namespace tspc::ir {
namespace {
using namespace tspc::ir::img;

struct UncompressedResult {
  Value bmpOkM, pnmOkM, tiffOkM; // i1 across all VL lanes
  PlanarRgb rgb;
};

UncompressedResult decodeUncompressed(ImgCtx &c, const DeviceTensor &input, int64_t outH, int64_t outW,
                                      bool canBmp24, bool canBmp32, bool canRgb24, bool canGray8) {
  int64_t L = input.capacity;
  int64_t N = outH * outW;
  int64_t stride24 = ((outW * 3 + 3) / 4) * 4;
  int64_t stride32 = outW * 4;
  int64_t need24 = outH * stride24, need32 = outH * stride32;
  int64_t rgbNeed = N * 3, grayNeed = N;
  auto rb = [&](int64_t idx) { return c.rb16(input.low, idx); };
  Value zero = c.zero, one = c.one;

  // 1. BMP parser (BI_RGB 24-bit and 32-bit, bottom-up & top-down)
  Value bmpOkS0M = c.falseM, bmpOffS0 = c.cI32(54), bmpTopDownS0M = c.falseM, bmpIs32S0M = c.falseM;
  if (canBmp24 || canBmp32) {
    Value magicOkM = c.andM(c.eqM(rb(0), c.cI32('B')), c.eqM(rb(1), c.cI32('M')));
    Value offVal = c.assembleLe32(rb(10), rb(11), rb(12), rb(13));
    Value biSize = c.assembleLe32(rb(14), rb(15), rb(16), rb(17));
    Value biW = c.assembleLe32(rb(18), rb(19), rb(20), rb(21));
    Value biH = c.assembleLe32(rb(22), rb(23), rb(24), rb(25));
    Value planes = c.assembleLe16(rb(26), rb(27));
    Value bpp = c.assembleLe16(rb(28), rb(29));
    Value comp = c.assembleLe32(rb(30), rb(31), rb(32), rb(33));

    Value posHM = c.eqM(biH, c.cI32(int32_t(outH)));
    Value negHM = c.eqM(biH, c.cI32(int32_t(-outH)));
    Value is24M = canBmp24 ? c.eqM(bpp, c.cI32(24)) : c.falseM;
    Value is32M = canBmp32 ? c.eqM(bpp, c.cI32(32)) : c.falseM;
    Value needB = c.selM(is32M, c.cI32(int32_t(need32)), c.cI32(int32_t(need24)));
    Value maxOffLim = c.sub(c.cI32(int32_t(L)), needB);

    bmpOkS0M = c.andM(magicOkM, c.andM(c.geM(biSize, c.cI32(40)),
                       c.andM(c.eqM(biW, c.cI32(int32_t(outW))),
                       c.andM(c.orM(posHM, negHM), c.andM(c.eqM(planes, one),
                       c.andM(c.orM(is24M, is32M), c.andM(c.eqM(comp, zero),
                       c.andM(c.geM(offVal, c.cI32(54)), c.leM(offVal, maxOffLim)))))))));
    bmpOffS0 = offVal;
    bmpTopDownS0M = negHM;
    bmpIs32S0M = is32M;
  }

  // 2. PNM parser (P5 grayscale and P6 RGB with arbitrary whitespace & # comments)
  Value pnmOkS0M = c.falseM, pnmOffS0 = zero, pnmIsP5S0M = c.falseM;
  if (canRgb24 || canGray8) {
    Value b0 = rb(0), b1 = rb(1);
    Value isP5M = canGray8 ? c.andM(c.eqM(b0, c.cI32('P')), c.eqM(b1, c.cI32('5'))) : c.falseM;
    Value isP6M = canRgb24 ? c.andM(c.eqM(b0, c.cI32('P')), c.eqM(b1, c.cI32('6'))) : c.falseM;
    Value magicOkM = c.orM(isP5M, isP6M);

    Value tokIdx = zero, inTokM = c.falseM, inCommentM = c.falseM, doneM = c.falseM, errM = c.notM(magicOkM);
    Value curVal = zero, wVal = zero, hVal = zero, mVal = zero, foundOff = zero;

    int64_t scanEnd = std::min<int64_t>(L, 128);
    for (int64_t p = 2; p < scanEnd; ++p) {
      Value ch = rb(p);
      Value activeM = c.andM(c.notM(doneM), c.notM(errM));
      Value isHashM = c.eqM(ch, c.cI32('#'));
      Value isNlM = c.orM(c.eqM(ch, c.cI32('\n')), c.eqM(ch, c.cI32('\r')));
      Value isWsM = c.orM(c.andM(c.gtM(ch, c.cI32(0x08)), c.ltM(ch, c.cI32(0x0e))), c.eqM(ch, c.cI32(0x20)));
      Value isDigitM = c.andM(c.geM(ch, c.cI32('0')), c.leM(ch, c.cI32('9')));

      Value leaveCmtM = c.andM(inCommentM, isNlM);
      Value stepCmtM = c.andM(activeM, inCommentM);
      Value stepTokM = c.andM(activeM, c.andM(c.notM(inCommentM), inTokM));
      Value stepGapM = c.andM(activeM, c.andM(c.notM(inCommentM), c.notM(inTokM)));

      Value tokDigitM = c.andM(stepTokM, isDigitM);
      Value tokOverflowM = c.andM(tokDigitM, c.geM(curVal, c.cI32(100000)));
      Value digitVal = c.sub(ch, c.cI32('0'));
      Value accumVal = c.add(c.mul(curVal, c.cI32(10)), digitVal);
      Value canCloseHashM = c.andM(isHashM, c.ltM(tokIdx, c.cI32(2)));
      Value tokCloseM = c.andM(stepTokM, c.orM(isWsM, canCloseHashM));
      Value tokBadM = c.andM(stepTokM, c.andM(c.notM(isDigitM), c.notM(c.orM(isWsM, canCloseHashM))));

      Value gapCmtM = c.andM(stepGapM, isHashM);
      Value gapDigM = (p == 2) ? c.falseM : c.andM(stepGapM, isDigitM);
      Value gapBadM = c.andM(stepGapM, c.andM(c.notM(isWsM), c.andM(c.notM(isHashM),
                                      p == 2 ? c.trueM : c.notM(isDigitM))));

      errM = c.orM(errM, c.orM(tokOverflowM, c.orM(tokBadM, gapBadM)));
      wVal = c.selM(c.andM(tokCloseM, c.eqM(tokIdx, zero)), curVal, wVal);
      hVal = c.selM(c.andM(tokCloseM, c.eqM(tokIdx, one)), curVal, hVal);
      Value isT2M = c.andM(tokCloseM, c.eqM(tokIdx, c.cI32(2)));
      mVal = c.selM(isT2M, curVal, mVal);
      foundOff = c.selM(isT2M, c.cI32(int32_t(p + 1)), foundOff);
      doneM = c.orM(doneM, isT2M);

      tokIdx = c.selM(tokCloseM, c.add(tokIdx, one), tokIdx);
      inTokM = c.selM(tokCloseM, c.falseM, c.selM(gapDigM, c.trueM, inTokM));
      curVal = c.selM(tokDigitM, accumVal, c.selM(tokCloseM, zero, c.selM(gapDigM, digitVal, curVal)));
      inCommentM = c.selM(leaveCmtM, c.falseM, c.selM(c.orM(c.andM(stepTokM, canCloseHashM), gapCmtM), c.trueM,
                          c.selM(stepCmtM, c.trueM, inCommentM)));
    }

    Value pnmNeed = c.selM(isP5M, c.cI32(int32_t(grayNeed)), c.cI32(int32_t(rgbNeed)));
    Value lenOkM = c.leM(foundOff, c.sub(c.cI32(int32_t(L)), pnmNeed));
    pnmOkS0M = c.andM(magicOkM, c.andM(doneM, c.andM(c.notM(errM),
                        c.andM(c.eqM(wVal, c.cI32(int32_t(outW))),
                        c.andM(c.eqM(hVal, c.cI32(int32_t(outH))),
                        c.andM(c.eqM(mVal, c.cI32(255)), lenOkM))))));
    pnmOffS0 = foundOff;
    pnmIsP5S0M = isP5M;
  }

  // 3. TIFF parser (Little-endian II and Big-endian MM, arbitrary IFD offset, uncompressed Gray/RGB)
  Value tiffOkS0M = c.falseM, tiffOffS0 = zero, tiffIsGrayS0M = c.falseM, tiffInvertS0M = c.falseM;
  if ((canRgb24 || canGray8) && L >= 22) {
    Value b0 = rb(0), b1 = rb(1), b2 = rb(2), b3 = rb(3);
    Value isIIM = c.andM(c.eqM(b0, c.cI32('I')), c.andM(c.eqM(b1, c.cI32('I')),
                  c.andM(c.eqM(b2, c.cI32(42)), c.eqM(b3, zero))));
    Value isMMM = c.andM(c.eqM(b0, c.cI32('M')), c.andM(c.eqM(b1, c.cI32('M')),
                  c.andM(c.eqM(b2, zero), c.eqM(b3, c.cI32(42)))));
    Value magicOkM = c.orM(isIIM, isMMM);

    auto tiff16 = [&](Value x0, Value x1) { return c.selM(isIIM, c.assembleLe16(x0, x1), c.assembleBe16(x0, x1)); };
    auto tiff32 = [&](Value x0, Value x1, Value x2, Value x3) {
      return c.selM(isIIM, c.assembleLe32(x0, x1, x2, x3), c.assembleBe32(x0, x1, x2, x3));
    };

    Value ifdOff = tiff32(rb(4), rb(5), rb(6), rb(7));
    Value ifdOffValidM = c.andM(magicOkM, c.andM(c.leM(c.cI32(8), ifdOff), c.leM(ifdOff, c.cI32(int32_t(L - 2)))));
    Value safeIfdOff = c.bcastAll(c.selM(ifdOffValidM, ifdOff, c.cI32(8)));

    int64_t ifdBufLen = std::min<int64_t>(L, 2 + 24 * 12);
    auto ifdVecs = c.barrelShiftBytes(input.low, L, ifdBufLen, safeIfdOff, L - 2);
    auto ib = [&](int64_t idx) { return c.rb16(ifdVecs, idx); };

    Value nEnt = tiff16(ib(0), ib(1));
    Value nEntOkM = c.andM(c.leM(one, nEnt), c.leM(nEnt, c.cI32(24)));
    Value ifdSpan = c.add(ifdOff, c.add(c.cI32(2), c.mul(nEnt, c.cI32(12))));
    Value ifdEndOkM = c.leM(ifdSpan, c.cI32(int32_t(L)));

    Value hasWM = c.falseM, hasHM = c.falseM, hasBpsM = c.falseM, hasPhotoM = c.falseM, hasStripM = c.falseM;
    Value wVal = zero, hVal = zero, compVal = one, photoVal = zero, stripOff = zero, stripCnt = zero;
    Value sppVal = one, planarVal = one, bpsCnt = zero, bpsTy = zero, bpsVal = zero;

    for (int64_t e = 0; e < 24 && (2 + (e + 1) * 12) <= ifdBufLen; ++e) {
      int64_t base = 2 + 12 * e;
      Value activeM = c.andM(ifdOffValidM, c.ltM(c.cI32(int32_t(e)), nEnt));
      Value tag = tiff16(ib(base), ib(base + 1));
      Value ty = tiff16(ib(base + 2), ib(base + 3));
      Value cnt = tiff32(ib(base + 4), ib(base + 5), ib(base + 6), ib(base + 7));
      Value v16 = tiff16(ib(base + 8), ib(base + 9));
      Value v32 = tiff32(ib(base + 8), ib(base + 9), ib(base + 10), ib(base + 11));
      Value sVal = c.selM(c.andM(c.eqM(ty, c.cI32(3)), c.eqM(cnt, one)), v16,
                          c.selM(c.andM(c.eqM(ty, one), c.eqM(cnt, one)), ib(base + 8), v32));

      auto hitM = [&](int32_t code) { return c.andM(activeM, c.eqM(tag, c.cI32(code))); };
      Value h256M = hitM(256), h257M = hitM(257), h258M = hitM(258), h259M = hitM(259);
      Value h262M = hitM(262), h273M = hitM(273), h277M = hitM(277), h284M = hitM(284);

      wVal = c.selM(h256M, sVal, wVal);
      hasWM = c.orM(hasWM, c.andM(h256M, c.eqM(cnt, one)));
      hVal = c.selM(h257M, sVal, hVal);
      hasHM = c.orM(hasHM, c.andM(h257M, c.eqM(cnt, one)));
      bpsCnt = c.selM(h258M, cnt, bpsCnt);
      bpsTy = c.selM(h258M, ty, bpsTy);
      bpsVal = c.selM(h258M, sVal, bpsVal);
      hasBpsM = c.orM(hasBpsM, h258M);
      compVal = c.selM(h259M, sVal, compVal);
      photoVal = c.selM(h262M, sVal, photoVal);
      hasPhotoM = c.orM(hasPhotoM, h262M);
      stripOff = c.selM(h273M, sVal, stripOff);
      stripCnt = c.selM(h273M, cnt, stripCnt);
      hasStripM = c.orM(hasStripM, h273M);
      sppVal = c.selM(h277M, sVal, sppVal);
      planarVal = c.selM(h284M, sVal, planarVal);
    }

    Value bpsInline8M = c.andM(c.eqM(bpsCnt, one), c.eqM(bpsVal, c.cI32(8)));
    Value bpsArr3M = c.andM(c.eqM(bpsTy, c.cI32(3)), c.eqM(bpsCnt, c.cI32(3)));
    Value bpsOffOkM = c.andM(ifdOffValidM, c.andM(bpsArr3M,
                               c.andM(c.leM(c.cI32(8), bpsVal), c.leM(bpsVal, c.cI32(int32_t(L - 6))))));
    Value bpsArr3All8M = c.falseM;
    if (L >= 14) {
      Value safeBpsOff = c.bcastAll(c.selM(bpsOffOkM, bpsVal, c.cI32(8)));
      auto bpsVecs = c.barrelShiftBytes(input.low, L, 6, safeBpsOff, L - 6);
      auto bb = [&](int64_t idx) { return c.rb16(bpsVecs, idx); };
      bpsArr3All8M = c.andM(bpsOffOkM, c.andM(c.eqM(tiff16(bb(0), bb(1)), c.cI32(8)),
                                       c.andM(c.eqM(tiff16(bb(2), bb(3)), c.cI32(8)),
                                              c.eqM(tiff16(bb(4), bb(5)), c.cI32(8)))));
    }

    Value isGrayM = canGray8 ? c.andM(c.eqM(sppVal, one), c.orM(c.eqM(photoVal, zero), c.eqM(photoVal, one))) : c.falseM;
    Value isRgbM = canRgb24 ? c.andM(c.eqM(sppVal, c.cI32(3)), c.eqM(photoVal, c.cI32(2))) : c.falseM;
    Value bpsOkM = c.selM(isGrayM, bpsInline8M, c.orM(bpsInline8M, bpsArr3All8M));
    Value tNeed = c.selM(isGrayM, c.cI32(int32_t(grayNeed)), c.cI32(int32_t(rgbNeed)));
    Value stripSafeM = c.andM(c.leM(c.cI32(8), stripOff), c.leM(stripOff, c.sub(c.cI32(int32_t(L)), tNeed)));

    Value tagsOkM = c.andM(hasWM, c.andM(hasHM, c.andM(hasBpsM, c.andM(hasPhotoM, hasStripM))));
    Value valsOkM = c.andM(c.eqM(wVal, c.cI32(int32_t(outW))),
                    c.andM(c.eqM(hVal, c.cI32(int32_t(outH))),
                    c.andM(c.eqM(compVal, one), c.andM(c.eqM(planarVal, one), c.eqM(stripCnt, one)))));
    tiffOkS0M = c.andM(ifdOffValidM, c.andM(nEntOkM, c.andM(ifdEndOkM, c.andM(tagsOkM,
                       c.andM(valsOkM, c.andM(bpsOkM, c.andM(c.orM(isGrayM, isRgbM), stripSafeM)))))));
    tiffOffS0 = stripOff;
    tiffIsGrayS0M = isGrayM;
    tiffInvertS0M = c.andM(isGrayM, c.eqM(photoVal, zero));
  }

  UncompressedResult res;
  res.bmpOkM = c.bcastAllM(bmpOkS0M);
  res.pnmOkM = c.bcastAllM(pnmOkS0M);
  res.tiffOkM = c.bcastAllM(tiffOkS0M);
  int64_t outVecs = (N + c.lanes - 1) / c.lanes;
  if (!canBmp24 && !canBmp32 && !canRgb24 && !canGray8) {
    res.rgb.r.assign(outVecs, zero);
    res.rgb.g.assign(outVecs, zero);
    res.rgb.b.assign(outVecs, zero);
    return res;
  }

  Value anyUncompS0M = c.orM(bmpOkS0M, c.orM(pnmOkS0M, tiffOkS0M));
  int64_t maxNeed = std::min<int64_t>(L, std::max({canRgb24 ? rgbNeed : 0, canBmp24 ? need24 : 0, canBmp32 ? need32 : 0, canGray8 ? grayNeed : 0}));
  int64_t minNeed = canGray8 ? grayNeed : (canRgb24 ? rgbNeed : (canBmp24 ? need24 : need32));
  int64_t maxPixOff = std::max<int64_t>(0, L - minNeed);

  Value rawOffS0 = c.selM(bmpOkS0M, bmpOffS0, c.selM(pnmOkS0M, pnmOffS0, tiffOffS0));
  Value safeDataOff = c.bcastAll(c.selM(c.andM(anyUncompS0M, c.andM(c.geM(rawOffS0, zero), c.leM(rawOffS0, c.cI32(int32_t(maxPixOff))))),
                                        rawOffS0, zero));
  auto pixBuf = c.barrelShiftBytes(input.low, L, maxNeed, safeDataOff, maxPixOff);

  Value useGrayM = c.bcastAllM(c.orM(pnmIsP5S0M, c.andM(tiffOkS0M, tiffIsGrayS0M)));
  Value invGrayM = c.bcastAllM(c.andM(tiffOkS0M, tiffInvertS0M));
  Value bmpTopDownM = c.bcastAllM(bmpTopDownS0M);
  Value bmpIs32M = c.bcastAllM(bmpIs32S0M);

  res.rgb.r.reserve(outVecs);
  res.rgb.g.reserve(outVecs);
  res.rgb.b.reserve(outVecs);
  for (int64_t first = 0; first < N; first += c.lanes) {
    int64_t live = std::min(c.lanes, N - first);
    SmallVector<int64_t> grayOffs(c.lanes, 0);
    SmallVector<int64_t> rgbR(c.lanes, 0), rgbG(c.lanes, 0), rgbB(c.lanes, 0);
    SmallVector<int64_t> buR(c.lanes, 0), buG(c.lanes, 0), buB(c.lanes, 0);
    SmallVector<int64_t> tdR(c.lanes, 0), tdG(c.lanes, 0), tdB(c.lanes, 0);
    SmallVector<int64_t> bu32R(c.lanes, 0), bu32G(c.lanes, 0), bu32B(c.lanes, 0);
    SmallVector<int64_t> td32R(c.lanes, 0), td32G(c.lanes, 0), td32B(c.lanes, 0);

    for (int64_t l = 0; l < c.lanes; ++l) {
      int64_t pix = first + std::min(l, live - 1);
      int64_t row = pix / outW, col = pix % outW, revRow = outH - 1 - row;
      if (canGray8)
        grayOffs[l] = std::min(pix, maxNeed - 1);
      if (canRgb24) {
        rgbR[l] = std::min(3 * pix + 0, maxNeed - 1);
        rgbG[l] = std::min(3 * pix + 1, maxNeed - 1);
        rgbB[l] = std::min(3 * pix + 2, maxNeed - 1);
      }
      if (canBmp24) {
        buB[l] = std::min(revRow * stride24 + col * 3 + 0, maxNeed - 1);
        buG[l] = std::min(revRow * stride24 + col * 3 + 1, maxNeed - 1);
        buR[l] = std::min(revRow * stride24 + col * 3 + 2, maxNeed - 1);
        tdB[l] = std::min(row * stride24 + col * 3 + 0, maxNeed - 1);
        tdG[l] = std::min(row * stride24 + col * 3 + 1, maxNeed - 1);
        tdR[l] = std::min(row * stride24 + col * 3 + 2, maxNeed - 1);
      }
      if (canBmp32) {
        bu32B[l] = std::min(revRow * stride32 + col * 4 + 0, maxNeed - 1);
        bu32G[l] = std::min(revRow * stride32 + col * 4 + 1, maxNeed - 1);
        bu32R[l] = std::min(revRow * stride32 + col * 4 + 2, maxNeed - 1);
        td32B[l] = std::min(row * stride32 + col * 4 + 0, maxNeed - 1);
        td32G[l] = std::min(row * stride32 + col * 4 + 1, maxNeed - 1);
        td32R[l] = std::min(row * stride32 + col * 4 + 2, maxNeed - 1);
      }
    }

    Value R = zero, G = zero, B = zero;
    if (canRgb24) {
      R = c.device.moves.take(c.loc, pixBuf, rgbR);
      G = c.device.moves.take(c.loc, pixBuf, rgbG);
      B = c.device.moves.take(c.loc, pixBuf, rgbB);
    }
    if (canGray8) {
      Value gVal = c.device.moves.take(c.loc, pixBuf, grayOffs);
      gVal = c.selM(invGrayM, c.sub(c.cI32(255), gVal), gVal);
      R = c.selM(useGrayM, gVal, R);
      G = c.selM(useGrayM, gVal, G);
      B = c.selM(useGrayM, gVal, B);
    }
    if (canBmp24 || canBmp32) {
      Value r24 = zero, g24 = zero, b24 = zero;
      if (canBmp24) {
        r24 = c.selM(bmpTopDownM, c.device.moves.take(c.loc, pixBuf, tdR), c.device.moves.take(c.loc, pixBuf, buR));
        g24 = c.selM(bmpTopDownM, c.device.moves.take(c.loc, pixBuf, tdG), c.device.moves.take(c.loc, pixBuf, buG));
        b24 = c.selM(bmpTopDownM, c.device.moves.take(c.loc, pixBuf, tdB), c.device.moves.take(c.loc, pixBuf, buB));
      }
      Value rBmp = r24, gBmp = g24, bBmp = b24;
      if (canBmp32) {
        Value r32 = c.selM(bmpTopDownM, c.device.moves.take(c.loc, pixBuf, td32R), c.device.moves.take(c.loc, pixBuf, bu32R));
        Value g32 = c.selM(bmpTopDownM, c.device.moves.take(c.loc, pixBuf, td32G), c.device.moves.take(c.loc, pixBuf, bu32G));
        Value b32 = c.selM(bmpTopDownM, c.device.moves.take(c.loc, pixBuf, td32B), c.device.moves.take(c.loc, pixBuf, bu32B));
        rBmp = canBmp24 ? c.selM(bmpIs32M, r32, r24) : r32;
        gBmp = canBmp24 ? c.selM(bmpIs32M, g32, g24) : g32;
        bBmp = canBmp24 ? c.selM(bmpIs32M, b32, b24) : b32;
      }
      R = c.selM(res.bmpOkM, rBmp, R);
      G = c.selM(res.bmpOkM, gBmp, G);
      B = c.selM(res.bmpOkM, bBmp, B);
    }
    res.rgb.r.push_back(R);
    res.rgb.g.push_back(G);
    res.rgb.b.push_back(B);
  }
  return res;
}

} // namespace

Lowered DeviceBlock::decodePixels(Operation *op, const DeviceTensor &input, DeviceShape result) {
  auto inType = dyn_cast<RankedTensorType>(input.logical);
  auto outType = dyn_cast<RankedTensorType>(result.type);
  if (!inType || !inType.hasStaticShape() || inType.getRank() != 1 ||
      !inType.getElementType().isUnsignedInteger(8) || !outType || !outType.hasStaticShape() ||
      outType.getRank() != 3 || !outType.getElementType().isUnsignedInteger(8))
    return op->emitOpError("unresolved or unsupported ImageDecoder tensor signature");

  int64_t L = input.capacity;
  int64_t outH = outType.getDimSize(0), outW = outType.getDimSize(1), outC = outType.getDimSize(2);
  StringRef format = DeviceParameters(op).text("pixel_format", "RGB");
  bool wantGray = format == "Grayscale", wantBgr = format == "BGR", wantRgb = format == "RGB";
  if ((!wantGray && !wantBgr && !wantRgb) || outH < 1 || outW < 1 || outC != (wantGray ? 1 : 3))
    return op->emitOpError("invalid ImageDecoder format or output shape");

  int64_t N = outH * outW;
  int64_t stride24 = ((outW * 3 + 3) / 4) * 4;
  int64_t stride32 = outW * 4;
  bool canBmp24 = L >= 54 + outH * stride24;
  bool canBmp32 = L >= 54 + outH * stride32;
  bool canRgb24 = L >= 9 + N * 3;
  bool canGray8 = L >= 9 + N;
  bool canPng = L >= 63;
  bool canJpeg = L >= 137;
  if (!canBmp24 && !canBmp32 && !canRgb24 && !canGray8 && !canPng && !canJpeg)
    return op->emitOpError("ImageDecoder stream too small for any supported image format");

  Location loc = op->getLoc();
  ImgCtx c(device, b, loc, lanes);

  // Reuse already decoded planar RGB when another ImageDecoder in the same block consumes the same input & dims.
  const DecodedImageCacheEntry *cached = nullptr;
  for (const auto &e : decodedImageCache) {
    if (e.block == op->getBlock() && e.outH == outH && e.outW == outW &&
        llvm::ArrayRef<Value>(e.inputLow) == llvm::ArrayRef<Value>(input.low)) {
      cached = &e;
      break;
    }
  }

  Value anyOkM;
  PlanarRgb decodedRgb;
  int64_t outVecs = (N + lanes - 1) / lanes;

  if (cached) {
    anyOkM = cached->anyOk;
    decodedRgb.r = cached->r;
    decodedRgb.g = cached->g;
    decodedRgb.b = cached->b;
  } else {
    UncompressedResult uncomp = decodeUncompressed(c, input, outH, outW, canBmp24, canBmp32, canRgb24, canGray8);

    Value pngOkM = c.falseM, jpegOkM = c.falseM;
    if (canPng || canJpeg) {
      bool hasUncomp = canBmp24 || canBmp32 || canRgb24 || canGray8;
      auto packRgb = [&](Value r, Value g, Value bVal) {
        return c.add(r, c.add(c.mul(g, c.cI32(256)), c.mul(bVal, c.cI32(65536))));
      };
      SmallVector<Value, 0> accPacked;
      if (hasUncomp) {
        accPacked.resize(outVecs);
        for (int64_t v = 0; v < outVecs; ++v)
          accPacked[v] = packRgb(uncomp.rgb.r[v], uncomp.rgb.g[v], uncomp.rgb.b[v]);
      } else {
        accPacked.assign(outVecs, c.zero);
      }
      uncomp.rgb.r.clear();
      uncomp.rgb.g.clear();
      uncomp.rgb.b.clear();

      auto inHalfs = c.packHalfsStream(input.low, L);
      PngDecodeState png;
      JpegDecodeState jpeg;
      if (canPng)
        png = initPngDecoder(c, input, inHalfs, outH, outW);
      if (canJpeg)
        jpeg = initJpegDecoder(c, input, inHalfs, outH, outW);

      Value usePngM = canPng ? png.hdrOk : c.falseM;
      Value useJpegM = canJpeg ? c.andM(c.notM(usePngM), jpeg.hdrOk) : c.falseM;
      Value usePngAllM = (canPng && canJpeg) ? c.bcastAllM(usePngM) : c.falseM;

      size_t nStreamVecs = std::max(canPng ? png.streamHalfs.size() : size_t(0),
                                    canJpeg ? jpeg.streamHalfs.size() : size_t(0));
      if (canPng)
        png.streamHalfs.resize(nStreamVecs, c.zero);
      if (canJpeg)
        jpeg.streamHalfs.resize(nStreamVecs, c.zero);

      SmallVector<Value, 0> streamHalfs(nStreamVecs, c.zero);
      for (size_t v = 0; v < nStreamVecs; ++v) {
        if (canPng && canJpeg)
          streamHalfs[v] = c.selM(usePngAllM, png.streamHalfs[v], jpeg.streamHalfs[v]);
        else if (canPng)
          streamHalfs[v] = png.streamHalfs[v];
        else
          streamHalfs[v] = jpeg.streamHalfs[v];
      }

      Value bitPos = (canPng && canJpeg) ? c.selM(usePngM, png.initBitPos, c.zero)
                                         : (canPng ? png.initBitPos : c.zero);

      int64_t pngLim = canPng ? png.maxRawLen : 0;
      int64_t jpegLim = canJpeg ? jpeg.maxBlocks * 64 : 0;
      int64_t T = std::max(pngLim, jpegLim);
      int64_t refreshEvery = 9;
      ImgCtx::StreamWindow win{};
      Value cur64 = c.zero;
      Value jpegFinalBitPos = bitPos;
      SmallVector<Value, 0> cachedPriAcSymTbl;

      for (int64_t t = 0; t < T; ++t) {
        if (t % refreshEvery == 0)
          c.refreshStreamWindow(streamHalfs, bitPos, win);
        if (t % 3 == 0)
          cur64 = c.loadAligned64(win, bitPos);

        bool hasP = canPng && t < pngLim;
        bool hasJ = canJpeg && t < jpegLim;

        Value pLiveTM = hasP ? c.andM(usePngM, c.ltM(c.cI32Fresh(int32_t(t)), png.activeRawLen)) : c.falseM;
        Value pDoingHuffM =
            hasP ? c.andM(pLiveTM, c.andM(c.neM(png.blockType, c.zero), c.eqM(png.matchRem, c.zero)))
                 : c.falseM;

        CanonHuff16 priHuff;
        SmallVector<Value, 0> priSymTbl;
        Value priDoHuffM = c.falseM;

        if (hasP && hasJ) {
          CanonHuff16 jHuff;
          SmallVector<Value, 0> jSymTbl;
          Value jDoHuffM = c.falseM;
          setupJpegStep(c, jpeg, useJpegM, t / 64, t % 64, jHuff, jSymTbl, jDoHuffM);
          priHuff = CanonHuff16::select(c, usePngM, png.curLitHuff, jHuff);
          priDoHuffM = c.selM(usePngM, pDoingHuffM, jDoHuffM);
          if ((t % 64) == 0) {
            size_t maxDcTbl = std::max(png.dynLitSymTbl.size(), jSymTbl.size());
            priSymTbl.resize(maxDcTbl);
            for (size_t i = 0; i < maxDcTbl; ++i) {
              Value pVal = i < png.dynLitSymTbl.size() ? png.dynLitSymTbl[i] : c.zero;
              Value jVal = i < jSymTbl.size() ? jSymTbl[i] : c.zero;
              priSymTbl[i] = c.selM(usePngAllM, pVal, jVal);
            }
            size_t maxAcTbl = std::max(png.dynLitSymTbl.size(), jpeg.blkAcSymTbl.size());
            cachedPriAcSymTbl.resize(maxAcTbl);
            for (size_t i = 0; i < maxAcTbl; ++i) {
              Value pVal = i < png.dynLitSymTbl.size() ? png.dynLitSymTbl[i] : c.zero;
              Value jVal = i < jpeg.blkAcSymTbl.size() ? jpeg.blkAcSymTbl[i] : c.zero;
              cachedPriAcSymTbl[i] = c.selM(usePngAllM, pVal, jVal);
            }
          } else {
            priSymTbl = cachedPriAcSymTbl;
          }
        } else if (hasP) {
          priHuff = png.curLitHuff;
          priSymTbl = png.dynLitSymTbl;
          priDoHuffM = pDoingHuffM;
        } else {
          setupJpegStep(c, jpeg, useJpegM, t / 64, t % 64, priHuff, priSymTbl, priDoHuffM);
        }

        Value rev = c.rev16(c.bcast0_16(cur64));
        auto [pLen, pSymIdx] = priHuff.decode(c, rev);
        Value pSym = c.readSym(priSymTbl, pSymIdx);
        if (hasP)
          pSym = c.selM(c.andM(usePngM, c.notM(png.useDynM)), decodeFixedLitSymFromIdx(c, pSymIdx), pSym);

        Value priCons = c.selM(priDoHuffM, pLen, c.zero);
        bitPos = c.add(bitPos, priCons);
        cur64 = c.shiftLimbsRight16(cur64, priCons);

        Value pHuffAfterHdrM = pDoingHuffM;
        if (hasP) {
          handlePngBlockHdr(c, png, cur64, bitPos, pLiveTM, pDoingHuffM, pLen, pSym);
          pHuffAfterHdrM = c.andM(pLiveTM, c.andM(c.neM(png.blockType, c.zero), c.eqM(png.matchRem, c.zero)));
        }

        Value pExBits = c.zero, pLenBase = c.zero;
        Value jExBits = c.zero, jWantExM = c.falseM;
        if (hasP)
          std::tie(pExBits, pLenBase) = pngLenExtraSpec(c, png, pHuffAfterHdrM, pSym);
        if (hasJ)
          std::tie(jExBits, jWantExM) = jpegExtraSpec(c, jpeg, priDoHuffM, t % 64, pSym);

        Value exBits = (hasP && hasJ) ? c.selM(usePngM, pExBits, jExBits) : (hasP ? pExBits : jExBits);
        Value wantExM = (hasP && hasJ) ? c.selM(usePngM, c.gtM(pExBits, c.zero), jWantExM)
                                       : (hasP ? c.gtM(pExBits, c.zero) : jWantExM);
        Value exCons = c.selM(wantExM, c.minI32(exBits, c.cI32(15)), c.zero);
        Value shEx = c.pow2Lookup(exCons);

        Value cur0 = c.bcast0_16(cur64);
        Value cur1 = hasP ? c.bcast0_16(c.shiftLanes(cur64, -1)) : c.zero;
        Value cur2 = hasP ? c.bcast0_16(c.shiftLanes(cur64, -2)) : c.zero;
        Value rawExtra = c.band(cur0, c.sub(shEx, c.one));

        Value pngEndCons = hasP ? consumePngByte(c, png, cur0, cur1, cur2, pLiveTM, t, pSym, exCons,
                                                 rawExtra, pLenBase)
                                : c.zero;
        if (hasJ)
          finishJpegStep(c, jpeg, useJpegM, t / 64, t % 64, pLen, pSym, rawExtra, shEx);

        Value totEndCons = c.add(exCons, pngEndCons);
        bitPos = c.add(bitPos, totEndCons);
        if ((t + 1) % 3 != 0 && t + 1 < T)
          cur64 = c.shiftLimbsRight33(cur64, totEndCons);

        if (hasP && (t == png.grayRawLen - 1 || t == png.rgbRawLen - 1)) {
          ImgCtx::StreamWindow endWin{};
          c.refreshStreamWindow(streamHalfs, bitPos, endWin);
          Value endCur = c.loadAligned64(endWin, bitPos);
          if (t == png.grayRawLen - 1)
            checkPngEndOfStream(c, png, endCur, bitPos, c.andM(usePngM, png.isGray));
          if (t == png.rgbRawLen - 1)
            checkPngEndOfStream(c, png, endCur, bitPos, c.andM(usePngM, c.notM(png.isGray)));
        }
        if (hasJ && t == jpegLim - 1)
          jpegFinalBitPos = bitPos;
      }

      if (canPng) {
        PlanarRgb pngPix = finalizePngPixels(c, png, outH, outW);
        pngOkM = c.bcastAllM(c.andM(png.hdrOk, c.andM(c.notM(png.bad), png.endedCleanly)));
        for (int64_t v = 0; v < outVecs; ++v)
          accPacked[v] = c.selM(pngOkM, packRgb(pngPix.r[v], pngPix.g[v], pngPix.b[v]), accPacked[v]);
      }
      PlanarRgb jpegPix;
      if (canJpeg) {
        jpegPix = finalizeJpegPixels(c, jpeg, jpegFinalBitPos, useJpegM, outH, outW);
        jpegOkM = c.bcastAllM(c.andM(jpeg.hdrOk, c.notM(jpeg.bad)));
      }

      decodedRgb.r.reserve(outVecs);
      decodedRgb.g.reserve(outVecs);
      decodedRgb.b.reserve(outVecs);
      for (int64_t v = 0; v < outVecs; ++v) {
        Value p = accPacked[v];
        Value R = c.band(p, 0xff);
        Value G = c.band(c.shrSignedExact(p, 8), 0xff);
        Value B = c.shrSignedExact(p, 16);
        if (canJpeg) {
          R = c.selM(jpegOkM, jpegPix.r[v], R);
          G = c.selM(jpegOkM, jpegPix.g[v], G);
          B = c.selM(jpegOkM, jpegPix.b[v], B);
        }
        decodedRgb.r.push_back(R);
        decodedRgb.g.push_back(G);
        decodedRgb.b.push_back(B);
      }
    } else {
      decodedRgb = std::move(uncomp.rgb);
    }

    anyOkM = c.orM(uncomp.bmpOkM, c.orM(uncomp.pnmOkM, c.orM(uncomp.tiffOkM, c.orM(pngOkM, jpegOkM))));

    DecodedImageCacheEntry entry;
    entry.block = op->getBlock();
    entry.inputLow.assign(input.low.begin(), input.low.end());
    entry.outH = outH;
    entry.outW = outW;
    entry.anyOk = anyOkM;
    entry.r = decodedRgb.r;
    entry.g = decodedRgb.g;
    entry.b = decodedRgb.b;
    decodedImageCache.push_back(std::move(entry));
  }

  device.status.include(b, loc, c.predI32(c.notM(anyOkM)), 1, 2);

  DeviceTensor out;
  out.logical = outType;
  out.capacity = result.capacity;

  SmallVector<DeviceTensor, 0> rgbCols;
  if (!wantGray) {
    rgbCols.resize(3);
    for (int ch = 0; ch < 3; ++ch) {
      rgbCols[ch].logical = RankedTensorType::get({N}, b.getI32Type());
      rgbCols[ch].capacity = N;
    }
  }

  for (int64_t v = 0; v < outVecs; ++v) {
    Value R = decodedRgb.r[v], G = decodedRgb.g[v], B = decodedRgb.b[v];
    if (wantGray) {
      Value sum = c.add(c.add(c.mul(R, c.cI32(19595)), c.mul(G, c.cI32(38470))),
                        c.add(c.mul(B, c.cI32(7471)), c.cI32(32768)));
      Value y = c.shrSignedExact(sum, 16);
      int64_t live = std::min(lanes, N - v * lanes);
      if (live < lanes)
        y = c.selM(device.laneMask(loc, 0, live), y, c.zero);
      out.low.push_back(y);
    } else {
      rgbCols[0].low.push_back(wantBgr ? B : R);
      rgbCols[1].low.push_back(G);
      rgbCols[2].low.push_back(wantBgr ? R : B);
    }
  }

  if (!wantGray) {
    int64_t totalBytes = N * 3;
    for (int64_t first = 0; first < totalBytes; first += lanes) {
      int64_t live = std::min(lanes, totalBytes - first);
      SmallVector<std::pair<int64_t, int64_t>> refs(live);
      for (int64_t l = 0; l < live; ++l) {
        int64_t flat = first + l;
        refs[l] = {flat % 3, flat / 3};
      }
      Value v = device.assemble(loc, rgbCols, refs).low;
      if (live < lanes)
        v = c.selM(device.laneMask(loc, 0, live), v, c.zero);
      out.low.push_back(v);
    }
  }
  return DeviceResults{std::move(out)};
}
} // namespace tspc::ir
