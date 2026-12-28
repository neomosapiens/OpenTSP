#ifndef TSPC_IR_DEVICEIMAGECODEC_H
#define TSPC_IR_DEVICEIMAGECODEC_H
#include "DeviceImageUtil.h"

namespace tspc::ir::img {

struct PlanarRgb {
  llvm::SmallVector<mlir::Value, 0> r, g, b;
};

struct PngDecodeState {
  int64_t maxRawLen = 0;
  int64_t grayRawLen = 0;
  int64_t rgbRawLen = 0;
  mlir::Value hdrOk;   // i1 in superlane 0
  mlir::Value bad;     // i1 in superlane 0
  mlir::Value isGray;  // i1 in superlane 0
  mlir::Value useDynM; // i1 in superlane 0
  mlir::Value expectedAdlerHi;
  mlir::Value expectedAdlerLo;
  mlir::Value activeRawLen;
  mlir::Value streamTotalBits;
  llvm::SmallVector<mlir::Value, 0> streamHalfs;

  // Hoisted DEFLATE tables (read-only / superlane-0 state).
  CanonHuff16 fixLitHuff, fixDistHuff, curLitHuff, curDistHuff;
  llvm::SmallVector<mlir::Value, 0> dynLitSymTbl;
  llvm::SmallVector<mlir::Value, 0> lenBaseVecs, lenExVecs;
  mlir::Value fixDistBase0, fixDistBase1, fixDistEx0, fixDistEx1;
  mlir::Value curDistBase0, curDistBase1, curDistEx0, curDistEx1;

  // Active DEFLATE block & LZ77 + Adler-32 state.
  mlir::Value initBitPos;
  mlir::Value isFinal; // i1 in superlane 0
  mlir::Value blockType;
  mlir::Value storedRem;
  mlir::Value matchRem, matchDist;
  mlir::Value s1, s2;
  mlir::Value endedCleanly; // i1 in superlane 0

  // Output buffer state: unpacked VL vecs (`lanes >= 256`) or packed 4 bytes/word (`lanes < 256`).
  mlir::Value prev1, prev2, prev3, curWord, curVec;
  llvm::SmallVector<mlir::Value, 0> rawVecs, rawIdVecsF, rawPacked;
};

struct JpegDecodeState {
  int64_t outH = 0, outW = 0;
  int64_t maxBlocks = 0;
  mlir::Value hdrOk; // i1 in superlane 0
  mlir::Value bad;   // i1 in superlane 0
  mlir::Value mode;  // 0=4:2:0, 1=4:2:2, 2=4:4:4, 3=Grayscale (in superlane 0)
  mlir::Value activeBlocks;
  mlir::Value streamTotalBits;
  llvm::SmallVector<mlir::Value, 0> streamHalfs;

  // Header component mapping (in superlane 0).
  llvm::SmallVector<mlir::Value, 0> compTq, compTd, compTa;

  // DQT0 and DQT1: each holds 64 zig-zag entries packed into 4 16-lane superlane-0 vecs.
  llvm::SmallVector<mlir::Value, 0> dqt0, dqt1;

  // 4 DHT tables.
  CanonHuff16 dcHuff[2], acHuff[2];
  llvm::SmallVector<mlir::Value, 0> dcSymTbl[2], acSymTbl[2];

  // Hoisted per-block tables selected at slot == 0.
  llvm::SmallVector<mlir::Value, 0> blkDqt;
  CanonHuff16 blkAcHuff;
  llvm::SmallVector<mlir::Value, 0> blkAcSymTbl;

  // Constant zig-zag index vectors for 8-op coefficient writes.
  llvm::SmallVector<mlir::Value, 0> laneIdsOff;

  // Running block decode state (superlane 0).
  mlir::Value dcPrev[3];
  mlir::Value curTq, curComp;
  mlir::Value curActiveM, blockDoneM; // i1 in superlane 0
  mlir::Value acPos;
  llvm::SmallVector<mlir::Value, 0> coef; // 4 16-lane vecs (zig-zag 64 coeffs)

  // Packed decoded pixel planes (row-major y | (cb << 8) | (cr << 16), full VL width).
  llvm::SmallVector<mlir::Value, 0> ycbcrPlane;
};

PngDecodeState initPngDecoder(ImgCtx &c, const DeviceTensor &input, llvm::ArrayRef<mlir::Value> inHalfs,
                              int64_t outH, int64_t outW);

mlir::Value decodeFixedLitSymFromIdx(ImgCtx &c, mlir::Value symIdx);

void handlePngBlockHdr(ImgCtx &c, PngDecodeState &s, mlir::Value &cur, mlir::Value &bitPos,
                       mlir::Value liveTM, mlir::Value doingHuffM, mlir::Value &primaryLen,
                       mlir::Value &primarySym);

std::pair<mlir::Value, mlir::Value> pngLenExtraSpec(ImgCtx &c, PngDecodeState &s, mlir::Value doingHuffM,
                                                    mlir::Value litSym);

mlir::Value consumePngByte(ImgCtx &c, PngDecodeState &s, mlir::Value cur0, mlir::Value cur1,
                           mlir::Value cur2, mlir::Value liveTM, int64_t t, mlir::Value primarySym,
                           mlir::Value exCons, mlir::Value rawExtra, mlir::Value lenBase);

void checkPngEndOfStream(ImgCtx &c, PngDecodeState &s, mlir::Value cur, mlir::Value bitPos,
                         mlir::Value activeThisEndM);

PlanarRgb finalizePngPixels(ImgCtx &c, PngDecodeState &s, int64_t outH, int64_t outW);

JpegDecodeState initJpegDecoder(ImgCtx &c, const DeviceTensor &input, llvm::ArrayRef<mlir::Value> inHalfs,
                                int64_t outH, int64_t outW);

void setupJpegStep(ImgCtx &c, JpegDecodeState &s, mlir::Value activeJpegM, int64_t blockIdx, int64_t slot,
                   CanonHuff16 &outHuff, llvm::SmallVectorImpl<mlir::Value> &outSymTbl,
                   mlir::Value &outDoHuffM);

std::pair<mlir::Value, mlir::Value> jpegExtraSpec(ImgCtx &c, JpegDecodeState &s, mlir::Value doHuffM,
                                                  int64_t slot, mlir::Value primarySym);

void finishJpegStep(ImgCtx &c, JpegDecodeState &s, mlir::Value activeJpegM, int64_t blockIdx, int64_t slot,
                    mlir::Value primaryLen, mlir::Value primarySym, mlir::Value rawExtra, mlir::Value shEx);

PlanarRgb finalizeJpegPixels(ImgCtx &c, JpegDecodeState &s, mlir::Value finalBitPos, mlir::Value activeJpegM,
                             int64_t outH, int64_t outW);

} // namespace tspc::ir::img
#endif
