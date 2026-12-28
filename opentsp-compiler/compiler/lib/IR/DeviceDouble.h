#ifndef TSPC_IR_DEVICEDOUBLE_H
#define TSPC_IR_DEVICEDOUBLE_H
#include "DeviceWords.h"

namespace tspc::ir {
/// Binary64 payloads use two VXM integer lanes in least-significant
/// word order. No intermediate arithmetic narrows through a float lane.
class DeviceDouble {
  mlir::OpBuilder &b;
  mlir::Location loc;
  int64_t lanes;
  DeviceWords w;
  using V = mlir::Value;
  V c(int32_t n) { return w.constant(n); }
  V plus(V x, V y);
  V minus(V x, V y);
  V keep(V x, int32_t mask);
  V lt(V x, V y);
  V eq(V x, V y);
  V pick(V test, V x, V y);
  DeviceValue constant(double v);
  DeviceValue magnitude(DeviceValue x);
  DeviceValue negateSign(DeviceValue x);
  DeviceValue applySign(DeviceValue mag, DeviceValue src);
  DeviceValue shiftSticky(DeviceValue x, V places, bool smallHigh = false);
  DeviceValue rounded(DeviceValue x, unsigned places, bool smallHigh = false);
  V nan(DeviceValue magnitude);
  DeviceValue quiet(DeviceValue x);
  std::pair<DeviceValue, DeviceValue> unsignedMul128(DeviceValue x, DeviceValue y);
  DeviceValue fixedMultiplyHalves(DeviceValue x, DeviceValue y, V y0, V y1, V y2, V y3);
  DeviceValue fixedMultiply(DeviceValue x, DeviceValue y);
  DeviceValue fromFixed(DeviceValue x, int fractional);
  DeviceValue toFixed(DeviceValue x, int fractional);
  DeviceValue evalFixedPoly(DeviceValue x, llvm::ArrayRef<int64_t> descendingCoeffs);
  DeviceValue evalFixedClenshaw(DeviceValue s, llvm::ArrayRef<int64_t> coeffs);
  DeviceValue expm1(DeviceValue x);
  DeviceValue log1pSmall(DeviceValue x);
  std::pair<DeviceValue, V> reduceAngle(DeviceValue x);
  std::pair<DeviceValue, DeviceValue> gaussian(DeviceValue a);

public:
  DeviceDouble(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes)
      : b(b), loc(loc), lanes(lanes), w(b, loc, lanes) {}
  /// 1 or 0. An unordered pair gives 0.
  mlir::Value compare(llvm::StringRef code, DeviceValue x, DeviceValue y);
  DeviceValue exp(DeviceValue x);
  DeviceValue log(DeviceValue x);
  DeviceValue tanh(DeviceValue x);
  DeviceValue sqrt(DeviceValue x);
  DeviceValue round(DeviceValue x, llvm::StringRef mode);
  DeviceValue sinCosTan(DeviceValue x, llvm::StringRef code);
  DeviceValue atan(DeviceValue x);
  DeviceValue asinAcos(DeviceValue x, bool cosine);
  DeviceValue erf(DeviceValue x);
  DeviceValue sigmoid(DeviceValue x);
  DeviceValue extend(V x);
  V narrow(DeviceValue x, bool intermediate = false);
  DeviceValue add(DeviceValue x, DeviceValue y, bool subtract = false);
  DeviceValue product(DeviceValue x, DeviceValue y, bool divide = false);
  /// Correctly rounded IEEE-754 RN-even fused multiply-add: x * y + z.
  DeviceValue fma(DeviceValue x, DeviceValue y, DeviceValue z);
  mlir::FailureOr<DeviceValue> scalar(mlir::Operation *op, llvm::StringRef code,
                                     llvm::ArrayRef<DeviceValue> inputs);
};
} // namespace tspc::ir
#endif
