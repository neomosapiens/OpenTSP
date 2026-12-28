#ifndef TSPC_IR_DEVICEVECTORS_H
#define TSPC_IR_DEVICEVECTORS_H
#include "DeviceFloat.h"
#include "DeviceTensor.h"
#include "mlir/Dialect/Math/IR/Math.h"

namespace tspc::ir {
/// Address a static window by output index. A projection constructs lane
/// offsets only. Scalar inputs and intermediates are always device values.
class DeviceVectors {
public:
  using Value = mlir::Value;
  DeviceEmitter &e;
  mlir::OpBuilder &b;
  mlir::Location loc;
  int64_t lanes;
  mlir::VectorType fp, half;
  DeviceFloat real;
  DeviceWords words;
  DeviceVectors(DeviceEmitter &emitter, mlir::Location loc)
      : e(emitter), b(e.b), loc(loc), lanes(e.lanes), fp(mlir::VectorType::get({lanes}, b.getF32Type())),
        half(mlir::VectorType::get({lanes}, b.getF16Type())), real(b, loc, lanes), words(b, loc, lanes) {}

  using Project = llvm::function_ref<int64_t(int64_t)>;
  DeviceValue take(const DeviceTensor &x, int64_t first, int64_t end, Project index) {
    llvm::SmallVector<int64_t> offsets;
    for (int64_t i = first; i < end; ++i)
      offsets.push_back(index(i));
    return x.read(e.moves, loc, offsets);
  }
  Value load(const DeviceTensor &x, int64_t first, int64_t end, Project index) {
    Value result = take(x, first, end, index).low;
    return widen(result);
  }
  Value widen(Value x) {
    if (x.getType() == half)
      return mlir::arith::ExtFOp::create(b, loc, fp, x);
    return x;
  }
  Value roundHalf(Value x) { return widen(mlir::arith::TruncFOp::create(b, loc, half, x)); }
  Value c(float x) { return real.constant(x); }
  Value add(Value x, Value y) { return mlir::arith::AddFOp::create(b, loc, x, y); }
  Value sub(Value x, Value y) { return mlir::arith::SubFOp::create(b, loc, x, y); }
  Value mul(Value x, Value y) { return mlir::arith::MulFOp::create(b, loc, x, y); }
  Value min(Value x, Value y) { return mlir::arith::MinNumFOp::create(b, loc, x, y); }
  Value max(Value x, Value y) { return mlir::arith::MaxNumFOp::create(b, loc, x, y); }
  Value exp(Value x) { return mlir::math::ExpOp::create(b, loc, x); }
  Value tanh(Value x) { return mlir::math::TanhOp::create(b, loc, x); }
  Value select(Value cond, Value x, Value y) { return mlir::arith::SelectOp::create(b, loc, cond, x, y); }
};
} // namespace tspc::ir
#endif
