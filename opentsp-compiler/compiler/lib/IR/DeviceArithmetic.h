#ifndef TSPC_IR_DEVICEARITHMETIC_H
#define TSPC_IR_DEVICEARITHMETIC_H
#include "DeviceDouble.h"
#include "DeviceFloat.h"

namespace tspc::ir {
/// Plain elementwise arithmetic for a typed accumulation lane. Half
/// operands enter f32 before any product, and narrow at the result only.
class DeviceArithmetic {
  mlir::OpBuilder &b;
  mlir::Location loc;
  mlir::Type logical;
  mlir::VectorType accum;
  DeviceWords words;

public:
  DeviceArithmetic(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes, mlir::Type type)
      : b(b), loc(loc), logical(type),
        accum(mlir::VectorType::get({lanes}, (type.isInteger() || type.isF64()) ? mlir::Type(b.getI32Type()) : b.getF32Type())),
        words(b, loc, lanes) {}
  bool supported() const {
    return logical.isF16() || logical.isBF16() || logical.isF32() || logical.isInteger(32) || logical.isInteger(64);
  }
  DeviceValue zero() {
    mlir::Value low = mlir::arith::ConstantOp::create(b, loc, b.getZeroAttr(accum));
    return {low, logical.isInteger(64) || logical.isF64() ? low : mlir::Value()};
  }
  DeviceValue constant(float value) {
    return mlir::Value(mlir::arith::ConstantOp::create(
        b, loc, mlir::DenseElementsAttr::get(accum, b.getF32FloatAttr(value))));
  }
  DeviceValue one() {
    if (logical.isF64())
      return words.integer(INT64_C(0x3ff0000000000000));
    if (logical.isInteger(64))
      return words.integer(1);
    if (logical.isInteger())
      return words.constant(1);
    return constant(1.f);
  }
  DeviceValue extend(DeviceValue value) {
    if (logical.isBF16())
      return DeviceFloat(b, loc, accum.getDimSize(0)).unpackBFloat(value.low);
    if (!logical.isF16())
      return value;
    return mlir::Value(mlir::arith::ExtFOp::create(b, loc, accum, value.low));
  }
  DeviceValue finish(DeviceValue value) {
    if (logical.isBF16())
      return DeviceFloat(b, loc, accum.getDimSize(0)).packBFloat(value.low);
    if (!logical.isF16())
      return value;
    auto narrowed = mlir::VectorType::get(accum.getShape(), logical);
    return mlir::Value(mlir::arith::TruncFOp::create(b, loc, narrowed, value.low));
  }
  DeviceValue add(DeviceValue a, DeviceValue c) {
    if (logical.isF64())
      return DeviceDouble(b, loc, accum.getDimSize(0)).add(a, c);
    if (logical.isInteger())
      return words.plus(a, c);
    return mlir::Value(mlir::arith::AddFOp::create(b, loc, a.low, c.low));
  }
  DeviceValue mul(DeviceValue a, DeviceValue c) {
    if (logical.isF64())
      return DeviceDouble(b, loc, accum.getDimSize(0)).product(a, c);
    if (logical.isInteger())
      return words.product(a, c);
    return mlir::Value(mlir::arith::MulFOp::create(b, loc, a.low, c.low));
  }
};
} // namespace tspc::ir
#endif
