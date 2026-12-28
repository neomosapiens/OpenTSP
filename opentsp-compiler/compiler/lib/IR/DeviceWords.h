#ifndef TSPC_IR_DEVICEWORDS_H
#define TSPC_IR_DEVICEWORDS_H
#include "DeviceMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace tspc::ir {
/// Integer operations on the target's 32-bit words. Carry and the upper
/// half of a product are computed on the chip for each active lane.
class DeviceWords {
  mlir::OpBuilder &b;
  mlir::Location loc;
  mlir::VectorType type;
  mlir::Value add(mlir::Value x, mlir::Value y);
  mlir::Value sub(mlir::Value x, mlir::Value y);
  mlir::Value mul(mlir::Value x, mlir::Value y);
  mlir::Value widen(mlir::Value v);
  mlir::Value unsignedLess(mlir::Value x, mlir::Value y);
  DeviceValue fromFloat(mlir::Value value);
  mlir::Value highProduct(mlir::Value x, mlir::Value y);

public:
  DeviceWords(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes)
      : b(b), loc(loc), type(mlir::VectorType::get({lanes}, b.getI32Type())) {}

  mlir::Value toFloat(DeviceValue value, bool isUnsigned, bool intermediate = false);

  mlir::Value lowHalf(mlir::Value x);
  mlir::Value highHalf(mlir::Value x);
  mlir::Value rightNonNeg(mlir::Value value, unsigned bits);
  DeviceValue shiftRightSmallHigh(DeviceValue value, unsigned count);
  DeviceValue fullProductHalves(mlir::Value x, mlir::Value a, mlir::Value b1,
                                mlir::Value y, mlir::Value c, mlir::Value d);
  mlir::Value constant(int32_t x);
  DeviceValue product(DeviceValue x, DeviceValue y);
  DeviceValue divide(DeviceValue x, DeviceValue y, mlir::IntegerType type, bool remainder, bool fmod);
  DeviceValue plus(DeviceValue x, DeviceValue y);
  DeviceValue integer(int64_t x);
  /// One 64-bit integer per lane.
  DeviceValue integers(mlir::ArrayRef<int64_t> x);
  mlir::Value equal(DeviceValue a, DeviceValue c);
  mlir::Value mask(mlir::Value predicate);
  mlir::Value predicate(mlir::Value mask);
  DeviceValue select(mlir::Value mask, DeviceValue x, DeviceValue y);
  mlir::Value less(DeviceValue x, DeviceValue y, bool isUnsigned = false);
  mlir::Value right(mlir::Value value, unsigned bits);
  DeviceValue shift(DeviceValue value, unsigned count, bool left);
  DeviceValue shiftBy(DeviceValue value, DeviceValue count, bool left);
  DeviceValue negate(DeviceValue value);
  std::pair<DeviceValue, mlir::Value> normalize(DeviceValue value);
  mlir::FailureOr<DeviceValue> bitwise(mlir::Operation *op, llvm::StringRef code,
                                      llvm::ArrayRef<DeviceValue> args, mlir::IntegerType type);
  DeviceValue truncate(mlir::IntegerType target, DeviceValue value);
  mlir::FailureOr<DeviceValue> convert(mlir::Operation *op, mlir::Type source, mlir::Type target, DeviceValue value);
  mlir::FailureOr<DeviceValue> wide(mlir::Operation *op, llvm::StringRef code, llvm::ArrayRef<DeviceValue> args);
};
} // namespace tspc::ir
#endif
