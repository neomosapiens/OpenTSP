#ifndef TSPC_IR_DEVICEFLOAT_H
#define TSPC_IR_DEVICEFLOAT_H
#include "DeviceWords.h"

namespace tspc::ir {
/// Operations with explicit rounding on binary32 vector lanes. Integer
/// representations do not cross a logical float port.
class DeviceFloat {
  mlir::OpBuilder &b;
  mlir::Location loc;
  mlir::VectorType fp, word;
  DeviceWords words;
  mlir::Value c(int32_t x) { return words.constant(x); }
  mlir::Value add(mlir::Value x, mlir::Value y);
  mlir::Value sub(mlir::Value x, mlir::Value y);
  mlir::Value mul(mlir::Value x, mlir::Value y);
  mlir::Value lt(mlir::Value x, mlir::Value y);
  mlir::Value eq(mlir::Value x, mlir::Value y);
  mlir::Value pick(mlir::Value test, mlir::Value x, mlir::Value y);
  mlir::Value bits(mlir::Value x);
  mlir::Value real(mlir::Value x);
  mlir::Value keep(mlir::Value x, int32_t mask);

public:
  std::pair<mlir::Value, mlir::Value> reduceAngle(mlir::Value x);
  std::pair<mlir::Value, mlir::Value> normalize(mlir::Value magnitude);
  DeviceFloat(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes)
      : b(b), loc(loc), fp(mlir::VectorType::get({lanes}, b.getF32Type())),
        word(mlir::VectorType::get({lanes}, b.getI32Type())), words(b, loc, lanes) {}
  mlir::Value constant(float x);
  mlir::Value unpackBFloat(mlir::Value code);
  mlir::Value packBFloat(mlir::Value value);
  mlir::Value unpackCompact(mlir::Type type, mlir::Value code);
  mlir::Value packCompact(mlir::Type type, mlir::Value value, bool saturate, llvm::StringRef mode);
  mlir::Value divide(mlir::Value a, mlir::Value d);
  mlir::Value sqrt(mlir::Value x);
  mlir::Value log(mlir::Value x);
  mlir::Value logMass(mlir::Value x);
  mlir::Value activation(mlir::Operation *op, llvm::StringRef code, mlir::Value x, mlir::Value y = {});
  mlir::Value round(mlir::Value x, llvm::StringRef mode);
  mlir::Value isInf(mlir::Value x, bool negative, bool positive);
  mlir::Value isNaN(mlir::Value x);
};
} // namespace tspc::ir
#endif
