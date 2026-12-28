#ifndef TSPC_IR_ELEMENTSTORAGE_H
#define TSPC_IR_ELEMENTSTORAGE_H
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/MathExtras.h"

namespace tspc::ir {
/// The vector ABI carries these logical float codes in low bits of i32.
/// Widen only an arithmetic use, preserving every bit on movement.
inline bool compactFloat(mlir::Type type) {
  return mlir::isa<mlir::Float4E2M1FNType, mlir::Float8E4M3FNType, mlir::Float8E4M3FNUZType,
                   mlir::Float8E5M2Type, mlir::Float8E5M2FNUZType, mlir::Float8E8M0FNUType>(type);
}

inline bool encodedElement(mlir::Type type) {
  if (auto i = mlir::dyn_cast<mlir::IntegerType>(type))
    return !i.isSignlessInteger(32) && llvm::isPowerOf2_32(i.getWidth()) && i.getWidth() <= 64;
  return type.isF64() || type.isBF16() || compactFloat(type);
}
} // namespace tspc::ir
#endif
