#ifndef TSPC_IR_DEVICECOMPACT_H
#define TSPC_IR_DEVICECOMPACT_H
#include "DeviceTensor.h"

namespace tspc::ir {
/// Arrays of `size` elements over consecutive vectors, with moves of the whole array.
class DeviceArrays {
public:
  using Value = mlir::Value;
  using Array = llvm::SmallVector<Value>;
  DeviceEmitter &e;
  mlir::OpBuilder &b;
  mlir::Location loc;
  DeviceWords words;
  int64_t lanes, size;
  Value zero;

  DeviceArrays(DeviceEmitter &e, mlir::Location loc, int64_t size)
      : e(e), b(e.b), loc(loc), words(b, loc, e.lanes), lanes(e.lanes), size(size), zero(words.constant(0)) {}
  int64_t vectors() const { return (size + lanes - 1) / lanes; }
  /// The positions plus `base`.
  Array positions(int32_t base = 0);
  /// Element j of the result is element j + `by`, and zero where there is none.
  Array moved(llvm::ArrayRef<Value> x, int64_t by);
  /// 1 for true lanes that belong to the array.
  Array inside(llvm::ArrayRef<Value> flags);
  /// For each element the number of flags up to it. `total` gets the number of all flags.
  Array count(llvm::ArrayRef<Value> flags, Value *total = nullptr);
  /// Zeros take the value of the nearest other element on one side.
  Array fill(Array x, bool fromRight);
  /// The array moved to the right by a runtime distance of at most `limit`. Its last elements must be zero.
  Array delayed(Array x, Value distance, int64_t limit);
};

/// Moves the flagged elements of an array to its front and keeps their order. An element has to move by the number of
/// gaps before it. One step for each bit of this distance, from the lowest, never lets two elements meet.
class DeviceCompaction : public DeviceArrays {
  struct Step {
    int64_t distance;
    Array arrived;
  };
  llvm::SmallVector<Step> steps;
  Array live;

public:
  Value total;
  DeviceCompaction(DeviceEmitter &e, mlir::Location loc, llvm::ArrayRef<Value> flags, int64_t size);
  /// The elements behind the last flagged one are zero.
  Array apply(Array x);
};

/// The first `size` elements in the order of ascending keys, equal keys in the order of their positions.
struct DeviceOrder {
  DeviceTensor keys, values;
  llvm::SmallVector<mlir::Value> positions;
};
DeviceOrder sortByKey(DeviceEmitter &e, mlir::Location loc, const DeviceTensor &keys, const DeviceTensor &values,
                      int64_t size, bool unsignedKey);
} // namespace tspc::ir
#endif
