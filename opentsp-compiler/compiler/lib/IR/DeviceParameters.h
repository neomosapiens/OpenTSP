#ifndef TSPC_IR_DEVICEPARAMETERS_H
#define TSPC_IR_DEVICEPARAMETERS_H
#include "DeviceTensor.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/Storage.h"
#include <initializer_list>

namespace tspc::ir {
/// Read the same immutable bytes for tensor emission and metadata uses.
/// Never evaluate a producer that depends on any runtime SSA operand.
mlir::FailureOr<llvm::SmallVector<uint64_t>> deviceLiteral(mlir::Value value);

/// Resolved source slots identify optional arguments independently of
/// operand compaction. A projection can also consume a verified IR-0
/// payload that belongs to this occurrence and survived SSA remapping.
class DeviceParameters {
  mlir::Operation *op;
  mlir::DictionaryAttr params;
  mlir::DenseI64ArrayAttr slots;
  llvm::ArrayRef<DeviceTensor> operands;

public:
  explicit DeviceParameters(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> operands = {})
      : op(op),
        params(op && op->getAttrOfType<mlir::DictionaryAttr>("program")
                   ? op->getAttrOfType<mlir::DictionaryAttr>("program").getAs<mlir::DictionaryAttr>("parameters")
                   : mlir::DictionaryAttr{}),
        operands(operands) {
    if (op)
      if (auto binding = op->getAttrOfType<mlir::DictionaryAttr>("tsp.slots"))
        slots = binding.getAs<mlir::DenseI64ArrayAttr>("inputs");
  }
  DeviceParameters(mlir::Operation *, std::initializer_list<DeviceTensor>) = delete;
  int64_t slot(unsigned index) const {
    if (slots)
      return index < slots.size() ? slots[index] : -1;
    return index < op->getNumOperands() ? int64_t(index) : -1;
  }
  float floating(llvm::StringRef key, float fallback) const {
    auto value = params ? params.getAs<mlir::FloatAttr>(key) : mlir::FloatAttr{};
    return value ? float(value.getValueAsDouble()) : fallback;
  }
  double floating64(llvm::StringRef key, double fallback) const {
    auto value = params ? params.getAs<mlir::FloatAttr>(key) : mlir::FloatAttr{};
    return value ? value.getValueAsDouble() : fallback;
  }
  int64_t integer(llvm::StringRef key, int64_t fallback) const {
    auto value = params ? params.getAs<mlir::IntegerAttr>(key) : mlir::IntegerAttr{};
    return value ? value.getInt() : fallback;
  }
  llvm::StringRef text(llvm::StringRef key, llvm::StringRef fallback) const {
    auto value = params ? params.getAs<mlir::StringAttr>(key) : mlir::StringAttr{};
    return value ? value.getValue() : fallback;
  }
  mlir::DenseI64ArrayAttr list(llvm::StringRef key) const {
    return params ? params.getAs<mlir::DenseI64ArrayAttr>(key) : mlir::DenseI64ArrayAttr{};
  }
  mlir::FailureOr<llvm::SmallVector<uint64_t>> bits(unsigned index) const {
    int64_t position = slot(index);
    if (position < 0 || position >= op->getNumOperands())
      return mlir::failure();
    return deviceLiteral(op->getOperand(position));
  }
  mlir::FailureOr<llvm::SmallVector<int64_t>> integers(unsigned index) const {
    int64_t position = slot(index);
    if (position >= 0 && size_t(position) < operands.size()) {
      auto &input = operands[position];
      if (input.integers && input.integers.size() - 1 == input.capacity)
        return llvm::SmallVector<int64_t>(input.integers.asArrayRef().drop_front());
    }
    auto data = bits(index);
    if (mlir::failed(data))
      return mlir::failure();
    auto type = mlir::cast<mlir::RankedTensorType>(op->getOperand(slot(index)).getType());
    auto elem = mlir::dyn_cast<mlir::IntegerType>(type.getElementType());
    if (!elem || elem.getWidth() > 64)
      return mlir::failure();
    llvm::SmallVector<int64_t> values;
    for (uint64_t value : *data)
      values.push_back(llvm::APInt(elem.getWidth(), value).getSExtValue());
    return values;
  }
};

inline llvm::SmallVector<int64_t> coordinates(int64_t flat, llvm::ArrayRef<int64_t> shape) {
  llvm::SmallVector<int64_t> result(shape.size());
  for (size_t i = shape.size(); i--;) {
    result[i] = flat % shape[i];
    flat /= shape[i];
  }
  return result;
}

inline mlir::FailureOr<int64_t> flatten(llvm::ArrayRef<int64_t> index, llvm::ArrayRef<int64_t> shape) {
  if (index.size() != shape.size())
    return mlir::failure();
  int64_t flat = 0;
  for (auto [x, dim] : llvm::zip_equal(index, shape)) {
    if (x < 0 || x >= dim || flat > (INT64_MAX - x) / dim)
      return mlir::failure();
    flat = flat * dim + x;
  }
  return flat;
}
} // namespace tspc::ir
#endif
