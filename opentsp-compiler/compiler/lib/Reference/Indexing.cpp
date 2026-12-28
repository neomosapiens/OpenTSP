#include "Reference.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::reference {
Extents broadcast(ArrayRef<Tensor> values) {
  Extents dims;
  for (const auto &value : values) {
    if (dims.size() < value.shape.size())
      dims.insert(dims.begin(), value.shape.size() - dims.size(), 1);
    for (auto [axis, size] : llvm::enumerate(value.shape)) {
      auto &extent = dims[dims.size() - value.shape.size() + axis];
      if (extent == 1)
        extent = size;
      else if (size != 1 && size != extent)
        throw Error("invalid broadcast");
    }
  }
  return dims;
}

int64_t broadcastOffset(const Tensor &input, ArrayRef<int64_t> shape, int64_t index) {
  int64_t offset = 0, stride = 1;
  for (int64_t n : llvm::reverse(input.shape)) {
    if (n != 1)
      offset += (index % shape.back()) * stride;
    index /= shape.back();
    shape = shape.drop_back();
    stride *= n;
  }
  return offset;
}

Tensor pointwise(StringRef kind, Type element, ArrayRef<Tensor> inputs) {
  Tensor out(element, broadcast(inputs));
  if (kind == "Less" && inputs[0].element.isInteger(64)) {
    for (int64_t i = 0; i < out.count(); ++i) {
      auto a = inputs[0].read<int64_t>(broadcastOffset(inputs[0], out.shape, i));
      auto b = inputs[1].read<int64_t>(broadcastOffset(inputs[1], out.shape, i));
      out.write<uint8_t>(i, a < b);
    }
    return out;
  }
  if ((kind == "Add" || kind == "Sub" || kind == "Mul") && out.element.isSignlessInteger(64)) {
    for (int64_t i = 0; i < out.count(); ++i) {
      auto a = inputs[0].read<uint64_t>(broadcastOffset(inputs[0], out.shape, i));
      auto b = inputs[1].read<uint64_t>(broadcastOffset(inputs[1], out.shape, i));
      out.write<uint64_t>(i, kind == "Add" ? a + b : kind == "Sub" ? a - b : a * b);
    }
    return out;
  }
  if (!out.element.isF32() || (kind != "Add" && kind != "Sub" && kind != "Mul"))
    throw Error("expected F32 arithmetic");
  for (int64_t i = 0; i < out.count(); ++i) {
    auto a = inputs[0].read<float>(broadcastOffset(inputs[0], out.shape, i));
    auto b = inputs[1].read<float>(broadcastOffset(inputs[1], out.shape, i));
    out.write<float>(i, kind == "Add" ? a + b : kind == "Sub" ? a - b : a * b);
  }
  return out;
}

Tensor gather(Application op, const Tensor &data, const Tensor &indices) {
  int64_t axis = op.integer("axis").value_or(0);
  if (axis < 0)
    axis += int64_t(data.shape.size());
  if (axis < 0 || size_t(axis) >= data.shape.size())
    throw Error("invalid Gather axis");
  auto dims = data.shape;
  int64_t n = dims[axis];
  dims.erase(dims.begin() + axis);
  dims.insert(dims.begin() + axis, indices.shape.begin(), indices.shape.end());
  Tensor out(data.element, dims);
  if (!out.count())
    return out;
  int64_t before = elements(ArrayRef<int64_t>(data.shape).take_front(axis));
  int64_t after = elements(ArrayRef<int64_t>(data.shape).drop_front(axis + 1));
  for (int64_t i = 0; i < before; ++i)
    for (int64_t j = 0; j < indices.count(); ++j) {
      int64_t index = indices.element.isInteger(64) ? indices.read<int64_t>(j) : indices.read<int32_t>(j);
      if (index < -n || index >= n)
        throw Error("Gather index outside axis");
      if (index < 0)
        index += n;
      out.copyFrom((i * indices.count() + j) * after, data, (i * n + index) * after, after);
    }
  return out;
}
} // namespace tspc::reference
