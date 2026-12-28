#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::ir {
// Gather a logical view from a linear backing cell. The same primitive
// implements the inverse permutation when publishing a complete write.
void DeviceBlock::remap(Location loc, const DeviceTensor &from, DeviceTensor &to,
                        ArrayRef<int64_t> permutation) {
  if (permutation.empty()) {
    to.low = from.low;
    to.high = from.high;
    return;
  }
  to.low.clear();
  to.high.clear();
  for (int64_t i = 0; i < int64_t(permutation.size()); i += lanes)
    to.append(from.read(device.moves, loc, permutation.drop_front(i).take_front(lanes)));
}

Lowered DeviceBlock::view(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape shape) {
  auto call = cast<kernel::IterateOp>(op);
  auto name = call.getProgram().getAs<StringAttr>("operator");
  if (inputs.size() != 1 || inputs.front().capacity != shape.capacity ||
      getElementTypeOrSelf(inputs.front().logical) != getElementTypeOrSelf(shape.type))
    return op->emitOpError("invalid tensor transfer");
  auto &x = inputs.front();
  DeviceTensor out;
  out.logical = shape.type;
  out.capacity = shape.capacity;
  if (name == "torch.ops.aten.permute.default") {
    auto inType = cast<RankedTensorType>(x.logical), outType = cast<RankedTensorType>(shape.type);
    auto rank = inType.getRank();
    auto dims = cast<DictionaryAttr>(call.getBindings()[1]).getAs<DictionaryAttr>("value");
    auto axes = dims ? dims.getAs<ArrayAttr>("as_ints") : ArrayAttr();
    if (!axes || int64_t(axes.size()) != rank || outType.getRank() != rank)
      return op->emitOpError("invalid axis permutation");
    SmallVector<int64_t> order;
    SmallVector<bool> seen(rank);
    for (auto [i, item] : llvm::enumerate(axes)) {
      auto axis = cast<IntegerAttr>(item).getInt();
      axis = axis < 0 ? axis + rank : axis;
      if (axis < 0 || axis >= rank || seen[axis] || inType.getDimSize(axis) != outType.getDimSize(i))
        return op->emitOpError("inconsistent permuted axis");
      seen[axis] = true;
      order.push_back(axis);
    }
    SmallVector<int64_t> permutation, source(rank);
    for (int64_t i = 0; i < shape.capacity; ++i) {
      auto pos = coordinates(i, outType.getShape());
      for (auto [axis, at] : llvm::zip_equal(order, pos))
        source[axis] = at;
      auto offset = flatten(source, inType.getShape());
      if (failed(offset))
        return op->emitOpError("invalid view address");
      permutation.push_back(*offset);
      out.storage.push_back(x.storage.empty() ? *offset : x.storage[*offset]);
    }
    remap(op->getLoc(), x, out, permutation);
  } else {
    remap(op->getLoc(), x, out, {});
    if (name != "torch.ops.aten.clone.default")
      out.storage = x.storage;
  }
  return DeviceResults{std::move(out)};
}
} // namespace tspc::ir
