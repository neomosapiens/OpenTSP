#include "DeviceTensor.h"
#include "tspc/Kernel/KernelOps.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::rotary(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape dest,
                                    SmallVectorImpl<DeviceValue> &output) {
  auto program = cast<kernel::ServingOp>(op).getProgram();
  bool interleaved = program.getAs<StringAttr>("kernel") == "rope_interleaved";
  auto type = cast<RankedTensorType>(dest.type);
  if (!type.hasStaticShape() || !type.getRank() || inputs.size() != 3 ||
      llvm::any_of(inputs, [&](const auto &v) { return v.logical != dest.type; }))
    return op->emitOpError("inconsistent rotary operands");
  auto attr = program.getAs<DictionaryAttr>("attributes").getAs<IntegerAttr>("rotary");
  int64_t width = type.getShape().back(), size = attr ? attr.getInt() : width;
  if (size < 0 || size > width || size % 2)
    return op->emitOpError("invalid rotary subspace");
  auto loc = op->getLoc();
  for (int64_t start = 0; start < dest.capacity; start += lanes) {
    SmallVector<int64_t> offsets;
    for (int64_t i = start; i < std::min(dest.capacity, start + lanes); ++i) {
      int64_t pos = i % width, other = i;
      if (interleaved) {
        int64_t tail = pos - (width - size);
        if (tail >= 0)
          other += (tail & 1) ? -1 : 1;
      } else if (pos < size) {
        other += pos < size / 2 ? size / 2 : -size / 2;
      }
      offsets.push_back(other);
    }
    int64_t v = start / lanes;
    auto partner = inputs[0].read(moves, loc, offsets);
    Value first = arith::MulFOp::create(b, loc, inputs[0].low[v], inputs[1].low[v]);
    Value second = arith::MulFOp::create(b, loc, partner.low, inputs[2].low[v]);
    output.emplace_back(Value(arith::AddFOp::create(b, loc, first, second)));
  }
  return success();
}
} // namespace tspc::ir
