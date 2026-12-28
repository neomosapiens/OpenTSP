#include "DeviceFloat.h"
#include "DeviceTensor.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;
namespace tspc::ir {
// A lane accumulates one output element. The mandatory implementation
// uses only vector instructions, including the dot over runtime weights.
LogicalResult DeviceEmitter::quantized(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape dest,
                                       SmallVectorImpl<DeviceValue> &output) {
  auto program = cast<kernel::ServingOp>(op).getProgram();
  auto name = program.getAs<StringAttr>("kernel");
  int64_t group = program.getAs<DictionaryAttr>("attributes").getAs<IntegerAttr>("group_size").getInt();
  bool fixed = name == "quantized_linear", grouped = name == "quantized_linear_groupwise";
  const auto &x = inputs[0], &w = inputs[1], &scale = inputs[2];
  auto weight = cast<RankedTensorType>(w.logical);
  auto data = cast<RankedTensorType>(x.logical);
  auto scales = cast<RankedTensorType>(scale.logical);
  auto type = cast<RankedTensorType>(dest.type);
  if (!weight.hasStaticShape() || !data.hasStaticShape() || !scales.hasStaticShape() ||
      weight.getRank() != 2 || data.getRank() < 1 || scales.getRank() != 2 || group < 1 ||
      !type.getElementType().isF32() || !data.getElementType().isF32() ||
      !weight.getElementType().isSignlessInteger(8) || !scales.getElementType().isF32())
    return op->emitOpError("invalid grouped linear input domain");
  int64_t k = weight.getDimSize(1), n = weight.getDimSize(0);
  if (k != data.getShape().back() || scales.getDimSize(1) != n ||
      scales.getDimSize(0) != k / group + (k % group != 0) || type.getRank() != data.getRank() ||
      type.getShape().back() != n || type.getShape().drop_back() != data.getShape().drop_back() ||
      (fixed && (inputs.size() != 4 || inputs[3].capacity != 2)))
    return op->emitOpError("inconsistent grouped linear bindings");

  auto loc = op->getLoc();
  DeviceFloat fp(b, loc, lanes);
  DeviceWords words(b, loc, lanes);
  auto real = VectorType::get({lanes}, b.getF32Type());
  auto integer = VectorType::get({lanes}, b.getI32Type());
  auto mul = [&](Value a, Value c) -> Value { return arith::MulFOp::create(b, loc, a, c); };
  for (int64_t first = 0; first < dest.capacity; first += lanes) {
    SmallVector<int64_t> row, col;
    for (int64_t i = first; i < std::min(first + lanes, dest.capacity); ++i) {
      row.push_back(i / n);
      col.push_back(i % n);
    }
    auto take = [&](const DeviceTensor &source, ArrayRef<int64_t> keys, int64_t stride, int64_t offset) {
      SmallVector<int64_t> elements;
      for (auto key : keys)
        elements.push_back(key * stride + offset);
      return source.read(moves, loc, elements).low;
    };
    auto activation = [&](int64_t j) { return take(x, row, k, j); };
    Value factor, reciprocal;
    auto parameters = [&](int64_t start, int64_t end) {
      Value maximum = fp.constant(0.f);
      for (int64_t j = start; j < end; ++j) {
        Value absolute = math::AbsFOp::create(b, loc, activation(j));
        maximum = arith::MaxNumFOp::create(b, loc, maximum, absolute);
      }
      factor = arith::MaxNumFOp::create(b, loc, mul(maximum, fp.constant(1.f / 127)), fp.constant(0x1p-120f));
      Value root = math::RsqrtOp::create(b, loc, factor);
      reciprocal = mul(root, root);
    };
    if (fixed) {
      factor = take(inputs[3], row, 0, 0);
      reciprocal = take(inputs[3], row, 0, 1);
    } else if (!grouped) {
      parameters(0, k);
    }
    Value low = fp.constant(-127.f), high = fp.constant(127.f);
    Value total = fp.constant(0.f);
    for (int64_t start = 0; start < k;) {
      int64_t end = start + std::min(group, k - start);
      if (grouped)
        parameters(start, end);
      Value dot = words.constant(0);
      for (int64_t j = start; j < end; ++j) {
        // Clipping at integral endpoints commutes with nearest-even
        // rounding. It also keeps the hardware conversion in range.
        Value scaled = mul(activation(j), reciprocal);
        Value clipped = arith::MaxNumFOp::create(b, loc, scaled, low);
        clipped = arith::MinNumFOp::create(b, loc, clipped, high);
        Value code = tile::ConvertOp::create(b, loc, integer, clipped);
        Value term = arith::MulIOp::create(b, loc, code, take(w, col, k, j));
        dot = arith::AddIOp::create(b, loc, dot, term);
      }
      Value partial = arith::SIToFPOp::create(b, loc, real, dot);
      Value weighted = mul(partial, take(scale, col, 1, (start / group) * n));
      total = arith::AddFOp::create(b, loc, total, mul(weighted, factor));
      start = end;
    }
    output.emplace_back(total);
  }
  return success();
}
} // namespace tspc::ir
