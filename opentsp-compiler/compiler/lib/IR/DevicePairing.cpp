#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::pairing(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                     SmallVectorImpl<DeviceValue> &output) {
  const auto &x = inputs.front();
  auto type = cast<RankedTensorType>(x.logical);
  auto elem = type.getElementType();
  auto loc = op->getLoc();
  DeviceVectors v(*this, loc);
  DeviceParameters p(op);
  DeviceArithmetic math(b, loc, lanes, elem);
  if (result.type != x.logical || !type.hasStaticShape() ||
      (!elem.isF16() && !elem.isBF16() && !elem.isF32()))
    return op->emitOpError("unresolved paired projection domain");
  auto code = singleStep(op);
  if (code == "sigmoid_scale" || code == "swish_gate") {
    bool gate = code == "swish_gate";
    if (inputs.size() != 1 + unsigned(gate) || (gate && inputs[1].logical != x.logical))
      return op->emitOpError("inconsistent gate operands");
    auto alpha = v.c(p.floating("alpha", 1));
    for (size_t i = 0; i < x.low.size(); ++i) {
      auto a = math.extend(x.at(i)).low;
      auto y = v.mul(a, v.real.activation(op, "sigmoid", v.mul(a, alpha)));
      if (gate)
        y = v.mul(y, math.extend(inputs[1].at(i)).low);
      output.push_back(math.finish(y));
    }
    return success();
  }

  bool packed = type.getRank() == 3, indexed = p.slot(3) >= 0;
  if ((!packed && type.getRank() != 4) || inputs.size() != 3 + unsigned(indexed))
    return op->emitOpError("invalid rotation rank or slot count");
  int64_t batches = type.getDimSize(0), tokens = type.getDimSize(packed ? 1 : 2);
  int64_t heads = packed ? p.integer("num_heads", 0) : type.getDimSize(1);
  if (heads < 1 || (packed && type.getDimSize(2) % heads))
    return op->emitOpError("inconsistent rotation head count");
  int64_t width = type.getShape().back() / (packed ? heads : 1);
  int64_t active = p.integer("rotary_embedding_dim", 0);
  if (!active)
    active = width;
  auto cache = cast<RankedTensorType>(inputs[1].logical);
  if (active < 0 || active > width || active % 2 || inputs[2].logical != cache ||
      cache.getRank() != (indexed ? 2 : 3) || cache.getElementType() != elem ||
      cache.getShape().back() != active / 2)
    return op->emitOpError("invalid rotation dimension or cache");
  auto aligned = RankedTensorType::get({batches, tokens, active / 2}, elem);
  DeviceTensor rows[2];
  if (indexed) {
    const auto &ids = inputs[3];
    if (ids.logical != RankedTensorType::get({batches, tokens}, b.getI64Type()))
      return op->emitOpError("invalid rotation positions");
    // Indirect once per token. All heads share the gathered rows. The
    // position domain excludes negative indices, unlike ordinary Gather.
    for (int i = 0; i < 2; ++i) {
      SmallVector<DeviceValue> values;
      DeviceShape domain{aligned, aligned.getNumElements()};
      if (failed(indexedRows(op, inputs[1 + i], ids, domain, values, 0, nullptr, false)))
        return failure();
      rows[i].logical = aligned;
      rows[i].capacity = domain.capacity;
      for (auto value : values)
        rows[i].append(value);
    }
  } else if (cache != aligned)
    return op->emitOpError("rotation cache is not aligned to batch and token axes");

  bool adjacent = p.integer("interleaved", 0);
  for (int64_t first = 0; first < result.capacity; first += lanes) {
    SmallVector<int64_t> partner, position;
    SmallVector<bool> left(lanes), rotating(lanes);
    for (int64_t i = first; i < std::min(first + lanes, result.capacity); ++i) {
      int64_t j = i % width, row = i / width;
      int64_t token = packed ? row / heads : row / tokens / heads * tokens + row % tokens;
      bool live = j < active;
      bool firstInPair = adjacent ? !(j % 2) : j < active / 2;
      left[i - first] = firstInPair;
      rotating[i - first] = live;
      int64_t distance = adjacent ? 1 : active / 2;
      partner.push_back(live ? i + (firstInPair ? distance : -distance) : i);
      position.push_back(token * (active / 2) + (live ? (adjacent ? j / 2 : j % (active / 2)) : 0));
    }
    auto mask = [&](ArrayRef<bool> flags) -> Value {
      auto t = VectorType::get({lanes}, b.getI1Type());
      return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(t, flags));
    };
    auto load = [&](int i) {
      auto &t = indexed ? rows[i] : inputs[1+i];
      return math.extend(t.read(moves, loc, position)).low;
    };
    auto raw = x.at(first / lanes);
    Value a = v.mul(math.extend(raw).low, load(0));
    Value d = v.mul(math.extend(x.read(moves, loc, partner)).low, load(1));
    auto rotated = math.finish(v.select(mask(left), v.sub(a, d), v.add(a, d)));
    output.push_back(v.words.select(mask(rotating), rotated, raw));
  }
  return success();
}
} // namespace tspc::ir
