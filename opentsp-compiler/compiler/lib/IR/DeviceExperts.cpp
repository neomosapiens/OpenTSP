#include "DeviceVectors.h"
#include "tspc/Kernel/KernelOps.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::experts(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape dest,
                                     SmallVectorImpl<DeviceValue> &output) {
  auto opts = cast<kernel::ServingOp>(op).getProgram().getAs<DictionaryAttr>("attributes");
  auto getFlag = [&](StringRef name, bool fallback) {
    auto attr = opts.getAs<BoolAttr>(name);
    return attr ? attr.getValue() : fallback;
  };
  auto parameter = [&](StringRef name) {
    auto attr = opts.getAs<FloatAttr>(name);
    return attr ? float(attr.getValueAsDouble()) : 0.f;
  };
  bool pre = getFlag("pre_scale", false), round = getFlag("round_f16", true);
  auto activation = opts.getAs<StringAttr>("act");
  bool situ = activation && activation.getValue() == "situ";
  float p0 = parameter("act_p0"), p1 = parameter("act_p1");
  auto x = cast<RankedTensorType>(inputs[0].logical), mix = cast<RankedTensorType>(inputs[1].logical);
  auto up = cast<RankedTensorType>(inputs[2].logical), down = cast<RankedTensorType>(inputs[3].logical);
  if (x.getRank() != 2 || mix.getRank() != 2 || up.getRank() != 3 || down.getRank() != 3 ||
      !x.hasStaticShape() || !mix.hasStaticShape() || !up.hasStaticShape() || !down.hasStaticShape() ||
      x != dest.type || !x.getElementType().isF32() || !mix.getElementType().isF32() ||
      !(up.getElementType().isF16() || up.getElementType().isF32()) || down.getElementType() != up.getElementType())
    return op->emitOpError("unsupported expert vector domain");
  int64_t batch = x.getDimSize(0), width = x.getDimSize(1);
  int64_t count = mix.getDimSize(1), inner = down.getDimSize(2);
  if (mix.getDimSize(0) != batch || up.getDimSize(0) != count || down.getDimSize(0) != count ||
      up.getDimSize(1) != 2 * __int128(inner) || down.getDimSize(1) != width || up.getDimSize(2) != width ||
      __int128(inputs[1].capacity) * inner > INT64_MAX || (situ && p0 <= 0))
    return op->emitOpError("inconsistent expert dimensions or activation");
  auto loc = op->getLoc();
  DeviceVectors v(*this, loc);
  DeviceTensor hidden;
  int64_t size = inputs[1].capacity * inner;
  auto half = [&](Value x) { return round ? v.roundHalf(x) : x; };
  for (int64_t first = 0; first < size; first += lanes) {
    auto end = std::min(first + lanes, size);
    Value gate = v.c(0), value = gate;
    for (int64_t d = 0; d < width; ++d) {
      auto a = v.load(inputs[0], first, end, [&](int64_t i) { return i / inner / count * width + d; });
      a = half(a);
      auto dot = [&](Value sum, int64_t side) {
        auto weight = v.load(inputs[2], first, end, [&](int64_t i) {
          return ((i / inner % count * 2 + side) * inner + i % inner) * width + d;
        });
        return v.add(sum, v.mul(a, weight));
      };
      gate = dot(gate, 0);
      value = dot(value, 1);
    }
    if (!situ && p0 > 0) {
      gate = v.min(gate, v.c(p0));
      value = v.min(v.max(value, v.c(-p0)), v.c(p0));
    }
    Value denom = v.add(v.c(1), v.exp(arith::NegFOp::create(b, loc, gate)));
    auto sigmoid = v.real.divide(v.c(1), denom);
    if (situ) {
      auto bounded = [&](Value x, float p) { return v.mul(v.c(p), v.tanh(v.mul(x, v.c(1.f / p)))); };
      gate = bounded(gate, p0);
      if (p1 > 0)
        value = bounded(value, p1);
    }
    Value h = v.mul(v.mul(gate, sigmoid), value);
    if (pre)
      h = v.mul(h, v.load(inputs[1], first, end, [&](int64_t i) { return i / inner; }));
    hidden.append(half(h));
  }
  for (int64_t first = 0; first < dest.capacity; first += lanes) {
    auto end = std::min(first + lanes, dest.capacity);
    Value total = v.c(0);
    for (int64_t expert = 0; expert < count; ++expert) {
      auto route = [&](int64_t i) { return i / width * count + expert; };
      Value dot = v.c(0);
      for (int64_t j = 0; j < inner; ++j) {
        Value h = v.load(hidden, first, end, [&](int64_t i) { return route(i) * inner + j; });
        Value w = v.load(inputs[3], first, end, [&](int64_t i) {
          return (expert * width + i % width) * inner + j;
        });
        dot = v.add(dot, v.mul(h, w));
      }
      if (!pre)
        dot = v.mul(dot, v.load(inputs[1], first, end, route));
      total = v.add(total, dot);
    }
    output.emplace_back(total);
  }
  return success();
}
} // namespace tspc::ir
