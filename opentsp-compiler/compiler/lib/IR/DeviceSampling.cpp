// A source position is static. Its contribution to each scheduled lane
// depends on the live coordinates for that lane, including at borders.
#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceSampling.h"
#include <cmath>

using namespace mlir;
namespace tspc::ir {
namespace {
using Shape = ArrayRef<int64_t>;
struct Sampler : DeviceSampling {
  using DeviceSampling::DeviceSampling;

  // Compare g to the exact rational decision boundary, avoiding an
  // intermediate rounded coordinate. A midpoint belongs to the even tap.
  Value crossed(Value g, int64_t index, int64_t n, bool align) {
    int64_t numerator = 2 * index - n, denominator = n - int64_t(align);
    float threshold = float(double(numerator) / denominator);
    long double scaled = static_cast<long double>(threshold) * denominator;
    if (scaled > numerator || (scaled == numerator && index % 2 == 0))
      threshold = std::nextafter(threshold, -INFINITY);
    return before(c(threshold), g);
  }

  Weights gridAxis(Value g, int64_t n, bool align, StringRef mode, StringRef padding) {
    bool reflect = padding == "reflection", border = padding == "border";
    bool nearest = mode == "nearest";
    if (n == 1 && (align || reflect || border))
      return {c(1)};
    // One period spans four normalized units for both endpoint rules.
    // Shift the grid by whole periods so reflection remains bounded even
    // for large coordinates. The index displacement is always even.
    if (reflect)
      g = sub(g, mul(c(4), real.round(mul(g, c(.25f)), "even")));
    Value point;
    if (!nearest) {
      point = mul(c(.5f), add(mul(g, c(n - align)), c(n - 1)));
      if (border)
        point = min(max(point, c(-1)), c(n));
    }
    int64_t first = reflect ? -n - 2 : !nearest && border ? -2 : 0;
    int64_t end = reflect ? 2 * n + 2 : !nearest && border ? n + 2 : n;
    Weights weights(n);
    Value zero = c(0), one = c(1);
    for (int64_t tap = first; tap < end; ++tap) {
      int64_t target = tap;
      if (reflect) {
        int64_t period = 2 * (n - align);
        target = (tap % period + period) % period;
        if (target >= n)
          target = period - target - !align;
      } else if (border) {
        target = std::clamp<int64_t>(tap, 0, n - 1);
      }
      Value weight;
      if (nearest) {
        weight = border && tap == 0 ? one : select(crossed(g, tap, n, align), one, zero);
        if (!border || tap + 1 != n)
          weight = select(crossed(g, tap + 1, n, align), zero, weight);
      } else {
        auto d = math::AbsFOp::create(b, loc, sub(point, c(tap)));
        weight = filter(d, mode == "cubic" || mode == "bicubic", -.75f);
      }
      auto &old = weights[target];
      old = old ? add(old, weight) : weight;
    }
    return weights;
  }
};
} // namespace

DeviceValue DeviceSampling::sample(const DeviceTensor &src, Shape base, Shape spatial, ArrayRef<Weights> weights,
                   bool nearest) {
  auto elem = cast<RankedTensorType>(src.logical).getElementType();
  DeviceArithmetic data(b, loc, lanes, elem);
  // The initial zero for padding belongs to the transport type.
  // Only an interpolating filter has an arithmetic accumulator.
  DeviceValue sum;
  if (nearest) {
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(src.low.front().getType()));
    sum = {zero, src.high.empty() ? Value() : zero};
  } else {
    sum = data.zero();
  }
  int64_t size = 1;
  for (int64_t n : spatial)
    size *= n;
  for (int64_t i = 0; i < size; ++i) {
    auto p = coordinates(i, spatial);
    Value weight;
    for (auto [axis, k] : llvm::enumerate(p)) {
      Value term = weights[axis][k];
      weight = weight ? mul(weight, term) : term;
    }
    SmallVector<int64_t> offsets(base);
    for (auto &at : offsets)
      at += i;
    auto x = src.read(e.moves, loc, offsets);
    // Zero taps must never let an unrelated NaN affect the result.
    auto absent = words.mask(words.equal(weight, c(0)));
    if (nearest)
      sum = words.select(absent, sum, x);
    else
      sum = words.select(absent, sum, data.add(sum, data.mul(data.extend(x), weight)));
  }
  return nearest ? sum : data.finish(sum);
}

LogicalResult DeviceEmitter::grid(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                  SmallVectorImpl<DeviceValue> &output) {
  if (inputs.size() != 2)
    return op->emitOpError("expected data and grid tensors");
  auto type = cast<RankedTensorType>(inputs[0].logical);
  auto grid = cast<RankedTensorType>(inputs[1].logical);
  auto out = cast<RankedTensorType>(result.type);
  auto in = type.getShape(), g = grid.getShape(), dims = out.getShape();
  if (!type.hasStaticShape() || !grid.hasStaticShape() || !out.hasStaticShape() ||
      in.size() < 3 || in.size() != g.size() || dims.size() != in.size() ||
      in.take_front(2) != dims.take_front(2) || g[0] != in[0] ||
      int64_t(in.size() - 2) != g.back() || dims.drop_front(2) != g.drop_front().drop_back())
    return op->emitOpError("invalid sampling grid or output domain");
  if (!result.capacity)
    return success();
  auto loc = op->getLoc();
  Sampler v(*this, loc);
  DeviceParameters p(op);
  bool align = p.integer("align_corners", 0);
  auto mode = p.text("mode", "linear"), padding = p.text("padding_mode", "zeros");
  auto elem = type.getElementType();
  Type geo = grid.getElementType();
  if ((mode != "nearest" && mode != "bilinear" && mode != "linear" && mode != "cubic" && mode != "bicubic") ||
      (padding != "zeros" && padding != "border" && padding != "reflection") ||
      (mode != "nearest" && !elem.isF32() && !elem.isF16() && !elem.isBF16()) ||
      (!geo.isF32() && !geo.isF16() && !geo.isBF16()) || !inputs[0].capacity)
    return op->emitOpError("unresolved grid filter or scalar domain");
  int64_t row = result.capacity / in[0] / in[1];
  int64_t volume = inputs[0].capacity / in[0] / in[1];
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t end = std::min(start + lanes, result.capacity);
    SmallVector<int64_t> base;
    for (int64_t i = start; i < end; ++i)
      base.push_back((i / row) * volume);
    SmallVector<DeviceSampling::Weights> weights;
    for (size_t axis = 2; axis < in.size(); ++axis) {
      auto coord = v.take(inputs[1], start, end, [&](int64_t i) {
        int64_t point = i / row / in[1] * row + i % row;
        return point * g.back() + int64_t(in.size() - 1 - axis);
      });
      auto x = DeviceArithmetic(b, loc, lanes, geo).extend(coord).low;
      weights.push_back(v.gridAxis(x, in[axis], align, mode, padding));
    }
    output.push_back(v.sample(inputs[0], base, in.drop_front(2), weights, mode == "nearest"));
  }
  return success();
}
} // namespace tspc::ir
