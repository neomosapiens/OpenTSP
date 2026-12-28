// Independent scalar implementation of the grouped integer linear contract.
#include "Serving.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
struct Parameters {
  float scale, reciprocal;
};

Parameters dynamic(const Tensor &x, int64_t start, int64_t count, StageTrace trace) {
  float maximum = 0;
  for (int64_t i = start; i < start + count; ++i)
    maximum = std::max(maximum, std::abs(x.read<float>(i)));
  float scale = std::max(maximum * (1.0f / 127), 0x1p-120f);
  float root = float(1.0 / std::sqrt(double(scale)));
  trace.floats("absolute_max", {maximum});
  trace.floats("reciprocal_scale", {scale, root * root});
  return {scale, root * root};
}

int32_t quantized(float value) {
  if (std::isnan(value))
    throw Error("nonfinite grouped-linear input");
  value = std::clamp(value, -127.f, 127.f);
  int32_t lo = int32_t(std::floor(value));
  float residual = value - lo;
  return lo + (residual > .5f || (residual == .5f && lo % 2 != 0));
}
} // namespace

Tensor groupedLinear(source::ServingCall call, ArrayRef<Tensor> args, json::Array &codes, StageTrace trace) {
  const Tensor &x = args[0], &weights = args[1], &scales = args[2];
  auto groupAttr = call.attributes ? call.attributes.getAs<IntegerAttr>("group_size") : IntegerAttr();
  if (!groupAttr)
    throw Error("missing or malformed group_size on grouped linear");
  int64_t group = groupAttr.getInt();
  bool perGroup = call.name.ends_with("_groupwise");
  int64_t k = x.shape.back(), n = weights.shape[0];
  if (!k || group <= 0 || weights.shape[1] != k || scales.shape != Extents{(k - 1) / group + 1, n})
    throw Error("inconsistent grouped-linear dimensions");
  auto shape = x.shape;
  shape.back() = n;
  Tensor out(x.element, shape);
  for (int64_t row = 0; row < x.count() / k; ++row) {
    Parameters p{};
    if (call.name == "quantized_linear") {
      p = {args[3].read<float>(0), args[3].read<float>(1)};
      if (!std::isfinite(p.scale) || p.scale <= 0 || !std::isfinite(p.reciprocal) ||
          p.reciprocal != 1.0f / p.scale)
        throw Error("inconsistent grouped-linear activation parameters");
    } else if (!perGroup) {
      p = dynamic(x, row * k, k, trace);
    }
    int64_t g = 0;
    for (int64_t start = 0; start < k; ++g) {
      int64_t count = std::min(group, k - start);
      if (perGroup)
        p = dynamic(x, row * k + start, count, trace);
      std::vector<int64_t> q(count);
      for (int64_t j = 0; j < count; ++j) {
        q[j] = quantized(x.read<float>(row * k + start + j) * p.reciprocal);
        codes.push_back(q[j]);
      }
      trace.integers("round_clip", q);
      SmallVector<int64_t> dots;
      SmallVector<float> partial;
      for (int64_t column = 0; column < n; ++column) {
        uint32_t bits = 0;
        for (int64_t j = 0; j < count; ++j)
          bits += uint32_t(q[j] * weights.read<int8_t>(column * k + start + j));
        int64_t total = bits <= INT32_MAX ? int64_t(bits) : int64_t(bits) - (int64_t(1) << 32);
        float scaled = float(total) * scales.read<float>(g * n + column);
        dots.push_back(total);
        partial.push_back(scaled);
        auto offset = row * n + column;
        out.write<float>(offset, out.read<float>(offset) + scaled * p.scale);
      }
      trace.integers("integer_dot", dots);
      trace.floats("scale_weight", partial);
      trace.record("scale_activation", out, row * n, n);
      start += count;
    }
  }
  return out;
}
} // namespace tspc::reference
