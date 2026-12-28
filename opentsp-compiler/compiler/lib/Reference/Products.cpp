#include "Operators.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor determinant(const Tensor &x) {
  if (x.shape.size() < 2 || x.shape.back() != x.shape[x.shape.size() - 2])
    throw Error("expected square matrices");
  Tensor out(x.element, Extents(Dims(x.shape).drop_back(2)));
  auto n = x.shape.back();
  if (!out.count())
    return out;
  std::vector<Real> a(elements({n, n}));
  for (int64_t row = 0; row < out.count(); ++row) {
    for (size_t i = 0; i < a.size(); ++i)
      a[i] = number(x, row * a.size() + i);
    Real value = 1;
    for (int64_t i = 0; i < n; ++i) {
      int64_t pivot = i;
      for (int64_t j = i + 1; j < n; ++j)
        if (std::abs(a[j*n+i]) > std::abs(a[pivot*n+i]))
          pivot = j;
      if (!a[pivot*n+i]) {
        value = 0;
        break;
      }
      if (i != pivot) {
        for (int64_t k = i; k < n; ++k)
          std::swap(a[i*n+k], a[pivot*n+k]);
        value = -value;
      }
      value *= a[i*n+i];
      for (int64_t j = i + 1; j < n; ++j) {
        auto ratio = a[j*n+i] / a[i*n+i];
        for (int64_t k = i + 1; k < n; ++k)
          a[j*n+k] -= ratio * a[i*n+k];
      }
    }
    put(out, row, value);
  }
  return out;
}

Results dynamicScale(Call call) {
  auto &x = call.inputs[0];
  float lo = 0, hi = 0;
  for (int64_t i = 0; i < x.count(); ++i) {
    auto v = x.read<float>(i);
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  float s = (hi - lo) / 255;
  if (s == 0) s = 1;
  auto z = std::nearbyint(std::clamp(-lo / s, 0.f, 255.f));
  Tensor scale(x.element, {}), zero(call.element, {}), codes(call.element, x.shape);
  put(scale, 0, s);
  put(zero, 0, z);
  for (int64_t i = 0; i < x.count(); ++i)
    put(codes, i, std::clamp(std::nearbyint(x.read<float>(i) / s) + z, 0.f, 255.f));
  return {codes, scale, zero};
}

Real param(const Tensor *parameter, const Tensor &t, int64_t i, bool row, Real fallback) {
  if (!parameter) return fallback;
  if (parameter->count() == 1) return number(*parameter, 0);
  if (parameter->shape.size() == 1 && row && t.shape.size() > 1)
    return number(*parameter, i / t.shape.back() % t.shape[t.shape.size() - 2]);
  if (parameter->shape.size() > t.shape.size())
    throw Error("invalid quantized parameter rank");
  return number(*parameter, broadcastOffset(*parameter, t.shape, i));
}
} // namespace

Results products(Call call) {
  if (call.name == "Det") return {determinant(call.inputs[0])};
  if (call.name == "DynamicQuantizeLinear") return dynamicScale(call);
  bool rescale = call.name == "QLinearMatMul";
  Type accum = IntegerType::get(call.element.getContext(), 32);
  auto adjust = [&](const Tensor &x, const Tensor *zero, bool row) {
    Tensor out(accum, x.shape);
    for (int64_t i = 0; i < x.count(); ++i)
      put(out, i, number(x, i) - param(zero, x, i, row, 0));
    return out;
  };
  auto a = adjust(call.inputs[0], call.slot(2), true);
  auto b = adjust(call.inputs[rescale ? 3 : 1], call.slot(rescale ? 5 : 3), false);
  auto result = matmul({a, b}, accum);
  if (!rescale)
    return {result};
  Tensor out(call.element, result.shape);
  Real lo = cast<IntegerType>(out.element).isUnsigned() ? 0 : -128;
  for (int64_t i = 0; i < out.count(); ++i) {
    auto value = [&](int slot, bool row) { return param(call.slot(slot), out, i, row, 1); };
    auto factor = value(1, true) * value(4, false) / value(6, false);
    auto code = std::nearbyint(number(result, i) * factor) + value(7, false);
    put(out, i, std::clamp(code, lo, lo + 255));
  }
  return {out};
}
} // namespace tspc::reference
