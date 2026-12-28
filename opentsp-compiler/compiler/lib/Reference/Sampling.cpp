// Separable resampling. Coordinates, filter support, border handling and
// quantization of the final sample are independent choices.
#include "Operators.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
struct Tap { int64_t index; Real weight; };
using Filter = SmallVector<Tap, 4>;
using Filters = SmallVector<Filter, 4>;

Real cubic(Real d, Real a) {
  if (d <= 1) return ((a + 2) * d - (a + 3)) * d * d + 1;
  if (d < 2) return ((a * d - 5 * a) * d + 8 * a) * d - 4 * a;
  return 0;
}

int64_t mapped(int64_t i, int64_t n, StringRef padding, bool aligned) {
  if (n <= 0) throw Error("cannot sample empty axis");
  if (i >= 0 && i < n) return i;
  if (padding == "zeros") return -1;
  if (padding == "border" || n == 1) return i < 0 ? 0 : n - 1;
  if (padding != "reflection") throw Error("unknown sampling border");
  auto cycle = __int128(2) * (n - int(aligned));
  auto j = (i % cycle + cycle) % cycle;
  return j < n ? j : cycle - j - int(!aligned);
}

Filter support(Real x, int64_t n, StringRef mode, StringRef rounding, StringRef padding,
               Real a, Real stretch, bool exclude, bool aligned) {
  if (!std::isfinite(x) || std::abs(x) + stretch * 2 >= INT64_MAX)
    throw Error("sample coordinate out of range");
  if (mode == "nearest") {
    auto nearest = rounding == "floor" ? std::floor(x) : rounding == "ceil" ? std::ceil(x) :
                   rounding == "even" ? std::nearbyint(x) :
                   rounding == "round_prefer_floor" ? std::ceil(x - .5L) : std::floor(x + .5L);
    return {{mapped(nearest, n, padding, aligned), 1}};
  }
  bool spline = mode == "cubic" || mode == "bicubic";
  auto reach = stretch * (spline ? 2 : 1);
  Filter terms;
  Real total = 0;
  for (int64_t i = std::ceil(x - reach); i <= std::floor(x + reach); ++i) {
    if (exclude && (i < 0 || i >= n))
      continue;
    Real distance = std::abs(x - i) / stretch;
    auto w = spline ? cubic(distance, a) : std::max(Real(0), 1 - distance);
    if (w == 0) continue;
    terms.push_back({mapped(i, n, padding, aligned), w});
    total += w;
  }
  if (!total)
    throw Error("sample has no contributing taps");
  for (auto &term : terms)
    term.weight /= total;
  return terms;
}

void sampleAt(const Tensor &x, Tensor &out, int64_t dest, ArrayRef<Filter> filters) {
  if (llvm::all_of(filters, [](const Filter &f) { return f.size() == 1; })) {
    int64_t j = 0;
    for (auto [d, f] : llvm::enumerate(filters)) {
      if (f.front().index < 0) return;
      j = j * x.shape[d] + f.front().index;
    }
    out.copyFrom(dest, x, j, 1);
    return;
  }
  // Enumerate the Cartesian product without recursion on the input rank.
  Extents cursor(filters.size(), 0);
  Real sum = 0;
  while (true) {
    int64_t j = 0;
    Real weight = 1;
    for (auto [d, f] : llvm::enumerate(filters)) {
      auto tap = f[cursor[d]];
      if (tap.index < 0) {
        weight = 0;
        break;
      }
      j = j * x.shape[d] + tap.index;
      weight *= tap.weight;
    }
    if (weight) sum += number(x, j) * weight;
    size_t d = filters.size();
    while (d && ++cursor[d - 1] == int64_t(filters[d - 1].size()))
      cursor[--d] = 0;
    if (!d) break;
  }
  put(out, dest, sum);
}

Tensor grid(Call call, const Tensor &x) {
  auto &g = call.inputs[1];
  if (x.shape.size() < 3 || x.shape.size() != g.shape.size() ||
      g.shape.back() != int64_t(x.shape.size() - 2) || x.shape.front() != g.shape.front())
    throw Error("incorrect sample grid dimensions");
  auto dims = g.shape;
  dims.pop_back();
  dims.insert(dims.begin() + 1, x.shape[1]);
  bool aligned = call.integer("align_corners");
  auto mode = call.text("mode", "linear"), padding = call.text("padding_mode", "zeros");
  Tensor out(x.element, dims);
  int64_t row = elements(Dims(dims).drop_front(2));
  for (int64_t i = 0; i < out.count(); ++i) {
    auto p = positions(dims, i);
    Filters filters{{{p[0], 1}}, {{p[1], 1}}};
    for (size_t d = 2; d < dims.size(); ++d) {
      auto v = number(g, (p[0] * row + i % row) * g.shape.back() + (dims.size() - 1 - d));
      int64_t n = x.shape[d];
      Real point = ((v + 1) * (n - int(aligned)) - int(!aligned)) / 2;
      filters.push_back(support(point, n, mode, "even", padding, -.75L, 1, false, aligned));
    }
    sampleAt(x, out, i, filters);
  }
  return out;
}

Tensor resize(Call call, const Tensor &x) {
  bool legacy = call.name == "Upsample" || call.op.revision <= 10;
  auto scales = call.slot(legacy ? 1 : 2), sizes = call.slot(3), roi = legacy ? nullptr : call.slot(1);
  if (scales && !scales->count()) scales = nullptr;
  if (sizes && !sizes->count()) sizes = nullptr;
  if (roi && !roi->count()) roi = nullptr;
  auto dims = x.shape;
  auto axes = call.array("axes", sequence(dims.size()));
  auto policy = call.text("keep_aspect_ratio_policy", "stretch");
  auto mode = call.text("mode", "nearest");
  auto coord = call.text("coordinate_transformation_mode", legacy ? "asymmetric" : "half_pixel");
  auto rounding = call.text("nearest_mode", legacy ? "floor" : "round_prefer_floor");
  auto a = call.scalar("cubic_coeff_a", -.75f);
  bool exclude = call.integer("exclude_outside"), antialias = call.integer("antialias");
  if ((!sizes && !scales) || (sizes && scales))
    throw Error("ambiguous resize extents");
  SmallVector<Real> factors;
  for (auto [i, d] : llvm::enumerate(axes)) {
    auto n = dims[axis(d, dims.size())];
    Real scale = scales ? number(*scales, i) : n ? number(*sizes, i) / n : 0;
    if (scale < 0 || !std::isfinite(scale)) throw Error("invalid resize scale");
    factors.push_back(scale);
  }
  if (policy != "stretch" && !factors.empty()) {
    auto bounds = std::minmax_element(factors.begin(), factors.end());
    auto common = policy == "not_larger" ? *bounds.first : *bounds.second;
    std::fill(factors.begin(), factors.end(), common);
  }
  for (auto [i, d] : llvm::enumerate(axes)) {
    auto k = axis(d, dims.size());
    Real n = factors[i] * dims[k];
    if (sizes) n = policy == "stretch" ? number(*sizes, i) : std::round(n);
    if (!(n >= 0 && n <= INT64_MAX)) throw Error("invalid resize dimension");
    dims[k] = int64_t(n);
  }
  Tensor out(x.element, dims);
  for (int64_t i = 0; i < out.count(); ++i) {
    auto p = positions(dims, i);
    Filters filters;
    for (auto j : p) filters.push_back({{j, 1}});
    bool outside = false;
    for (auto [j, d] : llvm::enumerate(axes)) {
      auto k = axis(d, dims.size());
      auto n = x.shape[k];
      auto scale = factors[j];
      auto width = scale * n;
      auto v = (p[k] + .5L) / scale - .5L;
      if (coord == "asymmetric") v = p[k] / scale;
      else if (coord == "align_corners")
        v = width > 1 ? Real(p[k]) * (n - 1) / (width - 1) : 0;
      else if (coord == "pytorch_half_pixel") v = width == 1 ? 0 : v;
      else if (coord == "half_pixel_symmetric") v += Real(n) / 2 * (1 - dims[k] / (scale * n));
      else if (coord == "tf_half_pixel_for_nn") v += .5L;
      else if (coord == "tf_crop_and_resize") {
        Real start = roi ? number(*roi, j) : 0;
        Real end = roi ? number(*roi, j + axes.size()) : 1;
        Real t = width > 1 ? Real(p[k]) / (width - 1) : .5L;
        v = (start + t * (end - start)) * (n - 1);
        outside |= v < 0 || v > n - 1;
      } else if (coord != "half_pixel") throw Error("unknown resize transform");
      if (outside) break;
      auto stretch = antialias && scale < 1 ? 1 / scale : 1;
      filters[k] = support(v, n, mode, rounding, "border", a, stretch, exclude, false);
    }
    if (outside)
      put(out, i, call.scalar("extrapolation_value", 0));
    else
      sampleAt(x, out, i, filters);
  }
  return out;
}
} // namespace

Results sample(Call call) {
  return {call.name == "GridSample" ? grid(call, call.inputs[0]) : resize(call, call.inputs[0])};
}
} // namespace tspc::reference
