// Spatial grids, weighted pixels and restoring overlapping image columns.
#include "Geometry.h"
#include <cmath>
#include <limits>

namespace tspc::reference {
namespace {
Tensor affine(Call call) {
  auto &theta = call.inputs.front();
  auto dims = indices(call.inputs[1]);
  int64_t rank = int64_t(dims.size()) - 2;
  if ((rank != 2 && rank != 3) || theta.shape != Extents{dims[0], rank, rank + 1})
    throw Error("invalid affine grid dimensions");
  dims.erase(dims.begin() + 1);
  dims.push_back(rank);
  Tensor out(call.element, dims);
  bool aligned = call.integer("align_corners");
  for (int64_t i = 0; i < out.count(); ++i) {
    auto p = positions(dims, i);
    int64_t row = (p[0] * rank + p.back()) * (rank + 1);
    Real result = number(theta, row + rank);
    for (int64_t j = 0; j < rank; ++j) {
      int64_t k = rank - j, length = dims[k];
      Real coord = length == 1 ? 0 : (2.L * p[k] + 1 - length) / (length - aligned);
      result += number(theta, row + j) * coord;
    }
    put(out, i, result);
  }
  return out;
}

Tensor fold(Call call) {
  auto &x = call.inputs[0];
  auto image = indices(call.inputs[1]), kernel = indices(call.inputs[2]);
  if (x.shape.size() != 3 || image.empty() || image.size() != kernel.size())
    throw Error("invalid column rank");
  Geometry g(call, image, kernel);
  int64_t volume = elements(kernel);
  if (x.shape[1] % volume || x.shape[2] != elements(g.output))
    throw Error("invalid block count");
  Extents dims{x.shape[0], x.shape[1] / volume};
  llvm::append_range(dims, image);
  Tensor out(call.element, dims);
  for (int64_t i = 0; i < x.count(); ++i) {
    auto src = positions(x.shape, i);
    auto tap = positions(kernel, src[1] % volume);
    Extents block{src[0], src[1] / volume};
    llvm::append_range(block, positions(g.output, src[2]));
    auto dest = block;
    if (g.locate(block, tap, dims, dest)) {
      auto j = offset(dims, dest);
      put(out, j, number(out, j) + number(x, i));
    }
  }
  return out;
}

// Multilinear extension. ROI bins clamp the outer half pixels, while a
// deformable convolution takes zero-valued taps outside the input domain.
Real pixel(const Tensor &x, int64_t batch, int64_t channel, llvm::ArrayRef<Real> coordinates,
           bool roi, bool maximum = false) {
  Extents lower, cursor(coordinates.size(), 0);
  llvm::SmallVector<Real> fraction;
  for (auto [i, v] : llvm::enumerate(coordinates)) {
    auto n = x.shape[i + 2];
    if (n <= 0 || !std::isfinite(v) || v < -1 || v > n) return 0;
    Real pos = roi ? std::clamp<Real>(v, 0, n - 1) : v;
    lower.push_back(std::floor(pos));
    fraction.push_back(pos - lower.back());
  }
  Real value = maximum ? -std::numeric_limits<Real>::infinity() : 0;
  while (true) {
    int64_t index = batch * x.shape[1] + channel;
    Real weight = 1;
    for (size_t i = 0; i < cursor.size(); ++i) {
      int64_t at = lower[i] + cursor[i], n = x.shape[i + 2];
      if (at < 0 || at >= n) {
        weight = 0;
        break;
      }
      index = index * n + at;
      weight *= cursor[i] ? fraction[i] : 1 - fraction[i];
    }
    Real term = weight ? weight * number(x, index) : 0;
    value = maximum ? std::max(value, term) : value + term;
    size_t axis = cursor.size();
    while (axis && cursor[axis - 1]) cursor[--axis] = 0;
    if (!axis) return value;
    cursor[axis - 1] = 1;
  }
}

Tensor align(Call call) {
  auto &x = call.inputs[0], &rois = call.inputs[1], &batches = call.inputs[2];
  int64_t height = call.integer("output_height", 1), width = call.integer("output_width", 1);
  int64_t samples = call.integer("sampling_ratio");
  Real scale = call.scalar("spatial_scale", 1);
  bool maximum = call.text("mode", "avg") == "max";
  bool half = call.text("coordinate_transformation_mode", call.op.revision < 16 ? "output_half_pixel"
                                                                                : "half_pixel") == "half_pixel";
  if (x.shape.size() != 4 || rois.shape != Extents{batches.count(), 4} || samples < 0 || height <= 0 || width <= 0)
    throw Error("invalid ROI geometry");
  Tensor out(x.element, {batches.count(), x.shape[1], height, width});
  for (int64_t i = 0; i < out.count(); ++i) {
    auto p = positions(out.shape, i);
    int64_t b = number(batches, p[0]);
    if (b < 0 || b >= x.shape[0]) throw Error("invalid ROI batch");
    auto coord = [&](int64_t k) { return number(rois, 4 * p[0] + k) * scale - (half ? .5L : 0); };
    Real x0 = coord(0), y0 = coord(1);
    Real dx = coord(2) - x0, dy = coord(3) - y0;
    Real w = (half ? dx : std::max<Real>(dx, 1)) / width;
    Real h = (half ? dy : std::max<Real>(dy, 1)) / height;
    int64_t nx = samples ? samples : int64_t(std::ceil(w));
    int64_t ny = samples ? samples : int64_t(std::ceil(h));
    Real result = maximum && ny > 0 && nx > 0 ? -std::numeric_limits<Real>::infinity() : 0;
    for (int64_t j = 0; j < ny; ++j)
      for (int64_t k = 0; k < nx; ++k) {
        Real y = y0 + (p[2] + (j + .5L) / ny) * h, u = x0 + (p[3] + (k + .5L) / nx) * w;
        Real v = pixel(x, b, p[1], {y, u}, true, maximum);
        result = maximum ? std::max(result, v) : result + v;
      }
    put(out, i, maximum || !nx || !ny ? result : result / (Real(nx) * ny));
  }
  return out;
}

Tensor deform(Call call) {
  auto &x = call.inputs[0], &w = call.inputs[1], &shift = call.inputs[2];
  auto *bias = call.slot(3), *mask = call.slot(4);
  int64_t groups = call.integer("group", 1), offsets = call.integer("offset_group", 1);
  if (x.shape.size() < 3 || x.shape.size() != w.shape.size() || groups <= 0 || offsets <= 0 ||
      x.shape[1] % offsets || x.shape[1] % groups || w.shape[1] != x.shape[1] / groups || w.shape[0] % groups)
    throw Error("invalid deformable convolution groups");
  Geometry g(call, Dims(x.shape).drop_front(2), Dims(w.shape).drop_front(2));
  int64_t rank = g.kernel.size(), volume = elements(g.kernel), sites = elements(g.output);
  Extents dims{x.shape[0], dimension(__int128(offsets) * volume)};
  llvm::append_range(dims, g.output);
  if (mask && mask->shape != dims)
    throw Error("invalid deformable mask");
  dims[1] = dimension(__int128(dims[1]) * rank);
  if (shift.shape != dims)
    throw Error("invalid deformable offsets");
  dims[1] = w.shape[0];
  Tensor y(call.element, dims);
  llvm::SmallVector<Real> coord(rank);
  for (int64_t i = 0; i < y.count(); ++i) {
    auto p = positions(dims, i);
    Real value = bias ? number(*bias, p[1]) : 0;
    for (int64_t c = 0; c < w.shape[1]; ++c) {
      int64_t channel = p[1] / (w.shape[0] / groups) * w.shape[1] + c;
      int64_t off = p[0] * offsets + channel / (x.shape[1] / offsets);
      for (int64_t j = 0; j < volume; ++j) {
        auto tap = positions(g.kernel, j);
        int64_t base = off * volume + j;
        for (int64_t d = 0; d < rank; ++d) {
          Real anchor = Real(p[d + 2]) * g.stride[d] - g.pads[d] + Real(tap[d]) * g.dilation[d];
          coord[d] = anchor + number(shift, (base * rank + d) * sites + i % sites);
        }
        Real scale = mask ? number(*mask, base * sites + i % sites) : 1;
        Real weight = number(w, (p[1] * w.shape[1] + c) * volume + j);
        value += weight * scale * pixel(x, p[0], channel, coord, false);
      }
    }
    put(y, i, value);
  }
  return y;
}
} // namespace

Results spatial(Call call) {
  if (call.name == "AffineGrid") return {affine(call)};
  if (call.name == "Col2Im") return {fold(call)};
  if (call.name == "RoiAlign") return {align(call)};
  return {deform(call)};
}
} // namespace tspc::reference
