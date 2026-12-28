#include "Operators.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor view(Call call, Tensor x) {
  int64_t rank = x.shape.size();
  if (call.name == "Flatten") {
    auto k = call.integer("axis", 1);
    if (k < 0)
      k += rank;
    if (k < 0 || k > rank)
      throw Error("invalid flatten axis");
    x.shape = {elements(Dims(x.shape).take_front(k)), elements(Dims(x.shape).drop_front(k))};
    return x;
  }
  bool insert = call.name == "Unsqueeze";
  auto dims = call.slot(1) ? indices(*call.slot(1)) : call.array("axes");
  auto n = insert ? rank + int64_t(dims.size()) : rank;
  SmallVector<bool> change(n);
  for (int64_t d : dims) {
    d = axis(d, n);
    if (change[d] || (!insert && x.shape[d] != 1))
      throw Error("invalid unit dimension");
    change[d] = true;
  }
  Extents shape;
  for (int64_t i = 0, j = 0; i < n; ++i) {
    if (insert)
      shape.push_back(change[i] ? 1 : x.shape[j++]);
    else if (!change[i] && (call.slot(1) || !dims.empty() || x.shape[i] != 1))
      shape.push_back(x.shape[i]);
  }
  x.shape = std::move(shape);
  return x;
}

Tensor slice(const Tensor &x, Dims starts, Dims strides, Extents dims) {
  Tensor result(x.element, std::move(dims));
  for (int64_t i = 0; i < result.count(); ++i) {
    auto p = positions(result.shape, i);
    for (auto [k, j] : llvm::enumerate(p))
      j = j * strides[k] + starts[k];
    result.copyFrom(i, x, offset(x.shape, p), 1);
  }
  return result;
}

Results pieces(Call call, const Tensor &x) {
  auto shape = x.shape;
  Extents starts(shape.size(), 0), strides(shape.size(), 1);
  if (call.name == "Split") {
    auto k = axis(call.integer("axis"), shape.size());
    auto sizes = call.slot(1) ? indices(*call.slot(1)) : call.array("split");
    int64_t count = call.op.getNumResults();
    if (sizes.empty()) {
      int64_t chunk = shape[k] / count + (shape[k] % count != 0);
      sizes.assign(count, chunk);
      sizes.back() = shape[k] - (count - 1) * chunk;
    }
    Results parts;
    for (auto n : sizes) {
      if (n < 0 || n > x.shape[k] - starts[k])
        throw Error("invalid split");
      shape[k] = n;
      parts.push_back(slice(x, starts, strides, shape));
      starts[k] += n;
    }
    if (starts[k] != x.shape[k])
      throw Error("incomplete split");
    return parts;
  }
  auto lo = indices(call.inputs[1]), hi = indices(call.inputs[2]);
  auto axes = call.slot(3) ? indices(*call.slot(3)) : sequence(lo.size());
  auto steps = call.slot(4) ? indices(*call.slot(4)) : Extents(lo.size(), 1);
  if (lo.size() != hi.size() || axes.size() != lo.size() || steps.size() != lo.size())
    throw Error("mismatched Slice parameters");
  for (auto [l, h, dim, step] : llvm::zip(lo, hi, axes, steps)) {
    auto k = axis(dim, shape.size());
    auto n = x.shape[k];
    if (!step)
      throw Error("zero slice step");
    if (!n)
      continue;
    auto bound = [&](int64_t b, bool end) {
      return std::clamp<int64_t>(b < 0 ? b + n : b, step < 0 && end ? -1 : 0, step < 0 ? n - 1 : n);
    };
    auto a = bound(l, false), b = bound(h, true);
    starts[k] = a;
    strides[k] = step;
    auto length = step > 0 ? b - a : a - b;
    shape[k] = length <= 0 ? 0 : 1 + (length - 1) / (step > 0 ? uint64_t(step) : -uint64_t(step));
  }
  return {slice(x, starts, strides, shape)};
}

Tensor pad(Call call, const Tensor &x) {
  auto axes = call.slot(3) ? indices(*call.slot(3)) : sequence(x.shape.size());
  auto pads = indices(call.inputs[1]);
  auto mode = call.text("mode", "constant");
  if (pads.size() != axes.size() * 2)
    throw Error("invalid or unhandled padding");
  auto dims = x.shape;
  Extents shifts(dims.size(), 0);
  for (auto [i, d] : llvm::enumerate(axes)) {
    auto k = axis(d, dims.size());
    shifts[k] = pads[i];
    if (__builtin_add_overflow(dims[k], pads[i], &dims[k]) ||
        __builtin_add_overflow(dims[k], pads[i + axes.size()], &dims[k]))
      throw Error("padding extent overflow");
  }
  Tensor result(x.element, dims);
  for (int64_t i = 0; i < result.count(); ++i) {
    auto p = positions(dims, i);
    bool inside = true;
    for (auto [j, shift, d] : llvm::zip(p, shifts, x.shape)) {
      __int128 v = __int128(j) - shift;
      if (v < 0 || v >= d) {
        if (mode == "constant") {
          inside = false;
          break;
        }
        if (!d)
          throw Error("cannot extend empty axis");
        if (mode == "edge" || d == 1)
          v = v < 0 ? 0 : d - 1;
        else if (mode == "wrap")
          v = (v % d + d) % d;
        else if (mode == "reflect") {
          auto period = __int128(d - 1) * 2;
          v = (v % period + period) % period;
          v = std::min(v, period - v);
        } else
          throw Error("unknown padding mode");
      }
      j = v;
    }
    if (inside)
      result.copyFrom(i, x, offset(x.shape, p), 1);
    else if (auto fill = call.slot(2))
      result.copyFrom(i, *fill, 0, 1);
  }
  return result;
}

} // namespace

Tensor permuted(const Tensor &x, Dims perm) {
  if (perm.size() != x.shape.size())
    throw Error("permutation rank mismatch");
  Extents dims;
  for (auto k : perm)
    dims.push_back(x.shape[axis(k, x.shape.size())]);
  Tensor out(x.element, dims);
  for (int64_t i = 0; i < out.count(); ++i) {
    auto p = positions(dims, i);
    Extents q(x.shape.size());
    for (auto [j, k] : llvm::zip(p, perm))
      q[axis(k, q.size())] = j;
    out.copyFrom(i, x, offset(x.shape, q), 1);
  }
  return out;
}

Results transform(Call call) {
  auto &x = call.inputs[0];
  if (call.name == "Squeeze" || call.name == "Unsqueeze" || call.name == "Flatten")
    return {view(call, x)};
  if (call.name == "Slice" || call.name == "Split")
    return pieces(call, x);
  if (call.name == "Pad")
    return {pad(call, x)};
  if (call.name == "Expand") {
    Tensor target;
    target.shape = indices(call.inputs[1]);
    Tensor out(x.element, broadcast({x, target}));
    for (int64_t i = 0; i < out.count(); ++i)
      out.copyFrom(i, x, broadcastOffset(x, out.shape, i), 1);
    return {out};
  }
  if (call.name == "Transpose") {
    auto perm = sequence(x.shape.size());
    std::reverse(perm.begin(), perm.end());
    perm = call.array("perm", perm);
    return {permuted(x, perm)};
  }
  auto &index = call.inputs[1];
  bool write = call.name == "ScatterElements" || call.name == "Scatter";
  auto mode = call.text("reduction", "none");
  if (index.shape.size() != x.shape.size())
    throw Error("invalid or unhandled element selection");
  auto k = axis(call.integer("axis"), x.shape.size());
  Tensor out(x.element, write ? x.shape : index.shape);
  if (write)
    out.copyFrom(0, x, 0, x.count());
  auto slots = indices(index);
  for (int64_t i = 0; i < index.count(); ++i) {
    auto p = positions(index.shape, i);
    p[k] = axis(slots[i], x.shape[k]);
    int64_t j = offset(x.shape, p);
    if (write)
      update(out, j, call.inputs[2], i, mode);
    else
      out.copyFrom(i, x, j, 1);
  }
  return {out};
}
} // namespace tspc::reference
