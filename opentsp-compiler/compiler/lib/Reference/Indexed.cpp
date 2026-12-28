// Preserve source update order and rank-changing tuple addressing.
#include "Operators.h"

using namespace mlir;
namespace tspc::reference {
void update(Tensor &out, int64_t i, const Tensor &input, int64_t j, StringRef mode) {
  if (mode == "none")
    return out.copyFrom(i, input, j, 1);
  auto a = number(out, i), b = number(input, j);
  if (mode == "add") return put(out, i, a + b);
  if (mode == "mul") return put(out, i, a * b);
  if (mode == "max") return put(out, i, std::max(a, b));
  if (mode == "min") return put(out, i, std::min(a, b));
  throw Error("unknown scatter reduction");
}

namespace {
Tensor copy(const Tensor &x) {
  Tensor out(x.element, x.shape);
  out.copyFrom(0, x, 0, x.count());
  return out;
}

Tensor cache(Call call) {
  auto out = copy(call.inputs[0]);
  auto &input = call.inputs[1];
  auto k = axis(call.integer("axis", -2), out.shape.size());
  auto starts = call.slot(2);
  bool ring = call.text("mode") == "circular";
  auto n = out.shape[k];
  if (!k || input.shape.size() != out.shape.size() || input.shape[k] > n)
    throw Error("invalid cache update extent");
  for (int64_t i = 0; i < input.count(); ++i) {
    auto p = positions(input.shape, i);
    auto start = starts ? int64_t(number(*starts, p[0])) : 0;
    if (start < 0 || (!ring && start > n - input.shape[k]))
      throw Error("cache write outside sequence");
    p[k] = (__int128(start) + p[k]) % n;
    out.copyFrom(offset(out.shape, p), input, i, 1);
  }
  return out;
}

Tensor unpool(Call call) {
  auto &x = call.inputs[0];
  auto shape = x.shape;
  {
    auto kernel = call.array("kernel_shape");
    auto stride = call.array("strides", Extents(kernel.size(), 1));
    auto pad = call.array("pads", Extents(kernel.size() * 2, 0));
    if (kernel.size() + 2 != shape.size() || stride.size() != kernel.size() || pad.size() != kernel.size() * 2)
      throw Error("unpool spatial rank mismatch");
    for (auto [d, n] : llvm::enumerate(kernel)) {
      auto extent = __int128(shape[d + 2] - 1) * stride[d] + n - pad[d] - pad[d + kernel.size()];
      if (extent < 0 || extent > INT64_MAX)
        throw Error("invalid unpool extent");
      shape[d + 2] = extent;
    }
  }
  // Indices use the inferred pooling grid. An explicit output shape
  // can extend that grid without changing any row strides in the input.
  Tensor out(x.element, call.slot(2) ? indices(*call.slot(2)) : shape);
  if (out.shape.size() != shape.size())
    throw Error("incorrect unpool target rank");
  for (int64_t i = 0; i < x.count(); ++i) {
    auto key = call.inputs[1].read<int64_t>(i);
    if (key < 0 || key >= elements(shape))
      throw Error("unpool index out of range");
    out.copyFrom(offset(out.shape, positions(shape, key)), x, i, 1);
  }
  return out;
}
} // namespace

Results indexed(Call call) {
  if (call.name == "TensorScatter") return {cache(call)};
  if (call.name == "MaxUnpool") return {unpool(call)};
  bool scatter = call.name == "ScatterND";
  auto &x = call.inputs[0], &keys = call.inputs[1];
  int64_t batch = call.integer("batch_dims");
  if (keys.shape.empty() || batch < 0 || batch >= int64_t(keys.shape.size()) ||
      batch > int64_t(x.shape.size()) || keys.shape.back() > int64_t(x.shape.size()) - batch)
    throw Error("invalid tuple rank");
  auto prefix = Dims(keys.shape).drop_back();
  int64_t width = keys.shape.back(), stride = elements(Dims(x.shape).drop_front(batch + width));
  if (prefix.take_front(batch) != Dims(x.shape).take_front(batch))
    throw Error("incompatible GatherND batch");
  Extents shape(prefix);
  llvm::append_range(shape, Dims(x.shape).drop_front(batch + width));
  if (scatter && shape != call.inputs[2].shape)
    throw Error("incompatible ScatterND slices");
  auto mode = call.text("reduction", "none");
  Tensor out = scatter ? copy(x) : Tensor(x.element, shape);
  for (int64_t i = 0, n = elements(prefix); i < n; ++i) {
    auto p = positions(prefix, i);
    p.resize(batch);
    for (int64_t k = 0; k < width; ++k)
      p.push_back(axis(keys.read<int64_t>(i * width + k), x.shape[batch + k]));
    int64_t start = offset(Dims(x.shape).take_front(batch + width), p) * stride;
    if (scatter) {
      for (int64_t j = 0; j < stride; ++j)
        update(out, start + j, call.inputs[2], i * stride + j, mode);
    } else
      out.copyFrom(i * stride, x, start, stride);
  }
  return {out};
}
} // namespace tspc::reference
