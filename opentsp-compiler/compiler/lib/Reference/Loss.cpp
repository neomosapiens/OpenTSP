#include "Operators.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
Results loss(Call call) {
  auto &x = call.inputs[0], &labels = call.inputs[1];
  auto weights = call.slot(2);
  auto ignore = call.op.integer("ignore_index");
  auto mode = call.text("reduction", "mean");
  bool normalized = call.name == "SoftmaxCrossEntropyLoss";
  Tensor scores = normalized ? Tensor(x.element, x.shape) : x;
  Tensor out(x.element, mode == "none" ? labels.shape : Extents{});
  if (x.shape.size() < 2)
    throw Error("invalid loss input rank");
  auto width = x.shape[1], stride = elements(Dims(x.shape).drop_front(2));
  Real total = 0, mass = 0;
  for (int64_t i = 0; i < labels.count(); ++i) {
    auto start = i / stride * width * stride + i % stride;
    if (normalized) {
      Real peak = number(x, start), sum = 0;
      for (int64_t c = 1; c < width; ++c)
        peak = std::max(peak, number(x, start + c * stride));
      for (int64_t c = 0; c < width; ++c)
        sum += std::exp(number(x, start + c * stride) - peak);
      for (int64_t c = 0; c < width; ++c) {
        auto j = start + c * stride;
        put(scores, j, number(x, j) - peak - std::log(sum));
      }
    }
    int64_t label = number(labels, i);
    if (ignore && label == *ignore)
      continue;
    if (label < 0 || label >= width)
      throw Error("class index outside loss domain");
    Real weight = weights ? number(*weights, label) : 1;
    Real value = -weight * number(scores, start + label * stride);
    if (mode == "none")
      put(out, i, value);
    mass += weight;
    total += value;
  }
  if (mode != "none")
    put(out, 0, mode == "mean" ? total / mass : total);
  if (call.op.getNumResults() == 2)
    return {out, scores};
  return {out};
}
} // namespace tspc::reference
