// Sequence-level reference for one or two independent directional recurrences.
#include "Operators.h"
#include <cmath>
#include <limits>

using namespace mlir;
namespace tspc::reference {
namespace {
struct Activation {
  StringRef name;
  Real alpha, beta;

  Real operator()(Real v) const {
    if (name == "Sigmoid") return 1 / (1 + std::exp(-v));
    if (name == "Tanh") return std::tanh(v);
    if (name == "Relu") return std::max<Real>(0, v);
    if (name == "Affine") return alpha * v + beta;
    if (name == "LeakyRelu") return v < 0 ? alpha * v : v;
    if (name == "ThresholdedRelu") return v > alpha ? v : 0;
    if (name == "ScaledTanh") return alpha * std::tanh(beta * v);
    if (name == "HardSigmoid") return std::clamp<Real>(alpha * v + beta, 0, 1);
    if (name == "Elu") return v < 0 ? alpha * std::expm1(v) : v;
    if (name == "Softsign") return v / (1 + std::abs(v));
    if (name == "Softplus") return std::max<Real>(v, 0) + std::log1p(std::exp(-std::abs(v)));
    throw Error("unknown recurrent activation");
  }
};

Activation activation(Call call, int64_t i, StringRef name) {
  auto params = call.op.params;
  if (auto names = params.getAs<ArrayAttr>("activations")) {
    if (i >= int64_t(names.size()))
      throw Error("missing recurrent activation");
    name = cast<StringAttr>(names[i]).getValue();
  }
  auto alpha = params.getAs<DenseF32ArrayAttr>("activation_alpha");
  auto beta = params.getAs<DenseF32ArrayAttr>("activation_beta");
  Real a = name == "LeakyRelu" ? .01 : name == "HardSigmoid" ? .2 : 1;
  Real b = name == "HardSigmoid" ? .5 : name == "ScaledTanh" ? 1 : 0;
  return {name, alpha && i < alpha.size() ? alpha[i] : a, beta && i < beta.size() ? beta[i] : b};
}
} // namespace

Results recurrent(Call call) {
  auto &x = call.inputs[0], &w = call.inputs[1], &r = call.inputs[2];
  auto *bias = call.slot(3), *lens = call.slot(4), *h0 = call.slot(5);
  auto *c0 = call.slot(6), *p = call.slot(7);
  bool gru = call.name == "GRU", lstm = call.name == "LSTM";
  bool batchFirst = call.integer("layout"), linear = call.integer("linear_before_reset");
  bool coupled = call.integer("input_forget");
  auto direction = call.text("direction", "forward");
  int64_t dirs = direction == "bidirectional" ? 2 : 1;
  if (x.shape.size() != 3 || r.shape.size() != 3 || w.shape.size() != 3)
    throw Error("recurrent rank");
  int64_t time = x.shape[batchFirst], batches = x.shape[!batchFirst], width = x.shape[2];
  int64_t h = r.shape[2], gates = lstm ? 4 : gru ? 3 : 1, rows = gates * h;
  if (w.shape != Extents{dirs, rows, width} || r.shape != Extents{dirs, rows, h})
    throw Error("recurrent gate dimensions");
  Real limit = call.scalar("clip", std::numeric_limits<float>::infinity());
  if (limit < 0)
    throw Error("negative recurrent clip");
  auto clip = [&](Real v) { return std::clamp(v, -limit, limit); };
  Extents final = batchFirst ? Extents{batches, dirs, h} : Extents{dirs, batches, h};
  Tensor y(x.element, batchFirst ? Extents{batches, time, dirs, h} : Extents{time, dirs, batches, h});
  Tensor hidden(x.element, final), cell(x.element, final);
  for (int64_t d = 0; d < dirs; ++d) {
    bool reverse = d == 1 || direction == "reverse";
    int64_t first = d * (lstm ? 3 : gru ? 2 : 1);
    auto f = activation(call, first, gru || lstm ? "Sigmoid" : "Tanh");
    auto g = activation(call, first + (gru || lstm), "Tanh");
    auto o = activation(call, first + 2 * lstm, "Tanh");
    for (int64_t n = 0; n < batches; ++n) {
      int64_t end = lens ? int64_t(number(*lens, n)) : time;
      if (end < 0 || end > time)
        throw Error("invalid recurrent length");
      int64_t base = (batchFirst ? n * dirs + d : d * batches + n) * h;
      if (h0) hidden.copyFrom(base, *h0, base, h);
      if (c0) cell.copyFrom(base, *c0, base, h);
      std::vector<Real> z(rows), reset(h), next(h);
      for (int64_t step = 0; step < end; ++step) {
        int64_t t = reverse ? end - step - 1 : step;
        int64_t item = batchFirst ? n * time + t : t * batches + n;
        int64_t dest = batchFirst ? (item * dirs + d) * h : t * dirs * batches * h + base;
        // Compute all gates from the previous hidden vector before writing any lane.
        for (int64_t j = 0; j < rows; ++j) {
          int64_t row = d * rows + j;
          Real a = bias ? number(*bias, 2 * d * rows + j) : 0;
          Real b = bias ? number(*bias, (2 * d + 1) * rows + j) : 0;
          for (int64_t k = 0; k < width; ++k)
            a += number(w, row * width + k) * number(x, item * width + k);
          bool candidate = gru && j >= 2 * h;
          for (int64_t k = 0; k < h; ++k) {
            Real old = number(hidden, base + k);
            b += number(r, row * h + k) * (candidate && !linear ? old * reset[k] : old);
          }
          z[j] = a + (candidate && linear ? reset[j - 2 * h] * b : b);
          if (gru && j >= h && j < 2 * h)
            reset[j - h] = f(clip(z[j]));
        }
        for (int64_t j = 0; j < h; ++j) {
          if (lstm) {
            auto peephole = [&](int64_t k) {
              return p ? number(*p, (3 * d + k) * h + j) * number(cell, base + j) : 0;
            };
            Real input = f(clip(z[j] + peephole(0)));
            Real forget = coupled ? 1 - input : f(clip(z[2 * h + j] + peephole(2)));
            put(cell, base + j, forget * number(cell, base + j) + input * g(clip(z[3 * h + j])));
            next[j] = f(clip(z[h + j] + peephole(1))) * o(number(cell, base + j));
          } else if (gru) {
            Real update = f(clip(z[j]));
            next[j] = (1 - update) * g(clip(z[2 * h + j])) + update * number(hidden, base + j);
          } else
            next[j] = f(clip(z[j]));
        }
        for (int64_t j = 0; j < h; ++j)
          put(hidden, base + j, next[j]);
        y.copyFrom(dest, hidden, base, h);
      }
    }
  }
  return call.present({y, hidden, cell});
}
} // namespace tspc::reference
