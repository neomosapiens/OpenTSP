// Packed token primitives and state recurrences. State is copied at the call
// boundary so any other reader of the incoming SSA value observes the old state.
#include "Operators.h"
#include <cmath>

namespace tspc::reference {
namespace {
Real silu(Real x, Real alpha = 1) {
  return x / (1 + std::exp(-x * alpha));
}

Tensor rotary(Call call) {
  auto &x = call.inputs[0], &cos = call.inputs[1], &sin = call.inputs[2];
  auto *ids = call.slot(3);
  bool packed = x.shape.size() == 3;
  if ((!packed && x.shape.size() != 4) || sin.shape != cos.shape ||
      cos.shape.size() != (ids ? 2 : 3))
    throw Error("invalid rotary dimensions");
  int64_t heads = packed ? call.integer("num_heads") : x.shape[1];
  int64_t tokens = x.shape[packed ? 1 : 2];
  if (heads < 1 || (packed && x.shape.back() % heads))
    throw Error("invalid rotary head count");
  int64_t width = packed ? x.shape.back() / heads : x.shape.back();
  int64_t active = call.integer("rotary_embedding_dim");
  if (!active) active = width;
  if (active < 0 || active > width || active % 2 || cos.shape.back() != active / 2)
    throw Error("invalid rotary width");
  bool pair = call.integer("interleaved");
  Tensor out(x.element, x.shape);
  for (int64_t n = 0; n < x.shape[0]; ++n)
    for (int64_t t = 0; t < tokens; ++t) {
      int64_t pos = ids ? int64_t(number(*ids, n * tokens + t)) : n * tokens + t;
      if (ids && (pos < 0 || pos >= cos.shape[0]))
        throw Error("invalid rotary position");
      for (int64_t h = 0; h < heads; ++h) {
        int64_t base = (packed ? (n * tokens + t) * heads + h : (n * heads + h) * tokens + t) * width;
        for (int64_t j = 0; j < active / 2; ++j) {
          int64_t left = base + (pair ? 2 * j : j);
          int64_t right = left + (pair ? 1 : active / 2);
          int64_t k = pos * (active / 2) + j;
          Real c = number(cos, k), s = number(sin, k);
          Real a = number(x, left), b = number(x, right);
          put(out, left, a * c - b * s);
          put(out, right, a * s + b * c);
        }
        if (width > active)
          out.copyFrom(base + active, x, base + active, width - active);
      }
    }
  return out;
}

Results causal(Call call) {
  auto &x = call.inputs[0], &w = call.inputs[1];
  auto *bias = call.slot(2), *past = call.slot(3);
  if (x.shape.size() != 3 || w.shape.size() != 3 || w.shape[1] != 1 ||
      x.shape[1] != w.shape[0] || w.shape[2] < 1)
    throw Error("invalid depthwise kernel");
  int64_t length = x.shape[2], channels = x.shape[1], carry = w.shape[2] - 1;
  Tensor y(x.element, x.shape), state(x.element, {x.shape[0], channels, carry});
  if (past && past->shape != state.shape)
    throw Error("invalid causal history");
  auto act = call.text("activation", "none");
  if (act != "silu" && act != "swish" && act != "none")
    throw Error("invalid fused activation");
  for (int64_t row = 0; row < elements(Dims(x.shape).take_front(2)); ++row) {
    auto sample = [&](int64_t i) -> Real {
      if (i < carry)
        return past ? number(*past, row * carry + i) : 0;
      return number(x, row * length + i - carry);
    };
    int64_t c = row % channels;
    for (int64_t t = 0; t < length; ++t) {
      Real value = bias ? number(*bias, c) : 0;
      for (int64_t j = 0; j <= carry; ++j)
        value += sample(t + j) * number(w, c * (carry + 1) + j);
      put(y, row * length + t, act == "none" ? value : silu(value));
    }
    for (int64_t t = 0; t < carry; ++t)
      put(state, row * carry + t, sample(length + t));
  }
  return call.present({y, state});
}

Results linear(Call call) {
  auto &q = call.inputs[0], &k = call.inputs[1], &v = call.inputs[2];
  auto *past = call.slot(3), *decay = call.slot(4), *beta = call.slot(5);
  int64_t heads = call.integer("q_num_heads"), groups = call.integer("kv_num_heads");
  if (q.shape.size() != 3 || k.shape.size() != 3 || v.shape.size() != 3 ||
      heads <= 0 || groups <= 0 || heads % groups || q.shape[2] % heads ||
      k.shape[2] % groups || v.shape[2] % groups)
    throw Error("invalid packed attention layout");
  int64_t batches = q.shape[0], time = q.shape[1], keys = q.shape[2] / heads, vals = v.shape[2] / groups;
  auto mode = call.text("update_rule", "gated_delta");
  bool gated = mode == "gated" || mode == "gated_delta";
  bool delta = mode == "delta" || mode == "gated_delta";
  if (!keys || k.shape != Extents{batches, time, groups * keys} ||
      v.shape != Extents{batches, time, groups * vals} ||
      (!gated && !delta && mode != "linear") || (gated && !decay) || (delta && !beta))
    throw Error("invalid linear attention recurrence");
  Tensor y(q.element, {batches, time, heads * vals});
  Tensor state(call.resultType(1, q.element), {batches, groups, keys, vals});
  std::vector<float> carry(state.count());
  if (past) {
    if (past->shape != state.shape)
      throw Error("invalid linear attention state");
    for (int64_t i = 0; i < past->count(); ++i)
      carry[i] = number(*past, i);
  }
  float scale = call.scalar("scale", 0);
  if (!scale) scale = 1 / std::sqrt(Real(keys));
  std::vector<float> gatedState(keys);
  for (int64_t b = 0; b < batches; ++b)
    for (int64_t t = 0; t < time; ++t)
      for (int64_t g = 0; g < groups; ++g) {
        int64_t token = b * time + t, kv = token * groups + g;
        int64_t start = (b * groups + g) * keys;
        float rate = delta ? number(*beta, beta->shape.back() == 1 ? token : kv) : 1;
        for (int64_t j = 0; j < vals; ++j) {
          float retrieved = 0;
          for (int64_t i = 0; i < keys; ++i) {
            float prev = carry[(start + i) * vals + j];
            if (gated)
              prev *= std::exp(float(number(*decay, decay->shape.back() == groups ? kv : kv * keys + i)));
            gatedState[i] = prev;
            if (delta) retrieved += prev * float(number(k, kv * keys + i));
          }
          float update = rate * (float(number(v, kv * vals + j)) - retrieved);
          for (int64_t i = 0; i < keys; ++i)
            carry[(start + i) * vals + j] = gatedState[i] + float(number(k, kv * keys + i)) * update;
          // A KV group updates exactly once, regardless of how many query heads share it.
          for (int64_t h = g * (heads / groups); h < (g + 1) * (heads / groups); ++h) {
            float value = 0;
            for (int64_t i = 0; i < keys; ++i)
              value += float(number(q, (token * heads + h) * keys + i)) * carry[(start + i) * vals + j];
            put(y, (token * heads + h) * vals + j, value * scale);
          }
        }
      }
  for (int64_t i = 0; i < state.count(); ++i)
    put(state, i, carry[i]);
  return call.present({y, state});
}
} // namespace

Results stream(Call call) {
  if (call.name == "CausalConvWithState") return causal(call);
  if (call.name == "LinearAttention") return linear(call);
  if (call.name == "RotaryEmbedding") return {rotary(call)};
  auto &x = call.inputs[0];
  auto *gate = call.slot(1);
  if (gate && gate->shape != x.shape)
    throw Error("gate and input dimensions differ");
  Real alpha = call.scalar("alpha", 1);
  Tensor y(x.element, x.shape);
  for (int64_t i = 0; i < x.count(); ++i)
    put(y, i, silu(number(x, i), alpha) * (gate ? number(*gate, i) : 1));
  return {y};
}
} // namespace tspc::reference
