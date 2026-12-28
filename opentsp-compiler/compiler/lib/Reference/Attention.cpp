#include "Serving.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
struct Position {
  const Tensor *key, *value;
  int64_t slot;
  float bias;
};

SmallVector<Position> live(source::ServingCall call, ArrayRef<Tensor> args, int64_t row, StageTrace trace) {
  SmallVector<Position> selected;
  if (call.name.starts_with("paged_attention")) {
    auto attr = call.attributes.getAs<IntegerAttr>("page");
    int64_t page = attr ? attr.getInt() : 16;
    int64_t length = asIndex(args[4], row), pages = args[3].shape[1];
    if (length < 0 || page <= 0 || __int128(page) * pages < length)
      throw Error("invalid attention length");
    SmallVector<int64_t> slots;
    for (int64_t i = 0; i < length; ++i) {
      auto physical = asIndex(args[3], row * pages + i / page);
      auto offset = __int128(physical) * page + i % page;
      if (offset < 0 || offset >= args[1].shape[0])
        throw Error("invalid attention page");
      int64_t slot = int64_t(offset);
      slots.push_back(slot);
      float bias = args.size() > 5 ? asFloat(args[5], row * args[5].shape[1] + slot) : 0;
      if (bias != -INFINITY)
        selected.push_back({&args[1], &args[2], slot, bias});
    }
    trace.integers("resolve_page", slots);
    return selected;
  }
  auto append = [&](const Tensor &k, const Tensor &v, const Tensor &mask) {
    for (int64_t s = 0; s < k.shape[0]; ++s) {
      float bias = asFloat(mask, row * k.shape[0] + s);
      if (bias != -INFINITY)
        selected.push_back({&k, &v, s, bias});
    }
  };
  if (call.name == "dual_attn_pool_sink") {
    append(args[1], args[1], args[2]);
    append(args[3], args[3], args[4]);
  } else {
    append(args[1], args[2], args[3]);
  }
  return selected;
}
} // namespace

Tensor attention(source::ServingCall call, ArrayRef<Tensor> args, StageTrace trace) {
  const Tensor &q = args[0];
  int64_t heads = q.shape[1], depth = q.shape[2], kv = args[1].shape[1];
  if (kv <= 0 || heads % kv || depth <= 0)
    throw Error("invalid attention head mapping");
  bool sink = call.name.ends_with("attn_pool_sink");
  float scale = float(1.0 / std::sqrt(double(depth)));
  Tensor out(q.element, q.shape);
  for (int64_t row = 0; row < q.shape[0]; ++row) {
    auto positions = live(call, args, row, trace);
    for (int64_t h = 0; h < heads; ++h) {
      auto head = h / (heads / kv);
      int64_t start = (row * heads + h) * depth;
      float offset = sink ? asFloat(args.back(), h) : -INFINITY;
      float maximum = sink ? (std::isnan(offset) ? offset : std::max(offset, -1e30f)) : -INFINITY;
      SmallVector<float> dots, scores;
      for (auto &pos : positions) {
        int64_t base = (pos.slot * kv + head) * depth;
        float score = 0;
        for (int64_t d = 0; d < depth; ++d)
          score += asFloat(q, start + d) * asFloat(*pos.key, base + d);
        dots.push_back(score * scale);
        scores.push_back(dots.back() + pos.bias);
        maximum = (std::isnan(maximum) || std::isnan(scores.back())) ? NAN : std::max(maximum, scores.back());
      }
      trace.floats("scaled_dot", dots);
      if (call.name != "paged_attention") trace.floats("apply_mask", scores);
      if (sink) trace.floats("include_sink", {offset});
      float den = 0;
      for (float &x : scores) {
        x = std::exp(x - maximum);
        den += x;
      }
      if (sink)
        den += std::exp(offset - maximum);
      for (float &score : scores) score /= den;
      trace.floats("normalize", scores);
      for (int64_t d = 0; d < depth; ++d) {
        float value = (den == 0 || std::isnan(den)) ? NAN : 0.f;
        for (auto [i, pos] : llvm::enumerate(positions))
          value += scores[i] * asFloat(*pos.value, (pos.slot * kv + head) * depth + d);
        writeFloat(out, start + d, value);
      }
      trace.record("value_product", out, start, depth);
    }
  }
  return out;
}

Tensor experts(source::ServingCall call, ArrayRef<Tensor> args, StageTrace trace) {
  auto &x = args[0], &weights = args[1], &up = args[2], &down = args[3];
  auto options = call.attributes;
  auto flag = [&](StringRef name, bool value) {
    auto attr = options.getAs<BoolAttr>(name);
    return attr ? attr.getValue() : value;
  };
  auto scalar = [&](StringRef name) {
    auto attr = options.getAs<FloatAttr>(name);
    return attr ? float(attr.getValueAsDouble()) : 0.f;
  };
  bool pre = flag("pre_scale", false), round = flag("round_f16", true);
  auto cast = [&](float v) { return round ? roundHalf(v) : v; };
  auto activation = options.getAs<StringAttr>("act");
  bool situ = activation && activation.getValue() == "situ";
  float p0 = scalar("act_p0"), p1 = scalar("act_p1");
  int64_t width = x.shape[1], inner = down.shape[2];
  Tensor out(x.element, x.shape);
  for (int64_t r = 0; r < x.shape[0]; ++r)
    for (int64_t expert = 0; expert < weights.shape[1]; ++expert) {
      float weight = asFloat(weights, r * weights.shape[1] + expert);
      SmallVector<float> gates, values, products;
      std::vector<float> activated(inner);
      for (int64_t j = 0; j < inner; ++j) {
        float gate = 0, value = 0;
        for (int64_t i = 0; i < width; ++i) {
          float v = cast(asFloat(x, r * width + i));
          int64_t k = (expert * 2 * inner + j) * width + i;
          gate += v * asFloat(up, k);
          value += v * asFloat(up, k + inner * width);
        }
        gates.push_back(gate);
        values.push_back(value);
        if (!situ && p0 > 0) {
          gate = std::min(gate, p0);
          value = std::clamp(value, -p0, p0);
        }
        float sigmoid = 1 / (1 + std::exp(-gate));
        if (situ) {
          gate = p0 * std::tanh(gate * (1 / p0));
          if (p1 > 0)
            value = p1 * std::tanh(value * (1 / p1));
        }
        float hidden = gate * sigmoid * value;
        activated[j] = cast(pre ? hidden * weight : hidden);
      }
      trace.floats("gate_product", gates);
      trace.floats("up_product", values);
      trace.floats("activate", activated);
      for (int64_t i = 0; i < width; ++i) {
        float v = 0;
        for (int64_t j = 0; j < inner; ++j)
          v += activated[j] * asFloat(down, (expert * width + i) * inner + j);
        products.push_back(v);
        int64_t offset = r * width + i;
        writeFloat(out, offset, asFloat(out, offset) + (pre ? v : v * weight));
      }
      trace.floats("down_product", products);
      trace.record("weight_and_sum", out, r * width, width);
    }
  return out;
}
} // namespace tspc::reference
