#include "Operators.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor neighbors(Call call, const Tensor &x) {
  auto size = call.integer("size");
  if (size <= 0 || x.shape.size() < 2)
    throw Error("invalid channel normalization window");
  auto alpha = call.scalar("alpha", 1.e-4f), beta = call.scalar("beta", .75f);
  auto bias = call.scalar("bias", 1);
  int64_t inner = elements(Dims(x.shape).drop_front(2)), width = x.shape[1];
  Tensor out(x.element, x.shape);
  for (int64_t i = 0; i < x.count(); ++i) {
    int64_t c = i / inner % width;
    Real norm = 0;
    for (int64_t j = std::max<int64_t>(0, c - (size - 1) / 2); j < std::min(width, c + size / 2 + 1); ++j) {
      auto value = number(x, i + (j - c) * inner);
      norm += value * value;
    }
    put(out, i, number(x, i) / std::pow(bias + alpha * norm / size, beta));
  }
  return out;
}

struct Moments {
  Real sum = 0, spread = 0;
  int64_t count = 0;
  Real mean() const { return count ? sum / count : 0; }
  Real variance() const { return count ? spread / count : 0; }
};

Type resolveGroupStashType(const Call &call, Type inputElem) {
  if (call.op.getSince() < 21)
    return inputElem;
  auto ctx = inputElem.getContext();
  int64_t code = call.integer("stash_type", 1);
  switch (code) {
  case 1:
    return Float32Type::get(ctx);
  case 10:
    return Float16Type::get(ctx);
  case 11:
    return Float64Type::get(ctx);
  case 16:
    return BFloat16Type::get(ctx);
  default:
    throw Error("unsupported GroupNormalization stash_type");
  }
}

Real roundToType(Real value, Type target) {
  Tensor slot(target, {1});
  put(slot, 0, value);
  return number(slot, 0);
}
} // namespace

Results normalize(Call call) {
  auto &x = call.inputs[0];
  if (call.name == "LRN")
    return {neighbors(call, x)};
  bool lp = call.name == "LpNormalization";
  bool axes = call.name == "MeanVarianceNormalization";
  bool batch = call.name == "BatchNormalization";
  bool inference = batch && !call.integer("training_mode");
  bool rms = call.name == "RMSNormalization";
  bool suffix = rms || call.name == "LayerNormalization";
  bool grouped = call.name == "GroupNormalization";
  if (!(lp || axes || suffix) && x.shape.size() < 2)
    throw Error("invalid normalization input rank");
  Type stashType = grouped ? resolveGroupStashType(call, x.element) : x.element;

  auto dims = x.shape;
  int64_t channels = dims.size() > 1 ? dims[1] : 1;
  int64_t groups = grouped ? call.integer("num_groups") : channels;
  if (grouped && (groups <= 0 || channels % groups != 0))
    throw Error("invalid normalization groups");
  if (axes) {
    for (auto d : call.array("axes", {0, 2, 3}))
      dims[axis(d, dims.size())] = 1;
  } else if (suffix || lp) {
    auto d = axis(call.integer("axis", -1), dims.size());
    std::fill(dims.begin() + d, lp ? dims.begin() + d + 1 : dims.end(), 1);
  } else {
    std::fill(dims.begin() + 2, dims.end(), 1);
    if (batch)
      dims[0] = 1;
    dims[1] = groups;
  }

  auto cell = [&](int64_t i) {
    auto coord = positions(x.shape, i);
    if (grouped)
      coord[1] /= channels / groups;
    for (auto [d, v] : llvm::enumerate(dims))
      if (v == 1)
        coord[d] = 0;
    return offset(dims, coord);
  };
  auto inputAt = [&](int64_t i) {
    Real v = number(x, i);
    return grouped && stashType != x.element ? roundToType(v, stashType) : v;
  };
  auto power = lp ? call.integer("p", 2) : 2;
  std::vector<Moments> sums(elements(dims));
  if (!inference) {
    for (int64_t i = 0; i < x.count(); ++i) {
      auto &stats = sums[cell(i)];
      ++stats.count;
      if (!rms && !lp)
        stats.sum += inputAt(i);
    }
    for (int64_t i = 0; i < x.count(); ++i) {
      auto &stats = sums[cell(i)];
      auto delta = inputAt(i) - stats.mean();
      stats.spread += power == 1 ? std::abs(delta) : delta * delta;
    }
  }
  Real epsilon = call.scalar("epsilon", 1.e-5f);
  if (grouped && !stashType.isF64() && !stashType.isF32())
    epsilon = roundToType(epsilon, stashType);
  auto scale = (axes || lp) ? nullptr : call.slot(1);
  auto bias = (axes || lp || rms) ? nullptr : call.slot(2);
  int64_t inner = x.shape.size() < 2 ? 1 : elements(Dims(x.shape).drop_front(2));
  Tensor out(x.element, x.shape);
  for (int64_t i = 0; i < x.count(); ++i) {
    int64_t k = cell(i);
    auto &stats = sums[k];
    Real mean = inference ? number(call.inputs[3], k) : stats.mean();
    Real variance = inference ? number(call.inputs[4], k) : stats.variance();
    Real divisor = axes ? std::sqrt(variance) + 1.e-9L : std::sqrt(variance + epsilon);
    if (lp)
      divisor = power == 1 ? stats.spread : std::sqrt(stats.spread);
    Real result = lp && !divisor ? 0 : (inputAt(i) - mean) / divisor;
    if (grouped) {
      if (stashType != x.element && !stashType.isF64())
        result = roundToType(result, stashType);
      result = roundToType(result, x.element);
    }
    auto index = [&](const Tensor &t) {
      if (suffix)
        return broadcastOffset(t, x.shape, i);
      auto channel = i / inner % channels;
      return grouped && t.count() == groups ? channel / (channels / groups) : channel;
    };
    if (scale) {
      result *= number(*scale, index(*scale));
      if (grouped)
        result = roundToType(result, x.element);
    }
    if (bias) {
      result += number(*bias, index(*bias));
      if (grouped)
        result = roundToType(result, x.element);
    }
    put(out, i, result);
  }
  if (call.op.getNumResults() == 1)
    return {out};
  auto shape = batch ? Extents{channels} : dims;
  Tensor means(call.resultType(1, x.element), shape), stat(call.resultType(2, x.element), shape);
  Real momentum = call.scalar("momentum", .9f);
  for (auto [i, item] : llvm::enumerate(sums)) {
    if (batch) {
      put(means, i, momentum * number(call.inputs[3], i) + (1 - momentum) * item.mean());
      put(stat, i, momentum * number(call.inputs[4], i) + (1 - momentum) * item.variance());
    } else {
      put(means, i, item.mean());
      put(stat, i, 1 / std::sqrt(item.variance() + epsilon));
    }
  }
  return call.present({out, means, stat});
}
} // namespace tspc::reference
