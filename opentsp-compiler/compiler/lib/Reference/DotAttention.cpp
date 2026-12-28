// Row-wise scaled dot products with explicit cache and masking semantics.
#include "Operators.h"
#include <cmath>
#include <limits>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor unpack(const Tensor &x, int64_t heads) {
  if (x.shape.size() == 4)
    return x;
  if (x.shape.size() != 3 || heads < 1 || x.shape.back() % heads)
    throw Error("invalid packed head layout");
  Tensor view = x;
  view.shape = {x.shape[0], x.shape[1], heads, x.shape[2] / heads};
  return permuted(view, {0, 2, 1, 3});
}

Tensor append(const Tensor &x, const Tensor *history) {
  if (!history)
    return x;
  if (history->shape.size() != 4 || history->shape[0] != x.shape[0] ||
      history->shape[1] != x.shape[1] || history->shape[3] != x.shape[3])
    throw Error("attention cache shape mismatch");
  return concatenate({*history, x}, 2);
}

struct Precision {
  Tensor scratch;
  explicit Precision(Type type) : scratch(type, {}) {}
  Real operator()(Real v) {
    if (scratch.element.isF32())
      return float(v);
    if (scratch.element.isF64())
      return double(v);
    put(scratch, 0, v);
    return number(scratch, 0);
  }
};

Real attentionBias(const Tensor *mask, Dims shape, int64_t row, int64_t j) {
  if (!mask)
    return 0;
  if (mask->shape.empty())
    throw Error("missing attention mask dimension");
  int64_t width = mask->shape.back();
  if (j >= width)
    return -std::numeric_limits<Real>::infinity();
  Extents original(shape.begin(), shape.end());
  original.back() = width;
  Real v = number(*mask, broadcastOffset(*mask, original, row * width + j));
  if (mask->element.isInteger(1))
    return v ? 0 : -std::numeric_limits<Real>::infinity();
  return v;
}
} // namespace

Results attention(Call call) {
  auto q = unpack(call.inputs[0], call.integer("q_num_heads"));
  auto *mask = call.slot(3), *pastK = call.slot(4), *pastV = call.slot(5), *lengths = call.slot(6);
  auto k = append(unpack(call.inputs[1], call.integer("kv_num_heads")), pastK);
  auto v = append(unpack(call.inputs[2], call.integer("kv_num_heads")), pastV);
  int64_t batches = q.shape[0], heads = q.shape[1], time = q.shape[2], dim = q.shape[3];
  int64_t groups = k.shape[1], keys = k.shape[2], values = v.shape[3], past = pastK ? pastK->shape[2] : 0;
  if (!groups || heads % groups || k.shape[0] != batches || k.shape[3] != dim ||
      v.shape != Extents{batches, groups, keys, values} || bool(pastK) != bool(pastV))
    throw Error("inconsistent attention inputs");
  Tensor y(q.element, {batches, heads, time, values});
  Tensor scores(q.element, {batches, heads, time, keys});
  auto precision = call.integer("softmax_precision");
  Precision input(q.element), soft(precision ? source::elementType(q.element.getContext(), precision) : q.element);
  Real scale = input(std::sqrt(call.scalar("scale", 1 / std::sqrt(Real(dim)))));
  Real cap = call.scalar("softcap", 0), negInf = -std::numeric_limits<Real>::infinity();
  int64_t mode = call.integer("qk_matmul_output_mode");
  int64_t left = call.integer("left_window_size", -1), right = call.integer("right_window_size", -1);
  if (call.integer("is_causal")) right = 0;
  std::vector<Real> logits(keys);
  for (int64_t row = 0; row < elements(Dims(q.shape).take_front(3)); ++row) {
    int64_t b = row / (heads * time), h = (row / time) % heads;
    int64_t start = (b * groups + h / (heads / groups)) * keys;
    int64_t valid = lengths ? int64_t(number(*lengths, b)) : keys;
    int64_t position = row % time + (lengths ? valid - time : past);
    Real maximum = negInf;
    bool allMasked = true;
    for (int64_t j = 0; j < keys; ++j) {
      Real dot = 0;
      for (int64_t i = 0; i < dim; ++i)
        dot += input(number(q, row * dim + i) * scale) * input(number(k, (start + j) * dim + i) * scale);
      dot = input(dot);
      Real capped = cap ? input(cap * std::tanh(dot / cap)) : dot;
      Real bias = attentionBias(mask, scores.shape, row, j);
      if (j >= valid || (left >= 0 && position - j > left) || (right >= 0 && j - position > right))
        bias = negInf;
      allMasked &= bias == negInf;
      Real combined = input(capped + bias);
      if (mode != 3)
        put(scores, row * keys + j, mode == 0 ? dot : mode == 1 ? capped : combined);
      logits[j] = soft(combined);
      maximum = (std::isnan(maximum) || std::isnan(logits[j]))
                    ? std::numeric_limits<Real>::quiet_NaN()
                    : std::max(maximum, logits[j]);
    }
    Real sum = 0;
    for (auto &v : logits) {
      v = allMasked || maximum == negInf ? 0 : soft(std::exp(soft(v - maximum)));
      sum = soft.scratch.element.isBF16() ? soft(sum + v) : sum + v;
    }
    sum = soft(sum);
    for (int64_t j = 0; j < keys; ++j) {
      logits[j] = sum == 0 ? 0 : input(soft(logits[j] / sum));
      if (mode == 3)
        put(scores, row * keys + j, logits[j]);
    }
    for (int64_t i = 0; i < values; ++i) {
      Real acc = 0;
      if (!allMasked)
        for (int64_t j = 0; j < keys; ++j)
          acc += logits[j] * number(v, (start + j) * values + i);
      put(y, row * values + i, acc);
    }
  }
  if (call.inputs[0].shape.size() == 3) {
    y = permuted(y, {0, 2, 1, 3});
    y.shape = {batches, time, heads * values};
  }
  return call.present({y, k, v, scores});
}

// Each modifier sees the full score/probability tensor. A modifier may
// communicate between any two coordinates, including different batches.
Results Evaluator::modifiedAttention(Application op, Args args) {
  Call call(op, args);
  if (args.size() != 3 || llvm::any_of(args, [](auto &arg) { return arg.shape.size() != 4; }))
    throw Error("expected three rank-four attention operands");
  const Tensor &q = args[0], &k = args[1], &v = args[2];
  int64_t batches = q.shape[0], heads = q.shape[1], queries = q.shape[2], dim = q.shape[3];
  int64_t groups = k.shape[1], keys = k.shape[2], values = v.shape[3];
  if (dim == 0 || groups == 0 || heads % groups || k.shape[3] != dim || k.shape[0] != batches ||
      v.shape != Extents{batches, groups, keys, values})
    throw Error("inconsistent modified attention inputs");
  auto precision = call.integer("softmax_precision", q.element.isF64() ? onnx::TensorProto::DOUBLE
                                                                         : onnx::TensorProto::FLOAT);
  Type compute = source::elementType(q.element.getContext(), precision);
  if (!compute || !isa<FloatType>(compute)) throw Error("invalid softmax precision");
  Precision input(q.element), soft(compute);
  Real scale = input(std::sqrt(call.scalar("scale", 1 / std::sqrt(Real(dim)))));
  int64_t rows = elements(Dims(q.shape).take_front(3));
  Extents shape{batches, heads, queries, keys};
  auto applyRegion = [&](StringRef key, Tensor argument) {
    for (auto [i, name] : llvm::enumerate(op.getRegionNames())) {
      if (cast<StringAttr>(name).getValue() != key) continue;
      regionArguments.push_back(json::Object{{"name", key}, {"start", int64_t(trace.size())},
                                             {"inputs", json::Array{argument.encode()}}});
      auto result = run(op.getRegion(i).front(), {argument});
      if (result.size() != 1 || result[0].element != compute || result[0].shape != shape)
        throw Error("invalid attention modifier result");
      return result[0];
    }
    return argument;
  };
  auto groupStart = [&](int64_t row) {
    return (row / queries / (heads / groups)) * keys;
  };
  Tensor scores(compute, shape);
  for (int64_t row = 0; row < rows; ++row)
    for (int64_t col = 0; col < keys; ++col) {
      Real product = 0;
      for (int64_t i = 0; i < dim; ++i)
        product += input(scale * number(q, row * dim + i)) *
                   input(scale * number(k, (groupStart(row) + col) * dim + i));
      put(scores, row * keys + col, input(product));
    }
  scores = applyRegion("score_mod", scores);
  Tensor probabilities(compute, shape);
  for (int64_t row = 0; row < rows; ++row) {
    int64_t begin = row * keys;
    Real maximum = -std::numeric_limits<Real>::infinity();
    for (int64_t j = 0; j < keys; ++j) {
      Real s = number(scores, begin + j);
      maximum = (std::isnan(maximum) || std::isnan(s))
                    ? std::numeric_limits<Real>::quiet_NaN()
                    : std::max(maximum, s);
    }
    Real sum = 0;
    for (int64_t j = begin; j < begin + keys; ++j) {
      put(probabilities, j, std::exp(soft(number(scores, j) - maximum)));
      sum = soft(sum + number(probabilities, j));
    }
    for (int64_t j = begin; j < begin + keys; ++j)
      put(probabilities, j, number(probabilities, j) / sum);
  }
  probabilities = applyRegion("prob_mod", probabilities);
  Tensor out(v.element, {batches, heads, queries, values});
  for (int64_t row = 0; row < rows; ++row)
    for (int64_t col = 0; col < values; ++col) {
      Real total = 0;
      for (int64_t j = 0; j < keys; ++j)
        total += number(probabilities, row * keys + j) *
                 soft(number(v, (groupStart(row) + j) * values + col));
      put(out, row * values + col, soft(total));
    }
  return {out};
}
} // namespace tspc::reference
