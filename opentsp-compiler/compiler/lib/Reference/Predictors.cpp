// Logical scoring and selection for linear, kernel and legacy tree models.
#include "Operators.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>
#include <map>
#include <numeric>
#include <set>

using namespace mlir;
namespace tspc::reference {
namespace {
using Scores = std::vector<Real>;

Scores parameters(Call call, StringRef key) {
  Scores result;
  if (auto vals = call.op.params.getAs<DenseF32ArrayAttr>(key)) {
    llvm::append_range(result, vals.asArrayRef());
  } else if (auto v = call.attr((key + "_as_tensor").str()); v.has_t()) {
    auto type = source::elementType(call.op->getContext(), v.t().data_type());
    auto data = dense(type, v.t());
    for (int64_t i = 0; i < data.count(); ++i) result.push_back(number(data, i));
  }
  return result;
}

struct Prediction {
  Scores scores;
  int64_t decision = -1;
};

Prediction linear(Call call, ArrayRef<Real> x, size_t count) {
  auto weights = parameters(call, "coefficients"), bias = parameters(call, "intercepts");
  bool binary = call.name == "LinearClassifier" && count == 2 && weights.size() == x.size();
  size_t equations = binary ? 1 : count;
  if (weights.size() != equations * x.size() || (!bias.empty() && bias.size() != equations))
    throw Error("inconsistent linear model dimensions");
  Scores result(equations, 0);
  for (size_t c = 0; c < equations; ++c) {
    result[c] = std::inner_product(x.begin(), x.end(), weights.begin() + c * x.size(), Real(0));
    if (!bias.empty()) result[c] += bias[c];
  }
  if (binary) result = {-result.front(), result.front()};
  return {std::move(result)};
}

// Couple pairwise probabilities by minimizing the sum of squared
// residuals (p_ij * x_j - p_ji * x_i)^2 on the probability simplex.
// Preserve the original majority vote independently of calibration.
Scores probabilities(size_t count, const Scores &scores, const Scores &a, const Scores &b) {
  if (a.size() != scores.size() || b.size() != scores.size()) throw Error("incomplete SVM calibration");
  std::vector<Scores> q(count, Scores(count, 0));
  size_t pair = 0;
  for (size_t i = 0; i < count; ++i)
    for (size_t j = i + 1; j < count; ++j, ++pair) {
      Real fitted = 1 / (1 + std::exp(a[pair] * scores[pair] + b[pair]));
      Real p = std::clamp(fitted, 1.e-7L, 1 - 1.e-7L);
      q[i][i] += (1 - p) * (1 - p);
      q[j][j] += p * p;
      q[i][j] = q[j][i] = -p * (1 - p);
    }
  Scores result(count, 1.L / count), gradient(count);
  for (size_t k = 0; k < std::max<size_t>(100, count); ++k) {
    for (size_t i = 0; i < count; ++i)
      gradient[i] = std::inner_product(result.begin(), result.end(), q[i].begin(), Real(0));
    Real objective = std::inner_product(result.begin(), result.end(), gradient.begin(), Real(0));
    if (llvm::all_of(gradient, [&](Real v) { return std::abs(v - objective) < .005L / count; })) break;
    for (size_t i = 0; i < count; ++i) {
      Real step = (objective - gradient[i]) / q[i][i], scale = 1 / (1 + step);
      result[i] += step;
      objective = (objective + step * (2 * gradient[i] + step * q[i][i])) * scale * scale;
      for (size_t j = 0; j < count; ++j) {
        result[j] *= scale;
        gradient[j] = (gradient[j] + step * q[i][j]) * scale;
      }
    }
  }
  return result;
}

Prediction svm(Call call, ArrayRef<Real> x, size_t count) {
  auto coef = parameters(call, "coefficients"), offset = parameters(call, "rho");
  auto vectors = parameters(call, "support_vectors"), params = parameters(call, "kernel_params");
  auto sizes = call.array("vectors_per_class");
  bool classify = call.name == "SVMClassifier";
  int64_t n = classify ? std::accumulate(sizes.begin(), sizes.end(), int64_t(0)) : call.integer("n_supports");
  if (offset.empty() || n < 0 || size_t(n) * x.size() != vectors.size()) throw Error("invalid SVM dimensions");
  Scores scores;
  if (!n) {
    if (coef.size() != count * x.size()) throw Error("invalid linear SVM coefficients");
    for (size_t i = 0; i < count; ++i)
      scores.push_back(std::inner_product(x.begin(), x.end(), coef.begin() + i * x.size(), offset[0]));
  } else {
    auto kind = call.text("kernel_type", "LINEAR");
    if (kind != "LINEAR" && params.size() < 3) throw Error("missing kernel parameters");
    Scores kernels;
    for (int64_t i = 0; i < n; ++i) {
      auto v = vectors.begin() + i * x.size();
      Real dot = std::inner_product(x.begin(), x.end(), v, Real(0));
      if (kind == "POLY") dot = std::pow(params[0] * dot + params[1], int(params[2]));
      else if (kind == "SIGMOID") dot = std::tanh(params[0] * dot + params[1]);
      else if (kind == "RBF") {
        Real distance = 0;
        for (size_t j = 0; j < x.size(); ++j) distance += (x[j] - v[j]) * (x[j] - v[j]);
        dot = std::exp(-params[0] * distance);
      } else if (kind != "LINEAR") throw Error("invalid SVM kernel");
      kernels.push_back(dot);
    }
    if (classify) {
      if (count < 2 || sizes.size() != count || coef.size() != (count - 1) * n ||
          offset.size() != count * (count - 1) / 2 || llvm::any_of(sizes, [](auto s) { return s < 0; }))
        throw Error("invalid pairwise SVM dimensions");
      std::vector<int64_t> starts(count + 1), votes(count);
      std::partial_sum(sizes.begin(), sizes.end(), starts.begin() + 1);
      auto sum = [&](size_t row, size_t cls) {
        return std::inner_product(kernels.begin() + starts[cls], kernels.begin() + starts[cls + 1],
                                  coef.begin() + row * n + starts[cls], Real(0));
      };
      for (size_t i = 0; i < count; ++i)
        for (size_t j = i + 1; j < count; ++j) {
          Real margin = sum(j - 1, i) + sum(i, j) + offset[scores.size()];
          ++votes[margin > 0 ? i : j];
          scores.push_back(margin);
        }
      auto a = parameters(call, "prob_a"), b = parameters(call, "prob_b");
      if (!a.empty() || !b.empty()) scores = probabilities(count, scores, a, b);
      else if (count == 2) scores = {-scores.front(), scores.front()};
      return {std::move(scores), std::max_element(votes.begin(), votes.end()) - votes.begin()};
    }
    if (coef.size() != kernels.size()) throw Error("invalid SVM regressor coefficient count");
    scores.push_back(std::inner_product(kernels.begin(), kernels.end(), coef.begin(), offset.front()));
  }
  if (!classify && call.integer("one_class")) scores[0] = scores[0] > 0 ? 1 : -1;
  return {std::move(scores)};
}

Prediction treeScores(Call call, ArrayRef<Real> x, size_t count) {
  auto trees = call.array("nodes_treeids"), nodes = call.array("nodes_nodeids");
  auto yes = call.array("nodes_truenodeids"), no = call.array("nodes_falsenodeids");
  auto features = call.array("nodes_featureids"), missing = call.array("nodes_missing_value_tracks_true");
  auto cuts = parameters(call, "nodes_values");
  auto modes = call.op.params.getAs<ArrayAttr>("nodes_modes");
  auto n = nodes.size();
  if (!n || !modes || modes.size() != n || trees.size() != n || features.size() != n ||
      cuts.size() != n || yes.size() != n || no.size() != n || (!missing.empty() && missing.size() != n))
    throw Error("inconsistent tree arrays");
  using Key = std::pair<int64_t, int64_t>;
  std::map<Key, size_t> lookup;
  std::set<Key> children;
  auto mode = [&](size_t i) { return cast<StringAttr>(modes[i]).getValue(); };
  for (size_t i = 0; i < n; ++i) {
    if (!lookup.emplace(Key{trees[i], nodes[i]}, i).second) throw Error("duplicate tree node");
    if (mode(i) == "LEAF") continue;
    children.emplace(trees[i], yes[i]);
    children.emplace(trees[i], no[i]);
  }
  std::set<Key> leaves;
  for (auto [key, idx] : lookup) {
    if (children.count(key)) continue;
    size_t i = idx, remaining = n;
    while (mode(i) != "LEAF") {
      if (!remaining-- || uint64_t(features[i]) >= x.size()) throw Error("invalid tree path");
      Real v = x[features[i]], cut = cuts[i];
      bool left;
      if (std::isnan(v)) left = !missing.empty() && missing[i];
      else if (mode(i) == "BRANCH_LEQ") left = v <= cut;
      else if (mode(i) == "BRANCH_LT") left = v < cut;
      else if (mode(i) == "BRANCH_GTE") left = v >= cut;
      else if (mode(i) == "BRANCH_GT") left = v > cut;
      else if (mode(i) == "BRANCH_EQ") left = v == cut;
      else if (mode(i) == "BRANCH_NEQ") left = v != cut;
      else throw Error("invalid tree comparison");
      i = lookup.at({trees[i], left ? yes[i] : no[i]});
    }
    leaves.emplace(trees[i], nodes[i]);
  }
  if (leaves.empty()) throw Error("tree ensemble has no root");
  bool classify = call.name == "TreeEnsembleClassifier";
  std::string prefix = classify ? "class_" : "target_";
  auto rows = call.array(prefix + "treeids"), cols = call.array(prefix + "nodeids");
  auto ids = call.array(prefix + "ids");
  auto weights = parameters(call, prefix + "weights"), base = parameters(call, "base_values");
  if (rows.size() != weights.size() || cols.size() != weights.size() || ids.size() != weights.size())
    throw Error("inconsistent tree leaf weights");
  auto aggregate = call.text("aggregate_function", "SUM");
  Scores scores(count, 0);
  std::vector<bool> seen(count);
  for (size_t k = 0; k < ids.size(); ++k) {
    size_t i = ids[k];
    if (i >= count) throw Error("invalid tree target index");
    if (!leaves.count({rows[k], cols[k]})) continue;
    if (!seen[i]) scores[i] = weights[k];
    else if (aggregate == "MIN") scores[i] = std::min(scores[i], weights[k]);
    else if (aggregate == "MAX") scores[i] = std::max(scores[i], weights[k]);
    else scores[i] += weights[k];
    seen[i] = true;
  }
  for (size_t i = 0; i < count; ++i) {
    if (aggregate == "AVERAGE") scores[i] /= leaves.size();
    if (i < base.size()) scores[i] += base[i];
  }
  return {std::move(scores)};
}
} // namespace

Results predict(Call call) {
  auto &input = call.inputs.front();
  if (input.shape.empty() || input.shape.size() > 2) throw Error("expected a feature matrix");
  auto rows = input.shape.size() == 1 ? 1 : input.shape[0], width = input.shape.back();
  auto classes = call.op.params.getAs<ArrayAttr>("classlabels_strings");
  auto ids = call.array("classlabels_ints", call.array("classlabels_int64s"));
  bool classifier = call.name.ends_with("Classifier");
  int64_t count = classifier ? int64_t(classes ? classes.size() : ids.size()) :
                  call.integer("targets", call.integer("n_targets", 1));
  if (count <= 0) throw Error("missing target count");
  auto transform = llvm::StringSwitch<int>(call.text("post_transform", "NONE"))
                       .Case("NONE", 0).Case("SOFTMAX", 1).Case("LOGISTIC", 2)
                       .Case("SOFTMAX_ZERO", 3).Case("PROBIT", 4).Default(-1);
  auto scoreType = Float32Type::get(call.op->getContext());
  int64_t stride = count;
  if (call.name == "SVMClassifier" && count > 2 && !call.array("vectors_per_class").empty() &&
      !call.op.params.get("prob_a")) stride = count * (count - 1) / 2;
  Tensor scores(scoreType, {rows, stride});
  Tensor labels;
  if (classifier) labels = Tensor(call.element, {rows});
  for (int64_t i = 0; i < rows; ++i) {
    Scores x(width);
    for (int64_t k = 0; k < width; ++k) x[k] = number(input, i * width + k);
    auto result = call.name.starts_with("Linear") ? linear(call, x, count) :
                  call.name.starts_with("SVM") ? svm(call, x, count) : treeScores(call, x, count);
    auto &v = result.scores;
    if (int64_t(v.size()) != stride) throw Error("invalid prediction score count");
    transformScores(v, transform);
    for (int64_t k = 0; k < stride; ++k) put(scores, i * stride + k, v[k]);
    if (!classifier) continue;
    int64_t id = result.decision;
    if (id < 0) id = std::max_element(v.begin(), v.end()) - v.begin();
    if (id >= count) throw Error("invalid predictor class");
    if (classes) labels.strings->at(i) = cast<StringAttr>(classes[id]).str();
    else labels.write<int64_t>(i, ids[id]);
  }
  return classifier ? Results{labels, scores} : Results{scores};
}
} // namespace tspc::reference
