// ONNX-ML feature selection, label tables and ordered tree traversal.
#include "Operators.h"
#include <cmath>
#include <limits>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor parameter(Call call, StringRef name) {
  auto literal = call.attr(name);
  if (!literal.has_t())
    throw Error("missing estimator parameter " + name.str());
  auto type = source::elementType(call.element.getContext(), literal.t().data_type());
  if (!type) throw Error("invalid estimator element type");
  return dense(type, literal.t());
}

Tensor labels(Call call, StringRef prefix, Type type) {
  auto key = [&](StringRef suffix) { return (prefix + suffix).str(); };
  if (call.op.params.get(key("_tensor"))) return parameter(call, key("_tensor"));
  if (auto words = call.op.params.getAs<ArrayAttr>(key("_strings"))) {
    Tensor t(type, {int64_t(words.size())});
    if (!t.strings) throw Error("inconsistent string label table");
    for (auto [i, word] : llvm::enumerate(words))
      (*t.strings)[i] = cast<StringAttr>(word).str();
    return t;
  }
  if (auto a = call.op.params.getAs<DenseF32ArrayAttr>(key("_floats"))) {
    Tensor t(type, {a.size()});
    for (auto [i, n] : llvm::enumerate(a.asArrayRef())) t.write(i, n);
    return t;
  }
  if (auto a = call.op.array(key("_int64s"))) {
    Tensor t(type, {int64_t(a->size())});
    for (auto [i, n] : llvm::enumerate(*a)) t.write(i, n);
    return t;
  }
  throw Error("missing label table");
}

Tensor encode(Call call) {
  auto &x = call.inputs.front();
  auto keys = labels(call, "keys", x.element), values = labels(call, "values", call.element);
  if (keys.count() != values.count() || keys.element != x.element || values.element != call.element)
    throw Error("invalid label table signature");
  Tensor fallback(call.element, {});
  if (call.op.params.get("default_tensor"))
    fallback = parameter(call, "default_tensor");
  else if (fallback.strings)
    fallback.strings->front() = call.text("default_string", "_Unused");
  else if (isa<IntegerType>(call.element))
    put(fallback, 0, call.integer("default_int64", -1));
  else
    put(fallback, 0, call.scalar("default_float", -0.f));
  Tensor out(call.element, x.shape);
  for (int64_t i = 0; i < x.count(); ++i) {
    out.copyFrom(i, fallback, 0, 1);
    for (int64_t j = keys.count(); j-- > 0;) {
      if (x.strings) {
        if (x.stringAt(i) != keys.stringAt(j)) continue;
      } else {
        auto a = number(x, i), b = number(keys, j);
        if (a != b && !(std::isnan(a) && std::isnan(b))) continue;
      }
      out.copyFrom(i, values, j, 1);
      break;
    }
  }
  return out;
}

Real probit(Real p) {
  if (p < 0 || p > 1) return std::numeric_limits<Real>::quiet_NaN();
  if (p == 0 || p == 1)
    return p ? std::numeric_limits<Real>::infinity() : -std::numeric_limits<Real>::infinity();
  // Invert the smaller tail to avoid cancellation near one.
  Real lo = 0, hi = 64, tail = std::min(p, 1 - p);
  for (int i = 0; i < 80; ++i) {
    Real z = (lo + hi) / 2;
    if (std::erfc(z / std::sqrt(Real(2))) / 2 > tail) lo = z;
    else hi = z;
  }
  return p < .5L ? -lo : lo;
}

} // namespace

void transformScores(MutableArrayRef<Real> scores, int64_t mode) {
  if (scores.empty() || mode == 0) return;
  if (mode == 1 || mode == 3) {
    Real high = *std::max_element(scores.begin(), scores.end()), sum = 0;
    for (auto &x : scores) {
      x = mode == 3 && std::abs(x) <= 1e-7L ? x * std::exp(-high) : std::exp(x - high);
      sum += x;
    }
    for (auto &x : scores) x = sum == 0 ? .5L : x / sum;
  } else if (mode == 2 || mode == 4) {
    for (auto &x : scores) x = mode == 2 ? 1 / (1 + std::exp(-x)) : probit(x);
  } else {
    throw Error("invalid ensemble transform");
  }
}

namespace {
Tensor trees(Call call) {
  const auto &x = call.inputs.front();
  auto roots = call.array("tree_roots"), feature = call.array("nodes_featureids");
  auto yes = call.array("nodes_truenodeids"), no = call.array("nodes_falsenodeids");
  auto yesLeaf = call.array("nodes_trueleafs"), noLeaf = call.array("nodes_falseleafs");
  auto missing = call.array("nodes_missing_value_tracks_true");
  auto labels = call.array("leaf_targetids");
  auto modes = parameter(call, "nodes_modes"), splits = parameter(call, "nodes_splits");
  auto weights = parameter(call, "leaf_weights");
  int64_t targets = call.integer("n_targets", 1), agg = call.integer("aggregate_function", 1);
  int64_t nodes = modes.count();
  if (x.shape.size() != 2 || !nodes || roots.empty() || splits.count() != nodes ||
      weights.count() != int64_t(labels.size()) || targets < 1 || agg < 0 || agg > 3)
    throw Error("invalid tree ensemble dimensions");
  if (missing.empty()) missing.resize(nodes);
  for (auto *column : {&feature, &yes, &no, &yesLeaf, &noLeaf, &missing})
    if (column->size() != size_t(nodes)) throw Error("inconsistent tree node count");
  // Member lists follow node storage order, independent of the route taken.
  std::vector<std::vector<Real>> sets(nodes);
  if (call.op.params.get("membership_values")) {
    auto members = parameter(call, "membership_values");
    int64_t i = 0;
    for (int64_t n = 0; n < nodes; ++n) {
      if (modes.read<uint8_t>(n) != 6) continue;
      while (i < members.count() && !std::isnan(number(members, i)))
        sets[n].push_back(number(members, i++));
      if (i++ >= members.count()) throw Error("unterminated member set");
    }
    if (i != members.count()) throw Error("unused membership value");
  }
  Tensor out(call.element, {x.shape[0], targets});
  for (int64_t row = 0; row < x.shape[0]; ++row) {
    Real bound = x.element.isF64() ? Real(std::numeric_limits<double>::max()) :
                                     std::numeric_limits<float>::max();
    std::vector<Real> scores(targets, agg == 2 ? bound : agg == 3 ? -bound : 0);
    for (int64_t root : roots) {
      int64_t n = root, remaining = nodes;
      while (true) {
        if (n < 0 || n >= nodes || !remaining--) throw Error("invalid or cyclic tree path");
        if (yesLeaf[n] && noLeaf[n] && yes[n] == no[n]) {
          n = yes[n];
          break;
        }
        if (feature[n] < 0 || feature[n] >= x.shape[1]) throw Error("invalid tree feature");
        Real v = number(x, row * x.shape[1] + feature[n]), b = number(splits, n);
        bool take = missing[n];
        if (!std::isnan(v)) {
          switch (modes.read<uint8_t>(n)) {
          case 0: take = v <= b; break;
          case 1: take = v < b; break;
          case 2: take = v >= b; break;
          case 3: take = v > b; break;
          case 4: take = v == b; break;
          case 5: take = v != b; break;
          case 6: take = llvm::is_contained(sets[n], v); break;
          default: throw Error("unknown tree predicate");
          }
        }
        bool leaf = take ? yesLeaf[n] : noLeaf[n];
        n = take ? yes[n] : no[n];
        if (leaf) break;
      }
      if (n < 0 || n >= weights.count() || labels[n] < 0 || labels[n] >= targets)
        throw Error("invalid tree leaf");
      auto &score = scores[labels[n]];
      auto weight = number(weights, n);
      if (agg == 2) score = std::min(score, weight);
      else if (agg == 3) score = std::max(score, weight);
      else score += agg == 0 ? weight / roots.size() : weight;
    }
    transformScores(scores, call.integer("post_transform"));
    for (auto [j, value] : llvm::enumerate(scores))
      put(out, row * targets + j, value);
  }
  return out;
}
} // namespace

Results estimator(Call call) {
  if (call.name == "TreeEnsemble") return {trees(call)};
  if (call.name == "LabelEncoder") return {encode(call)};
  auto &x = call.inputs.front();
  if (call.name == "Binarizer") {
    Tensor out(call.element, x.shape);
    Real threshold = call.scalar("threshold", 0);
    for (int64_t i = 0; i < x.count(); ++i)
      put(out, i, number(x, i) > threshold);
    return {out};
  }
  auto &indices = call.inputs[1];
  if (x.shape.empty()) throw Error("feature table is scalar");
  Extents shape = x.shape;
  if (shape.size() == 1) shape.insert(shape.begin(), 1);
  int64_t features = shape.back();
  shape.back() = indices.count();
  Tensor out(call.element, shape);
  for (int64_t i = 0; i < out.count(); ++i) {
    auto j = axis(indices.read<int64_t>(i % indices.count()), features);
    out.copyFrom(i, x, (i / indices.count()) * features + j, 1);
  }
  return {out};
}
} // namespace tspc::reference
