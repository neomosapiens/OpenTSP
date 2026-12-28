// Express the ai.onnx.ml estimators through general ONNX operators, which the
// compiler lowers for every type, extent and placement. Each rule states one
// operator's definition. A form without a rule is left alone, so that a later
// stage reports it by its own name.
#include "Export.h"
#include "Functions.h"
#include "tspc/Source/Onnx.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "onnx/defs/attr_proto_util.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include <limits>
#include <map>
#include <numeric>

using namespace mlir;
namespace tspc::source {
namespace {
using Name = std::string;
using Names = std::vector<Name>;
using Ints = std::vector<int64_t>;
using Reals = std::vector<double>;
using Attr = onnx::AttributeProto;
using Kind = onnx::TensorProto;
constexpr int generalRevision = 26, estimatorRevision = 5;

struct Uncovered {};

class Estimator {
  OnnxOp op;
  onnx::GraphProto graph;
  std::map<Name, Attr> attrs;
  Names in;
  SmallVector<RankedTensorType> types;
  Name stem;
  unsigned next = 0;
  int work = Kind::FLOAT;  // the type in which scores are computed

public:
  explicit Estimator(OnnxOp op) : op(op) {}

private:
  Name emit(StringRef kind, Names args, std::vector<Attr> list = {}, StringRef domain = "") {
    auto *node = graph.add_node();
    node->set_op_type(kind.str());
    node->set_domain(domain.str());
    for (auto &arg : args)
      node->add_input(arg);
    for (auto &a : list)
      *node->add_attribute() = a;
    auto name = stem + "__" + std::to_string(next++);
    node->add_output(name);
    return name;
  }
  template <typename T> static Attr set(const char *key, T value) { return onnx::MakeAttribute(key, value); }

  Name constant(Kind tensor) { return emit("Constant", {}, {set("value", std::move(tensor))}); }
  Name ints(const Ints &values) {
    Kind t;
    t.set_data_type(Kind::INT64);
    t.add_dims(values.size());
    for (auto v : values)
      t.add_int64_data(v);
    return constant(t);
  }
  static Kind reals(const Reals &values, const Ints &dims, int type) {
    Kind t;
    t.set_data_type(type);
    for (auto d : dims)
      t.add_dims(d);
    for (auto v : values)
      type == Kind::DOUBLE ? t.add_double_data(v) : t.add_float_data(float(v));
    return t;
  }
  Name table(const Reals &values, const Ints &dims) { return constant(reals(values, dims, work)); }
  Name number(double value) { return table({value}, {}); }
  Name cast(const Name &x, int to) { return emit("Cast", {x}, {set("to", int64_t(to))}); }

  const Attr *find(const Name &key) const {
    auto it = attrs.find(key);
    return it == attrs.end() ? nullptr : &it->second;
  }
  int64_t integer(const Name &key, int64_t otherwise = 0) const { return find(key) ? find(key)->i() : otherwise; }
  Name text(const Name &key, StringRef otherwise) const { return find(key) ? find(key)->s() : otherwise.str(); }
  Ints list(const Name &key) const {
    return find(key) ? Ints(find(key)->ints().begin(), find(key)->ints().end()) : Ints();
  }
  Names words(const Name &key) const {
    return find(key) ? Names(find(key)->strings().begin(), find(key)->strings().end()) : Names();
  }
  Reals numbers(const Name &key) const {
    if (auto *a = find(key); a && a->floats_size())
      return Reals(a->floats().begin(), a->floats().end());
    auto *a = find(key + "_as_tensor");
    if (!a || !a->has_t())
      return {};
    auto &t = a->t();
    if (t.data_type() != Kind::DOUBLE && t.data_type() != Kind::FLOAT)
      throw Uncovered();
    bool wide = t.data_type() == Kind::DOUBLE;
    if (!t.has_raw_data())
      return wide ? Reals(t.double_data().begin(), t.double_data().end())
                  : Reals(t.float_data().begin(), t.float_data().end());
    Reals values(t.raw_data().size() / (wide ? 8 : 4));
    for (size_t i = 0; i < values.size(); ++i) {
      if (wide) {
        memcpy(&values[i], t.raw_data().data() + 8 * i, 8);
      } else {
        float v;
        memcpy(&v, t.raw_data().data() + 4 * i, 4);
        values[i] = v;
      }
    }
    return values;
  }

  Type element(size_t i = 0) const { return types[i].getElementType(); }
  bool isText(size_t i = 0) const { return isa<StringType>(element(i)); }
  Name working(size_t i = 0) { return element(i) == wanted() ? in[i] : cast(in[i], work); }
  Type wanted() {
    Builder b(op.getContext());
    return work == Kind::DOUBLE ? Type(b.getF64Type()) : Type(b.getF32Type());
  }
  Name narrow(const Name &x) { return work == Kind::FLOAT ? x : cast(x, Kind::FLOAT); }

  // The feature matrix of a predictor. One row can come without its axis.
  Name matrix() {
    if (types[0].getRank() < 1 || types[0].getRank() > 2)
      throw Uncovered();
    auto x = working();
    return types[0].getRank() == 1 ? emit("Unsqueeze", {x, ints({0})}) : x;
  }

  Name transform(const Name &scores) {
    auto mode = text("post_transform", "NONE");
    if (mode == "NONE")
      return scores;
    if (mode == "LOGISTIC")
      return emit("Sigmoid", {scores});
    if (mode == "SOFTMAX")
      return emit("Softmax", {scores}, {set("axis", int64_t(-1))});
    if (mode != "SOFTMAX_ZERO")
      throw Uncovered();
    // A score near zero is a class without votes. It keeps its size in the sum.
    auto axis = ints({-1});
    auto high = emit("ReduceMax", {scores, axis});
    auto idle = emit("LessOrEqual", {emit("Abs", {scores}), number(1e-7)});
    auto share = emit("Where", {idle, emit("Mul", {scores, emit("Exp", {emit("Neg", {high})})}),
                                emit("Exp", {emit("Sub", {scores, high})})});
    auto sum = emit("ReduceSum", {share, axis});
    auto none = emit("Equal", {sum, number(0)});
    return emit("Where", {none, number(.5), emit("Div", {share, emit("Where", {none, number(1), sum})})});
  }

  Name label(const Name &index) {
    auto keys = words("classlabels_strings");
    auto ids = list("classlabels_ints");
    if (ids.empty())
      ids = list("classlabels_int64s");
    if (keys.empty())
      return emit("Gather", {ints(ids), index}, {set("axis", int64_t(0))});
    Ints positions(keys.size());
    std::iota(positions.begin(), positions.end(), 0);
    return emit("LabelEncoder", {index}, {set("keys_int64s", positions), set("values_strings", keys)}, "ai.onnx.ml");
  }
  int64_t classes() const {
    auto n = words("classlabels_strings").size() + list("classlabels_ints").size() + list("classlabels_int64s").size();
    if (!n)
      throw Uncovered();
    return n;
  }
  Name largest(const Name &scores) {
    return emit("ArgMax", {scores}, {set("axis", int64_t(1)), set("keepdims", int64_t(0))});
  }
  // The order of the transformed scores is the order of the scores, except where small ones are special.
  Names classified(const Name &scores) {
    auto shown = transform(scores);
    return {label(largest(text("post_transform", "NONE") == "SOFTMAX_ZERO" ? shown : scores)), narrow(shown)};
  }

  // x * W' + b for the rows of W
  Name affine(const Name &x, const Reals &rows, int64_t count, const Reals &bias) {
    if (count <= 0 || rows.empty() || rows.size() % count)
      throw Uncovered();
    int64_t width = rows.size() / count;
    if (types[0].getShape().back() != width || (!bias.empty() && int64_t(bias.size()) != count))
      throw std::runtime_error("inconsistent model dimensions");
    Reals columns(rows.size());
    for (int64_t i = 0; i < count; ++i)
      for (int64_t j = 0; j < width; ++j)
        columns[j * count + i] = rows[i * width + j];
    auto y = emit("MatMul", {x, table(columns, {width, count})});
    return bias.empty() ? y : emit("Add", {y, table(bias, {count})});
  }
  Name both(const Name &score) {
    return emit("Concat", {emit("Neg", {score}), score}, {set("axis", int64_t(1))});
  }

  Names linear(bool classify) {
    auto weights = numbers("coefficients"), bias = numbers("intercepts");
    if (!classify)
      return {narrow(transform(affine(matrix(), weights, integer("targets", 1), bias)))};
    auto count = classes();
    bool binary = count == 2 && int64_t(weights.size()) == types[0].getShape().back();
    auto scores = affine(matrix(), weights, binary ? 1 : count, bias);
    return classified(binary ? both(scores) : scores);
  }

  Names machine(bool classify) {
    auto coef = numbers("coefficients"), offset = numbers("rho"), vectors = numbers("support_vectors");
    auto params = numbers("kernel_params");
    auto sizes = list("vectors_per_class");
    int64_t width = types[0].getShape().back(), count = classify ? classes() : 1;
    int64_t n = classify ? std::accumulate(sizes.begin(), sizes.end(), int64_t(0)) : integer("n_supports");
    if (offset.empty() || n < 0 || int64_t(vectors.size()) != n * width)
      throw std::runtime_error("invalid support vector dimensions");
    auto x = matrix();
    auto decide = [&](const Name &score) {
      if (!integer("one_class"))
        return score;
      return emit("Where", {emit("Greater", {score, number(0)}), number(1), number(-1)});
    };
    if (!n) {
      auto scores = affine(x, coef, count, Reals(count, offset[0]));
      return classify ? classified(scores) : Names{narrow(transform(decide(scores)))};
    }
    auto kind = text("kernel_type", "LINEAR");
    if (kind != "LINEAR" && params.size() < 3)
      throw std::runtime_error("missing kernel parameters");
    Name kernel;
    if (kind == "RBF") {
      auto gap = emit("Sub", {emit("Unsqueeze", {x, ints({1})}), table(vectors, {1, n, width})});
      auto squares = emit("ReduceSumSquare", {gap, ints({2})}, {set("keepdims", int64_t(0))});
      kernel = emit("Exp", {emit("Mul", {squares, number(-params[0])})});
    } else {
      kernel = affine(x, vectors, n, {});
      if (kind != "LINEAR")
        kernel = emit("Add", {emit("Mul", {kernel, number(params[0])}), number(params[1])});
      if (kind == "SIGMOID")
        kernel = emit("Tanh", {kernel});
      else if (kind == "POLY")
        kernel = emit("Pow", {kernel, number(int(params[2]))});
      else if (kind != "LINEAR")
        throw std::runtime_error("invalid kernel");
    }
    auto weighted = [&](const Reals &columns, int64_t outputs, const Reals &bias) {
      return emit("Add", {emit("MatMul", {kernel, table(columns, {n, outputs})}), table(bias, {outputs})});
    };
    if (!classify) {
      if (int64_t(coef.size()) != n)
        throw std::runtime_error("invalid regressor coefficients");
      return {narrow(transform(decide(weighted(coef, 1, {offset[0]}))))};
    }
    int64_t pairs = count * (count - 1) / 2;
    if (!numbers("prob_a").empty() || !numbers("prob_b").empty())
      throw Uncovered();  // coupled probabilities need an iterative solver
    if (count < 2 || int64_t(sizes.size()) != count || int64_t(coef.size()) != (count - 1) * n ||
        int64_t(offset.size()) != pairs)
      throw std::runtime_error("invalid pairwise dimensions");
    // One column for each pair of classes. A pair votes for its first class where its margin is positive.
    Reals columns(n * pairs), votes(pairs * count), start(count);
    Ints first(count + 1);
    std::partial_sum(sizes.begin(), sizes.end(), first.begin() + 1);
    for (int64_t i = 0, p = 0; i < count; ++i)
      for (int64_t j = i + 1; j < count; ++j, ++p) {
        for (int64_t k = first[i]; k < first[i + 1]; ++k)
          columns[k * pairs + p] = coef[(j - 1) * n + k];
        for (int64_t k = first[j]; k < first[j + 1]; ++k)
          columns[k * pairs + p] = coef[i * n + k];
        votes[p * count + i] = 1;
        votes[p * count + j] = -1;
        ++start[j];
      }
    auto margins = weighted(columns, pairs, offset);
    auto wins = emit("Where", {emit("Greater", {margins, number(0)}), number(1), number(0)});
    auto tally = emit("Add", {emit("MatMul", {wins, table(votes, {pairs, count})}), table(start, {count})});
    return {label(largest(tally)), narrow(transform(count == 2 ? both(margins) : margins))};
  }

  Names trees(bool classify) {
    auto tree = list("nodes_treeids"), id = list("nodes_nodeids"), feature = list("nodes_featureids");
    auto yes = list("nodes_truenodeids"), no = list("nodes_falsenodeids");
    auto missing = list("nodes_missing_value_tracks_true");
    auto cut = numbers("nodes_values");
    auto mode = words("nodes_modes");
    Name prefix = classify ? "class_" : "target_";
    auto leafTree = list(prefix + "treeids"), leafNode = list(prefix + "nodeids"), leafSlot = list(prefix + "ids");
    auto weight = numbers(prefix + "weights"), base = numbers("base_values");
    int64_t count = classify ? classes() : integer("n_targets", 1);
    size_t n = id.size();
    if (!n || tree.size() != n || feature.size() != n || yes.size() != n || no.size() != n || cut.size() != n ||
        mode.size() != n || (!missing.empty() && missing.size() != n) || leafTree.size() != weight.size() ||
        leafNode.size() != weight.size() || leafSlot.size() != weight.size())
      throw std::runtime_error("inconsistent tree arrays");
    using Key = std::pair<int64_t, int64_t>;
    std::map<Key, size_t> at;
    std::map<Key, std::vector<std::pair<int64_t, double>>> values;
    std::map<Key, bool> child;
    for (size_t i = 0; i < n; ++i) {
      if (!at.emplace(Key(tree[i], id[i]), i).second)
        throw std::runtime_error("duplicate tree node");
      if (mode[i] == "LEAF")
        continue;
      child[{tree[i], yes[i]}] = child[{tree[i], no[i]}] = true;
      if (feature[i] < 0 || feature[i] >= types[0].getShape().back())
        throw std::runtime_error("invalid tree feature");
    }
    for (size_t k = 0; k < weight.size(); ++k) {
      if (leafSlot[k] < 0 || leafSlot[k] >= count)
        throw std::runtime_error("invalid tree target");
      values[{leafTree[k], leafNode[k]}].emplace_back(leafSlot[k], weight[k]);
    }
    auto aggregate = text("aggregate_function", "SUM");
    int64_t rule = aggregate == "MIN" ? 2 : aggregate == "MAX" ? 3 : 1;
    double bound = work == Kind::DOUBLE ? std::numeric_limits<double>::max() : std::numeric_limits<float>::max();
    double neutral = rule == 1 ? 0 : rule == 2 ? bound : -bound;
    // The general operator has one weight in each leaf. A leaf with more of them needs as many copies of its tree.
    std::map<int64_t, size_t> copies;
    for (size_t i = 0; i < n; ++i)
      copies[tree[i]] = std::max<size_t>(copies[tree[i]], 1);
    for (auto &[key, entries] : values)
      copies[key.first] = std::max(copies[key.first], entries.size());
    Ints roots, features, yesNode, noNode, yesLeaf, noLeaf, tracks, slots;
    Reals cuts, weights;
    Kind modes;
    modes.set_data_type(Kind::UINT8);
    auto addLeaf = [&](Key key, size_t copy) -> int64_t {
      auto it = values.find(key);
      bool known = it != values.end() && copy < it->second.size();
      slots.push_back(known ? it->second[copy].first : 0);
      weights.push_back(known ? it->second[copy].second : neutral);
      return slots.size() - 1;
    };
    int64_t total = 0;
    for (auto [key, root] : at) {
      if (child.count(key))
        continue;
      ++total;
      for (size_t copy = 0; copy < copies[key.first]; ++copy) {
        auto addNode = [&](size_t i, int code) -> size_t {
          features.push_back(code < 0 ? 0 : feature[i]);
          cuts.push_back(code < 0 ? 0 : cut[i]);
          modes.add_int32_data(std::max(code, 0));
          tracks.push_back(code >= 0 && !missing.empty() && missing[i]);
          for (auto *column : {&yesNode, &noNode, &yesLeaf, &noLeaf})
            column->push_back(0);
          return features.size() - 1;
        };
        auto code = [&](size_t i) {
          int c = llvm::StringSwitch<int>(mode[i]).Case("LEAF", -1).Case("BRANCH_LEQ", 0).Case("BRANCH_LT", 1)
                      .Case("BRANCH_GTE", 2).Case("BRANCH_GT", 3).Case("BRANCH_EQ", 4).Case("BRANCH_NEQ", 5).Default(-2);
          if (c == -2)
            throw std::runtime_error("invalid tree comparison");
          return c;
        };
        roots.push_back(features.size());
        std::vector<std::pair<size_t, size_t>> open{{root, addNode(root, code(root))}};
        if (code(root) < 0) {
          yesNode.back() = noNode.back() = addLeaf(key, copy);
          yesLeaf.back() = noLeaf.back() = 1;
          open.clear();
        }
        size_t visited = 0;
        while (!open.empty()) {
          auto [i, to] = open.back();
          open.pop_back();
          if (++visited > n)
            throw std::runtime_error("cyclic tree");
          for (bool side : {true, false}) {
            Key target{tree[i], side ? yes[i] : no[i]};
            auto it = at.find(target);
            if (it == at.end())
              throw std::runtime_error("missing tree node");
            bool leaf = code(it->second) < 0;
            int64_t where = leaf ? addLeaf(target, copy) : addNode(it->second, code(it->second));
            (side ? yesNode : noNode)[to] = where;
            (side ? yesLeaf : noLeaf)[to] = leaf;
            if (!leaf)
              open.emplace_back(it->second, where);
          }
        }
      }
    }
    if (roots.empty())
      throw std::runtime_error("tree ensemble has no root");
    modes.add_dims(features.size());
    auto scores = emit("TreeEnsemble", {matrix()},
                       {set("aggregate_function", rule), set("n_targets", count), set("tree_roots", roots),
                        set("nodes_featureids", features), set("nodes_modes", modes),
                        set("nodes_splits", reals(cuts, {int64_t(cuts.size())}, work)),
                        set("nodes_truenodeids", yesNode), set("nodes_falsenodeids", noNode),
                        set("nodes_trueleafs", yesLeaf), set("nodes_falseleafs", noLeaf),
                        set("nodes_missing_value_tracks_true", tracks), set("leaf_targetids", slots),
                        set("leaf_weights", reals(weights, {int64_t(weights.size())}, work))},
                       "ai.onnx.ml");
    if (rule != 1)
      scores = emit("Where", {emit("Equal", {scores, number(neutral)}), number(0), scores});
    if (aggregate == "AVERAGE")
      scores = emit("Div", {scores, number(total)});
    if (!base.empty()) {
      base.resize(count, 0);
      scores = emit("Add", {scores, table(base, {count})});
    }
    if (classify && count == 2 && llvm::all_equal(leafSlot))
      scores = second(scores, leafSlot.front(), weight, numbers("base_values"));
    else if (classify && count == 1)
      throw Uncovered();
    return classify ? classified(scores) : Names{narrow(transform(scores))};
  }

  // Two classes with the votes of one: the votes are for the second class, whatever class 0 they name. The operator
  // text does not define the score of the first class. This covers the forms where the reference evaluator and ONNX
  // Runtime agree on the scores: probabilities as they are, and margins under LOGISTIC.
  Name second(const Name &scores, int64_t used, const Reals &weight, const Reals &base) {
    auto mode = text("post_transform", "NONE");
    bool probability = mode == "NONE" && llvm::all_of(weight, [](double w) { return w >= 0; });
    if (used != 0 || (!probability && mode != "LOGISTIC") || (base.size() == 2 && base[0] != base[1]))
      throw Uncovered();
    auto votes = emit("Gather", {scores, ints({0})}, {set("axis", int64_t(1))});
    return probability ? emit("Concat", {emit("Sub", {number(1), votes}), votes}, {set("axis", int64_t(1))}) : both(votes);
  }

  // --- Feature transforms ---------------------------------------------------
  Name column(const Name &key) {
    auto values = numbers(key);
    int64_t width = types[0].getRank() ? types[0].getShape().back() : 0;
    if (values.empty() || width <= 0 || (values.size() != 1 && int64_t(values.size()) != width))
      throw std::runtime_error("inconsistent feature parameters");
    return table(values, {int64_t(values.size())});
  }
  Names scale() {
    auto x = working();
    return {narrow(emit("Mul", {emit("Sub", {x, column("offset")}), column("scale")}))};
  }
  Names normalize() {
    auto norm = text("norm", "MAX");
    auto x = working(), axis = ints({-1});
    auto size = norm == "L1"   ? emit("ReduceL1", {x, axis})
                : norm == "L2" ? emit("ReduceL2", {x, axis})
                : norm == "MAX" ? emit("ReduceMax", {emit("Abs", {x}), axis}) : throw Uncovered();
    auto none = emit("Equal", {size, number(0)});
    return {narrow(emit("Where", {none, x, emit("Div", {x, emit("Where", {none, number(1), size})})}))};
  }
  Names impute() {
    if (element().isInteger()) {
      auto fill = list("imputed_value_int64s");
      if (!element().isInteger(64) || fill.empty() ||
          (fill.size() != 1 && int64_t(fill.size()) != types[0].getShape().back()))
        throw Uncovered();
      return {emit("Where", {emit("Equal", {in[0], ints({integer("replaced_value_int64")})}), ints(fill), in[0]})};
    }
    double old = find("replaced_value_float") ? find("replaced_value_float")->f() : 0;
    auto gone = std::isnan(old) ? emit("IsNaN", {in[0]}) : emit("Equal", {in[0], number(old)});
    return {emit("Where", {gone, column("imputed_value_floats"), in[0]})};
  }
  Names encode() {
    if (!integer("zeros", 1))
      throw Uncovered();  // an unknown category has to stop the request
    // The position of the first equal category, or -1
    auto keys = words("cats_strings");
    auto ids = list("cats_int64s");
    Names left;
    Ints right, at;
    llvm::StringSet<> seen;
    for (size_t i = 0; i < (isText() ? keys.size() : ids.size()); ++i)
      if (seen.insert(isText() ? keys[i] : std::to_string(ids[i])).second) {
        isText() ? left.push_back(keys[i]) : right.push_back(ids[i]);
        at.push_back(i);
      }
    auto x = isText() || element().isInteger(64) ? in[0] : cast(in[0], Kind::INT64);
    auto position = emit("LabelEncoder", {x}, {isText() ? set("keys_strings", left) : set("keys_int64s", right),
                                               set("values_int64s", at), set("default_int64", int64_t(-1))}, "ai.onnx.ml");
    Ints slots(isText() ? keys.size() : ids.size());
    std::iota(slots.begin(), slots.end(), 0);
    return {cast(emit("Equal", {emit("Unsqueeze", {position, ints({-1})}), ints(slots)}), Kind::FLOAT)};
  }
  Names exchange() {
    auto from = words("cats_strings");
    auto ids = list("cats_int64s");
    if (from.size() != ids.size())
      throw std::runtime_error("mismatched category lists");
    // The first of equal keys counts.
    Names left;
    Ints right;
    llvm::StringSet<> seen;
    for (size_t i = 0; i < ids.size(); ++i)
      if (seen.insert(isText() ? from[i] : std::to_string(ids[i])).second) {
        left.push_back(from[i]);
        right.push_back(ids[i]);
      }
    if (isText())
      return {emit("LabelEncoder", {in[0]}, {set("keys_strings", left), set("values_int64s", right),
                                            set("default_int64", integer("default_int64", -1))}, "ai.onnx.ml")};
    return {emit("LabelEncoder", {in[0]}, {set("keys_int64s", right), set("values_strings", left),
                                          set("default_string", text("default_string", "_Unused"))}, "ai.onnx.ml")};
  }
  Names join() {
    auto sizes = list("inputdimensions");
    if (sizes.size() != in.size())
      throw std::runtime_error("feature width count mismatch");
    Names parts;
    for (size_t i = 0; i < in.size(); ++i) {
      auto rank = types[i].getRank();
      if (rank < 1 || rank > 2 || (rank == 2 && types[i].isDynamicDim(1)))
        throw Uncovered();
      auto x = element(i).isF32() ? in[i] : cast(in[i], Kind::FLOAT);
      if (rank == 1)
        x = emit("Unsqueeze", {x, ints({1})});
      int64_t width = rank == 1 ? 1 : types[i].getDimSize(1);
      if (width > sizes[i])
        x = emit("Slice", {x, ints({0}), ints({sizes[i]}), ints({1})});
      else if (width < sizes[i])
        x = emit("Pad", {x, ints({0, 0, 0, sizes[i] - width})});
      parts.push_back(x);
    }
    return {emit("Concat", parts, {set("axis", int64_t(1))})};
  }

  std::optional<Names> rule() {
    auto kind = op.getKind();
    bool feature = llvm::is_contained({"Scaler", "Normalizer", "Imputer", "OneHotEncoder", "CategoryMapper",
                                       "FeatureVectorizer"}, kind);
    bool classify = kind.ends_with("Classifier");
    if (!feature && !classify && !llvm::is_contained({"LinearRegressor", "SVMRegressor", "TreeEnsembleRegressor"}, kind))
      return std::nullopt;
    for (Value v : op->getOperands()) {
      auto type = dyn_cast<RankedTensorType>(v.getType());
      auto name = definitionName(v);
      if (!type || !name)
        return std::nullopt;
      types.push_back(type);
      in.push_back(name.str());
    }
    auto type = element();
    if (!isText() && !type.isF32() && kind != "FeatureVectorizer")
      work = Kind::DOUBLE;  // integers and doubles are exact here
    if (!feature && isText())
      return std::nullopt;
    if (kind == "Scaler") return scale();
    if (kind == "Normalizer") return normalize();
    if (kind == "Imputer") return impute();
    if (kind == "OneHotEncoder") return encode();
    if (kind == "CategoryMapper") return exchange();
    if (kind == "FeatureVectorizer") return join();
    if (kind.starts_with("Linear")) return linear(classify);
    if (kind.starts_with("SVM")) return machine(classify);
    return trees(classify);
  }

  static onnx::TypeProto describe(RankedTensorType type) {
    int code = 0;
    for (int c = 1; c <= Kind::DataType_MAX && !code; ++c)
      if (elementType(type.getContext(), c) == type.getElementType())
        code = c;
    if (!code)
      throw Uncovered();
    onnx::TypeProto out;
    out.mutable_tensor_type()->set_elem_type(code);
    auto *shape = out.mutable_tensor_type()->mutable_shape();
    for (int64_t n : type.getShape()) {
      auto *dim = shape->add_dim();
      if (!ShapedType::isDynamic(n))
        dim->set_dim_value(n);
    }
    return out;
  }

public:
  bool run() try {
    if (op.getDomain() != "ai.onnx.ml")
      return false;
    for (auto dict : {op.getDefaults(), op.getAttrs()})
      for (auto item : dict) {
        Attr a;
        if (!a.ParseFromString(mlir::cast<StringAttr>(item.getValue()).str()))
          throw std::runtime_error("cannot decode an attribute");
        attrs[item.getName().str()] = a;
      }
    SmallVector<StringAttr> results;
    for (auto name : op.getOutputNames().getAsRange<StringAttr>()) {
      results.push_back(name);
      if (stem.empty())
        stem = name.str();
    }
    auto values = rule();
    if (!values)
      return false;
    std::map<Name, Value> given;
    for (auto [name, v] : llvm::zip(in, op->getOperands()))
      if (given.emplace(name, v).second) {
        auto *info = graph.add_input();
        info->set_name(name);
        *info->mutable_type() = describe(mlir::cast<RankedTensorType>(v.getType()));
      }
    SmallVector<Value> actuals, olds;
    for (auto &info : graph.input())
      actuals.push_back(given.at(info.name()));
    unsigned present = 0;
    for (auto [name, x] : llvm::zip(results, *values)) {
      if (name.empty())
        continue;
      auto old = op->getResult(present++);
      auto type = dyn_cast<RankedTensorType>(old.getType());
      if (!type)
        return false;
      auto *copy = graph.add_node();
      copy->set_op_type("Identity");
      copy->add_input(x);
      copy->add_output(name.str());
      auto *info = graph.add_output();
      info->set_name(name.str());
      *info->mutable_type() = describe(type);
      olds.push_back(old);
    }
    // The nodes are newer than the lexical imports can be. State those, as for an operator with an early form.
    std::map<Name, int64_t> lexical;
    for (auto entry : op->getParentOfType<func::FuncOp>()->getAttrOfType<ArrayAttr>("tsp_source.imports"))
      lexical[mlir::cast<DictionaryAttr>(entry).getAs<StringAttr>("domain").str()] =
          mlir::cast<DictionaryAttr>(entry).getAs<IntegerAttr>("version").getInt();
    VersionMap versions{{"", int(std::max<int64_t>(generalRevision, lexical[""]))},
                        {"ai.onnx.ml", int(std::max<int64_t>(estimatorRevision, lexical["ai.onnx.ml"]))}};
    auto *before = op->getPrevNode();
    auto news = splice(op, graph, actuals, versions);
    for (auto *at = before ? before->getNextNode() : &op->getBlock()->front(); at != op.getOperation(); at = at->getNextNode())
      if (auto made = dyn_cast<OnnxOp>(at))
        made->setAttr("tsp_source.declared",
                      Builder(op.getContext()).getI64IntegerAttr(lexical[made.getDomain().str()]));
    for (auto [old, now] : llvm::zip(olds, news))
      old.replaceAllUsesWith(now);
    op->erase();
    return true;
  } catch (const Uncovered &) {
    return false;
  }
};
} // namespace

void expandEstimators(ModuleOp module) {
  SmallVector<OnnxOp> work;
  module.walk([&](OnnxOp op) { work.push_back(op); });
  for (OnnxOp op : work)
    Estimator(op).run();
}
} // namespace tspc::source
