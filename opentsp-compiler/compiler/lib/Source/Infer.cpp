// ONNX describes an inference procedure per revision. It is allowed to
// leave facts unknown, including in graph-valued attributes. Separate those
// unknowns from contradictory user declarations.
#include "Functions.h"
#include "onnx/checker.h"
#include <map>
#include <set>

namespace tspc::source {
namespace {

template <typename F> void visitGraph(onnx::GraphProto &graph, F &visit) {
  visit(graph);
  for (auto &node : *graph.mutable_node())
    for (auto &attr : *node.mutable_attribute()) {
      if (attr.has_g())
        visitGraph(*attr.mutable_g(), visit);
      for (auto &body : *attr.mutable_graphs())
        visitGraph(body, visit);
    }
}

// ONNX data propagation keys its generated data by a flat string, including
// across graph attributes. Assign fresh identities on the inference copy and
// restore every user-visible name, including newly inferred value_info.
struct InferenceNames {
  using Graph = onnx::GraphProto;
  using Table = std::map<std::string, std::string>;
  std::set<std::string> reserved;
  Table original;
  size_t next = 0;

  template <class F> static void eachName(Graph &g, F apply) {
    for (auto *list : {g.mutable_input(), g.mutable_value_info(), g.mutable_output()})
      for (auto &v : *list)
        apply(v.mutable_name());
    for (auto &init : *g.mutable_initializer())
      apply(init.mutable_name());
    for (auto &init : *g.mutable_sparse_initializer())
      apply(init.mutable_values()->mutable_name());
    for (auto &op : *g.mutable_node()) {
      for (auto &s : *op.mutable_input())
        apply(&s);
      for (auto &s : *op.mutable_output())
        apply(&s);
    }
  }

  static void rename(Graph &g, const Table &mapping) {
    eachName(g, [&](std::string *name) {
      if (auto it = mapping.find(*name); it != mapping.end())
        *name = it->second;
    });
  }

  void assign(Graph &g, const Table &outer) {
    Table visible = outer;
    std::set<std::string> local;
    auto declare = [&](const std::string &key) {
      // A formal with an initializer still describes one value.
      if (key.empty() || !local.insert(key).second)
        return;
      std::string symbol;
      do {
        symbol = "__tsp" + std::to_string(next++);
      } while (reserved.count(symbol));
      original.emplace(symbol, key);
      visible[key] = std::move(symbol);
    };
    for (auto &v : g.input())
      declare(v.name());
    for (auto &t : g.initializer())
      declare(t.name());
    for (auto &s : g.sparse_initializer())
      declare(s.values().name());
    for (auto &op : g.node())
      for (auto &s : op.output())
        declare(s);
    rename(g, visible);
    children(g, visible);
  }

  void children(Graph &g, const Table &visible) {
    for (auto &op : *g.mutable_node())
      for (auto &attr : *op.mutable_attribute()) {
        if (attr.has_g())
          assign(*attr.mutable_g(), visible);
        for (auto &subgraph : *attr.mutable_graphs())
          assign(subgraph, visible);
      }
  }

  explicit InferenceNames(Graph &root) {
    auto reserve = [&](Graph &g) { eachName(g, [&](std::string *s) { reserved.insert(*s); }); };
    visitGraph(root, reserve);
    children(root, {});
  }

  void restore(Graph &root) const {
    if (!original.empty()) {
      auto undo = [&](Graph &g) { rename(g, original); };
      visitGraph(root, undo);
    }
  }
};

void checkDims(onnx::TypeProto &type, bool declared) {
  if (type.has_sequence_type()) {
    if (type.sequence_type().has_elem_type())
      checkDims(*type.mutable_sequence_type()->mutable_elem_type(), declared);
  } else if (type.has_optional_type()) {
    if (type.optional_type().has_elem_type())
      checkDims(*type.mutable_optional_type()->mutable_elem_type(), declared);
  } else if (type.has_map_type()) {
    if (type.map_type().has_value_type())
      checkDims(*type.mutable_map_type()->mutable_value_type(), declared);
  } else {
    onnx::TensorShapeProto *shape = nullptr;
    if (type.tensor_type().has_shape())
      shape = type.mutable_tensor_type()->mutable_shape();
    if (type.sparse_tensor_type().has_shape())
      shape = type.mutable_sparse_tensor_type()->mutable_shape();
    if (!shape)
      return;
    for (auto &dim : *shape->mutable_dim()) {
      if (!dim.has_dim_value() || dim.dim_value() >= 0)
        continue;
      if (declared)
        throw std::runtime_error("negative declared ONNX dimension");
      // Inference may compute a negative remainder for an unreachable
      // Split tail. No nonnegative extent is established by that result.
      dim.clear_dim_value();
    }
  }
}

void checkShapes(onnx::GraphProto &graph, bool declared) {
  for (auto *values : {graph.mutable_input(), graph.mutable_value_info(), graph.mutable_output()})
    for (auto &info : *values)
      if (info.has_type())
        checkDims(*info.mutable_type(), declared);
}

void completeBodies(onnx::GraphProto &graph, const VersionMap &versions, const FunctionTable &functions,
                    Types outer, bool nested) {
  Types visible;
  for (auto *list : {&graph.input(), &graph.output(), &graph.value_info()})
    for (auto &info : *list)
      if (info.has_type())
        visible[info.name()] = info.type();
  bool missing = false;
  for (auto &node : graph.node())
    for (auto &name : node.output())
      if (!name.empty() && !visible.count(name))
        missing = true;
  // A graph attribute can be opaque to its parent's shape function. Give
  // its own nodes the same independent inference pass, with lexical facts.
  if (nested && missing) {
    std::set<std::string> captures;
    for (auto &node : graph.node())
      for (auto &name : node.input())
        if (outer.count(name) && !visible.count(name))
          captures.insert(name);
    int first = graph.value_info_size();
    for (auto &name : captures) {
      auto *info = graph.add_value_info();
      info->set_name(name);
      *info->mutable_type() = outer.at(name);
    }
    onnx::shape_inference::InferShapes(&graph, {versions.begin(), versions.end()},
                                       inferenceRegistry(), onnx::ShapeInferenceOptions(true, 1, true),
                                       functions.forInference);
    graph.mutable_value_info()->DeleteSubrange(first, captures.size());
    for (auto &info : graph.value_info())
      visible[info.name()] = info.type();
  }
  checkShapes(graph, false);
  for (auto &init : graph.initializer())
    outer[init.name()] = tensorType(init.data_type(), init.dims(), false);
  for (auto &entry : visible)
    outer[entry.first] = entry.second;
  for (auto &node : *graph.mutable_node())
    for (auto &attr : *node.mutable_attribute()) {
      if (attr.has_g())
        completeBodies(*attr.mutable_g(), versions, functions, outer, true);
      for (auto &body : *attr.mutable_graphs())
        completeBodies(body, versions, functions, outer, true);
    }
}

// A value name that no value of the graph has.
std::string unusedName(const onnx::GraphProto &graph) {
  std::set<std::string> taken;
  for (auto &v : graph.input())
    taken.insert(v.name());
  for (auto &v : graph.initializer())
    taken.insert(v.name());
  for (auto &node : graph.node()) {
    taken.insert(node.input().begin(), node.input().end());
    taken.insert(node.output().begin(), node.output().end());
  }
  for (int i = 0;; ++i)
    if (std::string name = "tspc.unused." + std::to_string(i); !taken.count(name))
      return name;
}

template <typename Infer>
void withDefaults(onnx::GraphProto &graph, const VersionMap &versions, const FunctionTable &functions, Infer infer) {
  std::vector<std::pair<onnx::NodeProto *, int>> supplied;
  std::vector<std::tuple<onnx::NodeProto *, int, int>> padded;
  auto prepare = [&](onnx::GraphProto &body) {
    checkShapes(body, true);
    completeLogicalTypes(body, versions, functions);
    for (auto &node : *body.mutable_node()) {
      if (auto *callee = functions.lookup(node)) {
        // The upstream inference procedure indexes each formal output,
        // including unused trailing results. Preserve the actual arity
        // for the importer by undoing this padding after inference.
        padded.emplace_back(&node, node.input_size(), node.output_size());
        while (node.input_size() < callee->input_size())
          node.add_input("");
        while (node.output_size() < callee->output_size())
          node.add_output("");
        continue;
      }
      auto *schema = resolve(node.domain(), versions.at(node.domain()), node.op_type(), node.overload());
      // An empty name among variadic outputs (Split) is an output that is not used; it still exists and has a type.
      // It gets a name of its own, so that inference types it and the importer keeps the operator's arity.
      if (schema && !schema->outputs().empty() &&
          schema->outputs().back().GetOption() == onnx::OpSchema::FormalParameterOption::Variadic)
        for (int i = 0; i < node.output_size(); ++i)
          if (node.output(i).empty())
            node.set_output(i, unusedName(body));
      if (!schema || !schema->HasFunction() || schema->has_type_and_shape_inference_function())
        continue;
      // The upstream schema-function binder only sees explicit attributes.
      // Provide formal defaults during inference, then restore omission.
      int original = node.attribute_size();
      for (auto &[name, param] : schema->attributes())
        if (param.default_value.has_type() &&
            llvm::none_of(node.attribute(), [&](auto &attr) { return attr.name() == name; }))
          *node.add_attribute() = param.default_value;
      if (original != node.attribute_size())
        supplied.emplace_back(&node, original);
    }
  };
  InferenceNames names(graph);
  visitGraph(graph, prepare);
  infer();
  completeBodies(graph, versions, functions, {}, false);
  names.restore(graph);
  for (auto [node, ins, outs] : padded) {
    while (node->input_size() > ins)
      node->mutable_input()->RemoveLast();
    while (node->output_size() > outs)
      node->mutable_output()->RemoveLast();
  }
  for (auto [node, count] : supplied)
    while (node->attribute_size() > count)
      node->mutable_attribute()->RemoveLast();
}
} // namespace

void inferShapes(onnx::ModelProto &model, const VersionMap &versions, const FunctionTable &functions) {
  withDefaults(*model.mutable_graph(), versions, functions, [&]() {
    onnx::shape_inference::InferShapes(model, inferenceRegistry(),
                                       onnx::ShapeInferenceOptions(true, 1, true));
  });
}

void inferShapes(onnx::GraphProto &graph, const VersionMap &versions, const FunctionTable &functions) {
  withDefaults(graph, versions, functions, [&]() {
    onnx::shape_inference::InferShapes(&graph, {versions.begin(), versions.end()},
                                       inferenceRegistry(), onnx::ShapeInferenceOptions(true, 1, true),
                                       functions.forInference);
  });
}
} // namespace tspc::source
