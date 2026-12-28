// Recover logical element and container types from consumers when the
// producer schema supplies no inference procedure. No dimension, layout or
// runtime value can be copied through a type-variable equality.
#include "Functions.h"
#include <set>

namespace tspc::source {
namespace {
using Proto = onnx::TypeProto;

void forgetShape(Proto &t) {
  t.clear_denotation();
  if (t.has_tensor_type())
    t.mutable_tensor_type()->clear_shape();
  else if (t.has_sparse_tensor_type())
    t.mutable_sparse_tensor_type()->clear_shape();
  else if (t.has_sequence_type())
    forgetShape(*t.mutable_sequence_type()->mutable_elem_type());
  else if (t.has_optional_type())
    forgetShape(*t.mutable_optional_type()->mutable_elem_type());
  else if (t.has_map_type())
    forgetShape(*t.mutable_map_type()->mutable_value_type());
}

// Undirected edges are confined to a single lexical scope. A value can
// connect any number of per-application type variables. Propagate each
// resolved fact once and diagnose conflicts at the constrained operand.
struct LogicalTypes {
  std::map<std::string, std::vector<std::string>> equal;
  Types known;
  std::vector<std::string> work;

  void constrain(const std::string &name, Proto type) {
    if (name.empty() || type.value_case() == Proto::VALUE_NOT_SET)
      return;
    forgetShape(type);
    auto [it, fresh] = known.try_emplace(name, type);
    if (fresh)
      work.push_back(name);
    else if (type.SerializeAsString() != it->second.SerializeAsString())
      throw std::runtime_error("incompatible ONNX type constraints on " + name);
  }

  void join(const std::string &a, const std::string &b) {
    if (a.empty() || b.empty() || a == b)
      return;
    equal[a].push_back(b);
    equal[b].push_back(a);
  }

  void visit(const onnx::NodeProto &node, const onnx::OpSchema &schema) {
    std::map<std::string, std::string> first;
    auto bind = [&](const auto &slots, const auto &formals) {
      if (formals.empty())
        return;
      for (auto [i, name] : llvm::enumerate(slots)) {
        auto &param = formals[std::min<size_t>(i, formals.size() - 1)];
        if (name.empty() || !param.GetIsHomogeneous())
          continue;
        auto &previous = first[param.GetTypeStr()];
        if (previous.empty())
          previous = name;
        else
          join(previous, name);
      }
    };
    bind(node.input(), schema.inputs());
    bind(node.output(), schema.outputs());
    // Each variadic carry has its own type. Bind by position, never by
    // the variadic formal's spelling. A scan result is not a carry.
    if (schema.domain().empty() && schema.Name() == "Loop") {
      for (auto &attr : node.attribute()) {
        if (attr.name() != "body" || !attr.has_g())
          continue;
        auto &body = attr.g();
        for (int i = 2; i < node.input_size(); ++i) {
          if (i - 2 < node.output_size())
            join(node.input(i), node.output(i - 2));
          if (i < body.input_size())
            constrain(node.input(i), body.input(i).type());
          if (i - 1 < body.output_size())
            constrain(node.input(i), body.output(i - 1).type());
        }
      }
    }
  }

  void solve() {
    while (!work.empty()) {
      auto key = std::move(work.back());
      work.pop_back();
      for (const auto &neighbor : equal[key])
        constrain(neighbor, known.at(key));
    }
  }
};
} // namespace

void completeLogicalTypes(onnx::GraphProto &graph, const VersionMap &versions, const FunctionTable &functions) {
  std::set<std::string> untyped;
  for (auto &node : graph.node()) {
    if (functions.lookup(node))
      continue;
    const auto *schema = resolve(node.domain(), versions.at(node.domain()), node.op_type(), node.overload());
    if (schema && !schema->has_type_and_shape_inference_function() &&
        !schema->HasFunction() && !schema->HasContextDependentFunction())
      for (auto &name : node.output())
        if (!name.empty())
          untyped.insert(name);
  }
  if (untyped.empty())
    return;
  LogicalTypes facts;
  for (auto *list : {&graph.input(), &graph.output(), &graph.value_info()})
    for (auto &info : *list)
      if (info.has_type()) {
        untyped.erase(info.name());
        facts.constrain(info.name(), info.type());
      }
  if (untyped.empty())
    return;
  for (auto &v : graph.initializer())
    facts.constrain(v.name(), tensorType(v.data_type(), v.dims(), false));
  for (auto &v : graph.sparse_initializer())
    facts.constrain(v.values().name(), tensorType(v.values().data_type(), v.dims(), true));
  for (auto &node : graph.node())
    if (!functions.lookup(node))
      if (auto *schema = resolve(node.domain(), versions.at(node.domain()), node.op_type(), node.overload()))
        facts.visit(node, *schema);
  facts.solve();
  for (auto &name : untyped) {
    auto it = facts.known.find(name);
    if (it == facts.known.end())
      continue;
    auto *info = graph.add_value_info();
    info->set_name(name);
    *info->mutable_type() = it->second;
  }
}
} // namespace tspc::source
