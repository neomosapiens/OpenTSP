#include "Functions.h"
#include "onnx/shape_inference/attribute_binder.h"
#include <stdexcept>
#include <set>

using namespace mlir;
namespace tspc::source {
using Error = std::runtime_error;

std::string pathOf(StringRef graph, const onnx::NodeProto &node, unsigned ordinal) {
  return (graph + "/" + Twine(ordinal) + " " + node.name() + " " +
          (node.domain().empty() ? "ai.onnx" : node.domain()) + "::" + node.op_type() +
          (node.overload().empty() ? "" : "." + node.overload())).str();
}

const onnx::OpSchema &schemaFor(const onnx::NodeProto &node, const VersionMap &versions, std::string path) {
  auto it = versions.find(node.domain());
  if (it == versions.end())
    throw Error(path + " has no opset import");
  auto *schema = resolve(node.domain(), it->second, node.op_type(), node.overload());
  path += " opset " + std::to_string(it->second);
  if (!schema)
    throw Error(path + " has no resolved schema");
  try {
    schema->Verify(node);
  } catch (const std::exception &e) {
    throw Error(path + " revision " + std::to_string(schema->since_version()) + ": " + e.what());
  }
  return *schema;
}

VersionMap imports(const google::protobuf::RepeatedPtrField<onnx::OperatorSetIdProto> &list) {
  VersionMap versions;
  for (auto &entry : list)
    if (entry.version() <= 0 || entry.version() > INT_MAX ||
        !versions.emplace(entry.domain(), entry.version()).second)
      throw Error("invalid ONNX opset import for domain " + entry.domain());
  // A version newer than the operator sets compiled in would be read with older definitions.
  auto &known = onnx::OpSchemaRegistry::DomainToVersionRange::Instance().Map();
  for (auto &[domain, version] : versions)
    if (auto it = known.find(domain == "ai.onnx" ? "" : domain); it != known.end() && version > it->second.second)
      throw Error("ONNX opset " + std::to_string(version) + " of domain '" + domain + "' is newer than the newest "
                  "this compiler knows (" + std::to_string(it->second.second) + ")");
  return versions;
}

ArrayAttr encodeImports(Builder &b, const VersionMap &versions) {
  SmallVector<Attribute> rows;
  for (auto &[domain, version] : versions)
    rows.push_back(b.getDictionaryAttr({b.getNamedAttr("domain", b.getStringAttr(domain)),
                                        b.getNamedAttr("version", b.getI64IntegerAttr(version))}));
  return b.getArrayAttr(rows);
}

FunctionTable::FunctionTable(const onnx::ModelProto &model) {
  for (auto &fn : model.functions()) {
    FunctionID id(fn.domain(), fn.name(), fn.overload());
    auto key = fn.domain() + ":" + fn.name() + (fn.overload().empty() ? "" : ":" + fn.overload());
    if (!definitions.emplace(id, &fn).second || !forInference.emplace(key, &fn).second)
      throw Error("ambiguous function or overload " + key);
  }
  for (auto &fn : model.functions())
    validate(fn.node(), imports(fn.opset_import()), fn.domain() + "::" + fn.name() + "." + fn.overload());
}

const onnx::FunctionProto *FunctionTable::lookup(const onnx::NodeProto &node) const {
  auto it = definitions.find({node.domain(), node.op_type(), node.overload()});
  return it == definitions.end() ? nullptr : it->second;
}

void FunctionTable::validate(const google::protobuf::RepeatedPtrField<onnx::NodeProto> &body,
                             const VersionMap &versions, const std::string &path) const {
  for (auto [i, node] : llvm::enumerate(body)) {
    std::string where = pathOf(path, node, i);
    if (auto *callee = lookup(node)) {
      if (!versions.count(node.domain()))
        throw Error(where + " missing function opset import");
      if (node.input_size() > callee->input_size() || node.output_size() > callee->output_size())
        throw Error(where + " incorrect function arity");
    } else if (node.domain() == "org.opentsp") {
      auto vit = versions.find("org.opentsp");
      if (vit == versions.end() || vit->second != 1 ||
          !llvm::is_contained(
              ArrayRef<StringLiteral>{"AllReduce", "ReduceScatter", "AllGather", "AllToAll"},
              StringRef(node.op_type())))
        throw Error(where + " requires org.opentsp opset 1 collective");
    } else {
      schemaFor(node, versions, where);
    }
    for (auto &a : node.attribute())
      if (a.has_g())
        validate(a.g().node(), versions, where + "/" + a.name());
  }
}

namespace {
// An absent function formal becomes an absent slot wherever it is used.
// Check the resulting call under the body's own opset. Required uses fail
// here, while a nested optional argument keeps its original position.
void specializeOmissions(onnx::GraphProto &body, std::set<std::string> missing,
                         const FunctionTable &functions, const VersionMap &versions) {
  for (auto &v : body.input())
    missing.erase(v.name());
  for (auto &v : body.initializer())
    missing.erase(v.name());
  for (auto &v : body.sparse_initializer())
    missing.erase(v.values().name());
  if (missing.empty())
    return;
  for (auto [index, node] : llvm::enumerate(*body.mutable_node())) {
    for (auto &name : *node.mutable_input()) {
      if (missing.count(name))
        name.clear();
    }
    if (!functions.lookup(node))
      schemaFor(node, versions, pathOf(body.name(), node, index));
    for (auto &attr : *node.mutable_attribute())
      if (attr.has_g())
        specializeOmissions(*attr.mutable_g(), missing, functions, versions);
  }
  for (auto &v : body.output())
    if (missing.count(v.name()))
      throw Error("missing required function operand " + v.name());
}
} // namespace

// Each specialization owns a lexical block. Formal names cannot collide with
// names at the call site. Reuse one body for identical argument and result
// facts and bound attributes. Subgraphs retain access to enclosing formals.
onnx::GraphProto FunctionTable::instantiate(const onnx::NodeProto &call, const onnx::FunctionProto &function,
                                            const Types &types, const VersionMap &versions) const {
  onnx::internal::AttributeMap actual;
  for (auto &attr : function.attribute_proto())
    actual[attr.name()] = &attr;
  for (auto &attr : call.attribute()) {
    if (!actual.count(attr.name()) && !llvm::is_contained(function.attribute(), attr.name()))
      throw Error(function.name() + " has no attribute " + attr.name());
    actual[attr.name()] = &attr;
  }
  for (auto &name : function.attribute())
    if (!actual.count(name))
      throw Error(function.name() + " requires attribute " + name);

  onnx::GraphProto graph;
  graph.set_name(function.name());
  auto bind = [&](const std::string &formal, const std::string &name, onnx::ValueInfoProto *info) {
    info->set_name(formal);
    auto it = types.find(name);
    if (it == types.end())
      throw Error("missing function argument type for " + name);
    *info->mutable_type() = it->second;
  };
  std::set<std::string> missing;
  for (int i = 0; i < function.input_size(); ++i) {
    if (i >= call.input_size() || call.input(i).empty())
      missing.insert(function.input(i));
    else
      bind(function.input(i), call.input(i), graph.add_input());
  }
  // The producer inside the function keeps all of its original outputs.
  // Only the specialized public return list elides unrequested positions.
  for (int i = 0; i < call.output_size(); ++i)
    if (!call.output(i).empty())
      bind(function.output(i), call.output(i), graph.add_output());
  *graph.mutable_node() = function.node();
  *graph.mutable_value_info() = function.value_info();
  onnx::internal::AttributeBinder binder(actual);
  for (auto &node : *graph.mutable_node())
    binder.VisitNode(node);
  specializeOmissions(graph, std::move(missing), *this, versions);
  inferShapes(graph, versions, *this);
  return graph;
}
} // namespace tspc::source
