#include "tspc/Source/Schema.h"
#include "llvm/ADT/StringExtras.h"
#include <set>

using namespace llvm;
namespace tspc::source {
namespace {
using Schema = onnx::OpSchema;

json::Array parameters(const std::vector<Schema::FormalParameter> &params) {
  json::Array result;
  for (auto [slot, param] : enumerate(params)) {
    json::Array types;
    for (auto *type : param.GetTypes())
      types.push_back(*type);
    llvm::sort(types, [](const json::Value &a, const json::Value &b) { return a.getAsString() < b.getAsString(); });
    const char *kind = param.GetOption() == Schema::Single ? "Single" :
                       param.GetOption() == Schema::Optional ? "Optional" : "Variadic";
    result.push_back(json::Object{
        {"slot", int64_t(slot)}, {"name", param.GetName()}, {"variable", param.GetTypeStr()},
        {"allowed", std::move(types)}, {"presence", kind}, {"homogeneous", param.GetIsHomogeneous()},
        {"minimum", param.GetMinArity()}});
  }
  return result;
}

json::Object declaration(const Schema &s) {
  json::Object attrs, constraints;
  for (auto &[name, attr] : s.attributes()) {
    std::string encoded = attr.default_value.SerializeAsString();
    attrs[name] = json::Object{{"type", int(attr.type)}, {"required", attr.required},
                               {"default", toHex(encoded, /*LowerCase=*/true)}};
  }
  for (auto &param : s.typeConstraintParams()) {
    auto types = param.allowed_type_strs;
    llvm::sort(types);
    constraints[param.type_param_str] = json::Array(types);
  }
  auto functions = s.function_opset_versions(), context = s.context_dependent_function_opset_versions();
  llvm::sort(functions);
  llvm::sort(context);
  return json::Object{{"domain", s.domain()}, {"name", s.Name()}, {"overload", ""}, {"since", s.since_version()},
                      {"deprecated", s.deprecated()}, {"determinism", int(s.GetNodeDeterminism())},
                      {"inputs", parameters(s.inputs())}, {"outputs", parameters(s.outputs())},
                      {"input_bounds", json::Array{s.min_input(), s.max_input()}},
                      {"output_bounds", json::Array{s.min_output(), s.max_output()}},
                      {"attributes", std::move(attrs)}, {"variables", std::move(constraints)},
                      {"functions", json::Array(functions)}, {"context_functions", json::Array(context)},
                      {"shape_inference", s.has_type_and_shape_inference_function()},
                      {"data_propagation", s.has_data_propagation_function()}};
}
} // namespace

const Schema *resolve(StringRef domain, int opset, StringRef name, StringRef overload) {
  if (opset <= 0 || !overload.empty())
    return nullptr;
  return onnx::OpSchemaRegistry::Schema(name.str(), opset, domain.str());
}

json::Array schemas(std::optional<int> opset) {
  auto registry = onnx::OpSchemaRegistry::get_all_schemas_with_history();
  llvm::sort(registry, [](const Schema &a, const Schema &b) {
    return std::make_tuple(a.domain(), a.Name(), a.since_version()) <
           std::make_tuple(b.domain(), b.Name(), b.since_version());
  });
  json::Array result;
  std::set<std::string> visited;
  for (auto &s : registry) {
    if (!opset)
      result.push_back(declaration(s));
    else if (s.domain().empty() && visited.insert(s.Name()).second)
      if (auto *selected = resolve("", *opset, s.Name()))
        result.push_back(declaration(*selected));
  }
  return result;
}
} // namespace tspc::source
