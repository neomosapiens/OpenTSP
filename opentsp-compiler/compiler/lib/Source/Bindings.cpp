// Bind source type variables per application. Source element types are
// independent of physical index widths, shape specialization and storage.
#include "tspc/Source/Onnx.h"
#include "onnx/defs/data_type_utils.h"
#include "onnx/defs/shape_inference.h"
#include <map>

using namespace mlir;
namespace tspc::source {
namespace {
using Schema = onnx::OpSchema;
using Param = Schema::FormalParameter;
using TypeUtils = onnx::Utils::DataTypeUtils;

bool isIntegerSum(const Schema &schema) {
  return schema.domain().empty() && schema.Name() == "Sum";
}

// Normalizations that keep the shape and type of the operand, but whose published record cannot say so.
// GroupNormalization has no inference function. The function body of MeanVarianceNormalization adds a FLOAT
// constant to the operand, which is invalid for the other element types of its schema.
bool keepsType(const Schema &schema) {
  return schema.domain().empty() &&
         (schema.Name() == "MeanVarianceNormalization" || schema.Name() == "GroupNormalization");
}

// Before version 22 the published pooling records count a last window that starts in the padding after the data.
// The operator ignores that window, and version 22 says so.
bool countsLateWindow(const Schema &schema) {
  return schema.domain().empty() && schema.since_version() < 22 && schema.attributes().count("ceil_mode");
}

void inferPool(const Schema &schema, onnx::InferenceContext &ctx) {
  schema.GetTypeAndShapeInferenceFunction()(ctx);
  auto list = [&](const char *name) {
    std::vector<int64_t> values;
    onnx::getRepeatedAttribute(ctx, name, values);
    return values;
  };
  auto policy = ctx.getAttribute("auto_pad");
  auto kernel = list("kernel_shape"), strides = list("strides"), pads = list("pads");
  if (!onnx::getAttribute(ctx, "ceil_mode", 0) || (policy && policy->s() != "NOTSET") || !onnx::hasInputShape(ctx, 0))
    return;
  auto &input = onnx::getInputShape(ctx, 0);
  for (size_t k = 0; k < ctx.getNumOutputs(); ++k) {
    auto *type = ctx.getOutputType(k);
    if (!type || !type->tensor_type().has_shape())
      continue;
    auto &shape = *type->mutable_tensor_type()->mutable_shape();
    for (int i = 0; i + 2 < shape.dim_size() && i + 2 < input.dim_size() && i < int(kernel.size()); ++i) {
      auto &dim = *shape.mutable_dim(i + 2);
      int64_t step = strides.empty() ? 1 : strides[i], lead = pads.empty() ? 0 : pads[i];
      if (dim.dim_value() > 0 && input.dim(i + 2).has_dim_value() &&
          __int128(dim.dim_value() - 1) * step >= __int128(input.dim(i + 2).dim_value()) + lead)
        dim.set_dim_value(dim.dim_value() - 1);
    }
  }
}

// The published records of Attention read an unknown extent as 0, and state widths that follow from it.
bool readsUnknownExtent(const Schema &schema) { return schema.domain().empty() && schema.Name() == "Attention"; }

void inferAttention(const Schema &schema, onnx::InferenceContext &ctx) {
  schema.GetTypeAndShapeInferenceFunction()(ctx);
  auto extent = [&](size_t input, int rank3, int rank4) -> std::optional<int64_t> {
    if (!onnx::hasInputShape(ctx, input))
      return std::nullopt;
    auto &shape = onnx::getInputShape(ctx, input);
    int axis = shape.dim_size() == 3 ? rank3 : rank4;
    if (axis >= shape.dim_size() || !shape.dim(axis).has_dim_value())
      return std::nullopt;
    return shape.dim(axis).dim_value();
  };
  auto state = [&](size_t output, int rank, int axis, std::optional<int64_t> known) {
    if (output >= ctx.getNumOutputs())
      return;
    auto *type = ctx.getOutputType(output);
    if (!type || !type->tensor_type().has_shape() || type->tensor_type().shape().dim_size() != rank)
      return;
    auto &dim = *type->mutable_tensor_type()->mutable_shape()->mutable_dim(axis);
    if (known)
      dim.set_dim_value(*known);
    else
      dim.clear_dim_value();
  };
  if (!extent(2, 2, 3))
    state(0, 3, 2, std::nullopt);
  auto keys = extent(2, 1, 2);
  if (ctx.getNumInputs() > 4 && ctx.getInputType(4)) {
    auto past = extent(4, 2, 2);
    keys = keys && past ? std::optional(*keys + *past) : std::nullopt;
  }
  state(3, 4, 3, keys);
}

// The published records give no shape at all if the target or the axes are runtime values. The rank is known.
bool losesRank(const Schema &schema) {
  return schema.domain().empty() && (schema.Name() == "Pad" || schema.Name() == "CenterCropPad");
}

void inferSameRank(const Schema &schema, onnx::InferenceContext &ctx) {
  schema.GetTypeAndShapeInferenceFunction()(ctx);
  auto *type = ctx.getOutputType(0);
  if (!type || !type->has_tensor_type() || type->tensor_type().has_shape() || !onnx::hasInputShape(ctx, 0))
    return;
  auto &input = onnx::getInputShape(ctx, 0);
  std::vector<int64_t> axes;
  const bool some = schema.Name() == "CenterCropPad" && onnx::getRepeatedAttribute(ctx, "axes", axes);
  auto &shape = *type->mutable_tensor_type()->mutable_shape();
  for (int i = 0; i < input.dim_size(); ++i) {
    auto &dim = *shape.add_dim();
    if (some && !llvm::is_contained(axes, i) && !llvm::is_contained(axes, i - input.dim_size()))
      dim = input.dim(i);
  }
}

bool adjusted(const Schema &schema) {
  return keepsType(schema) || countsLateWindow(schema) || readsUnknownExtent(schema) || losesRank(schema);
}

const std::vector<std::string> &integerSumTypes() {
  static const std::vector<std::string> kinds{"tensor(bool)", "tensor(int8)", "tensor(int32)", "tensor(int64)"};
  return kinds;
}

// The original compiler also accepted homogeneous integer Sum. Keep this
// local to inference. The published ONNX registry and resolution history
// remain exactly the upstream records. Annotate every use at the call site.
struct InferenceRegistry final : public onnx::ISchemaRegistry {
  std::map<int, Schema> extended;
  std::map<std::pair<std::string, int>, Schema> preserving;

  InferenceRegistry() {
    for (const auto &schema : onnx::OpSchemaRegistry::get_all_schemas_with_history()) {
      if (adjusted(schema)) {
        Schema local(schema.Name(), __FILE__, __LINE__);
        local.SinceVersion(schema.since_version());
        if (keepsType(schema))
          local.TypeAndShapeInferenceFunction(onnx::propagateShapeAndTypeFromFirstInput);
        else if (readsUnknownExtent(schema))
          local.TypeAndShapeInferenceFunction([schema](onnx::InferenceContext &ctx) { inferAttention(schema, ctx); });
        else if (losesRank(schema))
          local.TypeAndShapeInferenceFunction([schema](onnx::InferenceContext &ctx) { inferSameRank(schema, ctx); });
        else
          local.TypeAndShapeInferenceFunction([schema](onnx::InferenceContext &ctx) { inferPool(schema, ctx); });
        for (auto [i, input] : llvm::enumerate(schema.inputs()))
          local.Input(i, input);
        for (auto [i, output] : llvm::enumerate(schema.outputs()))
          local.Output(i, output);
        for (auto &constraint : schema.typeConstraintParams())
          local.TypeConstraint(constraint.type_param_str, constraint.allowed_type_strs, constraint.description);
        for (auto &[name, attribute] : schema.attributes())
          local.Attr(attribute);
        local.Finalize();
        preserving.emplace(std::pair(schema.Name(), schema.since_version()), std::move(local));
      }
      if (!isIntegerSum(schema))
        continue;
      Schema local("Sum", __FILE__, __LINE__);
      auto &input = schema.inputs().front();
      auto &output = schema.outputs().front();
      auto classes = integerSumTypes();
      for (auto *type : input.GetTypes())
        classes.push_back(*type);
      local.SinceVersion(schema.since_version())
          .Input(0, input)
          .Output(0, output)
          .TypeConstraint(input.GetTypeStr(), classes, "ONNX and OpenTSP integer Sum");
      if (schema.has_type_and_shape_inference_function())
        local.TypeAndShapeInferenceFunction(schema.GetTypeAndShapeInferenceFunction());
      local.Finalize();
      extended.emplace(schema.since_version(), std::move(local));
    }
  }

  const Schema *GetSchema(const std::string &name, int version, const std::string &domain) const override {
    const auto *schema = onnx::OpSchemaRegistry::Schema(name, version, domain);
    if (schema && isIntegerSum(*schema))
      return &extended.at(schema->since_version());
    if (schema && adjusted(*schema))
      return &preserving.at({name, schema->since_version()});
    return schema;
  }
};

std::string logicalType(Type type) {
  if (auto tensor = dyn_cast<TensorType>(type)) {
    // The exact native mapping is also used to import TypeProto. Round-trip
    // the code, including signedness and float format, before binding it.
    Type element = tensor.getElementType();
    for (int code = 1; code <= onnx::TensorProto::DataType_MAX; ++code)
      if (elementType(type.getContext(), code) == element)
        return "tensor(" + TypeUtils::ToDataTypeString(code) + ")";
  } else if (auto seq = dyn_cast<SequenceType>(type))
    return "seq(" + logicalType(seq.getElementType()) + ")";
  else if (auto opt = dyn_cast<OptionalType>(type))
    return "optional(" + logicalType(opt.getElementType()) + ")";
  else if (auto sparse = dyn_cast<SparseType>(type))
    return "sparse_" + logicalType(sparse.getElementType());
  else if (auto map = dyn_cast<MapType>(type)) {
    auto key = logicalType(UnrankedTensorType::get(map.getKeyType()));
    if (key.size() > 8)
      return "map(" + key.substr(7, key.size() - 8) + "," + logicalType(map.getValueType()) + ")";
  }
  return {};
}

struct Application {
  Builder b;
  const Schema &schema;
  std::map<std::string, std::string> variables;
  bool extended = false;

  ArrayAttr bind(ArrayAttr names, TypeRange types, const std::vector<Param> &formals) {
    SmallVector<Attribute> records;
    unsigned next = 0;
    for (auto [position, attr] : llvm::enumerate(names)) {
      if (formals.empty() || (position >= formals.size() && formals.back().GetOption() != Schema::Variadic))
        return {};
      size_t j = std::min(position, formals.size() - 1);
      const auto &param = formals[j];
      std::string actual;
      if (cast<StringAttr>(attr).empty()) {
        if (param.GetOption() == Schema::Single)
          return {};
      } else {
        if (next >= types.size())
          return {};
        actual = logicalType(types[next++]);
        if (actual.empty())
          return {};
        if (!param.GetTypes().empty() &&
            llvm::none_of(param.GetTypes(), [&](auto *type) { return *type == actual; })) {
          if (!isIntegerSum(schema) || !llvm::is_contained(integerSumTypes(), actual))
            return {};
          extended = true;
        }
        if (param.GetIsHomogeneous() && variables.emplace(param.GetTypeStr(), actual).first->second != actual)
          return {};
      }
      records.push_back(b.getDictionaryAttr({
          b.getNamedAttr("formal", b.getI64IntegerAttr(j)), b.getNamedAttr("position", b.getI64IntegerAttr(position)),
          b.getNamedAttr("type", b.getStringAttr(actual)), b.getNamedAttr("variable", b.getStringAttr(param.GetTypeStr()))}));
    }
    if (next != types.size())
      return {};
    return b.getArrayAttr(records);
  }
};
} // namespace

llvm::json::Object onnxExtensions() {
  return llvm::json::Object{{"opentsp.integer_sum.v1", llvm::json::Array(integerSumTypes())}};
}

const onnx::ISchemaRegistry *inferenceRegistry() {
  static const InferenceRegistry registry;
  return &registry;
}

DictionaryAttr bindings(OnnxOp op, const Schema &schema) {
  Application app{Builder(op.getContext()), schema, {}};
  auto inputs = app.bind(op.getInputNames(), op.getOperandTypes(), schema.inputs());
  auto outputs = app.bind(op.getOutputNames(), op.getResultTypes(), schema.outputs());
  if (!inputs || !outputs)
    return {};
  NamedAttrList attributes;
  attributes.set("inputs", inputs);
  attributes.set("outputs", outputs);
  if (app.extended)
    attributes.set("compatibility", app.b.getStringAttr("opentsp.integer_sum.v1"));
  return attributes.getDictionary(op.getContext());
}
} // namespace tspc::source
