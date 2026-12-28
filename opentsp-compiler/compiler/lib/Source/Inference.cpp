// Instantiate the resolved revision's transfer function from logical facts.
// Keep the immutable source application and its result declarations intact.
#include "tspc/Source/Inference.h"
#include "tspc/Source/Onnx.h"
#include "onnx/shape_inference/implementation.h"
#include "llvm/Support/Endian.h"

using namespace mlir;
namespace tspc::source {
namespace {
constexpr size_t metadataCapacity = 4096;

bool loadTensor(Value value, onnx::TensorProto &out) {
  if (auto literal = value.getDefiningOp<LiteralOp>())
    return !literal.getSparse() && out.ParseFromString(literal.getValue().str()) &&
           out.data_location() != onnx::TensorProto::EXTERNAL;
  auto call = value.getDefiningOp<OnnxOp>();
  if (!call || !call.getDomain().empty() || call.getKind() != "Constant")
    return false;
  for (StringRef key : {"value", "value_int", "value_ints"}) {
    auto bytes = call.getAttrs().getAs<StringAttr>(key);
    if (!bytes)
      continue;
    onnx::AttributeProto attr;
    if (!attr.ParseFromString(bytes.str()))
      return false;
    if (attr.has_t()) {
      out.Swap(attr.mutable_t());
      return out.data_location() != onnx::TensorProto::EXTERNAL;
    }
    out.set_data_type(onnx::TensorProto::INT64);
    if (attr.has_i())
      out.add_int64_data(attr.i());
    else {
      out.add_dims(attr.ints_size());
      *out.mutable_int64_data() = attr.ints();
    }
    return true;
  }
  return false;
}

} // namespace

int elementCode(Type element) {
  for (int code = 1; code <= onnx::TensorProto::DataType_MAX; ++code)
    if (elementType(element.getContext(), code) == element)
      return code;
  return 0;
}

namespace {
std::optional<Payload> decodeIntegerProto(const onnx::TensorProto &t) {
  if (t.data_type() != onnx::TensorProto::INT64)
    return std::nullopt;
  size_t count = 1;
  for (auto dim : t.dims()) {
    if (dim < 0 || uint64_t(dim) > metadataCapacity || count * dim > metadataCapacity)
      return std::nullopt;
    count *= dim;
  }
  if (t.has_raw_data()) {
    if (t.raw_data().size() != count * 8)
      return std::nullopt;
    Payload data;
    for (size_t i = 0; i < count; ++i)
      data.push_back(int64_t(llvm::support::endian::read64le(t.raw_data().data() + 8 * i)));
    return data;
  }
  if (size_t(t.int64_data_size()) != count)
    return std::nullopt;
  return Payload(t.int64_data().begin(), t.int64_data().end());
}
} // namespace

std::optional<Payload> integerPayloadFromBytes(Type type, StringRef bytes, bool sparse) {
  auto tensorType = dyn_cast<TensorType>(type);
  if (sparse || !tensorType || !tensorType.getElementType().isSignlessInteger(64))
    return std::nullopt;
  onnx::TensorProto t;
  if (!t.ParseFromString(bytes.str()) || t.data_location() == onnx::TensorProto::EXTERNAL)
    return std::nullopt;
  return decodeIntegerProto(t);
}

std::optional<Payload> integerPayload(Value value) {
  auto type = dyn_cast<TensorType>(value.getType());
  if (!type || !type.getElementType().isSignlessInteger(64))
    return std::nullopt;
  onnx::TensorProto t;
  if (!loadTensor(value, t))
    return std::nullopt;
  return decodeIntegerProto(t);
}

std::optional<int64_t> integerSplat(OnnxOp call) {
  auto bytes = call.getAttrs().getAs<StringAttr>("value");
  onnx::AttributeProto attr;
  if (!bytes || !attr.ParseFromString(bytes.str()) || !attr.has_t()) // The default is a binary32 zero.
    return std::nullopt;
  const auto &t = attr.t();
  auto read = [&](auto word) -> std::optional<int64_t> {
    using Word = decltype(word);
    if (t.has_raw_data()) {
      if (t.raw_data().size() != sizeof(Word))
        return std::nullopt;
      return int64_t(llvm::support::endian::read<Word, llvm::endianness::little>(t.raw_data().data()));
    }
    if (sizeof(Word) == 8 ? t.int64_data_size() != 1 : t.int32_data_size() != 1)
      return std::nullopt;
    return sizeof(Word) == 8 ? t.int64_data(0) : int64_t(Word(t.int32_data(0)));
  };
  switch (t.data_type()) {
  case onnx::TensorProto::BOOL: return read(uint8_t());
  case onnx::TensorProto::INT8: return read(int8_t());
  case onnx::TensorProto::INT16: return read(int16_t());
  case onnx::TensorProto::INT32: return read(int32_t());
  case onnx::TensorProto::INT64: return read(int64_t());
  default: return std::nullopt;
  }
}

FailureOr<ResultShapes> inferApplication(OnnxOp call, ArrayRef<InputFacts> inputs) {
  ResultShapes shapes(call.getNumResults());
  auto schema = inferenceRegistry()->GetSchema(call.getKind().str(), call.getOpset(), call.getDomain().str());
  if (!schema || !schema->has_type_and_shape_inference_function() || call->getNumRegions())
    return shapes;
  onnx::NodeProto node;
  node.set_op_type(call.getKind().str());
  node.set_domain(call.getDomain().str());
  for (auto dict : {call.getAttrs(), call.getDefaults()})
    for (auto attr : dict)
      if (!node.add_attribute()->ParseFromString(cast<StringAttr>(attr.getValue()).str()))
        return call.emitError("cannot decode shape attribute ") << attr.getName();

  std::vector<onnx::TypeProto> types(inputs.size());
  std::vector<onnx::TensorProto> values(inputs.size());
  std::unordered_map<std::string, onnx::TypeProto *> parameters;
  std::unordered_map<std::string, const onnx::TensorProto *> constants;
  unsigned i = 0;
  for (Attribute item : call.getInputNames()) {
    auto name = cast<StringAttr>(item).str();
    node.add_input(name);
    if (name.empty())
      continue;
    Value input = call.getOperand(i);
    auto type = dyn_cast<TensorType>(input.getType());
    if (!type)
      return shapes;
    auto *tensor = types[i].mutable_tensor_type();
    tensor->set_elem_type(elementCode(type.getElementType()));
    if (inputs[i].dims) {
      auto *shape = tensor->mutable_shape();
      for (int64_t n : *inputs[i].dims) {
        auto *dim = shape->add_dim();
        if (n >= 0)
          dim->set_dim_value(n);
      }
    }
    parameters[name] = &types[i];
    if (inputs[i].integers && inputs[i].dims && tensor->elem_type() == onnx::TensorProto::INT64 &&
        llvm::all_of(*inputs[i].dims, [](int64_t d) { return d >= 0; })) {
      values[i].set_data_type(tensor->elem_type());
      for (auto d : *inputs[i].dims)
        values[i].add_dims(d);
      for (auto v : *inputs[i].integers)
        values[i].add_int64_data(v);
      constants[name] = &values[i];
    } else if (loadTensor(input, values[i]))
      constants[name] = &values[i];
    ++i;
  }
  for (Attribute item : call.getOutputNames())
    node.add_output(cast<StringAttr>(item).str());

  try {
    onnx::ShapeInferenceOptions options(true, 1, true);
    onnx::shape_inference::InferenceContextImpl ctx(node, parameters, constants, {}, options);
    schema->GetTypeAndShapeInferenceFunction()(ctx);
    unsigned ordinal = 0;
    for (int slot = 0; slot < node.output_size(); ++slot) {
      if (node.output(slot).empty())
        continue;
      const auto &type = ctx.getOutputType(slot)->tensor_type();
      auto &result = shapes[ordinal++];
      if (!type.has_shape())
        continue;
      auto &dims = result.emplace();
      for (const auto &axis : type.shape().dim())
        dims.push_back(axis.has_dim_value() && axis.dim_value() >= 0 ? axis.dim_value() : -1);
    }
    return shapes;
  } catch (const std::exception &e) {
    return call.emitError("inconsistent invocation of ") << call.getKind() << ": " << e.what();
  }
}

ResultShapes inferStructured(Operation *op, ArrayRef<Type> elements, ArrayRef<InputFacts> inputs,
                             std::string &problem) {
  ResultShapes shapes(op->getNumResults());
  auto origin = op->getAttrOfType<StringAttr>("tsp_struct.origin");
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  auto slots = op->getAttrOfType<DictionaryAttr>("tsp.slots");
  auto revision = program ? program.getAs<IntegerAttr>("revision") : IntegerAttr();
  if (!origin || !revision || !slots)
    return shapes;
  auto schema = inferenceRegistry()->GetSchema(origin.str(), int(revision.getInt()), "");
  if (!schema || !schema->has_type_and_shape_inference_function())
    return shapes;
  onnx::NodeProto node;
  node.set_op_type(origin.str());
  if (auto parameters = program.getAs<DictionaryAttr>("parameters"))
    for (auto item : parameters) {
      onnx::AttributeProto attr;
      attr.set_name(item.getName().str());
      if (auto i = dyn_cast<IntegerAttr>(item.getValue())) {
        attr.set_type(onnx::AttributeProto::INT);
        attr.set_i(i.getInt());
      } else if (auto f = dyn_cast<FloatAttr>(item.getValue())) {
        attr.set_type(onnx::AttributeProto::FLOAT);
        attr.set_f(float(f.getValueAsDouble()));
      } else if (auto s = dyn_cast<StringAttr>(item.getValue())) {
        attr.set_type(onnx::AttributeProto::STRING);
        attr.set_s(s.str());
      } else if (auto list = dyn_cast<DenseI64ArrayAttr>(item.getValue())) {
        attr.set_type(onnx::AttributeProto::INTS);
        for (int64_t v : list.asArrayRef())
          attr.add_ints(v);
      } else {
        continue;
      }
      if (schema->attributes().count(attr.name()))
        *node.add_attribute() = std::move(attr);
    }
  std::vector<onnx::TypeProto> types(inputs.size());
  std::vector<onnx::TensorProto> values(inputs.size());
  std::unordered_map<std::string, onnx::TypeProto *> parameters;
  std::unordered_map<std::string, const onnx::TensorProto *> constants;
  for (int64_t position : slots.getAs<DenseI64ArrayAttr>("inputs").asArrayRef()) {
    auto name = position < 0 ? std::string() : "i" + std::to_string(position);
    node.add_input(name);
    if (position < 0)
      continue;
    if (position >= int64_t(inputs.size()))
      return shapes;
    const InputFacts &fact = inputs[position];
    auto *tensor = types[position].mutable_tensor_type();
    tensor->set_elem_type(elementCode(elements[position]));
    for (int64_t n : *fact.dims)
      tensor->mutable_shape()->add_dim()->set_dim_value(n);
    if (fact.dims->empty())
      tensor->mutable_shape();
    parameters[name] = &types[position];
    if (fact.integers && tensor->elem_type() == onnx::TensorProto::INT64) {
      auto &value = values[position];
      value.set_data_type(onnx::TensorProto::INT64);
      for (int64_t d : *fact.dims)
        value.add_dims(d);
      for (int64_t v : *fact.integers)
        value.add_int64_data(v);
      constants[name] = &value;
    } else if (Operation *literal = op->getOperand(position).getDefiningOp();
               literal && literal->getName().getStringRef() == "tsp_struct.literal") {
      auto payload = literal->getAttrOfType<StringAttr>("payload");
      if (payload && values[position].ParseFromString(payload.str()) &&
          values[position].data_location() != onnx::TensorProto::EXTERNAL)
        constants[name] = &values[position];
    }
  }
  auto outputs = slots.getAs<DenseI64ArrayAttr>("outputs").asArrayRef();
  for (int64_t position : outputs)
    node.add_output(position < 0 ? std::string() : "o" + std::to_string(position));
  try {
    onnx::ShapeInferenceOptions options(true, 1, true);
    onnx::shape_inference::InferenceContextImpl ctx(node, parameters, constants, {}, options);
    schema->GetTypeAndShapeInferenceFunction()(ctx);
    for (auto [slot, position] : llvm::enumerate(outputs)) {
      if (position < 0 || position >= int64_t(shapes.size()))
        continue;
      const auto &type = ctx.getOutputType(slot)->tensor_type();
      if (!type.has_shape())
        continue;
      auto &dims = shapes[position].emplace();
      for (const auto &axis : type.shape().dim())
        dims.push_back(axis.has_dim_value() && axis.dim_value() >= 0 ? axis.dim_value() : -1);
    }
  } catch (const std::exception &e) {
    problem = e.what();
  }
  return shapes;
}
} // namespace tspc::source
