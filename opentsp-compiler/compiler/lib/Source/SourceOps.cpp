#include "tspc/Source/Collective.h"
#include "Export.h"
#include "tspc/Source/Stable.h"
#include "tspc/Source/Storage.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/Onnx.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Endian.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
#include "tspc/Source/SourceOpsDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "tspc/Source/SourceOpsTypes.cpp.inc"
#define GET_OP_CLASSES
#include "tspc/Source/SourceOps.cpp.inc"

namespace tspc::source {
void SourceDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "tspc/Source/SourceOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "tspc/Source/SourceOps.cpp.inc"
      >();
}

void registerSourceDialect(DialectRegistry &registry) { registry.insert<SourceDialect, quant::QuantDialect>(); }

SmallVector<StringAttr> dimensionNames(OpResult result) {
  SmallVector<StringAttr> names;
  auto types = result.getOwner()->getAttrOfType<ArrayAttr>("result_protos");
  if (!types || result.getResultNumber() >= types.size())
    return names;
  auto bytes = dyn_cast<StringAttr>(types[result.getResultNumber()]);
  onnx::TypeProto proto;
  if (bytes && proto.ParseFromString(bytes.str()))
    for (const auto &axis : proto.tensor_type().shape().dim())
      names.push_back(axis.dim_param().empty() ? StringAttr() : StringAttr::get(result.getContext(), axis.dim_param()));
  return names;
}

std::optional<int64_t> integerAttribute(Operation *op, StringRef key) {
  auto call = dyn_cast<OnnxOp>(op);
  if (!call)
    return std::nullopt;
  auto bytes = call.getAttrs().getAs<StringAttr>(key);
  if (!bytes)
    bytes = call.getDefaults().getAs<StringAttr>(key);
  onnx::AttributeProto attr;
  if (bytes && attr.ParseFromString(bytes.str()) && attr.has_i())
    return attr.i();
  return std::nullopt;
}

std::optional<SmallVector<int64_t>> integerArray(Operation *op, StringRef key) {
  auto call = dyn_cast<OnnxOp>(op);
  if (!call)
    return std::nullopt;
  auto bytes = call.getAttrs().getAs<StringAttr>(key);
  if (!bytes)
    bytes = call.getDefaults().getAs<StringAttr>(key);
  onnx::AttributeProto attr;
  if (!bytes || !attr.ParseFromString(bytes.str()) || attr.type() != onnx::AttributeProto::INTS)
    return std::nullopt;
  return SmallVector<int64_t>(attr.ints().begin(), attr.ints().end());
}

std::optional<int64_t> constantInt64(Value value) {
  auto op = value.getDefiningOp<LiteralOp>();
  onnx::TensorProto tensor;
  if (!op || op.getSparse() || !tensor.ParseFromString(op.getValue().str()) ||
      tensor.data_type() != onnx::TensorProto::INT64 || tensor.data_location() == onnx::TensorProto::EXTERNAL ||
      llvm::any_of(tensor.dims(), [](int64_t extent) { return extent != 1; }))
    return std::nullopt;
  if (tensor.raw_data().size() == 8)
    return int64_t(llvm::support::endian::read64le(tensor.raw_data().data()));
  if (tensor.int64_data_size() == 1)
    return tensor.int64_data(0);
  return std::nullopt;
}

Type elementType(MLIRContext *ctx, int element) {
  using T = onnx::TensorProto;
  Builder b(ctx);
  switch (element) {
  case T::BOOL: return b.getI1Type();
  case T::INT2: return b.getIntegerType(2);
  case T::INT4: return b.getIntegerType(4);
  case T::INT8: return b.getI8Type();
  case T::INT16: return b.getI16Type();
  case T::INT32: return b.getI32Type();
  case T::INT64: return b.getI64Type();
  case T::UINT2: return b.getIntegerType(2, false);
  case T::UINT4: return b.getIntegerType(4, false);
  case T::UINT8: return b.getIntegerType(8, false);
  case T::UINT16: return b.getIntegerType(16, false);
  case T::UINT32: return b.getIntegerType(32, false);
  case T::UINT64: return b.getIntegerType(64, false);
  case T::FLOAT4E2M1: return Float4E2M1FNType::get(ctx);
  case T::FLOAT6E2M3: return Float6E2M3FNType::get(ctx);
  case T::FLOAT6E3M2: return Float6E3M2FNType::get(ctx);
  case T::FLOAT8E4M3FN: return Float8E4M3FNType::get(ctx);
  case T::FLOAT8E4M3FNUZ: return Float8E4M3FNUZType::get(ctx);
  case T::FLOAT8E5M2: return Float8E5M2Type::get(ctx);
  case T::FLOAT8E5M2FNUZ: return Float8E5M2FNUZType::get(ctx);
  case T::FLOAT8E8M0: return Float8E8M0FNUType::get(ctx);
  case T::FLOAT16: return b.getF16Type();
  case T::BFLOAT16: return b.getBF16Type();
  case T::FLOAT: return b.getF32Type();
  case T::DOUBLE: return b.getF64Type();
  case T::COMPLEX64: return ComplexType::get(b.getF32Type());
  case T::COMPLEX128: return ComplexType::get(b.getF64Type());
  case T::STRING: return StringType::get(ctx);
  default: return {};
  }
}

namespace {
template <typename Tensor> Type convertTensor(MLIRContext *ctx, const Tensor &tensor) {
  Type element = elementType(ctx, tensor.elem_type());
  if (!element)
    return {};
  if (!tensor.has_shape())
    return UnrankedTensorType::get(element);
  SmallVector<int64_t> shape;
  for (auto &dim : tensor.shape().dim()) {
    if (dim.has_dim_value() && dim.dim_value() < 0)
      return {};
    shape.push_back(dim.has_dim_value() ? dim.dim_value() : ShapedType::kDynamic);
  }
  return RankedTensorType::get(shape, element);
}
} // namespace

Type convertType(MLIRContext *ctx, const onnx::TypeProto &proto) {
  if (proto.has_tensor_type())
    return convertTensor(ctx, proto.tensor_type());
  if (proto.has_sparse_tensor_type()) {
    if (Type tensor = convertTensor(ctx, proto.sparse_tensor_type()))
      return SparseType::get(ctx, tensor);
  } else if (proto.has_sequence_type()) {
    if (Type child = convertType(ctx, proto.sequence_type().elem_type()))
      return SequenceType::get(ctx, child);
  } else if (proto.has_optional_type()) {
    if (Type child = convertType(ctx, proto.optional_type().elem_type()))
      return OptionalType::get(ctx, child);
  } else if (proto.has_map_type()) {
    Type key = elementType(ctx, proto.map_type().key_type());
    Type value = convertType(ctx, proto.map_type().value_type());
    if (key && value)
      return MapType::get(ctx, key, value);
  }
  return {};
}

onnx::TypeProto tensorType(int element, const google::protobuf::RepeatedField<int64_t> &dims, bool sparse) {
  onnx::TypeProto proto;
  auto fill = [&](auto *type) {
    type->set_elem_type(element);
    auto *shape = type->mutable_shape();
    for (int64_t extent : dims)
      shape->add_dim()->set_dim_value(extent);
  };
  if (sparse)
    fill(proto.mutable_sparse_tensor_type());
  else
    fill(proto.mutable_tensor_type());
  return proto;
}

DictionaryAttr slotMap(Builder &b, ArrayAttr inputs, ArrayAttr outputs) {
  auto positions = [&](ArrayAttr names) {
    SmallVector<int64_t> slots;
    int64_t next = 0;
    for (auto name : names.getAsRange<StringAttr>())
      slots.push_back(name.empty() ? -1 : next++);
    return b.getDenseI64ArrayAttr(slots);
  };
  return b.getDictionaryAttr({b.getNamedAttr("inputs", positions(inputs)), b.getNamedAttr("outputs", positions(outputs))});
}

DictionaryAttr defaults(Builder &b, const onnx::OpSchema &schema, DictionaryAttr attrs) {
  NamedAttrList result;
  for (auto &[name, param] : schema.attributes())
    if (!attrs.contains(name) && param.default_value.has_type())
      result.set(name, b.getStringAttr(param.default_value.SerializeAsString()));
  return result.getDictionary(b.getContext());
}

LogicalResult LiteralOp::verify() {
  onnx::TypeProto type;
  if (getSparse()) {
    onnx::SparseTensorProto tensor;
    if (!tensor.ParseFromString(getValue().str()) || tensor.values().name() != getIdentifier())
      return emitOpError("invalid sparse initializer");
    type = tensorType(tensor.values().data_type(), tensor.dims(), true);
  } else {
    onnx::TensorProto tensor;
    if (!tensor.ParseFromString(getValue().str()) || tensor.name() != getIdentifier())
      return emitOpError("invalid initializer");
    type = tensorType(tensor.data_type(), tensor.dims(), false);
  }
  if (getIdentifier().empty() || convertType(getContext(), type) != getResult().getType())
    return emitOpError("initializer type differs from declared result");
  return success();
}

// Cross-check source identity against the actual defining result, including
// captured values. Names alone cannot establish an SSA dependency.
StringAttr definitionName(Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    Region *parent = arg.getParentRegion();
    Operation *owner = parent->getParentOp();
    if (auto names = owner->getAttrOfType<ArrayAttr>("tsp_source.formals"))
      if (arg.getArgNumber() < names.size())
        return dyn_cast<StringAttr>(names[arg.getArgNumber()]);
    if (auto sig = owner->getAttrOfType<DictionaryAttr>("tsp.signature")) {
      auto inputs = sig.getAs<ArrayAttr>("inputs");
      if (inputs && arg.getArgNumber() < inputs.size())
        if (auto input = dyn_cast<DictionaryAttr>(inputs[arg.getArgNumber()]))
          return input.getAs<StringAttr>("name");
    }
    auto regions = owner->getAttrOfType<ArrayAttr>("region_inputs");
    unsigned i = parent->getRegionNumber();
    if (regions && i < regions.size())
      if (auto names = dyn_cast<ArrayAttr>(regions[i]))
        if (arg.getArgNumber() < names.size())
          return dyn_cast<StringAttr>(names[arg.getArgNumber()]);
    return {};
  }
  auto result = cast<OpResult>(value);
  Operation *owner = result.getOwner();
  if (isa<LiteralOp>(owner))
    return owner->getAttrOfType<StringAttr>("identifier");
  StringRef key = isa<func::CallOp, CollectiveOp>(owner) ? "tsp_source.outputs" : "output_names";
  if (auto names = owner->getAttrOfType<ArrayAttr>(key)) {
    unsigned slot = 0;
    for (auto attr : names)
      if (auto name = dyn_cast<StringAttr>(attr))
        if (!name.empty() && slot++ == result.getResultNumber())
          return name;
  }
  return {};
}

namespace {
// ONNX uses a value name to identify each source result, even when the
// same value occupies several positions in the ABI. Keep all occurrences
// while assigning at most one public lookup name to a value.
LogicalResult verifyOnnxPorts(func::FuncOp fn) {
  auto names = fn->getAttrOfType<ArrayAttr>("tsp_source.returns");
  auto sig = fn->getAttrOfType<DictionaryAttr>("tsp.signature");
  auto outputs = sig ? sig.getAs<ArrayAttr>("outputs") : ArrayAttr();
  if (!names || !outputs || fn.empty() || fn.front().empty() || !isa<func::ReturnOp>(fn.front().back()) ||
      names.size() != fn.front().back().getNumOperands() || outputs.size() != names.size())
    return fn.emitOpError("missing ONNX return bindings");
  llvm::StringSet<> assigned;
  for (auto [i, operand] : llvm::enumerate(fn.front().back().getOperands())) {
    auto key = dyn_cast<StringAttr>(names[i]);
    auto port = dyn_cast<DictionaryAttr>(outputs[i]);
    if (!key || key.empty() || key != definitionName(operand) || !port ||
        port.get("name") != (assigned.insert(key.getValue()).second ? key : StringAttr()))
      return fn.emitOpError("incorrect ONNX return binding at ") << i;
  }
  auto fixed = fn->getAttrOfType<DenseI64ArrayAttr>("tsp_source.default_inputs");
  auto defaults = fn->getAttrOfType<ArrayAttr>("tsp_source.initializers");
  if (!fixed || fixed.size() != int64_t(defaults ? defaults.size() : 0) ||
      (!defaults && fn->hasAttr("tsp_source.initializers")))
    return fn.emitOpError("missing ONNX input default");
  if (!defaults)
    return success();
  llvm::DenseSet<int64_t> seen;
  for (auto [i, attr] : llvm::enumerate(defaults)) {
    auto entry = dyn_cast<DictionaryAttr>(attr);
    auto index = entry ? entry.getAs<IntegerAttr>("ordinal") : IntegerAttr();
    auto sparse = entry ? entry.getAs<BoolAttr>("sparse") : BoolAttr();
    auto bytes = entry ? entry.getAs<StringAttr>("value") : StringAttr();
    if (!index || !index.getType().isSignlessInteger(64) || !sparse || !bytes || index.getInt() != fixed[i] ||
        fixed[i] < 0 || fixed[i] >= fn.getNumArguments() || !seen.insert(fixed[i]).second)
      return fn.emitOpError("invalid ONNX input default binding at ") << i;
    Value arg = fn.getArgument(fixed[i]);
    auto name = definitionName(arg);
    onnx::TypeProto parsed;
    if (sparse.getValue()) {
      onnx::SparseTensorProto value;
      if (!value.ParseFromString(bytes.str()) || !name || name.getValue() != value.values().name())
        return fn.emitOpError("invalid ONNX input default sparse tensor");
      parsed = tensorType(value.values().data_type(), value.dims(), true);
    } else {
      onnx::TensorProto value;
      if (!value.ParseFromString(bytes.str()) || !name || name.getValue() != value.name())
        return fn.emitOpError("invalid ONNX input default tensor");
      parsed = tensorType(value.data_type(), value.dims(), false);
    }
    auto unwrap = [](Type t) {
      if (auto sparse = dyn_cast_if_present<SparseType>(t))
        t = sparse.getElementType();
      return dyn_cast_if_present<TensorType>(t);
    };
    Type concrete = convertType(fn.getContext(), parsed);
    auto type = unwrap(arg.getType()), value = unwrap(concrete);
    if (!type || !value || isa<SparseType>(arg.getType()) != sparse.getValue() ||
        value.getElementType() != type.getElementType() || failed(verifyCompatibleShape(type, value)))
      return fn.emitOpError("ONNX input default has incompatible type at ") << fixed[i];
  }
  return success();
}
} // namespace

LogicalResult verifySourceScopes(ModuleOp module) {
  if (failed(verifyStorage(module)) || failed(verifyExport(module)) || failed(verifyCollectives(module)))
    return failure();
  for (auto fn : module.getOps<func::FuncOp>()) {
    auto imports = fn->getAttrOfType<ArrayAttr>("tsp_source.imports");
    auto description = fn->getAttrOfType<DictionaryAttr>("tsp_source.function");
    if (description && (!imports || description.get("imports") != imports))
      return fn.emitOpError("missing or changed local imports");
    llvm::StringMap<int64_t> versions;
    if (imports) {
      // An exported program has its own port contract, which verifyExport checks.
      if (!module->hasAttr("tsp_source.export") && failed(verifyOnnxPorts(fn)))
        return failure();
      for (Attribute entry : imports) {
        auto row = dyn_cast<DictionaryAttr>(entry);
        auto domain = row ? row.getAs<StringAttr>("domain") : StringAttr();
        auto version = row ? row.getAs<IntegerAttr>("version") : IntegerAttr();
        if (!domain || !version || !version.getType().isSignlessInteger(64) ||
            version.getInt() <= 0 || version.getInt() > INT_MAX ||
            !versions.try_emplace(domain.getValue(), version.getInt()).second)
          return fn.emitOpError("invalid lexical opset imports");
      }
    }
    WalkResult checked = fn.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "stablehlo.composite" && failed(verifyComposite(op)))
        return WalkResult::interrupt();
      if (!isa<OnnxOp>(op) && !(isa<func::CallOp>(op) && (imports || op->hasAttr("tsp_source.function"))))
        return WalkResult::advance();
      if (!imports) {
        op->emitOpError("missing lexical imports");
        return WalkResult::interrupt();
      }
      auto domain = op->getAttrOfType<StringAttr>("domain");
      auto version = op->getAttrOfType<IntegerAttr>("opset");
      if (isa<func::CallOp>(op)) {
        auto name = op->getAttrOfType<FlatSymbolRefAttr>("callee");
        auto callee = name ? module.lookupSymbol<func::FuncOp>(name.getValue()) : func::FuncOp();
        auto desc = op->getAttrOfType<DictionaryAttr>("tsp_source.function");
        if (!desc || !callee || !callee.isPrivate() || callee->getAttr("tsp_source.function") != desc) {
          op->emitOpError("missing or changed function overload or specialization");
          return WalkResult::interrupt();
        }
        domain = desc.getAs<StringAttr>("domain");
        version = op->getAttrOfType<IntegerAttr>("tsp_source.version");
        auto inputs = op->getAttrOfType<ArrayAttr>("tsp_source.inputs");
        auto outputs = op->getAttrOfType<ArrayAttr>("tsp_source.outputs");
        auto arity = op->getAttrOfType<DenseI64ArrayAttr>("tsp_source.arity");
        auto valid = [](ArrayAttr row, int64_t n, unsigned size) {
          if (!row || n < 0 || uint64_t(n) > row.size())
            return false;
          unsigned present = 0;
          for (auto [i, item] : llvm::enumerate(row)) {
            auto name = dyn_cast<StringAttr>(item);
            if (!name || (i >= uint64_t(n) && !name.empty()))
              return false;
            present += !name.empty();
          }
          return present == size;
        };
        Builder builder(fn.getContext());
        if (!arity || arity.size() != 2 || !valid(inputs, arity[0], op->getNumOperands()) ||
            !valid(outputs, arity[1], op->getNumResults()) || desc.get("slots") != op->getAttr("tsp.slots") ||
            desc.get("slots") != slotMap(builder, inputs, outputs)) {
          op->emitOpError("missing or changed source function slots");
          return WalkResult::interrupt();
        }
        unsigned i = 0;
        for (auto name : inputs.getAsRange<StringAttr>())
          if (!name.empty() && definitionName(op->getOperand(i++)) != name) {
            op->emitOpError("source input binding differs from function argument");
            return WalkResult::interrupt();
          }
      }
      // The importer raises the version of a node whose early form has attributes for operands, and says from which.
      int64_t declared = version ? version.getInt() : 0;
      if (auto raised = op->getAttrOfType<IntegerAttr>("tsp_source.declared"); raised && raised.getInt() < declared)
        declared = raised.getInt();
      if (!domain || !version || !version.getType().isSignlessInteger(64) || version.getInt() <= 0 ||
          versions.lookup(domain.getValue()) != declared) {
        op->emitOpError("operator version disagrees with lexical opset");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (checked.wasInterrupted())
      return failure();
  }
  return success();
}

LogicalResult YieldOp::verify() {
  if (getOutputNames().size() != getValues().size())
    return emitOpError("expected a source name per region output");
  for (auto [operand, name] : llvm::zip(getValues(), getOutputNames()))
    if (definitionName(operand) != name)
      return emitOpError("source yield binding differs from SSA result");
  return success();
}

LogicalResult OnnxOp::verifyRegions() {
  Builder b(getContext());
  auto *schema = getOpset() <= INT_MAX ? resolve(getDomain(), getOpset(), getKind(), getOverload()) : nullptr;
  if (!schema || uint64_t(schema->since_version()) != getSince() ||
      uint64_t(schema->GetNodeDeterminism()) != getDeterminism())
    return emitOpError("invalid ONNX schema revision or determinism for ") << getKind();
  auto expected = bindings(*this, *schema);
  if (!expected || (*this)->getAttr("bindings") != expected)
    return emitOpError("invalid source type bindings for ") << getKind();
  auto slots = (*this)->getAttrOfType<DictionaryAttr>("tsp.slots");
  if (slots != slotMap(b, getInputNames(), getOutputNames()))
    return emitOpError("source names disagree with source slots");
  unsigned slot = 0;
  for (auto name : getInputNames().getAsRange<StringAttr>()) {
    if (name.empty())
      continue;
    if (slot >= getNumOperands() || definitionName(getOperand(slot)) != name)
      return emitOpError("source input binding differs at ") << slot;
    ++slot;
  }
  if (slot != getNumOperands())
    return emitOpError("extra ONNX source input binding");
  if (defaults(b, *schema, getAttrs()) != getDefaults())
    return emitOpError("invalid ONNX defaults");
  if (getResultProtos().size() != getNumResults())
    return emitOpError("missing result type records");
  for (auto [value, bytes] : llvm::zip(getResults(), getResultProtos().getAsRange<StringAttr>())) {
    onnx::TypeProto proto;
    if (!bytes.empty() && proto.ParseFromString(bytes.str()) && convertType(getContext(), proto) == value.getType())
      continue;
    return emitOpError("wrong ONNX result type");
  }
  if (getRegionNames().size() != getNumRegions())
    return emitOpError("missing graph attribute");
  onnx::NodeProto node;
  node.set_op_type(getKind().str());
  node.set_domain(getDomain().str());
  for (auto name : getInputNames().getAsRange<StringAttr>())
    node.add_input(name.str());
  for (auto name : getOutputNames().getAsRange<StringAttr>())
    node.add_output(name.str());
  for (auto entry : getAttrs()) {
    auto bytes = dyn_cast<StringAttr>(entry.getValue());
    auto *attr = node.add_attribute();
    if (!bytes || !attr->ParseFromString(bytes.str()) || attr->name() != entry.getName().getValue() ||
        attr->has_g() || attr->graphs_size() || attr->has_ref_attr_name())
      return emitOpError("invalid attribute ") << entry.getName();
  }
  for (auto [region, name] : llvm::zip(getBodies(), getRegionNames().getAsRange<StringAttr>())) {
    if (region.front().empty() || !isa<YieldOp>(region.front().back()))
      return emitOpError("expected source graph yield");
    auto *attr = node.add_attribute();
    attr->set_name(name.str());
    attr->set_type(onnx::AttributeProto::GRAPH);
    attr->mutable_g();
  }
  try {
    schema->Verify(node);
  } catch (const std::exception &e) {
    return emitOpError() << getKind() << " schema violation: " << e.what();
  }
  return success();
}
} // namespace tspc::source
