#include "ExportFields.h"
#include "llvm/ADT/StringSwitch.h"
#include "Export.h"
#include "tspc/Source/Torch.h"
#include "tspc/Source/Stable.h"
#include "llvm/ADT/StringSet.h"
#include <limits>
#include <map>
#include <stdexcept>

using namespace mlir;
namespace tspc::source {
namespace {
using Error = std::runtime_error;

Type torchElement(Builder &b, int64_t code) {
  auto *ctx = b.getContext();
  // torch._export.serde.schema.ScalarType for the pinned export dialect.
  switch (code) {
  case 1: return b.getIntegerType(8, false);
  case 2: return b.getI8Type();
  case 3: return b.getI16Type();
  case 4: return b.getI32Type();
  case 5: return b.getI64Type();
  case 6: return b.getF16Type();
  case 7: return b.getF32Type();
  case 8: return b.getF64Type();
  case 9: return ComplexType::get(b.getF16Type());
  case 10: return ComplexType::get(b.getF32Type());
  case 11: return ComplexType::get(b.getF64Type());
  case 12: return b.getI1Type();
  case 13: return b.getBF16Type();
  case 28: return b.getIntegerType(16, false);
  case 29: return Float8E4M3FNType::get(ctx);
  case 30: return Float8E5M2Type::get(ctx);
  case 31: return Float8E4M3FNUZType::get(ctx);
  case 32: return Float8E5M2FNUZType::get(ctx);
  case 33: return Float8E8M0FNUType::get(ctx);
  case 34: return b.getIntegerType(32, false);
  case 35: return b.getIntegerType(64, false);
  default: throw Error("unresolved torch scalar type " + std::to_string(code));
  }
}

void gatherReferences(Attribute a, SmallVectorImpl<Attribute> &refs) {
  if (auto list = dyn_cast_if_present<ArrayAttr>(a)) {
    for (auto element : list)
      gatherReferences(element, refs);
  } else if (auto dict = dyn_cast_if_present<DictionaryAttr>(a)) {
    if (auto name = dict.getAs<StringAttr>("name")) {
      refs.push_back(name);
    } else if (auto name = dict.getAs<StringAttr>("as_name")) {
      refs.push_back(name);
    } else if (!dict.contains("as_graph")) {
      for (auto field : dict)
        gatherReferences(field.getValue(), refs);
    }
  }
}

bool overlaps(const json::Object &input, const json::Object &output) {
  auto *a = input.getObject("alias");
  auto *b = output.getObject("alias");
  if (!a || !b)
    return false;
  for (const auto &key : *a->getArray("after"))
    if (key.getAsString() == "*" || llvm::is_contained(*b->getArray("before"), key))
      return true;
  return false;
}

// Validate both the serialization tag and the SSA value referenced by it.
// The dispatcher permits wrapped scalar constants on Tensor arguments.
bool accepts(StringRef expected, StringRef tag, Attribute payload, ValueRange &values) {
  if (expected.starts_with("Optional[") && expected.ends_with("]")) {
    if (tag == "as_none")
      return isa<BoolAttr>(payload);
    if (tag == "as_optional_tensor") { // The entry says itself whether it is None.
      auto actual = export_detail::variant(payload);
      return accepts(expected, actual.getName().getValue(), actual.getValue(), values);
    }
    expected = expected.drop_front(9).drop_back();
  }
  bool any = expected == "Any" || expected == "t";
  if (tag == "as_none")
    return any && isa<BoolAttr>(payload);
  if (auto list = dyn_cast<ArrayAttr>(payload)) {
    if (!any && (!expected.starts_with("List[") || !expected.ends_with("]")))
      return false;
    StringRef element = any ? expected : expected.drop_front(5).drop_back();
    StringRef item = llvm::StringSwitch<StringRef>(tag)
        .Case("as_int_lists", "as_ints").Case("as_float_lists", "as_floats")
        .Case("as_nested_tensors", "as_tensors").Case("as_optional_tensors", "as_optional_tensor")
        .Default(tag.ends_with("s") ? tag.drop_back() : StringRef());
    return !item.empty() && llvm::all_of(list, [&](Attribute value) { return accepts(element, item, value, values); });
  }
  bool tensor = expected == "Tensor";
  if (tag == "as_tensor") {
    if ((!tensor && !any) || values.empty() || !isa<TensorType>(values.front().getType()))
      return false;
    values = values.drop_front();
    return true;
  }
  bool number = any || tensor || expected == "number";
  if (tag.consume_front("as_sym_")) {
    auto sym = export_detail::variant(payload);
    if (sym.getName() != "as_name")
      return sym.getName().getValue().drop_front(3) == tag &&
             accepts(expected, sym.getName().getValue(), sym.getValue(), values);
    if (values.empty())
      return false;
    Type type = values.front().getType();
    values = values.drop_front();
    return (number || expected == tag) &&
           ((tag == "int" && type.isSignlessInteger(64)) ||
            (tag == "bool" && type.isSignlessInteger(1)) || (tag == "float" && type.isF64()));
  }
  auto integer = dyn_cast<IntegerAttr>(payload);
  bool i64 = integer && integer.getType().isSignlessInteger(64);
  if (tag == "as_int")
    return i64 && (number || expected == "int" || expected == "int64_t" || expected == "float");
  if (tag == "as_float")
    return (i64 || isa<FloatAttr>(payload)) && (number || expected == "float");
  if (tag == "as_bool")
    return isa<BoolAttr>(payload) && (number || expected == "bool");
  if (tag == "as_complex")
    return isa<DictionaryAttr>(payload) && (number || expected == "complex");
  if (tag == "as_string")
    return isa<StringAttr>(payload) && (any || expected == "str");
  if (tag == "as_scalar_type")
    return i64 && (any || expected == "ScalarType");
  if (tag == "as_memory_format")
    return i64 && (any || expected == "MemoryFormat");
  if (tag == "as_layout")
    return i64 && (any || expected == "Layout");
  if (tag == "as_device")
    return isa<DictionaryAttr>(payload) && (any || expected == "Device");
  return any && (tag == "as_graph" || tag == "as_operator" || tag == "as_string_to_argument");
}

void checkParameters(ArrayAttr params, ValueRange values) {
  for (auto item : params) {
    auto param = cast<DictionaryAttr>(item);
    auto value = param.getAs<DictionaryAttr>("value");
    if (!value)
      continue;
    auto actual = export_detail::variant(value);
    auto type = param.getAs<StringAttr>("type");
    if (!accepts(type ? type.getValue() : "Any", actual.getName().getValue(), actual.getValue(), values))
      throw Error("torch argument type differs from declaration for " + param.getAs<StringAttr>("name").str());
  }
  if (!values.empty())
    throw Error("torch argument reference count mismatch");
}
// PT2 uses strings for nonfinite floats and JSON numbers for the finite
// ones. Read the tag before trying integer conversion. In particular,
// getAsInteger() would round-trip -0.0 through the integer 0.
Attribute floatOption(Builder &b, const json::Value &value, unsigned depth) {
  if (depth) {
    if (auto *list = value.getAsArray()) {
      SmallVector<Attribute> items;
      for (const auto &item : *list)
        items.push_back(floatOption(b, item, depth - 1));
      return b.getArrayAttr(items);
    }
  } else {
    if (auto number = value.getAsNumber())
      return b.getF64FloatAttr(*number);
    if (auto word = value.getAsString()) {
      if (*word == "NaN") return b.getF64FloatAttr(std::numeric_limits<double>::quiet_NaN());
      if (*word == "Infinity") return b.getF64FloatAttr(std::numeric_limits<double>::infinity());
      if (*word == "-Infinity") return b.getF64FloatAttr(-std::numeric_limits<double>::infinity());
    }
  }
  // Keep malformed values visible to the ordinary schema verifier.
  return sourceAttribute(b, value);
}
} // namespace

Attribute sourceAttribute(Builder &b, const json::Value &value) {
  if (auto *obj = value.getAsObject()) {
    NamedAttrList result;
    for (auto &item : *obj) {
      StringRef key(item.first);
      int depth = llvm::StringSwitch<int>(key)
                      .Case("as_float", 0).Case("as_floats", 1).Case("as_float_lists", 2).Default(-1);
      result.set(key, obj->size() == 1 && depth >= 0 ? floatOption(b, item.second, depth)
                                                    : sourceAttribute(b, item.second));
    }
    return result.getDictionary(b.getContext());
  }
  if (auto *array = value.getAsArray()) {
    SmallVector<Attribute> elements;
    for (auto &item : *array)
      elements.push_back(sourceAttribute(b, item));
    return b.getArrayAttr(elements);
  }
  if (auto text = value.getAsString())
    return b.getStringAttr(*text);
  if (auto flag = value.getAsBoolean())
    return b.getBoolAttr(*flag);
  if (auto integer = value.getAsInteger())
    return b.getI64IntegerAttr(*integer);
  if (auto fp = value.getAsNumber())
    return b.getF64FloatAttr(*fp);
  return b.getUnitAttr();
}

Type torchType(MLIRContext *context, DictionaryAttr meta) {
  if (!meta)
    throw Error("missing torch value metadata");
  Builder b(context);
  if (auto scalar = meta.getAs<StringAttr>("symbolic")) {
    auto kind = scalar.getValue();
    if (kind == "int") return b.getI64Type();
    if (kind == "bool") return b.getI1Type();
    if (kind == "float") return b.getF64Type();
    throw Error("unsupported torch symbolic value");
  }
  auto dtype = meta.getAs<IntegerAttr>("dtype");
  auto sizes = meta.getAs<ArrayAttr>("sizes");
  if (!dtype || !dtype.getType().isSignlessInteger(64) || !sizes)
    throw Error("missing tensor dtype or rank");
  SmallVector<int64_t> dims;
  for (auto attr : sizes) {
    auto d = dyn_cast<DictionaryAttr>(attr);
    if (!d || d.size() != 1)
      throw Error("invalid torch dimension record");
    if (auto n = d.getAs<IntegerAttr>("as_int")) {
      if (!n.getType().isSignlessInteger(64) || n.getInt() < 0)
        throw Error("invalid torch extent");
      dims.push_back(n.getInt());
    } else if (d.getAs<DictionaryAttr>("as_expr")) {
      dims.push_back(ShapedType::kDynamic);
    } else {
      throw Error("unknown torch extent");
    }
  }
  return RankedTensorType::get(dims, torchElement(b, dtype.getInt()));
}

TorchBinding resolveTorch(Builder &b, StringRef target, ArrayAttr actual, unsigned results) {
  auto *schema = torchSchema(target);
  bool control = target == "torch.ops.higher_order.cond" || target == "torch.ops.higher_order.while_loop";
  auto arity = exportPrimitives().getInteger(target);
  if (!schema && !arity)
    throw Error("unknown torch overload " + target.str());
  std::map<std::string, DictionaryAttr> arguments;
  for (auto [i, attr] : llvm::enumerate(actual)) {
    auto arg = dyn_cast<DictionaryAttr>(attr);
    auto key = arg ? arg.getAs<StringAttr>("name") : StringAttr();
    auto value = arg ? arg.getAs<DictionaryAttr>("arg") : DictionaryAttr();
    if (!key || !value || value.size() != 1)
      throw Error("malformed torch named argument");
    if (!arguments.emplace(schema ? key.str() : std::to_string(i), value).second)
      throw Error("duplicate torch argument " + key.str());
  }

  auto *inputs = schema ? schema->getArray("inputs") : nullptr;
  auto *outputs = schema ? schema->getArray("outputs") : nullptr;
  if (!schema) {
    unsigned count = *arity;
    if (actual.size() != count || (!control && results != 1))
      throw Error("wrong arity for " + target.str());
  } else if (outputs->size() != results &&
             (outputs->size() != 1 || !(*outputs)[0].getAsObject()->getString("type")->starts_with("List["))) {
    throw Error("wrong torch result count for " + target.str());
  }
  SmallVector<Attribute> params, refs;
  SmallVector<int64_t> aliases, updates, reads;
  for (unsigned i = 0, count = inputs ? inputs->size() : actual.size(); i < count; ++i) {
    auto *formal = inputs ? (*inputs)[i].getAsObject() : nullptr;
    std::string name = formal ? formal->getString("name")->str() : std::to_string(i);
    auto it = arguments.find(name);
    NamedAttrList param;
    param.set("name", b.getStringAttr(name));
    param.set("position", b.getI64IntegerAttr(i));
    if (formal)
      param.set("type", b.getStringAttr(*formal->getString("type")));
    unsigned start = refs.size();
    if (it == arguments.end()) {
      auto value = formal ? formal->getString("default") : std::nullopt;
      if (!value)
        throw Error(target.str() + " missing required argument " + name);
      param.set("default", b.getStringAttr(*value));
    } else {
      auto value = it->second;
      param.set("value", value);
      gatherReferences(value, refs);
      arguments.erase(it);
    }
    param.set("operands", b.getDenseI64ArrayAttr({int64_t(start), int64_t(refs.size() - start)}));
    params.push_back(param.getDictionary(b.getContext()));
    if (!formal || !formal->getObject("alias"))
      continue;
    auto *alias = formal->getObject("alias");
    bool write = *alias->getBoolean("write");
    for (unsigned operand = start; operand < refs.size(); ++operand) {
      if (write)
        reads.push_back(operand);
      for (unsigned j = 0; j < results; ++j) {
        if (!overlaps(*formal, *(*outputs)[std::min<size_t>(j, outputs->size() - 1)].getAsObject()))
          continue;
        aliases.append({int64_t(operand), int64_t(j)});
        if (write)
          updates.append({int64_t(operand), int64_t(j)});
      }
    }
  }
  if (!arguments.empty())
    throw Error("unknown argument " + arguments.begin()->first + " on " + target.str());
  auto effects = b.getDictionaryAttr({b.getNamedAttr("aliases", b.getDenseI64ArrayAttr(aliases)),
                                      b.getNamedAttr("reads", b.getDenseI64ArrayAttr(reads)),
                                      b.getNamedAttr("updates", b.getDenseI64ArrayAttr(updates))});
  return {b.getArrayAttr(params), b.getArrayAttr(refs), effects};
}

// Normalize the deprecated namespace at the semantic boundary. The original
// overload and its defaults are still available on the operation.
DictionaryAttr torchComposite(Builder &b, StringRef target, ArrayAttr parameters) {
  if (!target.consume_front("torch.ops.") ||
      (!target.consume_front("opentsp.") && !target.consume_front("porbeagle.")))
    return {};
  if (!target.consume_back(".default"))
    throw Error("unregistered serving overload");
  auto name = ("opentsp." + target).str();
  auto it = llvm::find_if(composites(), [&](const Composite &c) { return c.name == name; });
  if (it == composites().end())
    throw Error("unregistered serving operation " + name);
  NamedAttrList scalars;
  for (Attribute value : parameters) {
    auto binding = cast<DictionaryAttr>(value);
    auto arg = binding.getAs<DictionaryAttr>("value");
    if (!arg || arg.contains("as_tensor"))
      continue;
    auto key = binding.getAs<StringAttr>("name").getValue();
    auto attr = export_detail::variant(arg).getValue();
    if (key == "rd")
      key = "rotary";
    if (binding.getAs<StringAttr>("type").getValue() == "float")
      if (auto integer = dyn_cast<IntegerAttr>(attr))
        attr = b.getF64FloatAttr(integer.getInt());
    scalars.set(key, attr);
  }
  return b.getDictionaryAttr({b.getNamedAttr("attributes", scalars.getDictionary(b.getContext())),
                              b.getNamedAttr("name", b.getStringAttr(name)),
                              b.getNamedAttr("version", b.getI32IntegerAttr(it->version))});
}

LogicalResult TorchOp::verifyRegions() {
  Builder b(getContext());
  try {
    auto expected = resolveTorch(b, getTarget(), getArguments(), getNumResults());
    if (getBindings() != expected.parameters || getInputNames() != expected.references ||
        getNumOperands() != getInputNames().size())
      return emitOpError("incorrect torch argument bindings");
    checkParameters(expected.parameters, getOperands());
    auto tree = (*this)->getAttrOfType<ArrayAttr>("result_tree");
    if (!tree || b.getArrayAttr(export_detail::leaves(tree)) != getOutputNames())
      return emitOpError("incorrect torch result tree");
    if (getEffects() != expected.effects)
      return emitOpError("incorrect torch effect bindings");
    for (auto [name, value] : llvm::zip(getInputNames(), getOperands()))
      if (definitionName(value) != name)
        return emitOpError("torch operand binding differs from SSA definition");
    if (getOutputNames().size() != getNumResults() || getResultsInfo().size() != getNumResults())
      return emitOpError("incomplete torch result bindings");
    for (auto [type, record] : llvm::zip(getResultTypes(), getResultsInfo()))
      if (torchType(getContext(), dyn_cast<DictionaryAttr>(record)) != type)
        return emitOpError("torch result type differs from source binding");
    auto contract = torchComposite(b, getTarget(), expected.parameters);
    if ((*this)->getAttr("tsp_source.composite") != contract)
      return emitOpError("changed torch composite contract");
    if (contract)
      return verifyCompositeSignature(*this, contract.getAs<StringAttr>("name"), contract.getAs<IntegerAttr>("version"),
                                      contract.getAs<DictionaryAttr>("attributes"));
    if ((*this)->hasAttr("tsp_source.effects"))
      return emitOpError("unknown composite effects");
    bool cond = getTarget() == "torch.ops.higher_order.cond";
    bool loop = getTarget() == "torch.ops.higher_order.while_loop";
    if (cond || loop) {
      if (getNumRegions() != 2 || !getNumOperands())
        return emitOpError("torch control operation requires operands and two regions");
      auto parameter = [&](unsigned i) { return cast<DictionaryAttr>(getBindings()[i]); };
      for (unsigned i : {0u, 1u}) {
        auto graph = parameter(i + unsigned(cond)).getAs<DictionaryAttr>("value");
        if (!graph || !graph.getAs<DictionaryAttr>("as_graph"))
          return emitOpError("torch control region in incorrect argument slot");
      }
      auto predicate = [&](Type type) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        return type.isSignlessInteger(1) ||
               (tensor && tensor.getRank() == 0 && tensor.getElementType().isSignlessInteger(1));
      };
      if (cond && !predicate(getOperand(0).getType()))
        return emitOpError("torch cond predicate must be boolean");
      if (loop && parameter(2).getAs<DenseI64ArrayAttr>("operands")[1] != int64_t(getNumResults()))
        return emitOpError("torch loop carry count mismatch");
      auto actual = getOperands().drop_front(unsigned(cond));
      for (auto [i, region] : llvm::enumerate(getBodies())) {
        auto &block = region.front();
        if (block.getNumArguments() != actual.size() || block.empty() || !isa<TorchYieldOp>(block.back()))
          return emitOpError(loop ? "torch loop region argument count mismatch" : "torch cond region argument count mismatch");
        for (auto [arg, operand] : llvm::zip(block.getArguments(), actual))
          if (arg.getType() != operand.getType())
            return emitOpError(loop ? "torch loop region argument type mismatch" : "torch cond region argument type mismatch");
        auto yielded = block.back().getOperands();
        if (loop && i == 0) {
          if (yielded.size() != 1 || !predicate(yielded[0].getType()))
            return emitOpError("torch loop predicate must be a single boolean");
          continue;
        }
        if (yielded.size() != getNumResults())
          return emitOpError(loop ? "torch loop carry count mismatch" : "torch cond yield count mismatch");
        for (auto [j, type] : llvm::enumerate(getResultTypes()))
          if (type != yielded[j].getType() || (loop && type != actual[j].getType()))
            return emitOpError(loop ? "torch loop carry type mismatch" : "torch cond yield type mismatch");
      }
    } else if (getNumRegions()) {
      return emitOpError("unknown torch graph binding");
    }
  } catch (const std::exception &e) {
    return emitOpError() << "torch declaration: " << e.what();
  }
  return success();
}

LogicalResult TorchConstantOp::verify() {
  try {
    if (export_detail::constantType(getValue()) != getOutput().getType())
      return emitOpError("invalid torch constant type");
  } catch (const std::exception &e) {
    return emitOpError(e.what());
  }
  return success();
}

LogicalResult TorchYieldOp::verify() {
  if (getOutputNames().size() != getValues().size())
    return emitOpError("wrong torch yield arity");
  for (auto [name, value] : llvm::zip(getOutputNames(), getValues()))
    if (definitionName(value) != name)
      return emitOpError("torch yield binding differs from source definition");
  return success();
}
} // namespace tspc::source
