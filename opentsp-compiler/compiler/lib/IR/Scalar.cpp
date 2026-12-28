// Typed scalar DAG construction. Every operand reference identifies an input
// position or a preceding instruction. No result is dispatched by model name.
#include "KernelBuilder.h"
#include "tspc/Source/Parameters.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringSwitch.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
struct Scalar {
  OpBuilder &b;
  int64_t arity;
  Type type;
  SmallVector<Attribute> steps;

  int64_t emit(StringRef name, ArrayRef<int64_t> inputs) {
    steps.push_back(b.getDictionaryAttr({
        b.getNamedAttr("args", b.getDenseI64ArrayAttr(inputs)),
        b.getNamedAttr("opcode", b.getStringAttr(name)),
        b.getNamedAttr("type", TypeAttr::get(type))}));
    return arity + steps.size() - 1;
  }

  void fold(StringRef opcode) {
    if (arity == 1) {
      emit("copy", {0});
      return;
    }
    int64_t acc = 0;
    for (int64_t i = 1; i < arity; ++i)
      acc = emit(opcode, {acc, i});
  }

  LogicalResult expand(source::OnnxOp call) {
    StringRef kind = call.getKind();
    if (kind == "Clip" && call.getSince() >= 11) {
      auto slots = call->getAttrOfType<DictionaryAttr>("tsp.slots").getAs<DenseI64ArrayAttr>("inputs");
      int64_t value = 0;
      if (slots.size() > 1 && slots[1] >= 0)
        value = emit("max", {value, slots[1]});
      if (slots.size() > 2 && slots[2] >= 0)
        value = emit("min", {value, slots[2]});
      if (value == 0)
        emit("copy", {value});
    } else if (kind == "Max" || kind == "Min" || kind == "Sum" || kind == "Mean") {
      fold(kind == "Max" ? "max" : kind == "Min" ? "min" : "add");
      if (kind == "Mean" && arity > 1)
        emit("div_count", {2 * arity - 2});
    } else if (kind == "Mish") {
      auto soft = emit("softplus", {0});
      auto activation = emit("tanh", {soft});
      emit("mul", {0, activation});
    } else if (kind == "Reciprocal") {
      auto one = emit("one", {});
      emit("div", {one, 0});
    } else if (kind == "Softsign") {
      auto magnitude = emit("abs", {0});
      auto one = emit("one", {});
      auto divisor = emit("add", {one, magnitude});
      emit("div", {0, divisor});
    } else if (kind == "HardSwish") {
      auto gate = emit("hardsigmoid", {0});
      emit("mul", {0, gate});
    } else if (kind == "Cast" || kind == "CastLike") {
      // The like argument determines only the scalar type. Its dimensions
      // never participate in a broadcast with the value.
      emit("cast", {0});
    } else {
      auto op = llvm::StringSwitch<StringRef>(kind)
                    .Case("Identity", "copy").Case("Equal", "eq")
                    .Case("Greater", "gt").Case("GreaterOrEqual", "ge")
                    .Case("Less", "lt").Case("LessOrEqual", "le")
                    .Case("Where", "select").Default("");
      std::string label = op.empty() ? kind.lower() : op.str();
      if (!scalarArity(label))
        return call.emitOpError("no structured reference strategy for ") << kind;
      SmallVector<int64_t> args(arity);
      std::iota(args.begin(), args.end(), 0);
      emit(label, args);
    }
    return success();
  }
};
} // namespace

std::optional<unsigned> scalarArity(StringRef name) {
  return llvm::StringSwitch<std::optional<unsigned>>(name)
      .Case("one", 0u)
      .Cases({"copy", "cast", "div_count", "abs", "acos", "acosh", "asin", "asinh", "atan",
              "atanh", "ceil", "cos", "cosh", "erf", "exp", "floor", "log", "neg", "relu",
              "round", "sign", "sigmoid", "sin", "sinh", "softplus", "sqrt", "tan", "tanh",
              "bitwisenot", "not", "isnan", "isinf", "elu", "celu", "hardsigmoid", "gelu",
              "leakyrelu", "selu", "shrink", "thresholdedrelu", "clip"}, 1u)
      .Cases({"add", "sub", "mul", "div", "mod", "pow", "prelu", "max", "min", "eq", "lt",
              "le", "gt", "ge", "bitwiseand", "bitwiseor", "bitwisexor", "bitshift", "and", "or", "xor"}, 2u)
      .Case("select", 3u)
      .Default(std::nullopt);
}

FailureOr<Operation *> scalarMap(OpBuilder &b, source::OnnxOp call) {
  if (call.getNumResults() != 1 || call.getNumRegions() || !isa<TensorType>(call.getResult(0).getType()))
    return call.emitOpError("no structured reference strategy for ") << call.getKind();
  auto output = call.getResult(0);
  Scalar emitter{b, int64_t(call.getNumOperands()), getElementTypeOrSelf(output), {}};
  if (failed(emitter.expand(call)))
    return failure();
  auto params = source::resolvedParameters(call);
  if (failed(params))
    return failure();
  NamedAttrList options(*params);
  if (call.getKind() == "HardSwish") {
    options.set("alpha", b.getF32FloatAttr(1.0f / 6.0f));
    options.set("beta", b.getF32FloatAttr(0.5f));
  }
  if (call.getKind() == "Mean")
    options.set("count", b.getI64IntegerAttr(emitter.arity));
  // Preserve the projection even when constant propagation has made two
  // operands the same shape. Runtime invocations can differ.
  StringRef projection = "trailing";
  if (auto enabled = dyn_cast_if_present<IntegerAttr>(options.get("broadcast")))
    projection = enabled.getInt() ? "axis" : "equal";
  if (call.getKind() == "CastLike")
    projection = "value-only";
  if (call.getKind() == "PRelu")
    projection = "unidirectional";
  auto program = b.getDictionaryAttr({
      b.getNamedAttr("projection", b.getStringAttr(projection)),
      b.getNamedAttr("revision", b.getI64IntegerAttr(call.getSince())),
      b.getNamedAttr("domain", b.getStringAttr("broadcast")),
      b.getNamedAttr("guard", b.getStringAttr("all")),
      b.getNamedAttr("parameters", options.getDictionary(b.getContext())),
      b.getNamedAttr("steps", b.getArrayAttr(emitter.steps)),
      b.getNamedAttr("result", b.getI64IntegerAttr(emitter.arity + emitter.steps.size() - 1))});
  return kernel::MapOp::create(b, call.getLoc(), output.getType(), call.getOperands(), program).getOperation();
}
} // namespace tspc::ir
