// Evaluate the live scalar SSA graph. Materialize each step at its own
// declared precision even when a later instruction could fuse it away.
#include "Operators.h"
#include <cmath>
#include <limits>
#include "tspc/Kernel/KernelOps.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
namespace tspc::reference {
namespace {
Real scalar(StringRef code, DictionaryAttr params, Real x, Real y, Type input) {
  auto scalar = [&](StringRef key, Real fallback) -> Real {
    auto value = params.getAs<FloatAttr>(key);
    return value ? value.getValueAsDouble() : fallback;
  };
  auto integer = [&](StringRef key, int64_t fallback) {
    auto value = params.getAs<IntegerAttr>(key);
    return value ? value.getInt() : fallback;
  };
  if (code == "div_count") return x / integer("count", 1);
  if (code == "acos") return std::acos(x);
  if (code == "acosh") return std::acosh(x);
  if (code == "asin") return std::asin(x);
  if (code == "asinh") return std::asinh(x);
  if (code == "atan") return std::atan(x);
  if (code == "atanh") return std::atanh(x);
  if (code == "cosh") return std::cosh(x);
  if (code == "sinh") return std::sinh(x);
  if (code == "tan") return std::tan(x);
  if (code == "floor") return std::floor(x);
  if (code == "round") return std::nearbyint(x);
  if (code == "sign") return std::isnan(x) ? x : (x > 0) - (x < 0);
  if (code == "softplus") return std::max(x, Real(0)) + std::log1p(std::exp(-std::abs(x)));
  if (code == "mod") {
    Real r = std::fmod(x, y);
    if (integer("fmod", 0)) return r;
    if (!r) return std::copysign(Real(0), y);
    return (r < 0) != (y < 0) ? r + y : r;
  }
  if (code == "prelu") return x < 0 ? x * y : x;
  if (code == "not") return !x;
  if (code == "and") return x && y;
  if (code == "or") return x || y;
  if (code == "xor") return bool(x) != bool(y);
  if (code.starts_with("bit")) {
    auto bits = [](Real v) { return v < 0 ? uint64_t(int64_t(v)) : uint64_t(v); };
    uint64_t a = bits(x), b = bits(y);
    if (code == "bitwisenot") return ~a;
    if (code == "bitwiseand") return a & b;
    if (code == "bitwiseor") return a | b;
    if (code == "bitwisexor") return a ^ b;
    if (code == "bitshift") {
      auto dirAttr = params ? params.getAs<StringAttr>("direction") : StringAttr();
      bool left = dirAttr && dirAttr.getValue() == "LEFT";
      if (b >= input.getIntOrFloatBitWidth()) return !left && x < 0 ? -1 : 0;
      if (left) return a << b;
      if (x < 0) return int64_t(x) >> b;
      return a >> b;
    }
  }
  if (code == "isnan") return std::isnan(x);
  if (code == "isinf") return std::isinf(x) && integer(x < 0 ? "detect_negative" : "detect_positive", 1);
  if (code == "elu") return x < 0 ? scalar("alpha", 1) * std::expm1(x) : x;
  if (code == "celu") {
    auto a = scalar("alpha", 1);
    return x < 0 ? a * std::expm1(x / a) : x;
  }
  if (code == "hardsigmoid")
    return std::clamp(scalar("alpha", .2f) * x + scalar("beta", .5f), Real(0), Real(1));
  if (code == "gelu") {
    auto approxAttr = params ? params.getAs<StringAttr>("approximate") : StringAttr();
    Real gate = (approxAttr && approxAttr.getValue() == "tanh") ?
                std::tanh(std::sqrt(2 / std::acos(Real(-1))) * (x + .044715L * x * x * x)) :
                std::erf(x / std::sqrt(Real(2)));
    return x * (1 + gate) / 2;
  }
  if (code == "leakyrelu") return x < 0 ? scalar("alpha", .01f) * x : x;
  if (code == "selu")
    return scalar("gamma", 1.05070099f) * (x < 0 ? scalar("alpha", 1.67326319f) * std::expm1(x) : x);
  if (code == "shrink") {
    auto limit = scalar("lambd", .5f), bias = scalar("bias", 0);
    return x < -limit ? x + bias : x > limit ? x - bias : 0;
  }
  if (code == "thresholdedrelu") return x > scalar("alpha", 1) ? x : 0;
  if (code == "clip") {
    auto loAttr = params.getAs<FloatAttr>("min");
    auto hiAttr = params.getAs<FloatAttr>("max");
    if (std::isnan(x) || (loAttr && std::isnan(loAttr.getValueAsDouble())) ||
        (hiAttr && std::isnan(hiAttr.getValueAsDouble())))
      return std::numeric_limits<Real>::quiet_NaN();
    if (loAttr) {
      Real lo = loAttr.getValueAsDouble();
      if (lo > x || (lo == x && std::signbit(x) && !std::signbit(lo)))
        x = lo;
    }
    if (hiAttr) {
      Real hi = hiAttr.getValueAsDouble();
      if (hi < x || (hi == x && !std::signbit(x) && std::signbit(hi)))
        x = hi;
    }
    return x;
  }
  throw Error("unsupported structured scalar " + code.str());
}

uint64_t wordAt(const Tensor &x, int64_t i) {
  Real value = number(x, i);
  return value < 0 ? uint64_t(int64_t(value)) : uint64_t(value);
}

// x + offset, truncated toward zero, in two's complement. The sum can need more digits than Real has.
uint64_t shifted(Real x, uint64_t bits, Real offset) {
  if (!std::isfinite(offset))
    throw Error("integer shrink needs a finite bias");
  Real whole = std::floor(offset), magnitude = std::fmod(std::abs(whole), std::ldexp(Real(1), 64));
  uint64_t sum = bits + (whole < 0 ? -uint64_t(magnitude) : uint64_t(magnitude));
  return sum + (offset != whole && x < -whole);
}

Tensor evaluate(StringRef code, Type element, Args args, DictionaryAttr params) {
  if (code == "cast") {
    if (args[0].strings || isa<source::StringType>(element))
      return textCast(args[0], element);
    Tensor out(element, args[0].shape);
    auto saturation = params.getAs<IntegerAttr>("saturate");
    auto rounding = params.getAs<StringAttr>("round_mode");
    for (int64_t i = 0; i < out.count(); ++i)
      convert(out, i, number(args[0], i), !saturation || saturation.getInt(),
              rounding ? rounding.getValue() : "up");
    return out;
  }
  if (code == "copy")
    return args[0];
  if (code == "one") {
    Tensor out(element, {});
    put(out, 0, 1);
    return out;
  }
  if (code == "select") {
    Tensor out(element, broadcast(args));
    for (int64_t i = 0; i < out.count(); ++i) {
      auto at = [&](const Tensor &x) { return broadcastOffset(x, out.shape, i); };
      auto &choice = args[args[0].read<uint8_t>(at(args[0])) ? 1 : 2];
      out.copyFrom(i, choice, at(choice), 1);
    }
    return out;
  }
  StringRef name = llvm::StringSwitch<StringRef>(code)
                       .Case("abs", "Abs").Case("add", "Add").Case("sub", "Sub")
                       .Case("mul", "Mul").Case("div", "Div").Case("lt", "Less")
                       .Case("neg", "Neg").Case("eq", "Equal")
                       .Case("gt", "Greater").Case("ge", "GreaterOrEqual").Case("le", "LessOrEqual")
                       .Case("exp", "Exp").Case("log", "Log").Case("sqrt", "Sqrt")
                       .Case("sin", "Sin").Case("cos", "Cos").Case("tanh", "Tanh")
                       .Case("sigmoid", "Sigmoid").Case("erf", "Erf").Case("pow", "Pow")
                       .Case("max", "Max").Case("min", "Min").Case("ceil", "Ceil")
                       .Case("relu", "Relu").Default("");
  if (!name.empty())
    return elementwise(name, args, element);
  Tensor result(element, broadcast(args));
  for (int64_t i = 0; i < result.count(); ++i) {
    auto read = [&](const Tensor &t) { return number(t, broadcastOffset(t, result.shape, i)); };
    if (isa<IntegerType>(element) && (code == "prelu" || code == "shrink")) {
      auto word = [&](const Tensor &t) { return wordAt(t, broadcastOffset(t, result.shape, i)); };
      Real x = read(args[0]);
      uint64_t bits = word(args[0]);
      if (code == "prelu") {
        putWord(result, i, x < 0 ? bits * word(args[1]) : bits);
        continue;
      }
      auto real = [&](StringRef key, Real fallback) {
        auto value = params.getAs<FloatAttr>(key);
        return value ? Real(value.getValueAsDouble()) : fallback;
      };
      Real limit = real("lambd", .5L), bias = real("bias", 0);
      putWord(result, i, x < -limit ? shifted(x, bits, bias) : x > limit ? shifted(x, bits, -bias) : 0);
      continue;
    }
    put(result, i, scalar(code, params, read(args[0]), args.size() > 1 ? read(args[1]) : 0, args[0].element));
  }
  return result;
}

bool contiguousAdd(const ir::Permit &, Type element, Args args, Tensor &out) {
  if (!element.isF32() || args.size() != 2 || args[0].shape != args[1].shape ||
      llvm::any_of(args, [](const Tensor &t) { return t.addresses || !t.data; }))
    return false;
  out = Tensor(element, args[0].shape);
  for (int64_t i = 0; i < out.count(); ++i)
    out.write<float>(i, args[0].read<float>(i) + args[1].read<float>(i));
  return true;
}

bool contiguousRelu(const ir::Permit &, Type element, Args args, Tensor &out) {
  if (!element.isF32() || args.size() != 1 || args[0].addresses || !args[0].data)
    return false;
  out = Tensor(element, args[0].shape);
  for (int64_t i = 0; i < out.count(); ++i) {
    float v = args[0].read<float>(i);
    out.write<float>(i, std::isnan(v) ? v : (v <= 0.0f ? 0.0f : v));
  }
  return true;
}

} // namespace

// The low bits of an integer.
void putWord(Tensor &x, int64_t i, uint64_t value) {
  switch (x.width()) {
  case 1: return x.write<uint8_t>(i, value);
  case 2: return x.write<uint16_t>(i, value);
  case 4: return x.write<uint32_t>(i, value);
  default: return x.write<uint64_t>(i, value);
  }
}

// The older operators place the second operand at a stated axis of the first one.
Results aligned(Args args, DictionaryAttr params) {
  Results out(args);
  auto enabled = params.getAs<IntegerAttr>("broadcast");
  auto axis = params.getAs<IntegerAttr>("axis");
  if (enabled && enabled.getInt() && axis && out.size() == 2) {
    int64_t tail = int64_t(out[0].shape.size()) - axis.getInt() - int64_t(out[1].shape.size());
    if (axis.getInt() < 0 || tail < 0)
      throw Error("invalid broadcast axis");
    out[1].shape.append(tail, 1);
  }
  return out;
}

// A source operator whose result is a scalar function of each element. Composites round after each step of
// their published function body.
std::optional<Tensor> scalarOperator(Call call) {
  auto params = call.op.params;
  Results args = aligned(call.inputs, params);
  auto step = [&](StringRef code, Args terms) { return evaluate(code, call.element, terms, params); };
  auto with = [&](StringRef key, Attribute value) {
    NamedAttrList list(params);
    list.set(key, value);
    params = list.getDictionary(params.getContext());
  };
  Builder b(params.getContext());
  if (call.name == "Mish")
    return step("mul", {args[0], step("tanh", {step("softplus", {args[0]})})});
  if (call.name == "Softsign")
    return step("div", {args[0], step("add", {step("one", {}), step("abs", {args[0]})})});
  if (call.name == "HardSwish") {
    with("alpha", b.getF32FloatAttr(1.f / 6));
    with("beta", b.getF32FloatAttr(.5f));
    return step("mul", {args[0], step("hardsigmoid", {args[0]})});
  }
  if (call.name == "Mean") {
    Tensor sum = args[0];
    for (auto &arg : ArrayRef(args).drop_front())
      sum = step("add", {sum, arg});
    with("count", b.getI64IntegerAttr(args.size()));
    return args.size() > 1 ? step("div_count", {sum}) : sum;
  }
  std::string code = call.name.lower();
  static const llvm::StringSet<> known{
      "acos", "acosh", "asin", "asinh", "atan", "atanh", "cosh", "sinh", "tan", "floor", "round", "sign",
      "softplus", "mod", "prelu", "not", "and", "or", "xor", "bitwisenot", "bitwiseand", "bitwiseor",
      "bitwisexor", "bitshift", "isnan", "isinf", "elu", "celu", "hardsigmoid", "gelu", "leakyrelu", "selu",
      "shrink", "thresholdedrelu"};
  if (known.contains(code))
    return step(code, args);
  return std::nullopt;
}

Tensor Evaluator::map(Operation *op, Args inputs) {
  auto program = cast<kernel::MapOp>(op).getProgram();
  if (!program)
    throw Error("missing program on tsp_struct.map");
  auto params = program.getAs<DictionaryAttr>("parameters");
  auto stepsAttr = program.getAs<ArrayAttr>("steps");
  auto resultAttr = program.getAs<IntegerAttr>("result");
  if (!params || !stepsAttr || stepsAttr.empty() || !resultAttr)
    throw Error("malformed program fields on tsp_struct.map");
  Results terms = aligned(inputs, params);
  for (auto [n, attr] : llvm::enumerate(stepsAttr)) {
    auto step = dyn_cast<DictionaryAttr>(attr);
    if (!step)
      throw Error("malformed step entry on tsp_struct.map");
    auto codeAttr = step.getAs<StringAttr>("opcode");
    auto typeAttr = step.getAs<TypeAttr>("type");
    auto argsAttr = step.getAs<DenseI64ArrayAttr>("args");
    if (!codeAttr || codeAttr.getValue().empty() || !typeAttr || !argsAttr)
      throw Error("missing or malformed opcode/type/args on tsp_struct.map step");
    auto code = codeAttr.getValue();
    auto element = typeAttr.getValue();
    Results args;
    for (auto ref : argsAttr.asArrayRef()) {
      if (ref < 0 || size_t(ref) >= terms.size())
        throw Error("out-of-bounds step arg reference on tsp_struct.map");
      args.push_back(terms[ref]);
    }
    const char *providerName = code == "add" ? "contiguous-add" :
                               code == "relu" ? "contiguous-relu" : nullptr;
    Tensor value;
    bool applied = false;
    bool attempted = providerName && (policy.selected() || fault == "optional:" + std::to_string(n));
    if (attempted) {
      auto result = policy.request([&](const ir::Permit &permit) {
        return code == "add" ? contiguousAdd(permit, element, args, value)
                             : contiguousRelu(permit, element, args, value);
      });
      if (result == ir::Attempt::Disabled)
        throw Error(std::string("disabled provider ") + providerName + " at step " + std::to_string(n));
      applied = result == ir::Attempt::Applied;
    }
    if (!applied)
      value = evaluate(code, element, args, params);
    dispatch.push_back(json::Object{{"node", index.nodes.at(op)}, {"step", int64_t(n)},
                                    {"opcode", code}, {"result", value.encode()}, {"optional", attempted},
                                    {"provider", applied ? providerName : "mandatory"}});
    terms.push_back(std::move(value));
  }
  int64_t resultIdx = resultAttr.getInt();
  if (resultIdx < 0 || size_t(resultIdx) >= terms.size())
    throw Error("out-of-bounds result reference on tsp_struct.map");
  return terms[resultIdx];
}
} // namespace tspc::reference
