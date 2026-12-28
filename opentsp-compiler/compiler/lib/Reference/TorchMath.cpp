// Execute the typed iteration over actual operands. Scalar schema arguments
// and tensor operands share the same broadcast and contraction primitives.
#include "TorchArguments.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor scaled(Type type, const Tensor &a, Real alpha, const Tensor &b, Real beta) {
  Tensor result(type, broadcast({a, b}));
  for (int64_t i = 0; i < result.count(); ++i) {
    Real x = alpha == 0 ? 0 : alpha * number(a, broadcastOffset(a, result.shape, i));
    Real y = beta == 0 ? 0 : beta * number(b, broadcastOffset(b, result.shape, i));
    put(result, i, x + y);
  }
  return result;
}

Tensor clamp(TorchArguments args, StringRef kind, Type element) {
  auto &x = args.inputs.front();
  auto low = kind == "clamp_max" ? std::nullopt : args.numberAt(1);
  auto high = kind == "clamp_min" ? std::nullopt : args.numberAt(kind == "clamp_max" ? 1 : 2);
  Tensor out(element, x.shape);
  for (int64_t i = 0; i < x.count(); ++i) {
    Real v = number(x, i);
    if (low) v = std::max(v, *low);
    if (high) v = std::min(v, *high);
    put(out, i, v);
  }
  return out;
}

// PyTorch divides floating-point values in their own type, and the narrow types in binary32.
template <typename T> Real roundedFloat(T a, T b, bool down) {
  T quotient = a / b;
  if (!down)
    return std::trunc(quotient);
  if (b == 0)
    return quotient;
  T rest = std::fmod(a, b), exact = (a - rest) / b;
  if (rest != 0 && (b < 0) != (rest < 0))
    exact -= 1;
  if (exact == 0)
    return std::copysign(T(0), quotient);
  T result = std::floor(exact);
  return exact - result > T(.5) ? result + 1 : result;
}

Tensor roundedDivide(const Tensor &a, const Tensor &b, Type element, bool down) {
  Tensor out(element, broadcast({a, b}));
  for (int64_t i = 0; i < out.count(); ++i) {
    Real x = number(a, broadcastOffset(a, out.shape, i)), y = number(b, broadcastOffset(b, out.shape, i));
    if (isa<FloatType>(element)) {
      put(out, i, element.isF64() ? roundedFloat<double>(x, y, down) : roundedFloat<float>(x, y, down));
      continue;
    }
    if (y == 0)
      throw Error("integer division by zero");
    Real rest = std::fmod(x, y);
    put(out, i, (x - rest) / y - (down && rest != 0 && (rest < 0) != (y < 0)));
  }
  return out;
}

Tensor choose(TorchArguments args, Type element) {
  auto &mask = args.inputs.front();
  auto a = args.operand(1, element), b = args.operand(2, element);
  Tensor out(element, broadcast({mask, a, b}));
  for (int64_t i = 0; i < out.count(); ++i) {
    auto &value = number(mask, broadcastOffset(mask, out.shape, i)) ? a : b;
    auto pos = broadcastOffset(value, out.shape, i);
    if (element == value.element) out.copyFrom(i, value, pos, 1);
    else put(out, i, number(value, pos));
  }
  return out;
}
} // namespace

Tensor torchMath(StringRef name, Type element, TorchArguments args) {
  // The first operand can be a number, as in pow(2, x).
  bool leading = args.operands(0).empty();
  const Tensor literal = leading ? args.operand(0, element.isInteger(1) ? args.inputs.front().element : element) : Tensor(element, {});
  const Tensor &x = leading ? literal : args.inputs.front();
  if (name == "linear") {
    auto product = matmul({args.inputs[0], permuted(args.inputs[1], {1, 0})}, element, true);
    return args.inputs.size() < 3 ? product : scaled(element, product, 1, args.inputs[2], 1);
  }
  if (name == "matmul" || name == "mm" || name == "bmm")
    return matmul(args.inputs, element, true);
  if (name == "addmm") {
    auto product = matmul({args.inputs[1], args.inputs[2]}, element, true);
    return scaled(element, x, args.scalar(3, 1), product, args.scalar(4, 1));
  }
  if (name == "_softmax" || name == "_log_softmax") {
    auto op = name == "_softmax" ? "Softmax" : "LogSoftmax";
    return reduceLine(op, x, args.integer(1));
  }
  if (name == "mean" || name == "sum" || name == "amax") {
    auto dims = args.list(1);
    if (dims.empty()) dims = sequence(x.shape.size());
    bool keep = args.integer(2);
    StringRef op = name == "mean" ? "ReduceMean" : name == "sum" ? "ReduceSum" : "ReduceMax";
    auto out = reduceAxes(op, x, element, dims, keep);
    if (name == "mean" && element.isBF16()) {
      // Match PyTorch 2.13 CPU empty bf16 mean (0xFFFF for rank>=1, 0x7FC0 for 0-D scalar).
      SmallVector<bool> fold(x.shape.size());
      for (auto d : dims)
        fold[axis(d, x.shape.size())] = true;
      bool emptyRed = false;
      for (auto [k, n] : llvm::enumerate(x.shape))
        if (fold[k] && n == 0)
          emptyRed = true;
      if (emptyRed) {
        uint16_t bits = out.shape.empty() ? uint16_t(0x7FC0) : uint16_t(0xFFFF);
        for (int64_t i = 0; i < out.count(); ++i)
          out.write<uint16_t>(i, bits);
      }
    }
    return out;
  }
  if (name == "where") return choose(args, element);
  if (name == "copy" || name == "fill" || name == "zero") {
    auto source = name == "zero" ? Tensor(element, {}) : args.operand(1, element);
    if (name == "zero") put(source, 0, 0);
    Tensor out(element, x.shape);
    if (broadcast({x, source}) != x.shape) throw Error("source does not broadcast to its destination");
    for (int64_t i = 0; i < out.count(); ++i) {
      auto at = broadcastOffset(source, out.shape, i);
      if (element == source.element) out.copyFrom(i, source, at, 1);
      else convert(out, i, number(source, at), true);
    }
    return out;
  }
  if (name.starts_with("clamp")) return clamp(args, name, element);
  if (name == "rsqrt" || name == "logical_not" || name == "bitwise_not" || name == "_to_copy") {
    Tensor out(element, x.shape);
    for (int64_t i = 0; i < x.count(); ++i) {
      Real v = number(x, i);
      if (name == "rsqrt") put(out, i, 1 / std::sqrt(v));
      else if (name == "_to_copy") convert(out, i, v, true);
      else if (name == "logical_not" || x.element.isInteger(1)) put(out, i, !v);
      else put(out, i, -1 - v);
    }
    return out;
  }
  auto unary = llvm::StringSwitch<StringRef>(name)
                   .Case("neg", "Neg").Case("abs", "Abs").Case("exp", "Exp")
                   .Case("log", "Log").Case("reciprocal", "Reciprocal")
                   .Case("relu", "Relu").Case("sigmoid", "Sigmoid")
                   .Case("sqrt", "Sqrt").Case("tanh", "Tanh").Default("");
  if (!unary.empty()) return elementwise(unary, {x}, element);
  if (name == "add" || name == "sub") {
    Real alpha = args.scalar(2, 1);
    if (alpha != 1) {
      Tensor factor(element, {});
      put(factor, 0, alpha);
      return elementwise(name == "add" ? "Add" : "Sub",
                         {x, elementwise("Mul", {args.operand(1, element), factor}, element)}, element);
    }
    return scaled(element, x, 1, args.operand(1, element), name == "add" ? alpha : -alpha);
  }
  auto binary = llvm::StringSwitch<StringRef>(name)
                    .Case("mul", "Mul").Case("div", "Div").Case("pow", "Pow")
                    .Cases({"eq", "ne"}, "Equal")
                    .Case("ge", "GreaterOrEqual").Case("gt", "Greater")
                    .Case("le", "LessOrEqual").Case("lt", "Less")
                    .Case("minimum", "Min").Case("maximum", "Max").Default("");
  if (binary.empty()) throw Error("unhandled tensor iteration " + name.str());
  auto other = args.operand(1, element.isInteger(1) ? x.element : element);
  if (auto mode = args.value(2); name == "div" && mode && mode.getAs<StringAttr>("as_string"))
    return roundedDivide(x, other, element, mode.getAs<StringAttr>("as_string").getValue() == "floor");
  Tensor out = elementwise(binary, {x, other}, element);
  if (name == "ne")
    for (int64_t i = 0; i < out.count(); ++i)
      out.write<uint8_t>(i, !out.read<uint8_t>(i));
  return out;
}
} // namespace tspc::reference
