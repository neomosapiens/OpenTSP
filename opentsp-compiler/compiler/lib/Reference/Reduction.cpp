#include "Operators.h"
#include <cmath>
#include <limits>

using namespace mlir;
namespace tspc::reference {
namespace {
// Integer reductions wrap in their type. Real holds every operand exactly but not every sum or product.
uint64_t word(Real value) { return value < 0 ? -uint64_t(-value) : uint64_t(value); }

Real wrapped(uint64_t bits, IntegerType type) {
  unsigned width = type.getWidth();
  if (type.isUnsigned())
    return bits & llvm::maskTrailingOnes<uint64_t>(width);
  return llvm::SignExtend64(bits, width);
}
} // namespace

Tensor reduceLine(StringRef kind, const Tensor &x, int64_t dimension, bool flatten,
                  bool reverse, bool exclusive) {
  bool sum = kind == "CumSum", prefix = sum || kind == "CumProd";
  int64_t k = axis(dimension, x.shape.size());
  Tensor out(x.element, x.shape);
  if (out.count() == 0)
    return out;
  auto stride = elements(Dims(x.shape).drop_front(k + 1)), length = x.shape[k];
  if (!prefix && flatten) {
    length *= stride;
    stride = 1;
  }
  Tensor softTmp, softExps;
  if (kind == "Softmax" && length > 0) {
    softTmp = Tensor(x.element, {1});
    softExps = Tensor(x.element, {length});
  }
  for (int64_t row = 0; row < x.count() / length; ++row) {
    int64_t base = row / stride * stride * length + row % stride;
    if (prefix) {
      Real carry = sum ? 0 : 1;
      for (int64_t j = 0; j < length; ++j) {
        int64_t i = base + (reverse ? length - j - 1 : j) * stride;
        Real term = number(x, i), next = sum ? carry + term : carry * term;
        if (auto type = dyn_cast<IntegerType>(x.element))
          next = wrapped(sum ? word(carry) + word(term) : word(carry) * word(term), type);
        put(out, i, next);
        auto previous = carry;
        carry = number(out, i);
        if (exclusive)
          put(out, i, previous);
      }
      continue;
    }
    Real peak = number(x, base), total = 0;
    auto best = base;
    for (int64_t j = 1; j < length; ++j) {
      auto v = number(x, base + j * stride);
      if ((!std::isnan(peak) && std::isnan(v)) || v > peak) {
        peak = v;
        best = base + j * stride;
      }
    }
    if (kind == "Hardmax") {
      put(out, best, 1);
      continue;
    }
    if (kind == "Softmax") {
      auto roundVal = [&](Real val) -> Real {
        put(softTmp, 0, val);
        return number(softTmp, 0);
      };
      Real peakRounded = roundVal(peak), sumVal = 0;
      for (int64_t j = 0; j < length; ++j) {
        Real diff = roundVal(number(x, base + j * stride) - peakRounded);
        put(softExps, j, std::exp(diff));
        sumVal += number(softExps, j);
        if (x.element.isBF16())
          sumVal = roundVal(sumVal);
      }
      Real totalRounded = roundVal(sumVal);
      for (int64_t j = 0; j < length; ++j)
        put(out, base + j * stride, number(softExps, j) / totalRounded);
      continue;
    }
    for (int64_t j = 0; j < length; ++j)
      total += std::exp(number(x, base + j * stride) - peak);
    for (int64_t j = 0; j < length; ++j) {
      auto i = base + j * stride;
      auto centered = number(x, i) - peak;
      put(out, i, centered - std::log(total));
    }
  }
  return out;
}

Tensor reduction(Call call) {
  auto &x = call.inputs[0];
  if (call.name == "CumSum" || call.name == "CumProd" || call.name == "Softmax" ||
      call.name == "LogSoftmax" || call.name == "Hardmax")
    return reduceLine(call.name, x,
                      call.name.starts_with("Cum") ? int64_t(number(call.inputs[1], 0)) :
                      call.integer("axis", call.op.revision < 13 ? 1 : -1),
                      call.op.revision < 13, call.integer("reverse"), call.integer("exclusive"));
  auto axes = call.name.starts_with("Arg") ? Extents{call.integer("axis")} :
              call.slot(1) ? indices(*call.slot(1)) : call.array("axes");
  if (axes.empty() && !call.integer("noop_with_empty_axes"))
    axes = sequence(x.shape.size());
  return reduceAxes(call.name, x, call.element, axes, call.integer("keepdims", 1),
                    call.integer("select_last_index"));
}

Tensor reduceAxes(StringRef kind, const Tensor &x, Type element, Dims axes, bool keep, bool last) {
  bool arg = kind.starts_with("Arg"), maximum = kind.ends_with("Max"), minimum = kind.ends_with("Min");
  bool product = kind == "ReduceProd", lse = kind == "ReduceLogSumExp";
  bool square = kind == "ReduceL2" || kind == "ReduceSumSquare";
  auto integer = dyn_cast<IntegerType>(x.element);
  if (integer && integer.getWidth() == 1)
    integer = {};
  SmallVector<bool> fold(x.shape.size());
  for (auto d : axes) {
    auto k = axis(d, x.shape.size());
    if (fold[k])
      throw Error("duplicate reduction axis");
    fold[k] = true;
  }
  Extents shape, reduced;
  for (auto [k, n] : llvm::enumerate(x.shape)) {
    if (!fold[k])
      shape.push_back(n);
    else {
      if (keep)
        shape.push_back(1);
      reduced.push_back(n);
    }
  }
  Tensor out(element, shape);
  int64_t width = elements(reduced);
  for (int64_t i = 0; i < out.count(); ++i) {
    Real acc = maximum ? -std::numeric_limits<Real>::infinity() :
               minimum ? std::numeric_limits<Real>::infinity() : product ? 1 : 0;
    Real peak = -std::numeric_limits<Real>::infinity();
    if ((maximum || minimum) && !width && isa<IntegerType>(x.element)) {
      auto type = cast<IntegerType>(x.element);
      bool uns = type.isUnsigned() || type.getWidth() == 1;
      Real limit = std::ldexp(Real(1), type.getWidth() - int(!uns));
      acc = maximum ? (uns ? 0 : -limit) : limit - 1;
    }
    int64_t pick = 0;
    uint64_t bits = product;
    SmallVector<double> terms;
    auto p = positions(shape, i);
    Extents origin(x.shape.size());
    for (size_t k = 0, j = 0; k < x.shape.size(); ++k) {
      if (!fold[k])
        origin[k] = p[j++];
      else if (shape.size() == x.shape.size())
        ++j;
    }
    for (int64_t j = 0; j < width; ++j) {
      auto q = positions(reduced, j);
      for (size_t k = 0, s = 0; k < x.shape.size(); ++k)
        if (fold[k])
          origin[k] = q[s++];
      Real next = number(x, offset(x.shape, origin));
      if (integer && lse)
        terms.push_back(double(next));
      else if (integer && !maximum && !minimum)
        bits = product ? bits * word(next) : bits + (square ? word(next) * word(next)
               : word(kind == "ReduceL1" ? std::abs(next) : next));
      else if (product)
        acc *= next;
      else if (square)
        acc += next * next;
      else if (kind == "ReduceL1")
        acc += std::abs(next);
      else if (lse) {
        if (next > peak) {
          acc *= std::exp(peak - next);
          peak = next;
        }
        acc += next == peak ? 1 : std::exp(next - peak);
      } else if (!maximum && !minimum)
        acc += next;
      else if ((maximum ? next > acc : next < acc) || (last && next == acc) ||
               (std::isnan(next) && (last || !std::isnan(acc)))) {
        acc = next;
        pick = j;
      }
    }
    if (integer && lse) {
      double top = -std::numeric_limits<double>::infinity(), mass = 0;
      for (double term : terms)
        top = std::max(top, term);
      for (double term : terms)
        mass += std::exp(term - top);
      put(out, i, top + std::log(mass));
      continue;
    }
    if (integer && !maximum && !minimum) {
      // A mean divides the 64-bit sum. The root and the logarithm use binary64, as the function bodies do.
      acc = kind == "ReduceMean" ? (integer.isUnsigned() ? Real(bits) : Real(int64_t(bits))) : wrapped(bits, integer);
      if (kind == "ReduceL2")
        acc = std::sqrt(double(acc));
      if (kind == "ReduceLogSum")
        acc = std::log(double(acc));
      put(out, i, kind == "ReduceMean" ? acc / width : acc);
      continue;
    }
    if (kind == "ReduceMean")
      acc /= width;
    if (kind == "ReduceL2")
      acc = std::sqrt(acc);
    if (kind == "ReduceLogSum" || lse)
      acc = std::log(acc) + (lse ? peak : 0);
    if (arg && !width)
      throw Error("empty selection");
    put(out, i, arg ? pick : acc);
  }
  return out;
}
} // namespace tspc::reference
