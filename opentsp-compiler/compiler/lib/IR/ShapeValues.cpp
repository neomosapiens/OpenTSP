// Integral shape payloads and the shape of a tensor are separate lattices.
#include "SemanticAnalysis.h"
#include "SliceDomain.h"
#include "mlir/IR/TypeUtilities.h"
#include <numeric>
#include "tspc/Source/Import.h"
#include "tspc/Source/Inference.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DynamicAPInt.h"

using namespace mlir;
namespace tspc::ir {
namespace {
llvm::DynamicAPInt volume(ArrayRef<int64_t> shape) {
  llvm::DynamicAPInt product(1);
  for (int64_t n : shape)
    product *= n;
  return product;
}

bool complete(ArrayRef<int64_t> shape) { return !llvm::is_contained(shape, unknownExtent); }

void bind(ValueFacts &result, Extents payload) {
  if (!payload.empty()) {
    auto [lo, hi] = std::minmax_element(payload.begin(), payload.end());
    result.integers = IntegerBounds{*lo, *hi};
  }
  result.constant = std::move(payload);
}
} // namespace

bool updatesStorage(Operation *op) {
  Operation *top = op;
  while (top->getParentOp() && !isa<ModuleOp>(top->getParentOp()))
    top = top->getParentOp();
  return top->walk([](Operation *inner) {
              auto effects = inner->getAttrOfType<DictionaryAttr>("effects");
              auto updates = effects ? effects.getAs<DenseI64ArrayAttr>("updates") : DenseI64ArrayAttr();
              return updates && !updates.empty() ? WalkResult::interrupt() : WalkResult::advance();
            }).wasInterrupted();
}

FailureOr<Extents> resolveReshape(ArrayRef<int64_t> input, ArrayRef<int64_t> request, bool allowZero) {
  Extents out(request);
  std::optional<size_t> missing;
  bool explicitZero = false;
  for (auto [i, n] : llvm::enumerate(request)) {
    if (n == -1) {
      if (missing)
        return failure();
      missing = i;
      out[i] = 1;
    } else if (n < 0) {
      return failure();
    } else if (n == 0) {
      explicitZero = true;
      if (!allowZero) {
        if (i >= input.size())
          return failure();
        out[i] = input[i];
      }
    }
  }
  if (allowZero && explicitZero && missing)
    return failure();
  // Never allow an overflow in the product to turn an invalid reshape into
  // an empty tensor. Only the quotient must fit in an individual dimension.
  if (!complete(input) || !complete(out)) {
    if (missing)
      out[*missing] = unknownExtent;
    return out;
  }
  auto before = volume(input), after = volume(out);
  if (!missing) {
    if (before != after)
      return failure();
  } else {
    if (after == 0 || before % after != 0 || before / after > INT64_MAX)
      return failure();
    out[*missing] = int64_t(before / after);
  }
  return out;
}

LogicalResult Propagation::metadata(source::OnnxOp op) {
  Value result = op.getResult(0);
  auto &output = at(result);
  const auto &data = at(op.getOperand(0));
  const auto &shape = data.shape;
  StringRef kind = op.getKind();
  if (kind == "Range") {
    // Match the source function: subtract in the input width and round
    // both conversions and the quotient before applying ceil. Only the
    // length is inferred. The generated program still checks and emits
    // every rounded carry, including at image boundaries.
    auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(result));
    if (!type || !type.isSignless() || type.getWidth() > 64 || op.getNumOperands() != 3)
      return schema(op);
    SmallVector<APInt, 3> terms;
    for (Value v : op.getOperands()) {
      const auto &in = at(v);
      if (!in.shape || !in.shape->empty() || !in.constant || in.constant->size() != 1)
        return schema(op);
      terms.emplace_back(type.getWidth(), in.constant->front());
    }
    if (terms.back().isZero())
      return schema(op);
    auto rounded = [](const APInt &value) {
      auto f = APFloat::getZero(APFloat::IEEEsingle());
      f.convertFromAPInt(value, true, APFloat::rmNearestTiesToEven);
      return f;
    };
    auto count = rounded(terms[1] - terms[0]);
    count.divide(rounded(terms[2]), APFloat::rmNearestTiesToEven);
    if (count.isNegative())
      return refine(result, {0});
    count.roundToIntegral(APFloat::rmTowardPositive);
    llvm::APSInt length(64, false);
    bool exact = false;
    if (count.convertToInteger(length, APFloat::rmTowardZero, &exact) != APFloat::opOK || !exact)
      return schema(op);
    return refine(result, {length.getSExtValue()});
  }
  if (kind == "ConstantOfShape") {
    if (auto splat = source::integerSplat(op))
      output.integers = IntegerBounds{*splat, *splat};
    if (!data.constant)
      return schema(op);
    if (llvm::any_of(*data.constant, [](int64_t n) { return n < 0; }))
      return op.emitError("negative ConstantOfShape dimension");
    if (failed(refine(result, *data.constant)))
      return failure();
    // Shape arithmetic is small. Leave a large splat to the device.
    constexpr int64_t capacity = 4096;
    auto count = volume(*data.constant);
    if (output.integers && count <= capacity)
      bind(output, Extents(size_t(int64_t(count)), output.integers->min));
    return success();
  }
  if (kind == "Size") {
    if (shape && (complete(*shape) || llvm::is_contained(*shape, 0))) {
      auto count = volume(*shape);
      if (count > INT64_MAX)
        return op.emitError("Size result exceeds I64");
      bind(output, {int64_t(count)});
    }
    return refine(result, {});
  }
  if (kind == "Shape") {
    if (!shape)
      return refine(result, {unknownExtent});
    int64_t rank = shape->size();
    auto limit = [rank](int64_t n) { return std::clamp<int64_t>(n < 0 ? n + rank : n, 0, rank); };
    auto start = limit(source::integerAttribute(op, "start").value_or(0));
    auto end = limit(source::integerAttribute(op, "end").value_or(rank));
    auto length = std::max<int64_t>(0, end - start);
    auto selected = ArrayRef<int64_t>(*shape).slice(start, length);
    if (complete(selected))
      bind(output, Extents(selected));
    return refine(result, {length});
  }
  if (kind == "NonZero") {
    Builder b(module);
    NamedAttrList requirement;
    requirement.set("rule", b.getStringAttr("valid-length"));
    requirement.set("node", b.getI64IntegerAttr(index.nodes.at(op)));
    requirement.set("axis", b.getI64IntegerAttr(1));
    int64_t length = unknownExtent;
    if (shape && (complete(*shape) || llvm::is_contained(*shape, 0))) {
      auto capacity = volume(*shape);
      if (capacity <= INT64_MAX)
        requirement.set("capacity", b.getI64IntegerAttr(int64_t(capacity)));
      if (capacity == 0)
        length = 0;
    }
    facts.guards.push_back(requirement.getDictionary(module.getContext()));
    return refine(result, {shape ? int64_t(shape->size()) : unknownExtent, length});
  }
  if (op.getNumOperands() < 2)
    return success(); // Early revisions encode the shape as an attribute.
  const auto &request = at(op.getOperand(1));
  output.integers = data.integers;
  output.constant = data.constant;
  if (!shape || !complete(*shape) || !request.constant)
    guard(op, "reshape-product");
  if (shape && request.constant) {
    auto dims = resolveReshape(*shape, *request.constant, source::integerAttribute(op, "allowzero").value_or(0));
    if (failed(dims))
      return op.emitError("invalid Reshape dimensions");
    return refine(result, *dims);
  }
  // Do not allocate a huge vector just to carry anonymous unknowns. A live
  // shape operand retains its rank and exact product checks independently.
  if (request.shape && request.shape->size() == 1) {
    auto rank = request.shape->front();
    if (rank >= 0 && rank <= 4096)
      return refine(result, Extents(rank, unknownExtent));
  }
  return success();
}

LogicalResult Propagation::structuredReshape(Operation *op, int64_t allowZero) {
  if (op->getNumOperands() < 2 || op->getNumResults() != 1)
    return success();
  Value result = op->getResult(0);
  auto &output = at(result);
  const auto &data = at(op->getOperand(0));
  const auto &request = at(op->getOperand(1));
  output.integers = data.integers;
  output.constant = data.constant;
  if (data.shape && request.constant) {
    auto dims = resolveReshape(*data.shape, *request.constant, allowZero != 0);
    if (failed(dims))
      return op->emitError("invalid Reshape dimensions");
    return refine(result, *dims);
  }
  if (request.shape && request.shape->size() == 1) {
    auto rank = request.shape->front();
    if (rank >= 0 && rank <= 4096)
      return refine(result, Extents(rank, unknownExtent));
  }
  return success();
}
// Propagate exact values only when every participating operand is known.
// A shape operand may itself be the result of ordinary tensor arithmetic.
// Missing, unrepresentable or path-dependent values remain device data.
void Propagation::integralFacts(source::OnnxOp op) {
  auto &result = at(op.getResult(0));
  auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(op.getResult(0)));
  if (!type || !type.isSignless() || type.getWidth() > 64 ||
      !result.shape || !complete(*result.shape))
    return;
  const auto &left = at(op.getOperand(0));
  if (!left.constant || !left.shape || !complete(*left.shape))
    return;

  if (op.getKind() == "Slice") {
    auto positions = op->getAttrOfType<DictionaryAttr>("tsp.slots").getAs<DenseI64ArrayAttr>("inputs");
    auto value = [&](size_t i, Extents fallback) -> std::optional<Extents> {
      if (i >= size_t(positions.size()) || positions[i] < 0)
        return fallback;
      return at(op.getOperand(positions[i])).constant;
    };
    auto starts = value(1, {}), ends = value(2, {});
    if (!starts || !ends)
      return;
    Extents order(starts->size());
    std::iota(order.begin(), order.end(), 0);
    auto axes = value(3, order), strides = value(4, Extents(starts->size(), 1));
    SliceDomain domain;
    if (!axes || !strides || !domain.init(*left.shape, *starts, *ends, *axes, *strides) ||
        ArrayRef<int64_t>(domain.size) != ArrayRef<int64_t>(*result.shape))
      return;
    Extents selected;
    auto count = volume(domain.size);
    if (count > int64_t(left.constant->size()))
      return;
    for (int64_t i = 0; i < int64_t(count); ++i) {
      size_t remaining = i, offset = 0, stride = 1;
      for (size_t d = domain.size.size(); d--;) {
        auto at = domain.first[d] + __int128(domain.step[d]) * (remaining % domain.size[d]);
        remaining /= domain.size[d];
        offset += size_t(at) * stride;
        stride *= (*left.shape)[d];
      }
      if (offset >= left.constant->size())
        return;
      selected.push_back((*left.constant)[offset]);
    }
    bind(result, std::move(selected));
    return;
  }

  // Keep inference linear in the participating payloads. If broadcasting
  // would create a large outer product the device still evaluates the SSA.
  int64_t budget = 0;
  for (Value operand : op.getOperands()) {
    const auto &in = at(operand);
    if (!in.constant || !in.shape || !complete(*in.shape) || in.shape->size() > result.shape->size())
      return;
    budget += in.constant->size();
  }
  auto count = volume(*result.shape);
  if (count > budget)
    return;
  auto project = [&](const Extents &in, int64_t flat) {
    size_t offset = 0, stride = 1;
    for (size_t j = 0; j < in.size(); ++j) {
      int64_t width = (*result.shape)[result.shape->size() - 1 - j], n = in[in.size() - 1 - j];
      if (n != 1)
        offset += stride * (flat % width);
      stride *= n;
      flat /= width;
    }
    return offset;
  };
  StringRef kind = op.getKind();
  bool fmod = kind == "Mod" && source::integerAttribute(op, "fmod").value_or(0);
  Extents values;
  for (int64_t i = 0; i < int64_t(count); ++i) {
    __int128 args[3] = {};
    if (op.getNumOperands() > 3)
      return;
    for (auto [slot, operand] : llvm::enumerate(op.getOperands())) {
      const auto &in = at(operand);
      size_t offset = project(*in.shape, i);
      if (offset >= in.constant->size())
        return;
      args[slot] = (*in.constant)[offset];
    }
    auto [x, y, z] = args;
    if ((kind == "Div" || kind == "Mod") && !y)
      return;
    __int128 value;
    if (kind == "Mod") {
      value = x % y;
      if (!fmod && value && (value < 0) != (y < 0))
        value += y;
    } else if (kind == "Neg")
      value = -x;
    else if (kind == "Abs")
      value = x < 0 ? -x : x;
    else if (kind == "Add")
      value = x + y;
    else if (kind == "Sub")
      value = x - y;
    else if (kind == "Mul")
      value = x * y;
    else if (kind == "Div")
      value = x / y;
    else if (kind == "Equal")
      value = x == y;
    else if (kind == "Less")
      value = x < y;
    else if (kind == "LessOrEqual")
      value = x <= y;
    else if (kind == "Greater")
      value = x > y;
    else if (kind == "GreaterOrEqual")
      value = x >= y;
    else if (kind == "Not")
      value = !x;
    else if (kind == "And")
      value = x && y;
    else if (kind == "Or")
      value = x || y;
    else if (kind == "Xor")
      value = bool(x) != bool(y);
    else if (kind == "Where")
      value = x ? y : z;
    else
      return;
    if (value < INT64_MIN || value > INT64_MAX ||
        (type.getWidth() == 1 ? (value < 0 || value > 1) : !llvm::isIntN(type.getWidth(), int64_t(value))))
      return;
    values.push_back(int64_t(value));
  }
  bind(result, std::move(values));
}

// Exporters compute target shapes with more than elementwise arithmetic. These rules cover the vector operators
// they use. A payload that is large, incomplete or out of range stays on the device.
void Propagation::vectorFacts(source::OnnxOp op) {
  if (!op.getDomain().empty() || op.getNumResults() != 1 || op->getNumRegions())
    return;
  auto &result = at(op.getResult(0));
  auto type = dyn_cast<IntegerType>(getElementTypeOrSelf(op.getResult(0)));
  constexpr int64_t capacity = 4096;
  if (result.constant || !type || !type.isSignless() || type.getWidth() > 64 || type.getWidth() == 1 ||
      !result.shape || !complete(*result.shape) || volume(*result.shape) > capacity)
    return;
  int64_t count = int64_t(volume(*result.shape));
  StringRef kind = op.getKind();
  SmallVector<const ValueFacts *> in;
  for (Value operand : op.getOperands()) {
    const auto &fact = at(operand);
    if (!fact.constant || !fact.shape || !complete(*fact.shape))
      return;
    in.push_back(&fact);
  }
  if (in.empty())
    return;
  const Extents &data = *in[0]->constant, &shape = *in[0]->shape;
  // Element of operand `fact` that broadcasts to row-major position `flat` of the result.
  auto element = [&](const ValueFacts &fact, int64_t flat) -> std::optional<int64_t> {
    size_t offset = 0, stride = 1, rank = fact.shape->size();
    if (rank > result.shape->size())
      return std::nullopt;
    for (size_t j = 0; j < rank; ++j) {
      int64_t width = (*result.shape)[result.shape->size() - 1 - j], n = (*fact.shape)[rank - 1 - j];
      if (n != 1)
        offset += stride * (flat % width);
      stride *= n;
      flat /= width;
    }
    return offset < fact.constant->size() ? std::optional((*fact.constant)[offset]) : std::nullopt;
  };
  auto combine = [&](__int128 a, int64_t b) -> __int128 {
    if (kind.ends_with("Max"))
      return std::max<__int128>(a, b);
    if (kind.ends_with("Min"))
      return std::min<__int128>(a, b);
    return kind.ends_with("Prod") ? a * b : a + b;
  };
  SmallVector<__int128> values;
  auto inside = [&](__int128 value) {
    return value >= INT64_MIN && value <= INT64_MAX && llvm::isIntN(type.getWidth(), int64_t(value));
  };
  if (kind == "Expand" || kind == "Sign") {
    for (int64_t i = 0; i < count; ++i) {
      auto x = element(*in[0], i);
      if (!x)
        return;
      values.push_back(kind == "Expand" ? *x : (*x > 0) - (*x < 0));
    }
  } else if ((kind == "Max" || kind == "Min") && op.getOpset() >= 8) {
    for (int64_t i = 0; i < count; ++i) {
      std::optional<__int128> acc;
      for (const ValueFacts *fact : in) {
        auto x = element(*fact, i);
        if (!x)
          return;
        acc = acc ? combine(*acc, *x) : __int128(*x);
      }
      values.push_back(*acc);
    }
  } else if (kind == "Range" && in.size() == 3) {
    for (int64_t i = 0; i < count; ++i)
      values.push_back(__int128(data[0]) + __int128(i) * in[2]->constant->front());
  } else if (shape.size() == 1 && kind == "Tile" && in.size() == 2 && !data.empty()) {
    for (int64_t i = 0; i < count; ++i)
      values.push_back(data[i % data.size()]);
  } else if (shape.size() == 1 && kind == "CumSum") {
    bool exclusive = source::integerAttribute(op, "exclusive").value_or(0);
    bool reverse = source::integerAttribute(op, "reverse").value_or(0);
    values.resize(data.size());
    __int128 acc = 0;
    for (size_t i = 0; i < data.size(); ++i) {
      size_t at = reverse ? data.size() - 1 - i : i;
      if (!exclusive)
        acc += data[at];
      if (!inside(acc)) // The device wraps on overflow. Leave that case to it.
        return;
      values[at] = acc;
      if (exclusive)
        acc += data[at];
    }
  } else if (shape.size() == 1 && !data.empty() && count == 1 &&
             (kind == "ReduceSum" || kind == "ReduceProd" || kind == "ReduceMax" || kind == "ReduceMin")) {
    bool identity = in.size() == 2 && in[1]->constant->empty() &&
                    source::integerAttribute(op, "noop_with_empty_axes").value_or(0);
    if (identity && data.size() != 1)
      return;
    __int128 acc = data[0];
    for (int64_t x : ArrayRef<int64_t>(data).drop_front()) {
      acc = combine(acc, x);
      if (!inside(acc))
        return;
    }
    values.push_back(acc);
  } else {
    return;
  }
  Extents payload;
  for (__int128 value : values) {
    if (!inside(value))
      return;
    payload.push_back(int64_t(value));
  }
  bind(result, std::move(payload));
}
} // namespace tspc::ir
