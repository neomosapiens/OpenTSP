#include "DeviceArithmetic.h"
#include "DeviceRemainder.h"
#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceGroupNorm.h"
#include "DeviceMap.h"
#include "DeviceParameters.h"
#include "DevicePower.h"
#include "DeviceShape.h"
#include "DeviceTensor.h"
#include "DeviceUniqueDim.h"
#include "tspc/IR/ElementStorage.h"
#include "tspc/IR/Semantics.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/SourceOps.h"
#include "tspc/Source/Torch.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>
#include <limits>
#include <numeric>

using namespace mlir;

namespace tspc::ir {
namespace {

struct ScalarLit {
  enum Kind { None, Bool, Int, Float } kind = None;
  bool bval = false;
  int64_t ival = 0;
  double fval = 0.0;

  bool isIntegerExact() const {
    return kind == Bool || kind == Int ||
           (kind == Float && fval >= double(INT64_MIN) && fval <= double(INT64_MAX) && double(int64_t(fval)) == fval);
  }
  int64_t asInt() const {
    return kind == Bool ? int64_t(bval) : kind == Int ? ival : int64_t(fval);
  }
  double asDouble() const {
    return kind == Bool ? double(bval) : kind == Int ? double(ival) : fval;
  }
};

// The factor of the second operand of `add` and `sub`, or nothing for a plain sum.
// It keeps its own type: an integer above 2^53 is not a double, and zero times infinity is NaN.
std::optional<ScalarLit> summandScale(std::optional<ScalarLit> alpha, bool negate) {
  if (!alpha)
    alpha = ScalarLit{ScalarLit::Int, true, 1, 1.0};
  if (alpha->isIntegerExact() && alpha->asInt() == 1 && !negate)
    return std::nullopt;
  if (negate) {
    if (alpha->kind == ScalarLit::Bool)
      alpha = ScalarLit{ScalarLit::Int, alpha->bval, alpha->ival, alpha->fval};
    alpha->ival = int64_t(-uint64_t(alpha->ival));
    alpha->fval = -alpha->fval;
  }
  return alpha;
}

std::optional<ScalarLit> parseLiteralDict(DictionaryAttr attr) {
  if (!attr || attr.get("as_none"))
    return std::nullopt;
  if (auto bAttr = attr.getAs<BoolAttr>("as_bool"))
    return ScalarLit{ScalarLit::Bool, bAttr.getValue(), int64_t(bAttr.getValue()), double(bAttr.getValue())};
  if (auto iAttr = attr.getAs<IntegerAttr>("as_int"))
    return ScalarLit{ScalarLit::Int, iAttr.getInt() != 0, iAttr.getInt(), double(iAttr.getInt())};
  if (auto fAttr = attr.getAs<FloatAttr>("as_float")) {
    double d = fAttr.getValue().convertToDouble();
    return ScalarLit{ScalarLit::Float, d != 0.0, 0, d};
  }
  if (auto fiAttr = attr.getAs<IntegerAttr>("as_float")) {
    double d = double(fiAttr.getInt());
    return ScalarLit{ScalarLit::Float, d != 0.0, 0, d};
  }
  return std::nullopt;
}

Value zeroBit(OpBuilder &b, Location loc, int64_t lanes) {
  return arith::ConstantOp::create(
      b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI32Type()), b.getI32IntegerAttr(0)));
}

FailureOr<DeviceValue> emitTypedConstant(OpBuilder &b, Operation *op, int64_t lanes, Type elem, const ScalarLit &lit) {
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  if (elem.isF64()) {
    uint64_t bits = llvm::APFloat(lit.asDouble()).bitcastToAPInt().getZExtValue();
    return words.integer(int64_t(bits));
  }
  if (elem.isF32()) {
    auto vec = VectorType::get({lanes}, elem);
    float fv = float(lit.asDouble());
    return DeviceValue(arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vec, b.getF32FloatAttr(fv))));
  }
  if (elem.isF16()) {
    auto vec = VectorType::get({lanes}, elem);
    llvm::APFloat ap(lit.asDouble());
    bool loses = false;
    ap.convert(llvm::APFloat::IEEEhalf(), llvm::APFloat::rmNearestTiesToEven, &loses);
    return DeviceValue(arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vec, b.getFloatAttr(elem, ap))));
  }
  if (elem.isBF16()) {
    llvm::APFloat ap(lit.asDouble());
    bool loses = false;
    ap.convert(llvm::APFloat::BFloat(), llvm::APFloat::rmNearestTiesToEven, &loses);
    return DeviceValue(words.constant(int32_t(ap.bitcastToAPInt().getZExtValue())));
  }
  if (auto intType = dyn_cast<IntegerType>(elem)) {
    if (intType.isInteger(1))
      return DeviceValue(words.constant(lit.asDouble() != 0.0 ? 1 : 0));
    int64_t v = lit.isIntegerExact() ? lit.asInt() : int64_t(lit.asDouble());
    return words.truncate(intType, words.integer(v));
  }
  return op->emitOpError("unsupported Torch constant element type ") << elem;
}

Type literalNaturalType(OpBuilder &b, const ScalarLit &lit) {
  if (lit.kind == ScalarLit::Bool)
    return b.getI1Type();
  if (lit.kind == ScalarLit::Int)
    return b.getI64Type();
  return b.getF64Type();
}

FailureOr<DeviceValue> convertDeviceValue(OpBuilder &b, Operation *op, int64_t lanes, Type srcElem, Type dstElem,
                                          DeviceValue val) {
  if (srcElem == dstElem)
    return val;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  if (srcElem.isBF16()) {
    val = DeviceValue(fp.unpackBFloat(val.low));
    srcElem = b.getF32Type();
  } else if (compactFloat(srcElem)) {
    val = DeviceValue(fp.unpackCompact(srcElem, val.low));
    srcElem = b.getF32Type();
  }
  if (srcElem == dstElem)
    return val;
  if (dstElem.isBF16()) {
    auto mid = convertDeviceValue(b, op, lanes, srcElem, b.getF32Type(), val);
    if (failed(mid))
      return failure();
    return DeviceValue(fp.packBFloat(mid->low));
  }
  if (compactFloat(dstElem)) {
    auto mid = convertDeviceValue(b, op, lanes, srcElem, b.getF32Type(), val);
    if (failed(mid))
      return failure();
    return DeviceValue(fp.packCompact(dstElem, mid->low, /*saturate=*/1, "up"));
  }
  return words.convert(op, srcElem, dstElem, val);
}

/// A tensor of another element type, converted vector by vector. The same tensor if the type does not change.
FailureOr<DeviceTensor> convertDeviceTensor(OpBuilder &b, Operation *op, int64_t lanes, const DeviceTensor &tensor,
                                            Type to) {
  auto type = dyn_cast<RankedTensorType>(tensor.logical);
  if (!type || type.getElementType() == to)
    return tensor;
  DeviceTensor out = tensor;
  out.logical = type.clone(to);
  out.low.clear();
  out.high.clear();
  out.valueBounds.clear();
  out.scalarBounds.reset();
  out.integers = {};
  for (size_t i = 0; i < tensor.low.size(); ++i) {
    auto value = convertDeviceValue(b, op, lanes, type.getElementType(), to, tensor.at(i));
    if (failed(value))
      return failure();
    out.append(*value);
  }
  return out;
}

FailureOr<DeviceValue> emitComputedStep(OpBuilder &b, Operation *op, int64_t lanes, StringRef code,
                                        ArrayRef<DeviceValue> args, Type resElem, Type srcElem, Type otherElem = {}) {
  Location loc = op->getLoc();
  DeviceFloat fp(b, loc, lanes);
  auto computeElem = [&](Type t) -> Type {
    return t && (t.isBF16() || compactFloat(t)) ? Type(b.getF32Type()) : t;
  };
  SmallVector<DeviceValue> unpacked;
  for (size_t i = 0; i < args.size(); ++i) {
    DeviceValue v = args[i];
    Type t = i == 0 ? srcElem : otherElem;
    if (t && t.isBF16())
      v = DeviceValue(fp.unpackBFloat(v.low));
    else if (t && compactFloat(t))
      v = DeviceValue(fp.unpackCompact(t, v.low));
    unpacked.push_back(v);
  }
  Type compRes = computeElem(resElem);
  auto outVec = VectorType::get({lanes}, compRes);
  auto val = emitDeviceStep(b, op, code, unpacked, outVec, computeElem(srcElem), computeElem(otherElem));
  if (failed(val))
    return failure();
  if (resElem.isBF16())
    return DeviceValue(fp.packBFloat(val->low));
  if (compactFloat(resElem))
    return DeviceValue(fp.packCompact(resElem, val->low, /*saturate=*/1, "up"));
  return *val;
}

// PyTorch's clamp of x by one bound: the bound replaces x only where x is beyond it, so x keeps its zero's sign at a
// bound of the other zero; a NaN in x stays, and a NaN bound gives NaN.
FailureOr<DeviceValue> torchBound(OpBuilder &b, Operation *op, int64_t lanes, Type elem, DeviceValue x,
                                  DeviceValue bound, bool low, bool boundMayBeNaN = true) {
  if (!isa<FloatType>(elem))
    return emitComputedStep(b, op, lanes, low ? "max" : "min", {x, bound}, elem, elem, elem);
  Type bit = b.getI1Type();
  auto beyond = emitComputedStep(b, op, lanes, low ? "lt" : "gt", {x, bound}, bit, elem, elem);
  if (failed(beyond))
    return failure();
  Value take = beyond->low;
  if (boundMayBeNaN) {
    auto number = emitComputedStep(b, op, lanes, "eq", {bound, bound}, bit, elem, elem);
    if (failed(number))
      return failure();
    DeviceWords words(b, op->getLoc(), lanes);
    Value open = arith::SubIOp::create(b, op->getLoc(), words.constant(1), number->low);
    take = arith::OrIOp::create(b, op->getLoc(), take, open);
  }
  DeviceWords words(b, op->getLoc(), lanes);
  return words.select(words.mask(take), bound, x);
}

Type promoteArithmeticType(OpBuilder &b, Type a, Type c) {
  auto fpRank = [](Type t) -> int {
    if (t.isF64())
      return 4;
    if (t.isF32())
      return 3;
    if (t.isBF16())
      return 2;
    if (t.isF16())
      return 1;
    return 0;
  };
  int fa = fpRank(a), fc = fpRank(c);
  if ((a.isF16() && c.isBF16()) || (a.isBF16() && c.isF16()))
    return b.getF32Type();
  if (fa || fc)
    return fa >= fc ? a : c;
  auto ia = dyn_cast<IntegerType>(a), ic = dyn_cast<IntegerType>(c);
  if (!ia || !ic)
    return a;
  unsigned wa = ia.getWidth(), wc = ic.getWidth();
  if (wa == wc) {
    if (ia.isUnsigned() == ic.isUnsigned())
      return ia;
    return wa >= 64 ? b.getI64Type() : b.getIntegerType(wa * 2);
  }
  return wa > wc ? ia : ic;
}

// Division rounded toward zero ("trunc") or down ("floor"), with PyTorch's results for the special values.
FailureOr<DeviceValue> roundedDivide(OpBuilder &b, Operation *op, int64_t lanes, StringRef mode, Type elem,
                                     DeviceValue x, DeviceValue y) {
  if (isa<FloatType>(elem) && !elem.isF32() && !elem.isF64()) {
    // The narrow types are divided and rounded in binary32.
    Type wide = b.getF32Type();
    auto a = convertDeviceValue(b, op, lanes, elem, wide, x), c = convertDeviceValue(b, op, lanes, elem, wide, y);
    if (failed(a) || failed(c))
      return failure();
    auto value = roundedDivide(b, op, lanes, mode, wide, *a, *c);
    return failed(value) ? value : convertDeviceValue(b, op, lanes, wide, elem, *value);
  }
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  bool failedStep = false;
  auto step = [&](StringRef code, ArrayRef<DeviceValue> args, Type result) -> DeviceValue {
    auto value = failedStep ? FailureOr<DeviceValue>(failure()) : emitComputedStep(b, op, lanes, code, args, result, elem, elem);
    failedStep |= failed(value);
    return failed(value) ? x : *value;
  };
  auto number = [&](double v) -> DeviceValue {
    auto value = emitTypedConstant(b, op, lanes, elem, {elem.isInteger() ? ScalarLit::Int : ScalarLit::Float, v != 0, int64_t(v), v});
    failedStep |= failed(value);
    return failed(value) ? x : *value;
  };
  Type bit = b.getI1Type();
  auto either = [&](Value p, Value q) -> Value { return arith::XOrIOp::create(b, loc, p, q); };
  auto both = [&](Value p, Value q) -> Value { return arith::AndIOp::create(b, loc, p, q); };
  auto no = [&](Value p) -> Value { return arith::SubIOp::create(b, loc, words.constant(1), p); };
  DeviceValue zero = number(0), result;
  if (auto integer = dyn_cast<IntegerType>(elem)) {
    result = words.divide(x, y, integer, /*remainder=*/false, /*fmod=*/false);
    if (mode == "floor" && !integer.isUnsigned()) {
      DeviceValue rest = words.divide(x, y, integer, /*remainder=*/true, /*fmod=*/true);
      Value lower = both(no(step("eq", {rest, zero}, bit).low),
                         either(step("lt", {x, zero}, bit).low, step("lt", {y, zero}, bit).low));
      result = words.select(words.mask(lower), step("sub", {result, number(1)}, elem), result);
    }
  } else {
    DeviceValue quotient = step("div", {x, y}, elem);
    auto toward = [&](DeviceValue v) {
      return words.select(words.mask(step("lt", {v, zero}, bit).low), step("ceil", {v}, elem), step("floor", {v}, elem));
    };
    if (mode == "trunc") {
      result = toward(quotient);
    } else {
      // x - rest is a multiple of y, so its quotient is an integer up to one rounding error.
      DeviceValue rest = floatingRemainder(b, loc, lanes, elem, x, y, /*truncating=*/true);
      DeviceValue exact = step("div", {step("sub", {x, rest}, elem), y}, elem);
      Value lower = both(no(step("eq", {rest, zero}, bit).low),
                         either(step("lt", {rest, zero}, bit).low, step("lt", {y, zero}, bit).low));
      exact = words.select(words.mask(lower), step("sub", {exact, number(1)}, elem), exact);
      DeviceValue down = step("floor", {exact}, elem);
      Value next = step("gt", {step("sub", {exact, down}, elem), number(.5)}, bit).low;
      down = words.select(words.mask(next), step("add", {down, number(1)}, elem), down);
      // A zero result has the sign of the quotient, and a division by zero is not rounded.
      down = words.select(words.mask(step("eq", {down, zero}, bit).low), step("mul", {zero, quotient}, elem), down);
      result = words.select(words.mask(step("eq", {y, zero}, bit).low), quotient, down);
    }
  }
  if (failedStep)
    return failure();
  return result;
}

class TorchArgs {
  Operation *op;
  ArrayAttr bindings;
  ArrayRef<DeviceTensor> inputs;

public:
  TorchArgs(Operation *op, ArrayAttr bindings, ArrayRef<DeviceTensor> inputs)
      : op(op), bindings(bindings), inputs(inputs) {}

  DictionaryAttr field(size_t i) const {
    return i < bindings.size() ? dyn_cast<DictionaryAttr>(bindings[i]) : DictionaryAttr();
  }
  DictionaryAttr value(size_t i) const {
    auto arg = field(i);
    return arg ? arg.getAs<DictionaryAttr>("value") : DictionaryAttr();
  }
  FailureOr<ArrayRef<DeviceTensor>> operands(size_t i) const {
    auto arg = field(i);
    if (!arg)
      return ArrayRef<DeviceTensor>();
    auto span = arg.getAs<DenseI64ArrayAttr>("operands");
    if (!span)
      return ArrayRef<DeviceTensor>();
    if (span.size() != 2 || span[0] < 0 || span[1] < 0 || uint64_t(span[0]) > inputs.size() ||
        uint64_t(span[1]) > inputs.size() - uint64_t(span[0]))
      return op->emitOpError("invalid exported operand range");
    return inputs.slice(span[0], span[1]);
  }
  std::optional<ScalarLit> literalAt(size_t i) const { return parseLiteralDict(value(i)); }

  FailureOr<std::optional<ScalarLit>> constScalar(size_t i, bool trustIntegers) const {
    if (auto lit = literalAt(i))
      return lit;
    auto ops = operands(i);
    if (failed(ops))
      return failure();
    if (ops->size() == 1 && ops->front().capacity == 1 && trustIntegers && ops->front().integers &&
        ops->front().integers.size() == 2) {
      int64_t v = ops->front().integers[1];
      return std::optional<ScalarLit>(ScalarLit{ScalarLit::Int, v != 0, v, double(v)});
    }
    return std::optional<ScalarLit>();
  }

  FailureOr<int64_t> integer(size_t i, int64_t fallback, bool trustIntegers) const {
    auto arg = value(i);
    if (arg && arg.get("as_none"))
      return fallback;
    auto s = constScalar(i, trustIntegers);
    if (failed(s))
      return failure();
    if (!*s) {
      if (!arg)
        return fallback;
      return op->emitOpError("expected constant exported integer at argument ") << i;
    }
    if (!(*s)->isIntegerExact())
      return op->emitOpError("expected exact integer at argument ") << i;
    return (*s)->asInt();
  }

  FailureOr<SmallVector<int64_t>> intList(size_t i, bool trustIntegers) const {
    auto arg = value(i);
    SmallVector<int64_t> out;
    if (!arg || arg.get("as_none"))
      return out;
    if (arg.get("as_int") || arg.get("as_bool")) {
      auto v = integer(i, 0, trustIntegers);
      if (failed(v))
        return failure();
      out.push_back(*v);
      return out;
    }
    if (auto list = arg.getAs<ArrayAttr>("as_ints")) {
      for (Attribute a : list)
        out.push_back(cast<IntegerAttr>(a).getInt());
      return out;
    }
    return op->emitOpError("expected exported integer list at argument ") << i;
  }

  FailureOr<SmallVector<ScalarLit>> scalarList(size_t i) const {
    auto arg = value(i);
    SmallVector<ScalarLit> out;
    if (!arg)
      return op->emitOpError("missing exported scalar list");
    if (auto floats = arg.getAs<ArrayAttr>("as_floats")) {
      for (Attribute a : floats) {
        double d = 0.0;
        if (auto f = dyn_cast<FloatAttr>(a))
          d = f.getValue().convertToDouble();
        else if (auto n = dyn_cast<IntegerAttr>(a))
          d = double(n.getInt());
        else
          return op->emitOpError("invalid float list item");
        out.push_back({ScalarLit::Float, d != 0.0, 0, d});
      }
      return out;
    }
    if (auto ints = arg.getAs<ArrayAttr>("as_ints")) {
      for (Attribute a : ints) {
        int64_t v = cast<IntegerAttr>(a).getInt();
        out.push_back({ScalarLit::Int, v != 0, v, double(v)});
      }
      return out;
    }
    if (auto bools = arg.getAs<ArrayAttr>("as_bools")) {
      for (Attribute a : bools) {
        bool v = cast<BoolAttr>(a).getValue();
        out.push_back({ScalarLit::Bool, v, int64_t(v), double(v)});
      }
      return out;
    }
    return op->emitOpError("expected scalar list at argument ") << i;
  }

  FailureOr<std::optional<DeviceTensor>> tensorOrScalar(size_t i, OpBuilder &b, Operation *op, int64_t lanes,
                                                        std::optional<Type> forceElem = std::nullopt,
                                                        bool scalarOnly = false) const {
    auto ops = operands(i);
    if (failed(ops))
      return failure();
    if (ops->size() == 1) {
      const DeviceTensor &t = ops->front();
      if (scalarOnly && t.capacity != 1)
        return op->emitOpError("expected scalar tensor operand");
      return std::optional<DeviceTensor>(t);
    }
    auto lit = literalAt(i);
    if (!lit)
      return std::optional<DeviceTensor>();
    Type elem = forceElem.value_or(literalNaturalType(b, *lit));
    auto val = emitTypedConstant(b, op, lanes, elem, *lit);
    if (failed(val))
      return failure();
    DeviceTensor out;
    out.logical = RankedTensorType::get({}, elem);
    out.capacity = 1;
    out.append(*val);
    if (lit->isIntegerExact() && elem.isInteger())
      out.scalarBounds = {lit->asInt(), lit->asInt()};
    return std::optional<DeviceTensor>(std::move(out));
  }

  FailureOr<std::optional<DeviceTensor>> scalarTensor(size_t i, OpBuilder &b, Operation *op, int64_t lanes,
                                                      std::optional<Type> forceElem = std::nullopt) const {
    return tensorOrScalar(i, b, op, lanes, forceElem, /*scalarOnly=*/true);
  }
};

// PyTorch's type of a comparison. Tensors with dimensions come first, then 0-d tensors, then Python numbers; a later
// class raises the type only when its category (bool, integer, float) is higher. A float number counts as f32.
Type comparisonType(OpBuilder &b, Type self, bool selfZeroDim, Type other, bool otherZeroDim, bool otherNumber) {
  auto category = [](Type t) { return t.isInteger(1) ? 0 : isa<FloatType>(t) ? 2 : 1; };
  auto combine = [&](Type higher, Type lower) -> Type {
    if (!higher)
      return lower;
    if (!lower || isa<FloatType>(higher))
      return higher;
    if (category(higher) == 0 || isa<FloatType>(lower))
      return promoteArithmeticType(b, higher, lower);
    return higher;
  };
  Type tiers[3] = {}; // dimensions, 0-d, numbers
  auto add = [&](int tier, Type t) { tiers[tier] = tiers[tier] ? promoteArithmeticType(b, tiers[tier], t) : t; };
  add(selfZeroDim ? 1 : 0, self);
  if (otherNumber)
    add(2, isa<FloatType>(other) ? Type(b.getF32Type()) : other);
  else
    add(otherZeroDim ? 1 : 0, other);
  return combine(tiers[0], combine(tiers[1], tiers[2]));
}

FailureOr<int64_t> normalizeAxis(Operation *op, int64_t axis, int64_t rank) {
  if (axis < -rank || axis >= rank)
    return op->emitOpError("axis out of range");
  return axis < 0 ? axis + rank : axis;
}

DeviceTensor makeScalarTensor(Type logicalType, DeviceValue val,
                                std::optional<std::pair<int64_t, int64_t>> bounds = {}) {
  DeviceTensor t;
  t.logical = logicalType;
  t.capacity = 1;
  t.append(val);
  t.scalarBounds = bounds;
  return t;
}

SmallVector<int64_t> staticShape(const DeviceTensor &t) {
  if (auto rt = dyn_cast<RankedTensorType>(t.logical))
    return SmallVector<int64_t>(rt.getShape());
  return {};
}

DeviceValue tensorDimAt(const DeviceTensor &t, int64_t axis, DeviceWords &words) {
  if (!t.dimensions.empty())
    return t.dimensions[axis];
  return words.integer(cast<RankedTensorType>(t.logical).getDimSize(axis));
}

bool shapesEqualStatic(ArrayRef<int64_t> a, ArrayRef<int64_t> c) {
  return a.size() == c.size() && llvm::equal(a, c);
}

FailureOr<SmallVector<int64_t>> computeBroadcastShape(Operation *op, ArrayRef<SmallVector<int64_t>> inputs) {
  size_t rank = 0;
  for (const auto &s : inputs)
    rank = std::max(rank, s.size());
  SmallVector<int64_t> out(rank, 1);
  for (const auto &s : inputs) {
    size_t offset = rank - s.size();
    for (size_t i = 0; i < s.size(); ++i) {
      int64_t d = s[i];
      int64_t &dst = out[offset + i];
      if (ShapedType::isDynamic(d) || ShapedType::isDynamic(dst))
        return op->emitOpError("unexpected dynamic shape in static broadcast");
      if (dst == 1)
        dst = d;
      else if (d != 1 && d != dst)
        return op->emitOpError("incompatible broadcast shapes");
    }
  }
  return out;
}

SmallVector<int64_t> broadcastOffsets(ArrayRef<int64_t> srcShape, ArrayRef<int64_t> dstShape, int64_t start,
                                      int64_t count) {
  SmallVector<int64_t> strides(srcShape.size(), 1);
  for (size_t k = srcShape.size(); k-- > 0;)
    if (k + 1 < srcShape.size())
      strides[k] = strides[k + 1] * srcShape[k + 1];
  size_t off = dstShape.size() - srcShape.size();
  SmallVector<int64_t> offsets;
  offsets.reserve(count);
  for (int64_t i = 0; i < count; ++i) {
    auto coords = coordinates(start + i, dstShape);
    int64_t flat = 0;
    for (size_t k = 0; k < srcShape.size(); ++k)
      if (srcShape[k] != 1)
        flat += coords[off + k] * strides[k];
    offsets.push_back(flat);
  }
  return offsets;
}

DeviceValue scalarAt(const DeviceTensor &t, DeviceLanes &moves, Location loc, int64_t lanes) {
  SmallVector<int64_t> zeroIdx(lanes, 0);
  return t.read(moves, loc, zeroIdx);
}

Value dynamicVolumeLow(OpBuilder &b, Location loc, const DeviceTensor &t, DeviceWords &words) {
  if (auto rt = dyn_cast<RankedTensorType>(t.logical); rt && rt.hasStaticShape())
    return words.constant(int32_t(t.capacity));
  Value vol = words.constant(1);
  for (const auto &d : t.dimensions)
    vol = arith::MulIOp::create(b, loc, vol, d.low);
  return vol;
}

Value dynamicTailMask(OpBuilder &b, Location loc, int64_t lanes, int64_t start, Value volLow, DeviceWords &words) {
  SmallVector<int32_t> idxs;
  for (int64_t l = 0; l < lanes; ++l)
    idxs.push_back(int32_t(start + l));
  auto vecType = VectorType::get({lanes}, b.getI32Type());
  Value idxVec = arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(vecType, ArrayRef<int32_t>(idxs)));
  return words.mask(words.less(DeviceValue(idxVec), DeviceValue(volLow)));
}

FailureOr<DeviceTensor> fillConstantTensor(OpBuilder &b, Operation *op, int64_t lanes, Type outType,
                                             int64_t capacity, ArrayRef<DeviceValue> dimensions,
                                             ArrayRef<std::pair<int64_t, int64_t>> dimBounds, const ScalarLit &lit) {
  Type outElem = getElementTypeOrSelf(outType);
  auto cval = emitTypedConstant(b, op, lanes, outElem, lit);
  if (failed(cval))
    return failure();
  DeviceTensor out;
  out.logical = outType;
  out.capacity = capacity;
  out.dimensions.assign(dimensions.begin(), dimensions.end());
  out.dimBounds.assign(dimBounds.begin(), dimBounds.end());
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  auto outRt = dyn_cast<RankedTensorType>(outType);
  bool isDyn = outRt && !outRt.hasStaticShape();
  Value vol = isDyn ? dynamicVolumeLow(b, loc, out, words) : Value();
  Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(cval->low.getType()));
  DeviceValue zeroDev(zero, cval->high ? zero : Value());
  for (int64_t start = 0; start < capacity; start += lanes) {
    DeviceValue v = *cval;
    if (isDyn) {
      Value mask = dynamicTailMask(b, loc, lanes, start, vol, words);
      v = words.select(mask, v, zeroDev);
    }
    out.append(v);
  }
  return out;
}

bool canStaticView(const DeviceTensor &x, ArrayRef<int64_t> shape) {
  if (x.storage.empty() || x.capacity == 0)
    return true;
  int64_t total = 1;
  for (int64_t d : shape)
    total *= d;
  if (total != int64_t(x.storage.size()))
    return false;
  SmallVector<int64_t> strides(shape.size(), 0);
  int64_t suffix = 1;
  int64_t origin = x.storage[0];
  for (size_t k = shape.size(); k-- > 0;) {
    if (shape[k] > 1)
      strides[k] = x.storage[suffix] - origin;
    suffix *= shape[k];
  }
  for (int64_t i = 0; i < total; ++i) {
    auto coords = coordinates(i, shape);
    __int128 addr = origin;
    for (auto [c, st] : llvm::zip_equal(coords, strides))
      addr += __int128(c) * st;
    if (addr != x.storage[i])
      return false;
  }
  return true;
}

template <typename EvalFn>
FailureOr<DeviceTensor> emitPointwiseStaticOrDynamic(OpBuilder &b, DeviceEmitter &device, Operation *op,
                                                     ArrayRef<const DeviceTensor *> operands, Type outType,
                                                     EvalFn &&eval) {
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  Type outElem = getElementTypeOrSelf(outType);
  const DeviceTensor *dynProto = nullptr;
  for (const DeviceTensor *t : operands) {
    auto rt = dyn_cast<RankedTensorType>(t->logical);
    if (!rt && isa<TensorType>(t->logical))
      return op->emitOpError("unranked Torch pointwise operand");
    if (rt && !rt.hasStaticShape()) {
      if (!dynProto) {
        dynProto = t;
      } else {
        auto pRt = cast<RankedTensorType>(dynProto->logical);
        if (pRt.getRank() != rt.getRank() || dynProto->capacity != t->capacity ||
            dynProto->dimensions.size() != t->dimensions.size())
          return op->emitOpError("incompatible dynamic pointwise shapes");
        Value one = words.constant(1), ok = one;
        for (size_t a = 0; a < t->dimensions.size(); ++a)
          ok = arith::MulIOp::create(b, loc, ok, words.equal(t->dimensions[a], dynProto->dimensions[a]));
        device.status.include(b, loc, arith::SubIOp::create(b, loc, one, ok), 1, 2);
      }
    }
  }
  if (dynProto) {
    for (const DeviceTensor *t : operands) {
      auto rt = dyn_cast<RankedTensorType>(t->logical);
      if ((!rt || rt.hasStaticShape()) && t->capacity != 1)
        return op->emitOpError("unsupported non-scalar static mixed with dynamic operand");
    }
    DeviceTensor out;
    out.logical = outType;
    out.capacity = dynProto->capacity;
    out.dimensions = dynProto->dimensions;
    out.dimBounds = dynProto->dimBounds;
    Value vol = dynamicVolumeLow(b, loc, out, words);
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, outType)));
    DeviceValue zeroDev(zero, (outElem.isInteger(64) || outElem.isF64()) ? zero : Value());
    for (int64_t start = 0; start < out.capacity; start += lanes) {
      SmallVector<DeviceValue> chunk;
      size_t win = size_t(start / lanes);
      for (const DeviceTensor *t : operands) {
        auto rt = dyn_cast<RankedTensorType>(t->logical);
        if (!rt || rt.hasStaticShape())
          chunk.push_back(scalarAt(*t, device.moves, loc, lanes));
        else
          chunk.push_back(t->at(win));
      }
      auto val = eval(chunk);
      if (failed(val))
        return failure();
      Value mask = dynamicTailMask(b, loc, lanes, start, vol, words);
      out.append(words.select(mask, *val, zeroDev));
    }
    return out;
  }

  SmallVector<SmallVector<int64_t>> shapes;
  for (const DeviceTensor *t : operands)
    shapes.push_back(staticShape(*t));
  auto bcast = computeBroadcastShape(op, shapes);
  if (failed(bcast))
    return failure();
  int64_t cap = llvm::is_contained(*bcast, 0) ? 0 : 1;
  for (int64_t d : *bcast)
    cap *= d;
  DeviceTensor out;
  out.logical = RankedTensorType::get(*bcast, outElem);
  out.capacity = cap;
  for (int64_t start = 0; start < cap; start += lanes) {
    int64_t live = std::min(lanes, cap - start);
    SmallVector<DeviceValue> chunk;
    for (auto [idx, t] : llvm::enumerate(operands)) {
      if (t->capacity == 1) {
        chunk.push_back(scalarAt(*t, device.moves, loc, lanes));
      } else {
        auto offs = broadcastOffsets(shapes[idx], *bcast, start, live);
        if (live < lanes)
          offs.append(lanes - live, offs.front());
        chunk.push_back(t->read(device.moves, loc, offs));
      }
    }
    auto val = eval(chunk);
    if (failed(val))
      return failure();
    out.append(*val);
  }
  return out;
}

} // namespace

void DeviceBlock::remapDynamic(Location loc, const DeviceTensor &from, DeviceTensor &to, ArrayRef<int64_t> perm,
                               bool invert) {
  int64_t rank = perm.size();
  SmallVector<int64_t> effPerm(rank);
  if (!invert) {
    for (int64_t i = 0; i < rank; ++i)
      effPerm[i] = perm[i];
  } else {
    for (int64_t i = 0; i < rank; ++i)
      effPerm[perm[i]] = i;
  }
  to.capacity = from.capacity;
  to.low.clear();
  to.high.clear();
  to.dimensions.clear();
  to.dimBounds.clear();
  for (int64_t i = 0; i < rank; ++i) {
    to.dimensions.push_back(from.dimensions[effPerm[i]]);
    if (size_t(effPerm[i]) < from.dimBounds.size())
      to.dimBounds.push_back(from.dimBounds[effPerm[i]]);
  }
  if (auto rt = dyn_cast<RankedTensorType>(from.logical); rt && rt.getRank() == rank && invert) {
    SmallVector<int64_t> dims(rank);
    for (int64_t i = 0; i < rank; ++i)
      dims[i] = rt.getDimSize(effPerm[i]);
    to.logical = RankedTensorType::get(dims, rt.getElementType());
  }
  if (from.capacity == 0)
    return;
  DeviceWords words(b, loc, lanes);
  auto vecI32 = VectorType::get({lanes}, b.getI32Type());
  Value zero = words.constant(0), one = words.constant(1);
  bool wide = !from.high.empty();
  DeviceValue zeroVal(zero, wide ? zero : Value());
  Type outElem = getElementTypeOrSelf(to.logical ? to.logical : from.logical);
  if (outElem.isF32())
    zeroVal = DeviceValue(arith::ConstantOp::create(b, loc, b.getZeroAttr(VectorType::get({lanes}, outElem))));
  else if (outElem.isF16())
    zeroVal = DeviceValue(arith::ConstantOp::create(b, loc, b.getZeroAttr(VectorType::get({lanes}, outElem))));

  Value anyZero = zero;
  for (int64_t i = 0; i < rank; ++i) {
    Value isZero = words.equal({to.dimensions[i].low}, {zero});
    anyZero = arith::SelectOp::create(b, loc, words.mask(isZero), one, anyZero);
  }
  Value capVec = words.constant(int32_t(from.capacity));
  for (int64_t start = 0; start < from.capacity; start += lanes) {
    SmallVector<int32_t> idxs;
    for (int64_t l = 0; l < lanes; ++l)
      idxs.push_back(int32_t(start + l));
    Value flatVec = arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(vecI32, ArrayRef<int32_t>(idxs)));
    Value rem = flatVec;
    SmallVector<Value> dstCoords(rank, zero);
    for (int64_t k = rank; k-- > 0;) {
      Value dk = to.dimensions[k].low;
      Value safeD = arith::SelectOp::create(b, loc, words.mask(words.less({dk}, {one})), one, dk);
      dstCoords[k] = words.divide({rem}, {safeD}, b.getI32Type(), /*remainder=*/true, /*fmod=*/true).low;
      rem = words.divide({rem}, {safeD}, b.getI32Type(), /*remainder=*/false, /*fmod=*/true).low;
    }
    Value inBounds = arith::MulIOp::create(
        b, loc, arith::MulIOp::create(b, loc, words.equal({rem}, {zero}), arith::SubIOp::create(b, loc, one, anyZero)),
        words.less({flatVec}, {capVec}));

    SmallVector<Value> srcCoords(rank, zero);
    for (int64_t i = 0; i < rank; ++i)
      srcCoords[effPerm[i]] = dstCoords[i];
    Value srcFlat = zero;
    for (int64_t k = 0; k < rank; ++k)
      srcFlat = arith::AddIOp::create(b, loc, arith::MulIOp::create(b, loc, srcFlat, from.dimensions[k].low),
                                      srcCoords[k]);

    DeviceValue acc = zeroVal;
    for (int64_t elem = 0; elem < from.capacity; ++elem) {
      Value elemVal = from.read(device.moves, loc, SmallVector<int64_t>(lanes, elem)).low;
      Value elemHigh = wide ? from.read(device.moves, loc, SmallVector<int64_t>(lanes, elem)).high : Value();
      Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, srcFlat, words.constant(int32_t(elem)));
      acc.low = arith::SelectOp::create(b, loc, hit, elemVal, acc.low);
      if (wide)
        acc.high = arith::SelectOp::create(b, loc, hit, elemHigh, acc.high);
    }
    acc = words.select(words.mask(inBounds), acc, zeroVal);
    to.append(acc);
  }
}

Lowered DeviceBlock::torchSpecialize(Operation *op) {
  auto spec = cast<kernel::SpecializeOp>(op);
  DictionaryAttr attr = spec.getValue();
  Type resType = op->getResult(0).getType();
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  if (attr.get("as_none") && isa<NoneType>(resType)) {
    DeviceTensor out;
    out.logical = resType;
    out.capacity = 0;
    return DeviceResults{std::move(out)};
  }
  if (auto text = attr.getAs<StringAttr>("as_string")) {
    if (stringCapacity < 1)
      return op->emitOpError("missing string capacity for specialized string constant");
    StringRef bytes = text.getValue();
    if (int64_t(bytes.size()) > stringCapacity)
      return op->emitOpError("specialized string constant exceeds string capacity");
    DeviceTensor out;
    out.logical = resType;
    out.capacity = 1;
    out.stringCapacity = stringCapacity;
    SmallVector<int32_t> flatBytes(stringCapacity, 0);
    for (size_t i = 0; i < bytes.size(); ++i)
      flatBytes[i] = uint8_t(bytes[i]);
    auto i32Vec = VectorType::get({lanes}, b.getI32Type());
    SmallVector<int32_t> lenChunk(lanes, 0);
    lenChunk[0] = int32_t(bytes.size());
    out.stringLengths.push_back(arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, lenChunk)));
    for (int64_t first = 0; first < stringCapacity; first += lanes) {
      SmallVector<int32_t> chunk(lanes, 0);
      for (int64_t l = 0; l < std::min(lanes, stringCapacity - first); ++l)
        chunk[l] = flatBytes[first + l];
      out.low.push_back(arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, chunk)));
    }
    return DeviceResults{std::move(out)};
  }
  auto lit = parseLiteralDict(attr);
  if (!lit)
    return op->emitOpError("unsupported specialized Torch constant");
  Type elem = getElementTypeOrSelf(resType);
  auto cval = emitTypedConstant(b, op, lanes, elem, *lit);
  if (failed(cval))
    return failure();
  DeviceTensor out;
  out.logical = resType;
  out.capacity = 1;
  out.append(*cval);
  if (lit->isIntegerExact() && elem.isInteger())
    out.scalarBounds = {lit->asInt(), lit->asInt()};
  return DeviceResults{std::move(out)};
}

namespace {

Lowered lowerTorchSymbol(DeviceBlock &, DeviceEmitter &device, OpBuilder &b, Operation *op, StringRef name,
                         const TorchArgs &args, Type resType, int controlDepth) {
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  bool trustInt = (controlDepth == 0);
  auto lhsOpt = args.scalarTensor(0, b, op, lanes);
  if (failed(lhsOpt) || !*lhsOpt)
    return op->emitOpError("missing symbolic operand");
  DeviceTensor lhs = **lhsOpt;
  Type lhsElem = getElementTypeOrSelf(lhs.logical);
  Type outElem = getElementTypeOrSelf(resType);
  auto lhsB = lhs.scalarBounds;

  if (name == "neg") {
    auto val = emitComputedStep(b, op, lanes, "neg", {lhs.at(0)}, outElem, lhsElem);
    if (failed(val))
      return failure();
    std::optional<std::pair<int64_t, int64_t>> outB;
    if (lhsB && lhsB->first > std::numeric_limits<int64_t>::min())
      outB = {-lhsB->second, -lhsB->first};
    return DeviceResults{makeScalarTensor(resType, *val, outB)};
  }
  if (name == "not_") {
    Value z = arith::ConstantOp::create(b, loc, b.getZeroAttr(lhs.low.front().getType()));
    Value isZero = words.equal(lhs.at(0), {z, lhs.high.empty() ? Value() : z});
    auto cvt = convertDeviceValue(b, op, lanes, b.getI1Type(), outElem, DeviceValue(isZero));
    if (failed(cvt))
      return failure();
    std::optional<std::pair<int64_t, int64_t>> outB;
    if (lhsB) {
      if (lhsB->second < 0 || lhsB->first > 0)
        outB = {0, 0};
      else if (lhsB->first == 0 && lhsB->second == 0)
        outB = {1, 1};
      else
        outB = {0, 1};
    }
    return DeviceResults{makeScalarTensor(resType, *cvt, outB)};
  }

  auto rhsOpt = args.scalarTensor(1, b, op, lanes);
  if (failed(rhsOpt) || !*rhsOpt)
    return op->emitOpError("missing binary symbolic operand");
  DeviceTensor rhs = **rhsOpt;
  Type rhsElem = getElementTypeOrSelf(rhs.logical);
  auto rhsB = rhs.scalarBounds;

  if (name == "and_" || name == "or_") {
    Type intElem = (lhsElem.isInteger(64) || rhsElem.isInteger(64) || outElem.isInteger(64)) ? b.getI64Type()
                                                                                             : b.getI32Type();
    auto a = convertDeviceValue(b, op, lanes, lhsElem, intElem, lhs.at(0));
    auto c = convertDeviceValue(b, op, lanes, rhsElem, intElem, rhs.at(0));
    if (failed(a) || failed(c))
      return failure();
    Value lo = name == "and_" ? Value(arith::AndIOp::create(b, loc, a->low, c->low))
                              : Value(arith::OrIOp::create(b, loc, a->low, c->low));
    Value hi;
    if (intElem.isInteger(64))
      hi = name == "and_" ? Value(arith::AndIOp::create(b, loc, a->high, c->high))
                          : Value(arith::OrIOp::create(b, loc, a->high, c->high));
    auto res = convertDeviceValue(b, op, lanes, intElem, outElem, {lo, hi});
    if (failed(res))
      return failure();
    std::optional<std::pair<int64_t, int64_t>> outB;
    if (outElem.isInteger(1) && lhsB && rhsB && lhsB->first >= 0 && lhsB->second <= 1 && rhsB->first >= 0 &&
        rhsB->second <= 1) {
      if (name == "and_")
        outB = {lhsB->first & rhsB->first, (lhsB->second && rhsB->second) ? 1 : 0};
      else
        outB = {(lhsB->first || rhsB->first) ? 1 : 0, (lhsB->second || rhsB->second) ? 1 : 0};
    }
    return DeviceResults{makeScalarTensor(resType, *res, outB)};
  }

  if (name == "truediv") {
    auto a = convertDeviceValue(b, op, lanes, lhsElem, b.getF64Type(), lhs.at(0));
    auto c = convertDeviceValue(b, op, lanes, rhsElem, b.getF64Type(), rhs.at(0));
    if (failed(a) || failed(c))
      return failure();
    Value zero = zeroBit(b, loc, lanes);
    Value isZero = words.equal({c->low, arith::AndIOp::create(b, loc, c->high, words.constant(INT32_MAX))},
                               {zero, zero});
    if (!rhsB || (rhsB->first <= 0 && rhsB->second >= 0))
      device.status.include(b, loc, isZero, 1, 2);
    auto safeY = words.select(words.mask(isZero), words.integer(INT64_C(0x3ff0000000000000)), *c);
    auto q = DeviceDouble(b, loc, lanes).scalar(op, "div", {*a, safeY});
    if (failed(q))
      return failure();
    auto res = convertDeviceValue(b, op, lanes, b.getF64Type(), outElem, *q);
    if (failed(res))
      return failure();
    return DeviceResults{makeScalarTensor(resType, *res)};
  }

  if (name == "floordiv" || name == "mod") {
    if (!lhsElem.isInteger() || !rhsElem.isInteger())
      return op->emitOpError("non-integer floordiv/mod requires floating support");
    Type i64 = b.getI64Type();
    auto a = convertDeviceValue(b, op, lanes, lhsElem, i64, lhs.at(0));
    auto c = convertDeviceValue(b, op, lanes, rhsElem, i64, rhs.at(0));
    if (failed(a) || failed(c))
      return failure();
    Value zero = zeroBit(b, loc, lanes);
    Value isZero = words.equal(*c, {zero, zero});
    if (!rhsB || (rhsB->first <= 0 && rhsB->second >= 0))
      device.status.include(b, loc, isZero, 1, 2);
    DeviceValue safeY = words.select(words.mask(isZero), words.integer(1), *c);
    DeviceValue val;
    if (name == "mod") {
      val = words.divide(*a, safeY, cast<IntegerType>(i64), /*remainder=*/true, /*fmod=*/false);
    } else {
      DeviceValue qTrunc = words.divide(*a, safeY, cast<IntegerType>(i64), /*remainder=*/false, /*fmod=*/false);
      DeviceValue rTrunc = words.divide(*a, safeY, cast<IntegerType>(i64), /*remainder=*/true, /*fmod=*/true);
      Value sx = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, a->high, zero));
      Value sy = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, safeY.high, zero));
      Value diffSign = arith::SubIOp::create(b, loc, words.constant(1), words.equal({sx}, {sy}));
      Value nonZeroRem = arith::SubIOp::create(b, loc, words.constant(1), words.equal(rTrunc, {zero, zero}));
      Value borrow = arith::MulIOp::create(b, loc, diffSign, nonZeroRem);
      auto sub = words.wide(op, "sub", {qTrunc, {borrow, zero}});
      if (failed(sub))
        return failure();
      val = *sub;
    }
    auto res = convertDeviceValue(b, op, lanes, i64, outElem, val);
    if (failed(res))
      return failure();
    return DeviceResults{makeScalarTensor(resType, *res)};
  }

  if (name == "pow") {
    Type calc = (lhsElem.isFloat() || rhsElem.isFloat() || outElem.isFloat())
                    ? promoteArithmeticType(b, lhsElem.isFloat() ? lhsElem : b.getF64Type(),
                                            rhsElem.isFloat() ? rhsElem : b.getF64Type())
                    : b.getI64Type();
    auto a = convertDeviceValue(b, op, lanes, lhsElem, calc.isFloat() ? calc : lhsElem, lhs.at(0));
    auto c = convertDeviceValue(b, op, lanes, rhsElem, calc.isFloat() ? calc : rhsElem, rhs.at(0));
    if (failed(a) || failed(c))
      return failure();
    auto p = emitPower(b, op, lanes, calc.isFloat() ? calc : lhsElem, calc.isFloat() ? calc : rhsElem, *a, *c);
    if (failed(p))
      return failure();
    auto res = convertDeviceValue(b, op, lanes, calc.isFloat() ? calc : lhsElem, outElem, *p);
    if (failed(res))
      return failure();
    return DeviceResults{makeScalarTensor(resType, *res)};
  }

  bool isCmp = (name == "eq" || name == "ne" || name == "ge" || name == "gt" || name == "le" || name == "lt");
  Type compType = promoteArithmeticType(b, lhsElem, rhsElem);
  if (!isCmp && outElem.isFloat() && !compType.isFloat())
    compType = outElem;
  auto a = convertDeviceValue(b, op, lanes, lhsElem, compType, lhs.at(0));
  auto c = convertDeviceValue(b, op, lanes, rhsElem, compType, rhs.at(0));
  if (failed(a) || failed(c))
    return failure();
  if (isCmp) {
    StringRef cmpCode = (name == "ne") ? StringRef("eq") : name;
    auto cmpVal = emitComputedStep(b, op, lanes, cmpCode, {*a, *c}, b.getI1Type(), compType, compType);
    if (failed(cmpVal))
      return failure();
    Value raw = cmpVal->low;
    if (name == "ne")
      raw = arith::SubIOp::create(b, loc, words.constant(1), raw);
    auto res = convertDeviceValue(b, op, lanes, b.getI1Type(), outElem, DeviceValue(raw));
    if (failed(res))
      return failure();
    std::optional<std::pair<int64_t, int64_t>> outB;
    if (lhsB && rhsB) {
      auto [l0, h0] = *lhsB;
      auto [l1, h1] = *rhsB;
      if (name == "ge")
        outB = {l0 >= h1 ? 1 : 0, h0 >= l1 ? 1 : 0};
      else if (name == "gt")
        outB = {l0 > h1 ? 1 : 0, h0 > l1 ? 1 : 0};
      else if (name == "le")
        outB = {h0 <= l1 ? 1 : 0, l0 <= h1 ? 1 : 0};
      else if (name == "lt")
        outB = {h0 < l1 ? 1 : 0, l0 < h1 ? 1 : 0};
      else if (name == "eq")
        outB = {(l0 == h0 && l1 == h1 && l0 == l1) ? 1 : 0, (h0 < l1 || h1 < l0) ? 0 : 1};
      else
        outB = {(h0 < l1 || h1 < l0) ? 1 : 0, (l0 == h0 && l1 == h1 && l0 == l1) ? 0 : 1};
    }
    return DeviceResults{makeScalarTensor(resType, *res, outB)};
  }

  auto stepVal = emitComputedStep(b, op, lanes, name, {*a, *c}, compType, compType, compType);
  if (failed(stepVal))
    return failure();
  auto res = convertDeviceValue(b, op, lanes, compType, outElem, *stepVal);
  if (failed(res))
    return failure();
  std::optional<std::pair<int64_t, int64_t>> outB;
  if (lhsB && rhsB && compType.isInteger()) {
    __int128 l0 = lhsB->first, h0 = lhsB->second, l1 = rhsB->first, h1 = rhsB->second;
    __int128 lo = 0, hi = 0;
    if (name == "add") {
      lo = l0 + l1;
      hi = h0 + h1;
    } else if (name == "sub") {
      lo = l0 - h1;
      hi = h0 - l1;
    } else if (name == "mul") {
      __int128 prods[4] = {l0 * l1, l0 * h1, h0 * l1, h0 * h1};
      lo = *std::min_element(prods, prods + 4);
      hi = *std::max_element(prods, prods + 4);
    }
    if ((name == "add" || name == "sub" || name == "mul") && lo >= INT64_MIN && hi <= INT64_MAX)
      outB = {int64_t(lo), int64_t(hi)};
  }
  (void)trustInt;
  return DeviceResults{makeScalarTensor(resType, *res, outB)};
}

Lowered lowerForeachList(DeviceEmitter &device, OpBuilder &b, Operation *op, StringRef target, const TorchArgs &args) {
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  auto [name, overload] = target.split('.');
  auto lhsOrErr = args.operands(0);
  auto rhsOrErr = args.operands(1);
  if (failed(lhsOrErr) || failed(rhsOrErr))
    return failure();
  ArrayRef<DeviceTensor> lhs = *lhsOrErr, rhs = *rhsOrErr;
  if (lhs.size() != op->getNumResults() || lhs.empty())
    return op->emitOpError("inconsistent foreach list arity");

  SmallVector<ScalarLit> scalarList;
  std::optional<ScalarLit> singleScalar;
  if (overload == "ScalarList") {
    auto list = args.scalarList(1);
    if (failed(list) || list->size() != lhs.size())
      return op->emitOpError("inconsistent foreach scalar list length");
    scalarList = std::move(*list);
  } else if (overload == "List") {
    if (rhs.size() != lhs.size())
      return op->emitOpError("inconsistent foreach tensor list length");
  } else if (overload == "Tensor") {
    if (rhs.size() != 1)
      return op->emitOpError("expected single foreach scalar tensor");
  } else if (overload == "Scalar") {
    singleScalar = args.literalAt(1);
    if (!singleScalar)
      return op->emitOpError("missing foreach scalar argument");
  } else {
    return op->emitOpError("unknown foreach overload ") << target;
  }

  std::optional<ScalarLit> alpha;
  if (name == "add" || name == "sub")
    alpha = summandScale(args.literalAt(2), false);

  DeviceResults out;
  for (size_t slot = 0; slot < lhs.size(); ++slot) {
    Type resType = op->getResult(slot).getType();
    Type resElem = getElementTypeOrSelf(resType);
    const DeviceTensor &x = lhs[slot];
    Type xElem = getElementTypeOrSelf(x.logical);
    DeviceTensor y;
    if (overload == "Tensor" || overload == "List") {
      y = rhs[overload == "List" ? slot : 0];
    } else {
      const ScalarLit &lit = overload == "ScalarList" ? scalarList[slot] : *singleScalar;
      auto cval = emitTypedConstant(b, op, lanes, resElem, lit);
      if (failed(cval))
        return failure();
      y.logical = RankedTensorType::get({}, resElem);
      y.capacity = 1;
      y.append(*cval);
    }
    Type yElem = getElementTypeOrSelf(y.logical);
    auto stepRes = emitPointwiseStaticOrDynamic(b, device, op, {&x, &y}, resType, [&](ArrayRef<DeviceValue> args) -> FailureOr<DeviceValue> {
      auto ax = convertDeviceValue(b, op, lanes, xElem, resElem, args[0]);
      auto ay = convertDeviceValue(b, op, lanes, yElem, resElem, args[1]);
      if (failed(ax) || failed(ay))
        return failure();
      DeviceValue other = *ay;
      if (alpha) {
        auto aConst = emitTypedConstant(b, op, lanes, resElem, *alpha);
        if (failed(aConst))
          return failure();
        auto scaled = emitComputedStep(b, op, lanes, "mul", {other, *aConst}, resElem, resElem, resElem);
        if (failed(scaled))
          return failure();
        other = *scaled;
      }
      StringRef opCode = (name == "add") ? "add" : (name == "sub") ? "sub" : (name == "mul") ? "mul" : "div";
      return emitComputedStep(b, op, lanes, opCode, {*ax, other}, resElem, resElem, resElem);
    });
    if (failed(stepRes))
      return failure();
    out.push_back(std::move(*stepRes));
  }
  return out;
}

Lowered lowerExtremumDim(DeviceEmitter &device, OpBuilder &b, Operation *op, ArrayRef<DeviceTensor> inputs,
                         const TorchArgs &args, bool maximum, Type valType, Type idxType) {
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  const DeviceTensor &input = inputs.front();
  auto inType = dyn_cast<RankedTensorType>(input.logical);
  if (!inType || !inType.hasStaticShape())
    return op->emitOpError("expected static tensor for extremum");
  Type elem = inType.getElementType();
  Type iElem = getElementTypeOrSelf(idxType);
  auto dimOrErr = args.integer(1, 0, /*trustIntegers=*/true);
  auto keepOrErr = args.integer(2, 0, /*trustIntegers=*/true);
  if (failed(dimOrErr) || failed(keepOrErr))
    return failure();
  int64_t rawDim = *dimOrErr;
  bool keep = (*keepOrErr != 0);

  if (inType.getRank() == 0) {
    if (rawDim != -1 && rawDim != 0)
      return op->emitOpError("invalid scalar reduction dimension");
    DeviceTensor idxOut;
    idxOut.logical = idxType;
    idxOut.capacity = 1;
    auto z = emitTypedConstant(b, op, lanes, iElem, {ScalarLit::Int, false, 0, 0.0});
    if (failed(z))
      return failure();
    idxOut.append(*z);
    DeviceTensor valOut = input;
    valOut.logical = valType;
    valOut.storage.clear();
    valOut.dynamicPerm.clear();
    return DeviceResults{std::move(valOut), std::move(idxOut)};
  }

  auto dOrErr = normalizeAxis(op, rawDim, inType.getRank());
  if (failed(dOrErr))
    return failure();
  int64_t d = *dOrErr;
  auto inShape = inType.getShape();
  int64_t sliceSize = inShape[d];
  if (sliceSize <= 0)
    return op->emitOpError("empty selection dimension");
  SmallVector<int64_t> outDims(inShape);
  if (keep)
    outDims[d] = 1;
  else
    outDims.erase(outDims.begin() + d);
  int64_t outCap = llvm::is_contained(outDims, 0) ? 0 : 1;
  for (int64_t s : outDims)
    outCap *= s;

  DeviceTensor valuesOut, indicesOut;
  valuesOut.logical = RankedTensorType::get(outDims, elem);
  valuesOut.capacity = outCap;
  indicesOut.logical = RankedTensorType::get(outDims, iElem);
  indicesOut.capacity = outCap;
  if (!outCap)
    return DeviceResults{std::move(valuesOut), std::move(indicesOut)};

  bool isFloat = isa<FloatType>(elem);
  bool isF64 = elem.isF64();
  Type cmpElem = (elem.isF16() || elem.isBF16() || compactFloat(elem)) ? Type(b.getF32Type()) : elem;
  DeviceFloat fp(b, loc, lanes);
  DeviceDouble dbl(b, loc, lanes);

  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t live = std::min(lanes, outCap - start);
    SmallVector<SmallVector<int64_t>> origins;
    for (int64_t i = 0; i < live; ++i) {
      auto p = coordinates(start + i, outDims);
      if (!keep)
        p.insert(p.begin() + d, 0);
      origins.push_back(std::move(p));
    }
    DeviceValue bestRaw, bestCmp, bestIdx;
    Value accNotNaN;
    for (int64_t j = 0; j < sliceSize; ++j) {
      SmallVector<int64_t> offsets;
      offsets.reserve(lanes);
      for (auto &p : origins) {
        p[d] = j;
        auto flat = flatten(p, inShape);
        if (failed(flat))
          return op->emitOpError("invalid extremum coordinate");
        offsets.push_back(*flat);
      }
      if (int64_t(offsets.size()) < lanes)
        offsets.append(lanes - offsets.size(), offsets.front());
      DeviceValue candRaw = input.read(device.moves, loc, offsets);
      auto candCmpOrErr = convertDeviceValue(b, op, lanes, elem, cmpElem, candRaw);
      if (failed(candCmpOrErr))
        return failure();
      DeviceValue candCmp = *candCmpOrErr;
      auto idxConst = emitTypedConstant(b, op, lanes, iElem, {ScalarLit::Int, j != 0, j, double(j)});
      if (failed(idxConst))
        return failure();
      Value candNotNaN = words.constant(1);
      if (isFloat) {
        Value isNaN;
        if (isF64) {
          auto n = dbl.scalar(op, "isnan", {candCmp});
          if (failed(n))
            return failure();
          isNaN = n->low;
        } else {
          isNaN = fp.isNaN(candCmp.low);
        }
        candNotNaN = arith::SubIOp::create(b, loc, words.constant(1), isNaN);
      }
      if (j == 0) {
        bestRaw = candRaw;
        bestCmp = candCmp;
        bestIdx = *idxConst;
        accNotNaN = candNotNaN;
        continue;
      }
      Value better;
      if (isF64) {
        auto ord = dbl.scalar(op, maximum ? "gt" : "lt", {candCmp, bestCmp});
        if (failed(ord))
          return failure();
        better = ord->low;
      } else {
        better = maximum ? words.less(bestCmp, candCmp, elem.isUnsignedInteger())
                         : words.less(candCmp, bestCmp, elem.isUnsignedInteger());
      }
      if (isFloat) {
        Value candIsNaN = arith::SubIOp::create(b, loc, words.constant(1), candNotNaN);
        Value want = arith::SelectOp::create(b, loc, words.mask(candIsNaN), words.constant(1), better);
        better = arith::MulIOp::create(b, loc, accNotNaN, want);
      }
      Value mask = words.mask(better);
      bestRaw = words.select(mask, candRaw, bestRaw);
      bestCmp = words.select(mask, candCmp, bestCmp);
      bestIdx = words.select(mask, *idxConst, bestIdx);
      accNotNaN = arith::SelectOp::create(b, loc, mask, candNotNaN, accNotNaN);
    }
    valuesOut.append(bestRaw);
    indicesOut.append(bestIdx);
  }
  return DeviceResults{std::move(valuesOut), std::move(indicesOut)};
}

Lowered lowerPartitions(DeviceEmitter &device, OpBuilder &b, Operation *op, StringRef name,
                        const DeviceTensor &input, const TorchArgs &args, bool trustInt) {
  auto inType = dyn_cast<RankedTensorType>(input.logical);
  if (!inType || !inType.hasStaticShape())
    return op->emitOpError("expected static tensor for split/unbind/chunk");
  bool drop = (name == "unbind");
  auto dimOrErr = args.integer(drop ? 1 : 2, 0, trustInt);
  if (failed(dimOrErr))
    return failure();
  auto dOrErr = normalizeAxis(op, *dimOrErr, inType.getRank());
  if (failed(dOrErr))
    return failure();
  int64_t d = *dOrErr;
  auto inShape = inType.getShape();
  int64_t n = inShape[d];
  unsigned resultCount = op->getNumResults();
  SmallVector<int64_t> lengths;
  if (name == "split_with_sizes" || (name == "split" && args.value(1) && args.value(1).get("as_ints"))) {
    auto list = args.intList(1, trustInt);
    if (failed(list))
      return failure();
    lengths = std::move(*list);
  } else {
    int64_t count = drop ? 1 : 0;
    if (!drop) {
      auto c = args.integer(1, 0, trustInt);
      if (failed(c))
        return failure();
      count = *c;
    }
    if (count < 0 || (!count && (n || name == "chunk")))
      return op->emitOpError("invalid split size");
    if (drop) {
      if (n != int64_t(resultCount))
        return op->emitOpError("unbind width mismatch");
      lengths.assign(resultCount, 1);
    } else if (!n) {
      if (resultCount != unsigned(name == "chunk" ? count : 1))
        return op->emitOpError("empty split arity mismatch");
      lengths.assign(resultCount, 0);
    } else {
      int64_t width = name == "chunk" ? 1 + (n - 1) / count : count;
      if (1 + (n - 1) / width != int64_t(resultCount))
        return op->emitOpError("split arity mismatch");
      lengths.assign(resultCount, width);
      lengths.back() = 1 + (n - 1) % width;
    }
  }
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  DeviceResults views;
  int64_t start = 0;
  for (int64_t len : lengths) {
    if (len < 0 || len > n - start)
      return op->emitOpError("invalid split boundary");
    SmallVector<int64_t> dims(inShape);
    if (drop)
      dims.erase(dims.begin() + d);
    else
      dims[d] = len;
    int64_t cap = llvm::is_contained(dims, 0) ? 0 : 1;
    for (int64_t s : dims)
      cap *= s;
    DeviceTensor view;
    view.logical = RankedTensorType::get(dims, inType.getElementType());
    view.capacity = cap;
    SmallVector<int64_t> offsets;
    offsets.reserve(cap);
    for (int64_t i = 0; i < cap; ++i) {
      auto p = coordinates(i, dims);
      if (drop)
        p.insert(p.begin() + d, start);
      else
        p[d] += start;
      auto flat = flatten(p, inShape);
      if (failed(flat))
        return op->emitOpError("invalid partition coordinate");
      offsets.push_back(*flat);
      if (!input.storage.empty())
        view.storage.push_back(input.storage[*flat]);
    }
    for (int64_t s = 0; s < cap; s += lanes) {
      int64_t live = std::min(lanes, cap - s);
      SmallVector<int64_t> chunk(offsets.begin() + s, offsets.begin() + s + live);
      if (live < lanes)
        chunk.append(lanes - live, chunk.front());
      view.append(input.read(device.moves, loc, chunk));
    }
    views.push_back(std::move(view));
    start += len;
  }
  if (start != n || views.size() != resultCount)
    return op->emitOpError("incomplete partition split");
  return views;
}

Lowered lowerReduction(DeviceEmitter &device, OpBuilder &b, Operation *op, StringRef name,
                       const DeviceTensor &input, ArrayRef<int64_t> rawDims, bool keepdim, Type resType) {
  auto inType = dyn_cast<RankedTensorType>(input.logical);
  if (!inType || !inType.hasStaticShape())
    return op->emitOpError("expected static tensor for reduction");
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  auto inShape = inType.getShape();
  int64_t rank = inShape.size();
  SmallVector<int64_t> axes;
  if (rawDims.empty()) {
    axes.resize(rank);
    std::iota(axes.begin(), axes.end(), 0);
  } else {
    for (int64_t a : rawDims) {
      auto na = normalizeAxis(op, a, rank);
      if (failed(na))
        return failure();
      axes.push_back(*na);
    }
    llvm::sort(axes);
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end())
      return op->emitOpError("duplicate reduction axis");
  }
  SmallVector<int64_t> redSizes, surviving, outDims;
  int64_t redCount = 1;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (llvm::is_contained(axes, axis)) {
      redSizes.push_back(inShape[axis]);
      redCount *= inShape[axis];
      if (keepdim)
        outDims.push_back(1);
    } else {
      surviving.push_back(axis);
      outDims.push_back(inShape[axis]);
    }
  }
  Type inElem = inType.getElementType();
  Type outElem = getElementTypeOrSelf(resType);
  int64_t outCap = llvm::is_contained(outDims, 0) ? 0 : 1;
  for (int64_t s : outDims)
    outCap *= s;
  DeviceTensor out;
  out.logical = RankedTensorType::get(outDims, outElem);
  out.capacity = outCap;
  if (!outCap)
    return DeviceResults{std::move(out)};

  Type accElem = (name == "amax") ? outElem
                 : outElem.isF64() ? Type(b.getF64Type())
                 : outElem.isFloat() ? Type(b.getF32Type())
                                     : outElem;
  DeviceDouble dbl(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  for (int64_t start = 0; start < outCap; start += lanes) {
    int64_t live = std::min(lanes, outCap - start);
    SmallVector<SmallVector<int64_t>> origins;
    for (int64_t i = 0; i < live; ++i) {
      auto dst = coordinates(start + i, outDims);
      SmallVector<int64_t> src(rank, 0);
      for (size_t idx = 0; idx < surviving.size(); ++idx)
        src[surviving[idx]] = dst[keepdim ? surviving[idx] : idx];
      origins.push_back(std::move(src));
    }
    if (!redCount) {
      // PyTorch: a sum of nothing is 0, a mean of nothing is 0/0 (negative quiet NaN on x86/AVX-512),
      // and amax of nothing has no value. For bf16, PyTorch 2.13 CPU emits 0xFFFF for rank>=1 outputs
      // and 0x7FC0 for 0-D scalar outputs.
      if (name == "amax")
        return op->emitOpError("amax over an axis of length 0 has no value");
      FailureOr<DeviceValue> zeroVal;
      if (name == "mean" && outElem.isBF16()) {
        DeviceWords words(b, loc, lanes);
        zeroVal = DeviceValue(words.constant(outDims.empty() ? 0x7FC0 : 0xFFFF));
      } else {
        bool nan = name == "mean" && outElem.isFloat();
        zeroVal = emitTypedConstant(b, op, lanes, outElem,
                                    {ScalarLit::Float, false, 0, nan ? -std::nan("") : 0.0});
      }
      if (failed(zeroVal))
        return failure();
      out.append(*zeroVal);
      continue;
    }
    DeviceValue acc;
    for (int64_t t = 0; t < redCount; ++t) {
      auto point = coordinates(t, redSizes);
      SmallVector<int64_t> offsets;
      for (auto &src : origins) {
        for (auto [axis, x] : llvm::zip_equal(axes, point))
          src[axis] = x;
        auto flat = flatten(src, inShape);
        if (failed(flat))
          return op->emitOpError("invalid reduction coordinate");
        offsets.push_back(*flat);
      }
      if (int64_t(offsets.size()) < lanes)
        offsets.append(lanes - offsets.size(), offsets.front());
      DeviceValue cur = input.read(device.moves, loc, offsets);
      auto conv = convertDeviceValue(b, op, lanes, inElem, accElem, cur);
      if (failed(conv))
        return failure();
      if (t == 0 && (name == "amax" || !isa<FloatType>(accElem))) {
        acc = *conv;
        continue;
      }
      if (t == 0) {
        // PyTorch's sums start from +0.0, so a sum of -0.0 alone is +0.0
        auto zero = emitTypedConstant(b, op, lanes, accElem, {ScalarLit::Float, false, 0, 0.0});
        if (failed(zero))
          return failure();
        acc = *zero;
      }
      auto next = emitComputedStep(b, op, lanes, name == "amax" ? "max" : "add", {acc, *conv}, accElem, accElem,
                                   accElem);
      if (failed(next))
        return failure();
      acc = *next;
    }
    if (name == "mean") {
      if (accElem.isF64()) {
        auto denom = emitTypedConstant(b, op, lanes, b.getF64Type(), {ScalarLit::Float, true, 0, double(redCount)});
        if (failed(denom))
          return failure();
        auto q = dbl.scalar(op, "div", {acc, *denom});
        if (failed(q))
          return failure();
        acc = *q;
      } else {
        acc = DeviceValue(fp.divide(acc.low, fp.constant(float(redCount))));
      }
    }
    auto fin = convertDeviceValue(b, op, lanes, accElem, outElem, acc);
    if (failed(fin))
      return failure();
    out.append(*fin);
  }
  return DeviceResults{std::move(out)};
}

} // namespace

Lowered DeviceBlock::torchIterate(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto call = cast<kernel::IterateOp>(op);
  auto operatorAttr = call.getProgram().getAs<StringAttr>("operator");
  if (!operatorAttr)
    return op->emitOpError("missing Torch operator name");
  StringRef symbol = operatorAttr.getValue();
  ArrayAttr bindings = call.getBindings();
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  bool trustInt = (controlDepth == 0);

  auto runCore = [&](ArrayRef<DeviceTensor> coreInputs) -> Lowered {
    if (symbol == "torch.ops.higher_order.cond") {
      if (coreInputs.empty() || call.getNumRegions() != 2)
        return op->emitOpError("invalid cond region signature");
      Value take = control(op, coreInputs.front());
      if (!take)
        return op->emitOpError("missing device cond predicate");
      Value zero = zeroBit(b, loc, lanes);
      take = arith::SubIOp::create(b, loc, words.constant(1),
                                   words.equal({take}, {zero}));
      Value skip = arith::SubIOp::create(b, loc, words.constant(1), take);
      auto yes = run(op->getRegion(0).front(), coreInputs.drop_front(), take);
      if (failed(yes))
        return failure();
      auto no = run(op->getRegion(1).front(), coreInputs.drop_front(), skip);
      if (failed(no))
        return failure();
      if (yes->size() != op->getNumResults() || no->size() != op->getNumResults())
        return op->emitOpError("inconsistent cond branch result arity");
      DeviceResults out;
      for (auto [slot, v] : llvm::enumerate(op->getResults())) {
        auto j = join(op, shapes[index.ids.at(v)].type, take, (*yes)[slot], (*no)[slot]);
        if (failed(j))
          return failure();
        out.push_back(std::move(*j));
      }
      return out;
    }

    if (symbol == "torch.ops.higher_order.while_loop") {
      if (sequenceCapacity < 0 || call.getNumRegions() != 2)
        return op->emitOpError("unresolved sequence capacity or regions for while_loop");
      size_t carried = op->getNumResults();
      if (coreInputs.size() < carried)
        return op->emitOpError("while_loop fewer inputs than carries");
      DeviceResults state(coreInputs.begin(), coreInputs.end());
      Value active = words.constant(1);
      Value zero = zeroBit(b, loc, lanes);
      auto condBit = [&](const DeviceTensor &cond) -> FailureOr<Value> {
        Value c = control(op, cond);
        if (!c)
          return op->emitOpError("missing while_loop scalar condition");
        return Value(arith::SubIOp::create(b, loc, words.constant(1), words.equal({c}, {zero})));
      };
      for (int64_t step = 0; step < sequenceCapacity; ++step) {
        auto condOut = run(op->getRegion(0).front(), state, active);
        if (failed(condOut) || condOut->size() != 1)
          return op->emitOpError("invalid while_loop condition block");
        auto bit = condBit(condOut->front());
        if (failed(bit))
          return failure();
        Value stepActive = arith::MulIOp::create(b, loc, active, *bit);
        auto bodyOut = run(op->getRegion(1).front(), state, stepActive);
        if (failed(bodyOut) || bodyOut->size() != carried)
          return op->emitOpError("invalid while_loop body arity");
        for (size_t k = 0; k < carried; ++k) {
          auto j = join(op, shapes[index.ids.at(op->getResult(k))].type, stepActive, (*bodyOut)[k], state[k]);
          if (failed(j))
            return failure();
          state[k] = std::move(*j);
        }
        active = stepActive;
      }
      auto finalCond = run(op->getRegion(0).front(), state, active);
      if (failed(finalCond) || finalCond->size() != 1)
        return op->emitOpError("invalid final while_loop condition block");
      auto bit = condBit(finalCond->front());
      if (failed(bit))
        return failure();
      Value stillActive = arith::MulIOp::create(b, loc, active, *bit);
      device.status.include(b, loc, stillActive, 1, 3);
      return DeviceResults(state.begin(), state.begin() + carried);
    }

    TorchArgs args(op, bindings, coreInputs);
    StringRef target = symbol;
    if (target.consume_front("torch.ops.aten._foreach_"))
      return lowerForeachList(device, b, op, target, args);
    if (target.consume_front("_operator.") && op->getNumResults() == 1)
      return lowerTorchSymbol(*this, device, b, op, target, args, op->getResult(0).getType(), controlDepth);
    if (!target.consume_front("torch.ops.aten."))
      return op->emitOpError("unsupported Torch operator ") << symbol;
    StringRef name = target.split('.').first;

    if (name == "_assert_scalar" || name == "_assert_async") {
      auto predOpt = args.scalarTensor(0, b, op, lanes);
      if (failed(predOpt) || !*predOpt)
        return op->emitOpError("missing assertion predicate");
      const DeviceTensor &pred = **predOpt;
      if (trustInt && pred.scalarBounds && (pred.scalarBounds->first > 0 || pred.scalarBounds->second < 0))
        return DeviceResults{};
      Value zero = zeroBit(b, loc, lanes);
      Value bad = words.equal(pred.at(0), {zero, pred.high.empty() ? Value() : zero});
      device.status.include(b, loc, bad, 1, 2);
      return DeviceResults{};
    }

    if ((name == "chunk" || name == "split" || name == "split_with_sizes" || name == "unbind") && !coreInputs.empty())
      return lowerPartitions(device, b, op, name, coreInputs.front(), args, trustInt);

    if ((name == "max" || name == "min") && op->getNumResults() == 2 && !coreInputs.empty())
      return lowerExtremumDim(device, b, op, coreInputs, args, name == "max", op->getResult(0).getType(),
                              op->getResult(1).getType());

    if (name == "unique_dim" && op->getNumResults() == 3 && !coreInputs.empty()) {
      auto dimOrErr = args.integer(1, 0, trustInt);
      if (failed(dimOrErr))
        return failure();
      auto ordAttr = call.getProgram().getAs<StringAttr>("unique_dim_order");
      bool legacyRank = ordAttr && ordAttr.getValue() == "legacy_rank";
      SmallVector<DeviceShape> outShapes;
      for (auto v : op->getResults())
        outShapes.push_back(shapes[index.ids.at(v)]);
      return lowerTorchUniqueDim(device, op, coreInputs.front(), *dimOrErr, legacyRank, outShapes);
    }

    if ((name == "group_norm" || name == "native_group_norm") && !coreInputs.empty() &&
        getElementTypeOrSelf(op->getResult(0).getType()).isF64()) {
      SmallVector<DeviceShape> outShapes;
      for (auto v : op->getResults())
        outShapes.push_back(shapes[index.ids.at(v)]);
      return lowerTorchGroupNorm(device, op, name, args, outShapes, trustInt);
    }

    if (op->getNumResults() != 1)
      return op->emitOpError("unhandled multi-result Torch operator ") << symbol;

    Type resType = op->getResult(0).getType();
    Type resElem = getElementTypeOrSelf(resType);

    if (name == "sym_size") {
      if (coreInputs.empty())
        return op->emitOpError("missing sym_size operand");
      auto dimOrErr = args.integer(1, 0, trustInt);
      if (failed(dimOrErr))
        return failure();
      const DeviceTensor &src = coreInputs.front();
      auto sType = dyn_cast<RankedTensorType>(src.logical);
      if (!sType)
        return op->emitOpError("sym_size on unranked tensor");
      auto dOrErr = normalizeAxis(op, *dimOrErr, sType.getRank());
      if (failed(dOrErr))
        return failure();
      int64_t axis = *dOrErr;
      DeviceValue val = tensorDimAt(src, axis, words);
      std::optional<std::pair<int64_t, int64_t>> outB;
      if (!sType.isDynamicDim(axis))
        outB = {sType.getDimSize(axis), sType.getDimSize(axis)};
      else if (size_t(axis) < src.dimBounds.size())
        outB = src.dimBounds[axis];
      auto converted = convertDeviceValue(b, op, lanes, b.getI64Type(), resElem, val);
      if (failed(converted))
        return failure();
      return DeviceResults{makeScalarTensor(resType, *converted, outB)};
    }

    if (name == "scalar_tensor") {
      auto valOpt = args.scalarTensor(0, b, op, lanes, resElem);
      if (failed(valOpt) || !*valOpt)
        return op->emitOpError("missing scalar_tensor value");
      Type srcElem = getElementTypeOrSelf((*valOpt)->logical);
      auto conv = convertDeviceValue(b, op, lanes, srcElem, resElem, (*valOpt)->at(0));
      if (failed(conv))
        return failure();
      return DeviceResults{makeScalarTensor(resType, *conv, (*valOpt)->scalarBounds)};
    }

    if (name == "zeros" || name == "ones" || name == "full" ||
        name == "zeros_like" || name == "ones_like" || name == "full_like") {
      ScalarLit fill{ScalarLit::Float, !name.starts_with("zeros"), int64_t(name.starts_with("ones")),
                     name.starts_with("ones") ? 1.0 : 0.0};
      if (name.starts_with("full")) {
        auto lit = args.constScalar(1, trustInt);
        if (failed(lit) || !*lit)
          return op->emitOpError("expected constant fill value for ") << symbol;
        fill = **lit;
      }
      if (name.ends_with("_like")) {
        if (coreInputs.empty())
          return op->emitOpError("missing *_like input");
        const DeviceTensor &ref = coreInputs.front();
        auto refRt = dyn_cast<RankedTensorType>(ref.logical);
        if (!refRt)
          return op->emitOpError("expected ranked tensor for *_like");
        Type dstType = RankedTensorType::get(refRt.getShape(), resElem);
        auto out = fillConstantTensor(b, op, lanes, dstType, ref.capacity, ref.dimensions, ref.dimBounds, fill);
        if (failed(out))
          return failure();
        return DeviceResults{std::move(*out)};
      }
      auto dimsOrErr = args.intList(0, trustInt);
      if (failed(dimsOrErr))
        return failure();
      int64_t cap = llvm::is_contained(*dimsOrErr, 0) ? 0 : 1;
      for (int64_t d : *dimsOrErr)
        cap *= d;
      auto out = fillConstantTensor(b, op, lanes, RankedTensorType::get(*dimsOrErr, resElem), cap, {}, {}, fill);
      if (failed(out))
        return failure();
      return DeviceResults{std::move(*out)};
    }

    if (coreInputs.empty())
      return op->emitOpError("missing tensor operand for ") << symbol;
    // The first operand can be a number, as in pow(2, x) or in a decomposition such as sub(1, x).
    std::optional<DeviceTensor> number;
    if (auto lit = args.literalAt(0)) {
      Type elem = resElem.isInteger(1) ? getElementTypeOrSelf(coreInputs.front().logical) : resElem;
      if (resElem.isInteger(1) && lit->kind == ScalarLit::Float && !isa<FloatType>(elem))
        elem = literalNaturalType(b, *lit);
      auto made = args.tensorOrScalar(0, b, op, lanes, elem);
      if (failed(made) || !*made)
        return op->emitOpError("invalid number for the first operand of ") << symbol;
      number = std::move(**made);
    }
    const DeviceTensor &self = number ? *number : coreInputs.front();

    if (name == "nonzero") {
      auto inRt = dyn_cast<RankedTensorType>(self.logical);
      if (!inRt || !inRt.hasStaticShape())
        return op->emitOpError("expected static ranked tensor for nonzero");
      auto rShape = shapes[index.ids.at(op->getResult(0))];
      int64_t rank = inRt.getRank();
      if (rShape.capacity < 0) {
        if (rank && self.capacity > std::numeric_limits<int64_t>::max() / rank)
          return op->emitOpError("nonzero coordinate capacity overflow");
        rShape.capacity = rank * self.capacity;
      }
      SmallVector<DeviceValue> outVecs, dims;
      if (failed(device.compact(op, {self}, rShape, outVecs, dims, /*rowMajor=*/true)))
        return failure();
      DeviceTensor out;
      out.logical = rShape.type;
      out.capacity = rShape.capacity;
      for (const DeviceValue &v : outVecs)
        out.append(v);
      out.dimensions = std::move(dims);
      out.dimBounds = {{0, self.capacity}, {rank, rank}};
      return DeviceResults{std::move(out)};
    }

    if (name == "alias" || name == "detach" || name == "detach_")
      return DeviceResults{self};

    if (name == "clone" || name == "contiguous" || name == "lift_fresh_copy") {
      if (name == "contiguous") {
        bool isContig = self.dynamicPerm.empty();
        for (size_t i = 0; i < self.storage.size() && isContig; ++i)
          isContig = self.storage[i] == int64_t(i);
        if (isContig)
          return DeviceResults{self};
      }
      DeviceTensor out = self;
      out.storage.clear();
      out.dynamicPerm.clear();
      return DeviceResults{std::move(out)};
    }

    if (name == "view" || name == "reshape" || name == "_unsafe_view" || name == "flatten") {
      auto rt = dyn_cast<RankedTensorType>(self.logical);
      if (!rt || !rt.hasStaticShape())
        return op->emitOpError("expected static tensor for view/reshape");
      FailureOr<SmallVector<int64_t>> reqOrErr = failure();
      if (name == "flatten") {
        SmallVector<int64_t> joined(rt.getShape());
        if (joined.empty())
          joined.push_back(1);
        auto lo = args.integer(1, 0, trustInt), hi = args.integer(2, -1, trustInt);
        if (failed(lo) || failed(hi))
          return failure();
        auto first = normalizeAxis(op, *lo, joined.size()), last = normalizeAxis(op, *hi, joined.size());
        if (failed(first) || failed(last) || *last < *first)
          return op->emitOpError("invalid flatten axes");
        for (int64_t at = *last; at > *first; --at) {
          joined[at - 1] *= joined[at];
          joined.erase(joined.begin() + at);
        }
        reqOrErr = std::move(joined);
      } else {
        reqOrErr = args.intList(1, trustInt);
      }
      if (failed(reqOrErr))
        return failure();
      auto resolved = ir::resolveReshape(rt.getShape(), *reqOrErr, true);
      if (failed(resolved))
        return op->emitOpError("invalid Torch reshape target");
      DeviceTensor out = self;
      out.logical = RankedTensorType::get(*resolved, rt.getElementType());
      if (!canStaticView(self, *resolved)) {
        if (name != "reshape" && name != "flatten" && ir::updatesStorage(op))
          return op->emitOpError("incompatible view strides");
        out.storage.clear();
      }
      return DeviceResults{std::move(out)};
    }

    if (name == "permute" || name == "t" || name == "transpose") {
      auto rt = dyn_cast<RankedTensorType>(self.logical);
      if (!rt)
        return op->emitOpError("expected ranked tensor for transpose/permute");
      int64_t rank = rt.getRank();
      SmallVector<int64_t> order(rank);
      std::iota(order.begin(), order.end(), 0);
      if (name == "permute") {
        auto listOrErr = args.intList(1, trustInt);
        if (failed(listOrErr) || int64_t(listOrErr->size()) != rank)
          return op->emitOpError("invalid permute axes");
        SmallVector<bool> seen(rank, false);
        for (int64_t i = 0; i < rank; ++i) {
          auto na = normalizeAxis(op, (*listOrErr)[i], rank);
          if (failed(na) || seen[*na])
            return op->emitOpError("invalid permute axis");
          seen[*na] = true;
          order[i] = *na;
        }
      } else if (name == "t") {
        if (rank < 2)
          return DeviceResults{self};
        if (rank != 2)
          return op->emitOpError("aten.t expects <= 2D tensor");
        std::swap(order[0], order[1]);
      } else {
        auto aOrErr = args.integer(1, 0, trustInt);
        auto bOrErr = args.integer(2, 0, trustInt);
        if (failed(aOrErr) || failed(bOrErr))
          return failure();
        auto a = normalizeAxis(op, *aOrErr, rank);
        auto c = normalizeAxis(op, *bOrErr, rank);
        if (failed(a) || failed(c))
          return failure();
        std::swap(order[*a], order[*c]);
      }

      if (!rt.hasStaticShape()) {
        SmallVector<int64_t> dstDims(rank);
        for (int64_t i = 0; i < rank; ++i)
          dstDims[i] = rt.getDimSize(order[i]);
        DeviceTensor out;
        out.logical = RankedTensorType::get(dstDims, rt.getElementType());
        remapDynamic(loc, self, out, order, /*invert=*/false);
        if (!self.dynamicPerm.empty()) {
          for (int64_t i = 0; i < rank; ++i)
            out.dynamicPerm.push_back(self.dynamicPerm[order[i]]);
        } else {
          out.dynamicPerm = std::move(order);
        }
        return DeviceResults{std::move(out)};
      }

      SmallVector<int64_t> dstDims(rank);
      for (int64_t i = 0; i < rank; ++i)
        dstDims[i] = rt.getDimSize(order[i]);
      DeviceTensor out;
      out.logical = RankedTensorType::get(dstDims, rt.getElementType());
      out.capacity = self.capacity;
      SmallVector<int64_t> permutation, srcCoord(rank);
      for (int64_t i = 0; i < self.capacity; ++i) {
        auto pos = coordinates(i, dstDims);
        for (auto [axis, at] : llvm::zip_equal(order, pos))
          srcCoord[axis] = at;
        auto flat = flatten(srcCoord, rt.getShape());
        if (failed(flat))
          return op->emitOpError("invalid transpose offset");
        permutation.push_back(*flat);
        out.storage.push_back(self.storage.empty() ? *flat : self.storage[*flat]);
      }
      remap(loc, self, out, permutation);
      return DeviceResults{std::move(out)};
    }

    if (name == "squeeze" || name == "unsqueeze") {
      auto rt = dyn_cast<RankedTensorType>(self.logical);
      if (!rt || !rt.hasStaticShape())
        return op->emitOpError("expected static tensor for squeeze/unsqueeze");
      SmallVector<int64_t> dims(rt.getShape());
      if (name == "squeeze") {
        SmallVector<int64_t> reqDims;
        if (target == "squeeze.default") {
          reqDims.resize(dims.size());
          std::iota(reqDims.begin(), reqDims.end(), 0);
        } else {
          auto l = args.intList(1, trustInt);
          if (failed(l))
            return failure();
          reqDims = std::move(*l);
        }
        SmallVector<bool> drop(dims.size(), false);
        for (int64_t a : reqDims) {
          auto na = normalizeAxis(op, a, dims.size());
          if (failed(na))
            return failure();
          drop[*na] = true;
        }
        for (size_t k = dims.size(); k-- > 0;)
          if (drop[k] && dims[k] == 1)
            dims.erase(dims.begin() + k);
      } else {
        auto dOrErr = args.integer(1, 0, trustInt);
        if (failed(dOrErr))
          return failure();
        auto na = normalizeAxis(op, *dOrErr, dims.size() + 1);
        if (failed(na))
          return failure();
        dims.insert(dims.begin() + *na, 1);
      }
      DeviceTensor out = self;
      out.logical = RankedTensorType::get(dims, rt.getElementType());
      return DeviceResults{std::move(out)};
    }

    if (name == "select" || name == "slice" || name == "narrow") {
      auto rt = dyn_cast<RankedTensorType>(self.logical);
      if (!rt || !rt.hasStaticShape())
        return op->emitOpError("expected static tensor for select/slice");
      auto inShape = rt.getShape();
      auto dOrErr = args.integer(1, 0, trustInt);
      if (failed(dOrErr))
        return failure();
      auto dAxis = normalizeAxis(op, *dOrErr, inShape.size());
      if (failed(dAxis))
        return failure();
      int64_t d = *dAxis, size = inShape[d];
      bool isSelect = (name == "select");
      SmallVector<int64_t> dims(inShape);
      int64_t start = 0, stride = 1;
      if (isSelect) {
        auto idxOrErr = args.integer(2, 0, trustInt);
        if (failed(idxOrErr))
          return failure();
        auto nIdx = normalizeAxis(op, *idxOrErr, size);
        if (failed(nIdx))
          return failure();
        start = *nIdx;
        dims.erase(dims.begin() + d);
      } else if (name == "narrow") {
        auto from = args.integer(2, 0, trustInt), length = args.integer(3, 0, trustInt);
        if (failed(from) || failed(length))
          return failure();
        start = *from < 0 ? *from + size : *from;
        if (start < 0 || *length < 0 || start > size - *length)
          return op->emitOpError("narrow outside its axis");
        dims[d] = *length;
      } else {
        auto sOrErr = args.integer(2, 0, trustInt);
        auto eOrErr = args.integer(3, size, trustInt);
        auto stOrErr = args.integer(4, 1, trustInt);
        if (failed(sOrErr) || failed(eOrErr) || failed(stOrErr) || *stOrErr < 1)
          return op->emitOpError("invalid slice bounds or stride");
        auto clampIdx = [&](int64_t v) { return std::clamp<int64_t>(v < 0 ? v + size : v, 0, size); };
        start = clampIdx(*sOrErr);
        int64_t end = clampIdx(*eOrErr);
        stride = *stOrErr;
        dims[d] = end <= start ? 0 : 1 + (end - start - 1) / stride;
      }
      int64_t cap = llvm::is_contained(dims, 0) ? 0 : 1;
      for (int64_t v : dims)
        cap *= v;
      DeviceTensor out;
      out.logical = RankedTensorType::get(dims, rt.getElementType());
      out.capacity = cap;
      SmallVector<int64_t> offsets;
      for (int64_t i = 0; i < cap; ++i) {
        auto p = coordinates(i, dims);
        if (isSelect)
          p.insert(p.begin() + d, start);
        else
          p[d] = start + p[d] * stride;
        auto flat = flatten(p, inShape);
        if (failed(flat))
          return op->emitOpError("invalid select/slice offset");
        offsets.push_back(*flat);
        if (!self.storage.empty())
          out.storage.push_back(self.storage[*flat]);
      }
      for (int64_t s = 0; s < cap; s += lanes) {
        int64_t live = std::min(lanes, cap - s);
        SmallVector<int64_t> chunk(offsets.begin() + s, offsets.begin() + s + live);
        if (live < lanes)
          chunk.append(lanes - live, chunk.front());
        out.append(self.read(device.moves, loc, chunk));
      }
      return DeviceResults{std::move(out)};
    }

    if (name == "expand") {
      auto rt = dyn_cast<RankedTensorType>(self.logical);
      if (!rt || !rt.hasStaticShape())
        return op->emitOpError("expected static tensor for expand");
      auto dimsOrErr = args.intList(1, trustInt);
      if (failed(dimsOrErr))
        return failure();
      SmallVector<int64_t> dims = std::move(*dimsOrErr);
      auto inShape = rt.getShape();
      if (dims.size() < inShape.size())
        return op->emitOpError("too few expansion axes");
      for (size_t k = 0; k < inShape.size(); ++k) {
        int64_t &dst = dims[dims.size() - inShape.size() + k];
        if (dst == -1)
          dst = inShape[k];
        if (dst != inShape[k] && inShape[k] != 1)
          return op->emitOpError("incompatible expand size");
      }
      int64_t cap = llvm::is_contained(dims, 0) ? 0 : 1;
      for (int64_t v : dims)
        cap *= v;
      DeviceTensor out;
      out.logical = RankedTensorType::get(dims, rt.getElementType());
      out.capacity = cap;
      for (int64_t s = 0; s < cap; s += lanes) {
        int64_t live = std::min(lanes, cap - s);
        auto chunk = broadcastOffsets(inShape, dims, s, live);
        if (live < lanes)
          chunk.append(lanes - live, chunk.front());
        out.append(self.read(device.moves, loc, chunk));
      }
      return DeviceResults{std::move(out)};
    }

    if (name == "cat") {
      auto listOrErr = args.operands(0);
      auto axisOrErr = args.integer(1, 0, trustInt);
      if (failed(listOrErr) || failed(axisOrErr) || listOrErr->empty())
        return op->emitOpError("invalid cat arguments");
      // PyTorch promotes the parts to the result type first; each part is converted on its own
      SmallVector<DeviceTensor, 2> promoted;
      for (const DeviceTensor &part : *listOrErr) {
        auto converted = convertDeviceTensor(b, op, lanes, part, resElem);
        if (failed(converted))
          return failure();
        promoted.push_back(std::move(*converted));
      }
      ArrayRef<DeviceTensor> parts = promoted;
      auto firstType = dyn_cast<RankedTensorType>(parts.front().logical);
      if (!firstType || !firstType.hasStaticShape())
        return op->emitOpError("expected static tensors for cat");
      auto dAxis = normalizeAxis(op, *axisOrErr, firstType.getRank());
      if (failed(dAxis))
        return failure();
      int64_t axis = *dAxis;
      SmallVector<int64_t> outDims(firstType.getShape());
      outDims[axis] = 0;
      SmallVector<int64_t> splitStarts;
      for (const DeviceTensor &part : parts) {
        auto pt = dyn_cast<RankedTensorType>(part.logical);
        if (!pt || !pt.hasStaticShape() || pt.getRank() != firstType.getRank())
          return op->emitOpError("incompatible cat part");
        for (int64_t k = 0; k < firstType.getRank(); ++k)
          if (k != axis && pt.getDimSize(k) != outDims[k])
            return op->emitOpError("incompatible cat dimensions");
        splitStarts.push_back(outDims[axis]);
        outDims[axis] += pt.getDimSize(axis);
      }
      int64_t cap = llvm::is_contained(outDims, 0) ? 0 : 1;
      for (int64_t v : outDims)
        cap *= v;
      DeviceTensor out;
      out.logical = RankedTensorType::get(outDims, resElem);
      out.capacity = cap;
      for (int64_t start = 0; start < cap; start += lanes) {
        int64_t live = std::min(lanes, cap - start);
        SmallVector<std::pair<int64_t, int64_t>> refs;
        for (int64_t i = 0; i < live; ++i) {
          auto p = coordinates(start + i, outDims);
          size_t partIdx = 0;
          while (partIdx + 1 < parts.size() &&
                 p[axis] >= splitStarts[partIdx + 1])
            ++partIdx;
          p[axis] -= splitStarts[partIdx];
          auto partShape = cast<RankedTensorType>(parts[partIdx].logical).getShape();
          auto flat = flatten(p, partShape);
          if (failed(flat))
            return op->emitOpError("invalid cat coordinate");
          refs.emplace_back(int64_t(partIdx), *flat);
        }
        if (int64_t(refs.size()) < lanes)
          refs.append(lanes - refs.size(), refs.front());
        out.append(device.assemble(loc, parts, refs));
      }
      return DeviceResults{std::move(out)};
    }

    if (name == "mm" || name == "bmm" || name == "matmul" || name == "addmm") {
      SmallVector<DeviceValue> outVecs;
      auto rShape = shapes[index.ids.at(op->getResult(0))];
      if (name == "addmm") {
        if (coreInputs.size() < 3)
          return op->emitOpError("addmm needs 3 tensor inputs");
        double beta = 1.0, alpha = 1.0;
        for (auto [slot, factor] : {std::pair(3, &beta), std::pair(4, &alpha)})
          if (auto lit = args.constScalar(slot, trustInt); succeeded(lit) && *lit) {
            *factor = (*lit)->asDouble();
            if ((*lit)->kind == ScalarLit::Int && int64_t(*factor) != (*lit)->ival)
              return op->emitOpError("has an integer factor that a double cannot hold");
          }
        if (failed(device.contractMatrix(op, {coreInputs[1], coreInputs[2]}, &coreInputs[0], alpha, beta, rShape,
                                         outVecs)))
          return failure();
      } else {
        if (coreInputs.size() < 2)
          return op->emitOpError("matrix product needs 2 inputs");
        if (failed(device.contractMatrix(op, {coreInputs[0], coreInputs[1]}, nullptr, 1.0, 0.0, rShape, outVecs)))
          return failure();
      }
      DeviceTensor out;
      out.logical = rShape.type;
      out.capacity = rShape.capacity;
      for (const DeviceValue &v : outVecs)
        out.append(v);
      return DeviceResults{std::move(out)};
    }

    if (name == "linear") {
      auto weightType = coreInputs.size() < 2 ? RankedTensorType() : dyn_cast<RankedTensorType>(coreInputs[1].logical);
      if (!weightType || weightType.getRank() != 2)
        return op->emitOpError("expected a matrix of weights");
      auto rShape = shapes[index.ids.at(op->getResult(0))];
      SmallVector<DeviceValue> values;
      if (failed(device.contractMatrix(op, coreInputs.take_front(2), coreInputs.size() > 2 ? &coreInputs[2] : nullptr,
                                       1.0, 1.0, rShape, values, /*transposed=*/true)))
        return failure();
      DeviceTensor out;
      out.logical = rShape.type;
      out.capacity = rShape.capacity;
      for (const DeviceValue &v : values)
        out.append(v);
      return DeviceResults{std::move(out)};
    }

    if (name == "_softmax" || name == "_log_softmax") {
      auto dOrErr = args.integer(1, -1, trustInt);
      if (failed(dOrErr))
        return failure();
      auto rShape = shapes[index.ids.at(op->getResult(0))];
      SmallVector<DeviceValue> outVecs;
      if (failed(device.probabilityAxis(op, self, rShape, *dOrErr, /*flatten=*/false,
                                        /*logarithmic=*/name == "_log_softmax", outVecs, /*torch=*/true)))
        return failure();
      DeviceTensor out;
      out.logical = rShape.type;
      out.capacity = rShape.capacity;
      for (const DeviceValue &v : outVecs)
        out.append(v);
      return DeviceResults{std::move(out)};
    }

    if (name == "sum" || name == "mean" || name == "amax") {
      // sum(self, *, dtype) reduces every axis; with a dtype, PyTorch converts the input first, then reduces
      bool every = name != "amax" && target == (name + ".default").str();
      auto dimsOrErr = every ? FailureOr<SmallVector<int64_t>>(SmallVector<int64_t>{}) : args.intList(1, trustInt);
      auto keepOrErr = every ? FailureOr<int64_t>(0) : args.integer(2, 0, trustInt);
      if (failed(dimsOrErr) || failed(keepOrErr))
        return failure();
      auto input = name == "amax" ? FailureOr<DeviceTensor>(self) : convertDeviceTensor(b, op, lanes, self, resElem);
      if (failed(input))
        return failure();
      return lowerReduction(device, b, op, name, *input, *dimsOrErr, *keepOrErr != 0, resType);
    }

    bool inplace = name.ends_with("_");
    StringRef mathName = inplace ? name.drop_back() : name;
    Type selfElem = getElementTypeOrSelf(self.logical);
    DeviceResults computed;

    if (mathName == "_to_copy" || mathName == "rsqrt" || mathName == "reciprocal" ||
        mathName == "logical_not" || mathName == "bitwise_not" ||
        mathName == "abs" || mathName == "neg" || mathName == "exp" || mathName == "log" ||
        mathName == "relu" || mathName == "sigmoid" || mathName == "sqrt" || mathName == "tanh") {
      auto res = emitPointwiseStaticOrDynamic(b, device, op, {&self}, resType, [&](ArrayRef<DeviceValue> vals) -> FailureOr<DeviceValue> {
        DeviceValue x = vals[0];
        if (mathName == "_to_copy")
          return convertDeviceValue(b, op, lanes, selfElem, resElem, x);
        if (mathName == "logical_not" || (mathName == "bitwise_not" && selfElem.isInteger(1))) {
          // The conversion to BOOL knows that both zeros are false.
          auto truth = convertDeviceValue(b, op, lanes, selfElem, b.getI1Type(), x);
          if (failed(truth))
            return failure();
          return convertDeviceValue(b, op, lanes, b.getI1Type(), resElem,
                                    DeviceValue(arith::SubIOp::create(b, loc, words.constant(1), truth->low)));
        }
        if (mathName == "bitwise_not") {
          auto conv = convertDeviceValue(b, op, lanes, selfElem, resElem, x);
          if (failed(conv))
            return failure();
          DeviceValue negOne = words.integer(-1);
          if (!conv->high)
            return words.truncate(cast<IntegerType>(resElem),
                                  DeviceValue(arith::SubIOp::create(b, loc, words.constant(-1), conv->low)));
          return words.wide(op, "sub", {negOne, *conv});
        }
        auto ax = convertDeviceValue(b, op, lanes, selfElem, resElem, x);
        if (failed(ax))
          return failure();
        if (mathName == "reciprocal") {
          auto one = emitTypedConstant(b, op, lanes, resElem, {ScalarLit::Float, true, 1, 1.0});
          if (failed(one))
            return failure();
          return emitComputedStep(b, op, lanes, "div", {*one, *ax}, resElem, resElem, resElem);
        }
        if (mathName == "rsqrt") {
          auto sq = emitComputedStep(b, op, lanes, "sqrt", {*ax}, resElem, resElem);
          if (failed(sq))
            return failure();
          auto one = emitTypedConstant(b, op, lanes, resElem, {ScalarLit::Float, true, 1, 1.0});
          if (failed(one))
            return failure();
          return emitComputedStep(b, op, lanes, "div", {*one, *sq}, resElem, resElem, resElem);
        }
        if (mathName == "relu" && isa<FloatType>(resElem)) {
          // relu is clamp_min(x, 0): -0.0 and NaN stay as they are
          auto zero = emitTypedConstant(b, op, lanes, resElem, {ScalarLit::Float, false, 0, 0.0});
          if (failed(zero))
            return failure();
          return torchBound(b, op, lanes, resElem, *ax, *zero, /*low=*/true, /*boundMayBeNaN=*/false);
        }
        return emitComputedStep(b, op, lanes, mathName, {*ax}, resElem, resElem);
      });
      if (failed(res))
        return failure();
      computed.push_back(std::move(*res));
    } else if (mathName == "clamp" || mathName == "clamp_min" || mathName == "clamp_max") {
      std::optional<DeviceTensor> lowT, highT;
      if (mathName != "clamp_max") {
        auto l = args.scalarTensor(1, b, op, lanes, resElem);
        if (failed(l))
          return failure();
        lowT = std::move(*l);
      }
      if (mathName != "clamp_min") {
        auto h = args.scalarTensor(mathName == "clamp_max" ? 1 : 2, b, op, lanes, resElem);
        if (failed(h))
          return failure();
        highT = std::move(*h);
      }
      auto res = emitPointwiseStaticOrDynamic(b, device, op, {&self}, resType, [&](ArrayRef<DeviceValue> vals) -> FailureOr<DeviceValue> {
        auto v = convertDeviceValue(b, op, lanes, selfElem, resElem, vals[0]);
        if (failed(v))
          return failure();
        DeviceValue cur = *v;
        if (lowT) {
          auto lv = convertDeviceValue(b, op, lanes, getElementTypeOrSelf(lowT->logical), resElem,
                                       scalarAt(*lowT, device.moves, loc, lanes));
          if (failed(lv))
            return failure();
          auto mx = torchBound(b, op, lanes, resElem, cur, *lv, /*low=*/true);
          if (failed(mx))
            return failure();
          cur = *mx;
        }
        if (highT) {
          auto hv = convertDeviceValue(b, op, lanes, getElementTypeOrSelf(highT->logical), resElem,
                                       scalarAt(*highT, device.moves, loc, lanes));
          if (failed(hv))
            return failure();
          auto mn = torchBound(b, op, lanes, resElem, cur, *hv, /*low=*/false);
          if (failed(mn))
            return failure();
          cur = *mn;
        }
        return cur;
      });
      if (failed(res))
        return failure();
      computed.push_back(std::move(*res));
    } else if (mathName == "copy" || mathName == "fill" || mathName == "zero") {
      // Every element of the destination takes the broadcast source.
      std::optional<DeviceTensor> source;
      SmallVector<const DeviceTensor *, 2> used{&self};
      if (mathName != "zero") {
        auto given = args.tensorOrScalar(1, b, op, lanes, resElem);
        if (failed(given) || !*given)
          return op->emitOpError("missing source for ") << symbol;
        source = std::move(**given);
        used.push_back(&*source);
      }
      auto res = emitPointwiseStaticOrDynamic(b, device, op, used, resType,
                                              [&](ArrayRef<DeviceValue> vals) -> FailureOr<DeviceValue> {
        if (!source)
          return emitTypedConstant(b, op, lanes, resElem, {ScalarLit::Int, false, 0, 0.0});
        return convertDeviceValue(b, op, lanes, getElementTypeOrSelf(source->logical), resElem, vals[1]);
      });
      if (failed(res))
        return failure();
      computed.push_back(std::move(*res));
    } else if (mathName == "where") {
      auto aOpt = args.tensorOrScalar(1, b, op, lanes, resElem);
      auto bOpt = args.tensorOrScalar(2, b, op, lanes, resElem);
      if (failed(aOpt) || failed(bOpt) || !*aOpt || !*bOpt)
        return op->emitOpError("missing where operands");
      const DeviceTensor &aT = **aOpt, &bT = **bOpt;
      Type aElem = getElementTypeOrSelf(aT.logical), bElem = getElementTypeOrSelf(bT.logical);
      auto res = emitPointwiseStaticOrDynamic(b, device, op, {&self, &aT, &bT}, resType,
                                              [&](ArrayRef<DeviceValue> vals) -> FailureOr<DeviceValue> {
        auto cond = convertDeviceValue(b, op, lanes, selfElem, b.getI1Type(), vals[0]);
        auto va = convertDeviceValue(b, op, lanes, aElem, resElem, vals[1]);
        auto vb = convertDeviceValue(b, op, lanes, bElem, resElem, vals[2]);
        if (failed(cond) || failed(va) || failed(vb))
          return failure();
        return words.select(words.mask(cond->low), *va, *vb);
      });
      if (failed(res))
        return failure();
      computed.push_back(std::move(*res));
    } else if (mathName == "add" || mathName == "sub" || mathName == "mul" || mathName == "div" || mathName == "pow" ||
               mathName == "minimum" || mathName == "maximum" || mathName == "eq" || mathName == "ne" ||
               mathName == "lt" || mathName == "le" || mathName == "gt" || mathName == "ge") {
      bool isCmp = (mathName == "eq" || mathName == "ne" || mathName == "lt" || mathName == "le" ||
                    mathName == "gt" || mathName == "ge");
      std::optional<Type> forceOther = (!isCmp && mathName != "pow") ? std::optional<Type>(resElem) : std::nullopt;
      auto otherOpt = args.tensorOrScalar(1, b, op, lanes, forceOther);
      if (failed(otherOpt) || !*otherOpt)
        return op->emitOpError("missing second operand for ") << symbol;
      const DeviceTensor &otherT = **otherOpt;
      Type otherElem = getElementTypeOrSelf(otherT.logical);
      std::optional<ScalarLit> alpha;
      if (mathName == "add" || mathName == "sub") {
        auto aLit = args.constScalar(2, trustInt);
        if (failed(aLit))
          return failure();
        alpha = summandScale(*aLit, mathName == "sub");
      }
      Type compType = resElem;
      if (isCmp) {
        auto given = args.operands(1);
        auto zeroDim = [](const DeviceTensor &t) {
          auto shaped = dyn_cast<ShapedType>(t.logical);
          return shaped && shaped.hasRank() && shaped.getRank() == 0;
        };
        compType = comparisonType(b, selfElem, zeroDim(self), otherElem, zeroDim(otherT),
                                  succeeded(given) && given->empty());
      }
      StringRef rounding;
      if (auto mode = args.value(2); mathName == "div" && mode && mode.getAs<StringAttr>("as_string")) {
        rounding = mode.getAs<StringAttr>("as_string").getValue();
        if (rounding != "trunc" && rounding != "floor")
          return op->emitOpError("unknown rounding mode ") << rounding;
      }
      auto res = emitPointwiseStaticOrDynamic(b, device, op, {&self, &otherT}, resType,
                                              [&](ArrayRef<DeviceValue> vals) -> FailureOr<DeviceValue> {
        if (mathName == "pow") {
          // Both tensors take the promoted type first. A number keeps its own, more precise, type.
          auto given = args.operands(1);
          Type calc = resElem.isBF16() ? Type(b.getF32Type()) : resElem;
          Type exponent = succeeded(given) && given->empty() ? otherElem : calc;
          auto base = convertDeviceValue(b, op, lanes, selfElem, calc, vals[0]);
          auto power = convertDeviceValue(b, op, lanes, otherElem, exponent, vals[1]);
          if (failed(base) || failed(power))
            return failure();
          auto result = emitPower(b, op, lanes, calc, exponent, *base, *power);
          if (failed(result))
            return failure();
          return convertDeviceValue(b, op, lanes, calc, resElem, *result);
        }
        auto ax = convertDeviceValue(b, op, lanes, selfElem, compType, vals[0]);
        auto ay = convertDeviceValue(b, op, lanes, otherElem, compType, vals[1]);
        if (failed(ax) || failed(ay))
          return failure();
        if (isCmp) {
          StringRef code = (mathName == "ne") ? StringRef("eq") : StringRef(mathName);
          auto cmp = emitComputedStep(b, op, lanes, code, {*ax, *ay}, b.getI1Type(), compType, compType);
          if (failed(cmp))
            return failure();
          Value raw = cmp->low;
          if (mathName == "ne")
            raw = arith::SubIOp::create(b, loc, words.constant(1), raw);
          return convertDeviceValue(b, op, lanes, b.getI1Type(), resElem, DeviceValue(raw));
        }
        if (!rounding.empty())
          return roundedDivide(b, op, lanes, rounding, compType, *ax, *ay);
        DeviceValue rhsVal = *ay;
        if (mathName == "add" || mathName == "sub") {
          if (alpha) {
            auto aC = emitTypedConstant(b, op, lanes, resElem, *alpha);
            if (failed(aC))
              return failure();
            auto scaled = emitComputedStep(b, op, lanes, "mul", {rhsVal, *aC}, resElem, resElem, resElem);
            if (failed(scaled))
              return failure();
            rhsVal = *scaled;
          }
          // The sum of two BOOL values is their disjunction.
          return emitComputedStep(b, op, lanes, resElem.isInteger(1) ? "or" : "add", {*ax, rhsVal}, resElem, resElem,
                                  resElem);
        }
        StringRef opCode = (mathName == "minimum") ? "min" : (mathName == "maximum") ? "max" : mathName;
        return emitComputedStep(b, op, lanes, opCode, {*ax, rhsVal}, resElem, resElem, resElem);
      });
      if (failed(res))
        return failure();
      computed.push_back(std::move(*res));
    } else {
      return op->emitOpError("unhandled Torch operator ") << symbol;
    }

    if (!inplace)
      return computed;
    auto selfRt = dyn_cast<RankedTensorType>(self.logical);
    auto outRt = dyn_cast<RankedTensorType>(computed.front().logical);
    if (!selfRt || !outRt || selfRt.getRank() != outRt.getRank() || self.capacity != computed.front().capacity ||
        (selfRt.hasStaticShape() && outRt.hasStaticShape() && !shapesEqualStatic(selfRt.getShape(), outRt.getShape())))
      return op->emitOpError("incompatible in-place Torch destination");
    computed.front().storage = self.storage;
    computed.front().dynamicPerm = self.dynamicPerm;
    return computed;
  };

  const llvm::json::Object *schema = source::torchSchema(symbol);
  if (!schema || !schema->getBoolean("mutable").value_or(false))
    return runCore(inputs);

  auto *formals = schema->getArray("inputs");
  auto *returns = schema->getArray("outputs");
  if (!formals || !returns)
    return runCore(inputs);

  TorchArgs args(op, bindings, inputs);
  SmallVector<std::pair<unsigned, DeviceTensor>, 2> destinations;
  size_t logicalOperands = inputs.size();
  for (auto [i, entry] : llvm::enumerate(*formals)) {
    auto *formal = entry.getAsObject();
    auto *alias = formal ? formal->getObject("alias") : nullptr;
    if (!formal || !formal->getBoolean("keyword").value_or(false) || !alias ||
        !alias->getBoolean("write").value_or(false))
      continue;
    auto slots = args.operands(i);
    if (failed(slots))
      return failure();
    if (slots->empty())
      continue;
    if (slots->size() != 1)
      return op->emitOpError("expected single out= tensor destination");
    bool assigned = false;
    for (auto [j, output] : llvm::enumerate(*returns)) {
      auto *resObj = output.getAsObject();
      auto *resAlias = resObj ? resObj->getObject("alias") : nullptr;
      if (!resAlias)
        continue;
      auto *before = resAlias->getArray("before");
      auto *after = alias->getArray("after");
      if (!before || !after)
        continue;
      for (const auto &key : *before) {
        if (llvm::is_contained(*after, key)) {
          if (assigned)
            return op->emitOpError("ambiguous out= tensor destination");
          destinations.emplace_back(unsigned(j), slots->front());
          assigned = true;
          break;
        }
      }
    }
    if (!assigned)
      return op->emitOpError("unbound out= storage");
    logicalOperands = std::min(logicalOperands, size_t(slots->data() - inputs.data()));
  }
  if (logicalOperands + destinations.size() != inputs.size())
    return op->emitOpError("non-trailing out= binding");

  auto results = runCore(inputs.take_front(logicalOperands));
  if (failed(results))
    return failure();
  for (const auto &[slot, storage] : destinations) {
    if (slot >= results->size())
      return op->emitOpError("invalid out= destination slot");
    DeviceTensor &res = (*results)[slot];
    auto rRt = dyn_cast<RankedTensorType>(res.logical);
    auto dRt = dyn_cast<RankedTensorType>(storage.logical);
    if (!rRt || !dRt || rRt.getElementType() != dRt.getElementType() || rRt.getRank() != dRt.getRank() ||
        res.capacity != storage.capacity)
      return op->emitOpError("incompatible out= dispatcher storage");
    if (rRt.hasStaticShape() && dRt.hasStaticShape()) {
      if (!shapesEqualStatic(rRt.getShape(), dRt.getShape()))
        return op->emitOpError("mismatched static out= destination shape");
    } else if (!rRt.hasStaticShape() || !dRt.hasStaticShape()) {
      if (res.dimensions.size() != size_t(rRt.getRank()) || storage.dimensions.size() != size_t(dRt.getRank()))
        return op->emitOpError("missing dynamic dimensions on out= destination");
      Value one = words.constant(1), ok = one;
      for (int64_t a = 0; a < rRt.getRank(); ++a)
        ok = arith::MulIOp::create(b, loc, ok, words.equal(res.dimensions[a], storage.dimensions[a]));
      device.status.include(b, loc, arith::SubIOp::create(b, loc, one, ok), 1, 2);
    }
    res.storage = storage.storage;
    res.dynamicPerm = storage.dynamicPerm;
  }
  return results;
}

} // namespace tspc::ir
