#include "Operators.h"
#include "tspc/Source/Parameters.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/bit.h"
#include <cmath>
#include <limits>
#include <numeric>

using namespace mlir;
namespace tspc::reference {
Application::Application(source::OnnxOp op)
    : body(op), kind(op.getKind()), revision(op.getSince()) {
  auto attrs = source::resolvedParameters(op);
  if (failed(attrs))
    throw Error("invalid logical parameters");
  params = *attrs;
}

Application::Application(Operation *operation, StringRef kind, DictionaryAttr program)
    : body(operation), kind(kind),
      params(program ? program.getAs<DictionaryAttr>("parameters") : DictionaryAttr()),
      revision(program && program.getAs<IntegerAttr>("revision") ? program.getAs<IntegerAttr>("revision").getInt() : 0) {
  if (!program || !params || !program.getAs<IntegerAttr>("revision"))
    throw Error("missing or malformed program parameters/revision");
}

std::optional<int64_t> Application::integer(StringRef key) const {
  if (auto value = params.getAs<IntegerAttr>(key))
    return value.getInt();
  return std::nullopt;
}

std::optional<SmallVector<int64_t>> Application::array(StringRef key) const {
  if (auto value = params.getAs<DenseI64ArrayAttr>(key))
    return SmallVector<int64_t>(value.asArrayRef());
  return std::nullopt;
}

ArrayAttr Application::getRegionNames() const {
  if (auto source = dyn_cast<source::OnnxOp>(body))
    return source.getRegionNames();
  return body->getAttrOfType<ArrayAttr>("region_names");
}

Results Call::present(Args all) const {
  auto slotDict = op->getAttrOfType<DictionaryAttr>("tsp.slots");
  auto slots = slotDict ? slotDict.getAs<DenseI64ArrayAttr>("outputs") : DenseI64ArrayAttr();
  if (!slots)
    throw Error("missing or malformed tsp.slots outputs");
  Results live;
  for (auto [i, actual] : llvm::enumerate(slots.asArrayRef()))
    if (actual >= 0) {
      if (i >= all.size() || size_t(actual) != live.size())
        throw Error("incorrect result projection");
      live.push_back(all[i]);
    }
  return live;
}

Type Call::resultType(unsigned position, Type fallback) const {
  auto slotDict = op->getAttrOfType<DictionaryAttr>("tsp.slots");
  auto slots = slotDict ? slotDict.getAs<DenseI64ArrayAttr>("outputs") : DenseI64ArrayAttr();
  if (!slots)
    throw Error("missing or malformed tsp.slots outputs");
  return position < unsigned(slots.size()) && slots[position] >= 0 ?
         getElementTypeOrSelf(op.getResult(slots[position])) : fallback;
}

const Tensor *Call::slot(size_t i) {
  auto slotDict = op->getAttrOfType<DictionaryAttr>("tsp.slots");
  auto positions = slotDict ? slotDict.getAs<DenseI64ArrayAttr>("inputs") : DenseI64ArrayAttr();
  if (!positions)
    throw Error("missing or malformed tsp.slots inputs");
  return i < size_t(positions.size()) && positions[i] >= 0 ? &inputs[positions[i]] : nullptr;
}

onnx::AttributeProto Call::attr(StringRef key) {
  onnx::AttributeProto value;
  if (auto literal = op.params.getAs<DictionaryAttr>(key)) {
    if (literal.get("sparse") ||
        !value.mutable_t()->ParseFromString(literal.getAs<StringAttr>("payload").str()))
      throw Error("invalid tensor parameter");
  }
  return value;
}

float Call::scalar(StringRef key, float fallback) {
  auto value = op.params.getAs<FloatAttr>(key);
  return value ? value.getValueAsDouble() : fallback;
}

std::string Call::text(StringRef key, StringRef fallback) {
  auto value = op.params.getAs<StringAttr>(key);
  return value ? value.str() : fallback.str();
}

Extents Call::array(StringRef key, Extents fallback) {
  if (auto values = op.array(key))
    return Extents(values->begin(), values->end());
  return fallback;
}

int64_t axis(int64_t d, int64_t rank) {
  if (d < 0)
    d += rank;
  if (d < 0 || d >= rank)
    throw Error("axis or index outside dimension");
  return d;
}

Extents positions(Dims shape, int64_t i) {
  Extents coord(shape.size());
  for (size_t k = shape.size(); k-- > 0;) {
    coord[k] = i % shape[k];
    i /= shape[k];
  }
  return coord;
}

int64_t offset(Dims shape, Dims p) {
  if (shape.size() != p.size())
    throw Error("index rank mismatch");
  int64_t i = 0;
  for (auto [d, j] : llvm::zip(shape, p)) {
    if (j < 0 || j >= d)
      throw Error("index outside tensor");
    i = i * d + j;
  }
  return i;
}

Extents sequence(size_t n) {
  Extents result(n);
  std::iota(result.begin(), result.end(), 0);
  return result;
}

Extents indices(const Tensor &x) {
  Extents result;
  for (int64_t i = 0; i < x.count(); ++i)
    result.push_back(x.element.isInteger(64) ? x.read<int64_t>(i) : x.read<int32_t>(i));
  return result;
}

Real number(const Tensor &x, int64_t i) {
  if (x.element.isF64())
    return x.read<double>(i);
  if (x.element.isF32())
    return x.read<float>(i);
  if (auto f = dyn_cast<FloatType>(x.element)) {
    auto bits = x.width() == 2 ? x.read<uint16_t>(i) : x.read<uint8_t>(i);
    return llvm::APFloat(f.getFloatSemantics(), llvm::APInt(f.getWidth(), bits)).convertToDouble();
  }
  auto ty = dyn_cast<IntegerType>(x.element);
  if (!ty)
    throw Error("unhandled scalar input");
  uint64_t raw = 0;
  x.copy(i, {reinterpret_cast<uint8_t *>(&raw), x.width()});
  if (ty.isUnsigned() || ty.getWidth() == 1)
    return raw;
  return llvm::APInt(ty.getWidth(), raw).getSExtValue();
}

// Round to odd, so that a second narrowing gives the result of rounding `value` once.
static double intermediate(Real value) {
  double out = double(value);
  if (!std::isfinite(out) || Real(out) == value)
    return out;
  if (std::abs(Real(out)) > std::abs(value))
    out = std::nextafter(out, 0.0);
  return llvm::bit_cast<double>(llvm::bit_cast<uint64_t>(out) | 1);
}

void put(Tensor &x, int64_t i, Real value) {
  if (x.element.isF64())
    return x.write<double>(i, double(value));
  if (x.element.isF32())
    return x.write<float>(i, float(value));
  if (auto t = dyn_cast<FloatType>(x.element)) {
    if (isa<Float4E2M1FNType>(t) && std::isnan(value))
      return x.write<uint8_t>(i, 8);
    llvm::APFloat f{intermediate(value)};
    bool losesInfo;
    f.convert(t.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
    auto bits = f.bitcastToAPInt().getZExtValue();
    if (x.width() == 1)
      return x.write<uint8_t>(i, bits);
    return x.write<uint16_t>(i, bits);
  }
  if (x.element.isInteger(1))
    return x.write<uint8_t>(i, value != 0);
  if (!isa<IntegerType>(x.element) || !std::isfinite(value))
    throw Error("undefined scalar conversion");
  // Truncate toward zero before taking the low bits, including for signed
  // narrowing conversions and negative values outside the destination range.
  Real magnitude = std::fmod(std::trunc(std::abs(value)), std::ldexp(Real(1), 64));
  uint64_t bits = value < 0 ? -uint64_t(magnitude) : uint64_t(magnitude);
  if (x.element.getIntOrFloatBitWidth() < 8)
    bits &= (1u << x.element.getIntOrFloatBitWidth()) - 1;
  switch (x.width()) {
  case 1: return x.write<uint8_t>(i, bits);
  case 2: return x.write<uint16_t>(i, bits);
  case 4: return x.write<uint32_t>(i, bits);
  case 8: return x.write<uint64_t>(i, bits);
  default: throw Error("unsupported integer width");
  }
}

void convert(Tensor &x, int64_t i, Real value, bool saturate, StringRef rounding) {
  auto type = dyn_cast<FloatType>(x.element);
  if (isa<Float8E8M0FNUType>(x.element)) {
    // ONNX Cast-24 FLOAT8E8M0: saturate=1 maps +0/underflow->0x00 and +Inf/overflow->0xfe;
    // saturate=0 maps +0/underflow/+Inf/overflow->0xff (NaN). Negative inputs remain unspecified (0xff).
    if (std::isnan(value) || value < 0)
      return x.write<uint8_t>(i, 255);
    if (std::isinf(value))
      return x.write<uint8_t>(i, saturate ? 254 : 255);
    if (value == 0)
      return x.write<uint8_t>(i, saturate ? 0 : 255);
    // ONNX 1.23.2 Cast-24 / CastLike-24 (saturate=0, round_mode=nearest):
    // Check original input x against [2^-127, 2^127] BEFORE rounding.
    if (!saturate && rounding == "nearest" &&
        (value < std::ldexp(Real(1), -127) || value > std::ldexp(Real(1), 127)))
      return x.write<uint8_t>(i, 255);
    int exponent;
    auto mantissa = std::frexp(value, &exponent);
    bool up = rounding == "nearest" ? mantissa >= .75L : rounding == "up" && mantissa > .5L;
    int code = exponent + int(up) + 126;
    if (code < 0)
      return x.write<uint8_t>(i, saturate ? 0 : 255);
    if (code > 254)
      return x.write<uint8_t>(i, saturate ? 254 : 255);
    return x.write<uint8_t>(i, static_cast<uint8_t>(code));
  }
  if (type && (type.getWidth() < 8 || (type.getWidth() == 8 && saturate))) {
    Real limit = llvm::APFloat::getLargest(type.getFloatSemantics()).convertToDouble();
    value = std::clamp(value, -limit, limit);
  }
  put(x, i, value);
}

static Real compute(StringRef kind, Type type, ArrayRef<Real> values) {
  Real x = values.front();
  if (kind == "Cast" || kind == "CastLike") return x;
  if (kind == "Abs") return std::abs(x);
  if (kind == "Ceil") return std::ceil(x);
  if (kind == "Neg") return -x;
  if (kind == "Relu")
    return std::isnan(x) ? x : (x <= Real(0) ? Real(0) : x);
  if (kind == "Reciprocal") return 1 / x;
  if (kind == "Exp") return std::exp(x);
  if (kind == "Log") return std::log(x);
  if (kind == "Sqrt") return std::sqrt(x);
  if (kind == "Sin") return std::sin(x);
  if (kind == "Cos") return std::cos(x);
  if (kind == "Tanh") return std::tanh(x);
  if (kind == "Sigmoid") return 1 / (1 + std::exp(-x));
  if (kind == "Erf") return std::erf(x);
  if (kind == "Sum" || kind == "Add")
    return std::accumulate(values.begin() + 1, values.end(), x);
  if (kind == "Max" || kind == "Min") {
    // OpenTSP-spec symmetric signed-zero total order (-0.0 < +0.0) with ONNX NaN propagation.
    if (std::isnan(x))
      return x;
    for (Real y : values.drop_front()) {
      if (std::isnan(y))
        return y;
      if ((kind == "Max" ? y > x : y < x) ||
          (y == x && (kind == "Max" ? (std::signbit(x) && !std::signbit(y))
                                    : (!std::signbit(x) && std::signbit(y)))))
        x = y;
    }
    return x;
  }
  if (values.size() == 2) {
    Real y = values[1];
    if (kind == "Sub") return x - y;
    if (kind == "Mul") return x * y;
    if (kind == "Div") return x / y;
    if (kind == "Pow") return std::pow(x, y);
    if (kind == "Less") return x < y;
    if (kind == "LessOrEqual") return x <= y;
    if (kind == "Greater") return x > y;
    if (kind == "GreaterOrEqual") return x >= y;
    if (kind == "Equal") return x == y;
  }
  throw Error("missing reference operation " + kind.str());
}

Tensor elementwise(StringRef name, Args args, Type type) {
  Tensor result(type, broadcast(args));
  auto intTy = dyn_cast<IntegerType>(type);
  bool exactU64 = intTy && intTy.getWidth() == 64 && !args.empty() &&
                  llvm::all_of(args, [&](const Tensor &a) { return a.element == type; }) &&
                  (name == "Add" || name == "Sum" || name == "Sub" || name == "Mul" || name == "Div" ||
                   name == "Neg" || name == "Abs" || name == "Relu" || name == "Min" || name == "Max");
  bool cmp64 = type.isInteger(1) && args.size() == 2 && isa<IntegerType>(args[0].element) &&
               cast<IntegerType>(args[0].element).getWidth() == 64 && args[0].element == args[1].element &&
               (name == "Equal" || name == "Less" || name == "LessOrEqual" ||
                name == "Greater" || name == "GreaterOrEqual");
  for (int64_t i = 0; i < result.count(); ++i) {
    if (name == "Equal" && args[0].strings) {
      auto &left = args[0].stringAt(broadcastOffset(args[0], result.shape, i));
      auto &right = args[1].stringAt(broadcastOffset(args[1], result.shape, i));
      result.write<uint8_t>(i, left == right);
      continue;
    }
    if (exactU64) {
      bool uns = intTy.isUnsigned();
      auto at = [&](size_t idx) {
        return args[idx].read<uint64_t>(broadcastOffset(args[idx], result.shape, i));
      };
      uint64_t a0 = at(0), outVal = a0;
      if (name == "Add" || name == "Sum") {
        for (size_t k = 1; k < args.size(); ++k) outVal += at(k);
      } else if (name == "Sub") {
        outVal = a0 - at(1);
      } else if (name == "Mul") {
        outVal = a0 * at(1);
      } else if (name == "Neg") {
        outVal = uint64_t(0) - a0;
      } else if (name == "Abs") {
        outVal = (!uns && int64_t(a0) < 0) ? (uint64_t(0) - a0) : a0;
      } else if (name == "Relu") {
        outVal = (!uns && int64_t(a0) < 0) ? 0 : a0;
      } else if (name == "Div") {
        uint64_t a1 = at(1);
        if (a1 == 0)
          throw Error("integer division by zero");
        if (uns)
          outVal = a0 / a1;
        else {
          int64_t s0 = int64_t(a0), s1 = int64_t(a1);
          outVal = (s0 == std::numeric_limits<int64_t>::min() && s1 == -1) ? uint64_t(s0) : uint64_t(s0 / s1);
        }
      } else if (name == "Min" || name == "Max") {
        bool wantMax = name == "Max";
        for (size_t k = 1; k < args.size(); ++k) {
          uint64_t ak = at(k);
          bool take = uns ? (wantMax ? ak > outVal : ak < outVal)
                          : (wantMax ? int64_t(ak) > int64_t(outVal) : int64_t(ak) < int64_t(outVal));
          if (take)
            outVal = ak;
        }
      }
      result.write<uint64_t>(i, outVal);
      continue;
    }
    if (cmp64) {
      bool uns = cast<IntegerType>(args[0].element).isUnsigned();
      uint64_t a0 = args[0].read<uint64_t>(broadcastOffset(args[0], result.shape, i));
      uint64_t a1 = args[1].read<uint64_t>(broadcastOffset(args[1], result.shape, i));
      bool res = false;
      if (name == "Equal") res = (a0 == a1);
      else if (name == "Less") res = uns ? (a0 < a1) : (int64_t(a0) < int64_t(a1));
      else if (name == "LessOrEqual") res = uns ? (a0 <= a1) : (int64_t(a0) <= int64_t(a1));
      else if (name == "Greater") res = uns ? (a0 > a1) : (int64_t(a0) > int64_t(a1));
      else if (name == "GreaterOrEqual") res = uns ? (a0 >= a1) : (int64_t(a0) >= int64_t(a1));
      result.write<uint8_t>(i, res);
      continue;
    }
    SmallVector<Real, 4> values;
    for (auto &arg : args)
      values.push_back(number(arg, broadcastOffset(arg, result.shape, i)));
    if (name == "Sum" && values.size() > 2 && isa<FloatType>(type)) {
      Real acc = values[0];
      for (size_t k = 1; k < values.size(); ++k) {
        put(result, i, acc + values[k]);
        acc = number(result, i);
      }
      continue;
    }
    put(result, i, compute(name, type, values));
  }
  return result;
}

Tensor numeric(Call call) {
  auto args = call.inputs;
  if (call.name == "Constant" || call.name == "ConstantOfShape") {
    auto value = call.attr("value");
    if (call.name == "Constant") {
      if (value.has_t())
        return dense(call.element, value.t());
      if (auto word = call.op.params.getAs<StringAttr>("value_string")) {
        Tensor out(call.element, {});
        out.strings->front() = word.str();
        return out;
      }
      if (auto words = call.op.params.getAs<ArrayAttr>("value_strings")) {
        Tensor out(call.element, {int64_t(words.size())});
        for (auto [i, word] : llvm::enumerate(words))
          (*out.strings)[i] = cast<StringAttr>(word).str();
        return out;
      }
      // The scalar and vector attribute encodings have different ranks.
      // Avoid an intermediate floating conversion for integer payloads.
      if (auto n = call.op.integer("value_int")) {
        Tensor out(call.element, {});
        out.write<int64_t>(0, *n);
        return out;
      }
      if (auto v = call.op.array("value_ints")) {
        Tensor out(call.element, {int64_t(v->size())});
        for (auto [i, n] : llvm::enumerate(*v))
          out.write<int64_t>(i, n);
        return out;
      }
      if (auto f = call.op.params.getAs<FloatAttr>("value_float")) {
        Tensor out(call.element, {});
        out.write<float>(0, f.getValue().convertToFloat());
        return out;
      }
      if (auto v = call.op.params.getAs<DenseF32ArrayAttr>("value_floats")) {
        Tensor out(call.element, {v.size()});
        for (auto [i, f] : llvm::enumerate(v.asArrayRef()))
          out.write<float>(i, f);
        return out;
      }
      throw Error("unknown constant encoding");
    }
    Tensor result(call.element, indices(args[0]));
    if (value.has_t()) {
      auto t = dense(call.element, value.t());
      for (int64_t i = 0; i < result.count(); ++i)
        result.copyFrom(i, t, 0, 1);
    }
    return result;
  }
  if (call.name == "Range") {
    Real start = number(args[0], 0), limit = number(args[1], 0), delta = number(args[2], 0);
    // The schema function subtracts at input precision, then converts
    // both operands to f32 before division. Its Loop keeps a typed carry.
    Tensor distance(call.element, {});
    put(distance, 0, limit - start);
    float quotient = float(number(distance, 0)) / float(delta);
    Real n = std::ceil(quotient);
    if (!std::isfinite(n) || n > INT64_MAX)
      throw Error("invalid Range");
    Tensor result(call.element, {int64_t(std::max(Real(0), n))});
    for (int64_t i = 0; i < result.count(); ++i)
      put(result, i, i ? number(result, i - 1) + delta : start);
    return result;
  }
  if (args.empty())
    throw Error("missing scalar operands");
  if (call.name == "BitCast") {
    if (args.size() != 1)
      throw Error("BitCast expects exactly one operand");
    const Tensor &src = args.front();
    Type dst = call.element;
    auto bitWidth = [](Type t) -> unsigned {
      if (!t)
        return 0;
      if (auto c = dyn_cast<ComplexType>(t))
        return c.getElementType().isIntOrFloat() ? 2u * c.getElementType().getIntOrFloatBitWidth() : 0;
      return t.isIntOrFloat() ? t.getIntOrFloatBitWidth() : 0;
    };
    unsigned srcBits = bitWidth(src.element);
    unsigned dstBits = bitWidth(dst);
    if (!srcBits || !dstBits)
      throw Error("invalid BitCast element type");
    if (srcBits != dstBits && !(srcBits == 1 && dstBits == 8) && !(dstBits == 1 && srcBits == 8))
      throw Error("invalid BitCast widths");
    Tensor result(dst, src.shape);
    if (result.count() > 0)
      src.copy(0, *result.data);
    return result;
  }
  if (call.name == "Cast" || call.name == "CastLike") {
    if (args.size() != (call.name == "Cast" ? 1u : 2u))
      throw Error("invalid Cast operand count");
    const Tensor &src = args.front();
    if (src.strings || isa<source::StringType>(call.element))
      return textCast(src, call.element);
    Tensor out(call.element, src.shape);
    bool saturate = call.integer("saturate", 1) != 0;
    std::string roundMode = call.text("round_mode", "up");
    for (int64_t i = 0; i < out.count(); ++i)
      convert(out, i, number(src, i), saturate, roundMode);
    return out;
  }
  if (call.name == "CastLike")
    args = args.take_front();
  if (call.name != "Where" && call.name != "Clip") {
    if (auto value = scalarOperator(call))
      return *value;
    return elementwise(call.name, aligned(args, call.op.params), call.element);
  }
  Tensor result(call.element, broadcast(args));
  const Tensor *loTensor = call.name == "Clip" ? call.slot(1) : nullptr;
  const Tensor *hiTensor = call.name == "Clip" ? call.slot(2) : nullptr;
  for (int64_t i = 0; i < result.count(); ++i) {
    auto index = [&](const Tensor &arg) { return broadcastOffset(arg, result.shape, i); };
    if (call.name == "Where") {
      auto &chosen = args[number(args[0], index(args[0])) != 0 ? 1 : 2];
      result.copyFrom(i, chosen, index(chosen), 1);
    } else {
      auto x = number(args[0], broadcastOffset(args[0], result.shape, i));
      bool hasLo = false, hasHi = false;
      Real low = 0, high = 0;
      if (loTensor) {
        hasLo = true;
        low = number(*loTensor, index(*loTensor));
      } else if (call.op.revision < 11) {
        if (auto attr = call.op.params.getAs<FloatAttr>("min")) {
          hasLo = true;
          low = attr.getValueAsDouble();
        }
      }
      if (hiTensor) {
        hasHi = true;
        high = number(*hiTensor, index(*hiTensor));
      } else if (call.op.revision < 11) {
        if (auto attr = call.op.params.getAs<FloatAttr>("max")) {
          hasHi = true;
          high = attr.getValueAsDouble();
        }
      }
      if (std::isnan(x) || (hasLo && std::isnan(low)) || (hasHi && std::isnan(high))) {
        x = std::numeric_limits<Real>::quiet_NaN();
      } else if (isa<FloatType>(result.element)) {
        if (hasLo)
          x = compute("Max", result.element, {x, low});
        if (hasHi)
          x = compute("Min", result.element, {x, high});
      } else {
        if (hasLo && x < low) x = low;
        if (hasHi && x > high) x = high;
      }
      put(result, i, x);
    }
  }
  return result;
}
} // namespace tspc::reference
