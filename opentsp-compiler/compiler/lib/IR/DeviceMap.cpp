#include "tspc/IR/ElementStorage.h"
#include "DeviceMap.h"
#include "DeviceWords.h"
#include "DeviceArithmetic.h"
#include "DeviceFloat.h"
#include "DeviceRemainder.h"
#include "DevicePower.h"
#include "DeviceDouble.h"
#include "DeviceParameters.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>
#include <limits>

using namespace mlir;

namespace tspc::ir {
namespace {
FailureOr<Value> narrow(OpBuilder &b, Operation *op, StringRef code, ValueRange args, VectorType type) {
  Location loc = op->getLoc();
  bool integral = type.getElementType().isInteger();
  if (llvm::any_of(args, [&](Value v) { return v.getType() != type; }))
    return op->emitOpError("incompatible device operands for ") << code;
  if (code == "add")
    return integral ? Value(arith::AddIOp::create(b, loc, args[0], args[1]))
                    : Value(arith::AddFOp::create(b, loc, args[0], args[1]));
  if (code == "sub")
    return integral ? Value(arith::SubIOp::create(b, loc, args[0], args[1]))
                    : Value(arith::SubFOp::create(b, loc, args[0], args[1]));
  if (code == "mul")
    return integral ? Value(arith::MulIOp::create(b, loc, args[0], args[1]))
                    : Value(arith::MulFOp::create(b, loc, args[0], args[1]));
  if (code == "neg" || code == "abs") {
    if (!integral)
      return code == "neg" ? Value(arith::NegFOp::create(b, loc, args[0]))
                           : Value(math::AbsFOp::create(b, loc, args[0]));
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    Value negated = arith::SubIOp::create(b, loc, zero, args[0]);
    if (code == "neg")
      return negated;
    Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, args[0], zero);
    return Value(arith::SelectOp::create(b, loc, negative, negated, args[0]));
  }
  return op->emitOpError("missing device scalar instruction for ") << code;
}

// Sign, PRelu and Shrink of integers, exact for every width. Shrink has binary32 attributes. An integer compares
// with a real bound as it does with the next integer, and x + bias is truncated toward zero.
FailureOr<DeviceValue> integerStep(OpBuilder &b, Operation *op, StringRef code, IntegerType type,
                                   ArrayRef<DeviceValue> args, int64_t lanes) {
  DeviceWords words(b, op->getLoc(), lanes);
  const bool isUnsigned = type.isUnsigned();
  DeviceValue x = args[0];
  auto literal = [&](int64_t n) { return x.high ? words.integer(n) : DeviceValue(words.constant(int32_t(n))); };
  if (code == "sign" || code == "prelu") {
    Value negative = isUnsigned ? words.constant(0) : words.less(x, literal(0));
    if (code == "prelu")
      return words.select(words.mask(negative), words.truncate(type, words.product(x, args[1])), x);
    Value positive = words.less(literal(0), x, isUnsigned);
    return words.select(words.mask(positive), literal(1),
                        words.select(words.mask(negative), literal(-1), literal(0)));
  }
  DeviceParameters p(op);
  const double limit = p.floating("lambd", .5f), bias = p.floating("bias", 0);
  if (!std::isfinite(bias))
    return op->emitOpError("integer shrink needs a finite bias");
  auto wideType = IntegerType::get(b.getContext(), 64, isUnsigned ? IntegerType::Unsigned : IntegerType::Signless);
  auto wide = words.convert(op, type, wideType, x);
  if (failed(wide))
    return failure();
  const double lowest = isUnsigned ? 0 : -0x1p63, end = isUnsigned ? 0x1p64 : 0x1p63;
  auto bits = [](double n) {
    double magnitude = std::fabs(n);
    uint64_t low = magnitude < 0x1p64 ? uint64_t(magnitude) : 0;
    return int64_t(n < 0 ? -low : low);
  };
  auto below = [&](double n) -> Value { // x < n for an integral n
    if (!(n > lowest))
      return words.constant(0);
    return n < end ? words.less(*wide, words.integer(bits(n)), isUnsigned) : words.constant(1);
  };
  auto above = [&](double n) -> Value {
    if (!(n < end))
      return words.constant(0);
    return n >= lowest ? words.less(words.integer(bits(n)), *wide, isUnsigned) : words.constant(1);
  };
  auto shifted = [&](double offset) {
    double whole = std::floor(offset);
    auto sum = words.plus(*wide, words.integer(bits(whole)));
    return offset == whole ? sum : words.select(words.mask(below(-whole)), words.plus(sum, words.integer(1)), sum);
  };
  auto result = words.select(words.mask(below(std::ceil(-limit))), shifted(bias),
                             words.select(words.mask(above(std::floor(limit))), shifted(-bias), words.integer(0)));
  return words.truncate(type, result);
}

FailureOr<DeviceValue> emitStep(OpBuilder &b, Operation *op, StringRef code,
                                ArrayRef<DeviceValue> args, VectorType type, Type source = {}, Type other = {}) {
  DeviceWords words(b, op->getLoc(), type.getDimSize(0));
  bool isUnsigned = source && source.isUnsignedInteger();
  auto loc = op->getLoc();
  int64_t lanes = type.getDimSize(0);
  if (code == "one" && (type.getElementType().isF16() || type.getElementType().isF32())) {
    DeviceArithmetic arithmetic(b, loc, lanes, type.getElementType());
    return arithmetic.finish(arithmetic.one());
  }
  if (code == "one" && type.getElementType().isF64())
    return words.integer(INT64_C(0x3ff0000000000000));
  if (source && (source.isF16() || source.isF32()) &&
      (code == "div" || code == "sqrt" || code == "isnan" || code == "isinf" || code == "round" ||
       code == "floor" || code == "ceil")) {
    DeviceArithmetic arithmetic(b, loc, lanes, source);
    DeviceFloat fp(b, loc, lanes);
    Value x = arithmetic.extend(args.front()).low;
    if (code == "isnan")
      return DeviceValue(fp.isNaN(x));
    if (code == "isinf") {
      DeviceParameters p(op);
      return DeviceValue(fp.isInf(x, p.integer("detect_negative", 1), p.integer("detect_positive", 1)));
    }
    Value value = code == "div" ? fp.divide(x, arithmetic.extend(args[1]).low)
                  : code == "sqrt" ? fp.sqrt(x) : fp.round(x, code);
    DeviceValue answer = arithmetic.finish(value);
    if (source.isF16()) {
      // VXM conversion canonicalizes every NaN to +qNaN. Preserve a
      // selected NaN operand, and the negative invalid-operation NaN.
      if (code == "div" || code == "sqrt") {
        auto invalid = APFloat::getQNaN(APFloat::IEEEhalf(), true);
        Value nan = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, invalid));
        answer = words.select(words.mask(fp.isNaN(value)), nan, answer);
        if (code == "div")
          answer = words.select(words.mask(fp.isNaN(arithmetic.extend(args[1]).low)), args[1], answer);
      }
      answer = words.select(words.mask(fp.isNaN(x)), args.front(), answer);
    }
    return answer;
  }
  if (source && (source.isF16() || source.isF32()) &&
      (code == "exp" || code == "log" || code == "tanh" || code == "sigmoid" || code == "div_count" ||
       code == "shrink" || code == "thresholdedrelu" || code == "sign" || code == "prelu" ||
       code == "erf" || code == "celu" || code == "leakyrelu" || code == "elu" || code == "selu" || code == "gelu" ||
       code == "hardsigmoid" || code == "softplus" || code == "sin" || code == "cos" ||
       code == "tan" || code == "asin" || code == "acos" || code == "atan" || code == "asinh" ||
       code == "acosh" || code == "atanh" || code == "sinh" || code == "cosh")) {
    DeviceArithmetic arithmetic(b, loc, lanes, source);
    DeviceFloat math(b, loc, lanes);
    Value x = arithmetic.extend(args[0]).low;
    Value y = args.size() > 1 ? arithmetic.extend(args[1]).low : Value();
    return arithmetic.finish(math.activation(op, code, x, y));
  }
  if (code == "pow" && source && other)
    return emitPower(b, op, lanes, source, other, args[0], args[1]);
  if (code == "mod" && source && (source.isF16() || source.isF32() || source.isF64()))
    return floatingRemainder(b, loc, lanes, source, args[0], args[1], DeviceParameters(op).integer("fmod", 0));
  if (source && source.isInteger() && (code == "div" || code == "mod"))
    return words.divide(args[0], args[1], cast<IntegerType>(source), code == "mod",
                        DeviceParameters(op).integer("fmod", 0));
  if (source && source.isInteger() && (code == "sign" || code == "prelu" || code == "shrink"))
    return integerStep(b, op, code, cast<IntegerType>(source), args, lanes);
  if (code.starts_with("bit") && source && source.isInteger())
    return words.bitwise(op, code, args, cast<IntegerType>(source));
  if (code == "cast")
    return words.convert(op, source, type.getElementType(), args.front());
  if (code == "copy" || (code == "abs" && isUnsigned))
    return args.front();
  if (code == "select")
    return words.select(words.mask(args[0].low), args[1], args[2]);
  if (source && source.isF64())
    return DeviceDouble(b, loc, lanes).scalar(op, code, args);
  if (code == "clip" && (type.getElementType().isF16() || type.getElementType().isF32())) {
    auto program = op->getAttrOfType<DictionaryAttr>("program");
    auto params = program ? program.getAs<DictionaryAttr>("parameters") : DictionaryAttr{};
    auto loAttr = params ? params.getAs<FloatAttr>("min") : FloatAttr{};
    auto hiAttr = params ? params.getAs<FloatAttr>("max") : FloatAttr{};
    DeviceFloat fp(b, loc, lanes);
    Value res = type.getElementType().isF16()
                    ? Value(arith::ExtFOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), args[0].low))
                    : args[0].low;
    bool boundNaN = (loAttr && std::isnan(loAttr.getValueAsDouble())) ||
                    (hiAttr && std::isnan(hiAttr.getValueAsDouble()));
    if (boundNaN) {
      res = fp.constant(std::numeric_limits<float>::quiet_NaN());
    } else {
      auto i32Vec = VectorType::get({lanes}, b.getI32Type());
      auto isNeg = [&](Value v) -> Value {
        Value bits = arith::BitcastOp::create(b, loc, i32Vec, v);
        return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, bits, words.constant(0));
      };
      if (loAttr) {
        double loD = loAttr.getValueAsDouble();
        Value loVec = fp.constant(float(loD));
        Value below = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, res, loVec);
        if (!std::signbit(loD)) {
          Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, res, loVec);
          Value takeTie = arith::AndIOp::create(b, loc, eq, isNeg(res));
          below = arith::OrIOp::create(b, loc, below, takeTie);
        }
        res = arith::SelectOp::create(b, loc, below, loVec, res);
      }
      if (hiAttr) {
        double hiD = hiAttr.getValueAsDouble();
        Value hiVec = fp.constant(float(hiD));
        Value above = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, res, hiVec);
        if (std::signbit(hiD)) {
          Value eq = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, res, hiVec);
          Value cFalse = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()), false));
          Value takeTie = arith::SelectOp::create(b, loc, isNeg(res), cFalse, eq);
          above = arith::OrIOp::create(b, loc, above, takeTie);
        }
        res = arith::SelectOp::create(b, loc, above, hiVec, res);
      }
    }
    if (type.getElementType().isF16())
      res = arith::TruncFOp::create(b, loc, type, res);
    if (!boundNaN)
      res = words.select(words.mask(words.equal(args[0], args[0])), res, args[0]).low;
    return DeviceValue(res);
  }
  if (code == "eq")
    return DeviceValue(words.equal(args[0], args[1]));
  if (code == "lt" || code == "gt" || code == "le" || code == "ge") {
    bool reverse = code == "gt" || code == "ge";
    Value order = words.less(args[reverse], args[!reverse], isUnsigned);
    // Ordered equality is disjoint from strict order. Inverting the
    // opposite predicate would return true for unordered float operands.
    if (code == "le" || code == "ge")
      order = arith::AddIOp::create(b, op->getLoc(), order, words.equal(args[0], args[1]));
    return DeviceValue(order);
  }
  if (code == "not")
    return DeviceValue(arith::SubIOp::create(b, op->getLoc(), words.constant(1), args[0].low));
  if (code == "xor")
    return DeviceValue(arith::SubIOp::create(b, op->getLoc(), words.constant(1), words.equal(args[0], args[1])));
  if (code == "and" || code == "or") {
    Value take = words.mask(args[0].low);
    return code == "or" ? words.select(take, args[0], args[1]) : words.select(take, args[1], args[0]);
  }
  if (code == "relu" && (type.getElementType().isF32() || type.getElementType().isF16()) && !args[0].high) {
    // x where it is greater than zero, else +0.0 (also for -0.0); then NaN back with its bits. Four native operations.
    Value x = args[0].low;
    Value f = DeviceArithmetic(b, loc, lanes, type.getElementType()).extend(x).low;
    Value zeroF = arith::ConstantOp::create(b, loc, b.getZeroAttr(f.getType()));
    Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(x.getType()));
    Value positive = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, f, zeroF);
    Value number = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, f, f);
    Value y = arith::SelectOp::create(b, loc, positive, x, zero);
    return DeviceValue(arith::SelectOp::create(b, loc, number, y, x));
  }
  if (code == "max" || code == "min" || code == "relu") {
    auto x = args[0];
    DeviceValue y;
    if (code == "relu") {
      Value zero = arith::ConstantOp::create(b, op->getLoc(), b.getZeroAttr(x.low.getType()));
      y = {zero, x.high ? zero : Value()};
    } else {
      y = args[1];
    }
    Value strictTakeY = code == "min" ? words.less(y, x, isUnsigned) : words.less(x, y, isUnsigned);
    Value takeY = strictTakeY;
    if (isa<FloatType>(type.getElementType())) {
      // OpenTSP-spec symmetric -0.0 < +0.0 across F16, F32, and promoted BF16.
      // For relu, y is +0.0 so yNeg = 0 and !yNeg = 1 (Relu(-0.0) = +0.0, NaN stays NaN).
      Value yF32 = type.getElementType().isF16()
                       ? Value(arith::ExtFOp::create(b, loc, VectorType::get({lanes}, b.getF32Type()), y.low))
                       : y.low;
      Value yBits = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), yF32);
      Value yNeg = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, yBits, words.constant(0)));
      Value tieSign = code == "min" ? yNeg : arith::SubIOp::create(b, loc, words.constant(1), yNeg);
      Value tieTakeY = arith::AndIOp::create(b, loc, words.equal(x, y), tieSign);
      takeY = arith::OrIOp::create(b, loc, strictTakeY, tieTakeY);
    }
    auto result = words.select(words.mask(takeY), y, x);
    if (code != "relu" && isa<FloatType>(type.getElementType()))
      result = words.select(words.mask(words.equal(y, y)), result, y);
    return result;
  }
  if (!args.empty() && args.front().high)
    return words.wide(op, code, args);
  SmallVector<Value> inputs;
  for (DeviceValue value : args)
    inputs.push_back(value.low);
  auto integer = dyn_cast<IntegerType>(type.getElementType());
  auto storage = integer ? VectorType::get(type.getShape(), b.getI32Type()) : type;
  auto v = narrow(b, op, code, inputs, storage);
  if (failed(v))
    return failure();
  if (source && (source.isF32() || source.isF16()) && (code == "add" || code == "sub" || code == "mul")) {
    // Native arithmetic canonicalizes NaNs. Carry the original encoding
    // through ordered selects, including a newly invalid arithmetic result.
    DeviceArithmetic arithmetic(b, loc, lanes, source);
    auto ordered = [&](Value value) -> Value {
      Value f = arithmetic.extend(value).low;
      return arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, f, f);
    };
    auto invalid = APFloat::getQNaN(cast<FloatType>(source).getFloatSemantics(), true);
    Value nan = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, invalid));
    DeviceValue answer = words.select(ordered(*v), *v, nan);
    answer = words.select(ordered(inputs[1]), answer, inputs[1]);
    return words.select(ordered(inputs[0]), answer, inputs[0]);
  }
  return integer ? words.truncate(integer, *v) : DeviceValue(*v);
}
} // namespace

FailureOr<DeviceValue> emitDeviceStep(OpBuilder &b, Operation *op, StringRef code, ArrayRef<DeviceValue> args,
                                      VectorType type, Type source, Type other) {
  return emitStep(b, op, code, args, type, source, other);
}

FailureOr<DeviceValue> emitPointwise(OpBuilder &b, Operation *op, ArrayRef<DeviceValue> operands,
                                      VectorType result) {
  if (auto map = dyn_cast<kernel::MapOp>(op)) {
    // The program's integer references are ordered scalar SSA slots. Preserve
    // repeated operands and materialize each rounding boundary independently.
    DictionaryAttr program = map.getProgram();
    SmallVector<DeviceValue> terms(operands);
    SmallVector<Type> types;
    for (auto input : op->getOperandTypes())
      types.push_back(cast<TensorType>(input).getElementType());
    for (auto attr : program.getAs<ArrayAttr>("steps")) {
      auto step = cast<DictionaryAttr>(attr);
      SmallVector<DeviceValue> args;
      auto refs = step.getAs<DenseI64ArrayAttr>("args").asArrayRef();
      StringRef code = step.getAs<StringAttr>("opcode").getValue();
      Type elem = step.getAs<TypeAttr>("type").getValue();
      Type source = refs.empty() ? Type() : types[refs.front()];
      bool raw = code == "copy" || code == "select" || (code == "cast" && source == elem);
      DeviceFloat math(b, op->getLoc(), result.getDimSize(0));
      for (int64_t ref : refs) {
        auto v = terms[ref];
        if (!raw && types[ref].isBF16() && v.low)
          v = math.unpackBFloat(v.low);
        else if (!raw && compactFloat(types[ref]) && v.low)
          v = math.unpackCompact(types[ref], v.low);
        args.push_back(v);
      }
      auto compute = [&](Type t) -> Type {
        return t && !raw && (t.isBF16() || compactFloat(t)) ? b.getF32Type() : t;
      };
      auto packOnnxCompact = [&](Value f32Val, int64_t sat, StringRef rm) -> Value {
        Value packed = math.packCompact(elem, f32Val, sat, rm);
        if (isa<Float8E8M0FNUType>(elem) && sat == 0 && rm == "nearest") {
          // ONNX 1.23.2 Cast-24 / CastLike-24 (saturate=0, round_mode=nearest):
          // Check raw input x against [2^-127, 2^127] BEFORE rounding (0 <= x < 2^-127 or x > 2^127 -> 0xFF).
          // Keep other 5 mode pairs, unspecified negatives, and StableHLO unchanged.
          int64_t lanes = result.getDimSize(0);
          DeviceWords w(b, op->getLoc(), lanes);
          Value rawBits = arith::BitcastOp::create(b, op->getLoc(), VectorType::get({lanes}, b.getI32Type()), f32Val);
          Value isNeg = arith::CmpIOp::create(b, op->getLoc(), arith::CmpIPredicate::slt, rawBits, w.constant(0));
          Value belowMin = arith::CmpIOp::create(b, op->getLoc(), arith::CmpIPredicate::slt, rawBits, w.constant(0x00400000));
          Value aboveMax = arith::CmpIOp::create(b, op->getLoc(), arith::CmpIPredicate::sgt, rawBits, w.constant(0x7f000000));
          Value res = arith::SelectOp::create(b, op->getLoc(), belowMin, w.constant(255), packed);
          res = arith::SelectOp::create(b, op->getLoc(), aboveMax, w.constant(255), res);
          packed = arith::SelectOp::create(b, op->getLoc(), isNeg, w.constant(255), res);
        }
        return packed;
      };
      if (code == "cast" && !raw && (elem.isBF16() || (compactFloat(elem) && (source.isF64() || source.isInteger())))) {
        // Going through F32 would round twice.
        DeviceWords words(b, op->getLoc(), result.getDimSize(0));
        DeviceValue rounded = args[0];
        if (elem.isBF16()) {
          auto packed = words.convert(op, compute(source), elem, args[0]);
          if (failed(packed))
            return failure();
          rounded = *packed;
        } else if (source.isInteger()) {
          bool isUnsigned = source.isUnsignedInteger() || source.isInteger(1);
          DeviceValue srcVal = args[0];
          if (!srcVal.high && !isUnsigned)
            srcVal.high = arith::SelectOp::create(
                b, op->getLoc(),
                arith::CmpIOp::create(b, op->getLoc(), arith::CmpIPredicate::slt, srcVal.low, words.constant(0)),
                words.constant(-1), words.constant(0));
          DeviceParameters p(op);
          rounded = packOnnxCompact(words.toFloat(srcVal, isUnsigned, /*intermediate=*/true),
                                    p.integer("saturate", 1), p.text("round_mode", "up"));
        } else {
          DeviceParameters p(op);
          rounded = packOnnxCompact(DeviceDouble(b, op->getLoc(), result.getDimSize(0)).narrow(args[0], true),
                                    p.integer("saturate", 1), p.text("round_mode", "up"));
        }
        terms.push_back(rounded);
        types.push_back(elem);
        continue;
      }
      auto value = emitStep(b, op, code, args, VectorType::get(result.getShape(), compute(elem)), compute(source),
                            refs.size() > 1 ? compute(types[refs[1]]) : Type());
      if (failed(value))
        return failure();
      if (!raw && elem.isBF16())
        *value = math.packBFloat(value->low);
      else if (!raw && compactFloat(elem)) {
        DeviceParameters p(op);
        *value = packOnnxCompact(value->low, p.integer("saturate", 1), p.text("round_mode", "up"));
      }
      terms.push_back(*value);
      types.push_back(elem);
    }
    DeviceValue out = terms[program.getAs<IntegerAttr>("result").getInt()];
    Type elem = cast<TensorType>(map.getOutput().getType()).getElementType();
    if (out.low.getType() != result || bool(out.high) != (elem.isInteger(64) || elem.isF64()))
      return op->emitOpError("invalid scalar program output representation");
    return out;
  }
  StringRef name = op->getName().getStringRef();
  if (auto call = dyn_cast<kernel::IterateOp>(op)) {
    name = call.getProgram().getAs<StringAttr>("operator").getValue();
    for (auto item : call.getBindings()) {
      auto binding = cast<DictionaryAttr>(item);
      if (binding.getAs<StringAttr>("name") == "alpha" && binding.getAs<StringAttr>("default") != "1")
        return op->emitOpError("requires an explicit scaled add strategy");
    }
  }
  auto code = llvm::StringSwitch<StringRef>(name)
                  .Cases({"torch.ops.aten.add.Tensor", "torch.ops.aten.add_.Tensor"}, "add")
                  .Cases({"torch.ops.aten.sub.Tensor", "torch.ops.aten.sub_.Tensor"}, "sub")
                  .Cases({"stablehlo.add", "arith.addf", "arith.addi"}, "add")
                  .Cases({"stablehlo.subtract", "arith.subf", "arith.subi"}, "sub")
                  .Cases({"stablehlo.multiply", "arith.mulf", "arith.muli"}, "mul")
                  .Default("");
  if (code.empty() || operands.size() != 2)
    return op->emitOpError("missing binary tile strategy");
  return emitStep(b, op, code, operands, result, {}, {});
}
} // namespace tspc::ir
