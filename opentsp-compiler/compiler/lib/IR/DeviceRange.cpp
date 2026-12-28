#include "DeviceArithmetic.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceTensor.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::range(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                   SmallVectorImpl<DeviceValue> &output, SmallVectorImpl<DeviceValue> &dimensions) {
  auto shape = cast<RankedTensorType>(result.type);
  Type element = shape.getElementType();
  if (inputs.size() != 3 || shape.getRank() != 1 ||
      !(element.isF16() || element.isBF16() || element.isF32() || element.isF64() ||
        element.isInteger(16) || element.isInteger(32) || element.isInteger(64)))
    return op->emitOpError("invalid rounded recurrence domain");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  DeviceDouble dbl(b, loc, lanes);
  DeviceArithmetic num(b, loc, lanes, element);
  SmallVector<DeviceValue> operands;
  for (auto &input : inputs) {
    auto type = cast<RankedTensorType>(input.logical);
    if (type.getRank() > 1 || type.getElementType() != element || input.capacity != 1)
      return op->emitOpError("expected three recurrence scalars of the result type");
    operands.push_back(input.read(moves, loc, SmallVector<int64_t>(lanes, 0)));
  }
  auto combine = [&](DeviceValue x, DeviceValue y, bool subtract) -> DeviceValue {
    if (element.isF64())
      return dbl.add(x, y, subtract);
    if (element.isF16() || element.isBF16() || element.isF32()) {
      DeviceValue ax = num.extend(x), ay = num.extend(y);
      Value z = subtract ? Value(arith::SubFOp::create(b, loc, ax.low, ay.low))
                         : Value(arith::AddFOp::create(b, loc, ax.low, ay.low));
      return num.finish(z);
    }
    return words.truncate(cast<IntegerType>(element), words.plus(x, subtract ? words.negate(y) : y));
  };
  // The source function subtracts in the declared type. Only the
  // quotient uses binary32. Reassociating either operation changes n.
  DeviceValue delta = operands[2], carry = operands[0];
  auto difference = combine(operands[1], carry, true);
  bool narrowFloat = element.isF16() || element.isBF16();
  auto distance = narrowFloat ? FailureOr<DeviceValue>(num.extend(difference))
                              : words.convert(op, element, b.getF32Type(), difference);
  auto step = narrowFloat ? FailureOr<DeviceValue>(num.extend(delta))
                          : words.convert(op, element, b.getF32Type(), delta);
  if (failed(distance) || failed(step))
    return failure();
  Value quotient = fp.divide(distance->low, step->low);
  Value rounded = fp.round(quotient, "ceil");
  Value zero = fp.constant(0);
  Value positive = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, zero, rounded);
  Value nonnegative = arith::SelectOp::create(b, loc, positive, rounded, zero);
  Value fits = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, nonnegative, fp.constant(0x1p63f));
  Value special = arith::AddIOp::create(b, loc, fp.isNaN(rounded), fp.isInf(rounded, true, true));
  Value invalid = arith::SelectOp::create(b, loc, fits, special, words.constant(1));
  auto n = words.convert(op, b.getF32Type(), b.getI64Type(), nonnegative);
  if (failed(n))
    return failure();
  auto limit = words.integer(result.capacity);
  if (shape.hasStaticShape()) {
    invalid = arith::SelectOp::create(b, loc, words.mask(words.equal(*n, limit)), invalid, words.constant(1));
  } else {
    status.include(b, loc, words.less(limit, *n), 1, 3);
  }
  status.include(b, loc, invalid, 1, 2);
  dimensions.push_back(*n);

  // Carry the rounded result of each individual addition, including at
  // vector and image boundaries. A masked tail has no observable effect.
  Value empty = arith::ConstantOp::create(b, loc, b.getZeroAttr(carry.low.getType()));
  DeviceValue pad(empty, carry.high ? empty : Value());
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t end = std::min(result.capacity, start + lanes);
    DeviceValue chunk = carry;
    for (int64_t i = start; i < end; ++i) {
      if (i != start)
        chunk = words.select(laneMask(loc, i - start, i - start + 1), carry, chunk);
      if (i + 1 < result.capacity)
        carry = combine(carry, delta, false);
    }
    if (!shape.hasStaticShape()) {
      auto offsets = [&](unsigned shift) -> Value {
        SmallVector<int32_t> data;
        for (int64_t i = 0; i < lanes; ++i)
          data.push_back(int32_t(uint64_t(start + i) >> shift));
        auto type = VectorType::get({lanes}, b.getI32Type());
        return arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(type, ArrayRef<int32_t>(data)));
      };
      Value inside = words.mask(words.less({offsets(0), offsets(32)}, *n));
      chunk = words.select(inside, chunk, pad);
    }
    output.push_back(chunk);
  }
  return success();
}
} // namespace tspc::ir
