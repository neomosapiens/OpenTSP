#include "tspc/IR/ElementStorage.h"
#include "DeviceMap.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include "llvm/ADT/bit.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;
namespace tspc::ir {
FailureOr<SmallVector<uint64_t>> deviceLiteral(Value value) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor || !tensor.hasStaticShape())
    return failure();
  if (auto literal = value.getDefiningOp<kernel::LiteralOp>()) {
    if (literal.getSparse())
      return failure();
    return source::literalBits(literal.getPayload(), tensor);
  }
  if (auto *def = value.getDefiningOp(); def && def->getName().getStringRef() == "stablehlo.constant") {
    auto dense = dyn_cast_or_null<DenseElementsAttr>(def->getAttr("value"));
    if (!dense)
      return failure();
    SmallVector<uint64_t> bits;
    if (isa<IntegerType>(tensor.getElementType())) {
      for (const APInt &v : dense.getValues<APInt>())
        bits.push_back(v.getZExtValue());
    } else if (isa<FloatType>(tensor.getElementType())) {
      for (const APFloat &f : dense.getValues<APFloat>())
        bits.push_back(f.bitcastToAPInt().getZExtValue());
    } else {
      return failure();
    }
    if (int64_t(bits.size()) != tensor.getNumElements())
      return failure();
    return bits;
  }
  auto gen = value.getDefiningOp<kernel::GenerateOp>();
  if (!gen || gen->getNumOperands() || singleStep(gen) != "literal")
    return failure();
  auto params = gen.getProgram().getAs<DictionaryAttr>("parameters");
  if (auto attr = params.getAs<DictionaryAttr>("value")) {
    auto payload = attr.getAs<StringAttr>("payload");
    if (!payload)
      return failure();
    return source::literalBits(payload.getValue(), tensor);
  }
  SmallVector<uint64_t> bits;
  if (auto i = params.getAs<IntegerAttr>("value_int"))
    bits.push_back(i.getInt());
  else if (auto ints = params.getAs<DenseI64ArrayAttr>("value_ints"))
    bits.append(ints.asArrayRef().begin(), ints.asArrayRef().end());
  else if (auto f = params.getAs<FloatAttr>("value_float"))
    bits.push_back(f.getValue().bitcastToAPInt().getZExtValue());
  else if (auto floats = params.getAs<DenseF32ArrayAttr>("value_floats"))
    for (float f : floats.asArrayRef())
      bits.push_back(llvm::bit_cast<uint32_t>(f));
  else
    return failure();
  if (int64_t(bits.size()) != tensor.getNumElements())
    return failure();
  return bits;
}

static void emitBits(OpBuilder &b, Operation *op, Type elem, ArrayRef<uint64_t> payload, int64_t lanes,
                     SmallVectorImpl<DeviceValue> &output) {
  int64_t size = payload.size();
  VectorType word = VectorType::get({lanes}, encodedElement(elem) ? b.getI32Type() : elem);
  for (int64_t start = 0; start < size; start += lanes) {
    SmallVector<APInt> low, high;
    for (int64_t i = 0; i < lanes; ++i) {
      uint64_t bits = start + i < size ? payload[start + i] : 0;
      if (auto integer = dyn_cast<IntegerType>(elem); integer && integer.getWidth() < 32 && integer.getWidth() > 1) {
        APInt raw(integer.getWidth(), bits);
        bits = integer.isUnsigned() ? raw.getZExtValue() : uint64_t(raw.getSExtValue());
      }
      low.emplace_back(word.getElementTypeBitWidth(), elem.isInteger(1) ? bits != 0 : uint32_t(bits));
      if (elem.isInteger(64) || elem.isF64())
        high.emplace_back(32, bits >> 32);
    }
    auto constant = [&](ArrayRef<APInt> data) -> Value {
      if (auto fp = dyn_cast<FloatType>(word.getElementType())) {
        SmallVector<APFloat> floats;
        for (const auto &item : data)
          floats.emplace_back(fp.getFloatSemantics(), item);
        return arith::ConstantOp::create(b, op->getLoc(), DenseElementsAttr::get(word, ArrayRef<APFloat>(floats)));
      }
      return arith::ConstantOp::create(b, op->getLoc(), DenseElementsAttr::get(word, data));
    };
    Value first = constant(low);
    output.emplace_back(first, high.empty() ? Value() : constant(high));
  }
}

LogicalResult emitLiteral(OpBuilder &b, Operation *op, int64_t lanes, SmallVectorImpl<DeviceValue> &output) {
  auto payload = deviceLiteral(op->getResult(0));
  if (failed(payload))
    return op->emitOpError("expected dense embedded tensor storage");
  auto tensor = cast<RankedTensorType>(op->getResult(0).getType());
  auto elem = tensor.getElementType();
  emitBits(b, op, elem, *payload, lanes, output);
  return success();
}

LogicalResult DeviceEmitter::splat(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                   SmallVectorImpl<DeviceValue> &output, SmallVectorImpl<DeviceValue> &dimensions) {
  auto type = cast<RankedTensorType>(result.type);
  if (inputs.size() != 1 || inputs[0].capacity != type.getRank())
    return op->emitOpError("generated shape rank mismatch");
  auto loc = op->getLoc();
  auto elem = type.getElementType();
  auto params = cast<kernel::GenerateOp>(op).getProgram().getAs<DictionaryAttr>("parameters");
  uint64_t value = 0;
  if (auto attr = params.getAs<DictionaryAttr>("value")) {
    auto bytes = attr.getAs<StringAttr>("payload");
    if (!bytes)
      return op->emitOpError("missing fill scalar");
    auto raw = source::literalBits(bytes.getValue(), RankedTensorType::get({1}, elem));
    if (failed(raw))
      return op->emitOpError("invalid fill scalar");
    value = raw->front();
  }
  SmallVector<DeviceValue> fill;
  emitBits(b, op, elem, SmallVector<uint64_t>(lanes, value), lanes, fill);
  DeviceWords words(b, loc, lanes);
  auto zero = words.integer(0), one = words.integer(1);
  Value empty = zero.low, overflow = zero.low;
  auto either = [&](Value a, Value d) -> Value {
    return arith::SelectOp::create(b, loc, words.mask(a), a, d);
  };
  auto capacity = words.integer(result.capacity);
  DeviceValue count = one;
  for (int64_t axis = 0; axis < type.getRank(); ++axis) {
    auto dim = inputs[0].read(moves, loc, SmallVector<int64_t>(lanes, axis));
    if (!dim.high)
      return op->emitOpError("expected signed i64 extents");
    Value invalid = words.less(dim, zero);
    if (!type.isDynamicDim(axis)) {
      Value same = words.equal(dim, words.integer(type.getDimSize(axis)));
      invalid = arith::SubIOp::create(b, loc, one.low, same);
    }
    status.include(b, loc, invalid, 1, 2);
    if (type.hasStaticShape())
      continue;
    dimensions.push_back(dim);
    empty = either(empty, words.equal(dim, zero));
    // Record zero independently. It annihilates even a prefix too large
    // for the accumulator. Reject invalid signs before using any payload.
    if (result.capacity <= UINT32_MAX) {
      // Both factors fit in one unsigned word before multiplication.
      overflow = either(overflow, words.less(capacity, dim, true));
      count = words.product({count.low, zero.low}, {dim.low, zero.low});
      overflow = either(overflow, words.less(capacity, count, true));
    } else {
      auto divisor = words.select(words.mask(words.equal(count, zero)), one, count);
      auto bound = words.divide(capacity, divisor, b.getI64Type(), false, false);
      overflow = either(overflow, words.less(bound, dim, true));
      count = words.select(words.mask(overflow), one, words.product(count, dim));
    }
  }
  if (!type.hasStaticShape()) {
    overflow = either(overflow, words.less(capacity, count, true));
    overflow = arith::SelectOp::create(b, loc, words.mask(empty), zero.low, overflow);
    status.include(b, loc, overflow, 1, 3);
    count = words.select(words.mask(empty), zero, count);
  }
  auto word = [&](ArrayRef<int32_t> data) -> Value {
    auto vec = VectorType::get({lanes}, b.getI32Type());
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vec, data));
  };
  auto pad = arith::ConstantOp::create(b, loc, b.getZeroAttr(fill[0].low.getType()));
  DeviceValue blank(pad, fill[0].high ? pad.getResult() : Value());
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    if (type.hasStaticShape()) {
      output.push_back(fill[0]);
      continue;
    }
    SmallVector<int32_t> low, high;
    for (int64_t i = start; i < start + lanes; ++i) {
      low.push_back(int32_t(i));
      high.push_back(int32_t(uint64_t(i) >> 32));
    }
    DeviceValue position(word(low), word(high));
    output.push_back(words.select(words.mask(words.less(position, count)), fill[0], blank));
  }
  return success();
}
} // namespace tspc::ir
