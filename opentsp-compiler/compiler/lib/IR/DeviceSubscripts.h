#ifndef TSPC_IR_DEVICESUBSCRIPTS_H
#define TSPC_IR_DEVICESUBSCRIPTS_H
#include "DeviceParameters.h"
#include "DeviceVectors.h"

namespace tspc::ir {
/// Bind runtime parameters in source slot order. Both the fixed-shape
/// and the live-shape paths consume the same full-width axis records.
struct DeviceSubscripts : DeviceVectors {
  using Pair = DeviceValue;
  using Dims = llvm::SmallVector<int64_t>;
  using Shape = llvm::ArrayRef<int64_t>;
  mlir::Operation *op;
  llvm::ArrayRef<DeviceTensor> inputs;
  DeviceParameters params;
  Shape in, out;
  mlir::Type elem;
  Pair zero, one;

  DeviceSubscripts(DeviceEmitter &e, mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, mlir::RankedTensorType type)
      : DeviceVectors(e, op->getLoc()), op(op), inputs(inputs), params(op, inputs),
        in(mlir::cast<mlir::RankedTensorType>(inputs[0].logical).getShape()), out(type.getShape()),
        elem(type.getElementType()), zero(words.integer(0)), one(words.integer(1)) {}

  Value plus(Value x, Value y) { return mlir::arith::AddIOp::create(b, loc, x, y); }
  Value minus(Value x, Value y) { return mlir::arith::SubIOp::create(b, loc, x, y); }
  Value times(Value x, Value y) { return mlir::arith::MulIOp::create(b, loc, x, y); }
  Value eq(Value x, Value y) { return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::eq, x, y); }
  Value lt(Value x, Value y) { return mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::slt, x, y); }
  void reject(Value bad) { e.status.include(b, loc, bad, 1, 2); }
  void require(Value ok) { reject(minus(one.low, ok)); }

  Pair read(unsigned slot, int64_t i) {
    auto &input = inputs[params.slot(slot)];
    auto x = input.read(e.moves, loc, Dims(lanes, i));
    if (!x.high)
      x.high = select(lt(x.low, zero.low), words.constant(-1), zero.low);
    return x;
  }
  Value literal(llvm::ArrayRef<int32_t> v) {
    return mlir::arith::ConstantOp::create(b, loc, mlir::DenseElementsAttr::get(mlir::cast<mlir::VectorType>(zero.low.getType()), v));
  }

  // A selected axis has a triple of runtime parameters. Unselected
  // dimensions carry the identity. Count distinct matches to reject both
  // duplicates and invalid full-width signed axes.
  struct Axis {
    Pair first, end, stride;
    Value start, step;
  };
  llvm::SmallVector<Axis, 4> axes;
  mlir::LogicalResult bind(bool pad) {
    int64_t rank = in.size();
    int64_t count = inputs[1].capacity / (pad ? 2 : 1);
    if (count > rank || (pad && count * 2 != inputs[1].capacity) ||
        (!pad && (inputs.size() < 3 || inputs[2].capacity != count)) ||
        (params.slot(3) >= 0 && inputs[params.slot(3)].capacity != count) ||
        (!pad && params.slot(4) >= 0 && inputs[params.slot(4)].capacity != count))
      return op->emitOpError("inconsistent traversal parameter lengths");
    llvm::SmallVector<Value> seen(rank, zero.low);
    for (auto [d, n] : llvm::enumerate(in)) {
      auto length = inputs[0].dimensions.empty() ? words.integer(n) : inputs[0].dimensions[d];
      axes.push_back({zero, pad ? zero : length, one, {}, {}});
    }
    for (int64_t i = 0; i < count; ++i) {
      Pair first = read(1, i);
      Pair end = pad ? read(1, i + count) : read(2, i);
      Pair step = !pad && params.slot(4) >= 0 ? read(4, i) : one;
      if (params.slot(3) < 0) {
        seen[i] = one.low;
        axes[i] = {first, end, step, {}, {}};
        continue;
      }
      Pair key = read(3, i);
      for (int64_t d = 0; d < rank; ++d) {
        Value hit = plus(words.equal(key, words.integer(d)), words.equal(key, words.integer(d - rank)));
        Value use = words.mask(hit);
        seen[d] = select(use, hit, seen[d]);
        auto &axis = axes[d];
        axis.first = words.select(use, first, axis.first);
        axis.end = words.select(use, end, axis.end);
        if (!pad)
          axis.stride = words.select(use, step, axis.stride);
      }
    }
    Value total = zero.low;
    for (auto hit : seen)
      total = plus(total, hit);
    require(words.equal(total, words.constant(count)));
    return mlir::success();
  }
};
} // namespace tspc::ir
#endif
