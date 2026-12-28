#include "tspc/Sched/LaneDemand.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>

using namespace mlir;
namespace tt = tspc::tile;
namespace tspc::sched {
llvm::DenseSet<Operation *> unobservedMxmTails(Block &body) {
  llvm::DenseMap<Value, llvm::BitVector> needed;
  llvm::DenseSet<Operation *> unobserved;
  if (!llvm::any_of(body, [](Operation &op) { return isa<tt::MatvecOp, tt::MatvecDynOp, tt::MatvecConstOp, tt::GatherMatvecOp>(op); }))
    return unobserved;
  auto width = [](Value value) -> int64_t {
    auto type = dyn_cast<VectorType>(value.getType());
    return type && type.getRank() == 1 && type.getDimSize(0) == geometry().VL ? geometry().VL : 0;
  };
  auto add = [&](Value value, const llvm::BitVector &lanes) {
    int64_t size = width(value);
    if (!size) return;
    auto &bits = needed[value];
    if (bits.empty()) bits.resize(size);
    if (int64_t(lanes.size()) == size) bits |= lanes;
    else bits.set(); // a shape-changing/unknown operation demands everything
  };
  auto allInputs = [&](Operation &op) {
    for (Value operand : op.getOperands()) {
      int64_t size = width(operand);
      if (size) add(operand, llvm::BitVector(size, true));
    }
  };
  for (Operation &op : llvm::reverse(body)) {
    if (isa<func::ReturnOp, tt::WriteRowOp, tt::StateStoreOp>(op)) {
      // Stores conservatively observe every lane until their range semantics
      // and lowering are independently proved. Returns expose the full vector.
      allInputs(op);
      continue;
    }
    if (op.getNumResults() != 1) {
      if (op.getNumResults() == 0 || llvm::any_of(op.getResults(), [&](Value v) { return needed.count(v); }))
        allInputs(op);
      continue;
    }
    Value result = op.getResult(0);
    int64_t size = width(result);
    if (!size) {
      allInputs(op);
      continue;
    }
    llvm::BitVector demand(size);
    if (auto it = needed.find(result); it != needed.end()) demand = it->second;
    int64_t rows = -1;
    if (auto m = dyn_cast<tt::MatvecOp>(op)) rows = m.getRows();
    else if (auto m = dyn_cast<tt::MatvecDynOp>(op)) rows = m.getRows().size();
    else if (auto m = dyn_cast<tt::MatvecConstOp>(op)) rows = cast<ShapedType>(m.getMatrix().getType()).getDimSize(0);
    else if (auto m = dyn_cast<tt::GatherMatvecOp>(op)) rows = m.getRows();
    if (rows >= 0) {
      bool tail = false;
      for (int64_t lane = rows; lane < size; ++lane) tail |= demand[lane];
      if (!tail) unobserved.insert(&op);
      // Dot products may mix every input lane, including nonfinite values in
      // zero-padded columns. This analysis never rewrites that L1 contract.
      if (demand.any()) allInputs(op);
      continue;
    }
    if (demand.none()) continue;
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      if (auto constant = select.getCondition().getDefiningOp<arith::ConstantOp>()) {
        auto predicate = dyn_cast<DenseIntElementsAttr>(constant.getValue());
        if (predicate && predicate.getElementType().isInteger(1) && predicate.getNumElements() == size) {
          llvm::BitVector yes(size), no(size);
          int64_t lane = 0;
          for (bool bit : predicate.getValues<bool>()) {
            if (demand[lane]) (bit ? yes : no).set(lane);
            ++lane;
          }
          add(select.getTrueValue(), yes);
          add(select.getFalseValue(), no);
          continue;
        }
      }
      for (Value operand : op.getOperands()) add(operand, demand);
    } else if (auto shift = dyn_cast<tt::ShiftOp>(op)) {
      llvm::BitVector source(size);
      for (int64_t lane = 0; lane < size; ++lane) {
        __int128 index = (__int128)lane - shift.getBy();
        if (demand[lane] && index >= 0 && index < size) source.set(int64_t(index));
      }
      add(shift.getX(), source);
    } else if (auto permute = dyn_cast<tt::PermuteOp>(op)) {
      llvm::BitVector source(size);
      for (int64_t lane = 0; lane < size; ++lane) {
        int64_t index = permute.getMap()[lane];
        if (demand[lane] && index >= 0 && index < size) source.set(index);
      }
      add(permute.getX(), source);
    } else if (auto distribute = dyn_cast<tt::DistributeFirstOp>(op)) {
      llvm::BitVector source(size);
      for (int64_t lane = 0; lane < size; ++lane)
        if (demand[lane]) source.set(lane / 16 * 16);
      add(distribute.getX(), source);
    } else if (isa<tt::ReduceOp, tt::ReduceBcastOp>(op)) {
      allInputs(op);
    } else if (op.getName().getDialectNamespace() == "arith" || op.getName().getDialectNamespace() == "math") {
      // Accepted vector arithmetic/casts are lanewise. Different vector sizes
      // fall back to all input lanes in add(), as do scalar consumers above.
      for (Value operand : op.getOperands()) add(operand, demand);
    } else {
      allInputs(op);
    }
  }
  return unobserved;
}
} // namespace tspc::sched
