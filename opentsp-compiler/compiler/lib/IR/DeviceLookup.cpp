#include "DeviceTensor.h"
#include "tspc/Kernel/KernelOps.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::lookup(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                                    SmallVectorImpl<DeviceValue> &output) {
  int64_t axis = 0;
  unsigned from = 0, slots = 1;
  bool write = false;
  if (auto indexed = dyn_cast<kernel::IndexedOp>(op)) {
    auto code = singleStep(op);
    if (code == "take_elements" || code == "take_tuples" || code == "update_elements" || code == "update_tuples")
      return this->indices(op, inputs, shape, output);
    if (code == "place_maxima")
      return this->unpool(op, inputs, shape, output);
    if (code == "update_cache")
      return this->scatterCache(op, inputs, shape, output);
    auto program = indexed.getProgram();
    auto steps = program.getAs<ArrayAttr>("steps");
    if (steps.size() != 1 || inputs.size() != 2)
      return op->emitOpError("missing indexed device sequence");
    auto step = cast<DictionaryAttr>(steps[0]);
    if (step.getAs<StringAttr>("opcode") != "take")
      return op->emitOpError("missing indexed device step ") << step.get("opcode");
    auto operand = step.getAs<DenseI64ArrayAttr>("args");
    from = operand[0];
    slots = operand[1];
    auto params = program.getAs<DictionaryAttr>("parameters");
    if (auto attr = params.getAs<IntegerAttr>("axis"))
      axis = attr.getInt();
  } else {
    auto name = cast<kernel::ServingOp>(op).getProgram().getAs<StringAttr>("kernel");
    write = name == "kv_write" || name == "state_write";
    if (name == "kv_write")
      slots = 2;
  }
  return indexedRows(op, inputs[from], inputs[slots], shape, output, axis,
                     write ? &inputs[3 - slots] : nullptr, true);
}

LogicalResult DeviceEmitter::indexedRows(Operation *op, const DeviceTensor &table, const DeviceTensor &indices,
                                         DeviceShape shape, SmallVectorImpl<DeviceValue> &output,
                                         int64_t axis, const DeviceTensor *update, bool wrap) {
  bool write = update != nullptr;
  auto data = cast<RankedTensorType>(table.logical);
  auto idx = cast<RankedTensorType>(indices.logical);
  auto result = cast<RankedTensorType>(shape.type);
  if (!data.hasStaticShape() || !idx.hasStaticShape() || !result.hasStaticShape())
    return op->emitOpError("unresolved indexed device shape");
  if (axis < 0)
    axis += data.getRank();
  if (axis < 0 || axis >= data.getRank())
    return op->emitOpError("invalid gather axis");
  SmallVector<int64_t> gathered(data.getShape().take_front(axis));
  llvm::append_range(gathered, idx.getShape());
  llvm::append_range(gathered, data.getShape().drop_front(axis + 1));
  auto rows = write ? cast<RankedTensorType>(update->logical) : result;
  if (rows.getShape() != ArrayRef<int64_t>(gathered) || (write && result != data))
    return op->emitOpError("inconsistent gather or update dimensions");
  int64_t n = data.getDimSize(axis);
  int64_t queries = idx.getNumElements();
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  auto integer = [&](int64_t x) {
    Value lo = words.constant(int32_t(x));
    return DeviceValue(lo, words.constant(int32_t(uint64_t(x) >> 32)));
  };

  // Validate and normalize the entire index, even if the chosen table
  // happens to fit in one word. Tails cannot raise a spurious fault.
  DeviceTensor normalized;
  for (int64_t start = 0; start < queries; start += lanes) {
    auto value = indices.at(start / lanes);
    if (!value.high) {
      Value sign = words.less(value.low, words.constant(0));
      value.high = arith::SelectOp::create(b, loc, words.mask(sign), words.constant(-1), words.constant(0));
    }
    auto below = words.less(value, integer(wrap ? -n : 0));
    auto less = words.less(value, integer(n));
    Value invalid = arith::SelectOp::create(b, loc, words.mask(less), below, words.constant(1));
    status.include(b, loc, invalid, std::min(lanes, queries - start));
    if (!wrap) {
      normalized.append(value);
      continue;
    }
    auto shifted = words.wide(op, "add", {value, integer(n)});
    if (failed(shifted))
      return failure();
    normalized.append(words.select(words.mask(words.less(value, integer(0))), *shifted, value));
  }
  if (!result.getNumElements())
    return success();
  int64_t inner = 1;
  for (int64_t d : data.getShape().drop_front(axis + 1))
    inner *= d;

  if (write) {
    // Each update reads the same input pool. Resolve conflicts in
    // source order so the final occurrence of a repeated row wins.
    const auto &values = *update;
    for (int64_t start = 0; start < table.capacity; start += lanes) {
      auto current = table.at(start / lanes);
      SmallVector<int64_t> offsets;
      SmallVector<int32_t> rowNumbers(lanes);
      for (int64_t i = start; i < std::min(start + lanes, table.capacity); ++i) {
        rowNumbers[i - start] = int32_t(i / inner);
        offsets.push_back(i % inner);
      }
      auto vector = VectorType::get({lanes}, b.getI32Type());
      Value row = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vector, ArrayRef<int32_t>(rowNumbers)));
      for (int64_t q = 0; q < queries; ++q) {
        auto key = normalized.read(moves, loc, SmallVector<int64_t>(lanes, q));
        Value match = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, key.low, row);
        if (n > int64_t(UINT32_MAX)) {
          SmallVector<int32_t> upper(lanes);
          for (int64_t k = 0; k < int64_t(offsets.size()); ++k)
            upper[k] = int32_t(uint64_t((start + k) / inner) >> 32);
          Value high = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vector, ArrayRef<int32_t>(upper)));
          Value same = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, key.high, high);
          match = words.mask(arith::SelectOp::create(b, loc, same, words.predicate(match), words.constant(0)));
        }
        auto candidate = values.read(moves, loc, offsets);
        auto elem = data.getElementType();
        if (elem != rows.getElementType()) {
          auto type = VectorType::get({lanes}, elem);
          if (elem.isF16() && rows.getElementType().isF32())
            candidate.low = arith::TruncFOp::create(b, loc, type, candidate.low);
          else if (elem.isF32() && rows.getElementType().isF16())
            candidate.low = arith::ExtFOp::create(b, loc, type, candidate.low);
          else
            return op->emitOpError("missing conversion for pool update");
        }
        current = words.select(match, candidate, current);
        for (auto &offset : offsets)
          offset += inner;
      }
      output.push_back(current);
    }
    return success();
  }

  // A bounded scan only reads static, valid coordinates. Select from
  // the computed table on the device. No query controls a host transfer.
  for (int64_t start = 0; start < result.getNumElements(); start += lanes) {
    int64_t live = std::min(lanes, result.getNumElements() - start);
    SmallVector<int64_t> query, bases;
    for (int64_t i = start; i < start + live; ++i) {
      query.push_back((i / inner) % queries);
      bases.push_back((i / inner / queries) * n * inner + i % inner);
    }
    DeviceValue key = normalized.read(moves, loc, query);
    DeviceValue selected;
    for (int64_t row = 0; row < n; ++row) {
      SmallVector<int64_t> offsets;
      for (auto base : bases)
        offsets.push_back(base + row * inner);
      auto candidate = table.read(moves, loc, offsets);
      if (!row) {
        selected = candidate;
        continue;
      }
      Value equal = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, key.low, words.constant(int32_t(row)));
      if (n > int64_t(UINT32_MAX)) {
        Value upper = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, key.high,
                                           words.constant(int32_t(uint64_t(row) >> 32)));
        Value both = arith::SelectOp::create(b, loc, upper, words.predicate(equal), words.constant(0));
        equal = words.mask(both);
      }
      selected = words.select(equal, candidate, selected);
    }
    if (!n) {
      // No table lane exists. Every live query has already set the fault.
      auto elem = data.getElementType();
      Type word = elem.isInteger() ? b.getI32Type() : elem;
      Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(VectorType::get({lanes}, word)));
      selected = {zero, elem.isInteger(64) ? zero : Value()};
    }
    output.push_back(selected);
  }
  return success();
}
} // namespace tspc::ir
