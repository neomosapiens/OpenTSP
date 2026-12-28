#include "DeviceCompact.h"

using namespace mlir;
namespace tspc::ir {
DeviceArrays::Array DeviceArrays::positions(int32_t base) {
  Array result;
  for (int64_t v = 0; v < vectors(); ++v) {
    SmallVector<int32_t> at(lanes);
    for (int64_t i = 0; i < lanes; ++i)
      at[i] = int32_t(v * lanes + i) + base;
    result.push_back(arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(cast<VectorType>(zero.getType()), at)));
  }
  return result;
}

DeviceArrays::Array DeviceArrays::moved(ArrayRef<Value> x, int64_t by) {
  Array result, sources(x);
  Value empty = arith::ConstantOp::create(b, loc, b.getZeroAttr(x.front().getType()));
  sources.push_back(empty);
  for (int64_t v = 0; v < vectors(); ++v) {
    SmallVector<int64_t> offsets;
    bool any = false;
    for (int64_t i = 0; i < lanes; ++i) {
      int64_t from = v * lanes + i + by;
      bool valid = from >= 0 && from < size;
      any |= valid;
      offsets.push_back(valid ? from : int64_t(x.size()) * lanes + i);
    }
    result.push_back(any ? e.moves.take(loc, sources, offsets) : empty);
  }
  return result;
}

DeviceArrays::Array DeviceArrays::inside(ArrayRef<Value> flags) {
  Array result(flags);
  if (size % lanes)
    result.back() = arith::SelectOp::create(b, loc, e.laneMask(loc, 0, size % lanes), result.back(), zero);
  return result;
}

DeviceArrays::Array DeviceArrays::count(ArrayRef<Value> flags, Value *total) {
  Array result;
  Value before = zero;
  const int64_t width = std::min(size, lanes);
  DeviceArrays one(e, loc, lanes);
  for (auto [v, flag] : llvm::enumerate(flags)) {
    Value sum = flag;
    for (int64_t distance = 1; distance < width; distance *= 2)
      sum = arith::AddIOp::create(b, loc, sum, one.moved({sum}, -distance).front());
    result.push_back(arith::AddIOp::create(b, loc, sum, before));
    before = e.moves.take(loc, {result.back()}, SmallVector<int64_t>(lanes, std::min<int64_t>(size - v * lanes, lanes) - 1));
  }
  if (total)
    *total = before;
  return result;
}

DeviceArrays::Array DeviceArrays::fill(Array x, bool fromRight) {
  for (int64_t distance = 1; distance < size; distance *= 2) {
    Array other = moved(x, fromRight ? distance : -distance);
    for (auto [mine, theirs] : llvm::zip_equal(x, other)) {
      Value none = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mine, zero);
      mine = arith::SelectOp::create(b, loc, none, theirs, mine);
    }
  }
  return x;
}

DeviceArrays::Array DeviceArrays::delayed(Array x, Value distance, int64_t limit) {
  for (int64_t step = 1; step <= limit; step *= 2) {
    Value bit = arith::AndIOp::create(b, loc, distance, words.constant(int32_t(step)));
    Value stays = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, bit, zero);
    Array other = moved(x, -step);
    for (auto [mine, theirs] : llvm::zip_equal(x, other))
      mine = arith::SelectOp::create(b, loc, stays, mine, theirs);
  }
  return x;
}

DeviceCompaction::DeviceCompaction(DeviceEmitter &e, Location loc, ArrayRef<Value> given, int64_t size)
    : DeviceArrays(e, loc, size) {
  Array flags = inside(given), sums = count(flags, &total), left;
  for (auto [flag, sum, next] : llvm::zip_equal(flags, sums, positions(1))) {
    Value gaps = arith::SubIOp::create(b, loc, next, sum);
    left.push_back(words.select(words.mask(flag), DeviceValue(gaps), DeviceValue(zero)).low);
  }
  for (int64_t distance = 1; distance < size; distance *= 2) {
    Array leaving;
    for (Value &x : left) {
      Value bit = arith::AndIOp::create(b, loc, x, words.constant(int32_t(distance)));
      Value stays = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, bit, zero);
      leaving.push_back(arith::SelectOp::create(b, loc, stays, zero, x));
      x = arith::SelectOp::create(b, loc, stays, x, zero);
    }
    Step step{distance, {}};
    for (auto [x, y] : llvm::zip_equal(left, moved(leaving, distance))) {
      step.arrived.push_back(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, y, zero));
      x = arith::OrIOp::create(b, loc, x, y);
    }
    steps.push_back(std::move(step));
  }
  for (Value at : positions())
    live.push_back(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, at, total));
}

DeviceArrays::Array DeviceCompaction::apply(Array x) {
  for (const Step &step : steps)
    for (auto [mine, theirs, arrived] : llvm::zip_equal(x, moved(x, step.distance), step.arrived))
      mine = arith::SelectOp::create(b, loc, arrived, theirs, mine);
  Value empty = arith::ConstantOp::create(b, loc, b.getZeroAttr(x.front().getType()));
  for (auto [mine, valid] : llvm::zip_equal(x, live))
    mine = arith::SelectOp::create(b, loc, valid, mine, empty);
  return x;
}

LogicalResult DeviceEmitter::compact(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                     SmallVectorImpl<DeviceValue> &output,
                                     SmallVectorImpl<DeviceValue> &dimensions, bool rowMajor) {
  if (inputs.size() != 1)
    return op->emitOpError("coordinate compaction needs one input");
  auto &source = inputs.front();
  auto shape = cast<RankedTensorType>(source.logical);
  auto rank = shape.getRank();
  auto outType = cast<RankedTensorType>(result.type);
  int64_t rankAxis = rowMajor ? 1 : 0;
  int64_t countAxis = rowMajor ? 0 : 1;
  if (!shape.hasStaticShape() || outType.getRank() != 2 ||
      (!outType.isDynamicDim(rankAxis) && outType.getDimSize(rankAxis) != rank))
    return op->emitOpError("inconsistent bounded coordinate space");
  int64_t outCols = outType.isDynamicDim(countAxis) ? source.capacity : outType.getDimSize(countAxis);
  if (outCols < 0 || (rank && outCols > INT64_MAX / rank) || result.capacity != rank * outCols)
    return op->emitOpError("inconsistent bounded coordinate space");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  auto zero = words.constant(0), one = words.constant(1);
  if (source.capacity > INT32_MAX || result.capacity > INT32_MAX)
    return op->emitOpError("coordinate compaction over more than 2^31 elements");
  SmallVector<Value> flags;
  for (int64_t start = 0; start < source.capacity; start += lanes) {
    DeviceValue chunk = source.at(start / lanes);
    Value isZero;
    auto word = cast<VectorType>(chunk.low.getType());
    if (isa<FloatType>(word.getElementType())) {
      if (word.getElementType().isF16()) {
        word = VectorType::get({lanes}, b.getF32Type());
        chunk.low = arith::ExtFOp::create(b, loc, word, chunk.low);
      }
      Value z = arith::ConstantOp::create(b, loc, b.getZeroAttr(word));
      Value equal = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, chunk.low, z);
      isZero = words.predicate(equal);
    } else {
      if (shape.getElementType().isF64()) // -0.0 is zero
        chunk.high = arith::AndIOp::create(b, loc, chunk.high, words.constant(INT32_MAX));
      if (shape.getElementType().isBF16()) // the 16-bit code of -0.0 has only its sign bit
        chunk.low = arith::AndIOp::create(b, loc, chunk.low, words.constant(0x7fff));
      isZero = words.equal(chunk, {zero, chunk.high ? zero : Value()});
    }
    flags.push_back(arith::SubIOp::create(b, loc, one, isZero));
  }
  DeviceCompaction front(*this, loc, flags, source.capacity);
  Value count = source.capacity ? front.total : zero;
  DeviceValue count64(count, zero);
  if (!outType.isDynamicDim(countAxis) && (source.capacity != 0 || outCols != 0)) {
    Value invalid = arith::SubIOp::create(b, loc, one, words.equal(count64, words.integer(outCols)));
    status.include(b, loc, invalid, 1, 2);
  }
  if (!outType.hasStaticShape()) {
    if (rowMajor) {
      dimensions.push_back(count64);
      dimensions.push_back(words.integer(rank));
    } else {
      dimensions.push_back(words.integer(rank));
      dimensions.push_back(count64);
    }
  }
  if (!result.capacity)
    return success();
  if (!source.capacity) {
    output.append((result.capacity + lanes - 1) / lanes, DeviceValue(zero, zero));
    return success();
  }
  // The coordinates of the selected elements along each axis, in front. All others are zero.
  SmallVector<SmallVector<Value>> along;
  int64_t stride = source.capacity;
  for (int64_t axis = 0; axis < rank; ++axis) {
    int64_t size = shape.getDimSize(axis);
    stride /= size;
    SmallVector<Value> coordinates;
    for (int64_t start = 0; start < source.capacity; start += lanes) {
      SmallVector<int32_t> values(lanes, 0);
      for (int64_t i = start; i < std::min(start + lanes, source.capacity); ++i)
        values[i - start] = int32_t(i / stride % size);
      coordinates.push_back(arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(cast<VectorType>(zero.getType()), values)));
    }
    along.push_back(front.apply(std::move(coordinates)));
  }
  // One row for each axis has a live length, so row n starts at n * count.
  if (!rowMajor && outType.isDynamicDim(countAxis)) {
    DeviceArrays whole(*this, loc, result.capacity);
    SmallVector<Value> all;
    for (auto &row : llvm::reverse(along)) {
      if (!all.empty())
        all = whole.delayed(std::move(all), count, source.capacity);
      all.resize(whole.vectors(), zero);
      for (auto [into, from] : llvm::zip(all, row))
        into = arith::OrIOp::create(b, loc, into, from);
    }
    for (Value value : all)
      output.push_back({value, zero});
    return success();
  }
  SmallVector<Value> rows;
  for (auto &row : along)
    llvm::append_range(rows, row);
  const int64_t rowLanes = int64_t(along.front().size()) * lanes, empty = int64_t(rows.size()) * lanes;
  rows.push_back(zero);
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    SmallVector<int64_t> offsets;
    for (int64_t i = start; i < start + lanes; ++i) {
      int64_t axis = rowMajor ? i % rank : i / outCols, element = rowMajor ? i / rank : i % outCols;
      offsets.push_back(i < result.capacity && element < source.capacity ? axis * rowLanes + element : empty + i - start);
    }
    output.push_back({moves.take(loc, rows, offsets), zero});
  }
  return success();
}
} // namespace tspc::ir
