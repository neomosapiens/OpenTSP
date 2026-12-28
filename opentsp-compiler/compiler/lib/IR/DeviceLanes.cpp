#include "DeviceLanes.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include <map>

using namespace mlir;

namespace tspc::ir {
// `destinations` names the lanes of every source element. The value of any other lane is unspecified.
Value DeviceLanes::gather(Location loc, ArrayRef<Value> source, const Destinations &destinations) {
  // Seed one destination per distinct source element. Group simultaneous
  // moves by source window and displacement. Subsequent rounds double each
  // seed's multiplicity using only lanes filled by the previous round.
  using Moves = std::map<std::pair<int64_t, int64_t>, SmallVector<int64_t>>;
  auto apply = [&](Value previous, const Moves &moves, ArrayRef<Value> inputs) {
    Value result = previous;
    for (const auto &[move, targets] : moves) {
      auto [window, by] = move;
      Value moved = shift(loc, inputs[window], by);
      if (result) {
        SmallVector<bool> mask(lanes, false);
        for (auto t : targets)
          mask[t] = true;
        auto type = VectorType::get({lanes}, b.getI1Type());
        Value pick = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, ArrayRef<bool>(mask)));
        moved = arith::SelectOp::create(b, loc, pick, moved, result);
      }
      result = moved;
    }
    return result;
  };
  Moves seed;
  int64_t copies = 0;
  for (const auto &[offset, targets] : destinations) {
    int64_t first = targets.front();
    seed[{offset / lanes, first - offset % lanes}].push_back(first);
    copies = std::max(copies, int64_t(targets.size()));
  }
  Value result = apply({}, seed, source);
  for (int64_t ready = 1; ready < copies; ready *= 2) {
    Moves spread;
    for (const auto &[offset, targets] : destinations) {
      int64_t end = std::min(int64_t(targets.size()), 2 * ready);
      for (int64_t i = ready; i < end; ++i)
        spread[{0, targets[i] - targets[i - ready]}].push_back(targets[i]);
    }
    result = apply(result, spread, {result});
  }
  return result;
}

// Element first + i * stride in lane i, for i < count. Callers usually want the same of first + 1, first + 2, and so
// on: the columns of a matrix. All columns of a square block together need one shift and one selection per vector and
// bit of the row number. `merged(m, i, column)` has the final value in lane l for the bits of l from m up, and still
// row i's own order for the bits below m.
Value DeviceLanes::column(Location loc, ArrayRef<Value> source, int64_t first, int64_t stride, int64_t count) {
  const int64_t size = llvm::PowerOf2Ceil(count), column = first % size, total = int64_t(source.size()) * lanes;
  Block &block = blocks[chipTag][{SmallVector<Value, 4>(source), {first - column, stride, count}}];
  auto merged = [&](auto &self, int64_t m, int64_t i, int64_t bits) -> Value {
    if (auto found = block.find({m, i, bits}); found != block.end())
      return found->second;
    Value result;
    if (m == size) {
      Destinations row;
      for (int64_t j = 0, from = first - column + i * stride; j < size; ++j)
        if (from + j >= 0 && from + j < total)
          row[from + j].push_back(j);
      result = gather(loc, source, row);
    } else {
      Value low = self(self, 2 * m, i, bits & ~m);
      Value high = i + m < count ? self(self, 2 * m, i + m, bits & ~m) : Value();
      if (bits & m)
        low = shift(loc, low, -m);
      else if (high)
        high = shift(loc, high, m);
      result = low;
      if (high) {
        SmallVector<bool> mask(lanes, false);
        for (int64_t lane = 0; lane < size; ++lane)
          mask[lane] = lane & m;
        auto type = VectorType::get({lanes}, b.getI1Type());
        Value pick = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, ArrayRef<bool>(mask)));
        result = arith::SelectOp::create(b, loc, pick, high, low);
      }
    }
    block[{m, i, bits}] = result;
    return result;
  };
  return merged(merged, 1, 0, column);
}

// Offsets that are runs of equal length and stride. Null where they are not, or where single moves are as good.
Value DeviceLanes::takeColumns(Location loc, ArrayRef<Value> source, ArrayRef<int64_t> offsets) {
  constexpr size_t kShortest = 8;
  if (offsets.size() < kShortest)
    return {};
  const int64_t stride = offsets[1] - offsets[0];
  size_t count = 2;
  while (count < offsets.size() && offsets[count] - offsets[count - 1] == stride)
    ++count;
  if (stride <= 1 || count < kShortest)
    return {};
  for (size_t i = 0; i < offsets.size(); ++i)
    if (offsets[i] != offsets[i / count * count] + int64_t(i % count) * stride)
      return {};
  SmallVector<Value> columns;
  Destinations destinations;
  // A block has a power of two of rows, which the lanes of a vector need not be. Cut longer runs.
  const size_t longest = llvm::bit_floor(uint64_t(lanes));
  for (size_t i = 0, live; i < offsets.size(); i += live) {
    live = std::min({longest, count - i % count, offsets.size() - i});
    for (size_t j = 0; j < live; ++j)
      destinations[int64_t(columns.size() * lanes + j)].push_back(int64_t(i + j));
    columns.push_back(column(loc, source, offsets[i], stride, int64_t(live)));
  }
  return columns.size() == 1 ? columns.front() : gather(loc, columns, destinations);
}

Value DeviceLanes::shift(Location loc, Value x, int64_t by) {
  return by ? Value(tile::ShiftOp::create(b, loc, x.getType(), x, by)) : x;
}

Value DeviceLanes::take(Location loc, ArrayRef<Value> source, ArrayRef<int64_t> offsets) {
  constexpr int64_t kSuperlane = 16;
  SmallVector<int64_t> wanted(offsets);
  const bool repeat = wanted.size() > 1 && llvm::all_equal(wanted);
  const Address element{source[wanted.front() / lanes], wanted.front() % lanes};
  if (repeat) {
    if (auto found = splats[chipTag].find(element); found != splats[chipTag].end())
      return found->second;
    wanted.resize(lanes, wanted.front());
  }

  // The network copies lane 0 of a superlane to its other lanes in one pass. That helps where each superlane
  // holds one element.
  bool uniform = wanted.size() > 1, sameLane = true;
  Destinations destinations;
  for (auto [lane, offset] : llvm::enumerate(wanted)) {
    uniform &= offset == wanted[lane / kSuperlane * kSuperlane];
    sameLane &= offset % kSuperlane == wanted.front() % kSuperlane;
    destinations[offset].push_back(lane);
  }
  if (!uniform) {
    if (Value moved = takeColumns(loc, source, wanted))
      return moved;
    return gather(loc, source, destinations);
  }
  Value heads;
  destinations.clear();
  if (sameLane) {
    // Move whole superlanes first. Elements that differ only in their lane share this part.
    SmallVector<Address, 4> refs;
    for (size_t lane = 0; lane < wanted.size(); lane += kSuperlane) {
      const int64_t from = wanted[lane] / kSuperlane * kSuperlane;
      refs.emplace_back(source[from / lanes], from % lanes);
      for (int64_t i = 0; i < kSuperlane; ++i)
        destinations[from + i].push_back(lane + i);
    }
    Value &placed = superlanes[chipTag][refs];
    if (!placed)
      placed = gather(loc, source, destinations);
    heads = shift(loc, placed, -(wanted.front() % kSuperlane));
  } else {
    for (size_t lane = 0; lane < wanted.size(); lane += kSuperlane)
      destinations[wanted[lane]].push_back(lane);
    heads = gather(loc, source, destinations);
  }
  Value result = tile::DistributeFirstOp::create(b, loc, heads.getType(), heads);
  if (repeat)
    splats[chipTag][element] = result;
  return result;
}

FailureOr<Value> DeviceLanes::project(Operation *op, int64_t slot, ArrayRef<Value> source,
                                      Type input, Type output, int64_t start, int64_t count) {
  // Use the invocation's types. Two identical symbolic annotations may
  // refer to different concrete extents, including a singleton broadcast.
  auto in = dyn_cast<RankedTensorType>(input);
  auto out = dyn_cast<RankedTensorType>(output);
  if ((in && !in.hasStaticShape()) || (out && !out.hasStaticShape()) || source.empty())
    return op->emitOpError("unresolved or empty source for a live lane");
  if (input == output || (in && out && in.getShape() == out.getShape())) {
    if (start / lanes >= int64_t(source.size()))
      return op->emitOpError("missing source vector at projected offset");
    return source[start / lanes];
  }
  auto map = dyn_cast<kernel::MapOp>(op);
  if (!in || !out || (!map && !isa<kernel::IterateOp>(op)))
    return op->emitOpError("incompatible vector windows");
  int64_t axis = out.getRank() - in.getRank();
  DictionaryAttr program = op->getAttrOfType<DictionaryAttr>("program");
  if (slot == 1 && program.getAs<StringAttr>("projection") == "axis") {
    if (auto a = program.getAs<DictionaryAttr>("parameters").getAs<IntegerAttr>("axis"))
      axis = a.getInt();
  }
  if (axis < 0 || axis + in.getRank() > out.getRank())
    return op->emitOpError("invalid broadcast rank");
  SmallVector<int64_t> stride(out.getRank(), 0);
  int64_t step = 1;
  for (int64_t j = in.getRank() - 1; j >= 0; --j) {
    auto size = in.getDimSize(j);
    if (size != 1 && size != out.getDimSize(axis + j))
      return op->emitOpError("invalid operand projection at dimension ") << j;
    if (size != 1)
      stride[axis + j] = step;
    step *= size;
  }
  SmallVector<int64_t> offsets;
  for (int64_t i = 0; i < count; ++i) {
    int64_t rest = start + i, offset = 0;
    for (int64_t j = out.getRank() - 1; j >= 0; --j) {
      offset += (rest % out.getDimSize(j)) * stride[j];
      rest /= out.getDimSize(j);
    }
    offsets.push_back(offset);
  }
  // Two users of the same immutable operand projection share its
  // physical SSA home. Key by every source word and lane so partially
  // aliased tensors and equal-sized projections cannot be confused.
  SmallVector<Address, 4> refs;
  for (auto offset : offsets)
    refs.emplace_back(source[offset / lanes], offset % lanes);
  auto &placed = projected[chipTag][refs];
  if (!placed)
    placed = take(op->getLoc(), source, offsets);
  return placed;
}
} // namespace tspc::ir
