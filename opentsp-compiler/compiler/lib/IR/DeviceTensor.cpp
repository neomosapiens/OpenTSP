#include "DeviceTensor.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
namespace tspc::ir {
DeviceValue DeviceTensor::read(DeviceLanes &moves, Location loc, ArrayRef<int64_t> offsets) const {
  Value a = moves.take(loc, low, offsets);
  return {a, high.empty() ? Value() : moves.take(loc, high, offsets)};
}

Value DeviceEmitter::requestRandomSeed(Location loc) {
  if (randomSeedVec)
    return randomSeedVec;
  assert(entryBlock && "missing entry block for random seed");
  auto vecType = VectorType::get({lanes}, b.getI32Type());
  randomSeedArg = entryBlock->getNumArguments();
  Value arg = entryBlock->addArgument(vecType, loc);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(entryBlock);
  randomSeedVec = moves.take(loc, {arg}, SmallVector<int64_t>(lanes, 0));
  return randomSeedVec;
}

// A cell is a row of members. Two routes give the same tree:
// - Columns: vector j holds member j of every cell. Good if the members of a cell are far apart.
// - Rows: a vector holds members of one cell, and neighbors in it are combined. Each level also merges two such vectors
//   into one: level k takes the lanes with bit k from the second row, moved by 2^k. No element moves alone.
SmallVector<DeviceEmitter::Parts> DeviceEmitter::foldMembers(
    Location loc, int64_t cells, int64_t members, function_ref<int64_t(int64_t, int64_t)> at,
    function_ref<Parts(Members)> leaf, function_ref<Parts(const Parts &, const Parts &)> combine, int64_t weight,
    int64_t leafWeight) {
  using Points = SmallVector<std::pair<int64_t, int64_t>>;
  DeviceWords words(b, loc, lanes);
  // Shifts that bring the elements of `points` to lanes 0, 1, ...
  auto moved = [&](const Points &points) -> int64_t {
    llvm::SmallDenseSet<std::pair<int64_t, int64_t>, 8> moves;
    int64_t stride = points.size() > 1 ? at(points[1].first, points[1].second) - at(points[0].first, points[0].second) : 1;
    for (auto [lane, point] : llvm::enumerate(points)) {
      int64_t offset = at(point.first, point.second);
      moves.insert({offset / lanes, int64_t(lane) - offset % lanes});
    }
    if (moves.size() == 1 && !moves.begin()->second)
      return 0;
    int64_t transposed = stride > 1 ? llvm::Log2_64_Ceil(points.size()) + 1 : INT64_MAX;
    return std::min<int64_t>(moves.size(), transposed);
  };
  auto columnPoints = [&](int64_t start, int64_t member) {
    Points points;
    for (int64_t cell = start; cell < std::min(start + lanes, cells); ++cell)
      points.push_back({cell, member});
    return points;
  };
  // Longer cells are cut into chunks of a power of two, which keeps the tree. Then the chunks are members.
  const int64_t chunk = members <= lanes ? members : int64_t(llvm::bit_floor(uint64_t(lanes)));
  const int64_t chunks = llvm::divideCeil(members, chunk), rows = cells * chunks, vectors = llvm::divideCeil(cells, lanes);
  const int64_t levels = llvm::Log2_64_Ceil(chunk);
  // First chunk 0 of every cell, then chunk 1, and so on: whole blocks of cells meet in the second reduction.
  auto length = [&](int64_t row) { return std::min(chunk, members - row / cells * chunk); };
  auto rowPoints = [&](int64_t row) {
    Points points;
    for (int64_t j = 0; j < length(row); ++j)
      points.push_back({row % cells, row / cells * chunk + j});
    return points;
  };
  int64_t loads = 0;
  bool rowsAligned = false;
  if (members > 1) {
    for (int64_t row = 0; row < rows; ++row)
      loads += moved(rowPoints(row));
    rowsAligned = (cells == 1 && members > 2 && loads == 0);
  }
  int64_t merged = 0;
  if (!rowsAligned) {
    while (merged < levels && (int64_t(1) << merged) < rows && llvm::alignTo(chunk, int64_t(2) << merged) <= uint64_t(lanes))
      ++merged;
  }
  const int64_t block = int64_t(1) << merged, blocks = llvm::divideCeil(rows, block);
  // The time is the number of operations, plus the trips to the permutation unit that wait for each other. One trip and
  // the way back take about 100 cycles, as long as this many operations. A merge takes one and a half. Combinations follow each other directly.
  constexpr int64_t kTrip = 64;
  const int64_t transpose = llvm::Log2_64_Ceil(std::min(cells, lanes));
  int64_t scattered = 0;
  for (int64_t start = 0; start < cells; start += lanes)
    scattered += moved(columnPoints(start, members - 1));
  const int64_t byColumns = vectors * ((members - 1) * weight + members * leafWeight) + scattered * members +
                            (scattered ? kTrip * (transpose + 1) : 0);
  int64_t byRows = INT64_MAX;
  if (members > 1) {
    const int64_t inPlace = blocks * (levels - merged);
    byRows = (rows - blocks + inPlace) * weight + 2 * (rows - blocks) + inPlace + rows * leafWeight + loads +
             kTrip * (levels + merged / 2 + (loads != 0));
    if (chunks > 1)
      byRows += vectors * chunks * weight + (cells % block ? vectors * chunks + kTrip : 0);
    else if (blocks > 1)
      byRows += blocks + kTrip;
  }
  SmallVector<Parts> output;
  // For a single contiguous cell whose chunks are already aligned at lane 0, the unmerged
  // butterfly (row) route computes the exact same BalancedFold tree chunk-by-chunk with
  // O(log chunk) shifts/combines and 3 peak scratch slots per chunk (no cross-row merging).
  if (!rowsAligned && byColumns <= byRows) {
    for (int64_t start = 0; start < cells; start += lanes) {
      auto tree = balancedFold<Parts>(combine);
      for (int64_t j = 0; j < members; ++j)
        tree.add(leaf(columnPoints(start, j)));
      output.push_back(tree.finish());
    }
    return output;
  }

  auto shift = [&](const Parts &x, int64_t by) {
    Parts result;
    for (DeviceValue part : x) {
      auto move = [&](Value v) { return v ? Value(tile::ShiftOp::create(b, loc, v.getType(), v, by)) : v; };
      result.push_back({move(part.low), move(part.high)});
    }
    return result;
  };
  auto packSelect = [&](Value maskVal, const Parts &x, const Parts &y) {
    Parts result;
    for (auto [p, q] : llvm::zip_equal(x, y))
      result.push_back(words.select(maskVal, p, q));
    return result;
  };
  auto select = [&](ArrayRef<bool> mask, const Parts &x, const Parts &y) {
    auto type = VectorType::get({lanes}, b.getI1Type());
    Value pick = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, mask));
    return packSelect(pick, x, y);
  };
  // Generic pressure-aware dyadic binary-carry frontier for aligned single-cell multi-chunk reductions.
  // Packs completed scalar partials (valid at lane 0) into disjoint lanes of one shared vector so
  // computing the next chunk never pins >=2 earlier partial vectors. Exact BalancedFold order;
  // bit-preserving word-wise shift/select with zero arithmetic on partials.
  const bool packChunks = (rowsAligned && chunks > 1 && lanes > 1 && int64_t(llvm::Log2_64_Ceil(uint64_t(chunks))) < lanes);
  if (packChunks) {
    Parts frontier;
    bool hasFrontier = false;
    SmallVector<std::pair<int64_t, int64_t>, 16> stack; // {terms, lane}
    Value maskLane0;
    auto getLane0Mask = [&]() -> Value {
      if (!maskLane0)
        maskLane0 = laneMask(loc, 0, 1);
      return maskLane0;
    };
    auto buildChunk = [&](auto &self, int64_t row, int64_t level) -> Parts {
      if (!level)
        return leaf(rowPoints(row));
      const int64_t step = int64_t(1) << (level - 1);
      Parts left = self(self, row, level - 1), right = shift(left, -step);
      SmallVector<bool> paired(lanes, true);
      if (int64_t count = llvm::divideCeil(length(row), step); count % 2)
        paired[count / 2 * 2 * step] = false;
      Parts both = combine(left, right);
      return llvm::all_of(paired, [](bool x) { return x; }) ? both : select(paired, both, left);
    };
    for (int64_t row = 0; row < rows; ++row) {
      int64_t rowLevels = int64_t(llvm::Log2_64_Ceil(uint64_t(length(row))));
      Parts cur = buildChunk(buildChunk, row, rowLevels);
      int64_t terms = 1;
      const bool isLast = (row + 1 == rows);
      // Merge matching dyadic levels in exact BalancedFold order (earlier partial first).
      while (!stack.empty() && (isLast || stack.back().first == terms)) {
        int64_t prevLane = stack.back().second;
        stack.pop_back();
        Parts prev = (prevLane == 0) ? frontier : shift(frontier, -prevLane);
        cur = combine(prev, cur);
        terms *= 2;
      }
      if (isLast) {
        output.push_back(std::move(cur));
        return output;
      }
      if (!hasFrontier || stack.empty()) {
        frontier = std::move(cur);
        hasFrontier = true;
        stack.push_back({terms, 0});
      } else if (stack.back().second != 0) {
        // Older entries already sit in lanes >= 1; place cur in lane 0 with a single select.
        frontier = packSelect(getLane0Mask(), cur, frontier);
        stack.push_back({terms, 0});
      } else if (stack.size() == 1) {
        // Move sole pending entry from lane 0 to lane (lanes - 1) and place cur in lane 0.
        int64_t dstLane = lanes - 1;
        Parts shifted = shift(frontier, dstLane);
        frontier = packSelect(getLane0Mask(), cur, shifted);
        stack[0].second = dstLane;
        stack.push_back({terms, 0});
      } else {
        // Move top entry from lane 0 to next free high lane (lanes - stack.size()), preserving older lanes.
        int64_t dstLane = lanes - int64_t(stack.size());
        Parts shifted = shift(frontier, dstLane);
        Parts withMoved = packSelect(laneMask(loc, dstLane, dstLane + 1), shifted, frontier);
        frontier = packSelect(getLane0Mask(), cur, withMoved);
        stack.back().second = dstLane;
        stack.push_back({terms, 0});
      }
    }
  }
  SmallVector<DeviceTensor, 2> reduced;
  for (int64_t first = 0; first < rows; first += block) {
    const int64_t end = std::min(first + block, rows);
    // The rows from `row` on whose numbers differ in the lowest `level` bits. Lane l has row l % 2^level.
    auto build = [&](auto &self, int64_t row, int64_t level) -> Parts {
      if (!level)
        return leaf(rowPoints(row));
      const int64_t step = int64_t(1) << (level - 1);
      Parts left = self(self, row, level - 1), right = shift(left, -step);
      int64_t together = std::min(int64_t(1) << std::min(level, merged), end - row);
      if (level <= merged && row + step < end) {
        Parts other = self(self, row + step, level - 1);
        SmallVector<bool> second(lanes);
        for (int64_t lane = 0; lane < lanes; ++lane)
          second[lane] = lane & step;
        left = select(second, shift(other, step), left);
        right = select(second, other, right);
      }
      // The last value of an odd number of values stays as it is.
      SmallVector<bool> paired(lanes, true);
      for (int64_t i = 0; i < together; ++i)
        if (int64_t count = llvm::divideCeil(length(row + i), step); count % 2)
          paired[count / 2 * 2 * step + i] = false;
      Parts both = combine(left, right);
      return llvm::all_of(paired, [](bool x) { return x; }) ? both : select(paired, both, left);
    };
    Parts parts = build(build, first, levels);
    reduced.resize(parts.size());
    for (auto [tensor, part] : llvm::zip_equal(reduced, parts)) {
      tensor.append(part);
      tensor.capacity += lanes;
    }
  }
  auto place = [&](int64_t cell, int64_t part) {
    int64_t row = part * cells + cell;
    return row / block * lanes + row % block;
  };
  auto read = [&](Members points) {
    SmallVector<int64_t> offsets;
    for (auto [cell, part] : points)
      offsets.push_back(place(cell, part));
    Parts parts;
    for (const DeviceTensor &tensor : reduced)
      parts.push_back(tensor.read(moves, loc, offsets));
    return parts;
  };
  return foldMembers(loc, cells, chunks, place, read, combine, weight);
}

Value DeviceEmitter::laneMask(Location loc, int64_t begin, int64_t end) {
  SmallVector<bool> active(lanes, false);
  std::fill(active.begin() + begin, active.begin() + end, true);
  auto type = VectorType::get({lanes}, b.getI1Type());
  return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, ArrayRef<bool>(active)));
}

DeviceValue DeviceEmitter::assemble(Location loc, ArrayRef<DeviceTensor> inputs,
                                    ArrayRef<std::pair<int64_t, int64_t>> refs) {
  DeviceWords words(b, loc, lanes);
  DeviceValue result;
  std::map<int64_t, SmallVector<int64_t>> sources;
  for (auto [lane, ref] : llvm::enumerate(refs)) {
    auto &offsets = sources.try_emplace(ref.first, refs.size(), ref.second).first->second;
    offsets[lane] = ref.second;
  }
  for (auto &[slot, offsets] : sources) {
    DeviceValue part = inputs[slot].read(moves, loc, offsets);
    if (result.low) {
      SmallVector<bool> active(lanes, false);
      for (auto [lane, ref] : llvm::enumerate(refs))
        active[lane] = ref.first == slot;
      auto type = VectorType::get({lanes}, b.getI1Type());
      Value mask = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, ArrayRef<bool>(active)));
      part = words.select(mask, part, result);
    }
    result = part;
  }
  return result;
}

void DeviceStatus::include(OpBuilder &b, Location loc, Value invalid, int64_t valid, int32_t code) {
  Value &fault = faults[code];
  auto type = cast<VectorType>(invalid.getType());
  int64_t lanes = type.getDimSize(0);
  DeviceWords words(b, loc, lanes);
  if (enabled)
    invalid = arith::SelectOp::create(b, loc, words.mask(enabled), invalid, words.constant(0));
  if (valid < lanes) {
    SmallVector<bool> live(lanes, false);
    std::fill_n(live.begin(), valid, true);
    auto mask = VectorType::get({lanes}, b.getI1Type());
    Value active = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(mask, ArrayRef<bool>(live)));
    invalid = arith::SelectOp::create(b, loc, active, invalid, words.constant(0));
  }
  if (fault)
    invalid = arith::SelectOp::create(b, loc, words.mask(fault), fault, invalid);
  fault = invalid;
}

Value DeviceStatus::finish(OpBuilder &b, Location loc, int64_t lanes) {
  DeviceWords words(b, loc, lanes);
  Value result = words.constant(0);
  // OR Boolean lanes into lane zero. The sum cannot exceed the lane
  // count. Lower code numbers have precedence across simultaneous faults.
  for (const auto &[code, fault] : llvm::reverse(faults)) {
    Value sum = fault;
    for (int64_t stride = 1; stride < lanes; stride *= 2) {
      Value right = tile::ShiftOp::create(b, loc, sum.getType(), sum, -stride);
      sum = arith::AddIOp::create(b, loc, sum, right);
    }
    Value bad = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(0), sum);
    result = arith::SelectOp::create(b, loc, bad, words.constant(code), result);
  }
  return result;
}
} // namespace tspc::ir
