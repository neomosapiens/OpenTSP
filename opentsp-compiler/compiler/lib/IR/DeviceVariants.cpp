// Operators over runtime extents.
//
// A tensor with runtime extents is stored densely in row-major order, so fixing its extents gives a static tensor
// over a prefix of the same vectors. An operator without a traversal of its own for runtime extents is evaluated for
// each value that the extents can take, and the live result is selected. An extent that only counts independent rows
// needs one evaluation, at its bound.
#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "tspc/IR/ElementStorage.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/Inference.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/ScopeExit.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
using Dims = SmallVector<int64_t>;
using Range = std::pair<int64_t, int64_t>;
constexpr int64_t kMaxVariants = 4096;

std::optional<int64_t> constant(const DeviceValue &v) {
  auto word = [](Value x) -> std::optional<int32_t> {
    DenseElementsAttr data;
    if (!x || !matchPattern(x, m_Constant(&data)) || !data.isSplat() || !data.getElementType().isInteger(32))
      return std::nullopt;
    return int32_t(data.getSplatValue<APInt>().getSExtValue());
  };
  auto low = word(v.low), high = word(v.high);
  if (!low || !high)
    return std::nullopt;
  return int64_t(uint64_t(uint32_t(*low)) | uint64_t(uint32_t(*high)) << 32);
}

std::optional<int64_t> product(ArrayRef<int64_t> dims) {
  int64_t n = llvm::is_contained(dims, 0) ? 0 : 1;
  for (int64_t d : dims)
    if (d < 0 || llvm::MulOverflow(n, d, n))
      return std::nullopt;
  return n;
}

std::optional<int64_t> checkedCount(int64_t lo, int64_t hi) {
  if (hi < lo)
    return int64_t(0);
  uint64_t span = uint64_t(hi) - uint64_t(lo);
  if (span >= uint64_t(INT64_MAX))
    return std::nullopt;
  return int64_t(span + 1);
}

struct Extent {
  DeviceValue value;
  int64_t least, limit;
  std::optional<int64_t> checkedSpan() const { return checkedCount(least, limit); }
  int64_t count() const { return checkedSpan().value_or(INT64_MAX); }
  SmallVector<std::pair<unsigned, int64_t>> uses;
  bool rows = false;
  bool collapsed = false;
};

/// For a single-data-input FoldOp whose reduction result over an empty input depends only on
/// the op/dtype (not on which reduced axis was 0), returns the sorted reduced axis indices.
std::optional<Dims> foldReducedAxes(Operation *op, ArrayRef<DeviceTensor> inputs, int64_t rank) {
  if (!isa<kernel::FoldOp>(op) || inputs.empty())
    return std::nullopt;
  auto code = singleStep(op);
  bool pureFold = code == "sum" || code == "product" || code == "maximum" || code == "minimum" || code == "mean" ||
                  code == "absolute_sum" || code == "sum_squares" || code == "root_sum_squares" ||
                  code == "log_sum" || code == "log_exp_sum" || code == "arg_max" || code == "arg_min";
  if (!pureFold)
    return std::nullopt;
  DeviceParameters p(op, inputs);
  Dims axes;
  if (code == "arg_max" || code == "arg_min") {
    axes.push_back(p.integer("axis", 0));
  } else if (p.slot(1) >= 0) {
    auto values = p.integers(1);
    if (failed(values))
      return std::nullopt;
    axes = std::move(*values);
  } else if (auto values = p.list("axes")) {
    axes.assign(values.asArrayRef().begin(), values.asArrayRef().end());
  }
  if (axes.empty()) {
    if (p.integer("noop_with_empty_axes", 0))
      return std::nullopt;
    axes.resize(rank);
    std::iota(axes.begin(), axes.end(), 0);
  }
  for (int64_t &ax : axes) {
    if (ax < 0)
      ax += rank;
    if (ax < 0 || ax >= rank)
      return std::nullopt;
  }
  llvm::sort(axes);
  if (std::adjacent_find(axes.begin(), axes.end()) != axes.end())
    return std::nullopt;
  return axes;
}

/// Narrowly admits scalar integer SymInt operands for native_group_norm so DeviceVariants
/// can specialize tensor extents without loosening fixed-layout checks for other ops.
bool isScalarIntOperand(Operation *op, const DeviceTensor &x) {
  auto call = dyn_cast<kernel::IterateOp>(op);
  if (!call)
    return false;
  auto opAttr = call.getProgram().getAs<StringAttr>("operator");
  if (!opAttr || opAttr.getValue() != "torch.ops.aten.native_group_norm.default")
    return false;
  auto intTy = dyn_cast_if_present<IntegerType>(x.logical);
  return intTy && !x.aggregate && x.storage.empty() && x.dynamicPerm.empty() && x.capacity == 1 && !x.low.empty();
}

/// The distinct runtime extents of the operands. `shape` receives the static ones.
bool liveExtents(Operation *op, ArrayRef<DeviceTensor> inputs, SmallVectorImpl<Dims> &shape,
                 SmallVectorImpl<Extent> &extents) {
  for (auto [i, x] : llvm::enumerate(inputs)) {
    if (isScalarIntOperand(op, x))
      continue;
    auto type = dyn_cast_if_present<RankedTensorType>(x.logical);
    if (!type || x.aggregate || !x.storage.empty() || !x.dynamicPerm.empty())
      return false;
    shape[i].assign(type.getShape());
    for (int64_t d = 0; d < type.getRank(); ++d) {
      if (!type.isDynamicDim(d))
        continue;
      if (auto known = constant(x.dimensions[d])) {
        shape[i][d] = *known;
        continue;
      }
      auto same = llvm::find_if(extents, [&](const Extent &e) {
        return e.value.low == x.dimensions[d].low && e.value.high == x.dimensions[d].high;
      });
      if (same == extents.end()) {
        extents.push_back({x.dimensions[d], x.least(d), x.limit(d), {}});
        same = std::prev(extents.end());
      }
      same->least = std::max(same->least, x.least(d));
      same->limit = std::min(same->limit, x.limit(d));
      same->uses.emplace_back(i, d);
    }
  }
  return true;
}

/// Whether evaluating each combination of extents reads less than a search of the runtime addresses, which compares
/// the address of each lane with every element of the operand. A static projection reads a few vectors.
bool fewCombinations(Operation *op, ArrayRef<DeviceTensor> inputs, int64_t searched) {
  constexpr int64_t kStaticReads = 6;
  SmallVector<Dims> shape(inputs.size());
  SmallVector<Extent> extents;
  if (!liveExtents(op, inputs, shape, extents))
    return false;
  int64_t reads = kStaticReads;
  for (const Extent &e : extents) {
    auto span = e.checkedSpan();
    if (!span || llvm::MulOverflow(reads, *span, reads))
      return false;
  }
  return reads < searched && reads / kStaticReads <= kMaxVariants;
}

int64_t axisOf(const DeviceParameters &p, StringRef name, int64_t fallback, int64_t rank) {
  int64_t axis = p.integer(name, fallback);
  return axis < 0 ? axis + rank : axis;
}

/// Whether axis 0 of input `slot` counts rows that the operator treats independently and returns in order as axis 0
/// of each result. The other inputs have no such axis.
bool independentRows(Operation *op, ArrayRef<DeviceTensor> inputs, unsigned slot) {
  if (!isa<RankedTensorType>(inputs[slot].logical))
    return false;
  DeviceParameters p(op, inputs);
  auto code = singleStep(op);
  auto rank = [&](unsigned i) { return cast<RankedTensorType>(inputs[i].logical).getRank(); };
  const int64_t r = rank(slot);
  if (auto call = dyn_cast<kernel::IterateOp>(op); call && slot == 0 && r >= 2) {
    if (auto opAttr = call.getProgram().getAs<StringAttr>("operator")) {
      StringRef sym = opAttr.getValue();
      if (sym == "torch.ops.aten.group_norm.default" || sym == "torch.ops.aten.native_group_norm.default") {
        // Compress batch axis 0 for per-example independent group_norm; defer when runtime scalar
        // SymInt arguments are present so DeviceGroupNorm validates exact N/C/HxW per variant.
        bool hasScalar = llvm::any_of(inputs.drop_front(), [&](const DeviceTensor &t) {
          return isScalarIntOperand(op, t);
        });
        if (!hasScalar)
          return llvm::all_of(llvm::seq<unsigned>(1, inputs.size()), [&](unsigned i) {
            auto t = dyn_cast_if_present<RankedTensorType>(inputs[i].logical);
            return !t || t.getRank() < r;
          });
      }
    }
  }
  if (isa<kernel::ContractOp>(op) && code == "batch_product") {
    if (slot != 0 || r < 2)
      return false;
    // The first axis is a row of the left factor, or a batch axis that the right factor does not have.
    const int64_t other = rank(1);
    return r == 2 ? other <= 2
                  : other < r || cast<RankedTensorType>(inputs[1].logical).getDimSize(0) == 1;
  }
  if (isa<kernel::IndexedOp>(op) && code == "rank_pair")
    return slot == 0 && axisOf(p, "axis", -1, r) != 0;
  if (isa<kernel::IndexedOp>(op) && code == "take")
    return slot == 1 && axisOf(p, "axis", 0, rank(0)) == 0;
  if (isa<kernel::WindowOp>(op))
    return slot == 0 && r > 2 && (code == "window_max" || code == "average" || code == "cross_correlate") &&
           op->getNumResults() == 1;
  if (isa<kernel::NormalizeOp>(op) && code == "suffix_stats")
    return slot == 0 && axisOf(p, "axis", -1, r) > 0 &&
           llvm::all_of(llvm::seq<unsigned>(1, inputs.size()), [&](unsigned i) { return rank(i) < r; });
  return false;
}
} // namespace

int64_t DeviceTensor::limit(int64_t axis) const {
  auto type = cast<RankedTensorType>(logical);
  if (!type.isDynamicDim(axis))
    return type.getDimSize(axis);
  // An input without a bound of its own has the bound of its storage.
  if (int64_t(dimBounds.size()) == type.getRank() && dimBounds[axis].second <= INT32_MAX)
    return dimBounds[axis].second;
  int64_t fixed = 1;
  for (int64_t d : type.getShape())
    if (d > 0)
      fixed *= d;
  return capacity / fixed;
}

int64_t DeviceTensor::least(int64_t axis) const {
  auto type = cast<RankedTensorType>(logical);
  if (!type.isDynamicDim(axis))
    return type.getDimSize(axis);
  return int64_t(dimBounds.size()) == type.getRank() ? std::max<int64_t>(0, dimBounds[axis].first) : 0;
}

bool DeviceBlock::needsVariants(Operation *op, ArrayRef<DeviceTensor> inputs) {
  if (op->getName().getDialectNamespace() != "tsp_struct" || op->getNumRegions() || accesses.contains(op) ||
      isa<kernel::ContainerOp, kernel::RandomOp, kernel::LiteralOp, kernel::CollectiveOp,
          kernel::ServingOp, kernel::SpecializeOp>(op))
    return false;
  // A symbolic number of PyTorch, such as the size of an axis, is computed from the runtime extent itself.
  if (llvm::any_of(op->getResultTypes(), [](Type type) { return !isa<TensorType>(type); }))
    return false;
  auto code = singleStep(op);
  if (isa<kernel::GenerateOp>(op) &&
      (code == "extents" || code == "element_count" || code == "literal" || code == "splat" ||
       code == "rounded_recurrence"))
    return false;
  auto live = [](const DeviceTensor &x) {
    auto type = dyn_cast_if_present<RankedTensorType>(x.logical);
    return type && !x.aggregate && !type.hasStaticShape() && int64_t(x.dimensions.size()) == type.getRank();
  };
  if (isa<kernel::MapOp>(op)) {
    auto type = dyn_cast<RankedTensorType>(shapes[index.ids.at(op->getResult(0))].type);
    if (!type || !llvm::any_of(inputs, live))
      return false;
    // String maps (Equal, Where, copy) have no runtime traversal and require static shapes in stringMap.
    bool stringMapOp = isa<source::StringType>(getElementTypeOrSelf(type)) ||
                       llvm::any_of(inputs, [](const DeviceTensor &x) {
                         return isa<source::StringType>(getElementTypeOrSelf(x.logical));
                       });
    if (stringMapOp)
      return true;
    return fewCombinations(op, inputs, broadcastBound(op, type.getRank(), inputs).searched);
  }
  if (isa<kernel::ReindexOp>(op) && code == "permute" && llvm::any_of(inputs, live) &&
      fewCombinations(op, inputs, inputs.front().capacity))
    return true;
  // These have a runtime traversal.
  if (isa<kernel::ReindexOp>(op) &&
      (code == "linear" || code == "segment" || code == "insert_units" || code == "drop_units" || code == "permute" ||
       code == "strided" || code == "border" || code == "centered_border" || code == "periodic" || code == "broadcast" ||
       (code == "partition" && inputs.size() > 1)))
    return false;
  return llvm::any_of(inputs, live);
}

Lowered DeviceBlock::variants(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  SmallVector<Dims> shape(inputs.size());
  SmallVector<Extent> extents;
  if (!liveExtents(op, inputs, shape, extents))
    return op->emitOpError("has an operand without a fixed layout beside one with a runtime extent");
  auto declared = [&](Value v) { return dyn_cast<RankedTensorType>(shapes[index.ids.at(v)].type); };
  for (Extent &e : extents)
    e.rows = e.uses.size() == 1 && e.uses[0].second == 0 && independentRows(op, inputs, e.uses[0].first) &&
             llvm::all_of(op->getResults(), [&](Value v) {
               auto type = declared(v);
               return type && type.getRank() && type.isDynamicDim(0);
             });
  if (llvm::count_if(extents, [](const Extent &e) { return e.rows; }) > 1)
    for (Extent &e : extents)
      e.rows = false;

  // Direct runtime vectorized integer ReduceSum (i32/u32/i64/u64).
  // Covers:
  //   (a) full-tensor and singleton-preserving reductions (all unreduced axes provably 1, any rank, keepdims 0/1),
  //   (b) contiguous-suffix multi-row reductions (e.g. [M, N] reduced on axes=[1] with small outer bound),
  //   (c) zero-static-reduced-axis reductions (e.g. [0, N] reduced on axes=[0]) emitting exact 0 identity + descriptors.
  // Preferred over explicit Cartesian variant enumeration even at <= kMaxVariants.
  // All runtime dimensions validate lower/upper bounds (least <= d <= limit) and overflow-free product checks.
  // Float reductions are untouched (preserving -0.0/tie/grouping semantics).
  if (isa<kernel::FoldOp>(op) && singleStep(op) == "sum" && op->getNumResults() == 1 && !inputs.empty()) {
    const DeviceTensor &x = inputs.front();
    auto in0Type = dyn_cast_if_present<RankedTensorType>(x.logical);
    auto outType = declared(op->getResult(0));
    bool otherStatic = llvm::all_of(extents, [](const Extent &e) {
      return llvm::all_of(e.uses, [](auto u) { return u.first == 0; });
    });
    auto elemInt = in0Type ? dyn_cast<IntegerType>(in0Type.getElementType()) : IntegerType();
    bool int32or64 = elemInt && (elemInt.getWidth() == 32 || elemInt.getWidth() == 64);
    auto redAxes = in0Type ? foldReducedAxes(op, inputs, in0Type.getRank()) : std::nullopt;
    if (in0Type && outType && int32or64 && outType.getElementType() == elemInt && otherStatic && !x.aggregate &&
        x.storage.empty() && x.dynamicPerm.empty() && x.capacity >= 0 && x.capacity <= INT32_MAX &&
        int64_t(x.dimensions.size()) == in0Type.getRank() && redAxes) {
      const int64_t rank = in0Type.getRank();
      const int64_t expectedVecs = x.capacity / lanes + (x.capacity % lanes != 0);
      const bool is64 = elemInt.getWidth() == 64;
      const bool vecOk = int64_t(x.low.size()) == expectedVecs &&
                         (is64 ? int64_t(x.high.size()) == expectedVecs : x.high.empty());
      auto outVol = outType.hasStaticShape() ? product(outType.getShape()) : std::nullopt;
      bool unreducedAllSingleton = true;
      bool hasStaticZeroReduced = false;
      for (int64_t d = 0; d < rank; ++d) {
        if (llvm::is_contained(*redAxes, d)) {
          if (!in0Type.isDynamicDim(d) && in0Type.getDimSize(d) == 0)
            hasStaticZeroReduced = true;
          continue;
        }
        if (in0Type.isDynamicDim(d)) {
          if (x.least(d) != 1 || x.limit(d) != 1)
            unreducedAllSingleton = false;
        } else if (in0Type.getDimSize(d) != 1) {
          unreducedAllSingleton = false;
        }
      }
      const bool keepdimsOut = outType.getRank() == rank;
      const bool rankMatch = keepdimsOut || outType.getRank() == rank - int64_t(redAxes->size());
      // Helper: validate lo <= dv <= lim on all axes in [loAxis, hiAxis) and compute overflow-free volume.
      auto checkedRangeVolume = [&](int64_t loAxis, int64_t hiAxis, int64_t capLimit, Value &allInBounds,
                                    Value &anyZero, Value &overflowed) -> DeviceValue {
        DeviceValue vol = words.integer(1);
        for (int64_t d = loAxis; d < hiAxis; ++d) {
          if (!in0Type.isDynamicDim(d)) {
            int64_t k = in0Type.getDimSize(d);
            if (k == 0) {
              anyZero = words.constant(1);
              continue;
            }
            if (k > capLimit) {
              overflowed = words.constant(1);
              continue;
            }
            DeviceValue next = words.product(vol, words.integer(k));
            Value tooBig = words.less(words.integer(capLimit), next);
            overflowed = arith::SelectOp::create(b, loc, words.mask(tooBig), words.constant(1), overflowed);
            vol = words.select(words.mask(tooBig), words.integer(capLimit + 1), next);
            continue;
          }
          DeviceValue dv = x.dimensions[d];
          int64_t lo = x.least(d);
          int64_t lim = x.limit(d);
          Value geLo = arith::SubIOp::create(b, loc, words.constant(1), words.less(dv, words.integer(lo)));
          Value leLim = arith::SubIOp::create(b, loc, words.constant(1), words.less(words.integer(lim), dv));
          Value inB = arith::MulIOp::create(b, loc, geLo, leLim);
          allInBounds = arith::MulIOp::create(b, loc, allInBounds, inB);
          // Clamp out-of-bounds dim to 0 before multiplying; check > capLimit before multiply so prod < 2^62.
          DeviceValue safeD = words.select(words.mask(inB), dv, words.integer(0));
          Value isZero = words.equal(safeD, words.integer(0));
          anyZero = arith::SelectOp::create(b, loc, words.mask(isZero), words.constant(1), anyZero);
          Value dTooBig = words.less(words.integer(capLimit), safeD);
          overflowed = arith::SelectOp::create(b, loc, words.mask(dTooBig), words.constant(1), overflowed);
          DeviceValue factor = words.select(words.mask(arith::SelectOp::create(b, loc, words.mask(isZero), words.constant(1), dTooBig)),
                                            words.integer(1), safeD);
          DeviceValue next = words.product(vol, factor);
          Value tooBig = words.less(words.integer(capLimit), next);
          overflowed = arith::SelectOp::create(b, loc, words.mask(tooBig), words.constant(1), overflowed);
          vol = words.select(words.mask(tooBig), words.integer(capLimit + 1), next);
        }
        vol = words.select(words.mask(anyZero), words.integer(0),
                           words.select(words.mask(overflowed), words.integer(capLimit + 1), vol));
        return vol;
      };
      auto i32Vec = VectorType::get({lanes}, b.getI32Type());
      Value i32Zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(i32Vec));
      DeviceValue zeroVal(i32Zero, is64 ? i32Zero : Value());
      auto populateOutDims = [&](DeviceTensor &out) {
        if (outType.hasStaticShape())
          return;
        for (int64_t d = 0; d < rank; ++d) {
          bool isRed = llvm::is_contained(*redAxes, d);
          if (isRed && !keepdimsOut)
            continue;
          if (isRed) {
            out.dimensions.push_back(words.integer(1));
            out.dimBounds.push_back({1, 1});
          } else if (!in0Type.isDynamicDim(d)) {
            int64_t k = in0Type.getDimSize(d);
            out.dimensions.push_back(words.integer(k));
            out.dimBounds.push_back({k, k});
          } else {
            out.dimensions.push_back(x.dimensions[d]);
            out.dimBounds.push_back({x.least(d), x.limit(d)});
          }
        }
      };

      // (a) Full-tensor or singleton-preserving reduction (output volume == 1).
      if (outType.hasStaticShape() && outVol && *outVol == 1 && unreducedAllSingleton && vecOk) {
        Value allInBounds = words.constant(1);
        Value anyZero = words.constant(0);
        Value overflowed = words.constant(0);
        DeviceValue vol = checkedRangeVolume(0, rank, x.capacity, allInBounds, anyZero, overflowed);
        Value volOk = arith::SelectOp::create(
            b, loc, words.mask(anyZero), words.constant(1),
            arith::MulIOp::create(b, loc, arith::SubIOp::create(b, loc, words.constant(1), overflowed),
                                  arith::SubIOp::create(b, loc, words.constant(1),
                                                        words.less(words.integer(x.capacity), vol))));
        allInBounds = arith::MulIOp::create(b, loc, allInBounds, volOk);
        DeviceValue acc = zeroVal;
        if (x.capacity > 0) {
          Value activeMask = words.mask(allInBounds);
          for (int64_t start = 0; start < x.capacity; start += lanes) {
            SmallVector<int32_t> posArr(lanes);
            for (int64_t l = 0; l < lanes; ++l)
              posArr[l] = int32_t(std::min(start + l, x.capacity));
            Value pos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(posArr)));
            Value keep = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pos, vol.low);
            keep = arith::AndIOp::create(b, loc, keep, activeMask);
            if (start + lanes > x.capacity)
              keep = arith::AndIOp::create(b, loc, keep, device.laneMask(loc, 0, x.capacity - start));
            DeviceValue masked = words.select(keep, x.at(start / lanes), zeroVal);
            if (is64)
              acc = words.plus(acc, masked);
            else
              acc.low = arith::AddIOp::create(b, loc, acc.low, masked.low);
          }
          for (int64_t stride = 1; stride < lanes; stride *= 2) {
            Value rightLow = tile::ShiftOp::create(b, loc, acc.low.getType(), acc.low, -stride);
            if (is64) {
              Value rightHigh = tile::ShiftOp::create(b, loc, acc.high.getType(), acc.high, -stride);
              acc = words.plus(acc, {rightLow, rightHigh});
            } else {
              acc.low = arith::AddIOp::create(b, loc, acc.low, rightLow);
            }
          }
        }
        Value bad = arith::SubIOp::create(b, loc, words.constant(1), allInBounds);
        device.status.include(b, loc, bad, 1, 2);
        DeviceTensor out;
        out.logical = outType;
        out.capacity = 1;
        out.append(acc);
        return DeviceResults{std::move(out)};
      }

      // (c) Zero-static-reduced-axis reduction (e.g. [0, N] axes=[0]): output is exact 0 identity.
      if (hasStaticZeroReduced && rankMatch && x.capacity == 0 && vecOk) {
        int64_t outCap = 1;
        bool capOk = true;
        for (int64_t d = 0; d < rank; ++d) {
          if (llvm::is_contained(*redAxes, d))
            continue;
          int64_t lim = in0Type.isDynamicDim(d) ? x.limit(d) : in0Type.getDimSize(d);
          if (lim < 0 || (lim && outCap > 65536 / lim)) {
            capOk = false;
            break;
          }
          outCap *= lim;
        }
        if (capOk) {
          Value allInBounds = words.constant(1);
          Value anyZero = words.constant(0);
          Value overflowed = words.constant(0);
          (void)checkedRangeVolume(0, rank, std::max<int64_t>(outCap, 1), allInBounds, anyZero, overflowed);
          Value bad = arith::SubIOp::create(b, loc, words.constant(1), allInBounds);
          device.status.include(b, loc, bad, 1, 2);
          DeviceTensor out;
          out.logical = outType;
          out.capacity = outCap;
          populateOutDims(out);
          for (int64_t start = 0; start < outCap; start += lanes)
            out.append(zeroVal);
          return DeviceResults{std::move(out)};
        }
      }

      // (b) Contiguous-suffix multi-row modular integer ReduceSum via SIMD inclusive prefix sum
      // and per-row endpoint differences (removes outerMax<=64 and outerMax*capacity<=1M caps;
      // O(cap/lanes * log(lanes)) prefix scan + O(outerMax * nVec) 2-op chunk select & O(log(lanes)) barrel shift).
      if (rankMatch && vecOk && !redAxes->empty()) {
        int64_t split = rank - int64_t(redAxes->size());
        bool isSuffix = split > 0;
        for (int64_t d = split; isSuffix && d < rank; ++d)
          if (!llvm::is_contained(*redAxes, d))
            isSuffix = false;
        int64_t outerMax = 1;
        bool outerOk = isSuffix;
        for (int64_t d = 0; outerOk && d < split; ++d) {
          int64_t lim = in0Type.isDynamicDim(d) ? x.limit(d) : in0Type.getDimSize(d);
          if (lim < 0 || (lim && outerMax > INT32_MAX / lim))
            outerOk = false;
          else
            outerMax *= lim;
        }
        int64_t rowMax = 1;
        for (int64_t d = split; outerOk && d < rank; ++d) {
          int64_t lim = in0Type.isDynamicDim(d) ? x.limit(d) : in0Type.getDimSize(d);
          if (lim < 0)
            outerOk = false;
          else if (lim == 0)
            rowMax = 0;
          else if (rowMax > x.capacity / lim)
            rowMax = x.capacity;
          else
            rowMax *= lim;
        }
        if (outerOk && outerMax >= 1 && (x.capacity > 0 || outerMax <= 65536)) {
          Value allInBounds = words.constant(1);
          Value oZero = words.constant(0), oOvf = words.constant(0);
          Value rZero = words.constant(0), rOvf = words.constant(0);
          DeviceValue outerVol = checkedRangeVolume(0, split, outerMax, allInBounds, oZero, oOvf);
          DeviceValue rowLen = checkedRangeVolume(split, rank, x.capacity, allInBounds, rZero, rOvf);
          // Validate total volume outerVol * rowLen <= x.capacity without overflow.
          Value totZero = arith::SelectOp::create(b, loc, words.mask(oZero), words.constant(1), rZero);
          Value totOvf = arith::SelectOp::create(b, loc, words.mask(oOvf), words.constant(1), rOvf);
          DeviceValue totSafe = words.product(
              words.select(words.mask(arith::SelectOp::create(b, loc, words.mask(totZero), words.constant(1), totOvf)),
                           words.integer(1), outerVol),
              words.select(words.mask(arith::SelectOp::create(b, loc, words.mask(totZero), words.constant(1), totOvf)),
                           words.integer(1), rowLen));
          Value totOk = arith::SelectOp::create(
              b, loc, words.mask(totZero), words.constant(1),
              arith::MulIOp::create(b, loc, arith::SubIOp::create(b, loc, words.constant(1), totOvf),
                                    arith::SubIOp::create(b, loc, words.constant(1),
                                                          words.less(words.integer(x.capacity), totSafe))));
          allInBounds = arith::MulIOp::create(b, loc, allInBounds, totOk);
          DeviceValue totalVol = words.select(words.mask(totZero), words.integer(0), totSafe);
          Value activeMask = words.mask(allInBounds);
          int64_t outVecs = outerMax / lanes + (outerMax % lanes != 0);
          SmallVector<DeviceValue> outPacked(outVecs, zeroVal);
          if (x.capacity > 0 && rowMax > 0) {
            const int64_t nVec = x.capacity / lanes + (x.capacity % lanes != 0);
            const bool isPow2Lanes = (lanes > 0) && ((lanes & (lanes - 1)) == 0);
            // Phase 1: SIMD inclusive modular prefix sum across flattened input (O(nVec * log2(lanes))).
            SmallVector<DeviceValue> prefix(nVec, zeroVal);
            DeviceValue carry = zeroVal;
            SmallVector<int64_t> lastLaneIdx(lanes, lanes - 1);
            for (int64_t v = 0; v < nVec; ++v) {
              int64_t start = v * lanes;
              SmallVector<int32_t> posArr(lanes);
              for (int64_t l = 0; l < lanes; ++l)
                posArr[l] = int32_t(std::min(start + l, x.capacity));
              Value pos = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(posArr)));
              Value keep = arith::AndIOp::create(
                  b, loc, arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pos, totalVol.low), activeMask);
              if (start + lanes > x.capacity)
                keep = arith::AndIOp::create(b, loc, keep, device.laneMask(loc, 0, x.capacity - start));
              DeviceValue chunk = words.select(keep, x.at(v), zeroVal);
              for (int64_t stride = 1; stride < lanes; stride *= 2) {
                Value shLow = tile::ShiftOp::create(b, loc, i32Vec, chunk.low, stride);
                if (is64) {
                  Value shHigh = tile::ShiftOp::create(b, loc, i32Vec, chunk.high, stride);
                  chunk = words.plus(chunk, {shLow, shHigh});
                } else {
                  chunk.low = arith::AddIOp::create(b, loc, chunk.low, shLow);
                }
              }
              DeviceValue cur = is64 ? words.plus(chunk, carry)
                                     : DeviceValue(arith::AddIOp::create(b, loc, chunk.low, carry.low));
              prefix[v] = cur;
              if (v + 1 < nVec) {
                Value cLow = device.moves.take(loc, {cur.low}, lastLaneIdx);
                carry = is64 ? DeviceValue(cLow, device.moves.take(loc, {cur.high}, lastLaneIdx))
                             : DeviceValue(cLow);
              }
            }
            // Phase 2: Extract row-end prefix E[r] = P[(r+1)*rowLen - 1] via monotone chunk select +
            // O(log2(lanes)) barrel shift, then rowSum[r] = E[r] - E[r-1] (exact in Z/2^W Z).
            Value rowNonEmpty = arith::SubIOp::create(b, loc, words.constant(1), rZero);
            DeviceValue prevEnd = zeroVal;
            for (int64_t r = 0; r < outerMax; ++r) {
              Value rActive = arith::AndIOp::create(
                  b, loc,
                  arith::AndIOp::create(b, loc, words.mask(words.less(words.integer(r), outerVol)), activeMask),
                  words.mask(rowNonEmpty));
              Value safeRLen = arith::SelectOp::create(b, loc, rActive, rowLen.low, words.constant(0));
              Value safeRPlus1 = arith::SelectOp::create(b, loc, rActive, words.constant(int32_t(r + 1)), words.constant(0));
              Value prod = arith::MulIOp::create(b, loc, safeRPlus1, safeRLen);
              Value endIdx = arith::SelectOp::create(
                  b, loc, rActive, arith::SubIOp::create(b, loc, prod, words.constant(1)), words.constant(0));
              // Upper bound on reachable chunk for row r (avoids scanning unreachable tail chunks).
              int64_t maxEnd = (rowMax > (x.capacity - 1) / (r + 1)) ? (x.capacity - 1) : ((r + 1) * rowMax - 1);
              int64_t maxChunk = maxEnd / lanes;
              DeviceValue chunkVec = prefix[0];
              Value chunkBase = words.constant(0);
              for (int64_t v = 1; v <= maxChunk && v < nVec; ++v) {
                Value ge = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, endIdx,
                                                 words.constant(int32_t(v * lanes)));
                chunkVec = words.select(ge, prefix[v], chunkVec);
                if (!isPow2Lanes)
                  chunkBase = arith::SelectOp::create(b, loc, ge, words.constant(int32_t(v * lanes)), chunkBase);
              }
              Value off = isPow2Lanes
                              ? Value(arith::AndIOp::create(b, loc, endIdx, words.constant(int32_t(lanes - 1))))
                              : Value(arith::SubIOp::create(b, loc, endIdx, chunkBase));
              // Barrel shift lane `off` down to lane 0 in ceil(log2(lanes)) steps.
              for (int64_t bit = 1; bit < lanes; bit *= 2) {
                Value hasBit = arith::CmpIOp::create(
                    b, loc, arith::CmpIPredicate::ne,
                    arith::AndIOp::create(b, loc, off, words.constant(int32_t(bit))), words.constant(0));
                Value shLow = tile::ShiftOp::create(b, loc, i32Vec, chunkVec.low, -bit);
                if (is64) {
                  Value shHigh = tile::ShiftOp::create(b, loc, i32Vec, chunkVec.high, -bit);
                  chunkVec = words.select(hasBit, {shLow, shHigh}, chunkVec);
                } else {
                  chunkVec.low = arith::SelectOp::create(b, loc, hasBit, shLow, chunkVec.low);
                }
              }
              DeviceValue endP = chunkVec;
              DeviceValue rowSum = is64 ? words.plus(endP, words.negate(prevEnd))
                                        : DeviceValue(arith::SubIOp::create(b, loc, endP.low, prevEnd.low));
              rowSum = words.select(rActive, rowSum, zeroVal);
              prevEnd = words.select(rActive, endP, prevEnd);
              int64_t dstLane = r % lanes;
              Value pLow = dstLane ? Value(tile::ShiftOp::create(b, loc, i32Vec, rowSum.low, dstLane)) : rowSum.low;
              DeviceValue placed = is64
                                       ? DeviceValue(pLow, dstLane ? Value(tile::ShiftOp::create(b, loc, i32Vec,
                                                                                                 rowSum.high, dstLane))
                                                                   : rowSum.high)
                                       : DeviceValue(pLow);
              Value laneSel = arith::AndIOp::create(b, loc, device.laneMask(loc, dstLane, dstLane + 1), rActive);
              outPacked[r / lanes] = words.select(laneSel, placed, outPacked[r / lanes]);
            }
          }
          Value bad = arith::SubIOp::create(b, loc, words.constant(1), allInBounds);
          device.status.include(b, loc, bad, 1, 2);
          DeviceTensor out;
          out.logical = outType;
          out.capacity = outerMax;
          populateOutDims(out);
          for (const auto &v : outPacked)
            out.append(v);
          return DeviceResults{std::move(out)};
        }
      }
    }
  }

  int64_t count = 1;
  bool countOverflow = false;
  for (const Extent &e : extents) {
    if (e.rows)
      continue;
    auto span = e.checkedSpan();
    if (!span || llvm::MulOverflow(count, *span, count)) {
      count = INT64_MAX;
      countOverflow = true;
      break;
    }
  }
  // Collapse zero-volume combinations of reduced axes on a pure single-data FoldOp using
  // checked integer arithmetic whenever doing so strictly reduces variant count (including below
  // kMaxVariants, e.g. 12 axes (0,1): 4096 -> 2), without raising kMaxVariants or losing exact
  // shape/status/equal invariants.
  bool useEmptyCollapse = false;
  int64_t collapsedNonEmpty = 1;
  int64_t collapsedZeroRep = 0;
  int64_t fixedNonRowCount = 1;
  {
    auto in0Type = dyn_cast_if_present<RankedTensorType>(inputs.front().logical);
    bool otherStatic = llvm::all_of(extents, [](const Extent &e) {
      return llvm::all_of(e.uses, [](auto u) { return u.first == 0; });
    });
    if (in0Type && otherStatic) {
      if (auto redAxes = foldReducedAxes(op, inputs, in0Type.getRank())) {
        SmallVector<size_t> candidateIdx;
        bool anyZeroable = false;
        for (auto [ei, e] : llvm::enumerate(extents)) {
          if (e.rows)
            continue;
          bool allReduced = llvm::all_of(e.uses, [&](auto u) { return llvm::is_contained(*redAxes, u.second); });
          if (allReduced && e.least == 0) {
            candidateIdx.push_back(ei);
            anyZeroable = true;
          }
        }
        if (anyZeroable) {
          for (size_t ei : candidateIdx)
            extents[ei].collapsed = true;
          bool ok = true;
          collapsedNonEmpty = 1;
          fixedNonRowCount = 1;
          for (const Extent &e : extents) {
            if (e.rows)
              continue;
            if (e.collapsed) {
              auto nz = checkedCount(std::max<int64_t>(1, e.least), e.limit);
              if (!nz || llvm::MulOverflow(collapsedNonEmpty, *nz, collapsedNonEmpty)) {
                ok = false;
                break;
              }
            } else {
              auto span = e.checkedSpan();
              if (!span || llvm::MulOverflow(fixedNonRowCount, *span, fixedNonRowCount)) {
                ok = false;
                break;
              }
            }
          }
          collapsedZeroRep = 1;
          int64_t inner = 0;
          int64_t totalEval = 0;
          if (ok && !llvm::AddOverflow(collapsedNonEmpty, collapsedZeroRep, inner) &&
              !llvm::MulOverflow(fixedNonRowCount, inner, totalEval) && totalEval <= kMaxVariants &&
              (countOverflow || totalEval < count)) {
            useEmptyCollapse = true;
          } else {
            for (size_t ei : candidateIdx)
              extents[ei].collapsed = false;
          }
        }
      }
    }
  }
  if (!useEmptyCollapse && (countOverflow || count > kMaxVariants))
    return op->emitOpError("has runtime extents with ") << count << " possible values, more than " << kMaxVariants
                                                        << ": declare smaller bounds";

  SmallVector<DeviceShape> saved;
  for (Value v : op->getResults())
    saved.push_back(shapes[index.ids.at(v)]);
  Value parent = device.status.enabled;
  llvm::scope_exit restore([&] {
    for (auto [v, s] : llvm::zip_equal(op->getResults(), saved))
      shapes[index.ids.at(v)] = s;
    device.status.enabled = parent;
  });

  // Build explicit enumeration schedule: either raw Cartesian product or (non-collapsed) x (non-empty + 1 empty rep).
  struct VariantSpec {
    Dims vals;
    bool isEmptyCollapsed = false;
  };
  SmallVector<VariantSpec> schedule;
  if (!useEmptyCollapse) {
    schedule.reserve(size_t(count));
    for (int64_t code = 0; code < count; ++code) {
      int64_t rest = code;
      VariantSpec spec;
      for (const Extent &e : extents) {
        if (e.rows) {
          spec.vals.push_back(e.limit);
        } else {
          int64_t span = e.count();
          spec.vals.push_back(e.least + rest % span);
          rest /= span;
        }
      }
      schedule.push_back(std::move(spec));
    }
  } else {
    // Pick one representative empty tuple for collapsed extents (first zeroable = 0, others = min(1, limit)).
    Dims emptyCollapsedVals;
    bool setZero = false;
    for (const Extent &e : extents) {
      if (!e.collapsed) {
        emptyCollapsedVals.push_back(0);
        continue;
      }
      if (!setZero && e.least == 0) {
        emptyCollapsedVals.push_back(0);
        setZero = true;
      } else {
        emptyCollapsedVals.push_back(e.least >= 1 ? e.least : std::min<int64_t>(1, e.limit));
      }
    }
    int64_t totalEval = fixedNonRowCount * (collapsedNonEmpty + collapsedZeroRep);
    schedule.reserve(size_t(totalEval));
    for (int64_t fCode = 0; fCode < fixedNonRowCount; ++fCode) {
      Dims baseVals(extents.size(), 0);
      int64_t fRest = fCode;
      for (auto [ei, e] : llvm::enumerate(extents)) {
        if (e.rows)
          baseVals[ei] = e.limit;
        else if (!e.collapsed) {
          int64_t span = e.count();
          baseVals[ei] = e.least + fRest % span;
          fRest /= span;
        }
      }
      // 1. All non-empty combinations of collapsed extents.
      for (int64_t cCode = 0; cCode < collapsedNonEmpty; ++cCode) {
        VariantSpec spec;
        spec.vals = baseVals;
        int64_t cRest = cCode;
        for (auto [ei, e] : llvm::enumerate(extents)) {
          if (!e.collapsed)
            continue;
          int64_t lo = std::max<int64_t>(1, e.least);
          int64_t span = e.limit - lo + 1;
          spec.vals[ei] = lo + cRest % span;
          cRest /= span;
        }
        schedule.push_back(std::move(spec));
      }
      // 2. Single representative covering ALL empty combinations of collapsed extents.
      VariantSpec eSpec;
      eSpec.vals = baseVals;
      eSpec.isEmptyCollapsed = true;
      for (auto [ei, e] : llvm::enumerate(extents))
        if (e.collapsed)
          eSpec.vals[ei] = emptyCollapsedVals[ei];
      schedule.push_back(std::move(eSpec));
    }
  }

  // For each axis of each result, the extents that it equals in every combination so far. Such an axis keeps the value
  // of that extent, so an operator that reads this result beside the same operand knows that both are one extent.
  SmallVector<SmallVector<llvm::BitVector>> equal(op->getNumResults());
  std::optional<DeviceResults> live;
  Value covered = words.constant(0);
  bool needsCoveredCheck = false;
  std::string refusal;
  for (const VariantSpec &spec : schedule) {
    Value taken = words.constant(1);
    SmallVector<Dims> at(shape);
    const Extent *rows = nullptr;
    const Dims &values = spec.vals;
    Value allInBounds = words.constant(1);
    Value allNonZero = words.constant(1);
    for (auto [ei, e] : llvm::enumerate(extents)) {
      int64_t n = values[ei];
      if (e.rows) {
        rows = &e;
      } else if (spec.isEmptyCollapsed && e.collapsed) {
        // Empty representative covers every assignment where all collapsed extents are in [0, limit]
        // and at least one collapsed extent is 0.
        Value ge0 = arith::SubIOp::create(b, loc, words.constant(1), words.less(e.value, words.integer(0)));
        Value leLim = arith::SubIOp::create(b, loc, words.constant(1), words.less(words.integer(e.limit), e.value));
        Value nz = arith::SubIOp::create(b, loc, words.constant(1), words.equal(e.value, words.integer(0)));
        Value inB = arith::MulIOp::create(b, loc, ge0, leLim);
        allInBounds = arith::MulIOp::create(b, loc, allInBounds, inB);
        allNonZero = arith::MulIOp::create(b, loc, allNonZero, arith::MulIOp::create(b, loc, inB, nz));
      } else {
        taken = arith::MulIOp::create(b, loc, taken, words.equal(e.value, words.integer(n)));
      }
      for (auto [i, d] : e.uses)
        at[i][d] = n;
    }
    if (spec.isEmptyCollapsed) {
      Value anyZero = arith::SubIOp::create(b, loc, words.constant(1), allNonZero);
      Value emptyTaken = arith::MulIOp::create(b, loc, allInBounds, anyZero);
      taken = arith::MulIOp::create(b, loc, taken, emptyTaken);
    }
    // Case C: For a row-specialized extent, choose the largest feasible row count for THIS
    // non-row tuple under the operand's storage capacity instead of always fixing at rows->limit.
    // A single representative at rowRep covers all row counts in [rows->least, rowRep].
    int64_t rowRep = rows ? rows->limit : 0;
    bool narrowedRow = false;
    if (rows) {
      const auto [rowSlot, rowAxis] = rows->uses[0];
      const DeviceTensor &rowInput = inputs[rowSlot];
      int64_t otherProd = 1;
      bool hasZeroOther = false;
      bool otherOverflow = false;
      for (int64_t d = 0; d < int64_t(at[rowSlot].size()); ++d) {
        if (d == rowAxis)
          continue;
        int64_t dim = at[rowSlot][d];
        if (dim == 0) {
          hasZeroOther = true;
          break;
        }
        if (dim < 0 || llvm::MulOverflow(otherProd, dim, otherProd)) {
          otherOverflow = true;
          break;
        }
      }
      if (!hasZeroOther && otherOverflow) {
        bool allPos = true;
        for (int64_t d = 0; d < int64_t(at[rowSlot].size()); ++d)
          if (d != rowAxis && at[rowSlot][d] <= 0)
            allPos = false;
        if (allPos)
          rowRep = 0;
      } else if (!hasZeroOther && otherProd > 0) {
        rowRep = std::min(rows->limit, rowInput.capacity / otherProd);
      }
      if (rowRep < rows->least)
        continue;
      at[rowSlot][rowAxis] = rowRep;
      if (rowRep < rows->limit) {
        narrowedRow = true;
        Value rowOk = arith::SubIOp::create(b, loc, words.constant(1), words.less(words.integer(rowRep), rows->value));
        taken = arith::MulIOp::create(b, loc, taken, rowOk);
      }
    }
    const bool variantNeedsGuard = narrowedRow || extents.size() != size_t(rows != nullptr);
    needsCoveredCheck |= variantNeedsGuard;
    // Fix the operands. A combination that exceeds the storage of an operand cannot occur.
    DeviceResults fixed;
    SmallVector<source::InputFacts> facts;
    bool possible = true;
    for (auto [x, dims] : llvm::zip_equal(inputs, at)) {
      if (isScalarIntOperand(op, x)) {
        fixed.push_back(x);
        continue;
      }
      auto type = cast<RankedTensorType>(x.logical);
      auto volume = product(dims);
      if (!volume || *volume > x.capacity) {
        possible = false;
        break;
      }
      DeviceTensor &view = fixed.emplace_back(x);
      if (!type.hasStaticShape()) {
        view.logical = RankedTensorType::get(dims, type.getElementType());
        view.capacity = *volume;
        view.dimensions.clear();
        view.dimBounds.clear();
        const auto windows = [&](int64_t n) { return size_t(n / lanes + (n % lanes != 0)); };
        const int64_t width = std::max<int64_t>(1, x.stringCapacity);
        view.low.truncate(std::min(view.low.size(), windows(*volume * width)));
        view.high.truncate(std::min(view.high.size(), windows(*volume)));
        view.stringLengths.truncate(std::min(view.stringLengths.size(), windows(*volume)));
      }
    }
    if (!possible)
      continue;
    SmallVector<Type> elements;
    for (auto [x, dims] : llvm::zip_equal(fixed, at)) {
      auto &fact = facts.emplace_back();
      if (isScalarIntOperand(op, x)) {
        elements.push_back(x.logical);
        continue;
      }
      fact.dims = ArrayRef<int64_t>(dims);
      if (x.integers && x.integers.size() - 1 == x.capacity)
        fact.integers = x.integers.asArrayRef().drop_front();
      elements.push_back(cast<RankedTensorType>(x.logical).getElementType());
    }
    std::string problem;
    auto inferred = source::inferStructured(op, elements, facts, problem);
    if (!problem.empty()) { // The source operator does not accept these extents.
      refusal = problem;
      continue;
    }
    for (auto [i, v] : llvm::enumerate(op->getResults())) {
      DeviceShape &out = shapes[index.ids.at(v)];
      out = saved[i];
      auto type = dyn_cast<RankedTensorType>(out.type);
      if (!type || type.hasStaticShape() || !inferred[i] || int64_t(inferred[i]->size()) != type.getRank())
        continue;
      Dims dims(inferred[i]->begin(), inferred[i]->end());
      for (auto [d, n] : llvm::enumerate(dims))
        if (n < 0)
          n = type.getDimSize(d);
        else if (!type.isDynamicDim(d) && type.getDimSize(d) != n)
          possible = false;
      auto volume = product(dims);
      out.type = RankedTensorType::get(dims, type.getElementType());
      out.capacity = volume ? *volume : -1;
    }
    // A position in an empty set does not exist. The shape rule does not say so.
    if (auto step = singleStep(op); isa<kernel::FoldOp>(op) && (step == "arg_max" || step == "arg_min") &&
                                    !fixed.front().capacity && llvm::any_of(op->getResults(), [&](Value v) {
                                      return shapes[index.ids.at(v)].capacity != 0;
                                    })) {
      refusal = "a position in an empty set";
      possible = false;
    }
    if (!possible)
      continue;
    device.status.enabled = !variantNeedsGuard ? parent
                            : parent ? arith::MulIOp::create(b, loc, taken, parent)
                                     : taken;
    // An operator also refuses extents that its shape rule does not check, such as a window wider than the data.
    std::string reason;
    auto result = [&] {
      ScopedDiagnosticHandler quiet(op->getContext(), [&](Diagnostic &d) {
        if (reason.empty())
          reason = d.str();
        return success();
      });
      return apply(op, fixed);
    }();
    if (failed(result)) {
      refusal = reason;
      continue;
    }
    if (rows) {
      // The rows after the live ones came from the zeros that fill the storage.
      for (DeviceTensor &x : *result) {
        auto type = cast<RankedTensorType>(x.logical);
        if (!type.hasStaticShape() || !type.getRank() || type.getDimSize(0) != rowRep)
          return op->emitOpError("changed the number of independent rows");
        const int64_t inner = rowRep ? x.capacity / rowRep : 0;
        Dims dims(type.getShape());
        dims[0] = ShapedType::kDynamic;
        x.logical = RankedTensorType::get(dims, type.getElementType());
        x.dimensions = {rows->value};
        x.dimBounds = {{rows->least, rowRep}};
        for (int64_t n : ArrayRef<int64_t>(dims).drop_front()) {
          x.dimensions.push_back(words.integer(n));
          x.dimBounds.push_back({n, n});
        }
        Value end = arith::MulIOp::create(b, loc, rows->value.low, words.constant(int32_t(inner)));
        auto vector = deviceVector(b, lanes, type);
        Value none = arith::ConstantOp::create(b, loc, b.getZeroAttr(vector));
        auto index = VectorType::get({lanes}, b.getI32Type());
        for (int64_t start = 0; start < x.capacity; start += lanes) {
          SmallVector<int32_t> positions(lanes);
          for (int64_t j = 0; j < lanes; ++j)
            positions[j] = int32_t(std::min(start + j, x.capacity));
          Value position = arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(index, ArrayRef(positions)));
          Value keep = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, position, end);
          auto kept = words.select(keep, x.at(start / lanes), {none, x.high.empty() ? Value() : none});
          x.low[start / lanes] = kept.low;
          if (!x.high.empty())
            x.high[start / lanes] = kept.high;
        }
      }
    }
    // Attach sound per-axis bounds to each fixed-operand variant result before joining
    // (avoids zero-capacity / capacity-fallback bound loss inside variants()).
    boundExtents(op, fixed, *result);
    covered = arith::AddIOp::create(b, loc, covered, taken);
    for (auto [i, x] : llvm::enumerate(*result)) {
      auto type = dyn_cast_if_present<RankedTensorType>(x.logical);
      auto declaredType = dyn_cast_if_present<RankedTensorType>(saved[i].type);
      if (!live && type)
        equal[i].assign(type.getRank(), llvm::BitVector(extents.size(), true));
      for (auto [d, same] : llvm::enumerate(equal[i])) {
        const bool declaredDynamic =
            declaredType && declaredType.getRank() == int64_t(equal[i].size()) && declaredType.isDynamicDim(d);
        for (auto [e, n] : llvm::enumerate(values)) {
          // A row-specialized extent is evaluated only at its upper bound; sampling cannot equate it to any non-row
          // axis, and declared static axes must keep their constant extents. Likewise a collapsed empty-family
          // representative cannot establish axis equality for any collapsed extent.
          const bool isRowExtent = rows == &extents[e];
          if (!declaredDynamic)
            same.reset(e);
          else if (spec.isEmptyCollapsed && extents[e].collapsed)
            same.reset(e);
          else if (isRowExtent) {
            if (d != 0)
              same.reset(e);
          } else if (!type || type.getRank() != int64_t(equal[i].size()) || type.getDimSize(d) != n) {
            same.reset(e);
          }
        }
      }
    }
    if (!live) {
      live = std::move(*result);
      continue;
    }
    for (auto [i, v] : llvm::enumerate(op->getResults())) {
      auto joined = join(op, saved[i].type, taken, (*result)[i], (*live)[i]);
      if (failed(joined))
        return failure();
      (*live)[i] = std::move(*joined);
    }
  }
  if (!live)
    return op->emitOpError("accepts no value of its runtime extents: ") << refusal;
  for (auto [i, x] : llvm::enumerate(*live)) {
    auto declaredType = dyn_cast_if_present<RankedTensorType>(saved[i].type);
    for (auto [d, same] : llvm::enumerate(equal[i])) {
      if (!declaredType || int64_t(d) >= declaredType.getRank() || !declaredType.isDynamicDim(d))
        continue;
      if (int e = same.find_first(); e >= 0 && d < x.dimensions.size()) {
        if (extents[e].rows && d != 0)
          continue;
        x.dimensions[d] = extents[e].value;
        if (d < x.dimBounds.size()) {
          x.dimBounds[d].first = std::max(x.dimBounds[d].first, extents[e].least);
          x.dimBounds[d].second = std::min(x.dimBounds[d].second, extents[e].limit);
        }
      }
    }
  }
  device.status.enabled = parent;
  Value missing = arith::SubIOp::create(b, loc, words.constant(1), covered);
  if (needsCoveredCheck)
    device.status.include(b, loc, missing, 1, 2);
  return *live;
}

void DeviceBlock::boundExtents(Operation *op, ArrayRef<DeviceTensor> inputs, MutableArrayRef<DeviceTensor> results) {
  auto code = singleStep(op);
  DeviceParameters p(op, inputs);
  for (DeviceTensor &out : results) {
    auto type = dyn_cast_if_present<RankedTensorType>(out.logical);
    if (!type || out.aggregate || type.hasStaticShape() || !out.dimBounds.empty())
      continue;
    nameExtents(op, inputs, out);
    if (!out.dimBounds.empty())
      continue;
    const int64_t rank = type.getRank();
    Dims limits(rank, -1);
    auto hasSoundBound = [](const DeviceTensor &t, RankedTensorType rt, int64_t axis) {
      if (!rt.isDynamicDim(axis))
        return true;
      if (int64_t(t.dimBounds.size()) == rt.getRank() && t.dimBounds[axis].first >= 0 &&
          t.dimBounds[axis].first <= t.dimBounds[axis].second && t.dimBounds[axis].second <= INT32_MAX)
        return true;
      if (t.capacity <= 0)
        return false;
      for (int64_t k = 0; k < rt.getRank(); ++k) {
        if (k == axis)
          continue;
        if (rt.isDynamicDim(k)) {
          if (int64_t(t.dimBounds.size()) != rt.getRank() || t.dimBounds[k].first < 1 ||
              t.dimBounds[k].first > t.dimBounds[k].second)
            return false;
        } else if (rt.getDimSize(k) < 1) {
          return false;
        }
      }
      return true;
    };
    auto source = [&](unsigned i) {
      Dims dims;
      auto t = i < inputs.size() ? dyn_cast_if_present<RankedTensorType>(inputs[i].logical) : RankedTensorType();
      if (t)
        for (int64_t d = 0; d < t.getRank(); ++d)
          dims.push_back(hasSoundBound(inputs[i], t, d) ? inputs[i].limit(d) : -1);
      return dims;
    };
    Dims x = source(0);
    if (auto requested = requestedLimits(op, inputs); requested && int64_t(requested->size()) == rank)
      limits = *requested;
    else if (isa<kernel::MapOp>(op)) {
      SmallVector<bool, 4> poisoned(rank, false);
      for (unsigned i = 0; i < inputs.size(); ++i) {
        Dims dims = source(i);
        const int64_t skip = rank - int64_t(dims.size());
        for (int64_t d = 0; skip >= 0 && d < int64_t(dims.size()); ++d) {
          if (dims[d] < 0)
            poisoned[d + skip] = true;
          else if (!poisoned[d + skip])
            limits[d + skip] = std::max(limits[d + skip], dims[d]);
        }
      }
      for (int64_t d = 0; d < rank; ++d)
        if (poisoned[d])
          limits[d] = -1;
    } else if (code == "permute" && int64_t(x.size()) == rank) {
      auto perm = p.list("perm");
      for (int64_t d = 0; d < rank; ++d)
        limits[d] = x[perm ? perm[d] : rank - 1 - d];
    } else if (code == "compact_coordinates" && inputs.size() == 1 && rank == 2) {
      auto srcType = dyn_cast_if_present<RankedTensorType>(inputs[0].logical);
      if (srcType && inputs[0].capacity >= 0) {
        // ONNX NonZero (DeviceBlock.cpp:449, rowMajor=false) returns [srcRank, count] with count in [0, srcCap].
        const int64_t srcRank = srcType.getRank();
        out.dimBounds.push_back(type.isDynamicDim(0) ? Range{srcRank, srcRank}
                                                     : Range{type.getDimSize(0), type.getDimSize(0)});
        out.dimBounds.push_back(type.isDynamicDim(1) ? Range{0, inputs[0].capacity}
                                                     : Range{type.getDimSize(1), type.getDimSize(1)});
        continue;
      }
    } else if ((code == "strided" || code == "partition" || code == "compact_true") && int64_t(x.size()) == rank) {
      limits = x;
    } else if (code == "segment" && int64_t(x.size()) == rank) {
      const int64_t axis = axisOf(p, "axis", 0, rank);
      limits = x;
      for (unsigned i = 1; i < inputs.size(); ++i) {
        Dims dims = source(i);
        if (axis >= int64_t(dims.size()) || limits[axis] < 0 || dims[axis] < 0 ||
            llvm::AddOverflow(limits[axis], dims[axis], limits[axis])) {
          limits[axis] = -1;
          break;
        }
      }
    } else if (code == "insert_units" || code == "drop_units") {
      const bool insert = code == "insert_units";
      const Dims &longer = insert ? limits : x;
      Dims axes;
      if (auto list = p.list("axes"))
        axes.assign(list.asArrayRef().begin(), list.asArrayRef().end());
      else if (auto values = p.integers(1); succeeded(values))
        axes = *values;
      for (int64_t &axis : axes)
        axis += axis < 0 ? int64_t(longer.size()) : 0;
      if (int64_t(axes.size()) == std::abs(rank - int64_t(x.size())))
        for (int64_t d = 0, j = 0; d < int64_t(longer.size()); ++d) {
          if (llvm::is_contained(axes, d)) {
            if (insert)
              limits[d] = 1;
          } else {
            limits[insert ? d : j] = x[insert ? j : d];
            ++j;
          }
        }
    }
    // Keep any proved per-axis limits independently; mark unknown axes unbounded (> INT32_MAX)
    // when capacity cannot soundly bound them (instead of fabricating [0, 0] or dropping known axes).
    bool anyKnown = false;
    SmallVector<Range, 4> computed;
    for (int64_t d = 0; d < rank; ++d) {
      if (!type.isDynamicDim(d)) {
        computed.push_back({type.getDimSize(d), type.getDimSize(d)});
        anyKnown = true;
      } else if (limits[d] >= 0) {
        computed.push_back({0, limits[d]});
        anyKnown = true;
      } else if (hasSoundBound(out, type, d)) {
        computed.push_back({0, out.limit(d)});
        anyKnown = true;
      } else {
        computed.push_back({0, INT64_MAX});
      }
    }
    if (anyKnown)
      out.dimBounds.assign(computed.begin(), computed.end());
  }
}
} // namespace tspc::ir
