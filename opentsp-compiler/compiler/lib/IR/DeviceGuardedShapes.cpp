#include "DeviceBounds.h"
#include "DeviceParameters.h"
#include "DeviceShape.h"
#include "SliceDomain.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "tspc/Kernel/KernelOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

using namespace mlir;

namespace tspc::ir {
namespace {

constexpr int64_t kMaxFoldElements = 64;
constexpr int kMaxOuterIterations = 16;
constexpr int kMaxForwardIterations = 32;

struct ShapeSlot {
  SmallVector<std::pair<Value, int64_t>, 4> aliases;
  std::optional<int64_t> constant;
};

static bool isPureGraph(ModuleOp source) {
  auto lowering = source->getAttrOfType<DictionaryAttr>("tsp.lowering");
  auto contract = lowering ? lowering.getAs<DictionaryAttr>("contract") : DictionaryAttr();
  if (!contract)
    return true;
  auto emptyList = [&](StringRef key) {
    auto attr = contract.getAs<ArrayAttr>(key);
    return !attr || attr.empty();
  };
  return emptyList("state_accesses") && emptyList("communicator_accesses");
}

static bool isFoldableIntType(Type elem) {
  auto intTy = dyn_cast<IntegerType>(elem);
  if (!intTy || intTy.isUnsigned())
    return false;
  unsigned width = intTy.getWidth();
  return width >= 1 && width <= 64;
}

static int64_t normalizeIntValue(int64_t v, IntegerType intTy) {
  unsigned width = intTy.getWidth();
  if (width == 1)
    return v ? 1 : 0;
  if (width == 64)
    return v;
  uint64_t mask = (uint64_t{1} << width) - 1;
  uint64_t u = static_cast<uint64_t>(v) & mask;
  uint64_t signBit = uint64_t{1} << (width - 1);
  if (u & signBit)
    return static_cast<int64_t>(u | ~mask);
  return static_cast<int64_t>(u);
}

static DenseI64ArrayAttr makeIntegersAttr(MLIRContext *ctx, int64_t id,
                                          ArrayRef<int64_t> vals) {
  SmallVector<int64_t> raw;
  raw.reserve(vals.size() + 1);
  raw.push_back(id);
  raw.append(vals.begin(), vals.end());
  return DenseI64ArrayAttr::get(ctx, raw);
}

static std::optional<SmallVector<int64_t>> getDims(Type t) {
  auto ranked = dyn_cast<RankedTensorType>(t);
  if (!ranked)
    return std::nullopt;
  return SmallVector<int64_t>(ranked.getShape());
}

static std::optional<int64_t> staticPositiveVolume(Type t) {
  auto ranked = dyn_cast<RankedTensorType>(t);
  if (!ranked || !ranked.hasStaticShape())
    return std::nullopt;
  int64_t vol = 1;
  for (int64_t d : ranked.getShape()) {
    if (d <= 0)
      return std::nullopt;
    if (vol > std::numeric_limits<int64_t>::max() / d)
      return std::nullopt;
    vol *= d;
  }
  return vol;
}

static std::optional<int64_t> staticNonNegVolume(Type t) {
  auto ranked = dyn_cast<RankedTensorType>(t);
  if (!ranked || !ranked.hasStaticShape())
    return std::nullopt;
  int64_t vol = 1;
  for (int64_t d : ranked.getShape()) {
    if (d < 0)
      return std::nullopt;
    if (d == 0)
      return 0;
    if (vol > std::numeric_limits<int64_t>::max() / d)
      return std::nullopt;
    vol *= d;
  }
  return vol;
}

static Value slotOperand(Operation *op, unsigned logicalIdx) {
  int64_t pos = DeviceParameters(op).slot(logicalIdx);
  if (pos < 0 || pos >= static_cast<int64_t>(op->getNumOperands()))
    return {};
  return op->getOperand(pos);
}

static Value stripCopy(Value v) {
  for (int depth = 0; v && depth < 32; ++depth) {
    auto mapOp = v.getDefiningOp<kernel::MapOp>();
    if (!mapOp)
      break;
    if (singleStep(mapOp) != "copy" || mapOp.getNumOperands() != 1)
      break;
    v = mapOp.getOperand(0);
  }
  return v;
}

static std::optional<SmallVector<int64_t>>
readConstOrParameterList(Operation *op, StringRef name, int logicalSlot,
                         const GraphIndex &index,
                         ArrayRef<DenseI64ArrayAttr> integers) {
  DeviceParameters params(op);
  if (logicalSlot >= 0) {
    int64_t pos = params.slot(static_cast<unsigned>(logicalSlot));
    if (pos >= 0 && pos < static_cast<int64_t>(op->getNumOperands()))
      return readConstantIntegers(op->getOperand(pos), index, integers);
  }
  if (auto list = params.list(name))
    return SmallVector<int64_t>(list.asArrayRef());
  return std::nullopt;
}

static std::optional<std::tuple<int64_t, int64_t, int64_t>>
slice1DAxis(int64_t extent, int64_t start, int64_t end, int64_t step) {
  SliceDomain dom;
  SmallVector<int64_t, 1> sh{extent}, s{start}, e{end}, ax{0}, st{step};
  if (!dom.init(sh, s, e, ax, st))
    return std::nullopt;
  return std::make_tuple(dom.first[0], dom.step[0], dom.size[0]);
}

static int64_t broadcastFlatIndex(int64_t flatOut, ArrayRef<int64_t> outDims,
                                  ArrayRef<int64_t> inDims) {
  if (inDims.empty())
    return 0;
  int64_t outRank = static_cast<int64_t>(outDims.size());
  int64_t inRank = static_cast<int64_t>(inDims.size());
  SmallVector<int64_t> outCoords(outRank, 0);
  int64_t rem = flatOut;
  for (int64_t i = outRank - 1; i >= 0; --i) {
    int64_t d = outDims[i];
    outCoords[i] = d > 0 ? (rem % d) : 0;
    rem = d > 0 ? (rem / d) : 0;
  }
  int64_t inFlat = 0;
  int64_t stride = 1;
  for (int64_t k = inRank - 1; k >= 0; --k) {
    int64_t outAxis = outRank - inRank + k;
    int64_t d = inDims[k];
    int64_t coord = (d == 1 || outAxis < 0) ? 0 : outCoords[outAxis];
    inFlat += coord * stride;
    stride *= std::max<int64_t>(1, d);
  }
  return inFlat;
}

static std::optional<int64_t> evalIntMapOp(StringRef opcode,
                                         ArrayRef<int64_t> args,
                                         IntegerType stepIntTy) {
  if (opcode == "one") {
    if (!args.empty())
      return std::nullopt;
    return normalizeIntValue(1, stepIntTy);
  }
  if (opcode == "copy" || opcode == "cast") {
    if (args.size() != 1)
      return std::nullopt;
    return normalizeIntValue(args[0], stepIntTy);
  }
  if (opcode == "neg") {
    if (args.size() != 1 || args[0] == std::numeric_limits<int64_t>::min())
      return std::nullopt;
    return normalizeIntValue(-args[0], stepIntTy);
  }
  if (opcode == "abs") {
    if (args.size() != 1 || args[0] == std::numeric_limits<int64_t>::min())
      return std::nullopt;
    return normalizeIntValue(args[0] < 0 ? -args[0] : args[0], stepIntTy);
  }
  if (opcode == "not") {
    if (args.size() != 1)
      return std::nullopt;
    return args[0] == 0 ? 1 : 0;
  }
  if (opcode == "bitwisenot") {
    if (args.size() != 1)
      return std::nullopt;
    return normalizeIntValue(~args[0], stepIntTy);
  }
  if (opcode == "select") {
    if (args.size() != 3)
      return std::nullopt;
    return normalizeIntValue(args[0] != 0 ? args[1] : args[2], stepIntTy);
  }
  if (args.size() != 2)
    return std::nullopt;
  int64_t a = args[0], b = args[1];
  if (opcode == "add") {
    __int128 r = static_cast<__int128>(a) + static_cast<__int128>(b);
    return normalizeIntValue(static_cast<int64_t>(r), stepIntTy);
  }
  if (opcode == "sub") {
    __int128 r = static_cast<__int128>(a) - static_cast<__int128>(b);
    return normalizeIntValue(static_cast<int64_t>(r), stepIntTy);
  }
  if (opcode == "mul") {
    __int128 r = static_cast<__int128>(a) * static_cast<__int128>(b);
    return normalizeIntValue(static_cast<int64_t>(r), stepIntTy);
  }
  if (opcode == "div") {
    if (b == 0 || (a == std::numeric_limits<int64_t>::min() && b == -1))
      return std::nullopt;
    return normalizeIntValue(a / b, stepIntTy);
  }
  if (opcode == "mod") {
    if (b == 0 || (a == std::numeric_limits<int64_t>::min() && b == -1))
      return std::nullopt;
    return normalizeIntValue(a % b, stepIntTy);
  }
  if (opcode == "min")
    return normalizeIntValue(std::min(a, b), stepIntTy);
  if (opcode == "max")
    return normalizeIntValue(std::max(a, b), stepIntTy);
  if (opcode == "eq")
    return (a == b) ? 1 : 0;
  if (opcode == "lt")
    return (a < b) ? 1 : 0;
  if (opcode == "le")
    return (a <= b) ? 1 : 0;
  if (opcode == "gt")
    return (a > b) ? 1 : 0;
  if (opcode == "ge")
    return (a >= b) ? 1 : 0;
  if (opcode == "and")
    return (a != 0 && b != 0) ? 1 : 0;
  if (opcode == "or")
    return (a != 0 || b != 0) ? 1 : 0;
  if (opcode == "xor")
    return ((a != 0) != (b != 0)) ? 1 : 0;
  if (opcode == "bitwiseand")
    return normalizeIntValue(a & b, stepIntTy);
  if (opcode == "bitwiseor")
    return normalizeIntValue(a | b, stepIntTy);
  if (opcode == "bitwisexor")
    return normalizeIntValue(a ^ b, stepIntTy);
  return std::nullopt;
}

class GuardedShapeSolver {
public:
  GuardedShapeSolver(ModuleOp source, const GraphIndex &index,
                     MutableArrayRef<Type> types,
                     MutableArrayRef<DenseI64ArrayAttr> integers,
                     MutableArrayRef<bool> unreachable,
                     MutableArrayRef<bool> checkGuard)
      : source(source), index(index), types(types), integers(integers),
        unreachable(unreachable), checkGuard(checkGuard),
        pure(isPureGraph(source)),
        partialElems(index.values.size()),
        isCompileConst(index.values.size(), false),
        required(index.values.size()) {
    for (auto [id, attr] : llvm::enumerate(integers)) {
      if (attr)
        isCompileConst[id] = true;
      else if (Operation *def = index.values[id].getDefiningOp()) {
        if (isa<kernel::GenerateOp>(def) && singleStep(def) == "literal")
          isCompileConst[id] = true;
      }
    }
    syncAllPartials();
  }

  void solve() {
    for (int iter = 0; iter < kMaxOuterIterations; ++iter) {
      bool changed = false;
      for (int fwd = 0; fwd < kMaxForwardIterations; ++fwd) {
        recomputeControlState();
        bool stepChanged = forwardStep();
        syncAllPartials();
        changed |= stepChanged;
        if (!stepChanged)
          break;
      }

      SmallVector<Type> beforeLoop(types.begin(), types.end());
      inferLoopMaps(source, index, types, integers);
      for (size_t id = 0; id < types.size(); ++id) {
        if (types[id] != beforeLoop[id]) {
          changed = true;
          syncPartial(id);
        }
      }

      recomputeControlState();

      if (pure) {
        bool bwdChanged = backwardAndPatterns();
        syncAllPartials();
        changed |= bwdChanged;
      }

      if (!changed)
        break;
    }

    recomputeControlState();
    for (size_t id = 0; id < types.size(); ++id) {
      if (unreachable[id])
        checkGuard[id] = false;
    }
  }

private:
  ModuleOp source;
  const GraphIndex &index;
  MutableArrayRef<Type> types;
  MutableArrayRef<DenseI64ArrayAttr> integers;
  MutableArrayRef<bool> unreachable;
  MutableArrayRef<bool> checkGuard;
  bool pure = false;

  SmallVector<SmallVector<std::optional<int64_t>>> partialElems;
  SmallVector<bool> isCompileConst;
  SmallVector<RankedTensorType> required;
  DenseSet<Region *> deadRegions;
  DenseSet<Operation *> unconditionalOps;
  DenseMap<std::pair<Value, int64_t>, SmallVector<Operation *, 4>> rootSlotToShapeOps;
  DenseMap<Value, SmallVector<std::pair<Value, int64_t>, 4>> guardedRootSlots;

  int64_t idOf(Value v) const { return index.ids.at(v); }

  void syncPartial(size_t id) {
    if (unreachable[id])
      return;
    auto ranked = dyn_cast<RankedTensorType>(types[id]);
    if (!ranked || ranked.getRank() > 1 || !isFoldableIntType(ranked.getElementType()))
      return;
    auto vol = staticNonNegVolume(ranked);
    if (!vol || *vol == 0 || *vol > kMaxFoldElements)
      return;
    auto &slots = partialElems[id];
    if (static_cast<int64_t>(slots.size()) != *vol)
      slots.assign(*vol, std::nullopt);
    if (integers[id] && static_cast<int64_t>(integers[id].size()) - 1 == *vol) {
      for (int64_t i = 0; i < *vol; ++i)
        slots[i] = integers[id][i + 1];
      return;
    }
    if (llvm::all_of(slots, [](const std::optional<int64_t> &o) { return o.has_value(); })) {
      SmallVector<int64_t> vals;
      vals.reserve(*vol);
      for (const auto &o : slots)
        vals.push_back(*o);
      integers[id] = makeIntegersAttr(source.getContext(), static_cast<int64_t>(id), vals);
    }
  }

  void syncAllPartials() {
    for (size_t id = 0; id < types.size(); ++id)
      syncPartial(id);
  }

  bool setIntegers(int64_t id, ArrayRef<int64_t> vals, bool compileConst) {
    if (unreachable[id])
      return false;
    auto ranked = dyn_cast<RankedTensorType>(types[id]);
    if (!ranked || ranked.getRank() > 1 || !isFoldableIntType(ranked.getElementType()))
      return false;
    auto vol = staticNonNegVolume(ranked);
    if (!vol || *vol == 0 || *vol > kMaxFoldElements ||
        *vol != static_cast<int64_t>(vals.size()))
      return false;
    auto intTy = cast<IntegerType>(ranked.getElementType());
    SmallVector<int64_t> norm;
    norm.reserve(vals.size());
    for (int64_t v : vals)
      norm.push_back(normalizeIntValue(v, intTy));

    bool changed = false;
    if (!integers[id]) {
      integers[id] = makeIntegersAttr(source.getContext(), id, norm);
      changed = true;
    }
    if (compileConst && !isCompileConst[id]) {
      isCompileConst[id] = true;
      changed = true;
    }
    auto &slots = partialElems[id];
    if (static_cast<int64_t>(slots.size()) != static_cast<int64_t>(norm.size()))
      slots.assign(norm.size(), std::nullopt);
    for (size_t i = 0; i < norm.size(); ++i) {
      if (!slots[i]) {
        slots[i] = norm[i];
        changed = true;
      }
    }
    return changed;
  }

  bool setPartialElem(Value v, int64_t idx, int64_t val, bool /*compileConst*/) {
    int64_t id = idOf(v);
    if (unreachable[id])
      return false;
    syncPartial(static_cast<size_t>(id));
    auto &slots = partialElems[id];
    if (idx < 0 || idx >= static_cast<int64_t>(slots.size()))
      return false;
    auto ranked = cast<RankedTensorType>(types[id]);
    int64_t norm = normalizeIntValue(val, cast<IntegerType>(ranked.getElementType()));
    if (slots[idx])
      return false;
    slots[idx] = norm;
    syncPartial(static_cast<size_t>(id));
    return true;
  }

  bool refineType(int64_t id, Type candType) {
    if (unreachable[id])
      return false;
    auto cand = dyn_cast<RankedTensorType>(candType);
    if (!cand)
      return false;
    auto curTensor = dyn_cast<TensorType>(types[id]);
    if (!curTensor || curTensor.getElementType() != cand.getElementType())
      return false;
    if (!curTensor.hasRank()) {
      types[id] = cand;
      syncPartial(static_cast<size_t>(id));
      return true;
    }
    auto cur = cast<RankedTensorType>(curTensor);
    if (cur.getRank() != cand.getRank())
      return false;
    SmallVector<int64_t> merged(cur.getShape());
    bool changed = false;
    for (int64_t i = 0; i < cur.getRank(); ++i) {
      if (ShapedType::isDynamic(merged[i]) && !ShapedType::isDynamic(cand.getDimSize(i))) {
        merged[i] = cand.getDimSize(i);
        changed = true;
      } else if (!ShapedType::isDynamic(merged[i]) &&
                 !ShapedType::isDynamic(cand.getDimSize(i)) &&
                 merged[i] != cand.getDimSize(i)) {
        return false;
      }
    }
    if (changed) {
      types[id] = RankedTensorType::get(merged, cur.getElementType(), cur.getEncoding());
      syncPartial(static_cast<size_t>(id));
    }
    return changed;
  }

  bool refineDims(int64_t id, ArrayRef<int64_t> dims) {
    auto cur = dyn_cast<TensorType>(types[id]);
    // Shapes come from integer payloads of the program, which can be negative. Such a request resolves nothing,
    // and the operator that keeps an unresolved shape reports it.
    if (!cur || llvm::any_of(dims, [](int64_t n) { return n < 0 && !ShapedType::isDynamic(n); }))
      return false;
    return refineType(id, RankedTensorType::get(dims, cur.getElementType()));
  }

  bool isInDeadRegion(Operation *op) const {
    for (Region *r = op->getParentRegion(); r; r = r->getParentRegion()) {
      if (deadRegions.contains(r))
        return true;
    }
    return false;
  }

  void markRegionUnreachable(Region &region) {
    deadRegions.insert(&region);
    region.walk([&](Block *block) {
      for (BlockArgument arg : block->getArguments()) {
        if (auto it = index.ids.find(arg); it != index.ids.end())
          unreachable[it->second] = true;
      }
      for (Operation &inner : *block) {
        for (Value res : inner.getResults()) {
          if (auto it = index.ids.find(res); it != index.ids.end())
            unreachable[it->second] = true;
        }
      }
    });
  }

  void recomputeControlState() {
    deadRegions.clear();
    unconditionalOps.clear();
    llvm::fill(unreachable, false);

    source.walk<WalkOrder::PreOrder>([&](kernel::BranchOp branch) {
      if (isInDeadRegion(branch))
        return;
      auto cond = readConstantIntegers(branch->getOperand(0), index, integers);
      if (!cond || cond->size() != 1)
        return;
      int dead = (*cond)[0] ? 0 : 1;
      markRegionUnreachable(branch->getRegion(dead));
    });

    std::function<void(Block &)> markBlockUnconditional = [&](Block &block) {
      for (Operation &op : block) {
        if (deadRegions.contains(op.getParentRegion()))
          continue;
        unconditionalOps.insert(&op);
        if (auto branch = dyn_cast<kernel::BranchOp>(op)) {
          auto cond = readConstantIntegers(branch->getOperand(0), index, integers);
          if (cond && cond->size() == 1) {
            int taken = (*cond)[0] ? 1 : 0;
            if (!branch->getRegion(taken).empty())
              markBlockUnconditional(branch->getRegion(taken).front());
          }
        }
      }
    };

    source.walk([&](func::FuncOp fn) {
      for (Block &block : fn.getBody())
        markBlockUnconditional(block);
    });
  }

  std::optional<SmallVector<int64_t>> partitionLengths(kernel::ReindexOp op,
                                                       int64_t axisTotal) {
    DeviceParameters params(op);
    size_t nRes = op.getNumResults();
    if (nRes == 0)
      return std::nullopt;
    if (Value splitVal = slotOperand(op, 1)) {
      if (auto vals = readConstantIntegers(splitVal, index, integers);
          vals && vals->size() == nRes)
        return *vals;
      return std::nullopt;
    }
    if (auto splitAttr = params.list("split")) {
      if (static_cast<size_t>(splitAttr.size()) == nRes)
        return SmallVector<int64_t>(splitAttr.asArrayRef());
      return std::nullopt;
    }
    if (ShapedType::isDynamic(axisTotal) || axisTotal < 0)
      return std::nullopt;
    int64_t n = static_cast<int64_t>(nRes);
    int64_t chunk = (axisTotal + n - 1) / n;
    SmallVector<int64_t> lengths;
    lengths.reserve(nRes);
    for (int64_t k = 0; k < n; ++k)
      lengths.push_back(std::max<int64_t>(0, std::min(chunk, axisTotal - k * chunk)));
    return lengths;
  }

  std::optional<SmallVector<ShapeSlot>> decompose1D(Value v, int depth = 0) {
    if (!v || depth > 16)
      return std::nullopt;
    int64_t id = idOf(v);
    if (unreachable[id])
      return std::nullopt;

    auto ranked = dyn_cast<RankedTensorType>(types[id]);
    std::optional<SmallVector<ShapeSlot>> direct;
    if (ranked && ranked.getRank() <= 1 && isFoldableIntType(ranked.getElementType())) {
      if (auto vol = staticNonNegVolume(ranked); vol && *vol <= kMaxFoldElements) {
        SmallVector<ShapeSlot> slots(*vol);
        auto cvals = readConstantIntegers(v, index, integers);
        syncPartial(static_cast<size_t>(id));
        for (int64_t i = 0; i < *vol; ++i) {
          slots[i].aliases.push_back({v, i});
          if (cvals && static_cast<int64_t>(cvals->size()) == *vol)
            slots[i].constant = (*cvals)[i];
          else if (i < static_cast<int64_t>(partialElems[id].size()) && partialElems[id][i])
            slots[i].constant = partialElems[id][i];
        }
        direct = std::move(slots);
      }
    }

    auto attachSelf = [&](SmallVector<ShapeSlot> inner) {
      for (size_t i = 0; i < inner.size(); ++i) {
        inner[i].aliases.push_back({v, static_cast<int64_t>(i)});
        if (!inner[i].constant && direct && i < direct->size() && (*direct)[i].constant)
          inner[i].constant = (*direct)[i].constant;
      }
      return inner;
    };

    Value raw = stripCopy(v);
    if (auto opRes = dyn_cast<OpResult>(raw)) {
      if (auto branch = dyn_cast<kernel::BranchOp>(opRes.getOwner())) {
        auto cond = readConstantIntegers(branch->getOperand(0), index, integers);
        if (cond && cond->size() == 1) {
          int taken = (*cond)[0] ? 1 : 0;
          Operation *yield = branch->getRegion(taken).front().getTerminator();
          Value yielded = yield->getOperand(opRes.getResultNumber());
          if (auto sub = decompose1D(yielded, depth + 1)) {
            if (!direct || sub->size() == direct->size())
              return attachSelf(std::move(*sub));
          }
        }
      }
    }

    Operation *def = raw.getDefiningOp();
    if (!def)
      return direct;

    if (auto reindex = dyn_cast<kernel::ReindexOp>(def)) {
      DeviceParameters params(reindex);
      StringRef step = singleStep(reindex);
      if (step == "insert_units" || step == "drop_units" || step == "linear") {
        auto inSlots = decompose1D(reindex.getOperand(0), depth + 1);
        if (inSlots && (!direct || inSlots->size() == direct->size()))
          return attachSelf(std::move(*inSlots));
      } else if (step == "segment") {
        int64_t axis = params.integer("axis", 0);
        if (ranked && ranked.getRank() == 1 && (axis == 0 || axis == -1)) {
          SmallVector<ShapeSlot> combined;
          bool ok = true;
          for (Value opnd : reindex.getOperands()) {
            auto sub = decompose1D(opnd, depth + 1);
            if (!sub) {
              ok = false;
              break;
            }
            combined.append(sub->begin(), sub->end());
          }
          if (ok && (!direct || combined.size() == direct->size()))
            return attachSelf(std::move(combined));
        }
      } else if (step == "partition") {
        if (auto opRes = dyn_cast<OpResult>(raw)) {
          auto inType = dyn_cast<RankedTensorType>(types[idOf(reindex.getOperand(0))]);
          auto inSlots = decompose1D(reindex.getOperand(0), depth + 1);
          int64_t axis = params.integer("axis", 0);
          if (inType && inType.getRank() == 1 &&
              !ShapedType::isDynamic(inType.getDimSize(0)) &&
              (axis == 0 || axis == -1) && inSlots) {
            if (auto lengths = partitionLengths(reindex, inType.getDimSize(0))) {
              unsigned resIdx = opRes.getResultNumber();
              int64_t startOffset = 0;
              for (unsigned k = 0; k < resIdx; ++k)
                startOffset += (*lengths)[k];
              int64_t len = (*lengths)[resIdx];
              if (len >= 0 && startOffset + len <= static_cast<int64_t>(inSlots->size())) {
                SmallVector<ShapeSlot> part;
                part.reserve(len);
                for (int64_t k = 0; k < len; ++k)
                  part.push_back((*inSlots)[startOffset + k]);
                if (!direct || part.size() == direct->size())
                  return attachSelf(std::move(part));
              }
            }
          }
        }
      } else if (step == "strided") {
        auto inType = dyn_cast<RankedTensorType>(types[idOf(reindex.getOperand(0))]);
        auto inSlots = decompose1D(reindex.getOperand(0), depth + 1);
        if (inType && inType.getRank() == 1 && !ShapedType::isDynamic(inType.getDimSize(0)) &&
            inSlots) {
          int64_t len = inType.getDimSize(0);
          auto starts = readConstOrParameterList(def, "starts", 1, index, integers);
          auto ends = readConstOrParameterList(def, "ends", 2, index, integers);
          auto axes = readConstOrParameterList(def, "axes", 3, index, integers);
          auto steps = readConstOrParameterList(def, "steps", 4, index, integers);
          if (starts && ends && starts->size() == 1 && ends->size() == 1) {
            int64_t ax = axes && !axes->empty() ? (*axes)[0] : 0;
            if (ax < 0)
              ax += 1;
            int64_t st = steps && !steps->empty() ? (*steps)[0] : 1;
            if (ax == 0 && st != 0) {
              if (auto sliceRes = slice1DAxis(len, (*starts)[0], (*ends)[0], st)) {
                auto [first, stepVal, size] = *sliceRes;
                SmallVector<ShapeSlot> sliced;
                for (int64_t k = 0; k < size; ++k) {
                  int64_t srcIdx = first + k * stepVal;
                  if (srcIdx >= 0 && srcIdx < static_cast<int64_t>(inSlots->size()))
                    sliced.push_back((*inSlots)[srcIdx]);
                }
                if (static_cast<int64_t>(sliced.size()) == size)
                  return attachSelf(std::move(sliced));
              }
            }
          }
        }
      }
    } else if (auto indexed = dyn_cast<kernel::IndexedOp>(def)) {
      DeviceParameters params(indexed);
      StringRef step = singleStep(indexed);
      if (step == "take" || step == "take_elements") {
        int64_t axis = params.integer("axis", 0);
        Value dataOp = slotOperand(indexed, 0);
        Value idxOp = slotOperand(indexed, 1);
        auto inType = dataOp ? dyn_cast<RankedTensorType>(types[idOf(dataOp)]) : RankedTensorType();
        auto inSlots = dataOp ? decompose1D(dataOp, depth + 1) : std::nullopt;
        auto idxVals = idxOp ? readConstantIntegers(idxOp, index, integers) : std::nullopt;
        if (inType && inType.getRank() == 1 && !ShapedType::isDynamic(inType.getDimSize(0)) &&
            (axis == 0 || axis == -1) && inSlots && idxVals) {
          int64_t len = inType.getDimSize(0);
          SmallVector<ShapeSlot> gathered;
          bool ok = true;
          for (int64_t ix : *idxVals) {
            if (ix < 0)
              ix += len;
            if (ix < 0 || ix >= static_cast<int64_t>(inSlots->size())) {
              ok = false;
              break;
            }
            gathered.push_back((*inSlots)[ix]);
          }
          if (ok)
            return attachSelf(std::move(gathered));
        }
      }
    } else if (auto gen = dyn_cast<kernel::GenerateOp>(def)) {
      DeviceParameters params(gen);
      StringRef step = singleStep(gen);
      if (step == "extents" && direct) {
        auto srcType = dyn_cast<RankedTensorType>(types[idOf(gen.getOperand(0))]);
        if (srcType) {
          int64_t r = srcType.getRank();
          int64_t start = params.integer("start", 0);
          int64_t end = params.integer("end", r);
          if (start < 0)
            start += r;
          if (end < 0)
            end += r;
          start = std::clamp<int64_t>(start, 0, r);
          end = std::clamp<int64_t>(end, start, r);
          if (end - start == static_cast<int64_t>(direct->size())) {
            for (int64_t i = start; i < end; ++i) {
              if (!ShapedType::isDynamic(srcType.getDimSize(i)))
                (*direct)[i - start].constant = srcType.getDimSize(i);
            }
            return direct;
          }
        }
      } else if (step == "element_count" && direct && direct->size() == 1) {
        if (auto vol = staticNonNegVolume(types[idOf(gen.getOperand(0))])) {
          (*direct)[0].constant = *vol;
          return direct;
        }
      }
    }

    return direct;
  }

  std::optional<SmallVector<int64_t>> tryReshapeDims(ArrayRef<int64_t> dataDims,
                                                     ArrayRef<int64_t> spec,
                                                     int64_t allowzero) {
    SmallVector<int64_t> out(spec.begin(), spec.end());
    int64_t negIdx = -1;
    int64_t knownProd = 1;
    bool overflow = false;
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i] == -1) {
        if (negIdx >= 0)
          return std::nullopt;
        negIdx = static_cast<int64_t>(i);
        continue;
      }
      if (out[i] == 0 && allowzero == 0) {
        if (i >= dataDims.size() || ShapedType::isDynamic(dataDims[i])) {
          if (negIdx >= 0)
            return std::nullopt;
          out[i] = ShapedType::kDynamic;
          continue;
        }
        out[i] = dataDims[i];
      }
      if (out[i] < 0)
        return std::nullopt;
      if (out[i] == 0) {
        knownProd = 0;
      } else if (knownProd > 0 && knownProd > std::numeric_limits<int64_t>::max() / out[i]) {
        overflow = true;
      } else {
        knownProd *= out[i];
      }
    }
    if (negIdx >= 0) {
      int64_t dataVol = 1;
      for (int64_t d : dataDims) {
        if (ShapedType::isDynamic(d))
          return out;
        if (d == 0) {
          dataVol = 0;
          break;
        }
        if (dataVol > std::numeric_limits<int64_t>::max() / d)
          return std::nullopt;
        dataVol *= d;
      }
      if (!overflow && knownProd > 0 && dataVol % knownProd == 0)
        out[negIdx] = dataVol / knownProd;
      else
        out[negIdx] = ShapedType::kDynamic;
    }
    return out;
  }

  bool forwardStep() {
    bool changed = false;
    for (Operation *op : index.operations) {
      if (isInDeadRegion(op))
        continue;

      if (auto branch = dyn_cast<kernel::BranchOp>(op)) {
        auto cond = readConstantIntegers(branch->getOperand(0), index, integers);
        if (cond && cond->size() == 1) {
          int taken = (*cond)[0] ? 1 : 0;
          int dead = 1 - taken;
          if (!deadRegions.contains(&branch->getRegion(dead))) {
            markRegionUnreachable(branch->getRegion(dead));
            changed = true;
          }
          Operation *yield = branch->getRegion(taken).front().getTerminator();
          for (auto [res, yval] : llvm::zip(branch.getResults(), yield->getOperands())) {
            int64_t rid = idOf(res);
            int64_t yid = idOf(yval);
            changed |= refineType(rid, types[yid]);
            if (auto cvals = readConstantIntegers(yval, index, integers))
              changed |= setIntegers(rid, *cvals, isCompileConst[yid]);
            syncPartial(static_cast<size_t>(yid));
            syncPartial(static_cast<size_t>(rid));
            for (size_t k = 0; k < partialElems[yid].size() && k < partialElems[rid].size(); ++k) {
              if (partialElems[yid][k] && !partialElems[rid][k])
                changed |= setPartialElem(res, static_cast<int64_t>(k),
                                          *partialElems[yid][k], isCompileConst[yid]);
            }
          }
        } else {
          Operation *y0 = branch->getRegion(0).front().getTerminator();
          Operation *y1 = branch->getRegion(1).front().getTerminator();
          for (auto [res, v0, v1] :
               llvm::zip(branch.getResults(), y0->getOperands(), y1->getOperands())) {
            auto t0 = dyn_cast<RankedTensorType>(types[idOf(v0)]);
            auto t1 = dyn_cast<RankedTensorType>(types[idOf(v1)]);
            if (t0 && t1 && t0.getRank() == t1.getRank() &&
                t0.getElementType() == t1.getElementType()) {
              SmallVector<int64_t> joined(t0.getRank(), ShapedType::kDynamic);
              for (int64_t k = 0; k < t0.getRank(); ++k) {
                if (!ShapedType::isDynamic(t0.getDimSize(k)) &&
                    t0.getDimSize(k) == t1.getDimSize(k))
                  joined[k] = t0.getDimSize(k);
              }
              changed |= refineType(idOf(res),
                                    RankedTensorType::get(joined, t0.getElementType()));
            }
          }
        }
        continue;
      }

      if (auto gen = dyn_cast<kernel::GenerateOp>(op)) {
        DeviceParameters params(gen);
        StringRef step = singleStep(gen);
        Value res = gen.getResult(0);
        int64_t rid = idOf(res);
        if (step == "element_count") {
          changed |= refineDims(rid, {});
          if (auto vol = staticNonNegVolume(types[idOf(gen.getOperand(0))]))
            changed |= setIntegers(rid, {*vol}, true);
        } else if (step == "extents") {
          if (auto srcType = dyn_cast<RankedTensorType>(types[idOf(gen.getOperand(0))])) {
            int64_t r = srcType.getRank();
            int64_t start = params.integer("start", 0);
            int64_t end = params.integer("end", r);
            if (start < 0)
              start += r;
            if (end < 0)
              end += r;
            start = std::clamp<int64_t>(start, 0, r);
            end = std::clamp<int64_t>(end, start, r);
            changed |= refineDims(rid, {end - start});
            for (int64_t i = start; i < end; ++i) {
              if (!ShapedType::isDynamic(srcType.getDimSize(i)))
                changed |= setPartialElem(res, i - start, srcType.getDimSize(i), true);
            }
          }
        } else if (step == "splat" && gen.getNumOperands() >= 1) {
          Value shapeVal = slotOperand(gen, 0);
          if (shapeVal) {
            if (auto dims = readConstantIntegers(shapeVal, index, integers)) {
              if (llvm::all_of(*dims, [](int64_t d) { return d >= 0; }))
                changed |= refineDims(rid, *dims);
            }
          }
        } else if (step == "rounded_recurrence" && gen.getNumOperands() == 3) {
          auto s = readConstantIntegers(gen.getOperand(0), index, integers);
          auto l = readConstantIntegers(gen.getOperand(1), index, integers);
          auto d = readConstantIntegers(gen.getOperand(2), index, integers);
          if (s && l && d && s->size() == 1 && l->size() == 1 && d->size() == 1 &&
              (*d)[0] != 0) {
            int64_t start = (*s)[0], limit = (*l)[0], delta = (*d)[0];
            int64_t count = 0;
            if ((delta > 0 && limit > start) || (delta < 0 && limit < start)) {
              uint64_t num =
                  delta > 0 ? static_cast<uint64_t>(static_cast<__int128>(limit) - start)
                            : static_cast<uint64_t>(static_cast<__int128>(start) - limit);
              uint64_t den =
                  delta > 0 ? static_cast<uint64_t>(delta) : static_cast<uint64_t>(-delta);
              count = static_cast<int64_t>((num + den - 1) / den);
            }
            changed |= refineDims(rid, {count});
            if (count > 0 && count <= kMaxFoldElements) {
              auto resTensor = dyn_cast<RankedTensorType>(types[rid]);
              if (resTensor && isFoldableIntType(resTensor.getElementType())) {
                SmallVector<int64_t> vals;
                vals.reserve(count);
                for (int64_t i = 0; i < count; ++i)
                  vals.push_back(static_cast<int64_t>(static_cast<__int128>(start) +
                                                      static_cast<__int128>(i) * delta));
                bool cconst = isCompileConst[idOf(gen.getOperand(0))] &&
                              isCompileConst[idOf(gen.getOperand(1))] &&
                              isCompileConst[idOf(gen.getOperand(2))];
                changed |= setIntegers(rid, vals, cconst);
              }
            }
          }
        }
        continue;
      }

      if (auto mapOp = dyn_cast<kernel::MapOp>(op)) {
        Value res = mapOp.getResult();
        int64_t rid = idOf(res);
        auto program = mapOp.getProgram();
        auto projAttr = program ? program.getAs<StringAttr>("projection") : StringAttr();
        StringRef proj = projAttr ? projAttr.getValue() : StringRef();

        if (proj == "value-only") {
          if (mapOp.getNumOperands() >= 1) {
            if (auto d0 = getDims(types[idOf(mapOp.getOperand(0))]))
              changed |= refineDims(rid, *d0);
          }
        } else if (proj != "axis") {
          SmallVector<SmallVector<int64_t>> inShapes;
          SmallVector<ArrayRef<int64_t>> refs;
          bool allRanked = true;
          for (Value operand : mapOp.getOperands()) {
            auto d = getDims(types[idOf(operand)]);
            if (!d) {
              allRanked = false;
              break;
            }
            inShapes.push_back(std::move(*d));
          }
          if (allRanked) {
            for (const auto &s : inShapes)
              refs.push_back(s);
            SmallVector<int64_t> outDims;
            if (broadcastDims(refs, outDims))
              changed |= refineDims(rid, outDims);
          }
        }

        auto resType = dyn_cast<RankedTensorType>(types[rid]);
        ArrayAttr steps = program ? program.getAs<ArrayAttr>("steps") : ArrayAttr();
        if (resType && isFoldableIntType(resType.getElementType()) && !integers[rid] &&
            steps && !steps.empty()) {
          if (auto vol = staticNonNegVolume(resType); vol && *vol > 0 && *vol <= kMaxFoldElements) {
            unsigned numOps = mapOp.getNumOperands();
            SmallVector<bool> usedOperand(numOps, false);
            SmallVector<IntegerType> stepTypes;
            bool stepsValid = true;
            for (Attribute attr : steps) {
              auto dict = dyn_cast<DictionaryAttr>(attr);
              auto sargs = dict ? dict.getAs<DenseI64ArrayAttr>("args") : DenseI64ArrayAttr();
              auto stypeAttr = dict ? dict.getAs<TypeAttr>("type") : TypeAttr();
              auto sintTy = stypeAttr ? dyn_cast<IntegerType>(stypeAttr.getValue()) : IntegerType();
              if (!dict || !sargs || !sintTy || !isFoldableIntType(sintTy)) {
                stepsValid = false;
                break;
              }
              stepTypes.push_back(sintTy);
              for (int64_t idx : sargs.asArrayRef()) {
                if (idx >= 0 && idx < static_cast<int64_t>(numOps))
                  usedOperand[idx] = true;
              }
            }
            if (stepsValid) {
              SmallVector<SmallVector<int64_t>> operandVals(numOps);
              SmallVector<SmallVector<int64_t>> operandShapes(numOps);
              bool allConst = true;
              bool cconst = true;
              for (unsigned k = 0; k < numOps; ++k) {
                if (!usedOperand[k])
                  continue;
                Value operand = mapOp.getOperand(k);
                auto vals = readConstantIntegers(operand, index, integers);
                auto dims = getDims(types[idOf(operand)]);
                if (!vals || !dims) {
                  allConst = false;
                  break;
                }
                operandVals[k] = std::move(*vals);
                operandShapes[k] = std::move(*dims);
                cconst &= isCompileConst[idOf(operand)];
              }
              if (allConst) {
                SmallVector<int64_t> out(*vol);
                bool evalOk = true;
                for (int64_t f = 0; f < *vol; ++f) {
                  SmallVector<int64_t, 8> stepVals(steps.size(), 0);
                  for (size_t sIdx = 0; sIdx < steps.size(); ++sIdx) {
                    auto dict = cast<DictionaryAttr>(steps[sIdx]);
                    StringRef opcode = dict.getAs<StringAttr>("opcode").getValue();
                    auto sargs = dict.getAs<DenseI64ArrayAttr>("args").asArrayRef();
                    SmallVector<int64_t, 4> callArgs;
                    for (int64_t a : sargs) {
                      if (a < 0) {
                        evalOk = false;
                        break;
                      }
                      if (a < static_cast<int64_t>(numOps)) {
                        int64_t flatIdx =
                            broadcastFlatIndex(f, resType.getShape(), operandShapes[a]);
                        if (flatIdx < 0 ||
                            flatIdx >= static_cast<int64_t>(operandVals[a].size())) {
                          evalOk = false;
                          break;
                        }
                        callArgs.push_back(operandVals[a][flatIdx]);
                      } else {
                        size_t prev = static_cast<size_t>(a - numOps);
                        if (prev >= sIdx) {
                          evalOk = false;
                          break;
                        }
                        callArgs.push_back(stepVals[prev]);
                      }
                    }
                    if (!evalOk)
                      break;
                    auto r = evalIntMapOp(opcode, callArgs, stepTypes[sIdx]);
                    if (!r) {
                      evalOk = false;
                      break;
                    }
                    stepVals[sIdx] = *r;
                  }
                  if (!evalOk)
                    break;
                  out[f] = stepVals.back();
                }
                if (evalOk)
                  changed |= setIntegers(rid, out, cconst);
              }
            }
          }
        }
        continue;
      }

      if (auto reindex = dyn_cast<kernel::ReindexOp>(op)) {
        changed |= forwardReindex(reindex);
        continue;
      }

      if (auto indexed = dyn_cast<kernel::IndexedOp>(op)) {
        changed |= forwardIndexed(indexed);
        continue;
      }

      if (auto contract = dyn_cast<kernel::ContractOp>(op)) {
        DeviceParameters params(contract);
        StringRef step = singleStep(contract);
        if ((step == "batch_product" || step == "affine_product") &&
            contract.getNumOperands() >= 2) {
          auto a = getDims(types[idOf(contract.getOperand(0))]);
          auto b = getDims(types[idOf(contract.getOperand(1))]);
          if (a && b) {
            bool transA = params.integer("transA", 0) != 0;
            bool transB = params.integer("transB", 0) != 0;
            SmallVector<int64_t> outDims;
            if (contractDims(step == "affine_product", *a, *b, transA, transB, outDims))
              changed |= refineDims(idOf(contract.getResult(0)), outDims);
          }
        }
        continue;
      }
    }
    return changed;
  }

  bool forwardReindex(kernel::ReindexOp op) {
    bool changed = false;
    DeviceParameters params(op);
    StringRef step = singleStep(op);
    Value data = op.getOperand(0);
    int64_t dataId = idOf(data);
    auto dataDims = getDims(types[dataId]);

    if (step == "partition") {
      if (!dataDims)
        return false;
      int64_t r = static_cast<int64_t>(dataDims->size());
      int64_t axis = params.integer("axis", 0);
      if (axis < 0)
        axis += r;
      if (axis < 0 || axis >= r)
        return false;
      auto lengths = partitionLengths(op, (*dataDims)[axis]);
      size_t nRes = op.getNumResults();
      for (size_t i = 0; i < nRes; ++i) {
        SmallVector<int64_t> out(*dataDims);
        out[axis] = (lengths && i < lengths->size()) ? (*lengths)[i] : ShapedType::kDynamic;
        changed |= refineDims(idOf(op.getResult(i)), out);
      }
      if (r == 1 && axis == 0 && lengths) {
        int64_t offset = 0;
        syncPartial(static_cast<size_t>(dataId));
        for (size_t i = 0; i < nRes; ++i) {
          int64_t len = (*lengths)[i];
          if (len < 0)
            break;
          Value res = op.getResult(i);
          syncPartial(static_cast<size_t>(idOf(res)));
          for (int64_t j = 0; j < len; ++j) {
            int64_t srcIdx = offset + j;
            if (srcIdx >= 0 && srcIdx < static_cast<int64_t>(partialElems[dataId].size()) &&
                partialElems[dataId][srcIdx])
              changed |= setPartialElem(res, j, *partialElems[dataId][srcIdx],
                                        isCompileConst[dataId]);
          }
          offset += len;
        }
      }
      return changed;
    }

    Value res = op.getResult(0);
    int64_t rid = idOf(res);

    if (step == "permute") {
      if (!dataDims)
        return false;
      int64_t r = static_cast<int64_t>(dataDims->size());
      SmallVector<int64_t> perm;
      if (auto attr = params.list("perm"))
        perm.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
      if (perm.empty()) {
        for (int64_t i = r - 1; i >= 0; --i)
          perm.push_back(i);
      }
      if (static_cast<int64_t>(perm.size()) != r)
        return false;
      SmallVector<int64_t> out(r);
      for (int64_t i = 0; i < r; ++i) {
        if (perm[i] < 0 || perm[i] >= r)
          return false;
        out[i] = (*dataDims)[perm[i]];
      }
      changed |= refineDims(rid, out);
      return changed;
    }

    if (step == "insert_units") {
      if (!dataDims)
        return false;
      auto axes = readConstOrParameterList(op, "axes", 1, index, integers);
      if (!axes)
        return false;
      SmallVector<int64_t> normAxes(*axes);
      int64_t outRank = static_cast<int64_t>(dataDims->size() + normAxes.size());
      if (!normalizeAxes(normAxes, outRank))
        return false;
      SmallVector<bool> isUnit(outRank, false);
      for (int64_t a : normAxes)
        isUnit[a] = true;
      SmallVector<int64_t> out(outRank);
      size_t srcIdx = 0;
      for (int64_t i = 0; i < outRank; ++i)
        out[i] = isUnit[i] ? 1 : (*dataDims)[srcIdx++];
      changed |= refineDims(rid, out);
      if (auto cvals = readConstantIntegers(data, index, integers))
        changed |= setIntegers(rid, *cvals, isCompileConst[dataId]);
      syncPartial(static_cast<size_t>(dataId));
      syncPartial(static_cast<size_t>(rid));
      for (size_t i = 0; i < partialElems[dataId].size() && i < partialElems[rid].size(); ++i) {
        if (partialElems[dataId][i] && !partialElems[rid][i])
          changed |= setPartialElem(res, static_cast<int64_t>(i), *partialElems[dataId][i],
                                    isCompileConst[dataId]);
      }
      return changed;
    }

    if (step == "drop_units") {
      if (!dataDims)
        return false;
      int64_t r = static_cast<int64_t>(dataDims->size());
      DenseI64ArrayAttr axesAttr = params.list("axes");
      Value axesVal = slotOperand(op, 1);
      std::optional<SmallVector<int64_t>> axes;
      if (axesVal)
        axes = readConstantIntegers(axesVal, index, integers);
      else if (axesAttr)
        axes = SmallVector<int64_t>(axesAttr.asArrayRef());

      SmallVector<int64_t> out;
      if (axes && !axes->empty()) {
        SmallVector<int64_t> normAxes(*axes);
        if (!normalizeAxes(normAxes, r))
          return false;
        DenseSet<int64_t> dropSet(normAxes.begin(), normAxes.end());
        for (int64_t i = 0; i < r; ++i) {
          if (!dropSet.contains(i))
            out.push_back((*dataDims)[i]);
        }
      } else if (!axesAttr && !axesVal) {
        if (llvm::any_of(*dataDims, [](int64_t d) { return ShapedType::isDynamic(d); }))
          return false;
        for (int64_t d : *dataDims) {
          if (d != 1)
            out.push_back(d);
        }
      } else if (axes) {
        out.assign(dataDims->begin(), dataDims->end());
      } else {
        return false;
      }
      changed |= refineDims(rid, out);
      if (auto cvals = readConstantIntegers(data, index, integers))
        changed |= setIntegers(rid, *cvals, isCompileConst[dataId]);
      syncPartial(static_cast<size_t>(dataId));
      syncPartial(static_cast<size_t>(rid));
      for (size_t i = 0; i < partialElems[dataId].size() && i < partialElems[rid].size(); ++i) {
        if (partialElems[dataId][i] && !partialElems[rid][i])
          changed |= setPartialElem(res, static_cast<int64_t>(i), *partialElems[dataId][i],
                                    isCompileConst[dataId]);
      }
      return changed;
    }

    if (step == "segment") {
      SmallVector<SmallVector<int64_t>> shapes;
      for (Value opnd : op.getOperands()) {
        auto d = getDims(types[idOf(opnd)]);
        if (!d)
          return false;
        shapes.push_back(std::move(*d));
      }
      if (shapes.empty())
        return false;
      int64_t r = static_cast<int64_t>(shapes[0].size());
      for (const auto &s : shapes) {
        if (static_cast<int64_t>(s.size()) != r)
          return false;
      }
      int64_t axis = params.integer("axis", 0);
      if (axis < 0)
        axis += r;
      if (axis < 0 || axis >= r)
        return false;
      SmallVector<int64_t> out(r, ShapedType::kDynamic);
      for (int64_t a = 0; a < r; ++a) {
        if (a == axis) {
          int64_t sum = 0;
          bool allStatic = true;
          for (const auto &s : shapes) {
            if (ShapedType::isDynamic(s[a])) {
              allStatic = false;
              break;
            }
            sum += s[a];
          }
          if (allStatic)
            out[a] = sum;
        } else {
          for (const auto &s : shapes) {
            if (!ShapedType::isDynamic(s[a])) {
              out[a] = s[a];
              break;
            }
          }
        }
      }
      changed |= refineDims(rid, out);
      if (r == 1 && axis == 0) {
        int64_t offset = 0;
        for (auto [idx, opnd] : llvm::enumerate(op.getOperands())) {
          int64_t oid = idOf(opnd);
          int64_t len = shapes[idx][0];
          if (ShapedType::isDynamic(len))
            break;
          syncPartial(static_cast<size_t>(oid));
          for (int64_t j = 0; j < len && j < static_cast<int64_t>(partialElems[oid].size()); ++j) {
            if (partialElems[oid][j])
              changed |= setPartialElem(res, offset + j, *partialElems[oid][j],
                                        isCompileConst[oid]);
          }
          offset += len;
        }
      }
      return changed;
    }

    if (step == "broadcast") {
      if (!dataDims)
        return false;
      Value shapeVal = slotOperand(op, 1);
      std::optional<SmallVector<int64_t>> targetSpec;
      if (shapeVal)
        targetSpec = readConstantIntegers(shapeVal, index, integers);
      else if (auto shapeAttr = params.list("shape"))
        targetSpec = SmallVector<int64_t>(shapeAttr.asArrayRef());
      if (targetSpec) {
        SmallVector<int64_t> outDims;
        SmallVector<ArrayRef<int64_t>> pair{*dataDims, *targetSpec};
        if (broadcastDims(pair, outDims)) {
          changed |= refineDims(rid, outDims);
          if (auto cvals = readConstantIntegers(data, index, integers)) {
            if (auto vol = staticNonNegVolume(types[rid]); vol && *vol > 0 && *vol <= kMaxFoldElements) {
              SmallVector<int64_t> bvals(*vol);
              for (int64_t f = 0; f < *vol; ++f)
                bvals[f] = (*cvals)[broadcastFlatIndex(f, outDims, *dataDims)];
              bool rhsConst = !shapeVal || isCompileConst[idOf(shapeVal)];
              changed |= setIntegers(rid, bvals, isCompileConst[dataId] && rhsConst);
            }
          }
        }
      } else if (shapeVal) {
        if (auto slots = decompose1D(shapeVal)) {
          int64_t outRank = std::max(dataDims->size(), slots->size());
          SmallVector<int64_t> outDims(outRank, ShapedType::kDynamic);
          for (int64_t i = 0; i < outRank; ++i) {
            int64_t dIdx = i - (outRank - static_cast<int64_t>(dataDims->size()));
            int64_t sIdx = i - (outRank - static_cast<int64_t>(slots->size()));
            int64_t dd = dIdx >= 0 ? (*dataDims)[dIdx] : 1;
            std::optional<int64_t> sd = sIdx >= 0 ? (*slots)[sIdx].constant : std::optional<int64_t>(1);
            if (!ShapedType::isDynamic(dd) && sd) {
              if (dd == *sd)
                outDims[i] = dd;
              else if (dd == 1)
                outDims[i] = *sd;
              else if (*sd == 1)
                outDims[i] = dd;
            }
          }
          changed |= refineDims(rid, outDims);
        }
      }
      return changed;
    }

    if (step == "linear") {
      if (!dataDims)
        return false;
      int64_t allowzero = params.integer("allowzero", 0);
      Value specVal = slotOperand(op, 1);
      std::optional<SmallVector<int64_t>> spec;
      if (specVal)
        spec = readConstantIntegers(specVal, index, integers);
      else if (auto shapeAttr = params.list("shape"))
        spec = SmallVector<int64_t>(shapeAttr.asArrayRef());

      if (spec) {
        if (auto outDims = tryReshapeDims(*dataDims, *spec, allowzero))
          changed |= refineDims(rid, *outDims);
      } else if (specVal) {
        if (auto dataVol = staticPositiveVolume(types[dataId])) {
          if (auto slots = decompose1D(specVal)) {
            int64_t r = static_cast<int64_t>(slots->size());
            if (r > 0) {
              int64_t unknownIdx = -1;
              int unknownCount = 0;
              int64_t prod = 1;
              bool ok = true;
              SmallVector<int64_t> outDims(r, ShapedType::kDynamic);
              for (int64_t i = 0; i < r; ++i) {
                if (auto c = (*slots)[i].constant) {
                  int64_t resolved = *c;
                  if (resolved == 0 && allowzero == 0) {
                    if (i < static_cast<int64_t>(dataDims->size()) &&
                        !ShapedType::isDynamic((*dataDims)[i]))
                      resolved = (*dataDims)[i];
                    else {
                      ok = false;
                      break;
                    }
                  }
                  if (resolved <= 0 || prod > std::numeric_limits<int64_t>::max() / resolved) {
                    ok = false;
                    break;
                  }
                  outDims[i] = resolved;
                  prod *= resolved;
                } else {
                  unknownIdx = i;
                  ++unknownCount;
                }
              }
              if (ok && unknownCount == 1 && prod > 0 && (*dataVol) % prod == 0) {
                outDims[unknownIdx] = (*dataVol) / prod;
                changed |= refineDims(rid, outDims);
              }
            }
          }
        }
      }
      return changed;
    }

    if (step == "strided") {
      if (!dataDims)
        return false;
      int64_t r = static_cast<int64_t>(dataDims->size());
      auto starts = readConstOrParameterList(op, "starts", 1, index, integers);
      auto ends = readConstOrParameterList(op, "ends", 2, index, integers);
      auto axes = readConstOrParameterList(op, "axes", 3, index, integers);
      auto steps = readConstOrParameterList(op, "steps", 4, index, integers);

      SmallVector<int64_t> out(*dataDims);
      if (starts && ends && starts->size() == ends->size()) {
        SmallVector<int64_t> normAxes;
        if (axes) {
          normAxes.assign(axes->begin(), axes->end());
        } else {
          for (size_t i = 0; i < starts->size(); ++i)
            normAxes.push_back(static_cast<int64_t>(i));
        }
        if (!normalizeAxes(normAxes, r) || normAxes.size() != starts->size())
          return false;
        SmallVector<int64_t> stepVals;
        if (steps)
          stepVals.assign(steps->begin(), steps->end());
        else
          stepVals.assign(normAxes.size(), 1);
        if (stepVals.size() != normAxes.size())
          return false;
        for (size_t k = 0; k < normAxes.size(); ++k) {
          int64_t a = normAxes[k];
          if (stepVals[k] == 0)
            return false;
          if (!ShapedType::isDynamic((*dataDims)[a])) {
            auto sliceRes = slice1DAxis((*dataDims)[a], (*starts)[k], (*ends)[k], stepVals[k]);
            if (!sliceRes)
              return false;
            out[a] = std::get<2>(*sliceRes);
          } else {
            out[a] = ShapedType::kDynamic;
          }
        }
        changed |= refineDims(rid, out);

        if (r == 1 && !ShapedType::isDynamic((*dataDims)[0]) && normAxes[0] == 0) {
          if (auto sliceRes = slice1DAxis((*dataDims)[0], (*starts)[0], (*ends)[0], stepVals[0])) {
            auto [first, stepVal, size] = *sliceRes;
            syncPartial(static_cast<size_t>(dataId));
            syncPartial(static_cast<size_t>(rid));
            for (int64_t j = 0; j < size; ++j) {
              int64_t srcIdx = first + j * stepVal;
              if (srcIdx >= 0 && srcIdx < static_cast<int64_t>(partialElems[dataId].size()) &&
                  partialElems[dataId][srcIdx])
                changed |= setPartialElem(res, j, *partialElems[dataId][srcIdx],
                                          isCompileConst[dataId]);
            }
          }
        }
      } else if (axes && normalizeAxes(*axes, r)) {
        // Only the other axes keep their extents.
        for (int64_t a : *axes)
          out[a] = ShapedType::kDynamic;
        changed |= refineDims(rid, out);
      }
      return changed;
    }

    if (step == "border") {
      Value padVal = slotOperand(op, 1);
      if (!dataDims || !padVal)
        return false;
      int64_t r = static_cast<int64_t>(dataDims->size());
      std::optional<SmallVector<int64_t>> axes;
      if (Value axesVal = slotOperand(op, 3))
        axes = readConstantIntegers(axesVal, index, integers);
      else if (auto axesAttr = params.list("axes"))
        axes = SmallVector<int64_t>(axesAttr.asArrayRef());

      SmallVector<int64_t> normAxes;
      if (axes) {
        normAxes.assign(axes->begin(), axes->end());
        if (!normalizeAxes(normAxes, r))
          return false;
      } else {
        for (int64_t i = 0; i < r; ++i)
          normAxes.push_back(i);
      }
      int64_t m = static_cast<int64_t>(normAxes.size());

      SmallVector<int64_t> out(*dataDims);
      DenseSet<int64_t> paddedAxes(normAxes.begin(), normAxes.end());
      if (auto slots = decompose1D(padVal)) {
        if (static_cast<int64_t>(slots->size()) == 2 * m) {
          for (int64_t k = 0; k < m; ++k) {
            int64_t a = normAxes[k];
            auto b = (*slots)[k].constant;
            auto e = (*slots)[m + k].constant;
            if (!ShapedType::isDynamic((*dataDims)[a]) && b && e && *b >= 0 && *e >= 0)
              out[a] = (*dataDims)[a] + *b + *e;
            else
              out[a] = ShapedType::kDynamic;
          }
          changed |= refineDims(rid, out);
          return changed;
        }
      }
      if (axes) {
        for (int64_t a = 0; a < r; ++a) {
          if (paddedAxes.contains(a))
            out[a] = ShapedType::kDynamic;
        }
        changed |= refineDims(rid, out);
      }
      return changed;
    }

    return false;
  }

  bool forwardIndexed(kernel::IndexedOp op) {
    bool changed = false;
    DeviceParameters params(op);
    StringRef step = singleStep(op);
    Value data = slotOperand(op, 0);
    Value indices = slotOperand(op, 1);
    if (!data || !indices)
      return false;
    Value res = op.getResult(0);
    int64_t dataId = idOf(data);
    int64_t idxId = idOf(indices);
    int64_t rid = idOf(res);

    auto dataDims = getDims(types[dataId]);
    auto idxDims = getDims(types[idxId]);
    if (!dataDims || !idxDims)
      return false;

    if (step == "take_elements") {
      changed |= refineDims(rid, *idxDims);
      return changed;
    }

    if (step == "take") {
      int64_t r = static_cast<int64_t>(dataDims->size());
      if (r <= 0)
        return false;
      int64_t axis = params.integer("axis", 0);
      if (axis < 0)
        axis += r;
      if (axis < 0 || axis >= r)
        return false;
      SmallVector<int64_t> out;
      for (int64_t i = 0; i < axis; ++i)
        out.push_back((*dataDims)[i]);
      out.append(idxDims->begin(), idxDims->end());
      for (int64_t i = axis + 1; i < r; ++i)
        out.push_back((*dataDims)[i]);
      changed |= refineDims(rid, out);

      if (r == 1 && !ShapedType::isDynamic((*dataDims)[0]) && idxDims->size() <= 1) {
        if (auto idxVals = readConstantIntegers(indices, index, integers)) {
          syncPartial(static_cast<size_t>(dataId));
          syncPartial(static_cast<size_t>(rid));
          for (size_t j = 0; j < idxVals->size(); ++j) {
            int64_t ix = (*idxVals)[j];
            if (ix < 0)
              ix += (*dataDims)[0];
            if (ix >= 0 && ix < static_cast<int64_t>(partialElems[dataId].size()) &&
                partialElems[dataId][ix])
              changed |= setPartialElem(res, static_cast<int64_t>(j),
                                        *partialElems[dataId][ix],
                                        isCompileConst[dataId] && isCompileConst[idxId]);
          }
        }
      }
    }
    return changed;
  }

  bool setRequired(Value v, ArrayRef<int64_t> dims) {
    int64_t id = idOf(v);
    if (unreachable[id])
      return false;
    auto curTensor = dyn_cast<TensorType>(types[id]);
    if (!curTensor)
      return false;
    if (!llvm::any_of(dims, [](int64_t d) { return !ShapedType::isDynamic(d); }))
      return false;
    if (!required[id]) {
      SmallVector<int64_t> merged(dims.begin(), dims.end());
      if (auto curRanked = dyn_cast<RankedTensorType>(curTensor)) {
        if (curRanked.getRank() != static_cast<int64_t>(dims.size()))
          return false;
        for (int64_t i = 0; i < curRanked.getRank(); ++i) {
          int64_t cd = curRanked.getDimSize(i);
          if (!ShapedType::isDynamic(cd)) {
            if (!ShapedType::isDynamic(merged[i]) && merged[i] != cd)
              return false;
            merged[i] = cd;
          }
        }
      }
      required[id] = RankedTensorType::get(merged, curTensor.getElementType());
      return true;
    }
    if (required[id].getRank() != static_cast<int64_t>(dims.size()))
      return false;
    SmallVector<int64_t> merged(required[id].getShape());
    bool changed = false;
    for (int64_t i = 0; i < required[id].getRank(); ++i) {
      if (ShapedType::isDynamic(merged[i]) && !ShapedType::isDynamic(dims[i])) {
        merged[i] = dims[i];
        changed = true;
      } else if (!ShapedType::isDynamic(merged[i]) && !ShapedType::isDynamic(dims[i]) &&
                 merged[i] != dims[i]) {
        return false;
      }
    }
    if (changed)
      required[id] = RankedTensorType::get(merged, curTensor.getElementType());
    return changed;
  }

  bool zeroVolumeReaches(Value sourceVal, Value targetVal) {
    Value strippedTarget = stripCopy(targetVal);
    if (stripCopy(sourceVal) == strippedTarget)
      return true;
    DenseSet<Value> zeroSet;
    SmallVector<Value> worklist;
    auto pushZero = [&](Value v) {
      if (v && zeroSet.insert(v).second)
        worklist.push_back(v);
    };
    pushZero(sourceVal);

    while (!worklist.empty()) {
      Value cur = worklist.pop_back_val();
      if (cur == targetVal || cur == strippedTarget || stripCopy(cur) == strippedTarget)
        return true;

      for (OpOperand &use : cur.getUses()) {
        Operation *user = use.getOwner();
        if (isInDeadRegion(user))
          continue;

        if (auto yield = dyn_cast<kernel::YieldOp>(user)) {
          if (auto branch = dyn_cast<kernel::BranchOp>(yield->getParentOp())) {
            auto cond = readConstantIntegers(branch->getOperand(0), index, integers);
            if (cond && cond->size() == 1) {
              int taken = (*cond)[0] ? 1 : 0;
              if (yield->getParentRegion() == &branch->getRegion(taken))
                pushZero(branch.getResult(use.getOperandNumber()));
            }
          }
          continue;
        }

        if (auto mapOp = dyn_cast<kernel::MapOp>(user)) {
          auto program = mapOp.getProgram();
          auto projAttr = program ? program.getAs<StringAttr>("projection") : StringAttr();
          StringRef proj = projAttr ? projAttr.getValue() : StringRef();
          if (proj == "value-only" && use.getOperandNumber() != 0)
            continue;
          pushZero(mapOp.getResult());
          continue;
        }

        if (auto gen = dyn_cast<kernel::GenerateOp>(user)) {
          if (singleStep(gen) == "extents" && use.getOperandNumber() == 0) {
            Value extentsRes = gen.getResult(0);
            for (OpOperand &extUse : extentsRes.getUses()) {
              Operation *extUser = extUse.getOwner();
              if (isInDeadRegion(extUser))
                continue;
              if (auto cosOp = dyn_cast<kernel::GenerateOp>(extUser)) {
                if (singleStep(cosOp) == "splat" && extUse.getOperandNumber() == 0)
                  pushZero(cosOp.getResult(0));
              }
            }
          }
          continue;
        }

        if (auto indexed = dyn_cast<kernel::IndexedOp>(user)) {
          StringRef step = singleStep(indexed);
          if ((step == "take_elements" || step == "take") &&
              static_cast<int64_t>(use.getOperandNumber()) == DeviceParameters(indexed).slot(1)) {
            pushZero(indexed.getResult(0));
          }
          continue;
        }

        if (auto reindex = dyn_cast<kernel::ReindexOp>(user)) {
          StringRef step = singleStep(reindex);
          if (step == "permute" || step == "insert_units" || step == "drop_units" ||
              step == "linear" || step == "broadcast" || step == "strided" ||
              step == "partition") {
            if (use.getOperandNumber() == 0) {
              for (Value r : reindex.getResults())
                pushZero(r);
            }
          } else if (step == "segment") {
            bool allZero = llvm::all_of(reindex.getOperands(),
                                        [&](Value opnd) { return zeroSet.contains(opnd); });
            bool nonConcatPositive = false;
            if (!allZero) {
              if (auto curDims = getDims(types[idOf(cur)]); curDims && !curDims->empty()) {
                int64_t rank = static_cast<int64_t>(curDims->size());
                int64_t axis = DeviceParameters(reindex).integer("axis", 0);
                if (axis < 0)
                  axis += rank;
                if (axis >= 0 && axis < rank &&
                    !ShapedType::isDynamic((*curDims)[axis]) && (*curDims)[axis] > 0)
                  nonConcatPositive = true;
              }
            }
            if (allZero || nonConcatPositive)
              pushZero(reindex.getResult(0));
          }
          continue;
        }

        if (auto contract = dyn_cast<kernel::ContractOp>(user)) {
          StringRef step = singleStep(contract);
          if ((step == "batch_product" || step == "affine_product") &&
              use.getOperandNumber() <= 1 && contract.getNumOperands() >= 2) {
            DeviceParameters params(contract);
            bool transA = params.integer("transA", 0) != 0;
            bool transB = params.integer("transB", 0) != 0;
            bool gemm = (step == "affine_product");
            bool kPositive = false;

            if (auto lhsDims = getDims(types[idOf(contract.getOperand(0))])) {
              int64_t lr = static_cast<int64_t>(lhsDims->size());
              if (gemm && lr == 2) {
                int64_t ka = (*lhsDims)[transA ? 0 : 1];
                if (!ShapedType::isDynamic(ka) && ka > 0)
                  kPositive = true;
              } else if (!gemm && lr >= 1) {
                int64_t ka = (*lhsDims)[lr - 1];
                if (!ShapedType::isDynamic(ka) && ka > 0)
                  kPositive = true;
              }
            }
            if (!kPositive) {
              if (auto rhsDims = getDims(types[idOf(contract.getOperand(1))])) {
                int64_t rr = static_cast<int64_t>(rhsDims->size());
                if (gemm && rr == 2) {
                  int64_t kb = (*rhsDims)[transB ? 1 : 0];
                  if (!ShapedType::isDynamic(kb) && kb > 0)
                    kPositive = true;
                } else if (!gemm && rr >= 1) {
                  int64_t kb = (rr == 1) ? (*rhsDims)[0] : (*rhsDims)[rr - 2];
                  if (!ShapedType::isDynamic(kb) && kb > 0)
                    kPositive = true;
                }
              }
            }

            if (kPositive)
              pushZero(contract.getResult(0));
          }
          continue;
        }
      }
    }
    return zeroSet.contains(targetVal) || zeroSet.contains(strippedTarget);
  }

  void buildRootSlotToShapeOps() {
    rootSlotToShapeOps.clear();
    for (Operation *op : unconditionalOps) {
      if (auto gen = dyn_cast<kernel::GenerateOp>(op)) {
        if (singleStep(gen) == "splat") {
          if (Value shapeOp = slotOperand(gen, 0)) {
            if (auto slots = decompose1D(shapeOp)) {
              for (const auto &s : *slots) {
                if (!s.aliases.empty())
                  rootSlotToShapeOps[s.aliases.front()].push_back(op);
              }
            }
          }
        }
      } else if (auto reindex = dyn_cast<kernel::ReindexOp>(op)) {
        if (singleStep(reindex) == "broadcast") {
          if (Value shapeOp = slotOperand(reindex, 1)) {
            if (auto slots = decompose1D(shapeOp)) {
              for (const auto &s : *slots) {
                if (!s.aliases.empty())
                  rootSlotToShapeOps[s.aliases.front()].push_back(op);
              }
            }
          }
        }
      }
    }
  }

  bool forceSlots(ArrayRef<ShapeSlot> slots, ArrayRef<int64_t> targetVals) {
    bool changed = false;
    if (slots.size() != targetVals.size())
      return false;

    for (size_t k = 0; k < slots.size(); ++k) {
      int64_t tv = targetVals[k];
      for (auto [vec, offset] : slots[k].aliases) {
        if (Operation *def = vec.getDefiningOp()) {
          if (!unconditionalOps.contains(def))
            continue;
        }
        changed |= setPartialElem(vec, offset, tv, false);
      }
    }

    for (size_t k = 0; k < slots.size(); ++k) {
      if (slots[k].aliases.empty())
        continue;
      auto root = slots[k].aliases.front();
      if (guardedRootSlots.count(root.first) &&
          llvm::is_contained(guardedRootSlots[root.first], root))
        continue;

      Value guardCandidate;
      for (auto [vec, offset] : slots[k].aliases) {
        int64_t vid = idOf(vec);
        if (isCompileConst[vid])
          continue;
        if (Operation *def = vec.getDefiningOp()) {
          if (!unconditionalOps.contains(def))
            continue;
        }
        syncPartial(static_cast<size_t>(vid));
        if (integers[vid]) {
          guardCandidate = vec;
          break;
        }
      }
      if (!guardCandidate)
        continue;

      int64_t gid = idOf(guardCandidate);
      if (!isCompileConst[gid]) {
        if (!checkGuard[gid]) {
          checkGuard[gid] = true;
          changed = true;
        }
        if (auto guardSlots = decompose1D(guardCandidate)) {
          for (const auto &gs : *guardSlots) {
            if (!gs.aliases.empty())
              guardedRootSlots[gs.aliases.front().first].push_back(gs.aliases.front());
          }
        }
      }
    }

    return changed;
  }

  bool matchPattern1(kernel::ReindexOp reshape) {
    Value shapeOp = slotOperand(reshape, 1);
    if (!shapeOp)
      return false;
    Value res = reshape.getResult(0);
    auto req = required[idOf(res)];
    if (!req)
      return false;

    auto slots = decompose1D(shapeOp);
    if (!slots || static_cast<int64_t>(slots->size()) != req.getRank())
      return false;

    for (int64_t j = 0; j < req.getRank(); ++j) {
      bool reqPos = !ShapedType::isDynamic(req.getDimSize(j)) && req.getDimSize(j) > 0;
      bool constPos = (*slots)[j].constant && *(*slots)[j].constant > 0;
      if (!reqPos && !constPos)
        return false;
    }

    SmallVector<ShapeSlot> toForce;
    SmallVector<int64_t> targetVals;
    Value reshapeData = reshape.getOperand(0);

    for (int64_t i = 0; i < req.getRank(); ++i) {
      if ((*slots)[i].constant || ShapedType::isDynamic(req.getDimSize(i)) ||
          req.getDimSize(i) <= 0 || (*slots)[i].aliases.empty())
        continue;
      auto root = (*slots)[i].aliases.front();
      auto it = rootSlotToShapeOps.find(root);
      if (it == rootSlotToShapeOps.end())
        continue;
      bool provenPositiveViaZeroVol = false;
      for (Operation *shapeUser : it->second) {
        if (zeroVolumeReaches(shapeUser->getResult(0), reshapeData)) {
          provenPositiveViaZeroVol = true;
          break;
        }
      }
      if (provenPositiveViaZeroVol) {
        toForce.push_back((*slots)[i]);
        targetVals.push_back(req.getDimSize(i));
      }
    }

    return !toForce.empty() && forceSlots(toForce, targetVals);
  }

  bool matchPattern2(kernel::ReindexOp sliced) {
    Value starts = slotOperand(sliced, 1);
    Value ends = slotOperand(sliced, 2);
    if (!starts || !ends)
      return false;
    Value sliceRes = sliced.getResult(0);
    auto req = required[idOf(sliceRes)];
    if (!req)
      return false;
    int64_t r = req.getRank();

    auto paddedOp = dyn_cast_or_null<kernel::ReindexOp>(
        stripCopy(sliced.getOperand(0)).getDefiningOp());
    if (!paddedOp || singleStep(paddedOp) != "border" ||
        !unconditionalOps.contains(paddedOp))
      return false;
    auto padInType = dyn_cast<RankedTensorType>(types[idOf(paddedOp.getOperand(0))]);
    if (!padInType || padInType.getRank() != r)
      return false;

    auto axes = readConstOrParameterList(sliced, "axes", 3, index, integers);
    SmallVector<int64_t> sliceAxes;
    if (axes) {
      sliceAxes.assign(axes->begin(), axes->end());
    } else {
      for (int64_t i = 0; i < r; ++i)
        sliceAxes.push_back(i);
    }
    if (!normalizeAxes(sliceAxes, r))
      return false;

    auto steps = readConstOrParameterList(sliced, "steps", 4, index, integers);
    if (steps) {
      if (steps->size() != sliceAxes.size() ||
          !llvm::all_of(*steps, [](int64_t s) { return s == 1; }))
        return false;
    }

    for (int64_t a : sliceAxes) {
      if (ShapedType::isDynamic(req.getDimSize(a)) || req.getDimSize(a) <= 0 ||
          ShapedType::isDynamic(padInType.getDimSize(a)) || padInType.getDimSize(a) <= 0)
        return false;
    }

    auto endsMap = dyn_cast_or_null<kernel::MapOp>(stripCopy(ends).getDefiningOp());
    if (!endsMap || singleStep(endsMap) != "add" || endsMap.getNumOperands() != 2)
      return false;
    Value shapeReq;
    if (stripCopy(endsMap.getOperand(0)) == stripCopy(starts))
      shapeReq = endsMap.getOperand(1);
    else if (stripCopy(endsMap.getOperand(1)) == stripCopy(starts))
      shapeReq = endsMap.getOperand(0);
    else
      return false;

    auto startsMap = dyn_cast_or_null<kernel::MapOp>(stripCopy(starts).getDefiningOp());
    if (!startsMap || singleStep(startsMap) != "div" || startsMap.getNumOperands() != 2)
      return false;
    auto twos = readConstantIntegers(startsMap.getOperand(1), index, integers);
    if (!twos || twos->empty() || !llvm::all_of(*twos, [](int64_t v) { return v == 2; }))
      return false;

    auto diffMap = dyn_cast_or_null<kernel::MapOp>(
        stripCopy(startsMap.getOperand(0)).getDefiningOp());
    if (!diffMap || singleStep(diffMap) != "sub" || diffMap.getNumOperands() != 2)
      return false;
    if (stripCopy(diffMap.getOperand(1)) != stripCopy(shapeReq))
      return false;

    Value paddedSub = stripCopy(diffMap.getOperand(0));
    Value extentsVal = paddedSub;
    SmallVector<int64_t> selectedAxes;
    if (auto indexed = dyn_cast_or_null<kernel::IndexedOp>(paddedSub.getDefiningOp())) {
      DeviceParameters idxParams(indexed);
      StringRef idxStep = singleStep(indexed);
      Value idxData = slotOperand(indexed, 0);
      Value idxOp = slotOperand(indexed, 1);
      if ((idxStep == "take" || idxStep == "take_elements") &&
          idxParams.integer("axis", 0) == 0 && idxData && idxOp) {
        auto idxVals = readConstantIntegers(idxOp, index, integers);
        if (!idxVals)
          return false;
        selectedAxes.assign(idxVals->begin(), idxVals->end());
        if (!normalizeAxes(selectedAxes, r))
          return false;
        extentsVal = stripCopy(idxData);
      } else {
        return false;
      }
    } else if (auto subSlice = dyn_cast_or_null<kernel::ReindexOp>(paddedSub.getDefiningOp())) {
      if (singleStep(subSlice) == "strided") {
        auto s = readConstOrParameterList(subSlice, "starts", 1, index, integers);
        auto e = readConstOrParameterList(subSlice, "ends", 2, index, integers);
        auto st = readConstOrParameterList(subSlice, "steps", 4, index, integers);
        if (!s || !e || s->size() != 1 || e->size() != 1)
          return false;
        int64_t stepVal = (st && !st->empty()) ? (*st)[0] : 1;
        if (stepVal == 0)
          return false;
        auto sliceRes2 = slice1DAxis(r, (*s)[0], (*e)[0], stepVal);
        if (!sliceRes2)
          return false;
        auto [first, stVal, size] = *sliceRes2;
        for (int64_t k = 0; k < size; ++k)
          selectedAxes.push_back(first + k * stVal);
        extentsVal = stripCopy(subSlice.getOperand(0));
      }
    }

    auto extentsOp = dyn_cast_or_null<kernel::GenerateOp>(extentsVal.getDefiningOp());
    if (!extentsOp || singleStep(extentsOp) != "extents")
      return false;
    if (stripCopy(extentsOp.getOperand(0)) != paddedOp.getResult(0))
      return false;
    DeviceParameters extParams(extentsOp);
    if (selectedAxes.empty()) {
      int64_t start = extParams.integer("start", 0);
      int64_t end = extParams.integer("end", r);
      if (start < 0)
        start += r;
      if (end < 0)
        end += r;
      for (int64_t a = start; a < end; ++a)
        selectedAxes.push_back(a);
    }
    if (selectedAxes != sliceAxes)
      return false;

    auto reqSlots = decompose1D(shapeReq);
    if (!reqSlots || reqSlots->size() != sliceAxes.size())
      return false;

    SmallVector<ShapeSlot> toForce;
    SmallVector<int64_t> targetVals;
    for (auto [idx, axis] : llvm::enumerate(sliceAxes)) {
      if ((*reqSlots)[idx].constant)
        continue;
      toForce.push_back((*reqSlots)[idx]);
      targetVals.push_back(req.getDimSize(axis));
    }
    return !toForce.empty() && forceSlots(toForce, targetVals);
  }

  bool backwardAndPatterns() {
    bool changed = false;

    for (size_t id = 0; id < types.size(); ++id) {
      if (unreachable[id])
        continue;
      if (auto ranked = dyn_cast<RankedTensorType>(types[id])) {
        if (llvm::any_of(ranked.getShape(), [](int64_t d) { return !ShapedType::isDynamic(d); }))
          changed |= setRequired(index.values[id], ranked.getShape());
      }
    }

    for (int iter = 0; iter < kMaxForwardIterations; ++iter) {
      bool bwdStep = false;
      for (auto it = index.operations.rbegin(); it != index.operations.rend(); ++it) {
        Operation *op = *it;
        if (isInDeadRegion(op))
          continue;

        if (auto branch = dyn_cast<kernel::BranchOp>(op)) {
          auto cond = readConstantIntegers(branch->getOperand(0), index, integers);
          if (cond && cond->size() == 1) {
            int taken = (*cond)[0] ? 1 : 0;
            Operation *yield = branch->getRegion(taken).front().getTerminator();
            for (auto [res, yval] : llvm::zip(branch.getResults(), yield->getOperands())) {
              if (auto req = required[idOf(res)])
                bwdStep |= setRequired(yval, req.getShape());
            }
          }
          continue;
        }

        if (auto mapOp = dyn_cast<kernel::MapOp>(op)) {
          auto req = required[idOf(mapOp.getResult())];
          if (!req)
            continue;
          auto program = mapOp.getProgram();
          auto projAttr = program ? program.getAs<StringAttr>("projection") : StringAttr();
          StringRef proj = projAttr ? projAttr.getValue() : StringRef();
          if ((proj == "value-only" && mapOp.getNumOperands() >= 1) ||
              mapOp.getNumOperands() == 1) {
            bwdStep |= setRequired(mapOp.getOperand(0), req.getShape());
          } else if (proj != "axis") {
            int64_t rr = req.getRank();
            for (size_t i = 0; i < mapOp.getNumOperands(); ++i) {
              Value opnd = mapOp.getOperand(i);
              auto t = dyn_cast<RankedTensorType>(types[idOf(opnd)]);
              if (!t || t.getRank() != rr)
                continue;
              SmallVector<int64_t> cand(rr, ShapedType::kDynamic);
              for (int64_t a = 0; a < rr; ++a) {
                if (ShapedType::isDynamic(req.getDimSize(a)))
                  continue;
                bool othersUnit = true;
                for (size_t j = 0; j < mapOp.getNumOperands(); ++j) {
                  if (i == j)
                    continue;
                  auto ot = dyn_cast<RankedTensorType>(types[idOf(mapOp.getOperand(j))]);
                  if (!ot) {
                    othersUnit = false;
                    break;
                  }
                  int64_t oAxis = a - (rr - ot.getRank());
                  int64_t od = oAxis >= 0 ? ot.getDimSize(oAxis) : 1;
                  if (ShapedType::isDynamic(od) || (od != 1 && req.getDimSize(a) != 1))
                    othersUnit = false;
                }
                if (othersUnit)
                  cand[a] = req.getDimSize(a);
              }
              bwdStep |= setRequired(opnd, cand);
            }
          }
          continue;
        }

        if (auto reindex = dyn_cast<kernel::ReindexOp>(op)) {
          if (reindex.getNumResults() != 1)
            continue;
          auto req = required[idOf(reindex.getResult(0))];
          if (!req)
            continue;
          DeviceParameters params(reindex);
          StringRef step = singleStep(reindex);
          Value data = reindex.getOperand(0);
          if (step == "permute") {
            SmallVector<int64_t> perm;
            if (auto attr = params.list("perm"))
              perm.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
            int64_t r = req.getRank();
            if (perm.empty()) {
              for (int64_t i = r - 1; i >= 0; --i)
                perm.push_back(i);
            }
            if (static_cast<int64_t>(perm.size()) == r) {
              SmallVector<int64_t> inDims(r, ShapedType::kDynamic);
              bool ok = true;
              for (int64_t i = 0; i < r; ++i) {
                if (perm[i] < 0 || perm[i] >= r) {
                  ok = false;
                  break;
                }
                inDims[perm[i]] = req.getDimSize(i);
              }
              if (ok)
                bwdStep |= setRequired(data, inDims);
            }
          } else if (step == "drop_units") {
            auto axes = readConstOrParameterList(reindex, "axes", 1, index, integers);
            if (axes && !axes->empty()) {
              int64_t inRank = req.getRank() + static_cast<int64_t>(axes->size());
              SmallVector<int64_t> norm(*axes);
              if (normalizeAxes(norm, inRank)) {
                DenseSet<int64_t> dropSet(norm.begin(), norm.end());
                SmallVector<int64_t> inDims(inRank);
                size_t k = 0;
                bool ok = true;
                for (int64_t a = 0; a < inRank; ++a) {
                  if (dropSet.contains(a))
                    inDims[a] = 1;
                  else if (k < static_cast<size_t>(req.getRank()))
                    inDims[a] = req.getDimSize(k++);
                  else
                    ok = false;
                }
                if (ok && k == static_cast<size_t>(req.getRank()))
                  bwdStep |= setRequired(data, inDims);
              }
            }
          } else if (step == "insert_units") {
            auto axes = readConstOrParameterList(reindex, "axes", 1, index, integers);
            if (axes && !axes->empty()) {
              SmallVector<int64_t> norm(*axes);
              if (normalizeAxes(norm, req.getRank())) {
                DenseSet<int64_t> insSet(norm.begin(), norm.end());
                SmallVector<int64_t> inDims;
                bool ok = true;
                for (int64_t a = 0; a < req.getRank(); ++a) {
                  if (insSet.contains(a)) {
                    if (!ShapedType::isDynamic(req.getDimSize(a)) && req.getDimSize(a) != 1)
                      ok = false;
                  } else {
                    inDims.push_back(req.getDimSize(a));
                  }
                }
                if (ok)
                  bwdStep |= setRequired(data, inDims);
              }
            }
          } else if (step == "strided") {
            auto axes = readConstOrParameterList(reindex, "axes", 3, index, integers);
            SmallVector<int64_t> normAxes;
            if (axes) {
              normAxes.assign(axes->begin(), axes->end());
            } else {
              std::optional<int64_t> numAxes;
              if (Value startsVal = slotOperand(reindex, 1)) {
                if (auto st = dyn_cast<RankedTensorType>(types[idOf(startsVal)]);
                    st && st.getRank() == 1 && !ShapedType::isDynamic(st.getDimSize(0)))
                  numAxes = st.getDimSize(0);
              } else if (auto stAttr = params.list("starts")) {
                numAxes = stAttr.size();
              }
              if (numAxes) {
                for (int64_t a = 0; a < *numAxes; ++a)
                  normAxes.push_back(a);
              }
            }
            if (!normAxes.empty() && normalizeAxes(normAxes, req.getRank())) {
              DenseSet<int64_t> slicedSet(normAxes.begin(), normAxes.end());
              SmallVector<int64_t> inDims(req.getShape().begin(), req.getShape().end());
              for (int64_t a : slicedSet)
                inDims[a] = ShapedType::kDynamic;
              bwdStep |= setRequired(data, inDims);
            }
          }
          continue;
        }
      }
      changed |= bwdStep;
      if (!bwdStep)
        break;
    }

    buildRootSlotToShapeOps();

    for (Operation *op : index.operations) {
      if (!unconditionalOps.contains(op))
        continue;
      if (auto reindex = dyn_cast<kernel::ReindexOp>(op)) {
        StringRef step = singleStep(reindex);
        if (step == "linear")
          changed |= matchPattern1(reindex);
        else if (step == "strided")
          changed |= matchPattern2(reindex);
      }
    }

    return changed;
  }
};

} // namespace

void resolveGuardedShapes(ModuleOp source, const GraphIndex &index,
                          MutableArrayRef<Type> types,
                          MutableArrayRef<DenseI64ArrayAttr> integers,
                          MutableArrayRef<bool> unreachable,
                          MutableArrayRef<bool> checkGuard) {
  GuardedShapeSolver solver(source, index, types, integers, unreachable, checkGuard);
  solver.solve();
}

} // namespace tspc::ir
