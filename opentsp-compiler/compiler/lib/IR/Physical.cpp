#include "tspc/IR/ElementStorage.h"
#include "DeviceBlock.h"
#include "Windows.h"
#include "tspc/Source/SourceOps.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Part/PartDialect.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Tile/TileDialect.h"
#include "tspc/Tile/TileOps.h"
#include "llvm/ADT/ScopeExit.h"
#include "DeviceMap.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "tspc/IR/Distribution.h"
#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Schedule.h"
#include "tspc/IR/Physical.h"
#include "tspc/Sched/Machine.h"
#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/MemoryBufferRef.h"
#include <array>
#include <sys/resource.h>
#include <unistd.h>
#include <limits>
#include <map>
#include <numeric>

using namespace mlir;

namespace tspc::ir {
namespace {
struct VectorValue {
  VectorType type;
  int64_t first = 0, count = 0, parts = 1;
  bool encoded = false;
  int64_t lengthFirst = -1, lengthCount = 0;
};

// Conversions at this boundary preserve ascending logical element order.
// Padding is outside the observable domain even for a public bypass.
struct TileLayout {
  SmallVector<VectorValue> values;
  SmallVector<Window> windows;
  SmallVector<Attribute> inputs, outputs, axes, inputAxes, inputStrings, outputStrings, state, inputTree, outputTree;
  SmallVector<Type> argTypes, resultTypes;
  bool splitABI = false;
  bool checkIndex = false, checkShape = false;
  int64_t sequenceCapacity = -1;
  int64_t elementCapacity = -1;
  int64_t stringCapacity = -1;
  bool approximateF32Matmul = false;
  bool checkCapacity = false;
  int64_t randomSeedArg = -1;
  bool distributed = false;
  SmallVector<int64_t> ranks;
  SmallVector<int64_t> physBinding;
  int64_t numChips = 1;
  std::string timing = "coupled";
  SmallVector<int64_t> outputChips;
  SmallVector<std::pair<int64_t, int64_t>> pins;
  bool hasStatus() const { return checkIndex || checkShape || checkCapacity; }
  bool hasRandomSeed() const { return randomSeedArg >= 0; }

  LogicalResult add(int64_t id, DeviceShape shape, int64_t lanes, ModuleOp source, int64_t strCap = -1) {
    Type elem = shape.type;
    int64_t size = shape.capacity;
    if (auto tensor = dyn_cast<TensorType>(elem))
      elem = tensor.getElementType();
    else if (auto vec = dyn_cast<VectorType>(elem))
      elem = vec.getElementType();
    if (auto q = dyn_cast<quant::QuantizedType>(elem))
      elem = q.getStorageType();
    if (isa<source::StringType>(elem)) {
      if (strCap < 1)
        return source.emitError("missing string byte capacity");
      if (size > 0 && strCap > std::numeric_limits<int64_t>::max() / size)
        return source.emitError("string tile storage overflow");
      int64_t totalBytes = size * strCap;
      int64_t byteVecs = totalBytes / lanes + (totalBytes % lanes != 0);
      int64_t lenVecs = size / lanes + (size % lanes != 0);
      int64_t maxWin = std::numeric_limits<int>::max();
      if (byteVecs > maxWin - int64_t(windows.size()) || lenVecs > maxWin - int64_t(windows.size()) - byteVecs)
        return source.emitError("tile count requires a segmented program");
      auto vector = VectorType::get({lanes}, IntegerType::get(source.getContext(), 32));
      int64_t byteFirst = windows.size();
      int64_t lenFirst = byteFirst + byteVecs;
      values[id] = {vector, byteFirst, byteVecs, 1, /*encoded=*/true, lenFirst, lenVecs};
      for (int64_t i = 0; i < byteVecs; ++i)
        windows.push_back({id, i * lanes, std::min(totalBytes - i * lanes, lanes)});
      for (int64_t i = 0; i < lenVecs; ++i)
        windows.push_back({id, i * lanes, std::min(size - i * lanes, lanes)});
      return success();
    }
    if (isa<NoneType, TupleType>(elem)) {
      values[id] = {VectorType::get({lanes}, IntegerType::get(source.getContext(), 32)),
                    int64_t(windows.size()), 0, 1, false};
      return success();
    }
    bool encoded = encodedElement(elem);
    int64_t parts = elem.isInteger(64) || elem.isF64() ? 2 : 1;
    if (encoded)
      elem = IntegerType::get(source.getContext(), 32);
    if (!elem.isF32() && !elem.isF16() && !elem.isSignlessInteger(32))
      return source.emitError("no vector encoding for ") << elem;
    auto vector = VectorType::get({lanes}, elem);
    int64_t count = size / lanes + (size % lanes != 0);
    if (count > std::numeric_limits<int>::max() - int64_t(windows.size()))
      return source.emitError("tile count requires a segmented program");
    values[id] = {vector, int64_t(windows.size()), count, parts, encoded};
    for (int64_t i = 0; i < count; ++i)
      windows.push_back({id, i * lanes, std::min(size - i * lanes, lanes)});
    return success();
  }

  void bind(Builder &b, int64_t ordinal, int64_t id, bool isInput) {
    auto &val = values[id];
    if (val.lengthFirst >= 0) {
      for (int64_t i = 0; i < val.count; ++i) {
        (isInput ? argTypes : resultTypes).push_back(val.type);
        (isInput ? inputs : outputs).push_back(b.getDenseI64ArrayAttr({ordinal, val.first + i, 0}));
      }
      for (int64_t i = 0; i < val.lengthCount; ++i) {
        (isInput ? argTypes : resultTypes).push_back(val.type);
        (isInput ? inputs : outputs).push_back(b.getDenseI64ArrayAttr({ordinal, val.lengthFirst + i, 1}));
      }
      return;
    }
    for (int64_t i = 0; i < val.count; ++i) {
      for (int64_t word = 0; word < val.parts; ++word) {
        (isInput ? argTypes : resultTypes).push_back(val.type);
        (isInput ? inputs : outputs).push_back(splitABI ? b.getDenseI64ArrayAttr({ordinal, val.first + i, word})
                                                      : b.getDenseI64ArrayAttr({ordinal, val.first + i}));
      }
    }
  }

  DictionaryAttr encode(Builder &b, int64_t revision, int64_t rank, DictionaryAttr signature) const {
    SmallVector<Attribute> layout;
    for (Window w : windows)
      layout.push_back(b.getDenseI64ArrayAttr({w.logicalValue, w.offset, w.validLanes}));
    NamedAttrList attrs({
        b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
        b.getNamedAttr("rank", b.getI64IntegerAttr(rank)),
        b.getNamedAttr("logical", signature),
        b.getNamedAttr("lanes", b.getI64IntegerAttr(sched::machine().vlanes)),
        b.getNamedAttr("inputs", b.getArrayAttr(inputs)),
        b.getNamedAttr("outputs", b.getArrayAttr(outputs)),
        b.getNamedAttr("windows", b.getArrayAttr(layout))});
    if (!inputTree.empty())
      attrs.set("input_tree", b.getArrayAttr(inputTree));
    if (!outputTree.empty())
      attrs.set("output_tree", b.getArrayAttr(outputTree));
    if (!state.empty())
      attrs.set("state", b.getArrayAttr(state));
    if (!inputAxes.empty())
      attrs.set("input_axes", b.getArrayAttr(inputAxes));
    if (!axes.empty())
      attrs.set("axes", b.getArrayAttr(axes));
    if (!inputStrings.empty())
      attrs.set("input_strings", b.getArrayAttr(inputStrings));
    if (!outputStrings.empty())
      attrs.set("output_strings", b.getArrayAttr(outputStrings));
    if (sequenceCapacity >= 0)
      attrs.set("sequence_capacity", b.getI64IntegerAttr(sequenceCapacity));
    if (elementCapacity >= 0)
      attrs.set("element_capacity", b.getI64IntegerAttr(elementCapacity));
    if (stringCapacity >= 0)
      attrs.set("string_capacity", b.getI64IntegerAttr(stringCapacity));
    if (approximateF32Matmul)
      attrs.set("approximate_f32_matmul", b.getBoolAttr(true));
    if (checkCapacity)
      attrs.set("check_capacity", b.getBoolAttr(true));
    if (hasStatus()) {
      attrs.set("status", b.getI64IntegerAttr(resultTypes.size() - 1));
      attrs.set("check_index", b.getBoolAttr(checkIndex));
      attrs.set("check_shape", b.getBoolAttr(checkShape));
    }
    if (hasRandomSeed())
      attrs.set("random_seed", b.getI64IntegerAttr(randomSeedArg));
    if (distributed) {
      attrs.set("ranks", b.getDenseI64ArrayAttr(ranks));
      attrs.set("binding", b.getDenseI64ArrayAttr(physBinding));
      attrs.set("num_chips", b.getI64IntegerAttr(numChips));
      attrs.set("timing", b.getStringAttr(timing));
      attrs.set("output_chips", b.getDenseI64ArrayAttr(outputChips));
      if (!pins.empty()) {
        SmallVector<Attribute> pinAttrs;
        for (auto [opIdx, ch] : pins)
          pinAttrs.push_back(b.getDenseI64ArrayAttr({opIdx, ch}));
        attrs.set("pins", b.getArrayAttr(pinAttrs));
      }
    }
    return b.getDictionaryAttr(attrs);
  }
};

ArrayAttr expandPorts(Builder &b, ArrayAttr logical, ArrayRef<Attribute> mapping, ArrayRef<Type> types,
                      bool status = false, int64_t tokenOrdinal = -1) {
  SmallVector<Attribute> ports;
  for (auto [i, binding] : llvm::enumerate(mapping)) {
    auto slot = cast<DenseI64ArrayAttr>(binding)[0];
    auto role = cast<DictionaryAttr>(logical[slot]).get("role");
    ports.push_back(b.getDictionaryAttr({b.getNamedAttr("ordinal", b.getI64IntegerAttr(i)),
                                        b.getNamedAttr("type", TypeAttr::get(types[i])),
                                        b.getNamedAttr("role", role)}));
  }
  for (size_t i = mapping.size(); i < types.size(); ++i) {
    StringRef role = status && i + 1 == types.size() ? "condition"
                     : int64_t(i) == tokenOrdinal    ? "token"
                                                     : "shape";
    ports.push_back(b.getDictionaryAttr({b.getNamedAttr("ordinal", b.getI64IntegerAttr(i)),
                                        b.getNamedAttr("type", TypeAttr::get(types[i])),
                                        b.getNamedAttr("role", b.getStringAttr(role))}));
  }
  return b.getArrayAttr(ports);
}

// True if no operation reads the elements of a value, only its extents.
static bool onlyMeasured(Value root) {
  SmallVector<Value> work{root};
  llvm::SmallDenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (Operation *user : v.getUsers()) {
      if (auto map = dyn_cast<kernel::SequenceMapOp>(user)) {
        for (Region &body : map->getRegions())
          for (Value arg : body.getArguments())
            work.push_back(arg);
        continue;
      }
      auto generate = dyn_cast<kernel::GenerateOp>(user);
      auto steps = generate ? generate.getProgram().getAs<ArrayAttr>("steps") : ArrayAttr();
      if (!steps || !llvm::all_of(steps.getAsRange<DictionaryAttr>(), [](DictionaryAttr step) {
            auto code = step.getAs<StringAttr>("opcode");
            return code && (code.getValue() == "extents" || code.getValue() == "element_count");
          }))
        return false;
    }
  }
  return true;
}

struct SameOperation : DenseMapInfo<Operation *> {
  static unsigned getHashValue(const Operation *op) {
    return OperationEquivalence::computeHash(const_cast<Operation *>(op), OperationEquivalence::directHashValue,
                                             OperationEquivalence::ignoreHashValue,
                                             OperationEquivalence::IgnoreLocations);
  }
  static bool isEqual(const Operation *x, const Operation *y) {
    return x == y || OperationEquivalence::isEquivalentTo(const_cast<Operation *>(x), const_cast<Operation *>(y),
                                                          OperationEquivalence::IgnoreLocations);
  }
};

/// The emitters create each constant and each address mask where they need it. Compute equal vectors once, except where
/// more vectors would then wait for a use than at any time before, and than an eighth of the SRAM for values holds: a
/// program that fits must still fit. An operation in `own` stays as it is.
void reuseValues(Block &body, const DenseSet<Operation *> &own) {
  DenseMap<Operation *, int64_t> index, last;
  for (Operation &op : body)
    index.try_emplace(&op, int64_t(index.size()));
  auto lastUse = [&](Operation *op, Operation *without) {
    int64_t end = index.lookup(op);
    for (Operation *user : op->getUsers())
      if (user != without)
        end = std::max(end, index.lookup(body.findAncestorOpInBlock(*user)));
    return end;
  };
  // The vectors that wait for a use after each operation. Constants and arguments do not count.
  std::vector<int64_t> waiting(index.size() + 1);
  auto change = [&](int64_t from, int64_t to, int64_t by) {
    for (int64_t i = from; i < to; ++i)
      waiting[size_t(i)] += by;
  };
  for (Operation &op : body) {
    int64_t end = last[&op] = lastUse(&op, nullptr);
    if (isa<arith::ConstantOp>(op))
      continue;
    ++waiting[size_t(index.lookup(&op))];
    --waiting[size_t(end)];
  }
  std::partial_sum(waiting.begin(), waiting.end(), waiting.begin());
  const auto &g = sched::geometry();
  const int64_t room = 2 * int64_t(g.MapQuad) * (g.TextBase - g.ValueBase) / 8;
  const int64_t most = std::max(room, *std::max_element(waiting.begin(), waiting.end()));

  DenseSet<Operation *, SameOperation> known;
  for (Operation &op : llvm::make_early_inc_range(body)) {
    if (!isPure(&op) || op.getNumRegions() || !op.getNumResults() || own.contains(&op))
      continue;
    auto [first, added] = known.insert(&op);
    if (added)
      continue;
    Operation *kept = *first;
    const int64_t from = last.lookup(kept), here = index.lookup(&op), end = last.lookup(&op);
    if (!isa<arith::ConstantOp>(op)) {
      // Without this operation its operands may wait less.
      SmallVector<std::pair<Operation *, int64_t>> shorter;
      for (Value operand : op.getOperands())
        if (Operation *def = operand.getDefiningOp(); def && !isa<arith::ConstantOp>(def) && last.lookup(def) == here)
          if (llvm::none_of(shorter, [&](auto &entry) { return entry.first == def; }))
            shorter.push_back({def, lastUse(def, &op)});
      for (auto [def, use] : shorter)
        change(use, here, -1);
      if (std::any_of(waiting.begin() + std::min(from, here), waiting.begin() + here,
                      [&](int64_t count) { return count >= most; })) {
        for (auto [def, use] : shorter)
          change(use, here, 1);
        known.erase(first);
        known.insert(&op);
        continue;
      }
      for (auto [def, use] : shorter)
        last[def] = use;
      change(from, here, 1);
      change(here, std::min(from, end), -1);
    }
    last[kept] = std::max(from, end);
    op.replaceAllUsesWith(kept);
    op.erase();
  }
  // A constant costs no instruction, but it occupies SRAM up to its last use, also between images. A use more than
  // `Near` operations after the previous one gets its own copy. On `mini`, larger distances made programs slower.
  constexpr int64_t Near = 32;
  struct Copy {
    Operation *op;
    int64_t used;
  };
  DenseMap<Operation *, Copy> copies;
  int64_t position = 0;
  for (Operation &op : llvm::make_early_inc_range(body)) {
    if (isa<arith::ConstantOp>(op))
      continue;
    ++position;
    for (OpOperand &operand : op.getOpOperands()) {
      Operation *constant = operand.get().getDefiningOp<arith::ConstantOp>();
      if (!constant)
        continue;
      auto [it, first] = copies.try_emplace(constant, Copy{constant, position});
      if (!first && position - it->second.used > Near) {
        it->second.op = constant->clone();
        Operation *insertBefore = &op;
        if (isa<func::ReturnOp>(op))
          while (isa_and_nonnull<tile::CommitOp>(insertBefore->getPrevNode()))
            insertBefore = insertBefore->getPrevNode();
        body.getOperations().insert(insertBefore->getIterator(), it->second.op);
      }
      it->second.used = position;
      operand.set(it->second.op->getResult(0));
    }
  }
  for (Operation &op : llvm::make_early_inc_range(llvm::reverse(body)))
    if (isOpTriviallyDead(&op))
      op.erase();
}

FailureOr<OwningOpRef<ModuleOp>> buildTiles(ModuleOp source, Program program, int64_t sequenceCapacity,
                                            int64_t elementCapacity, int64_t stringCapacity,
                                            bool approximateF32Matmul = false) {
  if (sequenceCapacity < -1)
    return source.emitError("invalid sequence capacity");
  if (elementCapacity < -1)
    return source.emitError("invalid element capacity");
  if (stringCapacity < -1 || stringCapacity == 0)
    return source.emitError("invalid string capacity");
  auto index = GraphIndex::build(source);
  if (failed(index))
    return failure();
  auto fn = program.entry;
  auto dist = source->getAttrOfType<DictionaryAttr>("tsp.distribution");
  auto ranks = dist.getAs<DenseI64ArrayAttr>("ranks");
  if (!ranks || ranks.empty() || !llvm::hasSingleElement(fn.getBody()))
    return source.emitError("expected a straight-line rank program for vector tiling");
  int64_t lanes = sched::machine().vlanes;
  if (lanes <= 0)
    return source.emitError("invalid target lane count");
  if (sched::machine().planesPerHemisphere < 2)
    return source.emitError("profile ")
           << sched::machine().profile
           << " is below supported floor (requires mxm.planes_per_hemisphere >= 2, got "
           << sched::machine().planesPerHemisphere << ")";
  if (!sched::machine().supportsPlacement())
    return source.emitError("profile ")
           << sched::machine().profile
           << " is below supported floor (requires 12 compact slices or slices_per_hemisphere >= 16, got "
           << sched::machine().slicesPerHemisphere << ")";
  if (indexedABI(program)) {
    if (sequenceCapacity >= 0 || elementCapacity >= 0 || stringCapacity >= 0)
      return source.emitError("indexed I/O requires static tensor arguments");
    return buildWindows(source, program, *index, approximateF32Matmul);
  }
  auto distInputs = dist.getAs<DenseI64ArrayAttr>("inputs");
  auto distOutputs = dist.getAs<DenseI64ArrayAttr>("outputs");
  auto distPlacement = dist.getAs<DenseI64ArrayAttr>("placement");
  auto distBinding = dist.getAs<DenseI64ArrayAttr>("binding");
  auto distTiming = dist.getAs<StringAttr>("timing");
  auto distMode = dist.getAs<StringAttr>("mode");
  auto distPins = dist.getAs<ArrayAttr>("pins");
  auto distSharding = dist.getAs<ArrayAttr>("sharding");
  auto distCollectives = dist.getAs<ArrayAttr>("collectives");
  bool hasCollective = llvm::any_of(index->operations, [](Operation *op) { return isa<kernel::CollectiveOp>(op); });
  bool isDistributed = ranks.size() > 1 || hasCollective || bool(distBinding) ||
                       (distTiming && distTiming.getValue() == "independent");
  bool isExplicitMode = isDistributed && (!distMode || distMode.getValue() == "explicit");
  DenseMap<int64_t, int64_t> rankToChip;
  SmallVector<int64_t> bindingVec;
  for (auto [ord, rk] : llvm::enumerate(ranks.asArrayRef())) {
    int64_t phys = (distBinding && int64_t(ord) < distBinding.size()) ? distBinding[ord] : rk;
    rankToChip[rk] = phys;
    bindingVec.push_back(phys);
  }
  DenseMap<int64_t, int64_t> pinnedIr1;
  if (distPins) {
    for (Attribute a : distPins) {
      auto pair = cast<DenseI64ArrayAttr>(a);
      int64_t rk = pair[1];
      pinnedIr1[pair[0]] = rankToChip.count(rk) ? rankToChip.at(rk) : rk;
    }
  }
  DenseMap<Operation *, std::pair<int64_t, int64_t>> ir1ChipPin;
  for (auto [opIdx, op] : llvm::enumerate(index->operations)) {
    int64_t rk = distPlacement[opIdx];
    int64_t phys = rankToChip.count(rk) ? rankToChip.at(rk) : rk;
    int64_t pinPhys = isExplicitMode ? phys : (pinnedIr1.count(int64_t(opIdx)) ? pinnedIr1.at(int64_t(opIdx)) : -1);
    ir1ChipPin[op] = {phys, pinPhys};
  }
  int64_t defaultOutputChip = distOutputs.empty() ? rankToChip.at(ranks[0]) : rankToChip.at(distOutputs[0]);
  int64_t revision = program.revision + 1;
  auto loc = source.getLoc();
  OpBuilder b(source.getContext());
  auto ret = dyn_cast<func::ReturnOp>(fn.front().back());
  if (!ret)
    return source.emitError("missing physical exit");
  TileLayout layout;
  layout.values.resize(index->values.size());
  layout.sequenceCapacity = sequenceCapacity;
  layout.elementCapacity = elementCapacity;
  layout.stringCapacity = stringCapacity;
  layout.approximateF32Matmul = approximateF32Matmul;
  auto shapes = deviceShapes(source, *index);
  if (failed(shapes))
    return failure();
  bool hasInputContainer = false;
  auto scanABI = [&](auto &self, Type type, bool isInput) -> void {
    if (auto seq = dyn_cast<source::SequenceType>(type)) {
      layout.splitABI = true;
      hasInputContainer |= isInput;
      self(self, seq.getElementType(), isInput);
      return;
    }
    if (auto opt = dyn_cast<source::OptionalType>(type)) {
      layout.splitABI = true;
      hasInputContainer |= isInput;
      self(self, opt.getElementType(), isInput);
      return;
    }
    if (auto tensor = dyn_cast<TensorType>(type)) {
      layout.splitABI |= !tensor.hasRank() || !tensor.hasStaticShape();
      type = tensor.getElementType();
    } else if (auto vec = dyn_cast<VectorType>(type)) {
      type = vec.getElementType();
    }
    layout.splitABI |= isa<source::StringType>(type) || encodedElement(type);
  };
  for (Value v : fn.getArguments())
    scanABI(scanABI, (*shapes)[index->ids.at(v)].type, true);
  for (Value v : ret->getOperands())
    scanABI(scanABI, (*shapes)[index->ids.at(v)].type, false);
  // The source states no bound for these extents, so these are defaults that
  // the caller can override. Each reserved element costs time where the program
  // computes on it. An input that is only measured costs its storage alone.
  int64_t effectiveSeqCap = sequenceCapacity >= 0 ? sequenceCapacity : (hasInputContainer ? 8 : -1);
  bool measured = llvm::all_of(fn.getArguments(), [](Value v) { return onlyMeasured(v); });
  int64_t effectiveElemCap = elementCapacity >= 0 ? elementCapacity
                             : hasInputContainer ? (measured ? 4096 : 16) : -1;
  int64_t effectiveStrCap = stringCapacity >= 0 ? stringCapacity : 32;
  if (stringCapacity < 0) {
    for (Operation *op : index->operations) {
      if (auto spec = dyn_cast<kernel::SpecializeOp>(op)) {
        if (auto text = spec.getValue().getAs<StringAttr>("as_string"))
          effectiveStrCap = std::max<int64_t>(effectiveStrCap, std::max<int64_t>(1, text.getValue().size()));
      }
    }
  }
  DenseMap<std::pair<int64_t, int64_t>, std::array<int64_t, 4>> dimFacts;
  if (auto facts = source->getAttrOfType<DictionaryAttr>("tsp.facts")) {
    if (auto dims = facts.getAs<ArrayAttr>("dimensions")) {
      for (Attribute attr : dims) {
        auto row = cast<DenseI64ArrayAttr>(attr).asArrayRef();
        if (row.size() == 6)
          dimFacts[{row[0], row[1]}] = {row[2], row[3], row[4], row[5]};
      }
    }
  }

  struct FlatInput {
    Type type;
    int64_t capacity = 0;
    int64_t stringCap = -1;
    SmallVector<Value> low, high, strLengths;
    std::pair<Value, Value> rawRank;
    SmallVector<std::pair<Value, Value>> rawDims;
  };
  struct InputNode {
    Type type;
    int64_t flatSlot = -1;
    int64_t valId = -1;
    SmallVector<int64_t, 4> children;
  };
  auto original = fn->getAttrOfType<DictionaryAttr>("tsp.signature");
  auto origInputs = original.getAs<ArrayAttr>("inputs");
  SmallVector<FlatInput, 0> flatInputs;
  SmallVector<Attribute> inputPorts;
  SmallVector<InputNode> inputNodes;
  SmallVector<int64_t> inputRoots;
  auto staticCap = [&](Type type) -> FailureOr<std::optional<int64_t>> {
    if (isa<NoneType>(type))
      return std::optional<int64_t>(0);
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor)
      return std::optional<int64_t>(isa<UnrankedTensorType>(type) ? std::nullopt : std::optional<int64_t>(1));
    if (!tensor.hasStaticShape())
      return std::optional<int64_t>(std::nullopt);
    int64_t cap = llvm::is_contained(tensor.getShape(), 0) ? 0 : 1;
    for (int64_t dim : tensor.getShape()) {
      if (dim && cap > std::numeric_limits<int64_t>::max() / dim)
        return source.emitError("tile extent overflow");
      cap *= dim;
    }
    return std::optional<int64_t>(cap);
  };
  auto appendInput = [&](auto &self, Type type, int64_t id, DictionaryAttr root) -> FailureOr<int64_t> {
    int64_t slot = flatInputs.size();
    int64_t kind = 0, childCount = 0, cap = 0;
    Type colType = type;
    bool container = isa<source::OptionalType, source::SequenceType>(type);
    if (isa<source::OptionalType>(type)) {
      kind = 2;
      childCount = 1;
      colType = RankedTensorType::get({}, b.getI64Type());
      cap = 1;
    } else if (isa<source::SequenceType>(type)) {
      if (effectiveSeqCap < 0)
        return source.emitError("missing dynamic sequence capacity");
      kind = 1;
      childCount = effectiveSeqCap;
      colType = RankedTensorType::get({}, b.getI64Type());
      cap = 1;
    } else if (id >= 0 && (*shapes)[id].capacity >= 0) {
      cap = (*shapes)[id].capacity;
    } else {
      auto stat = staticCap(type);
      if (failed(stat))
        return failure();
      if (*stat)
        cap = **stat;
      else if (effectiveElemCap >= 0)
        cap = effectiveElemCap;
      else
        return source.emitError("input ") << id << " has an extent without a bound: give its shape or bounds in "
                                             "input_shapes, or an element capacity";
    }
    int64_t leafStrCap = (!container && isa<source::StringType>(getElementTypeOrSelf(colType))) ? effectiveStrCap : -1;
    int64_t valId = (!container && id >= 0) ? id : -1;
    int64_t nodeId = inputNodes.size();
    inputNodes.push_back({type, slot, valId, {}});
    flatInputs.push_back({colType, cap, leafStrCap, {}, {}, {}, {}, {}});
    if (valId < 0) {
      valId = layout.values.size();
      layout.values.emplace_back();
    }
    if (failed(layout.add(valId, {colType, cap}, lanes, source, leafStrCap)))
      return failure();
    layout.bind(b, slot, valId, true);
    if (leafStrCap >= 0)
      layout.inputStrings.push_back(b.getDenseI64ArrayAttr({slot, leafStrCap}));
    NamedAttrList attrs;
    if (root)
      attrs.assign(root.getValue());
    else
      attrs.set("role", b.getStringAttr("data"));
    if (hasInputContainer)
      attrs.set("ordinal", b.getI64IntegerAttr(slot));
    attrs.set("type", TypeAttr::get(colType));
    inputPorts.push_back(b.getDictionaryAttr(attrs));
    layout.inputTree.push_back(b.getDenseI64ArrayAttr({kind, slot, childCount}));
    if (auto opt = dyn_cast<source::OptionalType>(type)) {
      auto child = self(self, opt.getElementType(), -1, {});
      if (failed(child))
        return failure();
      inputNodes[nodeId].children.push_back(*child);
    } else if (auto seq = dyn_cast<source::SequenceType>(type)) {
      for (int64_t k = 0; k < childCount; ++k) {
        auto child = self(self, seq.getElementType(), -1, {});
        if (failed(child))
          return failure();
        inputNodes[nodeId].children.push_back(*child);
      }
    }
    return nodeId;
  };
  for (auto [slot, v] : llvm::enumerate(fn.getArguments())) {
    auto rootId = appendInput(appendInput, (*shapes)[index->ids.at(v)].type, index->ids.at(v),
                              cast<DictionaryAttr>(origInputs[slot]));
    if (failed(rootId))
      return failure();
    inputRoots.push_back(*rootId);
  }
  if (!hasInputContainer)
    layout.inputTree.clear();
  for (auto [slot, col] : llvm::enumerate(flatInputs)) {
    if (isa<UnrankedTensorType>(col.type)) {
      int64_t ordinal = layout.argTypes.size();
      layout.inputAxes.push_back(b.getDenseI64ArrayAttr({int64_t(slot), -1, ordinal, ordinal + 1, col.capacity}));
      layout.argTypes.append(2, VectorType::get({lanes}, b.getI32Type()));
      for (int64_t axis = 0; axis < DeviceTensor::kMaxUnrankedRank; ++axis) {
        ordinal = layout.argTypes.size();
        layout.inputAxes.push_back(b.getDenseI64ArrayAttr({int64_t(slot), axis, ordinal, ordinal + 1, col.capacity}));
        layout.argTypes.append(2, VectorType::get({lanes}, b.getI32Type()));
      }
      continue;
    }
    auto type = dyn_cast<RankedTensorType>(col.type);
    if (!type || type.hasStaticShape())
      continue;
    for (int64_t axis = 0; axis < type.getRank(); ++axis) {
      if (!type.isDynamicDim(axis))
        continue;
      int64_t ordinal = layout.argTypes.size();
      layout.inputAxes.push_back(b.getDenseI64ArrayAttr({int64_t(slot), axis, ordinal, ordinal + 1, col.capacity}));
      layout.argTypes.append(2, VectorType::get({lanes}, b.getI32Type()));
    }
  }

  // Lower the body before finalizing output homes. Region joins can
  // determine capacities that are unavailable at the entry boundary.
  Region pending;
  Block &body = pending.emplaceBlock();
  SmallVector<Value> argValues;
  for (Type type : layout.argTypes)
    argValues.push_back(body.addArgument(type, loc));
  for (auto [argIdx, binding] : llvm::enumerate(layout.inputs)) {
    auto ref = cast<DenseI64ArrayAttr>(binding);
    auto &col = flatInputs[ref[0]];
    if (layout.splitABI && ref[2]) {
      if (col.stringCap >= 0)
        col.strLengths.push_back(argValues[argIdx]);
      else
        col.high.push_back(argValues[argIdx]);
    } else {
      col.low.push_back(argValues[argIdx]);
    }
  }
  for (auto attr : layout.inputAxes) {
    auto fields = cast<DenseI64ArrayAttr>(attr);
    auto &col = flatInputs[fields[0]];
    std::pair<Value, Value> pair(argValues[fields[2]], argValues[fields[3]]);
    if (fields[1] == -1)
      col.rawRank = pair;
    else
      col.rawDims.push_back(pair);
  }
  struct ChipStampListener : public OpBuilder::Listener {
    Builder b;
    StringAttr chipAttrName;
    int64_t activeChip = 0;
    int64_t activePin = -1;
    DenseMap<Operation *, int64_t> pinnedTileOps;
    ChipStampListener(MLIRContext *ctx) : b(ctx), chipAttrName(b.getStringAttr("tsp_part.chip")) {}
    void notifyOperationInserted(Operation *op, OpBuilder::InsertPoint) override {
      if (isa<ModuleOp, func::FuncOp, func::ReturnOp, arith::ConstantOp,
              part::AllReduceOp, part::ReduceScatterOp, part::AllGatherOp, part::AllToAllOp>(op))
        return;
      op->setAttr(chipAttrName, b.getI64IntegerAttr(activeChip));
      if (activePin >= 0)
        pinnedTileOps[op] = activePin;
    }
  };
  ChipStampListener chipListener(source.getContext());
  llvm::scope_exit resetListener([&] { b.setListener(nullptr); });
  if (isDistributed) {
    chipListener.activeChip = defaultOutputChip;
    b.setListener(&chipListener);
  }
  b.setInsertionPointToEnd(&body);
  DeviceLanes projector(b, lanes);
  if (isDistributed)
    projector.chipTag = defaultOutputChip;
  DeviceStatus status;
  DeviceEmitter device{b, lanes, projector, status};
  device.entryBlock = &body;
  device.approximateF32Matmul = approximateF32Matmul;
  DeviceWords inWords(b, loc, lanes);
  Value inZero, inOne, inputOk;
  auto getZero = [&]() -> Value { return inZero ? inZero : (inZero = inWords.constant(0)); };
  auto getOne = [&]() -> Value { return inOne ? inOne : (inOne = inWords.constant(1)); };
  auto splatWord = [&](Value v) { return projector.take(loc, {v}, SmallVector<int64_t>(lanes, 0)); };
  auto splatVal = [&](std::pair<Value, Value> p) {
    return DeviceValue(splatWord(p.first), p.second ? splatWord(p.second) : Value());
  };
  auto gatePred = [&](Value active, Value cond) {
    return active ? arith::MulIOp::create(b, loc, active, cond).getResult() : cond;
  };
  auto bothPred = [&](Value a, Value c) { return arith::MulIOp::create(b, loc, a, c).getResult(); };
  auto eitherPred = [&](Value a, Value c) {
    return arith::SelectOp::create(b, loc, inWords.mask(a), getOne(), c).getResult();
  };
  auto negPred = [&](Value a) { return arith::SubIOp::create(b, loc, getOne(), a).getResult(); };
  auto recordInputFault = [&](Value active, Value bad, int32_t code, int64_t valid = 1) {
    Value fault = gatePred(active, bad);
    status.include(b, loc, fault, valid, code);
    if (valid > 1 && valid < lanes)
      fault = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, valid), fault, getZero());
    if (valid > 1) {
      Value sum = fault;
      for (int64_t stride = 1; stride < lanes; stride *= 2) {
        Value right = tile::ShiftOp::create(b, loc, sum.getType(), sum, -stride);
        sum = arith::AddIOp::create(b, loc, sum, right);
      }
      fault = splatWord(inWords.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, getZero(), sum)));
    }
    Value ok = negPred(fault);
    inputOk = inputOk ? bothPred(inputOk, ok) : ok;
  };
  auto validateVolume = [&](Value active, ArrayRef<DeviceValue> dims, ArrayRef<Value> dynFlags, int64_t capacity) {
    Value zero = getZero();
    Value anyNeg = zero, anyEmpty = zero, anyOver = zero;
    DeviceValue prod = inWords.integer(1);
    for (auto [d, isDyn] : llvm::zip_equal(dims, dynFlags)) {
      Value dNeg = inWords.less(d, inWords.integer(0));
      recordInputFault(active, bothPred(isDyn, dNeg), 2);
      anyNeg = eitherPred(anyNeg, dNeg);
      anyEmpty = eitherPred(anyEmpty, inWords.equal(d, inWords.integer(0)));
      Value dOver = inWords.less(inWords.integer(capacity), d);
      anyOver = eitherPred(anyOver, dOver);
      DeviceValue safe = inWords.select(inWords.mask(dOver), inWords.integer(capacity + 1),
                                        inWords.select(inWords.mask(dNeg), inWords.integer(0), d));
      prod = inWords.product(prod, safe);
      Value prodOver = inWords.less(inWords.integer(capacity), prod);
      prod = inWords.select(inWords.mask(prodOver), inWords.integer(capacity + 1), prod);
    }
    Value over = bothPred(negPred(anyNeg), bothPred(negPred(anyEmpty), eitherPred(anyOver, inWords.less(inWords.integer(capacity), prod))));
    recordInputFault(active, over, 3);
  };
  DenseMap<int64_t, DeviceValue> repFirstDim;
  auto materialize = [&](auto &self, int64_t nodeId, Value active) -> DeviceTensor {
    const auto &node = inputNodes[nodeId];
    const auto &flat = flatInputs[node.flatSlot];
    if (isa<source::OptionalType>(node.type)) {
      DeviceValue count = splatVal({flat.low[0], flat.high[0]});
      Value bad = eitherPred(inWords.less(count, inWords.integer(0)), inWords.less(inWords.integer(1), count));
      recordInputFault(active, bad, 2);
      Value isPresent = inWords.equal(count, inWords.integer(1));
      DeviceValue canon = inWords.select(inWords.mask(isPresent), inWords.integer(1), inWords.integer(0));
      auto members = std::make_shared<DeviceAggregate>();
      members->count = canon;
      members->fixed = false;
      members->items.push_back(self(self, node.children[0], gatePred(active, isPresent)));
      DeviceTensor out;
      out.logical = node.type;
      out.aggregate = std::move(members);
      return out;
    }
    if (isa<source::SequenceType>(node.type)) {
      int64_t cap = node.children.size();
      DeviceValue count = splatVal({flat.low[0], flat.high[0]});
      Value neg = inWords.less(count, inWords.integer(0));
      Value over = inWords.less(inWords.integer(cap), count);
      recordInputFault(active, neg, 2);
      recordInputFault(active, over, 3);
      Value validHeader = bothPred(negPred(neg), negPred(over));
      Value validSeq = gatePred(active, validHeader);
      DeviceValue canon = inWords.select(inWords.mask(validHeader), count, inWords.integer(0));
      auto members = std::make_shared<DeviceAggregate>();
      members->count = canon;
      members->fixed = false;
      for (int64_t k = 0; k < cap; ++k) {
        Value childActive = bothPred(validSeq, inWords.less(inWords.integer(k), count));
        members->items.push_back(self(self, node.children[k], childActive));
      }
      DeviceTensor out;
      out.logical = node.type;
      out.aggregate = std::move(members);
      return out;
    }
    DeviceTensor leaf;
    leaf.logical = flat.type;
    leaf.capacity = flat.capacity;
    leaf.stringCapacity = flat.stringCap;
    leaf.low = flat.low;
    leaf.high = flat.high;
    if (flat.stringCap >= 0 && flat.capacity > 0) {
      Value zero = getZero();
      for (size_t w = 0; w < flat.strLengths.size(); ++w) {
        int64_t live = std::min<int64_t>(lanes, flat.capacity - int64_t(w) * lanes);
        Value rawLen = flat.strLengths[w];
        Value lenNeg = inWords.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, rawLen, zero));
        Value lenOver = inWords.predicate(
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, inWords.constant(flat.stringCap), rawLen));
        recordInputFault(active, lenNeg, 2, live);
        recordInputFault(active, lenOver, 3, live);
        Value clamped = arith::SelectOp::create(b, loc, inWords.mask(lenNeg), zero, rawLen);
        clamped = arith::SelectOp::create(b, loc, inWords.mask(lenOver), inWords.constant(flat.stringCap), clamped);
        if (live < lanes)
          clamped = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), clamped, zero);
        leaf.stringLengths.push_back(clamped);
      }
    }
    if (isa<UnrankedTensorType>(flat.type)) {
      DeviceValue rk = splatVal(flat.rawRank);
      Value rkNeg = inWords.less(rk, inWords.integer(0));
      Value rkOver = inWords.less(inWords.integer(DeviceTensor::kMaxUnrankedRank), rk);
      recordInputFault(active, rkNeg, 2);
      recordInputFault(active, rkOver, 3);
      Value validRk = gatePred(active, bothPred(negPred(rkNeg), negPred(rkOver)));
      leaf.rank = inWords.select(inWords.mask(validRk), rk, inWords.integer(0));
      SmallVector<Value> dynFlags;
      for (int64_t a = 0; a < DeviceTensor::kMaxUnrankedRank; ++a) {
        DeviceValue d = splatVal(flat.rawDims[a]);
        Value inRk = inWords.less(inWords.integer(a), leaf.rank, /*isUnsigned=*/true);
        DeviceValue effD = inWords.select(inWords.mask(inRk), d, inWords.integer(1));
        leaf.dimensions.push_back(effD);
        dynFlags.push_back(inRk);
      }
      validateVolume(validRk, leaf.dimensions, dynFlags, flat.capacity);
      return leaf;
    }
    if (auto rt = dyn_cast<RankedTensorType>(flat.type); rt && !rt.hasStaticShape()) {
      size_t dynIdx = 0;
      SmallVector<Value> dynFlags;
      Value one = getOne(), zero = getZero();
      bool allBounded = true;
      int64_t upperProd = llvm::is_contained(rt.getShape(), 0) ? 0 : 1;
      for (int64_t a = 0; a < rt.getRank(); ++a) {
        if (rt.isDynamicDim(a)) {
          DeviceValue d = splatVal(flat.rawDims[dynIdx++]);
          leaf.dimensions.push_back(d);
          dynFlags.push_back(one);
          if (node.valId >= 0) {
            if (auto it = dimFacts.find({node.valId, a}); it != dimFacts.end()) {
              auto [rep, lo, hi, mult] = it->second;
              leaf.dimBounds.push_back({lo, hi});
              recordInputFault(active, inWords.less(d, inWords.integer(lo)), 2);
              if (hi < std::numeric_limits<int64_t>::max()) {
                recordInputFault(active, inWords.less(inWords.integer(hi), d), 2);
                if (upperProd && hi <= std::numeric_limits<int64_t>::max() / upperProd)
                  upperProd *= hi;
                else if (hi)
                  allBounded = false;
              } else {
                allBounded = false;
              }
              if (mult > 1) {
                auto rem = inWords.divide(d, inWords.integer(mult), b.getI64Type(),
                                          /*remainder=*/true, /*fmod=*/true);
                recordInputFault(active, negPred(inWords.equal(rem, inWords.integer(0))), 2);
              }
              auto [repIt, inserted] = repFirstDim.try_emplace(rep, d);
              if (!inserted) {
                recordInputFault(active, negPred(inWords.equal(d, repIt->second)), 2);
                leaf.dimensions.back() = repIt->second; // One symbol is one value.
              }
            } else {
              leaf.dimBounds.push_back({0, flat.capacity});
              allBounded = false;
            }
          } else {
            leaf.dimBounds.push_back({0, flat.capacity});
            allBounded = false;
          }
        } else {
          int64_t sz = rt.getDimSize(a);
          leaf.dimensions.push_back(inWords.integer(sz));
          leaf.dimBounds.push_back({sz, sz});
          dynFlags.push_back(zero);
          if (sz && upperProd <= std::numeric_limits<int64_t>::max() / sz)
            upperProd *= sz;
          else if (sz)
            allBounded = false;
        }
      }
      if (!allBounded || upperProd > flat.capacity)
        validateVolume(active, leaf.dimensions, dynFlags, flat.capacity);
    }
    return leaf;
  };
  DeviceResults arguments;
  for (auto [slot, rootId] : llvm::enumerate(inputRoots)) {
    if (isDistributed) {
      chipListener.activeChip = rankToChip.at(distInputs[slot]);
      chipListener.activePin = -1;
      projector.chipTag = chipListener.activeChip;
    }
    arguments.push_back(materialize(materialize, rootId, Value()));
  }
  DeviceBlock compiler(device, *index, *shapes, effectiveSeqCap, effectiveStrCap);
  if (isDistributed) {
    compiler.onBeginOp = [&](Operation *ir1Op) -> int64_t {
      auto [phys, pin] = ir1ChipPin.at(ir1Op);
      chipListener.activeChip = phys;
      chipListener.activePin = pin;
      projector.chipTag = phys;
      return phys;
    };
    compiler.mapRankToChip = [&](int64_t rk) -> int64_t {
      auto it = rankToChip.find(rk);
      return it != rankToChip.end() ? it->second : rk;
    };
    compiler.setActiveChip = [&](int64_t chip, bool pinned) {
      chipListener.activeChip = chip;
      chipListener.activePin = pinned ? chip : -1;
      projector.chipTag = chip;
    };
    for (int64_t r : distOutputs.asArrayRef())
      compiler.distOutputChips.push_back(rankToChip.at(r));
    for (int64_t r : distInputs.asArrayRef())
      compiler.stateResourceChip.push_back(rankToChip.at(r));
    if (distSharding) {
      auto entries = readSharding(source, distSharding);
      if (failed(entries))
        return failure();
      SmallVector<MeshAxisSpec> mesh;
      if (auto axes = dist.getAs<ArrayAttr>("mesh"))
        for (Attribute a : axes) {
          auto axis = cast<DictionaryAttr>(a);
          mesh.push_back({axis.getAs<StringAttr>("name").getValue().str(), axis.getAs<IntegerAttr>("size").getInt()});
        }
      std::map<int64_t, SmallVector<const ShardingEntry *>> byOp;
      for (const ShardingEntry &entry : *entries)
        byOp[entry.op].push_back(&entry);
      for (const auto &[opIdx, cuts] : byOp) {
        Operation *ir1Op = index->operations[size_t(opIdx)];
        std::string error;
        auto grid = shardGrid(ranks.asArrayRef(), mesh, cuts, ir1Op->getResult(0).getType(), error);
        if (!grid)
          return ir1Op->emitOpError(error);
        DeviceBlock::OpShardingPlan plan{grid->rows, grid->cols, grid->terms, {},
                                         isExplicitMode || pinnedIr1.count(opIdx) > 0};
        for (int64_t rank : grid->ranks)
          plan.physChips.push_back(rankToChip.at(rank));
        compiler.opSharding[ir1Op] = std::move(plan);
      }
    }
    if (distCollectives) {
      for (Attribute a : distCollectives) {
        auto cd = cast<DictionaryAttr>(a);
        int64_t ao = cd.getAs<IntegerAttr>("after_op").getInt();
        Operation *ir1Op = index->operations[size_t(ao)];
        DeviceBlock::OpCollectivePlan cp;
        cp.op = cd.getAs<StringAttr>("op").getValue().str();
        cp.kind = cd.getAs<StringAttr>("kind").getValue().str();
        cp.tree = cd.getAs<StringAttr>("tree").getValue().str();
        cp.algo = cd.getAs<StringAttr>("algo").getValue().str();
        for (int64_t rk : cd.getAs<DenseI64ArrayAttr>("ranks").asArrayRef())
          cp.physChips.push_back(rankToChip.count(rk) ? rankToChip.at(rk) : rk);
        compiler.opCollectives[ir1Op].push_back(std::move(cp));
      }
    }
  }
  if (failed(compiler.statePlan(source, fn.getNumArguments())))
    return failure();
  if (failed(compiler.randomPlan(source)))
    return failure();
  device.status.enabled = inputOk;
  auto results = compiler.run(fn.front(), arguments);
  device.status.enabled = Value();
  if (failed(results))
    return failure();
  if (device.randomSeedArg >= 0) {
    layout.randomSeedArg = device.randomSeedArg;
    layout.argTypes.push_back(VectorType::get({lanes}, b.getI32Type()));
  }
  for (auto [id, original] : llvm::enumerate(*shapes)) {
    if (original.unreachable || layout.values[id].type || isa<NoneType, TupleType>(original.type) ||
        isa<source::SequenceType, source::OptionalType>(original.type) ||
        isa<source::StringType>(getElementTypeOrSelf(original.type)))
      continue;
    auto shape = original;
    // A zero-trip body can have no occurrences at all.
    if (shape.capacity < 0)
      shape.capacity = 0;
    if (failed(layout.add(id, shape, lanes, source)))
      return failure();
  }
  // Flatten a tree in preorder. A header is an ordinary i64 result.
  // Reuse the graph allocation for tensor roots. Descriptor headers and
  // their children have distinct physical IDs after the last graph ID.
  SmallVector<Attribute> ports;
  DeviceResults flat;
  SmallVector<int64_t> flatRootSlot;
  int64_t currentRootSlot = 0;
  auto maskDeviceVal = [&](Value active, DeviceValue v, DeviceValue pad) -> DeviceValue {
    return active ? inWords.select(inWords.mask(active), v, pad) : v;
  };
  auto append = [&](auto &self, const DeviceTensor &result, int64_t id, DictionaryAttr root, Value parentActive) -> LogicalResult {
    int64_t slot = flat.size();
    int64_t kind = 0, count = 0;
    if (auto members = result.aggregate) {
      kind = isa<source::OptionalType>(result.logical) ? 2 : 1;
      count = members->items.size();
      auto &header = flat.emplace_back();
      flatRootSlot.push_back(currentRootSlot);
      header.logical = RankedTensorType::get({}, b.getI64Type());
      header.capacity = 1;
      header.append(maskDeviceVal(parentActive, members->count, inWords.integer(0)));
      id = -1;
    } else if (parentActive) {
      DeviceTensor masked;
      masked.logical = result.logical;
      masked.capacity = result.capacity;
      masked.stringCapacity = result.stringCapacity;
      Value mask = inWords.mask(parentActive);
      Value padWord = arith::ConstantOp::create(b, loc, b.getZeroAttr(deviceVector(b, lanes, result.logical)));
      DeviceValue pad(padWord, result.high.empty() ? Value() : padWord);
      for (size_t i = 0; i < result.low.size(); ++i)
        masked.append(inWords.select(mask, result.at(i), pad));
      for (Value lenVec : result.stringLengths)
        masked.stringLengths.push_back(arith::SelectOp::create(b, loc, mask, lenVec, padWord));
      for (const auto &d : result.dimensions)
        masked.dimensions.push_back(inWords.select(mask, d, inWords.integer(0)));
      if (result.rank.low)
        masked.rank = inWords.select(mask, result.rank, inWords.integer(0));
      else if (isa<UnrankedTensorType>(result.logical)) {
        masked.rank = inWords.integer(0);
        int64_t envRank = result.rank.high ? int64_t(result.dimensions.size()) : DeviceTensor::kMaxUnrankedRank;
        while (int64_t(masked.dimensions.size()) < envRank)
          masked.dimensions.push_back(inWords.integer(0));
      }
      flat.push_back(std::move(masked));
      flatRootSlot.push_back(currentRootSlot);
    } else {
      flat.push_back(result);
      flatRootSlot.push_back(currentRootSlot);
    }
    const auto &column = flat.back();
    if (id < 0) {
      id = layout.values.size();
      layout.values.emplace_back();
    }
    if (!layout.values[id].type &&
        failed(layout.add(id, {column.logical, column.capacity}, lanes, source, column.stringCapacity)))
      return failure();
    if (column.stringCapacity >= 0)
      layout.outputStrings.push_back(b.getDenseI64ArrayAttr({slot, column.stringCapacity}));
    NamedAttrList attrs;
    if (root)
      attrs.assign(root.getValue());
    else
      attrs.set("role", b.getStringAttr("data"));
    attrs.set("ordinal", b.getI64IntegerAttr(slot));
    attrs.set("type", TypeAttr::get(column.logical));
    ports.push_back(b.getDictionaryAttr(attrs));
    layout.bind(b, slot, id, false);
    layout.outputTree.push_back(b.getDenseI64ArrayAttr({kind, slot, count}));
    if (auto members = result.aggregate) {
      DeviceValue hdrCount = column.at(0);
      for (auto [idx, child] : llvm::enumerate(members->items)) {
        Value childActive = parentActive;
        if (!members->fixed || parentActive) {
          Value hit = kind == 2 ? inWords.equal(hdrCount, inWords.integer(1))
                                : inWords.less(inWords.integer(idx), hdrCount);
          childActive = gatePred(parentActive, hit);
        }
        if (failed(self(self, child, -1, {}, childActive)))
          return failure();
      }
    }
    return success();
  };
  for (auto [slot, v] : llvm::enumerate(ret->getOperands())) {
    currentRootSlot = int64_t(slot);
    if (isDistributed) {
      chipListener.activeChip = rankToChip.at(distOutputs[slot]);
      chipListener.activePin = -1;
      projector.chipTag = chipListener.activeChip;
    }
    if (failed(append(append, (*results)[slot], index->ids.at(v),
                      cast<DictionaryAttr>(original.getAs<ArrayAttr>("outputs")[slot]), Value())))
      return failure();
  }
  if (llvm::none_of(*results, [](const auto &x) { return bool(x.aggregate); }))
    layout.outputTree.clear();

  // Dynamic public axes are full signed 64-bit values, stored in pairs
  // of additional result homes after every public payload.
  for (auto [slot, column] : llvm::enumerate(flat)) {
    if (isa<UnrankedTensorType>(column.logical)) {
      int64_t ordinal = layout.resultTypes.size();
      layout.axes.push_back(b.getDenseI64ArrayAttr({int64_t(slot), -1, ordinal, ordinal + 1, column.capacity}));
      layout.resultTypes.append(2, VectorType::get({lanes}, b.getI32Type()));
      int64_t envRank = column.rank.high ? int64_t(column.dimensions.size()) : DeviceTensor::kMaxUnrankedRank;
      for (int64_t axis = 0; axis < envRank; ++axis) {
        ordinal = layout.resultTypes.size();
        layout.axes.push_back(b.getDenseI64ArrayAttr({int64_t(slot), axis, ordinal, ordinal + 1, column.capacity}));
        layout.resultTypes.append(2, VectorType::get({lanes}, b.getI32Type()));
      }
      continue;
    }
    auto type = dyn_cast<RankedTensorType>(column.logical);
    if (!type || type.hasStaticShape())
      continue;
    for (int64_t axis = 0; axis < type.getRank(); ++axis) {
      if (!type.isDynamicDim(axis))
        continue;
      int64_t ordinal = layout.resultTypes.size();
      layout.axes.push_back(b.getDenseI64ArrayAttr({int64_t(slot), axis, ordinal, ordinal + 1, column.capacity}));
      layout.resultTypes.append(2, VectorType::get({lanes}, b.getI32Type()));
    }
  }
  for (auto *op : index->operations) {
    if (op->getParentOfType<func::FuncOp>() != fn)
      continue;
    if (llvm::any_of(op->getResults(), [&](Value v) { return (*shapes)[index->ids.at(v)].unreachable; }))
      continue;
    bool ranking = isa<kernel::IndexedOp>(op) && singleStep(op) == "rank_pair";
    // Filtering creates addresses from a checked row domain. A
    // cardinality conflict is a shape fault, with no input index port.
    auto code = singleStep(op);
    bool filtering = code == "compact_true" || code == "deduplicate" || code == "filter_overlaps";
    layout.checkIndex |= isa<kernel::IndexedOp>(op) && !ranking && !filtering;
    layout.checkShape |= ranking;
    if (isa<kernel::GenerateOp>(op) && singleStep(op) == "rounded_recurrence") {
      layout.checkShape = true;
      auto resType = dyn_cast<RankedTensorType>((*shapes)[index->ids.at(op->getResult(0))].type);
      layout.checkCapacity |= !resType || !resType.hasStaticShape();
    }
    if (isa<kernel::MapOp>(op))
      for (auto value : op->getOperands()) {
        auto opType = dyn_cast<RankedTensorType>((*shapes)[index->ids.at(value)].type);
        layout.checkShape |= !opType || !opType.hasStaticShape();
      }
    layout.checkShape |= isa<kernel::ReindexOp>(op) && singleStep(op) == "linear";
  }
  layout.checkIndex |= status.uses(1);
  layout.checkShape |= status.uses(2);
  layout.checkCapacity |= status.uses(3);
  if (layout.hasStatus())
    layout.resultTypes.push_back(VectorType::get({lanes}, b.getI32Type()));

  OwningOpRef<ModuleOp> target(ModuleOp::create(loc));
  b.setInsertionPointToStart(target->getBody());
  auto tiled = func::FuncOp::create(b, loc, "tile", b.getFunctionType(layout.argTypes, layout.resultTypes));
  auto sig = b.getDictionaryAttr({b.getNamedAttr("inputs", b.getArrayAttr(inputPorts)),
                                  b.getNamedAttr("outputs", b.getArrayAttr(ports))});
  tiled->setAttr("tsp.signature", b.getDictionaryAttr({
      b.getNamedAttr("inputs", expandPorts(b, sig.getAs<ArrayAttr>("inputs"), layout.inputs, layout.argTypes, false,
                                           layout.randomSeedArg)),
      b.getNamedAttr("outputs", expandPorts(b, sig.getAs<ArrayAttr>("outputs"), layout.outputs, layout.resultTypes, layout.hasStatus()))}));
  tiled.getBody().takeBody(pending);
  b.setInsertionPointToEnd(&body);
  SmallVector<Value> returned;
  for (auto binding : layout.outputs) {
    auto ref = cast<DenseI64ArrayAttr>(binding);
    auto &tensor = flat[ref[0]];
    int64_t window = layout.windows[ref[1]].offset / lanes;
    if (tensor.stringCapacity >= 0 && layout.splitABI && ref[2] == 1) {
      if (window >= int64_t(tensor.stringLengths.size()))
        return source.emitError("missing public result window");
      returned.push_back(tensor.stringLengths[window]);
      if (isDistributed)
        layout.outputChips.push_back(rankToChip.at(distOutputs[flatRootSlot[ref[0]]]));
      continue;
    }
    if (window >= int64_t(tensor.low.size()))
      return source.emitError("missing public result window");
    DeviceValue value = tensor.at(window);
    returned.push_back(layout.splitABI && ref[2] ? value.high : value.low);
    if (isDistributed)
      layout.outputChips.push_back(rankToChip.at(distOutputs[flatRootSlot[ref[0]]]));
  }
  for (auto attr : layout.axes) {
    auto fields = cast<DenseI64ArrayAttr>(attr);
    if (fields[1] == -1) {
      const auto &rk = flat[fields[0]].rank;
      if (!rk.high)
        return source.emitError("missing runtime shape result descriptor");
      returned.push_back(rk.low);
      returned.push_back(rk.high);
      if (isDistributed) {
        int64_t oc = rankToChip.at(distOutputs[flatRootSlot[fields[0]]]);
        layout.outputChips.push_back(oc);
        layout.outputChips.push_back(oc);
      }
      continue;
    }
    auto &dims = flat[fields[0]].dimensions;
    if (fields[1] >= int64_t(dims.size()) || !dims[fields[1]].high)
      return source.emitError("missing runtime shape result descriptor");
    returned.push_back(dims[fields[1]].low);
    returned.push_back(dims[fields[1]].high);
    if (isDistributed) {
      int64_t oc = rankToChip.at(distOutputs[flatRootSlot[fields[0]]]);
      layout.outputChips.push_back(oc);
      layout.outputChips.push_back(oc);
    }
  }
  if (layout.hasStatus()) {
    if (isDistributed) {
      chipListener.activeChip = defaultOutputChip;
      chipListener.activePin = -1;
      projector.chipTag = defaultOutputChip;
    }
    returned.push_back(status.finish(b, loc, lanes));
    if (isDistributed)
      layout.outputChips.push_back(defaultOutputChip);
  }
  if (isDistributed) {
    chipListener.activeChip = defaultOutputChip;
    chipListener.activePin = -1;
    projector.chipTag = defaultOutputChip;
  }
  auto state = compiler.commit(loc, arguments, layout.hasStatus() ? returned.back() : Value());
  b.setListener(nullptr);
  if (failed(state))
    return failure();
  layout.state = std::move(*state);
  func::ReturnOp::create(b, loc, returned);
  // A value that operations share would tie them together when the scheduler moves operations between chips.
  // Two equal operations of the source stay apart: to merge those is the work of the optional pass `tsp-merge`.
  if (!isDistributed)
    reuseValues(tiled.front(), compiler.sourceResults);
  if (isDistributed) {
    layout.distributed = true;
    layout.ranks.assign(ranks.asArrayRef().begin(), ranks.asArrayRef().end());
    layout.physBinding = bindingVec;
    layout.timing = distTiming ? distTiming.getValue().str() : "coupled";
    int64_t maxChip = 0;
    for (int64_t c : bindingVec)
      maxChip = std::max(maxChip, c);
    for (int64_t c : layout.outputChips)
      maxChip = std::max(maxChip, c);
    for (auto [tileOpIdx, tileOp] : llvm::enumerate(tiled.front())) {
      if (auto it = chipListener.pinnedTileOps.find(&tileOp); it != chipListener.pinnedTileOps.end()) {
        layout.pins.push_back({int64_t(tileOpIdx), it->second});
        maxChip = std::max(maxChip, it->second);
      }
      if (tileOp.getName().getDialectNamespace() == "tsp_part") {
        if (auto chips = tileOp.getAttrOfType<DenseI64ArrayAttr>("chips"))
          for (int64_t c : chips.asArrayRef())
            maxChip = std::max(maxChip, c);
        if (auto ch = tileOp.getAttrOfType<IntegerAttr>("tsp_part.chip"))
          maxChip = std::max(maxChip, ch.getInt());
      }
    }
    layout.numChips = maxChip + 1;
  }
  auto graph = GraphIndex::build(*target);
  if (failed(graph))
    return failure();
  NamedAttrList desc(source->getAttrOfType<DictionaryAttr>("tsp.program"));
  desc.set("level", b.getI64IntegerAttr(int64_t(Level::Tile)));
  desc.set("entry", FlatSymbolRefAttr::get(tiled));
  desc.set("revision", b.getI64IntegerAttr(revision));
  (*target)->setAttr("tsp.graph", graph->encode(b.getContext(), revision));
  (*target)->setAttr("tsp.program", b.getDictionaryAttr(desc));
  (*target)->setAttr("tsp.layout", layout.encode(b, revision, ranks[0], sig));
  (*target)->setAttr("tsp_tile.machine_sha256", b.getStringAttr(sched::machine().sha256));
  if (auto optStats = source->getAttr("tsp.opt_stats"))
    (*target)->setAttr("tsp.opt_stats", optStats);
  return std::move(target);
}

struct TilePass final : PassWrapper<TilePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TilePass)
  TilePass() = default;
  TilePass(const TilePass &p) : PassWrapper(p) {}
  explicit TilePass(int64_t seqBound, int64_t elemBound = -1, int64_t strBound = -1,
                    bool approxF32 = false) {
    sequenceCapacity = seqBound;
    elementCapacity = elemBound;
    stringCapacity = strBound;
    approximateF32Matmul = approxF32;
  }
  Option<int64_t> sequenceCapacity{*this, "sequence-capacity", llvm::cl::desc("requested dynamic sequence capacity"),
                                   llvm::cl::init(-1)};
  Option<int64_t> elementCapacity{*this, "element-capacity",
                                  llvm::cl::desc("requested container leaf element capacity"), llvm::cl::init(-1)};
  Option<int64_t> stringCapacity{*this, "string-capacity",
                                 llvm::cl::desc("requested per-string byte capacity"), llvm::cl::init(-1)};
  Option<bool> approximateF32Matmul{*this, "approximate-f32-matmul",
                                    llvm::cl::desc("allow approximate split-F16 lowering for constant F32 contractions"),
                                    llvm::cl::init(false)};
  StringRef getArgument() const override { return "tsp-tile"; }
  StringRef getDescription() const override { return "Lower IR-2 to checked vector windows and physical bindings"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect, part::PartDialect, tile::TileDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto next = lowerTile(module, sequenceCapacity, elementCapacity, stringCapacity, approximateF32Matmul);
    if (failed(next))
      return signalPassFailure();
    module->setAttrs((**next)->getAttrs());
    module.getBodyRegion().takeBody((*next)->getBodyRegion());
  }
};
} // namespace

// Every vector operation gets its own instructions, and compiling one takes about 6 KiB of host memory over the whole
// pipeline (measured: a constant of 8192x8192 f32 on `ref`, 209,715 vectors, 1.3 GB). A program whose values alone need
// more than the host has is refused here, before the compiler runs out of memory.
std::optional<std::string> hostMemoryRefusal(ModuleOp source) {
  constexpr double kBytesPerVector = 6144;
  const int64_t lanes = std::max(1, sched::machine().vlanes);
  double vectors = 0;
  source.walk([&](Operation *op) {
    for (Type t : op->getResultTypes())
      if (auto shaped = dyn_cast<RankedTensorType>(t); shaped && shaped.hasStaticShape())
        vectors += std::ceil(double(shaped.getNumElements()) / double(lanes));
  });
  double host = double(::sysconf(_SC_PHYS_PAGES)) * double(::sysconf(_SC_PAGE_SIZE));
  struct rlimit limit;
  if (::getrlimit(RLIMIT_AS, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY)
    host = std::min(host, double(limit.rlim_cur));
  if (host <= 0 || vectors * kBytesPerVector <= host)
    return std::nullopt;
  char text[400];
  snprintf(text, sizeof text,
           "the values of this program make about %.0f vector operations, and compiling them needs about %.1f GiB of "
           "host memory, more than the %.1f GiB here: tspc gives every vector operation its own instructions; compile "
           "with more memory or split the program",
           vectors, vectors * kBytesPerVector / double(1 << 30), host / double(1 << 30));
  return std::string(text);
}

FailureOr<OwningOpRef<ModuleOp>> lowerTile(ModuleOp source, int64_t sequenceCapacity, int64_t elementCapacity,
                                           int64_t stringCapacity, bool approximateF32Matmul) {
  auto program = Program::read(source);
  if (failed(program) || failed(verify(source)))
    return failure();
  if (program->level != Level::Distributed || program->revision == std::numeric_limits<int64_t>::max())
    return source.emitError("expected an IR-2 program with an available successor revision");
  if (auto refusal = hostMemoryRefusal(source))
    return source.emitError(*refusal);
  auto tiled = buildTiles(source, *program, sequenceCapacity, elementCapacity, stringCapacity, approximateF32Matmul);
  if (failed(tiled))
    return failure();
  // Retain typed, non-executable source evidence. This is native bytecode,
  // never a reparse of printer names or a second executable entry point.
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  if (failed(writeBytecodeToFile(source, stream)))
    return source.emitError("cannot serialize IR-2 witness");
  (**tiled)->setAttr("tsp.parent", StringAttr::get(source.getContext(), bytes));
  if (failed(verify(**tiled)))
    return failure();
  return std::move(*tiled);
}

LogicalResult verifyPhysical(ModuleOp module, const Program &program) {
  auto layout = module->getAttrOfType<DictionaryAttr>("tsp.layout");
  if (!layout)
    return module.emitError("physical IR requires a checked layout");
  bool scheduled = program.level == Level::Scheduled;
  if (scheduled && !module->hasAttr("tsp.schedule"))
    return module.emitError("IR-4 requires a schedule");
  auto walk = module.walk([&](Operation *op) {
    if (op == module.getOperation() ||
        isa<func::FuncOp, func::ReturnOp, tile::CommitOp, tile::WindowOp,
            part::AllReduceOp, part::ReduceScatterOp, part::AllGatherOp, part::AllToAllOp>(op))
      return WalkResult::advance();
    if ((op->getName().getDialectNamespace() == "arith" || isa<math::AbsFOp, math::AbsIOp, math::RsqrtOp, math::ExpOp, math::TanhOp, tile::ShiftOp, tile::ConvertOp, tile::ReduceOp, tile::DistributeFirstOp, tile::ReduceBcastOp, tile::MatvecConstOp>(op)) && op->getNumResults() == 1 &&
        isa<VectorType>(op->getResult(0).getType()))
      return WalkResult::advance();
    op->emitOpError() << "illegal in IR-" << int64_t(program.level);
    return WalkResult::interrupt();
  });
  if (walk.wasInterrupted())
    return failure();
  for (StringRef key : {"tsp.constraints", "tsp.facts", "tsp.rules", "tsp.distribution", "tsp.opt_parent"})
    if (module->hasAttr(key))
      return module.emitError("logical attribute on physical program: ") << key;
  if (module->getAttrOfType<StringAttr>("tsp_tile.machine_sha256") != sched::machine().sha256)
    return module.emitError("physical machine digest mismatch");
  auto parent = module->getAttrOfType<StringAttr>("tsp.parent");
  if (!parent || !isBytecode(llvm::MemoryBufferRef(parent.getValue(), "IR-2 witness")))
    return module.emitError("missing IR-2 witness");
  Block contents;
  ParserConfig config(module.getContext(), /*verifyAfterParse=*/false);
  if (failed(readBytecodeFile(llvm::MemoryBufferRef(parent.getValue(), "IR-2 witness"), &contents, config)) ||
      !llvm::hasSingleElement(contents) || !isa<ModuleOp>(contents.front()))
    return module.emitError("invalid IR-2 witness");
  auto source = cast<ModuleOp>(contents.front());
  auto previous = Program::read(source);
  if (failed(previous) || previous->level != Level::Distributed || previous->source != program.source ||
      previous->revision != program.revision - (scheduled ? 2 : 1) || failed(verify(source)))
    return module.emitError("inconsistent IR-2 witness");
  auto capacity = layout.getAs<IntegerAttr>("sequence_capacity");
  if (capacity && (!capacity.getType().isSignlessInteger(64) || capacity.getInt() < 0))
    return module.emitError("invalid sequence capacity");
  auto elemCap = layout.getAs<IntegerAttr>("element_capacity");
  if (elemCap && (!elemCap.getType().isSignlessInteger(64) || elemCap.getInt() < 0))
    return module.emitError("invalid element capacity");
  auto strCap = layout.getAs<IntegerAttr>("string_capacity");
  if (strCap && (!strCap.getType().isSignlessInteger(64) || strCap.getInt() <= 0))
    return module.emitError("invalid string capacity");
  auto approxF32 = layout.getAs<BoolAttr>("approximate_f32_matmul");
  auto expected = buildTiles(source, *previous, capacity ? capacity.getInt() : -1, elemCap ? elemCap.getInt() : -1,
                             strCap ? strCap.getInt() : -1, approxF32 ? approxF32.getValue() : false);
  if (failed(expected))
    return failure();
  if (scheduled) {
    Builder b(module);
    for (StringRef name : {"tsp.layout", "tsp.graph"}) {
      NamedAttrList attrs((**expected)->getAttrOfType<DictionaryAttr>(name));
      attrs.set("revision", b.getI64IntegerAttr(program.revision));
      (**expected)->setAttr(name, b.getDictionaryAttr(attrs));
    }
  }
  auto binding = (**expected)->getAttrOfType<DictionaryAttr>("tsp.layout");
  for (auto field : binding)
    if (layout.get(field.getName()) != field.getValue())
      return module.emitError("inconsistent tile ") << field.getName().getValue();
  if (layout.size() != binding.size())
    return module.emitError("unknown tile layout fields");
  auto expectedFn = (*expected)->lookupSymbol<func::FuncOp>("tile");
  if (!llvm::hasSingleElement(*module.getBody()) ||
      !OperationEquivalence::isEquivalentTo(expectedFn, program.entry, OperationEquivalence::IgnoreLocations))
    return module.emitError("inconsistent physical operation binding");
  if (module->getAttr("tsp.graph") != (**expected)->getAttr("tsp.graph"))
    return module.emitError("inconsistent physical graph");
  return scheduled ? verifySchedule(module, program) : success();
}

std::unique_ptr<Pass> createTilePass(int64_t capacity, int64_t elementCapacity, int64_t stringCapacity,
                                       bool approximateF32Matmul) {
  return std::make_unique<TilePass>(capacity, elementCapacity, stringCapacity, approximateF32Matmul);
}
void registerTilePass() { PassRegistration<TilePass>(); }
} // namespace tspc::ir
