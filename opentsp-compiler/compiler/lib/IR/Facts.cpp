#include "tspc/IR/Facts.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/SourceOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringSet.h"
#include <limits>
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
LogicalResult checkPositions(Operation *op, StringRef kind, DenseI64ArrayAttr map, unsigned count) {
  if (!map)
    return op->emitOpError() << "missing " << kind << " slot map";
  unsigned next = 0;
  for (int64_t pos : map.asArrayRef()) {
    if (pos == -1)
      continue;
    if (pos != next || next >= count)
      return op->emitOpError() << "invalid " << kind << " slot ordering";
    ++next;
  }
  if (next != count)
    return op->emitOpError() << "unbound " << kind << " slot";
  return success();
}

constexpr int64_t unbounded = std::numeric_limits<int64_t>::max();
struct Extent {
  int64_t lo = 0, hi = unbounded, multiple = 1;

  bool intersect(Extent other) {
    lo = std::max(lo, other.lo);
    hi = std::min(hi, other.hi);
    int64_t factor = other.multiple / std::gcd(multiple, other.multiple);
    // If the LCM is unrepresentable the only possible multiple is zero.
    if (factor > unbounded / multiple) {
      hi = 0;
      multiple = 1;
      return lo == 0;
    }
    multiple *= factor;
    hi -= hi % multiple;
    if (hi < lo)
      return false;
    lo += (multiple - lo % multiple) % multiple;
    return true;
  }
};

struct Equalities {
  SmallVector<int64_t> parent;
  SmallVector<Extent> bounds;

  void add(int64_t dim) {
    parent.push_back(parent.size());
    bounds.push_back(ShapedType::isDynamic(dim) ? Extent() : Extent{dim, dim, 1});
  }
  int64_t root(int64_t id) {
    while (id != parent[id]) {
      parent[id] = parent[parent[id]];
      id = parent[id];
    }
    return id;
  }
  bool join(int64_t a, int64_t b) {
    a = root(a);
    b = root(b);
    if (a == b)
      return true;
    if (a > b)
      std::swap(a, b);
    parent[b] = a;
    return bounds[a].intersect(bounds[b]);
  }
};

bool sameShape(Operation *op) {
  // Only relations guaranteed by the underlying operations. In particular,
  // broadcasting and branch alternatives do not imply dimension equality.
  if (auto call = dyn_cast<source::OnnxOp>(op))
    return call.getDomain().empty() && call.getKind() == "Identity";
  if (auto call = dyn_cast<source::TorchOp>(op))
    return call.getTarget() == "torch.ops.aten.neg.default" || call.getTarget() == "torch.ops.aten.relu.default";
  if (auto map = dyn_cast<kernel::MapOp>(op)) {
    if (op->getNumOperands() == 1)
      return true;
    if (op->getNumOperands() >= 2) {
      auto proj = map.getProgram().getAs<StringAttr>("projection");
      return proj && proj.getValue() == "equal";
    }
    return false;
  }
  auto name = op->getName().getStringRef();
  return name == "stablehlo.add" || name == "stablehlo.subtract" || name == "stablehlo.multiply" ||
         name == "arith.addi" || name == "arith.subi" || name == "arith.muli" ||
         name == "arith.addf" || name == "arith.subf" || name == "arith.mulf";
}
} // namespace

LogicalResult verifySlots(Operation *op, Attribute attr) {
  auto map = dyn_cast<DictionaryAttr>(attr);
  if (!map || map.size() != 2 || isa<func::FuncOp, ModuleOp>(op))
    return op->emitOpError("expected source slot maps on a computation");
  if (failed(checkPositions(op, "input", map.getAs<DenseI64ArrayAttr>("inputs"), op->getNumOperands())))
    return failure();
  return checkPositions(op, "output", map.getAs<DenseI64ArrayAttr>("outputs"), op->getNumResults());
}

int64_t sourceResult(Operation *op, int64_t result) {
  auto map = op->getAttrOfType<DictionaryAttr>("tsp.slots");
  if (result < 0 || !map)
    return result;
  auto outputs = map.getAs<DenseI64ArrayAttr>("outputs");
  if (outputs)
    for (auto [i, actual] : llvm::enumerate(outputs.asArrayRef()))
      if (actual == result)
        return i;
  return -1;
}

FailureOr<ShapeFacts> ShapeFacts::infer(ModuleOp module, const GraphIndex &index) {
  Equalities axes;
  DenseMap<Value, int64_t> start;
  ShapeFacts facts;
  for (auto [valueId, value] : llvm::enumerate(index.values)) {
    auto tensor = dyn_cast<RankedTensorType>(value.getType());
    if (!tensor)
      continue;
    start[value] = axes.parent.size();
    for (auto [axis, dim] : llvm::enumerate(tensor.getShape())) {
      if (ShapedType::isDynamic(dim))
        facts.dimensions.push_back({int64_t(valueId), int64_t(axis), int64_t(axes.parent.size()), 0, 0, 1});
      axes.add(dim);
    }
  }
  // One model-wide ONNX name table crosses lexical graph attributes.
  // Specialized local functions have independent formal environments.
  DenseMap<std::pair<Operation *, StringAttr>, int64_t> symbols;
  if (module->hasAttr("tsp.constraints")) {
    auto records = module->getAttrOfType<ArrayAttr>("tsp.constraints");
    auto program = Program::read(module);
    if (failed(program))
      return failure();
    if (!records)
      return module.emitError("expected shape constraint records");
    llvm::StringSet<> names;
    llvm::DenseSet<int64_t> declared;
    for (Attribute record : records) {
      auto dict = dyn_cast<DictionaryAttr>(record);
      if (!dict || dict.size() != 5)
        return module.emitError("malformed shape constraint");
      auto symbol = dict.getAs<StringAttr>("symbol");
      auto members = dict.getAs<ArrayAttr>("axes");
      if (!symbol || symbol.empty() || !names.insert(symbol.getValue()).second || !members || members.empty())
        return module.emitError("missing or duplicate shape symbol or empty axes");
      auto bound = [&](StringRef field) -> int64_t {
        auto a = dict.getAs<IntegerAttr>(field);
        return a && a.getType().isSignlessInteger(64) ? a.getInt() : -1;
      };
      Extent constraint{bound("min"), bound("max"), bound("multiple")};
      if (constraint.multiple <= 0)
        return module.emitError("invalid multiple in shape constraint");
      if (constraint.lo < 0 || constraint.hi < constraint.lo || !constraint.intersect({}))
        return module.emitError("empty extent in shape constraint");
      int64_t first = -1;
      for (auto member : members) {
        auto pair = dyn_cast<DenseI64ArrayAttr>(member);
        auto &entry = program->entry.front();
        if (!pair || pair.size() != 2 || pair[0] < 0 || pair[0] >= entry.getNumArguments())
          return module.emitError("invalid constraint axis binding");
        Value arg = entry.getArgument(pair[0]);
        auto type = dyn_cast<RankedTensorType>(arg.getType());
        if (!type || pair[1] < 0 || pair[1] >= type.getRank())
          return module.emitError("invalid constraint axis");
        int64_t id = start.at(arg) + pair[1];
        if (!declared.insert(id).second)
          return module.emitError("duplicate constraint axis");
        if (first == -1)
          first = id;
        if (!axes.join(first, id) || !axes.bounds[axes.root(first)].intersect(constraint))
          return module.emitError("incompatible constraint for ") << symbol;
      }
      symbols[{program->entry.getOperation(), symbol}] = first;
    }
  }

  for (Operation *op : index.operations) {
    if (isa<source::OnnxOp>(op)) {
      auto parent = op->getParentOfType<func::FuncOp>();
      for (OpResult result : op->getResults()) {
        auto ranked = dyn_cast<RankedTensorType>(result.getType());
        if (!ranked)
          continue;
        auto names = source::dimensionNames(result);
        if (names.size() != size_t(ranked.getRank()))
          continue; // The source verifier diagnoses malformed result records.
        for (auto [axis, name] : llvm::enumerate(names)) {
          if (!name)
            continue;
          auto key = std::make_pair(parent.getOperation(), name);
          int64_t id = start.at(result) + axis;
          auto first = symbols.try_emplace(key, id);
          if (!axes.join(first.first->second, id))
            return op->emitError("conflicting result symbol ") << name;
        }
      }
    }
    if (!sameShape(op) || op->getNumResults() != 1)
      continue;
    Value out = op->getResult(0);
    auto type = dyn_cast<RankedTensorType>(out.getType());
    if (!type)
      continue;
    for (Value operand : op->getOperands()) {
      auto input = dyn_cast<RankedTensorType>(operand.getType());
      if (!input && isa<UnrankedTensorType>(operand.getType()))
        continue;
      if (!input || input.getRank() != type.getRank())
        return op->emitOpError("incompatible ranked elementwise operands");
      for (int64_t axis = 0; axis < type.getRank(); ++axis)
        if (!axes.join(start.at(operand) + axis, start.at(out) + axis))
          return op->emitOpError("incompatible constraint at elementwise axis ") << axis;
    }
  }
  for (auto &pair : symbols)
    facts.names[axes.root(pair.second)].push_back(pair.first.second);
  for (auto &pair : facts.names)
    llvm::sort(pair.second, [](StringAttr a, StringAttr b) { return a.getValue() < b.getValue(); });
  for (auto &dim : facts.dimensions) {
    dim.representative = axes.root(dim.representative);
    auto bounds = axes.bounds[dim.representative];
    dim.min = bounds.lo;
    dim.max = bounds.hi;
    dim.multiple = bounds.multiple;
  }
  return facts;
}

DictionaryAttr ShapeFacts::encode(MLIRContext *context, int64_t revision) const {
  Builder b(context);
  SmallVector<Attribute> entries;
  for (auto dim : dimensions)
    entries.push_back(b.getDenseI64ArrayAttr({dim.value, dim.axis, dim.representative, dim.min, dim.max, dim.multiple}));
  return b.getDictionaryAttr({b.getNamedAttr("dimensions", b.getArrayAttr(entries)),
                              b.getNamedAttr("revision", b.getI64IntegerAttr(revision))});
}

LogicalResult verifyFacts(ModuleOp module, const GraphIndex &index, const Program &program) {
  auto facts = ShapeFacts::infer(module, index);
  if (failed(facts))
    return failure();
  if (!module->hasAttr("tsp.facts")) {
    if (program.level != Level::Semantic && !facts->dimensions.empty())
      return module.emitError("missing dimension facts");
    return success();
  }
  auto actual = module->getAttrOfType<DictionaryAttr>("tsp.facts");
  auto expected = facts->encode(module.getContext(), program.revision);
  if (!actual || actual.get("revision") != expected.get("revision"))
    return module.emitError("stale fact revision");
  if (actual != expected)
    return module.emitError("inconsistent derived dimensions");
  return success();
}
} // namespace tspc::ir
