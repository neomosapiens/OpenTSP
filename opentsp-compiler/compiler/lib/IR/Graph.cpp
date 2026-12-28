#include "tspc/IR/Graph.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace tspc::ir {
namespace {

void numberRegion(Region &region, GraphIndex &index) {
  auto define = [&](Value value) {
    index.ids.try_emplace(value, index.values.size());
    index.values.push_back(value);
  };
  for (auto &block : region) {
    for (Value arg : block.getArguments())
      define(arg);
    for (auto &op : block) {
      index.nodes.try_emplace(&op, index.operations.size());
      index.operations.push_back(&op);
      for (Value result : op.getResults())
        define(result);
      for (auto &child : op.getRegions())
        numberRegion(child, index);
    }
  }
}

struct IndexPass final : PassWrapper<IndexPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(IndexPass)
  StringRef getArgument() const override { return "tsp-index"; }
  StringRef getDescription() const override { return "Materialize ordered uses and lexical region captures"; }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto program = Program::read(module);
    if (failed(program))
      return signalPassFailure();
    auto index = GraphIndex::build(module);
    if (failed(index))
      return signalPassFailure();
    module->setAttr("tsp.graph", index->encode(&getContext(), program->revision));
  }
};

} // namespace

FailureOr<GraphIndex> GraphIndex::build(ModuleOp module) {
  GraphIndex index;
  index.owner = module;
  index.stamp = module->getAttr("tsp.program");
  index.structure.emplace(module);
  // Number definitions before following edges. Block order need not be
  // dominance order and nested regions can capture earlier definitions.
  for (auto fn : module.getOps<func::FuncOp>())
    numberRegion(fn.getBody(), index);
  for (auto [consumer, op] : llvm::enumerate(index.operations)) {
    for (auto [slot, value] : llvm::enumerate(op->getOperands())) {
      auto it = index.ids.find(value);
      if (it == index.ids.end())
        return op->emitError("unbound operand at slot ") << slot;
      Region *definition = value.getParentRegion();
      for (Region *r = op->getParentRegion(); r != definition; r = r->getParentRegion()) {
        auto parent = index.nodes.find(r->getParentOp());
        if (parent == index.nodes.end())
          return op->emitError("operand escapes its lexical scope at slot ") << slot;
        index.captures.push_back({parent->second, r->getRegionNumber(), int64_t(consumer), int64_t(slot), it->second});
      }
    }
  }
  return index;
}

bool GraphIndex::isCurrent() const {
  return owner && owner->getAttr("tsp.program") == stamp && structure &&
         *structure == OperationFingerPrint(owner);
}

DictionaryAttr GraphIndex::encode(MLIRContext *ctx, int64_t revision) const {
  if (!isCurrent() || ctx != owner->getContext())
    return {};
  Builder b(ctx);
  SmallVector<Attribute> types, names, uses, lifted, sourceInputs, constants;
  for (auto v : values)
    types.push_back(TypeAttr::get(v.getType()));
  for (auto [i, op] : llvm::enumerate(operations)) {
    // A slot omitted at source has no SSA operand. Its position and any
    // immutable payload must survive even when all SSA uses stay identical.
    if (auto slots = op->getAttrOfType<DictionaryAttr>("tsp.slots")) {
      if (auto inputs = slots.getAs<DenseI64ArrayAttr>("inputs")) {
        SmallVector<int64_t> row{int64_t(i)};
        row.append(inputs.asArrayRef().begin(), inputs.asArrayRef().end());
        sourceInputs.push_back(b.getDenseI64ArrayAttr(row));
      }
    }
    StringRef opName = op->getName().getStringRef();
    if (opName == "arith.constant" || opName == "stablehlo.constant") {
      if (auto value = op->getAttr("value"))
        constants.push_back(b.getDictionaryAttr({b.getNamedAttr("node", b.getI64IntegerAttr(i)),
                                                  b.getNamedAttr("value", value)}));
    } else if (opName == "tsp_source.literal") {
      NamedAttrList rec;
      rec.set("node", b.getI64IntegerAttr(i));
      for (StringRef k : {"identifier", "value", "sparse"})
        if (auto attr = op->getAttr(k))
          rec.set(k, attr);
      constants.push_back(rec.getDictionary(ctx));
    } else if (opName == "tsp_struct.literal") {
      NamedAttrList rec;
      rec.set("node", b.getI64IntegerAttr(i));
      for (StringRef k : {"identifier", "payload", "sparse"})
        if (auto attr = op->getAttr(k))
          rec.set(k, attr);
      constants.push_back(rec.getDictionary(ctx));
    }
    names.push_back(op->getName().getIdentifier());
    SmallVector<int64_t> operands;
    for (auto operand : op->getOperands())
      operands.push_back(ids.at(operand));
    uses.push_back(b.getDenseI64ArrayAttr(operands));
  }
  for (auto c : captures)
    lifted.push_back(b.getDenseI64ArrayAttr({c.parent, c.region, c.consumer, c.slot, c.value}));
  NamedAttrList entries({b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
                              b.getNamedAttr("operations", b.getArrayAttr(names)),
                              b.getNamedAttr("types", b.getArrayAttr(types)),
                              b.getNamedAttr("uses", b.getArrayAttr(uses)),
                              b.getNamedAttr("captures", b.getArrayAttr(lifted))});
  if (!sourceInputs.empty())
    entries.set("source_inputs", b.getArrayAttr(sourceInputs));
  if (!constants.empty())
    entries.set("constants", b.getArrayAttr(constants));
  return entries.getDictionary(ctx);
}

LogicalResult verifyGraph(ModuleOp module, Attribute attr) {
  auto program = Program::read(module);
  if (failed(program))
    return failure();
  auto graph = dyn_cast<DictionaryAttr>(attr);
  if (!graph || graph.get("revision") != Builder(module).getI64IntegerAttr(program->revision))
    return module.emitError("stale graph revision");
  auto index = GraphIndex::build(module);
  if (failed(index))
    return failure();
  auto actual = index->encode(module.getContext(), program->revision);
  if (actual.get("source_inputs") != graph.get("source_inputs"))
    return module.emitError("inconsistent source input slots");
  if (actual.get("constants") != graph.get("constants"))
    return module.emitError("inconsistent constant payload");
  for (auto field : actual)
    if (graph.get(field.getName()) != field.getValue())
      return module.emitError("inconsistent graph ") << field.getName().getValue();
  if (graph.size() != actual.size())
    return module.emitError("unexpected graph fields");
  return success();
}

void registerIndexPass() { PassRegistration<IndexPass>(); }
} // namespace tspc::ir
