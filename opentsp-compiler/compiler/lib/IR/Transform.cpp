#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Transform.h"
#include "tspc/IR/Optimize.h"
#include "tspc/IR/Facts.h"
#include "mlir/Bytecode/BytecodeReader.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/MemoryBufferRef.h"
#include <limits>

using namespace mlir;
namespace tspc::ir {
namespace {

bool eligible(Operation *op, DictionaryAttr rule) {
  auto kind = rule.getAs<StringAttr>("strategy");
  if (auto tokens = rule.getAs<ArrayAttr>("tokens"); tokens && !tokens.empty())
    return false;
  return !op->getNumRegions() && op->getNumResults() && rule.getAs<ArrayAttr>("effects").empty() &&
         (kind == "elementwise" || kind == "coordinate-map" || kind == "constant") && rule.getAs<StringAttr>("policy") == "strict";
}

bool sameOperation(Operation *a, Operation *b) {
  return a->getName() == b->getName() && a->getAttrDictionary() == b->getAttrDictionary() &&
         a->getNumOperands() == b->getNumOperands() && a->getResultTypes() == b->getResultTypes() &&
         a->getNumRegions() == b->getNumRegions() && a->getNumSuccessors() == b->getNumSuccessors();
}

using Origins = SmallVector<SmallVector<Attribute, 1>>;

Origins collectOrigins(ArrayAttr oldRules, ArrayRef<int64_t> nodes, size_t count) {
  Origins origins(count);
  for (auto [i, n] : llvm::enumerate(nodes)) {
    auto old = cast<DictionaryAttr>(oldRules[i]).getAs<ArrayAttr>("origins");
    origins[n].append(old.begin(), old.end());
  }
  return origins;
}

// Check block and argument correspondence without consulting the producer's
// candidate table or its choice of representatives.
LogicalResult matchRegions(Operation *source, Operation *dest, DenseMap<Block *, Block *> &blocks) {
  if (source->getNumRegions() != dest->getNumRegions())
    return dest->emitOpError("changed region count");
  for (auto [a, b] : llvm::zip(source->getRegions(), dest->getRegions())) {
    if (a.getBlocks().size() != b.getBlocks().size())
      return dest->emitOpError("changed region block count");
    for (auto [oldBlock, block] : llvm::zip(a, b)) {
      if (oldBlock.getArgumentTypes() != block.getArgumentTypes())
        return dest->emitOpError("changed region argument types");
      blocks.try_emplace(&oldBlock, &block);
    }
  }
  return success();
}

LogicalResult verifyMaps(ModuleOp prior, ModuleOp next, const GraphIndex &old, const GraphIndex &now,
                         ArrayRef<int64_t> nodes, ArrayRef<int64_t> values) {
  if (nodes.size() != old.operations.size() || values.size() != old.values.size())
    return next.emitError("incomplete transformation map");
  if (prior->getAttr("tsp.lowering") != next->getAttr("tsp.lowering"))
    return next.emitError("transformation changed structured lowering witness");
  if (prior->getAttr("tsp.opt_parent") != next->getAttr("tsp.opt_parent"))
    return next.emitError("transformation changed optimization predecessor");
  for (auto module : {prior, next})
    for (auto attr : module->getAttrs())
      if (attr.getName().getValue().starts_with("tsp_source.") &&
          prior->getAttr(attr.getName()) != next->getAttr(attr.getName()))
        return next.emitError("transformation changed lowering source binding");
  if (prior->getAttr("tsp.constraints") != next->getAttr("tsp.constraints"))
    return next.emitError("transformation changed shape obligations");
  DenseMap<Block *, Block *> blocks;
  auto before = prior.getOps<func::FuncOp>(), after = next.getOps<func::FuncOp>();
  if (std::distance(before.begin(), before.end()) != std::distance(after.begin(), after.end()))
    return next.emitError("transformation changed function count");
  for (auto [a, b] : llvm::zip(before, after)) {
    if (!sameOperation(a, b) || failed(matchRegions(a, b, blocks)))
      return next.emitError("transformation changed function contract");
  }
  auto rules = prior->getAttrOfType<ArrayAttr>("tsp.rules");
  SmallVector<int64_t> first;
  for (auto [i, n] : llvm::enumerate(nodes)) {
    if (n < 0 || uint64_t(n) >= now.operations.size() || uint64_t(n) > first.size())
      return next.emitError("invalid operation correspondence");
    auto *a = old.operations[i], *b = now.operations[n];
    if (!sameOperation(a, b) || blocks.lookup(a->getBlock()) != b->getBlock())
      return next.emitError("changed operation correspondence at node ") << i;
    if (uint64_t(n) == first.size()) {
      first.push_back(i);
      if (failed(matchRegions(a, b, blocks)))
        return failure();
    } else if (!eligible(a, cast<DictionaryAttr>(rules[i])) ||
               !eligible(old.operations[first[n]], cast<DictionaryAttr>(rules[first[n]]))) {
      return next.emitError("effectful operation correspondence");
    }
  }
  if (first.size() != now.operations.size())
    return next.emitError("incomplete operation correspondence");
  for (auto [i, v] : llvm::enumerate(old.values)) {
    Value expected;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto *block = blocks.lookup(arg.getOwner());
      if (!block || arg.getArgNumber() >= block->getNumArguments())
        return next.emitError("invalid value correspondence for block argument");
      expected = block->getArgument(arg.getArgNumber());
    } else {
      auto result = cast<OpResult>(v);
      expected = now.operations[nodes[old.nodes.at(result.getOwner())]]->getResult(result.getResultNumber());
    }
    if (values[i] != now.ids.at(expected))
      return next.emitError("invalid value correspondence at result ") << i;
  }
  // Validate definitions before uses so a forged map is diagnosed at the
  // producer even when a later operand also disagrees.
  for (auto [i, n] : llvm::enumerate(nodes)) {
    auto *a = old.operations[i], *b = now.operations[n];
    for (auto [slot, operand] : llvm::enumerate(a->getOperands()))
      if (values[old.ids.at(operand)] != now.ids.at(b->getOperand(slot)))
        return next.emitError("changed operand correspondence at node ") << i << ", slot " << slot;
  }
  return success();
}

// Translate the old effects independently of the new SSA effect analysis.
// The latter is run by the verifier before publishing the candidate.
ArrayAttr remapRules(Builder &b, ArrayAttr old, const TransformMap &map, size_t count) {
  auto origins = collectOrigins(old, map.nodes, count);
  SmallVector<Attribute> result;
  for (auto [i, n] : llvm::enumerate(map.nodes)) {
    if (uint64_t(n) != result.size())
      continue;
    auto rule = cast<DictionaryAttr>(old[i]);
    NamedAttrList attrs(rule);
    attrs.set("origins", b.getArrayAttr(origins[n]));
    SmallVector<Attribute> effects;
    for (auto item : rule.getAs<ArrayAttr>("effects")) {
      auto e = cast<DenseI64ArrayAttr>(item);
      effects.push_back(b.getDenseI64ArrayAttr({map.values[e[0]], map.values[e[1]], map.values[e[2]]}));
    }
    attrs.set("effects", b.getArrayAttr(effects));
    result.push_back(b.getDictionaryAttr(attrs));
  }
  return b.getArrayAttr(result);
}
} // namespace

FailureOr<ArrayAttr> verifyTransform(ModuleOp module, const GraphIndex &current) {
  auto record = module->getAttrOfType<DictionaryAttr>("tsp.transform");
  auto witness = record ? record.getAs<StringAttr>("parent") : StringAttr();
  if (!witness)
    return module.emitError("missing transformation witness");
  auto nodes = record.getAs<DenseI64ArrayAttr>("nodes");
  auto values = record.getAs<DenseI64ArrayAttr>("values");
  if (!nodes || !values || record.getAs<StringAttr>("kind") != "cse" || record.size() != 4)
    return module.emitError("malformed transformation map");
  Block contents;
  llvm::MemoryBufferRef bytes(witness.getValue(), "IR-1 predecessor");
  ParserConfig config(module.getContext(), /*verifyAfterParse=*/false);
  if (!isBytecode(bytes) || failed(readBytecodeFile(bytes, &contents, config)) ||
      !llvm::hasSingleElement(contents) || !isa<ModuleOp>(contents.front()))
    return module.emitError("invalid transformation witness");
  auto oldModule = cast<ModuleOp>(contents.front());
  auto old = Program::read(oldModule), now = Program::read(module);
  if (failed(old) || failed(now) || old->level != Level::Structured || oldModule->hasAttr("tsp.transform") ||
      old->source != now->source || old->entry.getSymName() != now->entry.getSymName() ||
      old->revision != now->revision - (now->level == Level::Distributed ? 2 : 1) || failed(verify(oldModule)))
    return module.emitError("stale transformation witness");
  auto prior = GraphIndex::build(oldModule);
  if (failed(prior) || failed(verifyMaps(oldModule, module, *prior, current, nodes.asArrayRef(), values.asArrayRef())))
    return failure();
  auto all = collectOrigins(oldModule->getAttrOfType<ArrayAttr>("tsp.rules"), nodes.asArrayRef(), current.operations.size());
  Builder b(module);
  SmallVector<Attribute> origins;
  for (auto &entries : all)
    origins.push_back(b.getArrayAttr(entries));
  return b.getArrayAttr(origins);
}

LogicalResult mergeProducers(ModuleOp module) {
  if (failed(verify(module)))
    return failure();
  auto program = Program::read(module);
  if (failed(program))
    return failure();
  if (program->level != Level::Structured)
    return module.emitError("expected a structured program for producer merging");
  if (module->hasAttr("tsp.transform"))
    return success();

  OwningOpRef<ModuleOp> next = module.clone();
  auto original = GraphIndex::build(*next);
  if (failed(original))
    return failure();
  auto rules = module->getAttrOfType<ArrayAttr>("tsp.rules");
  DenseMap<size_t, SmallVector<Operation *, 1>> leaders;
  auto representatives = original->operations;
  auto aliases = original->values;
  bool changed = false;
  for (auto [i, op] : llvm::enumerate(original->operations)) {
    if (!eligible(op, cast<DictionaryAttr>(rules[i])))
      continue;
    auto key = llvm::hash_combine(op->getBlock(), op->getName().getIdentifier(), op->getAttrDictionary());
    for (Value operand : op->getOperands())
      key = llvm::hash_combine(key, operand);
    auto &bucket = leaders[size_t(key)];
    auto it = llvm::find_if(bucket, [&](Operation *leader) {
      return sameOperation(leader, op) && llvm::equal(leader->getOperands(), op->getOperands());
    });
    if (it == bucket.end()) {
      bucket.push_back(op);
      continue;
    }
    auto *leader = *it;
    representatives[i] = leader;
    for (auto [result, replacement] : llvm::zip(op->getResults(), leader->getResults())) {
      aliases[original->ids.at(result)] = replacement;
      result.replaceAllUsesWith(replacement);
    }
    op->erase();
    changed = true;
  }
  if (!changed)
    return success();
  if (program->revision == std::numeric_limits<int64_t>::max())
    return module.emitError("no successor revision available for merge");
  auto index = GraphIndex::build(*next);
  if (failed(index))
    return failure();
  TransformMap map;
  for (Operation *op : representatives)
    map.nodes.push_back(index->nodes.at(op));
  for (Value v : aliases)
    map.values.push_back(index->ids.at(v));
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  if (failed(writeBytecodeToFile(module, stream)))
    return module.emitError("cannot retain transformation witness");
  Builder b(module);
  int64_t revision = program->revision + 1;
  NamedAttrList desc(module->getAttrOfType<DictionaryAttr>("tsp.program"));
  desc.set("revision", b.getI64IntegerAttr(revision));
  (*next)->setAttr("tsp.graph", index->encode(module.getContext(), revision));
  (*next)->setAttr("tsp.program", b.getDictionaryAttr(desc));
  (*next)->setAttr("tsp.rules", remapRules(b, rules, map, index->operations.size()));
  (*next)->setAttr("tsp.transform", b.getDictionaryAttr({
      b.getNamedAttr("kind", b.getStringAttr("cse")), b.getNamedAttr("parent", b.getStringAttr(bytes)),
      b.getNamedAttr("nodes", b.getDenseI64ArrayAttr(map.nodes)), b.getNamedAttr("values", b.getDenseI64ArrayAttr(map.values))}));
  if (module->hasAttr("tsp.facts")) {
    auto facts = ShapeFacts::infer(*next, *index);
    if (failed(facts))
      return failure();
    (*next)->setAttr("tsp.facts", facts->encode(module.getContext(), revision));
  }
  if (failed(verify(*next)))
    return failure();
  module->setAttrs((*next)->getAttrs());
  module.getBodyRegion().takeBody(next->getBodyRegion());
  return success();
}

namespace {
struct MergePass final : PassWrapper<MergePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MergePass)
  StringRef getArgument() const override { return "tsp-merge"; }
  StringRef getDescription() const override { return "Merge equal pure producers with a checked source correspondence"; }
  void runOnOperation() override {
    if (failed(trapPoisonedProvider(getOperation(), "merge")) || failed(mergeProducers(getOperation())))
      signalPassFailure();
  }
};
} // namespace
std::unique_ptr<Pass> createMergePass() { return std::make_unique<MergePass>(); }
void registerMergePass() { PassRegistration<MergePass>(); }
} // namespace tspc::ir
