#include "tspc/IR/Legalization.h"
#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Transform.h"
#include "tspc/IR/Facts.h"
#include "tspc/IR/Structured.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringSwitch.h"
#include <limits>

using namespace mlir;

namespace tspc::ir {

// Only operations with a defined reference strategy can cross this boundary.
// The operations retain their full MLIR types, operands and numerical attrs.
StringRef structuredStrategy(StringRef name) {
  return llvm::StringSwitch<StringRef>(name)
      .Cases({"func.return", "scf.yield", "stablehlo.return"}, "return")
      .Cases({"arith.constant", "stablehlo.constant"}, "constant")
      .Cases({"scf.if", "stablehlo.if"}, "branch")
      .Case("func.call", "call")
      .Cases({"stablehlo.exp2", "stablehlo.log2", "stablehlo.fma", "stablehlo.map"}, "coordinate-map")
      .Cases({"stablehlo.einsum", "stablehlo.unary_einsum"}, "contraction")
      .Cases({"stablehlo.collective_reduce", "stablehlo.cross-replica-sum", "stablehlo.recv",
              "stablehlo.send"}, "rank-events")
      .Cases({"stablehlo.async_start", "stablehlo.async_done", "stablehlo.after_all",
              "stablehlo.create_token"}, "ordered-event")
      .Cases({"stablehlo.infeed", "stablehlo.outfeed"}, "stream-event")
      .Case("stablehlo.optimization_barrier", "barrier")
      .Case("stablehlo.torch_index_select", "indexed")
      .Case("tsp_struct.yield", "return")
      .Case("tsp_struct.container", "container")
      .Case("tsp_struct.random", "random")
      .Case("tsp_struct.recurrence", "recurrence")
      .Case("tsp_struct.transform", "transform")
      .Case("tsp_struct.text", "text")
      .Case("tsp_struct.estimator", "estimator")
      .Case("tsp_struct.gradient", "gradient")
      .Case("tsp_struct.branch", "branch")
      .Case("tsp_struct.loop", "loop")
      .Case("tsp_struct.scan", "scan")
      .Case("tsp_struct.sequence_map", "sequence_map")
      .Case("tsp_struct.attention", "attention")
      .Case("tsp_struct.map", "coordinate-map")
      .Case("tsp_struct.literal", "literal")
      .Case("tsp_struct.generate", "generate")
      .Case("tsp_struct.reindex", "reindex")
      .Case("tsp_struct.fold", "fold")
      .Case("tsp_struct.indexed", "indexed")
      .Case("tsp_struct.contract", "contraction")
      .Case("tsp_struct.window", "window")
      .Case("tsp_struct.normalize", "normalize")
      .Case("tsp_struct.quantize", "quantize")
      .Case("tsp_struct.iterate", "typed-iteration")
      .Case("tsp_struct.specialize", "constant")
      .Case("tsp_struct.collective", "rank-events")
      .Case("tsp_struct.serving", "serving-stages")
      .Case("stablehlo.while", "while-carry")
      .Case("stablehlo.case", "branch")
      .Cases({"stablehlo.dot", "stablehlo.dot_general"}, "contraction")
      .Cases({"stablehlo.reduce", "stablehlo.reduce_precision", "stablehlo.select_and_scatter"}, "fold")
      .Cases({"stablehlo.convolution", "stablehlo.reduce_window", "stablehlo.dynamic_conv"}, "window")
      .Cases({"stablehlo.scatter", "stablehlo.gather", "stablehlo.dynamic_gather",
              "stablehlo.dynamic_slice", "stablehlo.dynamic_update_slice", "stablehlo.sort"}, "indexed")
      .Cases({"stablehlo.broadcast_in_dim", "stablehlo.dynamic_broadcast_in_dim", "stablehlo.reshape",
              "stablehlo.dynamic_reshape", "stablehlo.transpose", "stablehlo.concatenate", "stablehlo.pad",
              "stablehlo.dynamic_pad", "stablehlo.reverse", "stablehlo.slice", "stablehlo.real_dynamic_slice",
              "stablehlo.bitcast_convert", "stablehlo.broadcast"}, "reindex")
      .Cases({"stablehlo.iota", "stablehlo.dynamic_iota", "stablehlo.get_dimension_size",
              "stablehlo.set_dimension_size"}, "generate")
      .Cases({"stablehlo.abs", "stablehlo.and", "stablehlo.atan2", "stablehlo.cbrt", "stablehlo.ceil",
              "stablehlo.clamp", "stablehlo.compare", "stablehlo.complex", "stablehlo.convert",
              "stablehlo.cosine", "stablehlo.count_leading_zeros", "stablehlo.divide", "stablehlo.exponential",
              "stablehlo.exponential_minus_one", "stablehlo.floor", "stablehlo.imag", "stablehlo.is_finite",
              "stablehlo.log", "stablehlo.log_plus_one", "stablehlo.logistic", "stablehlo.maximum",
              "stablehlo.minimum", "stablehlo.negate", "stablehlo.not", "stablehlo.or", "stablehlo.popcnt",
              "stablehlo.power", "stablehlo.real", "stablehlo.remainder", "stablehlo.round_nearest_afz",
              "stablehlo.round_nearest_even", "stablehlo.rsqrt", "stablehlo.select", "stablehlo.shift_left",
              "stablehlo.shift_right_arithmetic", "stablehlo.shift_right_logical", "stablehlo.sign",
              "stablehlo.sine", "stablehlo.sqrt", "stablehlo.tan", "stablehlo.tanh", "stablehlo.xor"},
              "coordinate-map")
      .Cases({"stablehlo.uniform_quantize", "stablehlo.uniform_dequantize"}, "quantize")
      .Cases({"stablehlo.batch_norm_training", "stablehlo.batch_norm_inference",
              "stablehlo.batch_norm_grad"}, "normalize")
      .Cases({"stablehlo.tuple", "stablehlo.get_tuple_element"}, "container")
      .Cases({"stablehlo.cholesky", "stablehlo.triangular_solve"}, "triangular")
      .Case("stablehlo.fft", "transform")
      .Cases({"stablehlo.rng", "stablehlo.rng_bit_generator"}, "random")
      .Cases({"stablehlo.all_gather", "stablehlo.all_reduce", "stablehlo.reduce_scatter",
              "stablehlo.all_to_all", "stablehlo.collective_broadcast", "stablehlo.collective_permute",
              "stablehlo.partition_id", "stablehlo.replica_id"}, "rank-events")
      .Case("tensor.extract", "read")
      .Case("tensor.insert", "update")
      .Cases({"arith.addi", "arith.subi", "arith.muli", "arith.addf", "arith.subf", "arith.mulf",
              "stablehlo.add", "stablehlo.subtract", "stablehlo.multiply"}, "elementwise")
      .Default("");
}

InventoryAccounting structuredAccounting(StringRef name) {
  if (name == "stablehlo.custom_call")
    return {"excluded", "opaque-external",
            "Unresolved custom_call has no portable executable semantics without an explicit contract"};
  if (name == "stablehlo.composite")
    return {"supported", "versioned-composite",
            "Lowered via explicit versioned composite contract"};
  if (StringRef strategy = structuredStrategy(name); !strategy.empty())
    return {"supported", strategy,
            ("Lowered or verified under structured strategy '" + strategy + "'").str()};
  return {"excluded", "unrouted-dialect-op",
          ("No structured lowering strategy registered for '" + name + "'").str()};
}

namespace {
StringRef referenceStrategy(Operation *op) {
  return structuredStrategy(op->getName().getStringRef());
}

// Access tokens number semantic resources and logical versions. The older
// effects field identifies SSA definitions and follows the SSA merge map.
// Only the operation owning a token changes when node IDs are remapped.
struct Tokens {
  SmallVector<SmallVector<Attribute, 1>> records;

  static FailureOr<Tokens> build(ModuleOp module, size_t count) {
    Tokens tokens;
    auto lowering = module->getAttrOfType<DictionaryAttr>("tsp.lowering");
    if (!lowering)
      return tokens;
    tokens.records.resize(count);
    Builder b(module);
    auto facts = lowering.getAs<DictionaryAttr>("contract");
    if (!facts) {
      module.emitError("malformed structured lowering contract");
      return failure();
    }
    auto transform = module->getAttrOfType<DictionaryAttr>("tsp.transform");
    auto remap = transform ? transform.getAs<DenseI64ArrayAttr>("nodes") : DenseI64ArrayAttr();
    for (auto key : {"state_accesses", "communicator_accesses", "random_streams"}) {
      Attribute rawAttr = facts.get(key);
      if (!rawAttr)
        continue;
      auto accesses = dyn_cast<ArrayAttr>(rawAttr);
      if (!accesses) {
        module.emitError("malformed contract ") << key << " array";
        return failure();
      }
      for (auto attr : accesses) {
        auto arr = dyn_cast<DenseI64ArrayAttr>(attr);
        if (!arr || arr.empty()) {
          module.emitError("malformed structured access token in ") << key;
          return failure();
        }
        auto row = arr.asArrayRef();
        int64_t rawNode = row.front();
        int64_t node = rawNode;
        if (remap) {
          if (rawNode < 0 || rawNode >= remap.size()) {
            module.emitError("out-of-bounds remapped token node index in ") << key << ": " << rawNode;
            return failure();
          }
          node = remap[rawNode];
        }
        if (node < 0 || size_t(node) >= count) {
          module.emitError("out-of-bounds structured token node index in ") << key << ": " << node;
          return failure();
        }
        tokens.records[node].push_back(b.getDenseI64ArrayAttr(row.drop_front()));
      }
    }
    return tokens;
  }
};

struct StateVersions {
  const GraphIndex &index;
  llvm::DenseMap<Value, SmallVector<int64_t, 1>> resources;

  explicit StateVersions(const GraphIndex &index) : index(index) {
    for (Value value : index.values) {
      auto arg = dyn_cast<BlockArgument>(value);
      if (!arg)
        continue;
      auto fn = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
      if (!fn || arg.getOwner() != &fn.front())
        continue;
      auto signature = fn->getAttrOfType<DictionaryAttr>("tsp.signature");
      auto ports = signature ? signature.getAs<ArrayAttr>("inputs") : ArrayAttr();
      if (!ports || arg.getArgNumber() >= ports.size())
        continue;
      auto port = dyn_cast<DictionaryAttr>(ports[arg.getArgNumber()]);
      if (port && port.getAs<StringAttr>("role") == "state")
        resources[value].push_back(index.ids.at(value));
    }

    // Follow versions across yields before tagging reads. Parent results
    // precede their branch bodies in GraphIndex, so a forward scan would see
    // an uninitialized result on nested joins. Propagate each possible root
    // once. The executed arm determines the selected version at runtime.
    llvm::DenseMap<Value, SmallVector<Value, 1>> successors;
    for (auto *op : index.operations) {
      auto strategy = referenceStrategy(op);
      if (strategy == "update" && op->getNumOperands() >= 2 && op->getNumResults() == 1)
        successors[op->getOperand(1)].push_back(op->getResult(0));
      if (strategy == "branch") {
        for (auto &region : op->getRegions()) {
          for (auto &block : region) {
            if (block.empty() || block.back().getNumOperands() != op->getNumResults())
              continue; // Invalid arms are diagnosed by the operation verifier.
            for (auto [from, to] : llvm::zip(block.back().getOperands(), op->getResults()))
              successors[from].push_back(to);
          }
        }
      }
    }
    SmallVector<std::pair<Value, int64_t>> work;
    for (const auto &entry : resources)
      work.emplace_back(entry.first, entry.second.front());
    while (!work.empty()) {
      auto [from, root] = work.pop_back_val();
      auto it = successors.find(from);
      if (it == successors.end())
        continue;
      for (Value to : it->second) {
        auto &roots = resources[to];
        if (!llvm::is_contained(roots, root)) {
          roots.push_back(root);
          work.emplace_back(to, root);
        }
      }
    }
    for (auto &entry : resources) {
      llvm::sort(entry.second);
    }
  }

  // Use SSA identities for versions. A read of an older version remains a
  // dependency on that version, even when encountered after an update.
  ArrayAttr effects(Operation *op, StringRef strategy, Builder &b) {
    SmallVector<Attribute> effects;
    if (strategy == "return")
      return b.getArrayAttr({});
    for (auto [slot, operand] : llvm::enumerate(op->getOperands())) {
      auto it = resources.find(operand);
      if (it == resources.end())
        continue;
      int64_t before = index.ids.at(operand), after = before;
      if (strategy == "update" && slot == 1 && op->getNumResults() == 1)
        after = index.ids.at(op->getResult(0));
      for (int64_t resource : it->second)
        effects.push_back(b.getDenseI64ArrayAttr({resource, before, after}));
    }
    return b.getArrayAttr(effects);
  }
};

LogicalResult checkOrigins(Operation *op, ArrayAttr origins, int64_t scope, int64_t node) {
  SmallVector<bool> covered(op->getNumResults());
  if (!origins || origins.empty())
    return op->emitOpError("missing result origin");
  for (auto item : origins) {
    auto tuple = dyn_cast<DenseI64ArrayAttr>(item);
    if (!tuple || tuple.size() != 4 || tuple[0] < 0 || tuple[1] < 0)
      return op->emitOpError("invalid origin tuple");
    if (tuple[0] != scope || tuple[1] != node || tuple[2] != sourceResult(op, tuple[3]))
      return op->emitOpError("invalid origin for unchanged source operation");
    if (covered.empty() && tuple[2] == -1 && tuple[3] == -1)
      continue;
    if (tuple[2] < 0 || tuple[3] < 0 || uint64_t(tuple[3]) >= covered.size())
      return op->emitOpError("invalid origin result");
    if (covered[tuple[3]])
      return op->emitOpError("duplicate origin result");
    covered[tuple[3]] = true;
  }
  if (covered.empty() && origins.size() != 1)
    return op->emitOpError("duplicate terminator origin");
  if (llvm::is_contained(covered, false))
    return op->emitOpError("missing result origin");
  return success();
}

} // namespace

LogicalResult verifyStructured(ModuleOp module, const GraphIndex &index) {
  auto rules = module->getAttrOfType<ArrayAttr>("tsp.rules");
  if (!rules || rules.size() != index.operations.size())
    return module.emitError("structured IR requires operation rules for every node");
  Builder b(module);
  StateVersions state(index);
  ArrayAttr ancestry;
  if (module->hasAttr("tsp.transform")) {
    auto checked = verifyTransform(module, index);
    if (failed(checked))
      return failure();
    ancestry = *checked;
  }
  auto tokensOr = Tokens::build(module, index.operations.size());
  if (failed(tokensOr))
    return failure();
  Tokens &tokens = *tokensOr;
  llvm::DenseMap<Region *, int64_t> scopes;
  for (auto [i, op] : llvm::enumerate(index.operations)) {
    auto rule = dyn_cast<DictionaryAttr>(rules[i]);
    if (!rule || rule.size() != (tokens.records.empty() ? 4 : 5))
      return op->emitOpError("malformed structured rule");
    auto scope = scopes.try_emplace(op->getParentRegion(), scopes.size()).first->second;
    if (ancestry) {
      if (rule.getAs<ArrayAttr>("origins") != ancestry[i])
        return op->emitOpError("inconsistent merged origins");
    } else if (failed(checkOrigins(op, rule.getAs<ArrayAttr>("origins"), scope, i))) {
      return failure();
    }
    StringRef strategy = referenceStrategy(op);
    if (strategy.empty() || rule.getAs<StringAttr>("strategy") != strategy)
      return op->emitOpError("incorrect or missing reference strategy");
    if (rule.getAs<StringAttr>("policy") != "strict")
      return op->emitOpError("unsupported numerical policy");
    auto fp = op->getAttrOfType<arith::FastMathFlagsAttr>("fastmath");
    auto overflow = op->getAttrOfType<arith::IntegerOverflowFlagsAttr>("overflowFlags");
    if ((fp && fp.getValue() != arith::FastMathFlags::none) ||
        (overflow && overflow.getValue() != arith::IntegerOverflowFlags::none))
      return op->emitOpError("flags contradict strict arithmetic");
    if (!tokens.records.empty() && rule.getAs<ArrayAttr>("tokens") != b.getArrayAttr(tokens.records[i]))
      return op->emitOpError("invalid structured state or communication token");
    if (rule.getAs<ArrayAttr>("effects") != state.effects(op, strategy, b))
      return op->emitOpError("inconsistent state effect");
  }
  return success();
}

namespace {

struct StructurePass final : PassWrapper<StructurePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StructurePass)
  void getDependentDialects(DialectRegistry &registry) const override { registerKernelDialect(registry); }
  StringRef getArgument() const override { return "tsp-structure"; }
  StringRef getDescription() const override { return "Bind native reference rules and verify the IR-1 transition"; }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto program = Program::read(module);
    if (failed(program))
      return signalPassFailure();
    if (program->level != Level::Semantic || program->revision == std::numeric_limits<int64_t>::max()) {
      module.emitError("expected an IR-0 program with an available successor revision");
      return signalPassFailure();
    }
    auto source = GraphIndex::build(module);
    if (failed(source))
      return signalPassFailure();
    auto next = legalize(module, *source);
    if (!next)
      return signalPassFailure();
    if (failed(restampStructured(*next, program->revision + 1)))
      return signalPassFailure();
    if (failed(verify(*next)))
      return signalPassFailure();
    module->setAttrs((*next)->getAttrs());
    module.getBodyRegion().takeBody(next->getBodyRegion());
  }
};

} // namespace

LogicalResult restampStructured(ModuleOp module, int64_t revision) {
  auto index = GraphIndex::build(module);
  if (failed(index))
    return failure();
  Builder b(module);
  StateVersions state(*index);
  auto tokensOr = Tokens::build(module, index->operations.size());
  if (failed(tokensOr))
    return failure();
  Tokens &tokens = *tokensOr;
  SmallVector<Attribute> rules;
  llvm::DenseMap<Region *, int64_t> scopes;
  for (auto [node, op] : llvm::enumerate(index->operations)) {
    auto strategy = referenceStrategy(op);
    if (strategy.empty())
      return op->emitOpError("no registered reference strategy");
    auto scope = scopes.try_emplace(op->getParentRegion(), scopes.size()).first->second;
    SmallVector<Attribute> origins;
    for (int64_t i = op->getNumResults() ? 0 : -1; i < op->getNumResults(); ++i)
      origins.push_back(b.getDenseI64ArrayAttr({scope, int64_t(node), sourceResult(op, i), i}));
    NamedAttrList fields;
    fields.set("origins", b.getArrayAttr(origins));
    fields.set("strategy", b.getStringAttr(strategy));
    fields.set("policy", b.getStringAttr("strict"));
    fields.set("effects", state.effects(op, strategy, b));
    if (!tokens.records.empty())
      fields.set("tokens", b.getArrayAttr(tokens.records[node]));
    rules.push_back(fields.getDictionary(module.getContext()));
  }
  auto facts = ShapeFacts::infer(module, *index);
  if (failed(facts))
    return failure();
  auto graph = index->encode(module.getContext(), revision);
  NamedAttrList desc(module->getAttrOfType<DictionaryAttr>("tsp.program"));
  desc.set("level", b.getI64IntegerAttr(int64_t(Level::Structured)));
  desc.set("revision", b.getI64IntegerAttr(revision));
  module->setAttr("tsp.program", b.getDictionaryAttr(desc));
  module->setAttr("tsp.graph", graph);
  module->setAttr("tsp.rules", b.getArrayAttr(rules));
  if (!facts->dimensions.empty() || module->hasAttr("tsp.facts"))
    module->setAttr("tsp.facts", facts->encode(module.getContext(), revision));
  return success();
}

std::unique_ptr<Pass> createStructurePass() { return std::make_unique<StructurePass>(); }
void registerStructurePass() { PassRegistration<StructurePass>(); }

} // namespace tspc::ir
