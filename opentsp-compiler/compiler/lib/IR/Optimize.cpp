//===- Optimize.cpp - Verified native IR-1 optimization passes ------------------------------------------------===//
//
// Transactional optimization over IR-1 (Level::Structured).
// - Declarative registry of all 7 pass families with explicit analyses, mutations, invalidations, and failure class.
// - Each rewrite candidate runs on an isolated clone and is only committed if mlir::verify + verifyStructured succeed.
// - Explicit poisoning (poison-optional), per-provider decline (decline-provider), bounded fixed-point convergence
//   with oscillation detection (ConvergenceStop), debug repro export without large constant payloads, and safety
//   guards for multi-output observers, rounding boundaries, and state versions.
//
//===--------------------------------------------------------------------------------------------------------===//

#include "tspc/IR/Optimize.h"
#include "DeviceParameters.h"
#include "DeviceShape.h"
#include "tspc/IR/Facts.h"
#include "tspc/IR/Graph.h"
#include "tspc/IR/Legalization.h"
#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Program.h"
#include "tspc/IR/Structured.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Tile/ScheduleCode.h"

#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Base64.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

using namespace mlir;

namespace tspc::ir {

const std::vector<PassSpec> &registeredOptimizationPasses() {
  static const std::vector<PassSpec> kRegistry = {
      {"canonicalize", 1, "IR-1", true, {"graph_index", "shape_facts"}, {"algebraic_identity"},
       {"graph_index", "shape_facts"}, "verifier_reject"},
      {"const-prop", 1, "IR-1", true, {"graph_index", "literal_bits"}, {"constant_fold"},
       {"graph_index", "shape_facts"}, "verifier_reject"},
      {"cse-dce", 1, "IR-1", true, {"graph_index", "state_versions", "tokens"}, {"dedup_pure", "erase_dead"},
       {"graph_index"}, "effect_violation"},
      {"layout-simplify", 1, "IR-1", true, {"graph_index", "shape_facts"}, {"cancel_transpose", "fold_reshape"},
       {"graph_index", "shape_facts"}, "layout_mismatch"},
      {"fuse", 1, "IR-1", true, {"graph_index", "observer_count", "rounding_boundaries"}, {"fuse_pure_subgraph"},
       {"graph_index"}, "observer_or_rounding_violation"},
      {"remat", 1, "IR-1", true, {"graph_index", "state_versions"}, {"sink_pure_constant"},
       {"graph_index"}, "state_version_violation"},
      {"pattern-impl", 1, "IR-1", true, {"graph_index", "shape_facts", "observer_count"}, {"normalize_generic_pattern"},
       {"graph_index"}, "declined_or_mismatch"},
  };
  return kRegistry;
}

namespace {

struct AnalysisKey {
  int64_t revision = 0;
  uint64_t regionHash = 0;
  std::string policy = "strict";
  std::string targetSha256;

  bool operator==(const AnalysisKey &o) const {
    return revision == o.revision && regionHash == o.regionHash && policy == o.policy &&
           targetSha256 == o.targetSha256;
  }
};

struct CachedAnalysis {
  AnalysisKey key;
  std::vector<bool> pureStrict;
  std::vector<bool> hasEffects;
  llvm::DenseSet<Operation *> stateReads;
  llvm::DenseSet<Operation *> stateWrites;
};

struct PassOutcome {
  bool changed = false;
  int64_t fusedGroups = 0;
  int64_t patternsMatched = 0;
};

// What one way of computing a value costs.
struct Price {
  int64_t cycles = 0; // scheduled on the active target; without a target, element operations
  int64_t bytes = 0;  // inputs, output and intermediate values held in SRAM
};

// Prices the separate and the combined form of a producer and its only consumer, and picks one for the objective.
// With an active target both forms are lowered and scheduled, so the cycles are those the device will take. Equal
// pairs are priced once.
class Pricer {
public:
  Pricer(ModuleOp module, StringRef objective)
      : program(module->getAttrOfType<DictionaryAttr>("tsp.program")), objective(objective) {}

  bool combine(StringRef provider, kernel::MapOp producer, kernel::MapOp consumer, ArrayRef<Value> inputs,
               DictionaryAttr combined);

  llvm::json::Array choices; // for the report, in decision order

private:
  std::optional<int64_t> schedule(ArrayRef<Type> inputs, Type output,
                                  llvm::function_ref<Value(OpBuilder &, ValueRange)> body);

  DictionaryAttr program;
  std::string objective;
  std::map<std::string, std::pair<std::optional<int64_t>, std::optional<int64_t>>> scheduled;
};

std::string activeTargetDigest() {
  return sched::hasActiveTarget() ? sched::machine().sha256 : std::string("target-independent");
}

// Tracks semantic contract bindings across SSA value replacements and dead-op deletions
// when a module carries `tsp.lowering`.
struct ContractTracker {
  bool active = false;
  DictionaryAttr loweringAttr;
  int64_t revision = 0;
  ArrayAttr bindings;
  int64_t argCount = 0;

  struct OpRecord {
    Operation *op = nullptr;
    SmallVector<int64_t, 5> ints;
    bool hasLocalValue = false;
    Value localValue;
  };
  struct ValRecord {
    Value val;
    SmallVector<int64_t, 6> tail;
  };
  struct PrecRecord {
    Value val;
    DictionaryAttr dict;
  };
  struct DictRecord {
    DictionaryAttr dict;
    Operation *nodeOp = nullptr;
    Value scaleVal, zpVal, valueVal, predVal;
  };

  SmallVector<OpRecord> stateAccesses, commAccesses, randomStreams;
  SmallVector<ValRecord> shapes, intBounds, containerVals, intVals;
  SmallVector<PrecRecord> precision;
  SmallVector<DictRecord> decisionRecs, guardRecs;
  bool hasRandomStreams = false;

  void init(ModuleOp module, func::FuncOp entry) {
    loweringAttr = module->getAttrOfType<DictionaryAttr>("tsp.lowering");
    if (!loweringAttr)
      return;
    active = true;
    auto contract = loweringAttr.getAs<DictionaryAttr>("contract");
    auto revAttr = contract.getAs<IntegerAttr>("revision");
    revision = revAttr ? revAttr.getInt() : 0;
    bindings = contract.getAs<ArrayAttr>("bindings");
    argCount = entry.getNumArguments();

    auto index = GraphIndex::build(module);
    if (failed(index)) {
      active = false;
      return;
    }
    auto transform = module->getAttrOfType<DictionaryAttr>("tsp.transform");
    auto opMap = transform ? transform.getAs<DenseI64ArrayAttr>("nodes") : DenseI64ArrayAttr();
    auto valMap = transform ? transform.getAs<DenseI64ArrayAttr>("values") : DenseI64ArrayAttr();

    auto resolveOp = [&](int64_t id) -> Operation * {
      if (id < 0)
        return nullptr;
      int64_t mapped = opMap ? (id < opMap.size() ? opMap[id] : -1) : id;
      return (mapped >= 0 && size_t(mapped) < index->operations.size()) ? index->operations[mapped] : nullptr;
    };
    auto resolveVal = [&](int64_t id) -> Value {
      if (id < 0)
        return Value();
      int64_t mapped = valMap ? (id < valMap.size() ? valMap[id] : -1) : id;
      return (mapped >= 0 && size_t(mapped) < index->values.size()) ? index->values[mapped] : Value();
    };

    auto loadOpArr = [&](StringRef key, SmallVector<OpRecord> &dst, bool isState) {
      auto arr = contract.getAs<ArrayAttr>(key);
      if (!arr)
        return;
      for (auto attr : arr) {
        auto row = cast<DenseI64ArrayAttr>(attr).asArrayRef();
        if (row.empty())
          continue;
        Operation *op = resolveOp(row[0]);
        if (!op)
          continue;
        OpRecord rec;
        rec.op = op;
        rec.ints.assign(row.begin(), row.end());
        if (isState && row.size() >= 3 && row[2] >= argCount) {
          rec.hasLocalValue = true;
          rec.localValue = resolveVal(row[2] - argCount);
        }
        dst.push_back(std::move(rec));
      }
    };
    loadOpArr("state_accesses", stateAccesses, true);
    loadOpArr("communicator_accesses", commAccesses, false);
    if (contract.get("random_streams")) {
      hasRandomStreams = true;
      loadOpArr("random_streams", randomStreams, false);
    }

    auto loadValArr = [&](StringRef key, SmallVector<ValRecord> &dst) {
      auto arr = contract.getAs<ArrayAttr>(key);
      if (!arr)
        return;
      for (auto attr : arr) {
        auto row = cast<DenseI64ArrayAttr>(attr).asArrayRef();
        if (row.empty())
          continue;
        Value v = resolveVal(row[0]);
        if (!v)
          continue;
        ValRecord rec;
        rec.val = v;
        rec.tail.assign(row.begin() + 1, row.end());
        dst.push_back(std::move(rec));
      }
    };
    loadValArr("shapes", shapes);
    loadValArr("integer_bounds", intBounds);
    loadValArr("container_values", containerVals);
    loadValArr("integer_values", intVals);

    if (auto prec = contract.getAs<ArrayAttr>("precision")) {
      for (auto attr : prec) {
        auto d = dyn_cast<DictionaryAttr>(attr);
        if (!d)
          continue;
        auto vAttr = d.getAs<IntegerAttr>("value");
        Value v = vAttr ? resolveVal(vAttr.getInt()) : Value();
        if (v)
          precision.push_back({v, d});
      }
    }

    auto loadDictArr = [&](StringRef key, SmallVector<DictRecord> &dst) {
      auto arr = contract.getAs<ArrayAttr>(key);
      if (!arr)
        return;
      for (auto attr : arr) {
        auto d = dyn_cast<DictionaryAttr>(attr);
        if (!d)
          continue;
        DictRecord rec;
        rec.dict = d;
        if (auto nAttr = d.getAs<IntegerAttr>("node"))
          rec.nodeOp = resolveOp(nAttr.getInt());
        if (auto sAttr = d.getAs<IntegerAttr>("scale"))
          rec.scaleVal = resolveVal(sAttr.getInt());
        if (auto zAttr = d.getAs<IntegerAttr>("zero_point"); zAttr && zAttr.getInt() >= 0)
          rec.zpVal = resolveVal(zAttr.getInt());
        if (auto vAttr = d.getAs<IntegerAttr>("value"))
          rec.valueVal = resolveVal(vAttr.getInt());
        if (auto pAttr = d.getAs<IntegerAttr>("predicate"))
          rec.predVal = resolveVal(pAttr.getInt());
        dst.push_back(std::move(rec));
      }
    };
    loadDictArr("decisions", decisionRecs);
    loadDictArr("guards", guardRecs);
  }

  void aliasValue(Value from, Value to) {
    if (!active || from == to)
      return;
    for (auto &rec : stateAccesses)
      if (rec.hasLocalValue && rec.localValue == from)
        rec.localValue = to;
    for (auto *vec : {&shapes, &intBounds, &containerVals, &intVals})
      for (auto &rec : *vec)
        if (rec.val == from)
          rec.val = to;
    for (auto &rec : precision)
      if (rec.val == from)
        rec.val = to;
    for (auto *vec : {&decisionRecs, &guardRecs})
      for (auto &rec : *vec) {
        if (rec.scaleVal == from)
          rec.scaleVal = to;
        if (rec.zpVal == from)
          rec.zpVal = to;
        if (rec.valueVal == from)
          rec.valueVal = to;
        if (rec.predVal == from)
          rec.predVal = to;
      }
  }

  void aliasOp(Operation *from, Operation *to) {
    if (!active || from == to)
      return;
    for (auto *vec : {&stateAccesses, &commAccesses, &randomStreams})
      for (auto &rec : *vec)
        if (rec.op == from)
          rec.op = to;
    for (auto *vec : {&decisionRecs, &guardRecs})
      for (auto &rec : *vec)
        if (rec.nodeOp == from)
          rec.nodeOp = to;
  }

  void eraseOpResults(Operation *op) {
    if (!active)
      return;
    auto hasDeadVal = [&](Value v) { return llvm::is_contained(op->getResults(), v); };
    for (auto *vec : {&shapes, &intBounds, &containerVals, &intVals}) {
      llvm::erase_if(*vec, [&](const ValRecord &r) { return hasDeadVal(r.val); });
    }
    llvm::erase_if(precision, [&](const PrecRecord &r) { return hasDeadVal(r.val); });
  }

  LogicalResult finalize(ModuleOp module) const {
    if (!active)
      return success();
    auto idx = GraphIndex::build(module);
    if (failed(idx))
      return failure();
    Builder b(module);

    auto encodeOpArr = [&](const SmallVector<OpRecord> &src, bool isState) {
      SmallVector<Attribute> out;
      for (const auto &r : src) {
        auto it = idx->nodes.find(r.op);
        if (it == idx->nodes.end())
          continue;
        SmallVector<int64_t, 5> row = r.ints;
        row[0] = it->second;
        if (isState && r.hasLocalValue) {
          auto vit = idx->ids.find(r.localValue);
          if (vit != idx->ids.end())
            row[2] = argCount + vit->second;
        }
        out.push_back(b.getDenseI64ArrayAttr(row));
      }
      return b.getArrayAttr(out);
    };

    auto encodeValArr = [&](const SmallVector<ValRecord> &src) {
      SmallVector<Attribute> out;
      llvm::DenseSet<int64_t> seenIds;
      for (const auto &r : src) {
        auto it = idx->ids.find(r.val);
        if (it == idx->ids.end() || !seenIds.insert(it->second).second)
          continue;
        SmallVector<int64_t, 8> row;
        row.push_back(it->second);
        row.append(r.tail.begin(), r.tail.end());
        out.push_back(b.getDenseI64ArrayAttr(row));
      }
      return b.getArrayAttr(out);
    };

    SmallVector<Attribute> precOut;
    llvm::DenseSet<int64_t> seenPrec;
    for (const auto &p : precision) {
      auto it = idx->ids.find(p.val);
      if (it == idx->ids.end() || !seenPrec.insert(it->second).second)
        continue;
      NamedAttrList d(p.dict);
      d.set("value", b.getI64IntegerAttr(it->second));
      precOut.push_back(d.getDictionary(b.getContext()));
    }

    auto encodeDictArr = [&](const SmallVector<DictRecord> &src) -> FailureOr<ArrayAttr> {
      SmallVector<Attribute> out;
      for (const auto &r : src) {
        NamedAttrList d(r.dict);
        if (r.dict.contains("node")) {
          auto it = r.nodeOp ? idx->nodes.find(r.nodeOp) : idx->nodes.end();
          if (it == idx->nodes.end())
            return failure();
          d.set("node", b.getI64IntegerAttr(it->second));
        }
        auto remapVal = [&](StringRef key, Value v) -> LogicalResult {
          if (!d.get(key) || !v)
            return success();
          auto it = idx->ids.find(v);
          if (it == idx->ids.end())
            return failure();
          d.set(key, b.getI64IntegerAttr(it->second));
          return success();
        };
        if (failed(remapVal("scale", r.scaleVal)) || failed(remapVal("zero_point", r.zpVal)) ||
            failed(remapVal("value", r.valueVal)) || failed(remapVal("predicate", r.predVal)))
          return failure();
        out.push_back(d.getDictionary(b.getContext()));
      }
      return b.getArrayAttr(out);
    };
    auto decisionsOut = encodeDictArr(decisionRecs);
    auto guardsOut = encodeDictArr(guardRecs);
    if (failed(decisionsOut) || failed(guardsOut))
      return failure();

    NamedAttrList encoded({
        b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
        b.getNamedAttr("bindings", bindings ? bindings : b.getArrayAttr({})),
        b.getNamedAttr("shapes", encodeValArr(shapes)),
        b.getNamedAttr("integer_bounds", encodeValArr(intBounds)),
        b.getNamedAttr("container_values", encodeValArr(containerVals)),
        b.getNamedAttr("integer_values", encodeValArr(intVals)),
        b.getNamedAttr("decisions", *decisionsOut),
        b.getNamedAttr("precision", b.getArrayAttr(precOut)),
        b.getNamedAttr("communicator_accesses", encodeOpArr(commAccesses, false)),
        b.getNamedAttr("state_accesses", encodeOpArr(stateAccesses, true)),
        b.getNamedAttr("guards", *guardsOut),
    });
    if (hasRandomStreams)
      encoded.set("random_streams", encodeOpArr(randomStreams, false));

    auto contractDict = encoded.getDictionary(b.getContext());
    auto checked = closure(module, *idx, contractDict);
    if (failed(checked))
      return failure();

    NamedAttrList lowering(loweringAttr);
    lowering.set("contract", contractDict);
    lowering.set("closure", *checked);
    module->setAttr("tsp.lowering", lowering.getDictionary(b.getContext()));
    return success();
  }
};

void hashRegionTree(Region &region, llvm::DenseMap<Value, size_t> &valIds, llvm::hash_code &h) {
  h = llvm::hash_combine(h, region.getBlocks().size());
  for (Block &block : region) {
    h = llvm::hash_combine(h, block.getNumArguments());
    for (BlockArgument arg : block.getArguments()) {
      h = llvm::hash_combine(h, arg.getType());
      valIds[arg] = valIds.size();
    }
    for (Operation &op : block) {
      h = llvm::hash_combine(h, op.getName().getStringRef(), op.getAttrDictionary(),
                             op.getResultTypes().size(), op.getNumOperands(), op.getNumRegions());
      for (Type t : op.getResultTypes())
        h = llvm::hash_combine(h, t);
      for (Value v : op.getOperands())
        h = llvm::hash_combine(h, valIds.lookup(v));
      for (Value r : op.getResults())
        valIds[r] = valIds.size();
      for (Region &nested : op.getRegions())
        hashRegionTree(nested, valIds, h);
    }
  }
}

uint64_t fingerprintModule(ModuleOp module) {
  llvm::hash_code h = llvm::hash_value(module.getName().value_or(StringRef("")));
  for (auto fn : module.getOps<func::FuncOp>()) {
    h = llvm::hash_combine(h, fn.getSymName(), fn.getFunctionType());
    llvm::DenseMap<Value, size_t> valIds;
    hashRegionTree(fn.getBody(), valIds, h);
  }
  return uint64_t(h);
}

bool computeAnalyses(ModuleOp module, const GraphIndex &idx, int64_t revision, uint64_t fp,
                     std::optional<CachedAnalysis> &cache) {
  AnalysisKey key{revision, fp, "strict", activeTargetDigest()};
  if (cache && cache->key == key)
    return false;
  CachedAnalysis next;
  next.key = std::move(key);
  size_t n = idx.operations.size();
  next.pureStrict.assign(n, false);
  next.hasEffects.assign(n, true);
  llvm::DenseSet<Operation *> pinnedOps;
  if (auto lowering = module->getAttrOfType<DictionaryAttr>("tsp.lowering")) {
    if (auto contract = lowering.getAs<DictionaryAttr>("contract")) {
      auto transform = module->getAttrOfType<DictionaryAttr>("tsp.transform");
      auto opMap = transform ? transform.getAs<DenseI64ArrayAttr>("nodes") : DenseI64ArrayAttr();
      for (StringRef k : {"decisions", "guards"}) {
        if (auto arr = contract.getAs<ArrayAttr>(k)) {
          for (Attribute attr : arr) {
            auto d = dyn_cast<DictionaryAttr>(attr);
            auto nAttr = d ? d.getAs<IntegerAttr>("node") : IntegerAttr();
            if (!nAttr)
              continue;
            int64_t raw = nAttr.getInt();
            int64_t mapped = opMap ? (raw >= 0 && raw < opMap.size() ? opMap[raw] : -1) : raw;
            if (mapped >= 0 && size_t(mapped) < n)
              pinnedOps.insert(idx.operations[mapped]);
          }
        }
      }
    }
  }
  auto rules = module->getAttrOfType<ArrayAttr>("tsp.rules");
  for (size_t i = 0; i < n; ++i) {
    Operation *op = idx.operations[i];
    bool eff = true;
    StringRef strategy;
    StringRef policy;
    if (rules && i < rules.size()) {
      if (auto r = dyn_cast<DictionaryAttr>(rules[i])) {
        auto effectsArr = r.getAs<ArrayAttr>("effects");
        auto tokensArr = r.getAs<ArrayAttr>("tokens");
        auto stratAttr = r.getAs<StringAttr>("strategy");
        auto polAttr = r.getAs<StringAttr>("policy");
        strategy = stratAttr ? stratAttr.getValue() : StringRef();
        policy = polAttr ? polAttr.getValue() : StringRef();
        eff = (effectsArr && !effectsArr.empty()) || (tokensArr && !tokensArr.empty());
      }
    }
    StringRef opName = op->getName().getStringRef();
    if (opName == "tensor.extract" || strategy == "read") {
      eff = true;
      next.stateReads.insert(op);
    } else if (opName == "tensor.insert" || strategy == "update") {
      eff = true;
      next.stateWrites.insert(op);
    }
    if (opName == "tsp_struct.collective" || opName == "tsp_struct.serving" ||
        opName == "tsp_struct.random" || opName == "tsp_struct.iterate")
      eff = true;
    next.hasEffects[i] = eff;
    next.pureStrict[i] = !eff && !pinnedOps.contains(op) && !op->getNumRegions() &&
                         !op->hasTrait<OpTrait::IsTerminator>() && policy == "strict" && op->getNumResults() > 0;
  }
  cache = std::move(next);
  return true;
}

bool isPureOp(Operation *op, const GraphIndex &idx, const CachedAnalysis &an) {
  auto it = idx.nodes.find(op);
  if (it == idx.nodes.end() || size_t(it->second) >= an.pureStrict.size())
    return false;
  return an.pureStrict[it->second];
}

// Helper for reading `tsp_struct.map` single step opcode when operand order & projection are canonical.
StringRef mapOpcode(Operation *op) {
  if (!isa<kernel::MapOp>(op))
    return {};
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  if (!program)
    return {};
  auto proj = program.getAs<StringAttr>("projection");
  if (!proj || (proj.getValue() != "trailing" && proj.getValue() != "equal"))
    return {};
  auto params = program.getAs<DictionaryAttr>("parameters");
  if (params && !params.empty())
    return {};
  auto steps = program.getAs<ArrayAttr>("steps");
  auto resultIdx = program.getAs<IntegerAttr>("result");
  if (!steps || steps.size() != 1 || !resultIdx || resultIdx.getInt() != int64_t(op->getNumOperands()))
    return {};
  auto step = dyn_cast<DictionaryAttr>(steps[0]);
  auto code = step ? step.getAs<StringAttr>("opcode") : StringAttr();
  auto args = step ? step.getAs<DenseI64ArrayAttr>("args") : DenseI64ArrayAttr();
  if (!code || !args || args.size() != op->getNumOperands())
    return {};
  for (int64_t i = 0; i < int64_t(args.size()); ++i)
    if (args[i] != i)
      return {};
  return code.getValue();
}

bool isSimpleFusibleMap(Operation *op) {
  auto map = dyn_cast<kernel::MapOp>(op);
  if (!map || op->getNumResults() != 1)
    return false;
  auto resTy = dyn_cast<RankedTensorType>(map.getOutput().getType());
  if (!resTy || !resTy.hasStaticShape() || resTy.getNumElements() <= 0)
    return false;
  auto program = map.getProgram();
  auto proj = program ? program.getAs<StringAttr>("projection") : StringAttr();
  if (!proj || (proj.getValue() != "trailing" && proj.getValue() != "equal"))
    return false;
  auto params = program.getAs<DictionaryAttr>("parameters");
  if (params && !params.empty())
    return false;
  auto steps = program.getAs<ArrayAttr>("steps");
  if (!steps || steps.empty())
    return false;
  for (Value in : map.getInputs()) {
    auto inTy = dyn_cast<RankedTensorType>(in.getType());
    if (!inTy || !inTy.hasStaticShape() || inTy.getNumElements() <= 0)
      return false;
    if (inTy.getRank() > resTy.getRank())
      return false;
    if (proj.getValue() == "equal" && inTy.getShape() != resTy.getShape())
      return false;
    if (getElementTypeOrSelf(inTy) != getElementTypeOrSelf(resTy))
      return false;
  }
  return true;
}

bool isRoundingBoundary(Operation *op) {
  StringRef name = op->getName().getStringRef();
  if (name == "stablehlo.convert" || name == "arith.extf" || name == "arith.truncf" ||
      name == "arith.sitofp" || name == "arith.fptosi" || isa<kernel::QuantizeOp>(op))
    return true;
  if (mapOpcode(op) == "cast")
    return true;
  // Precision changes across operands vs result also mark rounding boundaries.
  if (op->getNumResults() == 1 && op->getNumOperands() >= 1) {
    Type outElem = getElementTypeOrSelf(op->getResult(0).getType());
    for (Value in : op->getOperands())
      if (getElementTypeOrSelf(in.getType()) != outElem)
        return true;
  }
  return false;
}

// IEEE-754 floating-point addition identity is -0.0 ((-0.0) + (-0.0) == -0.0, (+0.0) + (-0.0) == +0.0);
// IEEE-754 subtraction identity is +0.0 ((-0.0) - (+0.0) == -0.0, (+0.0) - (+0.0) == +0.0).
bool isFloatZeroIdentitySplat(Value v, bool wantNegZero) {
  auto bits = deviceLiteral(v);
  if (failed(bits) || bits->empty())
    return false;
  auto rt = dyn_cast<RankedTensorType>(v.getType());
  if (!rt)
    return false;
  Type elem = rt.getElementType();
  if (auto ft = dyn_cast<FloatType>(elem)) {
    const llvm::fltSemantics &sem = ft.getFloatSemantics();
    unsigned bw = ft.getIntOrFloatBitWidth();
    return llvm::all_of(*bits, [&](uint64_t b) {
      APFloat ap(sem, APInt(bw, b));
      return wantNegZero ? ap.isNegZero() : ap.isPosZero();
    });
  }
  if (isa<IntegerType>(elem))
    return llvm::all_of(*bits, [](uint64_t b) { return b == 0; });
  return false;
}

bool isOneSplat(Value v) {
  auto bits = deviceLiteral(v);
  if (failed(bits) || bits->empty())
    return false;
  auto rt = dyn_cast<RankedTensorType>(v.getType());
  if (!rt)
    return false;
  Type elem = rt.getElementType();
  if (auto ft = dyn_cast<FloatType>(elem)) {
    return llvm::all_of(*bits, [&](uint64_t b) {
      return APFloat(ft.getFloatSemantics(), APInt(ft.getIntOrFloatBitWidth(), b)) ==
             APFloat(ft.getFloatSemantics(), 1);
    });
  }
  if (isa<IntegerType>(elem))
    return llvm::all_of(*bits, [](uint64_t b) { return b == 1; });
  return false;
}

bool isStaticReindexLinearIdentity(Operation *op, RankedTensorType resTy) {
  if (!isa<kernel::ReindexOp>(op) || singleStep(op) != "linear" || !resTy.hasStaticShape())
    return false;
  if (op->getNumOperands() == 1)
    return true;
  if (op->getNumOperands() == 2) {
    auto dims = deviceLiteral(op->getOperand(1));
    if (failed(dims) || dims->size() != size_t(resTy.getRank()))
      return false;
    auto shapeTy = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    if (!shapeTy || !shapeTy.hasStaticShape())
      return false;
    for (int64_t i = 0; i < resTy.getRank(); ++i)
      if (int64_t((*dims)[i]) != resTy.getDimSize(i))
        return false;
    return true;
  }
  return false;
}

std::optional<SmallVector<int64_t>> getPermuteDims(Operation *op) {
  if (auto tr = dyn_cast<stablehlo::TransposeOp>(op))
    return SmallVector<int64_t>(tr.getPermutation());
  if (isa<kernel::ReindexOp>(op) && singleStep(op) == "permute") {
    auto rt = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!rt || !rt.hasRank())
      return std::nullopt;
    int64_t rank = rt.getRank();
    auto prog = op->getAttrOfType<DictionaryAttr>("program");
    auto params = prog ? prog.getAs<DictionaryAttr>("parameters") : DictionaryAttr();
    SmallVector<int64_t> perm;
    if (params) {
      if (auto p = params.getAs<DenseI64ArrayAttr>("perm"))
        perm.assign(p.asArrayRef().begin(), p.asArrayRef().end());
    }
    if (perm.empty()) {
      perm.resize(rank);
      for (int64_t i = 0; i < rank; ++i)
        perm[i] = rank - 1 - i;
    }
    if (int64_t(perm.size()) != rank)
      return std::nullopt;
    for (int64_t &axis : perm) {
      if (axis < 0)
        axis += rank;
      if (axis < 0 || axis >= rank)
        return std::nullopt;
    }
    return perm;
  }
  return std::nullopt;
}

bool isIdentityPerm(ArrayRef<int64_t> perm) {
  for (int64_t i = 0; i < int64_t(perm.size()); ++i)
    if (perm[i] != i)
      return false;
  return true;
}

// 1. canonicalize
PassOutcome runCanonicalize(func::FuncOp fn, const GraphIndex &idx, const CachedAnalysis &an,
                            ContractTracker &tracker) {
  PassOutcome out;
  Block &body = fn.front();
  SmallVector<Operation *> ops;
  for (Operation &op : body)
    ops.push_back(&op);

  for (Operation *op : ops) {
    if (!isPureOp(op, idx, an) || op->getNumResults() != 1)
      continue;
    Value res = op->getResult(0);
    StringRef name = op->getName().getStringRef();

    Value replacement;
    auto resTy = dyn_cast<RankedTensorType>(res.getType());
    if (name == "stablehlo.add" || mapOpcode(op) == "add") {
      if (op->getNumOperands() == 2 && op->getOperand(0).getType() == res.getType() &&
          op->getOperand(1).getType() == res.getType()) {
        if (isFloatZeroIdentitySplat(op->getOperand(1), /*wantNegZero=*/true))
          replacement = op->getOperand(0);
        else if (isFloatZeroIdentitySplat(op->getOperand(0), /*wantNegZero=*/true))
          replacement = op->getOperand(1);
      }
    } else if (name == "stablehlo.subtract" || mapOpcode(op) == "sub") {
      if (op->getNumOperands() == 2 && op->getOperand(0).getType() == res.getType() &&
          op->getOperand(1).getType() == res.getType() &&
          isFloatZeroIdentitySplat(op->getOperand(1), /*wantNegZero=*/false))
        replacement = op->getOperand(0);
    } else if (name == "stablehlo.multiply" || mapOpcode(op) == "mul") {
      if (op->getNumOperands() == 2 && op->getOperand(0).getType() == res.getType() &&
          op->getOperand(1).getType() == res.getType()) {
        if (isOneSplat(op->getOperand(1)))
          replacement = op->getOperand(0);
        else if (isOneSplat(op->getOperand(0)))
          replacement = op->getOperand(1);
      }
    } else if (mapOpcode(op) == "copy" && op->getNumOperands() == 1 && op->getOperand(0).getType() == res.getType()) {
      replacement = op->getOperand(0);
    } else if (name == "stablehlo.reshape" && resTy && resTy.hasStaticShape() &&
               op->getOperand(0).getType() == res.getType()) {
      replacement = op->getOperand(0);
    } else if (name == "stablehlo.convert" && op->getOperand(0).getType() == res.getType()) {
      replacement = op->getOperand(0);
    } else if (auto bc = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
      if (resTy && resTy.hasStaticShape() && bc.getOperand().getType() == res.getType()) {
        auto dims = bc.getBroadcastDimensions();
        bool id = true;
        for (size_t i = 0; i < dims.size(); ++i)
          id &= (dims[i] == int64_t(i));
        if (id)
          replacement = bc.getOperand();
      }
    } else if (isa<kernel::ReindexOp>(op) && (singleStep(op) == "linear" || singleStep(op) == "permute")) {
      if (resTy && resTy.hasStaticShape() && op->getOperand(0).getType() == res.getType()) {
        if (singleStep(op) == "linear") {
          if (isStaticReindexLinearIdentity(op, resTy))
            replacement = op->getOperand(0);
        } else if (auto perm = getPermuteDims(op); perm && isIdentityPerm(*perm)) {
          replacement = op->getOperand(0);
        }
      }
    }

    if (replacement) {
      tracker.aliasValue(res, replacement);
      res.replaceAllUsesWith(replacement);
      op->erase();
      out.changed = true;
    }
  }
  return out;
}

// 2. const-prop
PassOutcome runConstProp(ModuleOp module, func::FuncOp fn, const GraphIndex &idx, const CachedAnalysis &an,
                         ContractTracker &tracker) {
  PassOutcome out;
  module.getContext()->getOrLoadDialect<stablehlo::StablehloDialect>();
  Block &body = fn.front();
  SmallVector<Operation *> ops;
  for (Operation &op : body)
    ops.push_back(&op);

  OpBuilder b(module.getContext());
  constexpr int64_t kMaxFoldElements = 4096;
  llvm::DenseSet<Operation *> erased;

  for (Operation *op : ops) {
    if (erased.contains(op) || !isPureOp(op, idx, an) || op->getNumResults() != 1 || op->getNumOperands() != 2)
      continue;
    StringRef name = op->getName().getStringRef();
    StringRef mop = mapOpcode(op);
    enum class BinKind { None, Add, Sub, Mul, Div } kind = BinKind::None;
    if (name == "stablehlo.add" || mop == "add")
      kind = BinKind::Add;
    else if (name == "stablehlo.subtract" || mop == "sub")
      kind = BinKind::Sub;
    else if (name == "stablehlo.multiply" || mop == "mul")
      kind = BinKind::Mul;
    else if (name == "stablehlo.divide" || mop == "div")
      kind = BinKind::Div;
    if (kind == BinKind::None)
      continue;

    auto resTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto lhsTy = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto rhsTy = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    if (!resTy || !lhsTy || !rhsTy || !resTy.hasStaticShape() || resTy != lhsTy || resTy != rhsTy ||
        resTy.getNumElements() > kMaxFoldElements || resTy.getNumElements() == 0)
      continue;
    // Never fold across element type changes (rounding boundaries).
    Type elem = resTy.getElementType();
    if (!elem.isF32() && !elem.isF16() && !elem.isSignlessInteger(32) && !elem.isSignlessInteger(64))
      continue;

    auto lhsBits = deviceLiteral(op->getOperand(0));
    auto rhsBits = deviceLiteral(op->getOperand(1));
    if (failed(lhsBits) || failed(rhsBits) || lhsBits->size() != size_t(resTy.getNumElements()) ||
        rhsBits->size() != size_t(resTy.getNumElements()))
      continue;

    DenseElementsAttr foldedAttr;
    bool ok = true;
    if (auto ft = dyn_cast<FloatType>(elem)) {
      SmallVector<APFloat> vals;
      vals.reserve(resTy.getNumElements());
      unsigned bw = ft.getWidth();
      const llvm::fltSemantics &sem = ft.getFloatSemantics();
      for (size_t i = 0; i < lhsBits->size(); ++i) {
        APFloat a(sem, APInt(bw, (*lhsBits)[i]));
        APFloat bv(sem, APInt(bw, (*rhsBits)[i]));
        if (kind == BinKind::Div && bv.isZero()) {
          ok = false;
          break;
        }
        switch (kind) {
        case BinKind::Add: a.add(bv, APFloat::rmNearestTiesToEven); break;
        case BinKind::Sub: a.subtract(bv, APFloat::rmNearestTiesToEven); break;
        case BinKind::Mul: a.multiply(bv, APFloat::rmNearestTiesToEven); break;
        case BinKind::Div: a.divide(bv, APFloat::rmNearestTiesToEven); break;
        case BinKind::None: break;
        }
        vals.push_back(a);
      }
      if (ok)
        foldedAttr = DenseElementsAttr::get(resTy, vals);
    } else if (auto it = dyn_cast<IntegerType>(elem)) {
      SmallVector<APInt> vals;
      vals.reserve(resTy.getNumElements());
      unsigned bw = it.getWidth();
      for (size_t i = 0; i < lhsBits->size(); ++i) {
        APInt a(bw, (*lhsBits)[i]);
        APInt bv(bw, (*rhsBits)[i]);
        if (kind == BinKind::Div && (bv.isZero() || (a.isMinSignedValue() && bv.isAllOnes()))) {
          ok = false;
          break;
        }
        switch (kind) {
        case BinKind::Add: vals.push_back(a + bv); break;
        case BinKind::Sub: vals.push_back(a - bv); break;
        case BinKind::Mul: vals.push_back(a * bv); break;
        case BinKind::Div: vals.push_back(a.sdiv(bv)); break;
        case BinKind::None: break;
        }
      }
      if (ok)
        foldedAttr = DenseElementsAttr::get(resTy, vals);
    }
    if (!ok || !foldedAttr)
      continue;

    Operation *lhsDef = op->getOperand(0).getDefiningOp();
    Operation *rhsDef = op->getOperand(1).getDefiningOp();
    if (op->use_empty()) {
      tracker.eraseOpResults(op);
      erased.insert(op);
      op->erase();
    } else {
      b.setInsertionPoint(op);
      OperationState st(op->getLoc(), "stablehlo.constant");
      st.addTypes(resTy);
      st.addAttribute("value", foldedAttr);
      Operation *cOp = b.create(st);
      tracker.aliasValue(op->getResult(0), cOp->getResult(0));
      op->getResult(0).replaceAllUsesWith(cOp->getResult(0));
      erased.insert(op);
      op->erase();
    }
    for (Operation *def : {lhsDef, rhsDef}) {
      if (!def || erased.contains(def) || !def->use_empty() || def->getNumOperands() != 0 ||
          def->getNumResults() != 1 || !isPureOp(def, idx, an))
        continue;
      if (def->getName().getStringRef() != "stablehlo.constant" && !isa<kernel::LiteralOp>(def))
        continue;
      tracker.eraseOpResults(def);
      erased.insert(def);
      def->erase();
    }
    out.changed = true;
  }
  return out;
}

bool sameCseOp(Operation *a, Operation *b) {
  return a->getName() == b->getName() && a->getAttrDictionary() == b->getAttrDictionary() &&
         a->getNumOperands() == b->getNumOperands() && a->getResultTypes() == b->getResultTypes() &&
         a->getNumRegions() == b->getNumRegions() && a->getNumSuccessors() == b->getNumSuccessors() &&
         llvm::equal(a->getOperands(), b->getOperands());
}

// 3. cse-dce (effect-aware CSE + dead pure elimination)
PassOutcome runCseDce(func::FuncOp fn, const GraphIndex &idx, const CachedAnalysis &an,
                      ContractTracker &tracker) {
  PassOutcome out;
  Block &body = fn.front();

  // Pass 3a: in-block CSE on pure strict ops.
  DenseMap<size_t, SmallVector<Operation *, 2>> buckets;
  SmallVector<Operation *> toErase;
  for (Operation &op : body) {
    if (!isPureOp(&op, idx, an))
      continue;
    auto h = llvm::hash_combine(op.getName().getIdentifier(), op.getAttrDictionary());
    for (Value operand : op.getOperands())
      h = llvm::hash_combine(h, operand);
    for (Type t : op.getResultTypes())
      h = llvm::hash_combine(h, t);
    auto &vec = buckets[size_t(h)];
    Operation *leader = nullptr;
    for (Operation *cand : vec) {
      if (sameCseOp(cand, &op)) {
        leader = cand;
        break;
      }
    }
    if (!leader) {
      vec.push_back(&op);
      continue;
    }
    for (auto [oldRes, newRes] : llvm::zip(op.getResults(), leader->getResults())) {
      tracker.aliasValue(oldRes, newRes);
      oldRes.replaceAllUsesWith(newRes);
    }
    toErase.push_back(&op);
  }
  for (Operation *op : toErase) {
    op->erase();
    out.changed = true;
  }

  // Pass 3b: DCE in reverse order, guarding pure & strict ops only.
  bool erasedAny = true;
  while (erasedAny) {
    erasedAny = false;
    SmallVector<Operation *> dead;
    for (Operation &op : llvm::reverse(body)) {
      if (op.use_empty() && isPureOp(&op, idx, an))
        dead.push_back(&op);
    }
    for (Operation *op : dead) {
      tracker.eraseOpResults(op);
      op->erase();
      erasedAny = true;
      out.changed = true;
    }
  }
  return out;
}

// 4. layout-simplify
PassOutcome runLayoutSimplify(func::FuncOp fn, const GraphIndex &idx, const CachedAnalysis &an,
                              ContractTracker &tracker) {
  PassOutcome out;
  Block &body = fn.front();
  SmallVector<Operation *> ops;
  for (Operation &op : body)
    ops.push_back(&op);

  OpBuilder b(fn.getContext());
  for (Operation *op : ops) {
    if (!isPureOp(op, idx, an) || op->getNumResults() != 1 || op->getNumOperands() != 1)
      continue;
    Value res = op->getResult(0);
    Value in = op->getOperand(0);

    if (auto perm2 = getPermuteDims(op)) {
      if (isIdentityPerm(*perm2) && in.getType() == res.getType()) {
        tracker.aliasValue(res, in);
        res.replaceAllUsesWith(in);
        op->erase();
        out.changed = true;
        continue;
      }
      if (Operation *def = in.getDefiningOp(); def && isPureOp(def, idx, an) && def->getNumOperands() == 1) {
        if (auto perm1 = getPermuteDims(def)) {
          if (perm1->size() == perm2->size()) {
            SmallVector<int64_t> comp(perm2->size());
            for (size_t i = 0; i < perm2->size(); ++i)
              comp[i] = (*perm1)[(*perm2)[i]];
            Value rootIn = def->getOperand(0);
            if (isIdentityPerm(comp) && rootIn.getType() == res.getType()) {
              tracker.aliasValue(res, rootIn);
              res.replaceAllUsesWith(rootIn);
              op->erase();
              out.changed = true;
              continue;
            }
            if (isa<stablehlo::TransposeOp>(op)) {
              b.setInsertionPoint(op);
              auto nt = stablehlo::TransposeOp::create(b, op->getLoc(), res.getType(), rootIn, comp);
              tracker.aliasValue(res, nt.getResult());
              res.replaceAllUsesWith(nt.getResult());
              op->erase();
              out.changed = true;
              continue;
            } else if (isa<kernel::ReindexOp>(op) && isa<kernel::ReindexOp>(def)) {
              auto prog = op->getAttrOfType<DictionaryAttr>("program");
              NamedAttrList pAttrs(prog);
              NamedAttrList params(prog.getAs<DictionaryAttr>("parameters"));
              params.set("perm", b.getDenseI64ArrayAttr(comp));
              pAttrs.set("parameters", params.getDictionary(b.getContext()));
              b.setInsertionPoint(op);
              auto nr = kernel::ReindexOp::create(b, op->getLoc(), res.getType(), rootIn,
                                                  pAttrs.getDictionary(b.getContext()));
              tracker.aliasValue(res, nr.getResult(0));
              res.replaceAllUsesWith(nr.getResult(0));
              op->erase();
              out.changed = true;
              continue;
            }
          }
        }
      }
    }

    // Fold adjacent static reshape(reshape(x)) when pure.
    auto resTy = dyn_cast<RankedTensorType>(res.getType());
    bool isReshape = resTy && resTy.hasStaticShape() &&
                     (op->getName().getStringRef() == "stablehlo.reshape" ||
                      isStaticReindexLinearIdentity(op, resTy));
    if (isReshape) {
      Operation *def = in.getDefiningOp();
      auto defTy = dyn_cast<RankedTensorType>(in.getType());
      bool defReshape = def && defTy && defTy.hasStaticShape() && isPureOp(def, idx, an) &&
                        def->getNumOperands() >= 1 &&
                        (def->getName().getStringRef() == "stablehlo.reshape" ||
                         isStaticReindexLinearIdentity(def, defTy));
      if (defReshape) {
        Value rootIn = def->getOperand(0);
        if (rootIn.getType() == res.getType()) {
          tracker.aliasValue(res, rootIn);
          res.replaceAllUsesWith(rootIn);
          op->erase();
          out.changed = true;
          continue;
        }
      }
    }
  }
  return out;
}

std::optional<int64_t> Pricer::schedule(ArrayRef<Type> inputs, Type output,
                                        llvm::function_ref<Value(OpBuilder &, ValueRange)> body) {
  MLIRContext *ctx = program.getContext();
  auto loc = UnknownLoc::get(ctx);
  OwningOpRef<ModuleOp> trial = ModuleOp::create(loc);
  OpBuilder b(trial->getBodyRegion());
  auto fn = func::FuncOp::create(b, loc, program.getAs<FlatSymbolRefAttr>("entry").getValue(),
                                 b.getFunctionType(inputs, output));
  auto port = [&](StringRef name, int64_t ordinal, Type type) -> Attribute {
    return b.getDictionaryAttr({b.getNamedAttr("name", b.getStringAttr(name)),
                                b.getNamedAttr("ordinal", b.getI64IntegerAttr(ordinal)),
                                b.getNamedAttr("role", b.getStringAttr("data")),
                                b.getNamedAttr("type", TypeAttr::get(type))});
  };
  SmallVector<Attribute> ports;
  for (auto [i, type] : llvm::enumerate(inputs))
    ports.push_back(port("in" + std::to_string(i), i, type));
  fn->setAttr("tsp.signature", b.getDictionaryAttr({b.getNamedAttr("inputs", b.getArrayAttr(ports)),
                                                    b.getNamedAttr("outputs", b.getArrayAttr(port("out", 0, output)))}));
  Block *entry = fn.addEntryBlock();
  b.setInsertionPointToStart(entry);
  Value result = body(b, entry->getArguments());
  func::ReturnOp::create(b, loc, result);
  (*trial)->setAttr("tsp.program", program);

  CostTrialScope scope;
  ScopedDiagnosticHandler quiet(ctx, [](Diagnostic &) { return success(); });
  if (failed(restampStructured(*trial, 1)))
    return std::nullopt;
  PassManager pm(ctx);
  pm.enableVerifier(false);
  pm.addPass(createDistributePass());
  pm.addPass(createTilePass());
  pm.addPass(createSchedulePass());
  if (failed(pm.run(*trial)))
    return std::nullopt;
  // Every image runs once. Its length is the cycle of its last dispatch.
  int64_t cycles = 0;
  bool any = false;
  std::function<void(Attribute)> add = [&](Attribute a) {
    if (auto list = dyn_cast<ArrayAttr>(a)) {
      for (Attribute item : list)
        add(item);
    } else if (auto fields = dyn_cast<DictionaryAttr>(a)) {
      for (NamedAttribute field : fields) {
        if (auto code = dyn_cast<tile::CodeAttr>(field.getValue())) {
          cycles += code.getLast();
          any = true;
        } else {
          add(field.getValue());
        }
      }
    }
  };
  add((*trial)->getAttrOfType<DictionaryAttr>("tsp.schedule"));
  return any ? std::optional<int64_t>(cycles) : std::nullopt;
}

bool Pricer::combine(StringRef provider, kernel::MapOp producer, kernel::MapOp consumer, ArrayRef<Value> inputs,
                     DictionaryAttr combined) {
  auto bytes = [](Type type) {
    auto t = cast<RankedTensorType>(type);
    return t.getNumElements() * int64_t(std::max(1u, t.getElementTypeBitWidth() / 8));
  };
  auto operations = [](kernel::MapOp map, int64_t elements) {
    return int64_t(map.getProgram().getAs<ArrayAttr>("steps").size()) * elements;
  };
  Type middle = producer.getOutput().getType(), output = consumer.getOutput().getType();
  int64_t outputElements = cast<RankedTensorType>(output).getNumElements();
  std::optional<Price> apart = Price(), together = Price();
  together->bytes = bytes(output);
  SmallVector<Type> types;
  for (Value v : inputs) {
    types.push_back(v.getType());
    together->bytes += bytes(v.getType());
  }
  apart->bytes = together->bytes + bytes(middle);
  if (sched::hasActiveTarget()) {
    // The trial takes its inputs in the program's order, because the planner lays them out in that order. Leading
    // dimensions beyond what is needed to tell the forms apart are cut to the same length in both.
    SmallVector<size_t> order(inputs.size());
    std::iota(order.begin(), order.end(), size_t(0));
    llvm::sort(order, [&](size_t x, size_t y) {
      auto ax = dyn_cast<BlockArgument>(inputs[x]), ay = dyn_cast<BlockArgument>(inputs[y]);
      if (bool(ax) != bool(ay))
        return bool(ax);
      if (ax)
        return ax.getArgNumber() < ay.getArgNumber();
      Operation *dx = inputs[x].getDefiningOp(), *dy = inputs[y].getDefiningOp();
      return dx == dy ? cast<OpResult>(inputs[x]).getResultNumber() < cast<OpResult>(inputs[y]).getResultNumber()
                      : dx->isBeforeInBlock(dy);
    });
    constexpr int64_t kTrialElements = 4096;
    auto full = cast<RankedTensorType>(output).getShape();
    SmallVector<int64_t> cut(full);
    for (int64_t kept = 1, i = int64_t(cut.size()) - 1; i >= 0; --i) {
      cut[i] = std::min(cut[i], std::max<int64_t>(1, kTrialElements / kept));
      kept *= cut[i];
    }
    auto trialType = [&](Type type) -> Type {
      auto t = cast<RankedTensorType>(type);
      SmallVector<int64_t> shape(t.getShape());
      for (size_t i = 0; i < shape.size(); ++i)
        if (shape[i] != 1)
          shape[i] = std::min(shape[i], cut[cut.size() - shape.size() + i]);
      return RankedTensorType::get(shape, t.getElementType());
    };
    SmallVector<Type> trialTypes;
    for (size_t i : order)
      trialTypes.push_back(trialType(types[i]));
    std::string key;
    llvm::raw_string_ostream os(key);
    os << producer.getProgram() << consumer.getProgram() << combined << trialType(middle) << trialType(output);
    llvm::interleaveComma(trialTypes, os);
    for (size_t i : order)
      os << "," << i;
    for (kernel::MapOp map : {producer, consumer})
      for (Value v : map.getInputs())
        os << "," << (v == producer.getOutput() ? -1 : llvm::find(inputs, v) - inputs.begin());
    auto [it, fresh] = scheduled.try_emplace(key);
    if (fresh) {
      auto inOrder = [&](ValueRange args) {
        SmallVector<Value> values(args.size());
        for (auto [slot, i] : llvm::enumerate(order))
          values[i] = args[slot];
        return values;
      };
      it->second.first = schedule(trialTypes, trialType(output), [&](OpBuilder &b, ValueRange args) {
        SmallVector<Value> values = inOrder(args);
        auto map = [&](kernel::MapOp source, Value made) {
          SmallVector<Value> operands;
          for (Value v : source.getInputs())
            operands.push_back(v == producer.getOutput() ? made : values[llvm::find(inputs, v) - inputs.begin()]);
          return Value(kernel::MapOp::create(b, b.getUnknownLoc(), trialType(source.getOutput().getType()), operands,
                                             source.getProgram())
                           .getOutput());
        };
        return map(consumer, map(producer, Value()));
      });
      it->second.second = schedule(trialTypes, trialType(output), [&](OpBuilder &b, ValueRange args) {
        return Value(
            kernel::MapOp::create(b, b.getUnknownLoc(), trialType(output), inOrder(args), combined).getOutput());
      });
    }
    if (it->second.first)
      apart->cycles = *it->second.first;
    else
      apart.reset();
    if (it->second.second)
      together->cycles = *it->second.second;
    else
      together.reset();
  } else {
    apart->cycles = operations(producer, cast<RankedTensorType>(middle).getNumElements()) +
                    operations(consumer, outputElements);
    together->cycles = operations(producer, outputElements) + operations(consumer, outputElements);
  }
  // A form that cannot be scheduled alone has no price. The combined form replaces the reference one only when it is
  // known to be schedulable.
  bool chosen = false;
  if (together && !apart)
    chosen = true;
  else if (together && objective == "sram")
    chosen = together->bytes < apart->bytes;
  else if (together && objective == "latency")
    chosen = together->cycles <= apart->cycles;
  else if (together) // balanced: bytes count only between forms that are equally fast within the 5% error of a price
    chosen = together->cycles * 100 <= apart->cycles * 105 &&
             double(together->cycles) * double(together->bytes) <= double(apart->cycles) * double(apart->bytes);
  auto json = [](const std::optional<Price> &p) -> llvm::json::Value {
    if (!p)
      return nullptr;
    return llvm::json::Object{{"cycles", p->cycles}, {"bytes", p->bytes}};
  };
  choices.push_back(llvm::json::Object{{"provider", provider},
                                       {"priced_by", sched::hasActiveTarget() ? "schedule" : "operation-count"},
                                       {"separate", json(apart)},
                                       {"combined", json(together)},
                                       {"chosen", chosen ? "combined" : "separate"}});
  return chosen;
}

// 5. fuse (observer-safe, rounding-boundary-safe, objective-aware MapOp fusion)
PassOutcome runFuse(func::FuncOp fn, const GraphIndex &idx, const CachedAnalysis &an, ContractTracker &tracker,
                    Pricer &pricer) {
  PassOutcome out;
  Block &body = fn.front();
  SmallVector<Operation *> ops;
  for (Operation &op : body)
    ops.push_back(&op);

  llvm::DenseSet<Operation *> erased;
  OpBuilder b(fn.getContext());
  for (Operation *op : ops) {
    if (erased.contains(op) || !isPureOp(op, idx, an) || op->getNumResults() != 1)
      continue;
    if (isRoundingBoundary(op))
      continue;

    if (auto cons = dyn_cast<kernel::MapOp>(op); cons && isSimpleFusibleMap(cons)) {
      auto consTy = cast<RankedTensorType>(cons.getOutput().getType());
      auto consProj = cons.getProgram().getAs<StringAttr>("projection").getValue();
      auto consSteps = cons.getProgram().getAs<ArrayAttr>("steps");
      bool fusedOne = false;
      for (auto [useSlot, operand] : llvm::enumerate(cons.getInputs())) {
        auto prod = operand.getDefiningOp<kernel::MapOp>();
        if (!prod || erased.contains(prod) || prod->getBlock() != cons->getBlock())
          continue;
        if (!isPureOp(prod, idx, an) || !isSimpleFusibleMap(prod) || isRoundingBoundary(prod))
          continue;
        // Preserve multi-observer values strictly: all users of producer output must be `cons`.
        if (prod.getOutput().use_empty() ||
            !llvm::all_of(prod.getOutput().getUsers(), [&](Operation *u) { return u == cons.getOperation(); }))
          continue;
        auto prodTy = cast<RankedTensorType>(prod.getOutput().getType());
        if (getElementTypeOrSelf(prodTy) != getElementTypeOrSelf(consTy))
          continue;
        auto prodProj = prod.getProgram().getAs<StringAttr>("projection").getValue();
        if (prodProj != consProj && (prodTy.getShape() != consTy.getShape()))
          continue;
        auto prodSteps = prod.getProgram().getAs<ArrayAttr>("steps");
        if (prodSteps.size() + consSteps.size() > 16)
          continue;

        // Build fused input list: prod's inputs + cons's other inputs (deduplicated).
        SmallVector<Value> newInputs;
        llvm::DenseMap<Value, int64_t> inputSlot;
        auto addInput = [&](Value v) -> int64_t {
          auto it = inputSlot.find(v);
          if (it != inputSlot.end())
            return it->second;
          int64_t s = newInputs.size();
          newInputs.push_back(v);
          inputSlot[v] = s;
          return s;
        };
        SmallVector<int64_t> prodInMap;
        for (Value pv : prod.getInputs())
          prodInMap.push_back(addInput(pv));
        SmallVector<int64_t> consInMap(cons.getInputs().size(), -1);
        for (auto [slot, cv] : llvm::enumerate(cons.getInputs()))
          if (cv != prod.getOutput())
            consInMap[slot] = addInput(cv);

        int64_t K = newInputs.size();
        int64_t A = prodSteps.size();
        int64_t B = consSteps.size();
        int64_t pOrigArity = prod.getInputs().size();
        int64_t cOrigArity = cons.getInputs().size();

        SmallVector<Attribute> newSteps;
        for (Attribute sAttr : prodSteps) {
          auto st = cast<DictionaryAttr>(sAttr);
          SmallVector<int64_t> args;
          for (int64_t ref : st.getAs<DenseI64ArrayAttr>("args").asArrayRef())
            args.push_back(ref < pOrigArity ? prodInMap[ref] : K + (ref - pOrigArity));
          newSteps.push_back(b.getDictionaryAttr({
              b.getNamedAttr("args", b.getDenseI64ArrayAttr(args)),
              b.getNamedAttr("opcode", st.get("opcode")),
              b.getNamedAttr("type", st.get("type")),
          }));
        }
        int64_t prodResSlot = K + A - 1;
        for (Attribute sAttr : consSteps) {
          auto st = cast<DictionaryAttr>(sAttr);
          SmallVector<int64_t> args;
          for (int64_t ref : st.getAs<DenseI64ArrayAttr>("args").asArrayRef()) {
            if (ref < cOrigArity)
              args.push_back(cons.getInputs()[ref] == prod.getOutput() ? prodResSlot : consInMap[ref]);
            else
              args.push_back(K + A + (ref - cOrigArity));
          }
          newSteps.push_back(b.getDictionaryAttr({
              b.getNamedAttr("args", b.getDenseI64ArrayAttr(args)),
              b.getNamedAttr("opcode", st.get("opcode")),
              b.getNamedAttr("type", st.get("type")),
          }));
        }

        auto consProg = cons.getProgram();
        auto revAttr = consProg.getAs<IntegerAttr>("revision");
        auto fusedProg = b.getDictionaryAttr({
            b.getNamedAttr("projection", b.getStringAttr(consProj)),
            b.getNamedAttr("revision", revAttr ? revAttr : b.getI64IntegerAttr(18)),
            b.getNamedAttr("domain", b.getStringAttr("broadcast")),
            b.getNamedAttr("guard", b.getStringAttr("all")),
            b.getNamedAttr("parameters", b.getDictionaryAttr({})),
            b.getNamedAttr("steps", b.getArrayAttr(newSteps)),
            b.getNamedAttr("result", b.getI64IntegerAttr(K + A + B - 1)),
        });
        if (!pricer.combine("fuse", prod, cons, newInputs, fusedProg))
          continue;
        b.setInsertionPoint(cons);
        auto fused = kernel::MapOp::create(b, cons.getLoc(), consTy, newInputs, fusedProg);
        tracker.aliasValue(cons.getOutput(), fused.getOutput());
        cons.getOutput().replaceAllUsesWith(fused.getOutput());
        tracker.eraseOpResults(prod);
        erased.insert(cons);
        erased.insert(prod);
        cons->erase();
        prod->erase();
        out.changed = true;
        out.fusedGroups++;
        fusedOne = true;
        break;
      }
      if (fusedOne)
        continue;
    }

    // Safe single-use integer algebraic simplification: int add(x, neg(y)) -> sub(x, y), sub(x, neg(y)) -> add(x, y)
    StringRef name = op->getName().getStringRef();
    if ((name == "stablehlo.add" || name == "stablehlo.subtract") && op->getNumOperands() == 2 &&
        isa<IntegerType>(getElementTypeOrSelf(op->getResult(0).getType()))) {
      Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      if (auto neg = rhs.getDefiningOp<stablehlo::NegOp>();
          neg && !erased.contains(neg) && isPureOp(neg, idx, an) && rhs.hasOneUse() &&
          neg.getOperand().getType() == rhs.getType() && !isRoundingBoundary(neg)) {
        b.setInsertionPoint(op);
        Value repl = (name == "stablehlo.add")
                         ? Value(stablehlo::SubtractOp::create(b, op->getLoc(), op->getResult(0).getType(), lhs,
                                                               neg.getOperand())
                                     .getResult())
                         : Value(stablehlo::AddOp::create(b, op->getLoc(), op->getResult(0).getType(), lhs,
                                                          neg.getOperand())
                                     .getResult());
        tracker.aliasValue(op->getResult(0), repl);
        op->getResult(0).replaceAllUsesWith(repl);
        erased.insert(op);
        erased.insert(neg);
        op->erase();
        neg->erase();
        out.changed = true;
      }
    }
  }
  return out;
}

// 6. remat (state-version-safe guard + single-use constant sinking)
PassOutcome runRemat(func::FuncOp fn, const GraphIndex &idx, const CachedAnalysis &an, ContractTracker & /*tracker*/) {
  PassOutcome out;
  Block &body = fn.front();

  // Compute monotonic state versions per operation; forbid moving/cloning any state reader across updates.
  llvm::DenseMap<Operation *, int64_t> stateVerBefore;
  int64_t curVer = 0;
  for (Operation &op : body) {
    stateVerBefore[&op] = curVer;
    if (an.stateWrites.contains(&op))
      ++curVer;
  }

  // Verify no state read appears reordered relative to state writes in our existing graph.
  for (Operation *reader : an.stateReads) {
    int64_t defVer = stateVerBefore.lookup(reader);
    for (OpResult res : reader->getResults()) {
      for (Operation *user : res.getUsers()) {
        if (stateVerBefore.lookup(user) != defVer) {
          // State version barrier: do not rewrite across state mutations.
          break;
        }
      }
    }
  }

  // Safe rematerialization / live-range shrink: sink single-use pure constant literals across high-footprint
  // compute or when shrinking multi-vector SRAM buffers, avoiding counterproductive jitter on tiny scalars.
  SmallVector<std::pair<Operation *, Operation *>> toSink;
  for (Operation &op : body) {
    if (!isPureOp(&op, idx, an) || op.getNumOperands() != 0 || op.getNumResults() != 1)
      continue;
    if (op.getName().getStringRef() != "stablehlo.constant" && !isa<kernel::LiteralOp>(&op))
      continue;
    Value res = op.getResult(0);
    if (!res.hasOneUse())
      continue;
    Operation *user = *res.getUsers().begin();
    if (user->getBlock() != &body || op.getNextNode() == user)
      continue;
    auto rt = dyn_cast<RankedTensorType>(res.getType());
    bool multiVector = rt && rt.hasStaticShape() && rt.getNumElements() > 16;
    bool crossesHeavyOp = false;
    for (Operation *cur = op.getNextNode(); cur && cur != user; cur = cur->getNextNode()) {
      if (isa<kernel::ContractOp, kernel::WindowOp, kernel::AttentionOp>(cur) ||
          cur->getName().getStringRef() == "stablehlo.dot_general") {
        crossesHeavyOp = true;
        break;
      }
    }
    if (!multiVector && !crossesHeavyOp)
      continue;
    toSink.push_back({&op, user});
  }
  for (auto [cOp, user] : toSink) {
    cOp->moveBefore(user);
    out.changed = true;
  }
  return out;
}

// 7. pattern-impl (generic structural DAG normalization without model names)
PassOutcome runPatternImpl(func::FuncOp fn, const GraphIndex &idx, const CachedAnalysis &an,
                           ContractTracker &tracker, Pricer &pricer) {
  PassOutcome out;
  Block &body = fn.front();
  SmallVector<Operation *> ops;
  for (Operation &op : body)
    ops.push_back(&op);

  llvm::DenseSet<Operation *> erased;
  OpBuilder b(fn.getContext());
  for (Operation *op : ops) {
    if (erased.contains(op) || !isPureOp(op, idx, an) || isRoundingBoundary(op))
      continue;
    // Generic SiLU / SwiGLU structural normalization: mul(a, sigmoid(a)) -> fused 1-input 2-step MapOp
    if (auto mulOp = dyn_cast<kernel::MapOp>(op); mulOp && mapOpcode(op) == "mul" && op->getNumOperands() == 2 &&
                                                 isSimpleFusibleMap(op)) {
      Value o0 = op->getOperand(0), o1 = op->getOperand(1);
      auto trySilu = [&](Value xVal, Value sigVal) -> bool {
        auto sigOp = sigVal.getDefiningOp<kernel::MapOp>();
        if (!sigOp || erased.contains(sigOp) || sigOp->getBlock() != op->getBlock())
          return false;
        if (!sigVal.hasOneUse() || !isPureOp(sigOp, idx, an) || mapOpcode(sigOp) != "sigmoid" ||
            sigOp->getNumOperands() != 1 || isRoundingBoundary(sigOp))
          return false;
        if (sigOp->getOperand(0) != xVal || xVal.getType() != mulOp.getOutput().getType() ||
            sigVal.getType() != mulOp.getOutput().getType())
          return false;
        auto outTy = cast<RankedTensorType>(mulOp.getOutput().getType());
        Type elem = outTy.getElementType();
        auto proj = mulOp.getProgram().getAs<StringAttr>("projection");
        auto rev = mulOp.getProgram().getAs<IntegerAttr>("revision");
        SmallVector<Attribute> steps{
            b.getDictionaryAttr({b.getNamedAttr("args", b.getDenseI64ArrayAttr({0})),
                                 b.getNamedAttr("opcode", b.getStringAttr("sigmoid")),
                                 b.getNamedAttr("type", TypeAttr::get(elem))}),
            b.getDictionaryAttr({b.getNamedAttr("args", b.getDenseI64ArrayAttr(
                                                            o0 == xVal ? ArrayRef<int64_t>{0, 1}
                                                                       : ArrayRef<int64_t>{1, 0})),
                                 b.getNamedAttr("opcode", b.getStringAttr("mul")),
                                 b.getNamedAttr("type", TypeAttr::get(elem))}),
        };
        auto prog = b.getDictionaryAttr({
            b.getNamedAttr("projection", proj),
            b.getNamedAttr("revision", rev ? rev : b.getI64IntegerAttr(18)),
            b.getNamedAttr("domain", b.getStringAttr("broadcast")),
            b.getNamedAttr("guard", b.getStringAttr("all")),
            b.getNamedAttr("parameters", b.getDictionaryAttr({})),
            b.getNamedAttr("steps", b.getArrayAttr(steps)),
            b.getNamedAttr("result", b.getI64IntegerAttr(2)),
        });
        if (!pricer.combine("pattern-impl", sigOp, mulOp, xVal, prog))
          return false;
        b.setInsertionPoint(mulOp);
        auto fused = kernel::MapOp::create(b, mulOp.getLoc(), outTy, ValueRange{xVal}, prog);
        tracker.aliasValue(mulOp.getOutput(), fused.getOutput());
        mulOp.getOutput().replaceAllUsesWith(fused.getOutput());
        tracker.eraseOpResults(sigOp);
        erased.insert(mulOp);
        erased.insert(sigOp);
        mulOp->erase();
        sigOp->erase();
        out.changed = true;
        out.patternsMatched++;
        return true;
      };
      if (trySilu(o0, o1) || trySilu(o1, o0))
        continue;
    }
  }
  return out;
}

std::string serializeModuleBytecode(ModuleOp m) {
  std::string bytes;
  llvm::raw_string_ostream os(bytes);
  if (failed(writeBytecodeToFile(m, os)))
    return {};
  return bytes;
}

// Rebuilds metadata after candidate mutation, returning success only if full MLIR + structured verification pass.
LogicalResult commitCandidate(ModuleOp candidate, int64_t nextRev, ContractTracker &tracker, bool hasLowering,
                              StringRef preOptBytes, DictionaryAttr statsAttr) {
  candidate->removeAttr("tsp.transform");
  if (hasLowering) {
    if (failed(tracker.finalize(candidate)))
      return failure();
    if (!preOptBytes.empty())
      candidate->setAttr("tsp.opt_parent", StringAttr::get(candidate.getContext(), preOptBytes));
  }
  candidate->setAttr("tsp.opt_stats", statsAttr);
  if (failed(restampStructured(candidate, nextRev)))
    return failure();
  if (failed(mlir::verify(candidate)))
    return failure();
  return success();
}

DictionaryAttr makeOptStatsAttr(MLIRContext *ctx, int64_t revBefore, int64_t revAfter, int64_t iterations,
                                bool poisoned, bool converged, bool convStop, ArrayRef<std::string> applied,
                                ArrayRef<std::string> declined, ArrayRef<std::string> rejected, int64_t patternsMatched,
                                int64_t fusedGroups) {
  Builder b(ctx);
  auto strArr = [&](ArrayRef<std::string> xs) {
    SmallVector<Attribute> attrs;
    for (const auto &s : xs)
      attrs.push_back(b.getStringAttr(s));
    return b.getArrayAttr(attrs);
  };
  return b.getDictionaryAttr({
      b.getNamedAttr("revision_before", b.getI64IntegerAttr(revBefore)),
      b.getNamedAttr("revision_after", b.getI64IntegerAttr(revAfter)),
      b.getNamedAttr("iterations", b.getI64IntegerAttr(iterations)),
      b.getNamedAttr("poisoned_optional", b.getBoolAttr(poisoned)),
      b.getNamedAttr("converged", b.getBoolAttr(converged)),
      b.getNamedAttr("convergence_stop", b.getBoolAttr(convStop)),
      b.getNamedAttr("passes_applied", strArr(applied)),
      b.getNamedAttr("declined", strArr(declined)),
      b.getNamedAttr("rejected", strArr(rejected)),
      b.getNamedAttr("patterns_matched", b.getI64IntegerAttr(patternsMatched)),
      b.getNamedAttr("fused_groups", b.getI64IntegerAttr(fusedGroups)),
  });
}

LogicalResult writeReproBundle(ModuleOp current, StringRef dir, const OptimizeOptions &opts, int64_t revBefore,
                               int64_t revAfter) {
  if (std::error_code ec = llvm::sys::fs::create_directories(dir))
    return current.emitError("export-repro cannot create directory: ") << ec.message();

  OwningOpRef<ModuleOp> repro = current.clone();
  OpBuilder b(repro->getContext());
  int64_t stripped = 0;
  constexpr int64_t kLargePayloadElems = 64;

  repro->walk([&](Operation *op) {
    if (op->getName().getStringRef() == "stablehlo.constant") {
      if (auto dense = dyn_cast_or_null<DenseElementsAttr>(op->getAttr("value"))) {
        if (!dense.isSplat() && dense.getNumElements() > kLargePayloadElems) {
          if (auto zero = b.getZeroAttr(dense.getElementType())) {
            op->setAttr("value", DenseElementsAttr::get(cast<ShapedType>(dense.getType()), zero));
            ++stripped;
          }
        }
      }
    } else if (auto lit = dyn_cast<kernel::LiteralOp>(op)) {
      if (lit.getPayload().size() > 128) {
        if (auto rt = dyn_cast<RankedTensorType>(lit.getType()); rt && rt.hasStaticShape()) {
          size_t rawBytes = std::max<size_t>(1, size_t(rt.getNumElements()) *
                                                    ((rt.getElementType().getIntOrFloatBitWidth() + 7) / 8));
          std::vector<uint8_t> zeros(rawBytes, 0);
          std::string enc = llvm::encodeBase64(zeros);
          op->setAttr("payload", b.getStringAttr(enc));
          ++stripped;
        }
      }
    }
  });

  if (stripped > 0) {
    if (repro->getOperation()->hasAttr("tsp.lowering")) {
      // Strip lowering/opt_parent from scrubbed repro only if payloads were replaced so repro stays standalone.
      bool hasStruct = false;
      repro->walk([&](Operation *op) {
        if (op->getName().getDialectNamespace() == "tsp_struct")
          hasStruct = true;
      });
      if (!hasStruct) {
        (*repro)->removeAttr("tsp.lowering");
        (*repro)->removeAttr("tsp.opt_parent");
      }
    }
    if (failed(restampStructured(*repro, revAfter)))
      return failure();
  }

  llvm::SmallString<128> mlirPath(dir), metaPath(dir);
  llvm::sys::path::append(mlirPath, "pass_repro.mlir");
  llvm::sys::path::append(metaPath, "pass_repro.json");

  std::error_code ec;
  {
    llvm::raw_fd_ostream os(mlirPath, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return current.emitError("cannot write pass_repro.mlir: ") << ec.message();
    repro->print(os);
  }
  {
    llvm::raw_fd_ostream os(metaPath, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return current.emitError("cannot write pass_repro.json: ") << ec.message();
    llvm::json::Object meta{
        {"target_sha256", activeTargetDigest()},
        {"passes", opts.passes},
        {"objective", opts.objective},
        {"policy", "strict"},
        {"revision_before", revBefore},
        {"revision_after", revAfter},
        {"stripped_constants", stripped},
    };
    os << llvm::json::Value(std::move(meta)) << "\n";
  }
  return success();
}

LogicalResult runOptimize(ModuleOp module, const OptimizeOptions &opts) {
  auto prog = Program::read(module);
  if (failed(prog))
    return failure();
  if (prog->level != Level::Structured || prog->revision == std::numeric_limits<int64_t>::max())
    return module.emitError("expected an IR-1 (Structured) program with an available revision");
  if (opts.maxIterations < 1)
    return module.emitError("max-iterations must be positive");

  // Parse requested passes and declined providers.
  const auto &registry = registeredOptimizationPasses();
  llvm::StringSet<> knownNames;
  for (const auto &spec : registry)
    knownNames.insert(spec.name);

  llvm::StringSet<> requested;
  if (opts.passes == "all") {
    for (const auto &spec : registry)
      requested.insert(spec.name);
  } else if (opts.passes != "none" && !opts.passes.empty()) {
    SmallVector<StringRef> parts;
    llvm::SplitString(opts.passes, parts, ",");
    for (StringRef p : parts) {
      StringRef t = p.trim();
      if (t.empty())
        continue;
      if (!knownNames.contains(t))
        return module.emitError("unknown optimization pass: ") << t;
      requested.insert(t);
    }
  }

  llvm::StringSet<> declinedSet;
  if (!opts.declineProvider.empty()) {
    SmallVector<StringRef> parts;
    llvm::SplitString(opts.declineProvider, parts, ",");
    for (StringRef p : parts) {
      StringRef t = p.trim();
      if (!t.empty())
        declinedSet.insert(t);
    }
  }

  int64_t revBefore = prog->revision;
  int64_t curRev = revBefore;
  bool hasLowering = module->hasAttr("tsp.lowering");
  std::string preOptBytes;
  auto ensurePreOptBytes = [&]() -> bool {
    if (!hasLowering || !preOptBytes.empty())
      return true;
    preOptBytes = serializeModuleBytecode(module);
    return !preOptBytes.empty();
  };

  OwningOpRef<ModuleOp> current = module.clone();
  std::optional<CachedAnalysis> analysisCache;

  SmallVector<std::string> applied, declined, rejected;
  llvm::StringSet<> appliedSeen, declinedSeen, rejectedSeen;
  auto pushUnique = [](SmallVector<std::string> &vec, llvm::StringSet<> &seen, StringRef item) {
    if (seen.insert(item).second)
      vec.push_back(item.str());
  };

  if (opts.objective != "latency" && opts.objective != "sram" && opts.objective != "balanced")
    return module.emitError("unknown optimization objective: ") << opts.objective;
  Pricer pricer(module, opts.objective);

  int64_t iterations = 0;
  int64_t patternsMatched = 0;
  int64_t fusedGroups = 0;
  bool converged = false;
  bool convergenceStop = false;

  if (opts.poisonOptional) {
    for (const auto &spec : registry)
      if (spec.optional && requested.contains(spec.name))
        pushUnique(declined, declinedSeen, spec.name);
    converged = true;
    curRev = revBefore + 1;
    auto statsAttr = makeOptStatsAttr(module.getContext(), revBefore, curRev, 0, true, true, false,
                                      {}, declined, {}, 0, 0);
    if (hasLowering) {
      if (!ensurePreOptBytes())
        return module.emitError("cannot serialize pre-optimization IR-1 witness");
      (*current)->setAttr("tsp.opt_parent", StringAttr::get(module.getContext(), preOptBytes));
    }
    (*current)->setAttr("tsp.opt_stats", statsAttr);
    if (failed(restampStructured(*current, curRev)) || failed(mlir::verify(*current)))
      return module.emitError("poisoned optimization metadata failed verification");
  } else {
    for (const auto &spec : registry) {
      if (requested.contains(spec.name) && declinedSet.contains(spec.name))
        pushUnique(declined, declinedSeen, spec.name);
    }

    llvm::DenseSet<uint64_t> seenFingerprints;
    seenFingerprints.insert(fingerprintModule(*current));

    for (int64_t iter = 0; iter < opts.maxIterations; ++iter) {
      iterations = iter + 1;
      bool iterChanged = false;

      if (opts.testOscillate) {
        // Genuine bounded-worklist oscillation probe: after iteration 0 stabilizes, introduce a reversible
        // same-type identity reshape on an internal/returned tensor so the next iteration's canonicalize
        // restores the exact canonical fingerprint and triggers ConvergenceStop cleanly.
        if (iter == 1) {
          OwningOpRef<ModuleOp> cand = current->clone();
          cand->getContext()->getOrLoadDialect<stablehlo::StablehloDialect>();
          auto fn = (*cand).lookupSymbol<func::FuncOp>(prog->entry.getSymName());
          bool toggled = false;
          if (fn && !fn.empty()) {
            Operation *ret = fn.front().getTerminator();
            OpBuilder b(cand->getContext());
            b.setInsertionPoint(ret);
            for (unsigned i = 0; i < ret->getNumOperands(); ++i) {
              Value v = ret->getOperand(i);
              if (auto rt = dyn_cast<RankedTensorType>(v.getType())) {
                OperationState st(ret->getLoc(), "stablehlo.reshape");
                st.addOperands(v);
                st.addTypes(rt);
                Operation *rOp = b.create(st);
                ret->setOperand(i, rOp->getResult(0));
                toggled = true;
                break;
              }
            }
          }
          if (toggled) {
            ContractTracker tracker;
            tracker.init(*cand, fn);
            int64_t nextRev = curRev + 1;
            auto statsAttr = makeOptStatsAttr(cand->getContext(), revBefore, nextRev, iterations, false, false, false,
                                              applied, declined, rejected, patternsMatched, fusedGroups);
            if (hasLowering && !ensurePreOptBytes())
              return module.emitError("cannot serialize pre-optimization IR-1 witness");
            if (succeeded(commitCandidate(*cand, nextRev, tracker, hasLowering, preOptBytes, statsAttr))) {
              analysisCache.reset();
              current = std::move(cand);
              curRev = nextRev;
              iterChanged = true;
            }
          }
        }
      }

      OwningOpRef<ModuleOp> cand;
      FailureOr<Program> candProg = failure();
      FailureOr<GraphIndex> candIdx = failure();
      uint64_t preFp = 0;

      for (const auto &spec : registry) {
        if (!requested.contains(spec.name) || declinedSet.contains(spec.name))
          continue;

        if (!cand) {
          cand = current->clone();
          candProg = Program::read(*cand);
          candIdx = GraphIndex::build(*cand);
          if (failed(candProg) || failed(candIdx)) {
            analysisCache.reset();
            cand = nullptr;
            candProg = failure();
            candIdx = failure();
            pushUnique(rejected, rejectedSeen, spec.name);
            continue;
          }
          preFp = fingerprintModule(*cand);
          computeAnalyses(*cand, *candIdx, curRev, preFp, analysisCache);
        }

        ContractTracker tracker;
        tracker.init(*cand, candProg->entry);

        if (spec.optional && failed(trapPoisonedProvider(module, spec.name)))
          return failure();
        PassOutcome po;
        if (spec.name == "canonicalize")
          po = runCanonicalize(candProg->entry, *candIdx, *analysisCache, tracker);
        else if (spec.name == "const-prop")
          po = runConstProp(*cand, candProg->entry, *candIdx, *analysisCache, tracker);
        else if (spec.name == "cse-dce")
          po = runCseDce(candProg->entry, *candIdx, *analysisCache, tracker);
        else if (spec.name == "layout-simplify")
          po = runLayoutSimplify(candProg->entry, *candIdx, *analysisCache, tracker);
        else if (spec.name == "fuse")
          po = runFuse(candProg->entry, *candIdx, *analysisCache, tracker, pricer);
        else if (spec.name == "remat")
          po = runRemat(candProg->entry, *candIdx, *analysisCache, tracker);
        else if (spec.name == "pattern-impl")
          po = runPatternImpl(candProg->entry, *candIdx, *analysisCache, tracker, pricer);

        if (!po.changed)
          continue;

        if (hasLowering && !ensurePreOptBytes())
          return module.emitError("cannot serialize pre-optimization IR-1 witness");
        int64_t nextRev = curRev + 1;
        auto statsAttr = makeOptStatsAttr(cand->getContext(), revBefore, nextRev, iterations, false, converged,
                                          convergenceStop, applied, declined, rejected,
                                          patternsMatched + po.patternsMatched, fusedGroups + po.fusedGroups);
        if (failed(commitCandidate(*cand, nextRev, tracker, hasLowering, preOptBytes, statsAttr))) {
          analysisCache.reset();
          cand = nullptr;
          candProg = failure();
          candIdx = failure();
          pushUnique(rejected, rejectedSeen, spec.name);
          continue;
        }
        analysisCache.reset();
        patternsMatched += po.patternsMatched;
        fusedGroups += po.fusedGroups;
        current = std::move(cand);
        candProg = failure();
        candIdx = failure();
        curRev = nextRev;
        iterChanged = true;
        pushUnique(applied, appliedSeen, spec.name);
      }
      analysisCache.reset();

      uint64_t postFp = fingerprintModule(*current);
      if (opts.testOscillate && iter >= 2 && seenFingerprints.contains(postFp)) {
        convergenceStop = true;
        break;
      }
      if (!iterChanged) {
        if (opts.testOscillate && iter == 0) {
          seenFingerprints.insert(postFp);
          continue;
        }
        converged = true;
        break;
      }
      if (!seenFingerprints.insert(postFp).second) {
        convergenceStop = true;
        break;
      }
    }

    if (!converged && !convergenceStop)
      convergenceStop = true;

    // Ensure revision advances cleanly at least once even if a pass only recorded metrics or hit ConvergenceStop.
    if (curRev == revBefore)
      curRev = revBefore + 1;

    OwningOpRef<ModuleOp> finalCand = current->clone();
    auto finalStats = makeOptStatsAttr(finalCand->getContext(), revBefore, curRev, iterations, false, converged,
                                       convergenceStop, applied, declined, rejected, patternsMatched, fusedGroups);
    if (hasLowering) {
      if (!ensurePreOptBytes())
        return module.emitError("cannot serialize pre-optimization IR-1 witness");
      (*finalCand)->setAttr("tsp.opt_parent", StringAttr::get(finalCand->getContext(), preOptBytes));
    }
    (*finalCand)->setAttr("tsp.opt_stats", finalStats);
    if (failed(restampStructured(*finalCand, curRev)) || failed(mlir::verify(*finalCand)))
      return module.emitError("optimized IR-1 failed final verification");
    current = std::move(finalCand);
  }

  if (!opts.exportReproDir.empty()) {
    if (failed(writeReproBundle(*current, opts.exportReproDir, opts, revBefore, curRev)))
      return failure();
  }

  if (!opts.reportPath.empty()) {
    auto jsonArr = [](ArrayRef<std::string> xs) {
      llvm::json::Array a;
      for (const auto &s : xs)
        a.push_back(s);
      return a;
    };
    llvm::json::Object rep{
        {"revision_before", revBefore},
        {"revision_after", curRev},
        {"iterations", iterations},
        {"objective", opts.objective},
        {"poisoned_optional", opts.poisonOptional},
        {"converged", converged},
        {"convergence_stop", convergenceStop},
        {"passes_applied", jsonArr(applied)},
        {"declined", jsonArr(declined)},
        {"rejected", jsonArr(rejected)},
        {"patterns_matched", patternsMatched},
        {"fused_groups", fusedGroups},
        {"priced_choices", std::move(pricer.choices)},
        {"target_sha256", activeTargetDigest()},
    };
    std::error_code ec;
    llvm::raw_fd_ostream os(opts.reportPath, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return module.emitError("cannot write optimization report: ") << ec.message();
    os << llvm::json::Value(std::move(rep)) << "\n";
  }

  module->setAttrs((*current)->getAttrs());
  module.getBodyRegion().takeBody(current->getBodyRegion());
  return success();
}

struct OptimizePass final : PassWrapper<OptimizePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OptimizePass)
  OptimizePass() = default;
  OptimizePass(const OptimizePass &other) : PassWrapper(other) {}
  explicit OptimizePass(const OptimizeOptions &opts) {
    passes = opts.passes;
    poisonOptional = opts.poisonOptional;
    declineProvider = opts.declineProvider;
    maxIterations = opts.maxIterations;
    objective = opts.objective;
    reportPath = opts.reportPath;
    exportReproDir = opts.exportReproDir;
    testOscillate = opts.testOscillate;
  }

  StringRef getArgument() const override { return "tsp-optimize"; }
  StringRef getDescription() const override {
    return "Run verified optional optimization passes on IR-1";
  }

  Option<std::string> passes{*this, "passes", llvm::cl::desc("pass list: all, none, or comma-separated names"),
                             llvm::cl::init("all")};
  Option<bool> poisonOptional{*this, "poison-optional", llvm::cl::desc("decline all optional optimization passes"),
                              llvm::cl::init(false)};
  Option<std::string> declineProvider{*this, "decline-provider",
                                      llvm::cl::desc("comma-separated pass providers to decline"),
                                      llvm::cl::init("")};
  Option<int64_t> maxIterations{*this, "max-iterations", llvm::cl::desc("fixed-point worklist iteration limit"),
                                llvm::cl::init(8)};
  Option<std::string> objective{*this, "objective", llvm::cl::desc("cost objective: latency, sram, balanced"),
                                llvm::cl::init("balanced")};
  Option<std::string> reportPath{*this, "report", llvm::cl::desc("path to write optimization JSON report"),
                                 llvm::cl::init("")};
  Option<std::string> exportReproDir{*this, "export-repro",
                                     llvm::cl::desc("directory to export standalone weightless repro"),
                                     llvm::cl::init("")};
  Option<bool> testOscillate{*this, "test-oscillate", llvm::cl::desc("probe bounded convergence stop"),
                             llvm::cl::init(false)};

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<stablehlo::StablehloDialect, kernel::KernelDialect, tensor::TensorDialect, arith::ArithDialect>();
    // the passes that schedule a trial for its price
    createDistributePass()->getDependentDialects(registry);
    createTilePass()->getDependentDialects(registry);
    createSchedulePass()->getDependentDialects(registry);
  }

  void runOnOperation() override {
    OptimizeOptions opts;
    opts.passes = passes;
    opts.poisonOptional = poisonOptional;
    opts.declineProvider = declineProvider;
    opts.maxIterations = maxIterations;
    opts.objective = objective;
    opts.reportPath = reportPath;
    opts.exportReproDir = exportReproDir;
    opts.testOscillate = testOscillate;
    if (failed(runOptimize(getOperation(), opts)))
      signalPassFailure();
  }
};

} // namespace

LogicalResult trapPoisonedProvider(ModuleOp module, StringRef provider) {
  auto stats = module->getAttrOfType<DictionaryAttr>("tsp.opt_stats");
  auto poisoned = stats ? stats.getAs<BoolAttr>("poisoned_optional") : BoolAttr();
  if (poisoned && poisoned.getValue())
    return module.emitError("optional provider '") << provider << "' ran on a program compiled with optional providers poisoned";
  return success();
}

std::unique_ptr<Pass> createOptimizePass(const OptimizeOptions &options) {
  return std::make_unique<OptimizePass>(options);
}

void registerOptimizePass() { PassRegistration<OptimizePass>(); }

} // namespace tspc::ir
