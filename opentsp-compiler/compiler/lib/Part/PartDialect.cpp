//===- PartDialect.cpp - tsp_part dialect and attribute verifiers ---------===//
#include "tspc/Part/PartOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;
using namespace tspc::part;

#include "tspc/Part/PartOpsDialect.cpp.inc"

namespace {

bool isValidAxisName(StringRef s) { return s == "tp" || s == "ep" || s == "cp" || s == "dp"; }

bool isValidPartialKind(StringRef s) { return s == "sum" || s == "max" || s == "lse"; }

bool isValidStageMode(StringRef s) { return s == "cutter" || s == "explicit"; }

bool isValidReduceKind(StringRef s) { return s == "add" || s == "max"; }

bool isValidReduceTree(StringRef s) { return s == "balanced" || s == "linear"; }

LogicalResult verifyChipList(Operation *op, ArrayRef<int64_t> chips) {
  if (chips.empty())
    return op->emitOpError("requires non-empty chips list");
  llvm::DenseSet<int64_t> seen;
  for (int64_t c : chips) {
    if (c < 0)
      return op->emitOpError("chip id must be non-negative (got ") << c << ")";
    if (!seen.insert(c).second)
      return op->emitOpError("duplicate chip id ") << c;
  }
  return success();
}

LogicalResult verifyCounts(Operation *op, std::optional<ArrayRef<int64_t>> counts, int64_t G, int64_t V) {
  if (!counts)
    return success();
  if (int64_t(counts->size()) != G)
    return op->emitOpError("counts length (") << counts->size() << ") must equal chip count (" << G << ")";
  int64_t sum = 0;
  for (int64_t n : *counts) {
    if (n < 0)
      return op->emitOpError("counts entries must be non-negative");
    if (n > V - sum)
      return op->emitOpError("counts sum exceeds vector count ") << V;
    sum += n;
  }
  if (sum != V)
    return op->emitOpError("counts sum (") << sum << ") must equal vector count (" << V << ")";
  return success();
}

LogicalResult collectMeshAxes(Operation *op, ArrayAttr axesAttr, llvm::StringSet<> &axesOut, int64_t &productOut) {
  if (!axesAttr || axesAttr.empty())
    return op->emitOpError("tsp_part.mesh requires a non-empty axes array");
  productOut = 1;
  for (Attribute el : axesAttr) {
    auto dict = dyn_cast<DictionaryAttr>(el);
    if (!dict)
      return op->emitOpError("mesh axis entry must be a dictionary");
    for (NamedAttribute kv : dict) {
      StringRef k = kv.getName().getValue();
      if (k != "name" && k != "size")
        return op->emitOpError("unknown mesh axis key '") << k << "'";
    }
    auto nameAttr = dict.getAs<StringAttr>("name");
    auto sizeAttr = dict.getAs<IntegerAttr>("size");
    if (!nameAttr || !sizeAttr)
      return op->emitOpError("mesh axis entry requires 'name' (str) and 'size' (int)");
    StringRef name = nameAttr.getValue();
    if (!isValidAxisName(name))
      return op->emitOpError("invalid mesh axis name '") << name << "' (expected tp, ep, cp, or dp)";
    if (!axesOut.insert(name).second)
      return op->emitOpError("duplicate mesh axis '") << name << "'";
    int64_t sz = sizeAttr.getInt();
    if (sz < 1)
      return op->emitOpError("mesh axis '") << name << "' size must be >= 1";
    productOut *= sz;
  }
  return success();
}

LogicalResult verifyShardingAttr(Operation *op, Attribute val, std::optional<int64_t> expectedRank) {
  auto dict = dyn_cast<DictionaryAttr>(val);
  if (!dict)
    return op->emitOpError("tsp_part.sharding must be a dictionary");
  for (NamedAttribute kv : dict) {
    StringRef k = kv.getName().getValue();
    if (k != "mesh" && k != "dims" && k != "partial" && k != "shard_hint")
      return op->emitOpError("unknown key '") << k << "' in tsp_part.sharding";
  }
  auto meshRef = dict.getAs<FlatSymbolRefAttr>("mesh");
  if (!meshRef)
    return op->emitOpError("tsp_part.sharding requires 'mesh' as a flat symbol ref");
  auto meshOp = SymbolTable::lookupNearestSymbolFrom<MeshOp>(op, meshRef);
  if (!meshOp)
    return op->emitOpError("tsp_part.sharding references unknown mesh ") << meshRef;
  llvm::StringSet<> meshAxes;
  int64_t prod = 1;
  if (failed(collectMeshAxes(meshOp, meshOp.getAxes(), meshAxes, prod)))
    return failure();

  auto dimsAttr = dict.getAs<ArrayAttr>("dims");
  if (!dimsAttr)
    return op->emitOpError("tsp_part.sharding requires 'dims' array");
  if (expectedRank && int64_t(dimsAttr.size()) != *expectedRank)
    return op->emitOpError("tsp_part.sharding dims length (")
           << dimsAttr.size() << ") does not match tensor rank (" << *expectedRank << ")";

  llvm::StringSet<> usedAxes;
  for (Attribute dimEl : dimsAttr) {
    auto dimDict = dyn_cast<DictionaryAttr>(dimEl);
    if (!dimDict)
      return op->emitOpError("tsp_part.sharding dim entry must be a dictionary");
    for (NamedAttribute kv : dimDict) {
      StringRef k = kv.getName().getValue();
      if (k != "axes" && k != "open")
        return op->emitOpError("unknown key '") << k << "' in tsp_part.sharding dim";
    }
    auto axArr = dimDict.getAs<ArrayAttr>("axes");
    if (!axArr)
      return op->emitOpError("tsp_part.sharding dim entry requires 'axes' array");
    if (Attribute openAttr = dimDict.get("open"))
      if (!isa<BoolAttr>(openAttr))
        return op->emitOpError("tsp_part.sharding dim 'open' must be bool");
    for (Attribute axAttr : axArr) {
      auto axStr = dyn_cast<StringAttr>(axAttr);
      if (!axStr)
        return op->emitOpError("tsp_part.sharding axis name must be a string");
      StringRef ax = axStr.getValue();
      if (!meshAxes.contains(ax))
        return op->emitOpError("axis '") << ax << "' is not declared on mesh " << meshRef;
      if (!usedAxes.insert(ax).second)
        return op->emitOpError("duplicate mesh axis '") << ax << "' across tsp_part.sharding dims";
    }
  }

  if (Attribute partialVal = dict.get("partial")) {
    auto partArr = dyn_cast<ArrayAttr>(partialVal);
    if (!partArr)
      return op->emitOpError("tsp_part.sharding 'partial' must be an array");
    llvm::StringSet<> partialAxes;
    for (Attribute pEl : partArr) {
      auto pDict = dyn_cast<DictionaryAttr>(pEl);
      if (!pDict)
        return op->emitOpError("tsp_part.sharding partial entry must be a dictionary");
      for (NamedAttribute kv : pDict) {
        StringRef k = kv.getName().getValue();
        if (k != "axis" && k != "kind")
          return op->emitOpError("unknown key '") << k << "' in tsp_part.sharding partial";
      }
      auto axStr = pDict.getAs<StringAttr>("axis");
      auto kindStr = pDict.getAs<StringAttr>("kind");
      if (!axStr || !kindStr)
        return op->emitOpError("tsp_part.sharding partial entry requires 'axis' and 'kind'");
      StringRef ax = axStr.getValue();
      if (!meshAxes.contains(ax))
        return op->emitOpError("partial axis '") << ax << "' is not declared on mesh " << meshRef;
      if (usedAxes.contains(ax))
        return op->emitOpError("axis '") << ax << "' cannot appear in both dims and partial";
      if (!partialAxes.insert(ax).second)
        return op->emitOpError("duplicate partial axis '") << ax << "'";
      if (!isValidPartialKind(kindStr.getValue()))
        return op->emitOpError("invalid partial kind '") << kindStr.getValue() << "' (expected sum, max, or lse)";
    }
  }

  if (Attribute hintVal = dict.get("shard_hint")) {
    auto hintInt = dyn_cast<IntegerAttr>(hintVal);
    if (!hintInt || hintInt.getInt() < 0)
      return op->emitOpError("tsp_part.sharding 'shard_hint' must be a non-negative integer");
  }
  return success();
}

LogicalResult verifyPlanAttr(Operation *op, Attribute val) {
  if (!isa<ModuleOp>(op))
    return op->emitOpError("tsp_part.plan is only valid on builtin.module");
  auto dict = dyn_cast<DictionaryAttr>(val);
  if (!dict)
    return op->emitOpError("tsp_part.plan must be a dictionary");
  auto ver = dict.getAs<IntegerAttr>("version");
  if (!ver || ver.getInt() != 1)
    return op->emitOpError("tsp_part.plan requires version = 1");
  if (Attribute obj = dict.get("objective")) {
    auto s = dyn_cast<StringAttr>(obj);
    if (!s || (s.getValue() != "latency" && s.getValue() != "throughput"))
      return op->emitOpError("tsp_part.plan objective must be 'latency' or 'throughput'");
  }
  if (Attribute rows = dict.get("rows")) {
    auto r = dyn_cast<IntegerAttr>(rows);
    if (!r || r.getInt() < 1)
      return op->emitOpError("tsp_part.plan rows must be >= 1");
  }
  if (Attribute groups = dict.get("groups")) {
    auto g = dyn_cast<IntegerAttr>(groups);
    if (!g || g.getInt() < 1)
      return op->emitOpError("tsp_part.plan groups must be >= 1");
  }
  if (Attribute budget = dict.get("budget")) {
    auto b = dyn_cast<FloatAttr>(budget);
    if (!b || b.getValueAsDouble() <= 0.0)
      return op->emitOpError("tsp_part.plan budget must be > 0");
  }
  if (Attribute idOrd = dict.get("identity_order"))
    if (!isa<BoolAttr>(idOrd))
      return op->emitOpError("tsp_part.plan identity_order must be bool");
  if (Attribute wb = dict.get("weight_banks")) {
    auto w = dyn_cast<IntegerAttr>(wb);
    if (!w || (w.getInt() != 1 && w.getInt() != 2))
      return op->emitOpError("tsp_part.plan weight_banks must be 1 or 2");
  }
  return success();
}

LogicalResult verifyStagesAttr(Operation *op, Attribute val) {
  if (!isa<ModuleOp>(op))
    return op->emitOpError("tsp_part.stages is only valid on builtin.module");
  auto arr = dyn_cast<ArrayAttr>(val);
  if (!arr || arr.empty())
    return op->emitOpError("tsp_part.stages must be a non-empty array");
  llvm::DenseSet<int64_t> seenIds;
  for (Attribute el : arr) {
    auto dict = dyn_cast<DictionaryAttr>(el);
    if (!dict)
      return op->emitOpError("stage entry in tsp_part.stages must be a dictionary");
    auto idAttr = dict.getAs<IntegerAttr>("id");
    auto meshRef = dict.getAs<FlatSymbolRefAttr>("mesh");
    auto modeAttr = dict.getAs<StringAttr>("mode");
    if (!idAttr || idAttr.getInt() < 0)
      return op->emitOpError("stage requires non-negative integer 'id'");
    if (!seenIds.insert(idAttr.getInt()).second)
      return op->emitOpError("duplicate stage id ") << idAttr.getInt();
    if (!meshRef || !SymbolTable::lookupNearestSymbolFrom<MeshOp>(op, meshRef))
      return op->emitOpError("stage references unknown mesh");
    if (!modeAttr || !isValidStageMode(modeAttr.getValue()))
      return op->emitOpError("stage mode must be 'cutter' or 'explicit'");
    if (Attribute chipsAttr = dict.get("chips")) {
      auto chips = dyn_cast<DenseI64ArrayAttr>(chipsAttr);
      if (!chips)
        return op->emitOpError("stage 'chips' must be DenseI64ArrayAttr");
      llvm::DenseSet<int64_t> seenChips;
      for (int64_t c : chips.asArrayRef()) {
        if (c < 0 || !seenChips.insert(c).second)
          return op->emitOpError("stage 'chips' entries must be non-negative and distinct");
      }
    }
    auto firstOp = dict.getAs<IntegerAttr>("first_op");
    auto endOp = dict.getAs<IntegerAttr>("end_op");
    if ((firstOp && !endOp) || (!firstOp && endOp))
      return op->emitOpError("stage 'first_op' and 'end_op' must be specified together");
    if (firstOp && endOp && (firstOp.getInt() < 0 || endOp.getInt() < firstOp.getInt()))
      return op->emitOpError("stage requires 0 <= first_op <= end_op");
  }
  return success();
}

} // namespace

void PartDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tspc/Part/PartOps.cpp.inc"
      >();
}

LogicalResult MeshOp::verify() {
  llvm::StringSet<> meshAxes;
  int64_t prod = 1;
  if (failed(collectMeshAxes(*this, getAxes(), meshAxes, prod)))
    return failure();
  if (auto chips = getChips()) {
    if (int64_t(chips->size()) != prod)
      return emitOpError("chips length (") << chips->size() << ") must equal product of mesh axis sizes (" << prod << ")";
    llvm::DenseSet<int64_t> seen;
    for (int64_t c : *chips) {
      if (c < 0)
        return emitOpError("chip id must be non-negative");
      if (!seen.insert(c).second)
        return emitOpError("duplicate chip id ") << c << " in mesh";
    }
  }
  return success();
}

LogicalResult AllReduceOp::verify() {
  ArrayRef<int64_t> chips = getChips();
  if (failed(verifyChipList(*this, chips)))
    return failure();
  if (!isValidReduceKind(getKind()))
    return emitOpError("invalid kind '") << getKind() << "' (expected add or max)";
  if (!isValidReduceTree(getTree()))
    return emitOpError("invalid tree '") << getTree() << "' (expected balanced or linear)";
  if (auto algo = getAlgo()) {
    if (*algo != "auto" && *algo != "one_shot" && *algo != "two_phase" && *algo != "tree")
      return emitOpError("invalid algo '") << *algo << "' (expected auto, one_shot, two_phase, or tree)";
  }
  const int64_t G = int64_t(chips.size());
  const int64_t nin = int64_t(getInputs().size());
  const int64_t nout = int64_t(getOutputs().size());
  if (nin < G || nin % G != 0)
    return emitOpError("inputs count (") << nin << ") must be a positive multiple of chip count (" << G << ")";
  if (nout != nin)
    return emitOpError("outputs count (") << nout << ") must equal inputs count (" << nin << ")";
  const int64_t V = nin / G;
  for (int64_t v = 0; v < V; ++v) {
    Type ty = getInputs()[v].getType();
    if (cast<VectorType>(ty).getElementType().isInteger(8))
      return emitOpError("all_reduce does not support 8-bit integer elements");
    for (int64_t g = 0; g < G; ++g) {
      if (getInputs()[g * V + v].getType() != ty)
        return emitOpError("input type mismatch at rank ") << g << ", vector " << v;
      if (getOutputs()[g * V + v].getType() != ty)
        return emitOpError("output type mismatch at rank ") << g << ", vector " << v;
    }
  }
  return success();
}

LogicalResult ReduceScatterOp::verify() {
  ArrayRef<int64_t> chips = getChips();
  if (failed(verifyChipList(*this, chips)))
    return failure();
  if (!isValidReduceKind(getKind()))
    return emitOpError("invalid kind '") << getKind() << "' (expected add or max)";
  if (!isValidReduceTree(getTree()))
    return emitOpError("invalid tree '") << getTree() << "' (expected balanced or linear)";
  if (auto algo = getAlgo()) {
    if (*algo != "auto" && *algo != "direct" && *algo != "tree")
      return emitOpError("invalid algo '") << *algo << "' (expected auto, direct, or tree)";
  }
  const int64_t G = int64_t(chips.size());
  const int64_t V = int64_t(getOutputs().size());
  if (V < 1)
    return emitOpError("requires at least one output vector");
  if (int64_t(getInputs().size()) != G * V)
    return emitOpError("inputs count (") << getInputs().size() << ") must equal G * V (" << G << " * " << V << ")";
  if (failed(verifyCounts(*this, getCounts(), G, V)))
    return failure();
  for (int64_t v = 0; v < V; ++v) {
    Type ty = getOutputs()[v].getType();
    if (cast<VectorType>(ty).getElementType().isInteger(8))
      return emitOpError("reduce_scatter does not support 8-bit integer elements");
    for (int64_t g = 0; g < G; ++g) {
      if (getInputs()[g * V + v].getType() != ty)
        return emitOpError("input type mismatch at rank ") << g << ", vector " << v;
    }
  }
  return success();
}

LogicalResult AllGatherOp::verify() {
  ArrayRef<int64_t> chips = getChips();
  if (failed(verifyChipList(*this, chips)))
    return failure();
  if (auto algo = getAlgo()) {
    if (*algo != "auto" && *algo != "direct" && *algo != "tree")
      return emitOpError("invalid algo '") << *algo << "' (expected auto, direct, or tree)";
  }
  const int64_t G = int64_t(chips.size());
  const int64_t V = int64_t(getInputs().size());
  if (V < 1)
    return emitOpError("requires at least one input vector");
  if (int64_t(getOutputs().size()) != G * V)
    return emitOpError("outputs count (") << getOutputs().size() << ") must equal G * V (" << G << " * " << V << ")";
  if (failed(verifyCounts(*this, getCounts(), G, V)))
    return failure();
  for (int64_t v = 0; v < V; ++v) {
    Type ty = getInputs()[v].getType();
    for (int64_t g = 0; g < G; ++g) {
      if (getOutputs()[g * V + v].getType() != ty)
        return emitOpError("output type mismatch at rank ") << g << ", vector " << v;
    }
  }
  return success();
}

LogicalResult AllToAllOp::verify() {
  ArrayRef<int64_t> chips = getChips();
  if (failed(verifyChipList(*this, chips)))
    return failure();
  if (auto algo = getAlgo()) {
    if (*algo != "auto" && *algo != "direct")
      return emitOpError("invalid algo '") << *algo << "' (expected auto or direct)";
  }
  const int64_t G = int64_t(chips.size());
  const int64_t nin = int64_t(getInputs().size());
  const int64_t nout = int64_t(getOutputs().size());
  if (auto countsAttr = getCounts()) {
    ArrayRef<int64_t> counts = *countsAttr;
    if (int64_t(counts.size()) != G * G)
      return emitOpError("counts length (") << counts.size() << ") must equal G*G (" << (G * G) << ")";
    int64_t total = 0;
    for (int64_t c : counts) {
      if (c < 0)
        return emitOpError("counts entries must be non-negative");
      if (c > std::numeric_limits<int64_t>::max() - total)
        return emitOpError("counts sum overflow");
      total += c;
    }
    if (total <= 0)
      return emitOpError("counts sum must be positive");
    if (nin != total)
      return emitOpError("inputs count (") << nin << ") must equal counts sum (" << total << ")";
    if (nout != total)
      return emitOpError("outputs count (") << nout << ") must equal counts sum (" << total << ")";
    SmallVector<int64_t> inOff(size_t(G * G), 0), outOff(size_t(G * G), 0);
    int64_t ic = 0, oc = 0;
    for (int64_t src = 0; src < G; ++src)
      for (int64_t dst = 0; dst < G; ++dst) {
        inOff[size_t(src * G + dst)] = ic;
        ic += counts[size_t(src * G + dst)];
      }
    for (int64_t dst = 0; dst < G; ++dst)
      for (int64_t src = 0; src < G; ++src) {
        outOff[size_t(dst * G + src)] = oc;
        oc += counts[size_t(src * G + dst)];
      }
    for (int64_t src = 0; src < G; ++src)
      for (int64_t dst = 0; dst < G; ++dst) {
        int64_t c = counts[size_t(src * G + dst)];
        for (int64_t k = 0; k < c; ++k) {
          Type inTy = getInputs()[size_t(inOff[size_t(src * G + dst)] + k)].getType();
          Type outTy = getOutputs()[size_t(outOff[size_t(dst * G + src)] + k)].getType();
          if (inTy != outTy)
            return emitOpError("type mismatch for (src=") << src << ", dst=" << dst << ", k=" << k << ")";
        }
      }
    return success();
  }
  if (nin < G * G || nin % (G * G) != 0)
    return emitOpError("inputs count (") << nin << ") must be a positive multiple of G*G (" << (G * G) << ")";
  if (nout != nin)
    return emitOpError("outputs count (") << nout << ") must equal inputs count (" << nin << ")";
  const int64_t K = nin / (G * G);
  for (int64_t src = 0; src < G; ++src)
    for (int64_t dst = 0; dst < G; ++dst)
      for (int64_t k = 0; k < K; ++k) {
        Type inTy = getInputs()[(src * G + dst) * K + k].getType();
        Type outTy = getOutputs()[(dst * G + src) * K + k].getType();
        if (inTy != outTy)
          return emitOpError("type mismatch for (src=") << src << ", dst=" << dst << ", k=" << k << ")";
      }
  return success();
}

LogicalResult PartDialect::verifyOperationAttribute(Operation *op, NamedAttribute attr) {
  StringRef name = attr.getName().getValue();
  if (name == "tsp_part.chip") {
    auto i = dyn_cast<IntegerAttr>(attr.getValue());
    if (!i || i.getInt() < 0)
      return op->emitOpError("tsp_part.chip must be a non-negative integer");
    return success();
  }
  if (name == "tsp_part.stage") {
    auto i = dyn_cast<IntegerAttr>(attr.getValue());
    if (!i || i.getInt() < 0)
      return op->emitOpError("tsp_part.stage must be a non-negative integer");
    return success();
  }
  if (name == "tsp_part.sharding") {
    std::optional<int64_t> rank;
    if (op->getNumResults() == 1) {
      if (auto rt = dyn_cast<RankedTensorType>(op->getResult(0).getType()))
        rank = rt.getRank();
    }
    return verifyShardingAttr(op, attr.getValue(), rank);
  }
  if (name == "tsp_part.plan")
    return verifyPlanAttr(op, attr.getValue());
  if (name == "tsp_part.stages")
    return verifyStagesAttr(op, attr.getValue());
  if (name == "tsp_part.lineage") {
    if (!isa<DictionaryAttr>(attr.getValue()))
      return op->emitOpError("tsp_part.lineage must be a dictionary");
    return success();
  }
  if (name == "tsp_part.stage_io") {
    if (!isa<DictionaryAttr>(attr.getValue()))
      return op->emitOpError("tsp_part.stage_io must be a dictionary");
    return success();
  }
  return op->emitOpError("unknown tsp_part attribute '") << name << "'";
}

LogicalResult PartDialect::verifyRegionArgAttribute(Operation *op, unsigned regionIndex, unsigned argIndex,
                                                    NamedAttribute attr) {
  StringRef name = attr.getName().getValue();
  if (name == "tsp_part.sharding") {
    std::optional<int64_t> rank;
    Type t = op->getRegion(regionIndex).getArgument(argIndex).getType();
    if (auto rt = dyn_cast<RankedTensorType>(t))
      rank = rt.getRank();
    return verifyShardingAttr(op, attr.getValue(), rank);
  }
  if (name == "tsp_part.lineage") {
    if (!isa<DictionaryAttr>(attr.getValue()))
      return op->emitOpError("tsp_part.lineage must be a dictionary");
    return success();
  }
  return op->emitOpError("tsp_part attribute '") << name << "' is not supported on region arguments";
}

LogicalResult PartDialect::verifyRegionResultAttribute(Operation *op, unsigned /*regionIndex*/, unsigned resultIndex,
                                                       NamedAttribute attr) {
  StringRef name = attr.getName().getValue();
  if (name == "tsp_part.sharding") {
    std::optional<int64_t> rank;
    if (auto ta = op->getAttrOfType<TypeAttr>("function_type")) {
      if (auto ft = dyn_cast<FunctionType>(ta.getValue()))
        if (resultIndex < ft.getNumResults())
          if (auto rt = dyn_cast<RankedTensorType>(ft.getResult(resultIndex)))
            rank = rt.getRank();
    }
    return verifyShardingAttr(op, attr.getValue(), rank);
  }
  if (name == "tsp_part.lineage") {
    if (!isa<DictionaryAttr>(attr.getValue()))
      return op->emitOpError("tsp_part.lineage must be a dictionary");
    return success();
  }
  return op->emitOpError("tsp_part attribute '") << name << "' is not supported on region results";
}

#define GET_OP_CLASSES
#include "tspc/Part/PartOps.cpp.inc"
