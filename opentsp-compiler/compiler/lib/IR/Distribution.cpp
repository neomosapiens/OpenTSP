#include "tspc/IR/Distribution.h"
#include "tspc/IR/DistributedFeasibility.h"
#include "tspc/IR/Facts.h"
#include "tspc/IR/Pipeline.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/SourceOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <limits>
#include <map>
#include <set>

using namespace mlir;

namespace tspc::ir {

namespace {

LogicalResult checkAxisNames(ModuleOp module, ArrayRef<MeshAxisSpec> mesh) {
  for (const MeshAxisSpec &axis : mesh)
    if (!llvm::is_contained({"pp", "tp", "dp", "ep", "cp"}, axis.name))
      return module.emitError("unknown mesh axis '") << axis.name << "', expected pp, tp, dp, ep or cp";
  return success();
}

bool parseMeshString(StringRef text, SmallVectorImpl<MeshAxisSpec> &axes, std::string &err) {
  axes.clear();
  if (text.empty())
    return true;
  SmallVector<StringRef, 4> parts;
  text.split(parts, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef p : parts) {
    auto [name, sizeStr] = p.trim().split(':');
    int64_t sz = 0;
    if (name.empty() || sizeStr.empty() || sizeStr.getAsInteger(10, sz) || sz <= 0) {
      err = ("invalid mesh axis specification: '" + p + "'").str();
      return false;
    }
    axes.push_back({name.str(), sz});
  }
  DeviceMeshSpec mesh;
  mesh.axes.assign(axes.begin(), axes.end());
  return mesh.validate(err);
}

bool parsePinsString(StringRef text, SmallVectorImpl<std::pair<int64_t, int64_t>> &pins, std::string &err) {
  pins.clear();
  if (text.empty())
    return true;
  SmallVector<StringRef, 8> parts;
  text.split(parts, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef p : parts) {
    auto [opStr, rankStr] = p.trim().split(':');
    int64_t opIdx = -1, rk = -1;
    if (opStr.empty() || rankStr.empty() || opStr.getAsInteger(10, opIdx) || rankStr.getAsInteger(10, rk) ||
        opIdx < 0 || rk < 0) {
      err = ("invalid hard pin specification: '" + p + "'").str();
      return false;
    }
    pins.push_back({opIdx, rk});
  }
  return true;
}

int64_t elemByteSize(Type elem) {
  if (!elem)
    return 4;
  if (elem.isIntOrFloat())
    return std::max<int64_t>(1, (int64_t(elem.getIntOrFloatBitWidth()) + 7) / 8);
  return 4;
}

int64_t typeByteSize(Type t) {
  if (auto shaped = dyn_cast<ShapedType>(t)) {
    int64_t eb = elemByteSize(shaped.getElementType());
    if (!shaped.hasStaticShape())
      return eb;
    int64_t elems = shaped.getNumElements();
    return std::max<int64_t>(eb, elems * eb);
  }
  return elemByteSize(t);
}

StringRef kernelStepOpcode(Operation *op) {
  auto prog = op->getAttrOfType<DictionaryAttr>("program");
  auto steps = prog ? prog.getAs<ArrayAttr>("steps") : ArrayAttr();
  if (!steps || steps.size() != 1)
    return {};
  auto step = dyn_cast<DictionaryAttr>(steps[0]);
  auto code = step ? step.getAs<StringAttr>("opcode") : StringAttr();
  return code ? code.getValue() : StringRef();
}

CollectiveOpSpec parseKernelCollective(kernel::CollectiveOp coll, int64_t fallbackSeq) {
  CollectiveOpSpec c;
  DictionaryAttr req = coll.getRequest();
  DictionaryAttr proto = coll.getProtocol();
  if (auto n = proto.getAs<StringAttr>("name"))
    c.op = n.getValue().str();
  else if (auto n = req.getAs<StringAttr>("name"))
    c.op = n.getValue().str();
  if (auto k = proto.getAs<StringAttr>("reduction"))
    c.kind = k.getValue().str();
  else if (auto k = req.getAs<StringAttr>("kind"))
    c.kind = k.getValue().str();
  if (auto t = proto.getAs<StringAttr>("tree"))
    c.tree = t.getValue().str();
  else if (auto t = req.getAs<StringAttr>("tree"))
    c.tree = t.getValue().str();
  if (auto a = proto.getAs<StringAttr>("algorithm"))
    c.algo = a.getValue().str();
  else if (auto a = req.getAs<StringAttr>("algo"))
    c.algo = a.getValue().str();
  if (auto rk = proto.getAs<DenseI64ArrayAttr>("ranks"))
    c.ranks.assign(rk.asArrayRef().begin(), rk.asArrayRef().end());
  else if (auto rk = req.getAs<DenseI64ArrayAttr>("chips"))
    c.ranks.assign(rk.asArrayRef().begin(), rk.asArrayRef().end());
  if (auto cnt = proto.getAs<DenseI64ArrayAttr>("counts"))
    c.counts.assign(cnt.asArrayRef().begin(), cnt.asArrayRef().end());
  else if (auto cnt = req.getAs<DenseI64ArrayAttr>("counts"))
    c.counts.assign(cnt.asArrayRef().begin(), cnt.asArrayRef().end());
  if (auto ir = proto.getAs<DenseI64ArrayAttr>("input_ranks"))
    c.inputRanks.assign(ir.asArrayRef().begin(), ir.asArrayRef().end());
  if (auto orks = proto.getAs<DenseI64ArrayAttr>("output_ranks"))
    c.outputRanks.assign(orks.asArrayRef().begin(), orks.asArrayRef().end());
  if (auto comm = proto.getAs<IntegerAttr>("communicator"))
    c.communicator = comm.getInt();
  if (auto seq = proto.getAs<IntegerAttr>("sequence"))
    c.sequence = seq.getInt();
  else
    c.sequence = fallbackSeq;
  return c;
}

DistributedGraphSpec buildGraphSpec(ModuleOp module, const GraphIndex &index, const RankPlan &plan) {
  DistributedGraphSpec spec;
  const Distribution &d = plan.distribution;
  if (!d.mesh.empty()) {
    spec.mesh.axes.assign(d.mesh.begin(), d.mesh.end());
  } else {
    spec.mesh.axes.push_back({"ranks", int64_t(d.ranks.size())});
  }
  if (!d.binding.empty())
    spec.mesh.binding.assign(d.binding.begin(), d.binding.end());
  else
    spec.mesh.binding.assign(d.ranks.begin(), d.ranks.end());
  spec.stages = d.stages;

  // Map logical rank id -> ordinal in 0..R-1 for DistributedFeasibility verification.
  DenseMap<int64_t, int64_t> rankToOrd;
  for (auto [ord, rk] : llvm::enumerate(d.ranks))
    rankToOrd[rk] = int64_t(ord);

  auto entry = module.lookupSymbol<func::FuncOp>(
      module->getAttrOfType<DictionaryAttr>("tsp.program").getAs<FlatSymbolRefAttr>("entry").getValue());
  for (Value arg : entry.getArguments()) {
    int64_t vid = index.ids.at(arg);
    spec.inputs.push_back({vid, typeByteSize(arg.getType()), rankToOrd.lookup(plan.owners[vid]), false, std::nullopt});
  }

  DenseSet<int64_t> partialSet(d.partialOps.begin(), d.partialOps.end());
  DenseSet<int64_t> dupPartialSet(d.duplicatedPartialOps.begin(), d.duplicatedPartialOps.end());
  int64_t seqFallback = 0;
  for (auto [nodeIdx, op] : llvm::enumerate(index.operations)) {
    DistOpSpec dop;
    dop.id = int64_t(nodeIdx);
    dop.kind = op->getName().getStringRef().str();
    if (dupPartialSet.contains(nodeIdx))
      dop.kind = "add_on_partial";
    for (Value v : op->getOperands())
      dop.operands.push_back(index.ids.at(v));
    for (Value r : op->getResults()) {
      DistResultSpec dr;
      dr.id = index.ids.at(r);
      dr.bytes = typeByteSize(r.getType());
      if (partialSet.contains(nodeIdx) || dupPartialSet.contains(nodeIdx)) {
        TensorShardingSpec sh;
        sh.kind = ShardingKind::Partial;
        sh.partialCombine = "add";
        sh.partialTree = "balanced";
        dr.sharding = std::move(sh);
      }
      dop.results.push_back(std::move(dr));
    }
    if (auto coll = dyn_cast<kernel::CollectiveOp>(op)) {
      CollectiveOpSpec cs = parseKernelCollective(coll, seqFallback++);
      // Translate physical rank ids in cs.ranks to 0..R-1 ordinals when they live in d.ranks.
      for (int64_t &r : cs.ranks) {
        if (rankToOrd.count(r))
          r = rankToOrd.at(r);
      }
      dop.collective = std::move(cs);
    }
    spec.ops.push_back(std::move(dop));
  }

  for (auto [opIdx, pinRank] : d.pins) {
    int64_t ord = rankToOrd.count(pinRank) ? rankToOrd.at(pinRank) : pinRank;
    spec.hardPins.push_back({opIdx, ord});
  }
  for (const auto &r : plan.returns) {
    int64_t ord = rankToOrd.count(r.rank) ? rankToOrd.at(r.rank) : r.rank;
    spec.outputs.push_back({r.value, ord});
  }
  if (d.timing == "independent" && d.ranks.size() >= 2 && spec.callSchedule.empty()) {
    // Model revisit / distinct allocation calls cleanly when multiple stages revisit an owner.
    int64_t nextGen = 0;
    std::map<int64_t, int64_t> lastGenOnRank;
    int64_t callId = 0;
    for (auto [nodeIdx, op] : llvm::enumerate(index.operations)) {
      (void)op;
      int64_t r = d.placement[nodeIdx];
      int64_t gen = lastGenOnRank.count(r) ? ++lastGenOnRank[r] : (lastGenOnRank[r] = nextGen++);
      std::vector<int64_t> preds;
      if (callId > 0)
        preds.push_back(callId - 1);
      spec.callSchedule.push_back({callId, "op_" + std::to_string(nodeIdx), r, gen, std::move(preds)});
      ++callId;
    }
  }
  return spec;
}

} // namespace

FailureOr<RankPlan> RankPlan::build(ModuleOp module, const GraphIndex &index, Distribution requested) {
  auto program = Program::read(module);
  if (failed(program))
    return failure();
  auto entry = program->entry;
  if (requested.ranks.empty())
    return module.emitError("empty logical rank group");
  DenseMap<int64_t, size_t> position;
  for (auto [i, rank] : llvm::enumerate(requested.ranks)) {
    if (rank < 0 || !position.try_emplace(rank, i).second)
      return module.emitError("invalid or duplicate rank in group");
  }
  if (requested.inputs.size() != entry.getNumArguments())
    return module.emitError("rank input count mismatch");
  if (requested.outputs.size() != entry.getNumResults())
    return module.emitError("rank output count mismatch");
  if (requested.placement.size() != index.operations.size())
    return module.emitError("missing operation placement");
  for (auto &list : {ArrayRef<int64_t>(requested.inputs), ArrayRef<int64_t>(requested.outputs),
                     ArrayRef<int64_t>(requested.placement)})
    for (auto rank : list)
      if (!position.contains(rank))
        return module.emitError("rank outside logical group");

  // Validate hard pins against requested placement.
  for (auto [opIdx, pinRank] : requested.pins) {
    if (opIdx < 0 || opIdx >= int64_t(requested.placement.size()))
      return module.emitError("placement constraint out of bounds for op ") << opIdx;
    if (!position.contains(pinRank) || requested.placement[size_t(opIdx)] != pinRank)
      return module.emitError("placement constraint violated on op ") << opIdx;
  }

  // Validate optional mesh / physical binding against ranks count.
  if (requested.extended) {
    if (!requested.mesh.empty()) {
      if (failed(checkAxisNames(module, requested.mesh)))
        return failure();
      DeviceMeshSpec m;
      m.axes.assign(requested.mesh.begin(), requested.mesh.end());
      m.binding.assign(requested.binding.begin(), requested.binding.end());
      std::string err;
      if (!m.validate(err))
        return module.emitError(err);
      if (m.totalRanks() != int64_t(requested.ranks.size()))
        return module.emitError("placement constraint: mesh total ranks mismatches group size");
    } else if (!requested.binding.empty()) {
      if (requested.binding.size() != requested.ranks.size())
        return module.emitError("placement constraint: physical binding length mismatch");
      std::set<int64_t> seenB;
      for (int64_t bChip : requested.binding)
        if (bChip < 0 || !seenB.insert(bChip).second)
          return module.emitError("placement constraint: duplicate or invalid physical chip in binding");
    }
    if (requested.stages < 1)
      return module.emitError("placement constraint: invalid stage count");
    if (requested.timing != "coupled" && requested.timing != "independent")
      return module.emitError("invalid timing mode: ") << requested.timing;
  }

  RankPlan plan;
  plan.distribution = std::move(requested);
  const Distribution &d = plan.distribution;
  plan.locals.resize(d.ranks.size());
  for (Value v : index.values) {
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto *parent = arg.getOwner()->getParentOp();
      if (arg.getOwner() == &entry.front()) {
        if (arg.getArgNumber() >= d.inputs.size())
          return entry.emitError("entry arguments disagree with rank inputs");
        plan.owners.push_back(d.inputs[arg.getArgNumber()]);
      } else if (isa<func::FuncOp>(parent) && d.ranks.size() == 1) {
        // Internal function arguments have no external input ordinal.
        // Every call and every operand live on this same rank.
        plan.owners.push_back(d.ranks.front());
      } else if (index.nodes.contains(parent)) {
        plan.owners.push_back(d.placement[index.nodes.at(parent)]);
      } else {
        return module.emitError("rank plan needs an explicit block argument binding");
      }
    } else {
      Operation *def = v.getDefiningOp();
      if (auto coll = dyn_cast<kernel::CollectiveOp>(def)) {
        auto proto = coll.getProtocol();
        auto rks = proto.getAs<DenseI64ArrayAttr>("ranks").asArrayRef();
        auto outRks = proto.getAs<DenseI64ArrayAttr>("output_ranks").asArrayRef();
        unsigned resNum = cast<OpResult>(v).getResultNumber();
        plan.owners.push_back(rks[size_t(outRks[resNum])]);
      } else {
        plan.owners.push_back(d.placement[index.nodes.at(def)]);
      }
    }
  }
  for (auto [node, op] : llvm::enumerate(index.operations)) {
    int64_t rank = d.placement[node];
    plan.locals[position.at(rank)].push_back(node);
    auto parent = index.nodes.find(op->getParentOp());
    // The parent controls execution of the region. Its captures can come
    // from other ranks but a remote arm would need an explicit control edge.
    if (parent != index.nodes.end() && d.placement[parent->second] != rank)
      return op->emitOpError("region split without a control transfer");
    bool isReturn = isa<func::ReturnOp>(op) && op->getParentOp() == entry.getOperation();
    if (isReturn && op->getNumOperands() != d.outputs.size())
      return op->emitOpError("rank return count mismatch");
    for (auto [slot, operand] : llvm::enumerate(op->getOperands())) {
      int64_t value = index.ids.at(operand);
      int64_t sender = plan.owners[value];
      int64_t receiver = isReturn ? d.outputs[slot] : rank;
      if (!isReturn) {
        if (auto coll = dyn_cast<kernel::CollectiveOp>(op)) {
          auto proto = coll.getProtocol();
          auto rks = proto.getAs<DenseI64ArrayAttr>("ranks").asArrayRef();
          auto inRks = proto.getAs<DenseI64ArrayAttr>("input_ranks").asArrayRef();
          receiver = rks[size_t(inRks[slot])];
        }
      }
      if (isReturn)
        plan.returns.push_back({int64_t(node), int64_t(slot), value, receiver});
      if (sender != receiver)
        plan.transfers.push_back({value, sender, receiver, int64_t(node), int64_t(slot)});
    }
  }
  return plan;
}

DictionaryAttr RankPlan::encode(MLIRContext *context, int64_t revision) const {
  Builder b(context);
  SmallVector<Attribute> programs, sends, exits;
  for (const auto &nodes : locals)
    programs.push_back(b.getDenseI64ArrayAttr(nodes));
  for (const auto &t : transfers)
    sends.push_back(b.getDenseI64ArrayAttr({t.value, t.sender, t.receiver, t.node, t.operand}));
  for (const auto &r : returns)
    exits.push_back(b.getDenseI64ArrayAttr({r.node, r.ordinal, r.value, r.rank}));
  NamedAttrList fields({
      b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
      b.getNamedAttr("ranks", b.getDenseI64ArrayAttr(distribution.ranks)),
      b.getNamedAttr("inputs", b.getDenseI64ArrayAttr(distribution.inputs)),
      b.getNamedAttr("outputs", b.getDenseI64ArrayAttr(distribution.outputs)),
      b.getNamedAttr("placement", b.getDenseI64ArrayAttr(distribution.placement)),
      b.getNamedAttr("owners", b.getDenseI64ArrayAttr(owners)),
      b.getNamedAttr("locals", b.getArrayAttr(programs)),
      b.getNamedAttr("transfers", b.getArrayAttr(sends)),
      b.getNamedAttr("returns", b.getArrayAttr(exits)),
  });
  if (distribution.extended) {
    fields.set("mode", b.getStringAttr(distribution.mode));
    fields.set("timing", b.getStringAttr(distribution.timing));
    fields.set("stages", b.getI64IntegerAttr(distribution.stages));
    if (!distribution.mesh.empty()) {
      SmallVector<Attribute> meshAttrs;
      for (const auto &ax : distribution.mesh) {
        meshAttrs.push_back(b.getDictionaryAttr({
            b.getNamedAttr("name", b.getStringAttr(ax.name)),
            b.getNamedAttr("size", b.getI64IntegerAttr(ax.size)),
        }));
      }
      fields.set("mesh", b.getArrayAttr(meshAttrs));
    }
    if (!distribution.binding.empty())
      fields.set("binding", b.getDenseI64ArrayAttr(distribution.binding));
    if (!distribution.pins.empty()) {
      SmallVector<Attribute> pinAttrs;
      for (auto [opIdx, rk] : distribution.pins)
        pinAttrs.push_back(b.getDenseI64ArrayAttr({opIdx, rk}));
      fields.set("pins", b.getArrayAttr(pinAttrs));
    }
    if (!distribution.partialOps.empty())
      fields.set("partial_ops", b.getDenseI64ArrayAttr(distribution.partialOps));
    if (!distribution.duplicatedPartialOps.empty())
      fields.set("duplicated_partial_ops", b.getDenseI64ArrayAttr(distribution.duplicatedPartialOps));
    if (!distribution.sharding.empty()) {
      SmallVector<Attribute> shAttrs;
      for (const auto &s : distribution.sharding) {
        NamedAttrList sl;
        sl.set("op", b.getI64IntegerAttr(s.op));
        sl.set("result", b.getI64IntegerAttr(s.result));
        sl.set("value", b.getI64IntegerAttr(s.value));
        sl.set("axis", b.getStringAttr(s.axis));
        sl.set("kind", b.getStringAttr(s.kind));
        sl.set("dim", b.getI64IntegerAttr(s.dim));
        sl.set("total", b.getI64IntegerAttr(s.total));
        sl.set("bytes", b.getI64IntegerAttr(s.bytes));
        sl.set("ranks", b.getDenseI64ArrayAttr(s.ranks));
        if (!s.counts.empty())
          sl.set("counts", b.getDenseI64ArrayAttr(s.counts));
        if (!s.combine.empty())
          sl.set("combine", b.getStringAttr(s.combine));
        if (!s.tree.empty())
          sl.set("tree", b.getStringAttr(s.tree));
        shAttrs.push_back(b.getDictionaryAttr(sl));
      }
      fields.set("sharding", b.getArrayAttr(shAttrs));
    }
    if (!distribution.collectives.empty()) {
      SmallVector<Attribute> cAttrs;
      for (const auto &c : distribution.collectives) {
        NamedAttrList cl;
        cl.set("after_op", b.getI64IntegerAttr(c.afterOp));
        cl.set("value", b.getI64IntegerAttr(c.value));
        cl.set("op", b.getStringAttr(c.op));
        cl.set("kind", b.getStringAttr(c.kind));
        cl.set("tree", b.getStringAttr(c.tree));
        cl.set("algo", b.getStringAttr(c.algo));
        cl.set("communicator", b.getI64IntegerAttr(c.communicator));
        cl.set("sequence", b.getI64IntegerAttr(c.sequence));
        cl.set("ranks", b.getDenseI64ArrayAttr(c.ranks));
        if (!c.counts.empty())
          cl.set("counts", b.getDenseI64ArrayAttr(c.counts));
        cAttrs.push_back(b.getDictionaryAttr(cl));
      }
      fields.set("collectives", b.getArrayAttr(cAttrs));
    }
    if (!distribution.unshardedAxes.empty()) {
      SmallVector<Attribute> axes;
      for (const std::string &axis : distribution.unshardedAxes)
        axes.push_back(b.getStringAttr(axis));
      fields.set("unsharded_axes", b.getArrayAttr(axes));
    }
    if (!distribution.idleRanks.empty())
      fields.set("idle_ranks", b.getDenseI64ArrayAttr(distribution.idleRanks));
  }
  return b.getDictionaryAttr(fields);
}

FailureOr<SmallVector<ShardingEntry, 0>> readSharding(ModuleOp module, ArrayAttr entries) {
  SmallVector<ShardingEntry, 0> sharding;
  for (Attribute raw : entries) {
    auto sd = dyn_cast<DictionaryAttr>(raw);
    if (!sd)
      return module.emitError("invalid sharding descriptor entry");
    ShardingEntry se;
    auto opA = sd.getAs<IntegerAttr>("op");
    auto resA = sd.getAs<IntegerAttr>("result");
    auto valA = sd.getAs<IntegerAttr>("value");
    auto axA = sd.getAs<StringAttr>("axis");
    auto kndA = sd.getAs<StringAttr>("kind");
    auto dimA = sd.getAs<IntegerAttr>("dim");
    auto totA = sd.getAs<IntegerAttr>("total");
    auto bytesA = sd.getAs<IntegerAttr>("bytes");
    auto rksA = sd.getAs<DenseI64ArrayAttr>("ranks");
    if (!opA || !resA || !valA || !axA || !kndA || !dimA || !totA || !bytesA || !rksA)
      return module.emitError("missing required sharding descriptor field");
    se.op = opA.getInt();
    se.result = resA.getInt();
    se.value = valA.getInt();
    se.axis = axA.getValue().str();
    se.kind = kndA.getValue().str();
    se.dim = dimA.getInt();
    se.total = totA.getInt();
    se.bytes = bytesA.getInt();
    se.ranks.assign(rksA.asArrayRef().begin(), rksA.asArrayRef().end());
    if (auto cntA = sd.getAs<DenseI64ArrayAttr>("counts"))
      se.counts.assign(cntA.asArrayRef().begin(), cntA.asArrayRef().end());
    if (auto combA = sd.getAs<StringAttr>("combine"))
      se.combine = combA.getValue().str();
    if (auto treeA = sd.getAs<StringAttr>("tree"))
      se.tree = treeA.getValue().str();
    sharding.push_back(std::move(se));
  }
  return sharding;
}

namespace {
bool cutsRows(StringRef axis) { return axis == "dp" || axis == "cp" || axis == "ep"; }

// Distance between neighbouring ranks along each mesh axis. The first axis varies slowest.
SmallVector<int64_t> meshStrides(ArrayRef<MeshAxisSpec> mesh) {
  SmallVector<int64_t> strides(mesh.size(), 1);
  for (int64_t i = int64_t(mesh.size()) - 2; i >= 0; --i)
    strides[i] = strides[i + 1] * mesh[i + 1].size;
  return strides;
}

// The offsets reached by moving along `axes` from a rank at coordinate zero, last axis fastest.
SmallVector<int64_t> axisOffsets(ArrayRef<MeshAxisSpec> mesh, ArrayRef<size_t> axes) {
  auto strides = meshStrides(mesh);
  SmallVector<int64_t> offsets{0};
  for (size_t axis : axes) {
    SmallVector<int64_t> next;
    for (int64_t offset : offsets)
      for (int64_t k = 0; k < mesh[axis].size; ++k)
        next.push_back(offset + k * strides[axis]);
    offsets = std::move(next);
  }
  return offsets;
}
} // namespace

std::optional<ShardGrid> shardGrid(ArrayRef<int64_t> ranks, ArrayRef<MeshAxisSpec> mesh,
                                   ArrayRef<const ShardingEntry *> entries, Type type, std::string &error) {
  const auto fail = [&](const Twine &why) {
    error = why.str();
    return std::nullopt;
  };
  auto matrix = dyn_cast<RankedTensorType>(type);
  if (entries.empty() || !matrix || !matrix.hasStaticShape() || matrix.getRank() != 2)
    return fail("sharding descriptor needs a static matrix result");
  const auto strides = meshStrides(mesh);
  ShardGrid grid;
  SmallVector<int64_t> rowOffsets{0}, columnOffsets{0};
  int64_t base = -1;
  for (const ShardingEntry *entry : entries) {
    SmallVector<StringRef> names;
    StringRef(entry->axis).split(names, '*');
    SmallVector<size_t> axes;
    for (StringRef name : names) {
      auto it = llvm::find_if(mesh, [&](const MeshAxisSpec &axis) { return axis.name == name; });
      if (it == mesh.end() || !(cutsRows(name) || name == "tp"))
        return fail("unknown sharding axis '" + name + "'");
      const size_t axis = it - mesh.begin();
      if (!axes.empty() && axis <= axes.back())
        return fail("sharding axes repeat or are out of mesh order in '" + Twine(entry->axis) + "'");
      axes.push_back(axis);
    }
    const bool rows = cutsRows(names.front());
    if (llvm::any_of(names, [&](StringRef name) { return cutsRows(name) != rows; }))
      return fail("sharding axis '" + Twine(entry->axis) + "' mixes rows and columns");
    const auto offsets = axisOffsets(mesh, axes);
    if (entry->ranks.size() != offsets.size())
      return fail("sharding rank count differs from mesh axis '" + Twine(entry->axis) + "'");
    auto first = llvm::find(ranks, entry->ranks.front());
    if (first == ranks.end())
      return fail("sharding rank outside the group");
    const int64_t start = first - ranks.begin();
    for (size_t axis : axes)
      if (start / strides[axis] % mesh[axis].size)
        return fail("sharding ranks do not start at coordinate zero of '" + Twine(entry->axis) + "'");
    if (base >= 0 && base != start)
      return fail("sharding descriptors of one result start at different ranks");
    base = start;
    for (auto [offset, rank] : llvm::zip_equal(offsets, entry->ranks))
      if (start + offset >= int64_t(ranks.size()) || ranks[start + offset] != rank)
        return fail("sharding ranks do not follow mesh axis '" + Twine(entry->axis) + "'");

    if (entry->kind == "partial") {
      if (rows || !grid.cols.empty() || entry->dim != -1 || entry->total != 0 || !entry->counts.empty() ||
          entry->combine != "add" || entry->tree != "balanced")
        return fail("invalid partial sharding descriptor");
      grid.terms = int64_t(offsets.size());
      grid.cols.push_back(matrix.getDimSize(1));
      columnOffsets = offsets;
      continue;
    }
    if (entry->kind != "complete")
      return fail("unknown sharding kind '" + Twine(entry->kind) + "'");
    auto &pieces = rows ? grid.rows : grid.cols;
    const int64_t dim = rows ? 0 : 1;
    if (!pieces.empty())
      return fail("result is cut twice along dimension " + Twine(dim));
    if (entry->dim != dim || entry->total != matrix.getDimSize(dim) || entry->counts.size() != offsets.size() ||
        !entry->combine.empty() || !entry->tree.empty())
      return fail("invalid complete sharding counts or dimension");
    int64_t sum = 0;
    for (int64_t count : entry->counts) {
      if (count <= 0)
        return fail("sharding partition count must be positive");
      sum += count;
    }
    if (sum != entry->total)
      return fail("sharding partition counts sum mismatches global dimension");
    pieces = entry->counts;
    (rows ? rowOffsets : columnOffsets) = offsets;
  }
  if (grid.rows.empty())
    grid.rows.push_back(matrix.getDimSize(0));
  if (grid.cols.empty())
    grid.cols.push_back(matrix.getDimSize(1));
  for (int64_t row : rowOffsets)
    for (int64_t column : columnOffsets)
      grid.ranks.push_back(ranks[base + row + column]);
  return grid;
}

namespace {
bool isMatrixProduct(Operation *op) {
  auto contract = dyn_cast<kernel::ContractOp>(op);
  if (!contract || kernelStepOpcode(op) != "batch_product" || op->getNumOperands() != 2 || op->getNumResults() != 1)
    return false;
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!result || !(result.getElementType().isF32() || result.getElementType().isF16()))
    return false;
  for (Type type : {op->getOperand(0).getType(), op->getOperand(1).getType(), Type(result)}) {
    auto matrix = dyn_cast<RankedTensorType>(type);
    if (!matrix || !matrix.hasStaticShape() || matrix.getRank() != 2 ||
        matrix.getElementType() != result.getElementType())
      return false;
  }
  return true;
}

// An elementwise map whose static operands broadcast from the trailing dimensions, so each can be cut to a piece.
bool isMatrixMap(Operation *op) {
  auto map = dyn_cast<kernel::MapOp>(op);
  if (!map || op->getNumResults() != 1)
    return false;
  auto projection = map.getProgram().getAs<StringAttr>("projection");
  if (!projection || projection.getValue() != "trailing")
    return false;
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return result && result.hasStaticShape() && result.getRank() == 2 &&
         llvm::all_of(op->getOperandTypes(), [&](Type type) {
           auto operand = dyn_cast<RankedTensorType>(type);
           if (!operand || !operand.hasStaticShape() || operand.getRank() > 2)
             return false;
           for (int64_t i = 1; i <= operand.getRank(); ++i) {
             const int64_t size = operand.getDimSize(operand.getRank() - i);
             if (size != 1 && size != result.getDimSize(2 - i))
               return false;
           }
           return true;
         });
}

bool isEntryCompute(const GraphIndex &index, Operation *entry, size_t op) {
  Operation *operation = index.operations[op];
  return operation->getParentOp() == entry &&
         !isa<func::ReturnOp, kernel::LiteralOp, kernel::SpecializeOp, source::LiteralOp>(operation);
}

// Combine the entries of every sharded operation, or report the first illegal one.
LogicalResult shardGrids(ModuleOp module, const GraphIndex &index, const Distribution &d,
                         std::map<int64_t, ShardGrid> &grids) {
  std::map<int64_t, SmallVector<const ShardingEntry *>> byOp;
  for (const ShardingEntry &entry : d.sharding)
    byOp[entry.op].push_back(&entry);
  for (const auto &[op, entries] : byOp) {
    std::string error;
    auto grid = shardGrid(d.ranks, d.mesh, entries, index.operations[size_t(op)]->getResult(0).getType(), error);
    if (!grid)
      return module.emitError(error);
    grids.emplace(op, std::move(*grid));
  }
  return success();
}

// What the mesh asked for and did not get.
void describeUnused(const GraphIndex &index, Operation *entry, const std::map<int64_t, ShardGrid> &grids,
                    Distribution &d) {
  d.unshardedAxes.clear();
  d.idleRanks.clear();
  if (!d.extended || d.mesh.empty())
    return;
  for (const MeshAxisSpec &axis : d.mesh)
    if (axis.size > 1 && axis.name != "pp" && llvm::none_of(d.sharding, [&](const ShardingEntry &cut) {
          SmallVector<StringRef> names;
          StringRef(cut.axis).split(names, '*');
          return llvm::is_contained(names, StringRef(axis.name));
        }))
      d.unshardedAxes.push_back(axis.name);
  DenseSet<int64_t> busy;
  for (size_t op = 0; op < index.operations.size(); ++op) {
    if (auto it = grids.find(int64_t(op)); it != grids.end())
      busy.insert(it->second.ranks.begin(), it->second.ranks.end());
    else if (auto collective = dyn_cast<kernel::CollectiveOp>(index.operations[op]))
      for (int64_t rank : collective.getProtocol().getAs<DenseI64ArrayAttr>("ranks").asArrayRef())
        busy.insert(rank);
    else if (isEntryCompute(index, entry, op))
      busy.insert(d.placement[op]);
  }
  for (int64_t rank : d.ranks)
    if (!busy.contains(rank))
      d.idleRanks.push_back(rank);
}
} // namespace

LogicalResult verifyDistribution(ModuleOp module, const GraphIndex &index, const Program &program) {
  auto actual = module->getAttrOfType<DictionaryAttr>("tsp.distribution");
  if (!actual || actual.get("revision") != Builder(module).getI64IntegerAttr(program.revision))
    return module.emitError("stale distribution revision");
  Distribution d;
  auto read = [&](StringRef field, SmallVector<int64_t> &output) {
    auto a = actual.getAs<DenseI64ArrayAttr>(field);
    if (a)
      output.assign(a.asArrayRef().begin(), a.asArrayRef().end());
    return bool(a);
  };
  if (!read("ranks", d.ranks) || !read("inputs", d.inputs) || !read("outputs", d.outputs) ||
      !read("placement", d.placement))
    return module.emitError("missing rank binding array");

  bool hasExt = actual.get("mode") || actual.get("timing") || actual.get("stages") ||
                actual.get("mesh") || actual.get("binding") || actual.get("pins") ||
                actual.get("partial_ops") || actual.get("duplicated_partial_ops") ||
                actual.get("sharding") || actual.get("collectives") || actual.get("unsharded_axes") ||
                actual.get("idle_ranks");
  bool hasKernelColl = llvm::any_of(index.operations, [](Operation *op) { return isa<kernel::CollectiveOp>(op); });
  if (hasExt) {
    d.extended = true;
    if (auto m = actual.getAs<StringAttr>("mode"))
      d.mode = m.getValue().str();
    if (auto t = actual.getAs<StringAttr>("timing"))
      d.timing = t.getValue().str();
    if (auto st = actual.getAs<IntegerAttr>("stages"))
      d.stages = st.getInt();
    if (auto meshAttr = actual.getAs<ArrayAttr>("mesh")) {
      for (Attribute a : meshAttr) {
        auto dict = dyn_cast<DictionaryAttr>(a);
        if (!dict)
          return module.emitError("invalid mesh descriptor");
        auto nm = dict.getAs<StringAttr>("name");
        auto sz = dict.getAs<IntegerAttr>("size");
        if (!nm || !sz)
          return module.emitError("invalid mesh axis fields");
        d.mesh.push_back({nm.getValue().str(), sz.getInt()});
      }
    }
    if (auto bindAttr = actual.getAs<DenseI64ArrayAttr>("binding"))
      d.binding.assign(bindAttr.asArrayRef().begin(), bindAttr.asArrayRef().end());
    if (auto pinsAttr = actual.getAs<ArrayAttr>("pins")) {
      for (Attribute a : pinsAttr) {
        auto pair = dyn_cast<DenseI64ArrayAttr>(a);
        if (!pair || pair.size() != 2)
          return module.emitError("invalid hard pin entry");
        d.pins.push_back({pair[0], pair[1]});
      }
    }
    if (auto po = actual.getAs<DenseI64ArrayAttr>("partial_ops"))
      d.partialOps.assign(po.asArrayRef().begin(), po.asArrayRef().end());
    if (auto dpo = actual.getAs<DenseI64ArrayAttr>("duplicated_partial_ops"))
      d.duplicatedPartialOps.assign(dpo.asArrayRef().begin(), dpo.asArrayRef().end());
    if (auto entries = actual.getAs<ArrayAttr>("sharding")) {
      auto sharding = readSharding(module, entries);
      if (failed(sharding))
        return failure();
      d.sharding = std::move(*sharding);
    }
    if (auto axes = actual.getAs<ArrayAttr>("unsharded_axes"))
      for (Attribute axis : axes) {
        auto name = dyn_cast<StringAttr>(axis);
        if (!name)
          return module.emitError("invalid unsharded axis");
        d.unshardedAxes.push_back(name.getValue().str());
      }
    if (auto idle = actual.getAs<DenseI64ArrayAttr>("idle_ranks"))
      d.idleRanks.assign(idle.asArrayRef().begin(), idle.asArrayRef().end());
    if (!hasKernelColl) {
      if (auto collAttr = actual.getAs<ArrayAttr>("collectives")) {
        for (Attribute raw : collAttr) {
          auto cd = dyn_cast<DictionaryAttr>(raw);
          if (!cd)
            return module.emitError("invalid collective entry");
          SynthesizedCollective sc;
          auto aoA = cd.getAs<IntegerAttr>("after_op");
          auto valA = cd.getAs<IntegerAttr>("value");
          auto opA = cd.getAs<StringAttr>("op");
          auto kA = cd.getAs<StringAttr>("kind");
          auto tA = cd.getAs<StringAttr>("tree");
          auto aA = cd.getAs<StringAttr>("algo");
          auto cA = cd.getAs<IntegerAttr>("communicator");
          auto sA = cd.getAs<IntegerAttr>("sequence");
          auto rA = cd.getAs<DenseI64ArrayAttr>("ranks");
          if (!aoA || !valA || !opA || !kA || !tA || !aA || !cA || !sA || !rA)
            return module.emitError("missing required synthesized collective field");
          sc.afterOp = aoA.getInt();
          sc.value = valA.getInt();
          sc.op = opA.getValue().str();
          sc.kind = kA.getValue().str();
          sc.tree = tA.getValue().str();
          sc.algo = aA.getValue().str();
          sc.communicator = cA.getInt();
          sc.sequence = sA.getInt();
          sc.ranks.assign(rA.asArrayRef().begin(), rA.asArrayRef().end());
          if (auto cntA = cd.getAs<DenseI64ArrayAttr>("counts"))
            sc.counts.assign(cntA.asArrayRef().begin(), cntA.asArrayRef().end());
          d.collectives.push_back(std::move(sc));
        }
      }
    }
  }

  auto plan = RankPlan::build(module, index, d);
  if (failed(plan))
    return failure();
  auto expected = plan->encode(module.getContext(), program.revision);

  // Verify base + encoded extended fields strictly (catching omitted transfers, tampered outputs, etc.).
  for (auto field : expected) {
    if (actual.get(field.getName()) != field.getValue()) {
      if (field.getName() == "transfers")
        return module.emitError("inconsistent rank transfers (omitted or mismatched crossing)");
      return module.emitError("inconsistent rank ") << field.getName().getValue();
    }
  }

  // Verify structural sharding & synthesized collective invariants (including unreduced partial rejection).
  DenseSet<int64_t> validRankSet(d.ranks.begin(), d.ranks.end());
  DenseMap<int64_t, int64_t> rankToOrd;
  for (auto [ord, rk] : llvm::enumerate(d.ranks))
    rankToOrd[rk] = int64_t(ord);

  for (const auto &s : d.sharding) {
    if (s.op < 0 || s.op >= int64_t(index.operations.size()) || s.value < 0 ||
        s.value >= int64_t(index.values.size()))
      return module.emitError("out-of-bounds sharding op or value index");
    Operation *op = index.operations[size_t(s.op)];
    if (s.result < 0 || s.result >= int64_t(op->getNumResults()) ||
        op->getResult(size_t(s.result)) != index.values[size_t(s.value)])
      return module.emitError("sharding descriptor does not match op result value");
    Value val = index.values[size_t(s.value)];
    if (s.bytes != typeByteSize(val.getType()))
      return module.emitError("sharding descriptor byte count mismatch");
    DenseSet<int64_t> seenRanks;
    for (int64_t r : s.ranks) {
      if (!validRankSet.contains(r) || !seenRanks.insert(r).second)
        return module.emitError("invalid or duplicate rank in sharding descriptor");
    }
    if (!isMatrixProduct(op) && !isMatrixMap(op))
      return module.emitError("sharding descriptor on an operation that cannot be cut");
  }
  std::map<int64_t, ShardGrid> grids;
  if (failed(shardGrids(module, index, d, grids)))
    return failure();
  const auto gridOf = [&](Value value) -> const ShardGrid * {
    Operation *def = value.getDefiningOp();
    auto it = def ? grids.find(index.nodes.lookup(def)) : grids.end();
    return it == grids.end() ? nullptr : &it->second;
  };
  // Each row of a partial result has its own reduction, and every reduction completes one.
  std::set<std::pair<int64_t, SmallVector<int64_t>>> reductions;
  for (const auto &[node, grid] : grids) {
    Operation *op = index.operations[size_t(node)];
    if (grid.terms == 1)
      continue;
    const ShardGrid *factor = isMatrixProduct(op) ? gridOf(op->getOperand(0)) : nullptr;
    if (!factor || factor->terms != 1 || int64_t(factor->cols.size()) != grid.terms || factor->rows != grid.rows)
      return module.emitError("partial sharding does not follow the cut of its first factor");
    if (op->getResult(0).use_empty())
      continue;
    for (size_t row = 0; row < grid.rows.size(); ++row) {
      auto line = ArrayRef<int64_t>(grid.ranks).slice(row * size_t(grid.terms), size_t(grid.terms));
      reductions.emplace(node, SmallVector<int64_t>(line.begin(), line.end()));
    }
  }
  if (!hasKernelColl) {
    for (const auto &c : d.collectives)
      if (c.op != "all_reduce" || c.kind != "add" || c.tree != "balanced" || c.afterOp < 0 ||
          c.afterOp >= int64_t(index.operations.size()) ||
          index.operations[size_t(c.afterOp)]->getNumResults() != 1 ||
          index.ids.lookup(index.operations[size_t(c.afterOp)]->getResult(0)) != c.value ||
          !reductions.erase(std::make_pair(c.afterOp, SmallVector<int64_t>(c.ranks.begin(), c.ranks.end()))))
        return module.emitError("synthesized collective does not reduce a partial value");
  }
  if (!reductions.empty())
    return module.emitError("duplicated partial: unreduced partial value of op ")
           << reductions.begin()->first << " consumed without reduction";
  {
    Distribution unused = d;
    describeUnused(index, func::FuncOp(program.entry).getOperation(), grids, unused);
    if (unused.unshardedAxes != d.unshardedAxes || unused.idleRanks != d.idleRanks)
      return module.emitError("unsharded axes or idle ranks differ from the distribution");
  }
  if (!d.collectives.empty()) {
    std::vector<std::vector<CommunicatorCallSpec>> perRankCalls{d.ranks.size()};
    for (const auto &c : d.collectives) {
      if (c.afterOp < 0 || c.afterOp >= int64_t(index.operations.size()) || c.value < 0 ||
          c.value >= int64_t(index.values.size()) || c.ranks.empty())
        return module.emitError("invalid synthesized collective entry");
      std::vector<int64_t> ordRanks;
      DenseSet<int64_t> seenR;
      for (int64_t r : c.ranks) {
        if (!rankToOrd.count(r) || !seenR.insert(r).second)
          return module.emitError("invalid or duplicate rank in synthesized collective");
        ordRanks.push_back(rankToOrd.at(r));
      }
      for (int64_t ord : ordRanks) {
        perRankCalls[size_t(ord)].push_back({c.communicator, c.sequence, c.op, ordRanks, 0, -1, 0});
      }
    }
    std::string commErr;
    if (!verifyCommunicatorProgress(int64_t(d.ranks.size()), perRankCalls, commErr))
      return module.emitError(commErr);
  }

  // Verify collective specifications, rank ordering, partial rules, and deadlock freedom when present.
  if (d.extended || hasKernelColl) {
    DistributedGraphSpec spec = buildGraphSpec(module, index, *plan);
    DistributedPlanResult cand;
    cand.usedChips = int64_t(d.ranks.size());
    for (int64_t r : plan->distribution.placement)
      cand.placement.push_back(rankToOrd.lookup(r));
    for (const auto &t : plan->transfers)
      cand.transfers.push_back(
          {t.value, rankToOrd.lookup(t.sender), rankToOrd.lookup(t.receiver), t.node, t.operand,
           typeByteSize(index.values[size_t(t.value)].getType())});

    // Extract collectives from IR-1 ops (or tampered `collectives` attribute when IR-1 has kernel collectives).
    if (hasKernelColl && actual.getAs<ArrayAttr>("collectives")) {
      auto collAttr = actual.getAs<ArrayAttr>("collectives");
      for (Attribute raw : collAttr) {
        auto cd = dyn_cast<DictionaryAttr>(raw);
        if (!cd)
          return module.emitError("invalid collective entry");
        CollectiveOpSpec cs;
        if (auto n = cd.getAs<StringAttr>("op"))
          cs.op = n.getValue().str();
        if (auto k = cd.getAs<StringAttr>("kind"))
          cs.kind = k.getValue().str();
        if (auto t = cd.getAs<StringAttr>("tree"))
          cs.tree = t.getValue().str();
        if (auto c = cd.getAs<IntegerAttr>("communicator"))
          cs.communicator = c.getInt();
        if (auto s = cd.getAs<IntegerAttr>("sequence"))
          cs.sequence = s.getInt();
        if (auto rks = cd.getAs<DenseI64ArrayAttr>("ranks"))
          for (int64_t r : rks.asArrayRef())
            cs.ranks.push_back(rankToOrd.count(r) ? rankToOrd.at(r) : r);
        if (auto cnt = cd.getAs<DenseI64ArrayAttr>("counts"))
          cs.counts.assign(cnt.asArrayRef().begin(), cnt.asArrayRef().end());
        cand.collectives.push_back(std::move(cs));
      }
    } else {
      for (const auto &op : spec.ops)
        if (op.collective)
          cand.collectives.push_back(*op.collective);
    }
    cand.callSchedule = spec.callSchedule;
    std::string reason;
    if (!verifyDistributedReconstruction(spec, cand, reason))
      return module.emitError(reason);

    size_t allowedExtra = (hasKernelColl && actual.get("collectives")) ? 1 : 0;
    if (actual.size() != expected.size() + allowedExtra)
      return module.emitError("unexpected distribution fields");
    return success();
  }

  if (actual.size() != expected.size())
    return module.emitError("unexpected distribution fields");
  return success();
}

namespace {
struct DistributePass final : PassWrapper<DistributePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DistributePass)
  DistributePass() = default;
  DistributePass(const DistributePass &other) : PassWrapper(other) {}
  StringRef getArgument() const override { return "tsp-distribute"; }
  StringRef getDescription() const override { return "Build IR-2 logical rank programs and remote use edges"; }
  ListOption<int64_t> ranks{*this, "ranks", llvm::cl::desc("ordered rank group")};
  ListOption<int64_t> inputs{*this, "inputs", llvm::cl::desc("entry input owners")};
  ListOption<int64_t> placement{*this, "placement", llvm::cl::desc("operation ranks in preorder")};
  ListOption<int64_t> outputs{*this, "outputs", llvm::cl::desc("entry output homes")};
  Option<std::string> mode{*this, "mode", llvm::cl::desc("explicit, constrained, or automatic"),
                           llvm::cl::init("explicit")};
  Option<std::string> mesh{*this, "mesh", llvm::cl::desc("mesh axes such as pp:2,tp:2"), llvm::cl::init("")};
  ListOption<int64_t> binding{*this, "binding", llvm::cl::desc("physical chip binding permutation")};
  Option<int64_t> stages{*this, "stages", llvm::cl::desc("requested pipeline stage count"), llvm::cl::init(1)};
  Option<std::string> pins{*this, "pins", llvm::cl::desc("hard op:rank constraints"), llvm::cl::init("")};
  Option<std::string> timing{*this, "timing", llvm::cl::desc("coupled or independent group timing"),
                             llvm::cl::init("coupled")};
  Option<int64_t> autoRanks{*this, "auto-ranks", llvm::cl::desc("automatic rank count"), llvm::cl::init(0)};

  // Cut matrix products and the maps that follow them over the mesh, inside the pipeline stage of each operation.
  // Row axes (dp, cp, ep) cut the first factor's rows. tp cuts the columns, and a product whose first factor is
  // already cut by columns becomes one partial sum per rank, reduced within its row.
  void shardOverMesh(const GraphIndex &index, ArrayRef<size_t> compute, const DenseMap<int64_t, int64_t> &hardPin,
                     Distribution &d) {
    const auto strides = meshStrides(d.mesh);
    std::optional<size_t> stageAxis, columnAxis;
    SmallVector<size_t> rowAxes;
    for (auto [axis, spec] : llvm::enumerate(d.mesh)) {
      if (spec.name == "pp")
        stageAxis = axis;
      else if (spec.size > 1 && spec.name == "tp")
        columnAxis = axis;
      else if (spec.size > 1)
        rowAxes.push_back(axis);
    }
    const int64_t stageCount = stageAxis ? d.mesh[*stageAxis].size : 1;
    const int64_t stageStride = stageAxis ? strides[*stageAxis] : 0;

    struct Cut {
      SmallVector<size_t> rowAxes;
      SmallVector<int64_t> rows, cols; // empty when uncut
    };
    DenseMap<Value, Cut> cuts;
    std::map<std::vector<int64_t>, std::pair<int64_t, int64_t>> communicators;
    const auto split = [](int64_t total, int64_t parts) {
      SmallVector<int64_t> counts;
      for (int64_t k = 0; k < parts; ++k)
        counts.push_back(total / parts + (k < total % parts ? 1 : 0));
      return counts;
    };
    // Splits a contraction axis at BalancedFold's maximal power-of-2 boundaries so rank-local balanced
    // reductions compose identically to the unsharded tree across rank boundaries.
    const auto splitBalanced = [](int64_t total, int64_t parts) {
      SmallVector<int64_t> counts{total};
      while (int64_t(counts.size()) < parts) {
        size_t best = 0;
        for (size_t i = 1; i < counts.size(); ++i)
          if (counts[i] > counts[best])
            best = i;
        if (counts[best] <= 1)
          break;
        int64_t len = counts[best];
        int64_t left = 1;
        while (left < len - left)
          left *= 2;
        counts[best] = left;
        counts.insert(counts.begin() + ptrdiff_t(best) + 1, len - left);
      }
      return counts;
    };

    for (size_t pos = 0; pos < compute.size(); ++pos) {
      const size_t opIdx = compute[pos];
      if (auto pin = hardPin.find(int64_t(opIdx)); pin != hardPin.end()) {
        d.placement[opIdx] = pin->second;
        continue;
      }
      const int64_t base = int64_t(pos) * stageCount / int64_t(compute.size()) * stageStride;
      d.placement[opIdx] = d.ranks[size_t(base)];
      Operation *op = index.operations[opIdx];
      if (op->getNumResults() != 1)
        continue;
      Value result = op->getResult(0);
      auto type = dyn_cast<RankedTensorType>(result.getType());

      Cut cut;
      bool partial = false;
      if (isMatrixProduct(op)) {
        if (cuts.count(op->getOperand(1)))
          continue;
        if (auto it = cuts.find(op->getOperand(0)); it != cuts.end()) {
          cut = it->second;
          partial = !cut.cols.empty();
        } else {
          int64_t parts = 1;
          for (size_t axis : rowAxes)
            if (parts * d.mesh[axis].size <= type.getDimSize(0)) {
              parts *= d.mesh[axis].size;
              cut.rowAxes.push_back(axis);
            }
          if (parts > 1)
            cut.rows = split(type.getDimSize(0), parts);
        }
        if (!partial && columnAxis && type.getDimSize(1) >= d.mesh[*columnAxis].size)
          cut.cols = splitBalanced(type.getDimSize(1), d.mesh[*columnAxis].size);
      } else if (isMatrixMap(op)) {
        for (Value operand : op->getOperands())
          if (auto it = cuts.find(operand); it != cuts.end() && operand.getType() == type) {
            cut = it->second;
            break;
          }
      }
      if (cut.rows.empty() && cut.cols.empty())
        continue;

      ShardingEntry entry;
      entry.op = int64_t(opIdx);
      entry.value = index.ids.at(result);
      entry.bytes = typeByteSize(type);
      entry.kind = "complete";
      SmallVector<int64_t> rowOffsets{0};
      if (!cut.rows.empty()) {
        ShardingEntry rows = entry;
        for (size_t axis : cut.rowAxes)
          rows.axis += (rows.axis.empty() ? "" : "*") + d.mesh[axis].name;
        rows.dim = 0;
        rows.total = type.getDimSize(0);
        rows.counts = cut.rows;
        rowOffsets = axisOffsets(d.mesh, cut.rowAxes);
        for (int64_t offset : rowOffsets)
          rows.ranks.push_back(d.ranks[size_t(base + offset)]);
        d.sharding.push_back(std::move(rows));
      }
      if (!cut.cols.empty()) {
        const auto offsets = axisOffsets(d.mesh, {*columnAxis});
        entry.axis = "tp";
        for (int64_t offset : offsets)
          entry.ranks.push_back(d.ranks[size_t(base + offset)]);
        if (partial) {
          entry.kind = "partial";
          entry.combine = "add";
          entry.tree = "balanced";
        } else {
          entry.dim = 1;
          entry.total = type.getDimSize(1);
          entry.counts = cut.cols;
        }
        d.sharding.push_back(entry);
        for (int64_t row : rowOffsets) {
          if (!partial || result.use_empty())
            break;
          SynthesizedCollective reduce;
          for (int64_t offset : offsets)
            reduce.ranks.push_back(d.ranks[size_t(base + row + offset)]);
          auto [it, inserted] = communicators.try_emplace(
              std::vector<int64_t>(reduce.ranks.begin(), reduce.ranks.end()), int64_t(communicators.size()), 0);
          reduce.afterOp = entry.op;
          reduce.value = entry.value;
          reduce.op = "all_reduce";
          reduce.kind = "add";
          reduce.tree = "balanced";
          reduce.communicator = it->second.first;
          reduce.sequence = it->second.second++;
          d.collectives.push_back(std::move(reduce));
        }
      }
      if (partial)
        cut.cols.clear();
      if (!cut.rows.empty() || !cut.cols.empty())
        cuts[result] = std::move(cut);
    }
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto program = Program::read(module);
    if (failed(program))
      return signalPassFailure();
    if (program->level != Level::Structured || program->revision == std::numeric_limits<int64_t>::max()) {
      module.emitError("expected an IR-1 program with an available successor revision");
      return signalPassFailure();
    }
    auto index = GraphIndex::build(module);
    if (failed(index))
      return signalPassFailure();

    Distribution d;
    bool useExtended = !mesh.empty() || !binding.empty() || !pins.empty() || stages > 1 ||
                       mode != "explicit" || timing != "coupled" || autoRanks > 0;
    d.extended = useExtended;
    d.mode = mode;
    d.timing = timing;
    d.stages = stages;

    std::string err;
    if (!parseMeshString(mesh, d.mesh, err)) {
      module.emitError(err);
      return signalPassFailure();
    }
    if (failed(checkAxisNames(module, d.mesh)))
      return signalPassFailure();
    if (!parsePinsString(pins, d.pins, err)) {
      module.emitError(err);
      return signalPassFailure();
    }
    d.binding.assign(binding.begin(), binding.end());
    d.ranks.assign(ranks.begin(), ranks.end());

    // Infer ranks from mesh, autoRanks, or stages when not explicitly listed.
    if (d.ranks.empty()) {
      int64_t count = 1;
      if (!d.mesh.empty()) {
        DeviceMeshSpec ms;
        ms.axes.assign(d.mesh.begin(), d.mesh.end());
        count = ms.totalRanks();
      } else if (autoRanks > 0) {
        count = autoRanks;
      } else if (stages > 1) {
        count = stages;
      }
      for (int64_t r = 0; r < count; ++r)
        d.ranks.push_back(r);
    }

    auto assign = [&](auto &dest, auto &option, size_t count) {
      if (option.empty())
        dest.assign(count, d.ranks.front());
      else
        dest.assign(option.begin(), option.end());
    };
    assign(d.inputs, inputs, program->entry.getNumArguments());

    const size_t nOps = index->operations.size();
    SmallVector<size_t> topLevelCompute, topLevelConsts;
    for (size_t i = 0; i < nOps; ++i) {
      Operation *op = index->operations[i];
      if (op->getParentOp() == program->entry.getOperation() && !isa<func::ReturnOp>(op)) {
        if (isa<kernel::LiteralOp, kernel::SpecializeOp, source::LiteralOp>(op) ||
            (op->getNumOperands() == 0 && kernelStepOpcode(op) == "literal"))
          topLevelConsts.push_back(i);
        else
          topLevelCompute.push_back(i);
      }
    }
    DenseMap<int64_t, int64_t> hardPin;
    for (auto [opIdx, rk] : d.pins)
      hardPin[opIdx] = rk;
    bool colocateNonCompute = false;

    if (!placement.empty()) {
      if (placement.size() == nOps) {
        d.placement.assign(placement.begin(), placement.end());
      } else if (placement.size() == topLevelCompute.size()) {
        d.placement.assign(nOps, d.ranks.front());
        for (size_t pos = 0; pos < topLevelCompute.size(); ++pos)
          d.placement[topLevelCompute[pos]] = placement[pos];
        colocateNonCompute = true;
      } else {
        d.placement.assign(placement.begin(), placement.end());
      }
    } else if (d.ranks.size() > 1 && (d.mode == "automatic" || d.mode == "constrained" || useExtended)) {
      // Topologically balanced automatic/constrained placement over entry ops, colocating region children
      // and honoring all hard pins.
      d.placement.assign(nOps, d.ranks.front());
      colocateNonCompute = true;
      const size_t nComp = topLevelCompute.size();
      int64_t meshRanks = 1;
      for (const MeshAxisSpec &axis : d.mesh)
        meshRanks *= axis.size;
      const bool hasCollectiveOp = llvm::any_of(topLevelCompute, [&](size_t opIdx) {
        return isa<kernel::CollectiveOp>(index->operations[opIdx]);
      });
      bool inferredMesh = false;
      if (d.mesh.empty() && d.mode == "automatic" && d.stages == 1 && hardPin.empty() && nComp > 0 &&
          nComp < d.ranks.size() && !hasCollectiveOp) {
        d.mesh.push_back({"tp", int64_t(d.ranks.size())});
        meshRanks = int64_t(d.ranks.size());
        inferredMesh = true;
      }
      if (meshRanks == int64_t(d.ranks.size()) &&
          llvm::any_of(d.mesh, [](const MeshAxisSpec &axis) { return axis.size > 1 && axis.name != "pp"; }))
        shardOverMesh(*index, topLevelCompute, hardPin, d);
      if (inferredMesh && d.sharding.empty())
        d.mesh.clear();
      // With nothing to cut, whole operations are spread over the ranks instead.
      if (d.sharding.empty())
        for (size_t pos = 0; pos < nComp; ++pos) {
          const int64_t op = int64_t(topLevelCompute[pos]);
          d.placement[op] = hardPin.count(op) ? hardPin.at(op) : d.ranks[(pos * d.ranks.size()) / nComp];
        }
    } else {
      d.placement.assign(index->operations.size(), d.ranks.front());
    }

    if (colocateNonCompute) {
      for (size_t opIdx : topLevelConsts) {
        if (hardPin.count(int64_t(opIdx))) {
          d.placement[opIdx] = hardPin.at(int64_t(opIdx));
          continue;
        }
        Operation *op = index->operations[opIdx];
        int64_t targetRank = d.ranks.front();
        for (Operation *u : op->getUsers()) {
          Operation *top = u;
          while (top && top->getParentOp() != program->entry.getOperation())
            top = top->getParentOp();
          auto it = index->nodes.find(top);
          if (it != index->nodes.end() && !isa<func::ReturnOp>(top)) {
            targetRank = d.placement[it->second];
            break;
          }
        }
        d.placement[opIdx] = targetRank;
      }
      // ReturnOp goes on last op's rank or outputs[0], and nested region children stay with their parent.
      for (size_t i = 0; i < nOps; ++i) {
        Operation *op = index->operations[i];
        auto pIt = index->nodes.find(op->getParentOp());
        if (pIt != index->nodes.end()) {
          d.placement[i] = d.placement[pIt->second];
        } else if (isa<func::ReturnOp>(op)) {
          if (hardPin.count(int64_t(i)))
            d.placement[i] = hardPin.at(int64_t(i));
          else if (!outputs.empty())
            d.placement[i] = outputs.front();
          else if (!topLevelCompute.empty())
            d.placement[i] = d.placement[topLevelCompute.back()];
        }
      }
    }

    if (!outputs.empty()) {
      d.outputs.assign(outputs.begin(), outputs.end());
    } else if (d.ranks.size() > 1) {
      // Default output rank follows the producer rank of each returned value.
      auto ret = cast<func::ReturnOp>(program->entry.front().getTerminator());
      for (Value v : ret.getOperands()) {
        if (auto def = v.getDefiningOp()) {
          if (auto coll = dyn_cast<kernel::CollectiveOp>(def)) {
            auto proto = coll.getProtocol();
            auto rks = proto.getAs<DenseI64ArrayAttr>("ranks").asArrayRef();
            auto outRks = proto.getAs<DenseI64ArrayAttr>("output_ranks").asArrayRef();
            unsigned resNum = cast<OpResult>(v).getResultNumber();
            d.outputs.push_back(rks[size_t(outRks[resNum])]);
          } else {
            d.outputs.push_back(d.placement[index->nodes.at(def)]);
          }
        } else if (auto ba = dyn_cast<BlockArgument>(v))
          d.outputs.push_back(d.inputs[ba.getArgNumber()]);
        else
          d.outputs.push_back(d.ranks.front());
      }
    } else {
      d.outputs.assign(program->entry.getNumResults(), d.ranks.front());
    }

    if (d.placement.size() == nOps) {
      std::map<int64_t, ShardGrid> grids;
      if (failed(shardGrids(module, *index, d, grids)))
        return signalPassFailure();
      describeUnused(*index, program->entry.getOperation(), grids, d);
    }
    auto plan = RankPlan::build(module, *index, std::move(d));
    if (failed(plan))
      return signalPassFailure();

    const int64_t revision = program->revision + 1;
    Builder b(module);
    OwningOpRef<ModuleOp> next = module.clone();
    NamedAttrList desc(module->getAttrOfType<DictionaryAttr>("tsp.program"));
    desc.set("level", b.getI64IntegerAttr(int64_t(Level::Distributed)));
    desc.set("revision", b.getI64IntegerAttr(revision));
    (*next)->setAttr("tsp.program", b.getDictionaryAttr(desc));
    (*next)->setAttr("tsp.graph", index->encode(&getContext(), revision));
    (*next)->setAttr("tsp.distribution", plan->encode(&getContext(), revision));
    if (module->hasAttr("tsp.facts")) {
      auto facts = ShapeFacts::infer(module, *index);
      if (failed(facts))
        return signalPassFailure();
      (*next)->setAttr("tsp.facts", facts->encode(&getContext(), revision));
    }
    if (failed(verify(*next)))
      return signalPassFailure();
    module->setAttrs((*next)->getAttrs());
  }
};
} // namespace

std::unique_ptr<Pass> createDistributePass() { return std::make_unique<DistributePass>(); }
void registerDistributePass() { PassRegistration<DistributePass>(); }
} // namespace tspc::ir
