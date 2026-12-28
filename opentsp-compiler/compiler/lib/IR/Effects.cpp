// Determine which logical storage is live at every stateful operand. A
// mutation changes a storage version even if no user references its result.
#include "SemanticAnalysis.h"
#include "tspc/Source/Import.h"
#include "llvm/ADT/SmallSet.h"

using namespace mlir;
namespace tspc::ir {
namespace {
using Resources = llvm::SmallSet<int64_t, 2>;
// A schema alias set describes possible sharing. In particular, reshape
// may allocate. Normalize the index walk of a concrete strided tensor into
// contiguous runs, ignoring unit axes. Two walks with the same run lengths
// and inner strides address the same storage in logical row-major order.
struct Walk {
  int64_t offset;
  SmallVector<std::pair<int64_t, int64_t>, 4> runs;
};

std::optional<Walk> layout(Propagation &p, Value v) {
  DictionaryAttr desc;
  if (auto result = dyn_cast<OpResult>(v)) {
    auto call = dyn_cast<source::TorchOp>(result.getOwner());
    auto claims = call ? call.getResultsInfo() : result.getOwner()->getAttrOfType<ArrayAttr>("tsp_source.claims");
    if (claims && result.getResultNumber() < claims.size())
      desc = dyn_cast<DictionaryAttr>(claims[result.getResultNumber()]);
  } else if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto *owner = arg.getOwner()->getParentOp();
    auto info = owner->getAttrOfType<ArrayAttr>("tsp_source.input_meta");
    if (!info && isa<func::FuncOp>(owner))
      info = p.module->getAttrOfType<ArrayAttr>("tsp_source.input_meta");
    if (info && arg.getArgNumber() < info.size())
      desc = dyn_cast<DictionaryAttr>(info[arg.getArgNumber()]);
  }
  if (!desc)
    return std::nullopt;
  auto integer = [](Attribute attr) -> std::optional<int64_t> {
    auto d = dyn_cast_if_present<DictionaryAttr>(attr);
    auto n = d ? d.getAs<IntegerAttr>("as_int") : IntegerAttr();
    if (!n)
      return std::nullopt;
    return n.getInt();
  };
  auto strides = desc.getAs<ArrayAttr>("strides");
  auto offset = integer(desc.get("storage_offset"));
  auto &shape = p.at(v).shape;
  if (!shape || !strides || !offset || strides.size() != shape->size())
    return std::nullopt;
  Walk value{*offset, {}};
  if (llvm::is_contained(*shape, 0))
    return value;
  for (size_t i = shape->size(); i-- > 0;) {
    auto n = (*shape)[i];
    if (n == 1)
      continue;
    auto stride = integer(strides[i]);
    if (n < 0 || !stride)
      return std::nullopt;
    if (!value.runs.empty()) {
      auto &[count, step] = value.runs.back();
      if (__int128(count) * step == *stride) {
        if (__builtin_mul_overflow(count, n, &count))
          return std::nullopt;
        continue;
      }
    }
    value.runs.emplace_back(n, *stride);
  }
  return value;
}

struct StateGraph {
  Propagation &p;
  func::FuncOp entry;
  DenseMap<Value, Resources> aliases;
  Resources active;
  DenseMap<Operation *, Resources> writes;
  DenseMap<unsigned, int64_t> functional;
  // Distinct physical storage can have the same logical root. A view shares
  // a cell. A functional write creates a fresh cell per aliased root and
  // preserves its input.
  DenseMap<int64_t, int64_t> roots;
  DenseMap<Operation *, DenseMap<std::pair<unsigned, int64_t>, int64_t>> successors;
  DenseSet<Operation *> guardedReshape;
  int64_t nextSyntheticCell = 0;
  DenseMap<int64_t, int64_t> versions, issued;

  StateGraph(Propagation &analysis, func::FuncOp fn)
      : p(analysis), entry(fn), nextSyntheticCell(fn.getNumArguments() + analysis.index.values.size()) {}

  int64_t resource(int64_t id) const {
    auto it = roots.find(id);
    return it == roots.end() ? id : it->second;
  }

  int64_t cell(Value v) { return entry.getNumArguments() + p.index.ids.at(v); }

  bool mergeAliases(Value dst, const Resources &src) {
    auto &dstSet = aliases[dst];
    bool changed = false;
    for (int64_t id : src)
      if (dstSet.insert(id).second)
        changed = true;
    return changed;
  }

  void activateValue(Value operand) {
    for (int64_t id : aliases.lookup(operand))
      active.insert(resource(id));
  }

  LogicalResult discover() {
    auto signature = entry->getAttrOfType<DictionaryAttr>("tsp.signature");
    auto inputs = signature.getAs<ArrayAttr>("inputs");
    DenseMap<StringAttr, int64_t> named;
    for (auto [i, arg] : llvm::enumerate(entry.getArguments())) {
      auto port = cast<DictionaryAttr>(inputs[i]);
      if (auto name = port.getAs<StringAttr>("name"))
        named[name] = i;
      aliases[arg].insert(i);
      if (port.getAs<StringAttr>("role") == "state")
        active.insert(i);
    }
    if (auto outputs = entry->getAttrOfType<ArrayAttr>("tsp_source.outputs"))
      for (auto [i, record] : llvm::enumerate(outputs)) {
        auto output = cast<DictionaryAttr>(record);
        auto kind = output.getAs<StringAttr>("kind");
        if (kind != "user_input_mutation" && kind != "buffer_mutation")
          continue;
        auto name = output.getAs<StringAttr>(kind == "buffer_mutation" ? "buffer_name" : "user_input_name");
        auto it = named.find(name);
        if (it == named.end())
          return entry.emitError("unbound mutation target ") << name;
        functional[i] = it->second;
        active.insert(it->second);
      }

    // Validate static effect attributes once before fixed-point propagation.
    for (Operation *op : p.index.operations) {
      if (auto spec = op->getAttrOfType<DictionaryAttr>("tsp_source.effects")) {
        auto reads = spec.getAs<DenseI64ArrayAttr>("reads");
        auto updates = spec.getAs<DenseI64ArrayAttr>("updates");
        if (!reads || !updates || updates.size() % 2 != 0)
          return op->emitError("invalid state effects");
        for (auto slot : reads.asArrayRef())
          if (slot < 0 || slot >= op->getNumOperands())
            return op->emitError("invalid state read");
        for (int64_t i = 0; i < updates.size(); i += 2) {
          auto slot = updates[i], result = updates[i + 1];
          if (slot < 0 || slot >= op->getNumOperands() || result < 0 || result >= op->getNumResults())
            return op->emitError("invalid state update");
        }
      }
    }

    auto propagatePass = [&]() {
      bool changed = false;
      for (Operation *op : p.index.operations) {
        if (auto spec = op->getAttrOfType<DictionaryAttr>("tsp_source.effects")) {
          auto reads = spec.getAs<DenseI64ArrayAttr>("reads");
          auto updates = spec.getAs<DenseI64ArrayAttr>("updates");
          for (auto slot : reads.asArrayRef())
            activateValue(op->getOperand(slot));
          for (int64_t i = 0; i < updates.size(); i += 2) {
            auto slot = updates[i], result = updates[i + 1];
            Value argument = op->getOperand(slot), output = op->getResult(result);
            writes[op].insert(slot);
            activateValue(argument);
            Resources argSet = aliases.lookup(argument);
            SmallVector<int64_t, 4> argIds(argSet.begin(), argSet.end());
            llvm::sort(argIds);
            auto &slotSuccessors = successors[op];
            auto &outAliases = aliases[output];
            for (int64_t id : argIds) {
              int64_t root = resource(id);
              auto key = std::make_pair(unsigned(slot), root);
              auto it = slotSuccessors.find(key);
              if (it == slotSuccessors.end()) {
                int64_t fresh = outAliases.empty() ? cell(output) : nextSyntheticCell++;
                slotSuccessors[key] = fresh;
                roots[fresh] = root;
                if (outAliases.insert(fresh).second)
                  changed = true;
              }
            }
          }
        }
        if (auto torch = dyn_cast<source::TorchOp>(op)) {
          auto effects = torch.getEffects();
          auto ties = effects.getAs<DenseI64ArrayAttr>("aliases");
          auto updates = effects.getAs<DenseI64ArrayAttr>("updates");
          for (int64_t i = 0; i < ties.size(); i += 2) {
            Value input = op->getOperand(ties[i]);
            Value output = op->getResult(ties[i + 1]);
            if (torch.getTarget() == "torch.ops.aten.reshape.default" ||
                torch.getTarget() == "torch.ops.aten.flatten.using_ints") {
              auto before = layout(p, input), after = layout(p, output);
              if (!before || !after) {
                if (guardedReshape.insert(op).second)
                  p.guard(op, "reshape-storage");
              } else if (before->offset != after->offset || before->runs != after->runs) {
                if (aliases[output].insert(cell(output)).second)
                  changed = true;
                continue;
              }
            }
            if (mergeAliases(output, aliases.lookup(input)))
              changed = true;
          }
          for (int64_t i = 0; i < updates.size(); i += 2) {
            writes[op].insert(updates[i]);
            activateValue(op->getOperand(updates[i]));
          }
        }
        if (auto call = dyn_cast<func::CallOp>(op)) {
          auto fn = p.module.lookupSymbol<func::FuncOp>(call.getCallee());
          if (fn && !fn.isExternal() && !fn.empty() && fn.getNumArguments() == call.getNumOperands()) {
            for (auto [arg, actual] : llvm::zip(fn.getArguments(), call.getOperands()))
              if (mergeAliases(arg, aliases.lookup(actual)))
                changed = true;
            if (!fn.front().empty()) {
              auto yields = fn.front().back().getOperands();
              for (auto [res, yielded] : llvm::zip(call.getResults(), yields))
                if (mergeAliases(res, aliases.lookup(yielded)))
                  changed = true;
            }
          }
        }
        auto torchOp = dyn_cast<source::TorchOp>(op);
        StringRef opName = torchOp ? torchOp.getTarget() : op->getName().getStringRef();
        if (opName == "torch.ops.higher_order.cond" && op->getNumRegions() == 2) {
          size_t forwarded = op->getNumOperands() - 1;
          for (Region &r : op->getRegions()) {
            if (!r.hasOneBlock())
              continue;
            Block &blk = r.front();
            if (blk.getNumArguments() == forwarded) {
              for (size_t i = 0; i < forwarded; ++i)
                if (mergeAliases(blk.getArgument(i), aliases.lookup(op->getOperand(1 + i))))
                  changed = true;
            }
            if (!blk.empty() && blk.back().getNumOperands() == op->getNumResults()) {
              for (auto [res, y] : llvm::zip(op->getResults(), blk.back().getOperands()))
                if (mergeAliases(res, aliases.lookup(y)))
                  changed = true;
            }
          }
        } else if ((opName == "torch.ops.higher_order.while_loop" || opName == "stablehlo.while") &&
                   op->getNumRegions() == 2) {
          for (Region &r : op->getRegions()) {
            if (!r.hasOneBlock())
              continue;
            Block &blk = r.front();
            size_t argLimit = std::min<size_t>(blk.getNumArguments(), op->getNumOperands());
            for (size_t i = 0; i < argLimit; ++i)
              if (mergeAliases(blk.getArgument(i), aliases.lookup(op->getOperand(i))))
                changed = true;
          }
          if (op->getRegion(1).hasOneBlock() && !op->getRegion(1).front().empty()) {
            auto yields = op->getRegion(1).front().back().getOperands();
            size_t carries = std::min<size_t>(op->getNumResults(), yields.size());
            for (size_t i = 0; i < carries; ++i) {
              if (mergeAliases(op->getResult(i), aliases.lookup(op->getOperand(i))))
                changed = true;
              if (mergeAliases(op->getResult(i), aliases.lookup(yields[i])))
                changed = true;
              for (Region &r : op->getRegions())
                if (r.hasOneBlock() && i < r.front().getNumArguments())
                  if (mergeAliases(r.front().getArgument(i), aliases.lookup(yields[i])))
                    changed = true;
            }
          }
        } else if (opName == "stablehlo.if" || opName == "stablehlo.case" ||
                   (isa<source::OnnxOp>(op) && cast<source::OnnxOp>(op).getDomain().empty() &&
                    cast<source::OnnxOp>(op).getKind() == "If")) {
          for (Region &r : op->getRegions()) {
            if (r.hasOneBlock() && !r.front().empty() && r.front().back().getNumOperands() == op->getNumResults())
              for (auto [res, y] : llvm::zip(op->getResults(), r.front().back().getOperands()))
                if (mergeAliases(res, aliases.lookup(y)))
                  changed = true;
          }
        } else if (auto onnxOp = dyn_cast<source::OnnxOp>(op);
                   onnxOp && onnxOp.getDomain().empty() &&
                   (onnxOp.getKind() == "Loop" || onnxOp.getKind() == "Scan") &&
                   op->getNumRegions() == 1 && op->getRegion(0).hasOneBlock() &&
                   !op->getRegion(0).front().empty()) {
          bool isLoop = onnxOp.getKind() == "Loop";
          Block &body = op->getRegion(0).front();
          auto yields = body.back().getOperands();
          auto slots = op->getAttrOfType<DictionaryAttr>("tsp.slots").getAs<DenseI64ArrayAttr>("inputs");
          if (slots) {
            int64_t skip = isLoop ? 2 : (onnxOp.getSince() == 8 ? 1 : 0);
            int64_t scanIns = isLoop ? 0 : source::integerAttribute(onnxOp, "num_scan_inputs").value_or(0);
            int64_t carries = std::max<int64_t>(0, int64_t(slots.size()) - skip - scanIns);
            for (int64_t i = 0; i < carries && i < int64_t(op->getNumResults()); ++i) {
              int64_t srcIdx = slots[skip + i];
              size_t bodyArgIdx = size_t(i + (isLoop ? 2 : 0));
              size_t yieldIdx = size_t(i + (isLoop ? 1 : 0));
              if (srcIdx >= 0 && srcIdx < int64_t(op->getNumOperands())) {
                if (mergeAliases(op->getResult(i), aliases.lookup(op->getOperand(srcIdx))))
                  changed = true;
                if (bodyArgIdx < body.getNumArguments() &&
                    mergeAliases(body.getArgument(bodyArgIdx), aliases.lookup(op->getOperand(srcIdx))))
                  changed = true;
              }
              if (yieldIdx < yields.size()) {
                if (mergeAliases(op->getResult(i), aliases.lookup(yields[yieldIdx])))
                  changed = true;
                if (bodyArgIdx < body.getNumArguments() &&
                    mergeAliases(body.getArgument(bodyArgIdx), aliases.lookup(yields[yieldIdx])))
                  changed = true;
              }
            }
          }
        }
      }
      return changed;
    };

    while (propagatePass()) {}
    bool seededLocal = false;
    for (Operation *op : p.index.operations) {
      if (auto spec = op->getAttrOfType<DictionaryAttr>("tsp_source.effects")) {
        for (auto slot : spec.getAs<DenseI64ArrayAttr>("reads").asArrayRef()) {
          Value operand = op->getOperand(slot);
          if (aliases.lookup(operand).empty()) {
            aliases[operand].insert(cell(operand));
            active.insert(resource(cell(operand)));
            seededLocal = true;
          }
        }
        auto updates = spec.getAs<DenseI64ArrayAttr>("updates");
        for (int64_t i = 0; i < updates.size(); i += 2) {
          Value operand = op->getOperand(updates[i]);
          if (aliases.lookup(operand).empty()) {
            aliases[operand].insert(cell(operand));
            active.insert(resource(cell(operand)));
            seededLocal = true;
          }
        }
      }
      if (auto torch = dyn_cast<source::TorchOp>(op)) {
        auto updates = torch.getEffects().getAs<DenseI64ArrayAttr>("updates");
        for (int64_t i = 0; i < updates.size(); i += 2) {
          Value operand = op->getOperand(updates[i]);
          if (aliases.lookup(operand).empty()) {
            aliases[operand].insert(cell(operand));
            active.insert(resource(cell(operand)));
            seededLocal = true;
          }
        }
      }
    }
    if (seededLocal)
      while (propagatePass()) {}
    return success();
  }

  void sequence() {
    for (auto [node, op] : llvm::enumerate(p.index.operations)) {
      DenseMap<int64_t, int64_t> changed;
      auto record = [&](int64_t slot, int64_t id, bool update) {
        int64_t root = resource(id);
        if (!active.contains(root))
          return;
        int64_t before = versions.lookup(id), after = before;
        if (update) {
          int64_t to = id;
          if (auto it = successors.find(op); it != successors.end()) {
            if (auto sit = it->second.find({unsigned(slot), root}); sit != it->second.end())
              to = sit->second;
          }
          if (!changed.count(to))
            changed[to] = ++issued[root];
          after = changed.at(to);
        }
        p.facts.state.push_back({int64_t(node), slot, root, before, after});
      };
      for (auto [slot, operand] : llvm::enumerate(op->getOperands())) {
        auto mutation = functional.find(slot);
        if (isa<func::ReturnOp>(op) && op->getParentOp() == entry.getOperation() && mutation != functional.end()) {
          record(slot, mutation->second, true);
          continue;
        }
        Resources opSet = aliases.lookup(operand);
        SmallVector<int64_t, 4> ids(opSet.begin(), opSet.end());
        llvm::sort(ids);
        for (int64_t id : ids)
          record(slot, id, writes.lookup(op).contains(slot));
      }
      // Multiple operand aliases read the incoming version simultaneously.
      for (auto [cell, next] : changed)
        versions[cell] = next;
    }
  }
};
} // namespace

LogicalResult Propagation::effects(func::FuncOp entry) {
  // The communicator namespace belongs to the owning function. Order is
  // independent of SSA liveness, zero local counts and pure data edges.
  for (auto fn : module.getOps<func::FuncOp>()) {
    DenseMap<int64_t, int64_t> next;
    auto walk = fn.walk([&](source::CollectiveOp call) {
      auto protocol = call.getProtocol();
      int64_t comm = protocol.getAs<IntegerAttr>("communicator").getInt();
      int64_t &version = next[comm];
      if (protocol.getAs<IntegerAttr>("sequence").getInt() != version) {
        call.emitError("collective protocol differs from source request or communicator order");
        return WalkResult::interrupt();
      }
      facts.communicators.push_back({index.nodes.at(call), comm, version, version + 1});
      ++version;
      return WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return failure();
  }
  // The schema determinism flag also covers regions that may contain
  // nondeterministic children. Only the draw itself owns a stream.
  static constexpr StringLiteral draws[] = {"RandomUniform", "RandomUniformLike", "RandomNormal",
                                             "RandomNormalLike", "Bernoulli", "Multinomial", "Dropout"};
  for (auto [site, op] : llvm::enumerate(index.operations)) {
    auto call = dyn_cast<source::OnnxOp>(op);
    // rng_bit_generator has a complete SSA state operand and result. Only
    // stablehlo.rng uses the invocation's implicit streams.
    if ((call && call.getDomain().empty() && llvm::is_contained(draws, call.getKind())) ||
        op->getName().getStringRef() == "stablehlo.rng")
      facts.randomStreams.push_back(site);
  }
  StateGraph graph(*this, entry);
  if (failed(graph.discover()))
    return failure();
  graph.sequence();
  return success();
}
} // namespace tspc::ir
