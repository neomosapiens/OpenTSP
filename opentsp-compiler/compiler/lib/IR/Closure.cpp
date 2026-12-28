// Compile-time expansion edges are acyclic. Runtime backedges belong to
// region semantics and never trigger another expansion of the same body.
#include "tspc/IR/Legalization.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::ir {
namespace {
ArrayAttr alternatives(Builder &b, Operation *op, ArrayRef<std::string> guards) {
  SmallVector<Attribute> alts;
  StringRef kind = op->getName().getStringRef();
  if (isa<kernel::BranchOp>(op)) {
    llvm::append_range(alts, ArrayRef<Attribute>{b.getStringAttr("false"), b.getStringAttr("true")});
  } else if (kind == "stablehlo.if" || kind == "scf.if") {
    llvm::append_range(alts, ArrayRef<Attribute>{b.getStringAttr("true"), b.getStringAttr("false")});
  } else {
    auto program = op->getAttrOfType<DictionaryAttr>("program");
    auto target = program ? program.getAs<StringAttr>("operator") : StringAttr();
    if (target && target == "torch.ops.higher_order.cond") {
      llvm::append_range(alts, ArrayRef<Attribute>{b.getStringAttr("true"), b.getStringAttr("false")});
    } else if (isa<kernel::LoopOp>(op) || kind == "stablehlo.while" ||
               (target && target == "torch.ops.higher_order.while_loop")) {
      llvm::append_range(alts, ArrayRef<Attribute>{b.getStringAttr("stop"), b.getStringAttr("continue")});
    } else if (isa<kernel::ScanOp, kernel::SequenceMapOp>(op)) {
      llvm::append_range(alts, ArrayRef<Attribute>{b.getStringAttr("exhausted"), b.getStringAttr("next")});
    } else if (kind == "stablehlo.case") {
      for (unsigned i = 1; i < op->getNumRegions(); ++i)
        alts.push_back(b.getStringAttr(std::to_string(i - 1)));
      alts.push_back(b.getStringAttr("otherwise"));
    } else {
      alts.push_back(b.getStringAttr("always"));
    }
  }
  bool isBranchPartition = alts.size() == 2 &&
      (cast<StringAttr>(alts[0]).getValue() == "false" || cast<StringAttr>(alts[0]).getValue() == "true");
  SmallVector<StringRef> activeGuards;
  for (const auto &rule : guards) {
    if (isBranchPartition && rule == "select-branch")
      continue;
    activeGuards.push_back(rule);
  }
  if (!activeGuards.empty()) {
    if (alts.size() == 1 && cast<StringAttr>(alts[0]).getValue() == "always")
      alts.clear();
    for (StringRef rule : activeGuards) {
      alts.push_back(b.getStringAttr("guard:" + rule.str()));
      // PyTorch copies a reshape whose strides cannot be expressed. Every other rule is a precondition.
      alts.push_back(b.getStringAttr((rule == "reshape-storage" ? "complement:copy-" : "complement:trap-") + rule.str()));
    }
  }
  return b.getArrayAttr(alts);
}

} // namespace

FailureOr<ArrayAttr> leafSignatures(Builder &b, Operation *op) {
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  auto steps = program ? program.getAs<ArrayAttr>("steps") : ArrayAttr();
  if (!steps)
    return b.getArrayAttr({});
  SmallVector<Attribute> records;
  SmallVector<Type> values;
  for (auto type : op->getOperandTypes())
    values.push_back(isa<kernel::MapOp>(op) ? getElementTypeOrSelf(type) : type);
  for (auto item : steps) {
    auto row = dyn_cast<DictionaryAttr>(item);
    auto refs = row ? row.getAs<DenseI64ArrayAttr>("args") : DenseI64ArrayAttr();
    auto name = row ? row.getAs<StringAttr>("opcode") : StringAttr();
    if (!refs || !name)
      return op->emitError("incomplete structured closure step");
    SmallVector<Type> inputs, outputs;
    for (int64_t ref : refs.asArrayRef()) {
      if (ref < 0 || size_t(ref) >= values.size())
        return op->emitError("cyclic structured closure step");
      inputs.push_back(values[ref]);
    }
    if (TypeAttr result = row.getAs<TypeAttr>("type")) {
      outputs.push_back(result.getValue());
    } else if (auto results = row.getAs<ArrayAttr>("types")) {
      for (auto attr : results) {
        auto type = dyn_cast<TypeAttr>(attr);
        if (!type)
          return op->emitError("untyped structured closure leaf");
        outputs.push_back(type.getValue());
      }
    } else {
      return op->emitError("missing structured closure result types");
    }
    records.push_back(b.getDictionaryAttr({
        b.getNamedAttr("arguments", refs),
        b.getNamedAttr("leaf", name),
        b.getNamedAttr("signature", TypeAttr::get(b.getFunctionType(inputs, outputs)))}));
    llvm::append_range(values, outputs);
  }
  return b.getArrayAttr(records);
}

FailureOr<ArrayAttr> closure(ModuleOp module, const GraphIndex &index, DictionaryAttr contract) {
  llvm::DenseMap<int64_t, SmallVector<std::string, 2>> nodeGuards;
  if (contract) {
    if (auto guards = contract.getAs<ArrayAttr>("guards")) {
      for (Attribute attr : guards) {
        auto g = dyn_cast<DictionaryAttr>(attr);
        auto node = g ? g.getAs<IntegerAttr>("node") : IntegerAttr();
        auto rule = g ? g.getAs<StringAttr>("rule") : StringAttr();
        if (!node || !rule || rule.empty())
          continue;
        auto &vec = nodeGuards[node.getInt()];
        std::string r = rule.getValue().str();
        if (!llvm::is_contained(vec, r))
          vec.push_back(std::move(r));
      }
    }
  }
  // Compute heights bottom-up. A shared function is visited once per
  // specialization, and every call refers to its actual typed definition.
  const size_t n = index.operations.size();
  SmallVector<SmallVector<int64_t, 2>> children(n), parents(n);
  SmallVector<int64_t> pending(n), ranks(n), ready;
  for (auto [id, op] : llvm::enumerate(index.operations)) {
    auto include = [&](Operation *owner) {
      for (auto &region : owner->getRegions())
        for (auto &block : region)
          for (Operation &child : block) {
            int64_t member = index.nodes.at(&child);
            children[id].push_back(member);
            parents[member].push_back(id);
          }
    };
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (!callee || callee.isExternal())
        return call.emitError("unresolved structured closure member");
      include(callee);
    } else {
      include(op);
    }
    if (!(pending[id] = children[id].size()))
      ready.push_back(id);
  }
  Builder builder(module);
  SmallVector<Attribute> result(n);
  size_t done = 0;
  while (!ready.empty()) {
    auto id = ready.pop_back_val();
    auto *op = index.operations[id];
    auto body = leafSignatures(builder, op);
    if (failed(body))
      return failure();
    if (!body->empty())
      ranks[id] = std::max<int64_t>(ranks[id], 1);
    result[id] = builder.getDictionaryAttr({
        builder.getNamedAttr("alternatives", alternatives(builder, op, nodeGuards.lookup(id))),
        builder.getNamedAttr("coverage", builder.getStringAttr("total")),
        builder.getNamedAttr("expansion_rank", builder.getI64IntegerAttr(ranks[id])),
        builder.getNamedAttr("leaves", *body),
        builder.getNamedAttr("members", builder.getDenseI64ArrayAttr(children[id]))});
    ++done;
    for (int64_t owner : parents[id]) {
      ranks[owner] = std::max(ranks[owner], ranks[id] + 1);
      if (!--pending[owner])
        ready.push_back(owner);
    }
  }
  if (done != n)
    return module.emitError("cyclic structured closure through a local function");
  return builder.getArrayAttr(result);
}
} // namespace tspc::ir
