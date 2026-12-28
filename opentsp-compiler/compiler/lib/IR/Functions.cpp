// One generic function may be called on different runtime shapes. Scope
// temporary argument, result and guard facts to this application. Only the
// specialized public results can refine facts in the caller.
#include "SemanticAnalysis.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include <deque>

using namespace mlir;
namespace tspc::ir {
namespace {
bool factsChanged(const ValueFacts &a, const ValueFacts &b) {
  if (a.shape != b.shape || a.constant != b.constant || a.members != b.members || bool(a.integers) != bool(b.integers))
    return true;
  return a.integers && (a.integers->min != b.integers->min || a.integers->max != b.integers->max);
}
} // namespace

LogicalResult Propagation::instance(func::CallOp call) {
  auto fn = module.lookupSymbol<func::FuncOp>(call.getCallee());
  if (!fn || fn.isExternal() || !fn.getBody().hasOneBlock()) {
    guard(call, "call-contract");
    return success();
  }
  if (!active.insert(fn).second)
    return call.emitError("recursive semantic function");

  llvm::DenseSet<Value> savedSet;
  SmallVector<std::pair<Value, ValueFacts>, 8> saved;
  auto save = [&](Value v) {
    if (savedSet.insert(v).second)
      saved.emplace_back(v, at(v));
  };
  fn.getBody().walk([&](Block *blk) {
    for (Value arg : blk->getArguments())
      save(arg);
  });
  fn.getBody().walk([&](Operation *op) {
    for (Value res : op->getResults())
      save(res);
  });

  size_t guards = facts.guards.size(), decisions = facts.decisions.size();
  llvm::scope_exit restore([&]() {
    for (auto &pair : saved)
      at(pair.first) = std::move(pair.second);
    active.erase(fn);
    facts.guards.resize(guards);
    facts.decisions.resize(decisions);
  });
  for (auto [arg, actual] : llvm::zip(fn.getArguments(), call.getOperands())) {
    if (failed(copyFacts(arg, at(actual))))
      return failure();
  }

  std::deque<Operation *> work;
  DenseSet<Operation *> inWork, owned;
  fn.getBody().walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (index.nodes.count(op)) {
      owned.insert(op);
      inWork.insert(op);
      work.push_back(op);
    }
  });
  auto enqueue = [&](Operation *op) {
    if (op && owned.contains(op) && inWork.insert(op).second)
      work.push_back(op);
  };
  size_t steps = 0, limit = std::max<size_t>(64, owned.size() * 32);
  while (!work.empty()) {
    if (++steps > limit)
      return call.emitError("function specialization failed to converge");
    Operation *op = work.front();
    work.pop_front();
    inWork.erase(op);
    SmallVector<Value, 4> tracked(op->getResults().begin(), op->getResults().end());
    for (Region &region : op->getRegions())
      if (region.hasOneBlock())
        llvm::append_range(tracked, region.front().getArguments());
    SmallVector<ValueFacts, 4> prior;
    for (Value v : tracked)
      prior.push_back(at(v));
    if (failed(transfer(op)))
      return failure();
    if (auto call = dyn_cast<source::OnnxOp>(op))
      vectorFacts(call);
    for (auto [v, old] : llvm::zip(tracked, prior)) {
      if (!factsChanged(at(v), old))
        continue;
      for (Operation *user : v.getUsers()) {
        enqueue(user);
        if (user->hasTrait<OpTrait::IsTerminator>())
          enqueue(user->getParentOp());
      }
    }
  }
  for (auto [v, source] : llvm::zip(call.getResults(), fn.front().back().getOperands())) {
    if (failed(copyFacts(v, at(source))))
      return failure();
    // Mapping to a callee-local definition is valid only inside this
    // invocation. Retain any unambiguous references to caller values.
    auto &members = at(v).members;
    if (!members)
      continue;
    bool local = false;
    for (auto &id : *members) {
      Value member = index.values[id];
      if (auto arg = dyn_cast<BlockArgument>(member); arg && arg.getOwner() == &fn.front())
        id = index.ids.at(call.getOperand(arg.getArgNumber()));
      else if (fn->isAncestor(member.getParentRegion()->getParentOp()) ||
               member.getParentRegion()->getParentOp() == fn.getOperation())
        local = true;
    }
    if (local)
      members.reset();
  }
  return success();
}
} // namespace tspc::ir
