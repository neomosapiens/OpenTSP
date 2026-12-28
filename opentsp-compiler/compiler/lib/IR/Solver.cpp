// SSA transfer plus non-local dimension equalities. An axis goes from
// unknown to a single extent and every equality class is resolved at most
// once. Value payloads flow on SSA edges, never around a synthetic loop
// backedge. The body domain remains the invariant for every iteration.
#include "SemanticAnalysis.h"
#include "llvm/ADT/DenseSet.h"
#include <deque>

using namespace mlir;
namespace tspc::ir {
namespace {
bool changed(const ValueFacts &a, const ValueFacts &b) {
  if (a.shape != b.shape || a.constant != b.constant || a.members != b.members || bool(a.integers) != bool(b.integers))
    return true;
  return a.integers && (a.integers->min != b.integers->min || a.integers->max != b.integers->max);
}

struct Records {
  SmallVector<Attribute, 1> guards, decisions;
};
} // namespace

LogicalResult Propagation::solve(const ShapeFacts &declared) {
  DenseMap<int64_t, SmallVector<const Dimension *, 2>> axes, classes;
  for (const auto &dim : declared.dimensions) {
    axes[dim.value].push_back(&dim);
    classes[dim.representative].push_back(&dim);
  }

  std::deque<Operation *> queue;
  DenseSet<Operation *> pending;
  auto enqueue = [&](Operation *op) {
    if (op && index.nodes.count(op) && pending.insert(op).second)
      queue.push_back(op);
  };
  // A container stores SSA IDs. Refining an element keeps that ID list
  // unchanged. Also invalidate indirect readers, including through nested
  // containers and aliases returned by a function. Membership only grows
  // more precise, so an obsolete edge can at most cause a redundant visit.
  DenseMap<Value, SmallVector<Value, 2>> containers;
  auto notify = [&](Value value) {
    SmallVector<Value, 4> work{value};
    llvm::SmallDenseSet<Value, 4> seen;
    while (!work.empty()) {
      auto v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      for (auto *user : v.getUsers()) {
        enqueue(user);
        if (user->hasTrait<OpTrait::IsTerminator>())
          enqueue(user->getParentOp());
      }
      auto it = containers.find(v);
      if (it != containers.end())
        llvm::append_range(work, it->second);
    }
  };
  SmallVector<Operation *> order;
  module.walk<WalkOrder::PostOrder>([&](Operation *op) {
    if (index.nodes.count(op)) {
      order.push_back(op);
      enqueue(op);
    }
  });

  // Re-evaluation replaces a node's tentative obligations, including any
  // guards discharged by a later use. Emit in lexical postorder.
  std::vector<Records> records(index.operations.size());
  const size_t assumed = facts.guards.size();
  DenseSet<int64_t> resolved;
  while (!queue.empty()) {
    auto *op = queue.front();
    queue.pop_front();
    pending.erase(op);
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
    auto &record = records[index.nodes.at(op)];
    record.guards.assign(facts.guards.begin() + assumed, facts.guards.end());
    facts.guards.resize(assumed);
    record.decisions.assign(facts.decisions.begin(), facts.decisions.end());
    facts.decisions.clear();

    for (auto [v, old] : llvm::zip(tracked, prior)) {
      auto &current = at(v);
      if (!changed(current, old))
        continue;
      if (current.members && current.members != old.members) {
        llvm::SmallDenseSet<int64_t, 4> unique;
        for (auto id : *current.members)
          if (unique.insert(id).second)
            containers[index.values[id]].push_back(v);
      }
      notify(v);
      if (!current.shape || current.shape == old.shape)
        continue;
      auto where = axes.find(index.ids.at(v));
      if (where == axes.end())
        continue;
      for (auto *d : where->second) {
        int64_t n = (*current.shape)[d->axis];
        if (n < 0 || !resolved.insert(d->representative).second)
          continue;
        if (n < d->min || n > d->max || n % d->multiple)
          return op->emitError("derived extent outside bounds at value ") << d->value << " axis " << d->axis;
        for (auto *peer : classes.at(d->representative)) {
          Value other = index.values[peer->value];
          int64_t &bound = (*at(other).shape)[peer->axis];
          if (bound == n)
            continue;
          if (bound >= 0)
            return op->emitError("symbol contradicts semantic transfer between value ")
                   << d->value << " axis " << d->axis << " and value " << peer->value << " axis " << peer->axis;
          bound = n;
          enqueue(other.getDefiningOp());
          notify(other);
        }
      }
    }
  }
  for (auto *op : order) {
    auto &record = records[index.nodes.at(op)];
    llvm::append_range(facts.guards, record.guards);
    llvm::append_range(facts.decisions, record.decisions);
  }
  return success();
}
} // namespace tspc::ir
