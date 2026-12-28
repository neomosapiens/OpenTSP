// Reconstruct effects from executed operations, separate from the compiler's
// alias analysis, static access table and topological token numbering.
#include "Events.h"
#include "tspc/Kernel/KernelOps.h"

using namespace mlir;
namespace tspc::reference {
Events::Events(func::FuncOp fn, ArrayRef<Tensor> args) : entry(fn), original(args) {
  auto sig = fn->getAttrOfType<DictionaryAttr>("tsp.signature");
  auto ports = sig ? sig.getAs<ArrayAttr>("inputs") : ArrayAttr();
  if (!ports || ports.size() < args.size())
    throw Error("missing or malformed tsp.signature inputs");
  DenseMap<StringAttr, unsigned> names;
  for (auto [i, arg] : llvm::enumerate(args)) {
    auto port = cast<DictionaryAttr>(ports[i]);
    if (auto name = port.getAs<StringAttr>("name"))
      names[name] = i;
    if (port.getAs<StringAttr>("role") == "state")
      active.insert(i);
    if (arg.data)
      cells[arg.data] = {int64_t(i), 0};
  }
  if (auto outputs = fn->getAttrOfType<ArrayAttr>("tsp_source.outputs"))
    for (auto [i, attr] : llvm::enumerate(outputs)) {
      auto spec = cast<DictionaryAttr>(attr);
      auto kind = spec.getAs<StringAttr>("kind");
      if (kind != "user_input_mutation" && kind != "buffer_mutation")
        continue;
      auto name = spec.getAs<StringAttr>(kind == "buffer_mutation" ? "buffer_name" : "user_input_name");
      if (!names.count(name))
        throw Error("unbound functional mutation");
      mutations[i] = names.at(name);
      active.insert(names.at(name));
    }
}

Events::Reads Events::begin(Operation *op, const ir::GraphIndex &index, ArrayRef<Tensor> inputs) {
  Reads reads;
  if (!isa<kernel::ServingOp, kernel::IterateOp>(op) &&
      !(isa<func::ReturnOp>(op) && op->getParentOp() == entry.getOperation()))
    return reads;
  for (auto [slot, operand] : llvm::enumerate(inputs)) {
    bool commit = isa<func::ReturnOp>(op) && mutations.count(slot);
    auto &input = commit ? original[mutations.at(slot)] : operand;
    if (!input.data)
      continue;
    auto id = entry.getNumArguments() + index.ids.at(op->getOperand(slot));
    auto it = cells.try_emplace(input.data, Version{id, 0}).first;
    reads.push_back({unsigned(slot), it->second, input.encode(), commit});
  }
  return reads;
}

void Events::finish(Operation *op, int64_t node, Reads reads, ArrayRef<Tensor> inputs, ArrayRef<Tensor> outputs) {
  if (auto collective = dyn_cast<kernel::CollectiveOp>(op)) {
    auto commAttr = collective.getProtocol() ? collective.getProtocol().getAs<IntegerAttr>("communicator") : IntegerAttr();
    if (!commAttr)
      throw Error("missing or malformed communicator id");
    int64_t group = commAttr.getInt();
    auto seq = communicators[group]++;
    json::Array received, sent;
    for (auto &v : inputs)
      received.push_back(v.encode());
    for (auto &v : outputs)
      sent.push_back(v.encode());
    history.push_back({std::nullopt, json::Object{{"access", json::Array{node, group, seq, seq + 1}},
                                                 {"before", std::move(received)}, {"after", std::move(sent)}}});
    return;
  }
  for (auto &[slot, version, snapshot, commit] : reads) {
    auto root = version.root, next = version.number;
    auto *result = &inputs[slot];
    bool write = commit;
    if (auto composite = dyn_cast<kernel::ServingOp>(op)) {
      auto effects = composite.getEffects();
      auto readsAttr = effects ? effects.getAs<DenseI64ArrayAttr>("reads") : DenseI64ArrayAttr();
      auto updatesAttr = effects ? effects.getAs<DenseI64ArrayAttr>("updates") : DenseI64ArrayAttr();
      if (!readsAttr || !updatesAttr || updatesAttr.size() % 2 != 0)
        throw Error("missing or malformed serving effects");
      if (llvm::is_contained(readsAttr.asArrayRef(), slot))
        active.insert(root);
      auto updates = updatesAttr;
      for (int64_t i = 0; i < updates.size(); i += 2)
        if (updates[i] == slot) {
          result = &outputs[updates[i + 1]];
          write = true;
        }
    } else if (auto call = dyn_cast<kernel::IterateOp>(op)) {
      auto updates = call.getEffects() ? call.getEffects().getAs<DenseI64ArrayAttr>("updates") : DenseI64ArrayAttr();
      if (!updates || updates.size() % 2 != 0)
        throw Error("missing or malformed iterate effects");
      for (int64_t i = 0; i < updates.size(); i += 2)
        if (updates[i] == slot) {
          if (outputs[updates[i + 1]].data != inputs[slot].data)
            throw Error("in-place operation did not update the original storage");
          write = true;
        }
    }
    if (write) {
      active.insert(root);
      next = ++issued[root];
      cells[result->data] = {root, next};
    }
    history.push_back({root, json::Object{{"access", json::Array{node, slot, root, version.number, next}},
                                         {"before", json::Array{std::move(snapshot)}},
                                         {"after", json::Array{result->encode()}}}});
  }
}

json::Array Events::take() {
  json::Array result;
  for (auto &event : history)
    if (!event.resource || active.count(*event.resource))
      result.push_back(std::move(event.record));
  return result;
}
} // namespace tspc::reference
