#include "DeviceBlock.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceBlock::statePlan(ModuleOp module, int64_t count) {
  auto descriptor = module->getAttrOfType<DictionaryAttr>("tsp.lowering");
  if (!descriptor)
    return success();
  auto contract = descriptor.getAs<DictionaryAttr>("contract");
  auto records = contract.getAs<ArrayAttr>("state_accesses");
  if (!records)
    return success();
  auto transform = module->getAttrOfType<DictionaryAttr>("tsp.transform");
  auto map = transform ? transform.getAs<DenseI64ArrayAttr>("nodes") : DenseI64ArrayAttr();
  for (auto attr : records) {
    auto row = cast<DenseI64ArrayAttr>(attr);
    auto node = map ? map[row[0]] : row[0];
    auto *op = index.operations[node];
    if (row[1] < 0 || row[1] >= op->getNumOperands())
      return op->emitOpError("invalid state access binding");
    // Intermediate resources are numbered after all entry arguments
    // by their original SSA identity. An allocating reshape owns a new
    // cell, even when its input traverses non-contiguous storage.
    if (row[2] >= count) {
      int64_t old = row[2] - count;
      auto values = transform ? transform.getAs<DenseI64ArrayAttr>("values") : DenseI64ArrayAttr();
      if (old < 0 || (values && old >= int64_t(values.size())))
        return op->emitOpError("invalid local storage generation");
      int64_t id = values ? values[old] : old;
      if (id < 0 || id >= int64_t(index.values.size()))
        return op->emitOpError("invalid local storage location");
      newStorage.insert(index.values[id]);
    }
    accesses[op].push_back({row[1], row[2], row[3], row[4]});
  }
  return success();
}

// A read names the particular storage generation, even if the SSA
// operand denotes the original argument or a differently shaped view.
LogicalResult DeviceBlock::readState(Operation *op, DeviceResults &inputs) {
  for (const auto &row : accesses.lookup(op)) {
    if (!row.before || (isa<func::ReturnOp>(op) && row.before != row.after))
      continue;
    auto it = versions.find({row.resource, row.before});
    if (it == versions.end())
      return op->emitOpError("unavailable device state generation");
    auto &dest = inputs[row.slot];
    const auto &source = it->second;
    if (dest.capacity != source.capacity ||
        getElementTypeOrSelf(dest.logical) != getElementTypeOrSelf(source.logical))
      return op->emitOpError("nonlinear device state view");
    if (!dest.dynamicPerm.empty())
      remapDynamic(op->getLoc(), source, dest, dest.dynamicPerm, /*invert=*/false);
    else
      remap(op->getLoc(), source, dest, dest.storage);
    dest.integers = {};
  }
  return success();
}

LogicalResult DeviceBlock::writeState(Operation *op, ArrayRef<DeviceTensor> inputs,
                                       MutableArrayRef<DeviceTensor> outputs) {
  for (const auto &row : accesses.lookup(op)) {
    if (row.after == row.before)
      continue;
    const DeviceTensor *value = nullptr;
    if (isa<func::ReturnOp>(op)) {
      value = &inputs[row.slot];
    } else if (auto effects = op->getAttrOfType<DictionaryAttr>("effects")) {
      auto updates = effects.getAs<DenseI64ArrayAttr>("updates");
      for (int64_t i = 0; updates && i < int64_t(updates.size()); i += 2)
        if (updates[i] == row.slot) {
          auto &output = outputs[updates[i + 1]];
          if (isa<kernel::IterateOp>(op)) {
            output.storage = inputs[row.slot].storage;
            output.dynamicPerm = inputs[row.slot].dynamicPerm;
          }
          value = &output;
        }
    }
    if (!value || controlDepth > 0)
      return op->emitOpError("unresolved physical state write");
    auto &written = versions[{row.resource, row.after}];
    written = *value;
    if (!value->storage.empty() && !isa<func::ReturnOp>(op)) {
      SmallVector<int64_t> inverse(value->capacity, -1);
      if (int64_t(value->storage.size()) != value->capacity)
        return op->emitOpError("incomplete writable view");
      for (auto [i, address] : llvm::enumerate(value->storage)) {
        if (address < 0 || address >= value->capacity || inverse[address] != -1)
          return op->emitOpError("overlapping writable view");
        inverse[address] = i;
      }
      remap(op->getLoc(), *value, written, inverse);
    } else if (!value->dynamicPerm.empty() && !isa<func::ReturnOp>(op)) {
      if (value->dimensions.size() != value->dynamicPerm.size())
        return op->emitOpError("incomplete dynamic writable view");
      remapDynamic(op->getLoc(), *value, written, value->dynamicPerm, /*invert=*/true);
    }
    written.storage.clear();
    written.dynamicPerm.clear();
    // A functional update may fork from a prior value. Its distinct
    // successor is returned to users and never mutates the input.
    if (!isa<kernel::ServingOp>(op)) {
      latest[row.resource] = row.after;
      latestWriteChip[row.resource] = activeChip;
    }
  }
  return success();
}

FailureOr<SmallVector<Attribute>> DeviceBlock::commit(Location loc, ArrayRef<DeviceTensor> args,
                                                      Value status) {
  SmallVector<Attribute> state;
  if (stateResourceChip.empty()) {
    SmallVector<Value> pairs;
    Value ok;
    if (!latest.empty() && status) {
      // Only lane zero is the complete reduction of the error vector.
      auto all = device.moves.take(loc, {status}, SmallVector<int64_t>(lanes, 0));
      DeviceWords words(b, loc, lanes);
      ok = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, all, words.constant(0));
    }
    for (auto [resource, version] : latest) {
      if (resource >= int64_t(args.size()))
        continue; // Intermediate storage has no external lifetime.
      const auto &old = args[resource];
      const auto &next = versions.at({resource, version});
      if (old.capacity != next.capacity || getElementTypeOrSelf(old.logical) != getElementTypeOrSelf(next.logical))
        return emitError(loc, "state write changes the allocated tensor");
      state.push_back(b.getDenseI64ArrayAttr({resource, version}));
      auto append = [&](Value dest, Value data) {
        pairs.push_back(dest);
        pairs.push_back(ok ? Value(arith::SelectOp::create(b, loc, ok, data, dest)) : data);
      };
      for (size_t i = 0; i < old.low.size(); ++i) {
        append(old.low[i], next.low[i]);
        if (!old.high.empty())
          append(old.high[i], next.high[i]);
      }
    }
    if (!pairs.empty())
      tile::CommitOp::create(b, loc, pairs);
    return state;
  }

  std::map<int64_t, SmallVector<std::pair<int64_t, int64_t>>> byChip;
  for (auto [resource, version] : latest) {
    if (resource >= int64_t(args.size()))
      continue;
    int64_t ownerChip = latestWriteChip.count(resource)
                            ? latestWriteChip[resource]
                            : (resource < int64_t(stateResourceChip.size()) ? stateResourceChip[resource] : 0);
    byChip[ownerChip].push_back({resource, version});
  }
  for (const auto &[ownerChip, entries] : byChip) {
    if (setActiveChip)
      setActiveChip(ownerChip, /*pinned=*/false);
    SmallVector<Value> pairs;
    Value ok;
    if (status) {
      auto all = device.moves.take(loc, {status}, SmallVector<int64_t>(lanes, 0));
      DeviceWords words(b, loc, lanes);
      ok = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, all, words.constant(0));
    }
    for (auto [resource, version] : entries) {
      const auto &old = args[resource];
      const auto &next = versions.at({resource, version});
      if (old.capacity != next.capacity || getElementTypeOrSelf(old.logical) != getElementTypeOrSelf(next.logical))
        return emitError(loc, "state write changes the allocated tensor");
      state.push_back(b.getDenseI64ArrayAttr({resource, version}));
      auto append = [&](Value dest, Value data) {
        pairs.push_back(dest);
        pairs.push_back(ok ? Value(arith::SelectOp::create(b, loc, ok, data, dest)) : data);
      };
      for (size_t i = 0; i < old.low.size(); ++i) {
        append(old.low[i], next.low[i]);
        if (!old.high.empty())
          append(old.high[i], next.high[i]);
      }
    }
    if (!pairs.empty())
      tile::CommitOp::create(b, loc, pairs);
  }
  return state;
}
} // namespace tspc::ir
