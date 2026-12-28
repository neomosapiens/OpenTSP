#include "DeviceBounds.h"
#include "DeviceShape.h"
#include "tspc/Kernel/KernelOps.h"
#include <array>
#include <limits>

using namespace mlir;
namespace tspc::ir {
StringRef singleStep(Operation *op) {
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  auto steps = program ? program.getAs<ArrayAttr>("steps") : ArrayAttr();
  if (!steps || steps.size() != 1)
    return {};
  auto step = dyn_cast<DictionaryAttr>(steps[0]);
  auto code = step ? step.getAs<StringAttr>("opcode") : StringAttr();
  return code ? code.getValue() : StringRef();
}

FailureOr<SmallVector<DeviceShape>> deviceShapes(ModuleOp source, const GraphIndex &index) {
  SmallVector<Type> types;
  SmallVector<DenseI64ArrayAttr> integers(index.values.size());
  for (Value v : index.values)
    types.push_back(v.getType());
  if (auto lowering = source->getAttrOfType<DictionaryAttr>("tsp.lowering")) {
    auto contract = lowering.getAs<DictionaryAttr>("contract");
    auto transform = source->getAttrOfType<DictionaryAttr>("tsp.transform");
    auto map = transform ? transform.getAs<DenseI64ArrayAttr>("values") : DenseI64ArrayAttr();
    for (auto attr : contract.getAs<ArrayAttr>("integer_values")) {
      auto row = cast<DenseI64ArrayAttr>(attr);
      if (!row.size() || row[0] < 0 || (map && row[0] >= map.size()))
        return source.emitError("invalid invocation metadata identity");
      int64_t id = map ? map[row[0]] : row[0];
      if (id < 0 || id >= int64_t(integers.size()))
        return source.emitError("invocation metadata without a destination");
      if (integers[id] && integers[id].asArrayRef().drop_front() != row.asArrayRef().drop_front())
        return source.emitError("merged metadata values disagree");
      integers[id] = row;
    }
    for (auto attr : contract.getAs<ArrayAttr>("shapes")) {
      auto record = cast<DenseI64ArrayAttr>(attr).asArrayRef();
      int64_t old = record.front();
      if (old < 0 || (map && old >= int64_t(map.size())))
        return source.emitError("unresolved invocation axis identity");
      int64_t id = map ? map[old] : old;
      if (id < 0 || id >= int64_t(types.size()))
        return source.emitError("invocation axis without a destination");
      auto original = dyn_cast<TensorType>(types[id]);
      if (!original)
        continue;
      if (original.hasRank() && original.getRank() != int64_t(record.size() - 1))
        return source.emitError("invocation changed a declared rank");
      SmallVector<int64_t> shape;
      for (auto [axis, originalExtent] : llvm::enumerate(record.drop_front())) {
        int64_t extent = originalExtent;
        if (original.hasRank() && !original.isDynamicDim(axis)) {
          if (extent >= 0 && extent != original.getDimSize(axis))
            return source.emitError("invocation changed a static axis");
          extent = original.getDimSize(axis);
        }
        shape.push_back(extent < 0 ? ShapedType::kDynamic : extent);
      }
      types[id] = RankedTensorType::get(shape, original.getElementType());
    }
  }
  inferLoopMaps(source, index, types, integers);
  SmallVector<bool> unreachable(index.values.size(), false);
  SmallVector<bool> checkGuard(index.values.size(), false);
  resolveGuardedShapes(source, index, types, integers, unreachable, checkGuard);
  DenseMap<std::pair<int64_t, int64_t>, int64_t> maxDim;
  if (auto facts = source->getAttrOfType<DictionaryAttr>("tsp.facts")) {
    if (auto dims = facts.getAs<ArrayAttr>("dimensions")) {
      for (auto attr : dims) {
        auto row = cast<DenseI64ArrayAttr>(attr).asArrayRef();
        if (row.size() == 6 && row[4] < std::numeric_limits<int64_t>::max())
          maxDim[{row[0], row[1]}] = row[4];
      }
    }
  }
  SmallVector<DeviceShape> plan;
  for (auto [id, type] : llvm::enumerate(types)) {
    if (unreachable[id]) {
      plan.push_back({type, 0, integers[id], -1, true, false});
      continue;
    }
    int64_t size = isa<NoneType, TupleType>(type) ? 0 : 1;
    if (auto tensor = dyn_cast<TensorType>(type)) {
      if (!tensor.hasRank()) {
        size = -1;
      } else if (!tensor.hasStaticShape()) {
        bool bounded = true;
        int64_t upper = llvm::is_contained(tensor.getShape(), 0) ? 0 : 1;
        for (int64_t axis = 0; axis < tensor.getRank(); ++axis) {
          int64_t dim = tensor.getDimSize(axis);
          if (ShapedType::isDynamic(dim)) {
            auto it = maxDim.find({int64_t(id), axis});
            if (it == maxDim.end()) {
              bounded = false;
              break;
            }
            dim = it->second;
          }
          if (dim && upper > std::numeric_limits<int64_t>::max() / dim)
            return source.emitError("tile extent overflow");
          upper *= dim;
        }
        size = bounded ? upper : -1;
      } else {
        if (llvm::is_contained(tensor.getShape(), 0))
          size = 0;
        for (int64_t dim : tensor.getShape()) {
          if (dim && size > std::numeric_limits<int64_t>::max() / dim)
            return source.emitError("tile extent overflow");
          size *= dim;
        }
      }
    } else if (auto vec = dyn_cast<VectorType>(type)) {
      size = vec.getNumElements();
    }
    if (integers[id] && size >= 0 && integers[id].size() - 1 != size)
      return source.emitError("invocation metadata size mismatch at value ") << id;
    plan.push_back({type, size, integers[id], -1, false, checkGuard[id]});
  }
  boundMapProducers(index, plan);
  return plan;
}
} // namespace tspc::ir
