// Use the logical grid for synchronization. Each live body invocation
// must go through the same IR evaluator as a local reduction.
#include "StableRegions.h"
#include "stablehlo/dialect/ReplicaGroupUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/reference/Process.h"
#include "stablehlo/reference/ProcessGrid.h"
#include "stablehlo/reference/Value.h"

using namespace mlir;
namespace tspc::reference {
namespace {
SmallVector<SmallVector<uint32_t>> groups(Operation &op) {
  auto attr = op.getAttr("replica_groups");
  SmallVector<SmallVector<uint32_t>> result;
  if (auto dense = dyn_cast_or_null<DenseIntElementsAttr>(attr)) {
    auto shape = dense.getShapedType().getShape();
    result.resize(shape[0]);
    for (auto [i, id] : llvm::enumerate(dense.getValues<int64_t>()))
      if (id != -1) result[i / shape[1]].push_back(id);
    return result;
  }
  auto axes = dyn_cast_or_null<stablehlo::ReplicaGroupMeshAxesAttr>(attr);
  if (!axes) throw Error("missing group description");
  auto mesh = axes.getMesh();
  if (auto name = dyn_cast<SymbolRefAttr>(mesh)) {
    auto *symbol = SymbolTable::lookupNearestSymbolFrom(&op, name);
    if (!symbol) throw Error("missing process mesh");
    mesh = symbol->getAttr("mesh");
    if (!mesh) mesh = symbol->getAttr("stablehlo.mesh");
  }
  if (!mesh) throw Error("missing mesh attribute");
  auto flat = stablehlo::flattenReplicaGroupMeshAxes(mesh, axes.getAxes(), op.getLoc());
  if (failed(flat)) throw Error("invalid mesh groups");
  for (auto &row : *flat) result.emplace_back(row.begin(), row.end());
  return result;
}

Tensor partition(const Tensor &full, int64_t dim, int64_t width, int64_t rank) {
  auto shape = full.shape;
  if (shape[dim] % width) throw Error("fractional scatter slice");
  shape[dim] /= width;
  Tensor result(full.element, shape);
  for (int64_t k = 0; k < result.count(); ++k) {
    auto position = positions(shape, k);
    position[dim] += rank * shape[dim];
    result.copyFrom(k, full, offset(full.shape, position), 1);
  }
  return result;
}
} // namespace

Results stableFold(Operation &op, Args inputs, stablehlo::Process &process, HloBody invoke) {
  auto channel = op.getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle");
  auto id = channel ? channel.getHandle() : 0;
  auto ids = groups(op);
  auto membership = op.hasAttr("use_global_device_ids") ? process.flattenedIds(ids)
                    : id > 0 ? process.crossReplicaAndPartition(ids)
                             : process.crossReplica(ids);
  auto group = membership.findGroup(process.getId());
  auto root = dyn_cast<stablehlo::CollectiveReduceOp>(op);
  auto scatter = dyn_cast<stablehlo::ReduceScatterOp>(op);
  bool runtimeRoot = root && root.getHasDynamicRoot();
  Args data = inputs.drop_back(runtimeRoot ? 1 : 0);
  if (!group) {
    if (!root) throw Error("process has no group");
    Results zeros;
    for (const auto &input : data) zeros.emplace_back(input.element, input.shape);
    return zeros;
  }
  auto self = llvm::find(*group, process.getId()) - group->begin();
  SmallVector<stablehlo::Tensor> sent;
  for (const auto &input : data) sent.push_back(pack(input).getTensor());
  auto received = process.rendezvous(*group, id, sent).getSortedTensors();
  if (received.size() != group->size()) throw Error("incomplete reduction");
  Results outputs;
  for (auto [i, input] : llvm::enumerate(data)) {
    Tensor output(input.element, input.shape);
    int64_t target = runtimeRoot ? int64_t(number(inputs.back(), i)) : 0;
    if (target < 0 || size_t(target) >= group->size()) throw Error("invalid collective root");
    if (!root || self == target) {
      for (int64_t k = 0; k < output.count(); ++k) {
        Tensor accumulator;
        for (const auto &participant : received) {
          if (participant.size() != data.size() || participant[i].getType() != sent[i].getType())
            throw Error("inconsistent reduction signature");
          Tensor next(input.element, {});
          size_t bytes = next.width();
          std::memcpy(next.data->data(), participant[i].getData() + k * bytes, bytes);
          if (!accumulator.element) {
            accumulator = std::move(next);
          } else {
            auto pair = invoke(0, {accumulator, next});
            if (pair.size() != 1 || !pair.front().shape.empty()) throw Error("invalid reduction body");
            accumulator = std::move(pair.front());
          }
        }
        output.copyFrom(k, accumulator, 0, 1);
      }
    }
    if (scatter)
      output = partition(output, scatter.getScatterDimension(), group->size(), self);
    outputs.push_back(std::move(output));
  }
  return outputs;
}
} // namespace tspc::reference
