#include "tspc/Sched/MemoryAccess.h"
#include "tspc/Tile/TileOps.h"
#include "llvm/ADT/STLExtras.h"
#include <map>
#include <vector>

using namespace mlir;
namespace tt = tspc::tile;
namespace tspc::sched {
bool MemoryAccess::mayAlias(const MemoryAccess &other) const {
  if (symbol != other.symbol || (__int128)col + lanes <= other.col || (__int128)other.col + other.lanes <= col)
    return false;
  return !row || !other.row ||
         ((__int128)*row + rows > *other.row && (__int128)*other.row + other.rows > *row);
}
std::optional<MemoryAccess> memoryAccess(Operation *op) {
  if (auto l = dyn_cast<tt::LoadOp>(op))
    return MemoryAccess{l.getTable(), false, l.getRow(), 1, l.getCol(), l.getLanes()};
  if (auto l = dyn_cast<tt::LoadSlotOp>(op))
    return MemoryAccess{l.getTable(), false, {}, 1, l.getCol(), l.getLanes()};
  if (auto l = dyn_cast<tt::StateLoadOp>(op))
    return MemoryAccess{l.getTable(), false, {}, 1, 0, l.getLanes()};
  if (auto w = dyn_cast<tt::WriteRowOp>(op))
    return MemoryAccess{w.getTable(), true, {}, 1, w.getCol(), w.getLanes()};
  if (auto w = dyn_cast<tt::StateStoreOp>(op))
    return MemoryAccess{w.getTable(), true, {}, 1, 0, w.getLanes()};
  if (auto m = dyn_cast<tt::MatvecOp>(op))
    return MemoryAccess{m.getWeight(), false, m.getRow(), m.getRows(), m.getCol(), m.getCols()};
  if (auto m = dyn_cast<tt::GatherMatvecOp>(op))
    return MemoryAccess{m.getWeight(), false, {}, m.getRows(), m.getCol(), m.getCols()};
  return {};
}
llvm::DenseSet<Operation *> mutableLoadSnapshots(Block &body) {
  llvm::DenseSet<Operation *> snapshots;
  std::map<llvm::StringRef, std::vector<MemoryAccess>> writes;
  for (Operation &op : llvm::reverse(body)) {
    auto access = memoryAccess(&op);
    if (!access) continue;
    auto &later = writes[access->symbol];
    if (access->write) {
      later.push_back(*access);
    } else if (isa<tt::LoadOp, tt::LoadSlotOp, tt::StateLoadOp>(op) &&
               llvm::any_of(later, [&](const MemoryAccess &write) { return access->mayAlias(write); })) {
      snapshots.insert(&op);
    }
  }
  return snapshots;
}
} // namespace tspc::sched
