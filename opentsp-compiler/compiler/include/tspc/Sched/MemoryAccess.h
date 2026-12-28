// Resident footprints shared by ordering, placement and mutable-load expansion.
#ifndef TSPC_SCHED_MEMORYACCESS_H
#define TSPC_SCHED_MEMORYACCESS_H
#include "mlir/IR/Block.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringRef.h"
#include <optional>

namespace tspc::sched {
struct MemoryAccess {
  llvm::StringRef symbol;
  bool write;
  std::optional<int64_t> row;
  int64_t rows, col, lanes;
  bool mayAlias(const MemoryAccess &other) const;
};
std::optional<MemoryAccess> memoryAccess(mlir::Operation *op);
// A borrowed SRAM home cannot represent these immutable SSA values: a later
// possibly aliasing store can execute before a consumer or function return.
llvm::DenseSet<mlir::Operation *> mutableLoadSnapshots(mlir::Block &body);
} // namespace tspc::sched
#endif
