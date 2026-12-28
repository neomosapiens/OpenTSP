//===- Collective.h - Static multi-chip collective expander -----------------===//
//
// Lowers tsp_part L1 collective ops (all_reduce, reduce_scatter, all_gather,
// all_to_all) across participating chip Schedulers using the topology, global
// LinkLedger, chunked overlap ordering, and bit-exact canonical VXM reductions.
//
//===----------------------------------------------------------------------===//
#ifndef TSPC_SCHED_COLLECTIVE_H
#define TSPC_SCHED_COLLECTIVE_H

#include "tspc/Sched/LinkSchedule.h"
#include "tspc/Sched/Place.h"

#include "mlir/IR/Operation.h"
#include "llvm/ADT/DenseMap.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tspc::sched {

/// Returns true iff `op` is a tsp_part L1 collective op.
bool isCollectiveOp(mlir::Operation *op);

/// Schedules one collective op directly onto the participating chips, recording
/// link slots into `ledger` and C2C transfers into `transfers`, and populating
/// `homes` and `owner` for all of the op's results.
bool expandCollective(mlir::Operation *op, const Topology &topo, const std::vector<int> &physical,
                      std::vector<std::unique_ptr<Scheduler>> &chips,
                      std::vector<llvm::DenseMap<mlir::Value, HS>> &homes, llvm::DenseMap<mlir::Value, int> &owner,
                      LinkLedger &ledger, std::vector<System::Transfer> &transfers,
                      std::vector<System::CollectiveRecord> &collectives,
                      std::function<bool(mlir::Value, int)> ensure, std::string &error);

} // namespace tspc::sched

#endif
