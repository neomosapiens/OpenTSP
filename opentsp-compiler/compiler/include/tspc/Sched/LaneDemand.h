// Conservative observable-lane analysis for native primitive expansion.
#ifndef TSPC_SCHED_LANEDEMAND_H
#define TSPC_SCHED_LANEDEMAND_H

#include "mlir/IR/Block.h"
#include "llvm/ADT/DenseSet.h"

namespace tspc::sched {
// Only these MXM operations may omit zeroing their inactive result lanes. Every
// path to a return/effect ignores those lanes; unknown consumers demand all lanes.
llvm::DenseSet<mlir::Operation *> unobservedMxmTails(mlir::Block &body);
} // namespace tspc::sched
#endif
