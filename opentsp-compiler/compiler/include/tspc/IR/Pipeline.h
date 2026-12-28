#ifndef TSPC_IR_PIPELINE_H
#define TSPC_IR_PIPELINE_H
#include "tspc/IR/Program.h"
#include "tspc/Sched/Machine.h"
#include <memory>

namespace mlir {
class Pass;
}

namespace tspc::ir {
struct CompileOptions {
  sched::Target target = sched::currentTarget();
  bool merge = false;
  bool optimize = false;
  std::string optimizePasses = "all";
  // A requested storage bound for otherwise unsized data-dependent sequences.
  int64_t sequenceCapacity = -1;
  // A requested element bound for otherwise unranked or unsized container leaf tensors.
  int64_t elementCapacity = -1;
  // A requested per-string byte bound for string tensors.
  int64_t stringCapacity = -1;
  // Explicitly opt into approximate split-F16 lowering for constant F32 contractions.
  bool approximateF32Matmul = false;
};

/// Compile into a separately owned module. The caller may reuse the input
/// after success or failure. Its MLIR context must outlive both revisions.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> compile(mlir::ModuleOp source, const CompileOptions &options);
void registerCompilePass();

std::unique_ptr<mlir::Pass> createStructurePass();
std::unique_ptr<mlir::Pass> createMergePass();
std::unique_ptr<mlir::Pass> createDistributePass();
std::unique_ptr<mlir::Pass> createTilePass(int64_t sequenceCapacity = -1, int64_t elementCapacity = -1,
                                             int64_t stringCapacity = -1, bool approximateF32Matmul = false);
std::unique_ptr<mlir::Pass> createSchedulePass();
} // namespace tspc::ir
#endif
