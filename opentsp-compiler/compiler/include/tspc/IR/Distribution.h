#ifndef TSPC_IR_DISTRIBUTION_H
#define TSPC_IR_DISTRIBUTION_H

#include "tspc/IR/DistributedFeasibility.h"
#include "tspc/IR/Graph.h"

#include <optional>
#include <string>
#include <utility>

namespace tspc::ir {

/// Logical rank IDs are independent of the physical target. In whole-value
/// distribution each value has one owner. Each transfer is a use obligation,
/// not a requirement to put a separate packet on the wire.
struct Transfer {
  int64_t value, sender, receiver, node, operand;
};
struct ReturnBinding {
  int64_t node, ordinal, value, rank;
};
/// One cut of an operation result over a mesh axis, or over a product of axes such as "dp*cp". `ranks` runs along
/// that axis from the operation's first rank. Results are matrices. dp, cp and ep cut rows (batch, context and routed
/// tokens). tp cuts columns, or the contracted index, and then each rank holds a "partial" term of the sum. A result
/// cut both ways has one entry per cut and uses the product of both rank lists.
struct ShardingEntry {
  int64_t op = -1;
  int64_t result = 0;
  int64_t value = -1;
  std::string axis;
  std::string kind;
  int64_t dim = -1;
  int64_t total = 0;
  int64_t bytes = 0;
  llvm::SmallVector<int64_t> ranks;
  llvm::SmallVector<int64_t> counts;
  std::string combine;
  std::string tree;
};
/// The entries of one result put together. `ranks` holds rows.size() * cols.size() * terms ranks, row by row.
struct ShardGrid {
  llvm::SmallVector<int64_t> rows, cols; // sizes of the pieces
  int64_t terms = 1;                     // partial sums per piece
  llvm::SmallVector<int64_t> ranks;
};
struct SynthesizedCollective {
  int64_t afterOp = -1;
  int64_t value = -1;
  std::string op;
  std::string kind;
  std::string tree;
  std::string algo = "auto";
  int64_t communicator = 0;
  int64_t sequence = 0;
  llvm::SmallVector<int64_t> ranks;
  llvm::SmallVector<int64_t> counts;
};
struct Distribution {
  llvm::SmallVector<int64_t> ranks, inputs, placement, outputs;
  // Optional extended distribution contract fields (omitted for default singleton IR-2).
  bool extended = false;
  std::string mode = "explicit"; // "explicit" | "constrained" | "automatic"
  std::string timing = "coupled"; // "coupled" | "independent"
  int64_t stages = 1;
  llvm::SmallVector<MeshAxisSpec> mesh;
  llvm::SmallVector<int64_t> binding;
  llvm::SmallVector<std::pair<int64_t, int64_t>> pins; // (opIndex, rank)
  llvm::SmallVector<int64_t> partialOps;               // op indices producing unreduced Partial values
  llvm::SmallVector<int64_t> duplicatedPartialOps;     // malformed partial->replica ops detected on verification
  llvm::SmallVector<ShardingEntry, 0> sharding;
  llvm::SmallVector<SynthesizedCollective, 0> collectives;
  // Requested but without effect. Both follow from the fields above and are checked against them.
  llvm::SmallVector<std::string> unshardedAxes; // mesh axes other than pp that no result is cut over
  llvm::SmallVector<int64_t> idleRanks;         // ranks that compute nothing
};
struct RankPlan {
  Distribution distribution;
  llvm::SmallVector<int64_t> owners;
  llvm::SmallVector<llvm::SmallVector<int64_t>> locals;
  llvm::SmallVector<Transfer> transfers;
  llvm::SmallVector<ReturnBinding> returns;
  static mlir::FailureOr<RankPlan> build(mlir::ModuleOp module, const GraphIndex &index, Distribution requested);
  mlir::DictionaryAttr encode(mlir::MLIRContext *context, int64_t revision) const;
};
/// Read `tsp.distribution`'s sharding entries.
mlir::FailureOr<llvm::SmallVector<ShardingEntry, 0>> readSharding(mlir::ModuleOp module, mlir::ArrayAttr entries);
/// Combine the entries of one result of type `type`, or explain why they are not a legal cut of it.
std::optional<ShardGrid> shardGrid(llvm::ArrayRef<int64_t> ranks, llvm::ArrayRef<MeshAxisSpec> mesh,
                                   llvm::ArrayRef<const ShardingEntry *> entries, mlir::Type type, std::string &error);
mlir::LogicalResult verifyDistribution(mlir::ModuleOp module, const GraphIndex &index, const Program &program);
void registerDistributePass();

} // namespace tspc::ir
#endif
