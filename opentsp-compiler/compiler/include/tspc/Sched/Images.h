#ifndef TSPC_SCHED_IMAGES_H
#define TSPC_SCHED_IMAGES_H
#include "tspc/Sched/Sched.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include <optional>

namespace tspc::sched {
/// SSA ordinals are arguments followed by operation results in block order.
/// At an image boundary every surviving ordinal keeps exactly its SRAM home.
/// Reloading resets dispatch time but does not transfer any model value.
using Retained = std::map<int64_t, Home>;

struct PlanStep {
  bool isDrop = false;
  int64_t target = 0; // op ordinal in block if !isDrop, SSA value ordinal in ImageWalk if isDrop
};

/// Limits a caller put on every image of a sequence. A default policy places
/// each image freely.
struct ImagePolicy {
  int64_t sramWords = 0;    // > 0: distinct Bank-1 value words, inherited ones included
  std::optional<bool> wide; // set: the only bank layout images may use
  bool chain = false;       // vector operations may read the previous result from its stream
};

class ImageWalk {
  mlir::ModuleOp module;
  mlir::Block &body;
  llvm::SmallVector<mlir::Operation *> operations;
  llvm::SmallVector<mlir::Value> values;
  llvm::DenseMap<mlir::Value, int64_t> ids;
  llvm::SmallVector<int64_t> opOrder;
  ImagePolicy policy;
  llvm::SmallVector<int64_t> first;
  llvm::SmallVector<int64_t> last;
  std::vector<llvm::SmallVector<int64_t, 2>> argsAtPos;
  bool hasResidents = false;
  bool hasStateResidents = false;
  bool hasStateOps = false;
  bool demandArgs = false;
  bool invalidOrder = false;
  llvm::DenseMap<mlir::Value, int> argRows;
  llvm::DenseSet<mlir::Operation *> unobservedTails;
  llvm::DenseSet<mlir::Operation *> snapshotLoads;

public:
  ImageWalk(mlir::ModuleOp module, mlir::Block &body, bool demandArgs = false,
            llvm::ArrayRef<int64_t> customOrder = {}, ImagePolicy policy = {});
  int64_t size() const { return int64_t(operations.size()); }
  int64_t valueCount() const { return int64_t(values.size()); }
  bool isDemandArgs() const { return demandArgs; }
  llvm::ArrayRef<int64_t> order() const { return opOrder; }
  mlir::Type valueType(int64_t id) const { return values[id].getType(); }
  int64_t valueId(mlir::Value v) const { return ids.at(v); }
  bool isEffectfulOp(int64_t opIdx) const;
  /// Schedule [begin,end) in isolation. Only publish next on success.
  bool place(int64_t begin, int64_t end, const Retained &previous, Scheduler &scheduler, Retained &next) const;
  /// Execute an explicit sequence of op emissions and pure temporary drops inside a single static image.
  bool placePlan(llvm::ArrayRef<PlanStep> plan, Scheduler &scheduler, std::string &error) const;
};

DType vectorDType(mlir::Type type);
/// Read the policy recorded on an image sequence. False if it is malformed.
bool parseImagePolicy(mlir::DictionaryAttr schedule, ImagePolicy &out);
bool parseRetained(mlir::ArrayAttr attr, const ImageWalk &walk, Retained &out);
} // namespace tspc::sched
#endif
