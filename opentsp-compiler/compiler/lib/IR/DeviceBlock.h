#ifndef TSPC_IR_DEVICEBLOCK_H
#define TSPC_IR_DEVICEBLOCK_H
#include "DeviceTensor.h"
#include <functional>

namespace tspc::ir {
using DeviceResults = llvm::SmallVector<DeviceTensor, 2>;
using Lowered = mlir::FailureOr<DeviceResults>;

/// Emit SSA in lexical order. A nested occurrence receives fresh body
/// arguments, shares captured definitions and returns all yield slots.
/// Model-dependent choices remain vector predicates in the tile body.
class DeviceBlock {
  DeviceEmitter &device;
  mlir::OpBuilder &b;
  int64_t lanes;
  const GraphIndex &index;
  llvm::MutableArrayRef<DeviceShape> shapes;
  int64_t sequenceCapacity;
  int64_t stringCapacity;
  int controlDepth = 0;
  llvm::DenseMap<mlir::Value, DeviceTensor> bound;

  struct Access { int64_t slot, resource, before, after; };
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Access, 2>> accesses;
  std::map<std::pair<int64_t, int64_t>, DeviceTensor> versions;
  std::map<int64_t, int64_t> latest;
  llvm::DenseSet<mlir::Value> newStorage;
  llvm::DenseMap<mlir::Operation *, int64_t> randomSites;
  std::map<int64_t, DeviceValue> streamCounters;
  int64_t activeChip = 0;
  std::map<int64_t, int64_t> latestWriteChip;
  struct DecodedImageCacheEntry {
    mlir::Block *block = nullptr;
    llvm::SmallVector<mlir::Value, 0> inputLow;
    int64_t outH = 0, outW = 0;
    mlir::Value anyOk;
    llvm::SmallVector<mlir::Value, 0> r, g, b;
  };
  llvm::SmallVector<DecodedImageCacheEntry, 0> decodedImageCache;
  void remap(mlir::Location loc, const DeviceTensor &from, DeviceTensor &to,
             llvm::ArrayRef<int64_t> permutation);
  void remapDynamic(mlir::Location loc, const DeviceTensor &from, DeviceTensor &to,
                    llvm::ArrayRef<int64_t> perm, bool invert);
  Lowered view(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape);
  mlir::LogicalResult readState(mlir::Operation *op, DeviceResults &inputs);
  mlir::LogicalResult writeState(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                                 llvm::MutableArrayRef<DeviceTensor> outputs);
  void bind(mlir::Value v, const DeviceTensor &tensor);
  mlir::FailureOr<DeviceShape> resultShape(mlir::Operation *op, mlir::Value v,
                                           llvm::ArrayRef<DeviceTensor> inputs);
  Lowered projectRuntime(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered torchSpecialize(mlir::Operation *op);
  Lowered torchIterate(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered stableHlo(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered stableHloRegionOrMath(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered leaf(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered apply(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  bool needsVariants(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered variants(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  void boundValues(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                   llvm::MutableArrayRef<DeviceTensor> results);
  /// The bounds of the extents that the operands of `op` request.
  std::optional<llvm::SmallVector<int64_t>> requestedLimits(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  int64_t requestedCapacity(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  /// Give each extent of a reshaped tensor the value of the extent, or the constant, that it is known to equal.
  void nameExtents(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceTensor &out);
  void boundExtents(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                    llvm::MutableArrayRef<DeviceTensor> results);
  Lowered stringLiteral(mlir::Operation *op, DeviceShape result);
  Lowered stringMap(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result);
  Lowered container(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered sequenceMap(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered branch(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered loop(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered scan(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered attention(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered recurrence(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered transform(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered text(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered decodePixels(mlir::Operation *op, const DeviceTensor &input, DeviceShape result);
  Lowered gradient(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered estimator(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered random(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  Lowered collective(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs);
  mlir::FailureOr<DeviceTensor> stack(mlir::Operation *op, mlir::Type type,
                                      llvm::ArrayRef<DeviceTensor> slices, int64_t axis,
                                      bool reverse, DeviceValue length = {});

  Lowered lowerSharded(mlir::Operation *op);
  /// The piece of a tensor of rank at most two that starts at (row, col). A vector is one row.
  DeviceTensor sliceMatrix(mlir::Location loc, const DeviceTensor &src, int64_t row, int64_t rows, int64_t col,
                           int64_t cols);
  DeviceTensor materializeSharded(mlir::Location loc, mlir::Value v);

public:
  /// A matrix result cut into rows.size() * cols.size() pieces, row by row, each the sum of `terms` partial products.
  /// `physChips` has one chip per term of each piece.
  struct OpShardingPlan {
    llvm::SmallVector<int64_t> rows, cols;
    int64_t terms = 1;
    llvm::SmallVector<int64_t> physChips;
    bool pinned = false;
  };
  struct OpCollectivePlan {
    std::string op;
    std::string kind;
    std::string tree;
    std::string algo;
    llvm::SmallVector<int64_t> physChips;
  };
  struct ShardedDeviceTensor {
    mlir::RankedTensorType fullType;
    llvm::SmallVector<int64_t> rows, cols;
    llvm::SmallVector<DeviceTensor, 0> shards; // row by row
    int64_t fullCapacity() const { return fullType.getNumElements(); }
  };
  llvm::DenseMap<mlir::Operation *, OpShardingPlan> opSharding;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<OpCollectivePlan, 1>> opCollectives; // one per row
  llvm::DenseMap<mlir::Value, ShardedDeviceTensor> shardedBound;
  llvm::SmallVector<int64_t> distOutputChips;

  std::function<int64_t(mlir::Operation *)> onBeginOp;
  llvm::DenseSet<mlir::Operation *> sourceResults; // the tile operations that give a result of an IR-2 operation
  std::function<int64_t(int64_t)> mapRankToChip;
  std::function<void(int64_t chip, bool pinned)> setActiveChip;
  llvm::SmallVector<int64_t> stateResourceChip;

  mlir::FailureOr<DeviceTensor> join(mlir::Operation *op, mlir::Type type, mlir::Value condition,
                                      const DeviceTensor &yes, const DeviceTensor &no);
  mlir::Value control(mlir::Operation *op, const DeviceTensor &input);
  DeviceBlock(DeviceEmitter &device, const GraphIndex &index, llvm::MutableArrayRef<DeviceShape> shapes,
              int64_t sequenceCapacity, int64_t stringCapacity = 32)
      : device(device), b(device.b), lanes(device.lanes), index(index), shapes(shapes),
        sequenceCapacity(sequenceCapacity), stringCapacity(stringCapacity) {}
  mlir::LogicalResult statePlan(mlir::ModuleOp module, int64_t count);
  mlir::LogicalResult randomPlan(mlir::ModuleOp module);
  mlir::FailureOr<llvm::SmallVector<mlir::Attribute>> commit(mlir::Location loc,
          llvm::ArrayRef<DeviceTensor> arguments, mlir::Value status);
  Lowered run(mlir::Block &block, llvm::ArrayRef<DeviceTensor> arguments, mlir::Value condition = {});
};

mlir::VectorType deviceVector(mlir::OpBuilder &b, int64_t lanes, mlir::Type logical);
bool compatibleContainerType(mlir::Type actual, mlir::Type expected);
mlir::Type commonTensorType(mlir::Type a, mlir::Type b);
DeviceTensor coerceContainer(DeviceTensor tensor, mlir::Type targetType, DeviceWords &words);
} // namespace tspc::ir
#endif
