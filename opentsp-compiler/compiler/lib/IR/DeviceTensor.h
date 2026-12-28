#ifndef TSPC_IR_DEVICETENSOR_H
#define TSPC_IR_DEVICETENSOR_H
#include "DeviceShape.h"
#include "DeviceLanes.h"
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include "DeviceWords.h"

namespace tspc::ir {
std::pair<mlir::Value, mlir::Value> splitOffset(mlir::OpBuilder &b, mlir::Location loc, DeviceWords &words,
                                                  mlir::Value x, mlir::Value radix, int64_t bound);
struct DeviceAggregate;
/// The least and the greatest value of an integer element, and the runtime extent that it is, if it is known to be one.
struct ValueBound {
  int64_t first, second;
  DeviceValue extent = {};
};

struct DeviceTensor {
  static constexpr int64_t kMaxUnrankedRank = 4;
  mlir::Type logical;
  int64_t capacity = 0;
  // Upper bound on element count for dynamic sequences (-1 when unspecified).
  int64_t upperBound = -1;
  // Runtime rank scalar for unranked tensors (invalid when statically ranked).
  DeviceValue rank;
  // Per-string byte capacity (-1 for non-string tensors).
  int64_t stringCapacity = -1;
  llvm::SmallVector<DeviceValue, 4> dimensions;
  llvm::SmallVector<mlir::Value> low, high, stringLengths;
  // Logical position to backing element. Empty denotes identity.
  llvm::SmallVector<int64_t, 0> storage;
  // Runtime permutation mapping output axis i -> source axis dynamicPerm[i] for transposed dynamic views.
  llvm::SmallVector<int64_t, 4> dynamicPerm;
  std::optional<std::pair<int64_t, int64_t>> scalarBounds;
  llvm::SmallVector<std::pair<int64_t, int64_t>, 4> dimBounds;
  // The least and the greatest value of each element, for a small integer tensor. Empty if they are not known.
  llvm::SmallVector<ValueBound, 0> valueBounds;
  std::shared_ptr<const DeviceAggregate> aggregate;
  mlir::DenseI64ArrayAttr integers = {};
  void append(DeviceValue value) {
    low.push_back(value.low);
    if (value.high)
      high.push_back(value.high);
  }
  DeviceValue volume(DeviceWords &words) const;
  /// The largest value that an extent can have.
  int64_t limit(int64_t axis) const;
  /// The smallest value that an extent can have.
  int64_t least(int64_t axis) const;
  DeviceValue at(size_t i) const { return {low[i], high.empty() ? mlir::Value() : high[i]}; }
  DeviceValue read(DeviceLanes &moves, mlir::Location loc, llvm::ArrayRef<int64_t> offsets) const;
};

/// A descriptor is an SSA value, including its runtime cardinality.
/// Member tensors can have different ranks, capacities and live shapes.
struct DeviceAggregate {
  DeviceValue count;
  bool fixed = true;
  llvm::SmallVector<DeviceTensor, 2> items;
};

/// Terminal failures are ordinary device data until returned through the
/// checked status binding. No runtime index becomes an unchecked address.
class DeviceStatus {
  std::map<int32_t, mlir::Value> faults;

public:
  mlir::Value enabled;
  bool uses(int32_t code) const { return faults.count(code); }
  void include(mlir::OpBuilder &b, mlir::Location loc, mlir::Value invalid, int64_t valid, int32_t code = 1);
  mlir::Value finish(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes);
};

/// Combines terms that arrive in order as a balanced binary tree. Neighbors are combined first, and a term without a
/// neighbor goes to the next level. At most one partial result of each level waits.
template <typename T, typename Combine> class BalancedFold {
public:
  explicit BalancedFold(Combine combine) : combine(std::move(combine)) {}
  void add(T term) {
    int64_t terms = 1;
    for (; !partial.empty() && partial.back().first == terms; terms *= 2)
      term = combine(partial.pop_back_val().second, term);
    partial.push_back({terms, term});
  }
  bool empty() const { return partial.empty(); }
  T finish() {
    T result = partial.pop_back_val().second;
    while (!partial.empty())
      result = combine(partial.pop_back_val().second, result);
    return result;
  }

private:
  Combine combine;
  llvm::SmallVector<std::pair<int64_t, T>, 12> partial;
};
template <typename T, typename Combine> BalancedFold<T, Combine> balancedFold(Combine combine) {
  return BalancedFold<T, Combine>(std::move(combine));
}

struct DeviceEmitter {
  mlir::OpBuilder &b;
  int64_t lanes;
  DeviceLanes &moves;
  DeviceStatus &status;
  mlir::Block *entryBlock = nullptr;
  mlir::Value randomSeedVec;
  int64_t randomSeedArg = -1;
  bool approximateF32Matmul = false;
  mlir::Value requestRandomSeed(mlir::Location loc);
  /// Reduces `members` values of each cell as `BalancedFold` does. `leaf` gives the values of (cell, member) pairs, one
  /// for each lane; `combine` takes the earlier values first. A value can have several parts, such as an extremum and
  /// its position. Returns the parts of each output vector. `weight` and `leafWeight` are the numbers of
  /// operations in `combine` and `leaf`, without the reads.
  using Parts = llvm::SmallVector<DeviceValue, 2>;
  using Members = llvm::ArrayRef<std::pair<int64_t, int64_t>>;
  llvm::SmallVector<Parts> foldMembers(mlir::Location loc, int64_t cells, int64_t members,
                                       llvm::function_ref<int64_t(int64_t, int64_t)> at,
                                       llvm::function_ref<Parts(Members)> leaf,
                                       llvm::function_ref<Parts(const Parts &, const Parts &)> combine,
                                       int64_t weight = 1, int64_t leafWeight = 0);
  mlir::Value laneMask(mlir::Location loc, int64_t begin, int64_t end);
  DeviceValue assemble(mlir::Location loc, llvm::ArrayRef<DeviceTensor> inputs,
                       llvm::ArrayRef<std::pair<int64_t, int64_t>> refs);
  mlir::LogicalResult strided(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                               llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult project(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                              llvm::ArrayRef<DeviceShape> results, llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult reshape(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                              DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output,
                              llvm::SmallVectorImpl<DeviceValue> &dimensions);
  mlir::LogicalResult diagonal(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult splat(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                             llvm::SmallVectorImpl<DeviceValue> &output, llvm::SmallVectorImpl<DeviceValue> &dimensions);
  mlir::LogicalResult generate(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                               DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output,
                               llvm::SmallVectorImpl<DeviceValue> *dimensions = nullptr);
  mlir::LogicalResult compact(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                              DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output,
                              llvm::SmallVectorImpl<DeviceValue> &dimensions, bool rowMajor = false);
  mlir::LogicalResult probabilityAxis(mlir::Operation *op, const DeviceTensor &input, DeviceShape result,
                                      int64_t axis, bool flatten, bool logarithmic,
                                      llvm::SmallVectorImpl<DeviceValue> &output, bool torch = false);
  mlir::LogicalResult contractMatrix(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> factors,
                                     const DeviceTensor *bias, double alpha, double beta, DeviceShape result,
                                     llvm::SmallVectorImpl<DeviceValue> &output, bool transposed = false,
                                     bool finishResult = true);
  mlir::LogicalResult probability(mlir::Operation *op, const DeviceTensor &input, DeviceShape result,
                                  llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult loss(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                           llvm::ArrayRef<DeviceShape> results, llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult fold(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                           DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output,
                           llvm::SmallVectorImpl<DeviceValue> &dimensions);
  mlir::LogicalResult resize(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                             llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult grid(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                           llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult window(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                             llvm::ArrayRef<DeviceShape> results, llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult contract(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                               DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult determinant(mlir::Operation *op, const DeviceTensor &input,
                                  DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult dynamicMap(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                                 DeviceShape result, mlir::VectorType type, llvm::SmallVectorImpl<DeviceValue> &output,
                                 llvm::SmallVectorImpl<DeviceValue> &dimensions);
  mlir::LogicalResult range(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                            DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output,
                            llvm::SmallVectorImpl<DeviceValue> &dimensions);
  mlir::LogicalResult rank(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                           llvm::ArrayRef<DeviceShape> results, llvm::SmallVectorImpl<DeviceValue> &output,
                           llvm::SmallVectorImpl<DeviceValue> &dimensions);
  mlir::LogicalResult attention(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                                llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult experts(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                              llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult emitNormalization(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                                llvm::ArrayRef<DeviceShape> results, llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult quantize(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs,
                               llvm::ArrayRef<DeviceShape> results, llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult quantized(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                                llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult pairing(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                              llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult indexedRows(mlir::Operation *op, const DeviceTensor &table, const DeviceTensor &indices,
                                  DeviceShape result, llvm::SmallVectorImpl<DeviceValue> &output,
                                  int64_t axis, const DeviceTensor *update, bool wrap);
  mlir::LogicalResult rotary(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                             llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult selectRows(mlir::Operation *op, const DeviceTensor &x, DeviceShape shape,
                                 llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult indices(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                               llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult lookup(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                             llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult unpool(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                             llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult scatterCache(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape shape,
                                   llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult col2im(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                             llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult roiAlign(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                               llvm::SmallVectorImpl<DeviceValue> &output);
  mlir::LogicalResult deformConv(mlir::Operation *op, llvm::ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                 llvm::SmallVectorImpl<DeviceValue> &output);
};
/// The most elements of a broadcast result, and the elements that each lane has to be compared with to read operands
/// whose addresses are known only at run time.
struct BroadcastBound {
  int64_t capacity = INT64_MAX, searched = 0;
};
BroadcastBound broadcastBound(mlir::Operation *op, int64_t rank, llvm::ArrayRef<DeviceTensor> inputs);
} // namespace tspc::ir
#endif
