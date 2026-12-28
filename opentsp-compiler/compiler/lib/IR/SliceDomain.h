#ifndef TSPC_IR_SLICEDOMAIN_H
#define TSPC_IR_SLICEDOMAIN_H
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>

namespace tspc::ir {
/// A concrete ONNX strided slice. The negative-stride limit has a
/// distinct sentinel just before the first cell. Never negate INT64_MIN.
struct SliceDomain {
  using Indices = llvm::ArrayRef<int64_t>;
  llvm::SmallVector<int64_t> first, step, size;

  bool init(Indices shape, Indices starts, Indices ends, Indices axes, Indices strides) {
    if (starts.size() != ends.size() || starts.size() != axes.size() || starts.size() != strides.size())
      return false;
    int64_t rank = shape.size();
    first.assign(rank, 0);
    step.assign(rank, 1);
    size.assign(shape.begin(), shape.end());
    llvm::SmallVector<bool> seen(rank, false);
    for (size_t i = 0; i < starts.size(); ++i) {
      int64_t axis = axes[i] < 0 ? axes[i] + rank : axes[i];
      int64_t stride = strides[i];
      if (axis < 0 || axis >= rank || seen[axis] || !stride)
        return false;
      seen[axis] = true;
      auto n = shape[axis];
      if (n < 0)
        return false;
      if (!n)
        continue;
      int64_t hi = stride < 0 ? n - 1 : n;
      auto clip = [&](int64_t x, int64_t lo) { return std::clamp(x < 0 ? x + n : x, lo, hi); };
      auto start = first[axis] = clip(starts[i], 0);
      auto stop = clip(ends[i], stride < 0 ? -1 : 0);
      step[axis] = stride;
      __int128 distance = stride > 0 ? stop - start : start - stop;
      __int128 increment = stride > 0 ? __int128(stride) : -__int128(stride);
      size[axis] = distance <= 0 ? 0 : 1 + (distance - 1) / increment;
    }
    return true;
  }
};
} // namespace tspc::ir
#endif
