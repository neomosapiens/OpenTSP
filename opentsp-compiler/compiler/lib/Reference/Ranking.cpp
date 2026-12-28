#include "Operators.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/TypeUtilities.h"
#include <cmath>
#include <numeric>

using namespace mlir;
namespace tspc::reference {
Results rank(Application op, ArrayRef<Tensor> inputs) {
  const auto &x = inputs.front();
  int64_t axis = op.integer("axis").value_or(-1);
  if (axis < 0)
    axis += int64_t(x.shape.size());
  if (axis < 0 || size_t(axis) >= x.shape.size())
    throw Error("invalid ranking axis");
  int64_t width = x.shape[axis];
  int64_t k = inputs.size() == 2 ? inputs[1].read<int64_t>(0) : op.integer("k").value_or(0);
  bool largest = op.integer("largest").value_or(1);
  if (k <= 0 || k > width || (inputs.size() == 2 && inputs[1].shape != Extents{1}))
    throw Error("invalid TopK length");
  Extents shape = x.shape;
  shape[axis] = k;
  Tensor vals(x.element, shape), indices(getElementTypeOrSelf(op.getResult(1)), shape);
  if (!vals.count())
    return {vals, indices};
  auto inner = elements(ArrayRef<int64_t>(shape).drop_front(axis + 1));
  auto outer = elements(ArrayRef<int64_t>(shape).take_front(axis));
  std::vector<int64_t> order(width);
  for (int64_t i = 0; i < outer; ++i)
    for (int64_t j = 0; j < inner; ++j) {
      auto at = [&](int64_t m) { return number(x, (i * width + m) * inner + j); };
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int64_t a, int64_t b) {
        auto l = at(a), r = at(b);
        if (std::isnan(l) != std::isnan(r))
          return std::isnan(l) == largest;
        if (l == r || (std::isnan(l) && std::isnan(r)))
          return a < b;
        return largest ? l > r : l < r;
      });
      for (int64_t h = 0; h < k; ++h) {
        int64_t pos = (i * k + h) * inner + j;
        vals.copyFrom(pos, x, (i * width + order[h]) * inner + j, 1);
        indices.write<int64_t>(pos, order[h]);
      }
    }
  return {vals, indices};
}
} // namespace tspc::reference
