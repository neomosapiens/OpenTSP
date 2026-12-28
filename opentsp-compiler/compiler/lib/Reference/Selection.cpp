// Data-dependent result cardinality and stable first-occurrence decisions.
#include "Operators.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor integers(Type t, Dims values, Extents shape) {
  Tensor result(t, shape);
  if (result.count() != int64_t(values.size()))
    throw Error("invalid metadata result shape");
  for (auto [i, value] : llvm::enumerate(values))
    result.write<int64_t>(i, value);
  return result;
}

Results unique(Call call) {
  auto x = call.inputs[0];
  if (!call.op.integer("axis"))
    x.shape = {x.count()};
  auto d = axis(call.integer("axis"), x.shape.size());
  int64_t n = x.shape[d], inner = elements(Dims(x.shape).drop_front(d + 1));
  int64_t outer = elements(Dims(x.shape).take_front(d));
  auto compare = [&](int64_t a, int64_t b) {
    for (int64_t j = 0; j < outer; ++j)
      for (int64_t i = 0; i < inner; ++i) {
        auto left = number(x, (j * n + a) * inner + i);
        auto right = number(x, (j * n + b) * inner + i);
        if (std::isnan(left) != std::isnan(right))
          return std::isnan(left) ? 1 : -1;
        if (left < right) return -1;
        if (left > right) return 1;
      }
    return 0;
  };
  Extents order = sequence(n), first, inverse(n), counts;
  if (call.integer("sorted", 1))
    llvm::stable_sort(order, [&](auto a, auto b) { return compare(a, b) < 0; });
  for (auto current : order) {
    auto k = llvm::find_if(first, [&](auto prior) { return compare(current, prior) == 0; }) - first.begin();
    if (k == int64_t(first.size())) {
      first.push_back(current);
      counts.push_back(0);
    }
    ++counts[k];
    inverse[current] = k;
  }
  auto shape = x.shape;
  shape[d] = first.size();
  Tensor out(x.element, shape);
  for (auto [k, src] : llvm::enumerate(first))
    for (int64_t j = 0; j < outer; ++j)
      out.copyFrom((j * shape[d] + k) * inner, x, (j * n + src) * inner, inner);
  auto type = IntegerType::get(x.element.getContext(), 64);
  return call.present({out, integers(type, first, {shape[d]}), integers(type, inverse, {n}),
                       integers(type, counts, {shape[d]})});
}

struct Box {
  Real x, y, w, h;
  Real overlap(Box b) const {
    Real dx = std::min(x + w, b.x + b.w) - std::max(x, b.x);
    Real dy = std::min(y + h, b.y + b.h) - std::max(y, b.y);
    if (dx <= 0 || dy <= 0)
      return 0;
    return dx * dy / (w * h + b.w * b.h - dx * dy);
  }
};

Tensor suppress(Call call) {
  auto &boxes = call.inputs[0], &scores = call.inputs[1];
  int64_t limit = call.slot(2) ? int64_t(number(*call.slot(2), 0)) : 0;
  Real threshold = call.slot(3) ? number(*call.slot(3), 0) : 0;
  auto minimum = call.slot(4);
  if (boxes.shape.size() != 3 || scores.shape.size() != 3 ||
      boxes.shape[0] != scores.shape[0] || boxes.shape[1] != scores.shape[2] || boxes.shape[2] != 4)
    throw Error("incorrect detection shapes");
  int64_t width = scores.shape[2];
  Extents chosen;
  for (int64_t batch = 0; batch < scores.shape[0]; ++batch) {
    auto box = [&](int64_t i) -> Box {
      auto j = (batch * width + i) * 4;
      Real a = number(boxes, j), b = number(boxes, j + 1), c = number(boxes, j + 2), d = number(boxes, j + 3);
      if (call.integer("center_point_box"))
        return {a - c / 2, b - d / 2, c, d};
      return {std::min(a, c), std::min(b, d), std::abs(c - a), std::abs(d - b)};
    };
    for (int64_t cls = 0; cls < scores.shape[1]; ++cls) {
      auto score = [&](int64_t i) { return number(scores, (batch * scores.shape[1] + cls) * width + i); };
      Extents order = sequence(width);
      llvm::stable_sort(order, [&](int64_t i, int64_t j) { return score(i) > score(j); });
      SmallVector<Box> kept;
      for (int64_t i : order) {
        if (int64_t(kept.size()) >= limit || (minimum && score(i) <= number(*minimum, 0)))
          break;
        auto candidate = box(i);
        if (llvm::any_of(kept, [&](Box other) { return candidate.overlap(other) > threshold; }))
          continue;
        kept.push_back(candidate);
        chosen.append({batch, cls, i});
      }
    }
  }
  return integers(call.element, chosen, {int64_t(chosen.size() / 3), 3});
}
} // namespace

Results selection(Call call) {
  return call.name == "Unique" ? unique(call) : Results{suppress(call)};
}
} // namespace tspc::reference
