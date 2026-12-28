// Intervals of small integer tensors, and the extent bounds that follow from them.
//
// A shape operand that a program computes from runtime extents has no constant value, but it has bounds, because the
// extents have bounds. They give the storage of a result whose shape is that operand.
#include "DeviceBlock.h"
#include "DeviceParameters.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::ir {
namespace {
using Interval = ValueBound;
using Intervals = SmallVector<Interval, 0>;
constexpr int64_t kMaxElements = 64;

std::optional<Interval> hull(ArrayRef<Interval> all) {
  if (all.empty())
    return std::nullopt;
  Interval r = all.front();
  for (const Interval &x : all.drop_front())
    r = {std::min(r.first, x.first), std::max(r.second, x.second)};
  return r;
}

std::optional<Interval> combine(StringRef code, Interval a, Interval c) {
  if (code == "min")
    return Interval{std::min(a.first, c.first), std::min(a.second, c.second)};
  if (code == "max")
    return Interval{std::max(a.first, c.first), std::max(a.second, c.second)};
  if (code == "div") { // Truncated division by a positive number is monotone.
    if (c.first < 1)
      return std::nullopt;
    return Interval{std::min(a.first / c.first, a.first / c.second), std::max(a.second / c.first, a.second / c.second)};
  }
  SmallVector<Interval, 4> ends;
  for (int64_t x : {a.first, a.second})
    for (int64_t y : {c.first, c.second}) {
      int64_t r;
      if (code == "add"   ? llvm::AddOverflow(x, y, r)
          : code == "sub" ? llvm::SubOverflow(x, y, r)
          : code == "mul" ? bool(llvm::MulOverflow(x, y, r))
                          : true)
        return std::nullopt;
      ends.push_back({r, r});
    }
  return hull(ends);
}

/// The intervals of an operand, element by element. Empty if they are not known.
Intervals operandIntervals(Operation *op, ArrayRef<DeviceTensor> inputs, unsigned i) {
  Intervals result;
  if (i >= inputs.size())
    return result;
  const DeviceTensor &x = inputs[i];
  if (!x.valueBounds.empty())
    return x.valueBounds;
  auto type = dyn_cast_if_present<RankedTensorType>(x.logical);
  auto element = type ? dyn_cast<IntegerType>(type.getElementType()) : IntegerType();
  if (!element || element.getWidth() > 64 || element.isUnsigned() || x.capacity > kMaxElements)
    return result;
  if (x.integers && x.integers.size() - 1 == x.capacity) {
    for (int64_t v : x.integers.asArrayRef().drop_front())
      result.push_back({v, v});
    return result;
  }
  if (auto bits = deviceLiteral(op->getOperand(i)); succeeded(bits) && int64_t(bits->size()) == x.capacity)
    for (uint64_t word : *bits) {
      llvm::APInt bits(element.getWidth(), word);
      int64_t v = element.isInteger(1) ? bits.getZExtValue() : bits.getSExtValue(); // true is 1
      result.push_back({v, v});
    }
  return result;
}

int64_t normalized(int64_t axis, int64_t rank) { return axis < 0 ? axis + rank : axis; }

bool hasSoundAxisBound(const DeviceTensor &t, RankedTensorType rt, int64_t axis) {
  if (!rt.isDynamicDim(axis))
    return true;
  if (int64_t(t.dimBounds.size()) == rt.getRank() && t.dimBounds[axis].first >= 0 &&
      t.dimBounds[axis].first <= t.dimBounds[axis].second && t.dimBounds[axis].second <= INT32_MAX)
    return true;
  if (t.capacity <= 0)
    return false;
  // Volume capacity bounds axis `axis` only when every companion axis is provably >= 1.
  for (int64_t k = 0; k < rt.getRank(); ++k) {
    if (k == axis)
      continue;
    if (rt.isDynamicDim(k)) {
      if (int64_t(t.dimBounds.size()) != rt.getRank() || t.dimBounds[k].first < 1 ||
          t.dimBounds[k].first > t.dimBounds[k].second)
        return false;
    } else if (rt.getDimSize(k) < 1) {
      return false;
    }
  }
  return true;
}
} // namespace

void DeviceBlock::boundValues(Operation *op, ArrayRef<DeviceTensor> inputs, MutableArrayRef<DeviceTensor> results) {
  if (results.size() != 1 || op->getNumRegions() || op->getName().getDialectNamespace() != "tsp_struct")
    return;
  DeviceTensor &out = results.front();
  auto type = dyn_cast_if_present<RankedTensorType>(out.logical);
  if (!type || out.aggregate || !type.hasStaticShape() || !type.getElementType().isSignlessInteger() ||
      type.getElementTypeBitWidth() < 32 || !out.capacity || out.capacity > kMaxElements || !out.valueBounds.empty())
    return;
  auto code = singleStep(op);
  DeviceParameters p(op, inputs);
  Intervals known;
  const auto operand = [&](unsigned i) { return operandIntervals(op, inputs, i); };
  if (isa<kernel::GenerateOp>(op) && code == "element_count") {
    known.push_back({0, inputs[0].capacity});
  } else if (isa<kernel::GenerateOp>(op) && code == "extents") {
    auto source = cast<RankedTensorType>(inputs[0].logical);
    const int64_t begin = std::clamp(normalized(p.integer("start", 0), source.getRank()), int64_t(0), source.getRank());
    for (int64_t d = begin; d < begin + out.capacity; ++d) {
      if (!hasSoundAxisBound(inputs[0], source, d))
        return;
      int64_t lo = inputs[0].least(d), hi = inputs[0].limit(d);
      if (lo < 0 || hi < lo)
        return;
      known.push_back({lo, hi});
      if (source.isDynamicDim(d) && d < int64_t(inputs[0].dimensions.size()))
        known.back().extent = inputs[0].dimensions[d];
    }
  } else if (isa<kernel::MapOp>(op)) {
    if (code == "cast" || code == "identity") {
      known = operand(0);
    } else if (code == "neg") {
      for (const Interval &x : operand(0))
        known.push_back(x.first == INT64_MIN ? Interval{INT64_MIN, INT64_MAX} : Interval{-x.second, -x.first});
    } else if (inputs.size() == 3 && code == "select") {
      auto a = hull(operand(1)), c = hull(operand(2));
      if (a && c)
        known.assign(out.capacity, *hull({*a, *c}));
    } else if (inputs.size() == 2) {
      Intervals a = operand(0), c = operand(1);
      const auto at = [&](const Intervals &x, int64_t i) { return int64_t(x.size()) == out.capacity ? x[i] : x[0]; };
      const auto fits = [&](const Intervals &x) { return x.size() == 1 || int64_t(x.size()) == out.capacity; };
      // A vector of extents has rank one, so equal counts mean equal positions.
      if (type.getRank() <= 1 && fits(a) && fits(c))
        for (int64_t i = 0; i < out.capacity; ++i) {
          auto r = combine(code, at(a, i), at(c, i));
          if (!r)
            return;
          known.push_back(*r);
        }
    }
  } else if (isa<kernel::FoldOp>(op) && out.capacity == 1 &&
             (code == "product" || code == "sum" || code == "max" || code == "min")) {
    StringRef step = code == "product" ? "mul" : code == "sum" ? "add" : code;
    Intervals all = operand(0);
    if (!all.empty()) {
      Interval r = all.front();
      for (Interval x : ArrayRef(all).drop_front()) {
        auto next = combine(step, r, x);
        if (!next)
          return;
        r = *next;
      }
      known.push_back(r);
    }
  } else if (isa<kernel::ReindexOp>(op) && code == "segment" && type.getRank() == 1) {
    for (unsigned i = 0; i < inputs.size(); ++i) {
      Intervals part = operand(i);
      if (int64_t(part.size()) != inputs[i].capacity)
        return;
      known.append(part);
    }
  } else if (isa<kernel::ReindexOp>(op) &&
             (code == "insert_units" || code == "drop_units" || code == "linear" || code == "flatten")) {
    known = operand(0);
  } else if (isa<kernel::ReindexOp>(op) || (isa<kernel::IndexedOp>(op) && code == "take")) {
    Intervals x = operand(0);
    auto source = cast<RankedTensorType>(inputs[0].logical);
    auto index = isa<kernel::IndexedOp>(op) ? p.integers(1) : FailureOr<SmallVector<int64_t>>(failure());
    if (succeeded(index) && source.getRank() == 1 && int64_t(index->size()) == out.capacity) {
      for (int64_t i : *index) {
        i = normalized(i, int64_t(x.size()));
        if (i < 0 || i >= int64_t(x.size()))
          return;
        known.push_back(x[i]);
      }
    } else if (code == "strided" && source.getRank() == 1) {
      FailureOr<SmallVector<int64_t>> first = p.integers(1), steps = SmallVector<int64_t>{1};
      if (p.slot(4) >= 0)
        steps = p.integers(4);
      if (succeeded(first) && succeeded(steps) && first->size() == 1 && steps->size() == 1 && steps->front() > 0)
        for (int64_t j = 0, i = std::clamp<int64_t>(normalized(first->front(), x.size()), 0, x.size());
             j < out.capacity && i < int64_t(x.size()); ++j, i += steps->front())
          known.push_back(x[i]);
    }
    if (auto all = hull(x); known.empty() && all && (code == "take" || code == "strided" || code == "permute" ||
                                                    code == "broadcast" || code == "periodic"))
      known.assign(out.capacity, *all);
  }
  if (int64_t(known.size()) != out.capacity)
    return;
  const unsigned width = type.getElementTypeBitWidth();
  if (width < 64)
    for (const Interval &x : known)
      if (!llvm::isIntN(width, x.first) || !llvm::isIntN(width, x.second))
        return;
  out.valueBounds = std::move(known);
}

void DeviceBlock::nameExtents(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceTensor &out) {
  auto type = dyn_cast_if_present<RankedTensorType>(out.logical);
  if (!isa<kernel::ReindexOp>(op) || singleStep(op) != "linear" || inputs.size() != 2 || !type || out.aggregate ||
      type.hasStaticShape() || int64_t(out.dimensions.size()) != type.getRank())
    return;
  const DeviceTensor &x = inputs[0];
  auto source = dyn_cast_if_present<RankedTensorType>(x.logical);
  if (!source || x.aggregate)
    return;
  DeviceWords words(b, op->getLoc(), lanes);
  const auto constant = [&](int64_t n) { return Interval{n, n, words.integer(n)}; };
  const auto equal = [](const DeviceValue &a, const DeviceValue &c) { return a.low == c.low && a.high == c.high; };
  Intervals held;
  SmallVector<bool, 4> heldKnown(source.getRank(), false);
  bool allHeldKnown = true;
  for (int64_t d = 0; d < source.getRank(); ++d) {
    if (source.isDynamicDim(d) && d < int64_t(x.dimensions.size())) {
      if (hasSoundAxisBound(x, source, d)) {
        held.push_back({x.least(d), x.limit(d), x.dimensions[d]});
        heldKnown[d] = true;
      } else {
        held.push_back({0, INT64_MAX, x.dimensions[d]});
        allHeldKnown = false;
      }
    } else if (!source.isDynamicDim(d)) {
      held.push_back(constant(source.getDimSize(d)));
      heldKnown[d] = true;
    } else {
      return;
    }
  }
  // Every valid Reshape preserves element count: when every source axis is provably >= 1
  // and storage capacity is positive, every output axis is strictly in [1, floor(cap / otherMinProd)].
  const bool provedPosVol =
      allHeldKnown && x.capacity > 0 && out.capacity > 0 &&
      llvm::all_of(held, [](const Interval &h) { return h.first >= 1; });
  auto posVolBounds = [&](ArrayRef<int64_t> minDims) -> std::optional<SmallVector<std::pair<int64_t, int64_t>, 4>> {
    if (!provedPosVol)
      return std::nullopt;
    SmallVector<std::pair<int64_t, int64_t>, 4> res;
    res.reserve(type.getRank());
    for (int64_t d = 0; d < type.getRank(); ++d) {
      if (!type.isDynamicDim(d)) {
        res.push_back({type.getDimSize(d), type.getDimSize(d)});
        continue;
      }
      int64_t otherMinProd = 1;
      bool ov = false;
      for (int64_t k = 0; k < type.getRank(); ++k) {
        if (k == d)
          continue;
        int64_t m = std::max<int64_t>(1, minDims[k]);
        if (llvm::MulOverflow(otherMinProd, m, otherMinProd)) {
          ov = true;
          break;
        }
      }
      int64_t hi = (!ov && otherMinProd > 0) ? (out.capacity / otherMinProd) : INT64_MAX;
      if (hi > INT32_MAX)
        hi = INT64_MAX;
      int64_t lo = std::max<int64_t>(1, minDims[d]);
      res.push_back({lo, hi});
    }
    return res;
  };
  const Intervals request = operandIntervals(op, inputs, 1);
  if (int64_t(request.size()) != type.getRank()) {
    SmallVector<int64_t, 4> minDims;
    for (int64_t d = 0; d < type.getRank(); ++d)
      minDims.push_back(type.isDynamicDim(d) ? 1 : type.getDimSize(d));
    if (auto pb = posVolBounds(minDims))
      out.dimBounds.assign(pb->begin(), pb->end());
    return;
  }
  // The facts below hold unless the operator reports a fault.
  const bool allowZero = DeviceParameters(op, inputs).integer("allowzero", 0);
  Intervals named(type.getRank());
  SmallVector<bool, 4> isKnown(type.getRank(), false);
  int64_t free = -1;
  bool complete = allHeldKnown;
  for (auto [d, r] : llvm::enumerate(request)) {
    if (!type.isDynamicDim(d)) {
      named[d] = constant(type.getDimSize(d));
      isKnown[d] = true;
    } else if (r.first == r.second && r.first == -1) {
      free = d;
    } else if (r.first == r.second && r.first == 0 && !allowZero && d < held.size() && heldKnown[d]) {
      named[d] = held[d];
      isKnown[d] = true;
    } else if (r.first == r.second && ((r.first > 0 && r.first <= INT32_MAX) || (r.first == 0 && allowZero))) {
      named[d] = constant(r.first);
      isKnown[d] = true;
    } else if (r.first >= 0 && r.second >= r.first && r.second <= INT32_MAX &&
               (r.first > 0 || allowZero ||
                (d < held.size() && heldKnown[d] && r.extent.low && equal(r.extent, held[d].extent)))) {
      // Keep proved nonnegative numeric intervals even without SSA extent equality.
      // Live out.dimensions[d] is only replaced if extent.low is set.
      named[d] = r;
      isKnown[d] = true;
    } else if (!allowZero && r.first == 0 && r.second > 0 && r.second <= INT32_MAX) {
      // Mixed allowzero=0 request can either copy held[d] (on 0) or take a positive value in [1, r.second].
      // Hull [1, r.second] with held[d] when available; without a corresponding source axis, 0 is invalid.
      if (d < held.size()) {
        if (heldKnown[d]) {
          named[d] = {std::min<int64_t>(1, held[d].first), std::max<int64_t>(r.second, held[d].second), {}};
          isKnown[d] = true;
        }
      } else {
        named[d] = {1, r.second, {}};
        isKnown[d] = true;
      }
    }
    if (!named[d].extent.low && free != int64_t(d))
      complete = false;
  }
  if (free >= 0 && complete) {
    // The inferred extent is the quotient of the volumes. The divisor is not zero, so equal factors cancel.
    int64_t over = 1, under = 1;
    bool exact = true;
    Intervals rest;
    for (const Interval &n : held)
      if (n.first == n.second)
        exact &= !llvm::MulOverflow(over, n.first, over);
      else
        rest.push_back(n);
    for (auto [d, n] : llvm::enumerate(named)) {
      if (int64_t(d) == free)
        continue;
      if (n.first == n.second) {
        exact &= !llvm::MulOverflow(under, n.first, under);
        continue;
      }
      auto same = llvm::find_if(rest, [&, &n = n](const Interval &e) { return equal(e.extent, n.extent); });
      if (same == rest.end())
        exact = false;
      else
        rest.erase(same);
    }
    if (exact && under > 0) {
      if (rest.empty() && over % under == 0) {
        named[free] = constant(over / under);
        isKnown[free] = true;
      } else if (rest.size() == 1 && over == under) {
        named[free] = rest[0];
        isKnown[free] = true;
      } else {
        // Not an extent of the source, but its bound follows.
        int64_t most = over;
        bool bounded = true;
        for (const Interval &n : rest)
          bounded &= !llvm::MulOverflow(most, n.second, most);
        if (bounded) {
          named[free] = {0, most / under};
          isKnown[free] = true;
        }
      }
    }
  }
  const bool hasExplicitBounds = int64_t(out.dimBounds.size()) == type.getRank();
  SmallVector<int64_t, 4> minDims;
  minDims.reserve(type.getRank());
  for (int64_t d = 0; d < type.getRank(); ++d)
    minDims.push_back(!type.isDynamicDim(d) ? type.getDimSize(d)
                                            : (isKnown[d] ? named[d].first : (provedPosVol ? 1 : 0)));
  auto posBounds = posVolBounds(minDims);
  SmallVector<std::pair<int64_t, int64_t>, 4> bounds;
  bool anyKnown = false;
  for (int64_t d = 0; d < type.getRank(); ++d) {
    if (named[d].extent.low)
      out.dimensions[d] = named[d].extent;
    const bool otherAllPositive = llvm::all_of(llvm::seq<int64_t>(0, type.getRank()), [&](int64_t k) {
      return k == d || (isKnown[k] && named[k].first >= 1);
    });
    const bool axisSound = hasSoundAxisBound(out, type, d);
    if (isKnown[d]) {
      // Do not clamp a proved per-axis bound down to capacity/fixed when capacity is 0
      // or another axis can be 0 (volume 0 provides no upper bound on this axis).
      int64_t lo = named[d].first;
      int64_t hi = (hasExplicitBounds || (out.capacity > 0 && otherAllPositive && axisSound))
                       ? std::min(named[d].second, out.limit(d))
                       : named[d].second;
      if (posBounds) {
        lo = std::max(lo, (*posBounds)[d].first);
        hi = std::min(hi, (*posBounds)[d].second);
      }
      bounds.push_back({lo, hi});
      anyKnown = true;
    } else if (posBounds) {
      bounds.push_back((*posBounds)[d]);
      if ((*posBounds)[d].second <= INT32_MAX)
        anyKnown = true;
    } else if (axisSound) {
      bounds.push_back({int64_t(0), out.limit(d)});
      anyKnown = true;
    } else {
      // Preserve known sibling axes independently by marking only this axis unbounded (> INT32_MAX).
      bounds.push_back({int64_t(0), INT64_MAX});
    }
  }
  if (anyKnown)
    out.dimBounds.assign(bounds.begin(), bounds.end());
}

std::optional<SmallVector<int64_t>> DeviceBlock::requestedLimits(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto code = singleStep(op);
  DeviceParameters p(op, inputs);
  SmallVector<int64_t> limits;
  const auto operand = [&](unsigned slot) {
    int64_t i = p.slot(slot);
    return i < 0 ? Intervals() : operandIntervals(op, inputs, unsigned(i));
  };
  if (isa<kernel::GenerateOp>(op) && code == "splat") {
    if (inputs.empty() || (operand(0).empty() && inputs[0].capacity))
      return std::nullopt;
    for (const Interval &d : operand(0))
      limits.push_back(std::max<int64_t>(0, d.second));
  } else if (isa<kernel::GenerateOp>(op) && code == "rounded_recurrence") {
    auto first = operand(0), last = operand(1), step = operand(2);
    if (first.size() != 1 || last.size() != 1 || step.size() != 1)
      return std::nullopt;
    const int64_t slow = step[0].first, fast = step[0].second;
    if (slow <= 0 && fast >= 0)
      return std::nullopt;
    auto span = slow > 0 ? combine("sub", last[0], first[0]) : combine("sub", first[0], last[0]);
    if (!span || slow == INT64_MIN || span->second > INT32_MAX)
      return std::nullopt;
    const int64_t width = slow > 0 ? slow : -fast;
    // The quotient is a binary32, which can round up by one part in 2^24.
    int64_t n = span->second <= 0 ? 0 : (span->second + width - 1) / width;
    limits.push_back(n + (n >> 23));
  } else if (isa<kernel::ReindexOp>(op) && (code == "broadcast" || code == "periodic" || code == "border")) {
    auto source = dyn_cast<RankedTensorType>(inputs[0].logical);
    Intervals request = operand(1);
    if (!source || (request.empty() && inputs.size() > 1 && inputs[1].capacity))
      return std::nullopt;
    const int64_t rank = source.getRank();
    if (code == "border") {
      if (p.slot(3) >= 0 || int64_t(request.size()) != 2 * rank)
        return std::nullopt;
      for (int64_t d = 0; d < rank; ++d) {
        auto pads = combine("add", request[d], request[d + rank]);
        int64_t n;
        if (!pads || llvm::AddOverflow(inputs[0].limit(d), pads->second, n))
          return std::nullopt;
        limits.push_back(std::max<int64_t>(0, n));
      }
    } else {
      const int64_t wide = std::max<int64_t>(rank, request.size());
      for (int64_t d = 0; d < wide; ++d) {
        const int64_t a = d - (wide - rank), c = d - (wide - int64_t(request.size()));
        const int64_t n = a < 0 ? 1 : inputs[0].limit(a), m = c < 0 ? 1 : std::max<int64_t>(0, request[c].second);
        int64_t r = std::max(n, m);
        if (code == "periodic" && llvm::MulOverflow(n, m, r))
          return std::nullopt;
        limits.push_back(r);
      }
    }
  } else if (isa<kernel::ReindexOp>(op) && code == "centered_border") {
    auto source = dyn_cast<RankedTensorType>(inputs[0].logical);
    Intervals request = operand(1);
    if (!source || (request.empty() && inputs[1].capacity))
      return std::nullopt;
    const int64_t rank = source.getRank();
    auto axes = p.list("axes");
    for (int64_t d = 0; d < rank; ++d)
      limits.push_back(inputs[0].limit(d));
    for (auto [i, n] : llvm::enumerate(request)) {
      int64_t axis = axes ? (i < size_t(axes.size()) ? axes[i] : rank) : int64_t(i);
      if (axis < 0)
        axis += rank;
      if (axis < 0 || axis >= rank)
        return std::nullopt;
      limits[axis] = std::max<int64_t>(0, n.second);
    }
  } else {
    return std::nullopt;
  }
  return limits;
}

int64_t DeviceBlock::requestedCapacity(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto limits = requestedLimits(op, inputs);
  if (!limits)
    return sequenceCapacity;
  int64_t n = llvm::is_contained(*limits, 0) ? 0 : 1;
  for (int64_t d : *limits)
    if (llvm::MulOverflow(n, d, n))
      return sequenceCapacity;
  return sequenceCapacity < 0 ? n : std::min(n, sequenceCapacity);
}
} // namespace tspc::ir
