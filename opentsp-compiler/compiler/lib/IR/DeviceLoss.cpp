#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"
#include "tspc/Tile/TileOps.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::loss(Operation *op, ArrayRef<DeviceTensor> inputs, ArrayRef<DeviceShape> results,
                                  SmallVectorImpl<DeviceValue> &output) {
  bool normalized = singleStep(op) == "normalized_log_loss";
  DeviceParameters p(op);
  StringRef mode = p.text("reduction", "mean");
  bool reduce = mode != "none", mean = mode == "mean";
  if ((reduce && !mean && mode != "sum") || inputs.size() < 2 || inputs.size() > 3 ||
      results.empty() || results.size() > (normalized ? 2u : 1u))
    return op->emitOpError("invalid indexed loss signature");
  auto &x = inputs[0], &labels = inputs[1];
  auto data = cast<RankedTensorType>(x.logical), index = cast<RankedTensorType>(labels.logical);
  auto elem = data.getElementType();
  auto label = index.getElementType();
  if (!data.hasStaticShape() || data.getRank() < 2 || !(elem.isF16() || elem.isF32() || elem.isBF16()) ||
      !(label.isInteger(32) || label.isInteger(64)))
    return op->emitOpError("unresolved indexed loss domain");
  int64_t classes = data.getDimSize(1), rows = labels.capacity, stride = 1;
  SmallVector<int64_t> expected(data.getShape());
  expected.erase(expected.begin()+1);
  if (index.getShape() != ArrayRef<int64_t>(expected) || (rows && !classes) ||
      (inputs.size() == 3 && inputs[2].capacity != classes) ||
      (results.size() == 2 && results[1].type != data) || results[0].capacity != (reduce ? 1 : rows))
    return op->emitOpError("inconsistent indexed loss shapes");
  if (rows)
    for (auto n : data.getShape().drop_front(2))
      stride *= n;
  auto loc = op->getLoc();
  DeviceVectors v(*this, loc);
  DeviceArithmetic precision(b, loc, lanes, elem);
  auto params = op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters");
  auto ignore = params.getAs<IntegerAttr>("ignore_index");
  Value zero = v.c(0), one = v.c(1), total = zero, mass = zero;
  Value off = v.words.constant(0), on = v.words.constant(1);
  // The class traversal runs in label order, one row per lane. Keep
  // optional log scores in the same order until their final transpose.
  SmallVector<Value> scores;
  for (int64_t first = 0; first < rows; first += lanes) {
    int64_t end = std::min(first + lanes, rows);
    DeviceValue ids = labels.at(first/lanes);
    if (!ids.high && (ignore || classes > INT32_MAX))
      ids.high = v.select(v.words.mask(v.words.less(ids, off)), v.words.constant(-1), off);
    Value ignored = ignore ? v.words.equal(ids, v.words.integer(ignore.getInt())) : off;
    Value valid = ignored;
    auto read = [&](int64_t c) {
      auto values = v.take(x, first, end, [&](int64_t i) {
        return (i / stride * classes + c) * stride + i % stride;
      });
      return precision.extend(values).low;
    };
    Value peak, logSum;
    if (normalized) {
      peak = read(0);
      for (int64_t c = 1; c < classes; ++c)
        peak = v.max(peak, read(c));
      Value sum = zero;
      for (int64_t c = 0; c < classes; ++c)
        sum = v.add(sum, v.exp(v.sub(read(c), peak)));
      logSum = v.real.logMass(sum);
    }
    Value score = zero, weight = one;
    for (int64_t c = 0; c < classes; ++c) {
      // A compact class domain needs one common high-word check,
      // independently of the number of candidate classes. Selections
      // for invalid labels cannot be committed. A full-width ignored
      // label suppresses both the value and the fault.
      Value match = classes <= INT32_MAX
          ? Value(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ids.low, v.words.constant(c)))
          : v.words.mask(v.words.equal(ids, v.words.integer(c)));
      valid = v.select(match, on, valid);
      Value value = read(c);
      if (normalized) {
        auto rounded = precision.finish(v.sub(v.sub(value, peak), logSum));
        if (results.size() == 2)
          scores.push_back(rounded.low);
        value = precision.extend(rounded).low;
      }
      score = v.select(match, value, score);
      if (inputs.size() == 3) {
        auto w = v.take(inputs[2], first, end, [&](int64_t) { return c; });
        weight = v.select(match, precision.extend(w).low, weight);
      }
    }
    if (classes <= INT32_MAX && ids.high) {
      Value local = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ids.high, off);
      valid = v.select(local, valid, ignored);
    }
    status.include(b, loc, v.select(v.words.mask(valid), off, on), end - first);
    Value neg = arith::NegFOp::create(b, loc, weight);
    Value item = v.mul(neg, score);
    if (ignore) {
      Value skip = v.words.mask(ignored);
      item = v.select(skip, zero, item);
      weight = v.select(skip, zero, weight);
    }
    if (!reduce) {
      output.push_back(precision.finish(item));
      continue;
    }
    if (end - first < lanes) {
      Value active = laneMask(loc, 0, end - first);
      item = v.select(active, item, zero);
      weight = v.select(active, weight, zero);
    }
    total = v.add(total, item);
    if (mean)
      mass = v.add(mass, weight);
  }
  if (reduce) {
    auto sum = [&](Value values) {
      for (int64_t step = 1; step < std::min(lanes, rows); step *= 2) {
        Value right = tile::ShiftOp::create(b, loc, v.fp, values, -step);
        values = v.add(values, right);
      }
      return values;
    };
    total = sum(total);
    if (mean)
      total = v.real.divide(total, sum(mass));
    output.push_back(precision.finish(total));
  }
  if (results.size() == 2) {
    for (int64_t first = 0; first < x.capacity; first += lanes) {
      SmallVector<int64_t> offsets;
      for (int64_t i = first; i < std::min(x.capacity, first + lanes); ++i) {
        auto c = i / stride % classes, row = (i / stride / classes) * stride + i % stride;
        offsets.push_back((row / lanes * classes + c) * lanes + row % lanes);
      }
      output.emplace_back(moves.take(loc, scores, offsets));
    }
  }
  return success();
}
} // namespace tspc::ir
