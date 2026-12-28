#include "DeviceSampling.h"
#include <cmath>
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
// Largest binary32 value strictly below a rational boundary (or equal
// to it for a closed upper endpoint). This permits an exact comparison
// against a live scale without rounding scale*extent or index/scale.
float cutoff(int64_t numerator, int64_t denominator, bool closed) {
  float result = float(double(numerator) / denominator);
  long double scaled = static_cast<long double>(result) * denominator;
  if (scaled > numerator || (scaled == numerator && !closed))
    result = std::nextafter(result, -INFINITY);
  return result;
}

struct Resize : DeviceSampling {
  Operation *op;
  ArrayRef<DeviceTensor> inputs;
  DeviceParameters p;
  Shape in, out;
  bool legacy, nearest, anti, exclude, cubic;
  StringRef coord, rounding, policy;
  const DeviceTensor *sizes, *scales, *roi;
  SmallVector<int64_t> axes, slot;
  SmallVector<Value> factors;
  Value outside;
  Resize(DeviceEmitter &dev, Operation *op, ArrayRef<DeviceTensor> inputs, Shape in, Shape out)
      : DeviceSampling(dev, op->getLoc()), op(op), inputs(inputs), p(op, inputs), in(in), out(out) {
    auto program = cast<kernel::ReindexOp>(op).getProgram();
    legacy = singleStep(op) == "scale_coordinates" || program.getAs<IntegerAttr>("revision").getInt() <= 10;
    coord = p.text("coordinate_transformation_mode", legacy ? "asymmetric" : "half_pixel");
    rounding = p.text("nearest_mode", legacy ? "floor" : "round_prefer_floor");
    policy = p.text("keep_aspect_ratio_policy", "stretch");
    nearest = p.text("mode", "nearest") == "nearest";
    cubic = p.text("mode", "nearest") == "cubic";
    anti = p.integer("antialias", 0);
    exclude = p.integer("exclude_outside", 0);
    auto operand = [&](unsigned arg) -> const DeviceTensor * {
      int64_t i = p.slot(arg);
      return i < 0 || i >= int64_t(inputs.size()) || !inputs[i].capacity ? nullptr : &inputs[i];
    };
    roi = legacy ? nullptr : operand(1);
    scales = operand(legacy ? 1 : 2);
    sizes = operand(3);
  }

  DeviceValue read(const DeviceTensor &v, int64_t i) {
    return v.read(e.moves, loc, SmallVector<int64_t>(lanes, i));
  }
  Value point(const DeviceTensor &v, int64_t i) {
    Type t = cast<RankedTensorType>(v.logical).getElementType();
    return DeviceArithmetic(b, loc, lanes, t).extend(read(v, i)).low;
  }
  void require(Value condition) {
    auto bad = select(condition, words.constant(0), words.constant(1));
    e.status.include(b, loc, bad, 1, 2);
  }
  // Evaluate min/max_j(sizes[j]/in[j]) >= edge/(2*n) without
  // narrowing any size or overflowing a product of runtime words.
  Value reaches(ArrayRef<DeviceValue> requested, int64_t n, int64_t edge) {
    Value yes = words.constant(1), no = words.constant(0);
    Value met = policy == "not_larger" ? yes : no;
    for (auto [j, axis] : llvm::enumerate(axes)) {
      __int128 limit = edge <= 0 ? 0 : (__int128(edge) * in[axis] + 2 * n - 1) / (2 * n);
      Value ge = limit > INT64_MAX ? no :
          select(words.mask(words.less(requested[j], words.integer(int64_t(limit)))), no, yes);
      met = policy == "not_larger" ? select(words.mask(ge), met, no) : select(words.mask(ge), yes, met);
    }
    return words.mask(met);
  }

  LogicalResult bind() {
    if (in.size() != out.size() || bool(sizes) == bool(scales) ||
        (policy != "stretch" && (scales || (policy != "not_larger" && policy != "not_smaller"))) ||
        (!nearest && !cubic && p.text("mode", "") != "linear"))
      return op->emitOpError("invalid resize factors, policy or mode");
    if (auto attr = p.list("axes"))
      axes.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
    else {
      axes.resize(in.size());
      std::iota(axes.begin(), axes.end(), 0);
    }
    slot.assign(in.size(), -1);
    factors.resize(in.size());
    if ((sizes ? sizes : scales)->capacity != int64_t(axes.size()) ||
        (roi && roi->capacity != 2 * int64_t(axes.size())))
      return op->emitOpError("inconsistent resize parameter lengths");
    for (auto v : {scales, roi}) {
      if (!v)
        continue;
      auto t = cast<RankedTensorType>(v->logical).getElementType();
      if (!t.isF32() && !t.isF16() && !t.isBF16())
        return op->emitOpError("requires wider resize coordinate arithmetic");
    }
    SmallVector<DeviceValue> requested;
    for (auto [j, axis] : llvm::enumerate(axes)) {
      if (axis < 0)
        axis += in.size();
      if (axis < 0 || axis >= int64_t(in.size()) || slot[axis] >= 0)
        return op->emitOpError("invalid resize axis");
      slot[axis] = j;
      int64_t n = in[axis], width = out[axis];
      if ((!n && width) || n > INT32_MAX || width > INT32_MAX)
        return op->emitOpError("invalid or oversized resize axis");
      if (scales) {
        auto scale = point(*scales, j);
        factors[axis] = scale;
        require(before(c(cutoff(width, n ? n : 1, false)), scale));
        require(n ? before(scale, c(std::nextafter(cutoff(width + 1, n, false), INFINITY))) :
                    before(scale, c(INFINITY)));
        continue;
      }
      auto size = read(*sizes, j);
      if (!size.high)
        return op->emitOpError("resize sizes require i64");
      if (policy == "stretch") {
        require(words.mask(words.equal(size, words.integer(width))));
        factors[axis] = c(n ? float(double(width) / n) : 0);
      } else {
        requested.push_back(size);
        require(words.mask(words.less(words.integer(-1), size)));
        auto value = words.convert(op, b.getI64Type(), b.getF32Type(), size);
        if (failed(value))
          return failure();
        factors[axis] = n ? real.divide(value->low, c(n)) : c(0);
      }
    }
    if (policy != "stretch" && !axes.empty()) {
      Value common = factors[axes.front()];
      for (auto axis : ArrayRef<int64_t>(axes).drop_front())
        common = policy == "not_larger" ? min(common, factors[axis]) : max(common, factors[axis]);
      for (auto axis : axes) {
        int64_t n = in[axis], width = out[axis];
        if (n) {
          require(reaches(requested, n, 2 * width - 1));
          e.status.include(b, loc, words.predicate(reaches(requested, n, 2 * width + 1)), 1, 2);
        }
        factors[axis] = common;
      }
    }
    for (size_t i = 0; i < in.size(); ++i)
      if (slot[i] < 0 && in[i] != out[i])
        return op->emitOpError("resize altered an unselected axis");
    return success();
  }

  Value positions(ArrayRef<int64_t> indices, llvm::function_ref<float(int64_t)> fn) {
    SmallVector<float> values(lanes);
    for (auto [i, index] : llvm::enumerate(indices))
      values[i] = fn(index);
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(fp, ArrayRef<float>(values)));
  }

  Weights exactNearest(int64_t axis, ArrayRef<int64_t> indices) {
    // At boundary k a sample chooses the next index iff x >= k
    // (floor), x > k-1 (ceil), or x crosses k-1/2 with the chosen
    // tie rule. Transform these to scale comparisons before division.
    int64_t n = in[axis];
    Value one = c(1), zero = c(0), previous = one;
    Weights result;
    bool strict = rounding == "ceil" || rounding == "round_prefer_floor";
    int offset = rounding == "floor" ? 0 : rounding == "ceil" ? 2 : 1;
    int half = coord != "asymmetric";
    for (int64_t k = 1; k < n; ++k) {
      int64_t denominator = 2 * k - offset + half;
      Value crossed;
      if (!denominator)
        crossed = positions(indices, [&](int64_t i) { return float(i > 0); });
      else if (sizes && policy == "stretch")
        crossed = positions(indices, [&](int64_t i) {
          auto a = __int128(2 * i + half) * n, d = __int128(denominator) * out[axis];
          return float(strict ? a > d : a >= d);
        });
      else {
        auto threshold = positions(indices, [&](int64_t i) {
          return cutoff(2 * i + half, denominator, !strict);
        });
        crossed = select(before(threshold, factors[axis]), zero, one);
      }
      result.push_back(sub(previous, crossed));
      previous = crossed;
    }
    result.push_back(previous);
    return result;
  }

  FailureOr<Weights> axisWeights(int64_t axis, ArrayRef<int64_t> indices) {
    int64_t n = in[axis], width = out[axis], j = slot[axis];
    if (n == 1)
      return Weights{c(1)};
    if (j < 0) {
      Weights weights;
      for (int64_t k = 0; k < n; ++k)
        weights.push_back(positions(indices, [&](int64_t i) { return float(i == k); }));
      return weights;
    }
    if (nearest && (coord == "half_pixel" || coord == "asymmetric") &&
        (scales || policy == "stretch"))
      return exactNearest(axis, indices);

    auto position = positions(indices, [](int64_t i) { return float(i); });
    auto factor = factors[axis];
    auto extent = sizes && policy == "stretch" ? c(width) : mul(factor, c(n));
    Value x;
    if (coord == "align_corners" || coord == "tf_crop_and_resize") {
      auto t = real.divide(position, sub(extent, c(1)));
      if (coord == "align_corners")
        x = select(before(c(1), extent), mul(t, c(n - 1)), c(0));
      else {
        auto begin = roi ? point(*roi, j) : c(0);
        auto end = roi ? point(*roi, j + axes.size()) : c(1);
        t = select(before(c(1), extent), t, c(.5f));
        x = mul(add(begin, mul(t, sub(end, begin))), c(n - 1));
        outside = select(before(x, c(0)), c(1), select(before(c(n - 1), x), c(1), outside));
      }
    } else if (coord == "asymmetric")
      x = real.divide(position, factor);
    else if (coord == "half_pixel_symmetric") {
      auto center = c(.5f * (width - 1));
      x = add(c(.5f * (n - 1)), real.divide(sub(position, center), factor));
    } else if (coord == "half_pixel" || coord == "pytorch_half_pixel" || coord == "tf_half_pixel_for_nn") {
      x = real.divide(add(position, c(.5f)), factor);
      if (coord != "tf_half_pixel_for_nn")
        x = sub(x, c(.5f));
      if (coord == "pytorch_half_pixel")
        x = select(words.mask(words.equal(extent, c(1))), c(0), x);
    } else
      return op->emitOpError("unresolved resize coordinate transform");

    Weights weights(n);
    if (nearest) {
      if (rounding == "ceil" || rounding == "floor")
        x = real.round(x, rounding);
      else if (rounding == "round_prefer_ceil")
        x = real.round(add(x, c(.5f)), "floor");
      else if (rounding == "round_prefer_floor")
        x = real.round(sub(x, c(.5f)), "ceil");
      else
        return op->emitOpError("invalid resize rounding");
      x = min(max(x, c(0)), c(n - 1));
      for (int64_t k = 0; k < n; ++k)
        weights[k] = select(words.mask(words.equal(x, c(k))), c(1), c(0));
      return weights;
    }
    // Positive guarded widths imply scale*n >= width, or >= width-1/2
    // when preserving aspect ratio. Bound the antialias support before
    // building the finite tap list and mask using the live scale.
    int64_t minimum = 2 * width - int64_t(policy != "stretch");
    int64_t extentBound = anti ? std::max<int64_t>(1, (2 * n + minimum - 1) / minimum) : 1;
    int64_t extra = exclude ? 0 : (cubic ? 2 : 1) * extentBound;
    Value shrink = anti ? min(factor, c(1)) : c(1);
    Value mass = c(0);
    for (int64_t k = -extra; k < n + extra; ++k) {
      auto delta = math::AbsFOp::create(b, loc, sub(x, c(k)));
      auto term = filter(mul(delta, shrink), cubic, p.floating("cubic_coeff_a", -.75f));
      auto &sum = weights[std::clamp<int64_t>(k, 0, n - 1)];
      sum = sum ? add(sum, term) : term;
      if (anti || exclude)
        mass = add(mass, term);
    }
    if (anti || exclude) {
      auto reciprocal = real.divide(c(1), mass);
      for (Value &weight : weights)
        weight = mul(weight, reciprocal);
    }
    return weights;
  }

  LogicalResult emit(DeviceShape result, SmallVectorImpl<DeviceValue> &output) {
    if (failed(bind()))
      return failure();
    auto elem = cast<RankedTensorType>(result.type).getElementType();
    if ((!nearest || coord == "tf_crop_and_resize") && !elem.isF32() && !elem.isF16() && !elem.isBF16())
      return op->emitOpError("unresolved interpolation result precision");
    for (int64_t start = 0; start < result.capacity; start += lanes) {
      int64_t count = std::min(result.capacity - start, lanes);
      SmallVector<SmallVector<int64_t>> positions(in.size());
      for (int64_t i = start; i < start + count; ++i)
        for (auto [k, index] : llvm::enumerate(coordinates(i, out)))
          positions[k].push_back(index);
      SmallVector<Weights> weights;
      outside = c(0);
      for (size_t d = 0; d < in.size(); ++d) {
        auto w = axisWeights(d, positions[d]);
        if (failed(w))
          return failure();
        weights.push_back(std::move(*w));
      }
      auto value = sample(inputs.front(), SmallVector<int64_t>(count, 0), in, weights, nearest);
      if (coord == "tf_crop_and_resize") {
        auto fill = DeviceArithmetic(b, loc, lanes, elem).finish(c(p.floating("extrapolation_value", 0)));
        value = words.select(words.mask(words.equal(outside, c(1))), fill, value);
      }
      output.push_back(value);
    }
    return success();
  }
};
} // namespace

LogicalResult DeviceEmitter::resize(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                    SmallVectorImpl<DeviceValue> &output) {
  auto in = cast<RankedTensorType>(inputs.front().logical);
  auto out = cast<RankedTensorType>(result.type);
  if (!in.hasStaticShape() || !out.hasStaticShape())
    return op->emitOpError("unresolved resize domain");
  return Resize(*this, op, inputs, in.getShape(), out.getShape()).emit(result, output);
}
} // namespace tspc::ir
