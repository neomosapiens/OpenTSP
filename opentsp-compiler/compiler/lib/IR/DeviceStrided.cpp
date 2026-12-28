#include "DeviceArithmetic.h"
#include "DeviceSubscripts.h"

using namespace mlir;
namespace tspc::ir {
namespace {
using Dims = SmallVector<int64_t>;
using Shape = ArrayRef<int64_t>;
using Pair = DeviceValue;

/// Separable runtime indexing. One stage replaces just one extent.
/// Indexing and all validity tests execute on chip. Each candidate
/// references a real source cell, even if the invocation is invalid.
struct Traversal : DeviceSubscripts {
  using DeviceSubscripts::DeviceSubscripts;
  // Normalize before narrowing. A step beyond the dimension has at
  // most one selected position, including INT64_MIN.
  LogicalResult interval(Axis &axis, int64_t n, int64_t m) {
    if (m > n)
      return op->emitOpError("slice is larger than its input");
    reject(words.equal(axis.stride, zero));
    if (!n)
      return success();
    auto reverse = words.mask(words.less(axis.stride, zero));
    auto N = words.integer(n);
    auto clip = [&](Pair x, bool endpoint) {
      auto low = endpoint ? words.select(reverse, words.integer(-1), zero) : zero;
      auto high = words.select(reverse, words.integer(n - 1), N);
      x = words.select(words.mask(words.less(x, zero)), words.plus(x, N), x);
      x = words.select(words.mask(words.less(x, low)), low, x);
      return words.select(words.mask(words.less(high, x)), high, x).low;
    };
    axis.start = clip(axis.first, false);
    Value limit = clip(axis.end, true);
    Pair raw = words.select(reverse, words.negate(axis.stride), axis.stride);
    auto step = words.select(words.mask(words.less(N, raw, true)), N, raw);
    axis.step = select(reverse, minus(zero.low, step.low), step.low);
    Value distance = select(reverse, minus(axis.start, limit), minus(limit, axis.start));
    if (m == 0) {
      reject(words.predicate(lt(zero.low, distance)));
      return success();
    }
    // m = ceil(distance / |stride|), without an integer divide.
    if (n <= INT32_MAX / m) {
      Value span = times(step.low, words.constant(m));
      require(words.predicate(lt(minus(span, step.low), distance)));
      reject(words.predicate(lt(span, distance)));
    } else {
      Pair width(distance, select(lt(distance, zero.low), words.constant(-1), zero.low));
      require(words.less(words.product(step, words.integer(m - 1)), width));
      reject(words.less(words.product(step, words.integer(m)), width));
    }
    return success();
  }

  Pair reversePrefix(const DeviceTensor &x, Shape sizes, int64_t start, int64_t end,
                     int64_t batch, int64_t time) {
    Dims groups;
    SmallVector<int32_t> positions(lanes);
    for (int64_t i = start; i < end; ++i) {
      auto coord = coordinates(i, sizes);
      groups.push_back(coord[batch]);
      positions[i - start] = coord[time];
    }
    auto length = inputs[1].read(e.moves, loc, groups);
    Value p = literal(positions);
    Value target = select(lt(p, length.low), minus(minus(length.low, one.low), p), p);
    return choose(x, sizes, time, start, end, target);
  }

  Pair choose(const DeviceTensor &x, Shape sizes, int64_t axis, int64_t start, int64_t end, Value target) {
    int64_t stride = 1;
    for (auto d : sizes.drop_front(axis + 1))
      stride *= d;
    Dims offsets;
    for (int64_t i = start; i < end; ++i)
      offsets.push_back((i / stride / sizes[axis]) * in[axis] * stride + i % stride);
    Pair result;
    for (int64_t k = 0; k < in[axis]; ++k) {
      auto v = x.read(e.moves, loc, offsets);
      result = k ? words.select(eq(target, words.constant(k)), v, result) : v;
      if (k + 1 < in[axis])
        for (auto &offset : offsets)
          offset += stride;
    }
    return result;
  }

  LogicalResult reverse(DeviceShape result, SmallVectorImpl<Pair> &output) {
    int64_t batch = params.integer("batch_axis", 1), time = params.integer("time_axis", 0);
    int64_t rank = in.size();
    if (batch < 0)
      batch += rank;
    if (time < 0)
      time += rank;
    if (batch < 0 || time < 0 || batch >= rank || time >= rank || batch == time || in != out ||
        inputs[1].capacity != in[batch] || in[time] > INT32_MAX)
      return op->emitOpError("invalid prefix reversal domain");
    for (int64_t i = 0; i < in[batch]; ++i) {
      auto length = read(1, i);
      reject(words.less(words.integer(in[time]), length, true));
    }
    for (int64_t start = 0; start < result.capacity; start += lanes)
      output.push_back(reversePrefix(inputs[0], in, start, std::min(start + lanes, result.capacity), batch, time));
    return success();
  }

  // For a fixed output size the leading displacement determines the
  // trailing displacement. Enumerate legal crops and padding together,
  // including negative leading displacement after a crop.
  struct Border {
    int64_t left, first, length;
    Value take;
  };
  using Borders = SmallVector<Border, 4>;
  SmallVector<Borders, 4> borders;
  StringRef mode;
  Pair fill;

  void boundary(Axis &axis, int64_t n, int64_t m) {
    auto &options = borders.emplace_back();
    Value accepted = zero.low;
    for (int64_t left = -n; left <= m; ++left) {
      int64_t right = m - n - left;
      int64_t first = std::max<int64_t>(-left, 0);
      int64_t length = n - first + std::min<int64_t>(right, 0);
      if (length < 0 || (!length && m && mode != "constant"))
        continue;
      Value valid = times(words.equal(axis.first, words.integer(left)), words.equal(axis.end, words.integer(right)));
      options.push_back({left, first, length, words.mask(valid)});
      accepted = plus(accepted, valid);
    }
    require(accepted);
  }

  Pair padWindow(const DeviceTensor &x, Shape sizes, int64_t axis, int64_t start, int64_t end) {
    int64_t stride = 1;
    for (auto d : sizes.drop_front(axis + 1))
      stride *= d;
    Pair out = fill;
    for (auto [left, first, length, take] : borders[axis]) {
      Dims offsets;
      SmallVector<bool> live(lanes, false);
      for (int64_t i = start; i < end; ++i) {
        auto row = i / stride, p = row % sizes[axis] - left - first;
        if (p < 0 || p >= length) {
          if (mode == "constant") {
            offsets.push_back(0);
            continue;
          }
          if (mode == "edge" || length == 1) {
            p = std::clamp<int64_t>(p, 0, length - 1);
          } else {
            int64_t period = mode == "wrap" ? length : (length - 1) * 2;
            p = ((p % period) + period) % period;
            if (p >= length)
              p = period - p;
          }
        }
        live[i - start] = true;
        offsets.push_back((row / sizes[axis] * in[axis] + first + p) * stride + i % stride);
      }
      if (!llvm::is_contained(live, true))
        continue;
      Pair sample = x.read(e.moves, loc, offsets);
      if (mode == "constant" && llvm::is_contained(ArrayRef<bool>(live).take_front(end - start), false)) {
        auto mask = VectorType::get({lanes}, b.getI1Type());
        Value use = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(mask, ArrayRef<bool>(live)));
        sample = words.select(use, sample, fill);
      }
      out = words.select(take, sample, out);
    }
    return out;
  }

  Pair sliceWindow(const DeviceTensor &x, Shape sizes, int64_t axis, int64_t start, int64_t end) {
    auto &a = axes[axis];
    int64_t stride = 1;
    for (auto d : sizes.drop_front(axis + 1))
      stride *= d;
    if (sizes[axis] == in[axis]) {
      // A full length, nonzero stride slice is identity or reversal.
      auto unchanged = x.at(start / lanes);
      if (sizes[axis] == 1)
        return unchanged;
      auto reversed = this->take(x, start, end, [&](int64_t i) {
        auto j = i / stride % sizes[axis];
        return i + (in[axis] - 1 - 2 * j) * stride;
      });
      return words.select(lt(a.step, zero.low), reversed, unchanged);
    }
    SmallVector<int32_t> coords(lanes, 0);
    for (int64_t i = start; i < end; ++i)
      coords[i - start] = i / stride % sizes[axis];
    Value target = plus(a.start, times(literal(coords), a.step));
    return choose(x, sizes, axis, start, end, target);
  }

  LogicalResult run(DeviceShape result, SmallVectorImpl<Pair> &output) {
    auto code = singleStep(op);
    if (inputs.size() < 2 || in.size() != out.size())
      return op->emitOpError("invalid traversal arguments");
    if (code == "reverse_prefix")
      return reverse(result, output);
    bool pad = code == "border";
    if (failed(bind(pad)))
      return failure();
    if (pad) {
      mode = params.text("mode", "constant");
      if (mode != "constant" && mode != "edge" && mode != "wrap" && mode != "reflect")
        return op->emitOpError("unsupported border policy");
      DeviceArithmetic math(b, loc, lanes, elem);
      fill = math.finish(math.zero());
      if (params.slot(2) >= 0) {
        auto &value = inputs[params.slot(2)];
        if (value.capacity != 1)
          return op->emitOpError("invalid constant fill");
        fill = value.read(e.moves, loc, Dims(lanes, 0));
      }
    }
    Dims order;
    for (auto [i, n] : llvm::enumerate(in)) {
      if (n > INT32_MAX || out[i] > INT32_MAX)
        return op->emitOpError("requires wider strided coordinates");
      if (pad)
        boundary(axes[i], n, out[i]);
      else if (failed(interval(axes[i], n, out[i])))
        return failure();
      order.push_back(i);
    }
    if (!result.capacity)
      return success();

    // Independent projections commute. Shrink before expanding so
    // intermediate storage never exceeds both endpoint capacities.
    llvm::stable_sort(order, [&](int64_t a, int64_t b) {
      return (out[a] - in[a]) < (out[b] - in[b]);
    });
    DeviceTensor current = inputs[0];
    Dims sizes(in);
    for (auto i : order) {
      sizes[i] = out[i];
      DeviceTensor next;
      next.capacity = llvm::is_contained(sizes, 0) ? 0 : 1;
      for (int64_t n : sizes)
        next.capacity *= n;
      for (int64_t start = 0; start < next.capacity; start += lanes) {
        int64_t end = std::min(start + lanes, next.capacity);
        next.append(pad ? padWindow(current, sizes, i, start, end) : sliceWindow(current, sizes, i, start, end));
      }
      current = std::move(next);
    }
    for (size_t i = 0; i < current.low.size(); ++i)
      output.push_back(current.at(i));
    return success();
  }
};
} // namespace

LogicalResult DeviceEmitter::strided(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                     SmallVectorImpl<DeviceValue> &output) {
  auto type = cast<RankedTensorType>(result.type);
  if (!type.hasStaticShape())
    return op->emitOpError("unresolved strided result");
  return Traversal(*this, op, inputs, type).run(result, output);
}
} // namespace tspc::ir
