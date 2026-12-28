#include "DeviceArithmetic.h"
#include "DeviceAxes.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include "tspc/Tile/TileOps.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include <cmath>
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
using Dims = SmallVector<int64_t>;

struct Slice {
  Dims axes, sizes, surviving, output;
  int64_t elements = 1;
  bool retain = false;

  LogicalResult bind(const DeviceParameters &p, ArrayRef<int64_t> in, ArrayRef<int64_t> out,
                     bool index, bool same, bool scan, bool suffix, std::optional<ArrayRef<int64_t>> live) {
    retain = same || p.integer("keepdims", 1);
    if (live) {
      axes.assign(live->begin(), live->end());
    } else if (index) {
      axes.push_back(p.integer("axis", 0));
    } else if (same && !scan) {
      // Before opset 13 the axis starts a flattened suffix.
      const int64_t rank = in.size(), first = p.integer("axis", suffix ? 1 : -1);
      axes.push_back(first);
      if (suffix)
        for (int64_t axis = (first < 0 ? first + rank : first) + 1; axis < rank; ++axis)
          axes.push_back(axis);
    } else if (p.slot(1) >= 0) {
      auto values = p.integers(1);
      if (failed(values))
        return failure();
      axes = std::move(*values);
    } else if (auto values = p.list("axes")) {
      axes.assign(values.asArrayRef().begin(), values.asArrayRef().end());
    }
    if (scan && axes.size() != 1)
      return failure();
    if (axes.empty() && !p.integer("noop_with_empty_axes", 0)) {
      axes.resize(in.size());
      std::iota(axes.begin(), axes.end(), 0);
    }
    for (int64_t &axis : axes) {
      if (axis < 0)
        axis += int64_t(in.size());
      if (axis < 0 || axis >= int64_t(in.size()))
        return failure();
    }
    llvm::sort(axes);
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end())
      return failure();
    auto &expected = output;
    for (auto [axis, n] : llvm::enumerate(in)) {
      if (llvm::is_contained(axes, int64_t(axis))) {
        sizes.push_back(n);
        if (!n)
          elements = 0;
        if (retain)
          expected.push_back(same ? n : 1);
      } else {
        surviving.push_back(axis);
        expected.push_back(n);
      }
    }
    for (int64_t n : sizes) {
      if (n && elements > INT64_MAX / n)
        return failure();
      elements *= n;
    }
    if (out.size() != expected.size())
      return failure();
    for (auto [actual, bound] : llvm::zip_equal(expected, out))
      if (!ShapedType::isDynamic(bound) && actual != bound)
        return failure();
    return success();
  }

  Dims origin(ArrayRef<int64_t> dst) const {
    Dims source(surviving.size() + axes.size(), 0);
    for (auto [i, axis] : llvm::enumerate(surviving))
      source[axis] = dst[retain ? axis : i];
    return source;
  }
};

// Evaluate binary64 exp over a full vector of terms, then restore the
// original left-to-right addition order for each reduction. Packing is
// private to this traversal, including on a partial final output window.
LogicalResult doubleLogSumExp(DeviceEmitter &device, Operation *op, const DeviceTensor &source,
                             const Slice &slice, DeviceShape result, SmallVectorImpl<DeviceValue> &output) {
  auto loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceDouble fp(device.b, loc, lanes);
  DeviceWords words(device.b, loc, lanes);
  auto shape = cast<RankedTensorType>(source.logical).getShape();
  auto one = words.integer(INT64_C(0x3ff0000000000000));
  Type scalar = cast<RankedTensorType>(source.logical).getElementType(), real = device.b.getF64Type();
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t live = std::min(lanes, result.capacity - start);
    SmallVector<Dims> origins;
    for (int64_t i = 0; i < live; ++i)
      origins.push_back(slice.origin(coordinates(start + i, slice.output)));
    auto pack = [&](int64_t begin, int64_t end) -> FailureOr<DeviceValue> {
      Dims offsets;
      for (int64_t j = begin; j < end; ++j) {
        auto indices = coordinates(j, slice.sizes);
        for (auto &src : origins) {
          for (auto [axis, index] : llvm::zip_equal(slice.axes, indices))
            src[axis] = index;
          auto flat = flatten(src, shape);
          if (failed(flat))
            return op->emitOpError("invalid log-sum-exp coordinate");
          offsets.push_back(*flat);
        }
      }
      return words.convert(op, scalar, real, source.read(device.moves, loc, offsets));
    };
    auto peak = words.integer(INT64_MIN + INT64_C(0x7ff0000000000000));
    for (int64_t j = 0; j < slice.elements; ++j) {
      auto x = pack(j, j + 1);
      if (failed(x))
        return failure();
      auto higher = fp.scalar(op, "max", {peak, *x});
      if (failed(higher))
        return failure();
      peak = *higher;
    }
    DeviceTensor peaks;
    peaks.append(peak);
    auto mass = words.integer(0);
    for (int64_t j = 0; j < slice.elements;) {
      int64_t count = std::min(lanes / live, slice.elements - j);
      auto x = pack(j, j + count);
      if (failed(x))
        return failure();
      Dims repeat;
      for (int64_t k = 0; k < live * count; ++k)
        repeat.push_back(k % live);
      auto repeated = peaks.read(device.moves, loc, repeat);
      DeviceTensor terms;
      auto scaled = fp.exp(fp.add(*x, repeated, true));
      terms.append(words.select(words.mask(words.equal(repeated, *x)), one, scaled));
      for (int64_t k = 0; k < count; ++k) {
        Dims offsets(live);
        std::iota(offsets.begin(), offsets.end(), k * live);
        mass = fp.add(mass, terms.read(device.moves, loc, offsets));
      }
      j += count;
    }
    auto value = words.convert(op, real, scalar, fp.add(peak, fp.log(mass)));
    if (failed(value))
      return failure();
    output.push_back(*value);
  }
  return success();
}

LogicalResult integerMean(DeviceEmitter &device, Operation *op, const DeviceTensor &source,
                          const Slice &slice, DeviceShape result, SmallVectorImpl<DeviceValue> &output) {
  auto &b = device.b;
  auto &moves = device.moves;
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  auto input = cast<RankedTensorType>(source.logical);
  auto type = cast<RankedTensorType>(result.type);
  auto scalar = cast<IntegerType>(input.getElementType());
  if (slice.elements <= 0)
    return op->emitOpError("cannot compute integer mean of an empty slice");
  DeviceWords words(b, loc, lanes);
  auto wideTy = IntegerType::get(
      b.getContext(), 64, scalar.isUnsigned() ? IntegerType::Unsigned : IntegerType::Signless);
  auto shape = input.getShape();
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t live = std::min(lanes, result.capacity - start);
    SmallVector<Dims> origins;
    for (int64_t i = 0; i < live; ++i)
      origins.push_back(slice.origin(coordinates(start + i, type.getShape())));
    DeviceValue acc = words.integer(0);
    for (int64_t j = 0; j < slice.elements; ++j) {
      auto point = coordinates(j, slice.sizes);
      Dims offsets;
      for (auto &src : origins) {
        for (auto [axis, idx] : llvm::zip_equal(slice.axes, point))
          src[axis] = idx;
        auto flat = flatten(src, shape);
        if (failed(flat))
          return op->emitOpError("invalid integer mean coordinate");
        offsets.push_back(*flat);
      }
      DeviceValue raw = source.read(moves, loc, offsets);
      auto wideVal = words.convert(op, scalar, wideTy, raw);
      if (failed(wideVal))
        return failure();
      acc = words.plus(acc, *wideVal);
    }
    DeviceValue quotient = words.divide(acc, words.integer(slice.elements), wideTy,
                                        /*remainder=*/false, /*fmod=*/false);
    output.push_back(words.truncate(scalar, quotient));
  }
  return success();
}

LogicalResult lowerSlice(DeviceEmitter &device, Operation *op, const DeviceTensor &source,
                         const Slice &slice, DeviceShape result, SmallVectorImpl<DeviceValue> &output) {
  auto &b = device.b;
  auto &moves = device.moves;
  auto lanes = device.lanes;
  auto code = singleStep(op);
  auto loc = op->getLoc();
  DeviceParameters params(op);
  auto input = cast<RankedTensorType>(source.logical);
  auto type = cast<RankedTensorType>(result.type);
  Type scalar = input.getElementType();
  DeviceArithmetic math(b, loc, lanes, scalar);
  DeviceWords words(b, loc, lanes);
  const bool index = code == "arg_min" || code == "arg_max";
  const bool marker = code == "mark_first_maximum";
  const bool min = code == "minimum" || code == "arg_min";
  const bool extremum = min || index || marker || code == "maximum";
  const bool scan = code == "prefix_sum" || code == "prefix_product";
  const bool logExp = code == "log_exp_sum";
  const bool product = code == "product" || code == "prefix_product";
  const bool reverse = scan && params.integer("reverse", 0);
  const bool exclusive = scan && params.integer("exclusive", 0);
  const bool last = index && params.integer("select_last_index", 0);
  if (!extremum && !scan && !product && !logExp && code != "sum" && code != "absolute_sum" && code != "sum_squares" &&
      code != "mean" && code != "log_sum" && code != "root_sum_squares")
    return op->emitOpError("missing device fold for ") << code;
  // Without axes only the accumulation is the identity. The steps around it still apply.
  const bool composite = llvm::is_contained({"absolute_sum", "sum_squares", "root_sum_squares", "log_sum"}, code);
  if (slice.axes.empty() && params.integer("noop_with_empty_axes", 0) && !composite) {
    for (size_t j = 0; j < source.low.size(); ++j)
      output.push_back(source.at(j));
    return success();
  }
  const auto integer = dyn_cast<IntegerType>(scalar);
  const bool isUnsigned = integer && (integer.isUnsigned() || integer.getWidth() == 1);
  if ((scalar.isF64() || (integer && integer.getWidth() > 1)) && logExp)
    return doubleLogSumExp(device, op, source, slice, result, output);
  if (code == "mean" && scalar.isInteger() && !scalar.isInteger(1))
    return integerMean(device, op, source, slice, result, output);
  if (!math.supported() && !scalar.isF64() && !(integer && extremum))
    return op->emitOpError("missing reduction precision for ") << code;
  DeviceDouble dp(b, loc, lanes);
  auto real = b.getF64Type();
  if (extremum && !slice.elements && result.capacity) {
    if (index || marker)
      return op->emitOpError("cannot choose a position from an empty set");
    DeviceValue identity;
    if (integer) {
      unsigned width = integer.getWidth();
      uint64_t largest = llvm::maskTrailingOnes<uint64_t>(isUnsigned ? width : width - 1);
      int64_t value = int64_t(min ? largest : isUnsigned ? 0 : ~largest);
      identity = width == 64 ? words.integer(value) : DeviceValue(words.constant(int32_t(value)));
    } else if (scalar.isF64()) {
      identity = words.integer(min ? INT64_C(0x7ff0000000000000) : INT64_MIN + INT64_C(0x7ff0000000000000));
    } else {
      identity = math.finish(math.constant(min ? INFINITY : -INFINITY));
    }
    output.append((result.capacity + lanes - 1) / lanes, identity);
    return success();
  }
  auto below = [&](DeviceValue x, DeviceValue y) {
    return scalar.isF64() ? dp.compare("lt", x, y) : words.less(x, y, isUnsigned);
  };
  auto equal = [&](DeviceValue x, DeviceValue y) {
    return scalar.isF64() ? dp.compare("eq", x, y) : words.equal(x, y);
  };
  auto zero = math.zero();
  auto one = product || marker || logExp ? math.one() : DeviceValue();
  if (code == "sum" && !scan && !marker && !index && result.capacity == 1 && slice.surviving.empty() &&
      slice.elements >= 8 * lanes && source.high.empty() && (scalar.isF32() || scalar.isInteger(32))) {
    int64_t fullChunks = slice.elements / lanes;
    int64_t rem = slice.elements % lanes;
    int64_t neededChunks = fullChunks + (rem > 0 ? 1 : 0);
    if (int64_t(source.low.size()) >= neededChunks && fullChunks >= 1) {
      auto addVec = [&](Value lhs, Value rhs) -> Value {
        if (scalar.isF32())
          return arith::AddFOp::create(b, loc, lhs, rhs);
        return arith::AddIOp::create(b, loc, lhs, rhs);
      };
      Value acc = source.low[0];
      for (int64_t c = 1; c < fullChunks; ++c)
        acc = addVec(acc, source.low[size_t(c)]);
      if (rem > 0) {
        Value masked = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, rem),
                                               source.low[size_t(fullChunks)], zero.low);
        acc = addVec(acc, masked);
      }
      for (int64_t stride = 1; stride < lanes; stride *= 2) {
        Value right = tile::ShiftOp::create(b, loc, acc.getType(), acc, -stride);
        acc = addVec(acc, right);
      }
      output.push_back(DeviceValue(acc));
      return success();
    }
  }
  // The value and, for `index` and `marker`, what it selects. Of equal values the first or the last one stays.
  using Parts = DeviceEmitter::Parts;
  auto combine = [&](const Parts &left, const Parts &right) -> Parts {
    if (!extremum)
      return {product ? math.mul(left[0], right[0]) : math.add(left[0], right[0])};
    DeviceValue x = right[0], kept = left[0];
    Value advance = min ? below(x, kept) : below(kept, x);
    if (last)
      advance = arith::AddIOp::create(b, loc, advance, equal(x, kept));
    if (isa<FloatType>(scalar)) {
      Value finiteOrInf = equal(x, x);
      advance = arith::SelectOp::create(b, loc, words.mask(finiteOrInf), advance,
                                        last ? words.constant(1) : equal(kept, kept));
    }
    auto choose = words.mask(advance);
    Parts chosen{words.select(choose, x, kept)};
    if (left.size() > 1)
      chosen.push_back(words.select(choose, right[1], left[1]));
    return chosen;
  };
  // What a sum or a product takes from an element.
  auto prepare = [&](DeviceValue x) -> FailureOr<DeviceValue> {
    if (code == "sum_squares" || code == "root_sum_squares")
      return math.mul(x, x);
    if (code != "absolute_sum" || isUnsigned)
      return x;
    if (scalar.isF64()) {
      x.high = arith::AndIOp::create(b, loc, x.high, words.constant(INT32_MAX));
    } else if (scalar.isInteger()) {
      DeviceValue neg;
      if (x.high) {
        auto wide = words.wide(op, "neg", {x});
        if (failed(wide))
          return failure();
        neg = *wide;
      } else {
        neg.low = arith::SubIOp::create(b, loc, zero.low, x.low);
      }
      x = words.select(words.mask(words.less(x, zero)), neg, x);
    } else {
      x.low = math::AbsFOp::create(b, loc, x.low);
    }
    return x;
  };
  // Without a scan, a marker or running state, every cell is a tree of its elements.
  SmallVector<Parts> folded;
  if (!scan && !marker && !logExp && slice.elements && result.capacity) {
    Dims cells, members;
    for (int64_t cell = 0; cell < result.capacity; ++cell) {
      auto flat = flatten(slice.origin(coordinates(cell, type.getShape())), input.getShape());
      if (failed(flat))
        return op->emitOpError("invalid reduction coordinate");
      cells.push_back(*flat);
    }
    for (int64_t j = 0; j < slice.elements; ++j) {
      Dims point(input.getRank(), 0);
      for (auto [axis, x] : llvm::zip_equal(slice.axes, coordinates(j, slice.sizes)))
        point[axis] = x;
      auto flat = flatten(point, input.getShape());
      if (failed(flat))
        return op->emitOpError("invalid reduction coordinate");
      members.push_back(*flat);
    }
    bool valid = true;
    auto at = [&](int64_t cell, int64_t j) { return cells[cell] + members[j]; };
    auto leaf = [&](DeviceEmitter::Members points) {
      Dims offsets, positions(lanes, 0);
      for (auto [lane, point] : llvm::enumerate(points)) {
        offsets.push_back(at(point.first, point.second));
        positions[lane] = point.second;
      }
      auto x = math.extend(source.read(moves, loc, offsets));
      auto term = extremum ? FailureOr<DeviceValue>(x) : prepare(x);
      valid &= succeeded(term);
      Parts parts{valid ? *term : x};
      if (index)
        parts.push_back(words.integers(positions));
      return parts;
    };
    folded = device.foldMembers(loc, result.capacity, slice.elements, at, leaf, combine, scalar.isF64() ? 32 : 1);
    if (!valid)
      return failure();
  }
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t live = std::min(lanes, result.capacity - start);
    SmallVector<Dims> origins;
    Dims positions;
    for (int64_t i = 0; i < live; ++i) {
      auto dst = coordinates(start + i, type.getShape());
      origins.push_back(slice.origin(dst));
      if (scan || marker) {
        int64_t position = 0;
        for (auto [axis, n] : llvm::zip_equal(slice.axes, slice.sizes))
          position = position * n + dst[axis];
        positions.push_back(position);
      }
    }
    DeviceValue acc = product ? one : zero;
    DeviceValue peak = logExp ? math.constant(-INFINITY) : DeviceValue();
    DeviceValue selection;
    auto extreme = balancedFold<Parts>(combine);
    for (int64_t t = 0; folded.empty() && t < slice.elements; ++t) {
      int64_t j = reverse ? slice.elements - 1 - t : t;
      auto point = coordinates(j, slice.sizes);
      Dims offsets;
      for (auto &src : origins) {
        for (auto [axis, x] : llvm::zip_equal(slice.axes, point))
          src[axis] = x;
        auto flat = flatten(src, input.getShape());
        if (failed(flat))
          return op->emitOpError("invalid reduction coordinate");
        offsets.push_back(*flat);
      }
      auto x = math.extend(source.read(moves, loc, offsets));
      Value mask;
      if (marker || scan) {
        SmallVector<bool> include(lanes, false);
        for (auto [i, at] : llvm::enumerate(positions))
          include[i] = marker ? j == at : j == at ? !exclusive : reverse ? j > at : j < at;
        auto m = VectorType::get({lanes}, b.getI1Type());
        mask = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(m, ArrayRef<bool>(include)));
      }
      if (marker) {
        extreme.add({x, words.select(mask, one, zero)});
        continue;
      }
      if (logExp) {
        // Store the accumulated mass relative to the greatest value so
        // far. When it changes, rescale the prefix instead of the next
        // term. Equal infinities have a unit ratio, not exp(inf - inf).
        Value advance = words.mask(words.less(peak, x));
        Value delta = arith::SubFOp::create(b, loc, x.low, peak.low);
        Value magnitude = math::AbsFOp::create(b, loc, delta);
        Value ratio = math::ExpOp::create(b, loc, arith::NegFOp::create(b, loc, magnitude));
        auto scale = words.select(words.mask(words.equal(peak, x)), one, ratio);
        acc = words.select(advance, math.add(math.mul(acc, scale), one), math.add(acc, scale));
        peak = words.select(advance, x, peak);
        continue;
      }
      acc = words.select(mask, product ? math.mul(acc, x) : math.add(acc, x), acc);
    }
    if (marker) {
      selection = extreme.finish()[1];
    } else if (!folded.empty()) {
      const Parts &value = folded[start / lanes];
      if (extremum)
        acc = value[0];
      else
        acc = product ? math.mul(acc, value[0]) : math.add(acc, value[0]);
      if (index)
        selection = value[1];
    }
    if (code == "mean" || code == "root_sum_squares" || code == "log_sum") {
      if (integer || scalar.isF64()) {
        // The integer sum wraps in its own type. The root and the logarithm are truncated toward zero.
        auto value = words.convert(op, scalar, real, acc);
        if (failed(value))
          return failure();
        auto count = words.integer(llvm::bit_cast<int64_t>(double(slice.elements)));
        auto finished = code == "mean" ? dp.product(*value, count, /*divide=*/true)
                        : code == "log_sum" ? dp.log(*value) : dp.sqrt(*value);
        value = words.convert(op, real, scalar, finished);
        if (failed(value))
          return failure();
        acc = *value;
      } else {
        DeviceFloat fp(b, loc, lanes);
        acc = code == "mean" ? fp.divide(acc.low, fp.constant(slice.elements))
              : code == "log_sum" ? fp.log(acc.low) : fp.sqrt(acc.low);
      }
    }
    if (logExp)
      acc = math.add(peak, DeviceFloat(b, loc, lanes).log(acc.low));
    output.push_back(index ? selection : math.finish(marker ? selection : acc));
  }
  return success();
}
} // namespace

LogicalResult DeviceEmitter::fold(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                 SmallVectorImpl<DeviceValue> &output, SmallVectorImpl<DeviceValue> &dimensions) {
  const auto &source = inputs.front();
  auto in = cast<RankedTensorType>(source.logical);
  auto out = cast<RankedTensorType>(result.type);
  if (!in.hasStaticShape())
    return op->emitOpError("unresolved reduction input domain");
  auto loc = op->getLoc();
  DeviceWords words(b, loc, lanes);
  DeviceParameters params(op);
  auto code = singleStep(op);
  if (code.empty() || code == "log_probability")
    return probability(op, source, result, output);
  bool index = code == "arg_min" || code == "arg_max";
  bool scan = code == "prefix_sum" || code == "prefix_product";
  bool same = scan || code == "mark_first_maximum";
  bool suffix = cast<kernel::FoldOp>(op).getProgram().getAs<IntegerAttr>("revision").getInt() < 13;
  auto axis = params.slot(1);
  bool live = axis >= 0 && !index && (scan || !same) && failed(params.integers(1));
  if (!live && out.hasStaticShape()) {
    Slice slice;
    if (failed(slice.bind(params, in.getShape(), out.getShape(), index, same, scan, suffix, std::nullopt)))
      return op->emitOpError("invalid or runtime fold domain for ") << code;
    return lowerSlice(*this, op, source, slice, result, output);
  }

  // Every alternative writes to the same ordered output windows. Match
  // the full axis set before accepting a result, including an empty one.
  auto elem = out.getElementType();
  auto vec = VectorType::get({lanes}, elem.isInteger() || elem.isF64() || elem.isBF16() ? b.getI32Type() : elem);
  Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(vec));
  DeviceValue pad(zero, (elem.isInteger(64) || elem.isF64()) ? zero : Value());
  output.assign((result.capacity + lanes - 1) / lanes, pad);
  if (!out.hasStaticShape())
    dimensions.assign(out.getRank(), words.integer(0));
  Value matched = words.constant(0);
  bool emitted = false, error = false;
  auto visit = [&](ArrayRef<int64_t> axes, Value active) {
    if (error)
      return;
    Slice slice;
    std::optional<ArrayRef<int64_t>> choice;
    if (live)
      choice = axes;
    if (failed(slice.bind(params, in.getShape(), out.getShape(), index, same, scan, suffix, choice)))
      return;
    auto type = RankedTensorType::get(slice.output, elem);
    int64_t count = llvm::is_contained(slice.output, 0) ? 0 : 1;
    for (int64_t size : slice.output) {
      if (size && count > result.capacity / size) {
        error = true;
        op->emitOpError("reduction exceeds the physical result capacity");
        return;
      }
      count *= size;
    }
    SmallVector<DeviceValue> values;
    if (failed(lowerSlice(*this, op, source, slice, {type, count}, values))) {
      error = true;
      return;
    }
    emitted = true;
    matched = arith::AddIOp::create(b, loc, matched, active);
    auto mask = words.mask(active);
    for (auto [i, value] : llvm::enumerate(values)) {
      int64_t remaining = count - int64_t(i) * lanes;
      if (remaining < lanes && count < result.capacity)
        value = words.select(laneMask(loc, 0, remaining), value, pad);
      output[i] = words.select(mask, value, output[i]);
    }
    for (auto [i, dim] : llvm::enumerate(dimensions))
      dim = words.select(mask, words.integer(slice.output[i]), dim);
  };
  if (live) {
    DeviceAxes domain(*this, loc, in.getRank(), inputs[axis]);
    domain.subsets(visit);
  } else {
    visit({}, words.constant(1));
  }
  if (error)
    return failure();
  if (!emitted)
    return op->emitOpError("no axis set compatible with the output shape");
  if (live && inputs[axis].capacity)
    status.include(b, loc, words.equal(matched, words.constant(0)), 1, 2);
  return success();
}
} // namespace tspc::ir
