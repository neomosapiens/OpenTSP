#include "DeviceViewCheck.h"
#include "SliceDomain.h"
#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include <cmath>
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
using Dims = SmallVector<int64_t>;
using Ref = std::pair<int64_t, int64_t>;

ArrayRef<int64_t> shape(const DeviceTensor &v) {
  return cast<RankedTensorType>(v.logical).getShape();
}

Dims sequence(int64_t n) {
  Dims values(n);
  std::iota(values.begin(), values.end(), 0);
  return values;
}

bool normalize(Dims &axes, int64_t rank) {
  SmallVector<bool> seen(rank, false);
  for (auto &axis : axes) {
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank || seen[axis])
      return false;
    seen[axis] = true;
  }
  return true;
}

// A projection is derived from the typed traversal, shape facts, optional
// argument positions and literal metadata. It maps one live result coordinate
// to a checked source operand and element. No payload value is read here.
struct Projection {
  DeviceParameters params;
  StringRef code;
  ArrayRef<DeviceTensor> inputs;
  ArrayRef<int64_t> in, out;
  int64_t axis = 0, base = 0, fill = -1;
  Dims indices, begin, step, cropped;
  SmallVector<double> scales;
  StringRef mode, coordinate, nearest;

  Projection(Operation *op, ArrayRef<DeviceTensor> inputs, ArrayRef<int64_t> out)
      : params(op, inputs), code(singleStep(op)), inputs(inputs), in(shape(inputs.front())), out(out) {}

  LogicalResult slice() {
    auto starts = params.integers(1), ends = params.integers(2);
    if (failed(starts) || failed(ends) || starts->size() != ends->size() || in.size() != out.size())
      return failure();
    FailureOr<Dims> axes = params.slot(3) >= 0 ? params.integers(3) : FailureOr<Dims>(sequence(starts->size()));
    FailureOr<Dims> strides = params.slot(4) >= 0 ? params.integers(4) : FailureOr<Dims>(Dims(starts->size(), 1));
    SliceDomain domain;
    if (failed(axes) || failed(strides) || !domain.init(in, *starts, *ends, *axes, *strides) ||
        out != ArrayRef<int64_t>(domain.size))
      return failure();
    begin = std::move(domain.first);
    step = std::move(domain.step);
    return success();
  }

  LogicalResult pad() {
    auto pads = params.integers(1);
    FailureOr<Dims> axes = params.slot(3) >= 0 ? params.integers(3) : FailureOr<Dims>(sequence(in.size()));
    if (failed(pads) || failed(axes) || pads->size() != 2 * axes->size() || !normalize(*axes, in.size()) ||
        in.size() != out.size())
      return failure();
    begin.assign(in.size(), 0);
    cropped.assign(in.begin(), in.end());
    Dims sizes(in);
    for (auto [i, a] : llvm::enumerate(*axes)) {
      int64_t left = (*pads)[i], right = (*pads)[i + axes->size()];
      __int128 inner = __int128(in[a]) + std::min<int64_t>(0, left) + std::min<int64_t>(0, right);
      if (inner < 0 || __int128(in[a]) + left + right != out[a])
        return failure();
      sizes[a] = out[a];
      begin[a] = left;
      cropped[a] = inner;
    }
    fill = params.slot(2);
    mode = params.text("mode", "constant");
    return success(out == ArrayRef<int64_t>(sizes) && (mode == "constant" || mode == "edge" || mode == "wrap" || mode == "reflect"));
  }

  LogicalResult resize() {
    if (params.text("mode", "nearest") != "nearest" || in.size() != out.size() ||
        params.integer("antialias", 0) || params.text("keep_aspect_ratio_policy", "stretch") != "stretch")
      return failure();
    coordinate = params.text("coordinate_transformation_mode", "half_pixel");
    nearest = params.text("nearest_mode", "round_prefer_floor");
    if (auto axes = params.list("axes"))
      indices.assign(axes.asArrayRef().begin(), axes.asArrayRef().end());
    else
      indices = sequence(in.size());
    if (!normalize(indices, in.size()))
      return failure();
    scales.assign(in.size(), 1.);
    if (params.slot(2) >= 0 && inputs[params.slot(2)].capacity) {
      auto bits = params.bits(2);
      if (failed(bits) || bits->size() != indices.size())
        return failure();
      for (auto [a, value] : llvm::zip_equal(indices, *bits))
        scales[a] = APFloat(APFloat::IEEEsingle(), APInt(32, value)).convertToDouble();
    } else {
      auto sizes = params.integers(3);
      if (failed(sizes) || sizes->size() != indices.size())
        return failure();
      for (auto [a, length] : llvm::zip_equal(indices, *sizes)) {
        if (length != out[a] || !in[a])
          return failure();
        scales[a] = double(length) / in[a];
      }
    }
    return success(llvm::all_of(scales, [](double value) { return value > 0 && std::isfinite(value); }));
  }

  LogicalResult spatial() {
    int64_t block = params.integer("blocksize", 0);
    bool expand = code == "channels_to_blocks";
    mode = params.text("mode", "DCR");
    if (in.size() != 4 || out.size() != 4 || block <= 0 || block > INT64_MAX / block ||
        (mode != "DCR" && mode != "CRD"))
      return failure();
    auto wide = expand ? out : in, deep = expand ? in : out;
    base = block;
    return success(deep[0] == wide[0] && __int128(wide[1]) * block * block == deep[1] &&
                   __int128(deep[2]) * block == wide[2] && __int128(deep[3]) * block == wide[3]);
  }

  LogicalResult repeat(DeviceEmitter &device, Location loc) {
    if (inputs.size() != 2)
      return failure();
    Dims expected, optionalOne;
    if (code == "periodic") {
      if (in.size() != out.size())
        return failure();
      for (auto [n, m] : llvm::zip_equal(in, out)) {
        if (n ? m % n != 0 : m != 0)
          return failure();
        expected.push_back(n ? m / n : -1);
      }
    } else if (code == "centered_border") {
      auto attr = params.list("axes");
      auto axes = attr ? Dims(attr.asArrayRef()) : sequence(in.size());
      if (in.size() != out.size() || !normalize(axes, in.size()))
        return failure();
      Dims target(in);
      begin.assign(in.size(), 0);
      cropped.assign(in.begin(), in.end());
      for (auto axis : axes) {
        target[axis] = out[axis];
        expected.push_back(out[axis]);
        begin[axis] = (out[axis] - in[axis]) / 2;
        cropped[axis] = std::min(in[axis], out[axis]);
      }
      if (out != ArrayRef<int64_t>(target))
        return failure();
      code = "border";
      mode = "constant";
    } else {
      auto rank = size_t(inputs[1].capacity);
      if (std::max(in.size(), rank) != out.size())
        return failure();
      for (auto [i, n] : llvm::enumerate(out)) {
        int64_t d = i + in.size() < out.size() ? 1 : in[i + in.size() - out.size()];
        if (i + rank < out.size()) {
          if (d != n)
            return failure();
          continue;
        }
        if (d != 1 && d != n)
          return failure();
        expected.push_back(n);
        optionalOne.push_back(d == n);
      }
    }
    auto known = params.integers(1);
    if (failed(known))
      return DeviceViewCheck(device, loc).lengths(inputs[1], expected, optionalOne);
    if (known->size() != expected.size())
      return failure();
    for (auto [i, d] : llvm::enumerate(*known))
      if (d < 0 || (expected[i] >= 0 && d != expected[i] && (optionalOne.empty() || !optionalOne[i] || d != 1)))
        return failure();
    return success();
  }

  LogicalResult prepare(int64_t start, DeviceEmitter &device, Location loc) {
    if (code == "blocks_to_channels" || code == "channels_to_blocks")
      return spatial();
    if (code == "broadcast" || code == "periodic" || code == "centered_border")
      return repeat(device, loc);
    if (code == "strided")
      return slice();
    if (code == "border")
      return pad();
    if (code == "resample")
      return resize();
    if (code == "permute") {
      if (auto perm = params.list("perm"))
        indices.assign(perm.asArrayRef().begin(), perm.asArrayRef().end());
      else {
        indices = sequence(in.size());
        std::reverse(indices.begin(), indices.end());
      }
      if (indices.size() != in.size() || in.size() != out.size() || !normalize(indices, in.size()))
        return failure();
      for (auto [i, j] : llvm::enumerate(indices))
        if (out[i] != in[j])
          return failure();
      return success();
    }
    if (code == "segment" || code == "partition") {
      Dims axes{params.integer("axis", 0)};
      if (!normalize(axes, in.size()) || in.size() != out.size())
        return failure();
      axis = axes.front();
      base = start;
      if (code == "partition")
        return success(base >= 0 && base <= in[axis] && out[axis] <= in[axis] - base);
      int64_t total = 0;
      for (auto &input : inputs) {
        auto sizes = shape(input);
        if (sizes.size() != in.size() || sizes[axis] > out[axis] - total)
          return failure();
        for (auto [i, size] : llvm::enumerate(sizes))
          if (i != size_t(axis) && size != out[i])
            return failure();
        total += sizes[axis];
      }
      return success(total == out[axis]);
    }
    return failure();
  }

  FailureOr<Ref> project(int64_t flat) const {
    auto dst = coordinates(flat, out);
    Dims src = dst;
    int64_t slot = 0;
    if (code == "strided") {
      for (auto [i, x] : llvm::enumerate(src))
        x = begin[i] + __int128(step[i]) * x;
    } else if (code == "permute") {
      for (auto [i, j] : llvm::enumerate(indices))
        src[j] = dst[i];
    } else if (code == "broadcast") {
      src.assign(dst.end() - in.size(), dst.end());
      for (auto [i, n] : llvm::enumerate(in))
        if (n == 1)
          src[i] = 0;
    } else if (code == "periodic") {
      for (auto [i, x] : llvm::enumerate(src))
        x %= in[i];
    } else if (code == "channels_to_blocks") {
      int64_t cell = (dst[2] % base) * base + dst[3] % base;
      src[1] = mode == "CRD" ? dst[1] * base * base + cell : cell * out[1] + dst[1];
      src[2] /= base;
      src[3] /= base;
    } else if (code == "blocks_to_channels") {
      int64_t cells = base * base;
      int64_t cell = mode == "CRD" ? dst[1] % cells : dst[1] / in[1];
      src[1] = mode == "CRD" ? dst[1] / cells : dst[1] % in[1];
      src[2] = dst[2] * base + cell / base;
      src[3] = dst[3] * base + cell % base;
    } else if (code == "segment") {
      while (slot < int64_t(inputs.size()) && src[axis] >= shape(inputs[slot])[axis]) {
        src[axis] -= shape(inputs[slot])[axis];
        ++slot;
      }
    } else if (code == "partition") {
      src[axis] += base;
    } else if (code == "border") {
      for (auto [i, x] : llvm::enumerate(src)) {
        int64_t length = cropped[i];
        x -= std::max<int64_t>(0, begin[i]);
        if (x < 0 || x >= length) {
          if (mode == "constant")
            return Ref{fill, 0};
          if (!length)
            return failure();
          if (mode == "edge" || length == 1) {
            x = std::clamp<int64_t>(x, 0, length - 1);
          } else {
            __int128 period = mode == "wrap" ? __int128(length) : 2 * __int128(length - 1);
            __int128 residue = (x % period + period) % period;
            x = residue < length ? residue : period - residue;
          }
        }
        x -= std::min<int64_t>(0, begin[i]);
      }
    } else if (code == "resample") {
      for (int64_t i : indices) {
        double x = dst[i], factor = scales[i];
        if (coordinate == "align_corners")
          x = out[i] <= 1 ? 0. : x * (in[i] - 1) / (out[i] - 1);
        else if (coordinate == "asymmetric")
          x /= factor;
        else if (coordinate == "half_pixel" || coordinate == "pytorch_half_pixel")
          x = coordinate == "pytorch_half_pixel" && out[i] <= 1 ? 0. : (x + .5) / factor - .5;
        else
          return failure();
        if (nearest == "ceil")
          x = std::ceil(x);
        else if (nearest == "floor")
          x = std::floor(x);
        else if (nearest == "round_prefer_floor")
          x = std::ceil(x - .5);
        else if (nearest == "round_prefer_ceil")
          x = std::floor(x + .5);
        else
          return failure();
        if (in[i] <= 0 || !std::isfinite(x))
          return failure();
        src[i] = x <= 0 ? 0 : x >= double(in[i] - 1) ? in[i] - 1 : int64_t(x);
      }
    }
    if (slot >= int64_t(inputs.size()))
      return failure();
    auto offset = flatten(src, shape(inputs[slot]));
    if (failed(offset))
      return failure();
    return Ref{slot, *offset};
  }
};
} // namespace

LogicalResult DeviceEmitter::project(Operation *op, ArrayRef<DeviceTensor> inputs, ArrayRef<DeviceShape> results,
                                     SmallVectorImpl<DeviceValue> &output) {
  auto loc = op->getLoc();
  auto code = singleStep(op);
  if (inputs.empty() || results.empty() || (results.size() != 1 && code != "partition"))
    return op->emitOpError("invalid projection arity");
  for (const auto &input : inputs)
    if (!cast<RankedTensorType>(input.logical).hasStaticShape())
      return op->emitOpError("requires a runtime operand projection for ") << code;
  if (code == "rotate_pairs" || code == "swish_gate" || code == "sigmoid_scale")
    return pairing(op, inputs, results.front(), output);
  if (code == "resample" || code == "scale_coordinates") {
    DeviceParameters params(op, inputs);
    auto coord = params.text("coordinate_transformation_mode", "half_pixel");
    bool simple = coord == "half_pixel" || coord == "pytorch_half_pixel" ||
                  coord == "asymmetric" || coord == "align_corners";
    bool literal = params.slot(2) >= 0 && inputs[params.slot(2)].capacity
                       ? succeeded(params.bits(2)) : succeeded(params.integers(3));
    if (code == "scale_coordinates" || !simple || !literal || params.integer("antialias", 0) ||
        params.text("mode", "nearest") != "nearest" ||
        params.text("keep_aspect_ratio_policy", "stretch") != "stretch")
      return resize(op, inputs, results.front(), output);
  }
  if (code == "strided" || code == "border" || code == "reverse_prefix") {
    DeviceParameters metadata(op, inputs);
    auto live = [&](unsigned i) { return metadata.slot(i) >= 0 && failed(metadata.integers(i)); };
    if (code == "reverse_prefix" || live(1) || live(3) || (code == "strided" && (live(2) || live(4))))
      return strided(op, inputs, results.front(), output);
  }
  if (code == "reinterpret_bits") {
    auto input = cast<RankedTensorType>(inputs[0].logical);
    auto target = cast<RankedTensorType>(results[0].type);
    auto from = input.getElementType(), to = target.getElementType();
    auto bytes = [](Type t) { return (t.getIntOrFloatBitWidth() + 7) / 8; };
    if (input.getShape() != target.getShape() || bytes(from) != bytes(to))
      return op->emitOpError("inconsistent bit view");
    if (from != to && (from.isF16() || to.isF16()))
      return op->emitOpError("BitCast between FLOAT16 and another type is not supported, "
                             "because the device cannot read the bits of a FLOAT16 NaN");
    DeviceWords words(b, loc, lanes);
    for (size_t i = 0; i < inputs[0].low.size(); ++i) {
      auto value = inputs[0].at(i);
      if (from != to && (from.isF32() || to.isF32()))
        value.low = arith::BitcastOp::create(b, loc, VectorType::get({lanes}, to.isF32() ? to : b.getI32Type()),
                                             value.low);
      if (auto elem = dyn_cast<IntegerType>(to))
        value = words.truncate(elem, value);
      else if (to.isBF16() && from != to) // a bf16 word holds its 16 bits unsigned; a 16-bit integer is sign-extended
        value.low = arith::AndIOp::create(b, loc, value.low, words.constant(0xFFFF));
      output.push_back(value);
    }
    return success();
  }
  if (code == "flatten" || code == "drop_units" || code == "insert_units") {
    if (inputs[0].capacity != results.front().capacity)
      return op->emitOpError("linear view changes volume");
    if (inputs.size() > 1 && failed(DeviceParameters(op, inputs).integers(1))) {
      auto large = shape(inputs.front());
      auto small = cast<RankedTensorType>(results.front().type).getShape();
      if (code == "insert_units")
        std::swap(large, small);
      if (failed(DeviceViewCheck(*this, loc).units(inputs[1], large, small)))
        return op->emitOpError("inconsistent unit axis count");
    }
    for (size_t i = 0; i < inputs[0].low.size(); ++i)
      output.push_back(inputs[0].at(i));
    return success();
  }
  Dims lengths;
  if (code == "partition" && inputs.size() > 1) {
    auto sizes = DeviceParameters(op, inputs).integers(1);
    if (succeeded(sizes)) {
      lengths = std::move(*sizes);
    } else {
      Dims axis{DeviceParameters(op).integer("axis", 0)};
      auto rank = shape(inputs[0]).size();
      if (!normalize(axis, rank))
        return op->emitOpError("invalid split axis");
      for (auto &result : results) {
        auto t = cast<RankedTensorType>(result.type);
        if (!t.hasStaticShape() || t.getShape().size() != rank)
          return op->emitOpError("unresolved partition length");
        lengths.push_back(t.getDimSize(axis.front()));
      }
      if (failed(DeviceViewCheck(*this, loc).lengths(inputs[1], lengths)))
        return op->emitOpError("invalid partition parameter");
    }
    if (lengths.size() != results.size())
      return op->emitOpError("partition requires a size for every output");
  }
  SmallVector<DeviceTensor, 2> sources(inputs);
  int64_t base = 0;
  for (auto [ordinal, result] : llvm::enumerate(results)) {
    auto type = cast<RankedTensorType>(result.type);
    if (!type.hasStaticShape())
      return op->emitOpError("requires a runtime result projection for ") << code;
    Projection plan(op, inputs, type.getShape());
    if (code == "pack")
      plan.code = "segment";
    if (failed(plan.prepare(base, *this, loc)))
      return op->emitOpError("inconsistent or unavailable projection metadata for ") << code;
    if (code == "partition") {
      if (!lengths.empty() && lengths[ordinal] != plan.out[plan.axis])
        return op->emitOpError("partition length disagrees with result");
      base += plan.out[plan.axis];
      if (ordinal + 1 == results.size() && base != plan.in[plan.axis])
        return op->emitOpError("partition does not cover source");
    }
    if (plan.code == "border" && plan.mode == "constant" && plan.fill < 0) {
      Type elem = type.getElementType();
      auto vec = VectorType::get({lanes}, elem.isInteger() || elem.isF64() || elem.isBF16() ? b.getI32Type() : elem);
      Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(vec));
      plan.fill = sources.size();
      auto &fill = sources.emplace_back();
      fill.capacity = 1;
      fill.append({zero, elem.isInteger(64) || elem.isF64() ? zero : Value()});
    }
    llvm::DenseMap<SmallVector<Ref>, DeviceValue> repeats;
    for (int64_t start = 0; start < result.capacity; start += lanes) {
      SmallVector<Ref> refs;
      for (int64_t j = 0; j < std::min(lanes, result.capacity - start); ++j) {
        auto ref = plan.project(start + j);
        if (failed(ref) || ref->first < 0 || ref->first >= int64_t(sources.size()) ||
            ref->second < 0 || ref->second >= sources[ref->first].capacity)
          return op->emitOpError("no valid projection for result ") << ordinal << " at " << start + j;
        refs.push_back(*ref);
      }
      if (code == "periodic" || code == "broadcast") {
        auto &window = repeats[refs];
        if (!window.low)
          window = assemble(loc, sources, refs);
        output.push_back(window);
      } else {
        output.push_back(assemble(loc, sources, refs));
      }
    }
  }
  return success();
}

LogicalResult DeviceEmitter::diagonal(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                      SmallVectorImpl<DeviceValue> &output) {
  auto type = cast<RankedTensorType>(result.type);
  auto loc = op->getLoc();
  bool eye = singleStep(op) == "diagonal_indicator";
  if (inputs.empty() || !type.hasStaticShape() || type.getRank() < 2 || (eye && type.getRank() != 2) ||
      shape(inputs[0]) != type.getShape())
    return op->emitOpError("invalid diagonal matrix shape");
  DeviceWords words(b, loc, lanes);
  DeviceParameters params(op);
  DeviceValue k;
  if (inputs.size() == 2) {
    if (inputs[1].capacity != 1)
      return op->emitOpError("expected scalar diagonal offset");
    auto raw = inputs[1].read(moves, loc, Dims(lanes, 0));
    auto offset = words.convert(op, cast<RankedTensorType>(inputs[1].logical).getElementType(), b.getI64Type(), raw);
    if (failed(offset))
      return failure();
    k = *offset;
  } else {
    k = words.integer(params.integer("k", 0));
  }
  bool upper = params.integer("upper", 1);
  DeviceArithmetic math(b, loc, lanes, type.getElementType());
  auto empty = math.finish(math.zero());
  auto one = eye ? math.finish(math.one()) : DeviceValue();
  int64_t rows = type.getDimSize(type.getRank() - 2), cols = type.getShape().back();
  auto vec = VectorType::get({lanes}, b.getI32Type());
  auto word = [&](ArrayRef<int32_t> items) -> Value {
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vec, items));
  };
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    SmallVector<int32_t> low(lanes), high(lanes);
    for (int64_t i = start; i < std::min(start + lanes, result.capacity); ++i) {
      int64_t delta = i % cols - i / cols % rows;
      low[i - start] = int32_t(delta);
      high[i - start] = int32_t(uint64_t(delta) >> 32);
    }
    DeviceValue diagonal(word(low), word(high));
    if (eye) {
      output.push_back(words.select(words.mask(words.equal(diagonal, k)), one, empty));
    } else {
      Value discard = upper ? words.less(diagonal, k) : words.less(k, diagonal);
      output.push_back(words.select(words.mask(discard), empty, inputs[0].at(start / lanes)));
    }
  }
  return success();
}
} // namespace tspc::ir
