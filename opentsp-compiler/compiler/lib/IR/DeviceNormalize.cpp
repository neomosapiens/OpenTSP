#include "DeviceArithmetic.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"
#include "tspc/IR/Facts.h"
#include "llvm/ADT/APFloat.h"

using namespace mlir;
namespace tspc::ir {
namespace {
using Shape = ArrayRef<int64_t>;
using Dims = SmallVector<int64_t>;

// Partition the index space into equally sized statistics slices.
// A coordinate has two mixed-radix projections. The cell selects the
// statistics and the member identifies an input inside that cell.
struct Slices {
  Shape shape;
  Dims kept, reduced;
  int64_t cells = 1, members = 1;

  LogicalResult resolve(Shape input, Dims counts) {
    shape = input;
    kept = std::move(counts);
    for (auto [n, k] : llvm::zip_equal(shape, kept)) {
      if (k < 0 || (k == 0 && n) || (k && n % k) || (k && cells > INT64_MAX / k))
        return failure();
      cells *= k;
      int64_t r = k ? n / k : 1;
      if (r && members > INT64_MAX / r)
        return failure();
      members *= r;
      reduced.push_back(r);
    }
    return success();
  }

  int64_t position(int64_t cell, int64_t member) const {
    int64_t flat = 0, stride = 1;
    for (size_t i = shape.size(); i--;) {
      flat += ((cell % kept[i]) * reduced[i] + member % reduced[i]) * stride;
      stride *= shape[i];
      cell /= kept[i];
      member /= reduced[i];
    }
    return flat;
  }
  int64_t cell(int64_t flat) const {
    int64_t result = 0, stride = 1;
    for (size_t i = shape.size(); i--;) {
      result += flat % shape[i] / reduced[i] * stride;
      stride *= kept[i];
      flat /= shape[i];
    }
    return result;
  }
};

bool compatible(Shape in, Shape out) {
  if (in.size() > out.size())
    return false;
  for (auto [a, b] : llvm::zip_equal(in, out.take_back(in.size())))
    if (a != 1 && a != b)
      return false;
  return true;
}

int64_t broadcast(Shape in, Shape out, int64_t pos) {
  int64_t offset = 0, stride = 1;
  for (size_t i = in.size(); i--;) {
    auto extent = out[out.size() - in.size() + i];
    if (in[i] != 1)
      offset += (pos % extent) * stride;
    stride *= in[i];
    pos /= extent;
  }
  return offset;
}

// Statistics use binary32, or binary64 if a port has that type.
struct Numbers {
  DeviceVectors &v;
  DeviceDouble dp;
  Operation *op;
  bool wide;
  using V = DeviceValue;

  V c(double x) { return wide ? v.words.integer(llvm::bit_cast<int64_t>(x)) : V(v.c(float(x))); }
  V add(V x, V y) { return wide ? dp.add(x, y) : V(v.add(x.low, y.low)); }
  V sub(V x, V y) { return wide ? dp.add(x, y, /*subtract=*/true) : V(v.sub(x.low, y.low)); }
  V mul(V x, V y) { return wide ? dp.product(x, y) : V(v.mul(x.low, y.low)); }
  V div(V x, V y) { return wide ? dp.product(x, y, /*divide=*/true) : V(v.real.divide(x.low, y.low)); }
  V sqrt(V x) { return wide ? dp.sqrt(x) : V(v.real.sqrt(x.low)); }
  V exp(V x) { return wide ? dp.exp(x) : V(v.exp(x.low)); }
  V log(V x) { return wide ? dp.log(x) : V(v.real.log(x.low)); }
  V abs(V x) {
    if (!wide)
      return V(math::AbsFOp::create(v.b, v.loc, x.low));
    return {x.low, arith::AndIOp::create(v.b, v.loc, x.high, v.words.constant(INT32_MAX))};
  }
  Value isZero(V x) { return v.words.mask(wide ? dp.compare("eq", x, c(0)) : v.words.equal(x, c(0))); }
  Type real() { return v.b.getF64Type(); }
  FailureOr<V> extend(Type type, V x) {
    if (wide && type.isBF16())
      return dp.extend(DeviceFloat(v.b, v.loc, v.lanes).unpackBFloat(x.low));
    return wide ? v.words.convert(op, type, real(), x) : DeviceArithmetic(v.b, v.loc, v.lanes, type).extend(x);
  }
  FailureOr<V> finish(Type type, V x) {
    return wide ? v.words.convert(op, real(), type, x) : DeviceArithmetic(v.b, v.loc, v.lanes, type).finish(x);
  }
};
} // namespace

LogicalResult DeviceEmitter::emitNormalization(Operation *op, ArrayRef<DeviceTensor> inputs, ArrayRef<DeviceShape> results,
                                        SmallVectorImpl<DeviceValue> &output) {
  StringRef step = singleStep(op);
  DeviceParameters p(op);
  bool lp = step == "axis_norm", axes = step == "axes_stats", batch = step == "batch_stats";
  bool rms = step == "suffix_rms", suffix = rms || step == "suffix_stats";
  bool grouped = step == "group_stats", inference = batch && !p.integer("training_mode", 0);
  bool neighbors = step == "channel_neighbors";
  if (!suffix && !lp && !axes && !batch && !grouped && !neighbors && step != "instance_stats")
    return op->emitOpError("unknown statistics traversal");
  if (inputs.empty() || inputs[0].logical != results[0].type)
    return op->emitOpError("invalid normalization data port");
  auto tensor = [&](const DeviceTensor &x) { return cast<RankedTensorType>(x.logical); };
  auto valid = [](RankedTensorType t) {
    auto e = t.getElementType();
    return t.hasStaticShape() && (e.isF32() || e.isF16() || e.isBF16() || e.isF64());
  };
  if (llvm::any_of(inputs, [&](const auto &x) { return !valid(tensor(x)); }))
    return op->emitOpError("unresolved normalization parameters");
  auto type = tensor(inputs[0]);
  auto shape = type.getShape();
  if (!(suffix || lp || axes) && type.getRank() < 2)
    return op->emitOpError("expected a channel dimension");
  Type element = type.getElementType();
  Type stashType = element;
  if (grouped) {
    int64_t revision = 21;
    if (auto prog = op->getAttrOfType<DictionaryAttr>("program"))
      if (auto rev = prog.getAs<IntegerAttr>("revision"))
        revision = rev.getInt();
    if (revision >= 21) {
      switch (p.integer("stash_type", 1)) {
      case 1:
        stashType = b.getF32Type();
        break;
      case 10:
        stashType = b.getF16Type();
        break;
      case 11:
        stashType = b.getF64Type();
        break;
      case 16:
        stashType = b.getBF16Type();
        break;
      default:
        return op->emitOpError("unsupported GroupNormalization stash_type");
      }
    }
  }
  auto loc = op->getLoc();
  DeviceVectors v(*this, loc);
  auto isWide = [](Type t) { return cast<RankedTensorType>(t).getElementType().isF64(); };
  // Compute GroupNormalization stage-1 statistics in binary64 to avoid catastrophic cancellation on large-offset
  // groups (e.g. 2^20 vs 2^20 + 0.125) while honoring ONNX v21 stash_type input/epsilon rounding and stage-2 affine
  // in X's element type. LayerNorm, BatchNorm, InstanceNorm, and MeanVarianceNormalization are untouched.
  bool wide = llvm::any_of(inputs, [&](const auto &x) { return isWide(x.logical); }) ||
              llvm::any_of(results, [&](const auto &x) { return isWide(x.type); }) || grouped;
  Numbers n{v, DeviceDouble(b, loc, lanes), op, wide};
  // Every port type converts to the working type, and back.
  auto load = [&](const DeviceTensor &x, int64_t begin, int64_t end, DeviceVectors::Project offset) {
    return *n.extend(tensor(x).getElementType(), v.take(x, begin, end, offset));
  };
  auto stage1 = [&](DeviceValue raw) -> FailureOr<DeviceValue> {
    auto widened = n.extend(element, raw);
    if (failed(widened) || !grouped || stashType == element || stashType.isF64())
      return widened;
    auto rounded = v.words.convert(op, n.real(), stashType, *widened);
    if (failed(rounded))
      return failure();
    return n.extend(stashType, *rounded);
  };
  int64_t channels = shape.size() > 1 ? shape[1] : 1, inner = 1;
  int64_t size = inputs[0].capacity;
  if (size && shape.size() > 2)
    for (auto n : shape.drop_front(2))
      inner *= n;
  auto channel = [&](int64_t i) { return i / inner % channels; };
  auto whole = [&](int64_t begin) { return *stage1(inputs[0].at(begin / lanes)); };
  if (neighbors) {
    int64_t width = p.integer("size", 0);
    if (width <= 0)
      return op->emitOpError("invalid local response window");
    float alpha = p.floating("alpha", 1.e-4f), beta = p.floating("beta", .75f);
    for (int64_t begin = 0; begin < size; begin += lanes) {
      int64_t end = std::min(begin + lanes, size);
      DeviceValue sum = n.c(0);
      for (int64_t delta = -std::min(channels-1, (width-1)/2); delta <= std::min(channels-1, width/2); ++delta) {
        SmallVector<bool> valid(lanes, false);
        auto x = load(inputs[0], begin, end, [&](int64_t i) -> int64_t {
          auto c = channel(i) + delta;
          valid[i-begin] = c >= 0 && c < channels;
          return valid[i-begin] ? i + delta * inner : 0;
        });
        auto mask = VectorType::get({lanes}, b.getI1Type());
        Value active = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(mask, ArrayRef<bool>(valid)));
        sum = n.add(sum, v.words.select(active, n.mul(x, x), n.c(0)));
      }
      auto rate = wide ? n.c(double(alpha) / width) : n.c(alpha / width);
      auto base = n.add(n.c(p.floating("bias", 1)), n.mul(rate, sum));
      auto divisor = n.exp(n.mul(n.c(beta), n.log(base)));
      output.push_back(*n.finish(element, n.div(whole(begin), divisor)));
    }
    return success();
  }

  Dims counts(shape);
  int64_t groups = grouped ? p.integer("num_groups", 0) : channels;
  if (grouped && (groups <= 0 || channels % groups))
    return op->emitOpError("incompatible channel groups");
  auto axis = [&](int64_t d) { return d < 0 ? d + type.getRank() : d; };
  if (axes) {
    int64_t defaults[] = {0, 2, 3};
    auto selected = p.list("axes");
    for (auto d : (selected ? selected.asArrayRef() : Shape(defaults))) {
      int64_t k = axis(d);
      if (k < 0 || k >= type.getRank())
        return op->emitOpError("invalid statistics axis");
      counts[k] = 1;
    }
  } else if (suffix || lp) {
    auto d = axis(p.integer("axis", -1));
    if (d < 0 || d >= type.getRank())
      return op->emitOpError("invalid normalization axis");
    std::fill(counts.begin()+d, lp ? counts.begin()+d+1 : counts.end(), 1);
  } else {
    std::fill(counts.begin()+2, counts.end(), 1);
    if (batch)
      counts[0] = 1;
    counts[1] = groups;
  }
  Slices slices;
  if (failed(slices.resolve(shape, std::move(counts))))
    return op->emitOpError("invalid statistics shape");
  if (batch && (inputs.size() != 5 || inputs[3].capacity != channels || inputs[4].capacity != channels))
    return op->emitOpError("inconsistent running statistics");
  for (int slot : {1, 2}) {
    auto k = p.slot(slot);
    if (k < 0)
      continue;
    auto &x = inputs[k];
    if (suffix ? !compatible(tensor(x).getShape(), shape) :
                 !(x.capacity == channels || (grouped && x.capacity == groups)))
      return op->emitOpError("invalid affine parameter shape");
  }
  int64_t power = lp ? p.integer("p", 2) : 2;
  if (power != 1 && power != 2)
    return op->emitOpError("invalid normalization power");
  DeviceTensor means, inverse;
  SmallVector<DeviceValue> runningMean, runningVariance;
  auto zero = n.c(0), one = n.c(1);
  auto identity = [](int64_t i) { return i; };
  DeviceTensor centered; // the elements minus the mean of their cells
  centered.capacity = size;
  auto cellsAt = [&](int64_t begin) {
    Dims cells;
    for (int64_t i = begin; i < std::min(begin + lanes, size); ++i)
      cells.push_back(slices.cell(i));
    return cells;
  };
  SmallVector<Parts> sums, spreads;
  if (!inference && slices.members && slices.cells) {
    auto total = [&](auto term) {
      auto position = [&](int64_t cell, int64_t j) { return slices.position(cell, j); };
      auto combine = [&](const Parts &x, const Parts &y) { return Parts{DeviceValue(n.add(x[0], y[0]))}; };
      auto leaf = [&](Members points) {
        Dims offsets;
        for (auto [cell, j] : points)
          offsets.push_back(slices.position(cell, j));
        return Parts{term(offsets)};
      };
      return foldMembers(loc, slices.cells, slices.members, position, leaf, combine, wide ? 32 : 1);
    };
    DeviceTensor averages;
    if (!lp && !rms) {
      sums = total([&](const Dims &at) {
        auto val = stage1(inputs[0].read(moves, loc, at));
        return DeviceValue(*val);
      });
      for (Parts &sum : sums)
        averages.append(sum[0] = n.div(n.add(zero, sum[0]), n.c(slices.members)));
    }
    for (int64_t begin = 0; begin < size; begin += lanes)
      centered.append(n.sub(whole(begin), averages.low.empty() ? zero : averages.read(moves, loc, cellsAt(begin))));
    spreads = total([&](const Dims &at) {
      auto delta = centered.read(moves, loc, at);
      return DeviceValue(power == 1 ? n.abs(delta) : n.mul(delta, delta));
    });
  }
  for (int64_t begin = 0; begin < slices.cells; begin += lanes) {
    int64_t end = std::min(begin + lanes, slices.cells);
    DeviceValue mean = zero, variance = zero;
    if (inference) {
      mean = load(inputs[3], begin, end, identity);
      variance = load(inputs[4], begin, end, identity);
    } else if (slices.members) {
      if (!sums.empty())
        mean = sums[begin / lanes][0];
      variance = n.add(zero, spreads[begin / lanes][0]);
      if (!lp)
        variance = n.div(variance, n.c(slices.members));
    }
    DeviceValue divisor;
    if (lp)
      divisor = power == 1 ? variance : n.sqrt(variance);
    else if (axes)
      divisor = n.add(n.sqrt(variance), n.c(1.e-9));
    else {
      float epsF = p.floating("epsilon", 1.e-5f);
      double epsD = double(epsF);
      if (grouped && !stashType.isF64() && !stashType.isF32()) {
        llvm::APFloat af(epsF);
        bool loses = false;
        af.convert(cast<FloatType>(stashType).getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &loses);
        epsD = af.convertToDouble();
      }
      divisor = n.sqrt(n.add(variance, grouped ? n.c(epsD) : n.c(epsF)));
    }
    auto inv = n.div(one, divisor);
    if (lp)
      inv = v.words.select(n.isZero(divisor), zero, inv);
    means.append(mean);
    inverse.append(inv);
    if (batch && results.size() > 1) {
      float factor = p.floating("momentum", .9f);
      auto rest = wide ? n.c(1 - double(factor)) : n.c(1 - factor);
      auto update = [&](int k, DeviceValue current) {
        return n.add(n.mul(n.c(factor), load(inputs[k], begin, end, identity)), n.mul(rest, current));
      };
      runningMean.push_back(update(3, mean));
      runningVariance.push_back(update(4, variance));
    }
  }
  for (int64_t begin = 0; begin < size; begin += lanes) {
    int64_t end = std::min(begin + lanes, size);
    Dims cells = cellsAt(begin);
    DeviceValue delta =
        centered.low.empty() ? n.sub(whole(begin), means.read(moves, loc, cells)) : centered.at(begin / lanes);
    auto y = n.mul(delta, inverse.read(moves, loc, cells));
    if (grouped) {
      // Stage 2 per ONNX GroupNormalization-21 spec: round normalized stage-1 output to stash_type first,
      // then cast to X dtype and apply affine in X dtype (preserving wide binary64 statistics accumulator).
      if (stashType != element && !stashType.isF64()) {
        auto stashed = n.finish(stashType, y);
        if (failed(stashed))
          return failure();
        auto widened = n.extend(stashType, *stashed);
        if (failed(widened))
          return failure();
        y = *widened;
      }
      auto normT = n.finish(element, y);
      if (failed(normT))
        return failure();
      DeviceValue stage2 = *normT;
      auto paramAt = [&](int slot, int64_t k) {
        return v.take(inputs[k], begin, end, [&](int64_t i) {
          auto c = channel(i);
          return inputs[k].capacity == groups ? c / (channels / groups) : c;
        });
      };
      if (element.isF64()) {
        for (int slot : {1, 2}) {
          auto k = p.slot(slot);
          if (k < 0)
            continue;
          DeviceValue pv = paramAt(slot, k);
          stage2 = slot == 1 ? n.dp.product(stage2, pv) : n.dp.add(stage2, pv);
        }
      } else {
        DeviceArithmetic da(b, loc, lanes, element);
        for (int slot : {1, 2}) {
          auto k = p.slot(slot);
          if (k < 0)
            continue;
          DeviceValue a = da.extend(stage2);
          DeviceValue pv = da.extend(paramAt(slot, k));
          Value r = slot == 1 ? v.mul(a.low, pv.low) : v.add(a.low, pv.low);
          stage2 = da.finish(DeviceValue(r));
        }
      }
      output.push_back(stage2);
      continue;
    }
    for (int slot : {1, 2}) {
      auto k = p.slot(slot);
      if (k < 0)
        continue;
      auto &param = inputs[k];
      auto value = load(param, begin, end, [&](int64_t i) {
        if (suffix)
          return broadcast(tensor(param).getShape(), shape, i);
        auto c = channel(i);
        return grouped && param.capacity == groups ? c / (channels/groups) : c;
      });
      y = slot == 1 ? n.mul(y, value) : n.add(y, value);
    }
    output.push_back(*n.finish(element, y));
  }
  for (size_t i = 1; i < results.size(); ++i) {
    auto ordinal = sourceResult(op, i);
    auto out = cast<RankedTensorType>(results[i].type);
    if ((ordinal != 1 && ordinal != 2) || !valid(out) || results[i].capacity != slices.cells)
      return op->emitOpError("invalid statistic result");
    for (int64_t k = 0; k * lanes < slices.cells; ++k) {
      auto value = batch ? (ordinal == 1 ? runningMean : runningVariance)[k] : (ordinal == 1 ? means : inverse).at(k);
      output.push_back(*n.finish(out.getElementType(), value));
    }
  }
  return success();
}
} // namespace tspc::ir
