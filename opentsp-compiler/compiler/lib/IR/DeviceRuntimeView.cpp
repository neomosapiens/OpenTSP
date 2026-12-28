#include "DeviceAxes.h"
#include "DeviceBlock.h"
#include "DeviceSubscripts.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
namespace {
using Sizes = SmallVector<DeviceValue, 4>;
using Coords = SmallVector<Value, 4>;

// A dynamic tensor is compact in row-major order. Vector tails outside
// its live volume are zero at every observable exit. Only a checked
// address selects a value, never a host read of a runtime parameter.
struct RuntimeView : DeviceSubscripts {
  using DeviceSubscripts::DeviceSubscripts;

  Pair dim(const DeviceTensor &tensor, int64_t d) {
    if (!tensor.dimensions.empty())
      return tensor.dimensions[d];
    return words.integer(cast<RankedTensorType>(tensor.logical).getDimSize(d));
  }
  Sizes sizes(const DeviceTensor &tensor) {
    Sizes dims;
    auto t = cast<RankedTensorType>(tensor.logical);
    for (int64_t d = 0; d < t.getRank(); ++d)
      dims.push_back(dim(tensor, d));
    return dims;
  }
  Pair pick(Value pred, Pair x, Pair y) { return words.select(words.mask(pred), x, y); }
  Pair largest(Pair x, Pair y) { return pick(words.less(x, y), y, x); }
  Pair smallest(Pair x, Pair y) { return pick(words.less(x, y), x, y); }
  Pair subtract(Pair x, Pair y) { return words.plus(x, words.negate(y)); }
  Pair word(Value x) { return {x, zero.low}; }
  Pair blank() {
    auto type = VectorType::get({lanes}, elem.isF32() || elem.isF16() ? elem : b.getI32Type());
    Value z = arith::ConstantOp::create(b, loc, b.getZeroAttr(type));
    return {z, elem.isF64() || elem.isInteger(64) ? z : Value()};
  }
  Value either(Value x, Value y) { return select(words.mask(x), x, y); }
  LogicalResult setShape(DeviceTensor &out, Sizes dims, int64_t capacity, bool growth = false) {
    auto type = cast<RankedTensorType>(out.logical);
    if (capacity < 0)
      return op->emitOpError("has a size that depends on data: give the most elements as sequence_capacity");
    if (capacity > INT32_MAX || int64_t(dims.size()) != type.getRank())
      return op->emitOpError("oversized runtime projection bounds");
    out.capacity = type.hasStaticShape() ? out.capacity : capacity;
    if (out.capacity < 0 || out.capacity > INT32_MAX)
      return op->emitOpError("missing physical projection capacity");
    auto bound = words.integer(out.capacity);
    Pair product = one;
    Value empty = zero.low, overflow = zero.low;
    for (auto [i, d] : llvm::enumerate(dims)) {
      if (!type.isDynamicDim(i))
        require(words.equal(d, words.integer(type.getDimSize(i))));
      if (growth) {
        reject(words.less(d, zero));
        empty = either(empty, words.equal(d, zero));
        overflow = either(overflow, words.less(bound, d, true));
        product = words.product(word(product.low), word(d.low));
        overflow = either(overflow, words.less(bound, product, true));
      }
    }
    if (growth && !type.hasStaticShape())
      e.status.include(b, loc, select(words.mask(empty), zero.low, overflow), 1, 3);
    if (!type.hasStaticShape())
      out.dimensions = std::move(dims);
    return success();
  }
  // Use an in-bounds static read for every alternative. No compiler
  // allocation, memory address or instruction schedule depends on data.
  Pair lookup(const DeviceTensor &x, Value address) {
    if (!x.capacity)
      return blank();
    Pair result;
    for (int64_t k = 0; k < x.capacity; ++k) {
      Pair sample = x.read(e.moves, loc, Dims(lanes, k));
      result = k ? words.select(eq(address, words.constant(k)), sample, result) : sample;
    }
    return result;
  }
  Value flatten(const Sizes &dims, ArrayRef<Value> coords) {
    Value address = zero.low;
    for (auto [d, x] : llvm::zip_equal(dims, coords))
      address = plus(times(address, d.low), x);
    return address;
  }
  Value mod(Value x, Value n, int64_t limit) {
    return splitOffset(b, loc, words, x, n, limit).second;
  }
  void populate(DeviceTensor &dest, llvm::function_ref<Pair(const Coords &, Value)> emit) {
    auto dims = sizes(dest);
    auto count = dest.volume(words).low;
    auto pad = blank();
    for (int64_t first = 0; first < dest.capacity; first += lanes) {
      SmallVector<int32_t> positions(lanes);
      for (int64_t i = 0; i < lanes; ++i)
        positions[i] = std::min(first + i, dest.capacity);
      Value p = literal(positions), rest = p;
      Coords coord(dims.size());
      for (int64_t j = int64_t(dims.size()) - 1; j > 0; --j)
        std::tie(rest, coord[j]) = splitOffset(b, loc, words, rest, dims[j].low, dest.capacity);
      if (!coord.empty())
        coord.front() = rest;
      auto sample = emit(coord, p);
      dest.append(words.select(lt(p, count), sample, pad));
    }
  }

  LogicalResult units(DeviceTensor &dest, bool insert) {
    const auto &x = inputs[0];
    auto source = sizes(x);
    int64_t rank = insert ? out.size() : in.size();
    int64_t shorter = insert ? in.size() : out.size();
    if (rank < shorter || (inputs.size() > 1 && inputs[1].capacity != rank - shorter))
      return op->emitOpError("inconsistent variable unit rank");
    SmallVector<Value> mask;
    if (inputs.size() > 1) {
      DeviceAxes selected(e, loc, rank, inputs[1]);
      for (int64_t d = 0; d < rank; ++d)
        mask.push_back(selected.member(d));
    } else if (auto list = params.list("axes")) {
      mask.assign(rank, zero.low);
      for (auto d : list.asArrayRef()) {
        if (d < 0)
          d += rank;
        if (d < 0 || d >= rank)
          return op->emitOpError("invalid unit axis");
        mask[d] = one.low;
      }
    } else if (!insert) {
      for (auto extent : source)
        mask.push_back(words.equal(extent, one));
    } else {
      return op->emitOpError("no inserted axes");
    }
    Sizes dims(out.size(), one);
    Value kept = zero.low;
    for (int64_t d = 0; d < rank; ++d) {
      if (!insert)
        require(either(minus(one.low, mask[d]), words.equal(source[d], one)));
      for (int64_t j = 0; j < shorter; ++j) {
        Value match = times(minus(one.low, mask[d]), words.equal(kept, words.constant(j)));
        if (insert)
          dims[d] = pick(match, source[j], dims[d]);
        else
          dims[j] = pick(match, source[d], dims[j]);
      }
      kept = plus(kept, minus(one.low, mask[d]));
    }
    require(words.equal(kept, words.constant(shorter)));
    if (failed(setShape(dest, std::move(dims), x.capacity)))
      return failure();
    if (dest.capacity > x.capacity)
      return op->emitOpError("unit projection exceeds backing volume");
    for (int64_t i = 0; i < dest.capacity; i += lanes)
      dest.append(x.at(i / lanes));
    return success();
  }

  LogicalResult partition(DeviceResults &dest, int64_t axis) {
    const auto &x = inputs[0];
    auto source = sizes(x);
    if (inputs.size() < 2 || inputs[1].capacity != int64_t(dest.size()))
      return op->emitOpError("unresolved partition metadata");
    auto remaining = source[axis];
    auto consumed = zero;
    for (auto [i, part] : llvm::enumerate(dest)) {
      auto length = read(1, i);
      reject(words.less(remaining, length, true));
      remaining = subtract(remaining, length);
      auto dims = source;
      dims[axis] = length;
      if (failed(setShape(part, std::move(dims), x.capacity)))
        return failure();
      populate(part, [&](Coords coords, Value) {
        coords[axis] = plus(coords[axis], consumed.low);
        return lookup(x, flatten(source, coords));
      });
      consumed = words.plus(consumed, length);
    }
    require(words.equal(remaining, zero));
    return success();
  }

  LogicalResult concatenate(DeviceTensor &dest, int64_t axis) {
    int64_t capacity = 0;
    Sizes dims = sizes(inputs[0]);
    dims[axis] = zero;
    SmallVector<Sizes, 2> shapes;
    for (auto &x : inputs) {
      auto &src = shapes.emplace_back(sizes(x));
      if (src.size() != dims.size() || x.capacity > INT32_MAX - capacity)
        return op->emitOpError("rank or size mismatch for compact concatenation");
      capacity += x.capacity;
      for (auto [i, d] : llvm::enumerate(src))
        if (i != size_t(axis))
          require(words.equal(dims[i], d));
      dims[axis] = words.plus(dims[axis], src[axis]);
      reject(words.less(dims[axis], zero));
    }
    if (failed(setShape(dest, std::move(dims), capacity)))
      return failure();
    populate(dest, [&](Coords coords, Value) {
      Pair sample = blank();
      for (auto [x, shape] : llvm::zip_equal(inputs, shapes)) {
        Value j = coords[axis], width = shape[axis].low;
        Value keep = select(lt(j, zero.low), zero.low, words.predicate(lt(j, width)));
        sample = pick(keep, lookup(x, flatten(shape, coords)), sample);
        coords[axis] = minus(j, width);
      }
      return sample;
    });
    return success();
  }

  LogicalResult repeat(DeviceTensor &dest, bool tile, int64_t bound) {
    auto src = sizes(inputs[0]);
    int64_t rank = out.size(), operand = inputs[1].capacity;
    if (src.size() > out.size() || operand > rank || (tile && (operand != rank || in.size() != out.size())) ||
        (!tile && std::max<int64_t>(in.size(), operand) != rank))
      return op->emitOpError("inconsistent repetition ranks");
    Sizes dims;
    for (int64_t d = 0; d < rank; ++d) {
      int64_t a = d - rank + int64_t(src.size()), i = d - rank + operand;
      Pair n = a < 0 ? one : src[a], m = i < 0 ? one : read(1, i);
      reject(words.less(m, zero));
      if (tile) {
        // The logical dimension must fit even when a different
        // dimension is empty and no element will be materialized.
        if (!in.empty() && in[d] >= 1)
          reject(words.less(words.integer(INT64_MAX / in[d]), m, true));
        else if (in[d] < 0) {
          auto divisor = pick(words.equal(n, zero), one, n);
          auto limit = words.divide(words.integer(INT64_MAX), divisor, b.getI64Type(), false, false);
          reject(words.less(limit, m, true));
        }
        dims.push_back(words.product(n, m));
      } else {
        require(either(words.equal(n, one), either(words.equal(m, one), words.equal(m, n))));
        dims.push_back(pick(words.equal(n, one), m, n));
      }
    }
    if (failed(setShape(dest, std::move(dims), bound, true)))
      return failure();
    populate(dest, [&](const Coords &coords, Value) {
      Coords p;
      for (auto [i, n] : llvm::enumerate(src)) {
        Value j = coords[coords.size() - src.size() + i];
        p.push_back(tile ? mod(j, n.low, dest.capacity) : select(words.mask(words.equal(n, one)), zero.low, j));
      }
      return lookup(inputs[0], flatten(src, p));
    });
    return success();
  }

  LogicalResult permute(DeviceTensor &dest) {
    Sizes src = sizes(inputs[0]), dims;
    if (in.size() != out.size())
      return op->emitOpError("invalid projected rank");
    Dims axes(out.size());
    std::iota(axes.rbegin(), axes.rend(), 0);
    if (auto order = params.list("perm"))
      axes.assign(order.asArrayRef().begin(), order.asArrayRef().end());
    if (axes.size() != src.size())
      return op->emitOpError("permutation rank mismatch");
    SmallVector<bool> seen(src.size(), false);
    for (auto a : axes) {
      if (a < 0 || size_t(a) >= src.size() || seen[a])
        return op->emitOpError("invalid permutation");
      seen[a] = true;
      dims.push_back(src[a]);
    }
    if (failed(setShape(dest, std::move(dims), inputs[0].capacity)))
      return failure();
    populate(dest, [&](const Coords &coord, Value) {
      Coords source(coord.size());
      for (auto [i, j] : llvm::enumerate(axes))
        source[j] = coord[i];
      return lookup(inputs[0], flatten(src, source));
    });
    return success();
  }

  LogicalResult slice(DeviceTensor &dest) {
    auto source = sizes(inputs[0]);
    if (in.size() != out.size() || failed(bind(false)))
      return failure();
    int64_t bound = inputs[0].capacity;
    Sizes dims;
    for (auto [i, axis] : llvm::enumerate(axes)) {
      auto n = source[i];
      auto back = words.less(axis.stride, zero);
      reject(words.equal(axis.stride, zero));
      auto clip = [&](Pair x, bool stop) {
        auto hi = pick(back, subtract(n, one), n);
        auto lo = stop ? pick(back, words.integer(-1), zero) : zero;
        x = pick(words.less(x, zero), words.plus(x, n), x);
        return largest(lo, smallest(hi, x));
      };
      Pair start = clip(axis.first, false), end = clip(axis.end, true);
      Pair distance = largest(zero, pick(back, subtract(start, end), subtract(end, start)));
      Pair step = pick(back, words.negate(axis.stride), axis.stride);
      Pair width = pick(words.less(n, step, true), n, step);
      Pair length;
      if (in[i] >= 0 && in[i] <= INT32_MAX) {
        auto numerator = minus(distance.low, one.low);
        auto divided = splitOffset(b, loc, words, numerator, width.low, in[i]);
        length = word(select(eq(distance.low, zero.low), zero.low, plus(divided.first, one.low)));
      } else {
        auto divisor = pick(words.equal(width, zero), one, width);
        auto q = words.divide(subtract(distance, one), divisor, b.getI64Type(), false, false);
        length = pick(words.equal(distance, zero), zero, words.plus(q, one));
      }
      dims.push_back(pick(words.equal(n, zero), zero, length));
      axes[i].start = start.low;
      axes[i].step = axis.stride.low;
    }
    if (failed(setShape(dest, std::move(dims), bound)))
      return failure();
    populate(dest, [&](Coords coord, Value) {
      for (auto [i, axis] : llvm::enumerate(axes))
        coord[i] = plus(axis.start, times(coord[i], axis.step));
      return lookup(inputs[0], flatten(source, coord));
    });
    return success();
  }

  // Express a centered target as pads before and after each axis. A negative pad crops, and the odd element is last.
  LogicalResult center() {
    auto attr = params.list("axes");
    Dims chosen = attr ? Dims(attr.asArrayRef()) : Dims(llvm::to_vector(llvm::seq<int64_t>(0, in.size())));
    if (inputs.size() < 2 || inputs[1].capacity != int64_t(chosen.size()))
      return op->emitOpError("inconsistent traversal parameter lengths");
    axes.assign(in.size(), {zero, zero, one, {}, {}});
    auto source = sizes(inputs[0]);
    for (auto [i, axis] : llvm::enumerate(chosen)) {
      if (axis < 0)
        axis += int64_t(in.size());
      if (axis < 0 || size_t(axis) >= in.size())
        return op->emitOpError("invalid axis");
      Pair target = read(1, i), change = subtract(target, source[axis]);
      reject(words.less(target, zero));
      axes[axis].first = words.divide(change, words.integer(2), b.getI64Type(), false, false);
      axes[axis].end = subtract(change, axes[axis].first);
    }
    return success();
  }

  LogicalResult pad(DeviceTensor &dest, int64_t bound, bool centered = false) {
    auto mode = params.text("mode", "constant");
    if (in.size() != out.size() || failed(centered ? center() : bind(true)))
      return failure();
    auto source = sizes(inputs[0]);
    Sizes dims, cropped, leading;
    Pair fill = blank();
    if (!centered && params.slot(2) >= 0) {
      auto &v = inputs[params.slot(2)];
      if (v.capacity != 1)
        return op->emitOpError("invalid padding fill");
      fill = v.read(e.moves, loc, Dims(lanes, 0));
    }
    for (auto [i, a] : llvm::enumerate(axes)) {
      auto lo = smallest(a.first, zero), hi = smallest(a.end, zero);
      auto kept = words.plus(source[i], lo);
      reject(words.less(kept, zero));
      kept = words.plus(kept, hi);
      reject(words.less(kept, zero));
      leading.push_back(largest(a.first, zero));
      auto length = words.plus(kept, leading.back());
      reject(words.less(length, zero));
      length = words.plus(length, largest(a.end, zero));
      reject(words.less(length, zero));
      if (mode != "constant")
        reject(times(words.equal(kept, zero), words.less(zero, length)));
      cropped.push_back(kept);
      dims.push_back(length);
    }
    if (failed(setShape(dest, std::move(dims), bound, true)))
      return failure();
    if (mode != "constant" && mode != "edge" && mode != "wrap" && mode != "reflect")
      return op->emitOpError("unknown padding mode");
    populate(dest, [&](Coords coord, Value) {
      Value valid = one.low;
      for (auto [i, a] : llvm::enumerate(axes)) {
        auto p = minus(coord[i], leading[i].low);
        auto n = cropped[i].low;
        if (mode == "constant") {
          valid = select(lt(p, zero.low), zero.low, select(lt(p, n), valid, zero.low));
        } else if (mode == "edge") {
          p = select(lt(p, zero.low), zero.low, select(lt(p, n), p, minus(n, one.low)));
        } else {
          Value period = n;
          if (mode == "reflect")
            period = select(eq(n, one.low), one.low, times(minus(n, one.low), words.constant(2)));
          auto neg = lt(p, zero.low);
          Value r = mod(select(neg, minus(zero.low, p), p), period, dest.capacity);
          p = select(neg, select(eq(r, zero.low), zero.low, minus(period, r)), r);
          if (mode == "reflect")
            p = select(lt(p, n), p, minus(period, p));
        }
        coord[i] = minus(p, smallest(a.first, zero).low);
      }
      return pick(valid, lookup(inputs[0], flatten(source, coord)), fill);
    });
    return success();
  }

  LogicalResult run(DeviceResults &dest, int64_t capacity) {
    auto code = singleStep(op);
    if (inputs[0].capacity > INT32_MAX)
      return op->emitOpError("runtime indexing requires a wider address");
    if (code == "partition" || code == "segment") {
      auto axis = params.integer("axis", 0);
      if (axis < 0)
        axis += int64_t(in.size());
      if (axis < 0 || size_t(axis) >= in.size())
        return op->emitOpError("invalid concatenation or split axis");
      return code == "partition" ? partition(dest, axis) : concatenate(dest.front(), axis);
    }
    if (dest.size() != 1)
      return op->emitOpError("expected one dynamic projection result");
    auto &v = dest.front();
    if (cast<RankedTensorType>(v.logical).hasStaticShape())
      capacity = v.capacity;
    if (code == "insert_units" || code == "drop_units")
      return units(v, code == "insert_units");
    if (code == "permute")
      return permute(v);
    if (code == "strided")
      return slice(v);
    if (code == "border" || code == "centered_border")
      return pad(v, capacity, code == "centered_border");
    if (code == "periodic" || code == "broadcast")
      return repeat(v, code == "periodic", capacity);
    return op->emitOpError("missing variable reindex traversal for ") << code;
  }
};
} // namespace

Lowered DeviceBlock::projectRuntime(Operation *op, ArrayRef<DeviceTensor> inputs) {
  DeviceResults dest;
  for (Value v : op->getResults()) {
    const auto &shape = shapes[index.ids.at(v)];
    auto &part = dest.emplace_back();
    part.logical = shape.type;
    part.capacity = shape.capacity;
  }
  if (inputs.empty() || dest.empty())
    return op->emitOpError("missing variable projection binding");
  auto result = cast<RankedTensorType>(dest.front().logical);
  RuntimeView projection(device, op, inputs, result);
  if (failed(projection.run(dest, requestedCapacity(op, inputs))))
    return failure();
  return dest;
}
} // namespace tspc::ir
