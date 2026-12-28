#include "DeviceGenerators.h"
#include "DeviceTensor.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Tile/TileOps.h"

using namespace mlir;
namespace tspc::ir {
namespace {
// The physical domain is fixed by storage volume. A positive volume
// admits exactly the positive ordered factorizations of that volume.
// Use remaining divisors as states so a malicious request can never
// overflow multiplication and masquerade as a valid product.
SmallVector<int64_t> divisors(int64_t n) {
  SmallVector<int64_t> values;
  for (int64_t d = 1; d <= n / d; ++d) {
    if (n % d)
      continue;
    values.push_back(d);
    if (n / d != d)
      values.push_back(n / d);
  }
  llvm::sort(values);
  return values;
}

struct ShapeCheck {
  OpBuilder &b;
  Location loc;
  DeviceWords &words;
  Value one, zero;
  Value add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value both(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
  Value invert(Value x) { return arith::SubIOp::create(b, loc, one, x); }
  Value either(Value x, Value y) { return arith::SelectOp::create(b, loc, words.mask(x), one, y); }

  /// The element count is known at run time only. No factorization can be tabulated.
  Value runtime(const DeviceTensor &source, ArrayRef<DeviceValue> request, bool allowZero,
                SmallVectorImpl<DeviceValue> &result) {
    const auto rt = dyn_cast<RankedTensorType>(source.logical);
    const int64_t rank = rt ? rt.getRank() : int64_t(source.dimensions.size());
    auto null = words.integer(0), unit = words.integer(1), limit = words.integer(source.capacity);
    auto total = source.volume(words);
    Value seen = zero, bad = zero;
    DeviceValue known = unit;
    SmallVector<Value> infer;
    for (auto [axis, raw] : llvm::enumerate(request)) {
      DeviceValue value = raw;
      if (!allowZero) {
        Value copy = words.equal(value, null);
        if (int64_t(axis) < rank) {
          if (!rt) {
            Value inRk = words.less(words.integer(axis), source.rank, /*isUnsigned=*/true);
            bad = either(bad, both(copy, invert(inRk)));
          }
          value = words.select(words.mask(copy), source.dimensions[axis], value);
        } else {
          bad = either(bad, copy);
        }
      }
      Value missing = words.equal(value, words.integer(-1));
      bad = either(bad, both(missing, seen));
      seen = either(seen, missing);
      infer.push_back(missing);
      value = words.select(words.mask(missing), unit, value);
      bad = either(bad, words.less(value, null));
      // A product within the capacity cannot overflow. A larger one is refused, unless a zero follows.
      Value large = either(words.less(limit, value), words.less(limit, words.product(known, value)));
      known = words.select(words.mask(large), words.integer(source.capacity + 1), words.product(known, value));
      result.push_back(value);
    }
    for (DeviceValue value : result)
      known = words.select(words.mask(words.equal(value, null)), null, known);
    Value empty = words.equal(known, null);
    auto quotient = words.divide(total, words.select(words.mask(empty), unit, known), b.getI64Type(), false, false);
    auto inferred = words.select(words.mask(seen), quotient, unit);
    bad = either(bad, both(seen, empty));
    bad = either(bad, invert(words.equal(words.product(known, inferred), total)));
    for (auto [i, missing] : llvm::enumerate(infer))
      result[i] = words.select(words.mask(missing), quotient, result[i]);
    return bad;
  }

  Value resolve(const DeviceTensor &source, ArrayRef<DeviceValue> request, bool allowZero,
                SmallVectorImpl<DeviceValue> &result) {
    auto type = cast<RankedTensorType>(source.logical);
    int64_t n = source.capacity;
    auto factors = divisors(n);
    auto minusOne = words.integer(-1), null = words.integer(0);
    Value seen = zero, bad = zero, anyZero = zero;
    SmallVector<Value> infer;
    std::map<int64_t, Value> active;
    active[n] = one;
    for (auto [axis, raw] : llvm::enumerate(request)) {
      Value missing = words.equal(raw, minusOne);
      infer.push_back(missing);
      bad = either(bad, both(missing, seen));
      seen = either(seen, missing);
      DeviceValue value = raw;
      if (!allowZero) {
        Value copy = words.equal(raw, null);
        if (axis < size_t(type.getRank())) {
          DeviceValue sourceAxis = source.dimensions.empty() ? words.integer(type.getDimSize(axis))
                                                             : source.dimensions[axis];
          value = words.select(words.mask(copy), sourceAxis, raw);
        } else {
          bad = either(bad, copy);
        }
      }
      result.push_back(value);
      if (!n) {
        bad = either(bad, words.less(raw, minusOne));
        anyZero = either(anyZero, words.equal(value, null));
        continue;
      }
      std::map<int64_t, Value> next;
      for (int64_t d : factors) {
        Value hit = words.equal(value, words.integer(d));
        if (d == 1)
          hit = either(hit, missing);
        for (auto [remaining, possible] : active) {
          if (remaining % d)
            continue;
          Value transit = both(hit, possible);
          Value &at = next[remaining / d];
          // States are mutually exclusive, so this sum remains Boolean.
          at = at ? add(at, transit) : transit;
        }
      }
      active = std::move(next);
    }
    DeviceValue inferred = null;
    if (n) {
      Value accepted = zero;
      for (auto [remaining, possible] : active) {
        Value terminal = remaining == 1 ? possible : both(seen, possible);
        accepted = add(accepted, terminal);
        inferred = words.select(words.mask(possible), words.integer(remaining), inferred);
      }
      bad = either(bad, invert(accepted));
    } else {
      // A zero volume needs a zero product or a single inferred zero.
      // Both at once leave the inferred dimension undetermined.
      bad = either(bad, words.equal(seen, anyZero));
    }
    for (auto [i, missing] : llvm::enumerate(infer))
      result[i] = words.select(words.mask(missing), inferred, result[i]);
    return bad;
  }
};

int64_t param(Operation *op, StringRef key, int64_t fallback) {
  auto params = op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters");
  auto value = params.getAs<IntegerAttr>(key);
  return value ? value.getInt() : fallback;
}
} // namespace

LogicalResult DeviceEmitter::reshape(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                     SmallVectorImpl<DeviceValue> &output,
                                     SmallVectorImpl<DeviceValue> &dimensions) {
  auto code = singleStep(op);
  auto loc = op->getLoc();
  auto type = cast<RankedTensorType>(result.type);
  if (code == "linear" && inputs.size() == 2) {
    auto &data = inputs[0], &shape = inputs[1];
    if (shape.capacity != type.getRank() || result.capacity != data.capacity)
      return op->emitOpError("inconsistent reshape rank or volume");
    DeviceWords words(b, loc, lanes);
    SmallVector<DeviceValue> requested;
    for (int64_t i = 0; i < shape.capacity; ++i) {
      SmallVector<int64_t> indices(lanes, i);
      requested.push_back(shape.read(moves, loc, indices));
    }
    ShapeCheck check{b, loc, words, words.constant(1), words.constant(0)};
    const auto dataRanked = dyn_cast<RankedTensorType>(data.logical);
    if (!dataRanked && !data.rank.high)
      return op->emitOpError("unranked reshape lacks finite rank descriptor");
    const bool runtime = !dataRanked || !dataRanked.hasStaticShape();
    Value bad = runtime ? check.runtime(data, requested, param(op, "allowzero", 0), dimensions)
                        : check.resolve(data, requested, param(op, "allowzero", 0), dimensions);
    for (int64_t i = 0; i < type.getRank(); ++i)
      if (!type.isDynamicDim(i))
        bad = check.either(bad, check.invert(words.equal(dimensions[i], words.integer(type.getDimSize(i)))));
    status.include(b, loc, bad, 1, 2);
    for (size_t i = 0; i < data.low.size(); ++i)
      output.push_back(data.at(i));
    return success();
  }
  return op->emitOpError("missing reindex device step ") << code;
}

LogicalResult DeviceEmitter::generate(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                      SmallVectorImpl<DeviceValue> &output,
                                      SmallVectorImpl<DeviceValue> *dimensions) {
  auto loc = op->getLoc();
  auto code = singleStep(op);
  DeviceWords words(b, loc, lanes);
  if (code == "element_count" && inputs.size() == 1) {
    output.push_back(inputs[0].volume(words));
    return success();
  }
  if (code == "extents" && inputs.size() == 1) {
    auto &source = inputs.front();
    if (isa<UnrankedTensorType>(source.logical)) {
      if (!source.rank.high)
        return op->emitOpError("unranked shape query lacks finite rank descriptor");
      auto prog = op->getAttrOfType<DictionaryAttr>("program");
      auto params = prog ? prog.getAs<DictionaryAttr>("parameters") : DictionaryAttr();
      int64_t envRank = int64_t(source.dimensions.size());
      if (envRank != result.capacity)
        return op->emitOpError("invalid shape query span");
      DeviceValue zero = words.integer(0);
      auto clampBound = [&](int64_t raw) -> DeviceValue {
        if (raw >= envRank)
          return source.rank;
        if (raw <= -envRank)
          return zero;
        DeviceValue pos = raw < 0 ? words.plus(source.rank, words.integer(raw)) : words.integer(raw);
        pos = words.select(words.mask(words.less(pos, zero)), zero, pos);
        return words.select(words.mask(words.less(source.rank, pos)), source.rank, pos);
      };
      int64_t rawStart = param(op, "start", 0);
      bool hasEnd = params && params.contains("end");
      DeviceValue begin = clampBound(rawStart);
      DeviceValue end = hasEnd ? clampBound(param(op, "end", envRank)) : source.rank;
      DeviceValue outLen =
          words.select(words.mask(words.less(begin, end)), words.plus(end, words.negate(begin)), zero);
      if (dimensions)
        dimensions->push_back(outLen);
      for (int64_t start = 0; start < envRank; start += lanes) {
        DeviceValue packed = zero;
        for (int64_t j = start; j < std::min(start + lanes, envRank); ++j) {
          DeviceValue jVal = words.integer(j);
          Value active = words.less(jVal, outLen, /*isUnsigned=*/true);
          DeviceValue srcIdx = words.plus(begin, jVal);
          DeviceValue picked = zero;
          for (int64_t k = 0; k < envRank; ++k)
            picked = words.select(words.mask(words.equal(srcIdx, words.integer(k))), source.dimensions[k], picked);
          DeviceValue extent = words.select(words.mask(active), picked, zero);
          packed = words.select(laneMask(loc, j - start, j - start + 1), extent, packed);
        }
        output.push_back(packed);
      }
      return success();
    }
    auto type = cast<RankedTensorType>(source.logical);
    int64_t rank = type.getRank();
    auto bound = [&](StringRef name, int64_t fallback) {
      int64_t value = param(op, name, fallback);
      return std::clamp(value < 0 ? value + rank : value, int64_t(0), rank);
    };
    int64_t begin = bound("start", 0), end = bound("end", rank);
    if (std::max<int64_t>(0, end - begin) != result.capacity)
      return op->emitOpError("invalid shape query span");
    for (int64_t start = begin; start < end; start += lanes) {
      DeviceValue packed;
      for (int64_t j = start; j < std::min(start + lanes, end); ++j) {
        DeviceValue extent = source.dimensions.empty() ? words.integer(type.getDimSize(j)) : source.dimensions[j];
        if (j == start)
          packed = extent;
        else
          packed = words.select(laneMask(loc, j - start, j - start + 1), extent, packed);
      }
      output.push_back(packed);
    }
    return success();
  }
  return generateCoordinates(*this, op, inputs, result, output);
}
} // namespace tspc::ir
