#include "DeviceGenerators.h"
#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"
#include <map>

using namespace mlir;
namespace tspc::ir {
namespace {
struct Generator : DeviceVectors {
  Operation *op;
  ArrayRef<DeviceTensor> inputs;
  DeviceParameters params;
  RankedTensorType type;
  SmallVectorImpl<DeviceValue> &out;

  Generator(DeviceEmitter &e, Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
            SmallVectorImpl<DeviceValue> &out)
      : DeviceVectors(e, op->getLoc()), op(op), inputs(inputs), params(op), type(cast<RankedTensorType>(result.type)),
        out(out) {}

  Type element(unsigned slot) { return cast<ShapedType>(inputs[slot].logical).getElementType(); }
  DeviceValue scalar(unsigned slot, int64_t offset = 0) {
    return take(inputs[slot], 0, lanes, [=](int64_t) { return offset; });
  }
  FailureOr<DeviceValue> index(unsigned slot, DeviceValue x) {
    auto t = element(slot);
    if (t.isBF16()) {
      x = real.unpackBFloat(x.low);
      t = b.getF32Type();
    }
    return words.convert(op, t, b.getI64Type(), x);
  }
  void require(Value test) {
    e.status.include(b, loc, select(test, words.constant(0), words.constant(1)), 1, 2);
  }
  LogicalResult check(unsigned slot, int64_t i, int64_t expected) {
    auto actual = index(slot, scalar(slot, i));
    if (failed(actual))
      return failure();
    require(words.mask(words.equal(*actual, words.integer(expected))));
    return success();
  }
  Value factors(int64_t start, int64_t end, llvm::function_ref<float(int64_t)> fn) {
    SmallVector<float> values(lanes);
    for (int64_t i = start; i < end; ++i)
      values[i - start] = fn(i);
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(fp, ArrayRef<float>(values)));
  }
  LogicalResult append(Value value) {
    Type t = type.getElementType();
    if (t.isBF16()) {
      out.emplace_back(real.packBFloat(value));
      return success();
    }
    auto converted = words.convert(op, b.getF32Type(), t, value);
    if (failed(converted))
      return failure();
    out.push_back(*converted);
    return success();
  }

  LogicalResult indicators() {
    int64_t axis = params.integer("axis", -1);
    if (axis < 0)
      axis += type.getRank();
    if (axis < 0 || axis >= type.getRank() || inputs.size() != 3 ||
        inputs[1].capacity != 1 || inputs[2].capacity != 2)
      return op->emitOpError("invalid class indicator parameters");
    int64_t depth = type.getDimSize(axis);
    auto dims = llvm::to_vector(type.getShape());
    dims.erase(dims.begin() + axis);
    if (cast<ShapedType>(inputs[0].logical).getShape() != ArrayRef<int64_t>(dims))
      return op->emitOpError("invalid class indicator dimensions");
    if (failed(check(1, 0, depth)))
      return failure();
    if (!type.getNumElements())
      return success();
    int64_t inner = 1;
    for (int64_t size : type.getShape().drop_front(axis + 1))
      inner *= size;
    auto off = scalar(2), on = scalar(2, 1);
    auto vec = VectorType::get({lanes}, b.getI32Type());
    for (int64_t start = 0; start < type.getNumElements(); start += lanes) {
      int64_t end = std::min(start + lanes, type.getNumElements());
      auto raw = take(inputs[0], start, end, [&](int64_t i) { return (i / inner / depth) * inner + i % inner; });
      auto label = index(0, raw);
      if (failed(label))
        return failure();
      if (!element(0).isUnsignedInteger())
        *label = words.select(words.mask(words.less(*label, words.integer(0))),
                              words.plus(*label, words.integer(depth)), *label);
      auto column = [&](unsigned shift) -> Value {
        SmallVector<int32_t> ids(lanes);
        for (int64_t i = start; i < end; ++i)
          ids[i - start] = int32_t((i / inner % depth) >> shift);
        return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vec, ArrayRef<int32_t>(ids)));
      };
      auto hit = words.mask(words.equal(*label, {column(0), column(32)}));
      out.push_back(words.select(hit, on, off));
    }
    return success();
  }

  LogicalResult affine() {
    auto dims = type.getShape();
    int64_t n = type.getRank() - 2;
    if ((n != 2 && n != 3) || inputs.size() != 2 || inputs[1].capacity != n + 2 ||
        dims.back() != n || cast<ShapedType>(inputs[0].logical).getShape() != ArrayRef<int64_t>({dims[0], n, n + 1}))
      return op->emitOpError("invalid affine projection");
    for (int64_t i = 0; i <= n; ++i)
      if (failed(check(1, i ? i + 1 : i, dims[i])))
        return failure();
    bool align = params.integer("align_corners", 0);
    DeviceArithmetic math(b, loc, lanes, element(0));
    for (int64_t start = 0; start < type.getNumElements(); start += lanes) {
      auto end = std::min(start + lanes, type.getNumElements());
      auto theta = [&](int64_t j) {
        return math.extend(take(inputs[0], start, end, [&](int64_t i) {
          int64_t row = (i / (type.getNumElements() / dims[0])) * n + i % n;
          return row * (n + 1) + j;
        }));
      };
      auto result = theta(n);
      for (int64_t j = 0; j < n; ++j) {
        auto axis = n - j;
        auto coefficient = factors(start, end, [&](int64_t i) {
          auto width = dims[axis];
          auto p = coordinates(i, dims)[axis];
          return width == 1 ? 0.f : float((2. * p + 1 - width) / (width - align));
        });
        DeviceValue value = element(0).isF64() ? DeviceDouble(b, loc, lanes).extend(coefficient) : DeviceValue(coefficient);
        result = math.add(result, math.mul(theta(j), value));
      }
      out.push_back(math.finish(result));
    }
    return success();
  }

  LogicalResult mel() {
    if (type.getRank() != 2 || inputs.size() != 5 ||
        llvm::any_of(inputs, [](const auto &x) { return x.capacity != 1; }))
      return op->emitOpError("invalid Mel filter parameters");
    auto bins = type.getDimSize(0), count = type.getDimSize(1);
    if (bins < 1 || count < 1 || bins - 1 > INT64_MAX / 2 || failed(check(0, 0, count)))
      return op->emitOpError("invalid Mel bank dimensions");
    auto size = index(1, scalar(1));
    if (failed(size))
      return failure();
    int64_t even = (bins - 1) * 2;
    auto odd = words.equal(*size, words.integer(even + 1));
    auto valid = words.select(words.mask(odd), odd, words.equal(*size, words.integer(even)));
    require(words.mask(even ? valid.low : odd));
    Value scalars[4];
    for (unsigned i = 1; i < 5; ++i) {
      auto f = words.convert(op, element(i), b.getF32Type(), scalar(i));
      if (failed(f))
        return failure();
      scalars[i - 1] = f->low;
    }
    auto [length, rate, low, high] = scalars;
    auto lt = [&](Value x, Value y) { return arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, x, y); };
    auto le = [&](Value x, Value y) { return words.mask(select(lt(x, y), words.constant(1), words.equal(x, y))); };
    require(lt(c(0), rate));
    require(le(c(0), low));
    require(lt(low, high));
    require(le(high, mul(rate, c(.5f))));
    auto scale = [&](Value x) { return real.log(add(c(1), real.divide(x, c(700)))); };
    Value first = scale(low);
    Value step = real.divide(sub(scale(high), first), c(count + 2.));
    Value multiplier = real.divide(mul(add(length, c(1)), c(700)), rate);
    // All rows use the same ordered filter boundaries. Share each
    // projection of the channel cycle, including across partial rows.
    std::map<int64_t, Value> edges;
    for (int64_t start = 0; start < type.getNumElements(); start += lanes) {
      int64_t end = std::min(start + lanes, type.getNumElements());
      Value row = factors(start, end, [&](int64_t i) { return float(i / count); });
      auto edge = [&](int64_t delta) {
        auto &value = edges[(start % count) * 3 + delta];
        if (!value) {
          auto offset = factors(start, start + lanes, [&](int64_t i) { return float(i % count + delta); });
          auto f = sub(exp(add(first, mul(step, offset))), c(1));
          value = real.round(mul(multiplier, f), "floor");
        }
        return value;
      };
      auto a = edge(0), mid = edge(1), last = edge(2);
      auto left = real.divide(sub(row, a), sub(mid, a));
      auto right = real.divide(sub(last, row), sub(last, mid));
      auto value = select(lt(row, mid), left, select(lt(mid, row), right, c(1)));
      value = select(lt(row, a), c(0), select(lt(last, row), c(0), value));
      if (failed(append(value)))
        return failure();
    }
    return success();
  }

  LogicalResult window(StringRef code) {
    if (type.getRank() != 1 || inputs.size() != 1 || inputs.front().capacity != 1)
      return op->emitOpError("invalid spectral window");
    int64_t length = type.getNumElements();
    if (failed(check(0, 0, length)))
      return failure();
    if (length == 1)
      return append(c(1));
    auto period = length - !params.integer("periodic", 1);
    for (int64_t start = 0; start < length; start += lanes) {
      Value phase = factors(start, std::min(start + lanes, length),
                            [&](int64_t i) { return float(6.283185307179586 * i / period); });
      Value cosine = real.activation(op, "cos", phase);
      Value value = mul(c(.5f), sub(c(1), cosine));
      if (code == "hamming_coefficients")
        value = mul(sub(c(25), mul(c(21), cosine)), c(1.f / 46));
      if (code == "blackman_coefficients") {
        Value twice = real.activation(op, "cos", add(phase, phase));
        value = add(sub(c(.42f), mul(c(.5f), cosine)), mul(c(.08f), twice));
      }
      if (failed(append(value)))
        return failure();
    }
    return success();
  }
};
} // namespace

LogicalResult generateCoordinates(DeviceEmitter &e, Operation *op, ArrayRef<DeviceTensor> inputs,
                                  DeviceShape result, SmallVectorImpl<DeviceValue> &output) {
  Generator g(e, op, inputs, result, output);
  auto code = singleStep(op);
  if (code == "mel_triangles")
    return g.mel();
  if (code == "class_indicator")
    return g.indicators();
  if (code == "affine_coordinates")
    return g.affine();
  if (code == "blackman_coefficients" || code == "hamming_coefficients" || code == "hann_coefficients")
    return g.window(code);
  return op->emitOpError("missing generator device step ") << code;
}
} // namespace tspc::ir
