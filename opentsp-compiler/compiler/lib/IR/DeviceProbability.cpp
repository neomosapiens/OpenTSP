#include "DeviceDouble.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult DeviceEmitter::probability(Operation *op, const DeviceTensor &input, DeviceShape result,
                                          SmallVectorImpl<DeviceValue> &output) {
  auto program = cast<kernel::FoldOp>(op).getProgram();
  auto steps = program.getAs<ArrayAttr>("steps");
  bool logarithmic = singleStep(op) == "log_probability";
  if (!logarithmic) {
    StringRef pattern[] = {"maximum", "subtract_exp", "sum", "divide"};
    if (steps.size() != std::size(pattern))
      return op->emitOpError("unrecognized reduction sequence");
    for (auto [step, name] : llvm::zip_equal(steps, pattern))
      if (cast<DictionaryAttr>(step).getAs<StringAttr>("opcode") != name)
        return op->emitOpError("inconsistent normalization program");
  }
  bool flatten = program.getAs<IntegerAttr>("revision").getInt() < 13;
  auto axis = DeviceParameters(op).integer("axis", flatten ? 1 : -1);
  return probabilityAxis(op, input, result, axis, flatten, logarithmic, output);
}

LogicalResult DeviceEmitter::probabilityAxis(Operation *op, const DeviceTensor &input, DeviceShape result,
                                              int64_t axis, bool flatten, bool logarithmic,
                                              SmallVectorImpl<DeviceValue> &output, bool torch) {
  auto type = cast<RankedTensorType>(input.logical);
  auto elem = type.getElementType();
  if (!type.hasStaticShape() || result.type != type ||
      (!elem.isF16() && !elem.isBF16() && !elem.isF32() && !elem.isF64()))
    return op->emitOpError("unresolved normalization shape or precision");
  if (!result.capacity)
    return success();
  if (axis < 0)
    axis += type.getRank();
  if (axis < 0 || axis >= type.getRank())
    return op->emitOpError("invalid normalization axis");
  int64_t stride = 1, n = type.getDimSize(axis);
  for (int64_t dim : type.getShape().drop_front(axis + 1))
    stride *= dim;
  if (flatten) {
    n *= stride;
    stride = 1;
  }
  Location loc = op->getLoc();
  // Reduce each row once and spread the result over the lanes of the row.
  // A result of one vector needs no spreading: there each lane reduces its own row.
  const bool replicated = result.capacity <= lanes;
  const int64_t rows = replicated ? result.capacity : result.capacity / n;
  auto columns = [&](const DeviceTensor &source, auto next,
                     function_ref<DeviceValue(DeviceValue, ArrayRef<int64_t>)> map = {}) {
    DeviceTensor reduced;
    reduced.capacity = rows;
    auto at = [&](int64_t row, int64_t j) {
      return replicated ? row + (j - row / stride % n) * stride : row / stride * stride * n + row % stride + j * stride;
    };
    auto leaf = [&](Members points) {
      SmallVector<int64_t> offsets, sources;
      for (auto [row, j] : points) {
        offsets.push_back(at(row, j));
        sources.push_back(row);
      }
      auto value = source.read(moves, loc, offsets);
      return Parts{map ? map(value, sources) : value};
    };
    auto combine = [&](const Parts &x, const Parts &y) { return Parts{next(x[0], y[0])}; };
    for (const Parts &value : foldMembers(loc, rows, n, at, leaf, combine, elem.isF64() ? 32 : 1, map ? 16 : 0))
      reduced.append(value[0]);
    return reduced;
  };
  auto spread = [&](const DeviceTensor &reduced, int64_t start) {
    if (replicated)
      return reduced.at(0);
    SmallVector<int64_t> offsets;
    for (int64_t i = start; i < std::min(start + lanes, result.capacity); ++i)
      offsets.push_back(i / (stride * n) * stride + i % stride);
    return reduced.read(moves, loc, offsets);
  };
  if (elem.isF64()) {
    DeviceDouble dp(b, loc, lanes);
    DeviceWords words(b, loc, lanes);
    auto rowPeak = columns(input, [&](DeviceValue x, DeviceValue y) { return *dp.scalar(op, "max", {x, y}); });

    DeviceTensor expTensor, centeredTensor;
    expTensor.capacity = result.capacity;
    centeredTensor.capacity = logarithmic ? result.capacity : 0;
    for (int64_t start = 0; start < result.capacity; start += lanes) {
      DeviceValue peak = spread(rowPeak, start);
      DeviceValue diff = dp.add(input.at(start / lanes), peak, /*subtract=*/true);
      if (logarithmic)
        centeredTensor.append(diff);
      expTensor.append(dp.exp(diff));
    }

    DeviceValue one64 = words.integer(INT64_C(0x3ff0000000000000));
    auto rowNorm = columns(expTensor, [&](DeviceValue x, DeviceValue y) { return dp.add(x, y); });
    for (size_t i = 0; i < rowNorm.low.size(); ++i) {
      DeviceValue mass = rowNorm.at(i);
      mass = logarithmic ? dp.log(mass) : dp.product(one64, mass, /*divide=*/true);
      rowNorm.low[i] = mass.low;
      rowNorm.high[i] = mass.high;
    }

    for (int64_t start = 0; start < result.capacity; start += lanes) {
      DeviceValue norm = spread(rowNorm, start);
      int64_t w = start / lanes;
      DeviceValue y = logarithmic ? dp.add(centeredTensor.at(w), norm, /*subtract=*/true)
                                  : dp.product(expTensor.at(w), norm);
      output.push_back(y);
    }
    return success();
  }
  DeviceVectors v(*this, loc);
  // A value rounded to the element type and widened again.
  auto narrow = [&](Value x) {
    if (elem.isF16())
      return v.roundHalf(x);
    if (elem.isBF16())
      return v.real.unpackBFloat(v.real.packBFloat(x));
    return x;
  };
  // ONNX (as its reference evaluator) rounds the terms of a f16 or bf16 Softmax; PyTorch's kernel computes them in f32
  // and rounds the result once. For LogSoftmax, PyTorch rounds the sum of exponentials and its logarithm.
  auto boundary = [&](Value x) { return logarithmic || torch ? x : narrow(x); };
  auto unpack = [&](DeviceValue raw) {
    if (elem.isBF16())
      return v.real.unpackBFloat(raw.low);
    return v.widen(raw.low);
  };
  DeviceTensor wide, terms;
  wide.capacity = terms.capacity = result.capacity;
  for (size_t i = 0; i < input.low.size(); ++i)
    wide.append(unpack(input.at(i)));
  auto peaks = columns(wide, [&](DeviceValue x, DeviceValue y) { return v.max(x.low, y.low); });
  auto exponential = [&](Value x, Value peak) { return boundary(v.exp(boundary(v.sub(x, peak)))); };
  for (int64_t start = 0; start < result.capacity; start += lanes)
    terms.append(exponential(wide.at(start / lanes).low, spread(peaks, start).low));
  auto accumulate = [&](DeviceValue x, DeviceValue y) {
    Value sum = v.add(x.low, y.low);
    return !logarithmic && elem.isBF16() ? boundary(sum) : sum;
  };
  // An exponential costs less than reading a term from another lane.
  auto term = [&](DeviceValue x, ArrayRef<int64_t> rows) {
    return exponential(x.low, peaks.read(moves, loc, rows).low);
  };
  auto masses = replicated ? columns(wide, accumulate, term) : columns(terms, accumulate);
  for (Value &mass : masses.low)
    mass = logarithmic ? (torch ? narrow(v.real.log(narrow(mass))) : v.real.log(mass))
                       : elem.isF16() ? boundary(mass) : mass;
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    Value mass = spread(masses, start).low;
    Value y = logarithmic ? v.sub(v.sub(wide.at(start / lanes).low, spread(peaks, start).low), mass)
                          : v.real.divide(terms.at(start / lanes).low, mass);
    if (elem.isF16())
      y = arith::TruncFOp::create(b, loc, v.half, y);
    else if (elem.isBF16())
      y = v.real.packBFloat(y);
    output.emplace_back(y);
  }
  return success();
}
} // namespace tspc::ir
