#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/StringExtras.h"
#include <cmath>
#include <map>
#include <set>

using namespace mlir;
namespace tspc::ir {
namespace {
using Keys = SmallVector<int64_t>;

ArrayRef<int64_t> sizes(const DeviceTensor &value) {
  return cast<RankedTensorType>(value.logical).getShape();
}

// Each input dimension has one label. Repeated labels within one term
// select a diagonal. Negative labels identify trailing-aligned batch axes.
// A label absent from the result is an ordered contraction dimension.
struct ProductSpace {
  SmallVector<Keys> operands;
  Keys free, contracted, limits;
  int64_t count = 1;

  LogicalResult matrix(ArrayRef<DeviceTensor> inputs, bool gemm, DeviceParameters params) {
    if (inputs.size() != 2)
      return failure();
    int64_t ra = sizes(inputs[0]).size(), rb = sizes(inputs[1]).size();
    if (!ra || !rb || (gemm && (ra != 2 || rb != 2)))
      return failure();
    // Matrix axis keys are distinct from the negative batch keys.
    constexpr int64_t row = 0, col = 1, k = 2;
    operands.resize(2);
    auto &a = operands[0], &b = operands[1];
    for (int64_t i = 2 - std::max(ra, rb); i < 0; ++i) {
      free.push_back(i);
      if (i >= 2 - ra)
        a.push_back(i);
      if (i >= 2 - rb)
        b.push_back(i);
    }
    if (ra > 1) {
      free.push_back(row);
      a.push_back(row);
    }
    a.push_back(k);
    b.push_back(k);
    if (rb > 1) {
      free.push_back(col);
      b.push_back(col);
    }
    if (gemm && params.integer("transA", 0))
      std::reverse(a.begin(), a.end());
    if (gemm && params.integer("transB", 0))
      std::reverse(b.begin(), b.end());
    return success();
  }

  LogicalResult einsum(StringRef equation, ArrayRef<DeviceTensor> inputs) {
    std::string text;
    for (char c : equation)
      if (c != ' ')
        text += c;
    StringRef expr(text);
    auto [terms, output] = expr.split("->");
    SmallVector<StringRef> tokens;
    terms.split(tokens, ',');
    if (tokens.size() != inputs.size())
      return failure();
    int64_t ellipsis = -1;
    auto expand = [](StringRef token, int64_t span, Keys &axes) {
      bool found = false;
      while (!token.empty()) {
        if (token.consume_front("...")) {
          if (found || span < 0)
            return failure();
          for (int64_t k = -span; k < 0; ++k)
            axes.push_back(k);
          found = true;
        } else {
          if (!llvm::isAlpha(token.front()))
            return failure();
          axes.push_back(token.front());
          token = token.drop_front();
        }
      }
      return success();
    };
    std::map<int64_t, size_t> frequency;
    for (auto [term, input] : llvm::zip_equal(tokens, inputs)) {
      if (term.contains("...")) {
        int64_t width = int64_t(sizes(input).size()) - int64_t(term.size()) + 3;
        if (width < 0 || (ellipsis >= 0 && ellipsis != width))
          return failure();
        ellipsis = width;
      }
      auto &axes = operands.emplace_back();
      if (failed(expand(term, ellipsis, axes)) || axes.size() != sizes(input).size())
        return failure();
      for (auto key : axes)
        ++frequency[key];
    }
    if (expr.contains("->"))
      return expand(output, ellipsis, free);
    for (auto [key, uses] : frequency)
      if (key < 0 || uses == 1)
        free.push_back(key);
    return success();
  }

  LogicalResult bind(ArrayRef<DeviceTensor> inputs, ArrayRef<int64_t> output) {
    if (free.size() != output.size() || operands.size() != inputs.size())
      return failure();
    std::map<int64_t, int64_t> dimensions;
    for (auto [axes, input] : llvm::zip_equal(operands, inputs)) {
      if (axes.size() != sizes(input).size())
        return failure();
      std::map<int64_t, int64_t> local;
      for (auto [key, size] : llvm::zip_equal(axes, sizes(input))) {
        if (size < 0 || (local.count(key) && local.at(key) != size))
          return failure();
        local[key] = size;
        auto [pos, _] = dimensions.try_emplace(key, 1);
        if (pos->second == 1)
          pos->second = size;
        else if (size != 1 && pos->second != size)
          return failure();
      }
    }
    for (auto [key, n] : llvm::zip_equal(free, output)) {
      auto i = dimensions.find(key);
      if (i == dimensions.end() || i->second != n)
        return failure();
      dimensions.erase(i);
    }
    for (auto [key, size] : dimensions) {
      contracted.push_back(key);
      limits.push_back(size);
      if (!size)
        count = 0;
    }
    for (auto n : limits) {
      if (n && count > INT64_MAX / n)
        return failure();
      count *= n;
    }
    return success();
  }
};

// Per-operand linear contributions along both sets of axes. Unit axes
// contribute zero and repeated axes contribute the sum of their strides.
struct Access {
  Keys outer, inner;
  Access(ArrayRef<int64_t> dims, ArrayRef<int64_t> labels, const ProductSpace &space) {
    std::map<int64_t, int64_t> strides;
    int64_t stride = 1;
    for (size_t i = dims.size(); i--;) {
      if (dims[i] > 1)
        strides[labels[i]] += stride;
      stride *= dims[i];
    }
    for (int64_t label : space.free)
      outer.push_back(strides[label]);
    for (int64_t label : space.contracted)
      inner.push_back(strides[label]);
  }
  static int64_t offset(ArrayRef<int64_t> coords, ArrayRef<int64_t> strides) {
    int64_t result = 0;
    for (auto [x, stride] : llvm::zip_equal(coords, strides))
      result += x * stride;
    return result;
  }
};

// Matrix parameters may be scalar, vectors along the indicated free
// dimension, or grids with individual batch dimensions broadcast.
// Contracting axes never index a scale or zero point.
struct Grid {
  const DeviceTensor *tensor = nullptr;
  std::optional<Access> access;

  LogicalResult bind(const DeviceTensor &parameter, int64_t axis, ArrayRef<int64_t> shape,
                     ArrayRef<int64_t> labels, const ProductSpace &space) {
    tensor = &parameter;
    auto dims = sizes(parameter);
    if (parameter.capacity == 1) {
      access.emplace(Keys{}, Keys{}, space);
      return success();
    }
    if (dims.size() == 1) {
      auto position = llvm::find(labels, axis);
      if (position == labels.end() || dims[0] != shape[position - labels.begin()])
        return failure();
      access.emplace(dims, Keys{axis}, space);
      return success();
    }
    if (dims.size() > labels.size())
      return failure();
    labels = labels.take_back(dims.size());
    for (auto [size, extent, key] : llvm::zip_equal(dims, shape.take_back(dims.size()), labels))
      if (size != 1 && (size != extent || key == 2))
        return failure();
    access.emplace(dims, labels, space);
    return success();
  }
};

// Evaluate one correctly rounded decision for |sum| * a * b / y. The
// product has up to 79 bits, so binary32 or a rounded reciprocal would
// change integer codes at half boundaries. Keep the lost bits for ties.
Value requantize(OpBuilder &b, Location loc, int64_t lanes, Value sum, Value a, Value x, Value y,
                 Value offset, bool unsignedResult) {
  DeviceWords w(b, loc, lanes);
  DeviceFloat fp(b, loc, lanes);
  Value zero = w.constant(0);
  auto split = [&](Value scale) {
    Value bits = arith::BitcastOp::create(b, loc, zero.getType(), scale);
    return fp.normalize(bits);
  };
  auto [ma, ea] = split(a);
  auto [mx, ex] = split(x);
  auto [my, ey] = split(y);
  auto negative = w.mask(w.less(sum, zero));
  auto magnitude = w.select(negative, w.negate(sum), sum);
  auto full = [&](Value p, Value q) { return w.product({p, zero}, {q, zero}); };
  auto scales = full(ma, mx);
  auto bottom = full(scales.low, magnitude.low);
  auto top = w.plus(full(scales.high, magnitude.low), {bottom.high, zero});

  // Test (2 * candidate - 1) * my against P / 2^(22+ey-ea-ex).
  // Above bit 31 use the upper pair of words and remember the bottom
  // word. Below bit 32 any nonzero third word guarantees saturation.
  auto shift = w.plus(w.plus(ey, w.constant(22)), w.negate(w.plus(ea, ex)));
  Value small = w.mask(w.less(shift, w.constant(32)));
  auto amount = w.select(small, shift, w.plus(shift, w.constant(-32)));
  auto pair = w.select(small, {bottom.low, top.low}, top);
  auto quotient = w.shiftBy(pair, amount, false);
  Value exact = w.equal(pair, w.shiftBy(quotient, amount, true));
  exact = w.select(small, exact, w.select(w.mask(w.equal(bottom.low, zero)), exact, zero)).low;
  auto overflow = w.select(small, w.less(zero, top.high, true), zero);
  overflow = w.select(w.mask(w.less(shift, zero)), w.constant(1), overflow);
  Value code = zero;
  for (int bit = 7; bit >= 0; --bit) {
    Value trial = w.plus(code, w.constant(1 << bit)).low;
    auto bound = full(w.plus(w.plus(trial, trial), w.constant(-1)).low, my);
    auto below = w.less(quotient, bound, true);
    if (!bit) // The final trial is odd. An exact tie selects its even predecessor.
      below = w.select(w.mask(w.equal(quotient, bound)), exact, below).low;
    code = w.select(w.mask(below), code, trial).low;
  }
  code = w.select(w.mask(overflow.low), w.constant(255), code).low;
  code = w.select(w.mask(w.equal(sum, zero)), zero, code).low;
  auto result = w.plus(w.select(negative, w.negate(code), code), offset);
  auto lo = w.constant(unsignedResult ? 0 : -128), hi = w.constant(unsignedResult ? 255 : 127);
  result = w.select(w.mask(w.less(result, lo)), lo, result);
  return w.select(w.mask(w.less(hi, result)), hi, result).low;
}

// The matrix unit (tspc/docs/numerics/README.md, "Contractions on the matrix unit"). One factor is a compile-time constant, the
// weight W; the other, X, streams. Output elements that read the same X elements form a group; each group's elements
// are the rows of installed matrices of at most `mxm.f16_rows` rows, one per block of `vlanes` contraction terms.
// - F16: one product per block, the exact block dot rounded once to F32.
// - F32: X is scaled per group by 2^(14 - e) (e the exponent of its largest finite magnitude, at least -106) and
//   each W row by 2^(14 - e_w); both split as hi = f16(s), lo = f16((s - hi) * 2^11) (lo = 0 where s is not finite);
//   a W row element that is nonzero keeps a nonzero hi (the least F16 subnormal with its sign). A block gives
//   2^11 * dot(W_hi, x_hi) + (dot(W_hi, x_lo) + dot(W_lo, x_finite_hi)), the blocks are summed as a balanced
//   fold, and the sum is multiplied by 2^(e_w - 25) and then by 2^(e - 14).
// The F32 rule is used where every W row is finite and its largest magnitude is zero or within [2^-90, 2^90];
// otherwise, and for other element types, the vector unit evaluates the terms (contractLoop).
// Returns no value when the rule does not apply; the sums of the output vectors otherwise.
std::optional<SmallVector<DeviceValue>> matrixUnitSums(DeviceEmitter &device, Location loc, const ProductSpace &space,
                                                      ArrayRef<DeviceTensor> factors, ArrayRef<Access> layout,
                                                      RankedTensorType type, int64_t capacity) {
  auto &b = device.b;
  const int64_t lanes = device.lanes;
  Type elem = type.getElementType();
  // Strict vector-unit F32 is the default because the split-F16 matrix lowering loses lanes across wide X/W dynamic
  // ranges, underflows W before the nonzero guard (inf * 0 -> NaN), and omits lo * lo / low bits (flipping predicates
  // on exact cancellations such as 2049^2 - 2048 * 2050 = 1). Keep F16 always on the matrix unit (exact F16 dot
  // rounded once to F32); re-enable the split-F16 F32 lowering only when approximateF32Matmul is explicitly opted in.
  const bool allowF32 = elem.isF32() && device.approximateF32Matmul;
  if (factors.size() != 2 || !space.count || (!elem.isF16() && !allowF32) || !sched::hasActiveTarget())
    return std::nullopt;
  const int64_t rowsPerMatrix = sched::geometry().BlockRows;
  if (rowsPerMatrix <= 0 || sched::geometry().BlockCols != lanes)
    return std::nullopt;
  for (const auto &factor : factors)
    if (!factor.high.empty() || !factor.storage.empty() || factor.low.empty())
      return std::nullopt;
  // The weight: every backing vector of the factor is a dense constant.
  auto constant = [&](const DeviceTensor &factor) -> std::optional<std::vector<float>> {
    std::vector<float> data;
    for (Value v : factor.low) {
      auto c = v.getDefiningOp<arith::ConstantOp>();
      auto dense = c ? dyn_cast<DenseFPElementsAttr>(c.getValue()) : DenseFPElementsAttr();
      if (!dense || dense.getNumElements() != lanes)
        return std::nullopt;
      for (APFloat x : dense.getValues<APFloat>()) {
        bool lost = false;
        x.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
        data.push_back(x.convertToFloat());
      }
    }
    return data;
  };
  int w = 1;
  auto weight = constant(factors[1]);
  if (!weight) {
    weight = constant(factors[0]);
    w = 0;
  }
  if (!weight)
    return std::nullopt;
  const int x = 1 - w;
  const bool half = elem.isF16();
  auto shape = type.getShape();
  const int64_t blocks = (space.count + lanes - 1) / lanes;
  SmallVector<Keys> inner;
  for (int64_t j = 0; j < space.count; ++j)
    inner.push_back(coordinates(j, space.limits));
  auto at = [&](int i, int64_t outer, int64_t j) { return outer + Access::offset(inner[j], layout[i].inner); };

  // Groups by the X offset; each element's W row by the W offset.
  std::map<int64_t, size_t> groupOf;
  SmallVector<int64_t> groupOuter;
  SmallVector<SmallVector<std::pair<int64_t, int64_t>>> members; // (element, W offset)
  for (int64_t e = 0; e < capacity; ++e) {
    auto point = coordinates(e, shape);
    int64_t xo = Access::offset(point, layout[x].outer), wo = Access::offset(point, layout[w].outer);
    auto [it, added] = groupOf.try_emplace(xo, groupOuter.size());
    if (added) {
      groupOuter.push_back(xo);
      members.emplace_back();
    }
    members[it->second].push_back({e, wo});
  }
  // W rows: scale exponent and the F16 parts of each block (F32), or the values (F16).
  struct Row {
    int exponent = 0;
    SmallVector<uint16_t> high, low; // blocks * lanes
  };
  std::map<int64_t, Row> rows;
  auto bitsOf = [](float v) {
    APFloat h(v);
    bool lost = false;
    h.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven, &lost);
    return uint16_t(h.bitcastToAPInt().getZExtValue());
  };
  auto floatOf = [](uint16_t bits) {
    APFloat h(APFloat::IEEEhalf(), APInt(16, bits));
    bool lost = false;
    h.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
    return h.convertToFloat();
  };
  for (const auto &group : members)
    for (auto [e, wo] : group) {
      if (rows.count(wo))
        continue;
      Row row;
      row.high.assign(blocks * lanes, 0);
      row.low.assign(blocks * lanes, 0);
      float largest = 0;
      for (int64_t j = 0; j < space.count; ++j) {
        float v = (*weight)[at(w, wo, j)];
        if (!half && !std::isfinite(v))
          return std::nullopt;
        largest = std::max(largest, std::fabs(v));
      }
      if (!half && largest != 0 && (largest < 0x1p-90f || largest > 0x1p90f))
        return std::nullopt;
      row.exponent = half || largest == 0 ? 0 : std::ilogb(largest);
      const float scale = std::ldexp(1.0f, 14 - row.exponent);
      for (int64_t j = 0; j < space.count; ++j) {
        float v = (*weight)[at(w, wo, j)];
        if (half) {
          row.high[j] = bitsOf(v);
          continue;
        }
        float s = v * scale;
        uint16_t hi = bitsOf(s);
        if (floatOf(hi) == 0 && s != 0)
          hi = std::signbit(s) ? 0x8001 : 0x0001;
        row.high[j] = hi;
        row.low[j] = bitsOf((s - floatOf(hi)) * 2048.0f);
      }
      rows[wo] = std::move(row);
    }

  auto f32 = VectorType::get({lanes}, b.getF32Type());
  auto f16 = VectorType::get({lanes}, b.getF16Type());
  auto i32 = VectorType::get({lanes}, b.getI32Type());
  auto splatF = [&](float v) -> Value { return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(f32, b.getF32FloatAttr(v))); };
  auto splatI = [&](int32_t v) -> Value {
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32, b.getI32IntegerAttr(v)));
  };
  // A constant block of the matrix unit: the given rows, [rows, lanes] f16.
  auto block = [&](ArrayRef<const SmallVector<uint16_t> *> rowBits, int64_t k) {
    SmallVector<APFloat> values;
    for (const auto *bits : rowBits)
      for (uint16_t v : ArrayRef<uint16_t>(*bits).slice(k * lanes, lanes))
        values.push_back(APFloat(APFloat::IEEEhalf(), APInt(16, v)));
    auto type = RankedTensorType::get({int64_t(rowBits.size()), lanes}, b.getF16Type());
    return cast<DenseFPElementsAttr>(DenseElementsAttr::get(type, values));
  };

  // Chunks of each group: the W offsets of at most `rowsPerMatrix` rows.
  SmallVector<SmallVector<SmallVector<int64_t>>> chunks(members.size());
  size_t mostChunks = 1;
  for (auto [g, group] : llvm::enumerate(members)) {
    for (size_t first = 0; first < group.size(); first += rowsPerMatrix) {
      SmallVector<int64_t> offsets;
      for (size_t r = first; r < std::min<size_t>(group.size(), first + rowsPerMatrix); ++r)
        offsets.push_back(group[r].second);
      chunks[g].push_back(offsets);
    }
    mostChunks = std::max(mostChunks, chunks[g].size());
  }
  // Groups go in batches whose live vectors (the parts of X and a sum per chunk) take at most an eighth of the
  // value words; each matrix is installed once per batch, and an output vector is assembled once its rows are done.
  const auto &geometry = sched::geometry();
  const int64_t valueVectors = 2LL * geometry.PresentPerHemi * std::max(1, geometry.TextBase - geometry.ValueBase) / 4;
  const int64_t perGroup = blocks * (half ? 1 : 4) + 2 * int64_t(mostChunks) + 2;
  const size_t batch = size_t(std::clamp<int64_t>(valueVectors / 8 / perGroup, 1, int64_t(members.size())));

  using Fold = decltype(balancedFold<Value>(std::function<Value(Value, Value)>()));
  std::function<Value(Value, Value)> add = [&](Value p, Value q) -> Value { return arith::AddFOp::create(b, loc, p, q); };
  auto matvec = [&](DenseFPElementsAttr matrix, Value v) -> Value {
    return tile::MatvecConstOp::create(b, loc, f32, matrix, v);
  };
  using MatrixKey = std::pair<SmallVector<int64_t>, int64_t>;
  std::map<MatrixKey, std::pair<DenseFPElementsAttr, DenseFPElementsAttr>> matrices;
  // Where each output element is, and how many elements each output vector still waits for.
  SmallVector<std::pair<Value, int64_t>> placed(capacity);
  SmallVector<int64_t> waiting;
  for (int64_t start = 0; start < capacity; start += lanes)
    waiting.push_back(std::min(lanes, capacity - start));
  SmallVector<DeviceValue> result(waiting.size());

  struct Streamed {
    SmallVector<Value> high, low, finite;
    Value factor; // 2^(e - 14), every lane
  };
  for (size_t firstGroup = 0; firstGroup < members.size(); firstGroup += batch) {
    const size_t endGroup = std::min(members.size(), firstGroup + batch);
    // X blocks: the values (F16), or the scaled parts (F32).
    SmallVector<Streamed> streamed(endGroup - firstGroup);
    for (size_t g = firstGroup; g < endGroup; ++g) {
      Streamed &part = streamed[g - firstGroup];
      SmallVector<Value> values, finite;
      Value largest;
      for (int64_t k = 0; k < blocks; ++k) {
        int64_t first = k * lanes, live = std::min(lanes, space.count - first);
        Keys elements;
        for (int64_t j = first; j < first + live; ++j)
          elements.push_back(at(x, groupOuter[g], j));
        Value v = factors[x].read(device.moves, loc, elements).low;
        // Skip the all-true tail mask on full-width F16 blocks (identity on every bit, saves select + bank churn).
        // Keep the select on F32 split inputs to preserve canonical scheduling of the dynamic exponent scaling.
        if (live < lanes || !half) {
          Value zero = half ? Value(arith::ConstantOp::create(b, loc, b.getZeroAttr(f16))) : splatF(0);
          v = arith::SelectOp::create(b, loc, device.laneMask(loc, 0, live), v, zero);
        }
        values.push_back(v);
        if (half)
          continue;
        Value magnitude = math::AbsFOp::create(b, loc, v);
        Value isFinite = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, magnitude, splatF(INFINITY));
        finite.push_back(isFinite);
        Value m = arith::SelectOp::create(b, loc, isFinite, magnitude, splatF(0));
        largest = largest ? Value(arith::MaxNumFOp::create(b, loc, largest, m)) : m;
      }
      if (half) {
        part.high = values;
        continue;
      }
      largest = tile::ReduceBcastOp::create(b, loc, f32, b.getStringAttr("max"), largest);
      Value field = arith::AndIOp::create(b, loc, arith::BitcastOp::create(b, loc, i32, largest), splatI(0x7F800000));
      field = arith::MaxSIOp::create(b, loc, field, splatI(21 << 23));
      Value over = arith::SubIOp::create(b, loc, field, splatI(21 << 23));
      Value scale = arith::BitcastOp::create(b, loc, f32, arith::SubIOp::create(b, loc, splatI(247 << 23), over));
      part.factor = arith::BitcastOp::create(b, loc, f32, arith::SubIOp::create(b, loc, field, splatI(14 << 23)));
      for (auto [v, isFinite] : llvm::zip_equal(values, finite)) {
        Value s = arith::MulFOp::create(b, loc, v, scale);
        Value hi = arith::TruncFOp::create(b, loc, f16, s);
        Value rest = arith::SubFOp::create(b, loc, s, arith::ExtFOp::create(b, loc, f32, hi));
        rest = arith::SelectOp::create(b, loc, isFinite, arith::MulFOp::create(b, loc, rest, splatF(2048)), splatF(0));
        part.high.push_back(hi);
        part.low.push_back(arith::TruncFOp::create(b, loc, f16, rest));
        part.finite.push_back(
            arith::TruncFOp::create(b, loc, f16, arith::SelectOp::create(b, loc, isFinite, s, splatF(0))));
      }
    }
    // The batch's matrices in the order of first use; each serves every group of the batch that uses it.
    std::map<MatrixKey, SmallVector<std::pair<size_t, size_t>>> uses; // matrix -> (group, chunk)
    SmallVector<MatrixKey> order;
    for (size_t c = 0; c < mostChunks; ++c)
      for (int64_t k = 0; k < blocks; ++k)
        for (size_t g = firstGroup; g < endGroup; ++g) {
          if (c >= chunks[g].size())
            continue;
          MatrixKey key{chunks[g][c], k};
          auto [it, added] = uses.try_emplace(key);
          if (added)
            order.push_back(key);
          it->second.push_back({g, c});
        }
    SmallVector<SmallVector<Fold>> sums;
    for (size_t g = firstGroup; g < endGroup; ++g) {
      sums.emplace_back();
      for (size_t c = 0; c < chunks[g].size(); ++c)
        sums.back().push_back(balancedFold<Value>(add));
    }
    for (const auto &key : order) {
      const auto &[offsets, k] = key;
      auto found = matrices.find(key);
      if (found == matrices.end()) {
        SmallVector<const SmallVector<uint16_t> *> highRows, lowRows;
        for (int64_t wo : offsets) {
          highRows.push_back(&rows.at(wo).high);
          lowRows.push_back(&rows.at(wo).low);
        }
        found = matrices.try_emplace(key, block(highRows, k), half ? DenseFPElementsAttr() : block(lowRows, k)).first;
      }
      auto [high, low] = found->second;
      for (auto [g, c] : uses.at(key)) {
        const Streamed &part = streamed[g - firstGroup];
        Value p = matvec(high, part.high[k]);
        if (!half) {
          Value cross = arith::AddFOp::create(b, loc, matvec(high, part.low[k]), matvec(low, part.finite[k]));
          p = arith::AddFOp::create(b, loc, arith::MulFOp::create(b, loc, p, splatF(2048)), cross);
        }
        sums[g - firstGroup][c].add(p);
      }
    }
    // Rescale; assemble the output vectors whose elements are all done.
    SmallVector<size_t> ready;
    for (size_t g = firstGroup; g < endGroup; ++g)
      for (auto [c, offsets] : llvm::enumerate(chunks[g])) {
        Value total = sums[g - firstGroup][c].finish();
        if (!half) {
          SmallVector<float> factor(lanes, 1.0f);
          for (auto [r, wo] : llvm::enumerate(offsets))
            factor[r] = std::ldexp(1.0f, rows.at(wo).exponent - 25);
          Value perRow = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(f32, ArrayRef<float>(factor)));
          total = arith::MulFOp::create(b, loc, arith::MulFOp::create(b, loc, total, perRow), streamed[g - firstGroup].factor);
        }
        for (size_t r = 0; r < offsets.size(); ++r) {
          int64_t e = members[g][c * rowsPerMatrix + r].first;
          placed[e] = {total, int64_t(r)};
          if (!--waiting[e / lanes])
            ready.push_back(size_t(e / lanes));
        }
      }
    llvm::sort(ready);
    for (size_t v : ready) {
      SmallVector<Value> sources;
      SmallVector<int64_t> offsets;
      for (int64_t e = int64_t(v) * lanes; e < std::min(capacity, int64_t(v + 1) * lanes); ++e) {
        auto [source, lane] = placed[e];
        auto slot = llvm::find(sources, source);
        if (slot == sources.end())
          sources.push_back(source), slot = sources.end() - 1;
        offsets.push_back(int64_t(slot - sources.begin()) * lanes + lane);
      }
      result[v] = device.moves.take(loc, sources, offsets);
    }
  }
  return result;
}

LogicalResult contractLoop(DeviceEmitter &device, Operation *op, const ProductSpace &space,
                           ArrayRef<DeviceTensor> factors, const DeviceTensor *biasTensor,
                           bool applyScale, double alpha, double beta, bool rescale, bool adjusted,
                           const Grid zeros[2], const Grid scales[2], const Grid &divisor,
                           const Grid &offset, DeviceShape result, SmallVectorImpl<DeviceValue> &output,
                           bool finishResult = true) {
  auto &b = device.b;
  auto &moves = device.moves;
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  auto type = cast<RankedTensorType>(result.type);
  Type elemType = adjusted ? Type(b.getI32Type()) : type.getElementType();
  DeviceArithmetic math(b, loc, lanes, elemType);
  SmallVector<Access, 4> layout;
  if (space.count)
    for (auto [factor, keys] : llvm::zip_equal(factors, space.operands))
      layout.emplace_back(sizes(factor), keys, space);
  std::optional<Access> bias;
  if (biasTensor) {
    auto dims = sizes(*biasTensor);
    if (dims.size() > space.free.size())
      return op->emitOpError("invalid bias rank");
    for (auto [n, size] : llvm::zip_equal(dims, type.getShape().take_back(dims.size())))
      if (n != 1 && n != size)
        return op->emitOpError("invalid bias shape");
    bias.emplace(dims, ArrayRef<int64_t>(space.free).take_back(dims.size()), space);
  }
  DeviceWords words(b, loc, lanes);
  auto coefficient = [&](double x) {
    if (elemType.isF64())
      return words.integer(llvm::APFloat(x).bitcastToAPInt().getSExtValue());
    if (elemType.isInteger()) { // integral, reduced modulo 2^64
      double magnitude = std::fmod(std::fabs(x), 0x1p64);
      uint64_t bits = x < 0 ? -uint64_t(magnitude) : uint64_t(magnitude);
      return elemType.isInteger(64) ? words.integer(int64_t(bits)) : DeviceValue(words.constant(int32_t(bits)));
    }
    return math.constant(float(x));
  };
  // Integers with a fractional coefficient are scaled in binary64 and truncated, not the coefficient.
  const bool fractional = applyScale && elemType.isInteger() && (alpha != std::trunc(alpha) || beta != std::trunc(beta));
  DeviceDouble dp(b, loc, lanes);
  std::optional<SmallVector<DeviceValue>> unit;
  if (!adjusted && !rescale && !fractional && (!applyScale || alpha != 0))
    unit = matrixUnitSums(device, loc, space, factors, layout, type, result.capacity);
  for (int64_t start = 0; start < result.capacity; start += lanes) {
    int64_t live = std::min(lanes, result.capacity - start);
    SmallVector<Keys> points;
    for (int64_t i = 0; i < live; ++i)
      points.push_back(coordinates(start + i, type.getShape()));
    auto read = [&](const DeviceTensor &source, const Access &access, ArrayRef<int64_t> inner) {
      auto base = inner.empty() ? 0 : Access::offset(inner, access.inner);
      Keys elements;
      for (const auto &point : points)
        elements.push_back(base + Access::offset(point, access.outer));
      return math.extend(source.read(moves, loc, elements));
    };
    auto parameter = [&](const Grid &grid) { return read(*grid.tensor, *grid.access, {}); };
    DeviceValue correction[2];
    if (adjusted)
      for (unsigned i : {0u, 1u})
        if (zeros[i].tensor)
          correction[i] = words.negate(parameter(zeros[i]));
    DeviceValue sum = math.zero();
    if (unit) {
      sum = math.add(sum, (*unit)[start / lanes]);
    } else if (!applyScale || alpha != 0) {
      auto products = balancedFold<DeviceValue>([&](DeviceValue x, DeviceValue y) { return math.add(x, y); });
      for (int64_t j = 0; j < space.count; ++j) {
        auto inner = coordinates(j, space.limits);
        auto load = [&](size_t i) {
          auto x = read(factors[i], layout[i], inner);
          return adjusted && correction[i].low ? words.plus(x, correction[i]) : x;
        };
        auto term = load(0);
        for (size_t k = 1; k < factors.size(); ++k)
          term = math.mul(term, load(k));
        products.add(term);
      }
      if (!products.empty())
        sum = math.add(sum, products.finish());
    }
    if (fractional) {
      Type real = b.getF64Type();
      auto scaled = [&](DeviceValue value, double factor) -> FailureOr<DeviceValue> {
        auto wide = words.convert(op, elemType, real, value);
        if (failed(wide))
          return failure();
        return dp.product(*wide, words.integer(llvm::bit_cast<int64_t>(factor)));
      };
      auto total = scaled(sum, alpha);
      if (bias && succeeded(total)) {
        auto value = scaled(read(*biasTensor, *bias, {}), beta);
        if (failed(value))
          return failure();
        total = dp.add(*total, *value);
      }
      if (failed(total) || failed(total = words.convert(op, real, elemType, *total)))
        return failure();
      sum = *total;
    } else if (applyScale) {
      if (alpha != 0 && alpha != 1)
        sum = math.mul(coefficient(alpha), sum);
      if (bias && beta != 0) {
        auto value = read(*biasTensor, *bias, {});
        if (beta != 1)
          value = math.mul(coefficient(beta), value);
        sum = math.add(sum, value);
      }
    }
    if (rescale) {
      auto scale = [&](const Grid &grid) {
        auto elem = cast<ShapedType>(grid.tensor->logical).getElementType();
        return DeviceArithmetic(b, loc, lanes, elem).extend(parameter(grid)).low;
      };
      sum = requantize(b, loc, lanes, sum.low, scale(scales[0]), scale(scales[1]), scale(divisor),
                       parameter(offset).low, type.getElementType().isUnsignedInteger(8));
    }
    output.push_back(finishResult ? math.finish(sum) : sum);
  }
  return success();
}
} // namespace

LogicalResult DeviceEmitter::contract(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape result,
                                     SmallVectorImpl<DeviceValue> &output) {
  auto code = singleStep(op);
  if (code == "pivot_eliminate")
    return inputs.size() == 1 ? determinant(op, inputs[0], result, output)
                              : op->emitOpError("Det expects one input");
  DeviceParameters params(op);
  auto type = cast<RankedTensorType>(result.type);
  auto loc = op->getLoc();
  bool rescale = code == "rescaled_product", adjusted = rescale || code == "zero_adjusted_product";
  DeviceArithmetic math(b, loc, lanes, adjusted ? Type(b.getI32Type()) : type.getElementType());
  bool gemm = code == "affine_product";
  if (!type.hasStaticShape() || inputs.empty() || (!math.supported() && !type.getElementType().isF64()) ||
      llvm::any_of(inputs, [&](const auto &x) {
        auto source = cast<RankedTensorType>(x.logical);
        return !source.hasStaticShape() || (!adjusted && source.getElementType() != type.getElementType());
      }))
    return op->emitOpError("missing shape or precision strategy for ") << code;
  auto factors = gemm && inputs.size() == 3 ? inputs.take_front(2) : inputs;
  SmallVector<DeviceTensor, 2> matrices;
  if (adjusted) {
    for (unsigned slot : {0u, rescale ? 3u : 1u}) {
      if (size_t(params.slot(slot)) >= inputs.size())
        return op->emitOpError("missing matrix");
      const auto &matrix = inputs[params.slot(slot)];
      if (!cast<ShapedType>(matrix.logical).getElementType().isInteger(8))
        return op->emitOpError("expected byte matrix");
      matrices.push_back(matrix);
    }
    factors = matrices;
  }
  ProductSpace space;
  if (code == "batch_product" || gemm || adjusted) {
    if (failed(space.matrix(factors, gemm, params)))
      return op->emitOpError("invalid matrix rank or arity");
  } else if (code == "labeled_product") {
    if (failed(space.einsum(params.text("equation", ""), factors)))
      return op->emitOpError("invalid contraction equation");
  } else {
    return op->emitOpError("missing contraction step ") << code;
  }
  if (failed(space.bind(factors, type.getShape())))
    return op->emitOpError("inconsistent contraction shapes");
  Grid zeros[2], scales[2], divisor, offset;
  if (adjusted) {
    for (unsigned i : {0u, 1u}) {
      auto bind = [&](Grid &grid, int64_t slot) {
        if (size_t(slot) >= inputs.size())
          return failure();
        return grid.bind(inputs[slot], i, sizes(factors[i]), space.operands[i], space);
      };
      auto zero = params.slot(i ? (rescale ? 5 : 3) : 2);
      if ((zero >= 0 && failed(bind(zeros[i], zero))) ||
          (rescale && (zero < 0 || failed(bind(scales[i], params.slot(i ? 4 : 1))))))
        return op->emitOpError("invalid matrix parameter grid");
    }
    if (rescale) {
      auto bind = [&](Grid &grid, int64_t slot) {
        if (size_t(slot) >= inputs.size())
          return failure();
        return grid.bind(inputs[slot], space.free.empty() ? 1 : space.free.back(), type.getShape(), space.free, space);
      };
      if (failed(bind(divisor, params.slot(6))) || failed(bind(offset, params.slot(7))))
        return op->emitOpError("invalid output parameter grid");
    }
  }
  if (!result.capacity)
    return success();
  const DeviceTensor *biasTensor = (gemm && inputs.size() == 3) ? &inputs[2] : nullptr;
  return contractLoop(*this, op, space, factors, biasTensor, gemm,
                      gemm ? params.floating("alpha", 1) : 1.0,
                      gemm ? params.floating("beta", 1) : 1.0,
                      rescale, adjusted, zeros, scales, divisor, offset, result, output);
}

LogicalResult DeviceEmitter::contractMatrix(Operation *op, ArrayRef<DeviceTensor> factors,
                                            const DeviceTensor *bias, double alpha, double beta,
                                            DeviceShape result, SmallVectorImpl<DeviceValue> &output,
                                            bool transposed, bool finishResult) {
  auto type = cast<RankedTensorType>(result.type);
  auto loc = op->getLoc();
  DeviceArithmetic math(b, loc, lanes, type.getElementType());
  if (!type.hasStaticShape() || factors.size() != 2 || (!math.supported() && !type.getElementType().isF64()) ||
      llvm::any_of(factors, [&](const auto &x) {
        auto source = dyn_cast<RankedTensorType>(x.logical);
        return !source || !source.hasStaticShape() || source.getElementType() != type.getElementType();
      }))
    return op->emitOpError("missing shape or precision strategy for matrix product");
  if (bias) {
    auto bType = dyn_cast<RankedTensorType>(bias->logical);
    if (!bType || !bType.hasStaticShape() || bType.getElementType() != type.getElementType())
      return op->emitOpError("missing bias shape or precision for matrix product");
  }
  ProductSpace space;
  if (failed(space.matrix(factors, /*gemm=*/false, DeviceParameters(op))))
    return op->emitOpError("invalid matrix rank or arity");
  if (transposed)
    std::reverse(space.operands[1].begin(), space.operands[1].end());
  if (failed(space.bind(factors, type.getShape())))
    return op->emitOpError("inconsistent contraction shapes");
  if (!result.capacity)
    return success();
  Grid empty[2], emptyGrid;
  return contractLoop(*this, op, space, factors, bias, /*applyScale=*/true,
                      alpha, beta, /*rescale=*/false, /*adjusted=*/false, empty, empty,
                      emptyGrid, emptyGrid, result, output, finishResult);
}
} // namespace tspc::ir
