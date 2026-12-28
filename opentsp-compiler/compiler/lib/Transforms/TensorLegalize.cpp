// Static tensor semantics expressed using the existing layout-independent L0
// subset. Keep this separate from physical vector layout and shard selection.
#include "tspc/Transforms/TensorLegalize.h"
#include "tspc/Transforms/StateVersions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/DenseSet.h"
#include <algorithm>
#include <optional>

using namespace mlir;
namespace shlo = mlir::stablehlo;
namespace {
using Shape = SmallVector<int64_t>;

struct Legalizer {
  OpBuilder b;
  Operation *source;
  int64_t &remaining;
  bool exhausted = false;

  Legalizer(Operation *source, int64_t &remaining) : b(source), source(source), remaining(remaining) {}

  Value make(StringRef name, ValueRange args, RankedTensorType type, ArrayRef<NamedAttribute> attrs = {}) {
    if (remaining <= 0) {
      if (!exhausted)
        source->emitError("static tensor legalization expansion budget exceeded");
      exhausted = true;
      return {};
    }
    --remaining;
    OperationState state(source->getLoc(), name);
    state.addOperands(args);
    state.addTypes(type);
    state.addAttributes(attrs);
    // Direct lowering may receive an already annotated replicated stage.
    // Partition's normal path invokes us before it chooses shardings.
    if (Attribute stage = source->getAttr("tsp_part.stage"))
      state.addAttribute("tsp_part.stage", stage);
    if (auto sharding = source->getAttrOfType<DictionaryAttr>("tsp_part.sharding")) {
      NamedAttrList normalized(sharding);
      SmallVector<Attribute> dims(type.getRank(), b.getDictionaryAttr({
          b.getNamedAttr("axes", b.getArrayAttr({})), b.getNamedAttr("open", b.getBoolAttr(false))}));
      normalized.set("dims", b.getArrayAttr(dims));
      state.addAttribute("tsp_part.sharding", normalized.getDictionary(b.getContext()));
    }
    return b.create(state)->getResult(0);
  }

  RankedTensorType type(Value x) { return cast<RankedTensorType>(x.getType()); }
  std::optional<int64_t> product(ArrayRef<int64_t> dims, int64_t limit) {
    int64_t result = 1;
    for (int64_t n : dims) {
      if (n <= 0 || result > limit / n) return std::nullopt;
      result *= n;
    }
    return result;
  }
  Shape coordinates(int64_t flat, ArrayRef<int64_t> shape) {
    Shape out(shape.size());
    for (int64_t d = int64_t(shape.size()) - 1; d >= 0; --d) {
      out[d] = flat % shape[d];
      flat /= shape[d];
    }
    return out;
  }
  Shape array(StringRef name, int64_t count, int64_t fallback) {
    if (auto attr = source->getAttrOfType<DenseI64ArrayAttr>(name))
      return Shape(attr.asArrayRef());
    return Shape(count, fallback);
  }
  Shape padding(int64_t rank) {
    Shape values(2 * rank, 0);
    if (auto attr = source->getAttrOfType<DenseIntElementsAttr>("padding"))
      values.assign(attr.getValues<int64_t>().begin(), attr.getValues<int64_t>().end());
    return values;
  }
  Value reshape(Value x, ArrayRef<int64_t> shape) {
    if (!x) return {};
    if (type(x).getShape() == shape) return x;
    return make("stablehlo.reshape", x, RankedTensorType::get(shape, type(x).getElementType()));
  }
  Value transpose(Value x, ArrayRef<int64_t> permutation) {
    if (!x) return {};
    Shape shape;
    bool identity = true;
    for (auto [i, d] : llvm::enumerate(permutation)) {
      shape.push_back(type(x).getDimSize(d));
      identity &= int64_t(i) == d;
    }
    if (identity) return x;
    return make("stablehlo.transpose", x, RankedTensorType::get(shape, type(x).getElementType()), {
        b.getNamedAttr("permutation", b.getDenseI64ArrayAttr(permutation))});
  }
  Value box(Value x, ArrayRef<int64_t> start, ArrayRef<int64_t> size) {
    Shape limit, strides(start.size(), 1);
    for (size_t d = 0; d < start.size(); ++d) limit.push_back(start[d] + size[d]);
    return make("stablehlo.slice", x, RankedTensorType::get(size, type(x).getElementType()), {
        b.getNamedAttr("start_indices", b.getDenseI64ArrayAttr(start)),
        b.getNamedAttr("limit_indices", b.getDenseI64ArrayAttr(limit)),
        b.getNamedAttr("strides", b.getDenseI64ArrayAttr(strides))});
  }
  Value join(ValueRange xs, int64_t axis) {
    if (xs.empty()) return {};
    int64_t count = 0;
    for (Value x : xs) {
      if (!x) return {};
      count += type(x).getDimSize(axis);
    }
    return concatenate(xs, type(xs.front()), axis, count);
  }
  Value slice(Value x, int64_t axis, int64_t index) {
    auto t = type(x);
    Shape start(t.getRank(), 0), limit(t.getShape()), strides(t.getRank(), 1), out(t.getShape());
    start[axis] = index;
    limit[axis] = index + 1;
    out[axis] = 1;
    return make("stablehlo.slice", x, RankedTensorType::get(out, t.getElementType()), {
        b.getNamedAttr("start_indices", b.getDenseI64ArrayAttr(start)),
        b.getNamedAttr("limit_indices", b.getDenseI64ArrayAttr(limit)),
        b.getNamedAttr("strides", b.getDenseI64ArrayAttr(strides))});
  }
  Value fill(Value scalar, RankedTensorType t, int64_t axis, int64_t count) {
    Shape shape(t.getShape());
    shape[axis] = count;
    return make("stablehlo.broadcast_in_dim", scalar, RankedTensorType::get(shape, t.getElementType()), {
        b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr({}))});
  }
  Value concatenate(ValueRange xs, RankedTensorType t, int64_t axis, int64_t count) {
    if (xs.size() == 1)
      return xs.front();
    Shape shape(t.getShape());
    shape[axis] = count;
    return make("stablehlo.concatenate", xs, RankedTensorType::get(shape, t.getElementType()), {
        b.getNamedAttr("dimension", b.getI64IntegerAttr(axis))});
  }

  LogicalResult check() {
    for (Type t : source->getOperandTypes()) {
      auto shaped = dyn_cast<RankedTensorType>(t);
      if (!shaped || !shaped.hasStaticShape() || llvm::any_of(shaped.getShape(), [](int64_t n) { return n <= 0; }))
        return source->emitError("static tensor legalization requires positive static dimensions");
    }
    for (Type t : source->getResultTypes()) {
      auto shaped = dyn_cast<RankedTensorType>(t);
      if (!shaped || !shaped.hasStaticShape() || llvm::any_of(shaped.getShape(), [](int64_t n) { return n <= 0; }))
        return source->emitError("static tensor legalization requires positive static dimensions");
    }
    auto nonreplicated = [](DictionaryAttr sharding) {
      if (!sharding) return false;
      if (auto partial = sharding.getAs<ArrayAttr>("partial"); partial && !partial.empty()) return true;
      if (auto dims = sharding.getAs<ArrayAttr>("dims"))
        for (auto d : dims)
          if (auto dict = dyn_cast<DictionaryAttr>(d))
            if (auto axes = dict.getAs<ArrayAttr>("axes"); axes && !axes.empty())
              return true;
      return false;
    };
    auto reject = [&]() {
      return source->emitError("legalize static tensor operators before assigning nonreplicated shardings (including operand and partial layouts)");
    };
    if (nonreplicated(source->getAttrOfType<DictionaryAttr>("tsp_part.sharding"))) return reject();
    SmallVector<Value> work(source->getOperands());
    llvm::DenseSet<Value> seen;
    while (!work.empty()) {
      Value value = work.pop_back_val();
      if (!seen.insert(value).second) continue;
      if (auto arg = dyn_cast<BlockArgument>(value)) {
        if (auto fn = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp()))
          if (nonreplicated(fn.getArgAttrOfType<DictionaryAttr>(arg.getArgNumber(), "tsp_part.sharding")))
            return reject();
      } else if (auto *definition = value.getDefiningOp()) {
        if (nonreplicated(definition->getAttrOfType<DictionaryAttr>("tsp_part.sharding"))) return reject();
        work.append(definition->operand_begin(), definition->operand_end());
      }
    }
    return success();
  }

  Value stridedBox(Value x, ArrayRef<int64_t> start, ArrayRef<int64_t> size,
                   ArrayRef<int64_t> strides) {
    Shape limit;
    for (size_t d = 0; d < start.size(); ++d)
      limit.push_back(start[d] + (size[d] - 1) * strides[d] + 1);
    return make("stablehlo.slice", x, RankedTensorType::get(size, type(x).getElementType()), {
        b.getNamedAttr("start_indices", b.getDenseI64ArrayAttr(start)),
        b.getNamedAttr("limit_indices", b.getDenseI64ArrayAttr(limit)),
        b.getNamedAttr("strides", b.getDenseI64ArrayAttr(strides))});
  }

  Value broadcast(Value scalar, ArrayRef<int64_t> shape) {
    return make("stablehlo.broadcast_in_dim", scalar,
                RankedTensorType::get(shape, type(scalar).getElementType()), {
        b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr({}))});
  }

  // Interior padding inserts an axis, concatenates the fill, then flattens it.
  // Neither interior nor edge padding expands in proportion to tensor volume.
  Value padded(Value value, Value scalar, ArrayRef<int64_t> low,
               ArrayRef<int64_t> high, ArrayRef<int64_t> gap) {
    if (!value || !scalar) return {};
    for (int64_t axis = 0; axis < type(value).getRank(); ++axis) {
      if (!low[axis] && !high[axis] && !gap[axis]) continue;
      Shape shape(type(value).getShape());
      __int128 expanded = (__int128)(shape[axis] - 1) * (gap[axis] + (__int128)1) + 1;
      __int128 output = expanded + low[axis] + high[axis];
      if (expanded > INT64_MAX || output > INT64_MAX || output <= 0) {
        source->emitError("padding geometry cannot be represented by a positive static tensor");
        return {};
      }
      int64_t count = int64_t(output);
      __int128 beginWide = std::max<__int128>(0, -(__int128)low[axis]);
      __int128 endWide = std::min<__int128>(expanded, output - low[axis]);
      if (beginWide >= endWide) {
        shape[axis] = count;
        value = broadcast(scalar, shape);
        if (!value) return {};
        continue;
      }
      int64_t begin = int64_t(beginWide), end = int64_t(endWide);
      if (gap[axis] && shape[axis] > 1) {
        Shape inserted(shape);
        inserted.insert(inserted.begin() + axis + 1, 1);
        value = reshape(value, inserted);
        inserted[axis + 1] = gap[axis];
        Value fillValue = broadcast(scalar, inserted);
        if (!value || !fillValue) return {};
        value = join({value, fillValue}, axis + 1);
        if (!value) return {};
        __int128 packed = (__int128)shape[axis] * (gap[axis] + (__int128)1);
        if (packed > INT64_MAX) {
          source->emitError("interior padding packed geometry exceeds signed tensor size");
          return {};
        }
        shape[axis] = int64_t(packed);
        value = reshape(value, shape);
        if (!value) return {};
      }
      Shape start(shape.size(), 0), size(shape);
      start[axis] = begin;
      size[axis] = end - begin;
      value = box(value, start, size);
      if (!value) return {};
      SmallVector<Value> pieces;
      int64_t left = std::max<int64_t>(0, low[axis]);
      if (left) pieces.push_back(fill(scalar, type(value), axis, left));
      pieces.push_back(value);
      int64_t right = count - left - size[axis];
      if (right) pieces.push_back(fill(scalar, type(value), axis, right));
      value = join(pieces, axis);
      if (!value) return {};
    }
    return value;
  }

  LogicalResult pad(shlo::PadOp op) {
    if (failed(check())) return failure();
    Value value = padded(op.getOperand(), op.getPaddingValue(), op.getEdgePaddingLow(),
                         op.getEdgePaddingHigh(), op.getInteriorPadding());
    if (!value) return failure();
    op.getResult().replaceAllUsesWith(value);
    op.erase();
    return success();
  }

  LogicalResult convert(shlo::ConvertOp op) {
    Type from = type(op.getOperand()).getElementType(), to = op.getType().getElementType();
    SmallVector<Type, 3> path;
    if (from.isInteger(1) && (to.isInteger(8) || to.isF32() || to.isF16())) {
      path.push_back(b.getI32Type());
      if (to.isF16()) path.push_back(b.getF32Type());
      path.push_back(to);
    } else if ((from.isInteger(8) || from.isInteger(32)) && to.isF16()) {
      // Integers in the finite f16 range are exactly representable in f32;
      // values beyond it overflow f16 either way, so this introduces no double
      // rounding discrepancy. Boolean conversion first selects exact 0 or 1.
      path = {b.getF32Type(), to};
    } else if ((from.isF32() || from.isF16()) && to.isInteger(8)) {
      if (from.isF16()) path.push_back(b.getF32Type());
      path.push_back(b.getI32Type());
      path.push_back(to);
    }
    if (path.empty()) return success();
    Value value = op.getOperand();
    for (Type element : path) {
      value = make("stablehlo.convert", value, RankedTensorType::get(op.getType().getShape(), element));
      if (!value) return failure();
    }
    op.getResult().replaceAllUsesWith(value);
    op.erase();
    return success();
  }

  LogicalResult reverse(shlo::ReverseOp op) {
    // This is a native layout permutation, not an IR expansion.
    return check();
  }

  LogicalResult integerDot(shlo::DotGeneralOp op) {
    if (failed(check())) return failure();
    auto dn = op.getDotDimensionNumbers();
    auto normalize = [&](Value value, ArrayRef<int64_t> batch, ArrayRef<int64_t> contract) -> Value {
      Shape order(batch), free, sizes;
      for (int64_t d = 0; d < type(value).getRank(); ++d)
        if (!llvm::is_contained(batch, d) && !llvm::is_contained(contract, d)) free.push_back(d);
      order.append(free); order.append(contract.begin(), contract.end());
      for (auto dimensions : {batch, ArrayRef<int64_t>(free), contract}) {
        Shape part;
        for (int64_t d : dimensions) part.push_back(type(value).getDimSize(d));
        auto count = product(part, INT64_MAX);
        if (!count) return {};
        sizes.push_back(*count);
      }
      return reshape(transpose(value, order), sizes);
    };
    Value lhs = normalize(op.getLhs(), dn.getLhsBatchingDimensions(), dn.getLhsContractingDimensions());
    Value rhs = normalize(op.getRhs(), dn.getRhsBatchingDimensions(), dn.getRhsContractingDimensions());
    if (!lhs || !rhs) return failure();
    int64_t batch = type(lhs).getDimSize(0), rows = type(lhs).getDimSize(1), columns = type(rhs).getDimSize(1);
    auto resultType = RankedTensorType::get({batch, rows, columns}, b.getI32Type());
    auto scalar = RankedTensorType::get({}, b.getI32Type());
    Value zero = make("stablehlo.constant", {}, scalar, {
        b.getNamedAttr("value", DenseElementsAttr::get(scalar, b.getI32IntegerAttr(0)))});
    if (!zero) return failure();
    Value result = broadcast(zero, resultType.getShape());
    if (!result) return failure();
    for (int64_t k = 0; k < type(lhs).getDimSize(2); ++k) {
      Value left = reshape(slice(lhs, 2, k), {batch, rows});
      Value right = reshape(slice(rhs, 2, k), {batch, columns});
      if (!left || !right) return failure();
      left = make("stablehlo.broadcast_in_dim", left, resultType, {
          b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr({0, 1}))});
      right = make("stablehlo.broadcast_in_dim", right, resultType, {
          b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr({0, 2}))});
      if (!left || !right) return failure();
      Value term = make("stablehlo.multiply", {left, right}, resultType);
      if (!term) return failure();
      result = make("stablehlo.add", {result, term}, resultType);
      if (!result) return failure();
    }
    result = reshape(result, type(op.getResult()).getShape());
    if (!result) return failure();
    op.getResult().replaceAllUsesWith(result);
    op.erase();
    return success();
  }

  LogicalResult dot(shlo::DotGeneralOp op) {
    if (auto precision = op->getAttrOfType<ArrayAttr>("precision_config"))
      for (Attribute attr : precision)
        if (cast<shlo::PrecisionAttr>(attr).getValue() != shlo::Precision::DEFAULT)
          return op.emitError("static legalization requires DEFAULT dot precision");
    if (op->hasAttr("algorithm"))
      return op.emitError("explicit dot algorithms are unsupported");
    auto resultType = type(op.getResult());
    if (resultType.getElementType().isInteger(32)) return integerDot(op);
    if (!resultType.getElementType().isF32() && !resultType.getElementType().isF16())
      return op.emitError("dot result requires f16 or f32");
    auto dn = op.getDotDimensionNumbers();
    auto lb = dn.getLhsBatchingDimensions(), rb = dn.getRhsBatchingDimensions();
    auto lc = dn.getLhsContractingDimensions(), rc = dn.getRhsContractingDimensions();
    auto lane = [&](Value value) {
      auto shape = type(value).getShape();
      int64_t d = shape.size() - 1;
      while (d > 0 && shape[d] == 1) --d;
      return d;
    };
    bool canonical = lc.size() == 1 && lc[0] == lane(op.getLhs()) && rc[0] == lane(op.getRhs());
    for (auto [i, d] : llvm::enumerate(lb))
      canonical &= d == int64_t(i) && rb[i] == int64_t(i) && d < lane(op.getLhs()) && rb[i] < lane(op.getRhs());
    bool halfResult = resultType.getElementType().isF16();
    if (canonical && !halfResult) return success();
    if (failed(check())) return failure();
    Value lhs = op.getLhs(), rhs = op.getRhs();
    if (halfResult) {
      lhs = make("stablehlo.convert", lhs, RankedTensorType::get(type(lhs).getShape(), b.getF32Type()));
      rhs = make("stablehlo.convert", rhs, RankedTensorType::get(type(rhs).getShape(), b.getF32Type()));
      if (!lhs || !rhs) return failure();
    }
    auto normalizedType = RankedTensorType::get(resultType.getShape(), b.getF32Type());
    Value value;
    if (!canonical) {
      auto groups = [&](Value x, ArrayRef<int64_t> batch, ArrayRef<int64_t> contract) {
        Shape order(batch), free, sizes;
        for (int64_t d = 0; d < type(x).getRank(); ++d)
          if (!llvm::is_contained(batch, d) && !llvm::is_contained(contract, d)) free.push_back(d);
        order.append(free); order.append(contract.begin(), contract.end());
        for (auto dims : {batch, ArrayRef<int64_t>(free), contract}) {
          Shape part;
          for (int64_t d : dims) part.push_back(type(x).getDimSize(d));
          auto count = product(part, INT32_MAX);
          if (!count) return std::make_pair(Shape{}, Shape{});
          sizes.push_back(*count);
        }
        return std::make_pair(order, sizes);
      };
      auto [lo, ls] = groups(lhs, lb, lc);
      auto [ro, rs] = groups(rhs, rb, rc);
      if (ls.empty() || rs.empty() || !product(ls, INT64_MAX) || !product(rs, INT64_MAX) ||
          !product(resultType.getShape(), INT64_MAX))
        return op.emitError("static tensor legalization expansion budget exceeded");
      lhs = reshape(transpose(lhs, lo), ls); rhs = reshape(transpose(rhs, ro), rs);
      if (!lhs || !rhs) return failure();
      normalizedType = RankedTensorType::get({ls[0], ls[1], rs[1]}, b.getF32Type());
      // A single-term contraction is an outer product. Padding K to two
      // forces the lane-oriented dot path to reduce a full physical vector
      // separately for every output scalar. Broadcast across the output lanes
      // instead, retaining the existing positive-zero accumulation boundary.
      if (ls[2] == 1) {
        rhs = reshape(rhs, {rs[0], 1, rs[1]});
        if (!rhs) return failure();
        auto expand = [&](Value x) {
          return make("stablehlo.broadcast_in_dim", x, normalizedType, {
              b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr({0, 1, 2}))});
        };
        lhs = expand(lhs); rhs = expand(rhs);
        if (!lhs || !rhs) return failure();
        Value product = make("stablehlo.multiply", {lhs, rhs}, normalizedType);
        Value zero = make("stablehlo.constant", {}, normalizedType, {
            b.getNamedAttr("value", DenseElementsAttr::get(normalizedType, b.getZeroAttr(b.getF32Type())))});
        if (!product || !zero) return failure();
        value = make("stablehlo.add", {product, zero}, normalizedType);
        if (!value) return failure();
      }
      dn = shlo::DotDimensionNumbersAttr::get(b.getContext(), {0}, {0}, {2}, {2});
    }
    if (!value)
      value = make("stablehlo.dot_general", {lhs, rhs}, normalizedType, {
          b.getNamedAttr("dot_dimension_numbers", dn)});
    value = reshape(value, resultType.getShape());
    if (!value) return failure();
    if (halfResult) value = make("stablehlo.convert", value, resultType);
    if (!value) return failure();
    op.getResult().replaceAllUsesWith(value);
    op.erase();
    return success();
  }

  LogicalResult convolution(shlo::ConvolutionOp op) {
    if (failed(check())) return failure();
    auto lhsType = type(op.getLhs()), rhsType = type(op.getRhs());
    auto resultType = cast<RankedTensorType>(op.getType());
    if (!lhsType.getElementType().isF32() || !rhsType.getElementType().isF32() ||
        !resultType.getElementType().isF32())
      return op.emitError("static convolution legalization requires f32 source arithmetic");
    if (op.getBatchGroupCount() != 1)
      return op.emitError("static convolution legalization requires batch_group_count = 1");
    if (auto precision = op->getAttrOfType<ArrayAttr>("precision_config"))
      for (Attribute attr : precision)
        if (cast<shlo::PrecisionAttr>(attr).getValue() != shlo::Precision::DEFAULT)
          return op.emitError("static legalization requires DEFAULT convolution precision");
    auto dn = op.getDimensionNumbers();
    auto inputSpatial = dn.getInputSpatialDimensions(), kernelSpatial = dn.getKernelSpatialDimensions();
    auto outputSpatial = dn.getOutputSpatialDimensions();
    int64_t rank = inputSpatial.size();
    if (rank < 1 || rank > 3)
      return op.emitError("static convolution legalization supports one through three spatial dimensions");
    int64_t groups = op.getFeatureGroupCount();
    int64_t inFeatures = rhsType.getDimSize(dn.getKernelInputFeatureDimension());
    int64_t outFeatures = rhsType.getDimSize(dn.getKernelOutputFeatureDimension());
    int64_t groupOutputs = outFeatures / groups;
    Shape kernelShape, outputShape{lhsType.getDimSize(dn.getInputBatchDimension())};
    for (int64_t d : kernelSpatial) kernelShape.push_back(rhsType.getDimSize(d));
    for (int64_t d : outputSpatial) outputShape.push_back(resultType.getDimSize(d));
    Shape contracted(kernelShape);
    contracted.push_back(inFeatures);
    auto K = product(contracted, INT64_MAX), positions = product(outputShape, INT64_MAX);
    auto kernels = product(kernelShape, remaining);
    if (!K || !positions || !kernels)
      return op.emitError("convolution geometry exceeds representable tensor or kernel expansion size");
    Shape order{dn.getKernelOutputFeatureDimension()};
    order.append(kernelSpatial.begin(), kernelSpatial.end());
    order.push_back(dn.getKernelInputFeatureDimension());
    Value kernel = reshape(transpose(op.getRhs(), order), {outFeatures, *K});
    if (!kernel) return failure();
    auto scalarType = RankedTensorType::get({}, b.getF32Type());
    Value zero = make("stablehlo.constant", {}, scalarType, {
        b.getNamedAttr("value", DenseElementsAttr::get(scalarType, b.getF32FloatAttr(0.0)))});
    if (!zero) return failure();
    Shape strides = array("window_strides", rank, 1), lhsDilate = array("lhs_dilation", rank, 1);
    Shape rhsDilate = array("rhs_dilation", rank, 1), pad = padding(rank);
    auto reversal = op->getAttrOfType<DenseBoolArrayAttr>("window_reversal");
    Shape inputOrder{dn.getInputBatchDimension()}, low{0}, high{0}, gaps{0};
    inputOrder.append(inputSpatial.begin(), inputSpatial.end());
    inputOrder.push_back(dn.getInputFeatureDimension());
    for (int64_t d = 0; d < rank; ++d) {
      low.push_back(pad[2*d]); high.push_back(pad[2*d+1]); gaps.push_back(lhsDilate[d]-1);
    }
    low.push_back(0); high.push_back(0); gaps.push_back(0);
    Value input = padded(transpose(op.getLhs(), inputOrder), zero, low, high, gaps);
    if (!input) return failure();
    SmallVector<Value> groupValues;
    for (int64_t group = 0; group < groups; ++group) {
      SmallVector<Value> patch;
      for (int64_t k = 0; k < *kernels; ++k) {
        Shape coordinate = coordinates(k, kernelShape), start(rank+2, 0), size(outputShape), step{1};
        size.push_back(inFeatures);
        for (int64_t d = 0; d < rank; ++d) {
          int64_t window = reversal && reversal[d] ? kernelShape[d] - 1 - coordinate[d] : coordinate[d];
          start[d+1] = window * rhsDilate[d];
          step.push_back(strides[d]);
        }
        start.back() = group * inFeatures;
        step.push_back(1);
        Value tile = stridedBox(input, start, size, step);
        if (!tile) return failure();
        patch.push_back(reshape(tile, {*positions, inFeatures}));
      }
      Value x = join(patch, 1);
      Value w = groups == 1 ? kernel : box(kernel, {group * groupOutputs, 0}, {groupOutputs, *K});
      if (!x || !w) return failure();
      Value value;
      if (*K == 1) {
        w = reshape(w, {1, groupOutputs});
        auto full = RankedTensorType::get({*positions, groupOutputs}, b.getF32Type());
        x = make("stablehlo.broadcast_in_dim", x, full, {
            b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr({0, 1}))});
        w = make("stablehlo.broadcast_in_dim", w, full, {
            b.getNamedAttr("broadcast_dimensions", b.getDenseI64ArrayAttr({0, 1}))});
        if (!w || !x) return failure();
        value = make("stablehlo.multiply", {x, w}, full);
      } else {
        value = make("stablehlo.dot_general", {x, w}, RankedTensorType::get({*positions, groupOutputs}, b.getF32Type()), {
            b.getNamedAttr("dot_dimension_numbers", shlo::DotDimensionNumbersAttr::get(
                b.getContext(), {}, {}, {1}, {1}))});
      }
      if (!value) return failure();
      groupValues.push_back(value);
    }
    outputShape.push_back(outFeatures);
    Value result = reshape(join(groupValues, 1), outputShape);
    Shape outputOrder(resultType.getRank());
    outputOrder[dn.getOutputBatchDimension()] = 0;
    outputOrder[dn.getOutputFeatureDimension()] = rank + 1;
    for (int64_t d = 0; d < rank; ++d) outputOrder[outputSpatial[d]] = d + 1;
    result = transpose(result, outputOrder);
    if (!result) return failure();
    op.getResult().replaceAllUsesWith(result);
    op.erase();
    return success();
  }

  LogicalResult reduceWindow(shlo::ReduceWindowOp op) {
    if (failed(check())) return failure();
    if (op.getInputs().size() != 1 || op.getInitValues().size() != 1 || op->getNumResults() != 1)
      return op.emitError("static reduce_window requires one input and initializer");
    Value input = op.getInputs()[0], init = op.getInitValues()[0];
    auto in = type(input), out = cast<RankedTensorType>(op->getResult(0).getType());
    if (!in.getElementType().isF32() || !type(init).getElementType().isF32() || !out.getElementType().isF32())
      return op.emitError("static reduce_window requires f32 source arithmetic");
    Block &body = op->getRegion(0).front();
    if (body.getNumArguments() != 2 || body.getOperations().size() != 2)
      return op.emitError("static reduce_window requires a canonical add/maximum/minimum body");
    Operation &binary = body.front();
    auto ret = dyn_cast<shlo::ReturnOp>(body.getTerminator());
    if (!isa<shlo::AddOp, shlo::MaxOp, shlo::MinOp>(binary) || !ret || ret.getNumOperands() != 1 ||
        ret.getOperand(0) != binary.getResult(0) || binary.getOperand(0) != body.getArgument(0) ||
        binary.getOperand(1) != body.getArgument(1))
      return op.emitError("static reduce_window requires a canonical add/maximum/minimum body");
    int64_t rank = in.getRank();
    Shape window = array("window_dimensions", rank, 1), strides = array("window_strides", rank, 1);
    Shape base = array("base_dilations", rank, 1), dilation = array("window_dilations", rank, 1), pad = padding(rank);
    auto windows = product(window, remaining);
    if (!windows) return op.emitError("window kernel expansion size exceeded");
    Shape low, high, gaps;
    for (int64_t d = 0; d < rank; ++d) {
      low.push_back(pad[2*d]); high.push_back(pad[2*d+1]); gaps.push_back(base[d]-1);
    }
    input = padded(input, init, low, high, gaps);
    if (!input) return failure();
    Value result = broadcast(init, out.getShape());
    if (!result) return failure();
    for (int64_t w = 0; w < *windows; ++w) {
      Shape index = coordinates(w, window), start(rank);
      for (int64_t d = 0; d < rank; ++d) start[d] = index[d] * dilation[d];
      Value element = stridedBox(input, start, out.getShape(), strides);
      if (!element) return failure();
      result = make(binary.getName().getStringRef(), {result, element}, out);
      if (!result) return failure();
    }
    if (!result) return failure();
    op->getResult(0).replaceAllUsesWith(result);
    op.erase();
    return success();
  }

  LogicalResult reduce(shlo::ReduceOp op) {
    if (op.getInputs().size() != 1 || op.getInitValues().size() != 1 || op->getNumResults() != 1)
      return op.emitError("functional reduction requires one input and initializer");
    Value input = op.getInputs()[0], init = op.getInitValues()[0];
    auto in = type(input), out = type(op->getResult(0));
    Block &body = op.getBody().front();
    if (body.getNumArguments() != 2 || body.getOperations().size() != 2)
      return op.emitError("functional reduction requires a canonical add/maximum/minimum body");
    Operation &binary = body.front();
    auto ret = dyn_cast<shlo::ReturnOp>(body.getTerminator());
    if (!isa<shlo::AddOp, shlo::MaxOp, shlo::MinOp>(binary) || !ret || ret.getNumOperands() != 1 ||
        ret.getOperand(0) != binary.getResult(0) ||
        !((binary.getOperand(0) == body.getArgument(0) && binary.getOperand(1) == body.getArgument(1)) ||
          (binary.getOperand(1) == body.getArgument(0) && binary.getOperand(0) == body.getArgument(1))))
      return op.emitError("functional reduction requires a canonical add/maximum/minimum body");
    // Preserve the existing vector reduction optimization. Everything else uses
    // typed slice/fold operations, with the source initializer included once.
    auto literal = init.getDefiningOp<shlo::ConstantOp>();
    if (in.getElementType().isF32() && op.getDimensions().size() == 1 && literal)
      return success();
    if (failed(check())) return failure();
    Shape axes(op.getDimensions()), reducedShape, window(in.getShape());
    llvm::sort(axes);
    for (int64_t axis : axes) {
      reducedShape.push_back(in.getDimSize(axis));
      window[axis] = 1;
    }
    auto count = product(reducedShape, remaining);
    if (!count) return op.emitError("reduction expansion size exceeded");
    Value result = broadcast(init, out.getShape());
    if (!result) return failure();
    for (int64_t i = 0; i < *count; ++i) {
      Shape coordinate = coordinates(i, reducedShape), start(in.getRank(), 0);
      for (auto [index, axis] : llvm::enumerate(axes)) start[axis] = coordinate[index];
      Value part = reshape(box(input, start, window), out.getShape());
      if (!part) return failure();
      result = make(binary.getName().getStringRef(), {result, part}, out);
      if (!result) return failure();
    }
    op->getResult(0).replaceAllUsesWith(result);
    op.erase();
    return success();
  }

  LogicalResult gather(shlo::GatherOp op) {
    if (failed(check())) return failure();
    auto constant = op.getStartIndices().getDefiningOp<shlo::ConstantOp>();
    auto indices = constant ? dyn_cast<DenseIntElementsAttr>(constant.getValue()) : DenseIntElementsAttr();
    auto indexType = type(op.getStartIndices()), operandType = type(op.getOperand());
    auto outputType = cast<RankedTensorType>(op.getType());
    if (!indices || (!indexType.getElementType().isInteger(32) && !indexType.getElementType().isInteger(64)))
      return op.emitError("static gather requires compile-time integer indices (i32/i64)");
    auto dn = op.getDimensionNumbers();
    if (!dn.getOperandBatchingDims().empty() || !dn.getStartIndicesBatchingDims().empty())
      return op.emitError("static gather operand batching dimensions require separate legalization");
    int64_t vectorDimension = dn.getIndexVectorDim();
    Shape batchShape, windowShape, sizes(op.getSliceSizes());
    for (int64_t d = 0; d < indexType.getRank(); ++d)
      if (d != vectorDimension) batchShape.push_back(indexType.getDimSize(d));
    for (int64_t d = 0; d < operandType.getRank(); ++d)
      if (!llvm::is_contained(dn.getCollapsedSliceDims(), d)) windowShape.push_back(sizes[d]);
    auto batches = product(batchShape, remaining), window = product(windowShape, remaining);
    if (!batches || !window || *batches > remaining / *window || indices.getNumElements() > remaining)
      return op.emitError("static tensor legalization expansion budget exceeded");
    SmallVector<int64_t> values;
    for (APInt value : indices.getValues<APInt>()) values.push_back(value.getSExtValue());
    SmallVector<Value> windows;
    Shape packed{1};
    packed.append(windowShape);
    for (int64_t batch = 0; batch < *batches; ++batch) {
      Shape batchIndex = coordinates(batch, batchShape), index(indexType.getRank(), 0), start(operandType.getRank(), 0);
      for (int64_t d = 0, next = 0; d < indexType.getRank(); ++d)
        if (d != vectorDimension) index[d] = batchIndex[next++];
      for (auto [component, dimension] : llvm::enumerate(dn.getStartIndexMap())) {
        if (vectorDimension < indexType.getRank()) index[vectorDimension] = component;
        int64_t flat = 0;
        for (int64_t d = 0; d < indexType.getRank(); ++d)
          flat = flat * indexType.getDimSize(d) + index[d];
        // StableHLO clamps the start so the entire declared slice fits, rather
        // than clipping individual result coordinates or wrapping negatives.
        start[dimension] = std::clamp(values[flat], int64_t(0), operandType.getDimSize(dimension) - sizes[dimension]);
      }
      Value value = reshape(box(op.getOperand(), start, sizes), packed);
      if (!value) return failure();
      windows.push_back(value);
    }
    Shape canonical = batchShape;
    canonical.append(windowShape);
    Value result = reshape(join(windows, 0), canonical);
    Shape permutation(outputType.getRank());
    for (auto [i, dimension] : llvm::enumerate(dn.getOffsetDims()))
      permutation[dimension] = batchShape.size() + i;
    for (int64_t d = 0, next = 0; d < outputType.getRank(); ++d)
      if (!llvm::is_contained(dn.getOffsetDims(), d)) permutation[d] = next++;
    result = transpose(result, permutation);
    if (!result) return failure();
    op.getResult().replaceAllUsesWith(result);
    op.erase();
    if (constant->use_empty()) constant.erase();
    return success();
  }
};

struct TensorLegalizePass : PassWrapper<TensorLegalizePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TensorLegalizePass)
  StringRef getArgument() const override { return "tspc-legalize-tensors"; }
  StringRef getDescription() const override { return "structural static tensor legalization before sharding and layout"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<shlo::StablehloDialect>(); }
  void runOnOperation() override {
    if (failed(tspc::legalizeStaticTensorOps(getOperation())))
      signalPassFailure();
  }
};
} // namespace

namespace tspc {
LogicalResult legalizeStaticTensorOps(ModuleOp module, int64_t maxExpandedOps) {
  if (failed(legalizeStateVersions(module))) return failure();
  auto main = module.lookupSymbol<func::FuncOp>("main");
  if (!main)
    return success();
  // Normalize conversions before rewriting enclosing reductions/windows, which
  // may erase their bodies. Every introduced pair has a native conversion.
  SmallVector<shlo::ConvertOp> conversions;
  main.walk([&](shlo::ConvertOp op) { conversions.push_back(op); });
  for (auto op : conversions) {
    int64_t remaining = maxExpandedOps;
    Legalizer l(op, remaining);
    if (failed(l.convert(op))) return failure();
  }
  SmallVector<Operation *> work;
  main.walk([&](Operation *op) {
    if (isa<shlo::PadOp, shlo::ReverseOp, shlo::ConvolutionOp, shlo::ReduceWindowOp, shlo::ReduceOp, shlo::GatherOp, shlo::DotGeneralOp>(op))
      work.push_back(op);
  });
  for (auto *op : work) {
    int64_t remaining = maxExpandedOps;
    Legalizer l(op, remaining);
    LogicalResult result = failure();
    if (auto pad = dyn_cast<shlo::PadOp>(op)) result = l.pad(pad);
    else if (auto reverse = dyn_cast<shlo::ReverseOp>(op)) result = l.reverse(reverse);
    else if (auto convolution = dyn_cast<shlo::ConvolutionOp>(op)) result = l.convolution(convolution);
    else if (auto window = dyn_cast<shlo::ReduceWindowOp>(op)) result = l.reduceWindow(window);
    else if (auto reduce = dyn_cast<shlo::ReduceOp>(op)) result = l.reduce(reduce);
    else if (auto gather = dyn_cast<shlo::GatherOp>(op)) result = l.gather(gather);
    else if (auto dot = dyn_cast<shlo::DotGeneralOp>(op)) result = l.dot(dot);
    if (failed(result))
      return failure();
  }
  return success();
}
void registerTensorLegalize() { PassRegistration<TensorLegalizePass>(); }
} // namespace tspc
