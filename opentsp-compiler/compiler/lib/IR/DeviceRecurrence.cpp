#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceWords.h"
#include "tspc/Kernel/KernelOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/APFloat.h"
#include <cmath>
#include <cstring>
#include <limits>

using namespace mlir;
namespace tspc::ir {
namespace {

bool isFloatSupported(Type t) { return t.isF16() || t.isBF16() || t.isF32() || t.isF64(); }

bool isValidIntLenType(Type t) { return t.isInteger(32) || t.isInteger(64); }

struct FloatOps {
  OpBuilder &b;
  Location loc;
  int64_t lanes;
  bool is64;
  VectorType fpVec, f16Vec;
  DeviceWords words;
  DeviceFloat fp;
  DeviceDouble dp;

  FloatOps(OpBuilder &b, Location loc, int64_t lanes, bool is64)
      : b(b), loc(loc), lanes(lanes), is64(is64), fpVec(VectorType::get({lanes}, b.getF32Type())),
        f16Vec(VectorType::get({lanes}, b.getF16Type())), words(b, loc, lanes), fp(b, loc, lanes), dp(b, loc, lanes) {}

  DeviceValue zero() { return is64 ? words.integer(0) : DeviceValue(fp.constant(0.0f)); }
  DeviceValue one() { return is64 ? words.integer(INT64_C(0x3ff0000000000000)) : DeviceValue(fp.constant(1.0f)); }

  DeviceValue constantRaw(double v) {
    if (is64) {
      uint64_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      return words.integer(int64_t(bits));
    }
    return DeviceValue(fp.constant(float(v)));
  }

  DeviceValue add(DeviceValue x, DeviceValue y) {
    return is64 ? dp.add(x, y) : DeviceValue(arith::AddFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue sub(DeviceValue x, DeviceValue y) {
    return is64 ? dp.add(x, y, /*subtract=*/true) : DeviceValue(arith::SubFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue mul(DeviceValue x, DeviceValue y) {
    return is64 ? dp.product(x, y) : DeviceValue(arith::MulFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue div(DeviceValue x, DeviceValue y) {
    return is64 ? dp.product(x, y, /*divide=*/true) : DeviceValue(fp.divide(x.low, y.low));
  }
  DeviceValue neg(DeviceValue x) {
    return is64 ? *dp.scalar(nullptr, "neg", {x}) : DeviceValue(arith::NegFOp::create(b, loc, x.low));
  }
  DeviceValue abs(DeviceValue x) {
    return is64 ? *dp.scalar(nullptr, "abs", {x}) : DeviceValue(math::AbsFOp::create(b, loc, x.low));
  }
  DeviceValue min(DeviceValue x, DeviceValue y) {
    return is64 ? *dp.scalar(nullptr, "min", {x, y}) : DeviceValue(arith::MinNumFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue max(DeviceValue x, DeviceValue y) {
    return is64 ? *dp.scalar(nullptr, "max", {x, y}) : DeviceValue(arith::MaxNumFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue exp(DeviceValue x) { return is64 ? dp.exp(x) : DeviceValue(math::ExpOp::create(b, loc, x.low)); }
  DeviceValue log(DeviceValue x) { return is64 ? dp.log(x) : DeviceValue(fp.log(x.low)); }
  DeviceValue tanh(DeviceValue x) { return is64 ? dp.tanh(x) : DeviceValue(math::TanhOp::create(b, loc, x.low)); }

  Value ltPred(DeviceValue x, DeviceValue y) {
    if (is64)
      return dp.scalar(nullptr, "lt", {x, y})->low;
    return words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, x.low, y.low));
  }
  Value gtPred(DeviceValue x, DeviceValue y) {
    if (is64)
      return dp.scalar(nullptr, "gt", {x, y})->low;
    return words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, x.low, y.low));
  }
  DeviceValue select(Value cond, DeviceValue x, DeviceValue y) {
    return is64 ? words.select(cond, x, y) : DeviceValue(arith::SelectOp::create(b, loc, cond, x.low, y.low));
  }
  DeviceValue selectPred(Value pred, DeviceValue x, DeviceValue y) { return select(words.mask(pred), x, y); }

  DeviceValue sigmoid(Operation *op, DeviceValue x) {
    if (!is64)
      return DeviceValue(fp.activation(op, "sigmoid", x.low));
    DeviceValue e = exp(neg(abs(x)));
    DeviceValue pos = div(one(), add(one(), e));
    return selectPred(ltPred(x, zero()), mul(e, pos), pos);
  }

  DeviceValue toCompute(DeviceValue raw, Type srcElem) {
    if (srcElem.isF64())
      return is64 ? raw : DeviceValue(dp.narrow(raw));
    Value f32Val = srcElem.isF32()   ? raw.low
                   : srcElem.isF16() ? Value(arith::ExtFOp::create(b, loc, fpVec, raw.low))
                                     : fp.unpackBFloat(raw.low);
    return is64 ? dp.extend(f32Val) : DeviceValue(f32Val);
  }

  DeviceValue roundTo(Type elem, DeviceValue v) {
    if (is64 || elem.isF32() || elem.isF64())
      return v;
    if (elem.isF16()) {
      Value half = arith::TruncFOp::create(b, loc, f16Vec, v.low);
      return DeviceValue(arith::ExtFOp::create(b, loc, fpVec, half));
    }
    return DeviceValue(fp.unpackBFloat(fp.packBFloat(v.low)));
  }

  DeviceValue packTo(DeviceValue v, Type dstElem) {
    if (dstElem.isF64())
      return is64 ? v : dp.extend(v.low);
    bool narrowOdd = dstElem.isF16() || dstElem.isBF16();
    Value f32Val = is64 ? dp.narrow(v, narrowOdd) : v.low;
    if (dstElem.isF32())
      return DeviceValue(f32Val);
    if (dstElem.isF16())
      return DeviceValue(arith::TruncFOp::create(b, loc, f16Vec, f32Val));
    return DeviceValue(fp.packBFloat(f32Val));
  }
};

DeviceValue loadLengthsI64(OpBuilder &b, Location loc, DeviceWords &words, DeviceLanes &moves,
                           const DeviceTensor &lengths, ArrayRef<int64_t> offsets) {
  DeviceValue raw = lengths.read(moves, loc, offsets);
  if (!raw.high) {
    Value neg = words.mask(words.less(raw.low, words.constant(0)));
    raw.high = arith::SelectOp::create(b, loc, neg, words.constant(-1), words.constant(0));
  }
  return raw;
}

DeviceTensor assembleMatrix(DeviceEmitter &device, Location loc, int64_t lanes, ArrayRef<DeviceTensor> columns,
                            int64_t totalElems, Type logicalType,
                            llvm::function_ref<std::pair<int64_t, int64_t>(int64_t)> mapFn) {
  DeviceTensor out;
  out.logical = logicalType;
  out.capacity = totalElems;
  for (int64_t first = 0; first < totalElems; first += lanes) {
    SmallVector<std::pair<int64_t, int64_t>> refs;
    int64_t end = std::min(first + lanes, totalElems);
    for (int64_t i = first; i < end; ++i)
      refs.push_back(mapFn(i));
    out.append(device.assemble(loc, columns, refs));
  }
  return out;
}

Value boolConstantVec(OpBuilder &b, Location loc, int64_t lanes, ArrayRef<bool> bits) {
  return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()), bits));
}

DeviceValue splatElem(DeviceLanes &moves, Location loc, const DeviceTensor &src, int64_t n, int64_t offset) {
  return src.read(moves, loc, SmallVector<int64_t>(n, offset));
}

FailureOr<SmallVector<int64_t>> bindOutputs(Operation *op, const GraphIndex &index,
                                            MutableArrayRef<DeviceShape> shapes, ArrayRef<Type> expectedTypes) {
  DenseI64ArrayAttr outSlots;
  if (auto binding = op->getAttrOfType<DictionaryAttr>("tsp.slots"))
    outSlots = binding.getAs<DenseI64ArrayAttr>("outputs");
  auto outAt = [&](unsigned slot) -> int64_t {
    if (outSlots)
      return slot < outSlots.size() ? outSlots[slot] : -1;
    return slot < op->getNumResults() ? int64_t(slot) : -1;
  };
  SmallVector<int64_t> mapped(expectedTypes.size(), -1);
  SmallVector<bool> seen(op->getNumResults(), false);
  for (size_t slot = 0; slot < expectedTypes.size(); ++slot) {
    int64_t ordinal = outAt(slot);
    if (ordinal < 0)
      continue;
    if (ordinal >= int64_t(op->getNumResults()) || seen[ordinal])
      return op->emitOpError("invalid recurrence output slot mapping");
    seen[ordinal] = true;
    auto actual = shapes[index.ids.at(op->getResult(ordinal))].type;
    if (expectedTypes[slot] && actual != expectedTypes[slot])
      return op->emitOpError("recurrence output type mismatch at slot ") << ordinal;
    mapped[slot] = ordinal;
  }
  if (llvm::any_of(seen, [](bool v) { return !v; }))
    return op->emitOpError("unmapped recurrence output result");
  return mapped;
}

struct ActivationSpec {
  StringRef name;
  double alpha = 1.0, beta = 0.0;
};

FailureOr<ActivationSpec> resolveActivation(Operation *op, DictionaryAttr params, int64_t idx, StringRef fallback) {
  StringRef name = fallback;
  if (auto names = params.getAs<ArrayAttr>("activations")) {
    if (idx >= int64_t(names.size()))
      return op->emitOpError("missing recurrent activation");
    auto strAttr = dyn_cast<StringAttr>(names[idx]);
    if (!strAttr)
      return op->emitOpError("invalid recurrent activation attribute");
    name = strAttr.getValue();
  }
  if (name != "Sigmoid" && name != "Tanh" && name != "Relu" && name != "Affine" && name != "LeakyRelu" &&
      name != "ThresholdedRelu" && name != "ScaledTanh" && name != "HardSigmoid" && name != "Elu" &&
      name != "Softsign" && name != "Softplus")
    return op->emitOpError("unsupported recurrent activation ") << name;
  double defAlpha = name == "LeakyRelu" ? 0.01 : name == "HardSigmoid" ? 0.2 : 1.0;
  double defBeta = name == "HardSigmoid" ? 0.5 : name == "ScaledTanh" ? 1.0 : 0.0;
  auto alphas = params.getAs<DenseF32ArrayAttr>("activation_alpha");
  auto betas = params.getAs<DenseF32ArrayAttr>("activation_beta");
  double a = (alphas && idx < int64_t(alphas.size())) ? double(alphas[idx]) : defAlpha;
  double b = (betas && idx < int64_t(betas.size())) ? double(betas[idx]) : defBeta;
  return ActivationSpec{name, a, b};
}

DeviceValue applyActivation(Operation *op, FloatOps &math, const ActivationSpec &spec, DeviceValue x) {
  DeviceValue zero = math.zero(), one = math.one();
  if (spec.name == "Sigmoid")
    return math.sigmoid(op, x);
  if (spec.name == "Tanh")
    return math.tanh(x);
  if (spec.name == "Relu")
    return math.max(zero, x);
  if (spec.name == "Affine")
    return math.add(math.mul(math.constantRaw(spec.alpha), x), math.constantRaw(spec.beta));
  if (spec.name == "LeakyRelu")
    return math.selectPred(math.ltPred(x, zero), math.mul(math.constantRaw(spec.alpha), x), x);
  if (spec.name == "ThresholdedRelu")
    return math.selectPred(math.gtPred(x, math.constantRaw(spec.alpha)), x, zero);
  if (spec.name == "ScaledTanh")
    return math.mul(math.constantRaw(spec.alpha), math.tanh(math.mul(math.constantRaw(spec.beta), x)));
  if (spec.name == "HardSigmoid") {
    DeviceValue aff = math.add(math.mul(math.constantRaw(spec.alpha), x), math.constantRaw(spec.beta));
    return math.min(one, math.max(zero, aff));
  }
  if (spec.name == "Elu") {
    DeviceValue negX = math.min(x, zero);
    DeviceValue small = math.mul(negX, math.add(one, math.mul(math.constantRaw(0.5), negX)));
    DeviceValue general = math.sub(math.exp(negX), one);
    DeviceValue expm1Val = math.selectPred(math.ltPred(math.abs(negX), math.constantRaw(1e-4)), small, general);
    return math.selectPred(math.ltPred(x, zero), math.mul(math.constantRaw(spec.alpha), expm1Val), x);
  }
  if (spec.name == "Softsign")
    return math.div(x, math.add(one, math.abs(x)));
  // Softplus: max(x, 0) + log1p(exp(-|x|))
  DeviceValue e = math.exp(math.neg(math.abs(x)));
  DeviceValue small = math.mul(e, math.sub(one, math.mul(math.constantRaw(0.5), e)));
  DeviceValue general = math.log(math.add(one, e));
  DeviceValue log1pE = math.selectPred(math.ltPred(e, math.constantRaw(1e-4)), small, general);
  return math.add(math.max(x, zero), log1pE);
}

Lowered lowerRecurrent(DeviceEmitter &device, OpBuilder &b, const GraphIndex &index,
                       MutableArrayRef<DeviceShape> shapes, Operation *op, ArrayRef<DeviceTensor> inputs,
                       bool gru, bool lstm) {
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceParameters p(op, inputs);
  auto programParams = op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters");

  int64_t xSlot = p.slot(0), wSlot = p.slot(1), rSlot = p.slot(2);
  int64_t bSlot = p.slot(3), lenSlot = p.slot(4), h0Slot = p.slot(5);
  int64_t c0Slot = lstm ? p.slot(6) : -1, pSlot = lstm ? p.slot(7) : -1;
  if (xSlot < 0 || wSlot < 0 || rSlot < 0)
    return op->emitOpError("missing required recurrent operand");

  auto getTensor = [&](int64_t slot) -> const DeviceTensor * { return slot >= 0 ? &inputs[slot] : nullptr; };
  const DeviceTensor &xT = inputs[xSlot], &wT = inputs[wSlot], &rT = inputs[rSlot];
  const DeviceTensor *biasT = getTensor(bSlot), *lensT = getTensor(lenSlot), *h0T = getTensor(h0Slot);
  const DeviceTensor *c0T = getTensor(c0Slot), *peepT = getTensor(pSlot);

  auto checkRanked = [&](const DeviceTensor &t) -> FailureOr<RankedTensorType> {
    auto ranked = dyn_cast<RankedTensorType>(t.logical);
    if (!ranked || !ranked.hasStaticShape())
      return op->emitOpError("unresolved recurrent tensor shape");
    return ranked;
  };
  auto xType = checkRanked(xT), wType = checkRanked(wT), rType = checkRanked(rT);
  if (failed(xType) || failed(wType) || failed(rType))
    return failure();
  Type elem = xType->getElementType();
  if (!isFloatSupported(elem) || wType->getElementType() != elem || rType->getElementType() != elem)
    return op->emitOpError("unsupported or mismatched recurrent element type");

  int64_t layout = p.integer("layout", 0);
  if (layout != 0 && layout != 1)
    return op->emitOpError("unsupported recurrent layout");
  bool batchFirst = (layout == 1);
  bool linear = p.integer("linear_before_reset", 0) != 0;
  bool coupled = p.integer("input_forget", 0) != 0;
  StringRef direction = p.text("direction", "forward");
  if (direction != "forward" && direction != "reverse" && direction != "bidirectional")
    return op->emitOpError("invalid recurrent direction");
  int64_t dirs = (direction == "bidirectional") ? 2 : 1;

  auto xDims = xType->getShape(), wDims = wType->getShape(), rDims = rType->getShape();
  if (xDims.size() != 3 || wDims.size() != 3 || rDims.size() != 3)
    return op->emitOpError("invalid recurrent operand rank");
  int64_t time = xDims[batchFirst ? 1 : 0], batches = xDims[batchFirst ? 0 : 1], width = xDims[2];
  int64_t gates = lstm ? 4 : gru ? 3 : 1;
  int64_t H = rDims[2], rows = gates * H;
  if (auto hs = programParams.getAs<IntegerAttr>("hidden_size"))
    if (hs.getInt() != H)
      return op->emitOpError("recurrent hidden_size mismatch");
  if (wDims[0] != dirs || wDims[1] != rows || wDims[2] != width || rDims[0] != dirs || rDims[1] != rows)
    return op->emitOpError("inconsistent recurrent weight shapes");

  if (biasT) {
    auto bt = checkRanked(*biasT);
    if (failed(bt) || bt->getElementType() != elem || bt->getShape() != ArrayRef<int64_t>({dirs, 2 * rows}))
      return op->emitOpError("invalid recurrent bias shape");
  }
  if (lensT) {
    auto lt = checkRanked(*lensT);
    if (failed(lt) || !isValidIntLenType(lt->getElementType()) || lt->getShape() != ArrayRef<int64_t>({batches}))
      return op->emitOpError("invalid recurrent sequence_lens");
  }
  SmallVector<int64_t, 3> stateDims = batchFirst ? SmallVector<int64_t, 3>{batches, dirs, H}
                                                 : SmallVector<int64_t, 3>{dirs, batches, H};
  if (h0T) {
    auto ht = checkRanked(*h0T);
    if (failed(ht) || ht->getElementType() != elem || ht->getShape() != ArrayRef<int64_t>(stateDims))
      return op->emitOpError("invalid recurrent initial_h");
  }
  if (c0T) {
    auto ct = checkRanked(*c0T);
    if (failed(ct) || ct->getElementType() != elem || ct->getShape() != ArrayRef<int64_t>(stateDims))
      return op->emitOpError("invalid recurrent initial_c");
  }
  if (peepT) {
    auto pt = checkRanked(*peepT);
    if (failed(pt) || pt->getElementType() != elem || pt->getShape() != ArrayRef<int64_t>({dirs, 3 * H}))
      return op->emitOpError("invalid recurrent peephole weights");
  }

  bool hasClip = false;
  double clipLimit = 0.0;
  if (auto clipAttr = programParams.getAs<FloatAttr>("clip")) {
    clipLimit = clipAttr.getValueAsDouble();
    if (std::isnan(clipLimit) || clipLimit < 0.0)
      return op->emitOpError("invalid negative recurrent clip");
    hasClip = std::isfinite(clipLimit);
  }

  SmallVector<int64_t, 4> yDims = batchFirst ? SmallVector<int64_t, 4>{batches, time, dirs, H}
                                             : SmallVector<int64_t, 4>{time, dirs, batches, H};
  Type yType = RankedTensorType::get(yDims, elem);
  Type stateType = RankedTensorType::get(stateDims, elem);
  SmallVector<Type, 3> expected = lstm ? SmallVector<Type, 3>{yType, stateType, stateType}
                                       : SmallVector<Type, 3>{yType, stateType};
  auto outMap = bindOutputs(op, index, shapes, expected);
  if (failed(outMap))
    return failure();
  int64_t outY = (*outMap)[0], outYh = (*outMap)[1], outYc = lstm ? (*outMap)[2] : -1;

  struct DirActs {
    ActivationSpec f, g, o;
  };
  SmallVector<DirActs, 2> dirActs(dirs);
  for (int64_t d = 0; d < dirs; ++d) {
    int64_t first = d * (lstm ? 3 : gru ? 2 : 1);
    auto f = resolveActivation(op, programParams, first, (gru || lstm) ? "Sigmoid" : "Tanh");
    if (failed(f))
      return failure();
    dirActs[d].f = *f;
    if (gru || lstm) {
      auto g = resolveActivation(op, programParams, first + 1, "Tanh");
      if (failed(g))
        return failure();
      dirActs[d].g = *g;
    }
    if (lstm) {
      auto o = resolveActivation(op, programParams, first + 2, "Tanh");
      if (failed(o))
        return failure();
      dirActs[d].o = *o;
    }
  }

  DeviceResults results(op->getNumResults());
  if (batches == 0 || H == 0 || (time == 0 && outY < 0 && outYh < 0 && outYc < 0)) {
    if (outY >= 0)
      results[outY] = DeviceTensor{yType, batches * time * dirs * H};
    if (outYh >= 0)
      results[outYh] = DeviceTensor{stateType, batches * dirs * H};
    if (outYc >= 0)
      results[outYc] = DeviceTensor{stateType, batches * dirs * H};
    return results;
  }

  FloatOps math(b, loc, lanes, elem.isF64());
  DeviceWords words(b, loc, lanes);
  DeviceValue zero = math.zero(), one = math.one();
  DeviceValue clipPos = hasClip ? math.constantRaw(clipLimit) : zero;
  DeviceValue clipNeg = hasClip ? math.constantRaw(-clipLimit) : zero;
  auto applyClip = [&](DeviceValue v) { return hasClip ? math.min(math.max(v, clipNeg), clipPos) : v; };

  std::vector<DeviceTensor> yCols(outY >= 0 ? size_t(dirs * time * H) : 0);
  std::vector<DeviceTensor> yhCols(outYh >= 0 ? size_t(dirs * H) : 0);
  std::vector<DeviceTensor> ycCols(outYc >= 0 ? size_t(dirs * H) : 0);

  for (int64_t d = 0; d < dirs; ++d) {
    bool reverse = (d == 1) || (direction == "reverse");
    const auto &acts = dirActs[d];
    for (int64_t baseB = 0; baseB < batches; baseB += lanes) {
      int64_t n = std::min(lanes, batches - baseB);
      DeviceValue lenVec;
      if (lensT) {
        SmallVector<int64_t> lOff(n);
        for (int64_t l = 0; l < n; ++l)
          lOff[l] = baseB + l;
        lenVec = loadLengthsI64(b, loc, words, device.moves, *lensT, lOff);
      }

      SmallVector<DeviceValue> h(H, zero), c(lstm ? H : 0, zero);
      auto stateOff = [&](int64_t batch, int64_t j) -> int64_t {
        return (batchFirst ? (batch * dirs + d) : (d * batches + batch)) * H + j;
      };
      if (h0T) {
        for (int64_t j = 0; j < H; ++j) {
          SmallVector<int64_t> off(n);
          for (int64_t l = 0; l < n; ++l)
            off[l] = stateOff(baseB + l, j);
          h[j] = math.toCompute(h0T->read(device.moves, loc, off), elem);
        }
      }
      if (lstm && c0T) {
        for (int64_t j = 0; j < H; ++j) {
          SmallVector<int64_t> off(n);
          for (int64_t l = 0; l < n; ++l)
            off[l] = stateOff(baseB + l, j);
          c[j] = math.toCompute(c0T->read(device.moves, loc, off), elem);
        }
      }

      for (int64_t step = 0; step < time; ++step) {
        int64_t t = reverse ? (time - 1 - step) : step;
        Value active = lensT ? words.less(words.integer(t), lenVec) : Value();
        SmallVector<DeviceValue> xVec(width);
        for (int64_t k = 0; k < width; ++k) {
          SmallVector<int64_t> off(n);
          for (int64_t l = 0; l < n; ++l) {
            int64_t item = batchFirst ? ((baseB + l) * time + t) : (t * batches + baseB + l);
            off[l] = item * width + k;
          }
          xVec[k] = math.toCompute(xT.read(device.moves, loc, off), elem);
        }

        auto loadW = [&](int64_t rIdx, int64_t k) {
          return math.toCompute(splatElem(device.moves, loc, wT, n, ((d * rows + rIdx) * width + k)), elem);
        };
        auto loadR = [&](int64_t rIdx, int64_t k) {
          return math.toCompute(splatElem(device.moves, loc, rT, n, ((d * rows + rIdx) * H + k)), elem);
        };
        auto loadB = [&](int64_t biasOff) {
          return biasT ? math.toCompute(splatElem(device.moves, loc, *biasT, n, biasOff), elem) : zero;
        };
        auto gateLinearX = [&](int64_t rIdx) {
          DeviceValue acc = loadB(2 * d * rows + rIdx);
          for (int64_t k = 0; k < width; ++k)
            acc = math.add(acc, math.mul(loadW(rIdx, k), xVec[k]));
          return acc;
        };
        auto gateLinearH = [&](int64_t rIdx, ArrayRef<DeviceValue> hSrc) {
          DeviceValue acc = loadB((2 * d + 1) * rows + rIdx);
          for (int64_t k = 0; k < H; ++k)
            acc = math.add(acc, math.mul(loadR(rIdx, k), hSrc[k]));
          return acc;
        };

        SmallVector<DeviceValue> nextH(H);
        if (!gru && !lstm) {
          for (int64_t j = 0; j < H; ++j) {
            DeviceValue pre = math.add(gateLinearX(j), gateLinearH(j, h));
            nextH[j] = math.roundTo(elem, applyActivation(op, math, acts.f, applyClip(pre)));
          }
        } else if (gru) {
          SmallVector<DeviceValue> zGate(H), rGate(H);
          for (int64_t j = 0; j < H; ++j) {
            zGate[j] = applyActivation(op, math, acts.f, applyClip(math.add(gateLinearX(j), gateLinearH(j, h))));
            rGate[j] =
                applyActivation(op, math, acts.f, applyClip(math.add(gateLinearX(H + j), gateLinearH(H + j, h))));
          }
          SmallVector<DeviceValue> gatedH;
          if (!linear) {
            gatedH.resize(H);
            for (int64_t k = 0; k < H; ++k)
              gatedH[k] = math.mul(rGate[k], h[k]);
          }
          for (int64_t j = 0; j < H; ++j) {
            DeviceValue a = gateLinearX(2 * H + j);
            DeviceValue bPart = gateLinearH(2 * H + j, linear ? ArrayRef<DeviceValue>(h) : ArrayRef<DeviceValue>(gatedH));
            DeviceValue hPre = math.add(a, linear ? math.mul(rGate[j], bPart) : bPart);
            DeviceValue hCand = applyActivation(op, math, acts.g, applyClip(hPre));
            nextH[j] = math.roundTo(elem, math.add(math.mul(math.sub(one, zGate[j]), hCand), math.mul(zGate[j], h[j])));
          }
        } else {
          SmallVector<DeviceValue> z(rows);
          for (int64_t rIdx = 0; rIdx < rows; ++rIdx)
            z[rIdx] = math.add(gateLinearX(rIdx), gateLinearH(rIdx, h));
          auto peepTerm = [&](int64_t pGate, int64_t j, DeviceValue cVal) {
            if (!peepT)
              return zero;
            DeviceValue pw = math.toCompute(splatElem(device.moves, loc, *peepT, n, (3 * d + pGate) * H + j), elem);
            return math.mul(pw, cVal);
          };
          for (int64_t j = 0; j < H; ++j) {
            DeviceValue iGate = applyActivation(op, math, acts.f, applyClip(math.add(z[j], peepTerm(0, j, c[j]))));
            DeviceValue fGate = coupled
                                    ? math.sub(one, iGate)
                                    : applyActivation(op, math, acts.f,
                                                      applyClip(math.add(z[2 * H + j], peepTerm(2, j, c[j]))));
            DeviceValue cCand = applyActivation(op, math, acts.g, applyClip(z[3 * H + j]));
            DeviceValue nextC = math.roundTo(elem, math.add(math.mul(fGate, c[j]), math.mul(iGate, cCand)));
            DeviceValue oPre = math.add(z[H + j], peepTerm(1, j, nextC));
            DeviceValue oGate = applyActivation(op, math, acts.f, applyClip(oPre));
            nextH[j] = math.roundTo(elem, math.mul(oGate, applyActivation(op, math, acts.o, nextC)));
            c[j] = active ? math.selectPred(active, nextC, c[j]) : nextC;
          }
        }

        for (int64_t j = 0; j < H; ++j) {
          h[j] = active ? math.selectPred(active, nextH[j], h[j]) : nextH[j];
          if (outY >= 0) {
            DeviceValue yVal = active ? math.selectPred(active, nextH[j], zero) : nextH[j];
            yCols[(d * time + t) * H + j].append(math.packTo(yVal, elem));
          }
        }
      }

      for (int64_t j = 0; j < H; ++j) {
        if (outYh >= 0)
          yhCols[d * H + j].append(math.packTo(h[j], elem));
        if (lstm && outYc >= 0)
          ycCols[d * H + j].append(math.packTo(c[j], elem));
      }
    }
  }

  if (outY >= 0) {
    results[outY] = assembleMatrix(device, loc, lanes, yCols, batches * time * dirs * H, yType, [&](int64_t flat) {
      int64_t j = flat % H, tmp = flat / H;
      if (batchFirst) {
        int64_t d = tmp % dirs;
        tmp /= dirs;
        int64_t t = tmp % time;
        int64_t batch = tmp / time;
        return std::make_pair((d * time + t) * H + j, batch);
      }
      int64_t batch = tmp % batches;
      tmp /= batches;
      int64_t d = tmp % dirs;
      int64_t t = tmp / dirs;
      return std::make_pair((d * time + t) * H + j, batch);
    });
  }
  auto assembleState = [&](ArrayRef<DeviceTensor> cols) {
    return assembleMatrix(device, loc, lanes, cols, batches * dirs * H, stateType, [&](int64_t flat) {
      int64_t j = flat % H, tmp = flat / H;
      int64_t a = batchFirst ? (tmp % dirs) : (tmp % batches);
      int64_t cIdx = tmp / (batchFirst ? dirs : batches);
      int64_t batch = batchFirst ? cIdx : a;
      int64_t d = batchFirst ? a : cIdx;
      return std::make_pair(d * H + j, batch);
    });
  };
  if (outYh >= 0)
    results[outYh] = assembleState(yhCols);
  if (outYc >= 0)
    results[outYc] = assembleState(ycCols);
  return results;
}

Lowered lowerCausalConv(DeviceEmitter &device, OpBuilder &b, const GraphIndex &index,
                        MutableArrayRef<DeviceShape> shapes, Operation *op, ArrayRef<DeviceTensor> inputs) {
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceParameters p(op, inputs);
  int64_t xSlot = p.slot(0), wSlot = p.slot(1), biasSlot = p.slot(2), pastSlot = p.slot(3);
  if (xSlot < 0 || wSlot < 0)
    return op->emitOpError("missing CausalConvWithState input or weight");

  const DeviceTensor &xT = inputs[xSlot], &wT = inputs[wSlot];
  const DeviceTensor *biasT = biasSlot >= 0 ? &inputs[biasSlot] : nullptr;
  const DeviceTensor *pastT = pastSlot >= 0 ? &inputs[pastSlot] : nullptr;

  auto xType = dyn_cast<RankedTensorType>(xT.logical), wType = dyn_cast<RankedTensorType>(wT.logical);
  if (!xType || !xType.hasStaticShape() || !wType || !wType.hasStaticShape())
    return op->emitOpError("unresolved CausalConvWithState shape");
  Type elem = xType.getElementType();
  auto xDims = xType.getShape(), wDims = wType.getShape();
  if (!isFloatSupported(elem) || wType.getElementType() != elem || xDims.size() != 3 || wDims.size() != 3 ||
      wDims[1] != 1 || xDims[1] != wDims[0] || wDims[2] < 1)
    return op->emitOpError("invalid CausalConvWithState operands");

  int64_t batches = xDims[0], channels = xDims[1], length = xDims[2], K = wDims[2], carry = K - 1;
  if (biasT) {
    auto bt = dyn_cast<RankedTensorType>(biasT->logical);
    if (!bt || !bt.hasStaticShape() || bt.getElementType() != elem || bt.getShape() != ArrayRef<int64_t>({channels}))
      return op->emitOpError("invalid CausalConvWithState bias");
  }
  Type stateType = RankedTensorType::get({batches, channels, carry}, elem);
  if (pastT && pastT->logical != stateType)
    return op->emitOpError("invalid CausalConvWithState past_state");

  StringRef act = p.text("activation", "none");
  if (act != "none" && act != "silu" && act != "swish")
    return op->emitOpError("unsupported CausalConvWithState activation ") << act;
  bool useSilu = (act == "silu" || act == "swish");

  auto outMap = bindOutputs(op, index, shapes, {xType, stateType});
  if (failed(outMap))
    return failure();
  int64_t outY = (*outMap)[0], outState = (*outMap)[1];

  FloatOps math(b, loc, lanes, elem.isF64());
  DeviceValue zero = math.zero();
  DeviceResults results(op->getNumResults());

  if (outY >= 0) {
    int64_t totalY = batches * channels * length;
    DeviceTensor yTensor;
    yTensor.logical = xType;
    yTensor.capacity = totalY;
    for (int64_t base = 0; base < totalY; base += lanes) {
      int64_t n = std::min(lanes, totalY - base);
      DeviceValue acc = zero;
      if (biasT) {
        SmallVector<int64_t> bOff(n);
        for (int64_t l = 0; l < n; ++l)
          bOff[l] = ((base + l) / length) % channels;
        acc = math.toCompute(biasT->read(device.moves, loc, bOff), elem);
      }
      for (int64_t j = 0; j < K; ++j) {
        SmallVector<int64_t> wOff(n), pOff(n, 0), xOff(n, 0);
        SmallVector<bool> isPast(lanes, false);
        bool anyPast = false, allPast = true;
        for (int64_t l = 0; l < n; ++l) {
          int64_t idx = base + l, row = idx / length, t = idx % length, c = row % channels;
          int64_t pos = t + j;
          wOff[l] = c * K + j;
          if (pos < carry) {
            isPast[l] = true;
            anyPast = true;
            pOff[l] = row * carry + pos;
          } else {
            allPast = false;
            xOff[l] = row * length + (pos - carry);
          }
        }
        if (allPast && !pastT)
          continue;
        DeviceValue sVal;
        if (allPast) {
          sVal = math.toCompute(pastT->read(device.moves, loc, pOff), elem);
        } else if (!anyPast) {
          sVal = math.toCompute(xT.read(device.moves, loc, xOff), elem);
        } else {
          DeviceValue xRead = math.toCompute(xT.read(device.moves, loc, xOff), elem);
          DeviceValue pRead = pastT ? math.toCompute(pastT->read(device.moves, loc, pOff), elem) : zero;
          sVal = math.select(boolConstantVec(b, loc, lanes, isPast), pRead, xRead);
        }
        DeviceValue wVal = math.toCompute(wT.read(device.moves, loc, wOff), elem);
        acc = math.add(acc, math.mul(sVal, wVal));
      }
      if (useSilu)
        acc = math.mul(acc, math.sigmoid(op, acc));
      yTensor.append(math.packTo(acc, elem));
    }
    results[outY] = yTensor;
  }

  if (outState >= 0) {
    int64_t totalState = batches * channels * carry;
    if (totalState == 0) {
      results[outState] = DeviceTensor{stateType, 0};
    } else {
      SmallVector<DeviceTensor, 2> srcs;
      if (pastT) {
        srcs.push_back(*pastT);
      } else {
        DeviceTensor zeroT;
        zeroT.logical = xType;
        zeroT.capacity = lanes;
        zeroT.append(math.packTo(zero, elem));
        srcs.push_back(zeroT);
      }
      srcs.push_back(xT);
      results[outState] = assembleMatrix(device, loc, lanes, srcs, totalState, stateType, [&](int64_t flat) {
        int64_t t = flat % carry, row = flat / carry, pos = length + t;
        if (pos < carry)
          return std::make_pair<int64_t, int64_t>(0, pastT ? (row * carry + pos) : 0);
        return std::make_pair<int64_t, int64_t>(1, row * length + (pos - carry));
      });
    }
  }
  return results;
}

Lowered lowerLinearAttention(DeviceEmitter &device, OpBuilder &b, const GraphIndex &index,
                             MutableArrayRef<DeviceShape> shapes, Operation *op, ArrayRef<DeviceTensor> inputs) {
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceParameters p(op, inputs);
  int64_t qSlot = p.slot(0), kSlot = p.slot(1), vSlot = p.slot(2);
  int64_t pastSlot = p.slot(3), decaySlot = p.slot(4), betaSlot = p.slot(5);
  if (qSlot < 0 || kSlot < 0 || vSlot < 0)
    return op->emitOpError("missing LinearAttention query, key, or value");

  const DeviceTensor &qT = inputs[qSlot], &kT = inputs[kSlot], &vT = inputs[vSlot];
  const DeviceTensor *pastT = pastSlot >= 0 ? &inputs[pastSlot] : nullptr;
  const DeviceTensor *decayT = decaySlot >= 0 ? &inputs[decaySlot] : nullptr;
  const DeviceTensor *betaT = betaSlot >= 0 ? &inputs[betaSlot] : nullptr;

  auto checkRanked = [&](const DeviceTensor &t) -> FailureOr<RankedTensorType> {
    auto ranked = dyn_cast<RankedTensorType>(t.logical);
    if (!ranked || !ranked.hasStaticShape() || !isFloatSupported(ranked.getElementType()))
      return op->emitOpError("unresolved or unsupported LinearAttention tensor");
    return ranked;
  };
  auto qType = checkRanked(qT), kType = checkRanked(kT), vType = checkRanked(vT);
  if (failed(qType) || failed(kType) || failed(vType))
    return failure();

  int64_t heads = p.integer("q_num_heads", 0), groups = p.integer("kv_num_heads", 0);
  auto qDims = qType->getShape(), kDims = kType->getShape(), vDims = vType->getShape();
  if (qDims.size() != 3 || kDims.size() != 3 || vDims.size() != 3 || heads <= 0 || groups <= 0 || heads % groups ||
      qDims[2] % heads || kDims[2] % groups || vDims[2] % groups)
    return op->emitOpError("invalid LinearAttention packed layout");

  int64_t batches = qDims[0], time = qDims[1], keys = qDims[2] / heads, vals = vDims[2] / groups;
  Type qElem = qType->getElementType();
  if (!keys || !vals || kType->getElementType() != qElem || vType->getElementType() != qElem ||
      kDims != ArrayRef<int64_t>({batches, time, groups * keys}) ||
      vDims != ArrayRef<int64_t>({batches, time, groups * vals}))
    return op->emitOpError("inconsistent LinearAttention operand shapes");

  StringRef mode = p.text("update_rule", "gated_delta");
  bool gated = (mode == "gated" || mode == "gated_delta");
  bool delta = (mode == "delta" || mode == "gated_delta");
  if ((!gated && !delta && mode != "linear") || (gated && !decayT) || (delta && !betaT))
    return op->emitOpError("invalid LinearAttention update_rule");

  bool decayPerHead = false;
  Type decayElem, betaElem;
  if (gated) {
    auto dt = checkRanked(*decayT);
    if (failed(dt))
      return failure();
    auto dDims = dt->getShape();
    if (dDims.size() != 3 || dDims[0] != batches || dDims[1] != time ||
        (dDims[2] != groups && dDims[2] != groups * keys))
      return op->emitOpError("invalid LinearAttention decay shape");
    decayPerHead = (dDims[2] == groups);
    decayElem = dt->getElementType();
  }
  bool betaPerHead = false;
  if (delta) {
    auto bt = checkRanked(*betaT);
    if (failed(bt))
      return failure();
    auto bDims = bt->getShape();
    if (bDims.size() != 3 || bDims[0] != batches || bDims[1] != time || (bDims[2] != 1 && bDims[2] != groups))
      return op->emitOpError("invalid LinearAttention beta shape");
    betaPerHead = (bDims[2] == groups);
    betaElem = bt->getElementType();
  }

  Type yType = RankedTensorType::get({batches, time, heads * vals}, qElem);
  auto outMap = bindOutputs(op, index, shapes, {yType, Type()});
  if (failed(outMap))
    return failure();
  int64_t outY = (*outMap)[0], outState = (*outMap)[1];

  Type stateElem = qElem;
  if (pastT) {
    auto pt = checkRanked(*pastT);
    if (failed(pt) || pt->getShape() != ArrayRef<int64_t>({batches, groups, keys, vals}))
      return op->emitOpError("invalid LinearAttention past_state");
    stateElem = pt->getElementType();
  }
  Type stateType = RankedTensorType::get({batches, groups, keys, vals}, stateElem);
  if (outState >= 0) {
    auto actualState = shapes[index.ids.at(op->getResult(outState))].type;
    auto st = dyn_cast<RankedTensorType>(actualState);
    if (!st || !st.hasStaticShape() || !isFloatSupported(st.getElementType()) ||
        st.getShape() != ArrayRef<int64_t>({batches, groups, keys, vals}))
      return op->emitOpError("invalid LinearAttention present_state shape");
    if (pastT && st.getElementType() != stateElem)
      return op->emitOpError("mismatched LinearAttention state element type");
    stateElem = st.getElementType();
    stateType = actualState;
  }

  bool is64 = qElem.isF64() || stateElem.isF64() || (decayElem && decayElem.isF64()) || (betaElem && betaElem.isF64());
  FloatOps math(b, loc, lanes, is64);
  DeviceValue zero = math.zero(), one = math.one();
  float rawScale = p.floating("scale", 0.0f);
  double scaleVal = (rawScale == 0.0f) ? (1.0 / std::sqrt(double(keys))) : double(rawScale);
  DeviceValue scaleVec = math.constantRaw(scaleVal);

  DeviceResults results(op->getNumResults());
  int64_t totalCols = batches * groups * vals;
  if (totalCols == 0) {
    if (outY >= 0)
      results[outY] = DeviceTensor{yType, 0};
    if (outState >= 0)
      results[outState] = DeviceTensor{stateType, 0};
    return results;
  }

  int64_t ratio = heads / groups;
  std::vector<DeviceTensor> yCols(outY >= 0 ? size_t(time * ratio) : 0);
  std::vector<DeviceTensor> stateCols(outState >= 0 ? size_t(keys) : 0);

  for (int64_t base = 0; base < totalCols; base += lanes) {
    int64_t n = std::min(lanes, totalCols - base);
    SmallVector<DeviceValue> state(keys, zero);
    if (pastT) {
      for (int64_t i = 0; i < keys; ++i) {
        SmallVector<int64_t> off(n);
        for (int64_t l = 0; l < n; ++l) {
          int64_t col = base + l, bGroup = col / vals, j = col % vals;
          off[l] = (bGroup * keys + i) * vals + j;
        }
        state[i] = math.toCompute(pastT->read(device.moves, loc, off), stateElem);
      }
    }

    for (int64_t t = 0; t < time; ++t) {
      SmallVector<int64_t> kvHeadOff(n), vOff(n), betaOff(delta ? n : 0);
      for (int64_t l = 0; l < n; ++l) {
        int64_t col = base + l, bGroup = col / vals, j = col % vals;
        int64_t batch = bGroup / groups, g = bGroup % groups;
        int64_t token = batch * time + t, kv = token * groups + g;
        kvHeadOff[l] = kv;
        vOff[l] = kv * vals + j;
        if (delta)
          betaOff[l] = betaPerHead ? kv : token;
      }

      DeviceValue expDecayHead;
      if (gated && decayPerHead)
        expDecayHead = math.exp(math.toCompute(decayT->read(device.moves, loc, kvHeadOff), decayElem));

      SmallVector<DeviceValue> kVec(keys), gatedState(keys);
      DeviceValue retrieved = zero;
      for (int64_t i = 0; i < keys; ++i) {
        SmallVector<int64_t> kOff(n);
        for (int64_t l = 0; l < n; ++l)
          kOff[l] = kvHeadOff[l] * keys + i;
        kVec[i] = math.toCompute(kT.read(device.moves, loc, kOff), qElem);
        DeviceValue prev = state[i];
        if (gated) {
          DeviceValue expD =
              decayPerHead ? expDecayHead : math.exp(math.toCompute(decayT->read(device.moves, loc, kOff), decayElem));
          prev = math.mul(prev, expD);
        }
        gatedState[i] = prev;
        if (delta)
          retrieved = math.add(retrieved, math.mul(prev, kVec[i]));
      }

      DeviceValue vVal = math.toCompute(vT.read(device.moves, loc, vOff), qElem);
      DeviceValue rate = delta ? math.toCompute(betaT->read(device.moves, loc, betaOff), betaElem) : one;
      DeviceValue update = delta ? math.mul(rate, math.sub(vVal, retrieved)) : vVal;
      for (int64_t i = 0; i < keys; ++i)
        state[i] = math.add(gatedState[i], math.mul(kVec[i], update));

      if (outY >= 0) {
        for (int64_t qOff = 0; qOff < ratio; ++qOff) {
          DeviceValue acc = zero;
          for (int64_t i = 0; i < keys; ++i) {
            SmallVector<int64_t> qReadOff(n);
            for (int64_t l = 0; l < n; ++l) {
              int64_t bGroup = (base + l) / vals, batch = bGroup / groups, g = bGroup % groups;
              int64_t token = batch * time + t, h = g * ratio + qOff;
              qReadOff[l] = (token * heads + h) * keys + i;
            }
            acc = math.add(acc, math.mul(math.toCompute(qT.read(device.moves, loc, qReadOff), qElem), state[i]));
          }
          yCols[t * ratio + qOff].append(math.packTo(math.mul(acc, scaleVec), qElem));
        }
      }
    }

    if (outState >= 0) {
      for (int64_t i = 0; i < keys; ++i)
        stateCols[i].append(math.packTo(state[i], stateElem));
    }
  }

  if (outY >= 0) {
    results[outY] = assembleMatrix(device, loc, lanes, yCols, batches * time * heads * vals, yType, [&](int64_t flat) {
      int64_t j = flat % vals, tmp = flat / vals;
      int64_t h = tmp % heads;
      tmp /= heads;
      int64_t t = tmp % time;
      int64_t batch = tmp / time;
      int64_t g = h / ratio, qOff = h % ratio;
      return std::make_pair(t * ratio + qOff, (batch * groups + g) * vals + j);
    });
  }
  if (outState >= 0) {
    results[outState] =
        assembleMatrix(device, loc, lanes, stateCols, batches * groups * keys * vals, stateType, [&](int64_t flat) {
          int64_t j = flat % vals, tmp = flat / vals;
          int64_t i = tmp % keys;
          int64_t bGroup = tmp / keys;
          return std::make_pair(i, bGroup * vals + j);
        });
  }
  return results;
}
} // namespace

Lowered DeviceBlock::recurrence(Operation *op, ArrayRef<DeviceTensor> inputs) {
  StringRef code = singleStep(op);
  if (code == "hidden_step")
    return lowerRecurrent(device, b, index, shapes, op, inputs, /*gru=*/false, /*lstm=*/false);
  if (code == "reset_update_step")
    return lowerRecurrent(device, b, index, shapes, op, inputs, /*gru=*/true, /*lstm=*/false);
  if (code == "cell_hidden_step")
    return lowerRecurrent(device, b, index, shapes, op, inputs, /*gru=*/false, /*lstm=*/true);
  if (code == "shift_correlate")
    return lowerCausalConv(device, b, index, shapes, op, inputs);
  if (code == "linear_key_value")
    return lowerLinearAttention(device, b, index, shapes, op, inputs);
  return op->emitOpError("unsupported recurrence kernel ") << code;
}

} // namespace tspc::ir
