#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceWords.h"
#include "tspc/IR/ElementStorage.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/Source/SourceOps.h"
#include "tspc/Source/Storage.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace mlir;
namespace tspc::ir {
namespace {

bool isSupportedFloat(Type t) { return t.isF16() || t.isBF16() || t.isF32() || t.isF64(); }

DeviceValue constF64(DeviceWords &words, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return words.integer(int64_t(bits));
}

struct EstFloatOps {
  OpBuilder &b;
  Location loc;
  bool is64;
  VectorType fpVec, f16Vec;
  DeviceWords words;
  DeviceFloat fp;
  DeviceDouble dp;

  EstFloatOps(OpBuilder &b, Location loc, int64_t lanes, bool is64)
      : b(b), loc(loc), is64(is64), fpVec(VectorType::get({lanes}, b.getF32Type())),
        f16Vec(VectorType::get({lanes}, b.getF16Type())), words(b, loc, lanes), fp(b, loc, lanes), dp(b, loc, lanes) {}

  DeviceValue constant(double v) {
    return is64 ? constF64(words, v) : DeviceValue(fp.constant(float(v)));
  }
  DeviceValue zero() { return is64 ? words.integer(0) : DeviceValue(fp.constant(0.0f)); }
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
  DeviceValue exp(DeviceValue x) {
    return is64 ? dp.exp(x) : DeviceValue(math::ExpOp::create(b, loc, x.low));
  }
  DeviceValue min(DeviceValue x, DeviceValue y) {
    return is64 ? *dp.scalar(nullptr, "min", {x, y}) : DeviceValue(arith::MinNumFOp::create(b, loc, x.low, y.low));
  }
  DeviceValue max(DeviceValue x, DeviceValue y) {
    return is64 ? *dp.scalar(nullptr, "max", {x, y}) : DeviceValue(arith::MaxNumFOp::create(b, loc, x.low, y.low));
  }

  Value isNaN(DeviceValue x) {
    return is64 ? dp.scalar(nullptr, "isnan", {x})->low : fp.isNaN(x.low);
  }
  Value eqPred(DeviceValue x, DeviceValue y) {
    return is64 ? dp.scalar(nullptr, "eq", {x, y})->low
                : words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, x.low, y.low));
  }
  Value ltPred(DeviceValue x, DeviceValue y) {
    return is64 ? dp.scalar(nullptr, "lt", {x, y})->low
                : words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, x.low, y.low));
  }
  Value gtPred(DeviceValue x, DeviceValue y) {
    return is64 ? dp.scalar(nullptr, "gt", {x, y})->low
                : words.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, x.low, y.low));
  }
  Value andPred(Value a, Value c) { return arith::AndIOp::create(b, loc, a, c); }
  Value orPred(Value a, Value c) { return arith::SelectOp::create(b, loc, words.mask(a), words.constant(1), c); }
  Value notPred(Value a) { return arith::SelectOp::create(b, loc, words.mask(a), words.constant(0), words.constant(1)); }

  DeviceValue select(Value cond, DeviceValue x, DeviceValue y) {
    return is64 ? words.select(cond, x, y) : DeviceValue(arith::SelectOp::create(b, loc, cond, x.low, y.low));
  }
  DeviceValue selectPred(Value pred, DeviceValue x, DeviceValue y) { return select(words.mask(pred), x, y); }

  DeviceValue toCompute(DeviceValue raw, Type srcElem) {
    if (srcElem.isF64())
      return is64 ? raw : DeviceValue(dp.narrow(raw));
    Value f32Val = srcElem.isF32()   ? raw.low
                   : srcElem.isF16() ? Value(arith::ExtFOp::create(b, loc, Type(fpVec), raw.low))
                                     : fp.unpackBFloat(raw.low);
    return is64 ? dp.extend(f32Val) : DeviceValue(f32Val);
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

FailureOr<SmallVector<uint64_t>> decodeTensorParam(Operation *op, DictionaryAttr params, StringRef key,
                                                   Type *elemOut = nullptr) {
  auto attr = params.getAs<DictionaryAttr>(key);
  if (!attr)
    return op->emitOpError("missing estimator tensor parameter ") << key;
  auto elem = attr.getAs<TypeAttr>("element");
  auto payload = attr.getAs<StringAttr>("payload");
  auto shape = attr.getAs<DenseI64ArrayAttr>("shape");
  if (!elem || !payload || !shape)
    return op->emitOpError("malformed estimator tensor parameter ") << key;
  if (elemOut)
    *elemOut = elem.getValue();
  auto tensorType = RankedTensorType::get(shape.asArrayRef(), elem.getValue());
  auto bits = source::literalBits(payload.getValue(), tensorType);
  if (failed(bits))
    return op->emitOpError("cannot decode estimator literal parameter ") << key;
  return *bits;
}

FailureOr<SmallVector<double>> decodeFloatParam(Operation *op, DictionaryAttr params, StringRef key,
                                                bool optional = false) {
  if (optional && !params.get(key))
    return SmallVector<double>{};
  Type elem;
  auto bits = decodeTensorParam(op, params, key, &elem);
  if (failed(bits))
    return failure();
  SmallVector<double> out;
  out.reserve(bits->size());
  for (uint64_t v : *bits) {
    if (elem.isF64()) {
      double d = 0;
      std::memcpy(&d, &v, sizeof(d));
      out.push_back(d);
    } else if (elem.isF32()) {
      uint32_t w = uint32_t(v);
      float f = 0;
      std::memcpy(&f, &w, sizeof(f));
      out.push_back(double(f));
    } else if (elem.isF16() || elem.isBF16()) {
      llvm::APFloat ap(elem.isF16() ? llvm::APFloat::IEEEhalf() : llvm::APFloat::BFloat(), llvm::APInt(16, v));
      out.push_back(ap.convertToDouble());
    } else {
      return op->emitOpError("unsupported float tensor attribute element type in ") << key;
    }
  }
  return out;
}

Lowered lowerBinarizer(Operation *op, OpBuilder &b, int64_t lanes, const DeviceTensor &xT, DeviceShape outShape) {
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!xType || !xType.hasStaticShape() || !outType || !outType.hasStaticShape() || xType != outType)
    return op->emitOpError("unresolved or mismatched Binarizer shape");

  Type elem = xType.getElementType();
  if (!isSupportedFloat(elem) && !elem.isInteger(32) && !elem.isInteger(64))
    return op->emitOpError("unsupported Binarizer element type");
  if (outShape.capacity == 0)
    return DeviceResults{DeviceTensor{outType, 0}};

  float threshold = DeviceParameters(op).floating("threshold", 0.0f);
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);

  DeviceTensor out;
  out.logical = outType;
  out.capacity = outShape.capacity;
  size_t windows = xT.low.size();

  if (elem.isInteger()) {
    bool is64 = elem.isInteger(64);
    bool isUns = elem.isUnsignedInteger();
    // x > threshold holds iff x >= ceil or x > floor(threshold).
    double td = double(threshold);
    for (size_t w = 0; w < windows; ++w) {
      DeviceValue val = xT.at(w);
      Value take;
      if (std::isnan(td)) {
        take = words.constant(0);
      } else if (is64) {
        if (!isUns && td < double(std::numeric_limits<int64_t>::min()))
          take = words.constant(1);
        else if (isUns && td < 0.0)
          take = words.constant(1);
        else if (!isUns && td >= double(std::numeric_limits<int64_t>::max()))
          take = words.constant(0);
        else if (isUns && td >= double(std::numeric_limits<uint64_t>::max()))
          take = words.constant(0);
        else {
          int64_t cut = isUns ? int64_t(uint64_t(std::floor(td))) : int64_t(std::floor(td));
          take = words.less(words.integer(cut), val, isUns);
        }
      } else {
        int64_t cut = int64_t(std::floor(td));
        if (!isUns && cut < std::numeric_limits<int32_t>::min())
          take = words.constant(1);
        else if (isUns && td < 0.0)
          take = words.constant(1);
        else if (!isUns && cut >= std::numeric_limits<int32_t>::max())
          take = words.constant(0);
        else if (isUns && cut >= int64_t(std::numeric_limits<uint32_t>::max()))
          take = words.constant(0);
        else
          take = words.less(words.constant(int32_t(cut)), val, isUns);
      }
      DeviceValue one = is64 ? words.integer(1) : DeviceValue(words.constant(1));
      DeviceValue zero = is64 ? words.integer(0) : DeviceValue(words.constant(0));
      out.append(words.select(words.mask(take), one, zero));
    }
    return DeviceResults{std::move(out)};
  }

  EstFloatOps math(b, loc, lanes, elem.isF64());
  DeviceValue threshVec = math.constant(double(threshold));
  DeviceValue oneOut = elem.isF64()    ? words.integer(0x3ff0000000000000LL)
                       : elem.isF32()  ? DeviceValue(math.fp.constant(1.0f))
                       : elem.isF16()  ? math.packTo(math.constant(1.0), elem)
                                       : math.packTo(math.constant(1.0), elem);
  DeviceValue zeroOut = math.packTo(math.zero(), elem);
  for (size_t w = 0; w < windows; ++w) {
    DeviceValue val = math.toCompute(xT.at(w), elem);
    Value gt = math.gtPred(val, threshVec);
    Value cond = words.mask(gt);
    DeviceValue res = elem.isF64() ? words.select(cond, oneOut, zeroOut)
                                   : DeviceValue(arith::SelectOp::create(b, loc, cond, oneOut.low, zeroOut.low));
    out.append(res);
  }
  return DeviceResults{std::move(out)};
}

Lowered lowerFeatureSelect(DeviceEmitter &device, Operation *op, const DeviceTensor &xT, const DeviceTensor &idxT,
                           DeviceShape outShape) {
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto idxType = dyn_cast<RankedTensorType>(idxT.logical);
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!xType || !xType.hasStaticShape() || !idxType || !idxType.hasStaticShape() || !outType ||
      !outType.hasStaticShape())
    return op->emitOpError("unresolved ArrayFeatureExtractor shape");

  int64_t xRank = xType.getRank();
  Type idxElem = idxType.getElementType();
  if (xRank < 1 || (!idxElem.isInteger(32) && !idxElem.isInteger(64)))
    return op->emitOpError("invalid ArrayFeatureExtractor operand types");

  auto xDims = xType.getShape();
  SmallVector<int64_t> expectedDims(xDims.begin(), xDims.end());
  if (xRank == 1)
    expectedDims.insert(expectedDims.begin(), 1);
  int64_t features = expectedDims.back();
  int64_t kCount = idxT.capacity;
  expectedDims.back() = kCount;
  if (outType.getShape() != ArrayRef<int64_t>(expectedDims) || outType.getElementType() != xType.getElementType())
    return op->emitOpError("inconsistent ArrayFeatureExtractor output type");
  if (outShape.capacity == 0 || kCount == 0)
    return DeviceResults{DeviceTensor{outType, 0}};

  OpBuilder &b = device.b;
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  DeviceWords words(b, loc, lanes);

  DeviceTensor afeInputs[2] = {xT, idxT};
  DeviceParameters p(op, afeInputs);
  if (auto constIdx = p.integers(1); succeeded(constIdx)) {
    SmallVector<int64_t> mapped(kCount);
    bool anyOob = false;
    for (int64_t k = 0; k < kCount; ++k) {
      int64_t j = (*constIdx)[k];
      if (j < 0)
        j += features;
      if (j < 0 || j >= features) {
        anyOob = true;
        j = 0;
      }
      mapped[k] = j;
    }
    if (anyOob)
      device.status.include(b, loc, words.constant(1), 1, 1);

    DeviceTensor out;
    out.logical = outType;
    out.capacity = outShape.capacity;
    for (int64_t first = 0; first < out.capacity; first += lanes) {
      int64_t live = std::min(lanes, out.capacity - first);
      SmallVector<int64_t> offs(live);
      for (int64_t l = 0; l < live; ++l) {
        int64_t flat = first + l;
        offs[l] = (flat / kCount) * features + mapped[flat % kCount];
      }
      out.append(xT.read(device.moves, loc, offs));
    }
    return DeviceResults{std::move(out)};
  }

  // Runtime index table: validate bounds once per index element and record
  // wrapped 32-bit feature offsets before gathering per output window.
  DeviceTensor wrappedIdx;
  wrappedIdx.logical = RankedTensorType::get({kCount}, b.getI32Type());
  wrappedIdx.capacity = kCount;
  DeviceValue zero64 = words.integer(0);
  DeviceValue feat64 = words.integer(features);
  for (int64_t kBase = 0; kBase < kCount; kBase += lanes) {
    int64_t live = std::min(lanes, kCount - kBase);
    DeviceValue raw = idxT.at(kBase / lanes);
    if (!raw.high) {
      Value isNeg32 = words.mask(words.less(raw.low, words.constant(0)));
      raw.high = arith::SelectOp::create(b, loc, isNeg32, words.constant(-1), words.constant(0));
    }
    Value isNeg = words.mask(words.less(raw, zero64));
    DeviceValue wrapped = words.select(isNeg, words.plus(raw, feat64), raw);
    Value lt0 = words.less(wrapped, zero64);
    Value ltF = words.less(wrapped, feat64);
    Value oob = words.select(words.mask(lt0), words.constant(1),
                             words.equal(ltF, words.constant(0)))
                    .low;
    device.status.include(b, loc, oob, live, 1);
    wrappedIdx.append(wrapped.low);
  }

  DeviceTensor out;
  out.logical = outType;
  out.capacity = outShape.capacity;
  for (int64_t first = 0; first < out.capacity; first += lanes) {
    int64_t live = std::min(lanes, out.capacity - first);
    SmallVector<int64_t> idxOffs(live);
    for (int64_t l = 0; l < live; ++l)
      idxOffs[l] = (first + l) % kCount;
    Value idx32 = wrappedIdx.read(device.moves, loc, idxOffs).low;

    auto readFeat = [&](int64_t f) {
      SmallVector<int64_t> offs(live);
      for (int64_t l = 0; l < live; ++l)
        offs[l] = ((first + l) / kCount) * features + f;
      return xT.read(device.moves, loc, offs);
    };
    DeviceValue acc = readFeat(0);
    for (int64_t f = 1; f < features; ++f) {
      DeviceValue cand = readFeat(f);
      Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, idx32, words.constant(int32_t(f)));
      acc = acc.high ? words.select(hit, cand, acc)
                     : DeviceValue(arith::SelectOp::create(b, loc, hit, cand.low, acc.low));
    }
    out.append(acc);
  }
  return DeviceResults{std::move(out)};
}

Lowered lowerTreeEnsemble(DeviceEmitter &device, Operation *op, const DeviceTensor &xT, DeviceShape outShape) {
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!xType || !xType.hasStaticShape() || !outType || !outType.hasStaticShape() || xType.getRank() != 2 ||
      outType.getRank() != 2)
    return op->emitOpError("unresolved TreeEnsemble shape");

  Type elem = xType.getElementType();
  int64_t rows = xType.getDimSize(0), features = xType.getDimSize(1);
  if (!isSupportedFloat(elem) || outType.getElementType() != elem || outType.getDimSize(0) != rows)
    return op->emitOpError("unsupported TreeEnsemble element type or shape");

  DictionaryAttr params = op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters");
  DeviceParameters p(op);
  auto rootsAttr = p.list("tree_roots");
  auto featAttr = p.list("nodes_featureids");
  auto yesAttr = p.list("nodes_truenodeids");
  auto noAttr = p.list("nodes_falsenodeids");
  auto yesLeafAttr = p.list("nodes_trueleafs");
  auto noLeafAttr = p.list("nodes_falseleafs");
  auto missingAttr = p.list("nodes_missing_value_tracks_true");
  auto labelsAttr = p.list("leaf_targetids");

  if (!rootsAttr || !featAttr || !yesAttr || !noAttr || !yesLeafAttr || !noLeafAttr || !labelsAttr)
    return op->emitOpError("missing TreeEnsemble graph topology parameter");

  auto modesBits = decodeTensorParam(op, params, "nodes_modes");
  auto splits = decodeFloatParam(op, params, "nodes_splits");
  auto weights = decodeFloatParam(op, params, "leaf_weights");
  auto members = decodeFloatParam(op, params, "membership_values", /*optional=*/true);
  if (failed(modesBits) || failed(splits) || failed(weights) || failed(members))
    return failure();

  auto roots = rootsAttr.asArrayRef();
  auto feature = featAttr.asArrayRef();
  auto yes = yesAttr.asArrayRef();
  auto no = noAttr.asArrayRef();
  auto yesLeaf = yesLeafAttr.asArrayRef();
  auto noLeaf = noLeafAttr.asArrayRef();
  auto labels = labelsAttr.asArrayRef();

  int64_t targets = p.integer("n_targets", 1);
  int64_t agg = p.integer("aggregate_function", 1);
  int64_t post = p.integer("post_transform", 0);
  int64_t nodes = int64_t(modesBits->size());

  if (!nodes || roots.empty() || int64_t(splits->size()) != nodes || int64_t(weights->size()) != int64_t(labels.size()) ||
      targets < 1 || outType.getDimSize(1) != targets || agg < 0 || agg > 3 || post < 0 || post > 3)
    return op->emitOpError("invalid TreeEnsemble dimensions or attributes");

  SmallVector<int64_t> missing(nodes, 0);
  if (missingAttr) {
    if (int64_t(missingAttr.size()) != nodes)
      return op->emitOpError("inconsistent TreeEnsemble missing tracking count");
    missing.assign(missingAttr.asArrayRef().begin(), missingAttr.asArrayRef().end());
  }
  for (auto col : {feature, yes, no, yesLeaf, noLeaf}) {
    if (int64_t(col.size()) != nodes)
      return op->emitOpError("inconsistent TreeEnsemble node count");
  }

  std::vector<SmallVector<double>> sets(nodes);
  if (!members->empty() || params.get("membership_values")) {
    size_t idx = 0;
    for (int64_t n = 0; n < nodes; ++n) {
      if ((*modesBits)[n] != 6)
        continue;
      while (idx < members->size() && !std::isnan((*members)[idx]))
        sets[n].push_back((*members)[idx++]);
      if (idx++ >= members->size())
        return op->emitOpError("unterminated TreeEnsemble membership set");
    }
    if (idx != members->size())
      return op->emitOpError("unused TreeEnsemble membership value");
  }

  // Validate tree paths, feature bounds, and leaf indices statically.
  SmallVector<bool> onStack(nodes, false);
  auto validateLeaf = [&](int64_t leafIdx) -> LogicalResult {
    if (leafIdx < 0 || leafIdx >= int64_t(weights->size()) || labels[leafIdx] < 0 || labels[leafIdx] >= targets)
      return op->emitOpError("invalid TreeEnsemble leaf index or target");
    return success();
  };
  auto validateNode = [&](auto &self, int64_t n) -> LogicalResult {
    if (n < 0 || n >= nodes || onStack[n])
      return op->emitOpError("invalid or cyclic TreeEnsemble path");
    if (yesLeaf[n] && noLeaf[n] && yes[n] == no[n])
      return validateLeaf(yes[n]);
    if (feature[n] < 0 || feature[n] >= features)
      return op->emitOpError("invalid TreeEnsemble feature index");
    if ((*modesBits)[n] > 6)
      return op->emitOpError("unknown TreeEnsemble predicate mode");
    onStack[n] = true;
    LogicalResult ok = success();
    if (failed(yesLeaf[n] ? validateLeaf(yes[n]) : self(self, yes[n])) ||
        failed(noLeaf[n] ? validateLeaf(no[n]) : self(self, no[n])))
      ok = failure();
    onStack[n] = false;
    return ok;
  };
  for (int64_t root : roots) {
    if (failed(validateNode(validateNode, root)))
      return failure();
  }

  if (outShape.capacity == 0)
    return DeviceResults{DeviceTensor{outType, 0}};

  OpBuilder &b = device.b;
  int64_t lanes = device.lanes;
  Location loc = op->getLoc();
  bool is64 = elem.isF64();
  EstFloatOps math(b, loc, lanes, is64);
  DeviceWords &words = math.words;

  Type computeElem = is64 ? Type(b.getF64Type()) : Type(b.getF32Type());
  SmallVector<DeviceTensor, 0> colTensors(targets);
  for (int64_t t = 0; t < targets; ++t) {
    colTensors[t].logical = RankedTensorType::get({rows}, computeElem);
    colTensors[t].capacity = rows;
  }

  double initBound = is64 ? std::numeric_limits<double>::max() : double(std::numeric_limits<float>::max());
  DeviceValue aggInit = agg == 2 ? math.constant(initBound) : agg == 3 ? math.constant(-initBound) : math.zero();

  for (int64_t rBase = 0; rBase < rows; rBase += lanes) {
    int64_t live = std::min(lanes, rows - rBase);
    SmallVector<DeviceValue> xCols(features);
    auto loadFeat = [&](int64_t f) -> DeviceValue {
      if (!xCols[f].low) {
        SmallVector<int64_t> offs(live);
        for (int64_t l = 0; l < live; ++l)
          offs[l] = (rBase + l) * features + f;
        xCols[f] = math.toCompute(xT.read(device.moves, loc, offs), elem);
      }
      return xCols[f];
    };

    SmallVector<DeviceValue> scores(targets, aggInit);
    auto applyLeaf = [&](int64_t leafIdx, Value leafMask) {
      int64_t t = labels[leafIdx];
      double w = (*weights)[leafIdx];
      if (agg == 0)
        w /= double(roots.size());
      DeviceValue wVec = math.constant(w);
      DeviceValue cand = agg == 2 ? math.min(scores[t], wVec)
                         : agg == 3 ? math.max(scores[t], wVec)
                                    : math.add(scores[t], wVec);
      scores[t] = math.select(words.mask(leafMask), cand, scores[t]);
    };

    auto evalNode = [&](auto &self, int64_t n, Value reachMask) -> void {
      if (yesLeaf[n] && noLeaf[n] && yes[n] == no[n]) {
        applyLeaf(yes[n], reachMask);
        return;
      }
      DeviceValue v = loadFeat(feature[n]);
      DeviceValue th = math.constant((*splits)[n]);
      Value cmp = words.constant(0);
      switch ((*modesBits)[n]) {
      case 0: // <=
        cmp = math.orPred(math.ltPred(v, th), math.eqPred(v, th));
        break;
      case 1: // <
        cmp = math.ltPred(v, th);
        break;
      case 2: // >=
        cmp = math.orPred(math.gtPred(v, th), math.eqPred(v, th));
        break;
      case 3: // >
        cmp = math.gtPred(v, th);
        break;
      case 4: // ==
        cmp = math.eqPred(v, th);
        break;
      case 5: // !=
        cmp = math.notPred(math.eqPred(v, th));
        break;
      case 6: // in set
        for (double member : sets[n])
          cmp = math.orPred(cmp, math.eqPred(v, math.constant(member)));
        break;
      }
      Value miss = words.constant(missing[n] ? 1 : 0);
      Value take = math.selectPred(math.isNaN(v), DeviceValue(miss), DeviceValue(cmp)).low;
      Value trueMask = math.andPred(reachMask, take);
      Value falseMask = math.andPred(reachMask, math.notPred(take));
      if (yesLeaf[n])
        applyLeaf(yes[n], trueMask);
      else
        self(self, yes[n], trueMask);
      if (noLeaf[n])
        applyLeaf(no[n], falseMask);
      else
        self(self, no[n], falseMask);
    };

    Value ones = words.constant(1);
    for (int64_t root : roots)
      evalNode(evalNode, root, ones);

    if (post == 1 || post == 3) {
      DeviceValue high = scores[0];
      for (int64_t t = 1; t < targets; ++t)
        high = math.max(high, scores[t]);
      DeviceValue sum = math.zero();
      DeviceValue eps = math.constant(1e-7), half = math.constant(0.5);
      DeviceValue expNegHigh = post == 3 ? math.exp(math.neg(high)) : DeviceValue();
      SmallVector<DeviceValue> exps(targets);
      for (int64_t t = 0; t < targets; ++t) {
        DeviceValue e = math.exp(math.sub(scores[t], high));
        if (post == 3) {
          DeviceValue absX = math.abs(scores[t]);
          Value small = math.orPred(math.ltPred(absX, eps), math.eqPred(absX, eps));
          e = math.selectPred(small, math.mul(scores[t], expNegHigh), e);
        }
        exps[t] = e;
        sum = math.add(sum, e);
      }
      Value sumZero = math.eqPred(sum, math.zero());
      DeviceValue safeSum = math.selectPred(sumZero, math.constant(1.0), sum);
      for (int64_t t = 0; t < targets; ++t)
        scores[t] = math.selectPred(sumZero, half, math.div(exps[t], safeSum));
    } else if (post == 2) {
      DeviceValue one = math.constant(1.0);
      for (int64_t t = 0; t < targets; ++t)
        scores[t] = math.div(one, math.add(one, math.exp(math.neg(scores[t]))));
    }

    for (int64_t t = 0; t < targets; ++t)
      colTensors[t].append(math.packTo(scores[t], elem));
  }

  DeviceTensor out;
  out.logical = outType;
  out.capacity = outShape.capacity;
  for (int64_t first = 0; first < out.capacity; first += lanes) {
    SmallVector<std::pair<int64_t, int64_t>> refs;
    int64_t end = std::min(first + lanes, out.capacity);
    refs.reserve(end - first);
    for (int64_t flat = first; flat < end; ++flat)
      refs.emplace_back(flat % targets, flat / targets);
    out.append(device.assemble(loc, colTensors, refs));
  }
  return DeviceResults{std::move(out)};
}

FailureOr<SmallVector<std::string>> decodeStringTensorParam(Operation *op, DictionaryAttr params, StringRef key,
                                                          Type expectedElem) {
  auto attr = params.getAs<DictionaryAttr>(key);
  if (!attr)
    return op->emitOpError("missing estimator string tensor parameter ") << key;
  auto elem = attr.getAs<TypeAttr>("element");
  auto payload = attr.getAs<StringAttr>("payload");
  auto shape = attr.getAs<DenseI64ArrayAttr>("shape");
  if (!elem || !payload || !shape || elem.getValue() != expectedElem)
    return op->emitOpError("malformed estimator string tensor parameter ") << key;
  auto tensorType = RankedTensorType::get(shape.asArrayRef(), elem.getValue());
  auto strs = source::literalStrings(payload.getValue(), tensorType);
  if (failed(strs))
    return op->emitOpError("cannot decode estimator string literal parameter ") << key;
  return *strs;
}

DeviceValue splatRawScalar(OpBuilder &b, Location loc, DeviceWords &words, int64_t lanes, Type elem, uint64_t bits) {
  if (elem.isInteger(64) || elem.isF64())
    return words.integer(int64_t(bits));
  if (elem.isInteger(1))
    return DeviceValue(words.constant(bits != 0 ? 1 : 0));
  if (auto integer = dyn_cast<IntegerType>(elem)) {
    if (integer.getWidth() < 32) {
      APInt raw(integer.getWidth(), bits);
      bits = integer.isUnsigned() ? raw.getZExtValue() : uint64_t(raw.getSExtValue());
    }
    return DeviceValue(words.constant(int32_t(uint32_t(bits))));
  }
  if (elem.isBF16())
    return DeviceValue(words.constant(int32_t(uint16_t(bits))));
  auto fpType = cast<FloatType>(elem);
  APFloat ap(fpType.getFloatSemantics(), APInt(fpType.getWidth(), bits));
  auto vecType = VectorType::get({lanes}, elem);
  return DeviceValue(arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vecType, ap)));
}

LogicalResult decodeLabelTable(Operation *op, DictionaryAttr params, DeviceParameters &p, StringRef prefix,
                               Type targetElem, SmallVectorImpl<std::string> &strOut,
                               SmallVectorImpl<uint64_t> &bitOut) {
  std::string tensorKey = (prefix + "_tensor").str();
  if (isa<source::StringType>(targetElem)) {
    if (params.get(tensorKey)) {
      auto decoded = decodeStringTensorParam(op, params, tensorKey, targetElem);
      if (failed(decoded))
        return failure();
      strOut = std::move(*decoded);
      return success();
    }
    if (auto wordsAttr = params.getAs<ArrayAttr>((prefix + "_strings").str())) {
      strOut.reserve(wordsAttr.size());
      for (Attribute a : wordsAttr)
        strOut.push_back(cast<StringAttr>(a).getValue().str());
      return success();
    }
    return op->emitOpError("missing string label table ") << prefix;
  }

  if (params.get(tensorKey)) {
    Type tensorElem;
    auto decoded = decodeTensorParam(op, params, tensorKey, &tensorElem);
    if (failed(decoded))
      return failure();
    if (tensorElem != targetElem)
      return op->emitOpError("mismatched label tensor element type for ") << prefix;
    bitOut = std::move(*decoded);
    return success();
  }
  if (auto a = params.getAs<DenseF32ArrayAttr>((prefix + "_floats").str())) {
    if (!isSupportedFloat(targetElem))
      return op->emitOpError("float label attribute requires float element type for ") << prefix;
    bool unusedLossy = false;
    bitOut.reserve(a.size());
    for (float f : a.asArrayRef()) {
      APFloat ap(f);
      ap.convert(cast<FloatType>(targetElem).getFloatSemantics(), APFloat::rmNearestTiesToEven, &unusedLossy);
      bitOut.push_back(ap.bitcastToAPInt().getZExtValue());
    }
    return success();
  }
  if (auto a = p.list((prefix + "_int64s").str())) {
    auto intType = dyn_cast<IntegerType>(targetElem);
    if (!intType)
      return op->emitOpError("int64 label attribute requires integer element type for ") << prefix;
    bitOut.reserve(a.size());
    for (int64_t v : a.asArrayRef())
      bitOut.push_back(APInt(64, uint64_t(v), true).trunc(intType.getWidth()).getZExtValue());
    return success();
  }
  return op->emitOpError("missing numeric label table ") << prefix;
}

Lowered lowerLabelEncoder(DeviceEmitter &device, Operation *op, const DeviceTensor &xT, DeviceShape outShape,
                          int64_t stringCapacity) {
  auto xType = dyn_cast<RankedTensorType>(xT.logical);
  auto outType = dyn_cast<RankedTensorType>(outShape.type);
  if (!xType || !outType || !outType.hasStaticShape() || xType.getRank() != outType.getRank())
    return op->emitOpError("unresolved or mismatched LabelEncoder shape");

  OpBuilder &b = device.b;
  Location loc = op->getLoc();
  int64_t lanes = device.lanes;
  DeviceWords words(b, loc, lanes);
  Value zero = words.constant(0);
  Value one = words.constant(1);

  for (int64_t a = 0; a < outType.getRank(); ++a) {
    int64_t targetDim = outType.getDimSize(a);
    if (!xType.isDynamicDim(a)) {
      if (xType.getDimSize(a) != targetDim)
        return op->emitOpError("mismatched static LabelEncoder extent");
    } else {
      if (a >= int64_t(xT.dimensions.size()) || !xT.dimensions[a].low || !xT.dimensions[a].high)
        return op->emitOpError("missing runtime shape descriptor on dynamic LabelEncoder operand");
      Value ok = words.equal(xT.dimensions[a], words.integer(targetDim));
      Value bad = arith::SubIOp::create(b, loc, one, ok);
      device.status.include(b, loc, bad, 1, 2);
    }
  }

  Type xElem = xType.getElementType(), outElem = outType.getElementType();
  bool xIsStr = isa<source::StringType>(xElem), outIsStr = isa<source::StringType>(outElem);
  if ((!xIsStr && !isSupportedFloat(xElem) && !isa<IntegerType>(xElem)) ||
      (!outIsStr && !isSupportedFloat(outElem) && !isa<IntegerType>(outElem)))
    return op->emitOpError("unsupported LabelEncoder element type");

  int64_t N = outShape.capacity;
  if (xIsStr && xT.stringCapacity < 1)
    return op->emitOpError("missing input string capacity for LabelEncoder");
  if (outIsStr && stringCapacity < 1)
    return op->emitOpError("missing output string capacity for LabelEncoder");

  DictionaryAttr params = op->getAttrOfType<DictionaryAttr>("program").getAs<DictionaryAttr>("parameters");
  DeviceParameters p(op);

  SmallVector<std::string> keyStrs, valStrs;
  SmallVector<uint64_t> keyBits, valBits;
  if (failed(decodeLabelTable(op, params, p, "keys", xElem, keyStrs, keyBits)) ||
      failed(decodeLabelTable(op, params, p, "values", outElem, valStrs, valBits)))
    return failure();
  size_t K = xIsStr ? keyStrs.size() : keyBits.size();
  size_t valCount = outIsStr ? valStrs.size() : valBits.size();
  if (K != valCount)
    return op->emitOpError("mismatched LabelEncoder keys and values length");

  std::string defStr = "_Unused";
  uint64_t defBits = 0;
  if (outIsStr) {
    if (params.get("default_tensor")) {
      auto d = decodeStringTensorParam(op, params, "default_tensor", outElem);
      if (failed(d) || d->size() != 1)
        return op->emitOpError("invalid LabelEncoder default string tensor");
      defStr = (*d)[0];
    } else {
      defStr = p.text("default_string", "_Unused").str();
    }
  } else {
    if (params.get("default_tensor")) {
      Type defElem;
      auto d = decodeTensorParam(op, params, "default_tensor", &defElem);
      if (failed(d) || d->size() != 1 || defElem != outElem)
        return op->emitOpError("invalid LabelEncoder default numeric tensor");
      defBits = (*d)[0];
    } else if (auto intType = dyn_cast<IntegerType>(outElem)) {
      int64_t d = p.integer("default_int64", -1);
      defBits = APInt(64, uint64_t(d), true).trunc(intType.getWidth()).getZExtValue();
    } else {
      float d = p.floating("default_float", -0.0f);
      bool unusedLossy = false;
      APFloat ap(d);
      ap.convert(cast<FloatType>(outElem).getFloatSemantics(), APFloat::rmNearestTiesToEven, &unusedLossy);
      defBits = ap.bitcastToAPInt().getZExtValue();
    }
  }

  DeviceTensor out;
  out.logical = outType;
  out.capacity = N;
  if (outIsStr)
    out.stringCapacity = stringCapacity;
  if (N == 0)
    return DeviceResults{std::move(out)};
  int64_t Bx = xT.stringCapacity;
  int64_t outB = outIsStr ? stringCapacity : 0;
  if (xT.capacity == 0) {
    if (outIsStr) {
      out.low.assign((N * outB + lanes - 1) / lanes, zero);
      out.stringLengths.assign((N + lanes - 1) / lanes, zero);
    } else {
      Value padLow = arith::ConstantOp::create(
          b, loc, b.getZeroAttr(splatRawScalar(b, loc, words, lanes, outElem, 0).low.getType()));
      Value padHigh = (outElem.isInteger(64) || outElem.isF64()) ? zero : Value();
      for (int64_t first = 0; first < N; first += lanes)
        out.append({padLow, padHigh});
    }
    return DeviceResults{std::move(out)};
  }

  SmallVector<DeviceTensor, 0> byteCols(outB);
  for (int64_t j = 0; j < outB; ++j) {
    byteCols[j].logical = RankedTensorType::get({N}, b.getI32Type());
    byteCols[j].capacity = N;
  }

  for (int64_t first = 0; first < N; first += lanes) {
    int64_t live = std::min(lanes, N - first);
    Value lenX;
    SmallVector<Value> xBytes;
    DeviceValue xNum;
    if (xIsStr) {
      int64_t clampedFirst = std::min<int64_t>(first, xT.capacity - 1);
      SmallVector<int64_t> lenOffs(lanes, clampedFirst);
      for (int64_t l = 0; l < live; ++l)
        lenOffs[l] = std::min<int64_t>(first + l, xT.capacity - 1);
      lenX = device.moves.take(loc, xT.stringLengths, lenOffs);
      xBytes.resize(Bx);
      for (int64_t j = 0; j < Bx; ++j) {
        SmallVector<int64_t> bOffs(lanes, clampedFirst * Bx + j);
        for (int64_t l = 0; l < live; ++l)
          bOffs[l] = std::min<int64_t>(first + l, xT.capacity - 1) * Bx + j;
        xBytes[j] = device.moves.take(loc, xT.low, bOffs);
      }
    } else {
      xNum = xT.at(std::min<size_t>(size_t(first / lanes), xT.low.size() - 1));
    }

    auto matchKey = [&](size_t j) -> Value {
      if (xIsStr) {
        StringRef ks = keyStrs[j];
        if (int64_t(ks.size()) > Bx)
          return zero;
        Value hit = words.predicate(
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, lenX, words.constant(int32_t(ks.size()))));
        for (size_t p = 0; p < ks.size(); ++p) {
          Value eqB = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, xBytes[p],
                                                            words.constant(int32_t(uint8_t(ks[p])))));
          hit = arith::AndIOp::create(b, loc, hit, eqB);
        }
        return hit;
      }
      if (xElem.isInteger(64))
        return words.equal(xNum, words.integer(int64_t(keyBits[j])));
      if (isa<IntegerType>(xElem)) {
        DeviceValue keyV = splatRawScalar(b, loc, words, lanes, xElem, keyBits[j]);
        return words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, xNum.low, keyV.low));
      }
      auto fpType = cast<FloatType>(xElem);
      APFloat ap(fpType.getFloatSemantics(), APInt(fpType.getWidth(), keyBits[j]));
      EstFloatOps math(b, loc, lanes, xElem.isF64());
      DeviceValue xC = math.toCompute(xNum, xElem);
      if (ap.isNaN())
        return math.isNaN(xC);
      return math.eqPred(xC, math.constant(ap.convertToDouble()));
    };

    if (!outIsStr) {
      DeviceValue acc = splatRawScalar(b, loc, words, lanes, outElem, defBits);
      for (size_t j = 0; j < K; ++j) {
        Value hit = words.mask(matchKey(j));
        DeviceValue val = splatRawScalar(b, loc, words, lanes, outElem, valBits[j]);
        acc = acc.high ? words.select(hit, val, acc)
                       : DeviceValue(arith::SelectOp::create(b, loc, hit, val.low, acc.low));
      }
      out.append(acc);
    } else {
      Value accLen = words.constant(int32_t(defStr.size()));
      SmallVector<Value> accBytes(outB, zero);
      for (int64_t p = 0; p < std::min<int64_t>(outB, defStr.size()); ++p)
        accBytes[p] = words.constant(int32_t(uint8_t(defStr[p])));
      for (size_t j = 0; j < K; ++j) {
        Value hit = words.mask(matchKey(j));
        const std::string &vs = valStrs[j];
        accLen = arith::SelectOp::create(b, loc, hit, words.constant(int32_t(vs.size())), accLen);
        for (int64_t p = 0; p < outB; ++p) {
          Value vb = p < int64_t(vs.size()) ? words.constant(int32_t(uint8_t(vs[p]))) : zero;
          accBytes[p] = arith::SelectOp::create(b, loc, hit, vb, accBytes[p]);
        }
      }
      Value over = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(outB)), accLen);
      device.status.include(b, loc, words.predicate(over), live, 3);
      Value clamped = arith::SelectOp::create(b, loc, over, words.constant(int32_t(outB)), accLen);
      out.stringLengths.push_back(clamped);
      for (int64_t p = 0; p < outB; ++p) {
        Value inOut = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, words.constant(int32_t(p)), clamped);
        byteCols[p].low.push_back(arith::SelectOp::create(b, loc, inOut, accBytes[p], zero));
      }
    }
  }

  if (outIsStr) {
    int64_t totalBytes = N * outB;
    for (int64_t first = 0; first < totalBytes; first += lanes) {
      int64_t live = std::min(lanes, totalBytes - first);
      SmallVector<std::pair<int64_t, int64_t>> refs(live);
      for (int64_t l = 0; l < live; ++l) {
        int64_t flat = first + l;
        refs[l] = {flat % outB, flat / outB};
      }
      out.low.push_back(device.assemble(loc, byteCols, refs).low);
    }
  }
  return DeviceResults{std::move(out)};
}
} // namespace

/// Lower ai.onnx.ml feature thresholding, index extraction, label encoding, and tree ensembles.
Lowered DeviceBlock::estimator(Operation *op, ArrayRef<DeviceTensor> inputs) {
  auto code = singleStep(op);
  auto refuse = [&] {
    return op->emitOpError() << code << ": this estimator has no device form with these attributes and types";
  };
  if (op->getNumResults() != 1)
    return refuse();
  DeviceShape outShape = shapes[index.ids.at(op->getResult(0))];

  if (code == "threshold_features") {
    if (inputs.size() != 1)
      return op->emitOpError("Binarizer expects one input");
    return lowerBinarizer(op, b, lanes, inputs.front(), outShape);
  }
  if (code == "select_features") {
    if (inputs.size() != 2)
      return op->emitOpError("ArrayFeatureExtractor expects two inputs");
    return lowerFeatureSelect(device, op, inputs[0], inputs[1], outShape);
  }
  if (code == "traverse_trees") {
    if (inputs.size() != 1)
      return op->emitOpError("TreeEnsemble expects one input");
    return lowerTreeEnsemble(device, op, inputs.front(), outShape);
  }
  if (code == "lookup_labels") {
    if (inputs.size() != 1)
      return op->emitOpError("LabelEncoder expects one input");
    return lowerLabelEncoder(device, op, inputs.front(), outShape, stringCapacity);
  }
  return op->emitOpError("missing estimator strategy for ")
         << code << ": this estimator has no device form with these attributes and types";
}
} // namespace tspc::ir
