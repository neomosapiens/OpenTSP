#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceParameters.h"
#include "DeviceTensor.h"
#include "DeviceWords.h"
#include "tspc/Kernel/KernelOps.h"
#include "llvm/ADT/bit.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <array>
#include <cmath>
#include <limits>

using namespace mlir;
namespace tspc::ir {
namespace {
constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;
constexpr double kHalfPi = 1.57079632679489661923;

struct RandomGen {
  OpBuilder &b;
  Location loc;
  int64_t lanes;
  DeviceWords w;
  DeviceFloat fp;
  DeviceDouble dp;
  VectorType i32Vec, f32Vec, i1Vec;

  RandomGen(OpBuilder &b, Location loc, int64_t lanes)
      : b(b), loc(loc), lanes(lanes), w(b, loc, lanes), fp(b, loc, lanes), dp(b, loc, lanes),
        i32Vec(VectorType::get({lanes}, b.getI32Type())), f32Vec(VectorType::get({lanes}, b.getF32Type())),
        i1Vec(VectorType::get({lanes}, b.getI1Type())) {}

  Value c32(int32_t x) { return w.constant(x); }
  DeviceValue c64(double v) { return w.integer(llvm::bit_cast<int64_t>(v)); }
  Value f32c(float v) { return fp.constant(v); }
  Value addI(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value subI(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
  Value mulI(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
  Value andI(Value x, Value y) { return arith::AndIOp::create(b, loc, x, y); }
  Value eqI(Value x, Value y) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x, y); }
  Value sltI(Value x, Value y) { return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, y); }
  Value pick(Value cond, Value x, Value y) { return arith::SelectOp::create(b, loc, cond, x, y); }

  Value xor32(Value x, Value y) {
    Value common = andI(x, y);
    return subI(subI(addI(x, y), common), common);
  }

  Value rotl32(Value x, unsigned bits) {
    if (!bits)
      return x;
    Value lo = mulI(x, c32(int32_t(1u << bits)));
    Value hi = w.right(x, 32 - bits);
    return addI(lo, hi);
  }

  DeviceValue mulConst64(Value x, uint32_t k) {
    return w.fullProductHalves(x, w.lowHalf(x), w.highHalf(x), c32(int32_t(k)), c32(int32_t(k & 0xFFFFu)),
                               c32(int32_t(k >> 16)));
  }

  std::array<Value, 4> philox(Value keyLo, Value keyHi, std::optional<uint64_t> staticKey, Value ctr0, Value ctr1,
                              Value ctr2, Value ctr3) {
    Value w0 = ctr0, w1 = ctr1, w2 = ctr2, w3 = ctr3;
    uint32_t s0 = staticKey ? uint32_t(*staticKey) : 0;
    uint32_t s1 = staticKey ? uint32_t(*staticKey >> 32) : 0;
    for (int round = 0; round < 10; ++round) {
      auto p0 = mulConst64(w0, kPhiloxM0);
      auto p1 = mulConst64(w2, kPhiloxM1);
      Value rk0 = staticKey ? c32(int32_t(s0 + uint32_t(round) * kPhiloxW0))
                            : (round ? addI(keyLo, c32(int32_t(uint32_t(round) * kPhiloxW0))) : keyLo);
      Value rk1 = staticKey ? c32(int32_t(s1 + uint32_t(round) * kPhiloxW1))
                            : (round ? addI(keyHi, c32(int32_t(uint32_t(round) * kPhiloxW1))) : keyHi);
      Value nw0 = xor32(xor32(p1.high, w1), rk0);
      Value nw2 = xor32(xor32(p0.high, w3), rk1);
      w0 = nw0;
      w1 = p1.low;
      w2 = nw2;
      w3 = p0.low;
    }
    return {w0, w1, w2, w3};
  }

  std::array<Value, 2> threefry(Value keyLo, Value keyHi, Value ctrLo, Value ctrHi) {
    static constexpr unsigned kRot[] = {13, 15, 26, 6, 17, 29, 16, 24};
    Value k[3] = {keyLo, keyHi, xor32(xor32(keyLo, keyHi), c32(int32_t(0x1BD11BDAu)))};
    Value x = addI(ctrLo, k[0]), y = addI(ctrHi, k[1]);
    for (int round = 0; round < 20; ++round) {
      x = addI(x, y);
      y = xor32(rotl32(y, kRot[round % 8]), x);
      if ((round + 1) % 4 == 0) {
        int inj = (round + 1) / 4;
        x = addI(x, k[inj % 3]);
        y = addI(y, addI(k[(inj + 1) % 3], c32(inj)));
      }
    }
    return {x, y};
  }

  Value uniformF32(Value w0) {
    Value top24 = w.right(w0, 8);
    Value flt = arith::SIToFPOp::create(b, loc, f32Vec, top24);
    return arith::MulFOp::create(b, loc, flt, f32c(0x1.0p-24f));
  }

  DeviceValue uniformF64(Value w0, Value w1) {
    Value top20 = addI(w.right(w0, 12), c32(0x3FF00000));
    return dp.add({w1, top20}, c64(1.0), /*subtract=*/true);
  }

  DeviceValue sqrtF64(DeviceValue x) {
    DeviceValue y = dp.extend(fp.sqrt(dp.narrow(x)));
    DeviceValue half = c64(0.5);
    for (int i = 0; i < 3; ++i)
      y = dp.product(half, dp.add(y, dp.product(x, y, /*divide=*/true)));
    return y;
  }

  Value polyF32(Value x, ArrayRef<float> coeffs) {
    Value acc = f32c(coeffs.back());
    for (float k : llvm::reverse(coeffs.drop_back()))
      acc = arith::AddFOp::create(b, loc, f32c(k), arith::MulFOp::create(b, loc, acc, x));
    return acc;
  }

  DeviceValue polyF64(DeviceValue x, ArrayRef<double> coeffs) {
    DeviceValue acc = c64(coeffs.back());
    for (double k : llvm::reverse(coeffs.drop_back()))
      acc = dp.add(c64(k), dp.product(acc, x));
    return acc;
  }

  Value gaussianF32(Value w0, Value w2) {
    Value u1raw = arith::AddFOp::create(b, loc, arith::SIToFPOp::create(b, loc, f32Vec, w.right(w0, 8)), f32c(0.5f));
    Value u1 = arith::MulFOp::create(b, loc, u1raw, f32c(0x1.0p-24f));
    Value r = fp.sqrt(arith::MulFOp::create(b, loc, f32c(-2.0f), fp.log(u1)));
    Value q = w.right(w2, 30);
    Value f = arith::SIToFPOp::create(b, loc, f32Vec, andI(w.right(w2, 6), c32(0xFFFFFF)));
    Value frac = arith::MulFOp::create(b, loc, f, f32c(0x1.0p-24f));
    Value t = arith::MulFOp::create(b, loc, arith::SubFOp::create(b, loc, frac, f32c(0.5f)), f32c(float(kHalfPi)));
    Value t2 = arith::MulFOp::create(b, loc, t, t);
    Value cosT = polyF32(t2, {1.f, -0.5f, 1.f / 24.f, -1.f / 720.f, 1.f / 40320.f, -1.f / 3628800.f, 1.f / 479001600.f});
    Value sinT = arith::MulFOp::create(
        b, loc, t, polyF32(t2, {1.f, -1.f / 6.f, 1.f / 120.f, -1.f / 5040.f, 1.f / 362880.f, -1.f / 39916800.f}));
    Value cval = pick(eqI(andI(q, c32(1)), c32(1)), sinT, cosT);
    cval = pick(eqI(andI(addI(q, c32(1)), c32(2)), c32(2)), arith::NegFOp::create(b, loc, cval), cval);
    return arith::MulFOp::create(b, loc, r, cval);
  }

  DeviceValue gaussianF64(Value w0, Value w1, Value w2, Value w3) {
    DeviceValue u1 = dp.add(uniformF64(w0, w1), c64(std::ldexp(1.0, -53)));
    DeviceValue r = sqrtF64(dp.product(c64(-2.0), dp.log(u1)));
    Value q = w.right(w2, 30);
    DeviceValue frac = uniformF64(mulI(w2, c32(4)), w3);
    DeviceValue t = dp.product(dp.add(frac, c64(-0.5)), c64(kHalfPi));
    DeviceValue t2 = dp.product(t, t);
    static constexpr double cosC[] = {
        1.0,
        -1.0 / 2.0,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40320.0,
        -1.0 / 3628800.0,
        1.0 / 479001600.0,
        -1.0 / 87178291200.0,
        1.0 / 20922789888000.0,
    };
    static constexpr double sinC[] = {
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362880.0,
        -1.0 / 39916800.0,
        1.0 / 6227020800.0,
        -1.0 / 1307674368000.0,
        1.0 / 355687428096000.0,
    };
    DeviceValue cosT = polyF64(t2, cosC);
    DeviceValue sinT = dp.product(t, polyF64(t2, sinC));
    DeviceValue cval = w.select(eqI(andI(q, c32(1)), c32(1)), sinT, cosT);
    DeviceValue negVal = {cval.low, xor32(cval.high, c32(INT32_MIN))};
    return dp.product(r, w.select(eqI(andI(addI(q, c32(1)), c32(2)), c32(2)), negVal, cval));
  }

  Value laneOffsets(int64_t base) {
    SmallVector<int32_t> vals(lanes);
    for (int64_t l = 0; l < lanes; ++l)
      vals[l] = int32_t(base + l);
    return arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(i32Vec, ArrayRef<int32_t>(vals)));
  }

  DeviceValue offsetCounter(DeviceValue baseCtr, int64_t start) {
    Value off = laneOffsets(start);
    Value lo = addI(baseCtr.low, off);
    Value carry = w.less(lo, baseCtr.low, /*isUnsigned=*/true);
    return {lo, addI(baseCtr.high, carry)};
  }

  Value widenF32(Type elem, DeviceValue raw) {
    if (elem.isBF16())
      return fp.unpackBFloat(raw.low);
    if (elem.isF16())
      return arith::ExtFOp::create(b, loc, f32Vec, raw.low);
    return raw.low;
  }

  DeviceValue narrowFromF32(Type elem, Value val) {
    if (elem.isBF16())
      return DeviceValue(fp.packBFloat(val));
    if (elem.isF16())
      return DeviceValue(arith::TruncFOp::create(b, loc, VectorType::get({lanes}, elem), val));
    return DeviceValue(val);
  }

  DeviceValue boolToElement(Type elem, Value flag) {
    Value mask = w.mask(flag);
    if (elem.isF64())
      return w.select(mask, c64(1.0), c64(0.0));
    if (elem.isBF16())
      return DeviceValue(pick(mask, c32(0x3F80), c32(0)));
    if (elem.isF16()) {
      auto halfTy = VectorType::get({lanes}, elem);
      Value oneH = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(halfTy, b.getFloatAttr(elem, 1.0)));
      Value zeroH = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(halfTy, b.getFloatAttr(elem, 0.0)));
      return DeviceValue(pick(mask, oneH, zeroH));
    }
    if (elem.isF32())
      return DeviceValue(pick(mask, f32c(1.0f), f32c(0.0f)));
    if (auto intTy = dyn_cast<IntegerType>(elem); intTy && intTy.getWidth() == 64)
      return DeviceValue(flag, c32(0));
    return DeviceValue(flag);
  }

  Value inBoundsMask(const DeviceTensor &ref, int64_t start, int64_t total, Value &activePred) {
    auto rt = cast<RankedTensorType>(ref.logical);
    int64_t width = std::min(lanes, total - start);
    if (rt.hasStaticShape()) {
      activePred = c32(1);
      if (width == lanes)
        return {};
      SmallVector<bool> mask(lanes, false);
      std::fill_n(mask.begin(), width, true);
      return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i1Vec, ArrayRef<bool>(mask)));
    }
    DeviceValue vol = ref.volume(w);
    DeviceValue idx(laneOffsets(start), c32(0));
    activePred = w.less(idx, vol);
    return w.mask(activePred);
  }

  Value maskRangeValidF32(Value x, Value lo, Value hi, bool hiInclusive) {
    Value nanOk = w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, x, x));
    Value geLo = subI(c32(1), w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, x, lo)));
    Value hiOk = hiInclusive
                     ? subI(c32(1), w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, x, hi)))
                     : w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, x, hi));
    return mulI(nanOk, mulI(geLo, hiOk));
  }
};

struct StreamSpec {
  std::optional<uint64_t> staticSeed;
  Value keyLo, keyHi;
  int64_t site = -1;
};

FailureOr<StreamSpec> resolveSeed(Operation *op, DeviceEmitter &device,
                                  const DenseMap<Operation *, int64_t> &randomSites, bool needsSeed,
                                  RandomGen &g) {
  StreamSpec spec;
  if (auto it = randomSites.find(op); it != randomSites.end())
    spec.site = it->second;
  if (!needsSeed) {
    spec.staticSeed = 0;
    return spec;
  }
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  if (auto params = program ? program.getAs<DictionaryAttr>("parameters") : DictionaryAttr()) {
    if (auto iSeed = params.getAs<IntegerAttr>("seed")) {
      spec.staticSeed = uint32_t(iSeed.getInt());
      return spec;
    }
    if (auto fSeed = params.getAs<FloatAttr>("seed")) {
      double s = fSeed.getValueAsDouble();
      if (!std::isfinite(s))
        return op->emitOpError("nonfinite random seed");
      spec.staticSeed = uint32_t(int64_t(std::fmod(s, 4294967296.0)));
      return spec;
    }
  }
  if (spec.site < 0)
    return op->emitOpError("missing random stream token");
  Value nonce = device.requestRandomSeed(op->getLoc());
  spec.keyLo = g.addI(nonce, g.c32(int32_t(uint32_t(spec.site))));
  spec.keyHi = g.c32(0);
  return spec;
}
} // namespace

LogicalResult DeviceBlock::randomPlan(ModuleOp module) {
  auto rules = module->getAttrOfType<ArrayAttr>("tsp.rules");
  if (!rules)
    return success();
  if (rules.size() != index.operations.size())
    return module.emitError("rule count disagrees with graph operations");
  for (auto [op, attr] : llvm::zip(index.operations, rules)) {
    auto rule = cast<DictionaryAttr>(attr);
    auto tokens = rule.getAs<ArrayAttr>("tokens");
    if (!tokens || tokens.empty())
      continue;
    if (isa<kernel::RandomOp>(op) || op->getName().getStringRef() == "stablehlo.rng") {
      if (tokens.size() != 1)
        return op->emitOpError("expected one random stream token");
      auto token = dyn_cast<DenseI64ArrayAttr>(tokens[0]);
      if (!token || token.size() != 1)
        return op->emitOpError("expected scalar random stream token");
      randomSites[op] = token[0];
    }
  }
  return success();
}

Lowered DeviceBlock::random(Operation *op, ArrayRef<DeviceTensor> inputs) {
  Location loc = op->getLoc();
  RandomGen g(b, loc, lanes);

  // 1. Stateless explicit StableHLO rng_bit_generator
  if (op->getName().getStringRef() == "stablehlo.rng_bit_generator") {
    if (inputs.size() != 1 || op->getNumResults() != 2)
      return op->emitOpError("invalid rng_bit_generator signature");
    const DeviceTensor &stateIn = inputs[0];
    auto stateTy = dyn_cast<RankedTensorType>(stateIn.logical);
    auto outTy = dyn_cast<RankedTensorType>(op->getResult(1).getType());
    if (!stateTy || !outTy || !stateTy.hasStaticShape() || !outTy.hasStaticShape() ||
        stateTy.getRank() != 1 || !stateTy.getElementType().isInteger(64))
      return op->emitOpError("unsupported rng_bit_generator types");
    std::string algoText;
    if (auto a = op->getAttr("rng_algorithm")) {
      llvm::raw_string_ostream os(algoText);
      os << a;
    }
    bool threeFry = algoText.find("THREE_FRY") != std::string::npos;
    int64_t stateCount = stateTy.getDimSize(0);
    if (stateCount != 2 && (threeFry || stateCount != 3))
      return op->emitOpError("invalid generator state shape");
    Type outElem = outTy.getElementType();
    unsigned width = outElem.getIntOrFloatBitWidth();
    if (width > 64 || 64 % width != 0)
      return op->emitOpError("unsupported random word width");

    DeviceValue key = stateIn.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
    DeviceValue lo = stateIn.read(device.moves, loc, SmallVector<int64_t>(lanes, 1));
    DeviceValue hi = stateCount == 3 ? stateIn.read(device.moves, loc, SmallVector<int64_t>(lanes, 2))
                                     : DeviceValue(g.c32(0), g.c32(0));

    int64_t nElem = outTy.getNumElements();
    unsigned perBlock = (threeFry ? 64u : 128u) / width;
    int64_t totalBlocks = nElem ? (nElem + int64_t(perBlock) - 1) / int64_t(perBlock) : 0;

    DeviceValue loNext = g.w.plus(lo, g.w.integer(totalBlocks));
    DeviceValue hiNext = hi;
    if (stateCount == 3 && totalBlocks > 0) {
      Value carry = g.w.less(loNext, lo, /*isUnsigned=*/true);
      hiNext = g.w.plus(hi, {carry, g.c32(0)});
    }
    DeviceTensor stateOut = stateIn;
    stateOut.low.clear();
    stateOut.high.clear();
    stateOut.storage.clear();
    stateOut.dimensions.clear();
    for (int64_t sBase = 0; sBase < stateCount; sBase += lanes) {
      int64_t count = std::min(lanes, stateCount - sBase);
      SmallVector<int32_t> idxs(lanes);
      for (int64_t i = 0; i < lanes; ++i)
        idxs[i] = i < count ? int32_t(sBase + i) : 0;
      Value idxVec = arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(g.i32Vec, ArrayRef<int32_t>(idxs)));
      DeviceValue word = key;
      word = g.w.select(g.eqI(idxVec, g.c32(1)), loNext, word);
      if (stateCount == 3)
        word = g.w.select(g.eqI(idxVec, g.c32(2)), hiNext, word);
      stateOut.append(word);
    }

    DeviceTensor outTensor;
    outTensor.logical = outTy;
    outTensor.capacity = nElem;
    for (int64_t start = 0; start < nElem; start += lanes) {
      SmallVector<int32_t> blkOff(lanes, 0);
      for (int64_t l = 0; l < lanes; ++l)
        blkOff[l] = int32_t((start + l) / perBlock);
      Value blkVec = arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(g.i32Vec, ArrayRef<int32_t>(blkOff)));
      DeviceValue ctrLo = g.w.plus(lo, {blkVec, g.c32(0)});
      Value carry = g.w.less(ctrLo, lo, /*isUnsigned=*/true);
      DeviceValue ctrHi = g.w.plus(hi, {carry, g.c32(0)});

      std::array<Value, 4> words4{g.c32(0), g.c32(0), g.c32(0), g.c32(0)};
      if (threeFry) {
        auto w2 = g.threefry(key.low, key.high, ctrLo.low, ctrLo.high);
        words4[0] = w2[0];
        words4[1] = w2[1];
      } else {
        words4 = g.philox(key.low, key.high, std::nullopt, ctrLo.low, ctrLo.high, ctrHi.low, ctrHi.high);
      }

      if (width == 64) {
        Value lo64 = words4[0], hi64 = words4[1];
        if (!threeFry) {
          SmallVector<bool> hiMask(lanes, false);
          for (int64_t l = 0; l < lanes; ++l)
            hiMask[l] = (l % 2) == 1;
          Value useSecond = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(g.i1Vec, ArrayRef<bool>(hiMask)));
          lo64 = g.pick(useSecond, words4[2], words4[0]);
          hi64 = g.pick(useSecond, words4[3], words4[1]);
        }
        outTensor.append(DeviceValue(lo64, hi64));
      } else {
        Value picked = words4[0];
        unsigned num32 = threeFry ? 2u : 4u;
        for (unsigned k = 1; k < num32; ++k) {
          SmallVector<bool> mask(lanes, false);
          bool any = false;
          for (int64_t l = 0; l < lanes; ++l) {
            unsigned j = unsigned((start + l) % perBlock);
            bool hit = ((j * width) / 32u) == k;
            mask[l] = hit;
            any |= hit;
          }
          if (any) {
            Value sel = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(g.i1Vec, ArrayRef<bool>(mask)));
            picked = g.pick(sel, words4[k], picked);
          }
        }
        if (width < 32) {
          unsigned subwords = 32u / width;
          Value extracted = picked;
          for (unsigned s = 1; s < subwords; ++s) {
            SmallVector<bool> mask(lanes, false);
            bool any = false;
            for (int64_t l = 0; l < lanes; ++l) {
              unsigned j = unsigned((start + l) % perBlock);
              bool hit = ((j * width) % 32u) == (s * width);
              mask[l] = hit;
              any |= hit;
            }
            if (any) {
              Value sel = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(g.i1Vec, ArrayRef<bool>(mask)));
              extracted = g.pick(sel, g.w.right(picked, s * width), extracted);
            }
          }
          uint32_t lowMask = (1u << width) - 1u;
          picked = g.andI(extracted, g.c32(int32_t(lowMask)));
        }
        if (outElem.isF32()) {
          outTensor.append(Value(arith::BitcastOp::create(b, loc, g.f32Vec, picked)));
        } else if (outElem.isF16()) {
          return op->emitOpError("unsupported f16 rng_bit_generator output type");
        } else if (auto intTy = dyn_cast<IntegerType>(outElem); intTy && width < 32) {
          outTensor.append(g.w.truncate(intTy, DeviceValue(picked)));
        } else {
          outTensor.append(picked);
        }
      }
    }
    return DeviceResults{std::move(stateOut), std::move(outTensor)};
  }

  // Resolve current logical stream counter & increment helper.
  auto advanceCounter = [&](int64_t site, int64_t count, Value condMask) {
    if (site < 0 || count <= 0)
      return;
    DeviceValue &ctr = streamCounters[site];
    Value active = condMask ? condMask : g.c32(1);
    if (device.status.enabled)
      active = g.mulI(active, device.status.enabled);
    DeviceValue step = g.w.select(g.w.mask(active), g.w.integer(count), g.w.integer(0));
    ctr = g.w.plus(ctr, step);
  };
  auto getBaseCtr = [&](int64_t site) -> DeviceValue {
    if (site < 0)
      return g.w.integer(0);
    auto [it, inserted] = streamCounters.emplace(site, DeviceValue());
    if (inserted)
      it->second = g.w.integer(0);
    return it->second;
  };

  // 2. Implicit StableHLO rng
  if (op->getName().getStringRef() == "stablehlo.rng") {
    if (inputs.size() != 3 || op->getNumResults() != 1)
      return op->emitOpError("invalid stablehlo.rng signature");
    auto resShape = shapes[index.ids.at(op->getResult(0))];
    auto outTy = dyn_cast<RankedTensorType>(resShape.type);
    if (!outTy || !outTy.hasStaticShape() || resShape.capacity < 0)
      return op->emitOpError("unresolved stablehlo.rng output shape");
    Type outElem = outTy.getElementType();
    std::string distText;
    if (auto a = op->getAttr("rng_distribution")) {
      llvm::raw_string_ostream os(distText);
      os << a;
    }
    bool normal = distText.find("NORMAL") != std::string::npos;
    auto seedOr = resolveSeed(op, device, randomSites, true, g);
    if (failed(seedOr))
      return failure();
    StreamSpec seed = *seedOr;
    DeviceValue baseCtr = getBaseCtr(seed.site);

    DeviceValue aRaw = inputs[0].read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
    DeviceValue bRaw = inputs[1].read(device.moves, loc, SmallVector<int64_t>(lanes, 0));

    // Validate distribution parameters: normal ? b >= 0 : a < b (fault code 2).
    Value paramBad;
    if (outElem.isF64()) {
      if (normal) {
        auto ok = g.dp.scalar(op, "ge", {bRaw, g.c64(0.0)});
        if (failed(ok))
          return failure();
        paramBad = g.subI(g.c32(1), ok->low);
      } else {
        auto ok = g.dp.scalar(op, "lt", {aRaw, bRaw});
        if (failed(ok))
          return failure();
        paramBad = g.subI(g.c32(1), ok->low);
      }
    } else if (isa<FloatType>(outElem)) {
      Value aF = g.widenF32(outElem, aRaw), bF = g.widenF32(outElem, bRaw);
      if (normal) {
        Value nanB = g.subI(g.c32(1), g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, bF, bF)));
        Value negB = g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, bF, g.f32c(0.0f)));
        paramBad = g.w.predicate(g.sltI(g.c32(0), g.addI(nanB, negB)));
      } else {
        Value lt = g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, aF, bF));
        paramBad = g.subI(g.c32(1), lt);
      }
    } else if (auto intTy = dyn_cast<IntegerType>(outElem)) {
      if (normal)
        return op->emitOpError("integer stablehlo.rng cannot use NORMAL distribution");
      Value lt = g.w.less(aRaw, bRaw, intTy.isUnsigned());
      paramBad = g.subI(g.c32(1), lt);
    } else {
      return op->emitOpError("unsupported stablehlo.rng element type");
    }
    device.status.include(b, loc, paramBad, 1, 2);

    DeviceTensor out;
    out.logical = outTy;
    out.capacity = resShape.capacity;
    DeviceValue zero32 = g.w.integer(0);
    for (int64_t start = 0; start < resShape.capacity; start += lanes) {
      DeviceValue ctr = g.offsetCounter(baseCtr, start);
      auto [w0, w1, w2, w3] = g.philox(seed.keyLo, seed.keyHi, seed.staticSeed, ctr.low, ctr.high, zero32.low, zero32.high);
      if (normal) {
        if (outElem.isF64()) {
          DeviceValue z = g.gaussianF64(w0, w1, w2, w3);
          out.append(g.dp.add(aRaw, g.dp.product(bRaw, z)));
        } else {
          Value aF = g.widenF32(outElem, aRaw), bF = g.widenF32(outElem, bRaw);
          Value z = g.gaussianF32(w0, w2);
          Value val = arith::AddFOp::create(b, loc, aF, arith::MulFOp::create(b, loc, bF, z));
          out.append(g.narrowFromF32(outElem, val));
        }
      } else if (outElem.isF64()) {
        DeviceValue u = g.uniformF64(w0, w1);
        DeviceValue span = g.dp.add(bRaw, aRaw, /*subtract=*/true);
        DeviceValue val = g.dp.add(aRaw, g.dp.product(span, u));
        auto geB = g.dp.scalar(op, "ge", {val, bRaw});
        if (failed(geB))
          return failure();
        out.append(g.w.select(g.w.mask(geB->low), aRaw, val));
      } else if (isa<FloatType>(outElem)) {
        Value aF = g.widenF32(outElem, aRaw), bF = g.widenF32(outElem, bRaw);
        Value u = g.uniformF32(w0);
        Value val = arith::AddFOp::create(b, loc, aF, arith::MulFOp::create(b, loc, arith::SubFOp::create(b, loc, bF, aF), u));
        Value clamp = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, val, bF);
        val = g.pick(clamp, val, aF);
        out.append(g.narrowFromF32(outElem, val));
      } else {
        auto intTy = cast<IntegerType>(outElem);
        if (intTy.getWidth() == 64) {
          DeviceValue range = g.w.plus(bRaw, g.w.negate(aRaw));
          DeviceValue safeRange = g.w.select(g.w.mask(g.w.equal(range, zero32)), g.w.integer(1), range);
          DeviceValue rem = g.w.divide({w0, w1}, safeRange, IntegerType::get(b.getContext(), 64, IntegerType::Unsigned),
                                       /*remainder=*/true, /*fmod=*/true);
          out.append(g.w.plus(aRaw, rem));
        } else {
          Value span = g.subI(bRaw.low, aRaw.low);
          DeviceValue prod = g.w.fullProductHalves(w0, g.w.lowHalf(w0), g.w.highHalf(w0),
                                                   span, g.w.lowHalf(span), g.w.highHalf(span));
          Value res = g.addI(aRaw.low, prod.high);
          out.append(g.w.truncate(intTy, DeviceValue(res)));
        }
      }
    }
    advanceCounter(seed.site, resShape.capacity, Value());
    return DeviceResults{std::move(out)};
  }

  // 3. ONNX Kernel::RandomOp
  StringRef code = singleStep(op);
  DeviceParameters params(op, inputs);
  auto program = op->getAttrOfType<DictionaryAttr>("program");
  int64_t revision = 15;
  if (auto rev = program ? program.getAs<IntegerAttr>("revision") : IntegerAttr())
    revision = rev.getInt();

  // Compute result shapes upfront
  SmallVector<DeviceShape> outShapes;
  for (Value v : op->getResults()) {
    auto rs = resultShape(op, v, inputs);
    if (failed(rs))
      return failure();
    if (rs->capacity < 0)
      return op->emitOpError("unresolved random output storage");
    outShapes.push_back(*rs);
  }
  const DeviceShape &out0Shape = outShapes[0];
  int64_t total = out0Shape.capacity;
  auto out0Ty = cast<RankedTensorType>(out0Shape.type);
  Type out0Elem = out0Ty.getElementType();
  DeviceValue zero64 = g.w.integer(0);

  if (code == "threshold_uniform") {
    // Bernoulli(p): validate 0 <= p <= 1 (code 2), compare BEFORE narrowing.
    const DeviceTensor &p = inputs[0];
    Type pElem = cast<RankedTensorType>(p.logical).getElementType();
    if (!pElem.isF16() && !pElem.isBF16() && !pElem.isF32() && !pElem.isF64())
      return op->emitOpError("unsupported Bernoulli probability type");
    auto seedOr = resolveSeed(op, device, randomSites, true, g);
    if (failed(seedOr))
      return failure();
    StreamSpec seed = *seedOr;
    DeviceValue baseCtr = getBaseCtr(seed.site);

    DeviceTensor out;
    out.logical = out0Ty;
    out.capacity = total;
    if (!out0Ty.hasStaticShape())
      out.dimensions.assign(p.dimensions.begin(), p.dimensions.end());

    if (total == 0)
      device.status.include(b, loc, g.c32(0), 1, 2);

    DeviceValue zeroF64 = g.c64(0.0), oneF64 = g.c64(1.0);
    for (int64_t start = 0; start < total; start += lanes) {
      Value activePred;
      Value keepMask = g.inBoundsMask(p, start, total, activePred);
      DeviceValue pRaw = p.at(start / lanes);
      DeviceValue ctr = g.offsetCounter(baseCtr, start);
      auto [w0, w1, w2, w3] = g.philox(seed.keyLo, seed.keyHi, seed.staticSeed, ctr.low, ctr.high, zero64.low, zero64.high);
      Value flag, bad;
      if (pElem.isF64()) {
        auto ge0 = g.dp.scalar(op, "ge", {pRaw, zeroF64});
        auto le1 = g.dp.scalar(op, "le", {pRaw, oneF64});
        if (failed(ge0) || failed(le1))
          return failure();
        bad = g.subI(g.c32(1), g.mulI(ge0->low, le1->low));
        auto gt = g.dp.scalar(op, "gt", {pRaw, g.uniformF64(w0, w1)});
        if (failed(gt))
          return failure();
        flag = gt->low;
      } else {
        Value pF = g.widenF32(pElem, pRaw);
        Value ok = g.maskRangeValidF32(pF, g.f32c(0.0f), g.f32c(1.0f), /*hiInclusive=*/true);
        bad = g.subI(g.c32(1), ok);
        Value uF = g.uniformF32(w0);
        flag = g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, pF, uF));
      }
      bad = g.mulI(bad, activePred);
      device.status.include(b, loc, bad, std::min(lanes, total - start), 2);
      DeviceValue resVal = g.boolToElement(out0Elem, flag);
      if (keepMask)
        resVal = g.w.select(keepMask, resVal,
                            DeviceValue(arith::ConstantOp::create(b, loc, b.getZeroAttr(resVal.low.getType())),
                                        resVal.high ? arith::ConstantOp::create(b, loc, b.getZeroAttr(resVal.high.getType())) : Value()));
      out.append(resVal);
    }
    advanceCounter(seed.site, total, Value());
    return DeviceResults{std::move(out)};
  }

  if (code == "mask_and_scale") {
    // Dropout(x, [ratio], [training_mode])
    const DeviceTensor &x = inputs[0];
    Type xElem = cast<RankedTensorType>(x.logical).getElementType();
    int64_t ratioSlot = params.slot(1), trainSlot = params.slot(2);
    float staticRatio = ratioSlot < 0 ? params.floating("ratio", 0.5f) : 0.5f;
    if (ratioSlot < 0 && (!std::isfinite(staticRatio) || staticRatio < 0.0f || staticRatio >= 1.0f))
      return op->emitOpError("invalid dropout probability");
    int64_t isTest = params.integer("is_test", 1);
    bool mayTrain = trainSlot >= 0 || (revision < 7 && isTest == 0);
    bool nonzeroStatic = ratioSlot >= 0 || staticRatio != 0.0f;

    if (!mayTrain || !nonzeroStatic) {
      if (ratioSlot >= 0) {
        const DeviceTensor &rTensor = inputs[ratioSlot];
        Type rElem = cast<RankedTensorType>(rTensor.logical).getElementType();
        DeviceValue rRaw = rTensor.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
        Value rBad;
        if (rElem.isF64()) {
          auto ge0 = g.dp.scalar(op, "ge", {rRaw, g.c64(0.0)});
          auto lt1 = g.dp.scalar(op, "lt", {rRaw, g.c64(1.0)});
          if (failed(ge0) || failed(lt1))
            return failure();
          rBad = g.subI(g.c32(1), g.mulI(ge0->low, lt1->low));
        } else {
          Value rF = g.widenF32(rElem, rRaw);
          rBad = g.subI(g.c32(1), g.maskRangeValidF32(rF, g.f32c(0.0f), g.f32c(1.0f), /*hiInclusive=*/false));
        }
        device.status.include(b, loc, rBad, 1, 2);
      }
      DeviceTensor yOut = x;
      yOut.logical = out0Ty;
      DeviceResults outs{std::move(yOut)};
      if (op->getNumResults() == 2) {
        DeviceTensor mOut;
        mOut.logical = outShapes[1].type;
        mOut.capacity = total;
        if (!cast<RankedTensorType>(mOut.logical).hasStaticShape())
          mOut.dimensions.assign(x.dimensions.begin(), x.dimensions.end());
        for (int64_t start = 0; start < total; start += lanes) {
          Value activePred;
          Value keepMask = g.inBoundsMask(x, start, total, activePred);
          Value ones = g.c32(1);
          if (keepMask)
            ones = g.pick(keepMask, ones, g.c32(0));
          mOut.append(ones);
        }
        outs.push_back(std::move(mOut));
      }
      return outs;
    }

    auto seedOr = resolveSeed(op, device, randomSites, true, g);
    if (failed(seedOr))
      return failure();
    StreamSpec seed = *seedOr;
    DeviceValue baseCtr = getBaseCtr(seed.site);

    bool ratioIsF64 = ratioSlot >= 0 && cast<RankedTensorType>(inputs[ratioSlot].logical).getElementType().isF64();
    bool useF64 = xElem.isF64() || ratioIsF64;

    DeviceValue rRaw64, inv64;
    Value rRawF32, invF32;
    Value activePredScalar = g.c32(1);

    if (trainSlot >= 0) {
      DeviceValue tRaw = inputs[trainSlot].read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
      activePredScalar = g.subI(g.c32(1), g.w.equal(tRaw, g.c32(0)));
    }

    if (ratioSlot >= 0) {
      const DeviceTensor &rTensor = inputs[ratioSlot];
      Type rElem = cast<RankedTensorType>(rTensor.logical).getElementType();
      DeviceValue rRead = rTensor.read(device.moves, loc, SmallVector<int64_t>(lanes, 0));
      if (useF64) {
        if (!rElem.isF64()) {
          Value rF = g.widenF32(rElem, rRead);
          rRead = g.dp.extend(rF);
        }
        rRaw64 = rRead;
        auto ge0 = g.dp.scalar(op, "ge", {rRaw64, g.c64(0.0)});
        auto lt1 = g.dp.scalar(op, "lt", {rRaw64, g.c64(1.0)});
        if (failed(ge0) || failed(lt1))
          return failure();
        Value rOk = g.mulI(ge0->low, lt1->low);
        device.status.include(b, loc, g.subI(g.c32(1), rOk), 1, 2);
        auto eqZero = g.dp.scalar(op, "eq", {rRaw64, g.c64(0.0)});
        if (failed(eqZero))
          return failure();
        Value nonzeroR = g.subI(g.c32(1), eqZero->low);
        activePredScalar = g.mulI(activePredScalar, nonzeroR);
        DeviceValue safeDenom = g.w.select(g.w.mask(g.mulI(rOk, activePredScalar)),
                                           g.dp.add(g.c64(1.0), rRaw64, /*subtract=*/true), g.c64(1.0));
        inv64 = g.dp.product(g.c64(1.0), safeDenom, /*divide=*/true);
      } else {
        rRawF32 = g.widenF32(rElem, rRead);
        Value rOk = g.maskRangeValidF32(rRawF32, g.f32c(0.0f), g.f32c(1.0f), /*hiInclusive=*/false);
        device.status.include(b, loc, g.subI(g.c32(1), rOk), 1, 2);
        Value nonzeroR = g.subI(g.c32(1), g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ,
                                                                              rRawF32, g.f32c(0.0f))));
        activePredScalar = g.mulI(activePredScalar, nonzeroR);
        Value denom = g.pick(g.w.mask(g.mulI(rOk, activePredScalar)),
                             arith::SubFOp::create(b, loc, g.f32c(1.0f), rRawF32), g.f32c(1.0f));
        invF32 = g.fp.divide(g.f32c(1.0f), denom);
      }
    } else {
      if (useF64) {
        rRaw64 = g.c64(double(staticRatio));
        inv64 = g.c64(1.0 / (1.0 - double(staticRatio)));
      } else {
        rRawF32 = g.f32c(staticRatio);
        invF32 = g.f32c(1.0f / (1.0f - staticRatio));
      }
    }

    Value activeMask = g.w.mask(activePredScalar);
    DeviceTensor yOut, mOut;
    yOut.logical = out0Ty;
    yOut.capacity = total;
    if (!out0Ty.hasStaticShape())
      yOut.dimensions.assign(x.dimensions.begin(), x.dimensions.end());
    if (op->getNumResults() == 2) {
      mOut.logical = outShapes[1].type;
      mOut.capacity = total;
      if (!cast<RankedTensorType>(mOut.logical).hasStaticShape())
        mOut.dimensions.assign(x.dimensions.begin(), x.dimensions.end());
    }

    for (int64_t start = 0; start < total; start += lanes) {
      Value inBoundsPred;
      Value inBoundsMask = g.inBoundsMask(x, start, total, inBoundsPred);
      DeviceValue xRaw = x.at(start / lanes);
      DeviceValue ctr = g.offsetCounter(baseCtr, start);
      auto [w0, w1, w2, w3] = g.philox(seed.keyLo, seed.keyHi, seed.staticSeed, ctr.low, ctr.high, zero64.low, zero64.high);

      Value rawKeep;
      DeviceValue scaled;
      if (useF64) {
        DeviceValue u = g.uniformF64(w0, w1);
        auto ltR = g.dp.scalar(op, "lt", {u, rRaw64});
        if (failed(ltR))
          return failure();
        rawKeep = g.subI(g.c32(1), ltR->low);
        DeviceValue x64 = xElem.isF64() ? xRaw : g.dp.extend(g.widenF32(xElem, xRaw));
        DeviceValue prod = g.dp.product(x64, inv64);
        scaled = xElem.isF64() ? prod : g.narrowFromF32(xElem, g.dp.narrow(prod));
      } else {
        Value uF = g.uniformF32(w0);
        rawKeep = g.subI(g.c32(1), g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, uF, rRawF32)));
        Value xF = g.widenF32(xElem, xRaw);
        scaled = g.narrowFromF32(xElem, arith::MulFOp::create(b, loc, xF, invF32));
      }

      Value keep = g.pick(activeMask, rawKeep, g.c32(1));
      DeviceValue zeroX(arith::ConstantOp::create(b, loc, b.getZeroAttr(xRaw.low.getType())),
                        xRaw.high ? arith::ConstantOp::create(b, loc, b.getZeroAttr(xRaw.high.getType())) : Value());
      DeviceValue yDropped = g.w.select(g.w.mask(keep), scaled, zeroX);
      DeviceValue yVal = g.w.select(activeMask, yDropped, xRaw);
      if (inBoundsMask) {
        yVal = g.w.select(inBoundsMask, yVal, zeroX);
        keep = g.pick(inBoundsMask, keep, g.c32(0));
      }
      yOut.append(yVal);
      if (op->getNumResults() == 2)
        mOut.append(keep);
    }

    advanceCounter(seed.site, total, activePredScalar);
    DeviceResults outs{std::move(yOut)};
    if (op->getNumResults() == 2)
      outs.push_back(std::move(mOut));
    return outs;
  }

  if (code == "uniform" || code == "shape_uniform" || code == "gaussian" || code == "shape_gaussian") {
    bool isNormal = (code == "gaussian" || code == "shape_gaussian");
    auto seedOr = resolveSeed(op, device, randomSites, true, g);
    if (failed(seedOr))
      return failure();
    StreamSpec seed = *seedOr;
    DeviceValue baseCtr = getBaseCtr(seed.site);
    double pA = double(params.floating(isNormal ? "mean" : "low", 0.0f));
    double pB = isNormal ? double(params.floating("scale", 1.0f)) : (double(params.floating("high", 1.0f)) - pA);

    DeviceTensor out;
    out.logical = out0Ty;
    out.capacity = total;
    if (!out0Ty.hasStaticShape() && !inputs.empty())
      out.dimensions.assign(inputs[0].dimensions.begin(), inputs[0].dimensions.end());

    for (int64_t start = 0; start < total; start += lanes) {
      Value inBoundsPred;
      Value inBoundsMask = !inputs.empty() && !out0Ty.hasStaticShape() ? g.inBoundsMask(inputs[0], start, total, inBoundsPred)
                                                                       : Value();
      DeviceValue ctr = g.offsetCounter(baseCtr, start);
      auto [w0, w1, w2, w3] = g.philox(seed.keyLo, seed.keyHi, seed.staticSeed, ctr.low, ctr.high, zero64.low, zero64.high);
      DeviceValue val;
      if (out0Elem.isF64()) {
        DeviceValue raw = isNormal ? g.gaussianF64(w0, w1, w2, w3) : g.uniformF64(w0, w1);
        val = g.dp.add(g.c64(pA), g.dp.product(raw, g.c64(pB)));
      } else {
        Value raw = isNormal ? g.gaussianF32(w0, w2) : g.uniformF32(w0);
        Value scaled = arith::AddFOp::create(b, loc, g.f32c(float(pA)),
                                             arith::MulFOp::create(b, loc, raw, g.f32c(float(pB))));
        val = g.narrowFromF32(out0Elem, scaled);
      }
      if (inBoundsMask) {
        DeviceValue zeroVal(arith::ConstantOp::create(b, loc, b.getZeroAttr(val.low.getType())),
                            val.high ? arith::ConstantOp::create(b, loc, b.getZeroAttr(val.high.getType())) : Value());
        val = g.w.select(inBoundsMask, val, zeroVal);
      }
      out.append(val);
    }
    advanceCounter(seed.site, total, Value());
    return DeviceResults{std::move(out)};
  }

  if (code == "categorical") {
    // Multinomial(logits, sample_size, dtype): input 2D [rows, classes], output 2D [rows, samples]
    if (inputs.size() != 1)
      return op->emitOpError("invalid Multinomial operands");
    const DeviceTensor &logits = inputs[0];
    auto inTy = dyn_cast<RankedTensorType>(logits.logical);
    if (!inTy || !inTy.hasStaticShape() || inTy.getRank() != 2 || !out0Ty.hasStaticShape() ||
        out0Ty.getRank() != 2)
      return op->emitOpError("unresolved Multinomial shape");
    int64_t rows = inTy.getDimSize(0), classes = inTy.getDimSize(1), samples = out0Ty.getDimSize(1);
    if (rows <= 0 || classes <= 0 || samples < 0)
      return op->emitOpError("invalid Multinomial extents");
    Type xElem = inTy.getElementType();
    auto seedOr = resolveSeed(op, device, randomSites, true, g);
    if (failed(seedOr))
      return failure();
    StreamSpec seed = *seedOr;
    DeviceValue baseCtr = getBaseCtr(seed.site);

    // Compute per-row mass and unnormalized CDF entries for each row block of length <= lanes.
    DeviceTensor massTable;
    massTable.capacity = rows;
    SmallVector<DeviceTensor, 0> cdfTables;
    cdfTables.reserve(std::max<int64_t>(1, classes - 1));
    for (int64_t c = 0; c + 1 < classes; ++c) {
      auto &t = cdfTables.emplace_back();
      t.capacity = rows;
    }

    for (int64_t rBase = 0; rBase < rows; rBase += lanes) {
      int64_t rEnd = std::min(rows, rBase + lanes);
      int64_t width = rEnd - rBase;
      auto readCol = [&](int64_t cIdx) {
        SmallVector<int64_t> offs(width);
        for (int64_t r = rBase; r < rEnd; ++r)
          offs[r - rBase] = r * classes + cIdx;
        return logits.read(device.moves, loc, offs);
      };
      if (xElem.isF64()) {
        SmallVector<DeviceValue, 4> colVals;
        Value anyNaN = g.c32(0);
        DeviceValue peak = readCol(0);
        colVals.push_back(peak);
        auto nan0 = g.dp.scalar(op, "isnan", {peak});
        if (failed(nan0))
          return failure();
        anyNaN = nan0->low;
        for (int64_t c = 1; c < classes; ++c) {
          DeviceValue v = readCol(c);
          colVals.push_back(v);
          auto nanC = g.dp.scalar(op, "isnan", {v});
          auto mx = g.dp.scalar(op, "max", {peak, v});
          if (failed(nanC) || failed(mx))
            return failure();
          anyNaN = g.w.predicate(g.sltI(g.c32(0), g.addI(anyNaN, nanC->low)));
          peak = *mx;
        }
        DeviceValue negInf = g.c64(-std::numeric_limits<double>::infinity());
        DeviceValue posInf = g.c64(std::numeric_limits<double>::infinity());
        DeviceValue accum = g.c64(0.0);
        for (int64_t c = 0; c < classes; ++c) {
          Value isNegInf = g.w.equal(colVals[c], negInf);
          Value isPosInf = g.w.equal(colVals[c], posInf);
          anyNaN = g.w.predicate(g.sltI(g.c32(0), g.addI(anyNaN, isPosInf)));
          DeviceValue diff = g.dp.add(colVals[c], peak, /*subtract=*/true);
          DeviceValue weight = g.w.select(g.w.mask(isNegInf), g.c64(0.0), g.dp.exp(diff));
          accum = g.dp.add(accum, weight);
          if (c + 1 < classes)
            cdfTables[c].append(accum);
        }
        auto posMass = g.dp.scalar(op, "gt", {accum, g.c64(0.0)});
        auto massNaN = g.dp.scalar(op, "isnan", {accum});
        if (failed(posMass) || failed(massNaN))
          return failure();
        Value infMass = g.w.equal(accum, posInf);
        Value badMass = g.subI(g.c32(1), g.mulI(posMass->low, g.mulI(g.subI(g.c32(1), massNaN->low), g.subI(g.c32(1), infMass))));
        Value bad = g.w.predicate(g.sltI(g.c32(0), g.addI(anyNaN, badMass)));
        device.status.include(b, loc, bad, width, 2);
        massTable.append(accum);
      } else {
        SmallVector<Value, 4> colVals;
        Value col0 = g.widenF32(xElem, readCol(0));
        colVals.push_back(col0);
        Value anyNaN = g.fp.isNaN(col0);
        Value peak = col0;
        for (int64_t c = 1; c < classes; ++c) {
          Value v = g.widenF32(xElem, readCol(c));
          colVals.push_back(v);
          anyNaN = g.addI(anyNaN, g.fp.isNaN(v));
          peak = arith::MaxNumFOp::create(b, loc, peak, v);
        }
        Value accum = g.f32c(0.0f);
        for (int64_t c = 0; c < classes; ++c) {
          Value isNegInf = g.fp.isInf(colVals[c], /*negative=*/true, /*positive=*/false);
          Value isPosInf = g.fp.isInf(colVals[c], /*negative=*/false, /*positive=*/true);
          anyNaN = g.addI(anyNaN, isPosInf);
          Value diff = arith::SubFOp::create(b, loc, colVals[c], peak);
          Value weight = g.pick(g.w.mask(isNegInf), g.f32c(0.0f), g.fp.activation(op, "exp", diff));
          accum = arith::AddFOp::create(b, loc, accum, weight);
          if (c + 1 < classes)
            cdfTables[c].append(accum);
        }
        Value posMass = g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, accum, g.f32c(0.0f)));
        Value massInvalid = g.addI(g.fp.isNaN(accum), g.fp.isInf(accum, /*negative=*/false, /*positive=*/true));
        Value massBad = g.subI(g.c32(1), g.mulI(posMass, g.subI(g.c32(1), g.w.predicate(g.sltI(g.c32(0), massInvalid)))));
        Value bad = g.w.predicate(g.sltI(g.c32(0), g.addI(anyNaN, massBad)));
        device.status.include(b, loc, bad, width, 2);
        massTable.append(accum);
      }
    }

    DeviceTensor out;
    out.logical = out0Ty;
    out.capacity = total;
    for (int64_t start = 0; start < total; start += lanes) {
      int64_t end = std::min(total, start + lanes);
      SmallVector<int64_t> rowOff(end - start);
      for (int64_t pos = start; pos < end; ++pos)
        rowOff[pos - start] = pos / samples;
      DeviceValue mass = massTable.read(device.moves, loc, rowOff);
      DeviceValue ctr = g.offsetCounter(baseCtr, start);
      auto [w0, w1, w2, w3] = g.philox(seed.keyLo, seed.keyHi, seed.staticSeed, ctr.low, ctr.high, zero64.low, zero64.high);

      Value chosen = g.c32(0);
      if (xElem.isF64()) {
        DeviceValue target = g.dp.product(g.uniformF64(w0, w1), mass);
        for (int64_t c = 0; c + 1 < classes; ++c) {
          DeviceValue cdf = cdfTables[c].read(device.moves, loc, rowOff);
          auto le = g.dp.scalar(op, "le", {cdf, target});
          if (failed(le))
            return failure();
          chosen = g.addI(chosen, le->low);
        }
      } else {
        Value target = arith::MulFOp::create(b, loc, g.uniformF32(w0), mass.low);
        for (int64_t c = 0; c + 1 < classes; ++c) {
          Value cdf = cdfTables[c].read(device.moves, loc, rowOff).low;
          Value le = g.subI(g.c32(1), g.w.predicate(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, target, cdf)));
          chosen = g.addI(chosen, le);
        }
      }
      if (out0Elem.isInteger(64))
        out.append(DeviceValue(chosen, g.c32(0)));
      else if (auto intTy = dyn_cast<IntegerType>(out0Elem))
        out.append(g.w.truncate(intTy, DeviceValue(chosen)));
      else
        out.append(chosen);
    }
    advanceCounter(seed.site, total, Value());
    return DeviceResults{std::move(out)};
  }

  return op->emitOpError("unknown random lowering step ") << code;
}
} // namespace tspc::ir
