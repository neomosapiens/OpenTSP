#include "DeviceDouble.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "tspc/Tile/TileOps.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

using namespace mlir;
namespace tspc::ir {
namespace {
using Dims = SmallVector<int64_t>;
using Shape = ArrayRef<int64_t>;

// Inverse mapping from each destination coordinate to the finite set
// of contributing input positions. A transposed window can have holes.
struct Lattice {
  Shape in, out;
  Dims size, step, spacing, pads;
  int64_t taps = 1;
  bool transpose = false;

  LogicalResult bind(DeviceParameters &p, Shape x, Shape y, Shape filter, bool transposed,
                     std::string *diag = nullptr) {
    in = x;
    out = y;
    transpose = transposed;
    if (in.size() < 3 || in.size() != out.size() || in[0] != out[0])
      return failure();
    size_t rank = in.size() - 2;
    auto list = [&](StringRef key, Dims fallback) {
      auto field = p.list(key);
      return field && field.size() ? Dims(field.asArrayRef()) : fallback;
    };
    size = list("kernel_shape", Dims(filter.empty() ? in.drop_front(2) : filter));
    step = list("strides", Dims(rank, 1));
    spacing = list("dilations", Dims(rank, 1));
    pads = list("pads", Dims(rank * 2, 0));
    auto extra = list("output_padding", Dims(rank, 0));
    auto specified = list("output_shape", {});
    auto policy = p.text("auto_pad", "NOTSET");
    bool same = policy == "SAME_UPPER" || policy == "SAME_LOWER";
    bool ceil = p.integer("ceil_mode", 0);
    if (size.size() != rank || step.size() != rank || spacing.size() != rank || extra.size() != rank ||
        pads.size() != 2 * rank || (!filter.empty() && filter != Shape(size)) ||
        (!specified.empty() && (!transpose || out.drop_front(2) != Shape(specified))))
      return failure();
    for (size_t i = 0; i < rank; ++i) {
      if (size[i] <= 0 || spacing[i] <= 0 || step[i] <= 0 || taps > INT64_MAX / size[i])
        return failure();
      taps *= size[i];
      __int128 n = in[2 + i], span = __int128(size[i] - 1) * spacing[i] + 1;
      __int128 crop = __int128(pads[i]) + pads[i + rank];
      __int128 expanded = (n - 1) * step[i] + span + extra[i];
      __int128 length;
      if (same || !specified.empty()) {
        length = !specified.empty() ? specified[i] : transpose ? n * step[i] : (n + step[i] - 1) / step[i];
        crop = std::max<__int128>(0, transpose ? expanded - length : (length - 1) * step[i] + span - n);
        bool lead = transpose ? policy != "SAME_UPPER" : policy == "SAME_LOWER";
        if (crop > INT64_MAX)
          return failure();
        pads[i] = (crop + lead) / 2;
        pads[rank + i] = crop - pads[i];
      } else if (transpose) {
        length = expanded - crop;
      } else {
        auto remaining = n + crop - span + (ceil ? step[i] - 1 : 0);
        __int128 rawLength = remaining < 0 ? 0 : 1 + remaining / step[i];
        length = rawLength;
        if (ceil && length && (length - 1) * step[i] >= n + pads[i])
          --length;
        if (length != out[2 + i]) {
          if (diag && ceil && length != rawLength && out[2 + i] == rawLength)
            *diag = "inconsistent window dimensions: ceil_mode=1 dropped trailing pad-only window";
          return failure();
        }
      }
      if (length != out[2 + i])
        return failure();
    }
    return success();
  }

  bool locate(Shape dst, Shape tap, Dims &src, bool &padded) const {
    bool valid = true;
    padded = true;
    for (size_t j = 0; j < size.size(); ++j) {
      auto delta = __int128(tap[j]) * spacing[j] - pads[j];
      auto at = transpose ? dst[j + 2] - delta : __int128(dst[j + 2]) * step[j] + delta;
      if (transpose) {
        valid &= at % step[j] == 0;
        at /= step[j];
      }
      padded &= at >= -__int128(pads[j]) && at < __int128(in[j + 2]) + pads[j + size.size()];
      valid &= at >= 0 && at < in[j + 2];
      if (valid)
        src[j + 2] = at;
    }
    return valid;
  }
};

struct WindowEmitter : DeviceVectors {
  Operation *op;
  ArrayRef<DeviceTensor> args;
  DeviceParameters p;
  Lattice g;
  WindowEmitter(DeviceEmitter &device, Operation *op, ArrayRef<DeviceTensor> inputs)
      : DeviceVectors(device, op->getLoc()), op(op), args(inputs), p(op) {}

  const DeviceTensor *operand(unsigned slot) {
    int64_t i = p.slot(slot);
    return i >= 0 && i < int64_t(args.size()) ? &args[i] : nullptr;
  }
  Value literal(ArrayRef<int32_t> values) {
    auto type = VectorType::get({lanes}, b.getI32Type());
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, values));
  }
  DeviceValue positions(Shape indices) {
    SmallVector<int32_t> low(lanes), high(lanes);
    for (auto [j, offset] : llvm::enumerate(indices)) {
      low[j] = int32_t(offset);
      high[j] = int32_t(uint64_t(offset) >> 32);
    }
    return {literal(low), literal(high)};
  }
  Value choose(ArrayRef<bool> active) {
    auto type = VectorType::get({lanes}, b.getI1Type());
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, active));
  }
  DeviceValue perChannel(const DeviceTensor *t, Shape channels, DeviceValue fallback) {
    if (!t)
      return fallback;
    return t->read(e.moves, loc, t->capacity == 1 ? Dims(lanes, 0) : Dims(channels));
  }
  Value rescale(Value acc, Shape channels, Type elem) {
    auto scaled = arith::SIToFPOp::create(b, loc, fp, acc);
    DeviceValue fallback(words.constant(0));
    Value xScale = perChannel(operand(1), channels, fallback).low;
    Value wScale = perChannel(operand(4), channels, fallback).low;
    Value yScale = perChannel(operand(6), channels, fallback).low;
    Value ratio = real.divide(mul(mul(scaled, xScale), wScale), yScale);
    Value yZero = perChannel(operand(7), channels, fallback).low;
    Value offset = arith::SIToFPOp::create(b, loc, fp, yZero);
    float lo = elem.isUnsignedInteger() ? 0 : -128;
    auto clamped = min(c(lo + 255), max(c(lo), add(real.round(ratio, "round"), offset)));
    return tile::ConvertOp::create(b, loc, VectorType::get({lanes}, b.getI32Type()), clamped);
  }

  LogicalResult run(ArrayRef<DeviceShape> results, SmallVectorImpl<DeviceValue> &output) {
    auto code = singleStep(op);
    bool transpose = code == "transpose_correlate";
    bool quantized = code == "rescaled_correlate";
    bool integral = code == "zero_adjusted_correlate" || quantized;
    bool conv = code == "cross_correlate" || transpose || integral;
    bool maximum = code == "window_max" || code == "spatial_max";
    bool lp = code == "window_norm" || code == "spatial_norm";
    bool indices = maximum && results.size() == 2;
    if (!conv && !maximum && !lp && code != "window_mean" && code != "spatial_mean")
      return op->emitOpError("missing receptive field traversal for ") << code;
    auto *weight = conv ? operand(quantized ? 3 : 1) : nullptr;
    auto *bias = conv && code != "zero_adjusted_correlate" ? operand(quantized ? 8 : 2) : nullptr;
    if (args.empty() || (conv && !weight) || results.size() != 1 + unsigned(indices) ||
        (quantized && (!operand(1) || !operand(4) || !operand(6))))
      return op->emitOpError("invalid window operands or exits");
    auto type = cast<RankedTensorType>(results[0].type);
    auto elem = type.getElementType();
    bool wide = elem.isF64();
    auto x = cast<RankedTensorType>(args[0].logical);
    if (!type.hasStaticShape() || type.getRank() < 3 ||
        llvm::any_of(args, [](const auto &v) { return !cast<RankedTensorType>(v.logical).hasStaticShape(); }) ||
        (!integral && !elem.isF16() && !elem.isBF16() && !elem.isF32() && !wide && !(maximum && elem.isInteger(8))))
      return op->emitOpError("unresolved window shape or precision");
    auto w = weight ? cast<RankedTensorType>(weight->logical).getShape() : Shape();
    std::string bindDiag;
    if ((weight && w.size() != type.getShape().size()) ||
        failed(g.bind(p, x.getShape(), type.getShape(), weight ? w.drop_front(2) : Shape(), transpose, &bindDiag)))
      return op->emitOpError(bindDiag.empty() ? "inconsistent window dimensions" : bindDiag);
    int64_t channels = g.out[1];
    int64_t groups = conv ? p.integer("group", 1) : std::max<int64_t>(channels, 1);
    if (groups <= 0 || channels % groups || g.in[1] % groups || (!conv && g.in[1] != channels) ||
        (conv && (transpose ? w[0] != g.in[1] || w[1] != channels / groups
                            : w[0] != channels || w[1] != g.in[1] / groups)))
      return op->emitOpError("inconsistent window groups");
    auto channelParam = [&](const DeviceTensor *t) { return !t || t->capacity == 1 || t->capacity == channels; };
    if (!channelParam(bias) || (integral && (!channelParam(operand(2)) || !channelParam(operand(quantized ? 5 : 3)))) ||
        (quantized && (!channelParam(operand(1)) || !channelParam(operand(4)) ||
                       !channelParam(operand(6)) || !channelParam(operand(7)))))
      return op->emitOpError("inconsistent window parameters");
    if (indices && cast<RankedTensorType>(results[1].type).getShape() != g.out)
      return op->emitOpError("pool index shape mismatch");
    int64_t inputs = g.in[1] / groups;
    bool columnMajor = p.integer("storage_order", 0);
    bool include = p.integer("count_include_pad", 0);
    int64_t norm = p.integer("p", 2);
    if (lp && norm <= 0)
      return op->emitOpError("invalid spatial norm order");
    std::optional<DeviceDouble> dbl;
    if (wide)
      dbl.emplace(b, loc, lanes);
    auto constF64 = [&](double d) -> DeviceValue {
      int64_t bits = 0;
      std::memcpy(&bits, &d, sizeof(bits));
      return words.integer(bits);
    };
    auto widenVal = [&](DeviceValue v) -> DeviceValue {
      if (elem.isF16())
        return DeviceValue(widen(v.low));
      if (elem.isBF16())
        return DeviceValue(real.unpackBFloat(v.low));
      return v;
    };
    auto addVal = [&](DeviceValue a, DeviceValue c) -> DeviceValue {
      if (wide)
        return dbl->add(a, c);
      if (integral)
        return DeviceValue(arith::AddIOp::create(b, loc, a.low, c.low));
      return DeviceValue(add(a.low, c.low));
    };
    auto mulVal = [&](DeviceValue a, DeviceValue c) -> DeviceValue {
      return wide ? dbl->product(a, c) : DeviceValue(mul(a.low, c.low));
    };
    auto emitPairwiseSum = [&](auto &&self, ArrayRef<DeviceValue> vals, DeviceValue zVal) -> DeviceValue {
      size_t n = vals.size();
      if (n == 0)
        return zVal;
      if (n < 8) {
        DeviceValue s = zVal;
        for (const DeviceValue &v : vals)
          s = addVal(s, v);
        return s;
      }
      if (n <= 128) {
        DeviceValue r[8];
        for (int idx = 0; idx < 8; ++idx)
          r[idx] = addVal(zVal, vals[idx]);
        size_t i = 8;
        for (; i + 7 < n; i += 8)
          for (int idx = 0; idx < 8; ++idx)
            r[idx] = addVal(r[idx], vals[i + idx]);
        DeviceValue s = addVal(addVal(addVal(r[0], r[1]), addVal(r[2], r[3])),
                               addVal(addVal(r[4], r[5]), addVal(r[6], r[7])));
        for (; i < n; ++i)
          s = addVal(s, vals[i]);
        return s;
      }
      size_t mid = (n / 2) - ((n / 2) % 8);
      return addVal(self(self, vals.take_front(mid), zVal), self(self, vals.drop_front(mid), zVal));
    };
    // Correctly-rounded binary64 p-th root (norm >= 3) via exponent reduction
    // and overflow-proof 126-bit unsigned fixed-point (Q2.126) power/midpoint check.
    auto nthRootF64Shared = [&](DeviceDouble &d64, DeviceValue xVal) -> FailureOr<DeviceValue> {
      if (norm == 2)
        return d64.scalar(op, "sqrt", {xVal});
      constexpr int64_t infBits = INT64_C(0x7ff0000000000000);
      constexpr double kLn2 = 0.693147180559945309417232121458176568;
      constexpr double kHalf = 0.5;
      constexpr double kTwo = 2.0;
      constexpr int64_t kMaxBelow2 = INT64_C(0x3fffffffffffffff);

      struct U128 {
        Value w[4]; // little-endian uint32 words in Q2.126 ([1.0, 2.0) => [2^126, 2^127))
        Value exp;
        bool lowZero = false;
      };
      auto i32Add = [&](Value a, Value c) { return arith::AddIOp::create(b, loc, a, c); };
      auto i32Sub = [&](Value a, Value c) { return arith::SubIOp::create(b, loc, a, c); };
      auto i32And = [&](Value a, Value c) { return arith::AndIOp::create(b, loc, a, c); };
      auto i32Or = [&](Value a, Value c) { return arith::OrIOp::create(b, loc, a, c); };
      auto i32Mul = [&](Value a, Value c) { return arith::MulIOp::create(b, loc, a, c); };
      auto i32Pick = [&](Value mask, Value t, Value f) { return arith::SelectOp::create(b, loc, mask, t, f); };
      auto u32Lt = [&](Value a, Value c) -> Value {
        Value rot = words.constant(INT32_MIN);
        return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, i32Add(a, rot), i32Add(c, rot));
      };
      auto normalizeU128 = [&](Value (&P)[8], Value expSum, Value z) -> U128 {
        auto shl2 = [&](Value hiW, Value loW) -> Value {
          return i32Or(i32Mul(hiW, words.constant(4)), i32And(words.right(loW, 30), words.constant(3)));
        };
        Value r[4] = {shl2(P[4], P[3]), shl2(P[5], P[4]), shl2(P[6], P[5]), shl2(P[7], P[6])};
        Value ge2 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, r[3], z);
        auto shr1 = [&](Value cur, Value above) -> Value {
          Value top = i32And(words.right(cur, 1), words.constant(0x7fffffff));
          Value bit = i32Mul(i32And(above, words.constant(1)), words.constant(INT32_MIN));
          return i32Or(top, bit);
        };
        Value s[4] = {shr1(r[0], r[1]), shr1(r[1], r[2]), shr1(r[2], r[3]),
                      i32And(words.right(r[3], 1), words.constant(0x7fffffff))};
        U128 out;
        for (int i = 0; i < 4; ++i)
          out.w[i] = i32Pick(ge2, s[i], r[i]);
        out.exp = i32Add(expSum, words.predicate(ge2));
        out.lowZero = false;
        return out;
      };
      auto makeAddWithCarry = [&](Value (&P)[8], bool (&touched)[8]) {
        return [&](int slot, Value v) {
          if (!touched[slot]) {
            P[slot] = v;
            touched[slot] = true;
            return;
          }
          Value sum = i32Add(P[slot], v);
          Value carry = words.predicate(u32Lt(sum, P[slot]));
          P[slot] = sum;
          for (int k = slot + 1; k < 8; ++k) {
            if (!touched[k]) {
              P[k] = carry;
              touched[k] = true;
              break;
            }
            Value next = i32Add(P[k], carry);
            carry = words.predicate(u32Lt(next, P[k]));
            P[k] = next;
          }
        };
      };
      auto u128MulScaled = [&](const U128 &a, const U128 &c) -> U128 {
        Value z = words.constant(0);
        Value P[8] = {z, z, z, z, z, z, z, z};
        bool touched[8] = {false, false, false, false, false, false, false, false};
        int aStart = a.lowZero ? 2 : 0;
        int cStart = c.lowZero ? 2 : 0;
        Value aLo[4], aHi[4], cLo[4], cHi[4];
        for (int i = aStart; i < 4; ++i) {
          aLo[i] = words.lowHalf(a.w[i]);
          aHi[i] = words.highHalf(a.w[i]);
        }
        for (int j = cStart; j < 4; ++j) {
          cLo[j] = words.lowHalf(c.w[j]);
          cHi[j] = words.highHalf(c.w[j]);
        }
        auto addWithCarry = makeAddWithCarry(P, touched);
        for (int i = aStart; i < 4; ++i) {
          for (int j = cStart; j < 4; ++j) {
            DeviceValue pr = words.fullProductHalves(a.w[i], aLo[i], aHi[i], c.w[j], cLo[j], cHi[j]);
            addWithCarry(i + j, pr.low);
            addWithCarry(i + j + 1, pr.high);
          }
        }
        return normalizeU128(P, i32Add(a.exp, c.exp), z);
      };
      auto u128SqrScaled = [&](const U128 &a) -> U128 {
        Value z = words.constant(0);
        Value P[8] = {z, z, z, z, z, z, z, z};
        bool touched[8] = {false, false, false, false, false, false, false, false};
        int start = a.lowZero ? 2 : 0;
        Value aLo[4], aHi[4];
        for (int i = start; i < 4; ++i) {
          aLo[i] = words.lowHalf(a.w[i]);
          aHi[i] = words.highHalf(a.w[i]);
        }
        auto addWithCarry = makeAddWithCarry(P, touched);
        for (int i = start; i < 4; ++i) {
          DeviceValue diag = words.fullProductHalves(a.w[i], aLo[i], aHi[i], a.w[i], aLo[i], aHi[i]);
          addWithCarry(2 * i, diag.low);
          addWithCarry(2 * i + 1, diag.high);
          for (int j = i + 1; j < 4; ++j) {
            DeviceValue pr = words.fullProductHalves(a.w[i], aLo[i], aHi[i], a.w[j], aLo[j], aHi[j]);
            Value doubledLo = i32Add(pr.low, pr.low);
            Value loTop = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pr.low, z));
            Value doubledHi = i32Or(i32Add(pr.high, pr.high), loTop);
            Value carryTop = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pr.high, z));
            addWithCarry(i + j, doubledLo);
            addWithCarry(i + j + 1, doubledHi);
            addWithCarry(i + j + 2, carryTop);
          }
        }
        return normalizeU128(P, i32Add(a.exp, a.exp), z);
      };
      auto f64ToU128 = [&](DeviceValue v, bool addHalfUlp = false) -> U128 {
        // v is a binary64 in [1.0, 2.0): extract 53-bit significand and shift left by 74.
        Value z = words.constant(0);
        Value mLow = v.low;
        Value mHigh = i32Or(i32And(v.high, words.constant(0xfffff)), words.constant(1 << 20));
        Value w2 = i32Mul(mLow, words.constant(1 << 10));
        if (addHalfUlp)
          w2 = i32Or(w2, words.constant(1 << 9));
        Value w3 = i32Or(i32Mul(mHigh, words.constant(1 << 10)), i32And(words.right(mLow, 22), words.constant(0x3ff)));
        return U128{{z, z, w2, w3}, z, /*lowZero=*/true};
      };
      auto u128PowScaled = [&](const U128 &baseInit, uint64_t power) -> U128 {
        bool hasRes = false;
        U128 res;
        U128 base = baseInit;
        uint64_t k = power;
        while (k > 0) {
          if (k & 1) {
            if (!hasRes) {
              res = base;
              hasRes = true;
            } else {
              res = u128MulScaled(res, base);
            }
          }
          k >>= 1;
          if (k > 0)
            base = u128SqrScaled(base);
        }
        return res;
      };
      auto cmpU128VsM = [&](const U128 &pVal, const U128 &mU128, Value r) -> Value {
        // Returns i32: -1 if pVal < mU128*2^r, 0 if equal, +1 if greater.
        Value cmp = words.constant(0);
        for (int i = 0; i < 4; ++i) {
          Value lt = u32Lt(pVal.w[i], mU128.w[i]);
          Value gt = u32Lt(mU128.w[i], pVal.w[i]);
          cmp = i32Pick(lt, words.constant(-1), i32Pick(gt, words.constant(1), cmp));
        }
        Value expEq = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, pVal.exp, r);
        Value expLt = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pVal.exp, r);
        return i32Pick(expEq, cmp, i32Pick(expLt, words.constant(-1), words.constant(1)));
      };

      DeviceValue mag(xVal.low, i32And(xVal.high, words.constant(INT32_MAX)));
      Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, xVal.high, words.constant(0));
      Value isZero = words.mask(words.equal(mag, words.integer(0)));
      Value isInf = words.mask(words.equal(mag, words.integer(infBits)));
      Value isNaN = words.mask(words.less(words.integer(infBits), mag));
      Value special = i32Or(isZero, i32Or(isInf, isNaN));
      DeviceValue safeMag = words.select(special, constF64(1.0), mag);

      Value biased = words.right(safeMag.high, 20);
      Value isSub = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, biased, words.constant(0));
      DeviceValue sig(safeMag.low, i32Add(i32And(safeMag.high, words.constant(0xfffff)),
                                          i32Pick(isSub, words.constant(0), words.constant(1 << 20))));
      auto [normSig, leadPos] = words.normalize(sig);
      Value rawExp = i32Pick(isSub, i32Sub(leadPos, words.constant(1022 + 52)),
                             i32Sub(biased, words.constant(1023)));
      // Exact Euclidean division: rawExp = norm * q + r, with 0 <= r < norm.
      Value q, r;
      if (norm > 1074) {
        Value rawNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, rawExp, words.constant(0));
        q = i32Pick(rawNeg, words.constant(-1), words.constant(0));
        r = i32Pick(rawNeg, i32Add(rawExp, words.constant(int32_t(norm))), rawExp);
      } else {
        int32_t qBias = int32_t((1074 + norm - 1) / norm);
        int64_t maxNum = 1023 + int64_t(qBias) * norm;
        Value rem = i32Add(rawExp, words.constant(int32_t(int64_t(qBias) * norm)));
        Value qPos = words.constant(0);
        for (int bit = 10; bit >= 0; --bit) {
          int64_t step = norm << bit;
          if (step > maxNum)
            continue;
          Value can = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, rem, words.constant(int32_t(step)));
          rem = i32Pick(can, i32Sub(rem, words.constant(int32_t(step))), rem);
          qPos = i32Pick(can, i32Add(qPos, words.constant(1 << bit)), qPos);
        }
        q = i32Sub(qPos, words.constant(qBias));
        r = rem;
      }

      DeviceValue scaledSig = words.shift(normSig, 11, false);
      DeviceValue mNorm(scaledSig.low,
                        i32Add(i32And(scaledSig.high, words.constant(0xfffff)), words.constant(1023 << 20)));
      DeviceValue one = constF64(1.0);
      DeviceValue maxBelow2 = words.integer(kMaxBelow2);
      auto clampUnit = [&](DeviceValue v) -> FailureOr<DeviceValue> {
        auto lt1 = d64.scalar(op, "lt", {v, one});
        auto ge2 = d64.scalar(op, "ge", {v, constF64(kTwo)});
        if (failed(lt1) || failed(ge2))
          return failure();
        v = words.select(words.mask(lt1->low), one, v);
        v = words.select(words.mask(ge2->low), maxBelow2, v);
        return v;
      };
      DeviceValue y;
      if (norm == 3) {
        DeviceValue m = mNorm;
        m.high = i32Add(m.high, i32Mul(r, words.constant(1 << 20)));
        y = d64.add(constF64(0.6875), d64.product(constF64(0.25), m));
        DeviceValue two = constF64(2.0);
        DeviceValue three = constF64(3.0);
        for (int iter = 0; iter < 5; ++iter) {
          DeviceValue y2 = d64.product(y, y);
          y = d64.product(d64.add(d64.product(two, y), d64.product(m, y2, /*divide=*/true)), three, /*divide=*/true);
        }
      } else if (norm == 4) {
        DeviceValue m = mNorm;
        m.high = i32Add(m.high, i32Mul(r, words.constant(1 << 20)));
        auto r1 = d64.scalar(op, "sqrt", {m});
        if (failed(r1))
          return failure();
        auto r2 = d64.scalar(op, "sqrt", {*r1});
        if (failed(r2))
          return failure();
        y = *r2;
      } else {
        auto f64PowScaled = [&](DeviceValue hi, uint64_t power) -> FailureOr<std::pair<DeviceValue, Value>> {
          DeviceValue rh = one;
          Value re = words.constant(0);
          DeviceValue bh = hi;
          Value be = words.constant(0);
          uint64_t k = power;
          while (k > 0) {
            if (k & 1) {
              rh = d64.product(rh, bh);
              re = i32Add(re, be);
              auto ge2 = d64.scalar(op, "ge", {rh, constF64(kTwo)});
              if (failed(ge2))
                return failure();
              Value m2 = words.mask(ge2->low);
              rh = words.select(m2, d64.product(rh, constF64(kHalf)), rh);
              re = i32Pick(m2, i32Add(re, words.constant(1)), re);
            }
            k >>= 1;
            if (k > 0) {
              bh = d64.product(bh, bh);
              be = i32Add(be, be);
              auto ge2 = d64.scalar(op, "ge", {bh, constF64(kTwo)});
              if (failed(ge2))
                return failure();
              Value m2 = words.mask(ge2->low);
              bh = words.select(m2, d64.product(bh, constF64(kHalf)), bh);
              be = i32Pick(m2, i32Add(be, words.constant(1)), be);
            }
          }
          return std::make_pair(rh, re);
        };
        DeviceValue dn = constF64(double(norm));
        DeviceValue nm1 = constF64(double(norm - 1));
        auto lg = d64.scalar(op, "log", {mNorm});
        if (failed(lg))
          return failure();
        auto rF64 = words.convert(op, b.getI32Type(), b.getF64Type(), DeviceValue(r));
        if (failed(rF64))
          return failure();
        DeviceValue seedArg = d64.product(d64.add(*lg, d64.product(*rF64, constF64(kLn2))), dn, /*divide=*/true);
        auto ex = d64.scalar(op, "exp", {seedArg});
        if (failed(ex))
          return failure();
        auto yc = clampUnit(*ex);
        if (failed(yc))
          return failure();
        y = *yc;
        for (int iter = 0; iter < 2; ++iter) {
          auto pm1 = f64PowScaled(y, uint64_t(norm - 1));
          if (failed(pm1))
            return failure();
          DeviceValue ratio = d64.product(mNorm, pm1->first, /*divide=*/true);
          Value expDelta = i32Sub(r, pm1->second);
          ratio.high = i32Add(ratio.high, i32Mul(expDelta, words.constant(1 << 20)));
          y = d64.product(d64.add(d64.product(nm1, y), ratio), dn, /*divide=*/true);
          auto yc2 = clampUnit(y);
          if (failed(yc2))
            return failure();
          y = *yc2;
        }
      }
      auto ycFinal = clampUnit(y);
      if (failed(ycFinal))
        return failure();
      DeviceValue lo = *ycFinal;
      U128 mU128 = f64ToU128(mNorm);
      // Bracket true root in [lo, hi) using 2 calls (norm == 4) or 3 calls (norm == 3, norm >= 5).
      Value z0 = words.constant(0);
      Value cY = cmpU128VsM(u128PowScaled(f64ToU128(lo), uint64_t(norm)), mU128, r);
      if (norm == 4) {
        Value tooHigh = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, cY, z0);
        Value above1 = words.mask(words.less(one, lo));
        lo = words.select(i32And(tooHigh, above1), words.plus(lo, words.integer(-1)), lo);
      } else {
        Value gt0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, cY, z0);
        Value lt0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, cY, z0);
        Value above1 = words.mask(words.less(one, lo));
        Value belowTop = words.mask(words.less(lo, maxBelow2));
        Value stepDown1 = i32And(gt0, above1);
        Value stepUp1 = i32And(lt0, belowTop);
        DeviceValue cand1 = words.select(stepDown1, words.plus(lo, words.integer(-1)),
                                         words.select(stepUp1, words.plus(lo, words.integer(1)), lo));
        Value cCand = cmpU128VsM(u128PowScaled(f64ToU128(cand1), uint64_t(norm)), mU128, r);
        Value candGt0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, cCand, z0);
        Value candLe0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, cCand, z0);
        Value candAbove1 = words.mask(words.less(one, cand1));
        DeviceValue candDown = words.select(i32And(candGt0, candAbove1), words.plus(cand1, words.integer(-1)), cand1);
        DeviceValue gtRes = words.select(stepDown1, candDown, lo);
        DeviceValue ltRes = words.select(i32And(stepUp1, candLe0), cand1, lo);
        lo = words.select(gt0, gtRes, words.select(lt0, ltRes, lo));
      }
      DeviceValue hi = words.plus(lo, words.integer(1));
      Value cMid = cmpU128VsM(u128PowScaled(f64ToU128(lo, /*addHalfUlp=*/true), uint64_t(norm)), mU128, r);
      Value takeHiStrict = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, cMid, words.constant(0));
      Value isTie = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, cMid, words.constant(0));
      Value loOdd = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                          i32And(lo.low, words.constant(1)), words.constant(0));
      Value takeHi = i32Or(takeHiStrict, i32And(isTie, loOdd));
      DeviceValue ans = words.select(takeHi, hi, lo);
      ans.high = i32Add(ans.high, i32Mul(q, words.constant(1 << 20)));
      if (norm % 2 == 1)
        ans.high = i32Or(ans.high, i32And(xVal.high, words.constant(INT32_MIN)));
      ans = words.select(isInf, xVal, ans);
      ans = words.select(isZero, xVal, ans);
      if (norm % 2 == 0) {
        Value cFalse = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()), false));
        Value negNonZero = arith::SelectOp::create(b, loc, isZero, cFalse, isNeg);
        ans = words.select(negNonZero, DeviceValue(words.constant(0), words.constant(int32_t(0xfff80000u))), ans);
      }
      return words.select(isNaN, xVal, ans);
    };
    // Correctly-rounded binary32 p-th root (norm >= 3) via exponent reduction
    // and overflow-proof 62-bit unsigned fixed-point (Q2.62) power/midpoint check.
    auto nthRootF32Exact = [&](Value xValFp) -> Value {
      auto i32Vec = VectorType::get({lanes}, b.getI32Type());
      auto i32Add = [&](Value a, Value c) { return arith::AddIOp::create(b, loc, a, c); };
      auto i32Sub = [&](Value a, Value c) { return arith::SubIOp::create(b, loc, a, c); };
      auto i32And = [&](Value a, Value c) { return arith::AndIOp::create(b, loc, a, c); };
      auto i32Or = [&](Value a, Value c) { return arith::OrIOp::create(b, loc, a, c); };
      auto i32Mul = [&](Value a, Value c) { return arith::MulIOp::create(b, loc, a, c); };
      auto i32Pick = [&](Value mask, Value t, Value f) { return arith::SelectOp::create(b, loc, mask, t, f); };
      auto u32Lt = [&](Value a, Value c) -> Value {
        Value rot = words.constant(INT32_MIN);
        return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, i32Add(a, rot), i32Add(c, rot));
      };
      struct U64 {
        Value w[2]; // little-endian uint32 words in Q2.62 ([1.0, 2.0) => [2^62, 2^63))
        Value exp;
        bool lowZero = false;
      };
      auto normalizeU64 = [&](Value (&P)[4], Value expSum, Value z) -> U64 {
        auto shl2 = [&](Value hiW, Value loW) -> Value {
          return i32Or(i32Mul(hiW, words.constant(4)), i32And(words.right(loW, 30), words.constant(3)));
        };
        Value r0 = shl2(P[2], P[1]);
        Value r1 = shl2(P[3], P[2]);
        Value ge2 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, r1, z);
        Value s0 = i32Or(i32And(words.right(r0, 1), words.constant(0x7fffffff)),
                         i32Mul(i32And(r1, words.constant(1)), words.constant(INT32_MIN)));
        Value s1 = i32And(words.right(r1, 1), words.constant(0x7fffffff));
        return U64{{i32Pick(ge2, s0, r0), i32Pick(ge2, s1, r1)}, i32Add(expSum, words.predicate(ge2)), false};
      };
      auto makeAddWithCarry64 = [&](Value (&P)[4], bool (&touched)[4]) {
        return [&](int slot, Value v) {
          if (!touched[slot]) {
            P[slot] = v;
            touched[slot] = true;
            return;
          }
          Value sum = i32Add(P[slot], v);
          Value carry = words.predicate(u32Lt(sum, P[slot]));
          P[slot] = sum;
          for (int k = slot + 1; k < 4; ++k) {
            if (!touched[k]) {
              P[k] = carry;
              touched[k] = true;
              break;
            }
            Value next = i32Add(P[k], carry);
            carry = words.predicate(u32Lt(next, P[k]));
            P[k] = next;
          }
        };
      };
      auto u64MulScaled = [&](const U64 &a, const U64 &c) -> U64 {
        Value z = words.constant(0);
        Value P[4] = {z, z, z, z};
        bool touched[4] = {false, false, false, false};
        int aStart = a.lowZero ? 1 : 0;
        int cStart = c.lowZero ? 1 : 0;
        Value aLo[2], aHi[2], cLo[2], cHi[2];
        for (int i = aStart; i < 2; ++i) {
          aLo[i] = words.lowHalf(a.w[i]);
          aHi[i] = words.highHalf(a.w[i]);
        }
        for (int j = cStart; j < 2; ++j) {
          cLo[j] = words.lowHalf(c.w[j]);
          cHi[j] = words.highHalf(c.w[j]);
        }
        auto addWithCarry = makeAddWithCarry64(P, touched);
        for (int i = aStart; i < 2; ++i) {
          for (int j = cStart; j < 2; ++j) {
            DeviceValue pr = words.fullProductHalves(a.w[i], aLo[i], aHi[i], c.w[j], cLo[j], cHi[j]);
            addWithCarry(i + j, pr.low);
            addWithCarry(i + j + 1, pr.high);
          }
        }
        return normalizeU64(P, i32Add(a.exp, c.exp), z);
      };
      auto u64SqrScaled = [&](const U64 &a) -> U64 {
        Value z = words.constant(0);
        Value P[4] = {z, z, z, z};
        bool touched[4] = {false, false, false, false};
        auto addWithCarry = makeAddWithCarry64(P, touched);
        Value a1Lo = words.lowHalf(a.w[1]);
        Value a1Hi = words.highHalf(a.w[1]);
        if (!a.lowZero) {
          Value a0Lo = words.lowHalf(a.w[0]);
          Value a0Hi = words.highHalf(a.w[0]);
          DeviceValue diag0 = words.fullProductHalves(a.w[0], a0Lo, a0Hi, a.w[0], a0Lo, a0Hi);
          addWithCarry(0, diag0.low);
          addWithCarry(1, diag0.high);
          DeviceValue pr = words.fullProductHalves(a.w[0], a0Lo, a0Hi, a.w[1], a1Lo, a1Hi);
          Value doubledLo = i32Add(pr.low, pr.low);
          Value loTop = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pr.low, z));
          Value doubledHi = i32Or(i32Add(pr.high, pr.high), loTop);
          Value carryTop = words.predicate(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pr.high, z));
          addWithCarry(1, doubledLo);
          addWithCarry(2, doubledHi);
          addWithCarry(3, carryTop);
        }
        DeviceValue diag1 = words.fullProductHalves(a.w[1], a1Lo, a1Hi, a.w[1], a1Lo, a1Hi);
        addWithCarry(2, diag1.low);
        addWithCarry(3, diag1.high);
        return normalizeU64(P, i32Add(a.exp, a.exp), z);
      };
      auto f32ToU64 = [&](Value vBits, bool addHalfUlp = false) -> U64 {
        Value m24 = i32Or(i32And(vBits, words.constant(0x7fffff)), words.constant(0x800000));
        Value hi = i32Mul(m24, words.constant(1 << 7));
        if (addHalfUlp)
          hi = i32Or(hi, words.constant(1 << 6));
        return U64{{words.constant(0), hi}, words.constant(0), /*lowZero=*/true};
      };
      auto u64PowScaled = [&](const U64 &baseInit, uint64_t power) -> U64 {
        bool hasRes = false;
        U64 res;
        U64 base = baseInit;
        uint64_t k = power;
        while (k > 0) {
          if (k & 1) {
            if (!hasRes) {
              res = base;
              hasRes = true;
            } else {
              res = u64MulScaled(res, base);
            }
          }
          k >>= 1;
          if (k > 0)
            base = u64SqrScaled(base);
        }
        return res;
      };
      auto cmpU64VsM = [&](const U64 &pVal, const U64 &mU64, Value r) -> Value {
        Value cmp = words.constant(0);
        for (int i = 0; i < 2; ++i) {
          Value lt = u32Lt(pVal.w[i], mU64.w[i]);
          Value gt = u32Lt(mU64.w[i], pVal.w[i]);
          cmp = i32Pick(lt, words.constant(-1), i32Pick(gt, words.constant(1), cmp));
        }
        Value expEq = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, pVal.exp, r);
        Value expLt = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, pVal.exp, r);
        return i32Pick(expEq, cmp, i32Pick(expLt, words.constant(-1), words.constant(1)));
      };

      Value xBits = arith::BitcastOp::create(b, loc, i32Vec, xValFp);
      Value mag = i32And(xBits, words.constant(INT32_MAX));
      Value z0 = words.constant(0);
      Value isNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, xBits, z0);
      Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, z0);
      Value infC = words.constant(0x7f800000);
      Value isInf = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, mag, infC);
      Value isNaN = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, mag, infC);
      Value special = arith::OrIOp::create(b, loc, isZero, arith::OrIOp::create(b, loc, isInf, isNaN));
      Value oneBits = words.constant(0x3f800000);
      Value maxBelow2Bits = words.constant(0x3fffffff);
      Value safeMag = i32Pick(special, oneBits, mag);

      auto [normSig, rawExp] = real.normalize(safeMag);
      Value mNormBits = i32Add(normSig, words.constant(126 << 23));
      Value mNorm = arith::BitcastOp::create(b, loc, fp, mNormBits);

      // Exact Euclidean division: rawExp = norm * q + r, with 0 <= r < norm.
      Value q, r;
      if (norm > 149) {
        Value rawNeg = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, rawExp, z0);
        q = i32Pick(rawNeg, words.constant(-1), z0);
        r = i32Pick(rawNeg, i32Add(rawExp, words.constant(int32_t(norm))), rawExp);
      } else {
        int32_t qBias = int32_t((149 + norm - 1) / norm);
        int64_t maxNum = 127 + int64_t(qBias) * norm;
        Value rem = i32Add(rawExp, words.constant(int32_t(int64_t(qBias) * norm)));
        // rem / norm for 0 <= rem <= maxNum, checked here for each value.
        const int32_t factor = int32_t((1 << 16) / norm + 1);
        for (int64_t n = 0; n <= maxNum; ++n)
          if ((n * factor) >> 16 != n / norm)
            llvm::report_fatal_error("inexact exponent division");
        Value qPos = words.right(i32Mul(rem, words.constant(factor)), 16);
        rem = i32Sub(rem, i32Mul(qPos, words.constant(int32_t(norm))));
        q = i32Sub(qPos, words.constant(qBias));
        r = rem;
      }

      // The significand of a cube root needs one exact decision. With
      // N = normSig * 2^(r+46), let Q be the integer nearest to the cube root
      // of N. After a Newton step from a rough seed the candidate differs from
      // Q by at most one, because the division by three also divides the
      // rounding error of y^3. This holds for each of the 3 * 2^23 values of
      // N and for seeds with a relative error of 2^-13
      // (test_quantize_precision.py checks both). No N is half way between.
      auto cubeRoot = [&]() -> Value {
        Value m = arith::BitcastOp::create(b, loc, fp, i32Add(mNormBits, i32Mul(r, words.constant(1 << 23))));
        Value third = c(1.0f / 3);
        Value y = math::ExpOp::create(b, loc, mul(real.logMass(m), third));
        Value w = math::RsqrtOp::create(b, loc, y);
        Value w2 = mul(w, w);
        Value residual = arith::SubFOp::create(b, loc, m, mul(mul(y, y), y));
        y = add(y, mul(residual, mul(mul(w2, w2), third)));
        Value near = tile::ConvertOp::create(b, loc, i32Vec, mul(y, c(0x1p23f)));
        // near + 1 is closer if 4N - 4 near^3 - 3 near > 6 near^2, and near - 1
        // if it is below -6 near^2. The left side fits in 53 bits, so the
        // wrapped 64-bit difference is exact.
        Value nearLow = words.lowHalf(near), nearHigh = words.highHalf(near);
        DeviceValue square = words.fullProductHalves(near, nearLow, nearHigh, near, nearLow, nearHigh);
        DeviceValue twice = words.plus(square, square);
        DeviceValue four = words.plus(twice, twice);
        Value low = i32Add(four.low, words.constant(3)); // four.low is a multiple of four
        DeviceValue cube = words.fullProductHalves(low, words.lowHalf(low), words.highHalf(low), near, nearLow, nearHigh);
        cube.high = i32Add(cube.high, i32Mul(four.high, near));
        Value scaled = i32Mul(normSig, words.constant(1 << 16));
        Value r1 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, r, words.constant(1));
        Value r2 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, r, words.constant(2));
        scaled = i32Mul(scaled, i32Pick(r2, words.constant(4), i32Pick(r1, words.constant(2), words.constant(1))));
        DeviceValue gap = words.plus(DeviceValue(z0, scaled), words.negate(cube));
        Value below = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, gap.high, z0);
        gap = words.select(below, words.negate(gap), gap);
        Value off = words.mask(words.less(words.plus(four, twice), gap));
        Value step = i32Pick(below, words.constant(-1), words.constant(1));
        return i32Add(i32Add(near, words.constant(126 << 23)), i32Pick(off, step, z0));
      };

      Value yFp;
      if (norm == 3) {
        // cubeRoot replaces the seed and the search below.
      } else if (norm == 4) {
        Value mBits = i32Add(mNormBits, i32Mul(r, words.constant(1 << 23)));
        Value m = arith::BitcastOp::create(b, loc, fp, mBits);
        yFp = real.sqrt(real.sqrt(m));
      } else {
        Value lnM = real.log(mNorm);
        Value rF32 = arith::SIToFPOp::create(b, loc, fp, r);
        Value arg = mul(add(lnM, mul(rF32, c(0.6931471805599453f))), c(1.0f / float(norm)));
        yFp = math::ExpOp::create(b, loc, arg);
      }

      auto search = [&]() -> Value {
        Value loBits = arith::BitcastOp::create(b, loc, i32Vec, yFp);
        Value lt1 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, loBits, oneBits);
        Value gtMax = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, loBits, maxBelow2Bits);
        loBits = i32Pick(lt1, oneBits, i32Pick(gtMax, maxBelow2Bits, loBits));

        U64 mU64 = f32ToU64(mNormBits, /*addHalfUlp=*/false);
        auto check = [&](Value bits) -> Value {
          return cmpU64VsM(u64PowScaled(f32ToU64(bits, /*addHalfUlp=*/false), uint64_t(norm)), mU64, r);
        };
        auto clampDown = [&](Value bits, int32_t delta) -> Value {
          Value cand = i32Sub(bits, words.constant(delta));
          return i32Pick(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, cand, oneBits), oneBits, cand);
        };
        auto clampUp = [&](Value bits, int32_t delta) -> Value {
          Value cand = i32Add(bits, words.constant(delta));
          return i32Pick(arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, cand, maxBelow2Bits), maxBelow2Bits, cand);
        };

        Value cY = check(loBits);
        if (norm == 4) {
          Value tooHigh = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, cY, z0);
          loBits = i32Pick(tooHigh, clampDown(loBits, 1), loBits);
        } else {
          // Branchless 2-step binary bracket covering [-4, +3] ULPs (max |seed_ulp_err| == 2).
          Value gt0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, cY, z0);
          Value lt0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, cY, z0);
          Value b2 = i32Pick(gt0, clampDown(loBits, 2), i32Pick(lt0, clampUp(loBits, 2), loBits));
          Value c2 = check(b2);
          Value c2Gt0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, c2, z0);
          Value c2Le0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, c2, z0);
          Value b3Gt = i32Pick(c2Gt0, clampDown(b2, 1), clampDown(loBits, 1));
          Value b3Lt = i32Pick(c2Le0, clampUp(b2, 1), clampUp(loBits, 1));
          Value b3 = i32Pick(gt0, b3Gt, i32Pick(lt0, b3Lt, loBits));
          Value c3 = check(b3);
          Value c3Gt0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, c3, z0);
          Value c3Le0 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sle, c3, z0);
          Value gtRes = i32Pick(c2Gt0, i32Pick(c3Gt0, clampDown(b3, 1), b3), i32Pick(c3Gt0, b2, b3));
          Value ltRes = i32Pick(c2Le0, i32Pick(c3Le0, b3, b2), i32Pick(c3Le0, b3, loBits));
          loBits = i32Pick(gt0, gtRes, i32Pick(lt0, ltRes, loBits));
        }

        Value hiBits = i32Add(loBits, words.constant(1));
        Value cMid = cmpU64VsM(u64PowScaled(f32ToU64(loBits, /*addHalfUlp=*/true), uint64_t(norm)), mU64, r);
        Value takeHiStrict = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, cMid, z0);
        Value isTie = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, cMid, z0);
        Value loOdd = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                            i32And(loBits, words.constant(1)), z0);
        Value takeHi = arith::OrIOp::create(b, loc, takeHiStrict, arith::AndIOp::create(b, loc, isTie, loOdd));
        return i32Pick(takeHi, hiBits, loBits);
      };
      Value ansBits = norm == 3 ? cubeRoot() : search();
      ansBits = i32Add(ansBits, i32Mul(q, words.constant(1 << 23)));
      if (norm % 2 == 1)
        ansBits = i32Or(ansBits, i32And(xBits, words.constant(INT32_MIN)));
      ansBits = i32Pick(isInf, xBits, ansBits);
      ansBits = i32Pick(isZero, xBits, ansBits);
      if (norm % 2 == 0) {
        Value cFalse = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(VectorType::get({lanes}, b.getI1Type()), false));
        Value negNonZero = arith::SelectOp::create(b, loc, isZero, cFalse, isNeg);
        ansBits = i32Pick(negNonZero, words.constant(int32_t(0xffc00000u)), ansBits);
      }
      ansBits = i32Pick(isNaN, xBits, ansBits);
      return arith::BitcastOp::create(b, loc, fp, ansBits);
    };
    SmallVector<DeviceValue> winners;
    bool floatPool = !conv && !maximum;
    for (int64_t start = 0; start < results[0].capacity; start += lanes) {
      int64_t end = std::min(start + lanes, results[0].capacity);
      int64_t activeLanes = end - start;
      SmallVector<Dims> points;
      Dims channel;
      for (int64_t i = start; i < end; ++i) {
        points.push_back(coordinates(i, g.out));
        channel.push_back(points.back()[1]);
      }
      DeviceValue zeroVal;
      auto zero = [&]() -> DeviceValue {
        if (!zeroVal.low) {
          if (wide)
            zeroVal = words.integer(0);
          else
            zeroVal = DeviceValue(integral ? words.constant(0) : c(0));
        }
        return zeroVal;
      };
      Value xZero, wZero;
      if (integral) {
        xZero = perChannel(operand(2), channel, zero()).low;
        wZero = perChannel(operand(quantized ? 5 : 3), channel, zero()).low;
      }
      DeviceValue acc;
      if (maximum) {
        acc = elem.isInteger() ? DeviceValue(words.constant(elem.isUnsignedInteger() ? 0 : -128))
                               : wide ? constF64(-std::numeric_limits<double>::infinity())
                                      : DeviceValue(c(-INFINITY));
      } else {
        acc = zero();
      }
      DeviceValue winner = indices ? words.integer(-1) : DeviceValue();
      SmallVector<int32_t> counts(lanes, 0);
      if (floatPool) {
        struct TapMeta {
          SmallVector<bool> active;
          SmallVector<bool> counted;
          Dims offsets;
          bool anyHit = false;
          bool anyCounted = false;
        };
        SmallVector<TapMeta> taps;
        SmallVector<int32_t> laneTotals(activeLanes, 0);
        for (int64_t j = 0; j < inputs; ++j) {
          for (int64_t k = 0; k < g.taps; ++k) {
            TapMeta tm;
            tm.active.assign(lanes, false);
            tm.counted.assign(activeLanes, false);
            auto tap = coordinates(k, g.size);
            for (auto [lane, dst] : llvm::enumerate(points)) {
              int64_t group = dst[1] / (channels / groups);
              Dims src(dst);
              src[1] = group * inputs + j;
              bool padded = false;
              bool hit = g.locate(dst, tap, src, padded);
              bool cnt = hit || (!lp && include && padded);
              tm.active[lane] = hit;
              tm.counted[lane] = cnt;
              tm.anyHit |= hit;
              tm.anyCounted |= cnt;
              if (cnt) {
                ++counts[lane];
                ++laneTotals[lane];
              }
              auto off = hit ? flatten(src, g.in) : FailureOr<int64_t>(0);
              if (failed(off))
                return op->emitOpError("invalid window projection");
              tm.offsets.push_back(*off);
            }
            if (tm.anyCounted)
              taps.push_back(std::move(tm));
          }
        }
        auto loadTerm = [&](const TapMeta &tm) -> FailureOr<DeviceValue> {
          if (!tm.anyHit)
            return zero();
          DeviceValue value = widenVal(args[0].read(e.moves, loc, tm.offsets));
          if (lp) {
            DeviceValue base;
            if (wide) {
              auto absVal = dbl->scalar(op, "abs", {value});
              if (failed(absVal))
                return failure();
              base = *absVal;
            } else {
              base = DeviceValue(math::AbsFOp::create(b, loc, value.low));
            }
            value = base;
            for (int64_t n = 1; n < norm; ++n)
              value = mulVal(value, base);
          }
          if (!llvm::all_of(llvm::ArrayRef<bool>(tm.active).take_front(activeLanes), [](bool v) { return v; }))
            value = words.select(choose(tm.active), value, zero());
          return value;
        };
        int32_t maxCount = 0;
        bool uniformSeq = true;
        for (int64_t lane = 0; lane < activeLanes; ++lane)
          maxCount = std::max(maxCount, laneTotals[lane]);
        for (const auto &tm : taps) {
          for (int64_t lane = 1; lane < activeLanes; ++lane) {
            if (tm.active[lane] != tm.active[0] || tm.counted[lane] != tm.counted[0]) {
              uniformSeq = false;
              break;
            }
          }
          if (!uniformSeq)
            break;
        }
        if (uniformSeq) {
          SmallVector<DeviceValue> seq;
          for (const auto &tm : taps) {
            if (!tm.counted[0])
              continue;
            auto term = loadTerm(tm);
            if (failed(term))
              return failure();
            seq.push_back(*term);
          }
          acc = emitPairwiseSum(emitPairwiseSum, seq, zero());
        } else if (maxCount <= 128) {
          DeviceValue r[8];
          DeviceValue tail[7];
          for (int idx = 0; idx < 8; ++idx)
            r[idx] = zero();
          for (int idx = 0; idx < 7; ++idx)
            tail[idx] = zero();
          SmallVector<int32_t> ord(activeLanes, 0);
          bool tailUsed[7] = {false, false, false, false, false, false, false};
          for (const auto &tm : taps) {
            DeviceValue term;
            bool loaded = false;
            for (int bucket = 0; bucket < 8; ++bucket) {
              SmallVector<bool> mask(lanes, false);
              bool any = false, all = true;
              for (int64_t lane = 0; lane < activeLanes; ++lane) {
                int32_t m = laneTotals[lane];
                bool take = tm.active[lane] &&
                            ((m < 8) ? (bucket == 0)
                                     : (ord[lane] < (m & ~7) && (ord[lane] % 8) == bucket));
                mask[lane] = take;
                any |= take;
                all &= take;
              }
              if (!any)
                continue;
              if (!loaded) {
                auto t = loadTerm(tm);
                if (failed(t))
                  return failure();
                term = *t;
                loaded = true;
              }
              r[bucket] = addVal(r[bucket], all ? term : words.select(choose(mask), term, zero()));
            }
            for (int ts = 0; ts < 7; ++ts) {
              SmallVector<bool> mask(lanes, false);
              bool any = false, all = true;
              for (int64_t lane = 0; lane < activeLanes; ++lane) {
                int32_t m = laneTotals[lane];
                int32_t baseIdx = m & ~7;
                bool take = tm.active[lane] && m >= 8 && ord[lane] >= baseIdx && (ord[lane] - baseIdx) == ts;
                mask[lane] = take;
                any |= take;
                all &= take;
                if (m >= 8 && (m & 7) > ts)
                  tailUsed[ts] = true;
              }
              if (!any)
                continue;
              if (!loaded) {
                auto t = loadTerm(tm);
                if (failed(t))
                  return failure();
                term = *t;
                loaded = true;
              }
              tail[ts] = all ? term : words.select(choose(mask), term, tail[ts]);
            }
            for (int64_t lane = 0; lane < activeLanes; ++lane)
              if (tm.counted[lane])
                ++ord[lane];
          }
          acc = addVal(addVal(addVal(r[0], r[1]), addVal(r[2], r[3])),
                       addVal(addVal(r[4], r[5]), addVal(r[6], r[7])));
          for (int ts = 0; ts < 7; ++ts)
            if (tailUsed[ts])
              acc = addVal(acc, tail[ts]);
        } else {
          SmallVector<DeviceValue> cached(taps.size());
          SmallVector<bool> hasCached(taps.size(), false);
          SmallVector<bool> assigned(activeLanes, false);
          for (int64_t rep = 0; rep < activeLanes; ++rep) {
            if (assigned[rep])
              continue;
            SmallVector<bool> gMask(lanes, false);
            for (int64_t lane = rep; lane < activeLanes; ++lane) {
              bool same = true;
              for (const auto &tm : taps) {
                if (tm.active[lane] != tm.active[rep] || tm.counted[lane] != tm.counted[rep]) {
                  same = false;
                  break;
                }
              }
              if (same) {
                gMask[lane] = true;
                assigned[lane] = true;
              }
            }
            SmallVector<DeviceValue> seq;
            for (size_t ti = 0; ti < taps.size(); ++ti) {
              if (!taps[ti].counted[rep])
                continue;
              if (!taps[ti].active[rep]) {
                seq.push_back(zero());
                continue;
              }
              if (!hasCached[ti]) {
                auto t = loadTerm(taps[ti]);
                if (failed(t))
                  return failure();
                cached[ti] = *t;
                hasCached[ti] = true;
              }
              seq.push_back(cached[ti]);
            }
            DeviceValue groupSum = emitPairwiseSum(emitPairwiseSum, seq, zero());
            acc = words.select(choose(gMask), groupSum, acc);
          }
        }
      } else {
        for (int64_t j = 0; j < inputs; ++j) {
          for (int64_t k = 0; k < g.taps; ++k) {
            Dims offsets, filters, locations;
            SmallVector<bool> active(lanes, false), first(lanes, false);
            auto tap = coordinates(k, g.size);
            for (auto [lane, dst] : llvm::enumerate(points)) {
              int64_t group = dst[1] / (channels / groups);
              Dims src(dst);
              src[1] = group * inputs + j;
              bool padded;
              bool hit = g.locate(dst, tap, src, padded);
              active[lane] = hit;
              first[lane] = !counts[lane] && hit;
              if (hit || (!maximum && !conv && include && padded))
                ++counts[lane];
              auto off = hit ? flatten(src, g.in) : FailureOr<int64_t>(0);
              if (failed(off))
                return op->emitOpError("invalid window projection");
              offsets.push_back(*off);
              if (indices) {
                int64_t index = *off;
                if (columnMajor && hit) {
                  index = src[0] * g.in[1] + src[1];
                  for (size_t d = g.in.size(); d-- > 2;)
                    index = index * g.in[d] + src[d];
                }
                locations.push_back(index);
              }
              if (weight) {
                int64_t pair = transpose ? src[1] * w[1] + dst[1] % w[1] : dst[1] * inputs + j;
                filters.push_back(pair * g.taps + k);
              }
            }
            if (!llvm::is_contained(active, true))
              continue;
            DeviceValue value = widenVal(args[0].read(e.moves, loc, offsets));
            bool allActive = llvm::all_of(active, [](bool v) { return v; });
            if (maximum) {
              Value greater;
              if (wide) {
                auto cmp = dbl->scalar(op, "lt", {acc, value});
                if (failed(cmp))
                  return failure();
                greater = cmp->low;
              } else {
                greater = words.less(acc, value, elem.isUnsignedInteger());
              }
              Value advance = select(choose(first), words.constant(1), greater);
              Value takeWord = allActive ? advance : select(choose(active), advance, words.constant(0));
              auto take = words.mask(takeWord);
              acc = words.select(take, value, acc);
              if (indices)
                winner = words.select(take, positions(locations), winner);
              continue;
            }
            DeviceValue filter = weight->read(e.moves, loc, filters);
            if (integral) {
              auto a = arith::SubIOp::create(b, loc, value.low, xZero);
              auto d = arith::SubIOp::create(b, loc, filter.low, wZero);
              value = DeviceValue(arith::MulIOp::create(b, loc, a, d));
            } else {
              value = mulVal(value, widenVal(filter));
            }
            if (!allActive)
              value = words.select(choose(active), value, zero());
            acc = addVal(acc, value);
          }
        }
      }
      if (bias)
        acc = addVal(acc, widenVal(perChannel(bias, channel, zero())));
      if (quantized)
        acc = DeviceValue(rescale(acc.low, channel, elem));
      if (!conv && !maximum && !lp) {
        for (int64_t lane = activeLanes; lane < lanes; ++lane)
          counts[lane] = 1;
        bool allPow2 = llvm::all_of(counts, [](int32_t cnt) { return cnt > 0 && (cnt & (cnt - 1)) == 0; });
        if (allPow2) {
          if (wide) {
            if (llvm::all_equal(counts)) {
              acc = dbl->product(acc, constF64(1.0 / double(counts[0])));
            } else {
              SmallVector<int32_t> loVals(lanes), hiVals(lanes);
              for (int64_t lane = 0; lane < lanes; ++lane) {
                double inv = 1.0 / double(counts[lane]);
                uint64_t bits = 0;
                std::memcpy(&bits, &inv, sizeof(bits));
                loVals[lane] = int32_t(bits);
                hiVals[lane] = int32_t(bits >> 32);
              }
              auto i32Vec = VectorType::get({lanes}, b.getI32Type());
              DeviceValue invVec(
                  arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(loVals))),
                  arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32Vec, ArrayRef<int32_t>(hiVals))));
              acc = dbl->product(acc, invVec);
            }
          } else {
            SmallVector<float> invs;
            invs.reserve(lanes);
            for (int32_t cnt : counts)
              invs.push_back(1.0f / float(cnt));
            Value invVec = arith::ConstantOp::create(b, loc, DenseElementsAttr::get(fp, ArrayRef<float>(invs)));
            acc = DeviceValue(mul(acc.low, invVec));
          }
        } else if (wide) {
          auto denominator = words.convert(op, b.getI32Type(), b.getF64Type(), DeviceValue(literal(counts)));
          if (failed(denominator))
            return failure();
          acc = dbl->product(acc, *denominator, /*divide=*/true);
        } else {
          auto denominator = arith::SIToFPOp::create(b, loc, fp, literal(counts));
          acc = DeviceValue(real.divide(acc.low, denominator));
        }
      } else if (lp && norm > 1) {
        if (wide) {
          auto root = nthRootF64Shared(*dbl, acc);
          if (failed(root))
            return failure();
          acc = *root;
        } else if (norm == 2) {
          acc = DeviceValue(real.sqrt(acc.low));
        } else {
          acc = DeviceValue(nthRootF32Exact(acc.low));
        }
      }
      if (elem.isF16())
        acc = DeviceValue(arith::TruncFOp::create(b, loc, half, acc.low));
      else if (elem.isBF16())
        acc = DeviceValue(real.packBFloat(acc.low));
      output.push_back(acc);
      if (indices)
        winners.push_back(winner);
    }
    llvm::append_range(output, winners);
    return success();
  }
};
} // namespace

LogicalResult DeviceEmitter::window(Operation *op, ArrayRef<DeviceTensor> inputs, ArrayRef<DeviceShape> results,
                                   SmallVectorImpl<DeviceValue> &output) {
  StringRef code = singleStep(op);
  if (results.size() == 1) {
    if (code == "sample_coordinates")
      return grid(op, inputs, results.front(), output);
    if (code == "overlap_add")
      return col2im(op, inputs, results.front(), output);
    if (code == "roi_sample")
      return roiAlign(op, inputs, results.front(), output);
    if (code == "offset_correlate")
      return deformConv(op, inputs, results.front(), output);
  }
  return WindowEmitter(*this, op, inputs).run(results, output);
}
} // namespace tspc::ir
