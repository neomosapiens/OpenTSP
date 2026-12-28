#include "Geometry.h"
#include "llvm/ADT/APInt.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

using namespace mlir;
namespace tspc::reference {

namespace {
template <typename T>
T pairwiseSum(ArrayRef<T> vals) {
  size_t n = vals.size();
  if (n == 0)
    return T(0.0);
  if (n < 8) {
    T acc = T(0.0);
    for (T v : vals)
      acc = static_cast<T>(acc + v);
    return acc;
  }
  if (n <= 128) {
    T r[8];
    for (int k = 0; k < 8; ++k)
      r[k] = static_cast<T>(T(0.0) + vals[k]);
    size_t i = 8;
    for (; i + 7 < n; i += 8)
      for (int k = 0; k < 8; ++k)
        r[k] = static_cast<T>(r[k] + vals[i + k]);
    T s = static_cast<T>(
        static_cast<T>(static_cast<T>(r[0] + r[1]) + static_cast<T>(r[2] + r[3])) +
        static_cast<T>(static_cast<T>(r[4] + r[5]) + static_cast<T>(r[6] + r[7])));
    for (; i < n; ++i)
      s = static_cast<T>(s + vals[i]);
    return s;
  }
  size_t mid = (n / 2) - ((n / 2) % 8);
  return static_cast<T>(pairwiseSum(vals.take_front(mid)) + pairwiseSum(vals.drop_front(mid)));
}

// Independent exact correctly-rounded binary64 p-th root oracle using llvm::APInt
// exact integer comparison of M^p * 2^(p*e_M) against A * 2^e_A with ties-to-even.
llvm::APInt apPowExact(const llvm::APInt &base, uint64_t exp) {
  unsigned bw = base.getActiveBits();
  unsigned targetBits = std::max<unsigned>(64u, unsigned(uint64_t(bw) * exp + 8u));
  llvm::APInt result(targetBits, 1);
  llvm::APInt cur = base.zext(targetBits);
  uint64_t k = exp;
  while (k > 0) {
    if (k & 1)
      result *= cur;
    k >>= 1;
    if (k > 0)
      cur *= cur;
  }
  return result;
}

int cmpExactPow(const llvm::APInt &ym, int64_t ye, const llvm::APInt &aM, int64_t aE, uint64_t p) {
  llvm::APInt lhs = apPowExact(ym, p);
  int64_t lhsTop = int64_t(lhs.getActiveBits()) - 1 + int64_t(p) * ye;
  int64_t rhsTop = int64_t(aM.getActiveBits()) - 1 + aE;
  if (lhsTop != rhsTop)
    return lhsTop < rhsTop ? -1 : 1;
  int64_t diff = int64_t(p) * ye - aE;
  unsigned needBits = std::max<unsigned>(lhs.getBitWidth(), aM.getBitWidth()) +
                      unsigned(diff >= 0 ? diff : -diff) + 8u;
  llvm::APInt l = lhs.zext(needBits);
  llvm::APInt r = aM.zext(needBits);
  if (diff >= 0)
    l <<= unsigned(diff);
  else
    r <<= unsigned(-diff);
  if (l.ult(r))
    return -1;
  if (l.ugt(r))
    return 1;
  return 0;
}

void decomposeF64Exact(double v, llvm::APInt &mant, int64_t &exp) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  int64_t biased = int64_t((bits >> 52) & 0x7ff);
  uint64_t sig = bits & ((UINT64_C(1) << 52) - 1);
  if (biased == 0) {
    mant = llvm::APInt(64, sig);
    exp = -1074;
  } else {
    mant = llvm::APInt(64, (UINT64_C(1) << 52) | sig);
    exp = biased - 1023 - 52;
  }
}

double nthRootF64(double acc, int64_t norm) {
  if (norm <= 1 || std::isnan(acc) || acc == 0.0 || !std::isfinite(acc)) {
    if (acc < 0.0 && (norm % 2 == 0) && norm >= 2 && std::isinf(acc))
      return std::numeric_limits<double>::quiet_NaN();
    return acc;
  }
  if (norm == 2)
    return std::sqrt(acc);
  bool neg = acc < 0.0;
  if (neg && (norm % 2 == 0))
    return std::numeric_limits<double>::quiet_NaN();
  double ax = neg ? -acc : acc;
  uint64_t p = uint64_t(norm);
  llvm::APInt aM;
  int64_t aE = 0;
  decomposeF64Exact(ax, aM, aE);

  double y = (norm == 3) ? std::cbrt(ax) : std::pow(ax, 1.0 / double(norm));
  if (!std::isfinite(y) || y == 0.0) {
    int64_t rawTop = int64_t(aM.getActiveBits()) - 1 + aE;
    int64_t q = rawTop / norm;
    int64_t r = rawTop - q * norm;
    if (r < 0) {
      r += norm;
      --q;
    }
    double mNorm = std::ldexp(double(aM.getZExtValue()), int(aE - rawTop));
    y = std::ldexp(std::exp((std::log(mNorm) + double(r) * std::log(2.0)) / double(norm)), int(q));
  }
  const double inf = std::numeric_limits<double>::infinity();
  auto cmpY = [&](double cand) {
    if (cand <= 0.0)
      return -1;
    llvm::APInt ym;
    int64_t ye = 0;
    decomposeF64Exact(cand, ym, ye);
    return cmpExactPow(ym, ye, aM, aE, p);
  };
  while (cmpY(y) > 0) {
    double prev = std::nextafter(y, 0.0);
    if (prev == 0.0)
      break;
    y = prev;
  }
  while (cmpY(std::nextafter(y, inf)) <= 0)
    y = std::nextafter(y, inf);

  double lo = y;
  double hi = std::nextafter(lo, inf);
  llvm::APInt lm, hm;
  int64_t le = 0, he = 0;
  decomposeF64Exact(lo, lm, le);
  decomposeF64Exact(hi, hm, he);
  int64_t me = std::min(le, he);
  llvm::APInt mm = (lm.zext(64) << unsigned(le - me)) + (hm.zext(64) << unsigned(he - me));
  int c = cmpExactPow(mm, me - 1, aM, aE, p);
  double ans = (c < 0) ? hi : (c > 0) ? lo : ((lm.getZExtValue() & 1) == 0 ? lo : hi);
  return neg ? -ans : ans;
}

void decomposeF32Exact(float v, llvm::APInt &mant, int64_t &exp) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  int64_t biased = int64_t((bits >> 23) & 0xff);
  uint32_t sig = bits & 0x7fffffu;
  if (biased == 0) {
    mant = llvm::APInt(32, sig);
    exp = -149;
  } else {
    mant = llvm::APInt(32, (UINT32_C(1) << 23) | sig);
    exp = biased - 127 - 23;
  }
}

float nthRootF32(float acc, int64_t norm) {
  if (norm <= 1 || std::isnan(acc) || acc == 0.0f || !std::isfinite(acc)) {
    if (acc < 0.0f && (norm % 2 == 0) && norm >= 2 && std::isinf(acc))
      return std::numeric_limits<float>::quiet_NaN();
    return acc;
  }
  if (norm == 2)
    return std::sqrt(acc);
  bool neg = acc < 0.0f;
  if (neg && (norm % 2 == 0))
    return std::numeric_limits<float>::quiet_NaN();
  float ax = neg ? -acc : acc;
  uint64_t p = uint64_t(norm);
  llvm::APInt aM;
  int64_t aE = 0;
  decomposeF32Exact(ax, aM, aE);

  int64_t rawTop = int64_t(aM.getActiveBits()) - 1 + aE;
  int64_t q = rawTop / norm;
  int64_t r = rawTop - q * norm;
  if (r < 0) {
    r += norm;
    --q;
  }
  double mNorm = std::ldexp(double(aM.getZExtValue()), int(aE - rawTop));
  float y = static_cast<float>(
      std::ldexp(std::exp((std::log(mNorm) + double(r) * std::log(2.0)) / double(norm)), int(q)));
  uint32_t yBits = 0;
  if (!std::isfinite(y) || y == 0.0f) {
    yBits = 0x3f800000u + uint32_t(q << 23);
  } else {
    std::memcpy(&yBits, &y, sizeof(yBits));
  }
  auto bitsToF32 = [](uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
  };
  auto cmpY = [&](uint32_t candBits) {
    if (candBits == 0u)
      return -1;
    llvm::APInt ym;
    int64_t ye = 0;
    decomposeF32Exact(bitsToF32(candBits), ym, ye);
    return cmpExactPow(ym, ye, aM, aE, p);
  };
  while (yBits > 0u && cmpY(yBits) > 0)
    --yBits;
  while (yBits < 0x7f7fffffu && cmpY(yBits + 1u) <= 0)
    ++yBits;

  uint32_t loBits = yBits;
  uint32_t hiBits = loBits < 0x7f7fffffu ? loBits + 1u : 0x7f800000u;
  llvm::APInt lm, hm;
  int64_t le = 0, he = 0;
  decomposeF32Exact(bitsToF32(loBits), lm, le);
  decomposeF32Exact(bitsToF32(hiBits), hm, he);
  int64_t me = std::min(le, he);
  llvm::APInt mm = (lm.zext(64) << unsigned(le - me)) + (hm.zext(64) << unsigned(he - me));
  int c = cmpExactPow(mm, me - 1, aM, aE, p);
  uint32_t ansBits = (c < 0) ? hiBits : (c > 0) ? loBits : ((lm.getZExtValue() & 1) == 0 ? loBits : hiBits);
  if (neg)
    ansBits |= 0x80000000u;
  return bitsToF32(ansBits);
}

// ROI coordinates are inclusive. Quantize the scaled endpoints before
// subdividing. Intersect each bin separately with the actual input.
Tensor roiMax(Call call) {
  auto &x = call.inputs.front();
  auto &regions = call.inputs[1];
  auto bins = call.array("pooled_shape");
  auto scale = call.scalar("spatial_scale", 1);
  if (x.shape.size() != 4 || regions.shape.size() != 2 || regions.shape[1] != 5 ||
      bins.size() != 2 || bins[0] <= 0 || bins[1] <= 0)
    throw Error("invalid ROI pooling shape");
  Tensor output(call.element, {regions.shape[0], x.shape[1], bins[0], bins[1]});
  for (int64_t r = 0; r < regions.shape[0]; ++r) {
    Real batch = number(regions, r * 5);
    if (!(batch >= 0 && batch < x.shape[0]) || std::trunc(batch) != batch)
      throw Error("invalid ROI batch");
    auto bounds = [&](int axis, int64_t part) {
      auto coord = [&](int i) {
        Real point = std::round(number(regions, 5 * r + i) * scale);
        if (!std::isfinite(point)) throw Error("nonfinite ROI coordinate");
        return point;
      };
      auto start = coord(2 - axis);
      auto width = std::max<Real>(coord(4 - axis) - start + 1, 1);
      auto clamp = [&](Real offset) {
        return int64_t(std::clamp(start + offset, Real(0), Real(x.shape[2 + axis])));
      };
      return std::pair{clamp(std::floor(width * part / bins[axis])),
                       clamp(std::ceil(width * (part + 1) / bins[axis]))};
    };
    for (int64_t c = 0; c < x.shape[1]; ++c)
      for (int64_t y = 0; y < bins[0]; ++y) {
        auto [top, bottom] = bounds(0, y);
        for (int64_t j = 0; j < bins[1]; ++j) {
          auto [left, right] = bounds(1, j);
          int64_t winner = -1;
          for (int64_t h = top; h < bottom; ++h)
            for (int64_t w = left; w < right; ++w) {
              auto k = offset(x.shape, {int64_t(batch), c, h, w});
              if (winner < 0 || number(x, k) > number(x, winner)) winner = k;
            }
          if (winner >= 0)
            output.copyFrom(offset(output.shape, {r, c, y, j}), x, winner, 1);
        }
      }
  }
  return output;
}
} // namespace

Results window(Call call) {
  if (call.name == "MaxRoiPool") return {roiMax(call)};
  const Tensor &x = call.inputs[0];
  bool quantized = call.name == "QLinearConv", integer = call.name == "ConvInteger";
  bool conv = call.name == "Conv" || call.name == "ConvTranspose" || quantized || integer;
  bool max = call.name == "MaxPool" || call.name == "GlobalMaxPool";
  bool lp = call.name == "LpPool" || call.name == "GlobalLpPool";
  auto norm = lp ? call.integer("p", 2) : 1;
  if (!conv && !max && !lp && call.name != "AveragePool" && call.name != "GlobalAveragePool")
    throw Error("unhandled window operation");
  auto *weight = conv ? call.slot(quantized ? 3 : 1) : nullptr;
  auto bias = conv && !integer ? call.slot(quantized ? 8 : 2) : nullptr;
  auto value = [&](size_t slot, int64_t i = 0) -> Real {
    auto t = call.slot(slot);
    return t ? number(*t, t->count() == 1 ? 0 : i) : 0;
  };
  if (x.shape.size() < 3 || (weight && weight->shape.size() != x.shape.size()))
    throw Error("invalid window input rank");
  Geometry g(call, Dims(x.shape).drop_front(2), weight ? Dims(weight->shape).drop_front(2) : Dims{});
  auto groups = conv ? call.integer("group", 1) : x.shape[1];
  if (groups <= 0 || x.shape[1] % groups)
    throw Error("invalid group count");
  int64_t inputs = x.shape[1] / groups;
  int64_t channels = conv ? g.transpose ? dimension(__int128(weight->shape[1]) * groups) : weight->shape[0]
                          : x.shape[1];
  if (channels % groups || (conv && (g.transpose ? weight->shape[0] != x.shape[1] : weight->shape[1] != inputs)))
    throw Error("invalid filter channels");
  Extents shape{x.shape[0], channels};
  llvm::append_range(shape, g.output);
  Results results{Tensor(call.element, shape)};
  if (max && call.op.getNumResults() == 2)
    results.emplace_back(getElementTypeOrSelf(call.op.getResult(1)), shape);
  auto &out = results[0];
  int64_t volume = elements(g.kernel);
  bool include = call.integer("count_include_pad");
  bool f64 = out.element.isF64();
  bool f32Like = out.element.isF32() || out.element.isF16() || out.element.isBF16();
  bool floatPool = !conv && !max && (f64 || f32Like);
  for (int64_t i = 0; i < out.count(); ++i) {
    auto p = positions(shape, i), q = p;
    auto group = p[1] / (channels / groups);
    Real acc = max ? -std::numeric_limits<Real>::infinity() : 0;
    float accF32 = 0.0f;
    double accF64 = 0.0;
    SmallVector<float, 64> poolF32;
    SmallVector<double, 64> poolF64;
    auto xzero = quantized || integer ? value(2) : Real(0);
    auto wzero = quantized || integer ? value(quantized ? 5 : 3, p[1]) : Real(0);
    int64_t index = -1, count = 0;
    for (int64_t j = 0; j < inputs; ++j) {
      q[1] = j + group * inputs;
      for (int64_t k = 0; k < volume; ++k) {
        auto kernel = positions(g.kernel, k);
        if (!g.locate(p, kernel, x.shape, q)) {
          if (include && !conv) {
            bool padded = true;
            for (auto [d, v] : llvm::enumerate(kernel))
              padded &= __int128(p[d + 2]) * g.stride[d] + __int128(v) * g.dilation[d] <
                        __int128(x.shape[d + 2]) + g.pads[d] + g.pads[d + g.kernel.size()];
            if (padded) {
              ++count;
              if (floatPool && !lp) {
                if (f64)
                  poolF64.push_back(0.0);
                else
                  poolF32.push_back(0.0f);
              }
            }
          }
          continue;
        }
        int64_t at = offset(x.shape, q);
        Real v = number(x, at);
        ++count;
        if (conv) {
          auto pair = g.transpose ? q[1] * weight->shape[1] + p[1] % weight->shape[1] : p[1] * inputs + j;
          Real wVal = number(*weight, pair * volume + k);
          if (f64) {
            accF64 = accF64 + double(v) * double(wVal);
          } else if (f32Like) {
            float prod = static_cast<float>(v) * static_cast<float>(wVal);
            accF32 = accF32 + prod;
          } else {
            Real term = (quantized || integer) ? (v - xzero) * (wVal - wzero) : v * wVal;
            acc += term;
          }
        } else if (!max) {
          if (lp) {
            if (f64) {
              double base = std::fabs(double(v));
              double term = base;
              for (int64_t n = 1; n < norm; ++n)
                term *= base;
              poolF64.push_back(term);
            } else if (f32Like) {
              float base = std::fabs(static_cast<float>(v));
              float term = base;
              for (int64_t n = 1; n < norm; ++n)
                term *= base;
              poolF32.push_back(term);
            } else {
              acc += std::pow(std::abs(v), norm);
            }
          } else if (f64) {
            poolF64.push_back(double(v));
          } else if (f32Like) {
            poolF32.push_back(static_cast<float>(v));
          } else {
            acc += v;
          }
        } else if (index < 0 || v > acc) {
          acc = v;
          index = at;
          if (call.integer("storage_order")) {
            index = q[0] * x.shape[1] + q[1];
            for (size_t d = q.size(); d-- > 2;)
              index = index * x.shape[d] + q[d];
          }
        }
      }
    }
    if (conv && f64) {
      if (bias)
        accF64 = accF64 + double(number(*bias, p[1]));
      acc = accF64;
    } else if (conv && f32Like) {
      if (bias)
        accF32 = accF32 + static_cast<float>(number(*bias, p[1]));
      acc = accF32;
    } else if (floatPool) {
      if (f64) {
        double sum = pairwiseSum<double>(poolF64);
        acc = lp ? nthRootF64(sum, norm) : (sum / double(count));
      } else {
        float sum = pairwiseSum<float>(poolF32);
        acc = lp ? (norm <= 1 ? sum : nthRootF32(sum, norm)) : (sum / float(count));
      }
    } else {
      if (bias)
        acc += number(*bias, p[1]);
      if (lp)
        acc = std::pow(double(acc), 1.0 / double(norm));
      else if (!conv && !max)
        acc = acc / count;
    }
    if (quantized) {
      auto code = std::nearbyint(acc * value(1) * value(4, p[1]) / value(6)) + value(7);
      Real low = cast<IntegerType>(out.element).isUnsigned() ? 0 : -128;
      acc = std::clamp(code, low, low + 255);
    }
    put(out, i, acc);
    if (results.size() == 2)
      results[1].write<int64_t>(i, index);
  }
  return results;
}
} // namespace tspc::reference
