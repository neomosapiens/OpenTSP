// Independent CPU reference observer for native torch.ops.aten.group_norm / native_group_norm (float64).
// Matches PyTorch 2.13.0+cu130 CPU RowwiseMoments (AVX2 Vec<double> width 4, chunk 16, cascading Welford
// with FMA) and fused affine ordering without imposing PyTorch's order on ONNX GroupNormalization.
#ifndef TSPC_REFERENCE_TORCH_GROUP_NORM_H
#define TSPC_REFERENCE_TORCH_GROUP_NORM_H

#include "TorchArguments.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace tspc::reference {
namespace group_norm_detail {

inline void addMomentsScalar(int64_t m0Add, double m1Add, double m2Add,
                             int64_t &m0, double &m1, double &m2) {
  int64_t n = m0 + m0Add;
  double c = n == 0 ? 0.0 : double(m0Add) / double(n);
  double delta = m1Add - m1;
  m1 = std::fma(c, delta, m1);
  m2 += std::fma(delta * delta * c, double(m0), m2Add);
  m0 = n;
}

inline void addMomentsVec4(int64_t m0Add,
                           const std::array<double, 4> &m1Add,
                           const std::array<double, 4> &m2Add,
                           int64_t &m0,
                           std::array<double, 4> &m1,
                           std::array<double, 4> &m2) {
  int64_t n = m0 + m0Add;
  double c = n == 0 ? 0.0 : double(m0Add) / double(n);
  for (int k = 0; k < 4; ++k) {
    double delta = m1Add[k] - m1[k];
    double m2Tmp = m2[k] + m2Add[k];
    double cDelta = c * delta;
    double m0Delta = delta * double(m0);
    m1[k] = m1[k] + cDelta;
    m2[k] = std::fma(m0Delta, cDelta, m2Tmp);
  }
  m0 = n;
}

inline std::pair<double, double> rowwiseMomentsF64(const std::vector<double> &vals) {
  constexpr int64_t kVec = 4;
  constexpr int64_t kChunk = 16;
  const int64_t N = static_cast<int64_t>(vals.size());
  const int64_t n = N / kVec;
  const int64_t m = (n + kChunk - 1) / kChunk;
  int64_t depth = 0;
  for (int64_t t = 1; t < m; t <<= 1)
    ++depth;
  const int64_t stkLen = depth > 0 ? depth : 1;
  std::vector<int64_t> m0Stk(static_cast<size_t>(stkLen), 0);
  std::vector<std::array<double, 4>> m1Stk(static_cast<size_t>(stkLen), {0.0, 0.0, 0.0, 0.0});
  std::vector<std::array<double, 4>> m2Stk(static_cast<size_t>(stkLen), {0.0, 0.0, 0.0, 0.0});
  std::array<double, kChunk> cVecs{};
  for (int64_t j = 0; j < kChunk; ++j)
    cVecs[static_cast<size_t>(j)] = 1.0 / double(j + 1);

  for (int64_t i = 0; i < m; ++i) {
    int64_t base = i * kChunk * kVec;
    int64_t m0c = std::min<int64_t>(kChunk, n - i * kChunk);
    std::array<double, 4> m1v{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> m2v{0.0, 0.0, 0.0, 0.0};
    for (int64_t j = 0; j < m0c; ++j) {
      double cv = cVecs[static_cast<size_t>(j)];
      for (int k = 0; k < 4; ++k) {
        double xv = vals[static_cast<size_t>(base + j * kVec + k)];
        double dv = xv - m1v[k];
        m1v[k] = std::fma(cv, dv, m1v[k]);
        m2v[k] = std::fma(dv, xv - m1v[k], m2v[k]);
      }
    }
    addMomentsVec4(m0c, m1v, m2v, m0Stk[0], m1Stk[0], m2Stk[0]);
    int64_t mask = i + 1;
    for (int64_t j = 1; j < depth && (mask & 1) == 0; ++j) {
      addMomentsVec4(m0Stk[j - 1], m1Stk[j - 1], m2Stk[j - 1], m0Stk[j], m1Stk[j], m2Stk[j]);
      m0Stk[j - 1] = 0;
      m1Stk[j - 1] = {0.0, 0.0, 0.0, 0.0};
      m2Stk[j - 1] = {0.0, 0.0, 0.0, 0.0};
      mask >>= 1;
    }
  }
  for (int64_t i = 1; i < depth; ++i)
    addMomentsVec4(m0Stk[i], m1Stk[i], m2Stk[i], m0Stk[0], m1Stk[0], m2Stk[0]);

  int64_t m0 = 0;
  double m1 = 0.0, m2 = 0.0;
  for (int64_t i = n * kVec; i < N; ++i) {
    double x = vals[static_cast<size_t>(i)];
    double d = x - m1;
    ++m0;
    m1 += d / double(m0);
    m2 += d * (x - m1);
  }
  for (int k = 0; k < 4; ++k)
    addMomentsScalar(n, m1Stk[0][k], m2Stk[0][k], m0, m1, m2);
  return {m1, m2 / double(N)};
}

inline int64_t findArg(const TorchArguments &bound, llvm::StringRef key, size_t fallbackIdx) {
  for (size_t i = 0; i < bound.bindings.size(); ++i) {
    auto d = bound.field(i);
    if (d)
      if (auto n = d.getAs<mlir::StringAttr>("name"))
        if (n.getValue() == key)
          return static_cast<int64_t>(i);
  }
  return fallbackIdx < bound.bindings.size() ? static_cast<int64_t>(fallbackIdx) : -1;
}

} // namespace group_norm_detail

inline Results evalTorchGroupNorm(mlir::Operation *call, const TorchArguments &bound, bool native) {
  using namespace group_norm_detail;
  int64_t inputIdx = findArg(bound, "input", 0);
  int64_t weightIdx = findArg(bound, "weight", native ? 1 : 2);
  int64_t biasIdx = findArg(bound, "bias", native ? 2 : 3);
  int64_t groupsIdx = findArg(bound, native ? "group" : "num_groups", native ? 6 : 1);
  int64_t epsIdx = findArg(bound, "eps", native ? 7 : 4);

  auto xs = bound.operands(static_cast<size_t>(inputIdx));
  if (xs.size() != 1)
    throw Error("group_norm requires one input tensor");
  const Tensor &x = xs.front();
  if (x.shape.size() < 2)
    throw Error("group_norm requires rank >= 2");
  int64_t N = x.shape[0];
  int64_t C = x.shape[1];
  int64_t HxW = 1;
  for (size_t d = 2; d < x.shape.size(); ++d) {
    int64_t ext = x.shape[d];
    if (ext < 0)
      throw Error("group_norm negative spatial extent");
    if (ext == 0 || HxW == 0) {
      HxW = 0;
    } else if (ext > std::numeric_limits<int64_t>::max() / HxW) {
      throw Error("group_norm spatial extent product overflows int64");
    } else {
      HxW *= ext;
    }
  }
  int64_t groups = groupsIdx >= 0 ? bound.integer(static_cast<size_t>(groupsIdx), 1) : 1;
  double eps = epsIdx >= 0 ? double(bound.scalar(static_cast<size_t>(epsIdx), 1e-5)) : 1e-5;
  if (groups <= 0 || C % groups != 0)
    throw Error("group_norm channels must be divisible by num_groups");
  int64_t D = C / groups;
  if (D > 0 && HxW > std::numeric_limits<int64_t>::max() / D)
    throw Error("group_norm group element count overflows int64");
  int64_t G = D * HxW;

  Args wArgs = weightIdx >= 0 ? bound.operands(static_cast<size_t>(weightIdx)) : Args();
  Args bArgs = biasIdx >= 0 ? bound.operands(static_cast<size_t>(biasIdx)) : Args();
  bool hasW = wArgs.size() == 1;
  bool hasB = bArgs.size() == 1;
  bool affine = hasW || hasB;

  auto elem = mlir::getElementTypeOrSelf(call->getResult(0).getType());
  Tensor y(elem, x.shape);
  Tensor mean(elem, {N, groups});
  Tensor rstd(elem, {N, groups});

  for (int64_t ni = 0; ni < N; ++ni) {
    for (int64_t g = 0; g < groups; ++g) {
      std::vector<double> vals(static_cast<size_t>(G));
      int64_t baseOff = (ni * C + g * D) * HxW;
      for (int64_t i = 0; i < G; ++i)
        vals[static_cast<size_t>(i)] = double(number(x, baseOff + i));
      auto [m, var] = G ? rowwiseMomentsF64(vals)
                        : std::pair<double, double>{0.0, std::numeric_limits<double>::quiet_NaN()};
      double r = 1.0 / std::sqrt(var + eps);
      put(mean, ni * groups + g, m);
      put(rstd, ni * groups + g, r);
      for (int64_t dc = 0; dc < D; ++dc) {
        int64_t c = g * D + dc;
        double wv = hasW ? double(number(wArgs.front(), c)) : 1.0;
        double bv = hasB ? double(number(bArgs.front(), c)) : 0.0;
        double s = affine ? (r * wv) : r;
        double sh = affine ? std::fma(-m, s, bv) : 0.0;
        for (int64_t hw = 0; hw < HxW; ++hw) {
          int64_t idx = baseOff + dc * HxW + hw;
          double xv = vals[static_cast<size_t>(dc * HxW + hw)];
          put(y, idx, affine ? std::fma(s, xv, sh) : ((xv - m) * r));
        }
      }
    }
  }
  if (native)
    return Results{y, mean, rstd};
  return Results{y};
}

} // namespace tspc::reference
#endif
