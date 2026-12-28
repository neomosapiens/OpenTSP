// Direct DFT reference. The last axis encodes the real/imaginary components.
#include "Operators.h"
#include <cmath>
#include <complex>

namespace tspc::reference {
namespace {
const Real turn = 2 * std::acos(Real(-1));

Tensor coefficients(Call call) {
  auto length = int64_t(number(call.inputs.front(), 0));
  bool periodic = call.integer("periodic", 1);
  Tensor out(call.element, {length});
  for (int64_t i = 0; i < length; ++i) {
    Real phase = length == 1 ? 0 : turn * i / (length - !periodic);
    Real value = (1 - std::cos(phase)) / 2;
    if (call.name == "BlackmanWindow")
      value = .42L - .5L * std::cos(phase) + .08L * std::cos(2 * phase);
    if (call.name == "HammingWindow")
      value = (25 - 21 * std::cos(phase)) / 46;
    put(out, i, length == 1 ? 1 : value);
  }
  return out;
}

Tensor mel(Call call) {
  int64_t count = number(call.inputs[0], 0), length = number(call.inputs[1], 0);
  Real rate = number(call.inputs[2], 0), low = number(call.inputs[3], 0), high = number(call.inputs[4], 0);
  if (count <= 0 || length <= 0 || rate <= 0 || low < 0 || low >= high || high > rate / 2)
    throw Error("invalid Mel filter bank");
  int64_t bins = length / 2 + 1;
  Tensor out(call.element, {bins, count});
  Real start = std::log1p(low / 700), step = (std::log1p(high / 700) - start) / (count + 2);
  auto boundary = [&](int64_t i) {
    return int64_t(std::floor((Real(length) + 1) * 700 * std::expm1(start + step * i) / rate));
  };
  for (int64_t i = 0; i < count; ++i) {
    auto a = boundary(i), b = boundary(i + 1), c = boundary(i + 2);
    for (int64_t j = a; j <= c && j < bins; ++j) {
      Real weight = j == b ? 1 : j < b ? Real(j - a) / (b - a) : Real(c - j) / (c - b);
      put(out, j * count + i, weight);
    }
  }
  return out;
}

// Complex transforms use decimation in frequency. Round every butterfly and
// twiddle at the component type. Pair conjugate roots in each odd-sized block.
template <typename T>
std::complex<T> complexBin(llvm::ArrayRef<std::complex<T>> x, int64_t bin, bool inverse) {
  using C = std::complex<T>;
  int64_t n = x.size();
  Real angle = (inverse ? turn : -turn) / n;
  if (n % 2 == 0) {
    std::vector<C> next(n / 2);
    for (int64_t j = 0; j < n / 2; ++j) {
      if (bin % 2 == 0)
        next[j] = x[j] + x[j + n / 2];
      else {
        C root(T(std::cos(j * angle)), T(std::sin(j * angle)));
        next[j] = (x[j] - x[j + n / 2]) * root;
      }
    }
    return complexBin<T>(next, bin / 2, inverse);
  }
  C even = x[0], odd{};
  for (int64_t j = 1; j <= n / 2; ++j) {
    Real phase = angle * j * bin;
    even += (x[j] + x[n - j]) * T(std::cos(phase));
    odd += (x[j] - x[n - j]) * T(std::sin(phase));
  }
  return even + C(-odd.imag(), odd.real());
}

template <typename T>
void complexTransform(const Tensor &x, Tensor &out, int64_t k, bool inverse) {
  auto n = out.shape[k];
  std::vector<std::complex<T>> input(n);
  auto shape = out.shape;
  shape[k] = 1;
  for (int64_t i = 0; i < elements(shape); i += 2) {
    auto p = positions(shape, i);
    for (int64_t j = 0; j < n; ++j) {
      input[j] = {};
      if (j < x.shape[k]) {
        p[k] = j;
        int64_t src = offset(x.shape, p);
        input[j] = {T(number(x, src)), T(number(x, src + 1))};
      }
    }
    for (int64_t bin = 0; bin < n; ++bin) {
      p[k] = bin;
      auto z = complexBin<T>(input, bin, inverse);
      if (inverse) z *= T(1) / T(n);
      int64_t dest = offset(out.shape, p);
      put(out, dest, z.real());
      put(out, dest + 1, z.imag());
    }
  }
}

Tensor fourier(Call call) {
  const auto &x = call.inputs[0];
  bool framed = call.name == "STFT";
  bool inverse = call.integer("inverse"), half = call.integer("onesided", framed);
  auto *window = framed ? call.slot(2) : nullptr;
  auto *pick = framed ? nullptr : call.slot(2);
  auto *extent = call.slot(framed ? 3 : 1);
  if (x.shape.size() < 2 || (x.shape.back() != 1 && x.shape.back() != 2))
    throw Error("invalid DFT components");
  auto k = axis(framed ? -2 : pick ? int64_t(number(*pick, 0)) : call.integer("axis", -2), x.shape.size());
  if (size_t(k + 1) == x.shape.size())
    throw Error("DFT axis is the component axis");
  bool real = inverse && half;
  int64_t input = x.shape[k], length = real ? 2 * (input - 1) : input;
  if (window) length = window->count();
  if (extent) length = number(*extent, 0);
  int64_t hop = framed ? int64_t(number(call.inputs[1], 0)) : 1;
  if (length <= 0 || hop <= 0 || (window && window->count() != length))
    throw Error("invalid DFT length or frame step");
  int64_t bins = half && !inverse ? length / 2 + 1 : length;
  Extents dims(x.shape);
  dims.back() = real ? 1 : 2;
  dims[k] = bins;
  if (framed)
    dims.insert(dims.begin() + k, length > input ? 0 : 1 + (input - length) / hop);
  Tensor out(x.element, dims);
  if (!framed && x.shape.back() == 2 && !half) {
    if (x.element.isF64()) complexTransform<double>(x, out, k, inverse);
    else complexTransform<float>(x, out, k, inverse);
    return out;
  }
  for (int64_t i = 0; i < out.count(); i += dims.back()) {
    auto p = positions(dims, i);
    int64_t start = framed ? p[k] * hop : 0;
    if (framed) p.erase(p.begin() + k);
    int64_t bin = p[k];
    std::complex<Real> sum;
    for (int64_t t = 0; t < length; ++t) {
      bool mirror = real && t > length / 2;
      p[k] = start + (mirror ? length - t : t);
      if (p[k] >= input) continue;
      int64_t pos = offset(x.shape, p);
      Real re = number(x, pos), im = x.shape.back() == 2 ? number(x, pos + 1) : 0;
      if (real && (t == 0 || t == length - t)) im = 0;
      std::complex<Real> sample(re, mirror ? -im : im);
      if (window) {
        Tensor product(x.element, {2});
        put(product, 0, re * number(*window, t));
        put(product, 1, im * number(*window, t));
        sample = {number(product, 0), number(product, 1)};
      }
      Real phase = (inverse ? turn : -turn) * bin * t / length;
      sum += sample * std::complex<Real>(std::cos(phase), std::sin(phase));
    }
    if (inverse) sum /= length;
    put(out, i, sum.real());
    if (!real) put(out, i + 1, sum.imag());
  }
  return out;
}
} // namespace

Results spectrum(Call call) {
  if (call.name == "DFT" || call.name == "STFT") return {fourier(call)};
  if (call.name == "MelWeightMatrix") return {mel(call)};
  return {coefficients(call)};
}
} // namespace tspc::reference
