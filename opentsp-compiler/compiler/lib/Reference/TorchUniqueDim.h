// Independent CPU reference observer for native torch.ops.aten.unique_dim.default.
// Emulates PyTorch 2.13.0 CPU (GCC 13.3 libstdc++ std::sort) without calling std::sort
// on non-strict-weak-order (NaN) comparisons, and supports explicit legacy_rank mode.
#ifndef TSPC_REFERENCE_TORCH_UNIQUE_DIM_H
#define TSPC_REFERENCE_TORCH_UNIQUE_DIM_H

#include "TorchArguments.h"
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace tspc::reference {
namespace unique_dim_detail {

inline bool isFloatType(mlir::Type elem) {
  return mlir::isa<mlir::FloatType>(elem);
}

inline uint64_t readRawUint(const Tensor &x, int64_t i) {
  switch (x.width()) {
  case 1: return x.read<uint8_t>(i);
  case 2: return x.read<uint16_t>(i);
  case 4: return x.read<uint32_t>(i);
  case 8: return x.read<uint64_t>(i);
  default: throw Error("unsupported integer width in torch.unique_dim");
  }
}

inline int64_t readRawSint(const Tensor &x, int64_t i) {
  switch (x.width()) {
  case 1: return x.read<int8_t>(i);
  case 2: return x.read<int16_t>(i);
  case 4: return x.read<int32_t>(i);
  case 8: return x.read<int64_t>(i);
  default: throw Error("unsupported integer width in torch.unique_dim");
  }
}

inline int cmpElem(const Tensor &x, int64_t p, int64_t q, bool isFloat, bool isUnsigned) {
  if (isFloat) {
    Real a = number(x, p), b = number(x, q);
    if (a < b) return -1;
    if (a > b) return 1;
    return 0; // NaN or equal (including -0.0 and +0.0)
  }
  if (isUnsigned) {
    uint64_t a = readRawUint(x, p), b = readRawUint(x, q);
    return a < b ? -1 : (a > b ? 1 : 0);
  }
  int64_t a = readRawSint(x, p), b = readRawSint(x, q);
  return a < b ? -1 : (a > b ? 1 : 0);
}

inline bool rowEqual(const Tensor &x, int64_t r1, int64_t r2, int64_t outer, int64_t n, int64_t inner,
                     bool isFloat, bool isUnsigned) {
  for (int64_t j = 0; j < outer; ++j) {
    for (int64_t i = 0; i < inner; ++i) {
      int64_t p = (j * n + r1) * inner + i;
      int64_t q = (j * n + r2) * inner + i;
      if (isFloat) {
        Real a = number(x, p), b = number(x, q);
        if (!(a == b)) return false; // NaN != anything; -0.0 == +0.0
      } else if (isUnsigned) {
        if (readRawUint(x, p) != readRawUint(x, q)) return false;
      } else {
        if (readRawSint(x, p) != readRawSint(x, q)) return false;
      }
    }
  }
  return true;
}

inline std::vector<int64_t> orderPyTorchCpu(int64_t n, const std::vector<uint8_t> &less) {
  std::vector<int64_t> arr(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) arr[size_t(i)] = i;
  auto comp = [&](int64_t a, int64_t b) { return less[size_t(a) * size_t(n) + size_t(b)] != 0; };

  auto pushHeap = [&](int64_t f, int64_t hole, int64_t top, int64_t val) {
    int64_t parent = (hole - 1) / 2;
    while (hole > top && comp(arr[size_t(f + parent)], val)) {
      arr[size_t(f + hole)] = arr[size_t(f + parent)];
      hole = parent;
      parent = (hole - 1) / 2;
    }
    arr[size_t(f + hole)] = val;
  };
  auto adjustHeap = [&](int64_t f, int64_t hole, int64_t len, int64_t val) {
    int64_t top = hole, sc = hole;
    while (sc < (len - 1) / 2) {
      sc = 2 * (sc + 1);
      if (comp(arr[size_t(f + sc)], arr[size_t(f + sc - 1)])) --sc; // right child wins ties
      arr[size_t(f + hole)] = arr[size_t(f + sc)];
      hole = sc;
    }
    if ((len & 1) == 0 && sc == (len - 2) / 2) {
      sc = 2 * (sc + 1);
      arr[size_t(f + hole)] = arr[size_t(f + sc - 1)];
      hole = sc - 1;
    }
    pushHeap(f, hole, top, val);
  };
  auto heapSort = [&](int64_t f, int64_t l) {
    int64_t len = l - f;
    if (len < 2) return;
    for (int64_t p = (len - 2) / 2; p >= 0; --p) adjustHeap(f, p, len, arr[size_t(f + p)]);
    for (int64_t cur = l; cur - f > 1; --cur) {
      int64_t val = arr[size_t(cur - 1)];
      arr[size_t(cur - 1)] = arr[size_t(f)];
      adjustHeap(f, 0, cur - f - 1, val);
    }
  };
  auto moveMedianToFirst = [&](int64_t r, int64_t a, int64_t b, int64_t c) {
    if (comp(arr[size_t(a)], arr[size_t(b)])) {
      if (comp(arr[size_t(b)], arr[size_t(c)])) std::swap(arr[size_t(r)], arr[size_t(b)]);
      else if (comp(arr[size_t(a)], arr[size_t(c)])) std::swap(arr[size_t(r)], arr[size_t(c)]);
      else std::swap(arr[size_t(r)], arr[size_t(a)]);
    } else if (comp(arr[size_t(a)], arr[size_t(c)])) {
      std::swap(arr[size_t(r)], arr[size_t(a)]);
    } else if (comp(arr[size_t(b)], arr[size_t(c)])) {
      std::swap(arr[size_t(r)], arr[size_t(c)]);
    } else {
      std::swap(arr[size_t(r)], arr[size_t(b)]);
    }
  };
  auto partition = [&](int64_t f, int64_t l, int64_t p) {
    for (;;) {
      while (comp(arr[size_t(f)], arr[size_t(p)])) ++f;
      --l;
      while (comp(arr[size_t(p)], arr[size_t(l)])) --l;
      if (!(f < l)) return f;
      std::swap(arr[size_t(f)], arr[size_t(l)]);
      ++f;
    }
  };
  std::function<void(int64_t, int64_t, int64_t)> introsort = [&](int64_t f, int64_t l, int64_t d) {
    while (l - f > 16) {
      if (d == 0) {
        heapSort(f, l);
        return;
      }
      --d;
      moveMedianToFirst(f, f + 1, f + (l - f) / 2, l - 1);
      int64_t cut = partition(f + 1, l, f);
      introsort(cut, l, d);
      l = cut;
    }
  };
  auto unguardedLinearInsert = [&](int64_t last) {
    int64_t val = arr[size_t(last)], nxt = last - 1;
    while (nxt >= 0 && comp(val, arr[size_t(nxt)])) {
      arr[size_t(last)] = arr[size_t(nxt)];
      last = nxt;
      --nxt;
    }
    arr[size_t(last)] = val;
  };
  int64_t depthLimit = 0;
  for (int64_t t = n; t > 1; t >>= 1) depthLimit += 2;
  introsort(0, n, depthLimit);
  int64_t initLim = std::min<int64_t>(n, 16);
  for (int64_t i = 1; i < initLim; ++i) {
    if (comp(arr[size_t(i)], arr[0])) {
      int64_t val = arr[size_t(i)];
      for (int64_t k = i; k > 0; --k) arr[size_t(k)] = arr[size_t(k - 1)];
      arr[0] = val;
    } else {
      unguardedLinearInsert(i);
    }
  }
  for (int64_t i = 16; i < n; ++i) unguardedLinearInsert(i);
  return arr;
}

inline std::vector<int64_t> orderLegacyRank(int64_t n, const std::vector<uint8_t> &less) {
  std::vector<int64_t> lower(static_cast<size_t>(n), 0);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j < n; ++j)
      if (less[size_t(i) * size_t(n) + size_t(j)]) ++lower[size_t(j)];
  std::vector<int64_t> order(static_cast<size_t>(n), 0);
  for (int64_t i = 0; i < n; ++i) {
    int64_t place = 0;
    for (int64_t j = 0; j < n; ++j)
      if (lower[size_t(j)] < lower[size_t(i)] || (lower[size_t(j)] == lower[size_t(i)] && j < i))
        ++place;
    order[size_t(place)] = i;
  }
  return order;
}

} // namespace unique_dim_detail

inline Results evalTorchUniqueDim(mlir::Operation *op, TorchArguments bound) {
  auto self = bound.operand(0, getElementTypeOrSelf(op->getResult(0).getType()));
  if (self.shape.empty() || self.element.isInteger(1))
    throw Error("unsupported torch.unique_dim input");
  int64_t d = axis(bound.integer(1), self.shape.size());
  int64_t n = self.shape[size_t(d)];
  int64_t outer = elements(Dims(self.shape).take_front(d));
  int64_t inner = elements(Dims(self.shape).drop_front(d + 1));
  if (!n || !outer || !inner)
    throw Error("torch.unique_dim requires nonempty static extent");

  auto orderAttr = op->getAttrOfType<mlir::StringAttr>("tsp_source.unique_dim_order");
  if (!orderAttr)
    if (auto prog = op->getAttrOfType<mlir::DictionaryAttr>("program"))
      orderAttr = prog.getAs<mlir::StringAttr>("unique_dim_order");
  bool legacyRank = orderAttr && orderAttr.getValue() == "legacy_rank";

  bool isFloat = unique_dim_detail::isFloatType(self.element);
  bool isUnsigned = self.element.isUnsignedInteger();
  std::vector<uint8_t> less(size_t(n) * size_t(n), 0);
  for (int64_t r1 = 0; r1 < n; ++r1) {
    for (int64_t r2 = 0; r2 < n; ++r2) {
      if (r1 == r2) continue;
      for (int64_t j = 0; j < outer; ++j) {
        int decided = 0;
        for (int64_t i = 0; i < inner; ++i) {
          int c = unique_dim_detail::cmpElem(self, (j * n + r1) * inner + i, (j * n + r2) * inner + i,
                                             isFloat, isUnsigned);
          if (c != 0) {
            decided = c;
            break;
          }
        }
        if (decided != 0) {
          less[size_t(r1) * size_t(n) + size_t(r2)] = (decided < 0) ? 1 : 0;
          break;
        }
      }
    }
  }

  std::vector<int64_t> order = legacyRank ? unique_dim_detail::orderLegacyRank(n, less)
                                          : unique_dim_detail::orderPyTorchCpu(n, less);
  std::vector<int64_t> keep, inverse(static_cast<size_t>(n), 0), counts;
  for (int64_t pos = 0; pos < n; ++pos) {
    int64_t cur = order[size_t(pos)];
    bool startNew = (pos == 0) || !unique_dim_detail::rowEqual(self, cur, order[size_t(pos - 1)],
                                                               outer, n, inner, isFloat, isUnsigned);
    if (startNew) {
      keep.push_back(cur);
      counts.push_back(0);
    }
    int64_t grp = int64_t(keep.size()) - 1;
    inverse[size_t(cur)] = grp;
    ++counts[size_t(grp)];
  }

  auto outShape = self.shape;
  outShape[size_t(d)] = int64_t(keep.size());
  Tensor values(self.element, outShape);
  for (size_t k = 0; k < keep.size(); ++k)
    for (int64_t j = 0; j < outer; ++j)
      values.copyFrom((j * outShape[size_t(d)] + int64_t(k)) * inner, self,
                      (j * n + keep[k]) * inner, inner);

  auto i64Ty = mlir::IntegerType::get(self.element.getContext(), 64);
  auto asked = [&](unsigned idx) {
    auto rt = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(idx).getType());
    return !rt || !rt.hasStaticShape() || rt.getNumElements() != 0;
  };
  Tensor invT(i64Ty, asked(1) ? Extents{n} : Extents{0});
  if (asked(1))
    for (int64_t i = 0; i < n; ++i) invT.write<int64_t>(i, inverse[size_t(i)]);
  Tensor cntT(i64Ty, asked(2) ? Extents{int64_t(keep.size())} : Extents{0});
  if (asked(2))
    for (size_t k = 0; k < keep.size(); ++k) cntT.write<int64_t>(int64_t(k), counts[k]);
  return {values, invT, cntT};
}

} // namespace tspc::reference
#endif
