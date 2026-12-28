// Interpret the public request directly. Physical rank IDs only label
// positions. Transport preserves the bytes and never performs arithmetic.
#include "Reference.h"
#include "llvm/ADT/APFloat.h"
#include <algorithm>
#include <limits>

using namespace mlir;
namespace tspc::reference {
namespace {
template <typename UInt>
void reduceLane(const Tensor &a, const Tensor &b, Tensor &out, int64_t i, bool add) {
  auto read = [&](const Tensor &t) {
    return llvm::APFloat(cast<FloatType>(t.element).getFloatSemantics(), llvm::APInt(sizeof(UInt) * 8, t.read<UInt>(i)));
  };
  auto x = read(a), y = read(b);
  if (add)
    x.add(y, llvm::APFloat::rmNearestTiesToEven);
  else {
    // Match OpenTSP device maxNum semantics (opentsp_reference/numerics.py:fp_max,
    // tspc/docs/numerics/README.md, tspc/docs/collectives/README.md): both NaN -> canonical qNaN;
    // one NaN (quiet or signaling) -> the other operand; max(-0, +0) = +0.
    bool nx = x.isNaN(), ny = y.isNaN();
    if (nx && ny)
      x = llvm::APFloat::getQNaN(x.getSemantics());
    else if (nx)
      x = y;
    else if (ny)
      ;
    else if (x.isZero() && y.isZero() && x.isNegative() != y.isNegative())
      x = x.isNegative() ? y : x;
    else if (x < y)
      x = y;
  }
  out.write<UInt>(i, x.bitcastToAPInt().getZExtValue());
}

Tensor combine(const Tensor &a, const Tensor &b, bool add) {
  Tensor out(a.element, a.shape);
  for (int64_t i = 0; i < a.count(); ++i) {
    if (a.element.isSignlessInteger(32)) {
      int32_t x = static_cast<int32_t>(a.read<uint32_t>(i));
      int32_t y = static_cast<int32_t>(b.read<uint32_t>(i));
      int32_t r = add ? static_cast<int32_t>(uint32_t(x) + uint32_t(y)) : std::max(x, y);
      out.write<uint32_t>(i, static_cast<uint32_t>(r));
    } else if (a.element.isF16())
      reduceLane<uint16_t>(a, b, out, i, add);
    else if (a.element.isF32())
      reduceLane<uint32_t>(a, b, out, i, add);
    else
      throw Error("unsupported collective reduction element type");
  }
  return out;
}
} // namespace

Results collective(DictionaryAttr request, ArrayRef<Tensor> inputs) {
  auto kind = request ? request.getAs<StringAttr>("name") : StringAttr();
  auto chipsAttr = request ? request.getAs<DenseI64ArrayAttr>("chips") : DenseI64ArrayAttr();
  if (!kind || !chipsAttr)
    throw Error("missing or malformed collective request name/chips");
  int64_t size = chipsAttr.size();
  Results out;
  if (kind == "all_gather") {
    for (int64_t rank = 0; rank < size; ++rank)
      llvm::append_range(out, inputs);
    return out;
  }
  if (kind == "all_to_all") {
    if (auto cAttr = request.getAs<DenseI64ArrayAttr>("counts")) {
      ArrayRef<int64_t> counts = cAttr.asArrayRef();
      if (int64_t(counts.size()) != size * size)
        throw Error("invalid all_to_all counts length");
      int64_t total = 0;
      SmallVector<int64_t> inOff(size_t(size * size), 0);
      for (int64_t idx = 0; idx < size * size; ++idx) {
        int64_t c = counts[size_t(idx)];
        if (c < 0 || c > std::numeric_limits<int64_t>::max() - total)
          throw Error("invalid all_to_all count entry");
        inOff[size_t(idx)] = total;
        total += c;
      }
      if (total != int64_t(inputs.size()))
        throw Error("all_to_all counts sum disagrees with input count");
      for (int64_t dest = 0; dest < size; ++dest)
        for (int64_t src = 0; src < size; ++src) {
          int64_t idx = src * size + dest;
          llvm::append_range(out, inputs.slice(size_t(inOff[size_t(idx)]), size_t(counts[size_t(idx)])));
        }
      return out;
    }
    if (size <= 0 || int64_t(inputs.size()) % (size * size) != 0)
      throw Error("all_to_all input count not divisible by ranks^2");
    int64_t count = inputs.size() / size / size;
    for (int64_t dest = 0; dest < size; ++dest)
      for (int64_t src = 0; src < size; ++src)
        llvm::append_range(out, inputs.slice((src * size + dest) * count, count));
    return out;
  }
  bool add = request.getAs<StringAttr>("kind") == "add";
  bool balanced = request.getAs<StringAttr>("tree") == "balanced";
  int64_t count = inputs.size() / size;
  Results reduced;
  for (int64_t k = 0; k < count; ++k) {
    Results level;
    for (int64_t rank = 0; rank < size; ++rank)
      level.push_back(inputs[rank * count + k]);
    if (balanced) {
      while (level.size() > 1) {
        Results next;
        for (size_t i = 0; i < level.size(); i += 2)
          next.push_back(i + 1 == level.size() ? level[i] : combine(level[i], level[i + 1], add));
        level = std::move(next);
      }
    } else {
      for (size_t i = 1; i < level.size(); ++i)
        level.front() = combine(level.front(), level[i], add);
    }
    reduced.push_back(level.front());
  }
  // Scatter partitions the concatenated answer without changing its order.
  if (kind == "reduce_scatter")
    return reduced;
  for (int64_t rank = 0; rank < size; ++rank)
    llvm::append_range(out, reduced);
  return out;
}
} // namespace tspc::reference
