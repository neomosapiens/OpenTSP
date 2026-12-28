// Interpret direct StableHLO bodies at each logical occurrence. Do not
// replace the supplied computation with a built-in reduction or comparator.
#include "StableRegions.h"
#include "stablehlo/dialect/StablehloOps.h"

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor scalar(const Tensor &x, int64_t index) {
  Tensor v(x.element, {});
  v.copyFrom(0, x, index, 1);
  return v;
}

Tensor copy(const Tensor &x) {
  Tensor v(x.element, x.shape);
  v.copyFrom(0, x, 0, x.count());
  return v;
}

bool decision(Args values) {
  if (values.size() != 1 || !values.front().element.isInteger(1) || values.front().count() != 1)
    throw Error("expected a StableHLO predicate");
  return values.front().read<uint8_t>(0);
}

Results initialized(Args init, Dims shape) {
  Results result;
  for (auto &v : init) {
    if (v.count() != 1) throw Error("invalid region initializer");
    result.emplace_back(v.element, Extents(shape));
    for (int64_t i = 0; i < result.back().count(); ++i)
      result.back().copyFrom(i, v, 0, 1);
  }
  return result;
}

Results map(Type element, Args args, HloBody body) {
  Tensor out(element, args.front().shape);
  for (int64_t i = 0; i < out.count(); ++i) {
    Results items;
    for (auto &x : args) items.push_back(scalar(x, i));
    auto value = body(0, items);
    if (value.size() != 1) throw Error("invalid map result");
    out.copyFrom(i, value[0], 0, 1);
  }
  return {out};
}

Results reduce(Args args, Dims axes, HloBody body) {
  auto inputs = args.take_front(args.size() / 2);
  Dims source = inputs.front().shape;
  Extents dims;
  for (auto [i, n] : llvm::enumerate(source))
    if (!llvm::is_contained(axes, i)) dims.push_back(n);
  auto out = initialized(args.drop_front(inputs.size()), dims);
  for (int64_t i = 0; i < elements(source); ++i) {
    Extents p;
    for (auto [j, v] : llvm::enumerate(positions(source, i)))
      if (!llvm::is_contained(axes, j)) p.push_back(v);
    auto dest = offset(dims, p);
    Results items;
    for (auto &v : out) items.push_back(scalar(v, dest));
    for (auto &x : inputs) items.push_back(scalar(x, i));
    auto next = body(0, items);
    if (next.size() != out.size()) throw Error("invalid reducer result");
    for (auto [v, updated] : llvm::zip(out, next)) v.copyFrom(dest, updated, 0, 1);
  }
  return out;
}

struct Window {
  Dims input;
  Extents window, stride, base, dilation, low, output;

  Window(Operation &op, Dims dims) : input(dims) {
    auto attr = [&](StringRef key) {
      auto spec = op.getAttrOfType<DenseI64ArrayAttr>(key);
      return spec ? Extents(spec.asArrayRef()) : Extents(input.size(), 1);
    };
    window = attr("window_dimensions");
    stride = attr("window_strides");
    base = attr("base_dilations");
    dilation = attr("window_dilations");
    Extents pad(2 * dims.size(), 0);
    if (auto a = op.getAttrOfType<DenseIntElementsAttr>("padding")) {
      auto values = a.getValues<int64_t>();
      pad.assign(values.begin(), values.end());
    }
    for (auto [i, n] : llvm::enumerate(input)) {
      low.push_back(pad[2 * i]);
      __int128 width = n ? (__int128(n) - 1) * base[i] + 1 : 0;
      width += low.back();
      width += pad[2 * i + 1];
      width -= (__int128(window[i]) - 1) * dilation[i] + 1;
      if (base[i] <= 0 || stride[i] <= 0 || dilation[i] <= 0 || window[i] <= 0 ||
          width / stride[i] >= INT64_MAX)
        throw Error("invalid StableHLO window");
      output.push_back(width < 0 ? 0 : width / stride[i] + 1);
    }
  }

  std::optional<int64_t> source(Dims p, int64_t k) const {
    auto q = positions(window, k);
    for (size_t j = 0; j < q.size(); ++j) {
      __int128 pos = __int128(p[j]) * stride[j] + __int128(q[j]) * dilation[j] - low[j];
      if (pos < 0 || pos % base[j] || pos / base[j] >= input[j]) return {};
      q[j] = pos / base[j];
    }
    return offset(input, q);
  }
};

Results windowReduce(Operation &op, Args args, HloBody body) {
  Window w(op, args.front().shape);
  auto inputs = args.take_front(args.size() / 2), init = args.drop_front(inputs.size());
  auto out = initialized(init, w.output);
  for (int64_t i = 0; i < elements(w.output); ++i) {
    auto p = positions(w.output, i);
    for (int64_t k = 0; k < elements(w.window); ++k) {
      auto src = w.source(p, k);
      Results items;
      for (auto &v : out) items.push_back(scalar(v, i));
      for (auto [x, v] : llvm::zip(inputs, init)) items.push_back(src ? scalar(x, *src) : v);
      auto next = body(0, items);
      if (next.size() != out.size()) throw Error("invalid window reducer arity");
      for (auto [v, updated] : llvm::zip(out, next)) v.copyFrom(i, updated, 0, 1);
    }
  }
  return out;
}

Results selectScatter(Operation &op, Args args, HloBody body) {
  auto &x = args[0], &source = args[1];
  Window w(op, x.shape);
  auto out = initialized(args.take_back(1), x.shape);
  if (source.shape != w.output) throw Error("invalid selection window shape");
  for (int64_t i = 0; i < source.count(); ++i) {
    auto p = positions(source.shape, i);
    std::optional<int64_t> best;
    for (int64_t k = 0; k < elements(w.window); ++k) {
      auto src = w.source(p, k);
      if (!src) continue;
      if (!best || !decision(body(0, {scalar(x, *best), scalar(x, *src)}))) best = src;
    }
    if (!best) continue;
    auto update = body(1, {scalar(out[0], *best), scalar(source, i)});
    if (update.size() != 1) throw Error("invalid scatter result");
    out[0].copyFrom(*best, update.front(), 0, 1);
  }
  return out;
}

Results scatter(stablehlo::ScatterOp op, Args args, HloBody body) {
  auto spec = op.getScatterDimensionNumbers();
  auto size = op.getNumResults();
  auto &indices = args[size];
  auto updates = args.take_back(size);
  auto dims = spec.getUpdateWindowDims();
  auto inserted = spec.getInsertedWindowDims();
  auto batches = spec.getInputBatchingDims();
  auto indexBatches = spec.getScatterIndicesBatchingDims();
  auto operandDims = spec.getScatterDimsToOperandDims();
  size_t vector = spec.getIndexVectorDim();
  Results out;
  for (auto &x : args.take_front(size)) out.push_back(copy(x));
  for (int64_t i = 0; i < updates.front().count(); ++i) {
    auto p = positions(updates.front().shape, i);
    Extents row;
    for (auto [k, value] : llvm::enumerate(p))
      if (!llvm::is_contained(dims, k)) row.push_back(value);
    if (vector < indices.shape.size()) row.insert(row.begin() + vector, 0);
    Extents dest(args[0].shape.size(), 0);
    for (auto [j, d] : llvm::enumerate(operandDims)) {
      if (vector < row.size()) row[vector] = j;
      dest[d] = static_cast<int64_t>(number(indices, offset(indices.shape, row)));
    }
    for (auto [d, axis] : llvm::zip(batches, indexBatches)) dest[d] = row[axis];
    bool inside = true;
    for (size_t axis = 0, k = 0; axis < dest.size(); ++axis) {
      __int128 pos = dest[axis];
      if (!llvm::is_contained(inserted, axis) && !llvm::is_contained(batches, axis))
        pos += p[dims[k++]];
      if (pos < 0 || pos >= args[0].shape[axis]) {
        inside = false;
        break;
      }
      dest[axis] = pos;
    }
    if (!inside) continue;
    auto target = offset(args[0].shape, dest);
    Results items;
    for (auto &x : out) items.push_back(scalar(x, target));
    for (auto &x : updates) items.push_back(scalar(x, i));
    auto next = body(0, items);
    if (next.size() != out.size()) throw Error("invalid scatter arity");
    for (auto [x, v] : llvm::zip(out, next)) x.copyFrom(target, v, 0, 1);
  }
  return out;
}

Results sort(stablehlo::SortOp op, Args inputs, HloBody body) {
  auto dims = inputs.front().shape;
  int64_t d = axis(op.getDimension(), dims.size()), length = dims[d];
  dims.erase(dims.begin() + d);
  Results results;
  for (auto &x : inputs) results.emplace_back(x.element, x.shape);
  for (int64_t i = 0; i < elements(dims); ++i) {
    auto p = positions(dims, i);
    p.insert(p.begin() + d, 0);
    Extents original;
    for (int64_t j = 0; j < length; ++j) {
      p[d] = j;
      original.push_back(offset(inputs[0].shape, p));
    }
    Extents order = original;
    // Deterministic stable insertion order gives a reproducible sequence
    // of comparator calls across standard library implementations.
    for (int64_t k = 1; k < length; ++k) {
      for (int64_t j = k; j > 0; --j) {
        Results items;
        for (auto &v : inputs) {
          items.push_back(scalar(v, order[j]));
          items.push_back(scalar(v, order[j - 1]));
        }
        if (!decision(body(0, items))) break;
        std::swap(order[j], order[j - 1]);
      }
    }
    for (auto [v, x] : llvm::zip(results, inputs))
      for (auto [to, from] : llvm::zip(original, order)) v.copyFrom(to, x, from, 1);
  }
  return results;
}
} // namespace

Results stableRegions(Operation &op, Args inputs, HloBody invoke) {
  if (isa<stablehlo::MapOp>(op)) return map(getElementTypeOrSelf(op.getResult(0)), inputs, invoke);
  if (auto r = dyn_cast<stablehlo::ReduceOp>(op)) return reduce(inputs, r.getDimensions(), invoke);
  if (isa<stablehlo::ReduceWindowOp>(op)) return windowReduce(op, inputs, invoke);
  if (auto s = dyn_cast<stablehlo::ScatterOp>(op)) return scatter(s, inputs, invoke);
  if (isa<stablehlo::SelectAndScatterOp>(op)) return selectScatter(op, inputs, invoke);
  if (auto s = dyn_cast<stablehlo::SortOp>(op)) return sort(s, inputs, invoke);
  throw Error("unobserved StableHLO region: " + op.getName().getStringRef().str());
}
} // namespace tspc::reference
