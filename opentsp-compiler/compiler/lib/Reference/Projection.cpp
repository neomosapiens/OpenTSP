// Destination-coordinate projections with explicit fill and bounds.
#include "Operators.h"

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor rearrange(Call call, const Tensor &x) {
  bool expand = call.name == "DepthToSpace";
  bool crd = call.text("mode", "DCR") == "CRD";
  int64_t b = call.integer("blocksize");
  if (x.shape.size() != 4 || b <= 0 || b > INT64_MAX / b)
    throw Error("invalid spatial block size or input rank");
  auto shape = x.shape;
  if (expand) {
    if (shape[1] % (b * b) || shape[2] > INT64_MAX / b || shape[3] > INT64_MAX / b)
      throw Error("invalid channel multiple");
    shape[1] /= b * b;
    shape[2] *= b;
    shape[3] *= b;
  } else {
    if (shape[2] % b || shape[3] % b || shape[1] > INT64_MAX / (b * b))
      throw Error("invalid spatial multiple");
    shape[1] *= b * b;
    shape[2] /= b;
    shape[3] /= b;
  }
  auto &spatial = expand ? shape : x.shape;
  auto &deep = expand ? x.shape : shape;
  Tensor out(x.element, shape);
  for (int64_t i = 0; i < out.count(); ++i) {
    auto p = positions(spatial, i);
    auto slot = (p[2] % b) * b + p[3] % b;
    p[1] = crd ? p[1] * b * b + slot : slot * spatial[1] + p[1];
    p[2] /= b;
    p[3] /= b;
    int64_t j = offset(deep, p);
    out.copyFrom(expand ? i : j, x, expand ? j : i, 1);
  }
  return out;
}

Tensor oneHot(Call call, const Tensor &x) {
  auto depth = int64_t(number(call.inputs[1], 0));
  auto &values = call.inputs[2];
  auto dim = axis(call.integer("axis", -1), x.shape.size() + 1);
  auto shape = x.shape;
  shape.insert(shape.begin() + dim, depth);
  Tensor out(values.element, shape);
  for (int64_t i = 0; i < out.count(); ++i) {
    auto pos = positions(shape, i);
    auto target = pos[dim];
    pos.erase(pos.begin() + dim);
    auto label = int64_t(number(x, offset(x.shape, pos)));
    if (label < 0)
      label += depth;
    out.copyFrom(i, values, label == target, 1);
  }
  return out;
}

Tensor compress(Call call, Tensor x) {
  auto &mask = call.inputs[1];
  if (!call.op.integer("axis"))
    x.shape = {x.count()};
  int64_t k = axis(call.integer("axis"), x.shape.size());
  Extents selected;
  for (int64_t j = 0; j < std::min(mask.count(), x.shape[k]); ++j)
    if (mask.read<uint8_t>(j))
      selected.push_back(j);
  auto dims = x.shape;
  dims[k] = selected.size();
  Tensor out(x.element, dims);
  for (int64_t i = 0; i < out.count(); ++i) {
    auto position = positions(dims, i);
    position[k] = selected[position[k]];
    out.copyFrom(i, x, offset(x.shape, position), 1);
  }
  return out;
}
} // namespace

Results projection(Call call) {
  auto &x = call.inputs.front();
  auto shape = x.shape;
  auto rank = shape.size();
  if (call.name == "SpaceToDepth" || call.name == "DepthToSpace")
    return {rearrange(call, x)};
  if (call.name == "OneHot")
    return {oneHot(call, x)};
  if (call.name == "Compress")
    return {compress(call, x)};
  Extents shifts(rank, 0);
  if (call.name == "Tile") {
    auto copies = indices(call.inputs[1]);
    if (copies.size() != rank)
      throw Error("tile rank mismatch");
    for (auto [n, m] : llvm::zip(shape, copies)) {
      if (m < 0 || (m && n > INT64_MAX / m))
        throw Error("tile extent overflow");
      n *= m;
    }
  }
  if (call.name == "CenterCropPad") {
    auto axes = call.array("axes", sequence(rank));
    auto extents = indices(call.inputs[1]);
    if (axes.size() != extents.size())
      throw Error("incorrect crop dimensions");
    for (auto [d, n] : llvm::zip(axes, extents)) {
      auto k = axis(d, rank);
      if (n < 0)
        throw Error("negative crop extent");
      shifts[k] = (x.shape[k] - n) / 2;
      shape[k] = n;
    }
  }
  int64_t diagonal = call.integer("k");
  if (call.name == "Trilu" && call.slot(1))
    diagonal = int64_t(number(*call.slot(1), 0));
  Tensor result(call.element, shape);
  for (int64_t i = 0; i < result.count(); ++i) {
    auto p = positions(shape, i);
    if (call.name == "Trilu" || call.name == "EyeLike") {
      if (rank < 2)
        throw Error("missing matrix axes");
      auto delta = p[rank - 1] - p[rank - 2];
      if (call.name == "EyeLike") {
        put(result, i, delta == diagonal);
        continue;
      }
      if (call.integer("upper", 1) ? delta < diagonal : delta > diagonal)
        continue;
    } else if (call.name == "ReverseSequence") {
      auto b = axis(call.integer("batch_axis", 1), rank), t = axis(call.integer("time_axis", 0), rank);
      auto n = call.inputs[1].read<int64_t>(p[b]);
      if (n < 0 || n > shape[t])
        throw Error("invalid reverse sequence length");
      if (p[t] < n)
        p[t] = n - 1 - p[t];
    } else if (call.name == "Tile") {
      for (auto [v, extent] : llvm::zip(p, x.shape))
        v %= extent;
    } else if (call.name == "CenterCropPad") {
      bool live = true;
      for (size_t d = 0; d < rank; ++d) {
        p[d] += shifts[d];
        live &= p[d] >= 0 && p[d] < x.shape[d];
      }
      if (!live) continue;
    }
    result.copyFrom(i, x, offset(x.shape, p), 1);
  }
  return {result};
}
} // namespace tspc::reference
