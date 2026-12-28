#include "DeviceBounds.h"
#include "DeviceParameters.h"
#include "llvm/ADT/DenseMap.h"
#include <numeric>

using namespace mlir;
namespace tspc::ir {
std::optional<SmallVector<int64_t>> readConstantIntegers(Value v, const GraphIndex &index,
                                                         ArrayRef<DenseI64ArrayAttr> integers) {
  auto it = index.ids.find(v);
  if (it != index.ids.end()) {
    int64_t id = it->second;
    if (id >= 0 && id < int64_t(integers.size()) && integers[id]) {
      auto raw = integers[id].asArrayRef().drop_front();
      return SmallVector<int64_t>(raw.begin(), raw.end());
    }
  }
  auto bits = deviceLiteral(v);
  if (failed(bits))
    return std::nullopt;
  auto rt = dyn_cast<RankedTensorType>(v.getType());
  auto elem = rt ? dyn_cast<IntegerType>(rt.getElementType()) : IntegerType();
  if (!elem || !elem.isSignless() || elem.getWidth() > 64)
    return std::nullopt;
  SmallVector<int64_t> out;
  out.reserve(bits->size());
  for (uint64_t w : *bits)
    out.push_back(elem.getWidth() == 1 ? ((w & 1) ? 1 : 0) : APInt(elem.getWidth(), w).getSExtValue());
  return out;
}

bool normalizeAxes(SmallVectorImpl<int64_t> &axes, int64_t rank) {
  if (rank < 0)
    return false;
  SmallVector<bool> seen(rank, false);
  for (int64_t &a : axes) {
    if (a < 0)
      a += rank;
    if (a < 0 || a >= rank || seen[a])
      return false;
    seen[a] = true;
  }
  return true;
}

bool broadcastDims(ArrayRef<ArrayRef<int64_t>> inputs, SmallVectorImpl<int64_t> &out) {
  out.clear();
  for (auto dims : inputs) {
    if (dims.size() > out.size())
      out.insert(out.begin(), dims.size() - out.size(), 1);
    auto tail = MutableArrayRef<int64_t>(out).take_back(dims.size());
    for (auto [a, b] : llvm::zip_equal(tail, dims)) {
      if (a == 1 || (a == ShapedType::kDynamic && b != 1))
        a = b;
      else if (b != 1 && b != ShapedType::kDynamic && a != b)
        return false;
    }
  }
  return true;
}

bool contractDims(bool gemm, ArrayRef<int64_t> a, ArrayRef<int64_t> b, bool transA, bool transB,
                  SmallVectorImpl<int64_t> &out) {
  out.clear();
  if (gemm) {
    if (a.size() != 2 || b.size() != 2)
      return false;
    int64_t m = a[transA ? 1 : 0], ka = a[transA ? 0 : 1];
    int64_t kb = b[transB ? 1 : 0], n = b[transB ? 0 : 1];
    if (ka >= 0 && kb >= 0 && ka != kb)
      return false;
    out.assign({m, n});
    return true;
  }
  if (a.empty() || b.empty())
    return false;
  int64_t ra = a.size(), rb = b.size();
  int64_t ka = a.back(), kb = rb == 1 ? b.front() : b[rb - 2];
  if (ka >= 0 && kb >= 0 && ka != kb)
    return false;
  ArrayRef<int64_t> batchA = ra > 2 ? a.drop_back(2) : ArrayRef<int64_t>();
  ArrayRef<int64_t> batchB = rb > 2 ? b.drop_back(2) : ArrayRef<int64_t>();
  if (!broadcastDims({batchA, batchB}, out))
    return false;
  if (ra > 1)
    out.push_back(a[ra - 2]);
  if (rb > 1)
    out.push_back(b.back());
  return true;
}

namespace {
using Candidate = DenseMap<Value, RankedTensorType>;

int64_t axisAt(DeviceParameters &p, StringRef field, int64_t i, int64_t rank) {
  auto axes = p.list(field);
  if (axes && i >= int64_t(axes.size()))
    return -1;
  int64_t axis = axes ? axes[i] : 0;
  return axis < 0 ? axis + rank : axis;
}

std::optional<SmallVector<int64_t>> resolveStaticReshape(ArrayRef<int64_t> input, ArrayRef<int64_t> request,
                                                         bool allowZero) {
  SmallVector<int64_t> out(request.begin(), request.end());
  std::optional<size_t> missing;
  bool explicitZero = false;
  for (auto [i, n] : llvm::enumerate(request)) {
    if (n == -1) {
      if (missing)
        return std::nullopt;
      missing = i;
      out[i] = 1;
    } else if (n < 0) {
      return std::nullopt;
    } else if (n == 0) {
      explicitZero = true;
      if (!allowZero) {
        if (i >= input.size())
          return std::nullopt;
        out[i] = input[i];
      }
    }
  }
  if (allowZero && explicitZero && missing)
    return std::nullopt;
  __int128 before = 1, after = 1;
  for (int64_t n : input)
    before *= n;
  for (int64_t n : out)
    after *= n;
  if (!missing)
    return before == after ? std::optional(out) : std::nullopt;
  if (after == 0 || before % after != 0 || before / after > INT64_MAX)
    return std::nullopt;
  out[*missing] = int64_t(before / after);
  return out;
}

// A static entry shape is a hypothesis until every back edge is
// checked. Prove the simultaneous invariant in a private environment,
// then commit the inferred ranks together. A changing carry keeps the
// ordinary occurrence-specific shape path.
void infer(Operation *loop, const GraphIndex &index, MutableArrayRef<Type> types) {
  auto &body = loop->getRegion(0).front();
  int64_t carries = int64_t(body.getNumArguments()) - 2;
  if (carries < 0 || carries > loop->getNumResults() || body.empty() ||
      body.back().getNumOperands() != loop->getNumResults() + 1)
    return;
  Candidate trial;
  auto known = [&](Value v) -> RankedTensorType {
    auto found = trial.find(v);
    if (found != trial.end())
      return found->second;
    return dyn_cast<RankedTensorType>(types[index.ids.at(v)]);
  };
  auto set = [&](Value v, ArrayRef<int64_t> dims) {
    auto t = dyn_cast<TensorType>(types[index.ids.at(v)]);
    if (!t || (t.hasRank() && size_t(t.getRank()) != dims.size()))
      return false;
    SmallVector<int64_t> shape(dims);
    if (t.hasRank()) {
      for (auto [i, n] : llvm::enumerate(t.getShape())) {
        if (n < 0)
          continue;
        if (shape[i] >= 0 && shape[i] != n)
          return false;
        shape[i] = n;
      }
    }
    trial[v] = RankedTensorType::get(shape, t.getElementType());
    return true;
  };
  DeviceParameters p(loop);
  for (int64_t i = 0; i < carries; ++i) {
    auto slot = p.slot(i + 2);
    if (slot < 0 || slot >= loop->getNumOperands())
      return;
    auto seed = known(loop->getOperand(slot));
    if (!seed || !seed.hasStaticShape() || !set(body.getArgument(i + 2), seed.getShape()))
      return;
  }
  for (auto &op : body) {
    auto map = dyn_cast<kernel::MapOp>(&op);
    if (!map)
      continue;
    auto rule = map.getProgram().getAs<StringAttr>("projection").getValue();
    if (rule == "axis")
      continue;
    SmallVector<ArrayRef<int64_t>, 4> args;
    for (auto [i, input] : llvm::enumerate(op.getOperands())) {
      if (i && rule == "value-only")
        continue;
      auto t = known(input);
      if (!t || !t.hasStaticShape())
        return;
      args.push_back(t.getShape());
    }
    SmallVector<int64_t> shape;
    if (!broadcastDims(args, shape) || !set(op.getResult(0), shape))
      return;
  }
  for (auto [i, result] : llvm::enumerate(loop->getResults())) {
    auto returned = known(body.back().getOperand(i + 1));
    if (!returned || !returned.hasStaticShape())
      return;
    SmallVector<int64_t> shape(returned.getShape());
    if (i < size_t(carries)) {
      if (returned != known(body.getArgument(i + 2)))
        return;
    } else {
      shape.insert(shape.begin(), ShapedType::kDynamic);
    }
    if (!set(result, shape))
      return;
  }
  for (auto [v, inferred] : trial)
    types[index.ids.at(v)] = inferred;
}

void inferScan(kernel::ScanOp scan, const GraphIndex &index, MutableArrayRef<Type> types,
               ArrayRef<DenseI64ArrayAttr> integers) {
  auto program = scan->getAttrOfType<DictionaryAttr>("program");
  int64_t revision = 9;
  if (auto rev = program ? program.getAs<IntegerAttr>("revision") : IntegerAttr())
    revision = rev.getInt();
  if (revision < 9 || scan->getNumRegions() != 1 || !scan->getRegion(0).hasOneBlock())
    return;
  DeviceParameters p(scan);
  auto &body = scan->getRegion(0).front();
  int64_t scanned = p.integer("num_scan_inputs", -1);
  int64_t carries = int64_t(scan->getNumOperands()) - scanned;
  if (scanned <= 0 || carries < 0 || carries > scan->getNumResults() ||
      scan->getNumOperands() != body.getNumArguments() || body.empty() ||
      body.back().getNumOperands() != scan->getNumResults())
    return;
  Candidate trial;
  auto known = [&](Value v) -> RankedTensorType {
    auto found = trial.find(v);
    if (found != trial.end())
      return found->second;
    return dyn_cast<RankedTensorType>(types[index.ids.at(v)]);
  };
  auto set = [&](Value v, ArrayRef<int64_t> dims) {
    auto t = dyn_cast<TensorType>(types[index.ids.at(v)]);
    if (!t || (t.hasRank() && size_t(t.getRank()) != dims.size()) ||
        llvm::any_of(dims, [](int64_t d) { return d < 0; }))
      return false;
    SmallVector<int64_t> shape(dims);
    if (t.hasRank()) {
      for (auto [i, n] : llvm::enumerate(t.getShape())) {
        if (n < 0)
          continue;
        if (shape[i] != n)
          return false;
      }
    }
    trial[v] = RankedTensorType::get(shape, t.getElementType());
    return true;
  };
  for (int64_t i = 0; i < carries; ++i) {
    auto seed = known(scan->getOperand(i));
    if (!seed || !seed.hasStaticShape() || !set(body.getArgument(i), seed.getShape()))
      return;
  }
  int64_t seqLen = -1;
  for (int64_t j = 0; j < scanned; ++j) {
    auto t = known(scan->getOperand(carries + j));
    if (!t || !t.hasStaticShape())
      return;
    int64_t axis = axisAt(p, "scan_input_axes", j, t.getRank());
    if (axis < 0 || axis >= t.getRank())
      return;
    int64_t n = t.getDimSize(axis);
    if (seqLen >= 0 && seqLen != n)
      return;
    seqLen = n;
    SmallVector<int64_t> sliceDims(t.getShape());
    sliceDims.erase(sliceDims.begin() + axis);
    if (!set(body.getArgument(carries + j), sliceDims))
      return;
  }
  for (Operation &op : body.without_terminator()) {
    if (op.getNumResults() && llvm::all_of(op.getResults(), [&](Value r) {
          auto rt = known(r);
          return rt && rt.hasStaticShape();
        }))
      continue;
    if (op.getNumRegions() || !op.getNumResults())
      return;
    if (auto map = dyn_cast<kernel::MapOp>(&op)) {
      auto rule = map.getProgram().getAs<StringAttr>("projection").getValue();
      if (rule == "axis")
        return;
      SmallVector<ArrayRef<int64_t>, 4> args;
      for (auto [i, input] : llvm::enumerate(op.getOperands())) {
        if (i && rule == "value-only")
          continue;
        auto t = known(input);
        if (!t || !t.hasStaticShape())
          return;
        args.push_back(t.getShape());
      }
      SmallVector<int64_t> shape;
      if (!broadcastDims(args, shape) || !set(op.getResult(0), shape))
        return;
      continue;
    }
    if (auto contract = dyn_cast<kernel::ContractOp>(&op)) {
      auto code = singleStep(&op);
      if ((code != "batch_product" && code != "affine_product") || op.getNumOperands() != 2)
        return;
      auto a = known(op.getOperand(0)), b = known(op.getOperand(1));
      if (!a || !a.hasStaticShape() || !b || !b.hasStaticShape())
        return;
      DeviceParameters cp(&op);
      SmallVector<int64_t> shape;
      if (!contractDims(code == "affine_product", a.getShape(), b.getShape(),
                        cp.integer("transA", 0) != 0, cp.integer("transB", 0) != 0, shape) ||
          !set(op.getResult(0), shape))
        return;
      continue;
    }
    if (auto reindex = dyn_cast<kernel::ReindexOp>(&op)) {
      auto code = singleStep(&op);
      DeviceParameters rp(&op);
      if (op.getNumOperands() < 1)
        return;
      auto first = known(op.getOperand(0));
      if (!first || !first.hasStaticShape())
        return;
      auto src = first.getShape();
      if (code == "permute") {
        SmallVector<int64_t> axes;
        if (auto order = rp.list("perm")) {
          axes.assign(order.asArrayRef().begin(), order.asArrayRef().end());
        } else {
          axes.resize(src.size());
          std::iota(axes.rbegin(), axes.rend(), 0);
        }
        if (axes.size() != src.size() || !normalizeAxes(axes, src.size()))
          return;
        SmallVector<int64_t> out;
        for (int64_t a : axes)
          out.push_back(src[a]);
        if (!set(op.getResult(0), out))
          return;
        continue;
      }
      if (code == "insert_units" || code == "drop_units") {
        bool insert = code == "insert_units";
        std::optional<SmallVector<int64_t>> axes;
        if (op.getNumOperands() > 1)
          axes = readConstantIntegers(op.getOperand(1), index, integers);
        else if (auto list = rp.list("axes"))
          axes.emplace(list.asArrayRef().begin(), list.asArrayRef().end());
        SmallVector<int64_t> out;
        if (!axes) {
          if (insert)
            return;
          for (int64_t d : src)
            if (d != 1)
              out.push_back(d);
        } else {
          int64_t fullRank = insert ? int64_t(src.size() + axes->size()) : int64_t(src.size());
          if (!normalizeAxes(*axes, fullRank))
            return;
          SmallVector<bool> mark(fullRank, false);
          for (int64_t a : *axes)
            mark[a] = true;
          if (insert) {
            size_t j = 0;
            for (int64_t d = 0; d < fullRank; ++d)
              out.push_back(mark[d] ? 1 : src[j++]);
          } else {
            for (int64_t d = 0; d < fullRank; ++d) {
              if (mark[d] && src[d] != 1)
                return;
              if (!mark[d])
                out.push_back(src[d]);
            }
          }
        }
        if (!set(op.getResult(0), out))
          return;
        continue;
      }
      if (code == "linear" && op.getNumOperands() == 2) {
        auto req = readConstantIntegers(op.getOperand(1), index, integers);
        if (!req)
          return;
        auto out = resolveStaticReshape(src, *req, rp.integer("allowzero", 0) != 0);
        if (!out || !set(op.getResult(0), *out))
          return;
        continue;
      }
      if (code == "broadcast" && op.getNumOperands() == 2) {
        auto req = readConstantIntegers(op.getOperand(1), index, integers);
        if (!req || llvm::any_of(*req, [](int64_t d) { return d < 0; }))
          return;
        SmallVector<int64_t> out;
        if (!broadcastDims({src, *req}, out) || !set(op.getResult(0), out))
          return;
        continue;
      }
      if (code == "segment") {
        SmallVector<int64_t> ax{rp.integer("axis", 0)};
        if (!normalizeAxes(ax, src.size()))
          return;
        int64_t axis = ax.front();
        SmallVector<int64_t> out(src.begin(), src.end());
        out[axis] = 0;
        __int128 total = 0;
        for (Value operand : op.getOperands()) {
          auto t = known(operand);
          if (!t || !t.hasStaticShape() || t.getRank() != int64_t(out.size()))
            return;
          for (auto [i, d] : llvm::enumerate(t.getShape())) {
            if (int64_t(i) == axis)
              total += d;
            else if (d != out[i])
              return;
          }
        }
        if (total > INT64_MAX)
          return;
        out[axis] = int64_t(total);
        if (!set(op.getResult(0), out))
          return;
        continue;
      }
      if (code == "partition") {
        SmallVector<int64_t> ax{rp.integer("axis", 0)};
        if (!normalizeAxes(ax, src.size()))
          return;
        int64_t axis = ax.front(), numOut = op.getNumResults();
        SmallVector<int64_t> lengths;
        if (op.getNumOperands() > 1) {
          auto req = readConstantIntegers(op.getOperand(1), index, integers);
          if (!req || int64_t(req->size()) != numOut)
            return;
          lengths = std::move(*req);
        } else if (auto list = rp.list("split")) {
          if (int64_t(list.size()) != numOut)
            return;
          lengths.assign(list.asArrayRef().begin(), list.asArrayRef().end());
        } else if (numOut > 0) {
          int64_t total = src[axis];
          int64_t chunk = (total + numOut - 1) / numOut;
          for (int64_t k = 0; k < numOut; ++k)
            lengths.push_back(std::max<int64_t>(0, std::min(chunk, total - k * chunk)));
        }
        __int128 sum = 0;
        for (int64_t len : lengths) {
          if (len < 0)
            return;
          sum += len;
        }
        if (sum != src[axis])
          return;
        for (auto [res, len] : llvm::zip_equal(op.getResults(), lengths)) {
          SmallVector<int64_t> out(src.begin(), src.end());
          out[axis] = len;
          if (!set(res, out))
            return;
        }
        continue;
      }
      return;
    }
    return;
  }
  for (int64_t i = 0; i < carries; ++i) {
    auto returned = known(body.back().getOperand(i));
    if (!returned || !returned.hasStaticShape() || returned != known(body.getArgument(i)) ||
        !set(scan->getResult(i), returned.getShape()))
      return;
  }
  for (int64_t i = carries; i < scan->getNumResults(); ++i) {
    auto returned = known(body.back().getOperand(i));
    if (!returned || !returned.hasStaticShape())
      return;
    SmallVector<int64_t> outDims(returned.getShape());
    int64_t axis = axisAt(p, "scan_output_axes", i - carries, int64_t(outDims.size()) + 1);
    if (axis < 0 || axis > int64_t(outDims.size()))
      return;
    outDims.insert(outDims.begin() + axis, seqLen);
    if (!set(scan->getResult(i), outDims))
      return;
  }
  for (auto [v, inferred] : trial)
    types[index.ids.at(v)] = inferred;
}
} // namespace

void inferLoopMaps(ModuleOp module, const GraphIndex &index, MutableArrayRef<Type> types,
                   ArrayRef<DenseI64ArrayAttr> integers) {
  module.walk([&](kernel::LoopOp op) { infer(op, index, types); });
  module.walk([&](kernel::ScanOp op) { inferScan(op, index, types, integers); });
}
} // namespace tspc::ir
