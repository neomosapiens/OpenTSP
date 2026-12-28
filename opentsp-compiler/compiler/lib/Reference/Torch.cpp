// Storage identity drives these observations independently of the effect analysis.
#include "TorchArguments.h"
#include "TorchGroupNorm.h"
#include "TorchUniqueDim.h"
#include "tspc/Source/Torch.h"
#include <cmath>
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::reference {
namespace {
// Test storage identity by enumerating actual logical indices. This uses
// neither the source layout metadata nor the compiler's alias analysis.
Tensor permutationView(const Tensor &x, Dims order) {
  if (!x.data || order.size() != x.shape.size())
    throw Error("invalid mutable permutation");
  Tensor view = x;
  view.addresses = std::make_shared<std::vector<int64_t>>();
  SmallVector<bool> seen(order.size());
  for (auto [i, d] : llvm::enumerate(order)) {
    auto k = axis(d, order.size());
    if (seen[k])
      throw Error("repeated permutation dimension");
    seen[k] = true;
    view.shape[i] = x.shape[k];
  }
  for (int64_t i = 0; i < x.count(); ++i) {
    auto p = positions(view.shape, i);
    Extents q(order.size());
    for (auto [j, d] : llvm::zip(p, order))
      q[axis(d, q.size())] = j;
    view.addresses->push_back(x.storage(offset(x.shape, q)));
  }
  return view;
}

bool canView(const Tensor &x, Dims shape) {
  if (!x.addresses || !x.count())
    return true;
  // A view exists iff each axis has a constant stride in backing indices.
  Extents strides(shape.size(), 0);
  int64_t suffix = 1, origin = x.storage(0);
  for (size_t k = shape.size(); k-- > 0;) {
    if (shape[k] > 1)
      strides[k] = x.storage(suffix) - origin;
    suffix *= shape[k];
  }
  for (int64_t i = 0; i < x.count(); ++i) {
    auto p = positions(shape, i);
    __int128 address = origin;
    for (auto [j, stride] : llvm::zip(p, strides))
      address += __int128(j) * stride;
    if (address != x.storage(i))
      return false;
  }
  return true;
}
Tensor materialize(const Tensor &x, Extents shape) {
  Tensor result(x.element, std::move(shape));
  result.copyFrom(0, x, 0, x.count());
  return result;
}

template <typename Index>
Tensor viewOf(const Tensor &x, Extents dims, Index project) {
  Tensor view = x;
  view.shape = std::move(dims);
  view.addresses = std::make_shared<std::vector<int64_t>>();
  view.addresses->reserve(view.count());
  for (int64_t i = 0; i < view.count(); ++i)
    view.addresses->push_back(x.storage(project(i, view.shape)));
  return view;
}

Tensor selection(const Tensor &x, TorchArguments bound, StringRef kind) {
  bool scalar = kind == "select";
  auto dims = x.shape;
  int64_t d = axis(bound.integer(1), dims.size());
  int64_t size = dims[d], start = 0, stride = 1;
  if (scalar) {
    start = axis(bound.integer(2), size);
    dims.erase(dims.begin() + d);
  } else {
    auto normalize = [&](int64_t j) {
      return std::clamp<int64_t>(j < 0 ? j + size : j, 0, size);
    };
    start = normalize(bound.integer(2, 0));
    int64_t end = normalize(bound.integer(3, size));
    stride = kind == "narrow" ? 1 : bound.integer(4, 1);
    if (stride < 1) throw Error("invalid slice step");
    if (kind == "narrow") {
      int64_t length = bound.integer(3);
      start = bound.integer(2);
      if (start < 0) start += size;
      if (start < 0 || length < 0 || start > size - length) throw Error("narrow outside its axis");
      end = start + length;
    }
    dims[d] = end <= start ? 0 : 1 + (end - start - 1) / stride;
  }
  return viewOf(x, dims, [&](int64_t i, Dims shape) {
    auto p = positions(shape, i);
    if (scalar) p.insert(p.begin() + d, start);
    else p[d] = start + p[d] * stride;
    return offset(x.shape, p);
  });
}

Tensor expand(const Tensor &x, Extents dims) {
  if (dims.size() < x.shape.size()) throw Error("too few expansion axes");
  for (size_t k = 0; k < x.shape.size(); ++k) {
    auto &d = dims[dims.size() - x.shape.size() + k];
    if (d == -1) d = x.shape[k];
    if (d != x.shape[k] && x.shape[k] != 1) throw Error("incompatible expansion");
  }
  return viewOf(x, dims, [&](int64_t i, Dims shape) { return broadcastOffset(x, shape, i); });
}
// List-valued views preserve physical addresses even for interleaved
// or transposed operands. A zero-length slice still owns a result slot.
Results partitions(StringRef name, TorchArguments bound, unsigned resultCount) {
  auto &input = bound.inputs.front();
  bool drop = name == "unbind";
  int64_t d = axis(bound.integer(drop ? 1 : 2), input.shape.size());
  int64_t n = input.shape[d];
  Extents lengths;
  if (name == "split_with_sizes" || (name == "split" && bound.value(1).get("as_ints"))) {
    lengths = bound.list(1);
  } else {
    auto count = drop ? 1 : bound.integer(1);
    if (count < 0 || (!count && (n || name == "chunk")))
      throw Error("invalid split size");
    if (drop) {
      if (n != resultCount) throw Error("unbinding width changed");
      lengths.assign(resultCount, 1);
    } else if (!n) {
      if (resultCount != (name == "chunk" ? count : 1)) throw Error("empty split arity mismatch");
      lengths.assign(resultCount, 0);
    } else {
      auto width = name == "chunk" ? 1 + (n - 1) / count : count;
      if (1 + (n - 1) / width != resultCount) throw Error("split arity mismatch");
      lengths.assign(resultCount, width);
      lengths.back() = 1 + (n - 1) % width;
    }
  }
  Results views;
  int64_t start = 0;
  for (auto length : lengths) {
    if (length < 0 || length > n - start) throw Error("invalid split boundary");
    auto dims = input.shape;
    if (drop) dims.erase(dims.begin() + d);
    else dims[d] = length;
    views.push_back(viewOf(input, dims, [&](int64_t i, Dims shape) {
      auto p = positions(shape, i);
      if (drop) p.insert(p.begin() + d, start);
      else p[d] += start;
      return offset(input.shape, p);
    }));
    start += length;
  }
  if (start != n || views.size() != resultCount) throw Error("incomplete split");
  return views;
}

// PyTorch dimension extrema retain the first index even when multiple
// elements are NaN. Copy the selected bytes to retain signed zeros.
Results extremum(TorchArguments args, bool maximum, Type indexType) {
  auto &input = args.inputs.front();
  int64_t d = args.integer(1);
  if (input.shape.empty()) {
    if (d != -1 && d != 0) throw Error("invalid scalar reduction dimension");
    return {materialize(input, {}), Tensor(indexType, {})};
  }
  d = axis(d, input.shape.size());
  bool keep = args.integer(2);
  Extents dims = input.shape;
  if (!dims[d]) throw Error("empty selection dimension");
  if (keep) dims[d] = 1;
  else dims.erase(dims.begin() + d);
  Tensor values(input.element, dims), indices(indexType, dims);
  for (int64_t i = 0; i < values.count(); ++i) {
    auto p = positions(dims, i);
    if (!keep) p.insert(p.begin() + d, 0);
    int64_t best = 0, position = offset(input.shape, p);
    Real v = number(input, position);
    for (int64_t j = 1; j < input.shape[d] && !std::isnan(v); ++j) {
      p[d] = j;
      auto k = offset(input.shape, p);
      Real candidate = number(input, k);
      if (std::isnan(candidate) || (maximum ? candidate > v : candidate < v)) {
        best = j;
        position = k;
        v = candidate;
      }
    }
    values.copyFrom(i, input, position, 1);
    indices.write<int64_t>(i, best);
  }
  return {values, indices};
}

// A flattened list result retains a separate shape and element type per
// position. The schema distinguishes repeated use of one scalar tensor
// from a pairwise tensor list, even when the list has length one.
Results listArithmetic(Operation *call, StringRef target, TorchArguments args) {
  auto [name, overload] = target.split('.');
  Args lhs = args.operands(0), rhs = args.operands(1);
  if (lhs.size() != call->getNumResults() || lhs.empty())
    throw Error("inconsistent list result count");
  ArrayAttr scalars;
  if (overload == "ScalarList") {
    auto values = args.value(1);
    for (StringRef tag : {"as_floats", "as_ints", "as_bools"})
      if (values && (scalars = values.getAs<ArrayAttr>(tag))) break;
    if (!scalars || scalars.size() != lhs.size())
      throw Error("inconsistent scalar list length");
  } else if (overload == "List" ? lhs.size() != rhs.size()
                               : overload == "Tensor" ? rhs.size() != 1 : overload != "Scalar") {
    throw Error("inconsistent tensor list binding");
  }
  Results results;
  for (auto [slot, x] : llvm::enumerate(lhs)) {
    Type element = getElementTypeOrSelf(call->getResult(slot));
    Tensor other;
    if (overload == "Tensor" || overload == "List") {
      other = rhs[overload == "List" ? slot : 0];
    } else {
      Real value;
      if (!scalars) value = args.scalar(1, 0);
      else if (auto v = dyn_cast<FloatAttr>(scalars[slot])) value = v.getValueAsDouble();
      else if (auto v = dyn_cast<BoolAttr>(scalars[slot])) value = v.getValue();
      else if (auto v = dyn_cast<IntegerAttr>(scalars[slot])) value = v.getInt();
      else throw Error("invalid exported scalar list item");
      other = Tensor(element, {});
      put(other, 0, value);
    }
    if (name == "add" || name == "sub") {
      Real alpha = args.scalar(2, 1);
      if (alpha != 1) {
        Tensor factor(element, {});
        put(factor, 0, alpha);
        other = elementwise("Mul", {other, factor}, element);
      }
      results.push_back(elementwise(name == "add" ? "Add" : "Sub", {x, other}, element));
    } else if (name == "mul" || name == "div") {
      results.push_back(elementwise(name == "mul" ? "Mul" : "Div", {x, other}, element));
    } else {
      throw Error("unknown tensor list arithmetic");
    }
  }
  return results;
}
} // namespace

// Dispatcher destinations are keyword operands with a write alias. Read
// the pinned declaration independently of the IR's update tokens. Compute
// the complete value first so aliased inputs retain their old contents.
Results Evaluator::iterate(Operation *call, StringRef symbol, ArrayAttr bindings, Args args) {
  const auto *schema = source::torchSchema(symbol);
  if (!schema || !schema->getBoolean("mutable").value_or(false))
    return iterationValues(call, symbol, bindings, args);
  auto *formals = schema->getArray("inputs");
  auto *returns = schema->getArray("outputs");
  TorchArguments bound{bindings, args};
  SmallVector<std::pair<unsigned, Tensor>> destinations;
  size_t logicalOperands = args.size();
  for (auto [i, entry] : llvm::enumerate(*formals)) {
    auto *formal = entry.getAsObject();
    auto *alias = formal->getObject("alias");
    if (!formal->getBoolean("keyword").value_or(false) || !alias ||
        !alias->getBoolean("write").value_or(false))
      continue;
    auto slots = bound.operands(i);
    if (slots.empty()) continue;
    if (slots.size() != 1) throw Error("expected a single tensor destination");
    bool assigned = false;
    for (auto [j, output] : llvm::enumerate(*returns)) {
      auto *result = output.getAsObject()->getObject("alias");
      if (!result) continue;
      for (auto &key : *result->getArray("before")) {
        if (llvm::is_contained(*alias->getArray("after"), key)) {
          if (assigned) throw Error("ambiguous tensor destination");
          destinations.emplace_back(j, slots.front());
          assigned = true;
          break;
        }
      }
    }
    if (!assigned) throw Error("unbound output storage");
    logicalOperands = std::min(logicalOperands, size_t(slots.data() - args.data()));
  }
  if (logicalOperands + destinations.size() != args.size())
    throw Error("non-trailing output binding");
  Results results = iterationValues(call, symbol, bindings, args.take_front(logicalOperands));
  for (auto &[slot, storage] : destinations) {
    if (slot >= results.size() || results[slot].shape != storage.shape || !storage.data ||
        results[slot].element != storage.element)
      throw Error("incompatible dispatcher output storage");
    storage.copyFrom(0, results[slot], 0, storage.count());
    ++writes[storage.data.get()];
    results[slot] = storage;
  }
  return results;
}

Results Evaluator::iterationValues(Operation *call, StringRef symbol, ArrayAttr bindings, Args args) {
  auto target = symbol;
  if (target == "torch.ops.higher_order.cond")
    return conditional(call, args);
  if (target == "torch.ops.higher_order.while_loop")
    return loop(call, args);
  if (target.consume_front("torch.ops.aten._foreach_"))
    return listArithmetic(call, target, {bindings, args});
  TorchArguments bound{bindings, args};
  if (target.consume_front("_operator.") && call->getNumResults() == 1)
    return {torchSymbol(target, call->getResult(0).getType(), bound)};
  if (!target.consume_front("torch.ops.aten."))
    throw Error("missing IR observation for " + symbol.str());
  auto name = target.split('.').first;
  if (name == "_assert_scalar" || name == "_assert_async") {
    if (bound.scalar(0, 0) == 0) throw Error("failed runtime scalar assertion");
    return {};
  }
  if ((name == "chunk" || name == "split" || name == "split_with_sizes" || name == "unbind") && !args.empty())
    return partitions(name, bound, call->getNumResults());
  if ((name == "max" || name == "min") && call->getNumResults() == 2 && !args.empty())
    return extremum(bound, name == "max", getElementTypeOrSelf(call->getResult(1)));
  if (name == "unique_dim" && call->getNumResults() == 3 && !args.empty())
    return evalTorchUniqueDim(call, bound);
  if ((name == "group_norm" || name == "native_group_norm") && !args.empty() &&
      getElementTypeOrSelf(call->getResult(0).getType()).isF64())
    return evalTorchGroupNorm(call, bound, name == "native_group_norm");
  if (call->getNumResults() != 1) throw Error("unhandled export result list for " + symbol.str());
  auto element = getElementTypeOrSelf(call->getResult(0));
  if (name == "scalar_tensor" || name == "sym_size") {
    Tensor result(element, {});
    if (name == "sym_size") {
      if (args.empty()) throw Error("missing size input");
      put(result, 0, args.front().shape[axis(bound.integer(1), args.front().shape.size())]);
    } else {
      put(result, 0, bound.scalar(0, 0));
    }
    return {result};
  }
  if (name == "zeros" || name == "full" || name == "ones" ||
      name == "zeros_like" || name == "full_like" || name == "ones_like") {
    auto shape = name.ends_with("_like") ? args.front().shape : bound.list(0);
    Tensor result(element, shape);
    Real fill = name.starts_with("full") ? bound.scalar(1, 0) : int(name.starts_with("ones"));
    for (int64_t i = 0; i < result.count(); ++i) put(result, i, fill);
    return {result};
  }
  if (args.empty()) throw Error("missing tensor operand for " + symbol.str());
  Tensor self = args[0];
  if (name == "nonzero") return {torchNonzero(self, element)};
  if (name == "alias" || name == "detach" || name == "detach_") return {self};
  if (name == "contiguous") {
    bool contiguous = true;
    for (int64_t i = 1; i < self.count() && contiguous; ++i)
      contiguous = self.storage(i) == self.storage(i - 1) + 1;
    if (contiguous) return {self};
  }
  if (name == "clone" || name == "contiguous" || name == "lift_fresh_copy")
    return {materialize(self, self.shape)};
  if (target == "flatten.using_ints") {
    int64_t rank = std::max<int64_t>(1, self.shape.size());
    Extents shape(self.shape);
    if (shape.empty()) shape.push_back(1);
    int64_t first = axis(bound.integer(1, 0), rank), last = axis(bound.integer(2, -1), rank);
    if (last < first) throw Error("invalid flatten axes");
    for (; last > first; --last) {
      shape[last - 1] *= shape[last];
      shape.erase(shape.begin() + last);
    }
    if (!canView(self, shape)) return {materialize(self, shape)};
    self.shape.assign(shape.begin(), shape.end());
    return {self};
  }
  if (target == "view.default" || target == "reshape.default" || target == "_unsafe_view.default") {
    auto shape = ir::resolveReshape(self.shape, bound.list(1), true);
    if (failed(shape)) throw Error("invalid Torch view");
    if (!canView(self, *shape)) {
      if (name != "reshape" && ir::updatesStorage(call)) throw Error("incompatible view strides");
      return {materialize(self, *shape)};
    }
    self.shape = std::move(*shape);
    return {self};
  }
  if (name == "permute") return {permutationView(self, bound.list(1))};
  if (name == "t" || name == "transpose") {
    int64_t rank = self.shape.size();
    if (name == "t" && rank < 2) return {self};
    auto order = sequence(rank);
    int64_t a = name == "t" ? 0 : axis(bound.integer(1), rank);
    int64_t b = name == "t" ? 1 : axis(bound.integer(2), rank);
    std::swap(order[a], order[b]);
    return {permutationView(self, order)};
  }
  if (name == "select" || name == "slice" || name == "narrow") return {selection(self, bound, name)};
  if (name == "squeeze") {
    auto dims = target == "squeeze.default" ? sequence(self.shape.size()) : bound.list(1);
    if (self.shape.empty()) return {self};
    SmallVector<bool> selected(self.shape.size(), false);
    for (int64_t d : dims) selected[axis(d, selected.size())] = true;
    for (size_t j = selected.size(); j-- > 0;)
      if (selected[j] && self.shape[j] == 1) self.shape.erase(self.shape.begin() + j);
    return {self};
  }
  if (name == "unsqueeze") {
    auto d = axis(bound.integer(1), self.shape.size() + 1);
    self.shape.insert(self.shape.begin() + d, 1);
    return {self};
  }
  if (name == "expand") return {expand(self, bound.list(1))};
  if (name == "cat") return {concatenate(bound.operands(0), bound.integer(1))};
  bool inplace = name.ends_with("_");
  Tensor computed = torchMath(inplace ? name.drop_back() : name, element, bound);
  if (!inplace) return {computed};
  if (!self.data || computed.shape != self.shape)
    throw Error("incompatible in-place destination");
  self.copyFrom(0, computed, 0, self.count());
  ++writes[self.data.get()];
  return {self};
}

json::Array Evaluator::state(func::FuncOp entry, ArrayRef<Tensor> args, ArrayRef<Tensor> results) {
  auto sig = entry->getAttrOfType<DictionaryAttr>("tsp.signature");
  auto ports = sig ? sig.getAs<ArrayAttr>("inputs") : ArrayAttr();
  auto outputs = entry->getAttrOfType<ArrayAttr>("tsp_source.outputs");
  if (!ports || ports.size() < args.size() || !outputs)
    throw Error("missing or malformed tsp.signature inputs or tsp_source.outputs");
  json::Array observed;
  for (auto [i, arg] : llvm::enumerate(args)) {
    auto input = cast<DictionaryAttr>(ports[i]);
    auto name = input.getAs<StringAttr>("name");
    int64_t version = writes.lookup(arg.data.get());
    auto current = arg;
    for (auto [slot, spec] : llvm::enumerate(outputs)) {
      auto output = cast<DictionaryAttr>(spec);
      auto kind = output.getAs<StringAttr>("kind");
      if ((kind == "user_input_mutation" && output.getAs<StringAttr>("user_input_name") == name) ||
          (kind == "buffer_mutation" && output.getAs<StringAttr>("buffer_name") == name)) {
        current = results[slot];
        ++version;
      }
    }
    if (version || input.getAs<StringAttr>("role") == "state")
      observed.push_back(json::Object{{"input", int64_t(i)}, {"version", version}, {"tensor", current.encode()}});
  }
  return observed;
}
} // namespace tspc::reference
