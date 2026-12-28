// Result extents of exported PyTorch operators, derived from the operands.
// The archive also states an expression for each extent. That is a claim of
// the file, so it has to agree with the operator before anything relies on it.
#include "SemanticAnalysis.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
namespace tspc::ir {
namespace {
constexpr int64_t unknown = unknownExtent;
using Shape = std::optional<Extents>;

// An exported integer argument. A symbolic one is known if its operand is.
struct Integer {
  enum Kind { Missing, None, Open, Known } kind = Missing;
  int64_t value = 0;
  bool known() const { return kind == Known; }
  bool absent() const { return kind == Missing || kind == None; }
};

struct Call {
  Propagation &facts;
  mutable source::TorchOp op;

  DictionaryAttr binding(StringRef name) const {
    for (Attribute item : op.getBindings())
      if (auto row = dyn_cast<DictionaryAttr>(item))
        if (auto key = row.getAs<StringAttr>("name"); key && key.getValue() == name)
          return row;
    return {};
  }
  DictionaryAttr value(StringRef name) const {
    auto row = binding(name);
    return row ? row.getAs<DictionaryAttr>("value") : DictionaryAttr();
  }
  static ValueRange slice(source::TorchOp op, DictionaryAttr row) {
    auto span = row ? row.getAs<DenseI64ArrayAttr>("operands") : DenseI64ArrayAttr();
    int64_t n = op->getNumOperands();
    if (!span || span.size() != 2 || span[0] < 0 || span[1] < 0 || span[0] > n || span[1] > n - span[0])
      return {};
    return op->getOperands().slice(span[0], span[1]);
  }
  ValueRange operands(StringRef name) const { return slice(op, binding(name)); }
  Shape shape(Value v) const { return isa<ShapedType>(v.getType()) ? facts.at(v).shape : Shape(); }
  Shape shape(StringRef name) const {
    auto values = operands(name);
    return values.size() == 1 ? shape(values[0]) : Shape();
  }
  // The first tensor argument, whatever the schema calls it.
  Shape first() const { return op->getNumOperands() ? shape(op->getOperand(0)) : Shape(); }

  Integer fact(Value v) const {
    const auto &known = facts.at(v).constant;
    return known && known->size() == 1 ? Integer{Integer::Known, known->front()} : Integer{Integer::Open};
  }
  static Integer literal(StringRef text) {
    int64_t n;
    if (text == "None")
      return {Integer::None};
    if (text == "True" || text == "False")
      return {Integer::Known, text == "True"};
    return text.getAsInteger(10, n) ? Integer{Integer::Open} : Integer{Integer::Known, n};
  }
  Integer integer(StringRef name) const {
    auto row = binding(name);
    if (!row)
      return {};
    auto spec = row.getAs<DictionaryAttr>("value");
    if (!spec) {
      auto text = row.getAs<StringAttr>("default");
      return text ? literal(text.getValue()) : Integer{};
    }
    if (spec.get("as_none"))
      return {Integer::None};
    if (auto n = spec.getAs<IntegerAttr>("as_int"))
      return {Integer::Known, n.getInt()};
    if (auto flag = spec.getAs<BoolAttr>("as_bool"))
      return {Integer::Known, flag.getValue()};
    if (auto symbolic = spec.getAs<DictionaryAttr>("as_sym_int"))
      if (auto n = symbolic.getAs<IntegerAttr>("as_int"))
        return {Integer::Known, n.getInt()};
    auto values = slice(op, row);
    return values.size() == 1 && !isa<ShapedType>(values[0].getType()) ? fact(values[0]) : Integer{Integer::Open};
  }
  // Nothing if the list is absent or has a form that is not read here.
  std::optional<SmallVector<Integer>> integers(StringRef name) const {
    auto row = binding(name);
    if (!row)
      return std::nullopt;
    SmallVector<Integer> out;
    auto spec = row.getAs<DictionaryAttr>("value");
    if (!spec) {
      auto text = row.getAs<StringAttr>("default");
      if (!text)
        return std::nullopt;
      StringRef body = text.getValue();
      if (body.consume_front("[") && body.consume_back("]")) {
        SmallVector<StringRef> items;
        body.split(items, ',', -1, false);
        for (StringRef item : items)
          out.push_back(literal(item.trim()));
        return out;
      }
      auto one = literal(body);
      return one.known() ? std::optional(SmallVector<Integer>{one}) : std::nullopt;
    }
    if (auto list = spec.getAs<ArrayAttr>("as_ints")) {
      for (Attribute item : list)
        out.push_back({Integer::Known, cast<IntegerAttr>(item).getInt()});
      return out;
    }
    if (auto list = spec.getAs<ArrayAttr>("as_sym_ints")) {
      auto values = slice(op, row);
      size_t next = 0;
      for (Attribute item : list) {
        auto entry = dyn_cast<DictionaryAttr>(item);
        if (auto n = entry ? entry.getAs<IntegerAttr>("as_int") : IntegerAttr())
          out.push_back({Integer::Known, n.getInt()});
        else if (next < values.size())
          out.push_back(fact(values[next++]));
        else
          return std::nullopt;
      }
      return next == values.size() ? std::optional(out) : std::nullopt;
    }
    auto one = integer(name);
    return one.known() || one.kind == Integer::Open ? std::optional(SmallVector<Integer>{one}) : std::nullopt;
  }
  bool flag(StringRef name, bool &out) const {
    auto n = integer(name);
    out = n.known() && n.value;
    return n.known() || n.absent();
  }
};

std::optional<int64_t> axisOf(Integer dim, size_t rank) {
  int64_t n = dim.value, r = rank;
  if (!dim.known() || n < -r || n >= r)
    return std::nullopt;
  return n < 0 ? n + r : n;
}
bool known(ArrayRef<int64_t> dims) { return !llvm::is_contained(dims, unknown); }
int64_t extent(const Integer &n) { return n.known() && n.value >= 0 ? n.value : unknown; }
Extents extents(ArrayRef<Integer> list) { return Extents(llvm::map_range(list, extent)); }

// Standard broadcasting. A failure means that no execution can succeed.
FailureOr<Shape> broadcast(Operation *op, ArrayRef<Shape> shapes) {
  Extents out;
  for (const auto &shape : shapes) {
    if (!shape)
      return Shape();
    if (out.size() < shape->size())
      out.insert(out.begin(), shape->size() - out.size(), 1);
    for (auto [i, n] : llvm::enumerate(*shape)) {
      int64_t &d = out[out.size() - shape->size() + i];
      if (d == 1 || (d == unknown && n != 1))
        d = n;
      else if (n != 1 && n != unknown && d != n)
        return op->emitError("incompatible broadcast extents ") << d << " and " << n;
    }
  }
  return Shape(out);
}

Shape reduce(const Call &call, const Shape &in, bool emptyMeansAll) {
  bool keep;
  if (!in || !call.flag("keepdim", keep))
    return {};
  auto dims = call.integers("dim");
  if (!dims) {
    // Without the argument the operator reduces everything. An unread form is
    // different from an absent one.
    if (call.binding("dim") && !call.integer("dim").absent())
      return {};
    return keep ? Extents(in->size(), 1) : Extents();
  }
  SmallVector<bool> gone(in->size(), dims->empty());
  if (dims->empty() && !emptyMeansAll)
    return {};
  for (Integer dim : *dims) {
    auto axis = axisOf(dim, std::max<size_t>(in->size(), 1));
    if (!axis)
      return {};
    if (!in->empty())
      gone[*axis] = true;
  }
  Extents out;
  for (auto [i, n] : llvm::enumerate(*in))
    if (!gone[i])
      out.push_back(n);
    else if (keep)
      out.push_back(1);
  return out;
}

Shape reshape(const Shape &in, const std::optional<SmallVector<Integer>> &sizes) {
  if (!in || !sizes)
    return {};
  Extents out;
  std::optional<size_t> hole;
  __int128 rest = 1;
  bool open = false;
  for (auto [i, n] : llvm::enumerate(*sizes)) {
    out.push_back(extent(n));
    if (n.known() && n.value == -1)
      hole = i;
    else if (!n.known())
      open = true;
    else if (rest *= n.value; rest > INT64_MAX)
      return {};
  }
  if (hole && !open && known(*in) && rest > 0) {
    __int128 count = 1;
    for (int64_t n : *in)
      if (count *= n; count > INT64_MAX)
        return {};
    if (count % rest == 0)
      out[*hole] = int64_t(count / rest);
  }
  return out;
}

Shape matmul(const Shape &a, const Shape &b, Operation *op) {
  if (!a || !b || a->empty() || b->empty())
    return {};
  Extents x = *a, y = *b;
  bool dropRow = x.size() == 1, dropColumn = y.size() == 1;
  if (dropRow)
    x.insert(x.begin(), 1);
  if (dropColumn)
    y.push_back(1);
  auto batch = broadcast(op, {Shape(Extents(ArrayRef(x).drop_back(2))), Shape(Extents(ArrayRef(y).drop_back(2)))});
  if (failed(batch) || !*batch)
    return {};
  Extents out = **batch;
  if (!dropRow)
    out.push_back(x[x.size() - 2]);
  if (!dropColumn)
    out.push_back(y.back());
  return out;
}

Shape einsum(const Call &call) {
  auto spec = call.value("equation");
  auto text = spec ? spec.getAs<StringAttr>("as_string") : StringAttr();
  if (!text)
    return {};
  std::string equation;
  for (char c : text.getValue())
    if (c != ' ')
      equation.push_back(c);
  if (StringRef(equation).contains('.') || !StringRef(equation).contains("->"))
    return {};
  auto [left, right] = StringRef(equation).split("->");
  SmallVector<StringRef> terms;
  left.split(terms, ',');
  auto values = call.operands("tensors");
  if (terms.size() != values.size())
    return {};
  std::map<char, int64_t> size;
  for (auto [term, v] : llvm::zip(terms, values)) {
    auto shape = call.shape(v);
    if (!shape || shape->size() != term.size())
      return {};
    for (auto [letter, n] : llvm::zip(term, *shape)) {
      int64_t &d = size.try_emplace(letter, unknown).first->second;
      if (d == unknown || d == 1)
        d = n;
    }
  }
  Extents out;
  for (char letter : right) {
    auto it = size.find(letter);
    if (it == size.end())
      return {};
    out.push_back(it->second);
  }
  return out;
}

int64_t at(const SmallVector<Integer> &list, size_t i) {
  const Integer &n = list[list.size() == 1 ? 0 : i];
  return n.known() ? n.value : INT64_MIN;
}

// Extent after a sliding window. `rounded` is ceil_mode, where a last window
// that would start in the right padding does not count.
int64_t window(int64_t n, int64_t kernel, int64_t stride, int64_t pad, int64_t dilation, bool rounded) {
  if (n == unknown || kernel <= 0 || stride <= 0 || pad < 0 || dilation <= 0 || n > INT32_MAX || kernel > INT32_MAX ||
      stride > INT32_MAX || pad > INT32_MAX || dilation > INT32_MAX)
    return unknown;
  int64_t room = n + 2 * pad - dilation * (kernel - 1) - 1;
  if (room < 0)
    return unknown;
  int64_t out = (room + (rounded ? stride - 1 : 0)) / stride + 1;
  return rounded && (out - 1) * stride >= n + pad ? out - 1 : out;
}

Shape convolution(const Call &call) {
  auto in = call.shape("input"), weight = call.shape("weight");
  bool transposed;
  if (!in || !weight || weight->size() < 3 || !call.flag("transposed", transposed) || transposed)
    return {};
  size_t spatial = weight->size() - 2, head = in->size() - spatial;
  if (in->size() != spatial + 2 && in->size() != spatial + 1)
    return {};
  auto stride = call.integers("stride"), pad = call.integers("padding"), dilation = call.integers("dilation");
  if (!stride || !pad || !dilation)
    return {};
  for (const auto &list : {*stride, *pad, *dilation})
    if (list.size() != 1 && list.size() != spatial)
      return {};
  Extents out(in->begin(), in->begin() + (head - 1));
  out.push_back(weight->front());
  for (size_t i = 0; i < spatial; ++i)
    out.push_back(window((*in)[head + i], (*weight)[2 + i], at(*stride, i), at(*pad, i), at(*dilation, i), false));
  return out;
}

Shape pool(const Call &call, bool dilated) {
  auto in = call.first();
  auto kernel = call.integers("kernel_size"), stride = call.integers("stride"), pad = call.integers("padding");
  bool rounded;
  if (!in || in->size() < 3 || !kernel || !pad || !call.flag("ceil_mode", rounded))
    return {};
  if (!stride || stride->empty())
    stride = kernel;
  auto dilation = dilated ? call.integers("dilation") : std::optional(SmallVector<Integer>{{Integer::Known, 1}});
  if (!dilation)
    return {};
  for (const auto &list : {*kernel, *stride, *pad, *dilation})
    if (list.size() != 1 && list.size() != 2)
      return {};
  Extents out = *in;
  for (size_t i = 0; i < 2; ++i) {
    int64_t &n = out[in->size() - 2 + i];
    n = window(n, at(*kernel, i), at(*stride, i), at(*pad, i), at(*dilation, i), rounded);
  }
  return out;
}

Shape indexed(const Call &call) {
  auto in = call.shape("self");
  auto spec = call.value("indices");
  auto list = spec ? spec.getAs<ArrayAttr>("as_optional_tensors") : ArrayAttr();
  auto values = call.operands("indices");
  if (!in)
    return {};
  SmallVector<bool> used;
  if (list) {
    for (Attribute item : list) {
      auto entry = dyn_cast<DictionaryAttr>(item);
      used.push_back(entry && !entry.get("as_none"));
    }
  } else {
    used.assign(values.size(), true);
  }
  if (used.size() > in->size() || size_t(llvm::count(used, true)) != values.size())
    return {};
  SmallVector<Shape> shapes;
  for (Value v : values) {
    if (getElementTypeOrSelf(v).isInteger(1))
      return {}; // The number of selected rows is data.
    shapes.push_back(call.shape(v));
  }
  auto joined = broadcast(call.op, shapes);
  if (failed(joined) || !*joined)
    return {};
  used.resize(in->size(), false);
  size_t first = llvm::find(used, true) - used.begin(), last = used.size();
  while (last > first && !used[last - 1])
    --last;
  bool adjacent = llvm::all_of(ArrayRef(used).slice(first, last - first), [](bool b) { return b; });
  Extents out;
  if (!adjacent)
    out = **joined;
  for (size_t i = 0; i < in->size(); ++i) {
    if (adjacent && i == first)
      llvm::append_range(out, **joined);
    if (!used[i])
      out.push_back((*in)[i]);
  }
  return out;
}

int64_t sliced(int64_t n, Integer start, Integer end, Integer step) {
  if (n == unknown || !step.known() || step.value <= 0 || start.kind == Integer::Open || end.kind == Integer::Open)
    return unknown;
  auto clip = [&](int64_t v) { return std::clamp<int64_t>(v < 0 ? v + n : v, 0, n); };
  int64_t lo = start.known() ? clip(start.value) : 0, hi = end.known() ? clip(end.value) : n;
  return hi <= lo ? 0 : (hi - lo - 1) / step.value + 1;
}

// Shapes of all results, one entry per result. An empty entry is not derived.
FailureOr<SmallVector<Shape>> infer(const Call &call, StringRef name, StringRef overload) {
  auto op = call.op;
  size_t results = op->getNumResults();
  auto each = [&](Shape shape) { return SmallVector<Shape>(results, shape); };
  auto in = call.first();
  auto dim = [&](size_t extra = 0) { return in ? axisOf(call.integer("dim"), in->size() + extra) : std::nullopt; };

  if (name.consume_front("_foreach_")) {
    auto self = call.operands("self"), other = call.operands("other");
    if (self.size() != results)
      return each({});
    SmallVector<Shape> out;
    for (size_t i = 0; i < results; ++i) {
      SmallVector<Shape> pair{call.shape(self[i])};
      if (overload == "List" && other.size() == results)
        pair.push_back(call.shape(other[i]));
      auto joined = broadcast(op, pair);
      if (failed(joined))
        return failure();
      out.push_back(*joined);
    }
    return out;
  }
  // The destination of an update keeps its extents.
  if ((name.ends_with("_") && !name.ends_with("__")) || name == "scatter" || name == "scatter_add" ||
      name == "index_put" || name == "index_copy" || name == "slice_scatter" || name == "select_scatter")
    return each(in);

  static const llvm::StringSet<> pointwise{
      "add", "sub", "mul", "div", "remainder", "neg", "pow", "exp", "sqrt", "rsqrt", "reciprocal", "abs", "sin", "cos",
      "tanh", "gt", "lt", "le", "ge", "eq", "ne", "relu", "sigmoid", "gelu", "silu", "clamp", "clamp_max",
      "clamp_min", "minimum", "maximum", "log", "logical_not", "logical_or", "logical_and", "bitwise_and",
      "bitwise_or", "bitwise_xor", "logical_xor", "__and__", "__or__", "__xor__", "bitwise_not", "round", "ceil", "floor", "isinf", "isnan", "erf"};
  static const llvm::StringSet<> same{
      "to", "_to_copy", "type_as", "copy", "detach", "alias", "clone", "lift_fresh_copy", "contiguous", "zeros_like",
      "ones_like", "full_like", "triu", "tril", "flip", "cumsum", "cumprod", "softmax", "_softmax", "_log_softmax",
      "log_softmax", "layer_norm", "group_norm", "rms_norm", "sort"};
  if (pointwise.contains(name) || (name == "where" && overload != "default") ||
      ((name == "max" || name == "min") && overload == "other")) {
    SmallVector<Shape> shapes;
    for (Attribute item : op.getBindings()) {
      auto row = dyn_cast<DictionaryAttr>(item);
      auto key = row ? row.getAs<StringAttr>("name") : StringAttr();
      if (key && key.getValue() == "out")
        continue;
      for (Value v : Call::slice(op, row))
        if (isa<ShapedType>(v.getType()))
          shapes.push_back(call.shape(v));
    }
    auto joined = broadcast(op, shapes);
    if (failed(joined))
      return failure();
    return each(*joined);
  }
  if (same.contains(name))
    return each(in);

  if (name == "sum" || name == "mean" || name == "prod" || name == "amin" || name == "amax" || name == "var" ||
      name == "var_mean" || name == "max" || name == "min" || name == "argmax" || name == "argmin")
    return each(reduce(call, in, true));
  if (name == "all" || name == "any")
    return each(reduce(call, in, false));

  if (name == "unsqueeze") {
    if (auto axis = dim(1)) {
      in->insert(in->begin() + *axis, 1);
      return each(in);
    }
    return each({});
  }
  if (name == "squeeze") {
    if (!in)
      return each({});
    SmallVector<bool> chosen(in->size(), !call.binding("dim"));
    if (call.binding("dim")) {
      auto dims = call.integers("dim");
      if (!dims)
        return each({});
      for (Integer d : *dims) {
        auto axis = axisOf(d, std::max<size_t>(in->size(), 1));
        if (!axis)
          return each({});
        if (!in->empty())
          chosen[*axis] = true;
      }
    }
    Extents out;
    for (auto [i, n] : llvm::enumerate(*in)) {
      if (chosen[i] && n == unknown)
        return each({});
      if (!chosen[i] || n != 1)
        out.push_back(n);
    }
    return each(out);
  }
  if (name == "permute") {
    auto dims = call.integers("dims");
    if (!in || !dims || dims->size() != in->size())
      return each({});
    Extents out;
    for (Integer d : *dims) {
      auto axis = axisOf(d, in->size());
      if (!axis)
        return each({});
      out.push_back((*in)[*axis]);
    }
    return each(out);
  }
  if (name == "transpose" && in) {
    auto a = axisOf(call.integer("dim0"), in->size()), b = axisOf(call.integer("dim1"), in->size());
    if (!a || !b)
      return each({});
    std::swap((*in)[*a], (*in)[*b]);
    return each(in);
  }
  if (name == "t") {
    if (in && in->size() == 2)
      std::swap((*in)[0], (*in)[1]);
    return each(in);
  }
  if (name == "reshape" || name == "view" || name == "_unsafe_view")
    return each(overload == "dtype" ? Shape() : reshape(in, call.integers(name == "reshape" ? "shape" : "size")));
  if (name == "as_strided" || name == "zeros" || name == "ones" || name == "full") {
    auto sizes = call.integers("size");
    return each(sizes ? Shape(extents(*sizes)) : Shape());
  }
  if (name == "expand") {
    auto sizes = call.integers("size");
    if (!in || !sizes || sizes->size() < in->size())
      return each({});
    Extents out = extents(*sizes);
    for (auto [i, n] : llvm::enumerate(*in)) {
      size_t j = out.size() - in->size() + i;
      if ((*sizes)[j].known() && (*sizes)[j].value == -1)
        out[j] = n;
      else if (out[j] != unknown && n != unknown && n != 1 && n != out[j])
        return op->emitError("incompatible broadcast extents ") << n << " and " << out[j];
    }
    return each(out);
  }
  if (name == "flatten") {
    if (!in)
      return each({});
    if (in->empty())
      return each(Extents{1});
    auto a = axisOf(call.integer("start_dim"), in->size()), b = axisOf(call.integer("end_dim"), in->size());
    if (!a || !b || *a > *b)
      return each({});
    __int128 count = 1;
    auto middle = ArrayRef(*in).slice(*a, *b - *a + 1);
    for (int64_t n : middle)
      if (count *= n; count > INT64_MAX)
        return each({});
    Extents out(in->begin(), in->begin() + *a);
    out.push_back(known(middle) ? int64_t(count) : unknown);
    out.append(in->begin() + *b + 1, in->end());
    return each(out);
  }
  if (name == "select" || name == "unbind") {
    auto axis = dim();
    if (!axis)
      return each({});
    in->erase(in->begin() + *axis);
    return each(in);
  }
  if (name == "slice" || name == "narrow") {
    auto axis = dim();
    if (!axis)
      return each({});
    int64_t &n = (*in)[*axis];
    n = name == "slice" ? sliced(n, call.integer("start"), call.integer("end"), call.integer("step"))
                        : extent(call.integer("length"));
    return each(in);
  }
  if (name == "split" || name == "split_with_sizes" || name == "chunk") {
    auto axis = dim();
    auto sizes = call.integers(name == "split" ? "split_size" : name == "chunk" ? "chunks" : "split_sizes");
    if (!axis || !sizes)
      return each({});
    int64_t n = (*in)[*axis];
    bool listed = name == "split_with_sizes" || overload == "sizes";
    if (listed ? sizes->size() != results : sizes->size() != 1)
      return each({});
    SmallVector<Shape> out;
    for (size_t i = 0; i < results; ++i) {
      auto part = *in;
      Integer size = (*sizes)[listed ? i : 0];
      if (listed) {
        part[*axis] = extent(size);
      } else if (n == unknown || !size.known() || size.value <= 0) {
        part[*axis] = unknown;
      } else {
        int64_t step = name == "chunk" ? (n + size.value - 1) / size.value : size.value;
        part[*axis] = std::clamp<int64_t>(n - int64_t(i) * step, 0, step);
      }
      out.push_back(part);
    }
    return out;
  }
  if (name == "cat" || name == "stack") {
    bool join = name == "cat";
    SmallVector<Extents> parts;
    for (Value v : call.operands("tensors")) {
      auto shape = call.shape(v);
      if (!shape)
        return each({});
      parts.push_back(*shape);
    }
    // PyTorch ignores an empty vector among tensors of another rank.
    if (join && llvm::any_of(parts, [](auto &s) { return s.size() != 1; }))
      llvm::erase_if(parts, [](auto &s) { return s.size() == 1 && s[0] == 0; });
    if (parts.empty())
      return each({});
    auto axis = axisOf(call.integer("dim"), parts[0].size() + !join);
    if (!axis)
      return each({});
    Extents out = parts[0];
    __int128 total = 0;
    for (const auto &part : parts) {
      if (part.size() != out.size())
        return op->emitError("joined tensors differ in rank");
      for (auto [i, n] : llvm::enumerate(part)) {
        if (join && int64_t(i) == *axis)
          total = n == unknown || total < 0 ? -1 : total + n;
        else if (out[i] == unknown)
          out[i] = n;
        else if (n != unknown && n != out[i])
          return op->emitError("joined tensors differ at axis ") << i;
      }
    }
    if (join)
      out[*axis] = total < 0 || total > INT64_MAX ? unknown : int64_t(total);
    else
      out.insert(out.begin() + *axis, parts.size());
    return each(out);
  }
  if (name == "arange") {
    auto start = call.integer("start"), end = call.integer("end"), step = call.integer("step");
    int64_t lo = start.known() ? start.value : 0, by = step.known() ? step.value : 1;
    if (!end.known() || start.kind == Integer::Open || step.kind == Integer::Open || by == 0)
      return each(Extents{unknown});
    __int128 span = __int128(end.value) - lo, n = by > 0 ? (span + by - 1) / by : (span + by + 1) / by;
    return each(Extents{n < 0 || (span > 0) != (by > 0) ? 0 : n > INT64_MAX ? unknown : int64_t(n)});
  }
  if (name == "scalar_tensor")
    return each(Extents{});
  if (name == "repeat") {
    auto counts = call.integers("repeats");
    if (!in || !counts || counts->size() < in->size())
      return each({});
    Extents out = extents(*counts);
    for (auto [i, n] : llvm::enumerate(*in)) {
      int64_t &d = out[out.size() - in->size() + i];
      __int128 product = __int128(d) * n;
      d = d == unknown || n == unknown || product > INT64_MAX ? unknown : int64_t(product);
    }
    return each(out);
  }
  if (name == "constant_pad_nd" || name == "pad") {
    auto pad = call.integers("pad");
    if (!in || !pad || pad->size() % 2 || pad->size() / 2 > in->size())
      return each({});
    for (size_t i = 0; i < pad->size() / 2; ++i) {
      int64_t &n = (*in)[in->size() - 1 - i];
      Integer lo = (*pad)[2 * i], hi = (*pad)[2 * i + 1];
      __int128 sum = __int128(n) + lo.value + hi.value;
      n = n == unknown || !lo.known() || !hi.known() || sum < 0 || sum > INT64_MAX ? unknown : int64_t(sum);
    }
    return each(in);
  }

  if (name == "mm" || name == "bmm" || name == "matmul" || name == "addmm" || name == "baddbmm") {
    StringRef a = name == "addmm" ? "mat1" : name == "baddbmm" ? "batch1" : "self";
    StringRef b = name == "matmul" ? "other" : name == "addmm" ? "mat2" : name == "baddbmm" ? "batch2" : "mat2";
    return each(matmul(call.shape(a), call.shape(b), op));
  }
  if (name == "linear") {
    auto weight = call.shape("weight");
    if (!in || in->empty() || !weight || weight->empty())
      return each({});
    in->pop_back();
    if (weight->size() == 2)
      in->push_back(weight->front());
    return each(in);
  }
  if (name == "einsum")
    return each(einsum(call));

  if (name == "embedding") {
    auto weight = call.shape("weight"), indices = call.shape("indices");
    if (!weight || weight->size() != 2 || !indices)
      return each({});
    indices->push_back(weight->back());
    return each(indices);
  }
  if (name == "index")
    return each(indexed(call));
  if (name == "index_select") {
    auto axis = dim();
    auto index = call.shape("index");
    if (!axis || !index)
      return each({});
    (*in)[*axis] = index->empty() ? 1 : index->front();
    return each(in);
  }
  if (name == "gather")
    return each(call.shape("index"));
  if (name == "nonzero")
    return each(in ? Shape(Extents{unknown, int64_t(in->size())}) : Shape());
  if (name == "masked_select")
    return each(Extents{unknown});
  if (name == "topk") {
    auto axis = dim();
    if (!axis)
      return each({});
    (*in)[*axis] = extent(call.integer("k"));
    return each(in);
  }

  if (name == "conv1d" || name == "conv2d" || name == "conv3d" || name == "convolution")
    return each(convolution(call));
  if (name == "max_pool2d" || name == "max_pool2d_with_indices" || name == "avg_pool2d")
    return each(pool(call, name != "avg_pool2d"));
  if (name == "adaptive_avg_pool2d" || name == "_adaptive_avg_pool2d") {
    auto sizes = call.integers("output_size");
    if (!in || in->size() < 3 || !sizes || sizes->size() != 2)
      return each({});
    (*in)[in->size() - 2] = extent((*sizes)[0]);
    (*in)[in->size() - 1] = extent((*sizes)[1]);
    return each(in);
  }
  if (name == "native_layer_norm") {
    auto kept = call.integers("normalized_shape");
    if (!in || !kept || kept->size() > in->size())
      return each({});
    auto out = each(in);
    Extents moments = *in;
    std::fill(moments.end() - kept->size(), moments.end(), 1);
    for (size_t i = 1; i < out.size(); ++i)
      out[i] = moments;
    return out;
  }
  if (name == "native_group_norm") {
    if (!in || in->empty() || results != 3)
      return each({});
    auto moments = Extents{in->front(), extent(call.integer("group"))};
    return SmallVector<Shape>{in, moments, moments};
  }
  if (name == "scaled_dot_product_attention") {
    auto q = call.shape("query"), k = call.shape("key"), v = call.shape("value");
    if (!q || !k || !v || q->size() < 2 || k->size() < 2 || v->size() < 2)
      return each({});
    auto batch = broadcast(op, {Shape(Extents(ArrayRef(*q).drop_back(2))), Shape(Extents(ArrayRef(*k).drop_back(2))),
                                Shape(Extents(ArrayRef(*v).drop_back(2)))});
    if (failed(batch))
      return failure();
    if (*batch)
      (*batch)->append({(*q)[q->size() - 2], v->back()});
    return each(*batch);
  }
  return each({});
}

// Integers that later shape arguments use.
std::optional<int64_t> evaluate(const Call &call, StringRef target) {
  if (target.consume_front("torch.ops.aten.")) {
    auto name = target.split('.').first;
    auto in = call.first();
    if (!in)
      return std::nullopt;
    if (name == "sym_size" || name == "size") {
      auto axis = axisOf(call.integer("dim"), in->size());
      if (axis && (*in)[*axis] != unknown)
        return (*in)[*axis];
    }
    if (name == "sym_numel" && known(*in)) {
      __int128 count = 1;
      for (int64_t n : *in)
        if (count *= n; count > INT64_MAX)
          return std::nullopt;
      return int64_t(count);
    }
    return std::nullopt;
  }
  if (!target.consume_front("_operator."))
    return std::nullopt;
  Integer a = call.integer("0"), b = call.integer("1");
  if (!a.known() || (target != "neg" && !b.known()))
    return std::nullopt;
  __int128 x = a.value, y = b.value, out;
  if (target == "neg")
    out = -x;
  else if (target == "add")
    out = x + y;
  else if (target == "sub")
    out = x - y;
  else if (target == "mul")
    out = x * y;
  else if ((target == "floordiv" || target == "mod") && y != 0) {
    __int128 q = x / y - (x % y != 0 && (x < 0) != (y < 0));
    out = target == "mod" ? x - q * y : q;
  } else
    return std::nullopt;
  return out < INT64_MIN || out > INT64_MAX ? std::nullopt : std::optional(int64_t(out));
}
} // namespace

LogicalResult Propagation::torchShapes(source::TorchOp op) {
  Call call{*this, op};
  StringRef target = op.getTarget();
  if (op->getNumResults() == 1 && op->getResult(0).getType().isSignlessInteger(64)) {
    if (auto n = evaluate(call, target)) {
      auto &fact = at(op->getResult(0));
      fact.constant = Extents{*n};
      fact.integers = IntegerBounds{*n, *n};
    }
    return success();
  }
  SmallVector<Shape> derived(op->getNumResults());
  if (StringRef name = target; name.consume_front("torch.ops.aten.")) {
    auto shapes = infer(call, name.split('.').first, name.split('.').second);
    if (failed(shapes))
      return failure();
    derived = std::move(*shapes);
  }
  Builder b(module);
  for (auto [i, v] : llvm::enumerate(op->getResults())) {
    if (!isa<ShapedType>(v.getType()))
      continue;
    if (derived[i] && failed(refine(v, *derived[i])))
      return failure();
    // What only the archive states stays an obligation.
    auto info = i < op.getResultsInfo().size() ? dyn_cast<DictionaryAttr>(op.getResultsInfo()[i]) : DictionaryAttr();
    auto sizes = info ? info.getAs<ArrayAttr>("sizes") : ArrayAttr();
    const auto &shape = at(v).shape;
    if (!sizes || !shape || sizes.size() != shape->size())
      continue;
    for (auto [axis, item] : llvm::enumerate(sizes)) {
      auto size = dyn_cast<DictionaryAttr>(item);
      auto expr = size ? size.getAs<DictionaryAttr>("as_expr") : DictionaryAttr();
      auto text = expr ? expr.getAs<StringAttr>("expr_str") : StringAttr();
      if (!text || (*shape)[axis] == unknown || (derived[i] && (*derived[i])[axis] != unknown))
        continue;
      facts.guards.push_back(b.getDictionaryAttr({b.getNamedAttr("value", b.getI64IntegerAttr(index.ids.at(v))),
                                                  b.getNamedAttr("axis", b.getI64IntegerAttr(axis)),
                                                  b.getNamedAttr("expression", text),
                                                  b.getNamedAttr("rule", b.getStringAttr("export-extent"))}));
    }
  }
  return success();
}
} // namespace tspc::ir
