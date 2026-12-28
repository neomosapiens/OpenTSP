// Express exported ATen applications through the ONNX operators that the
// compiler evaluates and lowers. Every rule below states one operator's
// definition. An overload or argument without an exact definition here is
// left alone, so that a later stage reports it by its own name.
#include "ExportFields.h"
#include "tspc/Source/Torch.h"
#include "Functions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "onnx/defs/parser.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include <cmath>
#include <map>
#include <numeric>

using namespace mlir;
namespace tspc::source {
namespace {
using namespace export_detail;
using Name = std::string;
using Names = SmallVector<Name>;
using Ints = SmallVector<int64_t>;
constexpr int revision = 26;

// Operators that only have a definition here. The device lowers all others that `define` states also directly.
const llvm::StringSet<> &definitions() {
  static const llvm::StringSet<> names{
      "acos", "acosh", "asin", "asinh", "atan", "atanh", "cosh", "sinh", "tan", "exp2", "expm1", "log1p", "log2",
      "log10", "logaddexp", "sign", "sgn", "signbit", "trunc", "fmod", "fmax", "fmin", "copysign", "atan2", "hypot",
      "erfinv", "elu", "leaky_relu", "hardtanh", "__lshift__", "__rshift__", "bitwise_left_shift",
      "bitwise_right_shift", "aminmax", "linalg_vector_norm", "_cdist_forward", "_trilinear", "cummax", "cummin",
      "logcumsumexp", "median", "kthvalue", "scatter_reduce", "unfold", "diagonal", "diagonal_scatter", "empty", "tril_indices",
      "triu_indices", "bucketize", "searchsorted", "histc", "bincount", "max_pool2d_with_indices",
      "max_pool3d_with_indices", "avg_pool3d", "addbmm",
      "adaptive_max_pool2d", "adaptive_max_pool3d", "_adaptive_avg_pool2d", "_adaptive_avg_pool3d", "adaptive_avg_pool3d",
      "frexp", "nextafter", "lgamma", "digamma", "gcd", "_unique2", "unique_dim", "unique_consecutive", "masked_scatter",
      "index_reduce", "logsumexp"};
  return names;
}

// The application has a form that these definitions do not cover.
struct Uncovered {};

template <typename Range> std::string commas(const Range &items) {
  std::string out;
  llvm::raw_string_ostream os(out);
  llvm::interleaveComma(items, os);
  return out;
}

class Expansion {
  TorchOp op;
  OpBuilder b;
  std::string body, stem;
  std::map<Name, Value> inputs;
  UniqueDimOrder uniqueDimOrder;
  unsigned next = 0;

public:
  explicit Expansion(TorchOp op, UniqueDimOrder uniqueDimOrder = UniqueDimOrder::PyTorchCpu)
      : op(op), b(op), uniqueDimOrder(uniqueDimOrder) {
    auto names = op.getOutputNames();
    stem = names.empty() ? "torch" : mlir::cast<StringAttr>(names[0]).str();
  }

  // --- Emission -----------------------------------------------------------
  Name emit(StringRef kind, ArrayRef<Name> args, const std::string &attrs = "") {
    return emitMany(kind, args, 1, attrs)[0];
  }
  Names emitMany(StringRef kind, ArrayRef<Name> args, unsigned results, const std::string &attrs = "") {
    Names out;
    for (unsigned i = 0; i < results; ++i)
      out.push_back(fresh());
    body += commas(out) + " = " + kind.str() + (attrs.empty() ? "" : " <" + attrs + ">") + " (";
    for (auto [i, arg] : llvm::enumerate(args))
      body += (i ? ", " : "") + ("\"" + arg + "\"");
    body += ")\n";
    return out;
  }
  Name fresh() { return stem + "__" + std::to_string(next++); }
  Name ints(ArrayRef<int64_t> values) {
    return emit("Constant", {}, "value = int64[" + std::to_string(values.size()) + "] {" + commas(values) + "}");
  }
  Name index(int64_t value) { return emit("Constant", {}, "value = int64 {" + std::to_string(value) + "}"); }
  Name cast(const Name &x, Type to) {
    return emit("Cast", {x}, "to = " + std::to_string(elementCode(to)));
  }
  Name to(const Name &x, Type from, Type want) { return from == want ? x : cast(x, want); }
  Name number(double value, Type type) {
    if (type.isSignlessInteger(64) && value == std::floor(value) && std::abs(value) <= 9007199254740992.0)
      return index(int64_t(value));
    std::string text;
    if (std::isnan(value)) {
      text = "nan";
    } else if (std::isinf(value)) {
      text = value < 0 ? "-inf" : "inf";
    } else {
      char buffer[40];
      snprintf(buffer, sizeof buffer, "%.17e", value);
      text = buffer;
    }
    return to(emit("Constant", {}, "value = double {" + text + "}"), b.getF64Type(), type);
  }

  // --- Arguments ----------------------------------------------------------
  DictionaryAttr row(StringRef name) {
    for (Attribute item : op.getBindings())
      if (auto entry = dyn_cast<DictionaryAttr>(item))
        if (auto key = entry.getAs<StringAttr>("name"); key && key.getValue() == name)
          return entry;
    return {};
  }
  ValueRange operands(StringRef name) {
    auto entry = row(name);
    auto span = entry ? entry.getAs<DenseI64ArrayAttr>("operands") : DenseI64ArrayAttr();
    return span ? ValueRange(op->getOperands().slice(span[0], span[1])) : ValueRange();
  }
  DictionaryAttr value(StringRef name) {
    auto entry = row(name);
    auto spec = entry ? entry.getAs<DictionaryAttr>("value") : DictionaryAttr();
    return spec && !spec.contains("as_none") ? spec : DictionaryAttr();
  }
  bool has(StringRef name) { return bool(value(name)); }

  Name use(Value v) {
    if (!isa<TensorType>(v.getType()))
      v = wrap(v);
    auto name = definitionName(v);
    if (!name)
      throw Uncovered();
    auto [it, fresh] = inputs.emplace(name.str(), v);
    if (!fresh && it->second != v)
      throw Uncovered();
    return name.str();
  }
  // A Python number becomes a scalar tensor.
  Value wrap(Value v) {
    auto symbol = definitionName(v);
    Type type = v.getType();
    StringRef kind = type.isSignlessInteger(64) ? "as_sym_int" : type.isF64() ? "as_sym_float" : "";
    if (!symbol || kind.empty())
      throw Uncovered();
    auto entry = [&](StringRef key, Attribute a) { return b.getDictionaryAttr({b.getNamedAttr(key, a)}); };
    auto argument = [&](StringRef key, int64_t kind, DictionaryAttr a) -> Attribute {
      return b.getDictionaryAttr({b.getNamedAttr("arg", a), b.getNamedAttr("kind", b.getI64IntegerAttr(kind)),
                                  b.getNamedAttr("name", b.getStringAttr(key))});
    };
    int64_t code = type.isF64() ? 8 : 5;
    return torch("torch.ops.aten.scalar_tensor.default", {v},
                 {argument("s", 1, entry(kind, entry("as_name", symbol))),
                  argument("dtype", 2, entry("as_scalar_type", b.getI64IntegerAttr(code)))},
                 metadata(code, {}), RankedTensorType::get({}, type), fresh());
  }
  DictionaryAttr metadata(int64_t code, ArrayRef<Attribute> sizes) {
    return b.getDictionaryAttr({b.getNamedAttr("dtype", b.getI64IntegerAttr(code)),
                                b.getNamedAttr("sizes", b.getArrayAttr(sizes))});
  }
  Value torch(StringRef target, ValueRange args, ArrayRef<Attribute> spec, DictionaryAttr info, Type type,
              const Name &name) {
    auto actual = b.getArrayAttr(spec);
    auto bound = resolveTorch(b, target, actual, 1);
    auto call = TorchOp::create(b, op->getLoc(), type, args, target, actual, b.getArrayAttr({info}), bound.references,
                                b.getStrArrayAttr({name}), bound.parameters, bound.effects, 0);
    auto reference = b.getDictionaryAttr({b.getNamedAttr("name", b.getStringAttr(name))});
    call->setAttr("result_tree", b.getArrayAttr({b.getDictionaryAttr({b.getNamedAttr("as_tensor", reference)})}));
    return call.getResult(0);
  }

  Value operand(StringRef name) {
    auto values = operands(name);
    if (values.size() != 1)
      throw Uncovered();
    return values[0];
  }
  Name tensor(StringRef name) { return use(operand(name)); }
  static Type element(Value v) { return getElementTypeOrSelf(v); }
  static RankedTensorType shaped(Value v) {
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!type)
      throw Uncovered();
    return type;
  }
  Name tensor(StringRef name, Type want) {
    Value v = operand(name);
    return to(use(v), element(v), want);
  }

  std::optional<double> literal(StringRef name) {
    auto entry = row(name);
    if (!entry)
      return std::nullopt;
    auto spec = entry.getAs<DictionaryAttr>("value");
    if (!spec) {
      auto text = entry.getAs<StringAttr>("default");
      double out;
      if (!text || text.getValue() == "None")
        return std::nullopt;
      if (text.getValue() == "True" || text.getValue() == "False")
        return text.getValue() == "True";
      if (text.getValue().getAsDouble(out))
        throw Uncovered();
      return out;
    }
    if (spec.contains("as_none"))
      return std::nullopt;
    if (auto n = spec.getAs<IntegerAttr>("as_int")) {
      if (std::abs(double(n.getInt())) > 9007199254740992.0)
        throw Uncovered(); // Not exact as a double.
      return double(n.getInt());
    }
    if (auto flag = spec.getAs<BoolAttr>("as_bool"))
      return flag.getValue();
    if (auto x = spec.getAs<FloatAttr>("as_float"))
      return x.getValueAsDouble();
    if (auto n = spec.getAs<IntegerAttr>("as_float"))
      return double(n.getInt());
    throw Uncovered();
  }
  double constant(StringRef name, double fallback) { return literal(name).value_or(fallback); }
  bool flag(StringRef name) { return constant(name, 0) != 0; }
  int64_t integer(StringRef name, int64_t fallback) {
    if (auto spec = value(name))
      if (auto n = spec.getAs<IntegerAttr>("as_int"))
        return n.getInt();
    double x = constant(name, double(fallback));
    if (x != std::floor(x))
      throw Uncovered();
    return int64_t(x);
  }
  // A tensor or a Python number, as a tensor of the requested element type.
  Name scalar(StringRef name, Type want) {
    auto values = operands(name);
    if (values.size() == 1)
      return to(use(values[0]), element(values[0]), want);
    auto x = literal(name);
    if (!x)
      throw Uncovered();
    return number(*x, want);
  }
  std::optional<Ints> list(StringRef name) {
    auto entry = row(name);
    if (!entry)
      return std::nullopt;
    auto spec = entry.getAs<DictionaryAttr>("value");
    Ints out;
    if (!spec) {
      auto text = entry.getAs<StringAttr>("default");
      if (!text || text.getValue() == "None")
        return std::nullopt;
      StringRef body = text.getValue();
      bool list = body.consume_front("[") && body.consume_back("]");
      SmallVector<StringRef> items;
      body.split(items, ',', -1, false);
      for (StringRef item : items)
        if (item.trim().getAsInteger(10, out.emplace_back()))
          throw Uncovered();
      (void)list;
      return out;
    }
    if (spec.contains("as_none"))
      return std::nullopt;
    if (auto items = spec.getAs<ArrayAttr>("as_ints")) {
      for (Attribute item : items)
        out.push_back(mlir::cast<IntegerAttr>(item).getInt());
      return out;
    }
    if (auto n = spec.getAs<IntegerAttr>("as_int"))
      return Ints{n.getInt()};
    if (auto items = spec.getAs<ArrayAttr>("as_sym_ints")) {
      for (Attribute item : items) {
        auto n = mlir::cast<DictionaryAttr>(item).getAs<IntegerAttr>("as_int");
        if (!n)
          throw Uncovered();
        out.push_back(n.getInt());
      }
      return out;
    }
    throw Uncovered();
  }
  // The list as an int64 vector, with values that are known only at run time.
  Name vector(StringRef name) {
    auto spec = value(name);
    if (!spec)
      throw Uncovered();
    auto items = spec.getAs<ArrayAttr>("as_sym_ints");
    if (!items)
      return ints(*list(name));
    auto values = operands(name);
    Names parts;
    size_t used = 0;
    for (Attribute item : items) {
      if (auto n = mlir::cast<DictionaryAttr>(item).getAs<IntegerAttr>("as_int"))
        parts.push_back(ints({n.getInt()}));
      else
        parts.push_back(unsqueeze(use(values[used++]), {0}));
    }
    return parts.empty() ? ints({}) : emit("Concat", parts, "axis = 0");
  }
  Ints spread(StringRef name, size_t count) {
    auto out = list(name);
    if (!out || out->empty() || (out->size() != 1 && out->size() != count))
      throw Uncovered();
    out->resize(count, out->front());
    return *out;
  }
  static int64_t axis(int64_t dim, int64_t rank) {
    if (dim < -rank || dim >= rank)
      throw Uncovered();
    return dim < 0 ? dim + rank : dim;
  }
  int64_t dim(StringRef name, int64_t rank, int64_t fallback = 0) {
    return rank ? axis(integer(name, fallback), rank) : 0;
  }
  // The axes of a reduction. Without the argument it covers all of them.
  Ints axes(int64_t rank) {
    auto dims = row("dim") ? list("dim") : std::nullopt;
    Ints out;
    if (!dims || dims->empty()) {
      out.resize(rank);
      std::iota(out.begin(), out.end(), 0);
      return out;
    }
    for (int64_t d : *dims)
      if (rank)
        out.push_back(axis(d, rank));
    return out;
  }

  // --- Small definitions --------------------------------------------------
  Name unsqueeze(const Name &x, ArrayRef<int64_t> at) { return at.empty() ? x : emit("Unsqueeze", {x, ints(at)}); }
  Name squeeze(const Name &x, ArrayRef<int64_t> at) { return at.empty() ? x : emit("Squeeze", {x, ints(at)}); }
  Name shape(const Name &x) { return emit("Shape", {x}); }
  Name flat(const Name &x) { return emit("Reshape", {x, ints({-1})}); }
  Name permute(const Name &x, ArrayRef<int64_t> order) {
    if (llvm::is_sorted(order))
      return x;
    return emit("Transpose", {x}, "perm = [" + commas(order) + "]");
  }
  Name swapLast(const Name &x, int64_t rank) {
    Ints order(rank);
    std::iota(order.begin(), order.end(), 0);
    std::swap(order[rank - 1], order[rank - 2]);
    return permute(x, order);
  }
  Name reduce(StringRef kind, const Name &x, ArrayRef<int64_t> at, bool keep) {
    if (at.empty())
      return x;
    return emit(kind, {x, ints(at)}, "keepdims = " + std::to_string(int(keep)));
  }
  Name table(ArrayRef<int64_t> values, ArrayRef<int64_t> dims) { return emit("Reshape", {ints(values), ints(dims)}); }
  // The type for a definition of several steps, so that a narrow result is rounded once.
  Type working(Type type) { return type.isF16() || type.isBF16() ? Type(b.getF32Type()) : type; }
  // True where the sign bit is set, also for -0.0 and NaN.
  Name negative(const Name &x, Type type) {
    if (!isa<FloatType>(type))
      return type.isInteger(1) ? emit("Xor", {x, x}) : emit("Less", {x, number(0, type)});
    if (type.isF16())
      return negative(to(x, type, b.getF32Type()), b.getF32Type());
    Type bits = b.getIntegerType(type.getIntOrFloatBitWidth());
    return emit("Less", {emit("BitCast", {x}, "to = " + std::to_string(elementCode(bits))), number(0, bits)});
  }
  Name copysign(const Name &x, const Name &sign, Type type) {
    Name size = emit("Abs", {x});
    return emit("Where", {negative(sign, type), emit("Neg", {size}), size});
  }
  // log(1 + x). The quotient corrects the rounding of the sum.
  Name log1p(const Name &x, Type type) {
    Name unit = number(1, type), sum = emit("Add", {x, unit});
    Name y = emit("Mul", {emit("Log", {sum}), emit("Div", {x, emit("Sub", {sum, unit})})});
    y = emit("Where", {emit("Equal", {sum, number(INFINITY, type)}), sum, y});
    return emit("Where", {emit("Equal", {sum, unit}), x, y});
  }
  // exp(x) - 1 = tanh(x / 2) (exp(x) + 1), which does not cancel near zero.
  Name expm1(const Name &x, Type type) {
    return emit("Mul", {emit("Tanh", {emit("Mul", {x, number(0.5, type)})}),
                        emit("Add", {emit("Exp", {x}), number(1, type)})});
  }
  Name polynomial(const Name &x, ArrayRef<double> highestFirst, Type type) {
    Name y = number(highestFirst.front(), type);
    for (double c : highestFirst.drop_front())
      y = emit("Add", {emit("Mul", {y, x}), number(c, type)});
    return y;
  }
  Name norm(const Name &x, double order, ArrayRef<int64_t> at, bool keep, Type type) {
    Name size = emit("Abs", {x});
    if (order == 0)
      return reduce("ReduceSum", cast(emit("Not", {emit("Equal", {x, number(0, type)})}), type), at, keep);
    if (std::isinf(order))
      return reduce(order > 0 ? "ReduceMax" : "ReduceMin", size, at, keep);
    if (at.empty())
      return size;
    if (order == 1)
      return reduce("ReduceSum", size, at, keep);
    if (order == 2)
      return reduce("ReduceL2", x, at, keep);
    Name sum = reduce("ReduceSum", emit("Pow", {size, number(order, type)}), at, keep);
    return emit("Pow", {sum, number(1 / order, type)});
  }
  // For each position of the last axis, the elements up to it: [..., 1, n] and a mask of [n, n].
  std::pair<Name, Name> prefixes(const Name &x, int64_t rank) {
    Name n = emit("Slice", {shape(x), ints({rank - 1}), ints({rank})});
    Name ones = emit("Expand", {index(1), emit("Concat", {n, n}, "axis = 0")});
    return {unsqueeze(x, {-2}), cast(emit("Trilu", {ones}, "upper = 0"), b.getI1Type())};
  }
  Name extent(Value v, int64_t at) {
    int64_t n = shaped(v).getDimSize(at);
    return ShapedType::isDynamic(n) ? emit("Gather", {shape(use(v)), index(at)}, "axis = 0") : index(n);
  }

  // Positions along one axis that select or update a regular slice.
  Name span(Value x, int64_t at) {
    auto all = emit("Range", {index(0), extent(x, at), index(1)});
    auto bound = [&](StringRef name, int64_t fallback) {
      auto values = operands(name);
      return values.empty() ? ints({integer(name, fallback)}) : unsqueeze(use(values[0]), {0});
    };
    return emit("Slice", {all, bound("start", 0), bound("end", INT64_MAX >> 11), ints({0}), ints({integer("step", 1)})});
  }

  // Indices over several axes. `order` moves these axes to the front and
  // `restore` returns the joined result to the position that PyTorch uses.
  struct Selection {
    Name tuple;
    Ints order, restore;
    int64_t joined;
  };
  Selection select(ArrayRef<std::pair<int64_t, Value>> indices, int64_t rank) {
    int64_t joined = 0;
    SmallVector<std::pair<int64_t, Name>> parts;
    std::optional<Name> common;
    for (auto [at, v] : indices) {
      auto type = shaped(v);
      Name name = to(use(v), type.getElementType(), b.getI64Type());
      if (type.getElementType().isInteger(1)) {
        if (indices.size() != 1)
          throw Uncovered();
        // A mask selects the coordinates of its nonzero elements.
        Name points = emit("NonZero", {use(v)});
        for (int64_t i = 0; i < type.getRank(); ++i)
          parts.push_back({at + i, emit("Gather", {points, index(i)}, "axis = 0")});
        joined = 1;
        break;
      }
      parts.push_back({at, name});
      joined = std::max(joined, type.getRank());
      Name zero = emit("Sub", {name, name});
      common = common ? emit("Add", {*common, zero}) : zero;
    }
    Selection out;
    out.joined = joined;
    Names columns;
    llvm::SmallDenseSet<int64_t> chosen;
    for (auto &[at, name] : parts) {
      columns.push_back(unsqueeze(parts.size() > 1 && common ? emit("Add", {name, *common}) : name, {-1}));
      out.order.push_back(at);
      chosen.insert(at);
    }
    out.tuple = columns.size() == 1 ? columns[0] : emit("Concat", columns, "axis = -1");
    bool adjacent = out.order.back() - out.order.front() + 1 == int64_t(out.order.size());
    int64_t before = adjacent ? out.order.front() : 0;
    for (int64_t i = 0; i < rank; ++i)
      if (!chosen.contains(i))
        out.order.push_back(i);
    // [joined, before, after] -> [before, joined, after]
    int64_t total = joined + rank - int64_t(parts.size());
    for (int64_t i = 0; i < before; ++i)
      out.restore.push_back(joined + i);
    for (int64_t i = 0; i < joined; ++i)
      out.restore.push_back(i);
    for (int64_t i = joined + before; i < total; ++i)
      out.restore.push_back(i);
    return out;
  }
  static Ints inverse(ArrayRef<int64_t> order) {
    Ints out(order.size());
    for (auto [i, at] : llvm::enumerate(order))
      out[at] = i;
    return out;
  }
  Name gather(const Name &x, const Selection &at) {
    return permute(emit("GatherND", {permute(x, at.order), at.tuple}), at.restore);
  }
  // `source` broadcasts to the shape that the same selection reads.
  Name write(const Name &x, const Selection &at, const Name &source, bool add) {
    Name front = permute(x, at.order);
    Name read = emit("GatherND", {front, at.tuple});
    Name placed = emit("Expand", {source, shape(permute(read, at.restore))});
    Name updated = emit("ScatterND", {front, at.tuple, permute(placed, inverse(at.restore))},
                        std::string("reduction = \"") + (add ? "add" : "none") + "\"");
    return permute(updated, inverse(at.order));
  }
  SmallVector<std::pair<int64_t, Value>> indexed() {
    auto spec = value("indices");
    if (!spec)
      throw Uncovered();
    SmallVector<std::pair<int64_t, Value>> out;
    auto values = operands("indices");
    auto holes = spec.getAs<ArrayAttr>("as_optional_tensors");
    int64_t at = 0;
    size_t used = 0;
    for (size_t i = 0, n = holes ? holes.size() : values.size(); i < n; ++i) {
      if (holes && mlir::cast<DictionaryAttr>(holes[i]).contains("as_none")) {
        ++at;
        continue;
      }
      Value v = values[used++];
      out.push_back({at, v});
      at += element(v).isInteger(1) ? shaped(v).getRank() : 1;
    }
    if (out.empty())
      throw Uncovered();
    return out;
  }

  // The dimensions of `x` that the mask covers, one axis for each mask axis.
  Name covered(const Name &x, int64_t at, int64_t rank) {
    return emit("Slice", {shape(x), ints({at}), ints({at + rank})});
  }
  // x[mask], where the mask covers the axes from `at` on and the result has one axis in their place.
  Name masked(Value x, int64_t at, Value mask) {
    Name data = use(x);
    int64_t span = shaped(mask).getRank(), rank = shaped(x).getRank();
    if (!span)
      throw Uncovered();
    Name keep = flat(emit("Expand", {use(mask), covered(data, at, span)}));
    if (span > 1) {
      // Not -1, which cannot stand beside an empty axis.
      Name joined = emit("ReduceProd", {covered(data, at, span)}, "keepdims = 1");
      data = emit("Reshape", {data, emit("Concat", {covered(data, 0, at), joined, covered(data, at + span, rank)},
                                         "axis = 0")}, "allowzero = 1");
    }
    return emit("Compress", {data, keep}, "axis = " + std::to_string(at));
  }
  // x[mask] = value, for a value that does not depend on the number of selected elements.
  std::optional<Name> fill(Value x, int64_t at, Value mask, Value value, Type type, bool add) {
    int64_t span = shaped(mask).getRank(), after = shaped(x).getRank() - at - span;
    int64_t count = shaped(value).getRank() - 1 - after;
    Name to = use(value);
    if (element(value) != type || !span || (count >= 0 && shaped(value).getDimSize(count) != 1))
      return std::nullopt;
    Ints ones;
    for (int64_t i = 0; i < span; ++i)
      ones.push_back(std::max<int64_t>(count, 0) + i);
    if (count >= 0)
      to = unsqueeze(squeeze(to, {count}), ones);
    Ints trailing;
    for (int64_t i = 0; i < after; ++i)
      trailing.push_back(-1 - i);
    Name keep = unsqueeze(use(mask), trailing), data = use(x);
    return emit("Where", {keep, add ? emit("Add", {data, to}) : to, data});
  }

  Name convolve(bool general) {
    Value x = operand("input"), w = operand("weight");
    Type type = element(x);
    int64_t spatial = shaped(w).getRank() - 2, rank = shaped(x).getRank();
    if (spatial < 1 || (rank != spatial + 2 && rank != spatial + 1))
      throw Uncovered();
    Ints stride = spread("stride", spatial), dilation = spread("dilation", spatial), pads(2 * spatial);
    auto padding = value("padding");
    if (auto mode = padding ? padding.getAs<StringAttr>("as_string") : StringAttr()) {
      for (int64_t i = 0; i < spatial && mode.getValue() == "same"; ++i) {
        int64_t kernel = shaped(w).getDimSize(2 + i);
        if (ShapedType::isDynamic(kernel))
          throw Uncovered();
        int64_t total = dilation[i] * (kernel - 1);
        pads[i] = total / 2;
        pads[spatial + i] = total - total / 2;
      }
    } else {
      auto text = row("padding").getAs<StringAttr>("default");
      if (!padding && text && text.getValue().contains("valid"))
        ;
      else
        for (auto [i, p] : llvm::enumerate(spread("padding", spatial)))
          pads[i] = pads[spatial + i] = p;
    }
    bool transposed = general && flag("transposed");
    std::string attrs = "strides = [" + commas(stride) + "], dilations = [" + commas(dilation) + "], pads = [" +
                        commas(pads) + "], group = " + std::to_string(integer("groups", 1));
    if (transposed)
      attrs += ", output_padding = [" + commas(spread("output_padding", spatial)) + "]";
    bool single = rank == spatial + 1;
    Names args{single ? unsqueeze(use(x), {0}) : use(x), tensor("weight", type)};
    if (has("bias"))
      args.push_back(tensor("bias", type));
    Name y = emit(transposed ? "ConvTranspose" : "Conv", args, attrs);
    return single ? squeeze(y, {0}) : y;
  }

  std::string window(bool dilated, size_t spatial) {
    Ints kernel = spread("kernel_size", spatial);
    auto given = list("stride");
    Ints stride = given && !given->empty() ? spread("stride", spatial) : kernel;
    Ints pads = spread("padding", spatial);
    pads.append(Ints(pads));
    std::string attrs = "kernel_shape = [" + commas(kernel) + "], strides = [" + commas(stride) + "], pads = [" +
                        commas(pads) + "], ceil_mode = " + std::to_string(int(flag("ceil_mode")));
    if (dilated)
      attrs += ", dilations = [" + commas(spread("dilation", spatial)) + "]";
    return attrs;
  }
  // The sums of all windows, divided by one stated number. Explicit zeros complete each window.
  Name overridden(const Name &x, size_t spatial, Type type) {
    Ints kernel = spread("kernel_size", spatial), before = spread("padding", spatial), after = before, at;
    auto given = list("stride");
    Ints stride = given && !given->empty() ? spread("stride", spatial) : kernel;
    auto from = shaped(op->getOperand(0)), to = shaped(op->getResult(0));
    double count = 1;
    for (size_t i = 0; i < spatial; ++i) {
      int64_t axis = from.getRank() - int64_t(spatial - i), in = from.getDimSize(axis), out = to.getDimSize(axis);
      if (flag("ceil_mode")) {
        if (ShapedType::isDynamic(in) || ShapedType::isDynamic(out))
          throw Uncovered();
        after[i] += std::max<int64_t>(0, (out - 1) * stride[i] + kernel[i] - (in + 2 * before[i]));
      }
      at.push_back(-int64_t(spatial - i));
      count *= double(kernel[i]);
    }
    before.append(after);
    Name y = emit("AveragePool", {emit("Pad", {x, ints(before), number(0, type), ints(at)})},
                  "kernel_shape = [" + commas(kernel) + "], strides = [" + commas(stride) + "]");
    return emit("Mul", {y, number(count / constant("divisor_override", 1), type)});
  }

  // Weights of the variable windows of adaptive average pooling.
  Name averages(int64_t in, int64_t out, Type type) {
    if (ShapedType::isDynamic(in) || in <= 0 || out <= 0 || in * out > 1 << 20)
      throw Uncovered();
    SmallVector<std::string> cells;
    for (int64_t i = 0; i < out; ++i) {
      int64_t lo = i * in / out, hi = ((i + 1) * in + out - 1) / out;
      for (int64_t j = 0; j < in; ++j) {
        char buffer[40];
        snprintf(buffer, sizeof buffer, "%.17e", j >= lo && j < hi ? 1.0 / double(hi - lo) : 0.0);
        cells.push_back(buffer);
      }
    }
    return to(emit("Constant", {}, "value = double[" + std::to_string(out) + "," + std::to_string(in) + "] {" +
                                       commas(cells) + "}"),
              b.getF64Type(), type);
  }

  // Maxima of the variable windows of adaptive pooling, and their positions in the flat input plane.
  Names adaptiveMaxima(int64_t spatial, Type type) {
    Value x = operand("self");
    int64_t rank = shaped(x).getRank(), cells = 1, width = 1, plane = 1;
    Ints out = spread("output_size", spatial), in = llvm::to_vector(shaped(x).getShape().take_back(spatial));
    for (int64_t i = 0; i < spatial; ++i) {
      if (rank <= spatial || in[i] <= 0 || out[i] <= 0)
        throw Uncovered();
      cells *= out[i], plane *= in[i];
      width *= (in[i] + out[i] - 1) / out[i] + 1;
    }
    if (cells * width > 1 << 20)
      throw Uncovered();
    Ints where;
    for (int64_t cell = 0; cell < cells; ++cell) {
      Ints window{0};
      for (int64_t i = 0, rest = cells; i < spatial; ++i) {
        rest /= out[i];
        int64_t at = cell / rest % out[i], lo = at * in[i] / out[i], hi = ((at + 1) * in[i] + out[i] - 1) / out[i];
        Ints wider;
        for (int64_t base : window)
          for (int64_t j = lo; j < hi; ++j)
            wider.push_back(base * in[i] + j);
        window = std::move(wider);
      }
      // A repeated position does not change the maximum or its first occurrence.
      window.resize(width, window.back());
      where.append(window);
    }
    int64_t lead = rank - spatial;
    Name flatPlane = emit("Reshape", {use(x), emit("Concat", {covered(use(x), 0, lead), ints({plane})}, "axis = 0")});
    Name windows = emit("Gather", {flatPlane, table(where, {cells, width})}, "axis = " + std::to_string(lead));
    Name shapeOut = emit("Concat", {covered(use(x), 0, lead), ints(out)}, "axis = 0");
    Name best = reduce("ReduceMax", windows, {-1}, false);
    Ints starts;
    for (int64_t cell = 0; cell < cells; ++cell)
      starts.push_back(cell * width);
    Name first = emit("ArgMax", {windows}, "axis = -1, keepdims = 0");
    if (isa<FloatType>(type)) {
      // PyTorch's kernel takes a value if it is greater or NaN: the window's last NaN, else its first maximum.
      Ints step;
      for (int64_t j = 1; j <= width; ++j)
        step.push_back(j);
      Name nan = emit("IsNaN", {windows});
      Name last = reduce("ReduceMax", emit("Where", {nan, ints(step), ints({0})}), {-1}, false);
      Name found = emit("Greater", {last, ints({0})});
      first = emit("Where", {found, emit("Sub", {last, ints({1})}), first});
      best = emit("Where", {found, number(std::nan(""), type), best});
    }
    Name slot = emit("Add", {first, ints(starts)});
    Names results{emit("Reshape", {best, shapeOut})};
    if (op->getNumResults() == 2)
      results.push_back(emit("Reshape", {emit("Gather", {ints(where), slot}, "axis = 0"), shapeOut}));
    return results;
  }

  // --- Bits of floating-point numbers --------------------------------------
  Type bitsOf(Type type) { return b.getIntegerType(type.getIntOrFloatBitWidth()); }
  Name word(int64_t value, Type bits) {
    unsigned width = bits.getIntOrFloatBitWidth();
    return emit("Constant", {}, "value = int" + std::to_string(width) + " {" + std::to_string(value) + "}");
  }
  Name bitcast(const Name &x, Type to) { return emit("BitCast", {x}, "to = " + std::to_string(elementCode(to))); }
  Name special(const Name &x, Type type) { // zero, infinite or NaN
    return emit("Or", {emit("Or", {emit("Equal", {x, number(0, type)}), emit("IsInf", {x})}), emit("IsNaN", {x})});
  }
  // C's frexp in binary32 or binary64: x = m 2^e with 0.5 <= |m| < 1; zeros, infinities and NaN give (x, 0).
  std::pair<Name, Name> fraction(const Name &x, Type type) {
    bool dbl = type.isF64();
    Type bits = bitsOf(type);
    int64_t mantissa = dbl ? 52 : 23, bias = dbl ? 1022 : 126;
    int64_t field = dbl ? int64_t(0x7ff0000000000000ULL) : 0x7f800000;
    int64_t rest = dbl ? int64_t(0x800fffffffffffffULL) : int64_t(int32_t(0x807fffffU));
    // A subnormal number is first made normal by an exact scale of 2^64.
    Name tiny = emit("Less", {emit("Abs", {x}), number(dbl ? 0x1p-1022 : 0x1p-126, type)});
    Name raw = bitcast(emit("Where", {tiny, emit("Mul", {x, number(0x1p64, type)}), x}), bits);
    Name e = emit("Sub", {emit("Div", {emit("BitwiseAnd", {raw, word(field, bits)}), word(int64_t(1) << mantissa, bits)}),
                          emit("Where", {tiny, word(bias + 64, bits), word(bias, bits)})});
    Name m = bitcast(emit("BitwiseOr", {emit("BitwiseAnd", {raw, word(rest, bits)}), word(bias << mantissa, bits)}), type);
    Name kept = special(x, type);
    return {emit("Where", {kept, x, m}), emit("Where", {kept, word(0, bits), e})};
  }

  // ln Gamma(z) for z > 0. From 8 on, Stirling's series. Below 8, z steps down into [1.5, 2.5), where the Taylor
  // series of ln Gamma(2 + e) holds, and exact logarithms of the steps follow: no large terms cancel near the roots.
  Name logGammaPositive(const Name &z, Type type) {
    Name unit = number(1, type);
    Name inverse = emit("Reciprocal", {z}), square = emit("Mul", {inverse, inverse});
    Name series = emit("Mul", {inverse, polynomial(square, {691.0 / 360360, -1.0 / 1188, 1.0 / 1680, -1.0 / 1260,
                                                             1.0 / 360, -1.0 / 12}, type)});
    // (z - 1/2) ln z - z + ln(2 pi) / 2 + 1/(12 z) - ..., with `series` holding those terms negated
    Name stirling = emit("Sub", {emit("Add", {emit("Sub", {emit("Mul", {emit("Sub", {z, number(0.5, type)}),
                                                                         emit("Log", {z})}), z}),
                                              number(0.91893853320467274178, type)}), series});
    Name u = z, product = unit, upper = number(2.5, type);
    for (int i = 0; i < 6; ++i) {
      Name above = emit("GreaterOrEqual", {u, upper});
      u = emit("Where", {above, emit("Sub", {u, unit}), u});
      product = emit("Where", {above, emit("Mul", {product, u}), product});
    }
    Name low = emit("Less", {u, number(0.5, type)}), middle = emit("Less", {u, number(1.5, type)});
    Name e = emit("Where", {low, u, emit("Sub", {u, emit("Where", {middle, unit, number(2, type)})})});
    // Taylor coefficients of ln Gamma(2 + e), highest first: (-1)^k (zeta(k) - 1) / k, and 1 - Euler's gamma last.
    // binary64 takes 32 terms; the others the last 18, whose remainder at |e| = 1/2 is below 2e-13.
    static const double taylor[] = {
        7.2759744802390796625e-12, -1.50213840807541421709e-11, 3.10442477473222727624e-11, -6.42296456383810002208e-11,
        1.33047643742444894815e-10, -2.75952288512423314518e-10, 5.73136724167886201333e-10, -1.19214014058609120744e-9,
        2.48367454380247831719e-9, -5.18347504197004665512e-9, 1.08386592148969540911e-8, -2.27110946089431649103e-8,
        4.76981016936398056576e-8, -1.00432248239680996087e-7, 2.12071848055546658692e-7, -4.49246919876456604329e-7,
        9.55141213040741983286e-7, -0.00000203921575380136623678, 0.00000437486678990748780418, -0.00000943948827526839590399,
        0.0000205072127756706915532, -0.0000449262367381331417002, 0.0000994575127818085337146, -0.000223154758453579379761,
        0.000509669524743042422336, -0.00119275391170326097711, 0.00289051033074152328575, -0.00738555102867398526627,
        0.020580808427784547879, -0.0673523010531980951332, 0.322467033424113218236, 0.422784335098467139393};
    ArrayRef<double> terms(taylor);
    Name y = emit("Mul", {e, polynomial(e, type.isF64() ? terms : terms.take_back(18), type)});
    y = emit("Where", {middle, emit("Sub", {y, log1p(e, type)}), y}); // ln Gamma(1 + e) = ln Gamma(2 + e) - ln(1 + e)
    y = emit("Where", {low, emit("Sub", {y, emit("Log", {u})}), y});  // ln Gamma(u) = ln Gamma(1 + u) - ln u
    y = emit("Add", {y, emit("Log", {product})});
    return emit("Where", {emit("GreaterOrEqual", {z, number(8, type)}), stirling, y});
  }

  // Rows of x along `at`: [n, c], with the other axes flattened in order.
  Name rowsOf(const Name &x, int64_t at, int64_t rank) {
    Ints order{at};
    for (int64_t i = 0; i < rank; ++i)
      if (i != at)
        order.push_back(i);
    Name moved = permute(x, order);
    Name rest = emit("ReduceProd", {emit("Slice", {shape(moved), ints({1}), ints({rank})})}, "keepdims = 1");
    return emit("Reshape", {moved, emit("Concat", {emit("Slice", {shape(moved), ints({0}), ints({1})}), rest}, "axis = 0")},
                "allowzero = 1");
  }
  // Rows of [g, c] back to the axes of x along `at`.
  Name rowsBack(const Name &rows, const Name &x, int64_t at, int64_t rank) {
    Ints order{at};
    for (int64_t i = 0; i < rank; ++i)
      if (i != at)
        order.push_back(i);
    Name dims = emit("Concat", {emit("Slice", {shape(rows), ints({0}), ints({1})}),
                                emit("Gather", {shape(x), ints(Ints(order.begin() + 1, order.end()))}, "axis = 0")},
                     "axis = 0");
    return permute(emit("Reshape", {rows, dims}, "allowzero = 1"), inverse(order));
  }
  // Number of elements per group, for group numbers 0 .. count-1.
  Name tally(const Name &group, const Name &count) {
    Name zeros = emit("Expand", {index(0), count});
    return emit("ScatterElements", {zeros, group, emit("Expand", {index(1), shape(group)})},
                "axis = 0, reduction = \"add\"");
  }
  // ScatterElements with PyTorch's reductions, as scatter_reduce and index_reduce state them.
  Name reduceInto(const Name &x, const Name &spots, const Name &source, StringRef mode, bool own, int64_t along,
                  Type type) {
    bool floating = isa<FloatType>(type);
    std::string axisText = "axis = " + std::to_string(along);
    std::string how = llvm::StringSwitch<std::string>(mode).Cases({"sum", "mean"}, "add").Case("prod", "mul")
                          .Case("amax", "max").Case("amin", "min").Default("");
    if (how.empty())
      throw Uncovered();
    auto spread = [&](double v) { return emit("Expand", {number(v, type), shape(spots)}); };
    auto scatter = [&](const Name &x, const Name &source, const std::string &how) {
      return emit("ScatterElements", {x, spots, source}, axisText + ", reduction = \"" + how + "\"");
    };
    Name start = x;
    if (!own) // A value that does not change the reduction replaces the old one.
      start = scatter(x, how == "add" ? spread(0) : how == "mul" ? spread(1) : source, "none");
    Name y = scatter(start, source, how);
    if ((how == "max" || how == "min") && floating) {
      // ScatterElements skips NaN; PyTorch keeps it. Mark the places that receive or keep one.
      Name flag = cast(emit("IsNaN", {x}), type);
      if (!own)
        flag = scatter(flag, spread(0), "none");
      flag = scatter(flag, cast(emit("IsNaN", {source}), type), "max");
      return emit("Where", {emit("Greater", {flag, number(0, type)}), number(std::nan(""), type), y});
    }
    if (mode != "mean")
      return y;
    Name count = scatter(emit("Expand", {number(own, type), shape(x)}), spread(1), "add");
    count = emit("Max", {count, number(1, type)});
    if (!floating)
      y = emit("Sub", {y, emit("Mod", {y, count})});
    return emit("Div", {y, count});
  }

  // Values of all results, or nothing if the operator is not defined here.
  std::optional<Names> define(StringRef name, StringRef overload) {
    if (!op->getNumResults() || !isa<TensorType>(op->getResult(0).getType()))
      return std::nullopt;
    if (name == "empty") {
      // The contents are not defined. Zero is one of them.
      return Names{emit("Expand", {number(0, element(op->getResult(0))), vector("size")})};
    }
    if (name == "tril_indices" || name == "triu_indices") {
      int64_t rows = integer("row", 0), columns = integer("col", 0), offset = integer("offset", 0);
      if (rows * columns > 1 << 16)
        throw Uncovered();
      Ints at, second;
      for (int64_t i = 0; i < rows; ++i)
        for (int64_t j = 0; j < columns; ++j)
          if (name == "tril_indices" ? j - i <= offset : j - i >= offset) {
            at.push_back(i);
            second.push_back(j);
          }
      int64_t count = at.size();
      at.append(second);
      return Names{to(table(at, {2, count}), b.getI64Type(), element(op->getResult(0)))};
    }
    if (!op->getNumOperands())
      return name == "arange" ? std::optional(Names{range()}) : std::nullopt;
    Type result = element(op->getResult(0));
    Value first = op->getOperand(0);
    Type type = element(first);
    int64_t rank = isa<RankedTensorType>(first.getType()) ? shaped(first).getRank() : 0;
    auto one = [](Name x) { return std::optional(Names{std::move(x)}); };
    bool floating = isa<FloatType>(result);

    if (StringRef kind = llvm::StringSwitch<StringRef>(name)
                             .Case("sin", "Sin").Case("cos", "Cos").Case("erf", "Erf").Case("round", "Round")
                             .Case("ceil", "Ceil").Case("floor", "Floor").Default("");
        !kind.empty()) {
      Name x = to(use(first), type, result);
      if (!floating)
        return one(emit("Identity", {x}));
      if (overload != "decimals" || !integer("decimals", 0))
        return one(emit(kind, {x}));
      int64_t digits = integer("decimals", 0);
      Name scale = number(std::pow(10.0, double(std::abs(digits))), result);
      return one(emit(digits > 0 ? "Div" : "Mul", {emit("Round", {emit(digits > 0 ? "Mul" : "Div", {x, scale})}), scale}));
    }
    if (name == "view" && overload == "dtype") {
      // A view of the same bytes as another type of the same width reinterprets the bits.
      Type from = element(first), to = element(op->getResult(0));
      auto typeName = [](Type t) { std::string text; llvm::raw_string_ostream(text) << t; return text; };
      if (from.getIntOrFloatBitWidth() != to.getIntOrFloatBitWidth())
        throw Error("Tensor.view(dtype) from " + typeName(from) + " to " + typeName(to) +
                    " changes the element width, which is not supported; a view between types of one width is");
      return one(from == to ? use(first) : emit("BitCast", {use(first)}, "to = " + std::to_string(elementCode(to))));
    }
    if (name == "isnan" || name == "isinf") {
      // An integer is never NaN or infinite, also not after conversion.
      Name x = isa<FloatType>(type) ? use(first) : cast(use(first), b.getF32Type());
      return one(emit(name == "isnan" ? "IsNaN" : "IsInf", {x}));
    }
    if (name == "gelu") {
      auto mode = value("approximate");
      auto text = mode ? mode.getAs<StringAttr>("as_string") : StringAttr();
      return one(emit("Gelu", {use(first)}, "approximate = \"" + (text ? text.str() : "none") + "\""));
    }
    if (name == "silu") { // as PyTorch's kernel: x / (1 + exp(-x)), f16 and bf16 in f32 and rounded once
      Type wide = working(result);
      Name x = to(use(first), type, wide);
      return one(to(emit("Div", {x, emit("Add", {number(1, wide), emit("Exp", {emit("Neg", {x})})})}), wide, result));
    }
    if (name == "logical_and" || name == "logical_or" || name == "logical_xor")
      return one(to(emit(name == "logical_and" ? "And" : name == "logical_or" ? "Or" : "Xor",
                         {tensor("self", b.getI1Type()), tensor("other", b.getI1Type())}), b.getI1Type(), result));
    std::string bits = llvm::StringSwitch<std::string>(name)
                           .Cases({"bitwise_and", "__and__"}, "And").Cases({"bitwise_or", "__or__"}, "Or")
                           .Cases({"bitwise_xor", "__xor__"}, "Xor").Default("");
    if (!bits.empty()) {
      Name x = scalar("self", result), y = scalar("other", result);
      std::string kind = bits;
      return one(emit(result.isInteger(1) ? kind : "Bitwise" + kind, {x, y}));
    }
    if (name == "remainder") {
      Name x = scalar("self", result), y = scalar("other", result);
      if (!floating)
        return one(emit("Mod", {x, y}));
      // The remainder takes the sign of the divisor.
      Name r = emit("Mod", {x, y}, "fmod = 1"), zero = number(0, result);
      Name differs = emit("Xor", {emit("Less", {r, zero}), emit("Less", {y, zero})});
      Name nonzero = emit("Not", {emit("Equal", {r, zero})});
      return one(emit("Where", {emit("And", {differs, nonzero}), emit("Add", {r, y}), r}));
    }
    if (StringRef kind = llvm::StringSwitch<StringRef>(name)
                             .Case("tan", "Tan").Case("asin", "Asin").Case("acos", "Acos").Case("atan", "Atan")
                             .Case("sinh", "Sinh").Case("cosh", "Cosh").Case("asinh", "Asinh").Case("acosh", "Acosh")
                             .Case("atanh", "Atanh").Default("");
        !kind.empty())
      return one(emit(kind, {to(use(first), type, result)}));
    Type wide = working(result);
    if (name == "log1p" || name == "expm1") {
      Name x = to(use(first), type, wide);
      return one(to(name == "log1p" ? log1p(x, wide) : expm1(x, wide), wide, result));
    }
    if (name == "exp2" || name == "log2" || name == "log10") {
      Name x = to(use(first), type, wide);
      Name y = name == "exp2" ? emit("Pow", {number(2, wide), x})
                              : emit("Mul", {emit("Log", {x}), number(1 / std::log(name == "log2" ? 2.0 : 10.0), wide)});
      return one(to(y, wide, result));
    }
    if (name == "logsumexp") {
      // PyTorch's LogSumExp.cpp: an integer input in the default float type; the maximum, with its infinities
      // replaced by 0; log(sum(exp(x - maximum))) + maximum, each in the result type, the sum accumulated as
      // PyTorch's sum is. Its branch for an empty input is the same with a maximum of 0. Here the maximum is taken
      // with one -inf more along each reduced axis that can be empty, so that it exists for every extent, also for a
      // runtime extent of 0 (PyTorch's definition decides that branch for the traced size).
      if (!isa<FloatType>(result))
        throw Uncovered();
      Ints at = axes(rank);
      bool keep = flag("keepdim");
      Name x = to(use(first), type, result), padded = x;
      auto in = shaped(first);
      for (int64_t a : at) {
        if (!ShapedType::isDynamic(in.getDimSize(a)) && in.getDimSize(a) > 0)
          continue;
        Name extent = shape(padded);
        Name single = emit("Concat", {emit("Slice", {extent, ints({0}), ints({a})}), ints({1}),
                                      emit("Slice", {extent, ints({a + 1}), ints({rank})})}, "axis = 0");
        padded = emit("Concat", {padded, emit("Expand", {number(-INFINITY, result), single})},
                      "axis = " + std::to_string(a));
      }
      Name most = reduce("ReduceMax", padded, at, true);
      most = emit("Where", {emit("IsInf", {most}), number(0, result), most});
      Name terms = emit("Exp", {emit("Sub", {x, most})});
      Type acc = working(result);
      Name sum = to(reduce("ReduceSum", to(terms, result, acc), at, keep), acc, result);
      return one(emit("Add", {emit("Log", {sum}), keep ? most : squeeze(most, at)}));
    }
    if (name == "logaddexp") {
      Name x = to(tensor("self", result), result, wide), y = to(tensor("other", result), result, wide);
      Name rest = log1p(emit("Exp", {emit("Neg", {emit("Abs", {emit("Sub", {x, y})})})}), wide);
      Name sum = emit("Add", {emit("Max", {x, y}), rest}), twice = emit("Add", {x, number(std::log(2.0), wide)});
      return one(to(emit("Where", {emit("Equal", {x, y}), twice, sum}), wide, result));
    }
    if (name == "sign" || name == "sgn") {
      Name x = use(first), zero = number(0, type);
      if (type.isInteger(1))
        return one(emit("Identity", {x}));
      if (!floating)
        return one(emit("Sign", {x}));
      // PyTorch gives zero for NaN.
      return one(emit("Sub", {cast(emit("Greater", {x, zero}), type), cast(emit("Less", {x, zero}), type)}));
    }
    if (name == "signbit")
      return one(negative(use(first), type));
    if (name == "trunc") {
      Name x = use(first);
      return one(floating ? emit("Where", {emit("Less", {x, number(0, type)}), emit("Ceil", {x}), emit("Floor", {x})})
                          : emit("Identity", {x}));
    }
    if (name == "fmod")
      return one(emit("Mod", {scalar("self", result), scalar("other", result)}, "fmod = 1"));
    if (name == "fmax" || name == "fmin") {
      Name x = tensor("self", result), y = tensor("other", result);
      bool truth = result.isInteger(1);
      Name both = emit(name == "fmax" ? (truth ? "Or" : "Max") : (truth ? "And" : "Min"), {x, y});
      if (!floating)
        return one(both);
      return one(emit("Where", {emit("IsNaN", {x}), y, emit("Where", {emit("IsNaN", {y}), x, both})}));
    }
    if (name == "copysign")
      return one(copysign(scalar("self", result), scalar("other", result), result));
    if (name == "atan2" || name == "hypot") {
      Name y = to(tensor("self", result), result, wide), x = to(tensor("other", result), result, wide);
      Name v = emit("Abs", {y}), u = emit("Abs", {x}), zero = number(0, wide), high = number(INFINITY, wide);
      Name most = emit("Max", {u, v}), least = emit("Min", {u, v});
      Name ratio = emit("Where", {emit("Equal", {least, high}), number(1, wide), emit("Div", {least, most})});
      ratio = emit("Where", {emit("Equal", {most, zero}), zero, ratio});
      if (name == "hypot") {
        Name root = emit("Sqrt", {emit("Add", {emit("Mul", {ratio, ratio}), number(1, wide)})});
        Name infinite = emit("Or", {emit("Equal", {u, high}), emit("Equal", {v, high})});
        return one(to(emit("Where", {infinite, high, emit("Mul", {most, root})}), wide, result));
      }
      Name angle = emit("Atan", {ratio});
      angle = emit("Where", {emit("Greater", {v, u}), emit("Sub", {number(std::acos(0.0), wide), angle}), angle});
      angle = emit("Where", {negative(x, wide), emit("Sub", {number(std::acos(-1.0), wide), angle}), angle});
      return one(to(emit("Where", {negative(y, wide), emit("Neg", {angle}), angle}), wide, result));
    }
    if (name == "erfinv") {
      // The rational approximation that PyTorch uses, with two steps of Newton's method.
      Name y = to(use(first), type, wide), size = emit("Abs", {y}), unit = number(1, wide), z = emit("Mul", {y, y});
      Name centre = emit("Div", {emit("Mul", {y, polynomial(z, {-0.140543331, 0.914624893, -1.645349621, 0.886226899}, wide)}),
                                 polynomial(z, {0.012229801, -0.329097515, 1.442710462, -2.118377725, 1}, wide)});
      Name tail = emit("Sqrt", {emit("Neg", {emit("Log", {emit("Mul", {emit("Sub", {unit, size}), number(0.5, wide)})})})});
      Name far = emit("Div", {copysign(polynomial(tail, {1.641345311, 3.429567803, -1.624906493, -1.970840454}, wide), y, wide),
                              polynomial(tail, {1.637067800, 3.543889200, 1}, wide)});
      Name x = emit("Where", {emit("LessOrEqual", {size, number(0.7, wide)}), centre, far});
      for (int step = 0; step < 2; ++step) {
        Name slope = emit("Mul", {number(2 / std::sqrt(std::acos(-1.0)), wide), emit("Exp", {emit("Neg", {emit("Mul", {x, x})})})});
        x = emit("Sub", {x, emit("Div", {emit("Sub", {emit("Erf", {x}), y}), slope})});
      }
      Name end = copysign(number(INFINITY, wide), y, wide), none = number(NAN, wide);
      x = emit("Where", {emit("Equal", {size, unit}), end, emit("Where", {emit("Less", {size, unit}), x, none})});
      return one(to(x, wide, result));
    }
    if (name == "leaky_relu")
      return one(emit("Where", {emit("Greater", {use(first), number(0, type)}), use(first),
                                emit("Mul", {use(first), scalar("negative_slope", type)})}));
    // PyTorch's clamp by a number: the bound replaces x only where x is beyond it, so x keeps its zero's sign at a
    // bound of the other zero; a NaN in x or in a bound gives NaN, and a lower bound above the upper one gives the
    // upper one. (With tensor bounds PyTorch's choice between equal zeros depends on the vector lane: no rule.)
    auto bounded = [&](Name x, Name bound, bool low) {
      if (!isa<FloatType>(getElementTypeOrSelf(result)))
        return emit(low ? "Max" : "Min", {x, bound});
      Name beyond = emit("Or", {emit(low ? "Less" : "Greater", {x, bound}), emit("IsNaN", {bound})});
      return emit("Where", {beyond, bound, x});
    };
    if (name == "hardtanh")
      return one(bounded(bounded(use(first), scalar("min_val", type), true), scalar("max_val", type), false));
    if (name == "elu") {
      Name x = to(use(first), type, wide), scale = scalar("scale", wide);
      Name low = emit("Mul", {expm1(emit("Mul", {x, scalar("input_scale", wide)}), wide),
                              emit("Mul", {scalar("alpha", wide), scale})});
      return one(to(emit("Where", {emit("Greater", {x, number(0, wide)}), emit("Mul", {x, scale}), low}), wide, result));
    }
    if (bool left = name == "__lshift__" || name == "bitwise_left_shift";
        left || name == "__rshift__" || name == "bitwise_right_shift") {
      if (floating || result.isInteger(1))
        throw Uncovered();
      // A shift moves unsigned words. A count outside the width, also a negative one, moves all bits out.
      Type raw = b.getIntegerType(result.getIntOrFloatBitWidth(), false);
      Name x = scalar("self", result), count = to(scalar("other", result), result, raw), zero = number(0, raw);
      bool fill = !left && !result.isUnsignedInteger();
      Name below = fill ? emit("Less", {x, number(0, result)}) : Name();
      if (fill)
        x = emit("Where", {below, emit("BitwiseNot", {x}), x});
      Name inside = emit("Less", {count, number(result.getIntOrFloatBitWidth(), raw)});
      Name moved = emit("BitShift", {to(x, result, raw), emit("Where", {inside, count, zero})},
                        std::string("direction = \"") + (left ? "LEFT" : "RIGHT") + "\"");
      Name y = to(emit("Where", {inside, moved, zero}), raw, result);
      return one(fill ? emit("Where", {below, emit("BitwiseNot", {y}), y}) : y);
    }
    if (name.starts_with("clamp") && overload == "Tensor") {
      Name x = tensor("self", result);
      if (has("min"))
        x = emit("Max", {x, tensor("min", result)});
      return one(has("max") ? emit("Min", {x, tensor("max", result)}) : x);
    }

    if (name == "to" || name == "type_as")
      return one(type == result ? emit("Identity", {use(first)}) : cast(use(first), result));

    if (name == "amin" || ((name == "max" || name == "min") && overload == "default"))
      return one(reduce(name == "max" ? "ReduceMax" : "ReduceMin", use(first), axes(rank), row("dim") && flag("keepdim")));
    if ((name == "max" || name == "min") && overload == "other")
      return one(emit(name == "max" ? "Max" : "Min", {tensor("self", result), tensor("other", result)}));
    if (name == "aminmax") {
      Ints at = has("dim") ? Ints{dim("dim", rank)} : axes(0);
      if (!rank)
        at.clear();
      else if (!has("dim"))
        for (int64_t i = 0; i < rank; ++i)
          at.push_back(i);
      return Names{reduce("ReduceMin", use(first), at, flag("keepdim")), reduce("ReduceMax", use(first), at, flag("keepdim"))};
    }
    if (name == "linalg_vector_norm")
      return one(norm(to(use(first), type, result), constant("ord", 2), axes(rank), flag("keepdim"), result));
    if (name == "_cdist_forward") {
      Name x = unsqueeze(tensor("x1", result), {-2}), y = unsqueeze(tensor("x2", result), {-3});
      return one(norm(emit("Sub", {x, y}), constant("p", 2), {-1}, false, result));
    }
    if (name == "_trilinear") {
      // Each expanded axis is one that the factor does not have.
      std::string all, terms;
      auto axes = [&](StringRef key) { return list(key).value_or(Ints{}); };
      size_t total = shaped(first).getRank() + axes("expand1").size();
      Ints summed = axes("sumdim");
      for (StringRef key : {"expand1", "expand2", "expand3"}) {
        Ints missing = axes(key);
        terms += terms.empty() ? "" : ",";
        for (size_t at = 0; at < total; ++at)
          if (!llvm::is_contained(missing, int64_t(at)))
            terms += char('a' + at);
      }
      for (size_t at = 0; at < total; ++at)
        if (!llvm::is_contained(summed, int64_t(at)))
          all += char('a' + at);
      Type wide = result.isBF16() ? working(result) : result;
      return one(to(emit("Einsum", {tensor("i1", wide), tensor("i2", wide), tensor("i3", wide)},
                         "equation = \"" + terms + "->" + all + "\""), wide, result));
    }
    if (name == "cummax" || name == "cummin" || name == "logcumsumexp") {
      if (!rank) {
        Names out{emit("Identity", {use(first)})};
        if (name != "logcumsumexp")
          out.push_back(emit("Identity", {index(0)}));
        return out;
      }
      int64_t at = dim("dim", rank);
      Ints order(rank);
      std::iota(order.begin(), order.end(), 0);
      std::swap(order[at], order.back());
      Name x = permute(to(use(first), type, result), order);
      auto [row, before] = prefixes(x, rank);
      if (name == "logcumsumexp") {
        row = emit("Where", {before, row, number(-INFINITY, result)});
        Name most = emit("ReduceMax", {row, ints({-1})}, "keepdims = 1");
        most = emit("Where", {emit("IsInf", {most}), number(0, result), most});
        Name sum = reduce("ReduceSum", emit("Exp", {emit("Sub", {row, most})}), {-1}, false);
        return one(permute(emit("Add", {emit("Log", {sum}), squeeze(most, {-1})}), order));
      }
      // The first element belongs to every prefix, so it can stand for the elements after one.
      Name start = emit("Slice", {row, ints({0}), ints({1}), ints({-1})});
      Name best = reduce(name == "cummax" ? "ReduceMax" : "ReduceMin", emit("Where", {before, row, start}), {-1}, true);
      Name hit = emit("Equal", {row, best});
      if (floating)
        hit = emit("Or", {hit, emit("IsNaN", {row})});
      Name where = emit("ArgMax", {cast(emit("And", {hit, before}), b.getI32Type())},
                        "axis = -1, keepdims = 0, select_last_index = 1");
      // Of 0.0 and -0.0 the result is the later one.
      return Names{permute(emit("GatherElements", {x, where}, "axis = -1"), order), permute(where, order)};
    }
    if (name == "median" || name == "kthvalue") {
      bool all = overload == "default" && name == "median", keep = !all && flag("keepdim");
      if (!rank)
        return all ? Names{emit("Identity", {use(first)})} : Names{emit("Identity", {use(first)}), emit("Identity", {index(0)})};
      int64_t at = all ? 0 : dim("dim", rank, -1);
      Name x = all ? flat(use(first)) : use(first);
      Name count = name == "kthvalue" ? scalar("k", b.getI64Type())
                   : emit("Div", {emit("Add", {emit("Gather", {shape(x), index(at)}, "axis = 0"), index(1)}), index(2)});
      std::string axis = "axis = " + std::to_string(at);
      Names low = emitMany("TopK", {x, unsqueeze(count, {0})}, 2, axis + ", largest = 0, sorted = 1");
      for (Name &part : low)
        part = emit("Slice", {part, ints({-1}), ints({INT64_MAX >> 11}), ints({at})});
      if (floating && name == "median") {
        // One NaN makes the median NaN.
        Name none = cast(emit("IsNaN", {x}), b.getI32Type());
        Name any = cast(emit("ReduceMax", {none, ints({at})}, "keepdims = 1"), b.getI1Type());
        low[0] = emit("Where", {any, number(NAN, type), low[0]});
        low[1] = emit("Where", {any, emit("ArgMax", {none}, axis + ", keepdims = 1"), low[1]});
      }
      if (!keep)
        for (Name &part : low)
          part = squeeze(part, {at});
      low.truncate(op->getNumResults());
      return low;
    }
    if (name == "bucketize" || name == "searchsorted") {
      // The number of boundaries before the value. NaN is after all of them.
      bool search = name == "searchsorted";
      if (search && has("sorter"))
        throw Uncovered();
      Value sorted = operand(search ? "sorted_sequence" : "boundaries");
      auto side = search ? value("side") : DictionaryAttr();
      auto text = side ? side.getAs<StringAttr>("as_string") : StringAttr();
      bool right = flag("right") || (text && text.getValue() == "right");
      Name x = unsqueeze(scalar("self", element(sorted)), {-1}), limits = use(sorted);
      if (shaped(sorted).getRank() > 1)
        limits = unsqueeze(limits, {-2});
      Name after = emit(right ? "Greater" : "GreaterOrEqual", {limits, x});
      return one(to(reduce("ReduceSum", cast(emit("Not", {after}), b.getI64Type()), {-1}, false), b.getI64Type(), result));
    }
    if (name == "histc") {
      int64_t bins = integer("bins", 100);
      Name x = flat(use(first)), low = scalar("min", type), high = scalar("max", type), unit = number(1, type);
      if (!operands("min").empty() || !operands("max").empty() || constant("min", 0) == constant("max", 0)) {
        if (constant("min", 0) || constant("max", 0))
          throw Uncovered();
        low = emit("ReduceMin", {x}, "keepdims = 0");
        high = emit("ReduceMax", {x}, "keepdims = 0");
        Name same = emit("Equal", {low, high});
        low = emit("Where", {same, emit("Sub", {low, unit}), low});
        high = emit("Where", {same, emit("Add", {high, unit}), high});
      }
      Name inside = emit("And", {emit("GreaterOrEqual", {x, low}), emit("LessOrEqual", {x, high})});
      Name at = emit("Mul", {emit("Sub", {emit("Where", {inside, x, low}), low}), number(double(bins), type)});
      at = cast(emit("Div", {at, emit("Sub", {high, low})}), b.getI64Type());
      Name hit = emit("Equal", {unsqueeze(emit("Min", {at, index(bins - 1)}), {1}),
                                emit("Range", {index(0), index(bins), index(1)})});
      return one(reduce("ReduceSum", cast(emit("And", {hit, unsqueeze(inside, {1})}), result), {0}, false));
    }
    if (name == "bincount") {
      Name x = to(use(first), type, b.getI64Type());
      Name size = emit("Max", {emit("Add", {emit("ReduceMax", {x}, "keepdims = 0"), index(1)}), index(integer("minlength", 0))});
      if (!shaped(op->getResult(0)).isDynamicDim(0))
        size = index(shaped(op->getResult(0)).getDimSize(0));
      Name amount = has("weights") ? tensor("weights", result) : emit("Expand", {number(1, result), shape(x)});
      return one(emit("ScatterElements", {emit("Expand", {number(0, result), unsqueeze(size, {0})}), x, amount},
                      "axis = 0, reduction = \"add\""));
    }
    if (name == "argmax" || name == "argmin") {
      std::string kind = name == "argmax" ? "ArgMax" : "ArgMin";
      bool keep = flag("keepdim");
      if (!rank)
        return one(emit("Cast", {emit("Sub", {use(first), use(first)})}, "to = 7"));
      if (has("dim"))
        return one(emit(kind, {use(first)}, "axis = " + std::to_string(dim("dim", rank)) + ", keepdims = " +
                                                std::to_string(int(keep))));
      Name y = emit(kind, {flat(use(first))}, "axis = 0, keepdims = 0");
      return one(keep ? emit("Reshape", {y, ints(Ints(rank, 1))}) : y);
    }
    if (name == "prod")
      return one(reduce("ReduceProd", to(use(first), type, result), axes(rank), row("dim") && flag("keepdim")));
    if (name == "all" || name == "any") {
      // Count the elements that decide the result. An empty slice has none.
      auto dims = row("dim") ? list("dim") : std::nullopt;
      if (dims && dims->empty())
        return std::nullopt;
      Name x = to(use(first), type, b.getI1Type());
      if (name == "all")
        x = emit("Not", {x});
      Name count = reduce("ReduceSum", cast(x, b.getI64Type()), axes(rank), row("dim") && flag("keepdim"));
      Name found = emit("Greater", {count, index(0)});
      return one(to(name == "all" ? emit("Not", {found}) : found, b.getI1Type(), result));
    }
    if (name == "var" || name == "var_mean") {
      bool unbiased = row("correction") ? false : constant("unbiased", 1) != 0;
      double correction = row("correction") ? constant("correction", 1) : double(unbiased);
      Ints at = axes(rank);
      bool keep = row("keepdim") && flag("keepdim");
      Type wide = working(result);
      Name x = to(use(first), type, wide), mean = reduce("ReduceMean", x, at, true), d = emit("Sub", {x, mean});
      Name sum = reduce("ReduceSum", emit("Mul", {d, d}), at, keep);
      int64_t known = 1;
      for (int64_t d : at)
        known = known < 0 || shaped(first).isDynamicDim(d) ? -1 : known * shaped(first).getDimSize(d);
      Name rest;
      if (known >= 0)
        rest = number(std::max(0.0, double(known) - correction), wide);
      else
        rest = emit("Max", {emit("Sub", {cast(emit("ReduceProd", {emit("Gather", {shape(x), ints(at)}, "axis = 0")},
                                                   "keepdims = 0"), wide), number(correction, wide)}),
                            number(0, wide)});
      Names out{to(emit("Div", {sum, rest}), wide, result)};
      if (name == "var_mean")
        out.push_back(to(keep || at.empty() ? emit("Identity", {mean}) : squeeze(mean, at), wide, result));
      return out;
    }

    if (name == "layer_norm" || name == "native_layer_norm" || name == "rms_norm") {
      auto kept = list("normalized_shape");
      if (!kept || kept->empty())
        throw Uncovered();
      Name x = use(first);
      std::string start = "axis = " + std::to_string(-int64_t(kept->size()));
      if (name == "rms_norm") {
        // As PyTorch's decomposition: f16 and bf16 compute in f32, the default epsilon is that of the computation
        // type, and the result is rounded once.
        Type wide = type.isF64() ? Type(b.getF64Type()) : Type(b.getF32Type());
        double eps = has("eps") ? constant("eps", 0)
                                : std::ldexp(1.0, 1 - int(mlir::cast<FloatType>(wide).getFPMantissaWidth()));
        Ints at(kept->size());
        std::iota(at.begin(), at.end(), rank - int64_t(at.size()));
        Name w = to(x, type, wide);
        Name power = reduce("ReduceMean", emit("Mul", {w, w}), at, true);
        Name y = emit("Mul", {w, emit("Reciprocal", {emit("Sqrt", {emit("Add", {power, number(eps, wide)})})})});
        if (has("weight"))
          y = emit("Mul", {y, to(tensor("weight", type), type, wide)});
        return one(to(y, wide, type));
      }
      Names args{x, has("weight") ? tensor("weight", type) : unsqueeze(number(1, type), {0})};
      if (has("bias"))
        args.push_back(tensor("bias", type));
      char eps[40];
      snprintf(eps, sizeof eps, "%.17e", constant("eps", 1e-5));
      Names out = emitMany("LayerNormalization", args, name == "layer_norm" ? 1 : 3, start + ", epsilon = " + eps);
      // ONNX keeps the mean and the reciprocal deviation in f32 (stash_type = 1); PyTorch returns them in the input type
      for (size_t i = 1; i < out.size(); ++i)
        if (element(op->getResult(i)) != b.getF32Type())
          out[i] = cast(out[i], element(op->getResult(i)));
      return out;
    }
    if (name == "group_norm" || name == "native_group_norm") {
      // Keep float64 Torch group normalization on the native Torch route so PyTorch CPU's
      // RowwiseMoments / FMA evaluation order and double epsilon stay isolated from ONNX GroupNormalization.
      if (type.isF64())
        return std::nullopt;
      Name x = use(first), channels = unsqueeze(extent(first, 1), {0});
      auto fill = [&](StringRef key, double v) {
        return has(key) ? tensor(key, type) : emit("Expand", {number(v, type), channels});
      };
      char eps[40];
      snprintf(eps, sizeof eps, "%.17e", constant("eps", 1e-5));
      bool native = name == "native_group_norm";
      int64_t groups = integer(native ? "group" : "num_groups", 1);
      std::string attrs = "num_groups = " + std::to_string(groups) + ", epsilon = " + eps;
      // Float64 is routed natively above; non-float64 lowers to ONNX GroupNormalization.
      Names out{emit("GroupNormalization", {x, fill("weight", 1), fill("bias", 0)}, attrs)};
      if (native) {
        Name parts = emit("Reshape", {x, ints({0, groups, -1})});
        Name mean = reduce("ReduceMean", parts, {2}, true), d = emit("Sub", {parts, mean});
        Name power = reduce("ReduceMean", emit("Mul", {d, d}), {2}, false);
        out.push_back(squeeze(mean, {2}));
        out.push_back(emit("Reciprocal", {emit("Sqrt", {emit("Add", {power, number(constant("eps", 1e-5), type)})})}));
      }
      return out;
    }

    if (name == "cumsum" || name == "cumprod") {
      Name x = to(use(first), type, result);
      return one(rank ? emit(name == "cumsum" ? "CumSum" : "CumProd", {x, index(dim("dim", rank))})
                      : emit("Identity", {x}));
    }
    if (name == "triu" || name == "tril")
      return one(emit("Trilu", {use(first), index(integer("diagonal", 0))},
                      std::string("upper = ") + (name == "triu" ? "1" : "0")));
    if (name == "flip") {
      Ints dims = *list("dims");
      if (dims.empty())
        return one(emit("Identity", {use(first)}));
      for (int64_t &d : dims)
        d = axis(d, rank);
      size_t n = dims.size();
      return one(emit("Slice", {use(first), ints(Ints(n, -1)), ints(Ints(n, INT64_MIN + 1)), ints(dims), ints(Ints(n, -1))}));
    }
    if (name == "sort" || name == "topk") {
      if (!rank)
        return std::nullopt;
      int64_t at = dim("dim", rank, -1);
      bool largest = name == "sort" ? flag("descending") : flag("largest");
      Name count = name == "sort" ? extent(first, at) : scalar("k", b.getI64Type());
      return emitMany("TopK", {use(first), unsqueeze(count, {0})}, 2,
                      "axis = " + std::to_string(at) + ", largest = " + std::to_string(int(largest)) + ", sorted = 1");
    }
    if (name == "softmax" || name == "log_softmax") {
      Type wide = working(result);
      Name x = to(use(first), type, wide);
      if (name == "log_softmax" && wide != result && rank) {
        // PyTorch's kernel for f16 and bf16 keeps the sum of exponentials and its logarithm in the narrow type, and
        // subtracts in f32: round((x - max) - round(log(round(sum(exp(x - max))))))
        auto narrow = [&](const Name &v) { return to(to(v, wide, result), result, wide); };
        Ints at{dim("dim", rank)};
        Name d = emit("Sub", {x, reduce("ReduceMax", x, at, true)});
        Name sum = narrow(reduce("ReduceSum", emit("Exp", {d}), at, true));
        return one(to(emit("Sub", {d, narrow(emit("Log", {sum}))}), wide, result));
      }
      std::string kind = name == "softmax" ? "Softmax" : "LogSoftmax";
      if (!rank)
        return one(to(squeeze(emit(kind, {unsqueeze(x, {0})}, "axis = 0"), {0}), wide, result));
      return one(to(emit(kind, {x}, "axis = " + std::to_string(dim("dim", rank))), wide, result));
    }

    if (name == "stack") {
      Names parts;
      int64_t at = dim("dim", rank + 1);
      for (Value v : operands("tensors"))
        parts.push_back(unsqueeze(to(use(v), element(v), result), {at}));
      return one(emit("Concat", parts, "axis = " + std::to_string(at)));
    }
    if (name == "repeat") {
      Ints lead(shaped(op->getResult(0)).getRank() - rank);
      std::iota(lead.begin(), lead.end(), 0);
      return one(emit("Tile", {unsqueeze(use(first), lead), vector("repeats")}));
    }
    if (name == "constant_pad_nd" || name == "pad") {
      Ints pad = *list("pad"), at, before, after;
      if (pad.size() % 2 || int64_t(pad.size()) > 2 * rank)
        throw Uncovered();
      for (size_t i = 0; i < pad.size() / 2; ++i) {
        at.push_back(rank - 1 - int64_t(i));
        before.push_back(pad[2 * i]);
        after.push_back(pad[2 * i + 1]);
      }
      before.append(after);
      auto spec = name == "pad" ? value("mode") : DictionaryAttr();
      auto text = spec ? spec.getAs<StringAttr>("as_string") : StringAttr();
      StringRef mode = llvm::StringSwitch<StringRef>(text ? text.getValue() : "constant")
                           .Case("constant", "constant").Case("reflect", "reflect").Case("replicate", "edge")
                           .Case("circular", "wrap").Default("");
      if (mode.empty())
        throw Uncovered();
      if (at.empty())
        return one(emit("Identity", {use(first)}));
      Name fill = operands("value").empty() ? number(constant("value", 0), type) : scalar("value", type);
      return one(emit("Pad", {use(first), ints(before), fill, ints(at)}, "mode = \"" + mode.str() + "\""));
    }
    if (name == "arange")
      return one(range());
    if (name == "unfold") {
      if (!rank)
        throw Uncovered();
      int64_t at = dim("dimension", rank), size = integer("size", 1);
      Name last = emit("Sub", {extent(first, at), index(size - 1)});
      Name starts = emit("Range", {index(0), last, index(integer("step", 1))});
      Name where = emit("Add", {unsqueeze(starts, {1}), emit("Range", {index(0), index(size), index(1)})});
      Ints order(rank + 1);
      std::iota(order.begin(), order.end(), 0);
      order.erase(order.begin() + at + 1);
      order.push_back(at + 1);
      return one(permute(emit("Gather", {use(first), where}, "axis = " + std::to_string(at)), order));
    }
    if (name == "diagonal" || name == "diagonal_scatter") {
      int64_t row = dim("dim1", rank), column = dim("dim2", rank, 1), offset = integer("offset", 0);
      if (shaped(first).isDynamicDim(row) || shaped(first).isDynamicDim(column))
        throw Uncovered();
      Ints at;
      Selection where{{}, {row, column}, {}, 1};
      for (int64_t i = std::max<int64_t>(0, -offset); i < shaped(first).getDimSize(row) &&
                                                      i + offset < shaped(first).getDimSize(column); ++i)
        at.append({i, i + offset});
      for (int64_t i = 0; i < rank; ++i)
        if (i != row && i != column)
          where.order.push_back(i);
      for (int64_t i = 1; i < rank - 1; ++i)
        where.restore.push_back(i);
      where.restore.push_back(0);
      where.tuple = table(at, {int64_t(at.size() / 2), 2});
      return one(name == "diagonal" ? gather(use(first), where) : write(use(first), where, tensor("src", type), false));
    }
    if (name == "as_strided") {
      auto stride = list("stride"), size = list("size");
      if (!stride || !size || stride->size() != size->size() || !contiguous(first))
        throw Uncovered();
      int64_t offset = integer("storage_offset", 0), count = 1;
      for (int64_t n : *size)
        count *= n;
      if (count < 0 || count > 1 << 16)
        throw Uncovered();
      Ints at;
      for (int64_t i = 0; i < count; ++i) {
        int64_t rest = i, where = offset;
        for (size_t d = size->size(); d-- > 0; rest /= (*size)[d])
          where += rest % (*size)[d] * (*stride)[d];
        at.push_back(where);
      }
      return one(emit("Reshape", {emit("Gather", {flat(use(first)), ints(at)}, "axis = 0"), ints(*size)}));
    }

    if (name == "baddbmm" || name == "addbmm") {
      Name y = emit("MatMul", {tensor("batch1", result), tensor("batch2", result)});
      if (name == "addbmm")
        y = reduce("ReduceSum", y, {0}, false);
      if (operands("alpha").size() || constant("alpha", 1) != 1)
        y = emit("Mul", {scalar("alpha", result), y});
      if (operands("beta").empty() && constant("beta", 1) == 0) {
        // The first operand counts only through its shape.
        return one(y);
      }
      Name x = tensor("self", result);
      if (operands("beta").size() || constant("beta", 1) != 1)
        x = emit("Mul", {scalar("beta", result), x});
      return one(emit("Add", {x, y}));
    }
    if (name == "einsum") {
      auto spec = value("equation");
      auto text = spec ? spec.getAs<StringAttr>("as_string") : StringAttr();
      if (!text || has("path"))
        throw Uncovered();
      // ONNX has no bf16 Einsum; PyTorch accumulates bf16 products in f32 and rounds once
      Type wide = result.isBF16() ? working(result) : result;
      Names args;
      for (Value v : operands("tensors"))
        args.push_back(to(use(v), element(v), wide));
      return one(to(emit("Einsum", args, "equation = \"" + text.str() + "\""), wide, result));
    }

    if (name == "embedding")
      return one(emit("Gather", {tensor("weight"), tensor("indices")}, "axis = 0"));
    if (name == "index_select") {
      Name at = tensor("index");
      if (!shaped(operand("index")).getRank())
        at = unsqueeze(at, {0});
      return one(rank ? emit("Gather", {use(first), at}, "axis = " + std::to_string(dim("dim", rank)))
                      : emit("Identity", {use(first)}));
    }
    if (name == "gather") {
      Value at = operand("index");
      if (!rank || shaped(at).getRank() != rank)
        return std::nullopt;
      int64_t along = dim("dim", rank);
      return one(emit("GatherElements", {trimmed(first, at, along), use(at)}, "axis = " + std::to_string(along)));
    }
    if (name == "index" && overload.starts_with("Tensor")) {
      auto at = indexed();
      if (at.size() == 1 && !element(at[0].second).isInteger(1))
        return one(emit("Gather", {use(first), use(at[0].second)}, "axis = " + std::to_string(at[0].first)));
      if (at.size() == 1)
        return one(masked(first, at[0].first, at[0].second));
      return one(gather(use(first), select(at, rank)));
    }
    if (name == "masked_select") {
      // ONNX has no bf16 Compress; the bits move as 16-bit integers
      Type bits = type.isBF16() ? Type(b.getIntegerType(16)) : type;
      Name x = type == bits ? use(first) : emit("BitCast", {use(first)}, "to = " + std::to_string(elementCode(bits)));
      Name mask = tensor("mask");
      Name wide = emit("Expand", {x, shape(mask)});
      Name y = emit("Compress", {flat(wide), flat(emit("Expand", {mask, shape(wide)}))}, "axis = 0");
      return one(type == bits ? y : emit("BitCast", {y}, "to = " + std::to_string(elementCode(type))));
    }

    if (name == "scatter" || name == "scatter_add") {
      Value at = operand("index");
      if (!rank || shaped(at).getRank() != rank)
        return std::nullopt;
      int64_t along = dim("dim", rank);
      Name source;
      if (row("src"))
        source = trimmed(operand("src"), at, -1);
      else
        source = emit("Expand", {scalar("value", type), shape(use(at))});
      std::string mode = name == "scatter_add" ? "add" : "none";
      if (auto spec = value("reduce")) {
        auto text = spec.getAs<StringAttr>("as_string");
        mode = llvm::StringSwitch<std::string>(text ? text.getValue() : "").Case("add", "add").Case("multiply", "mul")
                   .Default("");
        if (mode.empty())
          throw Uncovered();
      }
      return one(emit("ScatterElements", {use(first), use(at), source},
                      "axis = " + std::to_string(along) + ", reduction = \"" + mode + "\""));
    }
    if (name == "scatter_reduce") {
      Value at = operand("index");
      auto spec = value("reduce");
      auto text = spec ? spec.getAs<StringAttr>("as_string") : StringAttr();
      if (!rank || !text || shaped(at).getRank() != rank)
        throw Uncovered();
      return one(reduceInto(use(first), use(at), trimmed(operand("src"), at, -1), text.getValue(), flag("include_self"),
                            dim("dim", rank), type));
    }
    if (name == "index_reduce") {
      // index_reduce is scatter_reduce with the index repeated over the other axes of the source
      Value at = operand("index");
      auto spec = value("reduce");
      auto text = spec ? spec.getAs<StringAttr>("as_string") : StringAttr();
      if (!rank || !text || shaped(at).getRank() > 1)
        throw Uncovered();
      int64_t along = dim("dim", rank);
      Name source = tensor("source", type);
      Ints dims(rank, 1);
      dims[along] = -1;
      Name spots = emit("Expand", {emit("Reshape", {to(use(at), element(at), b.getI64Type()), ints(dims)}), shape(source)});
      return one(reduceInto(use(first), spots, source, text.getValue(), flag("include_self"), along, type));
    }
    if (name == "masked_scatter") {
      // The selected places take the elements of the source in order.
      Name x = use(first), mask = flat(emit("Expand", {tensor("mask"), shape(x)}));
      Name at = emit("Sub", {emit("CumSum", {cast(mask, b.getI64Type()), index(0)}), index(1)});
      Name picked = emit("Gather", {flat(tensor("source", type)), emit("Max", {at, index(0)})}, "axis = 0");
      return one(emit("Reshape", {emit("Where", {mask, picked, flat(x)}), shape(x)}));
    }
    if (name == "unique_dim") {
      if (op->getNumResults() != 3 || type.isInteger(1) || !rank)
        throw Uncovered();
      auto type0 = shaped(first);
      int64_t along = dim("dim", rank);
      // Overflow-safe check for numElements * dimSize(along) <= 2^22.
      // Per PyTorch 2.13.0 Unique.cpp:439-442, dim inputs are always sorted regardless of bool sorted.
      if (!type0.hasStaticShape() || !type0.getNumElements() ||
          type0.getDimSize(along) > (1 << 22) / type0.getNumElements())
        throw Uncovered();
      // Keep as 1 native TorchOp with typed ordering attribute (zero ONNX SSA expansion, preserves plain ONNX Unique).
      op->setAttr("tsp_source.unique_dim_order",
                  b.getStringAttr(uniqueDimOrder == UniqueDimOrder::LegacyRank ? "legacy_rank" : "pytorch_cpu"));
      return std::nullopt;
    }
    if (name == "_unique2" || name == "unique_consecutive") {
      if (op->getNumResults() != 3 || type.isInteger(1))
        throw Uncovered();
      bool rows = name == "unique_consecutive" && has("dim");
      int64_t along = rows ? dim("dim", rank) : 0;
      if (rows && !rank)
        throw Uncovered();
      Name x = use(first), data = rows ? rowsOf(x, along, rank) : unsqueeze(flat(x), {1});
      Name n = emit("Slice", {shape(data), ints({0}), ints({1})});
      Name positions = emit("Range", {index(0), squeeze(n, {0}), index(1)});
      // Equal rows: no NaN is equal to anything, and the two zeros are equal.
      auto same = [&](const Name &a, const Name &c) {
        return emit("Not", {cast(reduce("ReduceMax", cast(emit("Not", {emit("Equal", {a, c})}), b.getI64Type()), {-1},
                                        false), b.getI1Type())});
      };
      Name group, chosen, count;
      if (name == "unique_consecutive") {
        Name before = emit("Gather", {data, emit("Max", {emit("Sub", {positions, index(1)}), index(0)})}, "axis = 0");
        Name starts = emit("Or", {emit("Equal", {positions, index(0)}), emit("Not", {same(data, before)})});
        group = emit("Sub", {emit("CumSum", {cast(starts, b.getI64Type()), index(0)}), index(1)});
        chosen = emit("Compress", {data, starts}, "axis = 0");
      } else {
        // Sorted, NaN last; equal values form a group, represented by their first occurrence.
        Names sorted = emitMany("TopK", {data, n}, 2, "axis = 0, largest = 0, sorted = 1");
        Name before = emit("Gather", {sorted[0], emit("Max", {emit("Sub", {positions, index(1)}), index(0)})}, "axis = 0");
        Name starts = emit("Or", {emit("Equal", {positions, index(0)}), emit("Not", {same(sorted[0], before)})});
        Name ranked = emit("Sub", {emit("CumSum", {cast(starts, b.getI64Type()), index(0)}), index(1)});
        Name where = squeeze(sorted[1], {1});
        group = emit("ScatterElements", {positions, where, ranked}, "axis = 0");
        Name slots = emit("Compress", {positions, starts}, "axis = 0");
        Name first = emit("ScatterElements", {emit("Expand", {n, shape(slots)}), ranked, where},
                          "axis = 0, reduction = \"min\"");
        chosen = emit("Gather", {data, first}, "axis = 0");
      }
      count = tally(group, emit("Slice", {shape(chosen), ints({0}), ints({1})}));
      Name values = rows ? rowsBack(chosen, x, along, rank) : squeeze(chosen, {1});
      // The declared types say which of the inverse and the counts the program asked for: the others are empty.
      auto asked = [&](unsigned i) {
        auto declared = shaped(op->getResult(i));
        return !declared.hasStaticShape() || declared.getNumElements();
      };
      bool inverse = asked(1), counts = asked(2);
      Name none = ints({});
      Name inverted = rows ? group : emit("Reshape", {group, shape(x)});
      return Names{values, inverse ? inverted : none, counts ? count : none};
    }
    if (name == "gcd") {
      // PyTorch's loop: a, b = |a|, |b|; while a != 0: a, b = b % a, a. Its |a| of the least integer stays negative.
      if (floating || result.isInteger(1))
        throw Uncovered();
      unsigned width = result.getIntOrFloatBitWidth();
      int steps = width <= 8 ? 14 : width <= 16 ? 25 : width <= 32 ? 48 : 94; // Fibonacci bound on Euclid's steps
      Name a = emit("Abs", {tensor("self", result)}), c = emit("Abs", {tensor("other", result)});
      Name shape_ = emit("Shape", {emit("Add", {a, c})});
      a = emit("Expand", {a, shape_}), c = emit("Expand", {c, shape_});
      Name zero = number(0, result), unit = number(1, result);
      for (int i = 0; i < steps; ++i) {
        Name done = emit("Equal", {a, zero});
        Name rest = emit("Mod", {c, emit("Where", {done, unit, a})}, "fmod = 1");
        Name next = emit("Where", {done, zero, rest});
        c = emit("Where", {done, c, a});
        a = next;
      }
      return one(c);
    }
    if (name == "frexp") {
      if (!floating)
        throw Uncovered();
      Type wide = type.isF64() ? type : b.getF32Type(); // f16 and bf16 are exact in f32
      auto [m, e] = fraction(to(use(first), type, wide), wide);
      Type exponent = element(op->getResult(1));
      return Names{to(m, wide, result), to(e, bitsOf(wide), exponent)};
    }
    if (name == "nextafter") {
      if (!floating)
        throw Uncovered();
      Name x = tensor("self", result), y = tensor("other", result);
      Name toward = emit("Equal", {emit("Less", {x, y}), emit("Greater", {x, number(0, result)})});
      Name moved;
      if (!result.isF16()) {
        // One step of the bits: up for a larger magnitude, down for a smaller one.
        Type bits = bitsOf(result);
        moved = bitcast(emit("Add", {bitcast(x, bits), emit("Where", {toward, word(1, bits), word(-1, bits)})}), result);
      } else {
        // binary16 has no bit view here; the step is exact arithmetic in binary32.
        Type f32 = b.getF32Type();
        Name w = cast(x, f32), size = emit("Abs", {w});
        auto [m, e] = fraction(w, f32);
        Type i32 = b.getIntegerType(32);
        // 2^(e - 11), made from its bits
        Name ulp = bitcast(emit("Mul", {emit("Add", {e, word(116, i32)}), word(1 << 23, i32)}), f32);
        ulp = emit("Where", {emit("Less", {size, number(0x1p-14, f32)}), number(0x1p-24, f32), ulp});
        Name power = emit("And", {emit("Equal", {emit("Abs", {m}), number(0.5, f32)}), emit("Greater", {size, number(0x1p-14, f32)})});
        Name down = emit("Where", {power, emit("Mul", {ulp, number(0.5, f32)}), ulp});
        Name magnitude = emit("Where", {toward, emit("Add", {size, ulp}), emit("Sub", {size, down})});
        magnitude = emit("Where", {emit("IsInf", {w}), number(65504, f32), magnitude});
        moved = cast(emit("Where", {negative(w, f32), emit("Neg", {magnitude}), magnitude}), result);
      }
      Name least = result.isF16() ? number(0x1p-24, result) : bitcast(word(1, bitsOf(result)), result);
      Name fromZero = emit("Where", {emit("Less", {y, number(0, result)}), emit("Neg", {least}), least});
      Name z = emit("Where", {emit("Equal", {x, number(0, result)}), fromZero, moved});
      z = emit("Where", {emit("Equal", {x, y}), y, z});
      return one(emit("Where", {emit("Or", {emit("IsNaN", {x}), emit("IsNaN", {y})}), emit("Add", {x, y}), z}));
    }
    if (name == "lgamma" || name == "digamma") {
      if (!floating)
        throw Uncovered();
      Type wide = working(result);
      Name x = to(use(first), type, wide), zero = number(0, wide), unit = number(1, wide);
      Name pi = number(3.14159265358979323846, wide), below = emit("Less", {x, zero});
      Name whole = emit("Equal", {x, emit("Floor", {x})});
      Name z = emit("Where", {below, emit("Sub", {unit, x}), x});
      Name y;
      if (name == "lgamma") {
        // Reflection for x < 0: ln(pi / |sin(pi x)|) - lnGamma(1 - x); offset = x - round(x) is exact and has the same
        // |sine|. For tiny |offset|, sin(pi |offset|) = pi |offset| * (1 - O(offset^2)), so ln(pi / sin(pi |offset|))
        // equals -ln|offset| to full precision without rounding pi * offset, underflowing sin, or overflowing pi / sin
        // before Log. Elsewhere |offset| >= 2^-14 (f32) or 2^-28 (f64), so pi / sin(pi |offset|) stays normal.
        Name offset = emit("Sub", {x, emit("Round", {x})}), size = emit("Abs", {offset});
        Name tiny = emit("Less", {size, number(wide.isF64() ? 0x1p-28 : 0x1p-14, wide)});
        Name logSine = emit("Where", {tiny, emit("Neg", {emit("Log", {size})}),
                                      emit("Log", {emit("Div", {pi, emit("Abs", {emit("Sin", {emit("Mul", {pi, size})})})})})});
        Name lz = logGammaPositive(z, wide);
        Name reflected = emit("Sub", {logSine, lz});
        y = emit("Where", {below, reflected, lz});
        Name pole = emit("And", {emit("LessOrEqual", {x, zero}), whole});
        y = emit("Where", {emit("Or", {pole, emit("IsInf", {x})}), number(INFINITY, wide), y});
      } else {
        // PyTorch's calc_digamma: reflection below 0, recurrence up to 10, then the asymptotic series.
        // pi / tan(pi x) with x - round(x) = t, exact; for tiny |t|, pi / tan(pi t) = 1 / t to full precision without
        // pi * t rounding suppressing overflow (e.g. f32 -2^-128); past |t| = 1/4 as pi tan(pi (1/2 - |t|)), also exact
        // in its argument.
        Name t = emit("Sub", {x, emit("Round", {x})}), size = emit("Abs", {t});
        Name tiny = emit("Less", {size, number(wide.isF64() ? 0x1p-28 : 0x1p-14, wide)});
        Name far = emit("Greater", {size, number(0.25, wide)});
        Name cotangent = emit("Mul", {pi, emit("Tan", {emit("Mul", {pi, emit("Sub", {number(0.5, wide), size})})})});
        cotangent = emit("Where", {emit("Less", {t, zero}), emit("Neg", {cotangent}), cotangent});
        Name reflected = emit("Where", {far, cotangent, emit("Div", {pi, emit("Tan", {emit("Mul", {pi, t})})})});
        reflected = emit("Where", {tiny, emit("Reciprocal", {t}), reflected});
        Name sum = zero, ten = number(10, wide);
        for (int i = 0; i < 10; ++i) {
          Name small = emit("Less", {z, ten});
          sum = emit("Where", {small, emit("Sub", {sum, emit("Reciprocal", {z})}), sum});
          z = emit("Where", {small, emit("Add", {z, unit}), z});
        }
        Name square = emit("Reciprocal", {emit("Mul", {z, z})});
        Name tail = emit("Mul", {square, polynomial(square, {8.33333333333333333333E-2, -2.10927960927960927961E-2,
                                                             7.57575757575757575758E-3, -4.16666666666666666667E-3,
                                                             3.96825396825396825397E-3, -8.33333333333333333333E-3,
                                                             8.33333333333333333333E-2}, wide)});
        tail = emit("Where", {emit("Less", {z, number(1e17, wide)}), tail, zero});
        Name series = emit("Sub", {emit("Sub", {emit("Add", {sum, emit("Log", {z})}), emit("Div", {number(0.5, wide), z})}), tail});
        y = emit("Where", {emit("Equal", {z, ten}), emit("Add", {sum, number(2.25175258906672110764, wide)}), series});
        y = emit("Where", {below, emit("Sub", {y, reflected}), y});
        y = emit("Where", {emit("And", {below, whole}), number(NAN, wide), y});
        Name pole = emit("Where", {negative(x, wide), number(INFINITY, wide), number(-INFINITY, wide)});
        y = emit("Where", {emit("Equal", {x, zero}), pole, y});
      }
      return one(to(y, wide, result));
    }
    if (name == "index_put") {
      auto at = indexed();
      if (at.size() == 1 && element(at[0].second).isInteger(1))
        if (auto whole = fill(first, at[0].first, at[0].second, operand("values"), type, flag("accumulate")))
          return one(*whole);
    }
    if (name == "index_put")
      return one(write(use(first), select(indexed(), rank), tensor("values", type), flag("accumulate")));
    if (name == "index_copy" || name == "slice_scatter" || name == "select_scatter") {
      if (!rank)
        return std::nullopt;
      int64_t along = dim("dim", rank);
      Name x = use(first), at, source = tensor(name == "index_copy" ? "source" : "src", type);
      if (name == "index_copy") {
        at = to(tensor("index"), element(operand("index")), b.getI64Type());
        if (!shaped(operand("index")).getRank())
          at = unsqueeze(at, {0});
      } else if (name == "slice_scatter") {
        at = span(first, along);
      } else {
        at = unsqueeze(scalar("index", b.getI64Type()), {0});
        source = unsqueeze(source, {along});
      }
      Selection where;
      where.tuple = unsqueeze(at, {-1});
      where.joined = 1;
      where.order.push_back(along);
      for (int64_t i = 0; i < rank; ++i)
        if (i != along)
          where.order.push_back(i);
      where.restore = inverse(where.order);
      return one(write(x, where, source, false));
    }

    if (name == "conv1d" || name == "conv2d" || name == "conv3d" || name == "convolution")
      return one(convolve(name == "convolution"));
    if (name.starts_with("max_pool") || name == "avg_pool2d" || name == "avg_pool3d") {
      int64_t spatial = name.contains("3d") ? 3 : name.contains("2d") ? 2 : 1;
      bool single = rank == spatial + 1, average = name.starts_with("avg"), indices = op->getNumResults() == 2;
      Name x = single ? unsqueeze(use(first), {0}) : use(first);
      std::string attrs = window(!average, spatial);
      if (average && has("divisor_override"))
        return one(single ? squeeze(overridden(x, spatial, type), {0}) : overridden(x, spatial, type));
      if (average) {
        attrs += ", count_include_pad = " + std::to_string(int(flag("count_include_pad")));
      }
      Names out = emitMany(average ? "AveragePool" : "MaxPool", {x}, indices ? 2 : 1, attrs);
      if (!average && isa<FloatType>(type)) {
        // ONNX MaxPool skips NaN; PyTorch returns NaN and the index of the last NaN of the window.
        Name nan = emit("IsNaN", {x});
        if (!indices || op->getResult(1).use_empty()) { // export asks for indices that nobody may use
          Name found = emit("Greater", {emit("MaxPool", {cast(nan, type)}, attrs), number(0, type)});
          out[0] = emit("Where", {found, number(std::nan(""), type), out[0]});
        } else {
          // The window's largest position plus one of a NaN, or zero. f32 holds positions exactly up to 2^24.
          auto in = shaped(first);
          Type exact = in.hasStaticShape() && in.getNumElements() <= (int64_t(1) << 24) ? Type(b.getF32Type())
                                                                                        : Type(b.getF64Type());
          Name place;
          if (in.hasStaticShape()) {
            place = cast(emit("Range", {index(1), index(in.getNumElements() + 1), index(1)}), exact);
          } else {
            Name count = emit("ReduceProd", {shape(x)}, "keepdims = 0");
            place = cast(emit("Range", {index(1), emit("Add", {count, index(1)}), index(1)}), exact);
          }
          place = emit("Reshape", {place, shape(x)});
          Name last = emit("MaxPool", {emit("Where", {nan, place, number(0, exact)})}, attrs);
          Name found = emit("Greater", {last, number(0, exact)});
          out[0] = emit("Where", {found, number(std::nan(""), type), out[0]});
          out[1] = emit("Where", {found, cast(emit("Sub", {last, number(1, exact)}), b.getI64Type()), out[1]});
        }
      }
      if (indices) {
        // PyTorch numbers positions within one plane, ONNX within the tensor.
        Name plane = emit("ReduceProd", {emit("Slice", {shape(x), ints({2}), ints({2 + spatial})})}, "keepdims = 0");
        out[1] = emit("Mod", {out[1], plane});
      }
      if (single)
        for (Name &y : out)
          y = squeeze(y, {0});
      return out;
    }
    if (name == "adaptive_avg_pool2d" || name == "_adaptive_avg_pool2d") {
      Ints out = spread("output_size", 2);
      if (rank < 3)
        throw Uncovered();
      if (out[0] == 1 && out[1] == 1)
        return one(reduce("ReduceMean", use(first), {rank - 2, rank - 1}, true));
      Name rows = averages(shaped(first).getDimSize(rank - 2), out[0], type);
      Name columns = averages(shaped(first).getDimSize(rank - 1), out[1], type);
      return one(emit("MatMul", {emit("MatMul", {rows, use(first)}), swapLast(columns, 2)}));
    }
    if (name == "adaptive_max_pool2d" || name == "adaptive_max_pool3d")
      return adaptiveMaxima(name.contains("3d") ? 3 : 2, type);
    if (name == "adaptive_avg_pool3d" || name == "_adaptive_avg_pool3d") {
      Ints out = spread("output_size", 3);
      if (rank < 4)
        throw Uncovered();
      Name x = use(first);
      for (int64_t i = 0; i < 3; ++i) {
        int64_t at = rank - 3 + i;
        Ints order(rank);
        std::iota(order.begin(), order.end(), 0);
        std::swap(order[at], order.back());
        Name weights = swapLast(averages(shaped(first).getDimSize(at), out[i], type), 2);
        x = permute(emit("MatMul", {permute(x, order), weights}), order);
      }
      return one(x);
    }
    if (name == "scaled_dot_product_attention") {
      if (constant("dropout_p", 0) != 0)
        throw Uncovered();
      Type out = type;
      type = working(type);
      Name q = to(use(first), out, type), k = tensor("key", type), v = tensor("value", type);
      int64_t depth = shaped(operand("key")).getRank();
      if (flag("enable_gqa")) {
        // Each key and value head serves a group of query heads in turn, as PyTorch's repeat_interleave on axis -3.
        auto heads = [&](Value x) { auto t = shaped(x); return t.getRank() >= 3 ? t.getDimSize(t.getRank() - 3) : -1; };
        int64_t query = heads(first), keys = heads(operand("key")), values = heads(operand("value"));
        if (query <= 0 || keys <= 0 || values != keys || query % keys)
          throw Uncovered();
        if (query != keys) {
          auto spread = [&](Name x, Value of) {
            auto t = shaped(of);
            if (!t.hasStaticShape())
              throw Uncovered();
            Ints wide(t.getShape()), merged(t.getShape());
            wide.insert(wide.end() - 2, query / keys);
            merged[t.getRank() - 3] = query;
            Name grown = emit("Expand", {unsqueeze(x, {t.getRank() - 2}), ints(wide)});
            return emit("Reshape", {grown, ints(merged)});
          };
          k = spread(k, operand("key"));
          v = spread(v, operand("value"));
        }
      }
      Name scale = has("scale") ? scalar("scale", type)
                                : emit("Reciprocal", {emit("Sqrt", {cast(extent(first, rank - 1), type)})});
      Name score = emit("Mul", {emit("MatMul", {q, swapLast(k, depth)}), scale});
      Name low = number(-std::numeric_limits<double>::infinity(), type), zero = number(0, type);
      if (flag("is_causal")) {
        Name size = emit("Concat", {unsqueeze(extent(first, rank - 2), {0}), unsqueeze(extent(operand("key"), depth - 2), {0})}, "axis = 0");
        Name keep = emit("Trilu", {emit("Expand", {index(1), size})}, "upper = 0");
        score = emit("Add", {score, emit("Where", {cast(keep, b.getI1Type()), zero, low})});
      }
      if (has("attn_mask")) {
        Name mask = tensor("attn_mask");
        bool chosen = element(operand("attn_mask")).isInteger(1);
        score = emit("Add", {score, chosen ? emit("Where", {mask, zero, low}) : tensor("attn_mask", type)});
      }
      if (type != out) {
        // PyTorch's CPU kernel for f16 and bf16: scores, exponentials and their sum in f32, the unnormalized weights
        // rounded to the narrow type before they meet the values, one division and one rounding at the end.
        Name best = reduce("ReduceMax", score, {-1}, true);
        Name e = emit("Exp", {emit("Sub", {score, best})});
        Name y = emit("Div", {emit("MatMul", {to(to(e, type, out), out, type), v}), reduce("ReduceSum", e, {-1}, true)});
        if (has("attn_mask") || flag("is_causal")) // a position that may see nothing gets zeros
          y = emit("Where", {emit("Equal", {best, low}), zero, y});
        return one(to(y, type, out));
      }
      Name weights = emit("Softmax", {score}, "axis = -1");
      if (has("attn_mask")) {
        // A position that may see nothing gets zeros and not the NaN of a Softmax without a finite score.
        Name best = reduce("ReduceMax", score, {-1}, true);
        weights = emit("Where", {emit("Equal", {best, low}), zero, weights});
      }
      return one(emit("MatMul", {weights, v}));
    }
    return std::nullopt;
  }

  // PyTorch lets an index be smaller than the data on the other axes.
  Name trimmed(Value x, Value at, int64_t along) {
    auto have = shaped(x), want = shaped(at);
    Ints dims;
    for (int64_t i = 0; i < have.getRank(); ++i)
      if (i != along && (have.isDynamicDim(i) || have.getDimSize(i) != want.getDimSize(i)))
        dims.push_back(i);
    if (dims.empty())
      return use(x);
    Name ends = emit("Gather", {shape(use(at)), ints(dims)}, "axis = 0");
    return emit("Slice", {use(x), ints(Ints(dims.size(), 0)), ends, ints(dims)});
  }
  Name range() {
    Type type = element(op->getResult(0));
    bool given = row("start") != nullptr, stepped = row("step") != nullptr;
    // Fractional bounds of an integer range are not covered.
    for (StringRef key : {"start", "end", "step"})
      if (row(key) && operands(key).empty() && !isa<FloatType>(type) && constant(key, 0) != std::floor(constant(key, 0)))
        throw Uncovered();
    auto known = [&](StringRef key, double fallback) -> std::optional<double> {
      return row(key) && !operands(key).empty() ? std::nullopt : std::optional(row(key) ? constant(key, fallback) : fallback);
    };
    auto start = known("start", 0), end = known("end", 0), step = known("step", 1);
    if (isa<FloatType>(type) && start && end && step) {
      // Positions are formed in double, then rounded once.
      double count = std::ceil((*end - *start) / *step);
      if (!(count >= 0 && count < 1LL << 40))
        throw Uncovered();
      Type wide = b.getF64Type();
      Name at = cast(emit("Range", {index(0), index(int64_t(count)), index(1)}), wide);
      Name value = emit("Add", {number(*start, wide), emit("Mul", {at, number(*step, wide)})});
      return to(value, wide, type);
    }
    // ONNX has no range of the other integers.
    Type form = isa<FloatType>(type) || type.isSignlessInteger(16) || type.isSignlessInteger(32) ? type : Type(b.getI64Type());
    return to(emit("Range", {given ? scalar("start", form) : number(0, form), scalar("end", form),
                             stepped ? scalar("step", form) : number(1, form)}), form, type);
  }
  // A view states strides of its base, which only a plain tensor equals.
  bool contiguous(Value v) {
    auto type = shaped(v);
    if (!type.hasStaticShape())
      return false;
    if (auto call = v.getDefiningOp<TorchOp>()) {
      auto aliases = call.getEffects().getAs<DenseI64ArrayAttr>("aliases");
      return aliases && aliases.empty();
    }
    return isa<BlockArgument>(v) && isa<func::FuncOp>(mlir::cast<BlockArgument>(v).getOwner()->getParentOp());
  }

  // --- Replacement --------------------------------------------------------
  bool run() {
    StringRef target = op.getTarget();
    if (!target.consume_front("torch.ops.aten."))
      return false;
    auto [name, overload] = target.split('.');
    if (name == "_assert_tensor_metadata")
      return discharge();
    auto updates = op.getEffects().getAs<DenseI64ArrayAttr>("updates");
    bool written = updates && !updates.empty();
    static const llvm::StringSet<> stored{"scatter_", "scatter_add_", "index_put_", "index_copy_"};
    if (written ? !stored.contains(name) : name.ends_with("_") && !name.ends_with("__"))
      return false;
    Operation *before = op->getPrevNode();
    std::optional<Names> values;
    try {
      values = define(written ? name.drop_back() : name, overload);
    } catch (const Uncovered &) {
      values.reset();
    }
    if (!values || values->size() != op->getNumResults()) {
      while (op->getPrevNode() != before)
        op->getPrevNode()->erase();
      return false;
    }

    onnx::GraphProto graph;
    auto status = onnx::OnnxParser::Parse(*graph.mutable_node(), "{" + body + "}");
    if (!status.IsOK())
      throw Error("invalid expansion of " + op.getTarget().str() + ": " + status.ErrorMessage());
    SmallVector<Value> actuals;
    for (auto &[key, v] : inputs) {
      auto *info = graph.add_input();
      info->set_name(key);
      *info->mutable_type() = describe(v.getType());
      actuals.push_back(v);
    }
    // Results keep their source names and declared types.
    std::map<Name, Name> renamed;
    for (auto [i, x] : llvm::enumerate(*values)) {
      Name name = written ? fresh() : mlir::cast<StringAttr>(op.getOutputNames()[i]).str();
      if (inputs.count(x) || !renamed.emplace(x, name).second) {
        auto *copy = graph.add_node();
        copy->set_op_type("Identity");
        copy->add_input(x);
        copy->add_output(name);
      }
      auto *info = graph.add_output();
      info->set_name(name);
      *info->mutable_type() = describe(op->getResult(i).getType());
    }
    for (auto &node : *graph.mutable_node()) {
      for (auto &input : *node.mutable_input())
        if (auto it = renamed.find(input); it != renamed.end())
          input = it->second;
      for (auto &output : *node.mutable_output())
        if (auto it = renamed.find(output); it != renamed.end())
          output = it->second;
    }
    auto results = splice(op, graph, actuals, {{"", revision}});
    if (written)
      store(results);
    else
      for (auto [i, old, now] : llvm::enumerate(op->getResults(), results)) {
        // The file's statement about the extents still has to hold.
        auto *owner = now.getDefiningOp();
        auto claims = owner->getAttrOfType<ArrayAttr>("tsp_source.claims");
        SmallVector<Attribute> rows(claims ? claims.getValue() : ArrayRef<Attribute>());
        rows.resize(owner->getNumResults(), b.getUnitAttr());
        rows[mlir::cast<OpResult>(now).getResultNumber()] = op.getResultsInfo()[i];
        owner->setAttr("tsp_source.claims", b.getArrayAttr(rows));
        old.replaceAllUsesWith(now);
      }
    op->erase();
    return true;
  }

  // The types of the program decide this assertion. Device and memory format
  // describe the host that exported it.
  bool discharge() {
    if (has("size") || has("stride"))
      return false;
    auto stated = value("dtype");
    auto code = stated ? stated.getAs<IntegerAttr>("as_scalar_type") : IntegerAttr();
    if (stated && !code)
      return false;
    if (code) {
      auto expected = torchType(op->getContext(), metadata(code.getInt(), {}));
      if (getElementTypeOrSelf(expected) != element(op->getOperand(0)))
        throw Error("exported program contradicts its own tensor type assertion");
    }
    op->erase();
    return true;
  }

  // Write the new contents through the storage that the operator updates.
  void store(ArrayRef<Value> results) {
    Value self = op->getOperand(0);
    auto reference = [&](Value v) {
      auto name = b.getDictionaryAttr({b.getNamedAttr("name", definitionName(v))});
      return b.getDictionaryAttr({b.getNamedAttr("as_tensor", name)});
    };
    auto argument = [&](StringRef key, Value v) -> Attribute {
      return b.getDictionaryAttr({b.getNamedAttr("arg", reference(v)), b.getNamedAttr("kind", b.getI64IntegerAttr(1)),
                                  b.getNamedAttr("name", b.getStringAttr(key))});
    };
    b.setInsertionPoint(op);
    Value stored = torch("torch.ops.aten.copy_.default", {self, results[0]},
                         {argument("self", self), argument("src", results[0])},
                         mlir::cast<DictionaryAttr>(op.getResultsInfo()[0]), op->getResult(0).getType(),
                         mlir::cast<StringAttr>(op.getOutputNames()[0]).str());
    op->getResult(0).replaceAllUsesWith(stored);
  }
  static onnx::TypeProto describe(Type type) {
    auto ranked = dyn_cast<RankedTensorType>(type);
    int code = ranked ? elementCode(ranked.getElementType()) : 0;
    if (!code)
      throw Error("torch value has no ONNX type");
    onnx::TypeProto out;
    auto *tensor = out.mutable_tensor_type();
    tensor->set_elem_type(code);
    auto *shape = tensor->mutable_shape();
    for (int64_t n : ranked.getShape()) {
      auto *dim = shape->add_dim();
      if (!ShapedType::isDynamic(n))
        dim->set_dim_value(n);
    }
    return out;
  }
};
} // namespace

bool definesTorch(StringRef target) {
  return !target.ends_with(".out") && target.consume_front("torch.ops.aten.") &&
         definitions().contains(target.split('.').first);
}

void expandTorch(ModuleOp module, UniqueDimOrder uniqueDimOrder) {
  SmallVector<TorchOp> work;
  module.walk([&](TorchOp op) { work.push_back(op); });
  bool changed = false;
  for (TorchOp op : work)
    changed |= Expansion(op, uniqueDimOrder).run();
  if (changed) {
    Builder b(module.getContext());
    module.lookupSymbol<func::FuncOp>("main")->setAttr("tsp_source.imports", encodeImports(b, {{"", revision}}));
  }
}
} // namespace tspc::source
