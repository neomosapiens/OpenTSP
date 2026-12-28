// Evaluate scalar SSA values using their live operands, independent of
// the exporter hints and the compiler's symbolic shape analysis.
#include "TorchArguments.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor scalar(Type type, Real x) {
  Tensor result(type, {});
  put(result, 0, x);
  return result;
}

Real division(Real x, Real y, bool remainder) {
  if (y == 0) throw Error("division by zero in symbolic expression");
  // Truncation and mathematical floor disagree when the signs differ.
  if (x >= INT64_MIN && x <= INT64_MAX && y >= INT64_MIN && y <= INT64_MAX &&
      int64_t(x) == x && int64_t(y) == y) {
    __int128 a = int64_t(x), b = int64_t(y);
    __int128 q = a / b, r = a % b;
    if (r && (r < 0) != (b < 0)) {
      q -= 1;
      r += b;
    }
    return remainder ? r : q;
  }
  Real r = std::fmod(x, y);
  if (r != 0 && std::signbit(r) != std::signbit(y)) r += y;
  if (remainder) return r == 0 ? std::copysign(Real(0), y) : r;
  return std::round((x - r) / y);
}
} // namespace

Tensor torchConstant(Type type, DictionaryAttr attr) {
  if (attr.get("as_none") && isa<NoneType>(type)) {
    Tensor result;
    result.element = type;
    return result;
  }
  if (auto text = attr.getAs<StringAttr>("as_string")) {
    Tensor result(type, {});
    if (!result.strings) throw Error("invalid exported string type");
    result.strings->at(0) = text.str();
    return result;
  }
  if (auto x = attr.getAs<FloatAttr>("as_float")) return scalar(type, x.getValueAsDouble());
  if (auto x = attr.getAs<IntegerAttr>("as_int")) return scalar(type, x.getInt());
  if (auto x = attr.getAs<BoolAttr>("as_bool")) return scalar(type, x.getValue());
  throw Error("unsupported exported constant");
}

Tensor torchSymbol(StringRef op, Type type, TorchArguments args) {
  if (op == "getitem") {
    int64_t idx = args.integer(1);
    auto normalize = [&](int64_t len) -> int64_t {
      int64_t pos = idx < 0 ? idx + len : idx;
      if (pos < 0 || pos >= len)
        throw Error("exported getitem index out of range");
      return pos;
    };
    if (auto container = args.value(0)) {
      if (auto ints = container.getAs<ArrayAttr>("as_ints")) {
        int64_t pos = normalize(ints.size());
        return scalar(type, cast<IntegerAttr>(ints[pos]).getInt());
      }
      if (auto floats = container.getAs<ArrayAttr>("as_floats")) {
        int64_t pos = normalize(floats.size());
        if (auto f = dyn_cast<FloatAttr>(floats[pos]))
          return scalar(type, f.getValueAsDouble());
        return scalar(type, cast<IntegerAttr>(floats[pos]).getInt());
      }
      if (auto bools = container.getAs<ArrayAttr>("as_bools")) {
        int64_t pos = normalize(bools.size());
        return scalar(type, cast<BoolAttr>(bools[pos]).getValue());
      }
      if (auto syms = container.getAs<ArrayAttr>("as_sym_ints")) {
        int64_t pos = normalize(syms.size());
        auto ops = args.operands(0);
        size_t opCursor = 0;
        for (int64_t i = 0; i <= pos; ++i) {
          Attribute item = syms[i];
          if (auto dict = dyn_cast<DictionaryAttr>(item)) {
            if (dict.contains("as_name")) {
              if (i == pos) {
                if (opCursor >= ops.size())
                  throw Error("missing getitem symbolic operand");
                return scalar(type, number(ops[opCursor], 0));
              }
              ++opCursor;
              continue;
            }
            if (auto iv = dict.getAs<IntegerAttr>("as_int")) {
              if (i == pos)
                return scalar(type, iv.getInt());
              continue;
            }
          } else if (auto iv = dyn_cast<IntegerAttr>(item)) {
            if (i == pos)
              return scalar(type, iv.getInt());
            continue;
          }
          throw Error("unsupported getitem sym_int element");
        }
      }
    }
    auto ops = args.operands(0);
    if (ops.size() == 1 && !ops[0].shape.empty()) {
      int64_t pos = normalize(ops[0].shape[0]);
      return scalar(type, number(ops[0], pos));
    }
    if (!ops.empty()) {
      int64_t pos = normalize(ops.size());
      return ops[pos].shape.empty() ? scalar(type, number(ops[pos], 0)) : ops[pos];
    }
    throw Error("unsupported getitem container");
  }
  auto left = args.numberAt(0);
  if (!left) throw Error("missing symbol operand");
  Real x = *left;
  if (op == "neg") return scalar(type, -x);
  if (op == "not_") return scalar(type, !x);
  auto right = args.numberAt(1);
  if (!right) throw Error("missing binary symbol operand");
  Real y = *right;
  if (op == "eq") return scalar(type, x == y);
  if (op == "ne") return scalar(type, x != y);
  if (op == "ge") return scalar(type, x >= y);
  if (op == "gt") return scalar(type, x > y);
  if (op == "le") return scalar(type, x <= y);
  if (op == "lt") return scalar(type, x < y);
  if (op == "add") return scalar(type, x + y);
  if (op == "sub") return scalar(type, x - y);
  if (op == "mul") return scalar(type, x * y);
  if (op == "truediv") {
    if (y == 0) throw Error("division by zero in symbolic expression");
    return scalar(type, x / y);
  }
  if (op == "floordiv" || op == "mod") return scalar(type, division(x, y, op == "mod"));
  if (op == "pow") return scalar(type, std::pow(x, y));
  if (op == "and_") return scalar(type, args.integer(0) & args.integer(1));
  if (op == "or_") return scalar(type, args.integer(0) | args.integer(1));
  throw Error("unknown exported scalar operation " + op.str());
}

Tensor torchNonzero(const Tensor &input, Type type) {
  int64_t count = 0;
  for (int64_t i = 0; i < input.count(); ++i)
    if (number(input, i) != 0) ++count;
  Tensor result(type, {count, int64_t(input.shape.size())});
  int64_t position = 0;
  for (int64_t i = 0; i < input.count(); ++i)
    if (number(input, i) != 0)
      for (int64_t coordinate : positions(input.shape, i))
        result.write<int64_t>(position++, coordinate);
  return result;
}
} // namespace tspc::reference
