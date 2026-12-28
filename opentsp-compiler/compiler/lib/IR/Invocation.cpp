// Invert linear affine equations on invocation axes and evaluate general
// SymPy integer expressions on export results in arbitrary-precision APInt.
#include "tspc/IR/Semantics.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "tspc/Source/SourceOps.h"
#include <map>

using namespace mlir;
namespace tspc::ir {
namespace {
struct Term {
  StringRef symbol;
  int64_t scale;
};
struct Equation {
  int64_t input, axis, offset;
  SmallVector<Term, 2> terms;
};
struct Root {
  int64_t low, high;
  bool used = false;
  std::optional<int64_t> value;
  const Equation *origin = nullptr;
};

// Evaluate the integer expression tree attached to export results. Source
// hints describe an example call and cannot bind an invocation. Unknown
// symbols and unrecognized constructors leave an explicit obligation.
struct Expression {
  StringRef text;
  const std::map<StringRef, Root> &roots;

  bool take(StringRef token) {
    text = text.ltrim();
    return text.consume_front(token);
  }
  static std::pair<APInt, APInt> align(const APInt &a, const APInt &b, unsigned extra = 1) {
    unsigned width = std::max(a.getBitWidth(), b.getBitWidth()) + extra;
    return {a.sext(width), b.sext(width)};
  }
  static std::optional<APInt> floorDiv(const APInt &lhs, const APInt &rhs) {
    if (rhs.isZero() || std::max(lhs.getBitWidth(), rhs.getBitWidth()) + 2 > 65536)
      return std::nullopt;
    auto [a, b] = align(lhs, rhs, 2);
    APInt q, r;
    APInt::sdivrem(a, b, q, r);
    if (!r.isZero() && (a.isNegative() != b.isNegative()))
      q -= 1;
    return q;
  }
  static std::optional<APInt> floorMod(const APInt &lhs, const APInt &rhs) {
    if (rhs.isZero() || std::max(lhs.getBitWidth(), rhs.getBitWidth()) + 2 > 65536)
      return std::nullopt;
    auto [a, b] = align(lhs, rhs, 2);
    APInt q, r;
    APInt::sdivrem(a, b, q, r);
    if (!r.isZero() && (a.isNegative() != b.isNegative()))
      r += b;
    return r;
  }

  std::optional<APInt> parse(unsigned depth = 0) {
    if (depth > 128)
      return std::nullopt;
    if (take("Integer(")) {
      int64_t literal;
      if (text.consumeInteger(10, literal) || !take(")"))
        return std::nullopt;
      return APInt(64, literal, true);
    }
    if (take("Symbol(")) {
      char quote = 0;
      if (take("'"))
        quote = '\'';
      else if (take("\""))
        quote = '"';
      else
        return std::nullopt;
      auto key = text.take_until([quote](char c) { return c == quote; });
      text = text.drop_front(key.size());
      if (!text.consume_front(quote == '\'' ? "'" : "\""))
        return std::nullopt;
      while (take(",")) {
        auto field = text.take_while([](char c) { return llvm::isAlpha(c) || c == '_' || c == ' '; });
        text = text.drop_front(field.size());
        if (field.trim().empty() || !take("=") || (!take("True") && !take("False")))
          return std::nullopt;
      }
      auto i = roots.find(key);
      if (!take(")") || i == roots.end() || !i->second.value)
        return std::nullopt;
      return APInt(64, *i->second.value, true);
    }
    enum class Op { Add, Mul, Max, Min, FloorDiv, CeilingDiv, Mod, Pow, Abs, ModularIndexing };
    std::optional<Op> kind;
    if (take("Add("))
      kind = Op::Add;
    else if (take("Mul("))
      kind = Op::Mul;
    else if (take("Max("))
      kind = Op::Max;
    else if (take("Min("))
      kind = Op::Min;
    else if (take("FloorDiv("))
      kind = Op::FloorDiv;
    else if (take("CeilingDiv("))
      kind = Op::CeilingDiv;
    else if (take("Mod("))
      kind = Op::Mod;
    else if (take("Pow("))
      kind = Op::Pow;
    else if (take("Abs("))
      kind = Op::Abs;
    else if (take("ModularIndexing("))
      kind = Op::ModularIndexing;
    if (!kind)
      return std::nullopt;

    SmallVector<APInt, 4> args;
    auto first = parse(depth + 1);
    if (!first)
      return std::nullopt;
    args.push_back(std::move(*first));
    while (take(",")) {
      auto next = parse(depth + 1);
      if (!next)
        return std::nullopt;
      args.push_back(std::move(*next));
    }
    if (!take(")"))
      return std::nullopt;

    switch (*kind) {
    case Op::Abs:
      if (args.size() != 1)
        return std::nullopt;
      return args[0].isNegative() ? -args[0].sext(args[0].getBitWidth() + 1) : args[0];
    case Op::Add:
    case Op::Mul: {
      bool add = *kind == Op::Add;
      APInt x = std::move(args[0]);
      for (size_t i = 1; i < args.size(); ++i) {
        const APInt &y = args[i];
        unsigned width = add ? std::max(x.getBitWidth(), y.getBitWidth()) + 1
                             : x.getBitWidth() + y.getBitWidth();
        if (width > 65536)
          return std::nullopt;
        auto a = x.sext(width), b = y.sext(width);
        x = add ? a + b : a * b;
      }
      return x;
    }
    case Op::Max:
    case Op::Min: {
      bool isMax = *kind == Op::Max;
      APInt x = std::move(args[0]);
      for (size_t i = 1; i < args.size(); ++i) {
        auto [a, b] = align(x, args[i], 0);
        x = isMax ? (b.sgt(a) ? b : a) : (b.slt(a) ? b : a);
      }
      return x;
    }
    case Op::FloorDiv:
      if (args.size() != 2)
        return std::nullopt;
      return floorDiv(args[0], args[1]);
    case Op::CeilingDiv: {
      if (args.size() != 2 || args[1].isZero() || std::max(args[0].getBitWidth(), args[1].getBitWidth()) + 2 > 65536)
        return std::nullopt;
      auto [a, b] = align(args[0], args[1], 2);
      auto q = floorDiv(-a, b);
      return q ? std::optional<APInt>(-(*q)) : std::nullopt;
    }
    case Op::Mod:
      if (args.size() != 2)
        return std::nullopt;
      return floorMod(args[0], args[1]);
    case Op::Pow: {
      if (args.size() != 2 || args[1].isNegative() || args[1].getActiveBits() > 6)
        return std::nullopt;
      uint64_t exp = args[1].getZExtValue();
      if (exp > 63 || uint64_t(args[0].getBitWidth()) * std::max<uint64_t>(1, exp) > 65536)
        return std::nullopt;
      unsigned outWidth = std::max<unsigned>(64, args[0].getBitWidth() * std::max<unsigned>(1, unsigned(exp)));
      APInt res(outWidth, 1, true), base = args[0].sext(outWidth);
      while (exp) {
        if (exp & 1)
          res *= base;
        exp >>= 1;
        if (exp)
          base *= base;
      }
      return res;
    }
    case Op::ModularIndexing: {
      if (args.size() != 3)
        return std::nullopt;
      auto q = floorDiv(args[0], args[1]);
      return q ? floorMod(*q, args[2]) : std::nullopt;
    }
    }
    return std::nullopt;
  }
};

LogicalResult resultAxes(ModuleOp module, const GraphIndex &index, SemanticFacts &facts,
                         const std::map<StringRef, Root> &roots) {
  Builder b(module);
  for (auto *op : index.operations) {
    // Definitions of an exported operator keep its statement in an attribute.
    auto call = dyn_cast<source::TorchOp>(op);
    auto claims = call ? call.getResultsInfo() : op->getAttrOfType<ArrayAttr>("tsp_source.claims");
    if (!claims || claims.size() != op->getNumResults())
      continue;
    for (auto [v, item] : llvm::zip(op->getResults(), claims)) {
      auto record = dyn_cast<DictionaryAttr>(item);
      auto dims = record ? record.getAs<ArrayAttr>("sizes") : ArrayAttr();
      auto id = index.ids.at(v);
      auto &shape = facts.values[id].shape;
      if (!dims || !shape || shape->size() != dims.size())
        continue;
      for (auto [axis, dim] : llvm::enumerate(dims)) {
        auto info = dyn_cast<DictionaryAttr>(dim);
        auto expr = info ? info.getAs<DictionaryAttr>("as_expr") : DictionaryAttr();
        auto text = expr ? expr.getAs<StringAttr>("expr_str") : StringAttr();
        if (!text)
          continue;
        Expression input{text.getValue(), roots};
        auto size = input.parse();
        if (!size || !input.text.trim().empty()) {
          facts.guards.push_back(b.getDictionaryAttr({
              b.getNamedAttr("value", b.getI64IntegerAttr(id)),
              b.getNamedAttr("axis", b.getI64IntegerAttr(axis)),
              b.getNamedAttr("expression", text),
              b.getNamedAttr("rule", b.getStringAttr("export-extent"))}));
          continue;
        }
        if (size->isNegative() || !size->isSignedIntN(64))
          return op->emitError("unrepresentable export extent at axis ") << axis;
        auto &known = (*shape)[axis];
        if (known != unknownExtent && known != size->getSExtValue())
          return op->emitError("conflicting export extent at axis ") << axis;
        known = size->getSExtValue();
      }
    }
  }
  return success();
}
} // namespace

LogicalResult solveAffineInputs(ModuleOp module, func::FuncOp entry, const GraphIndex &index, SemanticFacts &facts) {
  auto expressions = module->getAttrOfType<ArrayAttr>("tsp_source.axis_expressions");
  if (!expressions || expressions.empty())
    return success();
  auto ranges = module->getAttrOfType<ArrayAttr>("tsp_source.ranges");
  if (!ranges)
    return module.emitError("missing affine ranges");
  std::map<StringRef, Root> roots;
  auto number = [](DictionaryAttr row, StringRef key) -> std::optional<int64_t> {
    auto attr = row ? row.getAs<IntegerAttr>(key) : IntegerAttr();
    if (!attr || !attr.getType().isSignlessInteger(64))
      return std::nullopt;
    return attr.getInt();
  };
  for (auto item : ranges) {
    auto row = dyn_cast<DictionaryAttr>(item);
    auto name = row ? row.getAs<StringAttr>("symbol") : StringAttr();
    if (!name)
      return module.emitError("expected symbolic bounds");
    auto lo = number(row, "min"), hi = number(row, "max");
    if (!lo || !hi || *lo > *hi || !roots.emplace(name.getValue(), Root{*lo, *hi, false, {}, nullptr}).second)
      return module.emitError("invalid affine bounds");
  }
  SmallVector<Equation, 8> equations;
  for (auto item : expressions) {
    auto row = dyn_cast<DictionaryAttr>(item);
    if (!row)
      return module.emitError("invalid affine expression");
    auto pos = row.getAs<DenseI64ArrayAttr>("axis");
    auto offset = number(row, "offset");
    if (!pos || pos.size() != 2 || pos[0] < 0 || pos[0] >= entry.getNumArguments() || !offset)
      return module.emitError("invalid affine expression");
    auto &shape = facts.values[index.ids.at(entry.getArgument(pos[0]))].shape;
    if (!shape || pos[1] < 0 || uint64_t(pos[1]) >= shape->size())
      return module.emitError("invalid affine axis");

    Equation eq{pos[0], pos[1], *offset, {}};
    llvm::StringSet<> seenSyms;
    auto addTerm = [&](DictionaryAttr dict) -> LogicalResult {
      auto sym = dict ? dict.getAs<StringAttr>("root") : StringAttr();
      auto scale = number(dict, "scale");
      if (!sym || !roots.count(sym.getValue()))
        return module.emitError("missing affine root");
      if (!scale || *scale == 0 || !seenSyms.insert(sym.getValue()).second)
        return module.emitError("invalid affine expression");
      eq.terms.push_back({sym.getValue(), *scale});
      roots.at(sym.getValue()).used = true;
      return success();
    };
    if (auto terms = row.getAs<ArrayAttr>("terms")) {
      if (terms.empty())
        return module.emitError("invalid affine expression");
      for (Attribute t : terms)
        if (failed(addTerm(dyn_cast<DictionaryAttr>(t))))
          return failure();
    } else if (failed(addTerm(row))) {
      return failure();
    }
    equations.push_back(std::move(eq));
  }

  auto extent = [&](const Equation &eq) -> int64_t & {
    return (*facts.values[index.ids.at(entry.getArgument(eq.input))].shape)[eq.axis];
  };

  bool progress = true;
  while (progress) {
    progress = false;
    for (const auto &eq : equations) {
      int64_t n = extent(eq);
      if (n == unknownExtent)
        continue;
      __int128 rhs = __int128(n) - eq.offset;
      const Term *unknown = nullptr;
      size_t numUnknown = 0;
      for (const auto &term : eq.terms) {
        const auto &root = roots.at(term.symbol);
        if (root.value)
          rhs -= __int128(*root.value) * term.scale;
        else {
          unknown = &term;
          ++numUnknown;
        }
      }
      if (numUnknown == 0) {
        if (rhs != 0) {
          StringRef label = eq.terms.front().symbol;
          const auto &first = roots.at(label);
          auto err = module.emitError("conflicting affine bindings for ") << label;
          if (first.origin)
            err << " at input " << first.origin->input << " axis " << first.origin->axis << " and";
          else
            err << " at";
          return err << " input " << eq.input << " axis " << eq.axis;
        }
        continue;
      }
      if (numUnknown > 1)
        continue;
      auto &target = roots.at(unknown->symbol);
      if (rhs % unknown->scale != 0)
        return module.emitError("nonintegral affine binding for ") << unknown->symbol << " at input " << eq.input
               << " axis " << eq.axis;
      __int128 val = rhs / unknown->scale;
      if (val < target.low || val > target.high)
        return module.emitError("affine root outside declared bounds for ") << unknown->symbol;
      target.value = int64_t(val);
      target.origin = &eq;
      progress = true;
    }
    if (!progress) {
      for (auto &[name, root] : roots) {
        if (root.used && !root.value && root.low == root.high) {
          root.value = root.low;
          progress = true;
          break;
        }
      }
    }
  }

  Builder b(module);
  for (auto &[name, root] : roots) {
    if (root.used && !root.value)
      facts.guards.push_back(b.getDictionaryAttr({b.getNamedAttr("root", b.getStringAttr(name)),
                                                  b.getNamedAttr("rule", b.getStringAttr("affine"))}));
  }
  for (const auto &eq : equations) {
    __int128 actual = eq.offset;
    bool complete = true;
    for (const auto &term : eq.terms) {
      const auto &root = roots.at(term.symbol);
      if (!root.value) {
        complete = false;
        break;
      }
      actual += __int128(*root.value) * term.scale;
    }
    if (!complete)
      continue;
    if (actual < 0 || actual > INT64_MAX)
      return module.emitError("affine extent outside representable bounds for ") << eq.terms.front().symbol;
    int64_t &bound = extent(eq);
    if (bound != unknownExtent && bound != int64_t(actual)) {
      StringRef label = eq.terms.front().symbol;
      const auto &first = roots.at(label);
      auto err = module.emitError("conflicting affine bindings for ") << label;
      if (first.origin)
        err << " at input " << first.origin->input << " axis " << first.origin->axis << " and";
      else
        err << " at";
      return err << " input " << eq.input << " axis " << eq.axis;
    }
    bound = int64_t(actual);
  }
  return resultAxes(module, index, facts, roots);
}
} // namespace tspc::ir
