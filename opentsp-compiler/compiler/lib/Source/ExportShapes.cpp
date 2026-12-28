// Bind torch.export's symbolic input axes without evaluating Python. Supports
// linear SymPy affine combinations over named roots. The root ranges and derived
// ranges are independent source declarations.
#include "ExportFields.h"
#include "llvm/ADT/StringExtras.h"
#include <limits>
#include <map>

using namespace mlir;
namespace tspc::source {
namespace {
using namespace export_detail;

int64_t checkedInt64(__int128 value) {
  if (value < std::numeric_limits<int64_t>::min() || value > std::numeric_limits<int64_t>::max())
    throw Error("torch axis integer overflow");
  return int64_t(value);
}

struct Axis {
  std::map<std::string, int64_t> coeffs;
  int64_t offset = 0;

  static Axis constant(int64_t c) {
    Axis a;
    a.offset = c;
    return a;
  }

  static Axis add(Axis a, const Axis &b) {
    a.offset = checkedInt64(__int128(a.offset) + b.offset);
    for (const auto &[sym, c] : b.coeffs) {
      int64_t sum = checkedInt64(__int128(a.coeffs[sym]) + c);
      if (sum == 0)
        a.coeffs.erase(sym);
      else
        a.coeffs[sym] = sum;
    }
    return a;
  }

  static Axis mul(const Axis &a, const Axis &b) {
    if (!a.coeffs.empty() && !b.coeffs.empty())
      throw Error("nonlinear torch axis expression");
    const Axis &lin = a.coeffs.empty() ? b : a;
    int64_t factor = a.coeffs.empty() ? a.offset : b.offset;
    Axis out;
    out.offset = checkedInt64(__int128(lin.offset) * factor);
    if (factor != 0) {
      for (const auto &[sym, c] : lin.coeffs) {
        int64_t scaled = checkedInt64(__int128(c) * factor);
        if (scaled != 0)
          out.coeffs.emplace(sym, scaled);
      }
    }
    return out;
  }

  static std::string formatTerm(StringRef sym, int64_t coeff, bool leading) {
    uint64_t absC = coeff < 0 ? uint64_t(0) - uint64_t(coeff) : uint64_t(coeff);
    std::string term = (absC == 1 ? "" : std::to_string(absC) + "*") + sym.str();
    if (leading)
      return coeff < 0 ? "-" + term : term;
    return (coeff < 0 ? " - " : " + ") + term;
  }

  SmallVector<std::string, 3> labels() const {
    SmallVector<std::string, 3> candidates;
    auto buildOrder = [&](const std::vector<std::pair<std::string, int64_t>> &ordered, bool constFirst) {
      std::string text;
      if (constFirst) {
        text = std::to_string(offset);
        for (const auto &[sym, c] : ordered)
          text += formatTerm(sym, c, false);
        return text;
      }
      bool first = true;
      for (const auto &[sym, c] : ordered) {
        text += formatTerm(sym, c, first);
        first = false;
      }
      if (offset > 0)
        text += " + " + std::to_string(offset);
      else if (offset < 0)
        text += " - " + std::to_string(uint64_t(0) - uint64_t(offset));
      return text;
    };

    std::vector<std::pair<std::string, int64_t>> sorted(coeffs.begin(), coeffs.end());
    if (offset > 0 && !sorted.empty() && sorted.front().second < 0)
      candidates.push_back(buildOrder(sorted, /*constFirst=*/true));
    candidates.push_back(buildOrder(sorted, /*constFirst=*/false));
    if (sorted.size() == 2) {
      std::swap(sorted[0], sorted[1]);
      candidates.push_back(buildOrder(sorted, /*constFirst=*/false));
    }
    return candidates;
  }
};

// The archive stores SymPy's constructor syntax in tensor metadata and
// infix expressions in the range table. Bind by symbolic identity. Never
// use a sample hint as a bound or to decide which declaration matches.
class AxisParser {
  StringRef input;

  bool take(StringRef token) {
    input = input.ltrim();
    return input.consume_front(token);
  }
  void require(StringRef token) {
    if (!take(token))
      throw Error("invalid torch axis expression near " + input.take_front(48).str());
  }
  Axis parseExpr(unsigned depth = 0) {
    if (depth > 128)
      throw Error("deep torch axis expression");
    if (take("Integer(")) {
      int64_t n;
      if (input.consumeInteger(10, n))
        throw Error("invalid integer in torch axis expression");
      require(")");
      return Axis::constant(n);
    }
    if (take("Symbol(")) {
      char quote = 0;
      if (take("'"))
        quote = '\'';
      else if (take("\""))
        quote = '"';
      else
        throw Error("expected quoted torch axis symbol");
      StringRef name = input.take_until([quote](char c) { return c == quote; });
      if (name.empty() || name.size() == input.size())
        throw Error("empty or unterminated torch axis symbol");
      input = input.drop_front(name.size() + 1);
      while (take(",")) {
        auto key = input.take_while([](char c) { return llvm::isAlpha(c) || c == '_' || c == ' '; });
        input = input.drop_front(key.size());
        require("=");
        if (key.trim().empty() || (!take("True") && !take("False")))
          throw Error("invalid torch axis symbol attribute");
      }
      require(")");
      Axis sym;
      sym.coeffs[name.str()] = 1;
      return sym;
    }
    bool isAdd = take("Add(");
    if (!isAdd && !take("Mul("))
      throw Error("invalid torch axis expression near " + input.take_front(48).str());
    Axis acc = parseExpr(depth + 1);
    while (take(",")) {
      Axis rhs = parseExpr(depth + 1);
      acc = isAdd ? Axis::add(std::move(acc), rhs) : Axis::mul(acc, rhs);
    }
    require(")");
    return acc;
  }

public:
  explicit AxisParser(StringRef expression) : input(expression) {}
  Axis parse() {
    Axis result = parseExpr();
    if (!input.trim().empty() || result.coeffs.empty())
      throw Error("invalid torch axis expression");
    return result;
  }
};
} // namespace

ArrayAttr exportRanges(Builder &b, DictionaryAttr bounds) {
  SmallVector<Attribute> records;
  for (auto pair : bounds) {
    auto value = dyn_cast<DictionaryAttr>(pair.getValue());
    NamedAttrList record;
    record.set("symbol", pair.getName());
    for (StringRef key : {"min", "max"}) {
      auto field = (key + "_val").str();
      if (value && value.getAs<UnitAttr>(field)) {
        record.set(key, b.getI64IntegerAttr(key == "min" ? INT64_MIN : INT64_MAX));
        record.set(("open_" + key).str(), b.getBoolAttr(true));
      } else {
        record.set(key, b.getI64IntegerAttr(export_detail::integer(value, field)));
      }
    }
    records.push_back(record.getDictionary(b.getContext()));
  }
  return b.getArrayAttr(records);
}

TorchShapes exportShapes(Builder &b, ArrayAttr metadata, ArrayAttr ranges) {
  using namespace export_detail;
  if (!ranges || !metadata)
    throw Error("missing torch ranges or input metadata");
  std::map<std::string, DictionaryAttr> bounds;
  std::map<std::string, SmallVector<Attribute>> axes;
  SmallVector<Attribute> expressions, constraints;
  for (auto item : ranges) {
    auto range = dyn_cast<DictionaryAttr>(item);
    auto symbol = field<StringAttr>(range, "symbol");
    int64_t lo = integer(range, "min"), hi = integer(range, "max");
    if (symbol.empty() || !bounds.emplace(symbol.str(), range).second || lo > hi ||
        (range.contains("open_max") && (!field<BoolAttr>(range, "open_max").getValue() || hi != INT64_MAX)) ||
        (range.contains("open_min") && (!field<BoolAttr>(range, "open_min").getValue() || lo != INT64_MIN)))
      throw Error("invalid torch range");
  }
  for (auto [i, arg] : llvm::enumerate(metadata)) {
    auto value = dyn_cast<DictionaryAttr>(arg);
    auto sizes = value ? value.getAs<ArrayAttr>("sizes") : ArrayAttr();
    if (!sizes)
      continue;
    for (auto [j, extent] : llvm::enumerate(sizes)) {
      auto dim = dyn_cast<DictionaryAttr>(extent);
      auto expr = dim ? dim.getAs<DictionaryAttr>("as_expr") : DictionaryAttr();
      if (!expr)
        continue;
      Axis axis = AxisParser(field<StringAttr>(expr, "expr_str").getValue()).parse();
      for (const auto &[rootSym, coeff] : axis.coeffs) {
        (void)coeff;
        if (!bounds.count(rootSym))
          throw Error("missing torch range for " + rootSym);
      }
      auto candidates = axis.labels();
      std::string matchedLabel;
      for (const auto &cand : candidates) {
        if (bounds.count(cand)) {
          matchedLabel = cand;
          break;
        }
      }
      if (matchedLabel.empty())
        throw Error("missing torch range for " + candidates.front());
      auto index = b.getDenseI64ArrayAttr({int64_t(i), int64_t(j)});
      axes[matchedLabel].push_back(index);
      if (axis.coeffs.size() == 1) {
        const auto &[rootSym, scale] = *axis.coeffs.begin();
        expressions.push_back(b.getDictionaryAttr({
            b.getNamedAttr("axis", index), b.getNamedAttr("root", b.getStringAttr(rootSym)),
            b.getNamedAttr("scale", b.getI64IntegerAttr(scale)),
            b.getNamedAttr("offset", b.getI64IntegerAttr(axis.offset))}));
      } else {
        SmallVector<Attribute> terms;
        for (const auto &[rootSym, scale] : axis.coeffs)
          terms.push_back(b.getDictionaryAttr({
              b.getNamedAttr("root", b.getStringAttr(rootSym)),
              b.getNamedAttr("scale", b.getI64IntegerAttr(scale))}));
        expressions.push_back(b.getDictionaryAttr({
            b.getNamedAttr("axis", index),
            b.getNamedAttr("terms", b.getArrayAttr(terms)),
            b.getNamedAttr("offset", b.getI64IntegerAttr(axis.offset))}));
      }
    }
  }
  for (auto &[name, members] : axes) {
    auto range = bounds.at(name);
    NamedAttrList constraint;
    constraint.set("symbol", b.getStringAttr(name));
    constraint.set("axes", b.getArrayAttr(members));
    constraint.set("min", b.getI64IntegerAttr(std::max<int64_t>(0, integer(range, "min"))));
    constraint.set("max", range.get("max"));
    constraint.set("multiple", b.getI64IntegerAttr(1));
    constraints.push_back(constraint.getDictionary(b.getContext()));
  }
  return {b.getArrayAttr(constraints), b.getArrayAttr(expressions)};
}
} // namespace tspc::source
