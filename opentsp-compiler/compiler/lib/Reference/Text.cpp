// Logical text operations use byte-exact storage. Unicode is interpreted only
// where the source specifies casing, whitespace or a character class.
#include "Operators.h"
#include "llvm/ADT/StringSet.h"
#include <cmath>
#include <charconv>
#include <re2/re2.h>
#include <unicode/locid.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>

using namespace mlir;
namespace tspc::reference {
namespace {
using Words = std::vector<std::string>;

Words fields(const std::string &s, StringRef delimiter, int64_t limit) {
  Words result;
  auto canSplit = [&] { return limit < 0 || int64_t(result.size()) < limit; };
  if (!delimiter.empty()) {
    size_t start = 0;
    while (canSplit()) {
      auto pos = StringRef(s).find(delimiter, start);
      if (pos == StringRef::npos) break;
      result.emplace_back(s, start, pos - start);
      start = pos + delimiter.size();
    }
    result.emplace_back(s, start);
    return result;
  }
  // With whitespace splitting, skip the run before the first word. Once
  // maxsplit is reached, preserve the exact suffix from the next word.
  size_t pos = 0, start = std::string::npos;
  while (pos < s.size()) {
    size_t before = pos;
    UChar32 cp;
    U8_NEXT(s.data(), pos, s.size(), cp);
    if (cp < 0) throw Error("malformed UTF-8 in StringSplit");
    if (u_isUWhiteSpace(cp) || (cp >= 0x1c && cp <= 0x1f)) {
      if (start != std::string::npos) result.emplace_back(s, start, before - start);
      start = std::string::npos;
    } else if (start == std::string::npos) {
      start = before;
      if (!canSplit()) break;
    }
  }
  if (start != std::string::npos) result.emplace_back(s, start);
  return result;
}

Tensor normalizeWords(Call call) {
  const Tensor &x = call.inputs[0];
  if (x.shape.size() != 1 && (x.shape.size() != 2 || x.shape[0] != 1))
    throw Error("invalid StringNormalizer shape");
  auto locale = icu::Locale::createCanonical(call.text("locale", "en_US").c_str());
  auto change = [&](StringRef word, StringRef action) {
    if (action == "NONE") return word.str();
    if (word.size() > INT32_MAX) throw Error("ICU word length overflow");
    auto s = icu::UnicodeString::fromUTF8(icu::StringPiece(word.data(), word.size()));
    if (action == "LOWER") s.toLower(locale);
    else if (action == "UPPER") s.toUpper(locale);
    else throw Error("unknown StringNormalizer action");
    std::string result;
    s.toUTF8String(result);
    return result;
  };
  StringRef comparison = call.integer("is_case_sensitive") ? "NONE" : "LOWER";
  auto action = call.text("case_change_action", "NONE");
  llvm::StringSet<> stop;
  if (auto words = call.op.params.getAs<ArrayAttr>("stopwords"))
    for (auto item : words) stop.insert(change(cast<StringAttr>(item).getValue(), comparison));
  Words kept;
  for (int64_t i = 0; i < x.count(); ++i) {
    auto &word = x.stringAt(i);
    if (!stop.contains(change(word, comparison))) kept.push_back(change(word, action));
  }
  if (kept.empty()) kept.emplace_back();
  auto shape = x.shape;
  shape.back() = kept.size();
  Tensor out(x.element, shape);
  *out.strings = std::move(kept);
  return out;
}

std::string asText(const Tensor &value, int64_t i) {
  if (value.element.isInteger(64)) {
    uint64_t bits = value.read<uint64_t>(i);
    if (value.element.isUnsignedInteger(64)) return std::to_string(bits);
    return std::to_string(value.read<int64_t>(i));
  }
  if (isa<IntegerType>(value.element))
    return std::to_string(int64_t(number(value, i)));
  char buffer[768];
  double v = number(value, i);
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-INF" : "INF";
  auto end = buffer + sizeof(buffer);
  auto result = value.element.isF64() ? std::to_chars(buffer, end, v, std::chars_format::fixed)
                                      : std::to_chars(buffer, end, float(v), std::chars_format::fixed);
  if (result.ec != std::errc()) throw Error("string conversion overflow");
  return {buffer, result.ptr};
}
} // namespace

Tensor textCast(const Tensor &src, Type element) {
  if (src.element == element) return src;
  Tensor out(element, src.shape);
  for (int64_t i = 0; i < out.count(); ++i) {
    if (out.strings) {
      (*out.strings)[i] = asText(src, i);
      continue;
    }
    auto word = StringRef(src.stringAt(i)).trim();
    word.consume_front("+");
    if (element.isInteger(64)) {
      uint64_t u;
      int64_t s;
      if (element.isUnsignedInteger(64) && !word.getAsInteger(10, u)) {
        out.write(i, u);
        continue;
      }
      if (!element.isUnsignedInteger(64) && !word.getAsInteger(10, s)) {
        out.write(i, s);
        continue;
      }
    }
    Real v;
    auto end = word.data() + word.size();
    auto parsed = std::from_chars(word.data(), end, v);
    if (parsed.ec != std::errc() || parsed.ptr != end)
      throw Error("invalid string cast");
    convert(out, i, v, true);
  }
  return out;
}

Results textRecords(Call call) {
  auto &x = call.inputs[0];
  if (call.name == "StringConcat") {
    auto &y = call.inputs[1];
    Tensor out(call.element, broadcast(call.inputs));
    for (int64_t i = 0; i < out.count(); ++i)
      (*out.strings)[i] = x.stringAt(broadcastOffset(x, out.shape, i)) +
                          y.stringAt(broadcastOffset(y, out.shape, i));
    return {out};
  }
  if (call.name == "StringNormalizer") return {normalizeWords(call)};
  if (call.name == "RegexFullMatch") {
    RE2 pattern(call.text("pattern"));
    if (!pattern.ok()) throw Error("invalid RE2 expression");
    Tensor out(call.element, x.shape);
    for (int64_t i = 0; i < out.count(); ++i)
      out.write<uint8_t>(i, RE2::FullMatch(x.stringAt(i), pattern));
    return {out};
  }
  auto delimiter = call.text("delimiter");
  int64_t limit = call.integer("maxsplit", -1), width = 0;
  std::vector<Words> rows;
  Tensor lengths(call.resultType(1, IntegerType::get(x.element.getContext(), 64)), x.shape);
  for (int64_t i = 0; i < x.count(); ++i) {
    rows.push_back(fields(x.stringAt(i), delimiter, limit));
    int64_t n = rows.back().size();
    lengths.write(i, n);
    width = std::max(width, n);
  }
  auto shape = x.shape;
  shape.push_back(width);
  Tensor out(call.element, shape);
  for (auto [i, row] : llvm::enumerate(rows))
    std::move(row.begin(), row.end(), out.strings->begin() + i * width);
  return {out, lengths};
}
} // namespace tspc::reference
