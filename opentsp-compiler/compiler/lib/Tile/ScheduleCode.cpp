#include "tspc/Tile/ScheduleCode.h"
#include "tspc/Tile/TileDialect.h"
#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/LEB128.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace tspc::tile;

MLIR_DEFINE_EXPLICIT_TYPE_ID(tspc::tile::CodeAttr)

struct tspc::tile::detail::CodeAttrStorage : AttributeStorage {
  using KeyTy = std::pair<StringRef, int64_t>;
  CodeAttrStorage(StringRef buffer, int64_t last) : buffer(buffer), last(last) {}
  bool operator==(const KeyTy &key) const { return key.second == last && key.first == buffer; }
  static llvm::hash_code hashKey(const KeyTy &key) { return llvm::hash_combine(key.first, key.second); }
  static CodeAttrStorage *construct(AttributeStorageAllocator &allocator, const KeyTy &key) {
    return new (allocator.allocate<CodeAttrStorage>()) CodeAttrStorage(allocator.copyInto(key.first), key.second);
  }
  StringRef buffer;
  int64_t last;
};

namespace {
void appendSigned(std::string &out, int64_t value) {
  uint8_t bytes[16];
  out.append(reinterpret_cast<char *>(bytes), llvm::encodeSLEB128(value, bytes));
}

// Each instruction is the distance from the previous cycle, the queue and the number of the text. A text that is
// not numbered yet follows with its length. Returns false for a malformed buffer.
bool decode(StringRef buffer, function_ref<void(int64_t, int64_t, StringRef)> visit) {
  const auto *at = reinterpret_cast<const uint8_t *>(buffer.begin());
  const auto *end = reinterpret_cast<const uint8_t *>(buffer.end());
  bool valid = true;
  SmallVector<StringRef> texts;
  auto next = [&] {
    unsigned size = 0;
    const char *error = nullptr;
    int64_t value = llvm::decodeSLEB128(at, &size, end, &error);
    valid &= !error;
    at += error ? 0 : size;
    return value;
  };
  uint64_t cycle = 0;
  while (at != end) {
    cycle += uint64_t(next());
    int64_t queue = next(), text = next();
    if (!valid || text < 0 || text > int64_t(texts.size()))
      return false;
    if (text == int64_t(texts.size())) {
      int64_t length = next();
      if (!valid || length < 0 || length > end - at)
        return false;
      texts.push_back(StringRef(reinterpret_cast<const char *>(at), size_t(length)));
      at += length;
    }
    visit(int64_t(cycle), queue, texts[size_t(text)]);
  }
  return true;
}

struct TileBytecode : BytecodeDialectInterface {
  using BytecodeDialectInterface::BytecodeDialectInterface;

  LogicalResult writeAttribute(Attribute attr, DialectBytecodeWriter &writer) const override {
    auto code = dyn_cast<CodeAttr>(attr);
    if (!code)
      return failure();
    writer.writeVarInt(0); // the kind of attribute
    writer.writeSignedVarInt(code.getLast());
    writer.writeOwnedBlob(ArrayRef<char>(code.getImpl()->buffer.data(), code.getImpl()->buffer.size()));
    return success();
  }

  Attribute readAttribute(DialectBytecodeReader &reader) const override {
    uint64_t kind;
    int64_t last;
    ArrayRef<char> blob;
    if (failed(reader.readVarInt(kind)))
      return {};
    if (kind != 0) {
      reader.emitError("unknown tsp_tile attribute ") << kind;
      return {};
    }
    if (failed(reader.readSignedVarInt(last)) || failed(reader.readBlob(blob)))
      return {};
    StringRef buffer(blob.data(), blob.size());
    CodeAttr::Builder code;
    if (!decode(buffer, [&](int64_t cycle, int64_t queue, StringRef text) { code.add(cycle, queue, text); })) {
      reader.emitError("malformed schedule instructions");
      return {};
    }
    return code.finish(getContext(), last);
  }
};
} // namespace

void CodeAttr::Builder::add(int64_t cycle, int64_t queue, StringRef text) {
  appendSigned(buffer, int64_t(uint64_t(cycle) - uint64_t(previous)));
  appendSigned(buffer, queue);
  auto [number, added] = texts.try_emplace(text, int64_t(texts.size()));
  appendSigned(buffer, number->second);
  if (added) {
    appendSigned(buffer, int64_t(text.size()));
    buffer.append(text.data(), text.size());
  }
  previous = cycle;
}

CodeAttr CodeAttr::Builder::finish(MLIRContext *ctx, int64_t last) const {
  return CodeAttr::get(ctx, StringRef(buffer), last);
}

bool CodeAttr::Builder::matches(Attribute attr, int64_t last) const {
  auto code = dyn_cast_or_null<CodeAttr>(attr);
  return code && code.getLast() == last && code.getImpl()->buffer == buffer;
}

int64_t CodeAttr::getLast() const { return getImpl()->last; }

void CodeAttr::walk(function_ref<void(int64_t, int64_t, StringRef)> visit) const { decode(getImpl()->buffer, visit); }

void CodeAttr::print(DialectAsmPrinter &printer) const {
  raw_ostream &os = printer.getStream();
  os << mnemonic << "<instructions = [";
  bool first = true;
  walk([&](int64_t cycle, int64_t queue, StringRef text) {
    if (!first)
      os << ", ";
    first = false;
    os << "{cycle = " << cycle << " : i64, queue = " << queue << " : i64, text = \"";
    llvm::printEscapedString(text, os);
    os << "\"}";
  });
  os << "], last = " << getLast() << " : i64>";
}

Attribute CodeAttr::parse(DialectAsmParser &parser) {
  Builder code;
  Type i64 = parser.getBuilder().getI64Type();
  auto number = [&](StringRef name, int64_t &value) -> ParseResult {
    Type type;
    if (parser.parseKeyword(name) || parser.parseEqual() || parser.parseInteger(value))
      return failure();
    SMLoc at = parser.getCurrentLocation();
    if (parser.parseColonType(type))
      return failure();
    return type == i64 ? ParseResult(success()) : ParseResult(parser.emitError(at, "expected i64"));
  };
  auto instruction = [&]() -> ParseResult {
    int64_t cycle, queue;
    std::string text;
    if (parser.parseLBrace() || number("cycle", cycle) || parser.parseComma() || number("queue", queue) ||
        parser.parseComma() || parser.parseKeyword("text") || parser.parseEqual() || parser.parseString(&text) ||
        parser.parseRBrace())
      return failure();
    code.add(cycle, queue, text);
    return success();
  };
  int64_t last;
  if (parser.parseLess() || parser.parseKeyword("instructions") || parser.parseEqual() ||
      parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, instruction) || parser.parseComma() ||
      number("last", last) || parser.parseGreater())
    return {};
  return code.finish(parser.getContext(), last);
}

Attribute TileDialect::parseAttribute(DialectAsmParser &parser, Type) const {
  StringRef kind;
  if (parser.parseKeyword(&kind))
    return {};
  if (kind == CodeAttr::mnemonic)
    return CodeAttr::parse(parser);
  parser.emitError(parser.getNameLoc(), "unknown tsp_tile attribute '") << kind << "'";
  return {};
}

void TileDialect::printAttribute(Attribute attr, DialectAsmPrinter &printer) const {
  cast<CodeAttr>(attr).print(printer);
}

void TileDialect::registerCode() {
  addAttributes<CodeAttr>();
  addInterfaces<TileBytecode>();
}
