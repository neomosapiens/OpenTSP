#include "Export.h"
#include "tspc/Source/Storage.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <archive.h>
#include <archive_entry.h>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

using namespace mlir;
namespace tspc::source {
namespace {
using Error = std::runtime_error;

json::Value parse(StringRef input, StringRef name) {
  auto result = json::parse(input);
  if (!result)
    throw Error("cannot parse PT2 " + name.str() + ": " + llvm::toString(result.takeError()));
  return std::move(*result);
}

void hashText(llvm::SHA256 &hash, StringRef text) {
  hash.update(std::to_string(text.size()));
  hash.update(":");
  hash.update(text);
}

void hashCanonicalJson(llvm::SHA256 &hash, const json::Value &value) {
  switch (value.kind()) {
  case json::Value::Null:
    hash.update("N");
    return;
  case json::Value::Boolean:
    hash.update(*value.getAsBoolean() ? "B1" : "B0");
    return;
  case json::Value::String:
    hash.update("S");
    hashText(hash, *value.getAsString());
    return;
  case json::Value::Number: {
    if (auto d = value.getAsNumber(); d && *d == 0.0 && std::signbit(*d)) {
      hash.update("D-0");
      return;
    }
    if (auto i = value.getAsInteger()) {
      hash.update("I");
      hashText(hash, std::to_string(*i));
      return;
    }
    if (auto u = value.getAsUINT64()) {
      hash.update("U");
      hashText(hash, std::to_string(*u));
      return;
    }
    if (auto d = value.getAsNumber()) {
      uint64_t bits = llvm::bit_cast<uint64_t>(*d);
      hash.update("D");
      hash.update(ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(&bits), sizeof(bits)));
      return;
    }
    throw Error("invalid PT2 JSON number");
  }
  case json::Value::Array: {
    const auto *arr = value.getAsArray();
    hash.update("A");
    hashText(hash, std::to_string(arr->size()));
    for (const auto &item : *arr)
      hashCanonicalJson(hash, item);
    return;
  }
  case json::Value::Object: {
    const auto *obj = value.getAsObject();
    SmallVector<std::pair<StringRef, const json::Value *>> keys;
    keys.reserve(obj->size());
    for (const auto &entry : *obj)
      keys.emplace_back(StringRef(entry.first), &entry.second);
    llvm::sort(keys, [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
    hash.update("O");
    hashText(hash, std::to_string(keys.size()));
    for (const auto &[k, v] : keys) {
      hashText(hash, k);
      hashCanonicalJson(hash, *v);
    }
    return;
  }
  }
}

struct Member {
  std::string metadata;
  std::string digest;
  int64_t bytes = 0;
};

// Do not execute Python or unpickle sample inputs. Read metadata and stream
// the resident tensors without unpacking files into the working directory.
std::map<std::string, Member> readMembers(StringRef bytes) {
  std::unique_ptr<archive, decltype(&archive_read_free)> handle(archive_read_new(), archive_read_free);
  auto *reader = handle.get();
  if (!reader || archive_read_support_format_zip(reader) != ARCHIVE_OK ||
      archive_read_open_memory(reader, bytes.data(), bytes.size()) != ARCHIVE_OK)
    throw Error("invalid PT2 archive");
  std::map<std::string, Member> members;
  std::string root;
  archive_entry *entry;
  std::vector<char> buffer(1024 * 1024);
  for (;;) {
    int status = archive_read_next_header(reader, &entry);
    if (status == ARCHIVE_EOF)
      break;
    if (status != ARCHIVE_OK || !archive_entry_pathname(entry))
      throw Error("cannot read PT2 member header");
    StringRef path(archive_entry_pathname(entry));
    auto [prefix, name] = path.split('/');
    if (prefix.empty() || (!root.empty() && prefix != root) || name.empty() || path.contains("../"))
      throw Error("inconsistent PT2 member path " + path.str());
    root = prefix.str();
    if (archive_entry_filetype(entry) == AE_IFDIR)
      continue;
    if (archive_entry_filetype(entry) != AE_IFREG)
      throw Error("invalid PT2 member type");
    auto [it, inserted] = members.try_emplace(name.str());
    if (!inserted)
      throw Error("duplicate PT2 member " + name.str());
    auto &member = it->second;
    bool metadata = name.ends_with(".json") || name == "byteorder" || name.starts_with("archive_");
    if (!metadata && !name.starts_with("data/weights/") && !name.starts_with("data/constants/"))
      continue;
    llvm::SHA256 hash;
    for (;;) {
      auto got = archive_read_data(reader, buffer.data(), buffer.size());
      if (got == 0)
        break;
      if (got < 0 || got > INT64_MAX - member.bytes)
        throw Error("could not read PT2 member " + name.str());
      member.bytes += got;
      if (metadata)
        member.metadata.append(buffer.data(), got);
      else
        hash.update(StringRef(buffer.data(), got));
    }
    if (archive_entry_size_is_set(entry) && archive_entry_size(entry) != member.bytes)
      throw Error("truncated PT2 member " + name.str());
    if (!metadata)
      member.digest = llvm::toHex(hash.final(), true);
  }
  return members;
}

std::vector<uint8_t> readVerifiedMemberBytes(StringRef archiveBytes, StringRef targetName, int64_t expectedBytes,
                                             StringRef expectedSha256) {
  std::unique_ptr<archive, decltype(&archive_read_free)> handle(archive_read_new(), archive_read_free);
  auto *reader = handle.get();
  if (!reader || archive_read_support_format_zip(reader) != ARCHIVE_OK ||
      archive_read_open_memory(reader, archiveBytes.data(), archiveBytes.size()) != ARCHIVE_OK)
    throw Error("invalid PT2 archive");
  std::string root;
  std::map<std::string, bool> seen;
  archive_entry *entry;
  std::vector<char> buffer(1024 * 1024);
  std::vector<uint8_t> payload;
  bool found = false;
  for (;;) {
    int status = archive_read_next_header(reader, &entry);
    if (status == ARCHIVE_EOF)
      break;
    if (status != ARCHIVE_OK || !archive_entry_pathname(entry))
      throw Error("cannot read PT2 member header");
    StringRef path(archive_entry_pathname(entry));
    auto [prefix, name] = path.split('/');
    if (prefix.empty() || (!root.empty() && prefix != root) || name.empty() || path.contains("../"))
      throw Error("inconsistent PT2 member path " + path.str());
    root = prefix.str();
    if (archive_entry_filetype(entry) == AE_IFDIR)
      continue;
    if (archive_entry_filetype(entry) != AE_IFREG)
      throw Error("invalid PT2 member type");
    if (!seen.emplace(name.str(), true).second)
      throw Error("duplicate PT2 member " + name.str());
    if (name != targetName)
      continue;
    found = true;
    llvm::SHA256 hash;
    int64_t bytes = 0;
    for (;;) {
      auto got = archive_read_data(reader, buffer.data(), buffer.size());
      if (got == 0)
        break;
      if (got < 0 || got > INT64_MAX - bytes)
        throw Error("could not read PT2 member " + name.str());
      bytes += got;
      hash.update(StringRef(buffer.data(), got));
      payload.insert(payload.end(), reinterpret_cast<const uint8_t *>(buffer.data()),
                     reinterpret_cast<const uint8_t *>(buffer.data() + got));
    }
    if (archive_entry_size_is_set(entry) && archive_entry_size(entry) != bytes)
      throw Error("truncated PT2 member " + name.str());
    if (bytes != expectedBytes || llvm::toHex(hash.final(), true) != expectedSha256)
      throw Error("PT2 tensor content changed since import");
  }
  if (!found)
    throw Error("missing PT2 member " + targetName.str());
  return payload;
}
} // namespace

ExportArchive readExport(MLIRContext *context, StringRef bytes) {
  auto members = readMembers(bytes);
  if (members["archive_format"].metadata != "pt2" || members["archive_version"].metadata != "0" ||
      members["byteorder"].metadata != "little")
    throw Error("unsupported PT2 archive version or byte order");
  auto program = parse(members["models/model.json"].metadata, "program");
  Builder b(context);
  NamedAttrList storage;
  llvm::SHA256 canonical;
  canonical.update("tspc.pt2.canonical.v1");
  hashText(canonical, members["archive_format"].metadata);
  hashText(canonical, members["archive_version"].metadata);
  hashText(canonical, members["byteorder"].metadata);
  hashCanonicalJson(canonical, program);

  for (StringRef category : {"weights", "constants"}) {
    auto base = ("data/" + category + "/").str();
    auto config = parse(members[base + "model_" + category.str() + "_config.json"].metadata, category);
    auto *entries = config.getAsObject() ? config.getAsObject()->getObject("config") : nullptr;
    if (!entries)
      throw Error("missing PT2 tensor table");
    std::map<std::string, const json::Value *> sortedEntries;
    for (auto &entry : *entries)
      sortedEntries.emplace(StringRef(entry.first).str(), &entry.second);
    hashText(canonical, category);
    hashText(canonical, std::to_string(sortedEntries.size()));

    NamedAttrList tensors;
    for (auto &[keyName, rawRecord] : sortedEntries) {
      auto *record = rawRecord->getAsObject();
      if (!record || record->getBoolean("use_pickle").value_or(true))
        throw Error("opaque PT2 constant requires an explicit source contract");
      auto key = record->getString("path_name");
      auto *meta = record->get("tensor_meta");
      auto it = key ? members.find(base + key->str()) : members.end();
      if (it == members.end() || it->second.digest.empty() || !meta || !meta->getAsObject())
        throw Error("unresolved PT2 tensor " + keyName);
      hashText(canonical, keyName);
      hashText(canonical, it->first);
      hashText(canonical, std::to_string(it->second.bytes));
      hashText(canonical, it->second.digest);
      hashCanonicalJson(canonical, *meta);
      tensors.set(StringRef(keyName), b.getDictionaryAttr({
          b.getNamedAttr("path", b.getStringAttr(it->first)), b.getNamedAttr("bytes", b.getI64IntegerAttr(it->second.bytes)),
          b.getNamedAttr("sha256", b.getStringAttr(it->second.digest)), b.getNamedAttr("meta", sourceAttribute(b, *meta))}));
    }
    storage.set(category, tensors.getDictionary(context));
  }
  return {std::move(program), storage.getDictionary(context), llvm::toHex(canonical.final(), true)};
}

FailureOr<std::vector<uint8_t>> readExportTensor(ModuleOp module, StringRef pt2Path, StringRef category,
                                                 StringRef name) {
  if (failed(verifyExport(module)))
    return failure();
  if (category != "weights" && category != "constants")
    return module.emitError("invalid PT2 tensor category ") << category;
  auto tensors = module->getAttrOfType<DictionaryAttr>("tsp_source.tensors");
  auto group = tensors ? tensors.getAs<DictionaryAttr>(category) : DictionaryAttr();
  auto record = group ? group.getAs<DictionaryAttr>(name) : DictionaryAttr();
  if (!record)
    return module.emitError("unknown PT2 tensor ") << category << "/" << name;
  auto path = record.getAs<StringAttr>("path");
  auto expectedBytes = record.getAs<IntegerAttr>("bytes");
  auto sha = record.getAs<StringAttr>("sha256");
  auto meta = record.getAs<DictionaryAttr>("meta");
  if (!path || !expectedBytes || !sha || !meta)
    return module.emitError("malformed PT2 tensor storage record");
  auto buffer = llvm::MemoryBuffer::getFile(pt2Path, false, false);
  if (!buffer)
    return module.emitError("cannot open PT2 archive ") << pt2Path << ": " << buffer.getError().message();
  try {
    auto raw = readVerifiedMemberBytes((*buffer)->getBuffer(), path.getValue(), expectedBytes.getInt(), sha.getValue());
    auto tensorTy = dyn_cast<RankedTensorType>(torchType(module.getContext(), meta));
    if (!tensorTy || !tensorTy.hasStaticShape())
      return module.emitError("PT2 tensor storage requires a static ranked tensor");
    auto elem = tensorTy.getElementType();
    auto complex = dyn_cast<ComplexType>(elem);
    int64_t widthBits = complex ? 2 * complex.getElementType().getIntOrFloatBitWidth() : elem.getIntOrFloatBitWidth();
    int64_t elemBytes = (widthBits + 7) / 8;
    int64_t totalElems = tensorTy.getNumElements();
    if (totalElems == 0)
      return std::vector<uint8_t>{};
    auto offsetDict = meta.getAs<DictionaryAttr>("storage_offset");
    auto offsetAttr = offsetDict ? offsetDict.getAs<IntegerAttr>("as_int") : IntegerAttr();
    auto stridesAttr = meta.getAs<ArrayAttr>("strides");
    if (!offsetAttr || !stridesAttr || stridesAttr.size() != size_t(tensorTy.getRank()))
      return module.emitError("malformed PT2 tensor strided metadata");
    int64_t offset = offsetAttr.getInt();
    SmallVector<int64_t> strides;
    for (Attribute attr : stridesAttr) {
      auto d = dyn_cast_if_present<DictionaryAttr>(attr);
      auto s = d ? d.getAs<IntegerAttr>("as_int") : IntegerAttr();
      if (!s || s.getInt() < 0)
        return module.emitError("invalid PT2 tensor stride");
      strides.push_back(s.getInt());
    }
    std::vector<uint8_t> out(size_t(totalElems) * size_t(elemBytes));
    auto shape = tensorTy.getShape();
    int64_t expectedStride = 1;
    bool contiguous = (offset == 0);
    for (size_t i = shape.size(); i-- > 0;) {
      if (shape[i] != 1 && strides[i] != expectedStride)
        contiguous = false;
      expectedStride *= shape[i];
    }
    if (contiguous && uint64_t(totalElems) * uint64_t(elemBytes) <= raw.size()) {
      std::memcpy(out.data(), raw.data(), out.size());
      return out;
    }
    for (int64_t flat = 0; flat < totalElems; ++flat) {
      int64_t rem = flat;
      int64_t elemOffset = offset;
      for (size_t d = shape.size(); d-- > 0;) {
        int64_t coord = rem % shape[d];
        rem /= shape[d];
        elemOffset += coord * strides[d];
      }
      if (elemOffset < 0 || uint64_t(elemOffset + 1) * uint64_t(elemBytes) > raw.size())
        return module.emitError("PT2 strided tensor index exceeds verified member");
      std::memcpy(out.data() + size_t(flat) * size_t(elemBytes),
                  raw.data() + size_t(elemOffset) * size_t(elemBytes), size_t(elemBytes));
    }
    return out;
  } catch (const std::exception &e) {
    return module.emitError("PT2 storage verification failed: ") << e.what();
  }
}
} // namespace tspc::source
