#include "tspc/Source/Onnx.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include "tspc/Source/Storage.h"
#include "Storage.h"
#include "onnx/checker.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA1.h"
#include "llvm/Support/SHA256.h"
#include <charconv>
#include <map>
#include <numeric>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

using namespace mlir;
namespace tspc::source {
namespace {
// Convert initializer storage to bit patterns only. No model operation is
// evaluated during packing, including operations on immutable operands.
FailureOr<uint64_t> read(const onnx::TensorProto &tensor, Type type, int64_t index) {
  // ONNX packs two- and four-bit elements low bits first. In the
  // repeated-field representation each int32 entry holds a packed byte.
  unsigned width = type.getIntOrFloatBitWidth();
  if (width == 2 || width == 4) {
    int64_t slot = index / (8 / width);
    uint8_t byte;
    if (tensor.has_raw_data() && size_t(slot) < tensor.raw_data().size())
      byte = uint8_t(tensor.raw_data()[slot]);
    else if (!tensor.has_raw_data() && slot < tensor.int32_data_size())
      byte = uint8_t(tensor.int32_data(slot));
    else
      return failure();
    return uint64_t((byte >> ((index % (8 / width)) * width)) & ((1u << width) - 1));
  }
  if (tensor.has_raw_data()) {
    const auto &bytes = tensor.raw_data();
    uint64_t size = (type.getIntOrFloatBitWidth() + 7) / 8;
    if (uint64_t(index) >= bytes.size() / size)
      return failure();
    uint64_t bits = 0;
    for (uint64_t i = 0; i < size; ++i)
      bits |= uint64_t(uint8_t(bytes[index * size + i])) << (8 * i);
    return bits;
  }
  if (type.isF64() && index < tensor.double_data_size())
    return llvm::bit_cast<uint64_t>(tensor.double_data(index));
  if (type.isF32() && index < tensor.float_data_size())
    return uint64_t(llvm::bit_cast<uint32_t>(tensor.float_data(index)));
  if (type.isUnsignedInteger(32) || type.isUnsignedInteger(64)) {
    if (index < tensor.uint64_data_size())
      return tensor.uint64_data(index) & llvm::maskTrailingOnes<uint64_t>(width);
    return failure();
  }
  if (type.isInteger(64) && index < tensor.int64_data_size())
    return uint64_t(tensor.int64_data(index));
  if ((type.isInteger(32) || type.isInteger(16) || width == 8 || type.isInteger(1) || type.isF16() || type.isBF16()) &&
      index < tensor.int32_data_size()) {
    // An entry is a sign-extended element. Only the bits of the element count.
    if (width == 1)
      return uint64_t(tensor.int32_data(index) != 0);
    return uint64_t(uint32_t(tensor.int32_data(index))) & llvm::maskTrailingOnes<uint64_t>(width);
  }
  return failure();
}
} // namespace


FailureOr<SmallVector<uint64_t>> literalBits(StringRef payload, RankedTensorType type) {
  onnx::TensorProto proto;
  auto elem = type.getElementType();
  if (!proto.ParseFromString(payload.str()) || proto.data_location() == onnx::TensorProto::EXTERNAL ||
      elementType(type.getContext(), proto.data_type()) != elem || !type.hasStaticShape() ||
      !llvm::equal(type.getShape(), proto.dims()) || !elem.isIntOrFloat() || elem.getIntOrFloatBitWidth() > 64)
    return failure();
  SmallVector<uint64_t> values;
  int64_t size = type.getNumElements();
  for (int64_t i = 0; i < size; ++i) {
    auto element = read(proto, elem, i);
    if (failed(element))
      return failure();
    values.push_back(*element);
  }
  return values;
}

FailureOr<SmallVector<std::string>> literalStrings(StringRef payload, RankedTensorType type) {
  onnx::TensorProto proto;
  if (!proto.ParseFromString(payload.str()) || proto.data_location() == onnx::TensorProto::EXTERNAL ||
      proto.data_type() != onnx::TensorProto::STRING || !isa<StringType>(type.getElementType()) ||
      !type.hasStaticShape() || !llvm::equal(type.getShape(), proto.dims()) ||
      proto.string_data_size() != type.getNumElements())
    return failure();
  return SmallVector<std::string>(proto.string_data().begin(), proto.string_data().end());
}

namespace {
using Tensor = onnx::TensorProto;
using Error = std::runtime_error;

int width(int type) {
  switch (type) {
  case Tensor::UINT2: case Tensor::INT2: return 2;
  case Tensor::UINT4: case Tensor::INT4: case Tensor::FLOAT4E2M1: return 4;
  case Tensor::FLOAT6E2M3: case Tensor::FLOAT6E3M2: return 6;
  case Tensor::BOOL: case Tensor::INT8: case Tensor::UINT8: case Tensor::FLOAT8E4M3FN:
  case Tensor::FLOAT8E4M3FNUZ: case Tensor::FLOAT8E5M2: case Tensor::FLOAT8E5M2FNUZ:
  case Tensor::FLOAT8E8M0: return 8;
  case Tensor::INT16: case Tensor::UINT16: case Tensor::FLOAT16: case Tensor::BFLOAT16: return 16;
  case Tensor::INT32: case Tensor::UINT32: case Tensor::FLOAT: return 32;
  case Tensor::INT64: case Tensor::UINT64: case Tensor::DOUBLE: case Tensor::COMPLEX64: return 64;
  case Tensor::COMPLEX128: return 128;
  default: throw Error("invalid external raw tensor dtype");
  }
}

int64_t size(const Tensor &tensor) {
  __int128 bits = width(tensor.data_type());
  for (int64_t dim : tensor.dims()) {
    if (dim < 0)
      throw Error("negative external shape");
    if (dim == 0)
      bits = 0;
  }
  for (int64_t dim : tensor.dims()) {
    if (dim && bits > (__int128(INT64_MAX) * 8) / dim)
      throw Error("external size overflow");
    bits *= dim;
  }
  return (bits + 7) / 8;
}

int64_t number(const std::string &text, const char *field) {
  int64_t n;
  auto [position, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
  if (ec != std::errc() || position != text.data() + text.size() || n < 0)
    throw Error(std::string("invalid external ") + field);
  return n;
}

struct File {
  int fd;
  int64_t bytes;
  File(const std::string &root, const std::string &location, const std::string &name)
      : fd(onnx::checker::open_external_data(root, location, name, true)) {
    struct stat info;
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) {
      close(fd);
      throw Error("unreadable external tensor file");
    }
    bytes = info.st_size;
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
  ~File() { close(fd); }

  // Hash a span and show every byte of it to `sink`, with its position in the span. What the caller keeps is
  // then covered by the returned digest, even if the file changes between two reads.
  template <typename Hash>
  std::string digest(int64_t offset, int64_t length,
                     llvm::function_ref<void(int64_t, ArrayRef<uint8_t>)> sink = nullptr) const {
    if (offset < 0 || length < 0 || offset > bytes || length > bytes - offset)
      throw Error("truncated external tensor");
    Hash hash;
    std::vector<uint8_t> buffer(std::min<int64_t>(length, 1024 * 1024));
    int64_t position = 0;
    while (length) {
      auto count = pread(fd, buffer.data(), std::min<int64_t>(length, buffer.size()), offset);
      if (count < 0 && errno == EINTR)
        continue;
      if (count <= 0)
        throw Error("truncated external tensor during streaming read");
      hash.update(ArrayRef<uint8_t>(buffer.data(), count));
      if (sink)
        sink(position, ArrayRef<uint8_t>(buffer.data(), count));
      position += count;
      offset += count;
      length -= count;
    }
    return llvm::toHex(hash.final(), true);
  }
};

int64_t field(DictionaryAttr row, StringRef key);
StringRef text(DictionaryAttr row, StringRef key);

// The bytes that the source identity covers. Every later read has to give them again.
class Snapshot {
  std::string root;
  std::map<std::tuple<std::string, int64_t, int64_t>, std::string> digests;

public:
  Snapshot(std::string root, DictionaryAttr manifest) : root(std::move(root)) {
    for (auto slice : manifest.getAs<ArrayAttr>("slices").getAsRange<DictionaryAttr>())
      digests[{text(slice, "location").str(), field(slice, "offset"), field(slice, "length")}] =
          text(slice, "sha256").str();
  }

  // Copy ranges of `size` bytes at `starts`, which count from the start of the tensor.
  std::string read(const Tensor &tensor, const std::string &location, int64_t offset, int64_t length,
                   ArrayRef<int64_t> starts, int64_t size) const {
    auto known = digests.find({location, offset, length});
    if (known == digests.end())
      throw Error("external tensor '" + tensor.name() + "' is not part of the source identity");
    std::string out(starts.size() * size, 0);
    std::vector<size_t> order(starts.size());
    std::iota(order.begin(), order.end(), 0);
    llvm::stable_sort(order, [&](size_t a, size_t b) { return starts[a] < starts[b]; });
    size_t next = 0;
    auto copy = [&](int64_t position, ArrayRef<uint8_t> bytes) {
      int64_t end = position + bytes.size();
      while (next < order.size() && starts[order[next]] + size <= position)
        ++next;
      for (size_t i = next; i < order.size() && starts[order[i]] < end; ++i) {
        int64_t begin = std::max(position, starts[order[i]]), stop = std::min(end, starts[order[i]] + size);
        std::copy_n(bytes.begin() + (begin - position), stop - begin,
                    out.begin() + order[i] * size + (begin - starts[order[i]]));
      }
    };
    if (File(root, location, tensor.name()).digest<llvm::SHA256>(offset, length, copy) != known->second)
      throw Error("external tensor '" + tensor.name() + "' changed during the import");
    return out;
  }
};

// The pinned schema uses Protobuf Lite. Traverse every TensorProto owner,
// including sparse values and indices, function defaults and graph attributes.
struct TensorVisitor {
  llvm::function_ref<void(const Tensor &)> inspect;

  void visit(const Tensor &t) const {
    if (t.data_location() == Tensor::EXTERNAL)
      inspect(t);
  }
  void visit(const onnx::SparseTensorProto &t) const {
    visit(t.values());
    visit(t.indices());
  }
  template <typename List> void each(const List &list) const {
    for (auto &item : list)
      visit(item);
  }
  void visit(const onnx::AttributeProto &a) const {
    if (a.has_t())
      visit(a.t());
    if (a.has_sparse_tensor())
      visit(a.sparse_tensor());
    if (a.has_g())
      visit(a.g());
    each(a.tensors());
    each(a.sparse_tensors());
    each(a.graphs());
  }
  void visit(const onnx::NodeProto &node) const { each(node.attribute()); }
  void visit(const onnx::GraphProto &graph) const {
    each(graph.initializer());
    each(graph.sparse_initializer());
    each(graph.node());
  }
  void visit(const onnx::ModelProto &model) const {
    visit(model.graph());
    for (auto &fn : model.functions()) {
      each(fn.attribute_proto());
      each(fn.node());
    }
    for (auto &info : model.training_info()) {
      visit(info.initialization());
      visit(info.algorithm());
    }
  }
};

int64_t field(DictionaryAttr row, StringRef key) {
  auto number = row ? row.getAs<IntegerAttr>(key) : IntegerAttr();
  if (!number || !number.getType().isSignlessInteger(64) || number.getInt() < 0)
    throw Error("invalid external storage integer " + key.str());
  return number.getInt();
}

StringRef text(DictionaryAttr row, StringRef key) {
  auto value = row ? row.getAs<StringAttr>(key) : StringAttr();
  if (!value)
    throw Error("invalid external storage field " + key.str());
  return value.getValue();
}

std::string storageIdentity(DictionaryAttr manifest) {
  auto bindings = manifest.getAs<ArrayAttr>("bindings");
  auto slices = manifest.getAs<ArrayAttr>("slices");
  if (manifest.size() != 3 || !bindings || bindings.empty() || !slices || slices.empty())
    throw Error("incomplete external storage records");

  // The length-prefixed stream is independent of MLIR text formatting.
  llvm::SHA256 hash;
  hash.update("tspc.onnx.external.v1");
  auto put = [&](StringRef value) {
    hash.update(std::to_string(value.size()));
    hash.update(":");
    hash.update(value);
  };
  auto digest = [&](StringRef value) {
    if (value.size() != 64 || !llvm::all_of(value, [](char ch) { return llvm::isHexDigit(ch); }))
      throw Error("invalid external storage digest");
    put(value);
  };
  digest(text(manifest, "model"));
  put(std::to_string(slices.size()));
  for (auto entry : slices) {
    auto row = dyn_cast<DictionaryAttr>(entry);
    if (!row || row.size() != 5 || text(row, "endian") != "little" || text(row, "location").empty())
      throw Error("invalid external storage descriptor");
    put(text(row, "location"));
    auto offset = field(row, "offset");
    auto length = field(row, "length");
    if (length > INT64_MAX - offset)
      throw Error("external storage span overflow");
    put(std::to_string(offset));
    put(std::to_string(length));
    digest(text(row, "sha256"));
  }
  put(std::to_string(bindings.size()));
  for (auto entry : bindings) {
    auto row = dyn_cast<DictionaryAttr>(entry);
    auto shape = row ? row.getAs<DenseI64ArrayAttr>("shape") : DenseI64ArrayAttr();
    auto index = field(row, "slice");
    auto type = field(row, "dtype");
    if (!shape || row.size() != 5 || size_t(index) >= slices.size() || type > Tensor::DataType_MAX)
      throw Error("invalid external storage binding");
    Tensor tensor;
    tensor.set_data_type(type);
    put(text(row, "name"));
    put(std::to_string(index));
    put(std::to_string(type));
    put(std::to_string(shape.size()));
    for (int64_t dim : shape.asArrayRef()) {
      tensor.add_dims(dim);
      put(std::to_string(dim));
    }
    if (size(tensor) != field(cast<DictionaryAttr>(slices[index]), "length"))
      throw Error("external storage length inconsistent with type");
    digest(text(row, "proto"));
  }
  return llvm::toHex(hash.final(), true);
}
} // namespace

SourceStorage inspectStorage(MLIRContext *context, const onnx::ModelProto &model,
                             StringRef path, StringRef modelDigest) {
  Builder b(context);
  auto parent = llvm::sys::path::parent_path(path);
  std::string root = parent.empty() ? "." : parent.str();
  SmallVector<Attribute> records, slices;
  std::map<std::tuple<std::string, int64_t, int64_t>, size_t> spans;
  std::map<std::string, std::string> checksums;
  auto inspect = [&](const Tensor &t) {
    if (path == "-")
      throw Error("external data requires a model path");
    std::map<std::string, std::string> keys;
    for (auto &item : t.external_data())
      if (!keys.emplace(item.key(), item.value()).second)
        throw Error("duplicate external field " + item.key());
    auto &location = keys["location"];
    if (location.empty() || location.find('\0') != std::string::npos)
      throw Error("invalid external location");
    int64_t offset = keys.count("offset") ? number(keys.at("offset"), "offset") : 0;
    int64_t length = size(t);
    if (keys.count("length") && length != number(keys.at("length"), "length"))
      throw Error("external length inconsistent with tensor shape and type");
    if (length > INT64_MAX - offset)
      throw Error("external span overflow");
    File file(root, location, t.name());
    if (keys.count("checksum")) {
      auto &digest = checksums[location];
      if (digest.empty())
        digest = file.digest<llvm::SHA1>(0, file.bytes);
      if (!StringRef(digest).equals_insensitive(keys.at("checksum")))
        throw Error("external file checksum mismatch");
    }
    auto [it, inserted] = spans.emplace(std::make_tuple(location, offset, length), slices.size());
    if (inserted) {
      auto digest = file.digest<llvm::SHA256>(offset, length);
      slices.push_back(b.getDictionaryAttr({
          b.getNamedAttr("location", b.getStringAttr(location)), b.getNamedAttr("offset", b.getI64IntegerAttr(offset)),
          b.getNamedAttr("length", b.getI64IntegerAttr(length)), b.getNamedAttr("endian", b.getStringAttr("little")),
          b.getNamedAttr("sha256", b.getStringAttr(digest))}));
    }
    auto tensorHash = llvm::SHA256::hash(llvm::arrayRefFromStringRef(t.SerializeAsString()));
    records.push_back(b.getDictionaryAttr({
        b.getNamedAttr("name", b.getStringAttr(t.name())), b.getNamedAttr("slice", b.getI64IntegerAttr(it->second)),
        b.getNamedAttr("dtype", b.getI64IntegerAttr(t.data_type())),
        b.getNamedAttr("shape", b.getDenseI64ArrayAttr({t.dims().data(), size_t(t.dims_size())})),
        b.getNamedAttr("proto", b.getStringAttr(llvm::toHex(tensorHash, true)))}));
  };
  TensorVisitor{inspect}.visit(model);
  if (slices.empty())
    return {{}, modelDigest.str()};
  auto manifest = b.getDictionaryAttr({b.getNamedAttr("model", b.getStringAttr(modelDigest)),
                                       b.getNamedAttr("bindings", b.getArrayAttr(records)),
                                       b.getNamedAttr("slices", b.getArrayAttr(slices))});
  return {manifest, storageIdentity(manifest)};
}

LogicalResult verifyStorage(ModuleOp module) {
  auto manifest = module->getAttrOfType<DictionaryAttr>("tsp_source.storage");
  auto original = module->getAttrOfType<StringAttr>("tsp_source.model");
  if (!module->hasAttr("tsp_source.storage") && !module->hasAttr("tsp_source.model"))
    return success();
  auto program = module->getAttrOfType<DictionaryAttr>("tsp.program");
  auto source = program ? program.getAs<StringAttr>("source") : StringAttr();
  if (!source || !manifest || !original || manifest.get("model") != original)
    return module.emitError("missing external storage or original model identity");
  try {
    if (storageIdentity(manifest) != source.getValue())
      return module.emitError("changed external storage identity");
  } catch (const std::exception &e) {
    return module.emitError("invalid external storage: ") << e.what();
  }
  return success();
}

FailureOr<std::vector<uint8_t>> readExternal(ModuleOp module, StringRef root, int64_t occurrence,
                                             int64_t offset, int64_t length) {
  if (failed(verifyStorage(module)))
    return failure();
  auto manifest = module->getAttrOfType<DictionaryAttr>("tsp_source.storage");
  auto bindings = manifest ? manifest.getAs<ArrayAttr>("bindings") : ArrayAttr();
  if (!bindings || occurrence < 0 || size_t(occurrence) >= bindings.size())
    return module.emitError("no such external storage binding");
  try {
    auto binding = cast<DictionaryAttr>(bindings[occurrence]);
    auto slice = cast<DictionaryAttr>(manifest.getAs<ArrayAttr>("slices")[field(binding, "slice")]);
    int64_t span = field(slice, "length");
    if (offset < 0 || length < 0 || offset > span || length > span - offset)
      return module.emitError("read outside external slice");
    File file(root.str(), text(slice, "location").str(), text(binding, "name").str());
    std::vector<uint8_t> bytes(length);
    auto digest = file.digest<llvm::SHA256>(field(slice, "offset"), span, [&](int64_t at, ArrayRef<uint8_t> chunk) {
      int64_t begin = std::max(at, offset), end = std::min(at + int64_t(chunk.size()), offset + length);
      if (begin < end)
        std::copy_n(chunk.begin() + (begin - at), end - begin, bytes.begin() + (begin - offset));
    });
    if (digest != text(slice, "sha256"))
      return module.emitError("external content changed since import");
    return bytes;
  } catch (const std::exception &e) {
    return module.emitError("external storage read failed: ") << e.what();
  }
}

namespace {
bool decodeIntegerTensor(const Tensor &tensor, SmallVectorImpl<int64_t> &values, int64_t maxCount = 4096) {
  if (tensor.data_location() == Tensor::EXTERNAL)
    return false;
  if (tensor.data_type() != Tensor::INT64 && tensor.data_type() != Tensor::INT32)
    return false;
  int64_t total = 1;
  for (int64_t dim : tensor.dims()) {
    if (dim < 0 || dim > maxCount || (dim && total > maxCount / dim))
      return false;
    total *= dim;
  }
  values.clear();
  values.reserve(size_t(total));
  if (tensor.has_raw_data()) {
    const std::string &raw = tensor.raw_data();
    size_t elemSize = tensor.data_type() == Tensor::INT64 ? 8 : 4;
    if (raw.size() != size_t(total) * elemSize)
      return false;
    for (int64_t i = 0; i < total; ++i) {
      if (elemSize == 8) {
        uint64_t v = 0;
        for (size_t b = 0; b < 8; ++b)
          v |= uint64_t(uint8_t(raw[size_t(i) * 8 + b])) << (8 * b);
        values.push_back(int64_t(v));
      } else {
        uint32_t v = 0;
        for (size_t b = 0; b < 4; ++b)
          v |= uint32_t(uint8_t(raw[size_t(i) * 4 + b])) << (8 * b);
        values.push_back(int64_t(int32_t(v)));
      }
    }
    return true;
  }
  if (tensor.data_type() == Tensor::INT64) {
    if (tensor.int64_data_size() != total)
      return false;
    values.append(tensor.int64_data().begin(), tensor.int64_data().end());
    return true;
  }
  if (tensor.int32_data_size() != total)
    return false;
  for (int32_t v : tensor.int32_data())
    values.push_back(int64_t(v));
  return true;
}

void parseExternalMeta(const Tensor &t, std::string &location, int64_t &offset, int64_t &length) {
  std::map<std::string, std::string> keys;
  for (const auto &item : t.external_data())
    keys[item.key()] = item.value();
  location = keys["location"];
  if (location.empty() || location.find('\0') != std::string::npos)
    throw Error("invalid external location");
  offset = keys.count("offset") ? number(keys.at("offset"), "offset") : 0;
  length = size(t);
  if (keys.count("length") && length != number(keys.at("length"), "length"))
    throw Error("external length inconsistent with tensor shape and type");
}

void collectGraphUses(const onnx::GraphProto &graph, std::set<std::string> &used) {
  for (const auto &out : graph.output())
    used.insert(out.name());
  for (const auto &node : graph.node()) {
    for (const auto &in : node.input())
      if (!in.empty())
        used.insert(in);
    for (const auto &attr : node.attribute()) {
      if (attr.has_g())
        collectGraphUses(attr.g(), used);
      for (const auto &sub : attr.graphs())
        collectGraphUses(sub, used);
    }
  }
}

constexpr int64_t kMaxDirectBytes = 64LL * 1024 * 1024;

void materializeSubgraphs(onnx::GraphProto &graph, const Snapshot &snapshot) {
  for (auto &t : *graph.mutable_initializer()) {
    if (t.data_location() != Tensor::EXTERNAL)
      continue;
    std::string location;
    int64_t offset = 0, length = 0;
    parseExternalMeta(t, location, offset, length);
    if (length > kMaxDirectBytes)
      throw Error("external initializer '" + t.name() + "' exceeds 64 MiB materialization limit");
    t.set_raw_data(snapshot.read(t, location, offset, length, 0, length));
    t.clear_external_data();
    t.set_data_location(Tensor::DEFAULT);
  }
  for (auto &node : *graph.mutable_node()) {
    for (auto &attr : *node.mutable_attribute()) {
      if (attr.has_t() && attr.t().data_location() == Tensor::EXTERNAL) {
        auto *t = attr.mutable_t();
        std::string location;
        int64_t offset = 0, length = 0;
        parseExternalMeta(*t, location, offset, length);
        if (length > kMaxDirectBytes)
          throw Error("external attribute tensor '" + t->name() + "' exceeds 64 MiB materialization limit");
        t->set_raw_data(snapshot.read(*t, location, offset, length, 0, length));
        t->clear_external_data();
        t->set_data_location(Tensor::DEFAULT);
      }
      if (attr.has_g())
        materializeSubgraphs(*attr.mutable_g(), snapshot);
      for (auto &sub : *attr.mutable_graphs())
        materializeSubgraphs(sub, snapshot);
    }
  }
}
} // namespace

void materializeExternalInitializers(onnx::ModelProto &model, StringRef path, DictionaryAttr manifest) {
  auto parent = llvm::sys::path::parent_path(path);
  Snapshot snapshot(parent.empty() ? "." : parent.str(), manifest);
  onnx::GraphProto &graph = *model.mutable_graph();

  std::map<std::string, const Tensor *> extMap;
  std::map<std::string, Tensor> constTensors;
  std::set<std::string> knownNames;
  std::set<std::string> inputNames;
  for (const auto &v : graph.input()) {
    knownNames.insert(v.name());
    inputNames.insert(v.name());
  }
  for (const auto &t : graph.initializer()) {
    knownNames.insert(t.name());
    // Overridable top-level graph inputs are not immutable constants: never fold
    // Gather over an overridable table or overridable indices, and keep defaults.
    if (inputNames.count(t.name()))
      continue;
    if (t.data_location() == Tensor::EXTERNAL)
      extMap[t.name()] = &t;
    else
      constTensors[t.name()] = t;
  }
  for (const auto &node : graph.node()) {
    for (const auto &o : node.output())
      knownNames.insert(o);
    if (node.domain().empty() && node.op_type() == "Constant" && node.output_size() == 1) {
      for (const auto &attr : node.attribute()) {
        if (attr.name() == "value" && attr.has_t() && attr.t().data_location() != Tensor::EXTERNAL)
          constTensors[node.output(0)] = attr.t();
      }
    }
  }

  SmallVector<Tensor> foldedInits;
  size_t gatherSeq = 0;
  for (auto &node : *graph.mutable_node()) {
    if (!node.domain().empty() || node.op_type() != "Gather" || node.input_size() < 2 || node.output_size() != 1)
      continue;
    auto extIt = extMap.find(node.input(0));
    auto idxIt = constTensors.find(node.input(1));
    if (extIt == extMap.end() || idxIt == constTensors.end())
      continue;
    const Tensor &dataT = *extIt->second;
    const Tensor &idxT = idxIt->second;
    int bw = width(dataT.data_type());
    if (bw < 8 || bw % 8 != 0 || dataT.dims_size() == 0)
      continue;
    int64_t axis = 0;
    for (const auto &attr : node.attribute())
      if (attr.name() == "axis")
        axis = attr.i();
    if (axis < 0)
      axis += dataT.dims_size();
    if (axis < 0 || axis >= dataT.dims_size())
      continue;
    int64_t axisDim = dataT.dims(int(axis));
    SmallVector<int64_t> idxVals;
    if (!decodeIntegerTensor(idxT, idxVals))
      continue;
    int64_t outer = 1, innerElems = 1;
    for (int d = 0; d < axis; ++d)
      outer *= dataT.dims(d);
    for (int d = axis + 1; d < dataT.dims_size(); ++d)
      innerElems *= dataT.dims(d);
    int64_t sliceBytes = innerElems * (bw / 8);
    if (outer <= 0 || sliceBytes <= 0 || idxVals.size() > size_t(kMaxDirectBytes / std::max<int64_t>(1, outer * sliceBytes)))
      continue;

    std::string location;
    int64_t baseOffset = 0, totalLen = 0;
    parseExternalMeta(dataT, location, baseOffset, totalLen);
    std::vector<int64_t> starts;
    for (int64_t o = 0; o < outer; ++o) {
      for (int64_t rawIdx : idxVals) {
        int64_t idx = rawIdx < 0 ? rawIdx + axisDim : rawIdx;
        if (idx < 0 || idx >= axisDim)
          throw Error("external Gather index out of range");
        starts.push_back((o * axisDim + idx) * sliceBytes);
      }
    }

    std::string gathered = snapshot.read(dataT, location, baseOffset, totalLen, starts, sliceBytes);

    std::string cname;
    do {
      cname = "__tsp_ext_gather_" + std::to_string(gatherSeq++);
    } while (knownNames.count(cname));
    knownNames.insert(cname);

    Tensor folded;
    folded.set_name(cname);
    folded.set_data_type(dataT.data_type());
    folded.set_data_location(Tensor::DEFAULT);
    for (int d = 0; d < axis; ++d)
      folded.add_dims(dataT.dims(d));
    for (int64_t idim : idxT.dims())
      folded.add_dims(idim);
    for (int d = axis + 1; d < dataT.dims_size(); ++d)
      folded.add_dims(dataT.dims(d));
    folded.set_raw_data(std::move(gathered));
    foldedInits.push_back(std::move(folded));

    std::string outName = node.output(0);
    node.set_op_type("Identity");
    node.clear_attribute();
    node.clear_input();
    node.add_input(cname);
    node.set_output(0, outName);
  }
  for (auto &t : foldedInits)
    *graph.add_initializer() = std::move(t);

  std::set<std::string> used;
  collectGraphUses(graph, used);
  for (int i = graph.initializer_size() - 1; i >= 0; --i) {
    const auto &t = graph.initializer(i);
    if (t.data_location() == Tensor::EXTERNAL && !used.count(t.name()) && !inputNames.count(t.name()))
      graph.mutable_initializer()->DeleteSubrange(i, 1);
  }
  materializeSubgraphs(graph, snapshot);
}
} // namespace tspc::source
