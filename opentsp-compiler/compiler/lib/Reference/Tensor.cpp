#include "Operators.h"
#include <set>
#include "stablehlo/dialect/StablehloOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "tspc/Source/Onnx.h"
#include "tspc/Source/Storage.h"
#include "llvm/Support/SHA256.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringExtras.h"

using namespace mlir;
namespace tspc::reference {
namespace {
StringRef dtype(Type type) {
  if (auto quantized = dyn_cast<quant::QuantizedType>(type)) return dtype(quantized.getStorageType());
  if (auto complex = dyn_cast<ComplexType>(type)) {
    if (complex.getElementType().isF32()) return "complex64";
    if (complex.getElementType().isF64()) return "complex128";
  }
  if (isa<source::StringType>(type)) return "string";
  if (type.isInteger(1))
    return "bool";
  if (type.isBF16()) return "bfloat16";
  if (isa<Float4E2M1FNType>(type)) return "float4_e2m1fn";
  if (isa<Float6E2M3FNType>(type)) return "float6_e2m3fn";
  if (isa<Float6E3M2FNType>(type)) return "float6_e3m2fn";
  if (isa<Float8E3M4Type>(type)) return "float8_e3m4";
  if (isa<Float8E4M3Type>(type)) return "float8_e4m3";
  if (isa<Float8E4M3B11FNUZType>(type)) return "float8_e4m3b11fnuz";
  if (isa<Float8E5M3FNUType>(type)) return "float8_e5m3fnu";
  if (isa<Float8E4M3FNType>(type)) return "float8_e4m3fn";
  if (isa<Float8E4M3FNUZType>(type)) return "float8_e4m3fnuz";
  if (isa<Float8E5M2Type>(type)) return "float8_e5m2";
  if (isa<Float8E5M2FNUZType>(type)) return "float8_e5m2fnuz";
  if (isa<Float8E8M0FNUType>(type)) return "float8_e8m0fnu";
  if (type.isF64())
    return "float64";
  if (type.isF16())
    return "float16";
  if (type.isF32())
    return "float32";
  if (auto integer = dyn_cast<IntegerType>(type)) {
    switch (integer.getWidth()) {
    case 2: return integer.isUnsigned() ? "uint2" : "int2";
    case 4: return integer.isUnsigned() ? "uint4" : "int4";
    case 8: return integer.isUnsigned() ? "uint8" : "int8";
    case 16: return integer.isUnsigned() ? "uint16" : "int16";
    case 32: return integer.isUnsigned() ? "uint32" : "int32";
    case 64: return integer.isUnsigned() ? "uint64" : "int64";
    default: break;
    }
  }
  throw Error("unknown reference dtype");
}
} // namespace

int64_t elements(ArrayRef<int64_t> dims) {
  for (auto n : dims)
    if (n < 0)
      throw Error("negative tensor extent");
  if (llvm::is_contained(dims, 0))
    return 0;
  int64_t result = 1;
  for (auto n : dims) {
    if (n > INT64_MAX / result)
      throw Error("tensor size overflow");
    result *= n;
  }
  return result;
}

bool compatible(Type actual, Type expected) {
  if (auto seq = dyn_cast<source::SequenceType>(expected)) {
    auto other = dyn_cast<source::SequenceType>(actual);
    return other && compatible(other.getElementType(), seq.getElementType());
  }
  if (auto opt = dyn_cast<source::OptionalType>(expected)) {
    auto other = dyn_cast<source::OptionalType>(actual);
    return other && compatible(other.getElementType(), opt.getElementType());
  }
  return getElementTypeOrSelf(actual) == getElementTypeOrSelf(expected);
}

size_t Tensor::width() const {
  if (auto complex = dyn_cast_or_null<ComplexType>(element))
    return 2 * ((complex.getElementType().getIntOrFloatBitWidth() + 7) / 8);
  if (auto q = dyn_cast_or_null<quant::QuantizedType>(element))
    return (q.getStorageTypeIntegralWidth() + 7) / 8;
  if (!element || !element.isIntOrFloat())
    throw Error("invalid reference type");
  return (element.getIntOrFloatBitWidth() + 7) / 8;
}

Tensor::Tensor(Type type, Extents dims) : element(type), shape(std::move(dims)) {
  if (isa<source::StringType>(type)) {
    strings = std::make_shared<std::vector<std::string>>(count());
    return;
  }
  if (uint64_t(count()) > SIZE_MAX / width())
    throw Error("tensor byte size overflow");
  data = std::make_shared<std::vector<uint8_t>>(count() * width());
}

const std::string &Tensor::stringAt(int64_t i) const {
  if (!strings || i < 0 || i >= count())
    throw Error("string access outside tensor");
  return strings->at(storage(i));
}

json::Object Tensor::encode() const {
  if (isa<stablehlo::TokenType>(element)) return json::Object{{"token", true}};
  if (isa<NoneType>(element)) return json::Object{{"none", true}};
  if (isa<source::MapType>(element)) {
    if (members.size() != 2 || members[0].shape != members[1].shape || members[0].shape.size() != 1)
      throw Error("missing map payloads");
    return json::Object{{"map", json::Array{members[0].encode(), members[1].encode()}}};
  }
  if (isa<TupleType>(element)) {
    json::Array entries;
    for (const auto &member : members) entries.push_back(member.encode());
    return json::Object{{"tuple", std::move(entries)}};
  }
  if (isa<source::SequenceType>(element)) {
    json::Array entries;
    for (const auto &member : members)
      entries.push_back(member.encode());
    return json::Object{{"sequence", std::move(entries)}};
  }
  if (isa<source::OptionalType>(element)) {
    json::Object object;
    object["optional"] = members.empty() ? json::Value(nullptr) : json::Value(members.front().encode());
    return object;
  }
  json::Array dims;
  for (auto n : shape)
    dims.push_back(n);
  if (strings) {
    json::Array items;
    for (int64_t i = 0; i < count(); ++i)
      items.push_back(llvm::toHex(stringAt(i), true));
    return json::Object{{"dtype", "string"}, {"shape", std::move(dims)}, {"strings", std::move(items)}};
  }
  std::vector<uint8_t> bytes;
  if (!data || addresses) {
    if (uint64_t(count()) > SIZE_MAX / width())
      throw Error("tensor output size overflow");
    bytes.resize(count() * width());
    copy(0, bytes);
  }
  json::Object result{{"dtype", dtype(element)}, {"shape", std::move(dims)},
                      {"bytes", llvm::toHex(data && !addresses ? *data : bytes, true)}};
  if (isa<quant::QuantizedType>(element)) {
    std::string spec;
    llvm::raw_string_ostream os(spec);
    element.print(os);
    result["quantization"] = spec;
  }
  return result;
}

Tensor Tensor::decode(Type type, const json::Value &item) {
  auto *object = item.getAsObject();
  if (auto map = dyn_cast<source::MapType>(type)) {
    auto *pair = object ? object->getArray("map") : nullptr;
    if (!pair || pair->size() != 2) throw Error("missing keys or values");
    Tensor result;
    result.element = type;
    auto vector = [&](Type t, const json::Value &data) {
      auto v = decode(UnrankedTensorType::get(getElementTypeOrSelf(t)), data);
      if (v.shape.size() != 1) throw Error("map expects vectors");
      return v;
    };
    auto keys = vector(map.getKeyType(), pair->front());
    auto values = vector(map.getValueType(), pair->back());
    if (keys.count() != values.count()) throw Error("map has unequal lengths");
    std::set<std::string> seen;
    for (int64_t i = 0; i < keys.count(); ++i) {
      std::string key;
      if (keys.strings) key = keys.stringAt(i);
      else {
        key.resize(keys.width());
        keys.copy(i, {reinterpret_cast<uint8_t *>(key.data()), key.size()});
      }
      if (!seen.insert(key).second) throw Error("duplicate map key");
    }
    result.members = {std::move(keys), std::move(values)};
    return result;
  }
  if (auto sequence = dyn_cast<source::SequenceType>(type)) {
    auto *members = object ? object->getArray("sequence") : nullptr;
    if (!members) throw Error("missing sequence members");
    Tensor result;
    result.element = type;
    for (auto &value : *members)
      result.members.push_back(decode(sequence.getElementType(), value));
    return result;
  }
  if (auto optional = dyn_cast<source::OptionalType>(type)) {
    auto *value = object ? object->get("optional") : nullptr;
    if (!value) throw Error("missing optional payload");
    Tensor result;
    result.element = type;
    if (!value->getAsNull())
      result.members.push_back(decode(optional.getElementType(), *value));
    return result;
  }
  auto *dims = object ? object->getArray("shape") : nullptr;
  if (!dims || object->getString("dtype") != dtype(getElementTypeOrSelf(type)))
    throw Error("wrong feed dtype or missing shape");
  Extents shape;
  for (const auto &n : *dims)
    shape.push_back(n.getAsInteger().value_or(-1));
  if (isa<source::StringType>(getElementTypeOrSelf(type))) {
    auto *items = object->getArray("strings");
    if (!items || items->size() != uint64_t(elements(shape)) || object->get("bytes"))
      throw Error("invalid tensor string representation");
    Tensor result(getElementTypeOrSelf(type), std::move(shape));
    for (auto [i, item] : llvm::enumerate(*items)) {
      auto text = item.getAsString();
      if (!text || text->size() % 2 || !llvm::all_of(*text, llvm::isHexDigit))
        throw Error("invalid tensor string representation");
      (*result.strings)[i] = llvm::fromHex(*text);
    }
    return result;
  }
  auto payload = object->getString("bytes");
  Type elem = getElementTypeOrSelf(type);
  size_t width = isa<ComplexType>(elem)
                     ? 2 * ((cast<ComplexType>(elem).getElementType().getIntOrFloatBitWidth() + 7) / 8)
                     : (elem.getIntOrFloatBitWidth() + 7) / 8;
  if (!payload || payload->size() % 2 || uint64_t(elements(shape)) != payload->size() / (2 * width) ||
      payload->size() % (2 * width) || !llvm::all_of(*payload, llvm::isHexDigit))
    throw Error("invalid tensor byte representation");
  Tensor result(getElementTypeOrSelf(type), std::move(shape));
  auto bytes = llvm::fromHex(*payload);
  result.data->assign(bytes.begin(), bytes.end());
  return result;
}

void Tensor::copy(int64_t start, MutableArrayRef<uint8_t> target) const {
  if (start < 0 || start > count() || target.size() % width() ||
      target.size() / width() > uint64_t(count() - start))
    throw Error("reference read outside tensor");
  if (target.empty())
    return;
  if (addresses) {
    for (size_t i = 0; i < target.size(); i += width())
      std::memcpy(target.data() + i, data->data() + width() * storage(start++), width());
  } else if (window)
    window(start, target);
  else
    std::memcpy(target.data(), data->data() + start * width(), target.size());
}

void Tensor::copyFrom(int64_t to, const Tensor &other, int64_t from, int64_t length) {
  if ((!data && !strings) || element != other.element || to < 0 || length < 0 ||
      to > count() || count() - to < length || from < 0 || from > other.count() || other.count() - from < length)
    throw Error("invalid tensor copy");
  if (strings) {
    std::vector<std::string> snapshot;
    if (strings == other.strings)
      for (int64_t i = 0; i < length; ++i)
        snapshot.push_back(other.stringAt(from + i));
    for (int64_t i = 0; i < length; ++i)
      strings->at(storage(to + i)) = snapshot.empty() ? other.stringAt(from + i) : snapshot[i];
    return;
  }
  if (addresses || data == other.data) {
    std::vector<uint8_t> snapshot(length * width());
    other.copy(from, snapshot);
    for (int64_t i = 0; i < length; ++i)
      std::memcpy(data->data() + storage(to + i) * width(), snapshot.data() + i * width(), width());
  } else
    other.copy(from, MutableArrayRef<uint8_t>(*data).slice(to * width(), length * width()));
}

Tensor Tensor::literal(Operation *op, StringRef payload, bool sparse, StringRef root) {
  onnx::TensorProto literal;
  if (sparse || !literal.ParseFromString(payload.str()))
    throw Error("expected a dense tensor");
  if (literal.data_location() == onnx::TensorProto::EXTERNAL) {
    auto module = op->getParentOfType<ModuleOp>();
    auto storage = module->getAttrOfType<DictionaryAttr>("tsp_source.storage");
    auto records = storage ? storage.getAs<ArrayAttr>("bindings") : ArrayAttr();
    if (!records)
      throw Error("external tensor has no storage manifest");
    auto hash = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(payload)), true);
    for (auto [occurrence, attr] : llvm::enumerate(records)) {
      auto dict = dyn_cast<DictionaryAttr>(attr);
      auto protoAttr = dict ? dict.getAs<StringAttr>("proto") : StringAttr();
      if (!protoAttr)
        throw Error("missing or malformed storage binding proto hash");
      if (protoAttr.getValue() != hash)
        continue;
      Tensor view;
      view.element = getElementTypeOrSelf(op->getResult(0));
      view.shape.assign(literal.dims().begin(), literal.dims().end());
      unsigned bw = view.element.isIntOrFloat() ? view.element.getIntOrFloatBitWidth() : 0;
      std::string rootStr = root.str();
      if (bw == 2 || bw == 4) {
        if (uint64_t(view.count()) > INT64_MAX)
          throw Error("unsupported external byte addressing");
        unsigned perByte = 8 / bw;
        unsigned mask = (1u << bw) - 1;
        view.window = [module, rootStr, occurrence = int64_t(occurrence), bw, perByte, mask]
                      (int64_t start, MutableArrayRef<uint8_t> result) {
          if (result.empty())
            return;
          int64_t firstByte = start / perByte;
          int64_t lastByte = (start + int64_t(result.size()) - 1) / perByte;
          auto bytes = source::readExternal(module, rootStr, occurrence, firstByte, lastByte - firstByte + 1);
          if (failed(bytes))
            throw Error("could not verify external window");
          for (size_t k = 0; k < result.size(); ++k) {
            int64_t idx = start + int64_t(k);
            uint8_t packed = (*bytes)[idx / perByte - firstByte];
            result[k] = (packed >> ((idx % perByte) * bw)) & mask;
          }
        };
        return view;
      }
      if (!bw || bw % 8 || uint64_t(view.count()) > INT64_MAX / view.width())
        throw Error("unsupported external byte addressing");
      view.window = [module, rootStr, occurrence = int64_t(occurrence), width = int64_t(view.width())]
                    (int64_t start, MutableArrayRef<uint8_t> result) {
        auto bytes = source::readExternal(module, rootStr, occurrence, start * width, result.size());
        if (failed(bytes))
          throw Error("could not verify external window");
        llvm::copy(*bytes, result.begin());
      };
      return view;
    }
    throw Error("unresolved external tensor occurrence");
  }
  return dense(getElementTypeOrSelf(op->getResult(0)), literal);
}

Tensor dense(Type type, const onnx::TensorProto &literal) {
  Tensor t(type, Extents(literal.dims().begin(), literal.dims().end()));
  unsigned bw = type.isIntOrFloat() ? type.getIntOrFloatBitWidth() : 0;
  if (t.strings) {
    if (literal.string_data_size() != t.count())
      throw Error("invalid string literal count");
    t.strings->assign(literal.string_data().begin(), literal.string_data().end());
  } else if (bw == 2 || bw == 4) {
    unsigned perByte = 8 / bw;
    unsigned mask = (1u << bw) - 1;
    int64_t packedBytes = (t.count() * int64_t(bw) + 7) / 8;
    if (literal.has_raw_data()) {
      auto &bytes = literal.raw_data();
      if (bytes.size() != size_t(packedBytes))
        throw Error("invalid packed sub-byte tensor byte count");
      for (int64_t i = 0; i < t.count(); ++i)
        (*t.data)[i] = (uint8_t(bytes[i / perByte]) >> ((i % perByte) * bw)) & mask;
    } else if (literal.int32_data_size() == packedBytes) {
      for (int64_t i = 0; i < t.count(); ++i)
        (*t.data)[i] = (uint8_t(literal.int32_data(i / perByte)) >> ((i % perByte) * bw)) & mask;
    } else if (literal.int32_data_size() == t.count()) {
      for (int64_t i = 0; i < t.count(); ++i)
        (*t.data)[i] = uint8_t(literal.int32_data(i)) & mask;
    } else {
      throw Error("unhandled sub-byte tensor literal");
    }
  } else if (literal.has_raw_data()) {
    auto &bytes = literal.raw_data();
    if (bytes.size() != t.data->size())
      throw Error("invalid raw tensor byte count");
    t.data->assign(bytes.begin(), bytes.end());
  } else if (type.isF64() && literal.double_data_size() == t.count()) {
    for (int i = 0; i < literal.double_data_size(); ++i)
      t.write<double>(i, literal.double_data(i));
  } else if (type.isF32() && literal.float_data_size() == t.count()) {
    for (int i = 0; i < literal.float_data_size(); ++i)
      t.write<float>(i, literal.float_data(i));
  } else if (type.isUnsignedInteger(64) && literal.uint64_data_size() == t.count()) {
    for (int i = 0; i < literal.uint64_data_size(); ++i)
      t.write<uint64_t>(i, literal.uint64_data(i));
  } else if (type.isUnsignedInteger(32) && literal.uint64_data_size() == t.count()) {
    for (int i = 0; i < literal.uint64_data_size(); ++i)
      t.write<uint32_t>(i, uint32_t(literal.uint64_data(i)));
  } else if (t.width() <= 4 && literal.int32_data_size() == t.count()) {
    for (int i = 0; i < literal.int32_data_size(); ++i) {
      auto value = literal.int32_data(i);
      std::memcpy(t.data->data() + t.width() * i, &value, t.width());
    }
  } else if (t.element.isInteger(64) && literal.int64_data_size() == t.count()) {
    for (int i = 0; i < literal.int64_data_size(); ++i)
      t.write<int64_t>(i, literal.int64_data(i));
  } else {
    throw Error("unhandled tensor literal");
  }
  return t;
}
} // namespace tspc::reference
