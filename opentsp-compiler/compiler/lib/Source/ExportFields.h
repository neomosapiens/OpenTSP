#ifndef TSPC_SOURCE_EXPORT_FIELDS_H
#define TSPC_SOURCE_EXPORT_FIELDS_H
#include "Export.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <stdexcept>

namespace tspc::source::export_detail {
using namespace mlir;
using Error = std::runtime_error;

template <typename T = DictionaryAttr>
T field(DictionaryAttr object, StringRef key) {
  if (object)
    if (auto attr = object.getAs<T>(key))
      return attr;
  throw Error("missing or invalid export field " + key.str());
}

inline NamedAttribute variant(Attribute attr) {
  auto object = dyn_cast_if_present<DictionaryAttr>(attr);
  if (!object || object.size() != 1)
    throw Error("invalid export union");
  return *object.begin();
}

inline StringAttr nameOf(DictionaryAttr arg) {
  if (auto name = arg.getAs<StringAttr>("name"))
    return name;
  return field<StringAttr>(arg, "as_name");
}

// Export serializes tuple results as multiple entries, but Tensor[] as
// one entry. Retain the result tree separately from its ordered SSA leaves.
inline SmallVector<Attribute> leaves(ArrayAttr args) {
  SmallVector<Attribute> names;
  for (auto attr : args) {
    auto tagged = variant(attr);
    if (auto array = dyn_cast<ArrayAttr>(tagged.getValue())) {
      for (auto item : array) {
        auto d = dyn_cast<DictionaryAttr>(item);
        if (!d)
          throw Error("invalid torch list result");
        names.push_back(nameOf(d));
      }
    } else if (auto value = dyn_cast<DictionaryAttr>(tagged.getValue())) {
      names.push_back(nameOf(value));
    } else if (tagged.getName() != "as_none") {
      throw Error("unexpected static export result");
    }
  }
  return names;
}

inline Type constantType(DictionaryAttr arg) {
  auto tagged = variant(arg);
  auto key = tagged.getName().getValue();
  auto value = tagged.getValue();
  Builder b(arg.getContext());
  if (key == "as_none" && isa<BoolAttr>(value))
    return NoneType::get(arg.getContext());
  if (key == "as_bool" && isa<BoolAttr>(value))
    return b.getI1Type();
  if (key == "as_int" && isa<IntegerAttr>(value) && cast<IntegerAttr>(value).getType().isSignlessInteger(64))
    return b.getI64Type();
  if (key == "as_float" && (isa<FloatAttr, IntegerAttr>(value)))
    return b.getF64Type();
  if (key == "as_string" && isa<StringAttr>(value))
    return StringType::get(arg.getContext());
  if (key == "as_complex" && isa<DictionaryAttr>(value))
    return ComplexType::get(b.getF64Type());
  return {};
}

inline int64_t integer(DictionaryAttr row, StringRef key) {
  auto value = field<IntegerAttr>(row, key);
  if (!value.getType().isSignlessInteger(64))
    throw Error("invalid integer field " + key.str());
  return value.getInt();
}

inline void checkVersion(DictionaryAttr program) {
  auto version = field(program, "schema_version");
  if (integer(version, "major") != 8 || integer(version, "minor") > 20 || integer(version, "minor") < 0)
    throw Error("unsupported torch.export schema version");
  if (integer(field(program, "opset_version"), "aten") != 10)
    throw Error("unsupported torch.export ATen opset");
}
// Whether the program can change a buffer.
bool updatesBuffer(func::FuncOp fn, StringAttr buffer);
} // namespace tspc::source::export_detail
#endif
