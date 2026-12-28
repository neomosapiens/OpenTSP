// Decode defaulted application attributes once at the logical boundary.
#include "tspc/Source/Parameters.h"
#include "tspc/Source/Onnx.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <array>

using namespace mlir;
namespace tspc::source {
FailureOr<DictionaryAttr> resolvedParameters(Operation *op) {
  auto call = cast<OnnxOp>(op);
  Builder b(op);
  NamedAttrList result;
  for (DictionaryAttr set : {call.getDefaults(), call.getAttrs()}) {
    for (NamedAttribute pair : set) {
      onnx::AttributeProto a;
      if (!a.ParseFromString(cast<StringAttr>(pair.getValue()).str()))
        return call.emitOpError("cannot decode resolved parameter ") << pair.getName();
      Attribute value;
      switch (a.type()) {
      case onnx::AttributeProto::INT: value = b.getI64IntegerAttr(a.i()); break;
      case onnx::AttributeProto::FLOAT: value = b.getF32FloatAttr(a.f()); break;
      case onnx::AttributeProto::STRING: value = b.getStringAttr(a.s()); break;
      case onnx::AttributeProto::INTS:
        value = b.getDenseI64ArrayAttr({a.ints().data(), size_t(a.ints_size())});
        break;
      case onnx::AttributeProto::FLOATS:
        value = b.getDenseF32ArrayAttr({a.floats().data(), size_t(a.floats_size())});
        break;
      case onnx::AttributeProto::STRINGS: {
        SmallVector<Attribute> strings;
        for (const auto &s : a.strings())
          strings.push_back(b.getStringAttr(s));
        value = b.getArrayAttr(strings);
        break;
      }
      case onnx::AttributeProto::TYPE_PROTO: {
        Type type = convertType(b.getContext(), a.tp());
        if (!type)
          return call.emitOpError("unknown parameter type");
        value = TypeAttr::get(type);
        break;
      }
      case onnx::AttributeProto::SPARSE_TENSOR: {
        const auto &t = a.sparse_tensor();
        auto element = elementType(b.getContext(), t.values().data_type());
        if (!element)
          return call.emitOpError("unknown sparse parameter type");
        value = b.getDictionaryAttr({
            b.getNamedAttr("shape", b.getDenseI64ArrayAttr({t.dims().data(), size_t(t.dims_size())})),
            b.getNamedAttr("element", TypeAttr::get(element)),
            b.getNamedAttr("sparse", b.getBoolAttr(true)),
            b.getNamedAttr("payload", b.getStringAttr(t.SerializeAsString()))});
        break;
      }
      case onnx::AttributeProto::TENSOR: {
        const auto &t = a.t();
        auto element = elementType(b.getContext(), t.data_type());
        if (!element)
          return call.emitOpError("unknown tensor parameter type");
        value = b.getDictionaryAttr({
            b.getNamedAttr("shape", b.getDenseI64ArrayAttr({t.dims().data(), size_t(t.dims_size())})),
            b.getNamedAttr("element", TypeAttr::get(element)),
            b.getNamedAttr("payload", b.getStringAttr(t.SerializeAsString()))});
        break;
      }
      default: return call.emitOpError("unhandled parameter type for ") << pair.getName();
      }
      result.set(pair.getName(), value);
    }
  }
  return result.getDictionary(b.getContext());
}

} // namespace tspc::source
