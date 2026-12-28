// Decode argument positions independently of the export-to-IR adapter.
#ifndef TSPC_REFERENCE_TORCH_ARGUMENTS_H
#define TSPC_REFERENCE_TORCH_ARGUMENTS_H
#include "Operators.h"

namespace tspc::reference {
struct TorchArguments {
  mlir::ArrayAttr bindings;
  Args inputs;

  mlir::DictionaryAttr field(size_t i) const {
    return i < bindings.size() ? mlir::cast<mlir::DictionaryAttr>(bindings[i]) : mlir::DictionaryAttr();
  }

  mlir::DictionaryAttr value(size_t i) const {
    auto arg = field(i);
    return arg ? arg.getAs<mlir::DictionaryAttr>("value") : mlir::DictionaryAttr();
  }

  Args operands(size_t i) const {
    auto arg = field(i);
    if (!arg) return {};
    auto span = arg.getAs<mlir::DenseI64ArrayAttr>("operands");
    if (!span || span.size() != 2 || span[0] < 0 || span[1] < 0 ||
        uint64_t(span[0]) > inputs.size() || uint64_t(span[1]) > inputs.size() - span[0])
      throw Error("invalid exported operand range");
    return inputs.slice(span[0], span[1]);
  }

  std::optional<Real> numberAt(size_t i) const {
    auto arg = value(i);
    if (!arg || arg.get("as_none")) return {};
    if (auto b = arg.getAs<mlir::BoolAttr>("as_bool")) return b.getValue();
    if (auto n = arg.getAs<mlir::IntegerAttr>("as_int")) return n.getInt();
    if (auto x = arg.getAs<mlir::FloatAttr>("as_float")) return x.getValueAsDouble();
    // The source union permits integral JSON values under the float tag.
    if (auto x = arg.getAs<mlir::IntegerAttr>("as_float")) return double(x.getInt());
    auto vals = operands(i);
    if (vals.size() == 1 && vals[0].count() == 1) return number(vals[0], 0);
    throw Error("expected scalar export argument");
  }

  Real scalar(size_t i, Real fallback) const { return numberAt(i).value_or(fallback); }

  int64_t integer(size_t i, int64_t fallback = 0) const {
    Real x = scalar(i, fallback);
    if (!(x >= INT64_MIN && x <= INT64_MAX) || int64_t(x) != x)
      throw Error("expected an exact exported integer");
    return int64_t(x);
  }

  Extents list(size_t i) const {
    auto arg = value(i);
    if (!arg || arg.get("as_none")) return {};
    if (arg.get("as_int")) return {integer(i)};
    if (auto list = arg.getAs<mlir::ArrayAttr>("as_ints")) {
      Extents dims;
      for (auto v : list) dims.push_back(mlir::cast<mlir::IntegerAttr>(v).getInt());
      return dims;
    }
    throw Error("expected an exported integer list");
  }

  Tensor operand(size_t i, mlir::Type element) const {
    auto vals = operands(i);
    if (vals.size() == 1) return vals.front();
    auto n = numberAt(i);
    if (!n) throw Error("missing scalar or tensor");
    Tensor scalar(element, {});
    put(scalar, 0, *n);
    return scalar;
  }
};

Tensor torchConstant(mlir::Type type, mlir::DictionaryAttr attr);
Tensor torchSymbol(llvm::StringRef op, mlir::Type type, TorchArguments args);
Tensor torchNonzero(const Tensor &input, mlir::Type type);
Tensor torchMath(llvm::StringRef name, mlir::Type element, TorchArguments args);
} // namespace tspc::reference
#endif
