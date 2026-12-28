#ifndef TSPC_SERVING_ABI_H
#define TSPC_SERVING_ABI_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LogicalResult.h"

namespace tspc {

inline llvm::StringRef servingName(llvm::StringRef name) {
  for (llvm::StringRef prefix : {"opentsp.", "porbeagle."})
    if (name.consume_front(prefix))
      return name;
  return {};
}

inline mlir::StringAttr servingArgAttr(mlir::func::FuncOp func, unsigned arg, llvm::StringRef key) {
  if (auto attr = func.getArgAttrOfType<mlir::StringAttr>(arg, ("opentsp." + key).str()))
    return attr;
  if (key == "role" || key == "name")
    return func.getArgAttrOfType<mlir::StringAttr>(arg, ("porbeagle." + key).str());
  return {};
}

inline mlir::Type weightStorageType(mlir::StringAttr dtype) {
  if (!dtype)
    return {};
  mlir::MLIRContext *context = dtype.getContext();
  if (dtype.getValue() == "f16")
    return mlir::Float16Type::get(context);
  if (dtype.getValue() == "f32")
    return mlir::Float32Type::get(context);
  if (dtype.getValue() == "e4m3")
    return mlir::Float8E4M3FNType::get(context);
  if (dtype.getValue() == "i8")
    return mlir::IntegerType::get(context, 8);
  return {};
}

// Check global geometry before TP can replicate/split heads and conceal an
// invalid query/KV ratio or two incompatible pool layouts.
inline mlir::LogicalResult verifyAttentionHeads(mlir::Operation *op, llvm::StringRef name) {
  bool dual = name == "dual_attn_pool_sink";
  bool paged = name == "paged_attention" || name == "paged_attention_masked";
  if (!paged && !dual && name != "attn_pool_sink")
    return mlir::success();
  unsigned operands = dual || name == "paged_attention_masked" ? 6 : 5;
  if (op->getNumOperands() != operands || op->getNumResults() != 1)
    return op->emitOpError("attention requires its declared operand/result signature");
  auto query = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto key = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
  auto other = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(dual ? 3 : 2).getType());
  auto positive3 = [](mlir::RankedTensorType type) {
    if (!type || !type.hasStaticShape() || type.getRank() != 3)
      return false;
    for (int64_t dimension : type.getShape())
      if (dimension <= 0)
        return false;
    return true;
  };
  if (!positive3(query) || !positive3(key) || !positive3(other) ||
      !query.getElementType().isF32() || !key.getElementType().isF16() || !other.getElementType().isF16())
    return op->emitOpError("attention requires positive rank-three f32 queries and f16 KV pools");
  if (query.getDimSize(1) % key.getDimSize(1))
    return op->emitOpError("global query heads must be a multiple of KV heads");
  if (query.getDimSize(2) != key.getDimSize(2) || key.getDimSize(1) != other.getDimSize(1) ||
      key.getDimSize(2) != other.getDimSize(2) || (!dual && key.getShape() != other.getShape()))
    return op->emitOpError("attention requires matching global KV pool geometry");
  if (op->getResult(0).getType() != query)
    return op->emitOpError("attention output must match the global query type");
  return mlir::success();
}

inline mlir::LogicalResult verifyServingComposite(mlir::Operation *op, llvm::StringRef name) {
  bool known = false;
  for (llvm::StringRef candidate : {"kv_write", "paged_attention", "paged_attention_masked", "attn_pool_sink",
                                   "dual_attn_pool_sink", "state_read", "state_write", "rope", "rope_partial",
                                   "rope_interleaved", "moe_ffn", "topk_mask", "vocab_argmax", "quantized_linear",
                                   "quantized_linear_dynamic", "quantized_linear_groupwise", "read_rows"})
    known |= name == candidate;
  if (known) {
    auto version = op->getAttrOfType<mlir::IntegerAttr>("version");
    if (!version || version.getInt() != 1)
      return op->emitOpError("unsupported serving composite version; expected 1");
  }
  if (name == "read_rows") {
    if (op->getNumOperands() != 2 || op->getNumResults() != 1)
      return op->emitOpError("read_rows requires a table, indices and one result");
    auto table = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    auto indices = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    auto result = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto attrs = op->getAttrOfType<mlir::DictionaryAttr>("composite_attributes");
    if (!table || !indices || !result || !table.hasStaticShape() || !indices.hasStaticShape() ||
        table.getRank() != 2 || indices.getRank() != 1 || !indices.getElementType().isInteger(32) ||
        result.getRank() != 2 || result.getElementType() != table.getElementType() ||
        result.getDimSize(0) != indices.getDimSize(0) || result.getDimSize(1) != table.getDimSize(1) ||
        (!table.getElementType().isF32() && !table.getElementType().isF16() && !table.getElementType().isInteger(8) &&
         !table.getElementType().isInteger(32)) || (attrs && !attrs.empty()))
      return op->emitOpError("read_rows requires f16/f32/i8/i32 rank-two data and rank-one i32 indices");
  }
  if (name == "quantized_linear" || name == "quantized_linear_dynamic" || name == "quantized_linear_groupwise") {
    bool dynamic = name != "quantized_linear";
    if (op->getNumOperands() != (dynamic ? 3u : 4u) || op->getNumResults() != 1)
      return op->emitOpError("quantized_linear has an invalid operand/result count");
    auto attrs = op->getAttrOfType<mlir::DictionaryAttr>("composite_attributes");
    auto group = attrs ? attrs.getAs<mlir::IntegerAttr>("group_size") : mlir::IntegerAttr();
    if (!group || group.getInt() <= 0 || attrs.size() != 1)
      return op->emitOpError("quantized_linear requires only a positive integer group_size");
    auto x = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
    auto w = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
    auto s = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(2).getType());
    auto a = dynamic ? mlir::RankedTensorType() : mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(3).getType());
    auto y = mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    for (auto type : {x, w, s, y}) {
      if (!type || !type.hasStaticShape() || type.getRank() < 1)
        return op->emitOpError("quantized_linear requires positive static tensors");
      for (int64_t d : type.getShape())
        if (d <= 0) return op->emitOpError("quantized_linear requires positive static tensors");
    }
    if (!x.getElementType().isF32() || !w.getElementType().isInteger(8) ||
        !s.getElementType().isF32() || !y.getElementType().isF32() ||
        (!dynamic && (!a || !a.hasStaticShape() || !a.getElementType().isF32() || a.getRank() != 1 || a.getDimSize(0) != 2)) ||
        w.getRank() != 2 || s.getRank() != 2 ||
        x.getShape().back() != w.getDimSize(1) || s.getDimSize(1) != w.getDimSize(0) ||
        s.getDimSize(0) != (w.getDimSize(1)-1)/group.getInt()+1 || y.getRank() != x.getRank() ||
        y.getShape().drop_back() != x.getShape().drop_back() || y.getShape().back() != w.getDimSize(0))
      return op->emitOpError("invalid quantized_linear tensor signature");
  }
  return verifyAttentionHeads(op, name);
}

// The raw decoder ABI enumerates every f32 input by wave row. Arbitrary tensor
// ranks/shapes use the named-tensor wrapper, which packs them into one row.
inline mlir::FailureOr<int64_t> servingWaveRows(mlir::func::FuncOp func) {
  int64_t rows = 0;
  for (auto [i, arg] : llvm::enumerate(func.getArguments())) {
    auto role = servingArgAttr(func, i, "role");
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(arg.getType());
    if (!role || role.getValue() != "runtime" || !type || (!type.getElementType().isF32() && !type.getElementType().isF16())) continue;
    if (!type.hasStaticShape() || type.getRank() < 2 || type.getDimSize(0) < 1 ||
        (rows && rows != type.getDimSize(0))) {
      func.emitError("floating runtime tensors require rank >= 2 and shared leading wave rows; use the named-tensor packing wrapper for arbitrary shapes");
      return mlir::failure();
    }
    rows = type.getDimSize(0);
  }
  if (!rows) {
    for (auto [i, arg] : llvm::enumerate(func.getArguments())) {
      auto role = servingArgAttr(func, i, "role");
      auto type = mlir::dyn_cast<mlir::RankedTensorType>(arg.getType());
      if (!role || role.getValue() != "runtime" || !type || !type.getElementType().isInteger(32)) continue;
      if (!type.hasStaticShape() || type.getRank() < 1 || type.getDimSize(0) < 1 ||
          (rows && rows != type.getDimSize(0))) {
        func.emitError("integer runtime tensors require shared positive leading wave rows");
        return mlir::failure();
      }
      rows = type.getDimSize(0);
    }
  }
  return rows ? rows : 1;
}

} // namespace tspc

#endif
