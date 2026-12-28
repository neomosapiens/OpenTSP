#include "tspc/Transforms/IndexedRows.h"
#include "tspc/Tile/TileOps.h"
#include "tspc/Sched/Machine.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;
namespace tile = tspc::tile;

FailureOr<SmallVector<SmallVector<Value>>>
tspc::lowerIndexedResidentRows(OpBuilder &b, ModuleOp module, Operation *source, StringRef symbol,
                               int64_t rowStart, int64_t rows, int64_t columnStart, int64_t columns,
                               ValueRange indices) {
  auto resident = module.lookupSymbol<tile::ResidentOp>(symbol);
  if (!resident || resident.getRole() != "weight")
    return source->emitOpError("indexed resident lookup requires immutable weights"), failure();
  auto storage = cast<RankedTensorType>(resident.getType()).getElementType();
  if (!storage.isF32() && !storage.isF16() && !storage.isInteger(8))
    return source->emitOpError("indexed resident lookup requires f16/f32 or i8 storage"), failure();
  if (rows > INT32_MAX)
    return source->emitOpError("indexed resident rows exceed the signed I32 index domain"), failure();
  int64_t lanes = sched::geometry().VL, bytes = storage.isF32() ? 4 : storage.isF16() ? 2 : 1;
  Location loc = source->getLoc();
  auto i8 = VectorType::get({lanes}, b.getI8Type()), i32 = VectorType::get({lanes}, b.getI32Type());
  auto resultType = VectorType::get({lanes}, storage);
  auto integer = [&](int64_t value, VectorType type) -> Value {
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, b.getIntegerAttr(type.getElementType(), value)));
  };
  SmallVector<FlatSymbolRefAttr> planes;
  for (int64_t plane = 0; plane < bytes; ++plane) {
    std::string name = symbol.str()+"__indexed_"+std::to_string(rowStart)+"_"+std::to_string(rows)+"_"+
                       std::to_string(columnStart)+"_"+std::to_string(columns)+"_b"+std::to_string(plane);
    if (!module.lookupSymbol<tile::ResidentOp>(name)) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToEnd(module.getBody());
      auto transformed = tile::ResidentOp::create(b, loc, b.getStringAttr(name), StringAttr(),
          TypeAttr::get(RankedTensorType::get({columns, rows}, b.getI8Type())), b.getStringAttr("weight"), resident.getArgAttr());
      transformed->setAttr("tsp_part.lineage", b.getDictionaryAttr({
          b.getNamedAttr("origin", b.getStringAttr(symbol)), b.getNamedAttr("kind", b.getStringAttr("weight_bits_transpose")),
          b.getNamedAttr("byte_plane", b.getI64IntegerAttr(plane)),
          b.getNamedAttr("starts", b.getDenseI64ArrayAttr({rowStart, columnStart})),
          b.getNamedAttr("sizes", b.getDenseI64ArrayAttr({rows, columns}))}));
    }
    planes.push_back(FlatSymbolRefAttr::get(b.getContext(), name));
  }
  Value zero8 = integer(0, i8), one8 = integer(1, i8), zero32 = integer(0, i32);
  Value count = integer(rows, i32);
  SmallVector<Value> positions;
  for (int64_t start = 0; start < rows; start += lanes) {
    SmallVector<int32_t> values(lanes, 0);
    for (int64_t k = 0; k < std::min(lanes, rows-start); ++k) values[k] = start+k;
    positions.push_back(arith::ConstantOp::create(b, loc, DenseElementsAttr::get(i32, ArrayRef<int32_t>(values))));
  }
  SmallVector<SmallVector<Value>> output;
  for (Value index : indices) {
    Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, index, zero32);
    Value wrapped = arith::AddIOp::create(b, loc, index, count);
    index = arith::SelectOp::create(b, loc, negative, wrapped, index);
    SmallVector<Value> selectors;
    for (Value position : positions) {
      Value equal = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, index, position);
      selectors.push_back(arith::SelectOp::create(b, loc, equal, one8, zero8));
    }
    SmallVector<Value> result;
    for (int64_t col = 0; col < columns; col += lanes) {
      Value bits = zero32;
      for (int64_t plane = 0; plane < bytes; ++plane) {
        Value selected = zero32;
        for (int64_t row = 0, chunk = 0; row < rows; row += lanes, ++chunk) {
          Value part = tile::MatvecOp::create(b, loc, i32, planes[plane], b.getI64IntegerAttr(col),
              b.getI64IntegerAttr(std::min(lanes, columns-col)), b.getI64IntegerAttr(row),
              b.getI64IntegerAttr(std::min(lanes, rows-row)), selectors[chunk]);
          selected = arith::AddIOp::create(b, loc, selected, part);
        }
        if (bytes == 1) {
          bits = selected;
        } else {
          if (plane < bytes-1) {
            Value negativeByte = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, selected, zero32);
            Value positiveByte = arith::AddIOp::create(b, loc, selected, integer(256, i32));
            selected = arith::SelectOp::create(b, loc, negativeByte, positiveByte, selected);
          }
          Value shifted = arith::MulIOp::create(b, loc, selected, integer(int64_t(1) << (8*plane), i32));
          bits = arith::AddIOp::create(b, loc, bits, shifted);
        }
      }
      result.push_back(bytes == 1 ? (Value)tile::ConvertOp::create(b, loc, i8, bits)
                                  : (Value)tile::FromBitsOp::create(b, loc, resultType, bits));
    }
    output.push_back(std::move(result));
  }
  return output;
}
