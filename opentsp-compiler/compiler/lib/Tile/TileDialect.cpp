#include "tspc/Tile/TileOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/DenseSet.h"
#include "tspc/Sched/Machine.h"

#include <algorithm>

using namespace mlir;
using namespace tspc::tile;

#include "tspc/Tile/TileOpsDialect.cpp.inc"

namespace {
// the machine's lanes and f16 MXM block rows (Machine.h: loaded by the tool before any module is verified)
#define kLanes int64_t(tspc::sched::geometry().VL)
#define kBlockRows int64_t(tspc::sched::geometry().BlockRows)
#define kFp8BlockRows int64_t(tspc::sched::geometry().Fp8BlockRows)

LogicalResult checkVec(Operation *op, Type t) {
  auto v = dyn_cast<VectorType>(t);
  if (!v || v.getRank() != 1 || v.getDimSize(0) != kLanes)
    return op->emitOpError("values are vector<VL x T> (VL: the machine's lanes)");
  return success();
}

// The resident a symbol names, and its 2-D shape (a 1-D tensor is 1 x n).
FailureOr<std::pair<ResidentOp, std::array<int64_t, 2>>> resident(Operation *op, FlatSymbolRefAttr sym) {
  auto r = SymbolTable::lookupNearestSymbolFrom<ResidentOp>(op, sym);
  if (!r)
    return op->emitOpError("no tsp_tile.resident ") << sym;
  auto t = dyn_cast<RankedTensorType>(r.getType());
  if (!t || t.getRank() < 1 || t.getRank() > 2)
    return op->emitOpError("residents are 1-D or 2-D tensors");
  if (!t.hasStaticShape() || llvm::any_of(t.getShape(), [](int64_t dim) { return dim < 1; }))
    return op->emitOpError("residents require positive static dimensions");
  std::array<int64_t, 2> shape = t.getRank() == 2 ? std::array<int64_t, 2>{t.getDimSize(0), t.getDimSize(1)}
                                                  : std::array<int64_t, 2>{1, t.getDimSize(0)};
  return std::make_pair(r, shape);
}

LogicalResult checkWindow(Operation *op, FlatSymbolRefAttr sym, int64_t row, int64_t rows, int64_t col, int64_t cols,
                          bool rowIsRuntime) {
  auto r = resident(op, sym);
  if (failed(r))
    return failure();
  auto [shape0, shape1] = r->second;
  if (cols < 1 || cols > kLanes || col < 0 || (__int128)col + cols > shape1)
    return op->emitOpError("columns ") << col << "+:" << cols << " outside " << shape1 << " (or more than VL)";
  if (!rowIsRuntime && (row < 0 || rows < 1 || (__int128)row + rows > shape0))
    return op->emitOpError("rows ") << row << "+:" << rows << " outside " << shape0;
  return success();
}

LogicalResult checkState(Operation *op, FlatSymbolRefAttr sym, Type vector) {
  if (failed(checkVec(op, vector))) return failure();
  auto r = resident(op, sym);
  if (failed(r)) return failure();
  auto element = cast<RankedTensorType>(r->first.getType()).getElementType();
  if (r->first.getRole() != "state") return op->emitOpError("requires a state resident");
  if ((!element.isF16() && !element.isF32()) || cast<VectorType>(vector).getElementType() != element)
    return op->emitOpError("state access type must match f16/f32 resident storage");
  return success();
}

LogicalResult checkSequence(Operation *op, FlatSymbolRefAttr sym, Type vector,
                            int64_t stride, int64_t offset, int64_t lanes) {
  if (failed(checkState(op, sym, vector))) return failure();
  auto r = *resident(op, sym);
  if (auto declared = r.first->getAttrOfType<IntegerAttr>("tsp_tile.sequence_stride");
      declared && declared.getInt() != stride)
    return op->emitOpError("state access stride must match the resident sequence stride");
  if (stride < 1 || offset < 0 || offset >= stride || r.second[0] % stride != 0)
    return op->emitOpError("state stride must divide resident rows and offset must be in [0, stride)");
  if (r.second[1] > kLanes)
    return op->emitOpError("sequence state rows must fit in VL lanes");
  if (failed(checkWindow(op, sym, 0, 1, 0, lanes, true))) return failure();
  // All sequence accesses check the declaration above. LoadSlot, WriteRow
  // and Matvec independently reject a declared sequence resident, so the
  // declaration witnesses consistency without rescanning the function for
  // every row. Older IR without a declaration still needs the cross-check.
  if (r.first->hasAttr("tsp_tile.sequence_stride")) return success();
  // One resident has one physical layout. Mixing sequence and KV layouts or
  // incompatible strides cannot be repaired by choosing the last seen access.
  bool compatible = true;
  op->getParentOp()->walk([&](Operation *other) {
    if (auto l = dyn_cast<StateLoadOp>(other); l && l.getTableAttr() == sym)
      compatible &= l.getStride() == stride;
    if (auto s = dyn_cast<StateStoreOp>(other); s && s.getTableAttr() == sym)
      compatible &= s.getStride() == stride;
    if (auto l = dyn_cast<LoadSlotOp>(other); l && l.getTableAttr() == sym) compatible = false;
    if (auto s = dyn_cast<WriteRowOp>(other); s && s.getTableAttr() == sym) compatible = false;
    if (auto m = dyn_cast<MatvecOp>(other); m && m.getWeightAttr() == sym) compatible = false;
  });
  if (!compatible) return op->emitOpError("resident requires one consistent state layout and stride");
  return success();
}
} // namespace

void TileDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tspc/Tile/TileOps.cpp.inc"
      >();
  registerCode();
}

LogicalResult ResidentOp::verify() {
  Attribute raw = (*this)->getAttr("tsp_tile.sequence_stride");
  if (!raw) return success();
  auto stride = dyn_cast<IntegerAttr>(raw);
  auto tensor = dyn_cast<RankedTensorType>(getType());
  if (!stride || !stride.getType().isInteger(64) || stride.getInt() < 1 || stride.getInt() > INT32_MAX ||
      getRole() != "state" || !tensor || tensor.getRank() != 2 || !tensor.hasStaticShape() ||
      tensor.getDimSize(0) < 1 || tensor.getDimSize(0) > INT32_MAX || tensor.getDimSize(0) % stride.getInt() ||
      tensor.getDimSize(1) < 1 || tensor.getDimSize(1) > kLanes ||
      (!tensor.getElementType().isF16() && !tensor.getElementType().isF32()))
    return emitOpError("sequence stride requires state f16/f32 rows fitting VL and a positive i64 divisor of resident rows");
  return success();
}

LogicalResult LoadOp::verify() {
  if (failed(checkVec(*this, getType())))
    return failure();
  auto r = resident(*this, getTableAttr());
  if (failed(r)) return failure();
  if (r->first.getRole() == "state") {
    if (failed(checkState(*this, getTableAttr(), getType()))) return failure();
    if (cast<RankedTensorType>(r->first.getType()).getElementType().isF32() && r->second[1] > kLanes)
      return emitOpError("sequence state rows must fit in VL lanes");
  }
  return checkWindow(*this, getTableAttr(), getRow(), 1, getCol(), getLanes(), false);
}

LogicalResult LoadSlotOp::verify() {
  if (failed(checkState(*this, getTableAttr(), getType()))) return failure();
  if (!cast<VectorType>(getType()).getElementType().isF16())
    return emitOpError("KV load_slot requires f16 storage; use state_load for sequence state");
  if ((*resident(*this, getTableAttr())).first->hasAttr("tsp_tile.sequence_stride"))
    return emitOpError("KV load_slot cannot use declared sequence storage");
  return checkWindow(*this, getTableAttr(), 0, 1, getCol(), getLanes(), true);
}

LogicalResult CommitOp::verify() {
  if (!isa_and_nonnull<func::ReturnOp>((*this)->getNextNode()) ||
      !isa<func::FuncOp>((*this)->getParentOp()))
    return emitOpError("a state commit must immediately precede the function exit");
  if (getPairs().empty() || getPairs().size() % 2)
    return emitOpError("expected one or more destination and value pairs");
  llvm::DenseSet<Value> targets;
  for (size_t i = 0; i < getPairs().size(); i += 2) {
    auto arg = dyn_cast<BlockArgument>(getPairs()[i]);
    if (!arg || arg.getOwner() != (*this)->getBlock() || !targets.insert(arg).second ||
        arg.getType() != getPairs()[i + 1].getType() || failed(checkVec(*this, arg.getType())))
      return emitOpError("requires distinct entry arguments with matching vector types");
  }
  return success();
}

LogicalResult StateLoadOp::verify() {
  return checkSequence(*this, getTableAttr(), getType(), getStride(), getOffset(), getLanes());
}

LogicalResult StateStoreOp::verify() {
  return checkSequence(*this, getTableAttr(), getV().getType(), getStride(), getOffset(), getLanes());
}

LogicalResult WriteRowOp::verify() {
  if (failed(checkVec(*this, getV().getType())))
    return failure();
  auto r = resident(*this, getTableAttr());
  if (failed(r))
    return failure();
  if (r->first.getRole() != "state")
    return emitOpError("only state residents are written");
  if (r->first->hasAttr("tsp_tile.sequence_stride"))
    return emitOpError("KV write_row cannot use declared sequence storage");
  if (failed(checkState(*this, getTableAttr(), getV().getType()))) return failure();
  if (!cast<VectorType>(getV().getType()).getElementType().isF16())
    return emitOpError("KV write_row requires f16 storage; use state_store for sequence state");
  int64_t col = getCol(), lanes = getLanes();
  if (failed(checkWindow(*this, getTableAttr(), 0, 1, col, lanes, true)))
    return failure();
  if (col % kLanes != 0)
    return emitOpError("column must be aligned to the machine vector width (") << kLanes << ")";
  int64_t chunk = std::min(kLanes, r->second[1] - col);
  if (lanes != chunk)
    return emitOpError("lanes must cover the full resident chunk (") << chunk << " lanes at column " << col << ")";
  return success();
}

LogicalResult MatvecOp::verify() {
  if (failed(checkVec(*this, getX().getType())) || failed(checkVec(*this, getY().getType())))
    return failure();
  auto r = resident(*this, getWeightAttr());
  if (failed(r))
    return failure();
  if (r->first->hasAttr("tsp_tile.sequence_stride"))
    return emitOpError("MXM cannot use declared sequence storage");
  Type wtElem = cast<RankedTensorType>(r->first.getType()).getElementType();
  Type xElem = cast<VectorType>(getX().getType()).getElementType();
  bool wIsFp8 = isa<Float8E4M3FNType>(wtElem);
  bool wIsF16 = wtElem.isF16();
  bool wIsInt8 = wtElem.isInteger(8);
  if (!wIsF16 && !wIsFp8 && !wIsInt8)
    return emitOpError("MXM weights must be f16, f8E4M3FN or i8");
  if (wtElem != xElem)
    return emitOpError("MXM activation type must match weight type");
  Type outElem = cast<VectorType>(getY().getType()).getElementType();
  if (wIsInt8 ? !outElem.isInteger(32) : !outElem.isF32())
    return emitOpError("MXM output must be i32 for integer operands and f32 for floating operands");
  int64_t maxRows = wIsF16 ? kBlockRows : kFp8BlockRows;
  if (getRows() < 1 || getRows() > maxRows)
    return emitOpError(wIsF16 ? "an f16 MXM block has at most mxm.f16_rows rows"
                             : "an eight-bit MXM block has at most mxm.rows rows");
  return checkWindow(*this, getWeightAttr(), getRow(), getRows(), getCol(), getCols(), false);
}

LogicalResult MatvecDynOp::verify() {
  Type input = cast<VectorType>(getX().getType()).getElementType();
  bool integer = input.isInteger(8);
  Type output = cast<VectorType>(getY().getType()).getElementType();
  if (integer ? !output.isInteger(32) : !output.isF32())
    return emitOpError("dynamic MXM output must match the operand arithmetic");
  if (getRows().empty() || getRows().size() > (integer ? kFp8BlockRows : kBlockRows))
    return emitOpError(integer ? "1 to mxm.rows weight rows" : "1 to mxm.f16_rows weight rows");
  for (Value r : getRows())
    if (failed(checkVec(*this, r.getType())))
      return failure();
    else if (r.getType() != getX().getType())
      return emitOpError("dynamic MXM row types must match the activation type");
  return success();
}

LogicalResult MatvecConstOp::verify() {
  if (failed(checkVec(*this, getX().getType())) || failed(checkVec(*this, getY().getType())))
    return failure();
  auto type = isa<DenseFPElementsAttr>(getMatrix()) ? dyn_cast<RankedTensorType>(getMatrix().getType()) : RankedTensorType();
  int64_t lanes = cast<VectorType>(getX().getType()).getDimSize(0);
  if (!type || type.getRank() != 2 || !type.getElementType().isF16() || type.getDimSize(1) != lanes ||
      type.getDimSize(0) < 1 || type.getDimSize(0) > kBlockRows)
    return emitOpError("a constant MXM block is [1 to mxm.f16_rows, VL] f16");
  return success();
}

LogicalResult GatherMatvecOp::verify() {
  if (failed(checkVec(*this, getX().getType())) || failed(checkVec(*this, getY().getType())))
    return failure();
  if (getExpertRows() < 1 || getRow() < 0 || getRow() + getRows() > getExpertRows())
    return emitOpError("block rows exceed expert_rows stride");
  auto r = resident(*this, getWeightAttr());
  if (failed(r))
    return failure();
  if (r->first.getRole() != "weight")
    return emitOpError("indexed matrix access requires immutable weight storage");
  Type wtElem = cast<RankedTensorType>(r->first.getType()).getElementType();
  Type xElem = cast<VectorType>(getX().getType()).getElementType();
  bool wIsFp8 = isa<Float8E4M3FNType>(wtElem);
  bool wIsF16 = wtElem.isF16();
  bool wIsInt8 = wtElem.isInteger(8);
  if (!wIsF16 && !wIsFp8 && !wIsInt8)
    return emitOpError("MXM weights must be f16, f8E4M3FN or i8");
  if (wtElem != xElem)
    return emitOpError("MXM activation type must match weight type");
  Type outElem = cast<VectorType>(getY().getType()).getElementType();
  if (wIsInt8 ? !outElem.isInteger(32) : !outElem.isF32())
    return emitOpError("MXM output must be i32 for integer operands and f32 for floating operands");
  int64_t maxRows = wIsF16 ? kBlockRows : kFp8BlockRows;
  if (getRows() < 1 || getRows() > maxRows)
    return emitOpError(wIsFp8 ? "an e4m3 MXM block has 1 to mxm.rows rows"
                              : "an f16 MXM block has 1 to mxm.f16_rows rows");
  auto [shape0, shape1] = r->second;
  if (shape0 < getExpertRows() || shape0 % getExpertRows() != 0)
    return emitOpError("weight rows (") << shape0 << ") must be a multiple of expert_rows (" << getExpertRows() << ")";
  return checkWindow(*this, getWeightAttr(), 0, getRows(), getCol(), getCols(), false);
}

LogicalResult ConvertOp::verify() {
  if (failed(checkVec(*this, getInput().getType())) || failed(checkVec(*this, getResult().getType())))
    return failure();
  return success();
}

LogicalResult FromBitsOp::verify() {
  if (failed(checkVec(*this, getInput().getType())) || failed(checkVec(*this, getResult().getType())))
    return failure();
  return success();
}

LogicalResult PermuteOp::verify() {
  if (getMap().size() != kLanes)
    return emitOpError("a map has VL entries");
  llvm::DenseSet<int32_t> seen;
  for (int32_t m : getMap())
    if (m < kLanes && m >= 0 && !seen.insert(m).second)
      return emitOpError("map entry ") << m << " repeats: a Permute map is bijective on its live entries";
  return success();
}

#define GET_OP_CLASSES
#include "tspc/Tile/TileOps.cpp.inc"
