#ifndef TSPC_IR_DEVICESTABLEHLO_H
#define TSPC_IR_DEVICESTABLEHLO_H

#include "DeviceBlock.h"
#include "DeviceDouble.h"
#include "DeviceFloat.h"
#include "DeviceMap.h"
#include "DevicePower.h"
#include "DeviceRemainder.h"
#include "DeviceWords.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "tspc/IR/ElementStorage.h"
#include "tspc/Tile/TileOps.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>
#include <string>
#include <utility>

namespace tspc::ir::hlo {

struct ConvDimNumbers {
  int64_t inputBatch = 0, inputFeature = 0;
  llvm::SmallVector<int64_t, 4> inputSpatial;
  int64_t kernelInput = 0, kernelOutput = 0;
  llvm::SmallVector<int64_t, 4> kernelSpatial;
  int64_t outputBatch = 0, outputFeature = 0;
  llvm::SmallVector<int64_t, 4> outputSpatial;
};

struct DotDimNumbers {
  llvm::SmallVector<int64_t, 4> lhsBatching;
  llvm::SmallVector<int64_t, 4> rhsBatching;
  llvm::SmallVector<int64_t, 4> lhsContracting;
  llvm::SmallVector<int64_t, 4> rhsContracting;
};

struct DotAlgorithm {
  bool present = false;
  bool malformed = false;
  mlir::Type lhsPrecisionType;
  mlir::Type rhsPrecisionType;
  mlir::Type accumulationType;
  int64_t lhsComponentCount = 1;
  int64_t rhsComponentCount = 1;
  int64_t numPrimitiveOperations = 1;
  bool allowImpreciseAccumulation = false;
};

struct GatherDimNumbers {
  llvm::SmallVector<int64_t, 4> offsetDims;
  llvm::SmallVector<int64_t, 4> collapsedSliceDims;
  llvm::SmallVector<int64_t, 4> operandBatchingDims;
  llvm::SmallVector<int64_t, 4> startIndicesBatchingDims;
  llvm::SmallVector<int64_t, 4> startIndexMap;
  int64_t indexVectorDim = 0;
};

struct ScatterDimNumbers {
  llvm::SmallVector<int64_t, 4> updateWindowDims;
  llvm::SmallVector<int64_t, 4> insertedWindowDims;
  llvm::SmallVector<int64_t, 4> inputBatchingDims;
  llvm::SmallVector<int64_t, 4> scatterIndicesBatchingDims;
  llvm::SmallVector<int64_t, 4> scatterDimsToOperandDims;
  int64_t indexVectorDim = 0;
};

inline mlir::Type storageElem(mlir::Type t) {
  mlir::Type elem = mlir::getElementTypeOrSelf(t);
  if (auto q = mlir::dyn_cast<mlir::quant::QuantizedType>(elem))
    return q.getStorageType();
  return elem;
}

inline mlir::RankedTensorType storageTensorType(mlir::RankedTensorType rt) {
  mlir::Type s = storageElem(rt.getElementType());
  if (s == rt.getElementType())
    return rt;
  return mlir::RankedTensorType::get(rt.getShape(), s);
}

inline bool isWideElem(mlir::Type t) {
  mlir::Type s = storageElem(t);
  return s.isInteger(64) || s.isF64();
}

inline int64_t tensorCapacity(mlir::RankedTensorType rt) {
  int64_t n = 1;
  for (int64_t d : rt.getShape()) {
    if (d == 0)
      return 0;
    n *= d;
  }
  return n;
}

inline llvm::SmallVector<int64_t, 6> rowMajorStrides(llvm::ArrayRef<int64_t> shape) {
  llvm::SmallVector<int64_t, 6> strides(shape.size(), 1);
  for (int64_t i = int64_t(shape.size()) - 2; i >= 0; --i)
    strides[i] = strides[i + 1] * shape[i + 1];
  return strides;
}

inline llvm::SmallVector<int64_t, 6> unflattenIndex(int64_t flat, llvm::ArrayRef<int64_t> shape) {
  llvm::SmallVector<int64_t, 6> coord(shape.size(), 0);
  for (int64_t i = int64_t(shape.size()) - 1; i >= 0; --i) {
    int64_t d = shape[i];
    coord[i] = d ? (flat % d) : 0;
    if (d)
      flat /= d;
  }
  return coord;
}

inline int64_t flattenCoords(llvm::ArrayRef<int64_t> coords, llvm::ArrayRef<int64_t> strides) {
  int64_t off = 0;
  for (size_t i = 0; i < coords.size(); ++i)
    off += coords[i] * strides[i];
  return off;
}

std::string printAttr(mlir::Attribute attr);
std::string attrText(mlir::Operation *op, llvm::StringRef name);
std::optional<int64_t> getIntAttr(mlir::Operation *op, llvm::StringRef name);
bool getBoolAttr(mlir::Operation *op, llvm::StringRef name, bool fallback = false);
llvm::SmallVector<int64_t, 6> getI64AttrList(mlir::Operation *op, llvm::StringRef name,
                                             llvm::ArrayRef<int64_t> fallback = {});
llvm::SmallVector<bool, 6> getBoolAttrList(mlir::Operation *op, llvm::StringRef name,
                                           llvm::ArrayRef<bool> fallback = {});
llvm::SmallVector<std::pair<int64_t, int64_t>, 6> getPaddingPairs(mlir::Operation *op, llvm::StringRef name,
                                                                  size_t count);

std::optional<ConvDimNumbers> parseConvDimNumbers(mlir::Operation *op);
std::optional<DotDimNumbers> parseDotDimNumbers(mlir::Operation *op);
DotAlgorithm parseDotAlgorithm(mlir::Operation *op);
std::optional<GatherDimNumbers> parseGatherDimNumbers(mlir::Operation *op);
std::optional<ScatterDimNumbers> parseScatterDimNumbers(mlir::Operation *op);

DeviceValue emitZeroValue(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes, mlir::Type elem);
DeviceValue emitConstInt(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes, mlir::Type elem, int64_t value);
mlir::FailureOr<DeviceValue> emitConstFloat(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes, mlir::Type elem,
                                            double value);
DeviceValue emitLaneVec(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes, llvm::ArrayRef<int32_t> vals);
DeviceValue emitLaneI64Vec(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes, llvm::ArrayRef<int64_t> vals);

mlir::FailureOr<DeviceValue> convertHloValue(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                             mlir::Type srcElem, mlir::Type dstElem, DeviceValue val,
                                             bool saturate = false, llvm::StringRef f8Mode = "nearest");

mlir::FailureOr<DeviceValue> dequantizeVec(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes, mlir::Type qType,
                                           mlir::Type dstElem, DeviceValue qVal, mlir::Value scaleF32 = {},
                                           mlir::Value zpF32 = {}, DeviceValue scaleF64 = {}, DeviceValue zpF64 = {});
mlir::FailureOr<DeviceValue> quantizeVec(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes, mlir::Type srcElem,
                                         mlir::Type qType, DeviceValue fVal, mlir::Value scaleF32 = {},
                                         mlir::Value zpF32 = {}, DeviceValue scaleF64 = {}, DeviceValue zpF64 = {});
void buildPerAxisScaleZpVectors(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes,
                                mlir::quant::UniformQuantizedPerAxisType qp, llvm::ArrayRef<int64_t> axisIndices,
                                mlir::Value &scaleVec, mlir::Value &zpVec, DeviceValue &scaleF64,
                                DeviceValue &zpF64);

mlir::FailureOr<DeviceValue> emitHloSelect(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes, mlir::Value maskI1,
                                           DeviceValue onTrue, DeviceValue onFalse);
mlir::FailureOr<DeviceValue> emitHloCompare(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                            llvm::StringRef dir, llvm::StringRef cmpType, mlir::Type elem,
                                            DeviceValue x, DeviceValue y);
mlir::FailureOr<DeviceValue> emitHloUnary(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                          llvm::StringRef name, mlir::Type elem, DeviceValue x);
mlir::FailureOr<DeviceValue> emitHloBinary(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                           llvm::StringRef name, mlir::Type elem, DeviceValue x, DeviceValue y);
mlir::FailureOr<DeviceValue> emitHloFma(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes, mlir::Type elem,
                                        DeviceValue a, DeviceValue c, DeviceValue d);
mlir::FailureOr<DeviceValue> emitHloReducePrecision(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                                    mlir::Type elem, DeviceValue x, int expBits, int mantBits);
mlir::FailureOr<DeviceValue> emitHloRoundAfz(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes, mlir::Type elem,
                                             DeviceValue x);
mlir::FailureOr<DeviceValue> emitHloDoubleMath(mlir::OpBuilder &b, mlir::Operation *op, int64_t lanes,
                                               llvm::StringRef name, DeviceValue x, DeviceValue y = {});
mlir::Value roundF32ToTf32(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes, DeviceValue f32Val);

DeviceTensor readStaticReindexed(DeviceEmitter &device, mlir::Location loc, mlir::Type outType,
                                 const DeviceTensor &src, int64_t outCap,
                                 llvm::function_ref<int64_t(int64_t)> srcFlatForDstFlat);
mlir::FailureOr<DeviceValue> readDynamicIndexed(DeviceEmitter &device, mlir::Location loc, const DeviceTensor &src,
                                                DeviceValue flatIdx, int64_t validCount,
                                                DeviceValue oobFallback = {});
DeviceTensor makeScalarTensor(mlir::Type elem, DeviceValue val);
mlir::FailureOr<DeviceTensor> sliceSingleElement(DeviceEmitter &device, mlir::Location loc, const DeviceTensor &src,
                                                 int64_t flatIdx);
DeviceValue andCondition(mlir::OpBuilder &b, mlir::Location loc, int64_t lanes, mlir::Value a, mlir::Value c);

} // namespace tspc::ir::hlo

#endif
