#ifndef TSPC_IR_DEVICEBOUNDS_H
#define TSPC_IR_DEVICEBOUNDS_H
#include "DeviceShape.h"
#include <optional>

namespace tspc::ir {
std::optional<llvm::SmallVector<int64_t>> readConstantIntegers(
    mlir::Value v, const GraphIndex &index, llvm::ArrayRef<mlir::DenseI64ArrayAttr> integers);
bool normalizeAxes(llvm::SmallVectorImpl<int64_t> &axes, int64_t rank);
bool broadcastDims(llvm::ArrayRef<llvm::ArrayRef<int64_t>> inputs, llvm::SmallVectorImpl<int64_t> &out);
bool contractDims(bool gemm, llvm::ArrayRef<int64_t> a, llvm::ArrayRef<int64_t> b, bool transA, bool transB,
                  llvm::SmallVectorImpl<int64_t> &out);

void inferLoopMaps(mlir::ModuleOp source, const GraphIndex &index,
                   llvm::MutableArrayRef<mlir::Type> types,
                   llvm::ArrayRef<mlir::DenseI64ArrayAttr> integers);
void resolveGuardedShapes(mlir::ModuleOp source, const GraphIndex &index,
                          llvm::MutableArrayRef<mlir::Type> types,
                          llvm::MutableArrayRef<mlir::DenseI64ArrayAttr> integers,
                          llvm::MutableArrayRef<bool> unreachable,
                          llvm::MutableArrayRef<bool> checkGuard);
/// Derive necessary upper limits from unconditional consumers. The physical
/// limit is separate from the dimensions returned and checked at runtime.
void boundMapProducers(const GraphIndex &index, llvm::MutableArrayRef<DeviceShape> shapes);
} // namespace tspc::ir
#endif
