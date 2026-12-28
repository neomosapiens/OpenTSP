#ifndef TSPC_EXTERNAL_STORAGE_H
#define TSPC_EXTERNAL_STORAGE_H
#include "mlir/IR/BuiltinOps.h"

namespace tspc::source {
/// Exact little-endian bit patterns for an embedded scalar tensor payload.
mlir::FailureOr<llvm::SmallVector<uint64_t>> literalBits(llvm::StringRef payload, mlir::RankedTensorType type);
/// Exact UTF-8 byte strings for an embedded string tensor payload.
mlir::FailureOr<llvm::SmallVector<std::string>> literalStrings(llvm::StringRef payload, mlir::RankedTensorType type);
mlir::LogicalResult verifyStorage(mlir::ModuleOp module);

/// Read a byte range relative to one serialized external tensor occurrence.
/// Validate the enclosing span in the same stream before releasing any bytes.
/// Allocation is bounded by the requested window plus one transfer buffer.
mlir::FailureOr<std::vector<uint8_t>> readExternal(mlir::ModuleOp module, llvm::StringRef root, int64_t occurrence,
                                                   int64_t offset, int64_t length);

/// Verify and extract logical row-major bytes for a resident PT2 weight or
/// constant tensor against the archive on disk.
mlir::FailureOr<std::vector<uint8_t>> readExportTensor(mlir::ModuleOp module, llvm::StringRef pt2Path,
                                                       llvm::StringRef category, llvm::StringRef name);
} // namespace tspc::source
#endif
