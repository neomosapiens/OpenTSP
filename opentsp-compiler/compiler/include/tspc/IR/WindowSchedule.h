// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tspc/IR/Program.h"
namespace tspc::ir {
bool hasWindows(mlir::ModuleOp);
mlir::FailureOr<mlir::DictionaryAttr> scheduleWindows(mlir::ModuleOp, int64_t revision);
mlir::LogicalResult verifyWindows(mlir::ModuleOp, mlir::DictionaryAttr, int64_t revision);
} // namespace tspc::ir
