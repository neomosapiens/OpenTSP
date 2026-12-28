// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tspc/IR/Graph.h"
namespace tspc::ir {
bool indexedABI(Program program);
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> buildWindows(mlir::ModuleOp, Program, const GraphIndex &, bool);
} // namespace tspc::ir
