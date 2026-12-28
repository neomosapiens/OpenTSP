// Stateful region calls in an otherwise pure StableHLO computation.
#ifndef TSPC_REFERENCE_STABLE_REGIONS_H
#define TSPC_REFERENCE_STABLE_REGIONS_H

#include "Operators.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::stablehlo { class InterpreterValue; }
namespace tspc::reference {
using HloBody = llvm::function_ref<Results(unsigned, Args)>;
mlir::stablehlo::InterpreterValue pack(const Tensor &input);
Results stableFold(mlir::Operation &op, Args inputs, mlir::stablehlo::Process &process, HloBody invoke);
Results stableRegions(mlir::Operation &op, Args inputs, HloBody invoke);
} // namespace tspc::reference
#endif
