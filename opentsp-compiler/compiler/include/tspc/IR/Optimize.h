//===- Optimize.h - Verified native IR-1 optimization passes --------------------------------------------------===//
#ifndef TSPC_IR_OPTIMIZE_H
#define TSPC_IR_OPTIMIZE_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tspc::ir {

struct OptimizeOptions {
  std::string passes = "all";
  bool poisonOptional = false;
  std::string declineProvider;
  int64_t maxIterations = 8;
  std::string objective = "balanced";
  std::string reportPath;
  std::string exportReproDir;
  bool testOscillate = false;
};

struct PassSpec {
  llvm::StringRef name;
  int64_t version;
  llvm::StringRef legalLevel;
  bool optional;
  std::vector<llvm::StringRef> requiredAnalyses;
  std::vector<llvm::StringRef> mutations;
  std::vector<llvm::StringRef> invalidations;
  llvm::StringRef failureClass;
};

const std::vector<PassSpec> &registeredOptimizationPasses();
std::unique_ptr<mlir::Pass> createOptimizePass(const OptimizeOptions &options = {});
void registerOptimizePass();

/// Fails, with a diagnostic, if `module` was compiled with every optional provider poisoned. Each optional provider
/// calls it first. The mark is part of the program, so a provider reached from another pass or a later run is caught.
llvm::LogicalResult trapPoisonedProvider(mlir::ModuleOp module, llvm::StringRef provider);

} // namespace tspc::ir

#endif
