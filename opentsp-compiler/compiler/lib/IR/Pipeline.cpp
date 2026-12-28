#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Optimize.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;
namespace tspc::ir {
namespace {
// Both the outer pass and the standalone compiler must know the full
// dialect closure before the context enters parallel pass execution.
void pipeline(bool merge, bool optimize, const std::string &optimizePasses, int64_t sequenceCapacity,
              int64_t elementCapacity, int64_t stringCapacity, bool approximateF32Matmul,
              llvm::function_ref<void(std::unique_ptr<Pass>)> add) {
  add(createStructurePass());
  if (optimize) {
    OptimizeOptions optOpts;
    optOpts.passes = optimizePasses;
    add(createOptimizePass(optOpts));
  }
  if (merge)
    add(createMergePass());
  add(createDistributePass());
  add(createTilePass(sequenceCapacity, elementCapacity, stringCapacity, approximateF32Matmul));
  add(createSchedulePass());
}
} // namespace

FailureOr<OwningOpRef<ModuleOp>> compile(ModuleOp source, const CompileOptions &options) {
  if (!options.target)
    return source.emitError("expected an explicit target snapshot");
  sched::TargetScope scope(options.target);
  if (failed(verify(source)))
    return failure();
  auto input = Program::read(source);
  if (failed(input))
    return failure();
  if (input->level != Level::Semantic)
    return source.emitError("expected a semantic program for compilation");
  OwningOpRef<ModuleOp> pending = source.clone();
  PassManager pm(source.getContext());
  pm.enableVerifier(true);
  pipeline(options.merge, options.optimize, options.optimizePasses, options.sequenceCapacity, options.elementCapacity,
           options.stringCapacity, options.approximateF32Matmul,
           [&](std::unique_ptr<Pass> pass) { pm.addPass(std::move(pass)); });
  if (failed(pm.run(*pending)))
    return failure();
  auto output = Program::read(*pending);
  if (failed(output))
    return failure();
  if (output->level != Level::Scheduled || output->source != input->source ||
      (*pending)->getAttrOfType<StringAttr>("tsp_tile.machine_sha256") != options.target->sha256)
    return source.emitError("compiled program lost its source or target identity");
  return std::move(pending);
}

namespace {
struct CompilePass final : PassWrapper<CompilePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CompilePass)
  CompilePass() = default;
  CompilePass(const CompilePass &p) : PassWrapper(p) {}
  StringRef getArgument() const override { return "tsp-compile"; }
  StringRef getDescription() const override { return "Transactionally compile a native IR-0 program to IR-4"; }
  Option<bool> merge{*this, "merge", llvm::cl::desc("merge equal pure producers"), llvm::cl::init(false)};
  Option<bool> optimize{*this, "optimize", llvm::cl::desc("run verified IR-1 optimization passes"),
                        llvm::cl::init(false)};
  Option<std::string> optimizePasses{*this, "passes", llvm::cl::desc("optimization passes when optimize=true"),
                                     llvm::cl::init("all")};
  Option<int64_t> sequenceCapacity{*this, "sequence-capacity", llvm::cl::desc("requested dynamic sequence capacity"),
                                   llvm::cl::init(-1)};
  Option<int64_t> elementCapacity{*this, "element-capacity",
                                  llvm::cl::desc("requested container leaf element capacity"), llvm::cl::init(-1)};
  Option<int64_t> stringCapacity{*this, "string-capacity",
                                 llvm::cl::desc("requested per-string byte capacity"), llvm::cl::init(-1)};
  Option<bool> approximateF32Matmul{*this, "approximate-f32-matmul",
                                    llvm::cl::desc("allow approximate split-F16 lowering for constant F32 contractions"),
                                    llvm::cl::init(false)};
  void getDependentDialects(DialectRegistry &registry) const override {
    pipeline(merge, optimize, optimizePasses, sequenceCapacity, elementCapacity, stringCapacity, approximateF32Matmul,
             [&](std::unique_ptr<Pass> pass) { pass->getDependentDialects(registry); });
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto result = compile(module, {sched::currentTarget(), merge, optimize, optimizePasses, sequenceCapacity,
                                   elementCapacity, stringCapacity, approximateF32Matmul});
    if (failed(result))
      return signalPassFailure();
    // No operation touching the live program can fail after this point.
    module->setAttrs((**result)->getAttrs());
    module.getBodyRegion().takeBody((*result)->getBodyRegion());
  }
};
} // namespace
void registerCompilePass() { PassRegistration<CompilePass>(); }
} // namespace tspc::ir
