// Deterministic interleaving. A target load in another compiler session
// must not affect a paused invocation, including native code generation.
#include "tspc/IR/Distribution.h"
#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Transform.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include <limits>
#include "tspc/IR/Physical.h"
#include "tspc/IR/Schedule.h"
#include "tspc/IR/Structured.h"
#include "tspc/Sched/Machine.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/raw_ostream.h"
#include <future>

using namespace mlir;
using namespace tspc;

static std::string compile(StringRef path) {
  DialectRegistry registry;
  ir::registerProgramDialect(registry);
  registry.insert<func::FuncDialect, arith::ArithDialect, stablehlo::StablehloDialect>();
  MLIRContext ctx(registry);
  auto module = parseSourceFile<ModuleOp>(path, &ctx);
  PassManager pipeline(&ctx);
  if (!module || failed(parsePassPipeline("tsp-structure,tsp-distribute,tsp-tile,tsp-schedule", pipeline)) ||
      failed(pipeline.run(*module)))
    return {};
  std::string text;
  llvm::raw_string_ostream os(text);
  (*module)->getAttr("tsp.schedule").print(os);
  (*module)->getAttr("tsp.layout").print(os);
  (*module)->getAttr("tsp_tile.machine_sha256").print(os);
  return text;
}

static bool invalidation(StringRef path) {
  DialectRegistry registry;
  ir::registerProgramDialect(registry);
  registry.insert<func::FuncDialect, stablehlo::StablehloDialect>();
  MLIRContext ctx(registry);
  auto module = parseSourceFile<ModuleOp>(path, &ctx);
  if (!module)
    return false;
  auto original = ir::GraphIndex::build(*module);
  if (failed(original) || !original->encode(&ctx, 0))
    return false;
  PassManager pipeline(&ctx);
  if (failed(parsePassPipeline("tsp-structure", pipeline)) || failed(pipeline.run(*module)))
    return false;
  // The SSA graph happens to be unchanged. A prior analysis must still
  // reject access, including an attempt to give it the current revision.
  if (original->encode(&ctx, 0) || original->encode(&ctx, 1)) {
    llvm::errs() << "ASSERTION: stale analysis usable after revision publication\n";
    return false;
  }
  auto fresh = ir::GraphIndex::build(*module);
  return succeeded(fresh) && fresh->encode(&ctx, 1) == (*module)->getAttr("tsp.graph");
}

static bool recovery(StringRef path, sched::Target target) {
  DialectRegistry registry;
  ir::registerProgramDialect(registry);
  registry.insert<func::FuncDialect, arith::ArithDialect, stablehlo::StablehloDialect>();
  MLIRContext ctx(registry);
  auto source = parseSourceFile<ModuleOp>(path, &ctx);
  if (!source)
    return false;
  // Four transitions fit. Merging adds a fifth and fails at the last pass.
  Builder b(&ctx);
  NamedAttrList desc((*source)->getAttrOfType<DictionaryAttr>("tsp.program"));
  desc.set("revision", b.getI64IntegerAttr(std::numeric_limits<int64_t>::max() - 4));
  (*source)->setAttr("tsp.program", b.getDictionaryAttr(desc));
  auto before = ir::GraphIndex::build(*source);
  auto preserved = OperationFingerPrint(*source);
  auto outer = sched::currentTarget();
  bool expected = false;
  {
    ScopedDiagnosticHandler diagnostics(&ctx, [&](Diagnostic &d) {
      expected |= d.str().find("expected an IR-3 program with an available successor") != std::string::npos;
      return success();
    });
    if (succeeded(ir::compile(*source, {target, true})) || !expected ||
        sched::currentTarget() != outer || preserved != OperationFingerPrint(*source) ||
        failed(before) || !before->isCurrent()) {
      llvm::errs() << "ASSERTION: transaction did not roll back the input and active target\n";
      return false;
    }
  }
  auto retry = ir::compile(*source, {target, false});
  if (failed(retry) || (**retry)->getAttrOfType<StringAttr>("tsp_tile.machine_sha256") != target->sha256 ||
      sched::currentTarget() != outer || !before->isCurrent() || failed(verify(*source))) {
    llvm::errs() << "ASSERTION: retry failed on the same source and MLIR context\n";
    return false;
  }
  // Unpublished operand edits invalidate the analysis even if the pass
  // forgot to bump the revision. The invalid view must not follow old SSA.
  auto *consumer = before->operations[2];
  Value a = consumer->getOperand(0);
  consumer->setOperand(0, consumer->getOperand(1));
  consumer->setOperand(1, a);
  if (before->isCurrent() || before->encode(&ctx, 0)) {
    llvm::errs() << "ASSERTION: operand edit retained analysis with unchanged revision\n";
    return false;
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  ir::registerStructurePass();
  ir::registerDistributePass();
  ir::registerTilePass();
  ir::registerSchedulePass();
  std::string error;
  StringRef path(argv[1]);
  if (!sched::loadMachine("mini", error))
    return 2;
  if (!invalidation(path))
    return 1;
  std::string mini = compile(path);
  auto inner = sched::currentTarget();
  if (!sched::loadMachine("ref", error))
    return 2;
  std::string ref = compile(path);
  if (!recovery(path, inner))
    return 1;
  if (mini.empty() || ref.empty() || mini == ref || ref.find("lanes = 320") == std::string::npos ||
      mini.find("lanes = 16") == std::string::npos)
    return 2;
  {
    sched::TargetScope select(inner);
    if (compile(path) != mini || sched::loadMachine("missing-profile", error) ||
        sched::currentTarget() != inner || compile(path) != mini) {
      llvm::errs() << "ASSERTION: nested target selection did not preserve the profile snapshot\n";
      return 1;
    }
  }
  if (compile(path) != ref) {
    llvm::errs() << "ASSERTION: nested invocation did not restore the original target\n";
    return 1;
  }
  std::promise<void> ready, resume;
  auto wake = resume.get_future();
  auto worker = std::async(std::launch::async, [&]() {
    std::string diagnostic;
    bool loaded = sched::loadMachine("mini", diagnostic);
    ready.set_value();
    wake.wait();
    if (!loaded)
      return std::string();
    return compile(path);
  });
  ready.get_future().wait();
  bool mainMatches = sched::machine().profile == "ref" && compile(path) == ref;
  bool reload = sched::loadMachine("ref", error);
  resume.set_value();
  bool workerMatches = worker.get() == mini;
  if (!mainMatches || !workerMatches || !reload) {
    llvm::errs() << "ASSERTION: interleaved profile differs from isolated compile (ref="
                 << mainMatches << ", mini=" << workerMatches << ")\n";
    return 1;
  }
  if (sched::loadMachine("missing-profile", error) || compile(path) != ref) {
    llvm::errs() << "ASSERTION: failed target selection changed the current program\n";
    return 1;
  }
  llvm::outs() << "isolated and interleaved ref/mini schedules, layouts and machine digests match\n";
  return 0;
}
