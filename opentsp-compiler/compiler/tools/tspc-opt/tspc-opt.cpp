#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Transform.h"
#include "tspc/IR/Schedule.h"
#include "tspc/IR/Physical.h"
#include "tspc/IR/Distribution.h"
// tspc-opt: the MLIR driver of tspc, with L0 (StableHLO, CHLO, VHLO) and the tsp dialects registered.
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/VhloOps.h"
#include "stablehlo/transforms/Passes.h"
#include "tspc/IR/Program.h"
#include "tspc/IR/Optimize.h"
#include "tspc/IR/Semantics.h"
#include "tspc/IR/Structured.h"
#include "tspc/IR/Graph.h"
#include "tspc/Part/PartDialect.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Support/ToolHygiene.h"
#include "tspc/Tile/TileDialect.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

namespace tspc {
void registerAttachPlan();
void registerExtractStage();
void registerPartition();
void registerLowerGeneral();
void registerTensorLegalize();
}

int main(int argc, char **argv) {
  tspc::installSanitizedStderr();
  tspc::installHostMemoryRefusal();
  // --tspc-machine=PROFILE|FILE: the machine L1 is verified against (the lowering pass takes its own `machine`
  // option and loads it too); taken out before MLIR's option parser sees the arguments
  std::vector<char *> args;
  for (int i = 0; i < argc; ++i) {
    llvm::StringRef a(argv[i]);
    if (a.consume_front("--tspc-machine=")) {
      std::string err;
      if (!tspc::sched::loadMachine(a, err)) {
        llvm::errs() << "tspc-opt: " << err << "\n";
        return 1;
      }
      continue;
    }
    args.push_back(argv[i]);
  }
  argc = int(args.size());
  argv = args.data();
  mlir::registerAllPasses();
  mlir::stablehlo::registerPasses();
  tspc::registerAttachPlan();
  tspc::registerExtractStage();
  tspc::registerPartition();
  tspc::registerLowerGeneral();
  tspc::registerTensorLegalize();
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  tspc::ir::registerProgramDialect(registry);
  tspc::ir::registerIndexPass();
  tspc::ir::registerSemanticPass();
  tspc::ir::registerStructurePass();
  tspc::ir::registerOptimizePass();
  tspc::ir::registerMergePass();
  tspc::ir::registerDistributePass();
  tspc::ir::registerTilePass();
  tspc::ir::registerSchedulePass();
  tspc::ir::registerCompilePass();
  mlir::func::registerInlinerExtension(registry);
  registry.insert<mlir::stablehlo::StablehloDialect, mlir::chlo::ChloDialect, mlir::vhlo::VhloDialect,
                  tspc::part::PartDialect, tspc::tile::TileDialect>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "tspc optimizer driver\n", registry));
}
