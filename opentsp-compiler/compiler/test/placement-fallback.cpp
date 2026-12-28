// A lower-crossing heuristic cut must not make a feasible allocation fail.
#include "tspc/Sched/Place.h"
#include "tspc/Tile/TileDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

int main() {
  using namespace tspc::sched;
  std::string error;
  if (!loadMachine(defaultMachinePath("mini"), error)) return 1;
  mlir::MLIRContext context;
  context.loadDialect<tspc::tile::TileDialect, mlir::func::FuncDialect, mlir::arith::ArithDialect>();
  std::string source = "module { tsp_tile.resident @w : tensor<256x16xi8> role \"weight\" arg 0 "
                       "func.func @tile(%x: vector<16xi8>) -> vector<16xi32> {";
  int block = 0;
  std::vector<std::string> results;
  for (int count : {6, 6, 4}) {
    std::string sum;
    for (int i = 0; i < count; ++i, ++block) {
      std::string value = "%m"+std::to_string(block);
      source += value+" = tsp_tile.matvec @w["+std::to_string(16*block)+
          " len 16, 0 len 16], %x : vector<16xi8> -> vector<16xi32>\n";
      if (sum.empty()) sum = value;
      else {
        std::string next = "%s"+std::to_string(block);
        source += next+" = arith.addi "+sum+", "+value+" : vector<16xi32>\n";
        sum = next;
      }
    }
    results.push_back(sum);
  }
  source += "%left = arith.addi "+results[0]+", "+results[1]+" : vector<16xi32>\n";
  source += "%result = arith.addi %left, "+results[2]+" : vector<16xi32>\n";
  source += "return %result : vector<16xi32> } }";
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  if (!module) return 1;
  auto function = module->lookupSymbol<mlir::func::FuncOp>("tile");
  PlaceOptions options;
  options.budget = 0.02;
  options.maxChips = 2;
  Placement placement;
  if (!place(*module, function.getBody().front(), options, placement, error) || placement.chips != 2) {
    llvm::errs() << "feasible two-chip placement rejected: " << error << '\n';
    return 1;
  }
  options.maxChips = 1;
  if (place(*module, function.getBody().front(), options, placement, error)) {
    llvm::errs() << "insufficient one-chip budget unexpectedly passed\n";
    return 1;
  }
  options.maxChips = 16;
  tspc::part::StageSpec stage;
  stage.id = 0;
  stage.chips = {4, 7};
  options.plan.emplace();
  options.plan->stages.push_back(stage);
  std::vector<int> physical;
  bool explicitChips = false;
  if (!placeWithPlan(*module, function.getBody().front(), options, placement, physical, explicitChips, error) ||
      placement.chips != 2 || physical != std::vector<int>({4, 7})) {
    llvm::errs() << "stage allocation did not constrain packing: " << error << '\n';
    return 1;
  }
  options.plan.reset();
  options.budget = 1.0;
  options.pipelineStages = 4;
  if (!placeWithPlan(*module, function.getBody().front(), options, placement, physical, explicitChips, error) ||
      placement.chips != 4 || placement.cuts.size() != 4) {
    llvm::errs() << "exact pipeline width not honored: " << error << '\n';
    return 1;
  }
  int start = 0;
  for (int rank = 0; rank < 4; ++rank) {
    int end = placement.cuts[rank].first;
    if (end <= start || end > int(placement.chipOf.size())) return 1;
    for (int i = start; i < end; ++i)
      if (placement.chipOf[i] != rank) return 1;
    start = end;
  }
  if (start != int(placement.chipOf.size())) return 1;
  options.maxChips = 3;
  if (place(*module, function.getBody().front(), options, placement, error)) {
    llvm::errs() << "exact width exceeded max chips\n";
    return 1;
  }
  // Sixteen products and fifteen additions cannot occupy 32 compute
  // stages. A return-only rank would silently pad the pipeline.
  options.maxChips = options.pipelineStages = 32;
  if (place(*module, function.getBody().front(), options, placement, error)) {
    llvm::errs() << "empty pipeline rank accepted\n";
    return 1;
  }
  return 0;
}
