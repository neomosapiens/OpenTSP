#include "../lib/Reference/Reference.h"
#include "tspc/Support/ToolHygiene.h"
#include <cstdlib>
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  tspc::installSanitizedStderr();
  if (argc != 3)
    return 2;
  mlir::DialectRegistry registry;
  tspc::ir::registerProgramDialect(registry);
  registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect, mlir::stablehlo::StablehloDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>("-", &context);
  if (!module)
    return 1;
  auto data = llvm::MemoryBuffer::getFile(argv[1]);
  if (!data)
    return 2;
  auto args = llvm::json::parse((*data)->getBuffer());
  if (!args) {
    llvm::errs() << llvm::toString(args.takeError()) << "\n";
    return 2;
  }
  if (!args->getAsArray() && !args->getAsObject())
    return 2;
  try {
    auto setting = [](const char *key) -> llvm::StringRef {
      auto *value = std::getenv(key);
      return value ? value : "";
    };
    auto mode = setting("TSPC_CHECK_MODE");
    if (!mode.empty() && mode != "mandatory" && mode != "selected")
      return 2;
    // A trap also stops a policy that allows optional providers, wherever it was made.
    if (setting("TSPC_CHECK_TRAP") == "1")
      tspc::ir::Dispatch::trap();
    using tspc::ir::ProviderMode;
    auto policy = mode == "selected" ? ProviderMode::Selected : ProviderMode::Mandatory;
    // Parsing verified the predecessor and its entire correspondence. The evaluator runs the active body only, and
    // reports the identity of the predecessor that stays attached to it.
    tspc::reference::Evaluator evaluator(*module, argv[2], policy, setting("TSPC_CHECK_FAULT"));
    auto result = args->getAsObject()
                      ? tspc::reference::observeGrid(*module, *args->getAsObject(), argv[2], policy,
                                                    setting("TSPC_CHECK_FAULT"))
                      : evaluator.observe(*args->getAsArray());
    llvm::outs() << llvm::json::Value(std::move(result)) << "\n";
    return 0;
  } catch (const std::exception &error) {
    llvm::errs() << "IR observation failed: " << error.what() << "\n";
    return 1;
  }
}
