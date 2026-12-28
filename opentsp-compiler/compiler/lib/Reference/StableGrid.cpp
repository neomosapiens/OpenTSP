// Run independently verified rank programs on one logical StableHLO grid.
// Only the test observer links this file.
#include "Reference.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/reference/Process.h"
#include "stablehlo/reference/ProcessGrid.h"
#include "llvm/Support/Path.h"
#include <future>
#include <queue>

using namespace mlir;
namespace tspc::reference {
json::Object observeGrid(ModuleOp first, const json::Object &request, StringRef root,
                         ir::ProviderMode mode, StringRef fault) {
  auto rows = request.getInteger("replicas").value_or(0);
  auto cols = request.getInteger("partitions").value_or(0);
  auto *additional = request.getArray("additional");
  auto *feeds = request.getArray("infeed");
  if (!additional || !feeds || rows <= 0 || cols <= 0 || rows > UINT32_MAX || cols > UINT32_MAX ||
      uint64_t(rows) * cols != additional->size() + 1)
    throw Error("incomplete process grid");
  auto *context = first.getContext();
  std::queue<StringAttr> queue;
  for (const auto &item : *feeds) {
    auto name = item.getAsString();
    if (!name || name->empty()) throw Error("missing infeed name");
    queue.push(StringAttr::get(context, *name));
  }
  SmallVector<OwningOpRef<ModuleOp>> modules;
  SmallVector<ModuleOp> ranks{first};
  for (const auto &item : *additional) {
    auto file = item.getAsString();
    if (!file || file->empty() || *file != llvm::sys::path::filename(*file))
      throw Error("invalid rank file");
    SmallString<128> path(root);
    llvm::sys::path::append(path, *file);
    auto module = parseSourceFile<ModuleOp>(path, context);
    if (!module) throw Error("invalid rank program");
    ranks.push_back(*module);
    modules.push_back(std::move(module));
  }

  context->enableMultithreading();
  stablehlo::ProcessGrid grid(rows, cols, queue);
  std::vector<std::future<json::Object>> pending;
  for (auto [i, rank] : llvm::enumerate(ranks)) {
    uint32_t row = i / cols, col = i % cols;
    pending.push_back(std::async(std::launch::async, [&, row, col, rank = rank] {
      stablehlo::Process process({row, col}, &grid);
      Evaluator runner(rank, root, mode, fault, &process);
      auto result = runner.observe({});
      result["rank"] = json::Array{row, col};
      return result;
    }));
  }
  json::Array result;
  for (auto &rank : pending) result.push_back(rank.get());
  return json::Object{{"ranks", std::move(result)}};
}
} // namespace tspc::reference
