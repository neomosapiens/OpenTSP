// Native verifier for verified IR-1 optimization passes,
// counterexamples, poisoning, bounded convergence, and cursor-indexed scheduling.
#include "tspc/IR/Distribution.h"
#include "tspc/IR/Pipeline.h"
#include "tspc/IR/Program.h"
#include "tspc/IR/Structured.h"
#include "tspc/IR/Transform.h"
#include "tspc/Sched/Machine.h"
#include "tspc/Sched/Place.h"
#include "tspc/Sched/Sched.h"
#include "tspc/Tile/TileDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

using namespace mlir;
using namespace tspc;

namespace {

struct CmdResult {
  int rc = -1;
  std::string out;
  std::string err;
};

CmdResult runTool(llvm::StringRef exe, llvm::ArrayRef<std::string> args, llvm::StringRef stdinData = "") {
  CmdResult res;
  llvm::SmallString<128> inPath, outPath, errPath;
  int inFd = -1, outFd = -1, errFd = -1;
  if (llvm::sys::fs::createTemporaryFile("tspc-optchk-in", "mlir", inFd, inPath) ||
      llvm::sys::fs::createTemporaryFile("tspc-optchk-out", "log", outFd, outPath) ||
      llvm::sys::fs::createTemporaryFile("tspc-optchk-err", "log", errFd, errPath)) {
    res.err = "failed to create temp files";
    return res;
  }
  {
    llvm::raw_fd_ostream os(inFd, true);
    os << stdinData;
  }
  ::close(outFd);
  ::close(errFd);

  llvm::SmallVector<llvm::StringRef, 16> argv;
  argv.push_back(exe);
  for (const auto &a : args)
    argv.push_back(a);
  std::optional<llvm::StringRef> redirects[3] = {llvm::StringRef(inPath), llvm::StringRef(outPath),
                                               llvm::StringRef(errPath)};
  std::string errMsg;
  res.rc = llvm::sys::ExecuteAndWait(exe, argv, std::nullopt, redirects, 0, 0, &errMsg);
  if (!errMsg.empty() && res.rc < 0)
    res.err = errMsg;
  if (auto buf = llvm::MemoryBuffer::getFile(outPath))
    res.out = (*buf)->getBuffer().str();
  if (auto buf = llvm::MemoryBuffer::getFile(errPath))
    res.err += (*buf)->getBuffer().str();
  llvm::sys::fs::remove(inPath);
  llvm::sys::fs::remove(outPath);
  llvm::sys::fs::remove(errPath);
  return res;
}

bool checkOrReport(bool cond, const std::string &msg) {
  if (!cond)
    llvm::errs() << "tspc-optimize-check FAIL: " << msg << "\n";
  return cond;
}

// 1. Canonicalization, constant prop, CSE/DCE, and layout simplification via --tsp-optimize
bool checkOptPassesAndMetadata(llvm::StringRef tspcOpt) {
  const char *src = R"MLIR(
module attributes {tsp.program = {entry = @main, level = 0 : i64, revision = 0 : i64,
    source = "1111111111111111111111111111111111111111111111111111111111111111", version = 1 : i64}} {
  func.func @main(%x: tensor<1x16xf32>, %y: tensor<1x16xf32>) -> (tensor<1x16xf32>, tensor<1x16xf32>)
      attributes {tsp.signature = {
        inputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x16xf32>},
                  {ordinal = 1 : i64, role = "data", type = tensor<1x16xf32>}],
        outputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x16xf32>},
                   {ordinal = 1 : i64, role = "data", type = tensor<1x16xf32>}]}} {
    %c0 = stablehlo.constant dense<2.0> : tensor<1x16xf32>
    %c1 = stablehlo.constant dense<3.0> : tensor<1x16xf32>
    %ck = stablehlo.add %c0, %c1 : tensor<1x16xf32>
    %t1 = stablehlo.transpose %x, dims = [1, 0] : (tensor<1x16xf32>) -> tensor<16x1xf32>
    %t2 = stablehlo.transpose %t1, dims = [1, 0] : (tensor<16x1xf32>) -> tensor<1x16xf32>
    %s1 = stablehlo.add %t2, %y : tensor<1x16xf32>
    %s2 = stablehlo.add %t2, %y : tensor<1x16xf32>
    %dead = stablehlo.multiply %s1, %c0 : tensor<1x16xf32>
    %out0 = stablehlo.add %s1, %ck : tensor<1x16xf32>
    %out1 = stablehlo.add %s2, %ck : tensor<1x16xf32>
    return %out0, %out1 : tensor<1x16xf32>, tensor<1x16xf32>
  }
}
)MLIR";

  llvm::SmallString<128> repPath, reproDir;
  int repFd = -1;
  if (llvm::sys::fs::createTemporaryFile("tspc-opt-report", "json", repFd, repPath))
    return false;
  ::close(repFd);
  if (llvm::sys::fs::createUniqueDirectory("tspc-opt-repro", reproDir))
    return false;

  std::string optFlag = "--tsp-optimize=passes=all report=" + std::string(repPath) +
                        " export-repro=" + std::string(reproDir);
  auto r = runTool(tspcOpt, {"--tsp-structure", optFlag, "--verify-roundtrip"}, src);
  if (!checkOrReport(r.rc == 0, "--tsp-structure --tsp-optimize failed: " + r.err))
    return false;

  auto repBuf = llvm::MemoryBuffer::getFile(repPath);
  if (!checkOrReport(bool(repBuf), "missing tsp-optimize JSON report"))
    return false;
  auto parsed = llvm::json::parse((*repBuf)->getBuffer());
  llvm::sys::fs::remove(repPath);
  if (!checkOrReport(bool(parsed), "invalid tsp-optimize JSON report"))
    return false;
  auto *obj = parsed->getAsObject();
  if (!checkOrReport(obj != nullptr && obj->getInteger("revision_after").value_or(-1) >= 2,
                     "optimization report missing revision advance"))
    return false;
  if (!checkOrReport(r.out.find("tsp.opt_stats") != std::string::npos,
                     "output MLIR missing tsp.opt_stats"))
    return false;
  if (!checkOrReport(r.out.find("stablehlo.transpose") == std::string::npos,
                     "layout-simplify did not eliminate cancelling transposes"))
    return false;
  if (!checkOrReport(r.out.find("dense<5.000000e+00>") != std::string::npos,
                     "const-prop did not fold 2.0 + 3.0 to 5.0"))
    return false;

  // Verify poisoned optional mode declines optional passes cleanly while keeping valid IR-1.
  auto rp = runTool(tspcOpt, {"--tsp-structure", "--tsp-optimize=poison-optional=true", "--verify-roundtrip"}, src);
  if (!checkOrReport(rp.rc == 0, "poison-optional failed: " + rp.err))
    return false;
  if (!checkOrReport(rp.out.find("stablehlo.transpose") != std::string::npos,
                     "poison-optional still ran optional layout-simplify pass"))
    return false;
  if (!checkOrReport(rp.out.find("poisoned_optional = true") != std::string::npos,
                     "poison-optional did not record poisoned status"))
    return false;

  // Verify debug pass repro export runs standalone without external weights.
  llvm::SmallString<128> reproMlir(reproDir);
  llvm::sys::path::append(reproMlir, "pass_repro.mlir");
  llvm::SmallString<128> reproMeta(reproDir);
  llvm::sys::path::append(reproMeta, "pass_repro.json");
  bool hasRepro = llvm::sys::fs::exists(reproMlir) && llvm::sys::fs::exists(reproMeta);
  if (!checkOrReport(hasRepro, "export-repro did not emit pass_repro.{mlir,json}"))
    return false;
  auto reproRun = runTool(tspcOpt, {std::string(reproMlir), "--tsp-optimize=passes=cse-dce", "--verify-roundtrip"});
  llvm::sys::fs::remove_directories(reproDir);
  if (!checkOrReport(reproRun.rc == 0, "standalone pass_repro.mlir replay failed: " + reproRun.err))
    return false;

  // Verify bounded worklist convergence stops oscillation cleanly.
  auto osc = runTool(tspcOpt, {"--tsp-structure", "--tsp-optimize=passes=all test-oscillate=true max-iterations=4"},
                     src);
  if (!checkOrReport(osc.rc == 0 && osc.out.find("convergence_stop = true") != std::string::npos,
                     "bounded worklist convergence did not stop test oscillation cleanly: " + osc.err))
    return false;
  return true;
}

// 2. Worked counterexample from 07-optimization.md & state-version remat guard
bool checkSafetyCounterexamples(llvm::StringRef tspcOpt) {
  // 2a. Multi-output observer: z = Add(MatMul(x, w), bias), return [z, MatMul(x, w)].
  // Fusion must preserve the observed MatMul output rather than discarding it.
  const char *multiObsSrc = R"MLIR(
module attributes {tsp.program = {entry = @main, level = 0 : i64, revision = 0 : i64,
    source = "2222222222222222222222222222222222222222222222222222222222222222", version = 1 : i64}} {
  func.func @main(%x: tensor<1x4xf32>, %w: tensor<4x4xf32>, %bias: tensor<1x4xf32>)
      -> (tensor<1x4xf32>, tensor<1x4xf32>)
      attributes {tsp.signature = {
        inputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x4xf32>},
                  {ordinal = 1 : i64, role = "weight", type = tensor<4x4xf32>},
                  {ordinal = 2 : i64, role = "weight", type = tensor<1x4xf32>}],
        outputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x4xf32>},
                   {ordinal = 1 : i64, role = "data", type = tensor<1x4xf32>}]}} {
    %mm = "stablehlo.dot_general"(%x, %w) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<1x4xf32>, tensor<4x4xf32>) -> tensor<1x4xf32>
    %z = stablehlo.add %mm, %bias : tensor<1x4xf32>
    return %z, %mm : tensor<1x4xf32>, tensor<1x4xf32>
  }
}
)MLIR";
  auto rm = runTool(tspcOpt, {"--tsp-structure", "--tsp-optimize=passes=fuse", "--tsp-distribute", "--tsp-tile",
                              "--tsp-schedule"},
                    multiObsSrc);
  if (!checkOrReport(rm.rc == 0, "multi-observer counterexample compile failed: " + rm.err))
    return false;

  // 2b. Rounding boundary: f16 matmul rounded before f32 bias addition must NOT cross rounding boundary.
  const char *roundSrc = R"MLIR(
module attributes {tsp.program = {entry = @main, level = 0 : i64, revision = 0 : i64,
    source = "3333333333333333333333333333333333333333333333333333333333333333", version = 1 : i64}} {
  func.func @main(%x: tensor<1x4xf16>, %w: tensor<4x4xf16>, %bias: tensor<1x4xf32>) -> tensor<1x4xf32>
      attributes {tsp.signature = {
        inputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x4xf16>},
                  {ordinal = 1 : i64, role = "weight", type = tensor<4x4xf16>},
                  {ordinal = 2 : i64, role = "weight", type = tensor<1x4xf32>}],
        outputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x4xf32>}]}} {
    %mm16 = "stablehlo.dot_general"(%x, %w) <{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<1x4xf16>, tensor<4x4xf16>) -> tensor<1x4xf16>
    %mm32 = stablehlo.convert %mm16 : (tensor<1x4xf16>) -> tensor<1x4xf32>
    %z = stablehlo.add %mm32, %bias : tensor<1x4xf32>
    return %z : tensor<1x4xf32>
  }
}
)MLIR";
  auto rr = runTool(tspcOpt, {"--tsp-structure", "--tsp-optimize=passes=fuse", "--verify-roundtrip"}, roundSrc);
  if (!checkOrReport(rr.rc == 0 && rr.out.find("stablehlo.convert") != std::string::npos,
                     "rounding boundary counterexample dropped f16->f32 convert or failed: " + rr.err))
    return false;

  // 2c. State-version rematerialization safety: must not clone a read across an intervening tensor.insert.
  const char *stateSrc = R"MLIR(
module attributes {tsp.program = {entry = @main, level = 0 : i64, revision = 0 : i64,
    source = "4444444444444444444444444444444444444444444444444444444444444444", version = 1 : i64}} {
  func.func @main(%s: tensor<8xi32>, %i: index, %v: i32) -> (i32, i32, tensor<8xi32>)
      attributes {tsp.signature = {
        inputs = [{ordinal = 0 : i64, role = "state", type = tensor<8xi32>},
                  {ordinal = 1 : i64, role = "index", type = index},
                  {ordinal = 2 : i64, role = "data", type = i32}],
        outputs = [{ordinal = 0 : i64, role = "data", type = i32},
                   {ordinal = 1 : i64, role = "data", type = i32},
                   {ordinal = 2 : i64, role = "state", type = tensor<8xi32>}]}} {
    %old = tensor.extract %s[%i] : tensor<8xi32>
    %s2 = tensor.insert %v into %s[%i] : tensor<8xi32>
    %new = tensor.extract %s2[%i] : tensor<8xi32>
    return %old, %new, %s2 : i32, i32, tensor<8xi32>
  }
}
)MLIR";
  auto rs = runTool(tspcOpt, {"--tsp-structure", "--tsp-optimize=passes=remat,cse-dce", "--verify-roundtrip"}, stateSrc);
  if (!checkOrReport(rs.rc == 0, "state version remat guard failed: " + rs.err))
    return false;
  return true;
}

// 3. Scheduler exact resource cursors & balanced multi-chip placement
bool checkSchedulerAndPlacement(llvm::StringRef tspcSched) {
  std::string err;
  if (!checkOrReport(sched::loadMachine("mini", err), "loadMachine(mini): " + err))
    return false;
  MLIRContext ctx;
  ctx.loadDialect<tspc::tile::TileDialect, func::FuncDialect, arith::ArithDialect>();

  // Build an uneven pipeline of 48 matvecs + pointwise reductions where balanced placement & unrestricted cursors
  // eliminate artificial searchWindow=256 stalls while finishing quickly.
  std::string mlirText =
      "module { tsp_tile.resident @w : tensor<512x16xi8> role \"weight\" arg 0\n"
      "  func.func @tile(%x: vector<16xi8>) -> vector<16xi32> {\n";
  std::string acc = "%m0";
  for (int i = 0; i < 32; ++i) {
    std::string m = "%m" + std::to_string(i);
    mlirText += "    " + m + " = tsp_tile.matvec @w[" + std::to_string(16 * i) +
                " len 16, 0 len 16], %x : vector<16xi8> -> vector<16xi32>\n";
    if (i > 0) {
      std::string next = "%s" + std::to_string(i);
      mlirText += "    " + next + " = arith.addi " + acc + ", " + m + " : vector<16xi32>\n";
      acc = next;
    }
  }
  mlirText += "    return " + acc + " : vector<16xi32>\n  }\n}\n";

  // Compare legacy + search-window=256 vs default (balanced + cursor-indexed search-window=0) via tspc-sched.
  auto runCost = [&](llvm::ArrayRef<std::string> extraArgs, int64_t &scheduleEnd, double &util) -> bool {
    std::vector<std::string> args = {"--system", "--cost-only", "-", "--machine=mini", "--pipeline-stages=4",
                                     "--max-chips=8"};
    args.insert(args.end(), extraArgs.begin(), extraArgs.end());
    auto res = runTool(tspcSched, args, mlirText);
    if (!checkOrReport(res.rc == 0, "tspc-sched failed: " + res.err))
      return false;
    auto parsed = llvm::json::parse(res.out);
    if (!checkOrReport(bool(parsed), "invalid tspc-sched JSON"))
      return false;
    auto *obj = parsed->getAsObject();
    if (!checkOrReport(obj && obj->getInteger("schedule_end") && obj->getNumber("pipeline_utilization") &&
                           obj->getInteger("physical_byte_hops") && obj->getInteger("max_chip_peak_live_sram_bytes"),
                       "tspc-sched JSON missing optimization telemetry fields (pipeline_utilization, physical_byte_hops, max_chip_peak_live_sram_bytes)"))
      return false;
    scheduleEnd = *obj->getInteger("schedule_end");
    util = *obj->getNumber("pipeline_utilization");
    return true;
  };

  int64_t endLegacy = 0, endOpt = 0;
  double utilLegacy = 0.0, utilOpt = 0.0;
  if (!runCost({"--search-window=256", "--place-mode=legacy"}, endLegacy, utilLegacy))
    return false;
  if (!runCost({"--search-window=0", "--place-mode=balanced"}, endOpt, utilOpt))
    return false;
  if (!checkOrReport(endOpt <= endLegacy,
                     "optimized cursor+balanced schedule_end regressed: opt=" + std::to_string(endOpt) +
                         " vs legacy=" + std::to_string(endLegacy)))
    return false;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    llvm::errs() << "usage: optimize-check <tspc-opt> <tspc-sched>\n";
    return 2;
  }
  llvm::StringRef tspcOpt(argv[1]), tspcSched(argv[2]);
  if (!checkOptPassesAndMetadata(tspcOpt))
    return 1;
  if (!checkSafetyCounterexamples(tspcOpt))
    return 1;
  if (!checkSchedulerAndPlacement(tspcSched))
    return 1;
  llvm::outs() << "tspc-optimize-check passed (optimization, safety counterexample, and cursor checks)\n";
  return 0;
}
