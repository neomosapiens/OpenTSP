// tspc-sched: L3 of tspc. Schedules the @tile function of an L1 (tsp_tile) module into OpenTSP assembly, pages its
// instruction text, and writes the program (.ots) and a manifest (JSON: argument, result and preload homes, KV pool
// layouts, runtime maps, text words, statistics) for the runtime and the harnesses.
//
//   tspc-sched L1.mlir -o prog.ots --manifest prog.json --ots-asm OTS_ASM      paged (the program to assemble)
//   tspc-sched L1.mlir -o prog.ots --manifest prog.json --unpaged              the schedule only (tests/sched_diff.py)
#include "tspc/IR/ElementStorage.h"
#include "tspc/IR/Feasibility.h"
#include "tspc/IR/Program.h"
#include "tspc/Support/ToolHygiene.h"
#include "tspc/IR/Schedule.h"
#include "tspc/IR/WindowSchedule.h"
#include "tspc/Tile/ScheduleCode.h"
#include "tspc/Source/SourceOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "tspc/Part/PartDialect.h"
#include "tspc/Part/PartOps.h"
#include "tspc/Part/Plan.h"
#include "tspc/Sched/LinkSchedule.h"
#include "tspc/Sched/Parallel.h"
#include "tspc/Sched/Place.h"
#include "tspc/Sched/Sched.h"
#include "tspc/Sched/Images.h"
#include "tspc/Tile/TileDialect.h"
#include "tspc/Tile/TileOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <chrono>
#include <map>
#include <set>
#include <sys/resource.h>
#include <tuple>
#include <thread>
#ifdef __GLIBC__
#include <malloc.h>
#endif

using namespace llvm;
namespace ts = tspc::sched;

// The physical port ordinal indexes the corresponding SRAM home. Empty
// logical tensors have a type entry and no windows. Preserve repeated outputs
// as separate bindings even when two windows refer to the same allocation.
static json::Object vectorABI(mlir::DictionaryAttr layout) {
  auto windows = layout.getAs<mlir::ArrayAttr>("windows");
  auto signature = layout.getAs<mlir::DictionaryAttr>("logical");
  auto extents = layout.getAs<mlir::ArrayAttr>("axes");
  auto inputExtents = layout.getAs<mlir::ArrayAttr>("input_axes");
  auto stringCaps = [&](StringRef key) {
    llvm::DenseMap<int64_t, int64_t> out;
    if (auto arr = layout.getAs<mlir::ArrayAttr>(key))
      for (auto raw : arr) {
        auto pair = cast<mlir::DenseI64ArrayAttr>(raw);
        out[pair[0]] = pair[1];
      }
    return out;
  };
  auto inputStrings = stringCaps("input_strings");
  auto outputStrings = stringCaps("output_strings");
  bool splitABI = false;
  auto ports = [&](StringRef direction) {
    json::Array result;
    auto portExtents = direction == "inputs" ? inputExtents : extents;
    const auto &portStrings = direction == "inputs" ? inputStrings : outputStrings;
    for (auto attr : signature.getAs<mlir::ArrayAttr>(direction)) {
      auto port = cast<mlir::DictionaryAttr>(attr);
      auto type = port.getAs<mlir::TypeAttr>("type").getValue();
      json::Array shape;
      if (auto tensor = dyn_cast<mlir::TensorType>(type)) {
        if (tensor.hasRank())
          for (auto dim : tensor.getShape())
            shape.push_back(mlir::ShapedType::isDynamic(dim) ? -1 : dim);
        type = tensor.getElementType();
      } else if (auto vec = dyn_cast<mlir::VectorType>(type)) {
        for (auto dim : vec.getShape())
          shape.push_back(dim);
        type = vec.getElementType();
      }
      bool isString = mlir::isa<tspc::source::StringType>(type);
      splitABI |= isString || tspc::ir::encodedElement(type);
      std::string dtype;
      if (isString)
        dtype = "string";
      else if (auto integer = mlir::dyn_cast<mlir::IntegerType>(type))
        dtype = std::string(integer.isUnsigned() ? "u" : "i") + std::to_string(integer.getWidth());
      else
        llvm::raw_string_ostream(dtype) << type;
      json::Object item{{"shape", std::move(shape)}, {"role", port.getAs<mlir::StringAttr>("role").getValue().str()},
                        {"dtype", dtype}};
      if (auto name = port.getAs<mlir::StringAttr>("name"))
        item["name"] = name.getValue().str();
      if (auto it = portStrings.find(int64_t(result.size())); it != portStrings.end())
        item["string_capacity"] = it->second;
      if (portExtents) {
        json::Array axes;
        for (auto raw : portExtents) {
          auto record = cast<mlir::DenseI64ArrayAttr>(raw);
          if (record[0] == int64_t(result.size())) {
            item["capacity"] = record[4];
            axes.push_back(json::Array{record[1], record[2], record[3]});
          }
        }
        if (!axes.empty())
          item["extents"] = std::move(axes);
      }
      result.push_back(std::move(item));
    }
    return result;
  };
  auto bindings = [&](StringRef direction) {
    json::Array result;
    for (auto attr : layout.getAs<mlir::ArrayAttr>(direction)) {
      auto pair = cast<mlir::DenseI64ArrayAttr>(attr);
      auto window = cast<mlir::DenseI64ArrayAttr>(windows[pair[1]]);
      json::Array binding{pair[0], window[1], window[2]};
      if (pair.size() == 3)
        binding.push_back(pair[2]);
      result.push_back(std::move(binding));
    }
    return result;
  };
  auto inputs = ports("inputs");
  auto outputs = ports("outputs");
  json::Object result{{"version", (extents || inputExtents) ? 3 : splitABI ? 2 : 1},
                      {"rank", layout.getAs<mlir::IntegerAttr>("rank").getInt()},
                      {"lanes", layout.getAs<mlir::IntegerAttr>("lanes").getInt()},
                      {"input_types", std::move(inputs)}, {"output_types", std::move(outputs)},
                      {"inputs", bindings("inputs")}, {"outputs", bindings("outputs")}};
  auto addTree = [&](StringRef layoutKey, StringRef jsonKey) {
    if (auto tree = layout.getAs<mlir::ArrayAttr>(layoutKey)) {
      json::Array descriptors;
      for (auto entry : tree) {
        auto row = cast<mlir::DenseI64ArrayAttr>(entry);
        descriptors.push_back(json::Array{row[0], row[1], row[2]});
      }
      result["version"] = 4;
      result[jsonKey] = std::move(descriptors);
    }
  };
  addTree("output_tree", "output_tree");
  addTree("input_tree", "input_tree");
  if (auto commits = layout.getAs<mlir::ArrayAttr>("state")) {
    json::Array state;
    for (auto entry : commits) {
      auto row = cast<mlir::DenseI64ArrayAttr>(entry);
      state.push_back(json::Array{row[0], row[1]});
    }
    result["state"] = std::move(state);
  }
  if (auto index = layout.getAs<mlir::IntegerAttr>("status")) {
    json::Object codes{{"success", 0}};
    if (layout.getAs<mlir::BoolAttr>("check_index").getValue())
      codes["index_out_of_range"] = 1;
    if (layout.getAs<mlir::BoolAttr>("check_shape").getValue())
      codes["invalid_shape"] = 2;
    if (layout.get("check_capacity"))
      codes["capacity_exceeded"] = 3;
    result["status"] = json::Object{{"result", index.getInt()}, {"lane", 0}, {"dtype", "i32"},
                                    {"codes", std::move(codes)}};
  }
  if (auto seedArg = layout.getAs<mlir::IntegerAttr>("random_seed"))
    result["random_seed"] = json::Object{{"arg", seedArg.getInt()}, {"lane", 0}, {"dtype", "i32"}};
  return result;
}

static cl::opt<std::string> input(cl::Positional, cl::desc("<L1 module>"), cl::init("-"));
static cl::opt<std::string> output("o", cl::desc("output program (.ots)"));
static cl::opt<std::string> manifestPath("manifest", cl::desc("output manifest (JSON)"));
static cl::opt<int> dragonfly("dragonfly", cl::desc("print the wiring of `--chips K` as the C++ side builds it, and exit"),
                              cl::init(0));
static cl::opt<std::string> otsAsm("ots-asm", cl::desc("OpenTSP's ots-asm (for the lowering the pager cuts)"));
static cl::opt<std::string> func("func", cl::desc("the function to schedule"), cl::init("tile"));
static cl::opt<bool> unpaged("unpaged", cl::desc("write the schedule without paging"), cl::init(false));
static cl::opt<double> budget("budget", cl::desc("--system: scale of every chip's SRAM budget (tests)"), cl::init(1.0));
static cl::opt<bool> identityOrder("identity-order", cl::desc("--system: stage i on chip i (tests: relays)"), cl::init(false));
static cl::opt<bool> noChain("no-chain", cl::desc("--system: no VXM ALU chaining"), cl::init(false));
static cl::opt<bool> chainSingle("chain", cl::desc("single chip: VXM ALU chaining (off by default: the oracle path)"),
                                 cl::init(false));
static cl::opt<std::string> tracePath("trace", cl::desc("single chip: write the op trace (JSON lines) to this file"));
static cl::opt<int> groups("groups", cl::desc("--system: row groups pipelined through the chips"), cl::init(1));
static cl::opt<int> weightBanks("weight-banks",
                                cl::desc("SRAM banks for weight blocks (1: bank 0 only, 2: spill bank 0 -> bank 1)"),
                                cl::init(1));
static cl::opt<std::string> machinePath("machine", cl::desc("the OpenTSP machine description (compiler/machines/*.json, or a "
                                                            "profile name: ref, mini, test/sl8, ...)"),
                                        cl::init("ref"));
static cl::opt<bool> systemMode("system", cl::desc("place the function on as many chips as it needs (one node, <= 8): "
                                                   "-o is the prefix of the chips' programs (<prefix>.chip<c>.ots)"),
                                cl::init(false));
static cl::opt<std::string> planPath("plan", cl::desc("--system: input placement plan JSON (tsp_part)"));
static cl::opt<std::string> emitPlanPath("emit-plan", cl::desc("--system: write realized placement plan JSON"));
static cl::opt<std::string> emitLayoutPath("emit-layout", cl::desc("write GPU<->OpenTSP state_layout v1 JSON"));
static cl::opt<bool> costOnly("cost-only",
                              cl::desc("--system: schedule and Pager::plan only; emit cost JSON without ots-asm cutting"),
                              cl::init(false));
static cl::opt<bool> selftestLinks("selftest-links",
                                   cl::desc("run link-schedule safety checker fault-injection unit tests and exit"),
                                   cl::init(false));
static cl::opt<int> pipelineStages("pipeline-stages", cl::desc("--system: exact partitions for an uncut graph"), cl::init(0));
static cl::opt<std::string> searchWindowOpt(
    "search-window",
    cl::desc("--system: scheduler inter-op lookback window (adaptive or -1, 0: exact cursor-indexed)"),
    cl::init("adaptive"));
static cl::opt<std::string> branchOpt("branch", cl::desc("emit this branch of a causal dispatch schedule"),
                                      cl::init(""));
static cl::opt<bool> preCutReorderOpt("precut-reorder",
                                      cl::desc("--system: min-live-width reorder before placement cuts"),
                                      cl::init(true));
static cl::opt<std::string> placeModeOpt("place-mode",
                                         cl::desc("--system: stage placement mode: balanced (default) or legacy"),
                                         cl::init("balanced"));
static cl::opt<int> maxChips("max-chips", cl::desc("--system: maximum chips allowed (default 4096)"), cl::init(4096));
static cl::opt<std::string> topologyPath("topology",
                                         cl::desc("--system: external OpenTSP topology JSON (topology.md section 7)"));
static cl::opt<std::string> emitTopologyPath("emit-topology",
                                             cl::desc("write OpenTSP topology.md section 7 JSON to FILE"));
static cl::opt<int> imageLimitOpt("image-limit",
                                  cl::desc("partition L1 function into continuation images of <= N ops"),
                                  cl::init(0));

static bool writeFile(StringRef path, StringRef text) {
  std::error_code ec;
  raw_fd_ostream os(path, ec);
  if (ec) {
    errs() << "tspc-sched: " << path << ": " << ec.message() << "\n";
    return false;
  }
  os << text;
  os.flush();
  if (os.has_error()) {
    errs() << "tspc-sched: " << path << ": write failed\n";
    return false;
  }
  return true;
}

// The board linker is an encoder. It can consume only a verified IR-4;
// the tile plan, register allocation, pages and issue dates are immutable.
static bool emitIndexed(const tspc::ir::Program &program, mlir::ModuleOp module) {
  using namespace mlir;
  auto layout = module->getAttrOfType<DictionaryAttr>("tsp.layout");
  auto sched = module->getAttrOfType<DictionaryAttr>("tsp.schedule");
  json::Object result;
  result["format"] = sched.getAs<StringAttr>("format").getValue().str();
  result["profile"] = ts::machine().profile;
  result["machine_sha256"] = ts::machine().sha256;
  result["source_sha256"] = program.source.getValue().str();
  result["level"] = static_cast<int64_t>(program.level);
  result["revision"] = program.revision;
  auto ints = [](DenseI64ArrayAttr a) {
    json::Array arr;
    for (auto v : a.asArrayRef())
      arr.push_back(v);
    return arr;
  };
  auto rows = [&](ArrayAttr a) {
    json::Array arr;
    for (auto row : a)
      arr.push_back(ints(mlir::cast<DenseI64ArrayAttr>(row)));
    return arr;
  };
  for (auto key : {"rank", "positions", "symbols", "result_range", "index_result", "state_begin", "state_end"})
    result[key] = layout.getAs<IntegerAttr>(key).getInt();
  result["approximate_f32_matmul"] = layout.getAs<BoolAttr>("approximate_f32_matmul").getValue();
  result["state"] = rows(layout.getAs<ArrayAttr>("state"));
  for (auto key : {"inputs", "outputs"}) {
    json::Array ports;
    for (auto a : layout.getAs<DictionaryAttr>("signature").getAs<ArrayAttr>(key)) {
      auto info = mlir::cast<DictionaryAttr>(a);
      json::Object port;
      port["name"] = info.getAs<StringAttr>("name").getValue().str();
      port["ordinal"] = info.getAs<IntegerAttr>("ordinal").getInt();
      auto type = mlir::cast<RankedTensorType>(info.getAs<TypeAttr>("type").getValue());
      json::Array dims;
      for (auto d : type.getShape())
        dims.push_back(d);
      port["shape"] = std::move(dims);
      std::string dtype;
      raw_string_ostream os(dtype);
      type.getElementType().print(os);
      port["dtype"] = os.str();
      ports.push_back(std::move(port));
    }
    result[key] = std::move(ports);
  }
  for (auto key : {"prefix", "pages", "peak_scratch"})
    result[key] = sched.getAs<IntegerAttr>(key).getInt();
  for (auto key : {"timing", "slices"})
    result[key] = ints(sched.getAs<DenseI64ArrayAttr>(key));
  result["ingress"] = sched.getAs<StringAttr>("ingress").getValue().str();
  result["optimized"] = sched.getAs<BoolAttr>("optimized").getValue();
  for (auto key : {"launches", "refills"}) {
    json::Array arr;
    for (auto a : sched.getAs<ArrayAttr>(key)) {
      auto item = mlir::cast<DictionaryAttr>(a);
      json::Object launch;
      if (auto role = item.getAs<StringAttr>("role")) {
        launch["role"] = role.getValue().str();
        launch["iq"] = item.getAs<IntegerAttr>("iq").getInt();
        for (auto dir : {"receive", "send"})
          launch[dir] = rows(item.getAs<ArrayAttr>(dir));
      } else {
        launch["word"] = item.getAs<IntegerAttr>("word").getInt();
      }
      auto code = item.getAs<tspc::tile::CodeAttr>("dispatch");
      launch["last"] = code.getLast();
      json::Array events;
      code.walk([&](int64_t t, int64_t q, StringRef text) { events.push_back(json::Array({q, t, text.str()})); });
      launch["dispatch"] = std::move(events);
      arr.push_back(std::move(launch));
    }
    result[key] = std::move(arr);
  }
  std::string data = layout.getAs<StringAttr>("data").getValue().str();
  data.append(sched.getAs<StringAttr>("constants").getValue().str());
  std::string jsonText;
  raw_string_ostream js(jsonText);
  js << json::Value(std::move(result)) << "\n";
  return writeFile(output, data) && writeFile(manifestPath, js.str());
}

static void addCollectiveParticipation(const ts::System &chipSys, json::Object &manifest) {
  if (chipSys.collectives.empty())
    return;
  json::Array entries;
  for (const auto &rec : chipSys.collectives) {
    std::map<int64_t, int64_t> sends, recvs;
    std::map<int64_t, std::set<int64_t>> peers;
    for (int64_t r : rec.ranks) {
      sends[r] = 0;
      recvs[r] = 0;
      peers[r] = {};
    }
    json::Array trArr;
    for (const auto &t : chipSys.transfers) {
      if (t.collectiveId != rec.id)
        continue;
      if (t.from != t.to) {
        sends[t.from] += 1;
        recvs[t.to] += 1;
        peers[t.from].insert(t.to);
        peers[t.to].insert(t.from);
      }
      json::Array pArr, hArr;
      for (int node : t.path)
        pArr.push_back(int64_t(node));
      for (const auto &hop : t.hopEvents) {
        json::Array scArr, rcArr;
        for (int64_t sc : hop.sendCycles)
          scArr.push_back(sc);
        for (int64_t rc : hop.recvCycles)
          rcArr.push_back(rc);
        hArr.push_back(json::Object{
            {"from_chip", int64_t(hop.fromChip)},
            {"from_link", int64_t(hop.fromLink)},
            {"to_chip", int64_t(hop.toChip)},
            {"to_link", int64_t(hop.toLink)},
            {"send_cycles", std::move(scArr)},
            {"recv_cycles", std::move(rcArr)},
        });
      }
      trArr.push_back(json::Object{
          {"from", int64_t(t.from)},
          {"to", int64_t(t.to)},
          {"planes", int64_t(t.planes)},
          {"path", std::move(pArr)},
          {"hops", std::move(hArr)},
      });
    }
    json::Array rArr, pArr;
    for (int64_t r : rec.ranks) {
      rArr.push_back(r);
      json::Array peerArr;
      for (int64_t pr : peers[r])
        peerArr.push_back(pr);
      pArr.push_back(json::Object{
          {"rank", r},
          {"send_vectors", sends[r]},
          {"recv_vectors", recvs[r]},
          {"peers", std::move(peerArr)},
      });
    }
    json::Object entry{
        {"id", int64_t(rec.id)},
        {"op", rec.op},
        {"algorithm", rec.algorithm},
        {"ranks", std::move(rArr)},
        {"operands", rec.operands},
        {"results", rec.results},
        {"participants", std::move(pArr)},
        {"transfers", std::move(trArr)},
    };
    if (rec.hasCounts) {
      json::Array cArr;
      for (int64_t c : rec.counts)
        cArr.push_back(c);
      entry["counts"] = std::move(cArr);
    }
    if (rec.op == "all_reduce" || rec.op == "reduce_scatter") {
      entry["reduction"] = rec.reduction;
      entry["tree"] = rec.tree;
    }
    entries.push_back(std::move(entry));
  }
  manifest["collective_ops"] = int64_t(chipSys.collectives.size());
  manifest["collective_participation"] = std::move(entries);
}

static void addPrecisionContract(mlir::ModuleOp module, json::Object &manifest) {
  if (auto descriptor = module->getAttrOfType<mlir::StringAttr>("tsp_tile.quantization_json")) {
    auto parsed = json::parse(descriptor.getValue());
    if (parsed) manifest["quantization"] = std::move(*parsed);
    else consumeError(parsed.takeError());
  }
  int64_t projections = 0, integerMxm = 0;
  if (auto count = module->getAttrOfType<mlir::IntegerAttr>("tsp_tile.quantized_projection_count")) projections = count.getInt();
  module.walk([&](tspc::tile::MatvecOp op) {
    if (op->hasAttr("tsp_tile.quantized_projection") &&
        mlir::cast<mlir::VectorType>(op.getX().getType()).getElementType().isInteger(8)) ++integerMxm;
  });
  manifest["quantized_projection_count"] = projections;
  manifest["quantized_integer_mxm_count"] = integerMxm;
}

static json::Object buildStateLayout(mlir::ModuleOp module, ArrayRef<const ts::Scheduler *> scheds,
                                     ArrayRef<int> chipIds) {
  std::vector<std::string> originOrder;
  std::map<std::string, json::Object> tensorMap;
  auto getInt = [](mlir::DictionaryAttr d, StringRef key, int64_t def = 0) -> int64_t {
    if (!d)
      return def;
    if (auto a = d.getAs<mlir::IntegerAttr>(key))
      return a.getInt();
    return def;
  };
  auto getArr = [](mlir::DictionaryAttr d, StringRef key) -> json::Array {
    json::Array out;
    if (d)
      if (auto a = d.getAs<mlir::DenseI64ArrayAttr>(key))
        for (int64_t x : a.asArrayRef())
          out.push_back(x);
    return out;
  };

  for (auto resOp : module.getOps<tspc::tile::ResidentOp>()) {
    if (resOp.getRole() != "state")
      continue;
    std::string sym = resOp.getSymName().str();
    auto ln = resOp->getAttrOfType<mlir::DictionaryAttr>("tsp_part.lineage");
    std::string origin = sym;
    std::string kind;
    if (ln) {
      if (auto o = ln.getAs<mlir::StringAttr>("origin"))
        origin = o.getValue().str();
      if (auto k = ln.getAs<mlir::StringAttr>("kind"))
        kind = k.getValue().str();
    }
    auto &tObj = tensorMap[origin];
    if (tObj.empty()) {
      originOrder.push_back(origin);
      tObj["origin"] = origin;
      if (!kind.empty())
        tObj["kind"] = kind;
      json::Array lshape = getArr(ln, "logical_shape");
      if (lshape.empty()) {
        if (auto rt = dyn_cast<mlir::RankedTensorType>(resOp.getType()))
          for (int64_t d : rt.getShape())
            lshape.push_back(d);
      }
      tObj["logical_shape"] = std::move(lshape);
      tObj["placements"] = json::Array{};
    }
    json::Array *placements = tObj.getArray("placements");
    for (size_t idx = 0; idx < scheds.size(); ++idx) {
      const ts::Scheduler *sc = scheds[idx];
      int chipId = chipIds[idx];
      for (const ts::Pool &P : sc->pools) {
        if (P.sym != sym)
          continue;
        if (!tObj.getString("kind"))
          tObj["kind"] = "kv_pool";
        json::Object p;
        p["sym"] = sym;
        p["storage"] = "kv_pool";
        p["chip"] = int64_t(chipId);
        p["dp_rank"] = getInt(ln, "dp_rank", 0);
        p["dp_size"] = getInt(ln, "dp_size", 1);
        p["cp_rank"] = getInt(ln, "cp_rank", 0);
        p["cp_size"] = getInt(ln, "cp_size", 1);
        p["replica"] = getInt(ln, "replica", 0);
        p["head_start"] = getInt(ln, "head_start", 0);
        p["head_count"] = getInt(ln, "head_count", 1);
        p["total_heads"] = getInt(ln, "total_heads", 1);
        p["head_dim"] = getInt(ln, "head_dim", P.cols);
        p["slot_start"] = getInt(ln, "slot_start", 0);
        p["slot_count"] = getInt(ln, "slot_count", P.rows);
        p["total_slots"] = getInt(ln, "total_slots", P.rows);
        p["rows"] = int64_t(P.rows);
        p["cols"] = int64_t(P.cols);
        json::Array vChunks;
        for (const auto &[ch, pv] : P.v) {
          json::Array pair;
          for (int sl : pv.pair)
            pair.push_back(int64_t(sl));
          vChunks.push_back(json::Object{{"chunk", int64_t(ch)},
                                         {"pair", std::move(pair)},
                                         {"base", int64_t(pv.base)},
                                         {"sink", int64_t(pv.sink)}});
        }
        p["v_chunks"] = std::move(vChunks);
        json::Array kChunks;
        for (const auto &[ch, pk] : P.k) {
          json::Array grp, blocks;
          for (int sl : pk.group)
            grp.push_back(int64_t(sl));
          for (const auto &[row0, base] : pk.bases)
            blocks.push_back(json::Object{{"row0", int64_t(row0)}, {"base", int64_t(base)}});
          kChunks.push_back(json::Object{{"chunk", int64_t(ch)},
                                         {"group", std::move(grp)},
                                         {"sink", int64_t(pk.sink)},
                                         {"blocks", std::move(blocks)}});
        }
        p["k_chunks"] = std::move(kChunks);
        placements->push_back(std::move(p));
      }
      for (const ts::Scheduler::SPool &SP : sc->spools) {
        if (SP.sym != sym)
          continue;
        if (!tObj.getString("kind"))
          tObj["kind"] = kind.empty() ? "state_dim" : kind;
        json::Object p;
        p["sym"] = sym;
        p["storage"] = "spool";
        p["chip"] = int64_t(chipId);
        p["dp_rank"] = getInt(ln, "dp_rank", 0);
        p["dp_size"] = getInt(ln, "dp_size", 1);
        p["cp_rank"] = getInt(ln, "cp_rank", 0);
        p["cp_size"] = getInt(ln, "cp_size", 1);
        p["replica"] = getInt(ln, "replica", 0);
        p["rows"] = int64_t(SP.rows);
        p["cols"] = int64_t(SP.cols);
        p["stride"] = int64_t(SP.stride);
        p["nq"] = int64_t(SP.nq);
        p["dtype"] = ts::dtypeName(SP.dt);
        if (kind == "state_dim") {
          p["axis"] = getInt(ln, "axis", 0);
          p["start"] = getInt(ln, "start", 0);
          p["size"] = getInt(ln, "size", SP.cols);
          p["total"] = getInt(ln, "total", SP.cols);
        } else if (kind == "state_segmented") {
          p["axis"] = getInt(ln, "axis", 0);
          p["starts"] = getArr(ln, "starts");
          p["sizes"] = getArr(ln, "sizes");
          p["seg_offsets"] = getArr(ln, "seg_offsets");
          p["total"] = getInt(ln, "total", SP.cols);
        }
        json::Array quads, bases;
        for (const auto &q : SP.quads) {
          json::Array qa;
          for (int sl : q)
            qa.push_back(int64_t(sl));
          quads.push_back(std::move(qa));
        }
        for (int b : SP.bases)
          bases.push_back(int64_t(b));
        p["quads"] = std::move(quads);
        p["bases"] = std::move(bases);
        placements->push_back(std::move(p));
      }
    }
  }

  json::Array tensors;
  for (const std::string &orig : originOrder)
    tensors.push_back(std::move(tensorMap[orig]));
  std::set<std::tuple<int, int, bool>> bounds;
  for (const ts::Scheduler *scheduler : scheds) {
    for (const auto &site : scheduler->patchSites)
      bounds.emplace(site.arg, site.limit, site.write);
    for (const auto &mapping : scheduler->runtime)
      if (mapping.kind == "gmap")
        bounds.emplace(mapping.arg, mapping.limit, false);
  }
  json::Array addressBounds;
  for (const auto &[arg, limit, write] : bounds)
    addressBounds.push_back(json::Object{{"arg", arg}, {"limit", limit}, {"write", write}});
  return json::Object{{"version", int64_t(1)},
                      {"argument_bounds", std::move(addressBounds)},
                      {"machine_profile", ts::machine().profile},
                      {"vl", int64_t(ts::geometry().VL)},
                      {"tensors", std::move(tensors)}};
}

// The hole-period halvings each queue of `s` needs so that its fetches can keep up with its text: the peak text
// units of a queue in any window of W cycles (Pager.cpp's unit model: 2 per 64-bit instruction, 1 per 32-bit one
// and per idle gap), against one fetch block per hole period, with a margin of 2.
static std::map<int, int> demandLevels(const ts::Scheduler &s) {
  std::map<int, std::vector<std::pair<int, int>>> perQ; // queue -> (cycle, units)
  for (const auto &i : s.prog.insns) {
    StringRef mn = StringRef(i.text).split(' ').first;
    bool narrow = mn == "ifetch" || mn == "ifetchm" || mn == "send" || mn == "receive" ||
                  StringRef(ts::queueInfo(i.queue)->name).starts_with("MXM");
    perQ[i.queue].push_back({i.cycle, narrow ? 1 : 2});
  }
  std::map<int, int> out;
  const int W = 256, B = ts::machine().fetchBlock;
  for (auto &[q, v] : perQ) {
    llvm::sort(v);
    int total = 0;
    for (auto &x : v)
      total += x.second;
    if (total <= ts::machine().iqUnits)
      continue;
    int peak = 0;
    for (size_t a = 0, b = 0, sum = 0; b < v.size(); ++b) {
      sum += v[b].second + (b > 0 && v[b].first > v[b - 1].first + 1 ? 1 : 0);
      while (v[b].first - v[a].first >= W) {
        sum -= v[a].second + (a > 0 && v[a].first > v[a - 1].first + 1 ? 1 : 0);
        ++a;
      }
      peak = std::max(peak, int(sum));
    }
    // fetches per W cycles needed: 2 x peak / B; holes per W cycles at level L: W / (HolePeriod >> L)
    int level = 0;
    int maxD = ts::Resources::maxDenseFor(q);
    while (level < maxD && W / std::max(2, ts::geometry().HolePeriod >> level) < (2 * peak + B - 1) / B)
      ++level;
    if (level)
      out[q] = level;
  }
  return out;
}

// Page chip program `s` and write it to `out`; its text words and timings go into `man`.
static bool emitChip(ts::Scheduler &s, StringRef out, json::Object &man, json::Object &timing, int *failedQueue = nullptr,
                     char *textCapacity = nullptr, std::string *embedded = nullptr, char *hardError = nullptr,
                     std::string *pageError = nullptr) {
  using clock = std::chrono::steady_clock;
  auto secs = [&](clock::time_point a) { return std::chrono::duration<double>(clock::now() - a).count(); };
  if (unpaged && !embedded) {
    std::error_code ec;
    raw_fd_ostream os(out, ec);
    if (ec) {
      errs() << "tspc-sched: " << out << ": " << ec.message() << "\n";
      if (hardError) *hardError = 1;
      return false;
    }
    s.prog.writeOts(os);
    os.flush();
    if (os.has_error()) {
      errs() << "tspc-sched: " << out << ": write error\n";
      os.clear_error();
      if (hardError) *hardError = 1;
      return false;
    }
    return true;
  }
  if (otsAsm.empty()) {
    errs() << "tspc-sched: paging needs --ots-asm (or pass --unpaged)\n";
    if (hardError) *hardError = 1;
    return false;
  }
  auto t2 = clock::now();
  ts::Pager pager(s);
  std::string err;
  if (!pager.plan(err)) {
    if (getenv("TSPC_PAGER_DEBUG"))
      errs() << "tspc-sched: chip " << s.chipId << ": paging queue " << pager.failedQueue << ": " << err << "\n";
    if (textCapacity) *textCapacity = pager.textCapacityEncountered;
    if (failedQueue && pager.failedQueue >= 0) {
      *failedQueue = pager.failedQueue; // the caller schedules again with a denser hole on it
      if (pageError)
        *pageError = err;
      return false;
    }
    errs() << "tspc-sched: chip " << s.chipId << ": paging (plan, queue " << pager.failedQueue << "): " << err << "\n";
    return false;
  }
  double planS = secs(t2);
  auto t3 = clock::now();
  SmallString<128> scratch;
  if (std::error_code ec = sys::fs::createUniqueDirectory("tspc-page", scratch)) {
    errs() << "tspc-sched: cannot create paging scratch directory: " << ec.message() << "\n";
    if (hardError) *hardError = 1;
    return false;
  }
  llvm::scope_exit cleanup([&] { sys::fs::remove_directories(scratch); });
  SmallString<128> full(scratch), qfile(scratch), efile(scratch), elf(scratch);
  sys::path::append(full, "program.ots");
  sys::path::append(qfile, "queues.txt");
  sys::path::append(efile, "errors.txt");
  sys::path::append(elf, "program.elf");
  if (!writeFile(full, pager.fullOts())) {
    if (hardError) *hardError = 1;
    return false;
  }
  ErrorOr<std::string> resolvedAsm = sys::findProgramByName(otsAsm);
  if (!resolvedAsm) {
    errs() << "tspc-sched: ots-asm asm --input failed (-1 " << resolvedAsm.getError().message() << ": " << otsAsm
           << ")\n";
    if (hardError) *hardError = 1;
    return false;
  }
  std::optional<StringRef> redirects[] = {std::nullopt, StringRef(qfile), StringRef(efile)};
  std::string msg;
  int rc = sys::ExecuteAndWait(*resolvedAsm, {*resolvedAsm, "asm", "--input", full.str(), "-o", elf.str()},
                               std::nullopt, redirects, 0, 0, &msg);
  auto q = MemoryBuffer::getFile(qfile);
  auto elfBuf = MemoryBuffer::getFile(elf);
  if (rc != 0 || !q || !elfBuf || !(*elfBuf)->getBuffer().starts_with("\x7f" "ELF")) {
    auto e = MemoryBuffer::getFile(efile);
    errs() << "tspc-sched: ots-asm asm --input failed (" << rc << " " << msg << ")\n" << (e ? (*e)->getBuffer() : "") << "\n";
    if (hardError) *hardError = 1;
    return false;
  }
  std::string ots;
  std::vector<ts::TextWord> words;
  if (!pager.cut((*q)->getBuffer(), ots, words, err)) {
    errs() << "tspc-sched: chip " << s.chipId << ": paging (cut): " << err << "\n";
    return false;
  }
  if (embedded)
    *embedded = ots;
  else if (!writeFile(out, ots)) {
    if (hardError) *hardError = 1;
    return false;
  }
  json::Array tw;
  for (const auto &w : words)
    tw.push_back(json::Object{{"slice", w.slice}, {"addr", w.addr}, {"hex", toHex(w.bytes, true)}});
  man["text_words"] = std::move(tw);
  json::Array pt;
  for (const auto &p : pager.patches)
    pt.push_back(json::Object{{"slice", p.slice}, {"addr", p.addr}, {"byte", p.byte}, {"unit", int64_t(p.unit)},
                              {"base", p.base}, {"arg", p.arg}, {"scale", p.scale}});
  man["patches"] = std::move(pt);
  man["text_blocks"] = pager.blocks();
  // the run's end as reserved after paging: the last dispatch, SRAM port and stream cycles (the timing table)
  man["end"] = json::Object{{"dispatch", int64_t(s.prog.last())}, {"mem", s.res.lastMem()},
                            {"queue", s.res.lastQueue()}, {"stream", s.res.lastStream()}};
  timing["page_plan_s"] = timing.getNumber("page_plan_s").value_or(0) + planS;
  timing["page_cut_s"] = timing.getNumber("page_cut_s").value_or(0) + secs(t3);
  return true;
}

static json::Array retainedHomes(const ts::Retained &live) {
  json::Array array;
  for (const auto &[id, h] : live) {
    json::Array row{id, h.addr};
    for (int slice : h.slices)
      row.push_back(slice);
    array.push_back(std::move(row));
  }
  return array;
}

static bool readCheckedImageLimit(mlir::DictionaryAttr dict, int64_t &out, bool allowZeroSentinel, const char *ctx) {
  out = 0;
  mlir::Attribute raw = dict.get("image_limit");
  if (!raw)
    return true;
  auto attr = mlir::dyn_cast<mlir::IntegerAttr>(raw);
  if (!attr || !attr.getType().isSignlessInteger(64) ||
      attr.getInt() < (allowZeroSentinel ? 0 : 1)) {
    errs() << "tspc-sched: " << ctx << ": invalid image_limit\n";
    return false;
  }
  out = attr.getInt();
  return true;
}

static bool buildImagesManifest(mlir::ModuleOp module, mlir::DictionaryAttr schedule, mlir::ArrayAttr plan,
                                json::Object &top, json::Object &timing, std::string &first,
                                std::vector<std::string> *rawImagesOut, bool *hasComputeOut,
                                std::vector<ts::Home> *finalResultsOut, ArrayRef<int64_t> inputGlobalIds = {}) {
  int64_t imageLimit = 0;
  if (!readCheckedImageLimit(schedule, imageLimit, /*allowZeroSentinel=*/true, "image schedule"))
    return false;
  bool demandArgs = false;
  if (auto da = schedule.getAs<mlir::BoolAttr>("demand_args"))
    demandArgs = da.getValue();
  SmallVector<int64_t> opOrder;
  if (auto oo = schedule.getAs<mlir::DenseI64ArrayAttr>("op_order"))
    opOrder.assign(oo.asArrayRef().begin(), oo.asArrayRef().end());
  ts::ImagePolicy policy;
  if (!ts::parseImagePolicy(schedule, policy)) {
    errs() << "tspc-sched: invalid sram_words or layout_policy\n";
    return false;
  }
  auto fn = module.lookupSymbol<mlir::func::FuncOp>("tile");
  if (!fn || fn.empty()) {
    errs() << "tspc-sched: missing tile function\n";
    return false;
  }
  ts::ImageWalk walk(module, fn.front(), demandArgs, opOrder, policy);
  json::Array imagesJson;
  json::Value args = json::Array{}, results = json::Array{};
  std::string trace;
  const bool wantTrace = rawImagesOut && !tracePath.empty();
  bool hasCompute = false;
  struct BatchItem {
    int64_t ordinal = 0, begin = 0, end = 0;
    ts::Retained liveInRetained;
    ts::Scheduler s;
    json::Array liveIn, liveOut;
    json::Object image, timing;
    std::string text, err;
    bool ok = false;
  };
  constexpr size_t BatchLimit = 64;
  size_t total = plan.size();
  for (size_t base = 0; base < total; base += BatchLimit) {
    size_t count = std::min(BatchLimit, total - base);
    std::vector<BatchItem> batch(count);
    for (size_t idx = 0; idx < count; ++idx) {
      int64_t ordinal = int64_t(base + idx);
      auto entry = mlir::cast<mlir::DictionaryAttr>(plan[ordinal]);
      auto beginAttr = entry.getAs<mlir::IntegerAttr>("begin_op");
      auto endAttr = entry.getAs<mlir::IntegerAttr>("end_op");
      auto liveInAttr = entry.getAs<mlir::ArrayAttr>("live_in");
      BatchItem &item = batch[idx];
      if (auto levels = entry.getAs<mlir::DenseI64ArrayAttr>("fetch_density"))
        item.s.res.dense.assign(levels.asArrayRef().begin(), levels.asArrayRef().end());
      item.ordinal = ordinal;
      item.begin = beginAttr.getInt();
      item.end = endAttr.getInt();
      if (imageLimit > 0 && item.end - item.begin > imageLimit) {
        errs() << "tspc-sched: image " << item.ordinal << ": exceeds image_limit " << imageLimit << "\n";
        return false;
      }
      item.s.chain = chainSingle;
      item.s.weightBanks = weightBanks;
      item.s.trace = wantTrace;
      if (!liveInAttr || !ts::parseRetained(liveInAttr, walk, item.liveInRetained)) {
        errs() << "tspc-sched: image " << ordinal << ": invalid live_in\n";
        return false;
      }
    }
    auto emitOne = [&](BatchItem &item) {
      ts::Retained next;
      if (!walk.place(item.begin, item.end, item.liveInRetained, item.s, next)) {
        item.err = item.s.error;
        return;
      }
      item.liveIn = retainedHomes(item.liveInRetained);
      item.liveOut = retainedHomes(next);
      item.image = item.s.manifest();
      item.ok = emitChip(item.s, "", item.image, item.timing, nullptr, nullptr, &item.text);
    };
    ts::parallelFor(count, count <= 4 ? 1 : 3, [&](size_t i) { emitOne(batch[i]); });
    for (BatchItem &item : batch) {
      if (!item.err.empty()) {
        errs() << "tspc-sched: image " << item.ordinal << ": " << item.err << "\n";
        return false;
      }
      if (!item.ok)
        return false;
      for (const auto &in : item.s.prog.insns) {
        const auto *qi = ts::queueInfo(in.queue);
        StringRef qname = qi ? StringRef(qi->name) : StringRef("");
        if (qname.starts_with("VXM") || qname.starts_with("MXM") || qname.starts_with("SXM")) {
          hasCompute = true;
          break;
        }
      }
      for (StringRef key : {"page_plan_s", "page_cut_s"})
        if (auto v = item.timing.getNumber(key))
          timing[key] = timing.getNumber(key).value_or(0) + *v;
      if (!item.ordinal)
        first = item.text;
      if (wantTrace)
        for (const auto &row : item.s.traceRecs)
          trace += "[" + std::to_string(item.ordinal) + ",\"" + row.name + "\"," + std::to_string(row.ready) +
                   "," + std::to_string(row.done) + "," + std::to_string(row.arg) + "]\n";
      if (!inputGlobalIds.empty()) {
        if (auto *argsArr = item.image.getArray("args")) {
          for (auto &rawArg : *argsArr) {
            if (auto *argObj = rawArg.getAsObject()) {
              int64_t idx = argObj->getInteger("index").value_or(0);
              if (idx >= 0 && size_t(idx) < inputGlobalIds.size())
                (*argObj)["global_index"] = inputGlobalIds[size_t(idx)];
            }
          }
        }
      }
      item.image["ordinal"] = item.ordinal;
      item.image["begin_op"] = item.begin;
      item.image["end_op"] = item.end;
      item.image["live_in"] = std::move(item.liveIn);
      item.image["live_out"] = std::move(item.liveOut);
      item.image["assembly"] = std::move(item.text);
      if (!item.ordinal)
        args = *item.image.get("args");
      if (item.ordinal + 1 == int64_t(total)) {
        results = *item.image.get("results");
        if (finalResultsOut)
          *finalResultsOut = item.s.results;
      }
      if (rawImagesOut)
        raw_string_ostream(rawImagesOut->emplace_back()) << json::Value(std::move(item.image));
      else
        imagesJson.push_back(std::move(item.image));
    }
  }
  if (total == 0)
    return false;
  if (hasComputeOut)
    *hasComputeOut = hasCompute;
  if (demandArgs) {
    top["demand_args"] = true;
    top["args"] = json::Array{};
  } else {
    top["args"] = std::move(args);
  }
  top["results"] = std::move(results);
  top["format"] = "opentsp.image-sequence.v1";
  top["images"] = rawImagesOut ? json::Array{} : std::move(imagesJson);
  if (imageLimit > 0)
    top["image_limit"] = imageLimit;
  if (!opOrder.empty()) {
    json::Array ordArr;
    for (int64_t v : opOrder)
      ordArr.push_back(v);
    top["op_order"] = std::move(ordArr);
  }
  if (wantTrace && !writeFile(tracePath, trace))
    return false;
  return true;
}

static bool emitImages(mlir::ModuleOp module, tspc::ir::Program program, mlir::DictionaryAttr schedule,
                       mlir::ArrayAttr plan) {
  std::vector<std::string> images;
  json::Object top, timing;
  std::string first;
  if (!buildImagesManifest(module, schedule, plan, top, timing, first, &images, nullptr, nullptr))
    return false;
  if (images.empty())
    return false;
  top["vector_abi"] = vectorABI(module->getAttrOfType<mlir::DictionaryAttr>("tsp.layout"));
  top["program_revision"] = program.revision;
  top["source_sha256"] = program.source.getValue().str();
  top["machine"] = json::Object{{"profile", ts::machine().profile}, {"sha256", ts::machine().sha256}};
  top["timing"] = std::move(timing);
  top["state_layout"] = buildStateLayout(module, {}, {});
  addPrecisionContract(module, top);
  if (!emitLayoutPath.empty()) {
    std::string bytes;
    raw_string_ostream os(bytes);
    os << *top.get("state_layout");
    if (!writeFile(emitLayoutPath, bytes))
      return false;
  }
  std::string bytes;
  raw_string_ostream os(bytes);
  os << json::Value(std::move(top));
  const StringRef open = "\"images\":[";
  const size_t at = StringRef(bytes).find(open) + open.size();
  std::error_code failure;
  ToolOutputFile file(manifestPath, failure, sys::fs::OF_None);
  if (failure) {
    errs() << "tspc-sched: cannot write " << manifestPath << ": " << failure.message() << "\n";
    return false;
  }
  file.os() << StringRef(bytes).take_front(at);
  for (std::string &image : images) {
    file.os() << (&image == &images.front() ? "" : ",") << image;
    std::string().swap(image);
  }
  file.os() << StringRef(bytes).drop_front(at);
  file.os().flush();
  if (file.os().has_error()) {
    file.os().clear_error();
    errs() << "tspc-sched: " << manifestPath << ": write failed\n";
    return false;
  }
  file.keep();
  return writeFile(output, first);
}

static bool emitPartitionedL1(mlir::ModuleOp module, const std::optional<tspc::ir::Program> &program,
                              llvm::StringRef funcName, int64_t limit) {
  auto fn = module.lookupSymbol<mlir::func::FuncOp>(funcName);
  if (!fn || fn.empty()) {
    errs() << "tspc-sched: missing function @" << funcName << "\n";
    return false;
  }
  ts::ImageWalk walk(module, fn.front());
  ts::Retained live;
  json::Array images;
  json::Object timing;
  std::string first, trace;
  const bool wantTrace = !tracePath.empty();
  int64_t ordinal = 0, begin = 0;
  int64_t target = limit > 0 ? limit : std::max<int64_t>(1, ts::machine().iqUnits);
  while (begin < walk.size()) {
    int64_t length = std::min(target, walk.size() - begin);
    std::string err;
    for (;;) {
      ts::Scheduler s;
      s.chain = chainSingle;
      s.weightBanks = weightBanks;
      s.trace = wantTrace;
      ts::Retained next;
      if (walk.place(begin, begin + length, live, s, next)) {
        ts::Pager pager(s);
        if (pager.plan(err)) {
          json::Object img = s.manifest();
          std::string text;
          if (!emitChip(s, "", img, timing, nullptr, nullptr, &text))
            return false;
          if (ordinal == 0)
            first = text;
          if (wantTrace)
            for (const auto &row : s.traceRecs)
              trace += "[" + std::to_string(ordinal) + ",\"" + row.name + "\"," + std::to_string(row.ready) +
                       "," + std::to_string(row.done) + "," + std::to_string(row.arg) + "]\n";
          img["ordinal"] = ordinal;
          img["begin_op"] = begin;
          img["end_op"] = begin + length;
          img["live_in"] = retainedHomes(live);
          img["live_out"] = retainedHomes(next);
          img["assembly"] = std::move(text);
          images.push_back(std::move(img));
          begin += length;
          live = std::move(next);
          ++ordinal;
          break;
        }
      } else {
        err = s.error;
      }
      if (length <= 1) {
        errs() << "tspc-sched: cannot place continuation at operation " << begin << ": " << err << "\n";
        return false;
      }
      length /= 2;
    }
  }
  if (images.empty())
    return false;
  json::Object top;
  top["args"] = *images.front().getAsObject()->get("args");
  top["results"] = *images.back().getAsObject()->get("results");
  top["format"] = "opentsp.image-sequence.v1";
  top["images"] = std::move(images);
  if (program) {
    top["vector_abi"] = vectorABI(module->getAttrOfType<mlir::DictionaryAttr>("tsp.layout"));
    top["program_revision"] = program->revision;
    top["source_sha256"] = program->source.getValue().str();
  }
  top["machine"] = json::Object{{"profile", ts::machine().profile}, {"sha256", ts::machine().sha256}};
  top["timing"] = std::move(timing);
  top["state_layout"] = buildStateLayout(module, {}, {});
  addPrecisionContract(module, top);
  if (!tracePath.empty() && !writeFile(tracePath, trace))
    return false;
  std::string bytes;
  raw_string_ostream os(bytes);
  os << json::Value(std::move(top));
  return writeFile(output, first) && writeFile(manifestPath, bytes);
}

static bool readCheckedCap(mlir::DictionaryAttr dict, StringRef key, int &out, const char *ctx) {
  mlir::Attribute raw = dict.get(key);
  if (!raw)
    return true;
  auto attr = mlir::dyn_cast<mlir::IntegerAttr>(raw);
  if (!attr || !attr.getType().isSignlessInteger(64) || attr.getInt() <= 0 ||
      attr.getInt() > std::numeric_limits<int>::max()) {
    errs() << "tspc-sched: " << ctx << ": invalid " << key << "\n";
    return false;
  }
  out = int(attr.getInt());
  return true;
}

static void readPace(mlir::DictionaryAttr schedule, ts::PlaceOptions &options) {
  if (auto pace = schedule.getAs<mlir::DenseI64ArrayAttr>("fetch_pace"))
    for (auto [chip, cycles] : llvm::enumerate(pace.asArrayRef()))
      options.fetchPace[int(chip)] = int(cycles);
}

struct StreamProduce {
  int64_t launchOrdinal = 0;
  ts::Home home;
};

static bool buildStreamManifest(mlir::ModuleOp module, mlir::ArrayAttr plan, json::Object &top, json::Object &timing,
                                std::string &first, bool writeTraceFile, bool *hasComputeOut,
                                std::map<int64_t, StreamProduce> *producesOut, ArrayRef<int64_t> inputGlobalIds = {},
                                int64_t streamImageLimit = 0) {
  json::Array launches;
  std::string trace;
  const bool wantTrace = writeTraceFile && !tracePath.empty();
  bool hasCompute = false;
  struct LaunchItem {
    int64_t ordinal = 0;
    SmallVector<int64_t> argIndices, opIndices, resultIndices;
    SmallVector<ts::PlanStep> planSteps;
    mlir::OwningOpRef<mlir::ModuleOp> sliceMod;
    ts::Scheduler s;
    std::vector<ts::Home> finalResults;
    json::Object image, timing;
    std::string text, err;
    bool isPartitioned = false;
    bool hasCompute = false;
    bool ok = false;
  };
  constexpr size_t BatchLimit = 32;
  size_t total = plan.size();
  auto fn = module.lookupSymbol<mlir::func::FuncOp>("tile");
  if (!fn || fn.empty()) {
    errs() << "tspc-sched: missing tile function\n";
    return false;
  }
  SmallVector<mlir::Operation *> preindexedOps;
  for (mlir::Operation &op : fn.front())
    if (!mlir::isa<mlir::func::ReturnOp>(op))
      preindexedOps.push_back(&op);
  for (size_t base = 0; base < total; base += BatchLimit) {
    size_t count = std::min(BatchLimit, total - base);
    std::vector<LaunchItem> batch(count);
    for (size_t idx = 0; idx < count; ++idx) {
      int64_t ordinal = int64_t(base + idx);
      auto entry = mlir::cast<mlir::DictionaryAttr>(plan[ordinal]);
      auto argAttr = entry.getAs<mlir::DenseI64ArrayAttr>("arg_indices");
      auto opAttr = entry.getAs<mlir::DenseI64ArrayAttr>("op_indices");
      auto resAttr = entry.getAs<mlir::DenseI64ArrayAttr>("result_indices");
      if (!argAttr || !opAttr || !resAttr) {
        errs() << "tspc-sched: stream launch " << ordinal << ": missing cone bindings\n";
        return false;
      }
      LaunchItem &item = batch[idx];
      item.ordinal = ordinal;
      item.argIndices.assign(argAttr.asArrayRef().begin(), argAttr.asArrayRef().end());
      item.opIndices.assign(opAttr.asArrayRef().begin(), opAttr.asArrayRef().end());
      item.resultIndices.assign(resAttr.asArrayRef().begin(), resAttr.asArrayRef().end());
      item.sliceMod = tspc::ir::buildStreamSliceModule(module, item.argIndices, item.opIndices, item.resultIndices,
                                                       preindexedOps);
      if (auto imagesAttr = entry.getAs<mlir::ArrayAttr>("images")) {
        auto lLim = entry.getAs<mlir::IntegerAttr>("image_limit");
        if (streamImageLimit <= 0 || !lLim || lLim.getInt() != streamImageLimit) {
          errs() << "tspc-sched: stream launch " << ordinal << ": inconsistent image_limit\n";
          return false;
        }
        SmallVector<int64_t> launchGlobalIds;
        if (!inputGlobalIds.empty()) {
          launchGlobalIds.reserve(item.argIndices.size());
          for (int64_t sliceIdx : item.argIndices)
            launchGlobalIds.push_back(
                sliceIdx >= 0 && size_t(sliceIdx) < inputGlobalIds.size() ? inputGlobalIds[size_t(sliceIdx)] : -1);
        }
        item.isPartitioned = true;
        item.ok = buildImagesManifest(*item.sliceMod, entry, imagesAttr, item.image, item.timing, item.text,
                                      /*rawImagesOut=*/nullptr, &item.hasCompute, &item.finalResults, launchGlobalIds);
        if (!item.ok) {
          errs() << "tspc-sched: stream launch " << ordinal << ": failed to emit partitioned launch\n";
          return false;
        }
        item.image["machine"] = json::Object{{"profile", ts::machine().profile}, {"sha256", ts::machine().sha256}};
        item.image["vector_abi"] = json::Object{{"lanes", int64_t(ts::geometry().VL)}};
        continue;
      }
      if (streamImageLimit > 0 && int64_t(item.opIndices.size()) > streamImageLimit) {
        errs() << "tspc-sched: stream launch " << ordinal << ": exceeds image_limit " << streamImageLimit << "\n";
        return false;
      }
      auto levels = entry.getAs<mlir::DenseI64ArrayAttr>("fetch_density");
      auto reuseAttr = entry.getAs<mlir::BoolAttr>("reuse_values");
      if (!levels || !reuseAttr) {
        errs() << "tspc-sched: stream launch " << ordinal << ": missing schedule fields\n";
        return false;
      }
      item.s.res.dense.assign(levels.asArrayRef().begin(), levels.asArrayRef().end());
      item.s.reuse = reuseAttr.getValue();
      if (auto lp = entry.getAs<mlir::StringAttr>("layout_policy"))
        item.s.imageBanks = (lp.getValue() == "wide_banks");
      if (!readCheckedCap(entry, "fetch_gap", item.s.fetchGap, "stream launch") ||
          !readCheckedCap(entry, "sram_words", item.s.alloc.valueWordCap, "stream launch"))
        return false;
      if (auto ep = entry.getAs<mlir::DenseI64ArrayAttr>("execution_plan")) {
        item.planSteps.reserve(ep.size());
        for (int64_t code : ep.asArrayRef())
          item.planSteps.push_back(code < 0 ? ts::PlanStep{true, -(code + 1)} : ts::PlanStep{false, code});
      }
      item.s.chain = chainSingle;
      item.s.weightBanks = weightBanks;
      item.s.trace = wantTrace;
    }
    auto emitOne = [&](LaunchItem &item) {
      if (item.isPartitioned)
        return;
      if (!item.planSteps.empty()) {
        auto sfn = item.sliceMod->lookupSymbol<mlir::func::FuncOp>("tile");
        if (!sfn || sfn.empty()) {
          item.err = "missing tile function";
          return;
        }
        ts::ImageWalk walk(*item.sliceMod, sfn.front());
        if (!walk.placePlan(item.planSteps, item.s, item.err)) {
          if (item.err.empty())
            item.err = item.s.error;
          return;
        }
      } else if (!item.s.run(*item.sliceMod, "tile")) {
        item.err = item.s.error;
        return;
      }
      item.image = item.s.manifest();
      item.ok = emitChip(item.s, "", item.image, item.timing, nullptr, nullptr, &item.text);
    };
    ts::parallelFor(count, count <= 2 ? 1 : 8, [&](size_t i) { emitOne(batch[i]); });
    for (LaunchItem &item : batch) {
      if (!item.err.empty()) {
        errs() << "tspc-sched: stream launch " << item.ordinal << ": " << item.err << "\n";
        return false;
      }
      if (!item.ok)
        return false;
      if (item.isPartitioned) {
        hasCompute |= item.hasCompute;
      } else {
        for (const auto &in : item.s.prog.insns) {
          const auto *qi = ts::queueInfo(in.queue);
          StringRef qname = qi ? StringRef(qi->name) : StringRef("");
          if (qname.starts_with("VXM") || qname.starts_with("MXM") || qname.starts_with("SXM")) {
            hasCompute = true;
            break;
          }
        }
      }
      for (StringRef key : {"page_plan_s", "page_cut_s"})
        if (auto v = item.timing.getNumber(key))
          timing[key] = timing.getNumber(key).value_or(0) + *v;
      if (!item.ordinal)
        first = item.text;
      if (wantTrace && !item.isPartitioned)
        for (const auto &row : item.s.traceRecs)
          trace += "[" + std::to_string(item.ordinal) + ",\"" + row.name + "\"," + std::to_string(row.ready) +
                   "," + std::to_string(row.done) + "," + std::to_string(row.arg) + "]\n";
      if (!item.isPartitioned && !inputGlobalIds.empty()) {
        if (auto *argsArr = item.image.getArray("args")) {
          for (auto &rawArg : *argsArr) {
            if (auto *argObj = rawArg.getAsObject()) {
              int64_t idx = argObj->getInteger("index").value_or(0);
              if (idx >= 0 && size_t(idx) < item.argIndices.size()) {
                int64_t sliceIdx = item.argIndices[size_t(idx)];
                if (sliceIdx >= 0 && size_t(sliceIdx) < inputGlobalIds.size())
                  (*argObj)["global_index"] = inputGlobalIds[size_t(sliceIdx)];
              }
            }
          }
        }
      }
      if (producesOut) {
        const auto &resHomes = item.isPartitioned ? item.finalResults : item.s.results;
        for (size_t k = 0; k < item.resultIndices.size() && k < resHomes.size(); ++k)
          (*producesOut)[item.resultIndices[k]] = StreamProduce{item.ordinal, resHomes[k]};
      }
      auto toJsonArr = [](ArrayRef<int64_t> vals) {
        json::Array a;
        for (int64_t x : vals)
          a.push_back(x);
        return a;
      };
      item.image["ordinal"] = item.ordinal;
      item.image["arg_indices"] = toJsonArr(item.argIndices);
      item.image["op_indices"] = toJsonArr(item.opIndices);
      item.image["result_indices"] = toJsonArr(item.resultIndices);
      if (!item.isPartitioned)
        item.image["assembly"] = std::move(item.text);
      launches.push_back(std::move(item.image));
    }
  }
  if (launches.empty())
    return false;
  if (hasComputeOut)
    *hasComputeOut = hasCompute;
  top["format"] = "opentsp.stream-sequence.v1";
  if (streamImageLimit > 0)
    top["image_limit"] = streamImageLimit;
  top["launches"] = std::move(launches);
  if (wantTrace && !writeFile(tracePath, trace))
    return false;
  return true;
}

static bool emitStream(mlir::ModuleOp module, tspc::ir::Program program, mlir::DictionaryAttr schedule,
                       mlir::ArrayAttr plan) {
  json::Object top, timing;
  std::string first;
  int64_t streamImageLimit = 0;
  if (!readCheckedImageLimit(schedule, streamImageLimit, /*allowZeroSentinel=*/false, "stream schedule"))
    return false;
  if (!buildStreamManifest(module, plan, top, timing, first, /*writeTraceFile=*/true, nullptr, nullptr, {},
                           streamImageLimit))
    return false;
  top["vector_abi"] = vectorABI(module->getAttrOfType<mlir::DictionaryAttr>("tsp.layout"));
  top["program_revision"] = program.revision;
  top["source_sha256"] = program.source.getValue().str();
  top["machine"] = json::Object{{"profile", ts::machine().profile}, {"sha256", ts::machine().sha256}};
  top["timing"] = std::move(timing);
  top["state_layout"] = buildStateLayout(module, {}, {});
  addPrecisionContract(module, top);
  std::string bytes;
  raw_string_ostream os(bytes);
  os << json::Value(std::move(top));
  return writeFile(output, first) && writeFile(manifestPath, bytes);
}

static bool emitScheduledSystem(mlir::ModuleOp module, tspc::ir::Program program, mlir::DictionaryAttr schedule,
                                double parseS, double &totalStart) {
  (void)totalStart;
  auto tSched0 = std::chrono::steady_clock::now();
  auto layout = module->getAttrOfType<mlir::DictionaryAttr>("tsp.layout");
  if (!layout) {
    errs() << "tspc-sched: system schedule requires tsp.layout\n";
    return false;
  }
  auto ncAttr = layout.getAs<mlir::IntegerAttr>("num_chips");
  auto outChipsAttr = schedule.getAs<mlir::DenseI64ArrayAttr>("output_chips");
  if (!outChipsAttr)
    outChipsAttr = layout.getAs<mlir::DenseI64ArrayAttr>("output_chips");
  auto assignAttr = schedule.getAs<mlir::DenseI64ArrayAttr>("chip_assignment");
  auto fdArr = schedule.getAs<mlir::ArrayAttr>("fetch_density");
  auto reuseAttr = schedule.getAs<mlir::BoolAttr>("reuse_values");
  auto chainAttr = schedule.getAs<mlir::BoolAttr>("chain");
  auto repAttr = schedule.getAs<mlir::IntegerAttr>("repartition_rounds");
  if (!ncAttr || !outChipsAttr || !assignAttr || !fdArr || !reuseAttr || !chainAttr) {
    errs() << "tspc-sched: incomplete scheduled system metadata\n";
    return false;
  }

  ts::PlaceOptions popt;
  popt.minChips = int(ncAttr.getInt());
  popt.reuse = reuseAttr.getValue();
  popt.chain = chainAttr.getValue();
  if (!readCheckedCap(schedule, "sram_words", popt.valueWordCap, "system schedule") ||
      !readCheckedCap(schedule, "fetch_gap", popt.fetchGap, "system schedule"))
    return false;
  readPace(schedule, popt);
  std::optional<ts::Topology> frozenTopo;
  if (schedule.get("topology") || schedule.get("topology_k")) {
    int64_t tk = 0;
    ts::Topology decTopo;
    std::string terr;
    if (!tspc::ir::decodeTopologyEdges(schedule, tk, decTopo, terr)) {
      errs() << "tspc-sched: " << terr << "\n";
      return false;
    }
    popt.minChips = std::max(popt.minChips, int(tk));
    frozenTopo = std::move(decTopo);
    popt.topology = *frozenTopo;
  }
  if (!topologyPath.empty()) {
    ts::Topology cliTopo;
    std::string terr;
    if (!ts::Topology::loadFile(topologyPath, cliTopo, terr)) {
      errs() << "tspc-sched: " << terr << "\n";
      return false;
    }
    ts::Topology expectedTopo = frozenTopo ? *frozenTopo : ts::Topology::dragonfly(popt.minChips, ts::machine().links);
    if (cliTopo.K != expectedTopo.K || cliTopo.peer != expectedTopo.peer ||
        cliTopo.linkLatency != expectedTopo.linkLatency) {
      errs() << "tspc-sched: topology option invalidates frozen schedule\n";
      return false;
    }
    if (!frozenTopo)
      popt.topology = std::move(cliTopo);
  }
  popt.chipOverride.assign(assignAttr.asArrayRef().begin(), assignAttr.asArrayRef().end());
  popt.outputChips.assign(outChipsAttr.asArrayRef().begin(), outChipsAttr.asArrayRef().end());
  for (size_t c = 0; c < fdArr.size(); ++c) {
    auto d = mlir::cast<mlir::DenseI64ArrayAttr>(fdArr[c]);
    std::vector<uint8_t> bytes(d.size(), 0);
    for (int64_t q = 0; q < d.size(); ++q)
      bytes[size_t(q)] = uint8_t(d[q]);
    popt.dense[int(c)] = std::move(bytes);
  }

  ts::System chipSys;
  if (!chipSys.run(module, "tile", popt)) {
    errs() << "tspc-sched: " << chipSys.error << "\n";
    return false;
  }
  double schedS = std::chrono::duration<double>(std::chrono::steady_clock::now() - tSched0).count();
  const size_t K = chipSys.chips.size();
  if (K > 512) {
    errs() << "tspc-sched: C2C chip_id exceeds OpenTSP 9-bit limit (512 chips)\n";
    return false;
  }

  std::vector<std::string> emittedOts(K);
  for (size_t c = 0; c < K; ++c)
    emittedOts[c] = output + ".chip" + std::to_string(c) + ".ots";
  bool scheduledOk = false;
  llvm::scope_exit cleanupOts([&] {
    if (!scheduledOk)
      for (const std::string &path : emittedOts)
        sys::fs::remove(path);
  });
  std::vector<json::Object> mans(K), timings(K);
  std::vector<char> good(K, 0);
  ts::parallelFor(K, 16, [&](size_t c) {
    mans[c] = chipSys.chips[c]->manifest();
    const std::string &path = emittedOts[c];
    good[c] = emitChip(*chipSys.chips[c], path, mans[c], timings[c]);
    mans[c]["ots"] = path;
  });
  for (size_t c = 0; c < K; ++c)
    if (!good[c])
      return false;

  json::Array chips, results, cuts, linkDispatch, chipEnd, stageChips;
  double planS = 0, cutS = 0;
  int64_t schedEnd = 0;
  for (size_t c = 0; c < K; ++c) {
    planS = std::max(planS, timings[c].getNumber("page_plan_s").value_or(0));
    cutS = std::max(cutS, timings[c].getNumber("page_cut_s").value_or(0));
    int64_t e = mans[c].getInteger("last").value_or(0) + 1;
    chipEnd.push_back(e);
    schedEnd = std::max(schedEnd, e);
    chips.push_back(std::move(mans[c]));
  }
  if (K > 1)
    for (size_t c = 0; c < K; ++c)
      for (const auto &insn : chipSys.chips[c]->prog.insns) {
        StringRef op = StringRef(insn.text).trim();
        if (op.starts_with("send ") || op.starts_with("receive "))
          linkDispatch.push_back(json::Array{int64_t(c), int64_t(insn.cycle), op.str()});
      }
  for (const auto &[c, h] : chipSys.results) {
    json::Array sl;
    for (int x : h.slices)
      sl.push_back(x);
    json::Object home{{"slices", std::move(sl)}, {"addr", h.addr}, {"dtype", ts::dtypeName(h.dtype)}};
    results.push_back(json::Object{{"chip", c}, {"home", std::move(home)}});
  }
  for (auto [op, planes] : chipSys.placement.cuts)
    cuts.push_back(json::Array{json::Value(op), json::Value(planes)});
  for (int c : chipSys.physical)
    stageChips.push_back(c);
  long transferred = 0, hops = 0;
  int64_t rackCrossings = 0;
  json::Array transferRoutes, interRackLinks;
  std::set<int> relaySet, rackSet;
  for (const auto &t : chipSys.transfers) {
    transferred += t.planes;
    hops += long(t.planes) * t.hops;
    json::Array pArr, edgeLinks;
    for (int hop : t.path)
      pArr.push_back(hop);
    for (size_t pi = 1; pi + 1 < t.path.size(); ++pi)
      relaySet.insert(t.path[pi]);
    for (size_t pi = 0; pi + 1 < t.path.size(); ++pi) {
      int u = t.path[pi];
      int v = t.path[pi + 1];
      int lu = chipSys.topology.linkTo(u, v);
      int lv = -1;
      if (lu >= 0) {
        if (auto pit = chipSys.topology.peer.find({u, lu}); pit != chipSys.topology.peer.end())
          lv = pit->second.second;
      }
      edgeLinks.push_back(json::Array{int64_t(u), int64_t(lu), int64_t(v), int64_t(lv)});
      if ((u / 256) != (v / 256)) {
        ++rackCrossings;
        interRackLinks.push_back(json::Object{
            {"from_chip", int64_t(u)},
            {"from_link", int64_t(lu)},
            {"to_chip", int64_t(v)},
            {"to_link", int64_t(lv)},
            {"from_rack", int64_t(u / 256)},
            {"to_rack", int64_t(v / 256)},
            {"planes", int64_t(t.planes)},
        });
      }
    }
    transferRoutes.push_back(json::Object{
        {"from", t.from}, {"to", t.to}, {"planes", t.planes},
        {"hops", t.hops}, {"path", std::move(pArr)}, {"edge_links", std::move(edgeLinks)}});
  }

  json::Array chipRoles, activeComputeChips, relayChips, racksUsed;
  for (size_t c = 0; c < K; ++c) {
    bool hasCompute = false, hasLink = false;
    for (const auto &in : chipSys.chips[c]->prog.insns) {
      const auto *qi = ts::queueInfo(in.queue);
      StringRef qname = qi ? StringRef(qi->name) : StringRef("");
      if (qname.starts_with("VXM") || qname.starts_with("MXM") || qname.starts_with("SXM"))
        hasCompute = true;
      StringRef opText = StringRef(in.text).trim();
      if (qname.starts_with("C2C") || opText.starts_with("send ") || opText.starts_with("receive "))
        hasLink = true;
    }
    if (hasCompute) {
      chipRoles.push_back("compute");
      activeComputeChips.push_back(int64_t(c));
      rackSet.insert(int(c) / 256);
    } else if (hasLink || relaySet.count(int(c))) {
      chipRoles.push_back("relay_only");
      relaySet.insert(int(c));
      rackSet.insert(int(c) / 256);
    } else {
      chipRoles.push_back("idle");
    }
  }
  for (int rc : relaySet)
    relayChips.push_back(rc);
  for (int rk : rackSet)
    racksUsed.push_back(int64_t(rk));

  json::Object timing{{"parse_s", parseS}, {"schedule_s", schedS}, {"page_plan_s", planS},
                     {"page_cut_s", cutS}, {"fetch_gap", popt.fetchGap}};
  json::Object table{{"schedule_end", schedEnd}, {"chip_end", std::move(chipEnd)}, {"groups", 1},
                     {"profile", ts::machine().profile}};
  json::Value topo(nullptr);
  if (auto parsed = json::parse(chipSys.topology.json()))
    topo = std::move(*parsed);
  else
    consumeError(parsed.takeError());

  std::vector<const ts::Scheduler *> sPtrs;
  std::vector<int> cIds;
  for (size_t c = 0; c < K; ++c) {
    sPtrs.push_back(chipSys.chips[c].get());
    cIds.push_back(int(c));
  }
  json::Object stateLayout = buildStateLayout(module, sPtrs, cIds);
  if (!emitLayoutPath.empty()) {
    std::string ljs;
    raw_string_ostream los(ljs);
    los << json::Value(json::Object(stateLayout)) << "\n";
    if (!writeFile(emitLayoutPath, ljs))
      return false;
  }
  json::Object top{
      {"chips", int64_t(K)},
      {"chip", std::move(chips)},
      {"chip_roles", std::move(chipRoles)},
      {"active_compute_chips", std::move(activeComputeChips)},
      {"relay_chips", std::move(relayChips)},
      {"racks_used", std::move(racksUsed)},
      {"rack_crossings", rackCrossings},
      {"inter_rack_links", std::move(interRackLinks)},
      {"transfer_routes", std::move(transferRoutes)},
      {"results", std::move(results)},
      {"cuts", std::move(cuts)},
      {"transfers", int64_t(chipSys.transfers.size())},
      {"transferred_planes", transferred},
      {"plane_hops", hops},
      {"placement_attempts", chipSys.attempts},
      {"repartition_rounds", repAttr ? repAttr.getInt() : 0},
      {"stage_chips", std::move(stageChips)},
      {"topology", std::move(topo)},
      {"timing", std::move(timing)},
      {"timing_table", std::move(table)},
      {"state_layout", std::move(stateLayout)},
      {"vector_abi", vectorABI(layout)},
      {"program_revision", program.revision},
      {"source_sha256", program.source.getValue().str()},
      {"machine", json::Object{{"profile", ts::machine().profile}, {"path", ts::machine().path},
                               {"sha256", ts::machine().sha256}}}};
  addPrecisionContract(module, top);
  addCollectiveParticipation(chipSys, top);
  if (!linkDispatch.empty())
    top["link_dispatch"] = std::move(linkDispatch);
  std::string js;
  raw_string_ostream os(js);
  os << json::Value(std::move(top));
  scheduledOk = writeFile(manifestPath, js);
  return scheduledOk;
}

static bool emitScheduledIndependentGroups(mlir::ModuleOp module, tspc::ir::Program program,
                                           mlir::DictionaryAttr schedule) {
  auto planOr = tspc::ir::partitionIndependentGroups(module);
  if (mlir::failed(planOr))
    return false;
  const auto &plan = *planOr;
  auto groupsAttr = schedule.getAs<mlir::ArrayAttr>("groups");
  if (!groupsAttr || groupsAttr.size() != plan.groups.size()) {
    errs() << "tspc-sched: independent_groups schedule count mismatch\n";
    return false;
  }

  json::Array groupsJson, transfersJson, creditsJson, epochsJson, finalsJson;
  json::Object timing;
  std::string firstAsm;
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto &g = plan.groups[gi];
    auto gd = mlir::cast<mlir::DictionaryAttr>(groupsAttr[gi]);
    auto subSched = gd.getAs<mlir::DictionaryAttr>("schedule");
    mlir::OwningOpRef<mlir::ModuleOp> sliceMod = tspc::ir::buildGroupSliceModule(module, plan, g);

    if (g.coupled) {
      auto assignAttr = subSched.getAs<mlir::DenseI64ArrayAttr>("chip_assignment");
      auto fdArr = subSched.getAs<mlir::ArrayAttr>("fetch_density");
      auto reuseAttr = subSched.getAs<mlir::BoolAttr>("reuse_values");
      auto chainAttr = subSched.getAs<mlir::BoolAttr>("chain");
      ts::PlaceOptions popt;
      popt.minChips = int(g.chips.size());
      popt.reuse = reuseAttr.getValue();
      popt.chain = chainAttr.getValue();
      if (!readCheckedCap(subSched, "sram_words", popt.valueWordCap, "coupled independent group") ||
          !readCheckedCap(subSched, "fetch_gap", popt.fetchGap, "coupled independent group"))
        return false;
      readPace(subSched, popt);
      if (subSched.get("topology") || subSched.get("topology_k")) {
        int64_t tk = 0;
        ts::Topology decTopo;
        std::string terr;
        if (!tspc::ir::decodeTopologyEdges(subSched, tk, decTopo, terr)) {
          errs() << "tspc-sched: group " << gi << ": " << terr << "\n";
          return false;
        }
        popt.topology = std::move(decTopo);
      }
      popt.chipOverride.assign(assignAttr.asArrayRef().begin(), assignAttr.asArrayRef().end());
      popt.outputChips.assign(g.outputLocalChips.begin(), g.outputLocalChips.end());
      for (size_t c = 0; c < fdArr.size(); ++c) {
        auto d = mlir::cast<mlir::DenseI64ArrayAttr>(fdArr[c]);
        std::vector<uint8_t> bytes(d.size(), 0);
        for (int64_t q = 0; q < d.size(); ++q)
          bytes[size_t(q)] = uint8_t(d[q]);
        popt.dense[int(c)] = std::move(bytes);
      }

      ts::System chipSys;
      if (!chipSys.run(*sliceMod, "tile", popt)) {
        errs() << "tspc-sched: coupled group " << gi << ": " << chipSys.error << "\n";
        return false;
      }
      const size_t Kc = chipSys.chips.size();
      json::Array chipList, grpActiveCompute;
      for (size_t c = 0; c < Kc; ++c) {
        json::Object chipMan = chipSys.chips[c]->manifest();
        json::Object chipTiming;
        std::string asmText;
        if (!emitChip(*chipSys.chips[c], "", chipMan, chipTiming, nullptr, nullptr, &asmText))
          return false;
        if (gi == 0 && c == 0)
          firstAsm = asmText;
        chipMan["assembly"] = std::move(asmText);
        if (auto *argsArr = chipMan.getArray("args")) {
          for (auto &rawArg : *argsArr) {
            if (auto *argObj = rawArg.getAsObject()) {
              int64_t idx = argObj->getInteger("index").value_or(0);
              (*argObj)["global_index"] = g.inputGlobalIds[size_t(idx)];
            }
          }
        }
        for (const auto &in : chipSys.chips[c]->prog.insns) {
          const auto *qi = ts::queueInfo(in.queue);
          StringRef qname = qi ? StringRef(qi->name) : StringRef("");
          if (qname.starts_with("VXM") || qname.starts_with("MXM") || qname.starts_with("SXM")) {
            grpActiveCompute.push_back(g.chips[c]);
            break;
          }
        }
        for (StringRef k : {"page_plan_s", "page_cut_s"})
          if (auto v = chipTiming.getNumber(k))
            timing[k] = timing.getNumber(k).value_or(0) + *v;
        chipList.push_back(std::move(chipMan));
      }
      json::Array produces;
      for (size_t oi = 0; oi < g.outputGlobalIds.size(); ++oi) {
        const auto &[resChip, rh] = chipSys.results[oi];
        json::Array sl;
        for (int x : rh.slices)
          sl.push_back(x);
        produces.push_back(json::Object{
            {"global_value", g.outputGlobalIds[oi]},
            {"chip", int64_t(resChip)},
            {"home", json::Object{{"slices", std::move(sl)}, {"addr", rh.addr}, {"dtype", ts::dtypeName(rh.dtype)}}}});
      }
      long hops = 0;
      for (const auto &t : chipSys.transfers)
        hops += long(t.planes) * t.hops;
      json::Value topoVal(nullptr);
      if (auto parsed = json::parse(chipSys.topology.json()))
        topoVal = std::move(*parsed);
      else
        consumeError(parsed.takeError());
      json::Array gChips;
      for (int64_t c : g.chips)
        gChips.push_back(c);
      groupsJson.push_back(json::Object{
          {"group", g.groupIndex},
          {"chip_id", g.chip},
          {"chips", std::move(gChips)},
          {"state_gen", g.stateGen},
          {"epoch", g.epoch},
          {"active_compute_chips", std::move(grpActiveCompute)},
          {"chip", std::move(chipList)},
          {"produces", std::move(produces)},
          {"plane_hops", int64_t(hops)},
          {"transfers", int64_t(chipSys.transfers.size())},
          {"topology", std::move(topoVal)},
      });
      epochsJson.push_back(g.epoch);
      continue;
    }

    if (auto imagesAttr = subSched.getAs<mlir::ArrayAttr>("images")) {
      json::Object chipMan, chipTiming;
      std::string asmText;
      bool grpHasCompute = false;
      std::vector<ts::Home> finalResults;
      if (!buildImagesManifest(*sliceMod, subSched, imagesAttr, chipMan, chipTiming, asmText,
                               /*rawImagesOut=*/nullptr, &grpHasCompute, &finalResults, g.inputGlobalIds)) {
        errs() << "tspc-sched: group " << gi << ": failed to emit multi-image schedule\n";
        return false;
      }
      chipMan["machine"] = json::Object{{"profile", ts::machine().profile}, {"sha256", ts::machine().sha256}};
      chipMan["vector_abi"] = json::Object{{"lanes", int64_t(ts::geometry().VL)}};
      if (gi == 0)
        firstAsm = asmText;
      if (finalResults.size() != g.outputGlobalIds.size()) {
        errs() << "tspc-sched: group " << gi << ": image-sequence result arity mismatch\n";
        return false;
      }
      json::Array produces;
      for (size_t oi = 0; oi < g.outputGlobalIds.size(); ++oi) {
        const auto &rh = finalResults[oi];
        json::Array sl;
        for (int x : rh.slices)
          sl.push_back(x);
        produces.push_back(json::Object{
            {"global_value", g.outputGlobalIds[oi]},
            {"home", json::Object{{"slices", std::move(sl)}, {"addr", rh.addr}, {"dtype", ts::dtypeName(rh.dtype)}}}});
      }
      for (StringRef k : {"page_plan_s", "page_cut_s"})
        if (auto v = chipTiming.getNumber(k))
          timing[k] = timing.getNumber(k).value_or(0) + *v;
      json::Array grpActiveCompute;
      if (grpHasCompute)
        grpActiveCompute.push_back(g.chip);
      json::Array chipList;
      chipList.push_back(std::move(chipMan));
      groupsJson.push_back(json::Object{
          {"group", g.groupIndex},
          {"chip_id", g.chip},
          {"state_gen", g.stateGen},
          {"epoch", g.epoch},
          {"active_compute_chips", std::move(grpActiveCompute)},
          {"chip", std::move(chipList)},
          {"produces", std::move(produces)},
      });
      epochsJson.push_back(g.epoch);
      continue;
    }
    if (auto launchesAttr = subSched.getAs<mlir::ArrayAttr>("launches")) {
      json::Object chipMan, chipTiming;
      std::string asmText;
      bool grpHasCompute = false;
      std::map<int64_t, StreamProduce> streamProduces;
      int64_t subStreamLim = 0;
      if (!readCheckedImageLimit(subSched, subStreamLim, /*allowZeroSentinel=*/false, "stream group schedule"))
        return false;
      if (!buildStreamManifest(*sliceMod, launchesAttr, chipMan, chipTiming, asmText,
                               /*writeTraceFile=*/false, &grpHasCompute, &streamProduces, g.inputGlobalIds,
                               subStreamLim)) {
        errs() << "tspc-sched: group " << gi << ": failed to emit stream schedule\n";
        return false;
      }
      chipMan["machine"] = json::Object{{"profile", ts::machine().profile}, {"sha256", ts::machine().sha256}};
      chipMan["vector_abi"] = json::Object{{"lanes", int64_t(ts::geometry().VL)}};
      if (gi == 0)
        firstAsm = asmText;
      json::Array produces;
      for (size_t oi = 0; oi < g.outputGlobalIds.size(); ++oi) {
        auto it = streamProduces.find(int64_t(oi));
        if (it == streamProduces.end()) {
          errs() << "tspc-sched: group " << gi << ": stream schedule missing output " << oi << "\n";
          return false;
        }
        const auto &rh = it->second.home;
        json::Array sl;
        for (int x : rh.slices)
          sl.push_back(x);
        produces.push_back(json::Object{
            {"global_value", g.outputGlobalIds[oi]},
            {"launch_ordinal", it->second.launchOrdinal},
            {"home", json::Object{{"slices", std::move(sl)}, {"addr", rh.addr}, {"dtype", ts::dtypeName(rh.dtype)}}}});
      }
      for (StringRef k : {"page_plan_s", "page_cut_s"})
        if (auto v = chipTiming.getNumber(k))
          timing[k] = timing.getNumber(k).value_or(0) + *v;
      json::Array grpActiveCompute;
      if (grpHasCompute)
        grpActiveCompute.push_back(g.chip);
      json::Array chipList;
      chipList.push_back(std::move(chipMan));
      groupsJson.push_back(json::Object{
          {"group", g.groupIndex},
          {"chip_id", g.chip},
          {"state_gen", g.stateGen},
          {"epoch", g.epoch},
          {"active_compute_chips", std::move(grpActiveCompute)},
          {"chip", std::move(chipList)},
          {"produces", std::move(produces)},
      });
      epochsJson.push_back(g.epoch);
      continue;
    }
    auto levelsAttr = subSched.getAs<mlir::DenseI64ArrayAttr>("fetch_density");
    auto reuseAttr = subSched.getAs<mlir::BoolAttr>("reuse_values");
    if (!levelsAttr || !reuseAttr) {
      errs() << "tspc-sched: group " << gi << ": missing single-image fetch_density or reuse_values\n";
      return false;
    }
    auto levels = levelsAttr.asArrayRef();

    ts::Scheduler s;
    s.res.dense.assign(levels.begin(), levels.end());
    s.reuse = reuseAttr.getValue();
    if (auto lp = subSched.getAs<mlir::StringAttr>("layout_policy"))
      s.imageBanks = (lp.getValue() == "wide_banks");
    if (!readCheckedCap(subSched, "fetch_gap", s.fetchGap, "independent group") ||
        !readCheckedCap(subSched, "sram_words", s.alloc.valueWordCap, "independent group"))
      return false;
    s.chain = chainSingle;
    s.weightBanks = weightBanks;
    if (auto ep = subSched.getAs<mlir::DenseI64ArrayAttr>("execution_plan")) {
      auto fn = sliceMod->lookupSymbol<mlir::func::FuncOp>("tile");
      ts::ImageWalk walk(*sliceMod, fn.front());
      SmallVector<ts::PlanStep> planSteps;
      for (int64_t code : ep.asArrayRef())
        planSteps.push_back(code < 0 ? ts::PlanStep{true, -(code + 1)} : ts::PlanStep{false, code});
      std::string err;
      if (!walk.placePlan(planSteps, s, err)) {
        errs() << "tspc-sched: group " << gi << ": " << err << "\n";
        return false;
      }
    } else if (!s.run(*sliceMod, "tile")) {
      errs() << "tspc-sched: group " << gi << ": " << s.error << "\n";
      return false;
    }

    json::Object chipMan = s.manifest();
    json::Object chipTiming;
    std::string asmText;
    if (!emitChip(s, "", chipMan, chipTiming, nullptr, nullptr, &asmText))
      return false;
    if (gi == 0)
      firstAsm = asmText;
    chipMan["assembly"] = std::move(asmText);
    if (auto *argsArr = chipMan.getArray("args")) {
      for (auto &rawArg : *argsArr) {
        if (auto *argObj = rawArg.getAsObject()) {
          int64_t idx = argObj->getInteger("index").value_or(0);
          (*argObj)["global_index"] = g.inputGlobalIds[size_t(idx)];
        }
      }
    }
    json::Array produces;
    for (size_t oi = 0; oi < g.outputGlobalIds.size(); ++oi) {
      const auto &rh = s.results[oi];
      json::Array sl;
      for (int x : rh.slices)
        sl.push_back(x);
      produces.push_back(json::Object{
          {"global_value", g.outputGlobalIds[oi]},
          {"home", json::Object{{"slices", std::move(sl)}, {"addr", rh.addr}, {"dtype", ts::dtypeName(rh.dtype)}}}});
    }
    for (StringRef k : {"page_plan_s", "page_cut_s"})
      if (auto v = chipTiming.getNumber(k))
        timing[k] = timing.getNumber(k).value_or(0) + *v;

    bool grpHasCompute = false;
    for (const auto &in : s.prog.insns) {
      const auto *qi = ts::queueInfo(in.queue);
      StringRef qname = qi ? StringRef(qi->name) : StringRef("");
      if (qname.starts_with("VXM") || qname.starts_with("MXM") || qname.starts_with("SXM")) {
        grpHasCompute = true;
        break;
      }
    }
    json::Array grpActiveCompute;
    if (grpHasCompute)
      grpActiveCompute.push_back(g.chip);

    json::Array chipList;
    chipList.push_back(std::move(chipMan));
    groupsJson.push_back(json::Object{
        {"group", g.groupIndex},
        {"chip_id", g.chip},
        {"state_gen", g.stateGen},
        {"epoch", g.epoch},
        {"active_compute_chips", std::move(grpActiveCompute)},
        {"chip", std::move(chipList)},
        {"produces", std::move(produces)},
    });
    epochsJson.push_back(g.epoch);
  }
  for (const auto &t : plan.transfers) {
    transfersJson.push_back(json::Object{{"global_value", t.globalValue}, {"from_group", t.fromGroup},
                                         {"to_group", t.toGroup}, {"from_chip", t.fromChip}, {"to_chip", t.toChip}});
    creditsJson.push_back(json::Object{{"from_group", t.fromGroup}, {"to_group", t.toGroup},
                                       {"from_chip", t.fromChip}, {"to_chip", t.toChip}, {"credits", 1}});
  }
  for (int64_t id : plan.finalResultIds)
    finalsJson.push_back(id);

  json::Object top{
      {"format", "opentsp.independent-groups.v1"},
      {"chips", plan.chips},
      {"groups", std::move(groupsJson)},
      {"transfers", std::move(transfersJson)},
      {"credits", std::move(creditsJson)},
      {"epochs", std::move(epochsJson)},
      {"final_result_ids", std::move(finalsJson)},
      {"vector_abi", vectorABI(module->getAttrOfType<mlir::DictionaryAttr>("tsp.layout"))},
      {"program_revision", program.revision},
      {"source_sha256", program.source.getValue().str()},
      {"machine", json::Object{{"profile", ts::machine().profile}, {"sha256", ts::machine().sha256}}},
      {"timing", std::move(timing)},
      {"state_layout", buildStateLayout(module, {}, {})},
  };
  addPrecisionContract(module, top);
  std::string bytes;
  raw_string_ostream os(bytes);
  os << json::Value(std::move(top));
  return writeFile(output, firstAsm) && writeFile(manifestPath, bytes);
}

int main(int argc, char **argv) {
  tspc::installSanitizedStderr();
  tspc::installHostMemoryRefusal();
  InitLLVM y(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "tspc L3: schedule and page an L1 function\n");
  int parsedSearchWindow = -1;
  {
    StringRef swStr(searchWindowOpt);
    if (swStr == "adaptive") {
      parsedSearchWindow = -1;
    } else if (swStr.empty() || swStr.front() == '+' ||
               swStr.getAsInteger(10, parsedSearchWindow) || parsedSearchWindow < -1) {
      errs() << "tspc-sched: invalid --search-window '" << searchWindowOpt
             << "' (expected adaptive, -1, or non-negative integer)\n";
      return 1;
    }
  }
  {
    std::string err;
    if (!ts::loadMachine(machinePath, err)) {
      errs() << "tspc-sched: " << err << "\n";
      return 1;
    }
  }
  if (ts::machine().planesPerHemisphere < 2) {
    errs() << "tspc-sched: profile " << ts::machine().profile
           << " is below supported floor (requires mxm.planes_per_hemisphere >= 2, got "
           << ts::machine().planesPerHemisphere << ")\n";
    return 1;
  }
  if (!ts::machine().supportsPlacement()) {
    errs() << "tspc-sched: profile " << ts::machine().profile
           << " is below supported floor (requires 12 compact slices or slices_per_hemisphere >= 16, got "
           << ts::machine().slicesPerHemisphere << ")\n";
    return 1;
  }
  if (weightBanks != 1 && weightBanks != 2) {
    errs() << "tspc-sched: --weight-banks must be 1 or 2 (got " << weightBanks << ")\n";
    return 1;
  }
  if (dragonfly > 0) {
    auto topo = ts::Topology::dragonfly(dragonfly, ts::machine().links);
    if (!emitTopologyPath.empty()) {
      if (!writeFile(emitTopologyPath, topo.opentspJson() + "\n"))
        return 1;
    } else {
      outs() << topo.json() << "\n";
    }
    return 0;
  }
  if (selftestLinks) {
    std::string err;
    if (!ts::LinkLedger::selfTest(err)) {
      errs() << "tspc-sched: " << err << "\n";
      return 1;
    }
    return 0;
  }
  if (costOnly && !systemMode) {
    errs() << "tspc-sched: --cost-only requires --system\n";
    return 1;
  }
  if (!costOnly && (output.empty() || manifestPath.empty())) {
    errs() << "tspc-sched: -o and --manifest are required\n";
    return 1;
  }
  using clock = std::chrono::steady_clock;
  auto t0 = clock::now();
  auto secs = [&](clock::time_point a) { return std::chrono::duration<double>(clock::now() - a).count(); };

  mlir::DialectRegistry registry;
  tspc::ir::registerProgramDialect(registry);
  registry.insert<mlir::stablehlo::StablehloDialect>();
  mlir::MLIRContext ctx(registry);
  ctx.loadDialect<mlir::func::FuncDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                  tspc::part::PartDialect, tspc::tile::TileDialect>();
  auto buf = MemoryBuffer::getFileOrSTDIN(input);
  if (!buf) {
    errs() << "tspc-sched: cannot read " << input << "\n";
    return 1;
  }
  SourceMgr sm;
  sm.AddNewSourceBuffer(std::move(*buf), SMLoc());
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(sm, &ctx);
  if (!module)
    return 1;
  if (auto digest = (*module)->getAttrOfType<mlir::StringAttr>("tsp_tile.machine_sha256");
      digest && digest.getValue() != ts::machine().sha256) {
    errs() << "tspc-sched: lowered module and scheduler machine description digest mismatch\n";
    return 1;
  }
  std::optional<tspc::ir::Program> program;
  if ((*module)->hasAttr("tsp.program")) {
    auto read = tspc::ir::Program::read(*module);
    if (mlir::failed(read) || read->level < tspc::ir::Level::Tile) {
      errs() << "tspc-sched: expected a checked physical program\n";
      return 1;
    }
    program = *read;
    if (tspc::ir::hasWindows(*module) && read->level != tspc::ir::Level::Scheduled) {
      errs() << "tspc-sched: indexed I/O requires a verified IR-4 schedule\n";
      return 1;
    }
    if (read->level == tspc::ir::Level::Scheduled) {
      auto schedAttr = (*module)->getAttrOfType<mlir::DictionaryAttr>("tsp.schedule");
      auto format = schedAttr ? schedAttr.getAs<mlir::StringAttr>("format") : mlir::StringAttr();
      const bool dispatched = format && format.getValue() == "causal_dispatch";
      if (dispatched) {
        // Program::read checked the table. Emit the schedule of the revealed branch.
        mlir::DictionaryAttr chosen;
        std::string known;
        for (auto value : schedAttr.getAs<mlir::ArrayAttr>("branches")) {
          auto branch = mlir::cast<mlir::DictionaryAttr>(value);
          StringRef name = branch.getAs<mlir::StringAttr>("name").getValue();
          known += (known.empty() ? "" : ", ") + name.str();
          if (name == branchOpt.getValue())
            chosen = mlir::cast<mlir::DictionaryAttr>(
                schedAttr.getAs<mlir::ArrayAttr>("variants")[branch.getAs<mlir::IntegerAttr>("variant").getInt()]);
        }
        if (!chosen) {
          errs() << "tspc-sched: --branch must name the revealed branch, one of: " << known << "\n";
          return 1;
        }
        (*module)->setAttr("tsp.schedule", chosen);
        schedAttr = chosen;
      } else if (branchOpt.getNumOccurrences()) {
        errs() << "tspc-sched: --branch given, but the schedule has no branches\n";
        return 1;
      }
      auto pagesAttr = schedAttr ? schedAttr.getAs<mlir::IntegerAttr>("pages") : mlir::IntegerAttr();
      if (chainSingle || systemMode || weightBanks != 1 || func != "tile" ||
          (unpaged && pagesAttr && pagesAttr.getInt() != 0)) {
        errs() << "tspc-sched: options invalidate frozen schedule\n";
        return 1;
      }
      if (tspc::ir::hasWindows(*module))
        return emitIndexed(*read, *module) ? 0 : 1;
    }
  }
  double parseS = secs(t0);

  auto t1 = clock::now();
  if (systemMode) {
    ts::System chipSys;
    ts::PlaceOptions popt;
    popt.budget = budget;
    popt.identityOrder = identityOrder;
    popt.chain = !noChain;
    popt.groups = groups;
    popt.weightBanks = weightBanks;
    popt.pipelineStages = pipelineStages;
    popt.searchWindow = parsedSearchWindow;
    popt.allowPreCutReorder = preCutReorderOpt;
    if (placeModeOpt != "balanced" && placeModeOpt != "legacy") {
      errs() << "tspc-sched: unknown --place-mode '" << placeModeOpt << "' (expected balanced or legacy)\n";
      return 1;
    }
    popt.placeMode = placeModeOpt;
    popt.maxChips = maxChips;
    if (!topologyPath.empty()) {
      ts::Topology extTopo;
      std::string err;
      if (!ts::Topology::loadFile(topologyPath, extTopo, err)) {
        errs() << "tspc-sched: " << err << "\n";
        return 1;
      }
      if (maxChips.getNumOccurrences() == 0)
        popt.maxChips = extTopo.K;
      popt.topology = std::move(extTopo);
    }
    if (!planPath.empty()) {
      tspc::part::PlanSpec ps;
      std::string err;
      if (!tspc::part::PlanSpec::loadFile(planPath, ps, err)) {
        errs() << "tspc-sched: " << err << "\n";
        return 1;
      }
      if (!ps.profile.empty() && ps.profile != ts::machine().profile) {
        errs() << "tspc-sched: plan profile '" << ps.profile << "' does not match --machine '"
               << ts::machine().profile << "'\n";
        return 1;
      }
      if (groups.getNumOccurrences() == 0)
        popt.groups = int(ps.groups);
      if (weightBanks.getNumOccurrences() == 0)
        popt.weightBanks = int(ps.weightBanks);
      if (budget.getNumOccurrences() == 0)
        popt.budget = ps.budget;
      if (identityOrder.getNumOccurrences() == 0)
        popt.identityOrder = ps.identityOrder;
      popt.plan = std::move(ps);
    }
    json::Object timing{{"parse_s", parseS}};
    json::Array chips, results, cuts, linkDispatch;
    std::vector<int> textBlocks;
    double plan = 0, cut = 0, sched = 0;
    int denseQueues = 0, rounds = 0, spreads = 0;
    // Long pipelines amortize the cost of leaving a second fetch hole
    // over their text. Avoid a whole-system retry for dense MEM queues.
    if (pipelineStages > 0 && pipelineStages <= std::min(512, popt.maxChips))
      for (int c = 0; c < pipelineStages; ++c)
        popt.dense[c].assign(ts::Slices, 1);
    std::set<std::string> emittedOts;
    bool systemSucceeded = false;
    llvm::scope_exit cleanupOtsOnFailure([&] {
      if (!systemSucceeded)
        for (const std::string &path : emittedOts)
          sys::fs::remove(path);
    });
    // Reordering for the fewest live values sends less, but it can also chain work that ran side by side. When it
    // changes the program and is not asked for by name, both orders are scheduled and the shorter schedule stays.
    bool scheduled = false;
    if (popt.allowPreCutReorder && preCutReorderOpt.getNumOccurrences() == 0) {
      auto ts0 = clock::now();
      auto cost = [](const ts::System &sys) {
        long end = 0, hops = 0;
        for (const auto &chip : sys.chips)
          end = std::max(end, long(chip->prog.last()));
        for (const auto &t : sys.transfers)
          hops += long(t.planes) * t.hops;
        return std::make_pair(end, hops);
      };
      mlir::OwningOpRef<mlir::ModuleOp> source = module->clone();
      ts::System asWritten;
      ts::PlaceOptions asWrittenOpt = popt;
      asWrittenOpt.allowPreCutReorder = false;
      bool asWrittenOk = false;
      std::thread second;
      auto runAsWritten = [&] { asWrittenOk = asWritten.run(*source, func, asWrittenOpt); };
      popt.onReordered = [&] {
        if (ts::availableThreads() > 1)
          second = std::thread([&, target = ts::currentTarget()] {
            ts::TargetScope scope(target);
            runAsWritten();
          });
      };
      scheduled = chipSys.run(*module, func, popt);
      popt.onReordered = nullptr;
      if (second.joinable())
        second.join();
      else if (chipSys.reordered)
        runAsWritten();
      if (chipSys.reordered) {
        popt.allowPreCutReorder = false;
        if (asWrittenOk && (!scheduled || cost(asWritten) <= cost(chipSys))) {
          chipSys = std::move(asWritten);
          module = std::move(source);
          scheduled = true;
        }
      }
      sched += secs(ts0);
      if (!scheduled) {
        errs() << "tspc-sched: " << chipSys.error << "\n";
        return 1;
      }
    }
#ifdef __GLIBC__
    malloc_trim(0); // the other schedule lived in its thread's arena, which paging would not use again
#endif
    // A queue whose text needs fetch slots more often than one per Resources::Hole cycles has no fetch plan: it
    // gets a hole every Hole / 2 cycles (Resources::dense) and the system is scheduled again. Every round makes a
    // hole denser, the fetch gap wider or a chip's share smaller. Each of these has a limit, so the rounds end.
    // Smaller shares need more chips. Once the machine has no more to give, the shares go back to the last ones that
    // fit and the remaining repairs work within that placement.
    // A full chip that overflows right after a chip with a cut share starts from that share, as the text is likely
    // as dense there. `stepShares` has the single step instead, for when the larger cut needs too many chips.
    bool canLighten = true, inheritShares = true;
    std::optional<std::vector<double>> fittingShares, stepShares;
    for (;; ++rounds) {
      auto ts0 = clock::now();
      if (!scheduled && !chipSys.run(*module, func, popt)) {
        if (!fittingShares) {
          errs() << "tspc-sched: " << chipSys.error << "\n";
          return 1;
        }
        sched += secs(ts0);
        if (stepShares) {
          popt.budgetScale = std::move(*stepShares);
          stepShares.reset();
          inheritShares = false;
          continue;
        }
        errs() << "tspc-sched: " << chipSys.error << "; keeping the previous shares\n";
        popt.budgetScale = std::move(*fittingShares);
        fittingShares.reset();
        canLighten = false;
        continue;
      }
      fittingShares.reset();
      stepShares.reset();
      scheduled = false;
      sched += secs(ts0);
      // the chips page independently: one thread each
      const size_t K = chipSys.chips.size();
      // The bootstrap text omits instructions fetched from SRAM. Preserve
      // the full verified dispatch stream for independent replay, replacing
      // the previous round whenever the pager requests rescheduling.
      linkDispatch.clear();
      if (!costOnly && K > 1)
        for (size_t c = 0; c < K; ++c)
          for (const auto &insn : chipSys.chips[c]->prog.insns) {
            StringRef op = StringRef(insn.text).trim();
            if (op.starts_with("send ") || op.starts_with("receive "))
              linkDispatch.push_back(json::Array{int64_t(c), int64_t(insn.cycle), op.str()});
          }
      if (!costOnly && K > 512) {
        errs() << "tspc-sched: C2C chip_id exceeds OpenTSP 9-bit limit (512 chips)"
               << "; use --cost-only or compositional per-stage compilation\n";
        return 1;
      }
      std::vector<json::Object> mans(K), timings(K);
      std::vector<char> good(K, 0);
      std::vector<int> failedQ(K, -1);
      std::vector<char> textCapacity(K, 0);
      std::vector<char> hardFail(K, 0);
      std::vector<std::string> pageError(K);
      textBlocks.assign(K, 0);
      std::vector<std::string> roundOts;
      if (!costOnly) {
        roundOts.reserve(K);
        for (size_t c = 0; c < K; ++c) {
          std::string path = output + ".chip" + std::to_string(c) + ".ots";
          emittedOts.insert(path);
          roundOts.push_back(std::move(path));
        }
      }
      ts::parallelFor(K, 16, [&](size_t c) {
        if (costOnly) {
          auto t2 = clock::now();
          ts::Pager pager(*chipSys.chips[c]);
          std::string err;
          bool ok = pager.plan(err);
          timings[c]["page_plan_s"] = secs(t2);
          if (!ok) {
            if (getenv("TSPC_PAGER_DEBUG"))
              errs() << "tspc-sched: chip " << c << ": paging queue " << pager.failedQueue << ": " << err << "\n";
            failedQ[c] = pager.failedQueue;
            textCapacity[c] = pager.textCapacityEncountered;
            pageError[c] = err;
            good[c] = 0;
            return;
          }
          textBlocks[c] = pager.blocks();
          good[c] = 1;
          return;
        }
        mans[c] = chipSys.chips[c]->manifest();
        const std::string &path = roundOts[c];
        good[c] = emitChip(*chipSys.chips[c], path, mans[c], timings[c], &failedQ[c], &textCapacity[c],
                           nullptr, &hardFail[c], &pageError[c]);
        mans[c]["ots"] = path;
        if (good[c])
          chipSys.chips[c]->res.clear();
      });
      if (llvm::is_contained(hardFail, char(1))) {
        if (!costOnly) {
          for (const std::string &path : roundOts)
            sys::fs::remove(path);
          emittedOts.clear();
        }
        return 1;
      }
      double p = 0, ct = 0;
      bool all = true, marked = false;
      // Less than a thousandth of a chip is no share worth trying: the work itself is too dense for one.
      auto lightenChip = [&](size_t c) {
        if (chipSys.hasExplicitChips || !canLighten)
          return false;
        size_t stage = c;
        for (size_t st = 0; st < chipSys.physical.size(); ++st)
          if (chipSys.physical[st] == int(c))
            stage = st;
        if (popt.budgetScale.size() <= stage)
          popt.budgetScale.resize(stage + 1, 1.0);
        if (popt.budgetScale[stage] < 1e-3)
          return false;
        if (!fittingShares)
          fittingShares = popt.budgetScale;
        double &share = popt.budgetScale[stage];
        double step = share * 0.6;
        double before = stage ? popt.budgetScale[stage - 1] : 1.0;
        bool inherit = inheritShares && share == 1.0 && before < step;
        if (inherit && !stepShares)
          stepShares = popt.budgetScale;
        share = inherit ? before : step;
        if (stepShares) {
          stepShares->resize(popt.budgetScale.size(), 1.0);
          (*stepShares)[stage] = step;
        }
        ++spreads;
        return true;
      };
      for (size_t c = 0; c < K; ++c) {
        p = std::max(p, timings[c].getNumber("page_plan_s").value_or(0));
        ct = std::max(ct, timings[c].getNumber("page_cut_s").value_or(0));
        if (good[c])
          continue;
        all = false;
        int q = failedQ[c];
        if (textCapacity[c] && lightenChip(c)) {
          marked = true;
          errs() << "tspc-sched: chip " << c << ": paging text capacity exhausted; redistributing work\n";
          continue;
        }
        auto &d = popt.dense[int(c)];
        bool bumpedFailedQ = false;
        for (auto [dq, lv] : demandLevels(*chipSys.chips[c])) { // every queue's estimated need at once
          if (dq >= (int)d.size())
            d.resize(dq + 1, 0);
          if (d[dq] < lv) {
            d[dq] = lv;
            marked = true;
            if (dq == q)
              bumpedFailedQ = true;
          }
        }
        int maxQ = ts::Resources::maxDenseFor(q);
        if (q >= 0 && !bumpedFailedQ && (q >= (int)d.size() || d[q] < maxQ)) {
          if (q >= (int)d.size())
            d.resize(q + 1, 0);
          d[q] += 1; // half the hole period again
          marked = true;
          ++denseQueues;
          errs() << "tspc-sched: chip " << c << ": queue " << q << " needs denser fetch holes; scheduling again\n";
        } else if (q >= 0 && !bumpedFailedQ && popt.fetchGap < 4096) {
          // A dense arithmetic schedule can occupy every fetch host/stream even
          // when SRAM and IQ capacity suffice. Preserve the placement and leave
          // time between operations before spending more physical chips.
          popt.fetchGap = popt.fetchGap ? std::min(4096, 2*popt.fetchGap) :
              std::min(4096, std::max(64, int(ts::machine().fetchLatency) + 2*ts::machine().fetchBlock));
          marked = true;
          errs() << "tspc-sched: paging queue " << q << ": scheduling with inter-op fetch gap "
                 << popt.fetchGap << "\n";
        } else if (q >= 0 && !bumpedFailedQ && lightenChip(c)) {
          // the densest fetch holes are not enough (a machine with small fetch blocks and little text SRAM): give
          // this chip less work and place the system again, so its text spreads over more chips
          marked = true;
          errs() << "tspc-sched: chip " << c << ": queue " << q
                 << " has no fetch plan at the densest fetch holes; placing again with less work on it\n";
        }
      }
      plan += p; // the longest chip of each round (the chips page in parallel)
      cut += ct;
      if (all) {
        if (!costOnly)
          for (size_t c = 0; c < K; ++c)
            chips.push_back(std::move(mans[c]));
        break;
      }
      if (!costOnly) {
        for (const std::string &path : roundOts)
          sys::fs::remove(path);
        emittedOts.clear();
      }
      if (!marked && preCutReorderOpt && !popt.sinkStateWrites && !chipSys.hasExplicitChips &&
          !popt.plan && popt.groups == 1 && popt.chipOverride.empty() &&
          llvm::is_contained(textCapacity, char(1))) {
        // A resident interval can prevent every smaller cut. Try again
        // with disjoint state lifetimes before declaring it infeasible.
        popt.allowPreCutReorder = true;
        popt.sinkStateWrites = true;
        popt.budgetScale.clear();
        popt.dense.clear();
        popt.fetchGap = 0;
        canLighten = inheritShares = true;
        errs() << "tspc-sched: retrying text placement with deferred independent state writes\n";
        continue;
      }
      if (!marked) {
        errs() << "tspc-sched: instruction paging cannot progress within the fixed placement/fetch resources";
        for (size_t c = 0; c < K; ++c)
          if (!good[c])
            errs() << "; chip " << c << " queue " << failedQ[c] << ": " << pageError[c];
        errs() << "\n";
        return 1;
      }
    }
    long transferred = 0, hops = 0;
    for (auto &t : chipSys.transfers)
      transferred += t.planes, hops += long(t.planes) * t.hops;
    timing["schedule_s"] = sched;
    timing["page_plan_s"] = plan;
    if (!costOnly)
      timing["page_cut_s"] = cut;
    timing["dense_queues"] = denseQueues;
    timing["spreads"] = spreads;
    timing["rounds"] = rounds + 1;
    timing["fetch_gap"] = popt.fetchGap;
    struct rusage ru {};
    int64_t peakRssKb = getrusage(RUSAGE_SELF, &ru) == 0 ? int64_t(ru.ru_maxrss) : 0;
    timing["peak_rss_kb"] = peakRssKb;
    for (auto [op, planes] : chipSys.placement.cuts)
      cuts.push_back(json::Array{json::Value(op), json::Value(planes)});
    json::Array chipEnd;
    int64_t schedEnd = 0;
    if (costOnly) {
      for (size_t c = 0; c < chipSys.chips.size(); ++c) {
        int64_t e = int64_t(chipSys.chips[c]->prog.last()) + 1;
        chipEnd.push_back(e);
        schedEnd = std::max(schedEnd, e);
      }
    } else {
      for (auto &c : chips) {
        int64_t e = c.getAsObject()->getInteger("last").value_or(0) + 1;
        chipEnd.push_back(e);
        schedEnd = std::max(schedEnd, e);
      }
    }
    int64_t totalActiveCycles = 0, maxChipPeakSramBytes = 0, totalPeakSramBytes = 0;
    std::vector<int64_t> chipPeakSram(chipSys.chips.size(), 0);
    std::vector<int64_t> chipActiveCycles(chipSys.chips.size(), 0);
    for (size_t c = 0; c < chipSys.chips.size(); ++c) {
      chipPeakSram[c] = chipSys.chips[c]->peakLiveSramBytes();
      chipActiveCycles[c] = chipSys.chips[c]->activeCycles();
      totalActiveCycles += chipActiveCycles[c];
      maxChipPeakSramBytes = std::max(maxChipPeakSramBytes, chipPeakSram[c]);
      totalPeakSramBytes += chipPeakSram[c];
    }
    double pipeUtil = double(totalActiveCycles) /
                      std::max(1.0, double(std::max<size_t>(1, chipSys.chips.size())) * double(std::max<int64_t>(1, schedEnd)));
    int64_t physByteHops = int64_t(hops) * int64_t(ts::geometry().VL);
    json::Array stageChips;
    for (int c : chipSys.physical)
      stageChips.push_back(c);

    if (!emitPlanPath.empty()) {
      tspc::part::PlanSpec outPlan;
      if (popt.plan) {
        outPlan = *popt.plan;
      } else {
        bool found = false;
        std::string err;
        if (!tspc::part::PlanSpec::extractFromModule(*module, outPlan, found, err)) {
          errs() << "tspc-sched: " << err << "\n";
          return 1;
        }
        if (!found)
          outPlan = tspc::part::PlanSpec::identity(ts::machine().profile);
      }
      outPlan.profile = ts::machine().profile;
      outPlan.groups = popt.groups;
      outPlan.weightBanks = popt.weightBanks;
      outPlan.budget = popt.budget;
      outPlan.identityOrder = popt.identityOrder;
      outPlan.chips = int64_t(chipSys.chips.size());
      outPlan.scheduleEnd = schedEnd;
      outPlan.stageChips.assign(chipSys.physical.begin(), chipSys.physical.end());
      outPlan.cuts.clear();
      for (auto [op, planes] : chipSys.placement.cuts)
        outPlan.cuts.push_back({op, planes});
      std::string pjs;
      raw_string_ostream pos(pjs);
      pos << json::Value(outPlan.toJSON()) << "\n";
      if (!writeFile(emitPlanPath, pjs))
        return 1;
    }

    if (!emitLayoutPath.empty()) {
      std::vector<const ts::Scheduler *> sPtrs;
      std::vector<int> cIds;
      for (size_t c = 0; c < chipSys.chips.size(); ++c) {
        sPtrs.push_back(chipSys.chips[c].get());
        cIds.push_back(int(c));
      }
      json::Object sl = buildStateLayout(*module, sPtrs, cIds);
      std::string ljs;
      raw_string_ostream los(ljs);
      los << json::Value(std::move(sl)) << "\n";
      if (!writeFile(emitLayoutPath, ljs))
        return 1;
    }

    if (!emitTopologyPath.empty()) {
      if (!writeFile(emitTopologyPath, chipSys.topology.opentspJson() + "\n"))
        return 1;
    }

    if (costOnly) {
      json::Array perChip;
      const int numWGroups = 2 * std::max(1, ts::geometry().PresentPerHemi / 16);
      const int bank0SpillLim = ts::geometry().ValueBase - std::max(64, ts::geometry().SliceWords / 32);
      const int64_t textCapBlocks =
          int64_t(2) * ts::geometry().PresentPerHemi * ((ts::geometry().SliceWords - ts::geometry().TextBase) / 2);
      for (size_t c = 0; c < chipSys.chips.size(); ++c) {
        const auto &sc = *chipSys.chips[c];
        std::array<int, ts::Slices> wB0{}, wB1{}, sB0{}, sB1{};
        int64_t wBlocks = 0;
        int64_t wSliceWordsSum = 0;
        for (const auto &p : sc.prog.preload) {
          if (p.kind == ts::PreKind::Block) {
            ++wBlocks;
            int rowsPerLw = (p.blockDtype == ts::DType::E4M3) ? 16 : 8;
            int lws = (p.rows + rowsPerLw - 1) / rowsPerLw;
            int bank = p.base < ts::geometry().ValueBase ? 0 : 1;
            wSliceWordsSum += int64_t(lws) * int64_t(p.group.size());
            for (int sl : p.group) {
              if (bank == 0)
                wB0[sl] += lws;
              else
                wB1[sl] += lws;
            }
          }
        }
        for (const auto &P : sc.pools) {
          for (const auto &[ch, pv] : P.v) {
            (void)ch;
            for (int sl : pv.pair)
              sB1[sl] += P.rows + 1;
            sB1[sc.runtime[pv.map].home.slices[0]] += 1;
          }
          for (const auto &[ch, pk] : P.k) {
            (void)ch;
            int kw = 1;
            for (const auto &[b0, base] : pk.bases) {
              (void)base;
              kw += (std::min(ts::geometry().BlockRows, P.rows - b0) + 7) / 8;
            }
            for (int sl : pk.group)
              sB0[sl] += kw;
            for (int map : pk.maps)
              sB1[sc.runtime[map].home.slices[0]] += 1;
          }
        }
        for (const auto &sp : sc.spools) {
          int per = sp.rows / std::max(1, sp.nq);
          int bank = (!sp.bases.empty() && sp.bases[0] < ts::geometry().ValueBase) ? 0 : 1;
          for (const auto &q : sp.quads)
            for (int sl : q) {
              if (bank == 0)
                sB0[sl] += per;
              else
                sB1[sl] += per;
            }
        }
        int b0Max = 0, b1Max = 0;
        int wB0Max = 0, wB1Max = 0, sB0Max = 0, sB1Max = 0, otherB0Max = 0, transB1Max = 0;
        for (int sl = 0; sl < ts::Slices; ++sl) {
          if (!ts::machine().present(sl))
            continue;
          int u0 = sc.alloc.next(sl, 0);
          int u1 = std::max(0, sc.alloc.next(sl, 1) - ts::geometry().ValueBase);
          b0Max = std::max(b0Max, u0);
          b1Max = std::max(b1Max, u1);
          wB0Max = std::max(wB0Max, wB0[sl]);
          wB1Max = std::max(wB1Max, wB1[sl]);
          sB0Max = std::max(sB0Max, sB0[sl]);
          sB1Max = std::max(sB1Max, sB1[sl]);
          otherB0Max = std::max(otherB0Max, std::max(0, u0 - wB0[sl] - sB0[sl]));
          transB1Max = std::max(transB1Max, std::max(0, u1 - wB1[sl] - sB1[sl]));
        }
        perChip.push_back(json::Object{
            {"chip", int64_t(c)},
            {"last", int64_t(sc.prog.last())},
            {"instructions", int64_t(sc.prog.insns.size())},
            {"text_blocks", int64_t(textBlocks[c])},
            {"text_cap_blocks", textCapBlocks},
            {"bank0_max_words", int64_t(b0Max)},
            {"bank0_cap_words", int64_t(ts::geometry().ValueBase)},
            {"bank0_spill_lim", int64_t(bank0SpillLim)},
            {"bank1_max_words", int64_t(b1Max)},
            {"bank1_cap_words", int64_t(ts::geometry().TextBase - ts::geometry().ValueBase)},
            {"slice_words", int64_t(ts::geometry().SliceWords)},
            {"weight_b0_words", int64_t(wB0Max)},
            {"weight_b1_words", int64_t(wB1Max)},
            {"weight_words", int64_t((wSliceWordsSum + numWGroups * 16 - 1) / (numWGroups * 16))},
            {"weight_slice_words_sum", wSliceWordsSum},
            {"weight_groups", int64_t(numWGroups)},
            {"state_b0_words", int64_t(sB0Max)},
            {"state_b1_words", int64_t(sB1Max)},
            {"other_b0_words", int64_t(otherB0Max)},
            {"transient_b1_words", int64_t(transB1Max)},
            {"weight_blocks", wBlocks},
            {"state_pools", int64_t(sc.pools.size() + sc.spools.size())},
            {"active_cycles", chipActiveCycles[c]},
            {"peak_live_sram_bytes", chipPeakSram[c]}});
      }
      timing["total_s"] = secs(t0);
      json::Object top{{"cost_only", true},
                       {"chips", int64_t(chipSys.chips.size())},
                       {"schedule_end", schedEnd},
                       {"chip_end", std::move(chipEnd)},
                       {"pipeline_utilization", pipeUtil},
                       {"physical_byte_hops", physByteHops},
                       {"max_chip_peak_live_sram_bytes", maxChipPeakSramBytes},
                       {"total_peak_live_sram_bytes", totalPeakSramBytes},
                       {"search_window", int64_t(popt.searchWindow)},
                       {"place_mode", popt.placeMode},
                       {"transfers", int64_t(chipSys.transfers.size())},
                       {"transferred_planes", transferred},
                       {"plane_hops", hops},
                       {"placement_attempts", chipSys.attempts},
                       {"stage_chips", std::move(stageChips)},
                       {"cuts", std::move(cuts)},
                       {"per_chip", std::move(perChip)},
                       {"timing", std::move(timing)},
                       {"machine", json::Object{{"profile", ts::machine().profile}, {"path", ts::machine().path}}}};
      std::string js;
      raw_string_ostream os(js);
      os << json::Value(std::move(top)) << "\n";
      if (!manifestPath.empty()) {
        if (!writeFile(manifestPath, js))
          return 1;
        systemSucceeded = true;
        return 0;
      }
      outs() << js;
      systemSucceeded = true;
      return 0;
    }

    for (auto &[c, h] : chipSys.results) {
      json::Array sl;
      for (int x : h.slices)
        sl.push_back(x);
      json::Object home{{"slices", std::move(sl)}, {"addr", h.addr}, {"dtype", ts::dtypeName(h.dtype)}};
      results.push_back(json::Object{{"chip", c}, {"home", std::move(home)}});
    }
    timing["total_s"] = secs(t0);
    // The timing table: the program is static (every receive waits for link_latency_max), so one run takes the
    // same cycles every time. schedule_end: one more than the last cycle any chip's schedule dispatches (the result
    // writes); the runtime adds the ISS-measured run_cycles at build time (tspc.timing.calibrate).
    json::Object table{{"schedule_end", schedEnd}, {"chip_end", std::move(chipEnd)}, {"groups", int64_t(popt.groups)},
                       {"profile", ts::machine().profile}};
    json::Value topo(nullptr);
    if (auto parsed = json::parse(chipSys.topology.json()))
      topo = std::move(*parsed);
    else
      consumeError(parsed.takeError());
    std::vector<const ts::Scheduler *> sPtrs;
    std::vector<int> cIds;
    for (size_t c = 0; c < chipSys.chips.size(); ++c) {
      sPtrs.push_back(chipSys.chips[c].get());
      cIds.push_back(int(c));
    }
    json::Object stateLayout = buildStateLayout(*module, sPtrs, cIds);
    json::Object top{{"chips", int64_t(chipSys.chips.size())}, {"chip", std::move(chips)}, {"results", std::move(results)},
                     {"cuts", std::move(cuts)}, {"transfers", int64_t(chipSys.transfers.size())},
                     {"transferred_planes", transferred}, {"plane_hops", hops},
                     {"physical_byte_hops", physByteHops}, {"pipeline_utilization", pipeUtil},
                     {"max_chip_peak_live_sram_bytes", maxChipPeakSramBytes},
                     {"total_peak_live_sram_bytes", totalPeakSramBytes},
                     {"search_window", int64_t(popt.searchWindow)}, {"place_mode", popt.placeMode},
                     {"placement_attempts", chipSys.attempts},
                     {"stage_chips", std::move(stageChips)}, {"topology", std::move(topo)},
                     {"timing", std::move(timing)}, {"timing_table", std::move(table)},
                     {"state_layout", std::move(stateLayout)},
                     {"machine", json::Object{{"profile", ts::machine().profile}, {"path", ts::machine().path},
                                              {"sha256", ts::machine().sha256}}}};
    addPrecisionContract(*module, top);
    addCollectiveParticipation(chipSys, top);
    if (!linkDispatch.empty())
      top["link_dispatch"] = std::move(linkDispatch);
    auto entry = module->lookupSymbol<mlir::func::FuncOp>(func.getValue());
    if (auto listing = entry->getAttrOfType<mlir::ArrayAttr>("tsp_tile.args")) {
      json::Array args;
      for (auto desc : listing) {
        json::Array fields;
        for (auto field : mlir::cast<mlir::ArrayAttr>(desc))
          fields.push_back(mlir::cast<mlir::StringAttr>(field).getValue().str());
        args.push_back(std::move(fields));
      }
      top["arg_listing"] = std::move(args);
    }
    std::string js;
    raw_string_ostream os(js);
    os << json::Value(std::move(top));
    if (!writeFile(manifestPath, js))
      return 1;
    systemSucceeded = true;
    return 0;
  }
  ts::Scheduler s;
  s.reuse = chainSingle;
  mlir::DenseI64ArrayAttr execPlan;
  bool chainRecord = false;
  if (program && program->level == tspc::ir::Level::Scheduled) {
    auto schedule = (*module)->getAttrOfType<mlir::DictionaryAttr>("tsp.schedule");
    if (auto fmt = schedule.getAs<mlir::StringAttr>("format")) {
      if (fmt.getValue() == "system") {
        double dummy = 0;
        return emitScheduledSystem(*module, *program, schedule, parseS, dummy) ? 0 : 1;
      }
      if (fmt.getValue() == "independent_groups")
        return emitScheduledIndependentGroups(*module, *program, schedule) ? 0 : 1;
    }
    if (auto images = schedule.getAs<mlir::ArrayAttr>("images"))
      return emitImages(*module, *program, schedule, images) ? 0 : 1;
    if (auto launches = schedule.getAs<mlir::ArrayAttr>("launches"))
      return emitStream(*module, *program, schedule, launches) ? 0 : 1;
    auto levels = schedule.getAs<mlir::DenseI64ArrayAttr>("fetch_density").asArrayRef();
    s.res.dense.assign(levels.begin(), levels.end());
    s.reuse = schedule.getAs<mlir::BoolAttr>("reuse_values").getValue();
    if (auto lp = schedule.getAs<mlir::StringAttr>("layout_policy"))
      s.imageBanks = (lp.getValue() == "wide_banks");
    if (!readCheckedCap(schedule, "fetch_gap", s.fetchGap, "single schedule") ||
        !readCheckedCap(schedule, "sram_words", s.alloc.valueWordCap, "single schedule"))
      return 1;
    execPlan = schedule.getAs<mlir::DenseI64ArrayAttr>("execution_plan");
    chainRecord = bool(schedule.get("chain"));
  }
  s.chain = chainSingle || chainRecord;
  s.weightBanks = weightBanks;
  s.trace = !tracePath.empty();
  if (!(program && program->level == tspc::ir::Level::Scheduled) && imageLimitOpt > 0)
    return emitPartitionedL1(*module, program, func, imageLimitOpt) ? 0 : 1;
  if (execPlan) {
    ts::ImageWalk walk(*module, program->entry.front());
    SmallVector<ts::PlanStep> planSteps;
    planSteps.reserve(execPlan.size());
    for (int64_t code : execPlan.asArrayRef()) {
      if (code < 0)
        planSteps.push_back({true, -(code + 1)});
      else
        planSteps.push_back({false, code});
    }
    std::string err;
    if (!walk.placePlan(planSteps, s, err)) {
      errs() << "tspc-sched: " << err << "\n";
      return 1;
    }
  } else if (!s.run(*module, func)) {
    errs() << "tspc-sched: " << s.error << "\n";
    return 1;
  }
  if (s.trace) {
    std::string t;
    for (const auto &r : s.traceRecs)
      t += "[\"" + r.name + "\"," + std::to_string(r.ready) + "," + std::to_string(r.done) + "," + std::to_string(r.arg) + "]\n";
    writeFile(tracePath, t);
  }
  double schedS = secs(t1);
  json::Object man = s.manifest();
  if (program) {
    man["vector_abi"] = vectorABI((*module)->getAttrOfType<mlir::DictionaryAttr>("tsp.layout"));
    man["program_revision"] = program->revision;
    man["source_sha256"] = program->source.getValue().str();
  }
  const ts::Scheduler *singlePtr = &s;
  int singleId = 0;
  json::Object stateLayout = buildStateLayout(*module, {singlePtr}, {singleId});
  if (!emitLayoutPath.empty()) {
    std::string ljs;
    raw_string_ostream los(ljs);
    los << json::Value(json::Object(stateLayout)) << "\n";
    if (!writeFile(emitLayoutPath, ljs))
      return 1;
  }
  man["state_layout"] = std::move(stateLayout);
  addPrecisionContract(*module, man);
  json::Object timing{{"parse_s", parseS}, {"schedule_s", schedS}};

  if (!emitChip(s, output, man, timing)) {
    sys::fs::remove(output);
    return 1;
  }
  timing["total_s"] = secs(t0);
  man["timing"] = std::move(timing);
  std::string js;
  raw_string_ostream os(js);
  os << json::Value(std::move(man));
  if (!writeFile(manifestPath, js)) {
    sys::fs::remove(output);
    return 1;
  }
  return 0;
}
