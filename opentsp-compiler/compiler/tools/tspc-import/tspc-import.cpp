#include "tspc/Source/Collective.h"
#include "tspc/Source/Torch.h"
#include "tspc/Source/Stable.h"
#include "tspc/Source/Import.h"
#include "tspc/IR/Program.h"
#include "tspc/IR/Structured.h"
#include "tspc/Source/Schema.h"
#include "tspc/Support/ToolHygiene.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

static cl::opt<std::string> inventory("onnx-schemas", cl::desc("ONNX declaration history or default-domain opset"));

static cl::opt<bool> structuredInventory("structured-inventory", cl::desc("Dialect and overload traversal decisions"));
static cl::opt<bool> sourceInventory("source-inventory", cl::desc("Declared source schemas and extensions"));
static cl::opt<bool> torchSchemas("torch-schemas", cl::desc("Pinned PyTorch dispatcher declarations"));
static cl::opt<bool> stableSchemas("stablehlo-schemas", cl::desc("Registered StableHLO operations and composites"));
static cl::opt<bool> materializeExternal("materialize-external",
                                         cl::desc("Materialize small or index-gathered external ONNX initializers during import"),
                                         cl::init(false));
static cl::opt<std::string> defaultsManifest("defaults-manifest",
                                             cl::desc("Write typed JSON manifest of entry input defaults from verified IR-0"));
static cl::opt<bool> expandEstimators("expand-estimators",
                                      cl::desc("Express ai.onnx.ml estimators through general ONNX operators"));
static cl::opt<bool> constantBuffers("constant-buffers",
                                     cl::desc("Take PyTorch buffers that nothing updates as weights, not as state"));
static cl::opt<std::string> uniqueDimOrder(
    "unique-dim-order",
    cl::desc("Row ordering policy for torch.unique(dim=...): pytorch_cpu or legacy_rank"),
    cl::init("pytorch_cpu"));
static cl::list<std::string> extents("extent", cl::ZeroOrMore,
                                     cl::desc("Bound of runtime input axes, as <min>:<max>:<input>.<axis>,...:<symbol>"));
static cl::list<std::string> state("state", cl::ZeroOrMore,
                                   cl::desc("Input that stays on the device and the output that replaces it, as <input>:<output>"));
static cl::opt<std::string> shapes("shapes",
                                   cl::desc("Static shapes of the StableHLO arguments, each with a final semicolon: 2x3;4;-; keeps the third"));
static cl::opt<std::string> entry("entry", cl::desc("Public source function"));
static cl::opt<std::string> formatName("format", cl::desc("Source format"));
static cl::opt<std::string> input(cl::Positional, cl::desc("<source file>"), cl::init("-"));

/// Record the caller's bounds as shape constraints. The IR verifier checks each axis.
static bool addExtents(mlir::ModuleOp module) {
  if (extents.empty())
    return true;
  mlir::Builder b(module.getContext());
  llvm::SmallVector<mlir::Attribute> records;
  llvm::SmallVector<std::pair<int64_t, int64_t>> boundAxes;
  llvm::SmallVector<StringRef> boundSymbols;
  for (StringRef text : extents) {
    auto [lo, rest] = text.split(':');
    auto [hi, tail] = rest.split(':');
    auto [axes, symbol] = tail.split(':');
    int64_t first, last;
    if (lo.getAsInteger(10, first) || hi.getAsInteger(10, last) || first < 0 || last < first || symbol.empty())
      return false;
    llvm::SmallVector<mlir::Attribute> members;
    llvm::SmallVector<StringRef> positions;
    axes.split(positions, ',');
    for (StringRef axis : positions) {
      auto [input, index] = axis.split('.');
      int64_t i, d;
      if (input.getAsInteger(10, i) || index.getAsInteger(10, d) || i < 0 || d < 0)
        return false;
      boundAxes.emplace_back(i, d);
      members.push_back(b.getDenseI64ArrayAttr({i, d}));
    }
    boundSymbols.push_back(symbol);
    records.push_back(b.getDictionaryAttr(
        {b.getNamedAttr("symbol", b.getStringAttr(symbol)), b.getNamedAttr("min", b.getI64IntegerAttr(first)),
         b.getNamedAttr("max", b.getI64IntegerAttr(last)), b.getNamedAttr("multiple", b.getI64IntegerAttr(1)),
         b.getNamedAttr("axes", b.getArrayAttr(members))}));
  }
  if (auto existing = module->getAttrOfType<mlir::ArrayAttr>("tsp.constraints")) {
    for (mlir::Attribute item : existing) {
      auto dict = mlir::dyn_cast<mlir::DictionaryAttr>(item);
      if (!dict)
        continue;
      auto sym = dict.getAs<mlir::StringAttr>("symbol");
      auto axes = dict.getAs<mlir::ArrayAttr>("axes");
      if (!sym || !axes || llvm::is_contained(boundSymbols, sym.getValue()))
        continue;
      bool overlaps = false;
      for (mlir::Attribute member : axes) {
        auto pair = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(member);
        if (pair && pair.size() == 2 &&
            llvm::is_contained(boundAxes, std::pair<int64_t, int64_t>{pair[0], pair[1]})) {
          overlaps = true;
          break;
        }
      }
      if (!overlaps)
        records.push_back(item);
    }
  }
  if (!records.empty())
    module->setAttr("tsp.constraints", b.getArrayAttr(records));
  return true;
}

/// Bind state inputs to the outputs that replace them, as a PyTorch export does for a changed input.
static bool addState(mlir::ModuleOp module) {
  if (state.empty())
    return true;
  auto program = module->getAttrOfType<mlir::DictionaryAttr>("tsp.program");
  auto symbol = program ? program.getAs<mlir::FlatSymbolRefAttr>("entry") : mlir::FlatSymbolRefAttr();
  auto fn = symbol ? module.lookupSymbol<mlir::func::FuncOp>(symbol.getAttr()) : mlir::func::FuncOp();
  auto signature = fn ? fn->getAttrOfType<mlir::DictionaryAttr>("tsp.signature") : mlir::DictionaryAttr();
  if (!signature || fn->hasAttr("tsp_source.outputs"))
    return false;
  mlir::Builder b(module.getContext());
  auto ports = [&](StringRef key) { return llvm::SmallVector<mlir::Attribute>(signature.getAs<mlir::ArrayAttr>(key).getValue()); };
  auto inputs = ports("inputs"), outputs = ports("outputs");
  auto kind = [&](StringRef text) { return b.getNamedAttr("kind", b.getStringAttr(text)); };
  llvm::SmallVector<mlir::Attribute> records(outputs.size(), b.getDictionaryAttr({kind("user_output")}));
  auto bind = [&](mlir::Attribute &item) {
    mlir::NamedAttrList port(mlir::cast<mlir::DictionaryAttr>(item));
    bool fresh = port.get("role") == b.getStringAttr("data");
    port.set("role", b.getStringAttr("state"));
    item = port.getDictionary(b.getContext());
    return fresh;
  };
  for (StringRef text : state) {
    auto [from, to] = text.split(':');
    size_t source, target;
    if (from.getAsInteger(10, source) || to.getAsInteger(10, target) || source >= inputs.size() ||
        target >= outputs.size() || !bind(inputs[source]) || !bind(outputs[target]))
      return false;
    mlir::NamedAttrList port(mlir::cast<mlir::DictionaryAttr>(inputs[source]));
    if (!port.get("name")) // StableHLO arguments have positions only
      port.set("name", b.getStringAttr("input_" + llvm::Twine(source)));
    inputs[source] = port.getDictionary(b.getContext());
    auto name = port.get("name");
    records[target] = b.getDictionaryAttr({kind("user_input_mutation"), b.getNamedAttr("user_input_name", name)});
  }
  mlir::NamedAttrList updated(signature);
  updated.set("inputs", b.getArrayAttr(inputs));
  updated.set("outputs", b.getArrayAttr(outputs));
  fn->setAttr("tsp.signature", updated.getDictionary(b.getContext()));
  fn->setAttr("tsp_source.outputs", b.getArrayAttr(records));
  return true;
}

static bool parseShapes(llvm::SmallVector<std::optional<llvm::SmallVector<int64_t>>> &result) {
  llvm::SmallVector<StringRef> items;
  StringRef(shapes).split(items, ';');
  items.pop_back(); // each shape ends with a separator, so that a scalar has a spelling
  for (StringRef item : items) {
    auto &shape = result.emplace_back();
    if (item == "-")
      continue;
    shape.emplace();
    llvm::SmallVector<StringRef> dims;
    item.split(dims, 'x', -1, /*KeepEmpty=*/false);
    for (StringRef dim : dims)
      if (dim.getAsInteger(10, shape->emplace_back()))
        return false;
  }
  return true;
}

int main(int argc, char **argv) {
  tspc::installSanitizedStderr();
  tspc::installHostMemoryRefusal();
  InitLLVM init(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "OpenTSP semantic importer\n");
  if (torchSchemas) {
    outs() << tspc::source::torchSchemas() << "\n";
    return 0;
  }
  if (!inventory.empty()) {
    std::optional<int> opset;
    if (inventory != "history") {
      int v;
      if (StringRef(inventory).getAsInteger(10, v) || v <= 0 || v > 28) {
        errs() << "expected history or an ONNX opset in the pinned range [1, 28]\n";
        return 1;
      }
      opset = v;
    }
    outs() << json::Value(tspc::source::schemas(opset)) << "\n";
    return 0;
  }
  if (formatName == "onnx" || formatName == "stablehlo" || formatName == "export" || stableSchemas || sourceInventory || structuredInventory) {
    mlir::DialectRegistry registry;
    tspc::ir::registerProgramDialect(registry);
    mlir::MLIRContext context(registry);
    if (structuredInventory) {
      using namespace tspc::source;
      auto decision = [](StringRef name) -> json::Value {
        return name.empty() ? json::Value(nullptr) : json::Value(name.str());
      };
      auto accountingEntry = [](const tspc::ir::InventoryAccounting &acc) -> json::Value {
        return json::Object{{"status", acc.status.str()},
                            {"category", acc.category.str()},
                            {"reason", acc.reason}};
      };
      json::Object hlo, exports, hloAcc, exportAcc;
      json::Array defined;
      auto stable = stablehloSchemas(context);
      for (const auto &item : *stable.getArray("operations")) {
        auto op = *item.getAsString();
        hlo[op] = decision(op == "stablehlo.composite" ? StringRef("versioned-composite")
                                                      : tspc::ir::structuredStrategy(op));
        hloAcc[op] = accountingEntry(tspc::ir::structuredAccounting(op));
      }
      for (const auto &it : *tspc::source::torchSchemas().getAsObject()->getObject("operators")) {
        exports[it.first] = decision(tspc::ir::exportDomain(it.first));
        exportAcc[it.first] = accountingEntry(tspc::ir::exportAccounting(it.first));
        if (definesTorch(it.first))
          defined.push_back(StringRef(it.first).str());
      }
      for (const auto &it : exportPrimitives()) {
        exports[it.first] = decision(tspc::ir::exportDomain(it.first));
        exportAcc[it.first] = accountingEntry(tspc::ir::exportAccounting(it.first));
      }
      outs() << json::Value(json::Object{
                    {"stablehlo", std::move(hlo)},
                    {"export", std::move(exports)},
                    {"defined", std::move(defined)},
                    {"accounting", json::Object{{"stablehlo", std::move(hloAcc)},
                                                {"export", std::move(exportAcc)}}}})
             << "\n";
      return 0;
    }
    if (sourceInventory) {
      using namespace tspc::source;
      json::Object records{{"onnx", schemas(std::nullopt)}, {"stablehlo", stablehloSchemas(context)},
                           {"torch", tspc::source::torchSchemas()}, {"collectives", json::Object(collectiveSchemas())},
                           {"export_primitives", json::Object(exportPrimitives())}, {"extensions", onnxExtensions()}};
      outs() << json::Value(std::move(records)) << "\n";
      return 0;
    }
    if (stableSchemas) {
      outs() << json::Value(tspc::source::stablehloSchemas(context)) << "\n";
      return 0;
    }
    llvm::SmallVector<std::optional<llvm::SmallVector<int64_t>>> fixed;
    if (!parseShapes(fixed)) {
      errs() << "invalid input shapes\n";
      return 1;
    }
    tspc::source::UniqueDimOrder order = tspc::source::UniqueDimOrder::PyTorchCpu;
    if (uniqueDimOrder == "pytorch_cpu") {
      order = tspc::source::UniqueDimOrder::PyTorchCpu;
    } else if (uniqueDimOrder == "legacy_rank") {
      order = tspc::source::UniqueDimOrder::LegacyRank;
    } else {
      errs() << "invalid --unique-dim-order (expected pytorch_cpu or legacy_rank)\n";
      return 1;
    }
    auto module = formatName == "export" ? tspc::source::importExport(context, input, constantBuffers, order)
                 : formatName == "stablehlo" ? tspc::source::importStablehlo(context, input, entry, fixed)
                                              : tspc::source::importOnnx(context, input, materializeExternal, expandEstimators);
    if (!module)
      return 1;
    if (!addExtents(*module) || mlir::failed(mlir::verify(*module))) {
      errs() << "invalid input extent bounds\n";
      return 1;
    }
    if (!addState(*module) || mlir::failed(mlir::verify(*module))) {
      errs() << "invalid state binding\n";
      return 1;
    }
    if (!defaultsManifest.empty() && formatName == "onnx") {
      if (mlir::failed(tspc::source::exportDefaultsManifest(*module, input, defaultsManifest)))
        return 1;
    }
    module->print(outs());
    outs() << "\n";
    return 0;
  }
  errs() << "missing input or schema query\n";
  return 1;
}
