#include "tspc/IR/Legalization.h"
#include "tspc/IR/Semantics.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/Storage.h"
#include "tspc/IR/Physical.h"
#include "tspc/IR/Distribution.h"
#include "tspc/IR/Facts.h"
#include "tspc/IR/Structured.h"
#include "tspc/IR/Graph.h"
#include "tspc/IR/Program.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OperationSupport.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include <optional>

using namespace mlir;

namespace tspc::ir {
namespace {

std::optional<int64_t> integer(DictionaryAttr dict, StringRef key) {
  auto attr = dict.getAs<IntegerAttr>(key);
  if (!attr || !attr.getType().isSignlessInteger(64))
    return std::nullopt;
  return attr.getInt();
}

bool validDigest(StringAttr value) {
  return value && value.size() == 64 && llvm::all_of(value.getValue(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

} // namespace

FailureOr<Program> Program::read(ModuleOp module) {
  auto desc = module->getAttrOfType<DictionaryAttr>("tsp.program");
  if (!desc || integer(desc, "version") != 1)
    return module.emitError("unsupported program version");
  auto level = integer(desc, "level");
  if (!level || *level < 0 || *level > int64_t(Level::Scheduled))
    return module.emitError("invalid program level");
  auto revision = integer(desc, "revision");
  if (!revision || *revision < 0)
    return module.emitError("invalid program revision");
  auto source = desc.getAs<StringAttr>("source");
  if (!validDigest(source))
    return module.emitError("invalid source digest");
  auto name = desc.getAs<FlatSymbolRefAttr>("entry");
  auto fn = name ? module.lookupSymbol<func::FuncOp>(name.getValue()) : func::FuncOp();
  if (!fn || fn.isExternal() || fn.isPrivate())
    return module.emitError("undefined program entry or missing public definition");
  if (desc.size() != 5)
    return module.emitError("unknown field in tsp.program");
  if (!fn->hasAttr("tsp.signature"))
    return module.emitError("public entry requires tsp.signature");
  return Program{fn, Level(*level), *revision, source};
}

namespace {

LogicalResult checkStructuredOps(ModuleOp module) {
  auto res = module.walk<WalkOrder::PostOrder>([&](Operation *op) {
    if (op->getName().getDialectNamespace() != "tsp_struct")
      return WalkResult::advance();
    if (auto info = op->getRegisteredInfo()) {
      if (failed(info->verifyInvariants(op)) || failed(info->verifyRegionInvariants(op)))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return res.wasInterrupted() ? failure() : success();
}

LogicalResult verifyProgram(ModuleOp module) {
  auto program = Program::read(module);
  if (failed(program))
    return failure();
  auto level = program->level;
  if (module->hasAttr("tsp.lowering") && level != Level::Structured && level != Level::Distributed)
    return module.emitError("unexpected structured lowering witness");
  if (module->hasAttr("tsp.semantics") && level != Level::Semantic)
    return module.emitError("semantic facts require IR-0");
  if (level == Level::Semantic && failed(source::verifySourceScopes(module)))
    return failure();
  if (failed(source::verifyStorage(module)))
    return failure();
  if ((module->hasAttr("tsp.transform") || module->hasAttr("tsp.opt_parent")) && level != Level::Structured &&
      level != Level::Distributed)
    return module.emitError("unexpected transformation map");
  if (module->hasAttr("tsp.opt_stats") && level < Level::Structured)
    return module.emitError("optimization stats require structured or later IR");
  if (level < Level::Scheduled && module->hasAttr("tsp.schedule"))
    return module.emitError("premature instruction schedule");
  if (level < Level::Distributed && module->hasAttr("tsp.distribution"))
    return module.emitError("premature rank plan");
  if (level == Level::Distributed && !module->hasAttr("tsp.distribution"))
    return module.emitError("IR-2 requires a distributed plan");
  if (level >= Level::Tile)
    return verifyPhysical(module, *program);
  if (module->hasAttr("tsp.layout") || module->hasAttr("tsp.parent"))
    return module.emitError("premature physical attributes");

  auto result = module.walk([&](Operation *op) {
    // A legacy lowering annotation must not override a logical plan or a
    // caller's sharding constraints. Physical commitments start at IR-3.
    for (auto attr : op->getAttrs()) {
      StringRef key = attr.getName().getValue();
      if (key.starts_with("tsp_tile.") || key == "tsp_part.stage") {
        op->emitOpError("premature physical binding ") << key;
        return WalkResult::interrupt();
      }
    }
    if (op == module.getOperation())
      return WalkResult::advance();
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto sym = call->getAttrOfType<FlatSymbolRefAttr>("callee");
      auto callee = sym ? module.lookupSymbol<func::FuncOp>(sym.getValue()) : func::FuncOp();
      if (!callee || callee.isExternal()) {
        call.emitOpError("unresolved semantic call");
        return WalkResult::interrupt();
      }
    }
    if (isa<func::CallIndirectOp>(op)) {
      op->emitOpError("unresolved semantic call requires a checked callee set");
      return WalkResult::interrupt();
    }
    auto name = op->getName();
    StringRef dialect = name.getDialectNamespace();
    // Source meaning cannot depend on a physical operation. Only explicit
    // semantic registrations may introduce calls outside the known dialects.
    if (name.isRegistered() && name.getStringRef() != "stablehlo.custom_call" &&
        ((level == Level::Semantic && dialect == "tsp_source") ||
         (level >= Level::Structured && dialect == "tsp_struct") || dialect == "stablehlo" || dialect == "func" || dialect == "arith" ||
         dialect == "tensor" || dialect == "math" || dialect == "scf" || dialect == "cf")) {
      if (op->getParentOp() == module.getOperation() && !isa<func::FuncOp>(op)) {
        op->emitOpError("unindexed module operation");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    op->emitOpError() << "illegal in IR-" << int64_t(level);
    return WalkResult::interrupt();
  });
  if (result.wasInterrupted())
    return failure();
  if (level >= Level::Structured && !module->hasAttr("tsp.graph"))
    return module.emitError("IR-1 requires a checked graph");
  auto index = GraphIndex::build(module);
  if (failed(index) || failed(verifyFacts(module, *index, *program)))
    return failure();
  if (level == Level::Semantic) {
    if (module->hasAttr("tsp.semantics") && failed(verifySemantics(module, *index, *program)))
      return failure();
    if (module->hasAttr("tsp.rules"))
      return module.emitError("premature structured rules on IR-0");
    return success();
  }
  if (failed(checkStructuredOps(module)) || failed(verifyLegalization(module, *index)) ||
      failed(verifyStructured(module, *index)))
    return failure();
  return level == Level::Distributed ? verifyDistribution(module, *index, *program) : success();
}

bool validRole(StringRef role) {
  return llvm::StringSwitch<bool>(role)
      .Cases({"data", "index", "shape", "condition", "weight", "state", "token"}, true)
      .Default(false);
}

// Position, rather than the identity of the returned SSA value, is the ABI
// key. The same value can appear in any number of public slots.
LogicalResult verifyPorts(Operation *op, StringRef direction, ArrayAttr ports, ArrayRef<Type> types) {
  if (ports.size() != types.size())
    return op->emitOpError() << direction << " port count " << ports.size() << " differs from " << types.size();
  llvm::StringSet<> names;
  for (auto [i, attr] : llvm::enumerate(ports)) {
    auto port = dyn_cast<DictionaryAttr>(attr);
    if (!port || port.size() != 3 + unsigned(port.contains("name")))
      return op->emitOpError() << "invalid " << direction << " port record at " << i;
    auto ordinal = port.getAs<IntegerAttr>("ordinal");
    if (!ordinal || !ordinal.getType().isSignlessInteger(64) || ordinal.getInt() != int64_t(i))
      return op->emitOpError() << direction << " port ordinal must equal " << i;
    auto type = port.getAs<TypeAttr>("type");
    if (!type || type.getValue() != types[i])
      return op->emitOpError() << direction << " port type must equal " << types[i] << " at " << i;
    auto role = port.getAs<StringAttr>("role");
    if (!role || !validRole(role.getValue()))
      return op->emitOpError() << direction << " port role is invalid at " << i;
    if (Attribute name = port.get("name")) {
      auto str = dyn_cast<StringAttr>(name);
      if (!str || str.empty())
        return op->emitOpError() << "invalid " << direction << " port name at " << i;
      if (!names.insert(str.getValue()).second)
        return op->emitOpError() << "duplicate " << direction << " port name " << str;
    }
  }
  return success();
}

class ProgramDialect final : public Dialect {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProgramDialect)
  static StringRef getDialectNamespace() { return "tsp"; }
  explicit ProgramDialect(MLIRContext *ctx)
      : Dialect(getDialectNamespace(), ctx, TypeID::get<ProgramDialect>()) {}

  LogicalResult verifyOperationAttribute(Operation *op, NamedAttribute attr) override {
    if (attr.getName() == "tsp.slots")
      return verifySlots(op, attr.getValue());
    if ((attr.getName() == "tsp.lowering" || attr.getName() == "tsp.rules" || attr.getName() == "tsp.transform" ||
         attr.getName() == "tsp.distribution" || attr.getName() == "tsp.schedule" || attr.getName() == "tsp.layout" ||
         attr.getName() == "tsp.parent" || attr.getName() == "tsp.semantics" || attr.getName() == "tsp.constraints" ||
         attr.getName() == "tsp.facts" || attr.getName() == "tsp.opt_stats" || attr.getName() == "tsp.opt_parent") &&
        isa<ModuleOp>(op) && op->hasAttr("tsp.program"))
      return success(); // Checked as part of the program boundary.
    if (attr.getName() == "tsp.graph" && isa<ModuleOp>(op)) {
      auto module = cast<ModuleOp>(op);
      if (failed(checkStructuredOps(module)))
        return failure();
      return verifyGraph(module, attr.getValue());
    }
    if (attr.getName() == "tsp.program" && isa<ModuleOp>(op))
      return verifyProgram(cast<ModuleOp>(op));
    auto fn = dyn_cast<func::FuncOp>(op);
    if (attr.getName() != "tsp.signature" || !fn)
      return op->emitOpError() << "unexpected program attribute " << attr.getName();
    auto signature = dyn_cast<DictionaryAttr>(attr.getValue());
    if (!signature || signature.size() != 2 || !signature.getAs<ArrayAttr>("inputs") ||
        !signature.getAs<ArrayAttr>("outputs"))
      return fn.emitOpError("tsp.signature requires inputs and outputs arrays");
    auto type = fn.getFunctionType();
    if (failed(verifyPorts(op, "input", signature.getAs<ArrayAttr>("inputs"), type.getInputs())))
      return failure();
    return verifyPorts(op, "output", signature.getAs<ArrayAttr>("outputs"), type.getResults());
  }
};

} // namespace

void registerProgramDialect(DialectRegistry &registry) {
  registry.insert<ProgramDialect>();
  source::registerSourceDialect(registry);
  registerKernelDialect(registry);
  registry.addExtension(+[](MLIRContext *ctx, func::FuncDialect *) {
    ctx->getOrLoadDialect<ProgramDialect>();
  });
}
} // namespace tspc::ir
