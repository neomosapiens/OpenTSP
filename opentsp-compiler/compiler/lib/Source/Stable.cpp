#include "tspc/Source/Collective.h"
#include "tspc/Source/SourceOps.h"
#include "tspc/Part/PartDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "tspc/Source/Stable.h"
#include "tspc/IR/Graph.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/Serialization.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

using namespace mlir;
namespace tspc::source {
namespace {
using Version = vhlo::Version;

// Metadata is optional on ordinary StableHLO. A transitional alias must
// agree with a canonical spelling when the graph supplies both.
FailureOr<ArrayAttr> ports(func::FuncOp fn, bool inputs) {
  Builder b(fn);
  SmallVector<Attribute> result;
  auto types = inputs ? fn.getArgumentTypes() : fn.getResultTypes();
  for (auto [i, type] : llvm::enumerate(types)) {
    auto metadata = inputs ? fn.getArgAttrDict(i) : fn.getResultAttrDict(i);
    if (!metadata)
      metadata = b.getDictionaryAttr({});
    NamedAttrList port;
    port.set("ordinal", b.getI64IntegerAttr(i));
    port.set("type", TypeAttr::get(type));
    port.set("role", b.getStringAttr("data"));
    for (StringRef key : {"role", "name"}) {
      auto modern = metadata.get(("opentsp." + key).str());
      auto old = metadata.get(("porbeagle." + key).str());
      if (modern && old && modern != old)
        return fn.emitOpError("conflicting ABI ") << key << " at " << i;
      if (!modern && !old)
        continue;
      auto value = dyn_cast<StringAttr>(modern ? modern : old);
      if (!value || value.empty())
        return fn.emitOpError("invalid ABI ") << key << " at " << i;
      if (key == "role" && value.getValue() == "runtime")
        value = b.getStringAttr("data");
      port.set(key, value);
    }
    result.push_back(port.getDictionary(b.getContext()));
  }
  return b.getArrayAttr(result);
}

FailureOr<func::FuncOp> findEntry(ModuleOp module, StringRef name) {
  if (!name.empty()) {
    auto fn = module.lookupSymbol<func::FuncOp>(name);
    if (!fn || !fn.isPublic() || fn.isExternal())
      return module.emitError("undefined or non-public StableHLO entry ") << name;
    return fn;
  }
  func::FuncOp selected;
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (!fn.isPublic() || fn.isExternal())
      continue;
    if (selected)
      return module.emitError("ambiguous StableHLO entry, specify --entry");
    selected = fn;
  }
  if (!selected)
    return module.emitError("no public StableHLO entry");
  return selected;
}
} // namespace

llvm::json::Object stablehloSchemas(MLIRContext &context) {
  context.getOrLoadDialect<stablehlo::StablehloDialect>();
  std::vector<std::string> names;
  for (auto op : context.getRegisteredOperationsByDialect("stablehlo"))
    names.push_back(op.getStringRef().str());
  llvm::sort(names);
  llvm::json::Array serving;
  for (auto record : composites())
    serving.push_back(llvm::json::Object{{"name", record.name}, {"version", record.version},
                                         {"arguments", record.arity}, {"results", 1}});
  return llvm::json::Object{{"operations", llvm::json::Array(names)}, {"composites", std::move(serving)},
                            {"version", Version::getCurrentVersion().toString()},
                            {"minimum", Version::getMinimumVersion().toString()}};
}

/// Give the arguments static shapes, and let StableHLO's own rules carry them through the program.
static LogicalResult refine(ModuleOp module, func::FuncOp fn, ArrayRef<std::optional<SmallVector<int64_t>>> shapes) {
  if (shapes.size() != fn.getNumArguments())
    return fn.emitError("expected one input shape for each of ") << fn.getNumArguments() << " arguments";
  SmallVector<Type> types(fn.getArgumentTypes());
  for (auto [i, type, shape] : llvm::enumerate(types, shapes)) {
    if (!shape)
      continue;
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor || tensor.getRank() != int64_t(shape->size()))
      return fn.emitError("input shape ") << i << " does not have the rank of " << type;
    for (auto [axis, n] : llvm::enumerate(*shape))
      if (n < 0 || (!tensor.isDynamicDim(axis) && tensor.getDimSize(axis) != n))
        return fn.emitError("input shape ") << i << " differs from the fixed extents of " << type;
    if (auto stated = dyn_cast_or_null<stablehlo::TypeExtensionsAttr>(tensor.getEncoding()))
      for (auto [n, most] : llvm::zip(*shape, stated.getBounds()))
        if (!ShapedType::isDynamic(most) && n > most)
          return fn.emitError("input shape ") << i << " exceeds the bounds of " << type;
    type = RankedTensorType::get(*shape, tensor.getElementType());
  }
  // The given shapes satisfy the bounds. The refinement does not carry them.
  AttrTypeReplacer plain;
  plain.addReplacement([](RankedTensorType type) -> std::optional<Type> {
    if (isa_and_nonnull<stablehlo::TypeExtensionsAttr>(type.getEncoding()))
      return RankedTensorType::get(type.getShape(), type.getElementType());
    return std::nullopt;
  });
  plain.recursivelyReplaceElementsIn(module, /*replaceAttrs=*/true, /*replaceLocs=*/false, /*replaceTypes=*/true);
  PassManager pm(module.getContext());
  pm.addPass(stablehlo::createStablehloRefineArgumentsPass(types));
  pm.addPass(stablehlo::createStablehloRefineShapesPass());
  pm.addNestedPass<func::FuncOp>(stablehlo::createStablehloCanonicalizeDynamismPass());
  pm.addNestedPass<func::FuncOp>(stablehlo::createStablehloCheckShapeAssertionsPass());
  return pm.run(module);
}

OwningOpRef<ModuleOp> importStablehlo(MLIRContext &context, StringRef path, StringRef entry,
                                      ArrayRef<std::optional<SmallVector<int64_t>>> shapes) {
  context.getOrLoadDialect<func::FuncDialect>();
  context.getOrLoadDialect<SourceDialect>();
  context.getOrLoadDialect<part::PartDialect>();
  context.getOrLoadDialect<arith::ArithDialect>();
  context.getOrLoadDialect<stablehlo::StablehloDialect>();
  auto buffer = llvm::MemoryBuffer::getFileOrSTDIN(path);
  if (!buffer) {
    emitError(UnknownLoc::get(&context)) << path << ": " << buffer.getError().message();
    return {};
  }
  StringRef bytes = (*buffer)->getBuffer();
  auto version = Version::getCurrentVersion();
  bool portable = bytes.size() > 5 && bytes.starts_with("ML\xefR") && bytes.drop_front(5).starts_with("StableHLO_v");
  OwningOpRef<ModuleOp> module;
  if (portable) {
    auto requested = stablehlo::getPortableArtifactVersion(bytes);
    if (failed(requested) || *requested < Version::getMinimumVersion() || version < *requested) {
      emitError(UnknownLoc::get(&context)) << "unsupported StableHLO portable artifact version";
      return {};
    }
    version = *requested;
    module = stablehlo::deserializePortableArtifact(bytes, &context);
  } else {
    module = parseSourceString<ModuleOp>(bytes, &context);
  }
  if (!module)
    return {};
  auto fn = findEntry(*module, entry);
  if (failed(fn))
    return {};
  if (!shapes.empty()) {
    std::string name = fn->getSymName().str();
    if (failed(refine(*module, *fn, shapes)))
      return {};
    fn = module->lookupSymbol<func::FuncOp>(name);
  }
  Builder b(&context);
  SmallVector<stablehlo::CompositeOp> decompositions;
  auto walk = module->walk([&](Operation *op) {
    for (auto attr : op->getAttrs()) {
      auto name = attr.getName().getValue();
      if (name.starts_with("tsp.") || name.starts_with("tsp_source.")) {
        op->emitOpError("unexpected internal source attribute ") << name;
        return WalkResult::interrupt();
      }
    }
    if (auto call = dyn_cast<stablehlo::CustomCallOp>(op); call && call.getCallTargetName() == "shape_assertion") {
      op->emitOpError("checks an extent that is not fixed: give a shape for each argument in input_shapes");
      return WalkResult::interrupt();
    }
    if (auto composite = dyn_cast<stablehlo::CompositeOp>(op)) {
      StringRef name = composite.getName();
      if (name.consume_front("porbeagle."))
        composite.setName(("opentsp." + name).str());
      if (composite.getName().starts_with("opentsp."))
        op->setAttr("tsp_source.effects", compositeEffects(&context, composite.getName()));
      else
        decompositions.push_back(composite);
    }
    return WalkResult::advance();
  });
  if (walk.wasInterrupted() || failed(importCollectives(*module)))
    return {};
  // Outside the reserved serving namespaces the operation's semantics
  // are supplied by its local decomposition. Preserve its metadata while
  // routing operands, results and nested bodies through ordinary calls.
  for (auto composite : decompositions) {
    auto body = module->lookupSymbol<func::FuncOp>(composite.getDecomposition());
    if (!body || body.isExternal()) {
      composite.emitOpError("composite requires a defined decomposition");
      return {};
    }
    OpBuilder builder(composite);
    auto call = func::CallOp::create(builder, composite.getLoc(), body, composite.getOperands());
    call->setAttr("tsp_source.decomposition", composite->getAttrDictionary());
    composite.replaceAllUsesWith(call.getResults());
    composite.erase();
  }
  for (auto f : module->getOps<func::FuncOp>()) {
    auto args = ports(f, true), results = ports(f, false);
    if (failed(args) || failed(results))
      return {};
    f->setAttr("tsp.signature", b.getDictionaryAttr({b.getNamedAttr("inputs", *args),
                                                    b.getNamedAttr("outputs", *results)}));
  }
  auto digest = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)), true);
  (*module)->setAttr("tsp.program", b.getDictionaryAttr({
      b.getNamedAttr("entry", FlatSymbolRefAttr::get(*fn)), b.getNamedAttr("source", b.getStringAttr(digest)),
      b.getNamedAttr("version", b.getI64IntegerAttr(1)), b.getNamedAttr("revision", b.getI64IntegerAttr(0)),
      b.getNamedAttr("level", b.getI64IntegerAttr(0))}));
  (*module)->setAttr("tsp_source.stablehlo", b.getDictionaryAttr({
      b.getNamedAttr("portable", b.getBoolAttr(portable)), b.getNamedAttr("version", b.getStringAttr(version.toString()))}));
  if (failed(verify(*module)))
    return {};
  auto index = ir::GraphIndex::build(*module);
  if (failed(index))
    return {};
  (*module)->setAttr("tsp.graph", index->encode(&context, 0));
  if (failed(verify(*module)))
    return {};
  return module;
}
} // namespace tspc::source
