#include "ExportFields.h"
#include "llvm/ADT/StringExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringSet.h"
#include <map>

using namespace mlir;
namespace tspc::source {
namespace {
using namespace export_detail;

// A storage may contain several overlapping views. The physical extent of
// each view depends on its strides and offset, not its logical element count.
void checkStorage(DictionaryAttr storage, DictionaryAttr value) {
  auto meta = field(storage, "meta");
  int64_t bytes = integer(storage, "bytes");
  auto type = dyn_cast<RankedTensorType>(torchType(meta.getContext(), meta));
  if (!type || !type.hasStaticShape() || integer(meta, "layout") != 7)
    throw Error("PT2 storage metadata requires a strided tensor");
  auto strides = field<ArrayAttr>(meta, "strides");
  if (strides.size() != size_t(type.getRank()))
    throw Error("PT2 storage stride count mismatch");
  auto element = type.getElementType();
  auto complex = dyn_cast<ComplexType>(element);
  unsigned width = complex ? 2 * complex.getElementType().getIntOrFloatBitWidth() : element.getIntOrFloatBitWidth();
  int64_t elements = bytes / ((width + 7) / 8);
  int64_t offset = integer(field(meta, "storage_offset"), "as_int");
  bool empty = llvm::is_contained(type.getShape(), 0);
  if (bytes < 0 || offset < 0 || (!empty && offset >= elements))
    throw Error("PT2 storage span exceeds member");
  for (auto [size, attr] : llvm::zip(type.getShape(), strides)) {
    auto stride = integer(dyn_cast<DictionaryAttr>(attr), "as_int");
    if (stride < 0)
      throw Error("negative PT2 storage stride");
    if (empty || !stride)
      continue;
    if (size - 1 > (elements - 1 - offset) / stride)
      throw Error("PT2 storage span exceeds member");
    offset += (size - 1) * stride;
  }
  for (StringRef k : {"dtype", "sizes", "storage_offset", "strides", "layout"})
    if (meta.get(k) != value.get(k))
      throw Error("PT2 storage metadata differs from argument " + k.str());
  auto digest = field<StringAttr>(storage, "sha256").getValue();
  if (field<StringAttr>(storage, "path").empty() || digest.size() != 64 ||
      !llvm::all_of(digest, [](char c) { return llvm::isHexDigit(c); }))
    throw Error("invalid PT2 storage identity");
}

void checkRanges(ModuleOp module, ArrayAttr metadata) {
  Builder b(module.getContext());
  auto expected = exportShapes(b, metadata, module->getAttrOfType<ArrayAttr>("tsp_source.ranges"));
  if (module->getAttr("tsp_source.axis_expressions") != expected.expressions)
    throw Error("torch axis expression differs from source metadata");
  auto constraints = module->getAttrOfType<ArrayAttr>("tsp.constraints");
  if ((!expected.constraints.empty() || constraints) && constraints != expected.constraints)
    throw Error("torch range constraints disagree with the source axes");
}

} // namespace

bool export_detail::updatesBuffer(func::FuncOp fn, StringAttr buffer) {
  for (auto item : fn->getAttrOfType<ArrayAttr>("tsp_source.outputs")) {
    auto spec = cast<DictionaryAttr>(item);
    if (spec.getAs<StringAttr>("kind") == "buffer_mutation" && spec.getAs<StringAttr>("buffer_name") == buffer)
      return true;
  }
  // An operation can update a buffer through a view, so any update in the program counts.
  return fn.walk([](Operation *op) {
             auto effects = op->getAttrOfType<DictionaryAttr>("effects");
             auto updates = effects ? effects.getAs<DenseI64ArrayAttr>("updates") : DenseI64ArrayAttr();
             return updates && !updates.empty() ? WalkResult::interrupt() : WalkResult::advance();
           }).wasInterrupted();
}

namespace {
void checkFunction(func::FuncOp fn, DictionaryAttr tensors) {
  auto formals = fn->getAttrOfType<ArrayAttr>("tsp_source.formals");
  auto metadata = fn->getAttrOfType<ArrayAttr>("tsp_source.input_meta");
  auto inputs = fn->getAttrOfType<ArrayAttr>("tsp_source.inputs");
  auto outputs = fn->getAttrOfType<ArrayAttr>("tsp_source.outputs");
  auto signature = fn->getAttrOfType<DictionaryAttr>("tsp.signature");
  auto ports = field<ArrayAttr>(signature, "inputs");
  if (!formals || !metadata || !inputs || !outputs || fn.empty() || fn.front().empty() ||
      formals.size() != fn.getNumArguments() || ports.size() != formals.size() || metadata.size() != formals.size())
    throw Error("missing torch input bindings");
  std::map<std::pair<std::string, std::string>, Type> mutableArguments;
  unsigned index = 0;
  for (auto item : inputs) {
    auto spec = dyn_cast<DictionaryAttr>(item);
    auto kind = field<StringAttr>(spec, "kind").getValue();
    if (kind == "constant_input") {
      field<StringAttr>(spec, "name");
      variant(field(spec, "value"));
      continue;
    }
    if (index >= formals.size())
      throw Error("extra torch input");
    auto name = dyn_cast<StringAttr>(formals[index]);
    auto meta = dyn_cast<DictionaryAttr>(metadata[index]);
    auto port = dyn_cast<DictionaryAttr>(ports[index]);
    auto type = fn.getArgument(index).getType();
    if (!name || !meta || torchType(fn.getContext(), meta) != type)
      throw Error("torch input type differs from source");
    auto source = field(spec, "arg");
    auto publicName = name;
    StringRef role;
    if (kind == "user_input") {
      source = dyn_cast<DictionaryAttr>(variant(source).getValue());
      role = "data";
      mutableArguments[{"user_input_mutation", name.str()}] = type;
    } else if (kind == "parameter" || kind == "tensor_constant" || kind == "buffer") {
      publicName = field<StringAttr>(spec, (kind + "_name").str());
      bool buffer = kind == "buffer";
      bool constant = kind == "tensor_constant" || (buffer && !field<BoolAttr>(spec, "persistent").getValue());
      role = buffer && (field<StringAttr>(port, "role") == "state" || updatesBuffer(fn, publicName)) ? "state" : "weight";
      if (buffer)
        mutableArguments[{"buffer_mutation", publicName.str()}] = type;
      auto storage = field(field(tensors, constant ? "constants" : "weights"), publicName.getValue());
      checkStorage(storage, meta);
    } else {
      throw Error("unknown torch input kind " + kind.str());
    }
    if (!source || nameOf(source) != name || field<StringAttr>(port, "role").getValue() != role ||
        field<StringAttr>(port, "name") != publicName)
      throw Error("torch input binding differs from signature");
    ++index;
  }
  if (index != formals.size())
    throw Error("missing torch input binding");
  checkRanges(fn->getParentOfType<ModuleOp>(), metadata);
  auto ret = dyn_cast<func::ReturnOp>(fn.front().back());
  auto results = field<ArrayAttr>(signature, "outputs");
  if (!ret || outputs.size() != ret.getNumOperands() || results.size() != outputs.size())
    throw Error("incorrect torch output count");
  for (auto [item, value, slot] : llvm::zip(outputs, ret.getOperands(), results)) {
    auto spec = dyn_cast<DictionaryAttr>(item);
    auto arg = field(spec, "arg");
    auto kind = field<StringAttr>(spec, "kind").getValue();
    StringRef role;
    if (kind == "user_output") {
      role = "data";
      if (auto type = constantType(arg)) {
        auto constant = value.getDefiningOp<TorchConstantOp>();
        if (!constant || constant.getValue() != arg || value.getType() != type ||
            field<StringAttr>(dyn_cast<DictionaryAttr>(slot), "role").getValue() != role)
          throw Error("torch output constant differs from signature");
        continue;
      }
      arg = dyn_cast<DictionaryAttr>(variant(arg).getValue());
    } else if (kind == "user_input_mutation" || kind == "buffer_mutation") {
      role = "state";
      auto name = spec.getAs<StringAttr>(kind == "buffer_mutation" ? "buffer_name" : "user_input_name");
      auto it = name ? mutableArguments.find({kind.str(), name.str()}) : mutableArguments.end();
      if (it == mutableArguments.end() || it->second != value.getType())
        throw Error("invalid torch mutation target");
      mutableArguments.erase(it);
    } else {
      throw Error("unknown torch output kind");
    }
    if (!arg || nameOf(arg) != definitionName(value) ||
        field<StringAttr>(dyn_cast<DictionaryAttr>(slot), "role").getValue() != role)
      throw Error("torch output binding differs from signature");
  }
}
} // namespace

LogicalResult verifyExport(ModuleOp module) {
  auto header = module->getAttrOfType<DictionaryAttr>("tsp_source.export");
  if (!header) {
    if (module->hasAttr("tsp_source.tensors") ||
        module.walk([](TorchOp) { return WalkResult::interrupt(); }).wasInterrupted())
      return module.emitError("missing torch.export schema version");
    return success();
  }
  try {
    export_detail::checkVersion(header);
    auto fn = module.lookupSymbol<func::FuncOp>("main");
    if (!fn)
      return module.emitError("missing torch.export entry");
    checkFunction(fn, module->getAttrOfType<DictionaryAttr>("tsp_source.tensors"));
  } catch (const std::exception &e) {
    return module.emitError(e.what());
  }
  return success();
}
} // namespace tspc::source
