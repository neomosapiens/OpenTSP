#include "ExportFields.h"
#include "Functions.h"
#include "tspc/Source/Stable.h"
#include "tspc/Source/Import.h"
#include "tspc/IR/Graph.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include <map>
#include <stdexcept>

using namespace mlir;
namespace tspc::source {
namespace {
using Error = std::runtime_error;

using namespace export_detail;

struct Values {
  SmallVector<Attribute> names, records;
  SmallVector<Type> types;
};

class ExportReader {
  OpBuilder b;
  Location loc;
  MLIRContext *ctx;
  DictionaryAttr tensors;

  DictionaryAttr describe(DictionaryAttr graph, StringRef name) {
    if (auto meta = field(graph, "tensor_values").getAs<DictionaryAttr>(name))
      return meta;
    for (StringRef kind : {"int", "bool", "float"}) {
      auto table = graph.getAs<DictionaryAttr>(("sym_" + kind + "_values").str());
      if (auto value = table ? table.get(name) : Attribute())
        return b.getDictionaryAttr({b.getNamedAttr("symbolic", b.getStringAttr(kind)), b.getNamedAttr("value", value)});
    }
    throw Error("missing torch type for " + name.str());
  }

  Values describe(DictionaryAttr graph, SmallVector<Attribute> names) {
    Values result;
    result.names = std::move(names);
    for (auto attr : result.names) {
      auto meta = describe(graph, cast<StringAttr>(attr).getValue());
      result.records.push_back(meta);
      result.types.push_back(torchType(ctx, meta));
    }
    return result;
  }

  void emit(DictionaryAttr graph, Block *block, const Values &inputs, bool entry) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(block);
    llvm::StringMap<Value> values;
    auto define = [&](Attribute attr, Value v) {
      auto name = cast<StringAttr>(attr);
      if (name.empty() || !values.try_emplace(name.getValue(), v).second)
        throw Error("duplicate torch definition " + name.str());
    };
    auto use = [&](Attribute attr) -> Value {
      auto name = cast<StringAttr>(attr);
      auto val = values.lookup(name.getValue());
      if (!val)
        throw Error("unbound torch reference " + name.str());
      return val;
    };
    for (auto [name, value] : llvm::zip(inputs.names, block->getArguments()))
      define(name, value);
    for (auto item : field<ArrayAttr>(graph, "nodes")) {
      auto node = dyn_cast<DictionaryAttr>(item);
      auto target = field<StringAttr>(node, "target");
      SmallVector<Attribute> arguments;
      SmallVector<DictionaryAttr> bodies;
      for (auto argument : field<ArrayAttr>(node, "inputs")) {
        auto record = dyn_cast<DictionaryAttr>(argument);
        auto value = field(record, "arg");
        if (auto ref = value.getAs<DictionaryAttr>("as_graph")) {
          bodies.push_back(field(ref, "graph"));
          NamedAttrList lean(ref);
          lean.erase("graph");
          NamedAttrList arg(record);
          arg.set("arg", b.getDictionaryAttr({b.getNamedAttr("as_graph", lean.getDictionary(ctx))}));
          record = arg.getDictionary(ctx);
        }
        arguments.push_back(record);
      }
      auto tree = field<ArrayAttr>(node, "outputs");
      auto results = describe(graph, leaves(tree));
      auto args = b.getArrayAttr(arguments);
      auto bindings = resolveTorch(b, target.getValue(), args, results.names.size());
      SmallVector<Value> operands;
      for (auto ref : bindings.references)
        operands.push_back(use(ref));
      auto op = TorchOp::create(b, loc, results.types, operands, target.getValue(), args,
                                b.getArrayAttr(results.records), bindings.references, b.getArrayAttr(results.names),
                                bindings.parameters, bindings.effects, bodies.size());
      op->setAttr("result_tree", tree);
      if (auto contract = torchComposite(b, target.getValue(), bindings.parameters)) {
        op->setAttr("tsp_source.composite", contract);
        op->setAttr("tsp_source.effects", compositeEffects(ctx, contract.getAs<StringAttr>("name").getValue()));
      }
      SmallVector<Attribute> regions;
      for (auto [body, region] : llvm::zip(bodies, op.getBodies())) {
        auto formals = describe(body, leaves(field<ArrayAttr>(body, "inputs")));
        regions.push_back(b.getArrayAttr(formals.names));
        Block *nested = &region.emplaceBlock();
        for (auto type : formals.types)
          nested->addArgument(type, loc);
        emit(body, nested, formals, false);
      }
      if (!regions.empty())
        op->setAttr("region_inputs", b.getArrayAttr(regions));
      for (auto [name, value] : llvm::zip(results.names, op.getResults()))
        define(name, value);
    }
    auto tree = field<ArrayAttr>(graph, "outputs");
    SmallVector<Value> results;
    if (entry) {
      for (auto attr : tree) {
        auto arg = dyn_cast<DictionaryAttr>(attr);
        if (auto type = constantType(arg))
          results.push_back(TorchConstantOp::create(b, loc, type, arg).getOutput());
        else
          results.push_back(use(nameOf(dyn_cast<DictionaryAttr>(variant(attr).getValue()))));
      }
      func::ReturnOp::create(b, loc, results);
    } else {
      auto names = leaves(tree);
      for (auto name : names)
        results.push_back(use(name));
      TorchYieldOp::create(b, loc, results, b.getArrayAttr(names));
    }
  }

  struct Signature {
    Values values;
    ArrayAttr ports, specs;
  };

  Signature signature(DictionaryAttr graph, DictionaryAttr sig, bool input) {
    auto actual = field<ArrayAttr>(graph, input ? "inputs" : "outputs");
    auto specs = field<ArrayAttr>(sig, input ? "input_specs" : "output_specs");
    if (actual.size() != specs.size())
      throw Error("export signature count differs from graph");
    Values values;
    SmallVector<Attribute> records, ports;
    auto port = [&](StringAttr name, StringRef role, Type type, DictionaryAttr meta) {
      NamedAttrList attrs;
      if (input)
        attrs.set("name", name);
      attrs.set("role", b.getStringAttr(role));
      attrs.set("ordinal", b.getI64IntegerAttr(values.names.size()));
      attrs.set("type", TypeAttr::get(type));
      ports.push_back(attrs.getDictionary(ctx));
      values.records.push_back(meta);
      values.types.push_back(type);
    };
    for (auto [arg, attr] : llvm::zip(actual, specs)) {
      auto spec = variant(attr);
      auto tag = spec.getName().getValue();
      auto details = dyn_cast<DictionaryAttr>(spec.getValue());
      if (!details)
        throw Error("malformed torch signature");
      NamedAttrList record(details);
      record.set("kind", spec.getName());
      records.push_back(record.getDictionary(ctx));
      if (tag == "constant_input" && input) {
        if (details.get("value") != arg)
          throw Error("changed specialized torch argument");
        continue;
      }
      auto payload = field(details, "arg");
      if (!input && tag == "user_output" && payload == arg) {
        if (auto type = constantType(payload)) {
          port({}, "data", type, payload);
          values.names.push_back(b.getStringAttr(""));
          continue;
        }
      }
      auto definition = dyn_cast<DictionaryAttr>(variant(arg).getValue());
      if (!definition || (payload != definition && payload != arg))
        throw Error("torch signature argument differs from graph");
      auto name = nameOf(definition);
      auto publicName = name;
      StringRef role = "data";
      if (input && (tag == "parameter" || tag == "buffer" || tag == "tensor_constant")) {
        publicName = field<StringAttr>(details, (tag + "_name").str());
        role = tag == "buffer" ? "state" : "weight";
        auto category = tag == "tensor_constant" || (tag == "buffer" && !field<BoolAttr>(details, "persistent").getValue())
                            ? "constants" : "weights";
        if (!field(tensors, category).contains(publicName.getValue()))
          throw Error("unbound PT2 storage for " + publicName.str());
      } else if (!input && (tag == "buffer_mutation" || tag == "user_input_mutation")) {
        role = "state";
      } else if (tag != (input ? "user_input" : "user_output")) {
        throw Error("unrecognized export signature role " + tag.str());
      }
      auto meta = describe(graph, name.getValue());
      port(publicName, role, torchType(ctx, meta), meta);
      values.names.push_back(name);
    }
    return {std::move(values), b.getArrayAttr(ports), b.getArrayAttr(records)};
  }

public:
  ExportReader(MLIRContext *ctx, DictionaryAttr tensors)
      : b(ctx), loc(b.getUnknownLoc()), ctx(ctx), tensors(tensors) {}

  void read(ModuleOp module, const json::Value &source, StringRef digest, bool constantBuffers,
            UniqueDimOrder uniqueDimOrder) {
    auto program = dyn_cast<DictionaryAttr>(sourceAttribute(b, source));
    checkVersion(program);
    auto gm = field(program, "graph_module");
    auto graph = field(gm, "graph");
    auto sig = field(gm, "signature");
    auto inputs = signature(graph, sig, true);
    auto outputs = signature(graph, sig, false);
    b.setInsertionPointToEnd(module.getBody());
    auto fn = func::FuncOp::create(b, loc, "main", b.getFunctionType(inputs.values.types, outputs.values.types));
    fn->setAttr("tsp.signature", b.getDictionaryAttr({b.getNamedAttr("inputs", inputs.ports),
                                                     b.getNamedAttr("outputs", outputs.ports)}));
    fn->setAttr("tsp_source.formals", b.getArrayAttr(inputs.values.names));
    fn->setAttr("tsp_source.input_meta", b.getArrayAttr(inputs.values.records));
    fn->setAttr("tsp_source.inputs", inputs.specs);
    fn->setAttr("tsp_source.outputs", outputs.specs);
    if (auto calls = gm.getAs<ArrayAttr>("module_call_graph"))
      for (auto attr : calls) {
        auto call = dyn_cast<DictionaryAttr>(attr);
        if (field<StringAttr>(call, "fqn").empty())
          fn->setAttr("tsp_source.call_tree", field(call, "signature"));
      }
    NamedAttrList metadata(program);
    metadata.erase("graph_module");
    metadata.erase("range_constraints");
    module->setAttr("tsp_source.export", metadata.getDictionary(ctx));
    module->setAttr("tsp_source.tensors", tensors);
    auto ranges = exportRanges(b, field(program, "range_constraints"));
    auto shapes = exportShapes(b, b.getArrayAttr(inputs.values.records), ranges);
    module->setAttr("tsp_source.ranges", ranges);
    module->setAttr("tsp_source.axis_expressions", shapes.expressions);
    if (!shapes.constraints.empty())
      module->setAttr("tsp.constraints", shapes.constraints);
    emit(graph, fn.addEntryBlock(), inputs.values, true);
    SmallVector<Attribute> ports(inputs.ports.getValue());
    for (Attribute &item : ports) {
      NamedAttrList port(cast<DictionaryAttr>(item));
      if (constantBuffers && port.get("role") == b.getStringAttr("state") &&
          !updatesBuffer(fn, cast<StringAttr>(port.get("name"))))
        port.set("role", b.getStringAttr("weight"));
      item = port.getDictionary(ctx);
    }
    fn->setAttr("tsp.signature", b.getDictionaryAttr({b.getNamedAttr("inputs", b.getArrayAttr(ports)),
                                                     b.getNamedAttr("outputs", outputs.ports)}));
    expandTorch(module, uniqueDimOrder);
    module->setAttr("tsp.program", b.getDictionaryAttr({
        b.getNamedAttr("entry", FlatSymbolRefAttr::get(fn)), b.getNamedAttr("source", b.getStringAttr(digest)),
        b.getNamedAttr("version", b.getI64IntegerAttr(1)), b.getNamedAttr("revision", b.getI64IntegerAttr(0)),
        b.getNamedAttr("level", b.getI64IntegerAttr(0))}));
  }
};
} // namespace

OwningOpRef<ModuleOp> importExport(MLIRContext &context, StringRef path, bool constantBuffers,
                                    UniqueDimOrder uniqueDimOrder) {
  context.getOrLoadDialect<func::FuncDialect>();
  context.getOrLoadDialect<SourceDialect>();
  auto buffer = llvm::MemoryBuffer::getFileOrSTDIN(path);
  auto loc = UnknownLoc::get(&context);
  if (!buffer) {
    emitError(loc) << path << ": " << buffer.getError().message();
    return {};
  }
  StringRef bytes = (*buffer)->getBuffer();
  OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
  try {
    auto archive = readExport(&context, bytes);
    ExportReader(&context, archive.storage).read(*module, archive.program, archive.digest, constantBuffers,
                                                 uniqueDimOrder);
  } catch (const std::exception &e) {
    emitError(loc) << "torch.export: " << e.what();
    return {};
  }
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
