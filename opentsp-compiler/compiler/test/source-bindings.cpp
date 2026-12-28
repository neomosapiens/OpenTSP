// Apply the production source binder to a population chosen outside the
// compiler. No schema iteration or expected outcomes live in this binary.
#include "tspc/Source/Onnx.h"
#include "tspc/Kernel/KernelOps.h"
#include "tspc/IR/Legalization.h"
#include "tspc/IR/Facts.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/Endian.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "onnx/defs/data_type_utils.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <stdexcept>

using namespace mlir;
using namespace tspc::source;
namespace json = llvm::json;

namespace {
using Codec = onnx::Utils::DataTypeUtils;
using Schema = onnx::OpSchema;
struct Arguments {
  SmallVector<Attribute> names;
  SmallVector<Type> types;
};

Arguments decode(OpBuilder &b, const json::Array &slots, StringRef direction) {
  Arguments result;
  for (auto [position, data] : llvm::enumerate(slots)) {
    auto id = data.getAsString().value();
    if (!id.empty()) {
      auto proto = Codec::ToTypeProto(Codec::ToType(id.str()));
      auto type = convertType(b.getContext(), proto);
      if (!type)
        throw std::runtime_error("unmapped type " + id.str());
      result.types.push_back(type);
    }
    result.names.push_back(b.getStringAttr(id.empty() ? "" : (direction + std::to_string(position)).str()));
  }
  return result;
}

// Hold typed interfaces until all endpoints have been projected. Connecting
// two ports tests use replacement, not shape, control or attribute legality.
struct Transport {
  struct Port {
    size_t id;
    Operation *op;
    unsigned index;
  };
  std::vector<std::unique_ptr<Block>> blocks;
  SmallVector<Port> producers;
  DenseMap<Type, SmallVector<Port>> consumers;
  DenseMap<Operation *, unsigned> identities;

  json::Object project(size_t id, const json::Object &record, OpBuilder &b, OnnxOp app,
                       DictionaryAttr binding) {
    auto side = record.getString("structured").value();
    auto pos = record.getInteger("position").value();
    auto slots = slotMap(b, app.getInputNames(), app.getOutputNames());
    app->setAttr("tsp.slots", slots);
    app->setAttr("bindings", binding);
    auto lowered = tspc::ir::lowerApplication(b, app);
    if (failed(lowered))
      throw std::runtime_error("unavailable lowering");
    auto *op = *lowered;
    op->setAttr("tsp.slots", slots);
    if (op->getResultTypes() != app->getResultTypes() || op->getOperandTypes() != app->getOperandTypes())
      throw std::runtime_error("interface changed");
    auto program = op->getAttrOfType<DictionaryAttr>("program");
    if (!program || !program.getAs<ArrayAttr>("steps") || program.getAs<ArrayAttr>("steps").empty())
      throw std::runtime_error("missing program");
    auto last = cast<DictionaryAttr>(program.getAs<ArrayAttr>("steps").getValue().back());
    auto number = slots.getAs<DenseI64ArrayAttr>(side)[pos];
    if (number < 0)
      throw std::runtime_error("missing projected type");
    Port port{id, op, unsigned(number)};
    identities[op] = id;
    if (side == "inputs")
      consumers[op->getOperand(number).getType()].push_back(port);
    else
      producers.push_back(port);
    auto desc = cast<DictionaryAttr>(binding.getAs<ArrayAttr>(side)[pos]);
    return json::Object{{"probe", int64_t(id)}, {"type", desc.getAs<StringAttr>("type").str()},
                        {"position", desc.getAs<IntegerAttr>("position").getInt()}, {"direction", side.str()},
                        {"since", int64_t(app.getSince())}, {"family", op->getName().getStringRef().str()},
                        {"leaf", last.getAs<StringAttr>("opcode").str()}, {"guard", program.getAs<StringAttr>("guard").str()}};
  }

  json::Object helpers(Builder &b, DictionaryAttr bindings, size_t probe) {
    Operation *op = &blocks.at(probe)->front();
    auto program = op->getAttrOfType<DictionaryAttr>("program");
    auto leaves = tspc::ir::leafSignatures(b, op);
    if (failed(leaves) || !program)
      throw std::runtime_error("missing helper records");
    DenseMap<Type, std::string> names;
    auto registerTypes = [&](StringRef side, TypeRange types) {
      for (auto [actual, desc] : llvm::zip(types, bindings.getAs<ArrayAttr>(side))) {
        auto type = isa<tspc::kernel::MapOp>(op) ? getElementTypeOrSelf(actual) : actual;
        auto text = cast<DictionaryAttr>(desc).getAs<StringAttr>("type").str();
        if (auto [it, fresh] = names.try_emplace(type, text); !fresh && it->second != text)
          throw std::runtime_error("non-injective logical type mapping");
      }
    };
    registerTypes("inputs", op->getOperandTypes());
    registerTypes("outputs", op->getResultTypes());
    auto print = [&](TypeRange types) {
      json::Array row;
      for (auto type : types)
        row.push_back(names.lookup(type));
      return row;
    };
    json::Array steps;
    for (auto item : *leaves) {
      auto leaf = cast<DictionaryAttr>(item);
      auto signature = cast<FunctionType>(leaf.getAs<TypeAttr>("signature").getValue());
      steps.push_back(json::Array{
          json::Array(leaf.getAs<DenseI64ArrayAttr>("arguments").asArrayRef()),
          print(signature.getInputs()), print(signature.getResults())});
    }
    json::Array results;
    if (auto scalar = program.getAs<IntegerAttr>("result"))
      results.push_back(scalar.getInt());
    else
      results = json::Array(program.getAs<DenseI64ArrayAttr>("results").asArrayRef());
    return json::Object{{"revision", program.getAs<IntegerAttr>("revision").getInt()},
                        {"steps", std::move(steps)}, {"results", std::move(results)}};
  }

  void exercise(json::Array &actual) {
    for (auto from : producers) {
      int64_t count = 0;
      llvm::SHA256 sha;
      Value result = from.op->getResult(from.index);
      for (auto to : consumers[result.getType()]) {
        auto &use = to.op->getOpOperand(to.index);
        auto old = use.get();
        if (failed(tspc::ir::bindUse(use, result)))
          continue;
        auto observed = dyn_cast<OpResult>(use.get());
        if (observed && observed == result) {
          auto owner = observed.getOwner();
          auto source = tspc::ir::sourceResult(owner, observed.getResultNumber());
          auto slots = use.getOwner()->getAttrOfType<DictionaryAttr>("tsp.slots").getAs<DenseI64ArrayAttr>("inputs");
          auto target = llvm::find(slots.asArrayRef(), int64_t(use.getOperandNumber())) - slots.asArrayRef().begin();
          uint8_t bytes[16];
          llvm::support::endian::write32le(bytes, identities.at(owner));
          llvm::support::endian::write32le(bytes + 4, source);
          llvm::support::endian::write32le(bytes + 8, identities.at(use.getOwner()));
          llvm::support::endian::write32le(bytes + 12, target);
          sha.update(bytes);
          ++count;
        }
        use.set(old);
      }
      auto &entry = *actual[from.id].getAsObject()->getObject("transport");
      entry["edges"] = count;
      entry["witnesses"] = llvm::toHex(sha.final(), true);
    }
  }
};

json::Value inspect(MLIRContext &ctx, const json::Object &record, Transport &transport, size_t id) {
  auto domain = record.getString("domain").value();
  auto op = record.getString("op").value();
  auto version = record.getInteger("version").value();
  auto *schema = resolve(domain, version, op, "");
  if (!schema)
    throw std::runtime_error("missing schema");
  OpBuilder b(&ctx);
  Location loc = b.getUnknownLoc();
  auto ins = decode(b, *record.getArray("inputs"), "i");
  auto outs = decode(b, *record.getArray("outputs"), "o");
  Block temporary;
  Block &block = record.getString("structured") ? *transport.blocks.emplace_back(std::make_unique<Block>()) : temporary;
  b.setInsertionPointToStart(&block);
  for (Type t : ins.types)
    block.addArgument(t, loc);
  auto app = OnnxOp::create(b, loc, outs.types, block.getArguments(), op, domain, "", version, schema->since_version(),
                            b.getDictionaryAttr({}), b.getDictionaryAttr({}), b.getArrayAttr(ins.names),
                            b.getArrayAttr(outs.names), b.getArrayAttr({}), b.getArrayAttr({}),
                            int64_t(schema->GetNodeDeterminism()), 0);
  auto result = bindings(app, *schema);
  if (!result)
    return nullptr;
  json::Object answer{{"since", schema->since_version()}};
  for (StringRef key : {"inputs", "outputs"}) {
    json::Array positions;
    for (auto field : result.getAs<ArrayAttr>(key)) {
      auto row = cast<DictionaryAttr>(field);
      positions.push_back(json::Array{row.getAs<IntegerAttr>("position").getInt(), row.getAs<IntegerAttr>("formal").getInt(),
                                      row.getAs<StringAttr>("variable").str(), row.getAs<StringAttr>("type").str()});
    }
    answer[key] = std::move(positions);
  }
  if (record.getString("structured"))
    answer["transport"] = transport.project(id, record, b, app, result);
  if (record.getBoolean("helpers").value_or(false))
    answer["helpers"] = transport.helpers(b, result, id);
  return answer;
}
} // namespace

int main() {
  auto data = llvm::MemoryBuffer::getSTDIN();
  if (!data)
    return 2;
  auto cases = json::parse((*data)->getBuffer());
  if (!cases) {
    llvm::errs() << llvm::toString(cases.takeError()) << "\n";
    return 2;
  }
  MLIRContext context;
  context.getOrLoadDialect<SourceDialect>();
  context.getOrLoadDialect<tspc::kernel::KernelDialect>();
  Transport transport;
  json::Array actual;
  for (const auto &item : *cases->getAsArray()) {
    try {
      actual.push_back(inspect(context, *item.getAsObject(), transport, actual.size()));
    } catch (const std::exception &e) {
      actual.push_back(json::Object{{"error", e.what()}});
    }
  }
  transport.exercise(actual);
  llvm::outs() << json::Value(std::move(actual)) << "\n";
}
