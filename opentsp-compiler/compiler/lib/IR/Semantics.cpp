#include "SemanticAnalysis.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult Propagation::initialize(func::FuncOp entry, ArrayRef<InputShape> inputs,
                                      const ShapeFacts &declared) {
  facts.values.resize(index.values.size());
  for (Value v : index.values) {
    auto t = dyn_cast<ShapedType>(v.getType());
    if (t && t.hasRank()) {
      auto &shape = at(v).shape.emplace();
      for (auto d : t.getShape())
        shape.push_back(ShapedType::isDynamic(d) ? unknownExtent : d);
    }
  }
  facts.bindings.assign(inputs.begin(), inputs.end());
  llvm::sort(facts.bindings, [](auto &x, auto &y) { return x.ordinal < y.ordinal; });
  int64_t previous = -1;
  for (const auto &binding : facts.bindings) {
    int64_t i = binding.ordinal;
    if (i < 0 || i >= entry.getNumArguments())
      return module.emitError("invalid input ordinal ") << i;
    if (previous == i)
      return module.emitError("duplicate input ordinal ") << i;
    previous = i;
    Value arg = entry.getArgument(i);
    auto &shape = at(arg).shape;
    if (!isa<ShapedType>(arg.getType()) || (shape && shape->size() != binding.shape.size()))
      return module.emitError("invalid rank for input ") << i;
    for (auto [axis, actual] : llvm::enumerate(binding.shape)) {
      if (actual < 0)
        return module.emitError("negative dimension on input ") << i;
      if (shape && (*shape)[axis] >= 0 && (*shape)[axis] != actual)
        return module.emitError("fixed dimension differs at input ") << i << " axis " << axis;
    }
    shape = binding.shape;
  }

  if (failed(solveAffineInputs(module, entry, index, facts)))
    return failure();

  // Keep the two binding sites in diagnostics even when standard broadcast
  // would otherwise accept the two values. Anonymous axes have no name.
  if (auto constraints = module->getAttrOfType<ArrayAttr>("tsp.constraints"))
    for (Attribute record : constraints) {
      auto constraint = cast<DictionaryAttr>(record);
      auto name = constraint.getAs<StringAttr>("symbol").getValue();
      DenseI64ArrayAttr origin;
      int64_t known = unknownExtent;
      for (auto item : constraint.getAs<ArrayAttr>("axes")) {
        auto pos = cast<DenseI64ArrayAttr>(item);
        int64_t d = (*at(entry.getArgument(pos[0])).shape)[pos[1]];
        if (d == unknownExtent)
          continue;
        if (origin && d != known)
          return module.emitError("conflicting symbol ") << name << " at input " << origin[0] << " axis "
                 << origin[1] << " (" << known << ") and input " << pos[0] << " axis " << pos[1] << " (" << d << ")";
        origin = pos;
        known = d;
      }
    }

  DenseMap<int64_t, int64_t> known;
  for (const auto &d : declared.dimensions) {
    int64_t actual = (*facts.values[d.value].shape)[d.axis];
    if (actual == unknownExtent && d.min == d.max)
      actual = d.min;
    if (actual == unknownExtent)
      continue;
    if (actual < d.min || actual > d.max || actual % d.multiple)
      return module.emitError("extent outside declared bounds at value ") << d.value << " axis " << d.axis;
    auto inserted = known.try_emplace(d.representative, actual);
    if (!inserted.second && inserted.first->second != actual) {
      auto error = module.emitError("conflicting equal dimensions at value ") << d.value << " axis " << d.axis;
      for (auto name : declared.names.lookup(d.representative))
        error << " symbol " << name.getValue();
      return failure();
    }
  }
  for (const auto &d : declared.dimensions) {
    auto it = known.find(d.representative);
    if (it != known.end())
      (*facts.values[d.value].shape)[d.axis] = it->second;
  }
  return success();
}

LogicalResult Propagation::refine(Value result, ArrayRef<int64_t> derived) {
  auto &shape = at(result).shape;
  if (!shape) {
    shape = Extents(derived);
    return success();
  }
  if (shape->size() != derived.size())
    return emitError(result.getLoc(), "result rank contradicts semantic transfer");
  for (auto [axis, dim] : llvm::enumerate(derived)) {
    if (dim == unknownExtent)
      continue;
    int64_t &bound = (*shape)[axis];
    if (bound != unknownExtent && bound != dim)
      return emitError(result.getLoc(), "result dimension contradicts semantic transfer at axis ") << axis;
    bound = dim;
  }
  return success();
}

void Propagation::guard(Operation *op, StringRef kind) {
  Builder b(module);
  facts.guards.push_back(b.getDictionaryAttr({b.getNamedAttr("node", b.getI64IntegerAttr(index.nodes.at(op))),
                                              b.getNamedAttr("rule", b.getStringAttr(kind))}));
}

LogicalResult Propagation::broadcast(Operation *op) {
  Extents out;
  bool residual = false;
  for (Value value : op->getOperands()) {
    const auto &shape = at(value).shape;
    if (!shape) {
      guard(op, "broadcast");
      return success();
    }
    if (out.size() < shape->size())
      out.insert(out.begin(), shape->size() - out.size(), 1);
    for (auto [axis, extent] : llvm::enumerate(*shape)) {
      int64_t &d = out[out.size() - shape->size() + axis];
      // For unknown vs d != 1 both legal resolutions, 1 and d, give d.
      // Do not use max(a, b) here. Broadcast(0, 1) is zero.
      residual |= extent == unknownExtent;
      if (d == 1 || (d == unknownExtent && extent != 1))
        d = extent;
      else if (extent != 1 && extent != unknownExtent && d != extent)
        return op->emitError("incompatible broadcast extents ") << d << " and " << extent;
    }
  }
  if (residual)
    guard(op, "broadcast");
  return refine(op->getResult(0), out);
}

namespace {
DenseI64ArrayAttr record(Builder &b, int64_t ordinal, ArrayRef<int64_t> dims) {
  SmallVector<int64_t> fields{ordinal};
  llvm::append_range(fields, dims);
  return b.getDenseI64ArrayAttr(fields);
}

struct SemanticPass final : PassWrapper<SemanticPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SemanticPass)
  SemanticPass() = default;
  SemanticPass(const SemanticPass &p) : PassWrapper(p) {}
  StringRef getArgument() const override { return "tsp-semantics"; }
  StringRef getDescription() const override { return "Propagate checked source facts under partial input bindings"; }
  Option<std::string> bind{*this, "bind", llvm::cl::desc("Input shapes by ordinal, for example 0:2x3;1:4;2:")};

  LogicalResult run(ModuleOp module) {
    auto program = Program::read(module);
    if (failed(program))
      return failure();
    if (program->level != Level::Semantic)
      return module.emitError("semantic analysis requires IR-0");
    SmallVector<InputShape> inputs;
    SmallVector<StringRef> specs;
    if (!bind.empty())
      StringRef(bind).split(specs, ';');
    for (auto spec : specs) {
      InputShape input;
      if (spec.consumeInteger(10, input.ordinal) || !spec.consume_front(":"))
        return module.emitError("expected input ordinal followed by ':'");
      SmallVector<StringRef> dims;
      if (!spec.empty())
        spec.split(dims, 'x');
      for (auto token : dims) {
        int64_t d;
        if (token.getAsInteger(10, d))
          return module.emitError("invalid input dimension");
        input.shape.push_back(d);
      }
      inputs.push_back(std::move(input));
    }
    auto index = GraphIndex::build(module);
    if (failed(index))
      return failure();
    auto facts = SemanticFacts::infer(module, *index, inputs);
    if (failed(facts))
      return failure();
    module->setAttr("tsp.semantics", facts->encode(module.getContext(), program->revision));
    return success();
  }

  void runOnOperation() override {
    if (failed(run(getOperation())))
      signalPassFailure();
  }
};
} // namespace

FailureOr<SemanticFacts> SemanticFacts::infer(ModuleOp module, const GraphIndex &index,
                                              ArrayRef<InputShape> inputs) {
  if (!index.isCurrent())
    return module.emitError("stale semantic graph");
  auto program = Program::read(module);
  Propagation analysis{module, index, {}, {}};
  auto declared = ShapeFacts::infer(module, index);
  if (failed(program) || failed(declared) || failed(analysis.initialize(program->entry, inputs, *declared)) ||
      failed(analysis.solve(*declared)))
    return failure();
  if (failed(analysis.effects(program->entry)))
    return failure();
  analysis.precision();
  return std::move(analysis.facts);
}

DictionaryAttr SemanticFacts::encode(MLIRContext *context, int64_t revision) const {
  Builder b(context);
  SmallVector<Attribute> records, shapes;
  for (const auto &binding : bindings)
    records.push_back(record(b, binding.ordinal, binding.shape));
  SmallVector<Attribute> bounds, constants, precision, accesses, containers;
  SmallVector<Attribute> communication;
  for (const auto &s : communicators)
    communication.push_back(b.getDenseI64ArrayAttr({s.node, s.communicator, s.before, s.after}));
  for (const auto &s : state)
    accesses.push_back(b.getDenseI64ArrayAttr({s.node, s.slot, s.resource, s.before, s.after}));
  for (auto [id, value] : llvm::enumerate(values)) {
    precision.push_back(b.getDictionaryAttr({
        b.getNamedAttr("value", b.getI64IntegerAttr(id)),
        b.getNamedAttr("mode", b.getStringAttr(value.exact ? "exact" : "strict")),
        b.getNamedAttr("sensitive", b.getBoolAttr(value.sensitive))}));
    if (value.shape)
      shapes.push_back(record(b, id, *value.shape));
    if (value.members)
      containers.push_back(record(b, id, *value.members));
    if (value.constant)
      constants.push_back(record(b, id, *value.constant));
    if (value.integers)
      bounds.push_back(record(b, id, {value.integers->min, value.integers->max}));
  }
  NamedAttrList encoded({b.getNamedAttr("revision", b.getI64IntegerAttr(revision)),
                         b.getNamedAttr("bindings", b.getArrayAttr(records)),
                         b.getNamedAttr("shapes", b.getArrayAttr(shapes)),
                         b.getNamedAttr("integer_bounds", b.getArrayAttr(bounds)),
                         b.getNamedAttr("container_values", b.getArrayAttr(containers)),
                         b.getNamedAttr("integer_values", b.getArrayAttr(constants)),
                         b.getNamedAttr("decisions", b.getArrayAttr(decisions)),
                         b.getNamedAttr("precision", b.getArrayAttr(precision)),
                         b.getNamedAttr("communicator_accesses", b.getArrayAttr(communication)),
                         b.getNamedAttr("state_accesses", b.getArrayAttr(accesses)),
                         b.getNamedAttr("guards", b.getArrayAttr(guards))});
  if (!randomStreams.empty()) {
    SmallVector<Attribute> streams;
    for (int64_t node : randomStreams)
      streams.push_back(b.getDenseI64ArrayAttr({node, node}));
    encoded.set("random_streams", b.getArrayAttr(streams));
  }
  return encoded.getDictionary(context);
}

LogicalResult verifySemantics(ModuleOp module, const GraphIndex &index, const Program &program) {
  auto actual = module->getAttrOfType<DictionaryAttr>("tsp.semantics");
  auto records = actual ? actual.getAs<ArrayAttr>("bindings") : ArrayAttr();
  if (program.level != Level::Semantic || !records)
    return module.emitError("invalid semantic fact envelope");
  SmallVector<InputShape> inputs;
  for (auto record : records) {
    auto fields = dyn_cast<DenseI64ArrayAttr>(record);
    if (!fields || !fields.size())
      return module.emitError("invalid input shape record");
    inputs.push_back({fields[0], Extents(fields.asArrayRef().drop_front())});
  }
  auto derived = SemanticFacts::infer(module, index, inputs);
  if (failed(derived))
    return failure();
  if (derived->encode(module.getContext(), program.revision) != actual)
    return module.emitError("stale semantic facts");
  return success();
}

void registerSemanticPass() { PassRegistration<SemanticPass>(); }
} // namespace tspc::ir
