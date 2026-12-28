// Region contracts. Body parameters describe all iterations. Never specialize
// an iteration parameter solely from a concrete initial invocation.
#include "SemanticAnalysis.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/Builders.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult Propagation::join(Value result, Value left, Value right) {
  auto &out = at(result);
  const auto &a = at(left);
  const auto &b = at(right);
  if (a.integers && b.integers)
    out.integers = IntegerBounds{std::min(a.integers->min, b.integers->min),
                                 std::max(a.integers->max, b.integers->max)};
  if (a.constant && a.constant == b.constant)
    out.constant = a.constant;
  if (!a.shape || !b.shape || a.shape->size() != b.shape->size())
    return success();
  Extents joined = *a.shape;
  for (auto [i, dim] : llvm::enumerate(*b.shape))
    if (joined[i] != dim)
      joined[i] = unknownExtent;
  return refine(result, joined);
}

LogicalResult Propagation::regions(source::OnnxOp op) {
  StringRef kind = op.getKind();
  if (kind == "If" && op.getDomain().empty()) {
    if (op->getNumRegions() != 2)
      return op.emitError("expected two conditional branches");
    auto &left = op.getRegion(0).front(), &right = op.getRegion(1).front();
    if (left.getNumArguments() || right.getNumArguments() ||
        left.back().getNumOperands() != op.getNumResults() || right.back().getNumOperands() != op.getNumResults())
      return op.emitError("invalid If branch signature");
    guard(op, "select-branch");
    for (auto [v, l, r] : llvm::zip(op.getResults(), left.back().getOperands(), right.back().getOperands()))
      if (failed(join(v, l, r)))
        return failure();
    return success();
  }
  if (op.getDomain() == "ai.onnx.preview" && kind == "FlexAttention") {
    if (op.getNumOperands() != 3)
      return op.emitError("expected three FlexAttention operands");
    const auto &q = at(op.getOperand(0)).shape;
    const auto &k = at(op.getOperand(1)).shape;
    if (!q || !k || q->size() != 4 || k->size() != 4)
      return success();
    Extents scores{(*q)[0], (*q)[1], (*q)[2], (*k)[2]};
    for (Region &region : op->getRegions()) {
      if (!region.hasOneBlock() || region.front().getNumArguments() != 1)
        return op.emitError("invalid FlexAttention modifier signature");
      if (failed(refine(region.front().getArgument(0), scores)))
        return failure();
    }
    const auto &v = at(op.getOperand(2)).shape;
    if (v && v->size() == 4 && op.getNumResults() == 1)
      if (failed(refine(op.getResult(0), {(*q)[0], (*q)[1], (*q)[2], (*v)[3]})))
        return failure();
    return success();
  }
  bool loop = kind == "Loop";
  if (!op.getDomain().empty() || (!loop && kind != "Scan"))
    return success();
  if (op->getNumRegions() != 1)
    return op.emitError("expected a single recurrent body");
  auto &body = op.getRegion(0).front();
  auto yields = body.back().getOperands();
  auto inputs = op->getAttrOfType<DictionaryAttr>("tsp.slots").getAs<DenseI64ArrayAttr>("inputs");
  int64_t count = loop ? 0 : source::integerAttribute(op, "num_scan_inputs").value_or(-1);
  int64_t skip = loop ? 2 : op.getSince() == 8 ? 1 : 0;
  int64_t carries = int64_t(inputs.size()) - skip - count;
  if (count < 0 || carries < 0 || carries > op.getNumResults() ||
      yields.size() != op.getNumResults() + unsigned(loop) ||
      body.getNumArguments() != unsigned(carries + count + (loop ? 2 : 0)))
    return op.emitError("invalid recurrent body signature");
  Builder b(module);
  NamedAttrList contract;
  contract.set("node", b.getI64IntegerAttr(index.nodes.at(op)));
  contract.set("rule", b.getStringAttr(loop ? "loop-carry" : "scan-order"));
  contract.set("carries", b.getI64IntegerAttr(carries));
  contract.set("inputs", inputs);
  contract.set("yields", b.getI64IntegerAttr(yields.size()));
  // The invariant consists of the body's abstract input domain, joined
  // with any declared constraints. Use the hull of entry and backedge for
  // the public result so zero trips never disappear from the contract.
  for (int64_t i = 0; i < carries; ++i) {
    int64_t source = inputs[i + skip];
    if (source < 0)
      return op.emitError("missing initial carried value");
    Value first = op.getOperand(source), step = yields[i + unsigned(loop)];
    if (!loop && op.getSince() >= 9) {
      if (const auto &carried = at(first).shape) {
        if (failed(refine(body.getArgument(i), *carried)))
          return failure();
      }
    }
    if (failed(join(op.getResult(i), first, step)))
      return failure();
  }

  int64_t length = unknownExtent;
  if (!loop && op.getSince() >= 9) {
    for (StringRef key : {"scan_input_axes", "scan_output_axes", "scan_input_directions", "scan_output_directions"}) {
      int64_t arity = key.starts_with("scan_input") ? count : op.getNumResults() - carries;
      auto numbers = source::integerArray(op, key).value_or(SmallVector<int64_t>(arity, 0));
      if (numbers.size() != uint64_t(arity) || (key.ends_with("directions") &&
          llvm::any_of(numbers, [](int64_t i) { return i != 0 && i != 1; })))
        return op.emitError("invalid Scan traversal ") << key;
      contract.set(key, b.getDenseI64ArrayAttr(numbers));
    }
    auto axes = cast<DenseI64ArrayAttr>(contract.get("scan_input_axes"));
    for (int64_t i = 0; i < count; ++i) {
      int64_t srcIdx = inputs[skip + carries + i];
      if (srcIdx < 0)
        continue;
      auto input = at(op.getOperand(srcIdx)).shape;
      if (!input)
        continue;
      int64_t rank = input->size(), axis = axes[i] < 0 ? axes[i] + rank : axes[i];
      if (axis < 0 || axis >= rank)
        return op.emitError("invalid Scan input axis");
      int64_t n = (*input)[axis];
      if (n >= 0 && length >= 0 && n != length)
        return op.emitError("conflicting Scan sequence lengths");
      if (n >= 0)
        length = n;
      Extents sliceShape = *input;
      sliceShape.erase(sliceShape.begin() + axis);
      if (failed(refine(body.getArgument(carries + i), sliceShape)))
        return failure();
    }
  }
  facts.guards.push_back(contract.getDictionary(module.getContext()));
  if (!loop && op.getSince() == 8)
    return success();
  for (int64_t i = carries; i < op.getNumResults(); ++i) {
    const auto &item = at(yields[i + unsigned(loop)]);
    if (!item.shape)
      continue;
    auto shape = *item.shape;
    int64_t axis = loop ? 0 : cast<DenseI64ArrayAttr>(contract.get("scan_output_axes"))[i - carries];
    if (axis < 0)
      axis += int64_t(shape.size() + 1);
    if (axis < 0 || size_t(axis) > shape.size())
      return op.emitError("invalid Scan output axis");
    shape.insert(shape.begin() + axis, length);
    if (failed(refine(op.getResult(i), shape)))
      return failure();
  }
  return success();
}
} // namespace tspc::ir

namespace tspc::ir {
// Both public two-region conditionals return exactly the selected tuple.
// In a while loop the test sees each new tuple, including the initial one.
// Torch additionally passes trailing invariants to both bodies.
LogicalResult Propagation::control(Operation *op, bool branch) {
  if (op->getNumRegions() != 2 || !op->getRegion(0).hasOneBlock() || !op->getRegion(1).hasOneBlock())
    return op->emitError("invalid control regions");
  auto &leftBlock = op->getRegion(0).front();
  auto &rightBlock = op->getRegion(1).front();
  auto a = leftBlock.back().getOperands();
  auto b = rightBlock.back().getOperands();
  size_t count = op->getNumResults();
  if (b.size() != count || a.size() != (branch ? count : 1) ||
      op->getNumOperands() < (branch ? 1 : count))
    return op->emitError("control result arity mismatch");
  if (branch) {
    guard(op, "select-branch");
    size_t forwarded = op->getNumOperands() - 1;
    for (Block *arm : {&leftBlock, &rightBlock}) {
      if (arm->getNumArguments() == forwarded) {
        for (size_t i = 0; i < forwarded; ++i) {
          if (const auto &s = at(op->getOperand(1 + i)).shape)
            if (failed(refine(arm->getArgument(i), *s)))
              return failure();
        }
      }
    }
  } else {
    Builder builder(module);
    facts.guards.push_back(builder.getDictionaryAttr({
        builder.getNamedAttr("node", builder.getI64IntegerAttr(index.nodes.at(op))),
        builder.getNamedAttr("rule", builder.getStringAttr("loop-carry")),
        builder.getNamedAttr("carries", builder.getI64IntegerAttr(count)),
        builder.getNamedAttr("invariants", builder.getI64IntegerAttr(op->getNumOperands() - count)),
        builder.getNamedAttr("predicate", builder.getI64IntegerAttr(index.ids.at(a.front())))}));
    size_t total = op->getNumOperands();
    for (size_t i = 0; i < count; ++i) {
      if (failed(join(op->getResult(i), op->getOperand(i), b[i])))
        return failure();
      if (const auto &invariant = at(op->getResult(i)).shape) {
        for (Block *blk : {&leftBlock, &rightBlock})
          if (i < blk->getNumArguments())
            if (failed(refine(blk->getArgument(i), *invariant)))
              return failure();
      }
    }
    for (size_t k = count; k < total; ++k) {
      if (const auto &invShape = at(op->getOperand(k)).shape) {
        for (Block *blk : {&leftBlock, &rightBlock})
          if (k < blk->getNumArguments())
            if (failed(refine(blk->getArgument(k), *invShape)))
              return failure();
      }
    }
    return success();
  }
  for (auto [i, result] : llvm::enumerate(op->getResults()))
    if (failed(join(result, branch ? a[i] : op->getOperand(i), b[i])))
      return failure();
  return success();
}
} // namespace tspc::ir
