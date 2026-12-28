// Container contents are ordered logical definition IDs. A known empty
// container is distinct from an unknown membership or an empty tensor.
#include "SemanticAnalysis.h"
#include "tspc/Source/Import.h"

using namespace mlir;
namespace tspc::ir {
namespace {
std::optional<int64_t> position(ValueFacts &index, int64_t size, bool insert) {
  if (!index.constant || index.constant->size() != 1)
    return std::nullopt;
  int64_t pos = index.constant->front();
  if (pos < -size || pos >= size + int64_t(insert))
    return std::nullopt;
  return pos < 0 ? pos + size : pos;
}
} // namespace

LogicalResult Propagation::copyFacts(Value result, const ValueFacts &from) {
  auto &output = at(result);
  if (from.shape && failed(refine(result, *from.shape)))
    return failure();
  output.members = from.members;
  output.integers = from.integers;
  output.constant = from.constant;
  return success();
}

LogicalResult Propagation::container(source::OnnxOp call) {
  auto kind = call.getKind();
  Value result = call.getResult(0);
  auto &out = at(result);
  auto input = [&](int i) -> ValueFacts & { return at(call.getOperand(i)); };
  if (kind == "SequenceEmpty" || kind == "SequenceConstruct" || kind == "Optional") {
    auto &ids = out.members.emplace();
    for (auto operand : call.getOperands())
      ids.push_back(index.ids.at(operand));
    return success();
  }
  if (!call.getNumOperands())
    return success();
  const auto &source = input(0);
  const auto &ids = source.members;
  if (kind == "OptionalGetElement" || kind == "OptionalHasElement") {
    bool wrapped = isa<source::OptionalType>(call.getOperand(0).getType());
    if (kind == "OptionalHasElement") {
      if (!wrapped || ids)
        out.constant = Extents{int64_t(!wrapped || !ids->empty())};
      return refine(result, {});
    }
    if (!wrapped)
      return copyFacts(result, source);
    if (ids && !ids->empty())
      return copyFacts(result, facts.values[ids->front()]);
    guard(call, "optional-present");
    return success();
  }
  if (kind == "SequenceLength") {
    if (ids) {
      auto count = int64_t(ids->size());
      out.constant = Extents{count};
      out.integers = IntegerBounds{count, count};
    }
    return refine(result, {});
  }
  if (!ids) {
    guard(call, kind == "ConcatFromSequence" ? "sequence-shape" : "sequence-position");
    return success();
  }
  int64_t count = ids->size();
  if (kind == "SequenceErase" || kind == "SequenceInsert") {
    bool insert = kind == "SequenceInsert";
    unsigned posArg = insert ? 2 : 1;
    auto pos = call.getNumOperands() > posArg ? position(input(posArg), count, insert)
                                               : std::optional<int64_t>(count - int64_t(!insert));
    if (!pos || *pos < 0) {
      guard(call, "sequence-position");
      return success();
    }
    auto &values = out.members.emplace(*ids);
    if (insert)
      values.insert(values.begin() + *pos, index.ids.at(call.getOperand(1)));
    else
      values.erase(values.begin() + *pos);
    return success();
  }
  if (kind == "SequenceAt") {
    if (auto pos = position(input(1), count, false))
      return copyFacts(result, facts.values[(*ids)[*pos]]);
    guard(call, "sequence-position");
    if (ids->empty())
      return success();
    // A dynamic read only has those dimensions common to every member.
    auto common = facts.values[ids->front()].shape;
    for (auto id : *ids) {
      const auto &candidate = facts.values[id].shape;
      if (!candidate || !common || candidate->size() != common->size())
        return success();
      for (auto [axis, extent] : llvm::enumerate(*candidate))
        if (extent != (*common)[axis])
          (*common)[axis] = unknownExtent;
    }
    return refine(result, *common);
  }
  if (kind == "ConcatFromSequence" && !ids->empty()) {
    SmallVector<Value> items;
    for (auto id : *ids)
      items.push_back(index.values[id]);
    return concatenate(call, items);
  }
  guard(call, "sequence-shape");
  return success();
}
} // namespace tspc::ir
