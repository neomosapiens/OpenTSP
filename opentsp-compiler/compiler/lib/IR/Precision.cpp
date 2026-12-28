// Value policy is computed independently of layout. Decision dependencies
// flow backwards through SSA, region arguments, yields and carried edges.
#include "SemanticAnalysis.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
namespace tspc::ir {
namespace {
struct DecisionSlice {
  Propagation &analysis;
  SmallVector<Value> pending;
  DenseMap<Value, SmallVector<Value, 2>> bindings;

  void visit(Value value) {
    auto &fact = analysis.at(value);
    if (!fact.sensitive) {
      fact.sensitive = true;
      pending.push_back(value);
    }
  }

  void roots(Operation *op) {
    if (auto call = source::ServingCall::read(op)) {
      auto name = call->name;
      if (name == "topk_mask" || name == "vocab_argmax" || name.starts_with("quantized_linear")) {
        for (Value arg : op->getOperands())
          visit(arg);
        if (!name.starts_with("quantized_linear"))
          visit(op->getResult(0));
      }
      if (name == "read_rows" || name == "state_read")
        visit(op->getOperand(1));
      if (name.starts_with("paged_attention")) {
        visit(op->getOperand(3));
        visit(op->getOperand(4));
      }
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto target = analysis.module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (!target || target.isExternal())
        return;
      for (auto [arg, actual] : llvm::zip(target.getArguments(), call.getOperands()))
        bindings[arg].push_back(actual);
      for (auto [result, source] : llvm::zip(call.getResults(), target.front().back().getOperands()))
        bindings[result].push_back(source);
    }
    auto torch = dyn_cast<source::TorchOp>(op);
    auto name = torch ? torch.getTarget() : op->getName().getStringRef();
    if (name == "torch.ops.higher_order.cond" || name == "stablehlo.if")
      visit(op->getOperand(0));
    if (name == "torch.ops.higher_order.while_loop" || name == "stablehlo.while")
      visit(op->getRegion(0).front().back().getOperand(0));
    // Discrete conversions can change an exact public value at a rounding
    // boundary, even if the result never reaches a control or index operand.
    auto call = dyn_cast<source::OnnxOp>(op);
    bool conversion = (call && call.getDomain().empty() &&
                       (call.getKind() == "Cast" || call.getKind() == "CastLike")) ||
                      name == "stablehlo.convert" || (torch && name.starts_with("torch.ops.aten._to_copy."));
    for (Value v : op->getResults()) {
      auto element = getElementTypeOrSelf(v);
      if ((conversion && element.isIntOrIndex()) ||
          ((torch || name == "stablehlo.compare") && element.isInteger(1)))
        visit(v);
    }

    if (torch) {
      StringRef stem = name;
      if (stem.consume_front("torch.ops.aten.")) {
        auto base = stem.split('.').first;
        bool allIo = llvm::StringSwitch<bool>(base)
            .Cases({"argmax", "argmin", "topk", "nonzero", "sort", "argsort", "round", "floor",
                    "ceil", "trunc", "sign", "isnan", "isinf", "isfinite", "eq", "ne", "lt",
                    "le", "gt", "ge", "unique", "unique_consecutive", "_unique", "_unique2",
                    "bucketize", "searchsorted", "kthvalue", "mode", "median",
                    "max_pool1d_with_indices", "max_pool2d_with_indices", "max_pool3d_with_indices"}, true)
            .Default(false);
        if (!allIo && (base == "max" || base == "min") && op->getNumResults() >= 2)
          allIo = true;
        if (allIo) {
          for (Value arg : op->getOperands())
            visit(arg);
          for (Value res : op->getResults())
            visit(res);
          return;
        }
        bool indexLike = llvm::StringSwitch<bool>(base)
            .Cases({"gather", "index_select", "embedding", "where", "masked_select", "masked_fill",
                    "masked_fill_", "scatter", "scatter_", "scatter_add", "scatter_add_",
                    "index_copy", "index_copy_", "index_add", "index_add_", "index", "index_put",
                    "index_put_"}, true)
            .Default(false);
        if (indexLike) {
          for (Attribute entry : torch.getBindings()) {
            auto d = dyn_cast<DictionaryAttr>(entry);
            auto paramName = d ? d.getAs<StringAttr>("name") : StringAttr();
            auto span = d ? d.getAs<DenseI64ArrayAttr>("operands") : DenseI64ArrayAttr();
            if (!paramName || !span || span.size() != 2)
              continue;
            StringRef p = paramName.getValue();
            if (p == "index" || p == "indices" || p == "mask" || p == "condition") {
              int64_t start = span[0], cnt = span[1];
              for (int64_t k = 0; k < cnt; ++k)
                if (start + k >= 0 && start + k < int64_t(op->getNumOperands()))
                  visit(op->getOperand(start + k));
            }
          }
        } else if ((base == "_assert_scalar" || base == "_assert_async" ||
                    base == "sym_constrain_range_for_size") && op->getNumOperands() > 0) {
          visit(op->getOperand(0));
        }
      }
      return;
    }

    if (name.starts_with("stablehlo.")) {
      bool allIo = llvm::StringSwitch<bool>(name)
          .Cases({"stablehlo.compare", "stablehlo.floor", "stablehlo.ceil",
                  "stablehlo.round_nearest_even", "stablehlo.round_nearest_afz",
                  "stablehlo.sign", "stablehlo.is_finite", "stablehlo.sort",
                  "stablehlo.uniform_quantize"}, true)
          .Default(false);
      if (allIo) {
        for (Value arg : op->getOperands())
          visit(arg);
        for (Value res : op->getResults())
          visit(res);
      } else if (name == "stablehlo.select" || name == "stablehlo.case" || name == "stablehlo.select_and_scatter") {
        if (op->getNumOperands() > 0)
          visit(op->getOperand(0));
      } else if (name == "stablehlo.gather" || name == "stablehlo.dynamic_gather" ||
                 name == "stablehlo.torch_index_select") {
        if (op->getNumOperands() > 1)
          visit(op->getOperand(1));
      } else if (name == "stablehlo.dynamic_slice") {
        for (Value v : op->getOperands().drop_front(1))
          visit(v);
      } else if (name == "stablehlo.dynamic_update_slice" || name == "stablehlo.dynamic_pad") {
        if (op->getNumOperands() > 2)
          for (Value v : op->getOperands().drop_front(2))
            visit(v);
      } else if (name == "stablehlo.scatter") {
        size_t pos = op->getNumResults();
        if (pos < op->getNumOperands())
          visit(op->getOperand(pos));
      } else if ((name == "stablehlo.dynamic_reshape" || name == "stablehlo.dynamic_broadcast_in_dim" ||
                  name == "stablehlo.dynamic_iota") && op->getNumOperands() > 0) {
        visit(op->getOperands().back());
      }
      return;
    }

    if (!call || !call.getDomain().empty())
      return;

    auto slotsAttr = op->getAttrOfType<DictionaryAttr>("tsp.slots");
    auto inSlots = slotsAttr ? slotsAttr.getAs<DenseI64ArrayAttr>("inputs") : DenseI64ArrayAttr();
    auto outSlots = slotsAttr ? slotsAttr.getAs<DenseI64ArrayAttr>("outputs") : DenseI64ArrayAttr();
    auto slotIn = [&](size_t pos) -> Value {
      if (inSlots && pos < size_t(inSlots.size()) && inSlots[pos] >= 0 && inSlots[pos] < int64_t(op->getNumOperands()))
        return op->getOperand(inSlots[pos]);
      if (!inSlots && pos < op->getNumOperands())
        return op->getOperand(pos);
      return {};
    };
    auto slotOut = [&](size_t pos) -> Value {
      if (outSlots && pos < size_t(outSlots.size()) && outSlots[pos] >= 0 && outSlots[pos] < int64_t(op->getNumResults()))
        return op->getResult(outSlots[pos]);
      if (!outSlots && pos < op->getNumResults())
        return op->getResult(pos);
      return {};
    };
    auto mark = [&](Value v) {
      if (v)
        visit(v);
    };

    StringRef kind = call.getKind();
    int64_t opset = call.getOpset();
    if (llvm::StringSwitch<bool>(kind)
            .Cases({"QuantizeLinear", "DynamicQuantizeLinear", "TopK", "ArgMax", "ArgMin", "Hardmax",
                    "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "NonZero",
                    "NonMaxSuppression", "Unique", "Round", "Floor", "Ceil", "Sign", "IsNaN",
                    "IsInf", "Bernoulli", "Multinomial"}, true)
            .Default(false)) {
      for (Value arg : op->getOperands())
        visit(arg);
      for (Value value : op->getResults())
        visit(value);
    } else if (kind == "MaxPool") {
      if (Value indices = slotOut(1)) {
        mark(slotIn(0));
        visit(indices);
      }
    } else if (kind == "Gather" || kind == "GatherElements" || kind == "GatherND" ||
               kind == "Scatter" || kind == "ScatterElements" || kind == "ScatterND" ||
               kind == "SequenceAt" || kind == "Compress" || kind == "GridSample" ||
               kind == "MaxRoiPool" || kind == "Upsample" ||
               (kind == "SequenceErase" && op->getNumOperands() == 2)) {
      mark(slotIn(1));
    } else if (kind == "Where" || kind == "If" || kind == "ConstantOfShape") {
      mark(slotIn(0));
    } else if (kind == "OneHot") {
      mark(slotIn(0));
      mark(slotIn(1));
    } else if (kind == "Range") {
      for (Value arg : op->getOperands())
        visit(arg);
    } else if (kind == "Reshape" || kind == "Expand" || kind == "Tile" || kind == "Trilu" ||
               kind == "CenterCropPad" || kind == "Resize" ||
               (kind == "Slice" && opset >= 10) || (kind == "Split" && opset >= 13)) {
      size_t limit = inSlots ? inSlots.size() : op->getNumOperands();
      for (size_t pos = 1; pos < limit; ++pos)
        mark(slotIn(pos));
    } else if (kind == "Pad" && opset >= 11) {
      mark(slotIn(1));
      mark(slotIn(3));
    } else if (kind == "RoiAlign" || kind == "MaxUnpool") {
      mark(slotIn(1));
      mark(slotIn(2));
    } else if (kind == "Loop") {
      mark(slotIn(0));
      mark(slotIn(1));
      visit(op->getRegion(0).front().back().getOperand(0));
    }
  }

  void solve() {
    for (Operation *op : analysis.index.operations)
      roots(op);
    for (auto &access : analysis.facts.state)
      if (access.before != access.after)
        for (Value operand : analysis.index.operations[access.node]->getOperands())
          visit(operand);
    while (!pending.empty()) {
      Value value = pending.pop_back_val();
      auto mapped = bindings.find(value);
      if (mapped != bindings.end())
        for (Value actual : mapped->second)
          visit(actual);
      if (auto arg = dyn_cast<BlockArgument>(value)) {
        auto *parent = arg.getOwner()->getParentOp();
        if (isa<func::FuncOp>(parent))
          continue;
        auto torch = dyn_cast<source::TorchOp>(parent);
        auto name = torch ? torch.getTarget() : parent->getName().getStringRef();
        if (name == "torch.ops.higher_order.while_loop" || name == "stablehlo.while") {
          unsigned i = arg.getArgNumber();
          visit(parent->getOperand(i));
          if (i < parent->getNumResults())
            visit(parent->getRegion(1).front().back().getOperand(i));
          continue;
        }
        // The body arguments may come from invocation inputs or a prior
        // iteration. Follow both, including the backedge into this body.
        for (auto input : parent->getOperands())
          visit(input);
        for (auto yield : arg.getOwner()->back().getOperands())
          visit(yield);
        continue;
      }
      auto result = cast<OpResult>(value);
      auto *producer = result.getOwner();
      for (auto arg : producer->getOperands())
        visit(arg);
      unsigned ordinal = result.getResultNumber();
      if (auto call = dyn_cast<source::OnnxOp>(producer))
        ordinal += call.getDomain().empty() && call.getKind() == "Loop";
      for (Region &r : producer->getRegions())
        for (Block &block : r)
          if (!block.empty() && ordinal < block.back().getNumOperands())
            visit(block.back().getOperand(ordinal));
    }
  }
};
} // namespace

void Propagation::precision() {
  for (Value v : index.values)
    at(v).exact = getElementTypeOrSelf(v).isIntOrIndex();
  DecisionSlice{*this, {}, {}}.solve();
}

LogicalResult Propagation::quantization(source::OnnxOp op) {
  bool quantize = op.getKind() == "QuantizeLinear";
  auto code = getElementTypeOrSelf(quantize ? op.getResult(0) : op.getOperand(0));
  Builder b(module);
  NamedAttrList rule;
  rule.set("node", b.getI64IntegerAttr(index.nodes.at(op)));
  rule.set("code", TypeAttr::get(code));
  rule.set("scale", b.getI64IntegerAttr(index.ids.at(op.getOperand(1))));
  rule.set("zero_point", b.getI64IntegerAttr(op.getNumOperands() > 2 ? index.ids.at(op.getOperand(2)) : -1));
  rule.set("axis", b.getI64IntegerAttr(source::integerAttribute(op, "axis").value_or(1)));
  rule.set("block", b.getI64IntegerAttr(source::integerAttribute(op, "block_size").value_or(0)));
  if (quantize) {
    rule.set("rounding", b.getStringAttr("nearest-even"));
    rule.set("saturate", b.getBoolAttr(isa<IntegerType>(code) ||
                                        source::integerAttribute(op, "saturate").value_or(1)));
  }
  facts.decisions.push_back(rule.getDictionary(module.getContext()));
  const auto &shape = at(op.getOperand(0)).shape;
  return shape ? refine(op.getResult(0), *shape) : success();
}
} // namespace tspc::ir
