// Logical serving operations have one contract across both frontends.
#include "SemanticAnalysis.h"
#include "tspc/Source/Stable.h"
#include "mlir/IR/Builders.h"

using namespace mlir;
namespace tspc::ir {
LogicalResult Propagation::serving(Operation *op, source::ServingCall call) {
  auto name = call.name;
  auto shape = [&](unsigned i) -> const std::optional<Extents> & { return at(op->getOperand(i)).shape; };
  Builder b(module);
  NamedAttrList rule;
  rule.set("node", b.getI64IntegerAttr(index.nodes.at(op)));
  rule.set("operation", b.getStringAttr(name));
  if (name.starts_with("quantized_linear")) {
    auto domain = name == "quantized_linear" ? "fixed" : name.ends_with("_groupwise") ? "group" : "row";
    rule.set("activation_domain", b.getStringAttr(domain));
    rule.set("group_size", call.attributes.get("group_size"));
    rule.set("rounding", b.getStringAttr("nearest-even"));
    rule.set("clip", b.getDenseI64ArrayAttr({-127, 127}));
    rule.set("accumulator", b.getStringAttr("i32-wrap"));
    rule.set("group_order", b.getStringAttr("ascending"));
    rule.set("reciprocal", b.getStringAttr(name == "quantized_linear" ? "supplied" : "square-rsqrt-f32"));
    rule.set("scale_order", b.getStringAttr("weight-then-activation"));
  } else if (name == "topk_mask" || name == "vocab_argmax") {
    rule.set("order", b.getStringAttr("value-then-lower-index"));
  }
  facts.decisions.push_back(rule.getDictionary(module.getContext()));
  if (!shape(0))
    return success();
  Extents result = *shape(0);
  if (name.starts_with("quantized_linear")) {
    if (!shape(1))
      return success();
    result.back() = shape(1)->front();
  } else if (name == "read_rows") {
    if (!shape(1))
      return success();
    result = *shape(1);
    result.push_back(shape(0)->back());
  } else if (name == "state_read") {
    if (!shape(1))
      return success();
    result.front() = shape(1)->front();
  } else if (name == "vocab_argmax") {
    result.back() = 2;
  }
  return refine(op->getResult(0), result);
}
} // namespace tspc::ir
