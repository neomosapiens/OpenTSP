// Preserve non-tensor options, device state effects and collective rank
// contracts while choosing the logical iteration and helper order.
#include "KernelBuilder.h"
#include "tspc/IR/Structured.h"
#include "tspc/Source/Stable.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
namespace tspc::ir {
namespace {
struct Iteration {
  StringRef domain;
  StringRef progress;
};

Iteration iteration(StringRef target) {
  if (target == "torch.ops.higher_order.cond")
    return {"predicate", "select-one-arm"};
  if (target == "torch.ops.higher_order.while_loop")
    return {"condition-body", "advance-iteration"};
  if (target == "_operator.getitem")
    return {"descriptor-and-elements", "select-item"};
  if (target.consume_front("_operator."))
    return llvm::StringSwitch<Iteration>(target)
        .Cases({"ge", "gt", "le", "lt", "eq", "ne", "add", "sub", "mul", "mod",
                "floordiv", "truediv", "pow", "and_", "or_", "not_", "neg"}, Iteration{"scalar", "single-value"})
        .Default(Iteration{});
  if (!target.consume_front("torch.ops.aten."))
    return {};
  auto [name, overload] = target.split('.');
  if (name == "scalar_tensor" && overload == "out")
    return {"write-version", "advance-destination"};
  if (name == "_foreach_add" || name == "_foreach_sub" ||
      name == "_foreach_mul" || name == "_foreach_div") {
    if (overload == "List" || overload == "ScalarList" || overload == "Scalar" ||
        (overload == "Tensor" && name != "_foreach_sub"))
      return {"list-broadcast", "advance-item-then-element"};
    return {};
  }
  // The TorchScript overloads of these names copy containers and combine host scalars.
  if ((name == "copy" && overload != "default" && overload != "out") ||
      (name.starts_with("__") && overload != "Tensor" && overload != "Scalar"))
    return {};
  return llvm::StringSwitch<Iteration>(name)
    .Cases({"add", "sub", "mul", "div", "remainder", "neg", "pow", "exp", "sqrt", "rsqrt",
            "reciprocal", "abs", "sin", "cos", "tanh", "gt", "lt", "le", "ge", "eq", "ne",
            "relu", "sigmoid", "gelu", "silu", "where", "clamp", "clamp_max", "clamp_min", "minimum", "maximum", "log",
            "logical_not", "logical_or", "logical_and", "logical_xor", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
            "__and__", "__or__", "__xor__",
            "to", "_to_copy", "type_as", "copy", "round", "ceil", "floor", "isinf", "isnan", "erf"},
           Iteration{"broadcast", "advance-output"})
    .Cases({"add_", "sub_", "mul_", "div_", "copy_", "fill_", "zero_", "relu_", "detach_"},
           Iteration{"write-version", "advance-destination"})
    .Cases({"unsqueeze", "squeeze", "permute", "transpose", "reshape", "view", "_unsafe_view", "select",
            "slice", "narrow", "t", "expand", "flatten", "detach", "as_strided", "unbind", "split",
            "split_with_sizes", "chunk", "alias"}, Iteration{"strided-view", "advance-offset"})
    .Cases({"clone", "lift_fresh_copy", "cat", "stack", "arange", "scalar_tensor", "repeat", "flip", "contiguous", "zeros",
            "ones", "full", "zeros_like", "ones_like", "full_like", "triu", "tril", "constant_pad_nd"},
           Iteration{"result", "advance-output"})
    .Cases({"mm", "bmm", "matmul", "linear", "addmm", "baddbmm", "einsum"},
           Iteration{"free-and-contracted", "advance-contracted-index"})
    .Cases({"max", "min", "argmax", "argmin", "sum", "mean", "prod", "amin", "amax", "all", "any",
            "softmax", "_softmax", "_log_softmax", "log_softmax", "var", "var_mean", "layer_norm",
            "native_layer_norm", "group_norm", "native_group_norm", "rms_norm", "cumsum", "cumprod"},
           Iteration{"slice", "advance-reduction-index"})
    .Cases({"embedding", "index", "index_select", "gather", "nonzero", "masked_select", "sort", "topk", "unique_dim"},
           Iteration{"query", "advance-source-window"})
    .Cases({"scatter", "scatter_", "scatter_add", "scatter_add_", "index_put", "index_put_", "index_copy",
            "index_copy_", "slice_scatter", "select_scatter"}, Iteration{"destination", "advance-update"})
    .Cases({"conv1d", "conv2d", "conv3d", "convolution", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d"},
           Iteration{"receptive-field", "advance-window-index"})
    .Cases({"scaled_dot_product_attention"}, Iteration{"query-key", "advance-key"})
    .Cases({"sym_size", "size", "sym_numel", "sym_constrain_range_for_size", "_assert_scalar",
            "_assert_async", "item", "_local_scalar_dense"}, Iteration{"descriptor", "single-value"})
    .Default(Iteration{});
}

NamedAttrList plan(OpBuilder &b, Iteration form) {
  return NamedAttrList({b.getNamedAttr("domain", b.getStringAttr(form.domain)),
                        b.getNamedAttr("guard", b.getStringAttr("all")),
                        b.getNamedAttr("progress", b.getStringAttr(form.progress))});
}

FailureOr<Operation *> serving(OpBuilder &b, Operation *op, source::ServingCall call) {
  auto name = call.name;
  SmallVector<StringRef> stages;
  Iteration form{"result", "advance-output"};
  if (name.starts_with("quantized_linear")) {
    form = {"row-group", "advance-group"};
    if (name != "quantized_linear")
      stages.append({"absolute_max", "reciprocal_scale"});
    stages.append({"round_clip", "integer_dot", "scale_weight", "scale_activation"});
  } else if (name == "kv_write" || name == "state_write") {
    form = {"destination", "advance-update"};
    stages = {"resolve_row", "ordered_update"};
  } else if (name == "read_rows" || name == "state_read") {
    form = {"query", "advance-source-window"};
    stages = {"resolve_row", "take_row"};
  } else if (name == "vocab_argmax" || name == "topk_mask") {
    form = {"rank-and-slice", "advance-rank-cursor"};
    stages = {"rank_pair", name == "vocab_argmax" ? "emit_pair" : "emit_mask"};
  } else if (name.starts_with("rope")) {
    stages = {"pair_coordinates", "weighted_pair"};
  } else if (name == "moe_ffn") {
    form = {"token-expert", "advance-expert"};
    stages = {"gate_product", "up_product", "activate", "down_product", "weight_and_sum"};
  } else if (name.starts_with("paged_attention") || name.ends_with("attn_pool_sink")) {
    form = {"query-key", "advance-key"};
    if (name.starts_with("paged_attention"))
      stages.push_back("resolve_page");
    stages.push_back("scaled_dot");
    if (name != "paged_attention")
      stages.push_back("apply_mask");
    if (name.ends_with("attn_pool_sink"))
      stages.push_back("include_sink");
    stages.append({"normalize", "value_product"});
  } else {
    return op->emitOpError("missing structured serving computation");
  }
  auto body = plan(b, form);
  body.set("stages", b.getStrArrayAttr(stages));
  body.set("kernel", b.getStringAttr(name));
  body.set("attributes", call.attributes);
  auto effects = op->getAttrOfType<DictionaryAttr>("tsp_source.effects");
  if (!effects || op->getNumResults() != 1)
    return op->emitOpError("invalid structured serving effects or results");
  return kernel::ServingOp::create(b, op->getLoc(), op->getResult(0).getType(), op->getOperands(),
                                   body.getDictionary(b.getContext()), effects).getOperation();
}
} // namespace

StringRef exportDomain(StringRef target) {
  if (target.starts_with("torch.ops.opentsp.") || target.starts_with("torch.ops.porbeagle.")) {
    StringRef name = target.drop_front(StringRef("torch.ops.").size()).split('.').second;
    if (name.consume_back(".default"))
      for (auto declaration : source::composites())
        if (declaration.name.drop_front(StringRef("opentsp.").size()) == name)
          return "serving-stages";
    return {};
  }
  return iteration(target).domain;
}

InventoryAccounting exportAccounting(StringRef target) {
  if (StringRef domain = exportDomain(target); !domain.empty())
    return {"supported", domain,
            ("Lowered under structured Torch/export domain '" + domain + "'").str()};
  if (target.starts_with("torch.ops._c10d_functional") || target.starts_with("torch.ops.c10d") ||
      target.starts_with("torch.ops._dtensor"))
    return {"excluded", "distributed-runtime-unrouted",
            "Unrouted PyTorch distributed runtime overload requires an explicit collective contract"};
  if (target.starts_with("torch.ops._quantized") || target.starts_with("torch.ops.quantized"))
    return {"excluded", "legacy-quantized-runtime",
            "Legacy PyTorch quantized framework overload is outside the OpenTSP structured source set"};
  if (target.starts_with("torch.ops.profiler") || target.starts_with("torch.ops.record_context") ||
      target.starts_with("torch.ops.inductor") || target.starts_with("torch.ops._inductor") ||
      target.starts_with("torch.ops.triton") || target.starts_with("torch.ops.prims") ||
      target.starts_with("torch.ops._prims") || target.starts_with("torch.ops._native"))
    return {"excluded", "framework-internal-runtime",
            "Internal PyTorch profiler/compiler runtime overload is excluded from structured import"};
  if (target.starts_with("torch.ops.opentsp.") || target.starts_with("torch.ops.porbeagle."))
    return {"excluded", "unregistered-serving-op",
            "Serving custom op overload has no registered OpenTSP composite contract"};
  if (target.starts_with("torch.ops.higher_order."))
    return {"excluded", "unrouted-higher-order-op",
            "Unrouted PyTorch higher-order control overload has no structured domain"};
  if (target.starts_with("torch.ops.aten.")) {
    StringRef stem = target.drop_front(StringRef("torch.ops.aten.").size());
    auto [opName, overload] = stem.split('.');
    if (opName.contains("backward") || opName.contains("_grad"))
      return {"excluded", "training-autograd",
              "Autograd backward ATen overload is outside inference/structured lowering"};
    if (opName.contains("sparse") || opName.contains("_csr") || opName.contains("_csc"))
      return {"excluded", "sparse-storage",
              "Sparse ATen tensor storage overload is outside the structured strided contract"};
    if (opName.contains("quantize") || opName.contains("dequantize") || opName.contains("qtensor"))
      return {"excluded", "legacy-quantized-runtime",
              "PyTorch quantized ATen overload is excluded in favor of explicit quantization contracts"};
    if (opName.contains("cudnn") || opName.contains("mkldnn") || opName.contains("cuda") ||
        opName.contains("mps") || opName.contains("fbgemm") || opName.contains("flash_attention"))
      return {"excluded", "backend-specific-kernel",
              "Vendor/backend-specific ATen overload is excluded from portable structured IR"};
    if (opName.contains("fft") || opName.contains("stft") || opName.contains("istft"))
      return {"excluded", "spectral-out-of-scope",
              "ATen spectral transform overload has no registered structured iteration domain"};
    if (opName.starts_with("rand") || opName == "bernoulli" || opName == "normal" ||
        opName == "uniform" || opName == "poisson" || opName == "multinomial" ||
        opName.contains("dropout"))
      return {"excluded", "stochastic-rng-unrouted",
              "Unrouted ATen RNG overload has no explicit structured random stream contract"};
    if (opName.starts_with("linalg") || opName.contains("cholesky") || opName.contains("svd") ||
        opName.contains("pinverse") || opName == "qr" || opName == "eig")
      return {"excluded", "linear-algebra-unrouted",
              "ATen linear-algebra overload has no structured domain"};
    if (opName.starts_with("_foreach_"))
      return {"excluded", "unrouted-foreach-overload",
              "Unrouted _foreach overload is outside the supported _foreach structured subset"};
    if (overload == "out" || opName.ends_with("_"))
      return {"excluded", "unrouted-mutating-overload",
              "Mutating/out ATen overload without an explicit structured destination domain"};
    return {"excluded", "unrouted-aten-operator",
            "ATen operator has no registered OpenTSP structured iteration domain"};
  }
  return {"excluded", "unrouted-framework-op",
          "Framework operation has no registered OpenTSP structured domain"};
}

FailureOr<Operation *> lowerFramework(OpBuilder &b, Operation *op) {
  if (auto call = source::ServingCall::read(op))
    return serving(b, op, *call);
  if (auto opend = dyn_cast<source::TorchYieldOp>(op))
    return kernel::YieldOp::create(b, op->getLoc(), opend.getValues()).getOperation();
  if (auto constant = dyn_cast<source::TorchConstantOp>(op))
    return kernel::SpecializeOp::create(b, op->getLoc(), constant.getOutput().getType(),
                                        constant.getValue()).getOperation();
  if (auto group = dyn_cast<source::CollectiveOp>(op)) {
    auto body = plan(b, {"ordered-ranks", "advance-rank-event"});
    return kernel::CollectiveOp::create(b, op->getLoc(), op->getResultTypes(), op->getOperands(),
                                        group.getRequest(), group.getProtocol(),
                                        body.getDictionary(b.getContext())).getOperation();
  }
  if (auto torch = dyn_cast<source::TorchOp>(op)) {
    auto form = iteration(torch.getTarget());
    if (form.domain.empty())
      return op->emitOpError("missing structured iteration for ") << torch.getTarget();
    auto body = plan(b, form);
    body.set("operator", torch.getTargetAttr());
    if (auto order = torch->getAttrOfType<StringAttr>("tsp_source.unique_dim_order"))
      body.set("unique_dim_order", order);
    auto result = kernel::IterateOp::create(b, op->getLoc(), op->getResultTypes(), op->getOperands(),
                                            body.getDictionary(b.getContext()), torch.getBindings(),
                                            torch.getArguments(), torch.getResultsInfo(), torch.getEffects(),
                                            op->getNumRegions());
    for (auto [from, to] : llvm::zip(torch.getBodies(), result.getBodies()))
      to.takeBody(from);
    return result.getOperation();
  }
  return op->emitOpError("no structured reference strategy for source operation");
}
} // namespace tspc::ir
