#include "mlir/IR/Builders.h"
#include "tspc/Source/Stable.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;
namespace tspc::source {
std::optional<ServingCall> ServingCall::read(Operation *op) {
  StringAttr key;
  DictionaryAttr fields;
  if (op->getName().getStringRef() == "stablehlo.composite") {
    key = op->getAttrOfType<StringAttr>("name");
    fields = op->getAttrOfType<DictionaryAttr>("composite_attributes");
  } else if (auto spec = op->getAttrOfType<DictionaryAttr>("tsp_source.composite")) {
    key = spec.getAs<StringAttr>("name");
    fields = spec.getAs<DictionaryAttr>("attributes");
  }
  if (!key || !key.getValue().starts_with("opentsp."))
    return std::nullopt;
  return ServingCall{key.getValue().drop_front(StringRef("opentsp.").size()),
                     fields ? fields : DictionaryAttr::get(op->getContext())};
}

ArrayRef<Composite> composites() {
  static constexpr Composite registry[] = {
      {"opentsp.attn_pool_sink", 1, 5}, {"opentsp.dual_attn_pool_sink", 1, 6}, {"opentsp.kv_write", 1, 3},
      {"opentsp.moe_ffn", 1, 4}, {"opentsp.paged_attention", 1, 5}, {"opentsp.paged_attention_masked", 1, 6},
      {"opentsp.quantized_linear", 1, 4}, {"opentsp.quantized_linear_dynamic", 1, 3},
      {"opentsp.quantized_linear_groupwise", 1, 3}, {"opentsp.read_rows", 1, 2}, {"opentsp.rope", 1, 3},
      {"opentsp.rope_interleaved", 1, 3}, {"opentsp.rope_partial", 1, 3}, {"opentsp.state_read", 1, 2},
      {"opentsp.state_write", 1, 3}, {"opentsp.topk_mask", 1, 1}, {"opentsp.vocab_argmax", 1, 1}};
  return registry;
}

DictionaryAttr compositeEffects(MLIRContext *ctx, StringRef name) {
  Builder b(ctx);
  SmallVector<int64_t> reads, updates;
  if (name == "opentsp.kv_write" || name == "opentsp.state_write") {
    reads = {0};
    updates = {0, 0}; // source operand, successor result
  } else if (name == "opentsp.state_read") {
    reads = {0};
  } else if (name == "opentsp.dual_attn_pool_sink") {
    reads = {1, 3};
  } else if (name == "opentsp.paged_attention" || name == "opentsp.paged_attention_masked" ||
             name == "opentsp.attn_pool_sink") {
    reads = {1, 2};
  }
  return b.getDictionaryAttr({b.getNamedAttr("reads", b.getDenseI64ArrayAttr(reads)),
                              b.getNamedAttr("updates", b.getDenseI64ArrayAttr(updates))});
}

namespace {
using Tensor = RankedTensorType;
bool known(int64_t dim) { return !ShapedType::isDynamic(dim); }
bool compatible(int64_t a, int64_t b) { return !known(a) || !known(b) || a == b; }
bool shape(Tensor t, ArrayRef<int64_t> expected) {
  if (t.getRank() != int64_t(expected.size()))
    return false;
  for (auto [a, b] : llvm::zip(t.getShape(), expected))
    if (!compatible(a, b))
      return false;
  return true;
}
bool like(Tensor a, Tensor b) {
  return shape(a, b.getShape()) && a.getElementType() == b.getElementType();
}
bool index(Tensor t) {
  return t.getElementType().isSignlessInteger(32) || t.getElementType().isSignlessInteger(64);
}
bool numeric(Tensor t) { return isa<FloatType, IntegerType>(t.getElementType()); }

struct Signature {
  ArrayRef<Tensor> args;
  Tensor out;
  DictionaryAttr attrs;

  std::optional<int64_t> integer(StringRef key) const {
    auto value = attrs.getAs<IntegerAttr>(key);
    if (!value || !value.getType().isSignlessInteger(64))
      return {};
    return value.getInt();
  }

  bool linear(bool fixed) const {
    auto x = args[0], w = args[1], scales = args[2];
    auto group = integer("group_size");
    if (!group || *group < 1 || attrs.size() != 1 || x.getRank() == 0 || w.getRank() != 2 ||
        !x.getElementType().isF32() || !w.getElementType().isSignlessInteger(8) ||
        !scales.getElementType().isF32() || !out.getElementType().isF32())
      return false;
    int64_t n = w.getDimSize(0), k = w.getDimSize(1);
    if (!compatible(x.getShape().back(), k) || k == 0 || n == 0)
      return false;
    auto groups = known(k) ? (k - 1) / *group + 1 : ShapedType::kDynamic;
    SmallVector<int64_t> result(x.getShape());
    result.back() = n;
    return shape(out, result) && shape(scales, {groups, n}) &&
           (!fixed || (args[3].getElementType().isF32() && shape(args[3], {2})));
  }

  bool state(StringRef name) const {
    auto pool = args[0];
    bool kv = name == "kv_write", read = name == "state_read";
    auto slots = args[kv ? 2 : 1];
    if (!attrs.empty() || !index(slots) || slots.getRank() != 1 || pool.getRank() < 1 ||
        (kv && pool.getRank() != 3) || !numeric(pool))
      return false;
    auto rows = read ? out : args[kv ? 1 : 2];
    SmallVector<int64_t> expected(pool.getShape());
    expected[0] = slots.getDimSize(0);
    return shape(rows, expected) && numeric(rows) &&
           (read ? out.getElementType() == pool.getElementType() : like(out, pool));
  }

  bool rotary(StringRef name) const {
    auto x = args[0];
    if (x.getRank() != 3 || !x.getElementType().isF32() || !like(out, x) ||
        !like(args[1], x) || !like(args[2], x))
      return false;
    int64_t width = x.getDimSize(2);
    if (name == "rope")
      return attrs.empty() && (!known(width) || width % 2 == 0);
    auto rotary = integer("rotary");
    return attrs.size() == 1 && rotary && *rotary >= 0 && *rotary % 2 == 0 && (!known(width) || *rotary <= width);
  }

  bool moe() const {
    auto x = args[0], gate = args[1], up = args[2], down = args[3];
    if (x.getRank() != 2 || !like(x, out) || !x.getElementType().isF32() || !gate.getElementType().isF32() ||
        !isa<FloatType>(up.getElementType()) || down.getElementType() != up.getElementType() ||
        up.getRank() != 3 || down.getRank() != 3)
      return false;
    auto r = x.getDimSize(0), h = x.getDimSize(1), e = up.getDimSize(0);
    auto split = up.getDimSize(1), width = down.getDimSize(2);
    if (!shape(gate, {r, e}) || !compatible(up.getDimSize(2), h) || !shape(down, {e, h, width}) ||
        (known(split) && (split % 2 || !compatible(split / 2, width))))
      return false;
    for (auto attr : attrs) {
      auto key = attr.getName().getValue();
      if (key == "act") {
        auto s = dyn_cast<StringAttr>(attr.getValue());
        if (!s || (s.getValue() != "silu" && s.getValue() != "situ"))
          return false;
      } else if (key == "act_p0" || key == "act_p1") {
        if (!isa<FloatAttr>(attr.getValue()))
          return false;
      } else if ((key != "round_f16" && key != "pre_scale") || !isa<BoolAttr>(attr.getValue())) {
        return false;
      }
    }
    return true;
  }

  bool attention(StringRef name) const {
    bool dual = name == "dual_attn_pool_sink";
    auto q = args[0], keys = args[1], other = args[dual ? 3 : 2];
    if (q.getRank() != 3 || !like(q, out) || !q.getElementType().isF32() ||
        keys.getRank() != 3 || other.getRank() != 3 || !isa<FloatType>(keys.getElementType()) ||
        other.getElementType() != keys.getElementType())
      return false;
    auto rows = q.getDimSize(0), heads = q.getDimSize(1), depth = q.getDimSize(2);
    auto slots = keys.getDimSize(0), kv = keys.getDimSize(1);
    if (!compatible(depth, keys.getDimSize(2)) || !compatible(depth, other.getDimSize(2)) ||
        !compatible(kv, other.getDimSize(1)) || (!dual && !compatible(slots, other.getDimSize(0))) ||
        kv == 0 || depth == 0 || (known(heads) && known(kv) && heads % kv))
      return false;
    auto mask = [&](Tensor t, int64_t s) { return shape(t, {rows, s}) && t.getElementType().isF32(); };
    if (name.starts_with("paged_attention")) {
      auto page = attrs.contains("page") ? integer("page") : std::optional<int64_t>(16);
      return page && *page > 0 && (*page & (*page - 1)) == 0 && attrs.size() == unsigned(attrs.contains("page")) &&
             index(args[3]) && shape(args[3], {rows, ShapedType::kDynamic}) &&
             index(args[4]) && shape(args[4], {rows}) && (args.size() == 5 || mask(args[5], slots));
    }
    auto sink = args.back();
    auto groups = known(heads) && known(kv) ? heads / kv : ShapedType::kDynamic;
    return attrs.empty() && mask(args[dual ? 2 : 3], slots) && (!dual || mask(args[4], other.getDimSize(0))) &&
           sink.getElementType().isF32() && (shape(sink, {heads}) || shape(sink, {kv, groups}));
  }

  bool valid(StringRef key) const {
    auto x = args.front();
    if (key == "read_rows") {
      if (!attrs.empty() || x.getRank() != 2 || !index(args[1]) || x.getElementType() != out.getElementType())
        return false;
      SmallVector<int64_t> expected(args[1].getShape());
      expected.push_back(x.getDimSize(1));
      return shape(out, expected);
    }
    if (key.starts_with("quantized_linear"))
      return linear(key == "quantized_linear");
    if (key == "kv_write" || key == "state_write" || key == "state_read")
      return state(key);
    if (key.starts_with("rope"))
      return rotary(key);
    if (key == "moe_ffn")
      return moe();
    if (key == "topk_mask") {
      auto k = integer("k");
      return x.getRank() == 2 && x.getElementType().isF32() && like(out, x) && attrs.size() == 1 &&
             k && *k > 0 && (!known(x.getDimSize(1)) || *k <= x.getDimSize(1));
    }
    if (key == "vocab_argmax")
      return attrs.empty() && x.getRank() == 2 && x.getElementType().isF32() && out.getElementType().isF32() &&
             x.getDimSize(1) != 0 && shape(out, {x.getDimSize(0), 2});
    return attention(key);
  }
};
} // namespace

LogicalResult verifyComposite(Operation *op) {
  auto id = op->getAttrOfType<StringAttr>("name");
  auto version = op->getAttrOfType<IntegerAttr>("version");
  auto attributes = op->getAttrOfType<DictionaryAttr>("composite_attributes");
  auto symbol = op->getAttrOfType<FlatSymbolRefAttr>("decomposition");
  auto module = op->getParentOfType<ModuleOp>();
  auto body = module && symbol ? module.lookupSymbol<func::FuncOp>(symbol.getValue()) : func::FuncOp();
  if (!id || !body || body.isExternal())
    return op->emitOpError("composite requires a defined decomposition");
  return verifyCompositeSignature(op, id, version, attributes);
}

LogicalResult verifyCompositeSignature(Operation *op, StringAttr id, IntegerAttr version, DictionaryAttr attributes) {
  auto it = llvm::find_if(composites(), [&](const Composite &c) { return c.name == id.getValue(); });
  if (it == composites().end())
    return op->emitOpError("unknown composite ") << id;
  if (!version || !version.getType().isSignlessInteger(32) || version.getInt() != it->version)
    return op->emitOpError("unknown composite version for ") << id;
  if (op->getNumOperands() != unsigned(it->arity) || op->getNumResults() != 1)
    return op->emitOpError("composite arity for ") << id;
  if (!attributes)
    attributes = DictionaryAttr::get(op->getContext());
  SmallVector<Tensor> args;
  for (auto type : op->getOperandTypes()) {
    auto tensor = dyn_cast<Tensor>(type);
    if (!tensor)
      return op->emitOpError("expected tensor operand for ") << id;
    args.push_back(tensor);
  }
  auto result = dyn_cast<Tensor>(op->getResult(0).getType());
  StringRef key = id.getValue().drop_front(StringRef("opentsp.").size());
  if (!result || !Signature{args, result, attributes}.valid(key))
    return op->emitOpError() << key << " invalid port types, shapes or attributes"
                             << (key == "topk_mask" ? " including k" : "");
  if (op->getAttr("tsp_source.effects") != compositeEffects(op->getContext(), id.getValue()))
    return op->emitOpError("missing or incorrect composite effects for ") << key;
  return success();
}
} // namespace tspc::source
