#include "Serving.h"
#include "llvm/ADT/APFloat.h"
#include <cmath>
#include <numeric>

using namespace mlir;
namespace tspc::reference {
namespace {
uint16_t halfBits(float x) {
  llvm::APFloat value(x);
  bool loss;
  value.convert(llvm::APFloat::IEEEhalf(), llvm::APFloat::rmNearestTiesToEven, &loss);
  return value.bitcastToAPInt().getZExtValue();
}

float decodeHalf(uint16_t x) {
  return llvm::APFloat(llvm::APFloat::IEEEhalf(), llvm::APInt(16, x)).convertToFloat();
}

uint16_t bfloatBits(float x) {
  llvm::APFloat value(x);
  bool loss;
  value.convert(llvm::APFloat::BFloat(), llvm::APFloat::rmNearestTiesToEven, &loss);
  return value.bitcastToAPInt().getZExtValue();
}

float decodeBFloat(uint16_t x) {
  return llvm::APFloat(llvm::APFloat::BFloat(), llvm::APInt(16, x)).convertToFloat();
}

Tensor rows(StringRef kind, ArrayRef<Tensor> args, StageTrace trace) {
  const Tensor &pool = args.front();
  const auto &slots = args[kind == "kv_write" ? 2 : 1];
  int64_t width = elements(ArrayRef<int64_t>(pool.shape).drop_front());
  bool write = kind == "kv_write" || kind == "state_write";
  Extents shape = pool.shape;
  if (!write) {
    shape = slots.shape;
    llvm::append_range(shape, ArrayRef<int64_t>(pool.shape).drop_front());
  }
  Tensor out(pool.element, shape);
  if (write)
    out.copyFrom(0, pool, 0, pool.count());
  for (int64_t row = 0; row < slots.count(); ++row) {
    auto slot = asIndex(slots, row);
    if (slot < 0)
      slot += pool.shape[0];
    if (slot < 0 || slot >= pool.shape[0])
      throw Error("pool row outside storage");
    trace.integers("resolve_row", {slot});
    if (!write) {
      trace.record("take_row", pool, slot * width, width);
      out.copyFrom(row * width, pool, slot * width, width);
      continue;
    }
    auto &values = args[kind == "kv_write" ? 1 : 2];
    if (values.element == pool.element) {
      out.copyFrom(slot * width, values, row * width, width);
      trace.record("ordered_update", out);
      continue;
    }
    for (int64_t i = 0; i < width; ++i)
      writeFloat(out, slot * width + i, asFloat(values, row * width + i));
    trace.record("ordered_update", out);
  }
  return out;
}

Tensor select(source::ServingCall call, const Tensor &x, StageTrace trace) {
  int64_t width = x.shape[1];
  bool mask = call.name == "topk_mask";
  auto kAttr = mask && call.attributes ? call.attributes.getAs<IntegerAttr>("k") : IntegerAttr();
  if (mask && !kAttr)
    throw Error("missing or malformed k on topk_mask");
  int64_t k = mask ? kAttr.getInt() : 1;
  if (k <= 0 || k > width)
    throw Error("invalid ranking length");
  Tensor out(x.element, {x.shape[0], mask ? width : 2});
  std::vector<int64_t> order(width);
  for (int64_t row = 0; row < x.shape[0]; ++row) {
    auto at = [&](int64_t i) { return asFloat(x, row * width + i); };
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t i, int64_t j) {
      if (std::isnan(at(i)) != std::isnan(at(j)))
        return std::isnan(at(j));
      return at(i) > at(j);
    });
    trace.integers("rank_pair", ArrayRef<int64_t>(order).take_front(k));
    if (mask) {
      for (auto i : ArrayRef<int64_t>(order).take_front(k))
        writeFloat(out, row * width + i, 1.f);
    } else {
      writeFloat(out, 2 * row, at(order.front()));
      writeFloat(out, 2 * row + 1, float(order.front()));
    }
    trace.record(mask ? "emit_mask" : "emit_pair", out, row * out.shape[1], out.shape[1]);
  }
  return out;
}

Tensor rotary(source::ServingCall call, ArrayRef<Tensor> args, StageTrace trace) {
  const auto &x = args.front();
  auto width = x.shape.back();
  auto extent = call.attributes.getAs<IntegerAttr>("rotary");
  auto size = extent ? extent.getInt() : width;
  if (size < 0 || size > width || size % 2)
    throw Error("invalid rotation length");
  Tensor out(x.element, x.shape);
  SmallVector<int64_t> partners;
  for (int64_t i = 0; i < x.count(); ++i) {
    int64_t pos = i % width, partner = i;
    if (call.name == "rope_interleaved") {
      if (pos >= width - size)
        partner += (pos - (width - size)) % 2 ? -1 : 1;
    } else if (pos < size)
      partner += pos < size / 2 ? size / 2 : -size / 2;
    partners.push_back(partner);
    writeFloat(out, i, asFloat(x, i) * asFloat(args[1], i) +
                       asFloat(x, partner) * asFloat(args[2], i));
  }
  trace.integers("pair_coordinates", partners);
  trace.record("weighted_pair", out);
  return out;
}
} // namespace

void StageTrace::record(StringRef name, const Tensor &value, int64_t start, int64_t count) const {
  if (!log) return;
  auto it = llvm::find(program, StringAttr::get(program.getContext(), name));
  if (it == program.end()) throw Error("undeclared serving stage: " + name.str());
  int64_t stage = int64_t(it - program.begin() + 1);
  // The stages have no optional implementation. A fault requests one, to show that the policy reaches this place.
  if (policy && fault == "optional:stage:" + std::to_string(stage) &&
      policy->request([](const ir::Permit &) { return false; }) == ir::Attempt::Disabled)
    throw Error("disabled provider serving-" + name.str() + " at stage " + std::to_string(stage));
  Tensor flat(value.element, {count == -1 ? value.count() : count});
  flat.copyFrom(0, value, start, flat.count());
  log->push_back(json::Object{{"node", node}, {"step", stage},
                              {"opcode", name}, {"results", json::Array{flat.encode()}},
                              {"provider", "mandatory"}, {"optional", false}});
}

void StageTrace::integers(StringRef name, ArrayRef<int64_t> values) const {
  if (!log) return;
  Tensor data(IntegerType::get(program.getContext(), 64), {int64_t(values.size())});
  for (auto [i, v] : llvm::enumerate(values)) data.write<int64_t>(i, v);
  record(name, data);
}

void StageTrace::floats(StringRef name, ArrayRef<float> values) const {
  if (!log) return;
  Tensor data(Float32Type::get(program.getContext()), {int64_t(values.size())});
  for (auto [i, v] : llvm::enumerate(values)) data.write<float>(i, v);
  record(name, data);
}

float asFloat(const Tensor &x, int64_t i) {
  if (x.element.isF32())
    return x.read<float>(i);
  if (x.element.isF16())
    return decodeHalf(x.read<uint16_t>(i));
  if (x.element.isBF16())
    return decodeBFloat(x.read<uint16_t>(i));
  if (x.element.isF64())
    return float(x.read<double>(i));
  throw Error("unhandled floating operand type");
}

void writeFloat(Tensor &x, int64_t i, float value) {
  if (x.element.isF32())
    return x.write<float>(i, value);
  if (x.element.isF16())
    return x.write<uint16_t>(i, halfBits(value));
  if (x.element.isBF16())
    return x.write<uint16_t>(i, bfloatBits(value));
  if (x.element.isF64())
    return x.write<double>(i, double(value));
  throw Error("unhandled floating destination type");
}

float roundHalf(float x) { return decodeHalf(halfBits(x)); }

int64_t asIndex(const Tensor &x, int64_t i) {
  if (x.element.isSignlessInteger(32))
    return x.read<int32_t>(i);
  if (x.element.isSignlessInteger(64))
    return x.read<int64_t>(i);
  throw Error("unhandled index operand type");
}

Tensor serving(source::ServingCall call, ArrayRef<Tensor> args, json::Array &codes, StageTrace trace) {
  auto name = call.name;
  if (name.starts_with("quantized_linear"))
    return groupedLinear(call, args, codes, trace);
  if (name.starts_with("rope"))
    return rotary(call, args, trace);
  if (name == "topk_mask" || name == "vocab_argmax")
    return select(call, args.front(), trace);
  if (name == "read_rows" || name == "kv_write" || name == "state_read" || name == "state_write")
    return rows(name, args, trace);
  if (name == "moe_ffn")
    return experts(call, args, trace);
  if (name.starts_with("paged_attention") || name.ends_with("attn_pool_sink"))
    return attention(call, args, trace);
  throw Error("unhandled serving observation");
}
} // namespace tspc::reference
