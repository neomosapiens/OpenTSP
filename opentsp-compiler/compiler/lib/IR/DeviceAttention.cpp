#include "DeviceVectors.h"
#include "tspc/Kernel/KernelOps.h"
#include <cmath>

using namespace mlir;
namespace tspc::ir {
namespace {
struct Position {
  Value score;
  SmallVector<Value> values;
};

// One lane per (batch, query head). A page table lookup selects among
// statically addressable rows. Only live positions can signal a fault.
struct Attention : DeviceVectors {
  ArrayRef<DeviceTensor> x;
  int64_t heads, kv, depth, page, pages;
  bool paged, dual, masked;
  int64_t begin = 0, end = 0;
  Value zero, negInf, maximum, sink;
  DeviceValue length;
  SmallVector<Position, 2> samples;

  Attention(DeviceEmitter &emitter, Location loc, ArrayRef<DeviceTensor> x, StringRef name)
      : DeviceVectors(emitter, loc), x(x), paged(name.starts_with("paged_attention")),
        dual(name == "dual_attn_pool_sink"), masked(name == "paged_attention_masked") {}

  DeviceValue index(const DeviceTensor &t, Project project) {
    auto result = take(t, begin, end, project);
    if (!result.high) {
      auto neg = words.less(result.low, words.constant(0));
      result.high = select(words.mask(neg), words.constant(-1), words.constant(0));
    }
    return result;
  }

  void start(int64_t base, int64_t n) {
    begin = base;
    end = base + n;
    zero = c(0);
    negInf = c(-INFINITY);
    samples.clear();
    if (paged) {
      maximum = negInf;
      length = index(x[4], [&](int64_t h) { return h / heads; });
      Value below = words.less(length, words.integer(0));
      Value above = words.less(words.integer(pages * page), length);
      e.status.include(b, loc, select(words.mask(below), below, above), n, 2);
    } else {
      sink = load(x.back(), begin, end, [&](int64_t h) { return h % heads; });
      maximum = max(sink, c(-1.e30f));
    }
  }

  void append(int64_t pos, const DeviceTensor &keys, const DeviceTensor &values,
              const DeviceTensor *mask, Value scale) {
    int64_t capacity = cast<RankedTensorType>(keys.logical).getDimSize(0);
    Value live = words.constant(1);
    DeviceValue requested;
    if (paged) {
      live = words.less(words.integer(pos), length);
      requested = index(x[3], [&](int64_t h) { return h / heads * pages + pos / page; });
    }
    Value matched = words.constant(0), score = zero;
    auto &sample = samples.emplace_back();
    sample.values.assign(depth, zero);
    // Match the page number before forming offsets. A forged or
    // out-of-range number never participates in address arithmetic.
    for (int64_t slot = paged ? pos % page : pos; slot < capacity;) {
      Value match = paged ? words.equal(requested, words.integer(slot / page)) : live;
      Value take = words.mask(match);
      matched = select(take, match, matched);
      Value dot = zero;
      for (int64_t d = 0; d < depth; ++d) {
        auto at = [&](int64_t h) { return (slot * kv + h % heads / (heads / kv)) * depth + d; };
        Value q = load(x.front(), begin, end, [&](int64_t h) { return h * depth + d; });
        dot = add(dot, mul(q, load(keys, begin, end, at)));
        Value value = load(values, begin, end, at);
        sample.values[d] = paged ? select(take, value, sample.values[d]) : value;
      }
      dot = mul(dot, scale);
      if (mask) {
        Value bias = load(*mask, begin, end, [&](int64_t h) { return h / heads * capacity + slot; });
        Value off = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, bias, negInf);
        dot = select(off, negInf, add(dot, bias));
      }
      score = paged ? select(take, dot, score) : dot;
      if (!paged || capacity - slot <= page)
        break;
      slot += page;
    }
    if (paged) {
      e.status.include(b, loc, select(words.mask(matched), words.constant(0), live), end - begin, 1);
      score = select(words.mask(live), score, negInf);
    }
    sample.score = score;
    maximum = max(maximum, score);
    Value ignored = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, score, negInf);
    for (auto &value : sample.values)
      value = select(ignored, zero, value);
  }

  // Pack multiple positions behind each other for division. Normalize
  // each probability before the ordered value sum, including when the
  // final pack is shorter than a physical vector.
  void finish(SmallVectorImpl<DeviceTensor> &columns) {
    Value sum = zero;
    for (auto &item : samples) {
      item.score = exp(sub(item.score, maximum));
      sum = add(sum, item.score);
    }
    if (!paged)
      sum = add(sum, exp(sub(sink, maximum)));
    int64_t n = end - begin;
    SmallVector<Value> total(depth, zero);
    for (int64_t first = 0; first < int64_t(samples.size());) {
      int64_t count = std::min(lanes / n, int64_t(samples.size()) - first);
      SmallVector<DeviceTensor, 2> numerators(count);
      SmallVector<std::pair<int64_t, int64_t>> positions;
      SmallVector<int64_t> denominator;
      for (int64_t j = 0; j < count; ++j) {
        numerators[j].append(samples[first + j].score);
        for (int64_t i = 0; i < n; ++i) {
          positions.emplace_back(j, i);
          denominator.push_back(i);
        }
      }
      auto numerator = e.assemble(loc, numerators, positions);
      Value packed = real.divide(numerator.low, e.moves.take(loc, {sum}, denominator));
      for (int64_t j = 0; j < count; ++j) {
        SmallVector<int64_t> offsets;
        for (int64_t i = 0; i < n; ++i)
          offsets.push_back(j * n + i);
        Value probability = e.moves.take(loc, {packed}, offsets);
        for (int64_t d = 0; d < depth; ++d)
          total[d] = add(total[d], mul(probability, samples[first + j].values[d]));
      }
      first += count;
    }
    for (int64_t d = 0; d < depth; ++d)
      columns[d].append(total[d]);
  }
};
} // namespace

LogicalResult DeviceEmitter::attention(Operation *op, ArrayRef<DeviceTensor> inputs, DeviceShape dest,
                                       SmallVectorImpl<DeviceValue> &output) {
  auto program = cast<kernel::ServingOp>(op).getProgram();
  auto name = program.getAs<StringAttr>("kernel").getValue();
  auto loc = op->getLoc();
  Attention plan(*this, loc, inputs, name);
  auto type = [&](unsigned i) { return cast<RankedTensorType>(inputs[i].logical); };
  auto shape = [&](unsigned i) { return type(i).getShape(); };
  if (llvm::any_of(inputs, [](const auto &v) { return !cast<RankedTensorType>(v.logical).hasStaticShape(); }) ||
      type(0).getRank() != 3 || type(1).getRank() != 3 || type(0) != dest.type || !type(0).getElementType().isF32())
    return op->emitOpError("unresolved attention domain");
  auto batch = shape(0)[0];
  plan.heads = shape(0)[1];
  plan.depth = shape(0)[2];
  plan.kv = shape(1)[1];
  if (!plan.kv || !plan.depth || plan.heads % plan.kv || shape(1)[2] != plan.depth)
    return op->emitOpError("inconsistent attention heads");
  auto checkPool = [&](unsigned i) {
    auto elem = type(i).getElementType();
    return (elem.isF32() || elem.isF16()) && type(i).getRank() == 3 && shape(i).drop_front() == shape(1).drop_front();
  };
  auto checkMask = [&](unsigned i, unsigned pool) {
    return type(i).getRank() == 2 && shape(i)[0] == batch && shape(i)[1] == shape(pool)[0] &&
           type(i).getElementType().isF32();
  };
  if (!checkPool(1) || (!plan.dual && (!checkPool(2) || shape(2) != shape(1))))
    return op->emitOpError("invalid attention pool");
  int64_t count = shape(1)[0];
  plan.page = plan.pages = 0;
  if (plan.paged) {
    auto pageSize = program.getAs<DictionaryAttr>("attributes").getAs<IntegerAttr>("page");
    plan.page = pageSize ? pageSize.getInt() : 16;
    if (type(3).getRank() != 2 || shape(3)[0] != batch || type(4).getRank() != 1 || shape(4)[0] != batch ||
        plan.page <= 0 || __int128(plan.page) * shape(3)[1] > INT64_MAX ||
        (plan.masked && !checkMask(5, 1)))
      return op->emitOpError("inconsistent attention page domain");
    plan.pages = shape(3)[1];
    count = plan.page * plan.pages;
  } else {
    if (!checkMask(plan.dual ? 2 : 3, 1) || inputs.back().capacity != plan.heads ||
        (plan.dual && (!checkPool(3) || !checkMask(4, 3))))
      return op->emitOpError("inconsistent attention mask");
  }
  if (dest.capacity == 0)
    return success();

  Value scale = plan.c(float(1.0 / std::sqrt(double(plan.depth))));
  SmallVector<DeviceTensor, 4> columns(plan.depth);
  for (int64_t base = 0; base < batch * plan.heads; base += lanes) {
    plan.start(base, std::min(lanes, batch * plan.heads - base));
    const auto *mask = plan.masked ? &inputs[5] : plan.paged ? nullptr : &inputs[plan.dual ? 2 : 3];
    for (int64_t s = 0; s < count; ++s)
      plan.append(s, inputs[1], inputs[plan.dual ? 1 : 2], mask, scale);
    if (plan.dual)
      for (int64_t s = 0; s < shape(3)[0]; ++s)
        plan.append(s, inputs[3], inputs[3], &inputs[4], scale);
    plan.finish(columns);
  }
  for (int64_t first = 0; first < dest.capacity; first += lanes) {
    SmallVector<std::pair<int64_t, int64_t>> refs;
    for (int64_t i = first; i < std::min(first + lanes, dest.capacity); ++i)
      refs.emplace_back(i % plan.depth, i / plan.depth);
    output.push_back(assemble(loc, columns, refs));
  }
  return success();
}
} // namespace tspc::ir
