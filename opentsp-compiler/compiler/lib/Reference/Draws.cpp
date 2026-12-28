// Logical, invocation-scoped random streams for the IR test observer.
#include "Events.h"
#include "Operators.h"
#include "stablehlo/dialect/StablehloOps.h"
#include <cmath>
#include <cstdlib>
#include <random>

using namespace mlir;
namespace tspc::reference {
namespace {
// Reproduce the pinned source's two-word MT19937 uniform draws. Each
// logical sample advances the public cursor once, including a cached normal.
struct Stream {
  uint32_t seed;
  std::mt19937 engine;
  int64_t cursor = 0;
  std::optional<double> spare;

  explicit Stream(uint32_t seed) : seed(seed), engine(seed) {}

  double uniform() {
    uint64_t high = engine() >> 5;
    uint64_t low = engine() >> 6;
    return double((high << 26) | low) * 0x1.0p-53;
  }

  double gaussian() {
    if (spare) {
      auto value = *spare;
      spare.reset();
      return value;
    }
    double a, b, norm;
    do {
      a = 2 * uniform() - 1;
      b = 2 * uniform() - 1;
      norm = a * a + b * b;
    } while (norm >= 1 || norm == 0);
    double scale = std::sqrt(-2 * std::log(norm) / norm);
    spare = a * scale;
    return b * scale;
  }
};

uint32_t invocationSeed() {
  if (auto *p = std::getenv("TSPC_CHECK_SEED")) {
    uint32_t seed;
    if (StringRef(p).getAsInteger(10, seed))
      throw Error("invalid invocation seed");
    return seed;
  }
  return std::random_device{}();
}

uint32_t effectiveSeed(Call call, uint32_t fallback) {
  if (auto seed = call.op.integer("seed"))
    return uint32_t(*seed);
  if (auto attr = call.op.params.getAs<FloatAttr>("seed")) {
    double seed = attr.getValueAsDouble();
    if (!std::isfinite(seed))
      throw Error("nonfinite seed");
    return uint32_t(int64_t(std::fmod(seed, 4294967296.)));
  }
  return fallback;
}

Tensor categorical(Call call, Stream &stream) {
  auto &x = call.inputs.front();
  if (x.shape.size() != 2 || x.shape.back() <= 0)
    throw Error("invalid categorical logits");
  int64_t classes = x.shape.back(), samples = call.integer("sample_size", 1);
  Tensor out(call.element, {x.shape.front(), samples});
  std::vector<double> cdf(classes);
  for (int64_t i = 0; i < x.shape.front(); ++i) {
    for (int64_t j = 0; j < classes; ++j)
      cdf[j] = number(x, i * classes + j);
    double peak = *std::max_element(cdf.begin(), cdf.end());
    double mass = 0;
    for (auto &v : cdf) {
      mass += std::exp(v - peak);
      v = mass;
    }
    if (!std::isfinite(mass) || !mass)
      throw Error("invalid categorical mass");
    for (int64_t j = 0; j < samples; ++j) {
      double target = stream.uniform() * mass;
      auto upper = std::upper_bound(cdf.begin(), cdf.end(), target);
      if (upper == cdf.end()) throw Error("categorical index outside row");
      put(out, i * samples + j, upper - cdf.begin());
    }
  }
  return out;
}

Results samples(Call call, Stream &stream) {
  if (call.name == "Multinomial") return {categorical(call, stream)};
  if (call.name == "Dropout") {
    auto &x = call.inputs.front();
    auto *ratio = call.slot(1), *training = call.slot(2);
    Real p = ratio ? number(*ratio, 0) : call.scalar("ratio", .5);
    bool active = p && (training ? number(*training, 0) != 0 :
                       call.op.revision < 7 && !call.integer("is_test", 1));
    if (p < 0 || p >= 1)
      throw Error("invalid dropout probability");
    Tensor mask(call.resultType(1, IntegerType::get(x.element.getContext(), 1)), x.shape);
    Tensor out(x.element, x.shape);
    for (int64_t i = 0; i < x.count(); ++i) {
      bool keep = !active || stream.uniform() >= p;
      put(mask, i, keep);
      if (active)
        put(out, i, keep ? number(x, i) / (1 - p) : 0);
      else
        out.copyFrom(i, x, i, 1);
    }
    if (active)
      stream.cursor += x.count();
    return call.present({out, mask});
  }
  auto shape = call.inputs.empty() ? call.array("shape") : call.inputs.front().shape;
  Tensor out(call.element, shape);
  if (call.name == "Bernoulli") {
    const auto &p = call.inputs.front();
    // Compare before any reduction in precision. Rounding a uniform
    // sample to binary16 can produce 1 and violate the p=1 boundary.
    for (int64_t i = 0; i < out.count(); ++i) {
      Real probability = number(p, i);
      if (!(probability >= 0 && probability <= 1))
        throw Error("invalid Bernoulli probability");
      put(out, i, probability > stream.uniform());
    }
    return {out};
  }
  bool normal = call.name == "RandomNormal" || call.name == "RandomNormalLike";
  Real base = call.scalar(normal ? "mean" : "low", 0);
  Real scale = normal ? call.scalar("scale", 1) : call.scalar("high", 1) - base;
  for (int64_t i = 0; i < out.count(); ++i) {
    put(out, i, normal ? stream.gaussian() : stream.uniform());
    put(out, i, number(out, i) * scale);
    put(out, i, number(out, i) + base);
  }
  return {out};
}
} // namespace

class Streams {
public:
  const uint32_t nonce = invocationSeed();
  std::map<int64_t, Stream> generators;
};

int64_t Evaluator::streamSite(Operation *op) {
  int64_t node = index.nodes.at(op), site = node;
  if (events) {
    auto rules = module->getAttrOfType<ArrayAttr>("tsp.rules");
    auto tokens = cast<DictionaryAttr>(rules[node]).getAs<ArrayAttr>("tokens");
    if (!tokens || tokens.size() != 1)
      throw Error("expected one active random stream");
    auto token = cast<DenseI64ArrayAttr>(tokens[0]);
    if (token.size() != 1)
      throw Error("expected logical random stream identity");
    site = token[0];
  }
  if (!streams) streams = std::make_shared<Streams>();
  return site;
}

Results Evaluator::draw(Application op, Args args) {
  Call call(op, args);
  int64_t site = streamSite(op.body);
  auto seed = effectiveSeed(call, streams->nonce + uint32_t(site));
  auto &stream = streams->generators.try_emplace(site, seed).first->second;
  int64_t before = stream.cursor;
  auto result = samples(call, stream);
  if (call.name != "Dropout")
    stream.cursor += result[0].count();
  if (events)
    events->stream(site, stream.seed, before, stream.cursor);
  return result;
}

namespace {
using RandomBlock = std::array<uint32_t, 4>;

RandomBlock threefry(uint64_t key, uint64_t counter) {
  constexpr unsigned rotations[] = {13, 15, 26, 6, 17, 29, 16, 24};
  const uint32_t k[] = {uint32_t(key), uint32_t(key >> 32), uint32_t(key ^ (key >> 32) ^ 0x1bd11bdaU)};
  uint32_t x = uint32_t(counter) + k[0], y = uint32_t(counter >> 32) + k[1];
  for (int round = 0; round < 20; ++round) {
    x += y;
    unsigned r = rotations[round % 8];
    y = ((y << r) | (y >> (32 - r))) ^ x;
    if ((round + 1) % 4 == 0) {
      int injection = (round + 1) / 4;
      x += k[injection % 3];
      y += k[(injection + 1) % 3] + injection;
    }
  }
  return {x, y, 0, 0};
}

RandomBlock philox(uint64_t key, uint64_t low, uint64_t high) {
  RandomBlock words{uint32_t(low), uint32_t(low >> 32), uint32_t(high), uint32_t(high >> 32)};
  uint32_t a = key, b = key >> 32;
  for (int round = 0; round < 10; ++round) {
    uint64_t left = 0xd2511f53ULL * words[0], right = 0xcd9e8d57ULL * words[2];
    words = {uint32_t(right >> 32) ^ words[1] ^ a, uint32_t(right),
             uint32_t(left >> 32) ^ words[3] ^ b, uint32_t(left)};
    a += 0x9e3779b9U;
    b += 0xbb67ae85U;
  }
  return words;
}

Results bits(stablehlo::RngBitGeneratorOp op, const Tensor &initial) {
  auto type = cast<RankedTensorType>(op->getResult(1).getType());
  bool two = op.getRngAlgorithm() == stablehlo::RngAlgorithm::THREE_FRY;
  if (initial.shape.size() != 1 || initial.width() != 8 ||
      (initial.count() != 2 && (two || initial.count() != 3)))
    throw Error("invalid generator state");
  Tensor data(type.getElementType(), Extents(type.getShape()));
  Tensor state(initial.element, initial.shape);
  auto key = initial.read<uint64_t>(0), lo = initial.read<uint64_t>(1);
  uint64_t hi = initial.count() == 3 ? initial.read<uint64_t>(2) : 0;
  unsigned width = type.getElementType().getIntOrFloatBitWidth();
  if (width > 64 || 64 % width)
    throw Error("unsupported random word width");
  // Consume low bits first. Discard the unused suffix of the final block
  // so the key/counter pair identifies the complete continuation.
  unsigned perBlock = (two ? 64 : 128) / width;
  RandomBlock block;
  for (int64_t i = 0; i < data.count(); ++i) {
    unsigned j = i % perBlock;
    if (j == 0) {
      block = two ? threefry(key, lo) : philox(key, lo, hi);
      if (++lo == 0) ++hi;
    }
    uint64_t value = width == 64 ? block[2 * j] | (uint64_t(block[2 * j + 1]) << 32)
                                 : block[j * width / 32] >> ((j * width) % 32);
    if (width < 8) value &= (1U << width) - 1;
    std::memcpy(data.data->data() + data.width() * i, &value, data.width());
  }
  state.write<uint64_t>(0, key);
  state.write<uint64_t>(1, lo);
  if (initial.count() == 3) state.write<uint64_t>(2, hi);
  return {state, data};
}

uint64_t interval(Stream &stream, uint64_t limit) {
  if (limit == 0) return 0;
  uint64_t mask = limit;
  for (int stride = 1; stride < 64; stride *= 2)
    mask |= mask >> stride;
  while (true) {
    uint64_t word = stream.engine();
    if (limit > UINT32_MAX)
      word = (word << 32) | stream.engine();
    if ((word & mask) <= limit) return word & mask;
  }
}
} // namespace

Results Evaluator::stableDraw(Operation *op, Args args) {
  if (auto rng = dyn_cast<stablehlo::RngBitGeneratorOp>(op))
    return bits(rng, args[0]);
  auto rng = cast<stablehlo::RngOp>(op);
  bool normal = rng.getRngDistribution() == stablehlo::RngDistribution::NORMAL;
  int64_t site = streamSite(op);
  auto &stream = streams->generators.try_emplace(site, streams->nonce + uint32_t(site)).first->second;
  int64_t before = stream.cursor;
  Real a = number(args[0], 0), b = number(args[1], 0);
  if (normal ? !(b >= 0) : !(a < b))
    throw Error("invalid distribution parameters");
  Tensor result(args[0].element, indices(args[2]));
  for (int64_t i = 0; i < result.count(); ++i) {
    if (normal)
      put(result, i, a + b * stream.gaussian());
    else if (isa<IntegerType>(result.element))
      put(result, i, a + interval(stream, uint64_t(b - a - 1)));
    else {
      put(result, i, a + (b - a) * stream.uniform());
      if (number(result, i) >= b)
        put(result, i, a);
    }
  }
  stream.cursor += result.count();
  if (events) events->stream(site, stream.seed, before, stream.cursor);
  return {result};
}
} // namespace tspc::reference
