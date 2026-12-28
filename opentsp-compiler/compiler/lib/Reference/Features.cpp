// Registered ONNX feature transforms. Maps retain typed keys and values,
// including strings, and acquire a dense order only at an explicit cast.
#include "Operators.h"
#include <cmath>
#include <numeric>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor column(Call call, StringRef words, StringRef numbers) {
  auto *ctx = call.op->getContext();
  if (auto a = call.op.params.getAs<ArrayAttr>(words)) {
    Tensor keys(source::StringType::get(ctx), {int64_t(a.size())});
    for (auto [i, w] : llvm::enumerate(a)) keys.strings->at(i) = cast<StringAttr>(w).str();
    return keys;
  }
  auto ids = call.array(numbers);
  Tensor keys(IntegerType::get(ctx, 64), {int64_t(ids.size())});
  for (auto [i, n] : llvm::enumerate(ids)) keys.write<int64_t>(i, n);
  return keys;
}

int64_t lookup(const Tensor &keys, const Tensor &x, int64_t i) {
  for (int64_t j = 0; j < keys.count(); ++j)
    if (keys.strings ? keys.stringAt(j) == x.stringAt(i) : number(keys, j) == std::trunc(number(x, i)))
      return j;
  return -1;
}

Tensor zipMap(Call call, const Tensor &x) {
  auto keys = column(call, "classlabels_strings", "classlabels_int64s");
  if (x.shape.empty() || x.shape.size() > 2 || keys.count() != x.shape.back())
    throw Error("inconsistent map columns");
  Tensor rows;
  rows.element = call.element;
  auto type = cast<source::SequenceType>(call.element).getElementType();
  for (int64_t r = 0; r < (x.shape.size() == 1 ? 1 : x.shape[0]); ++r) {
    Tensor values(x.element, keys.shape);
    values.copyFrom(0, x, r * keys.count(), keys.count());
    Tensor map;
    map.element = type;
    map.members = {keys, std::move(values)};
    rows.members.push_back(std::move(map));
  }
  return rows;
}

Tensor unpackMap(Call call, const Tensor &x) {
  auto &keys = x.members.at(0), &values = x.members.at(1);
  if (call.name == "DictVectorizer") {
    auto vocab = column(call, "string_vocabulary", "int64_vocabulary");
    Tensor out(call.element, vocab.shape);
    for (int64_t i = 0; i < vocab.count(); ++i) {
      auto from = lookup(keys, vocab, i);
      if (from >= 0) out.copyFrom(i, values, from, 1);
    }
    return out;
  }
  auto mode = call.text("map_form", "DENSE");
  bool sparse = mode == "SPARSE";
  if (!sparse && mode != "DENSE") throw Error("invalid map form");
  Tensor out(call.element, {sparse ? call.integer("max_map", 1) : keys.count()});
  auto order = sequence(keys.count());
  auto key = [&](int64_t i) { return keys.read<int64_t>(i); };
  llvm::sort(order, [&](auto a, auto b) { return key(a) < key(b); });
  for (auto [i, from] : llvm::enumerate(order)) {
    auto to = sparse ? key(from) : int64_t(i);
    if (to < 0 || to >= out.count()) throw Error("map key exceeds sparse range");
    if (values.element == out.element) out.copyFrom(to, values, from, 1);
    else if (out.strings) out.strings->at(to) = std::to_string(values.read<float>(from));
    else if (values.strings) {
      double v;
      if (StringRef(values.stringAt(from)).getAsDouble(v)) throw Error("invalid numeric map value");
      put(out, to, v);
    } else put(out, to, number(values, from));
  }
  return out;
}

Tensor categories(Call call, const Tensor &x) {
  bool hot = call.name == "OneHotEncoder";
  auto keys = column(call, x.strings ? "cats_strings" : "", x.strings ? "" : "cats_int64s");
  auto shape = x.shape;
  if (hot) shape.push_back(keys.count());
  Tensor out(call.element, shape);
  if (hot) {
    for (int64_t i = 0; i < x.count(); ++i) {
      int64_t k = lookup(keys, x, i);
      if (k >= 0) put(out, i * keys.count() + k, 1);
      else if (!call.integer("zeros", 1)) throw Error("category not found");
    }
    return out;
  }
  auto values = column(call, x.strings ? "" : "cats_strings", x.strings ? "cats_int64s" : "");
  if (keys.count() != values.count()) throw Error("mismatched category lists");
  for (int64_t i = 0; i < x.count(); ++i) {
    int64_t k = lookup(keys, x, i);
    if (k >= 0) out.copyFrom(i, values, k, 1);
    else if (out.strings) out.strings->at(i) = call.text("default_string", "_Unused");
    else put(out, i, call.integer("default_int64", -1));
  }
  return out;
}

Tensor vectorize(Call call) {
  auto sizes = call.array("inputdimensions");
  if (sizes.size() != call.inputs.size()) throw Error("feature width count mismatch");
  int64_t rows = call.inputs.front().shape.front(), total = 0;
  for (auto size : sizes) {
    if (size < 0 || size > INT64_MAX - total) throw Error("invalid vectorized width");
    total += size;
  }
  Tensor out(call.element, {rows, total});
  int64_t start = 0;
  for (auto [x, size] : llvm::zip(call.inputs, sizes)) {
    if (x.shape.empty() || x.shape.front() != rows) throw Error("inconsistent feature batches");
    auto width = x.shape.size() == 1 ? 1 : x.shape[1];
    for (int64_t i = 0; i < rows; ++i)
      for (int64_t j = 0; j < std::min(width, size); ++j)
        put(out, i * total + start + j, number(x, i * width + j));
    start += size;
  }
  return out;
}
} // namespace

Tensor features(Call call) {
  auto &x = call.inputs.front();
  if (call.name == "CastMap" || call.name == "DictVectorizer") return unpackMap(call, x);
  if (call.name == "ZipMap") return zipMap(call, x);
  if (call.name == "OneHotEncoder" || call.name == "CategoryMapper") return categories(call, x);
  if (call.name == "FeatureVectorizer") return vectorize(call);
  auto width = x.shape.empty() ? 1 : x.shape.back();
  Tensor out(call.element, x.shape);
  if (!width) return out;
  auto component = [&](StringRef key, int64_t j) {
    auto data = call.op.params.getAs<DenseF32ArrayAttr>(key);
    if (!data || (data.size() != 1 && data.size() != width)) throw Error("missing feature parameters");
    return data.asArrayRef()[data.size() == 1 ? 0 : j];
  };
  auto ints = call.array("imputed_value_int64s");
  auto mode = call.text("norm", "MAX");
  for (int64_t row = 0; row < x.count(); row += width) {
    Real norm = 0;
    if (call.name == "Normalizer") {
      for (int64_t j = 0; j < width; ++j) {
        Real v = std::abs(number(x, row + j));
        if (mode == "L2") norm += v * v;
        else if (mode == "L1") norm += v;
        else if (mode == "MAX") norm = std::max(v, norm);
        else throw Error("invalid normalizer mode");
      }
      if (mode == "L2") norm = std::sqrt(norm);
    }
    for (int64_t j = 0; j < width; ++j) {
      auto v = number(x, row + j);
      if (call.name == "Normalizer") v = norm ? v / norm : v;
      else if (call.name == "Scaler") v = (v - component("offset", j)) * component("scale", j);
      else if (x.element.isInteger()) {
        if (ints.size() != 1 && int64_t(ints.size()) != width) throw Error("invalid imputation parameters");
        if (v == call.integer("replaced_value_int64")) v = ints[ints.size() == 1 ? 0 : j];
      } else {
        auto old = call.scalar("replaced_value_float", 0);
        if (v == old || (std::isnan(v) && std::isnan(old))) v = component("imputed_value_floats", j);
      }
      put(out, row + j, v);
    }
  }
  return out;
}
} // namespace tspc::reference
