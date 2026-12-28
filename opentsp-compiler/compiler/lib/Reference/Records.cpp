// Byte-stream decoding and bag-of-ngrams evaluation for the test observer.
#include "Operators.h"
#include <FreeImage.h>
#include <memory>

using namespace mlir;
namespace tspc::reference {
namespace {
Tensor decode(Call call) {
  auto &buffer = call.inputs.front();
  if (buffer.shape.size() != 1 || buffer.width() != 1 ||
      buffer.count() <= 0 || buffer.count() > UINT32_MAX)
    throw Error("invalid image byte stream");
  std::vector<BYTE> bytes(buffer.count());
  buffer.copy(0, bytes);
  using Stream = std::unique_ptr<FIMEMORY, decltype(&FreeImage_CloseMemory)>;
  using Image = std::unique_ptr<FIBITMAP, decltype(&FreeImage_Unload)>;
  Stream stream(FreeImage_OpenMemory(bytes.data(), bytes.size()), FreeImage_CloseMemory);
  if (!stream)
    throw Error("cannot open image stream");
  auto codec = FreeImage_GetFileTypeFromMemory(stream.get());
  if (codec == FIF_UNKNOWN)
    throw Error("unknown image encoding");
  Image raw(FreeImage_LoadFromMemory(codec, stream.get(), codec == FIF_JPEG ? JPEG_ACCURATE : 0),
            FreeImage_Unload);
  if (!raw)
    throw Error("invalid image encoding");
  Image rgb(FreeImage_ConvertTo24Bits(raw.get()), FreeImage_Unload);
  if (!rgb)
    throw Error("invalid image color space");
  int64_t width = FreeImage_GetWidth(rgb.get()), height = FreeImage_GetHeight(rgb.get());
  auto format = call.text("pixel_format", "RGB");
  bool gray = format == "Grayscale", bgr = format == "BGR";
  if (!gray && !bgr && format != "RGB")
    throw Error("undefined image format");
  Tensor out(call.element, {height, width, gray ? 1 : 3});
  for (int64_t row = 0; row < height; ++row) {
    auto *p = FreeImage_GetScanLine(rgb.get(), height - 1 - row);
    for (int64_t col = 0; col < width; ++col, p += 3) {
      int64_t pixel = row * width + col;
      uint8_t red = p[FI_RGBA_RED], green = p[FI_RGBA_GREEN], blue = p[FI_RGBA_BLUE];
      if (gray) {
        // ITU-R 601 luma rounded once, in unsigned fixed point.
        auto y = (19595 * red + 38470 * green + 7471 * blue + 32768) >> 16;
        out.write<uint8_t>(pixel, y);
      } else {
        out.write<uint8_t>(3 * pixel, bgr ? blue : red);
        out.write<uint8_t>(3 * pixel + 1, green);
        out.write<uint8_t>(3 * pixel + 2, bgr ? red : blue);
      }
    }
  }
  return out;
}

Tensor ngrams(Call call) {
  auto &x = call.inputs.front();
  auto offsets = call.array("ngram_counts"), columns = call.array("ngram_indexes");
  auto pool = call.array("pool_int64s");
  auto weights = call.op.params.getAs<DenseF32ArrayAttr>("weights");
  auto mode = call.text("mode");
  int64_t min = call.integer("min_gram_length"), max = call.integer("max_gram_length");
  int64_t skip = call.integer("max_skip_count");
  if (columns.empty() || x.shape.empty() || x.shape.size() > 2 || offsets.empty() ||
      (weights && weights.size() != int64_t(columns.size())) || skip < 0)
    throw Error("invalid vocabulary");
  int64_t rows = x.shape.size() == 2 ? x.shape.front() : 1;
  int64_t tokens = x.shape.back(), last = *std::max_element(columns.begin(), columns.end());
  if (last < 0 || last == INT64_MAX)
    throw Error("invalid vocabulary dimension");
  auto shape = x.shape;
  shape.back() = last + 1;
  Tensor result(call.element, shape);
  offsets.push_back(pool.size());
  size_t term = 0;
  for (int64_t size = 1; size < int64_t(offsets.size()); ++size) {
    if (offsets[size - 1] < 0 || offsets[size] < offsets[size - 1] ||
        offsets[size] > int64_t(pool.size()) || (offsets[size] - offsets[size - 1]) % size)
      throw Error("inconsistent ngram offsets");
    for (int64_t a = offsets[size - 1]; a < offsets[size]; a += size, ++term) {
      if (term >= columns.size() || columns[term] < 0)
        throw Error("missing ngram column");
      if (size < min || size > max || size > tokens) continue;
      int64_t maxSkip = size == 1 ? 0 : std::min(skip, (tokens - size) / (size - 1));
      for (int64_t b = 0; b < rows; ++b) {
        int64_t count = 0;
        for (int64_t step = 1; step <= maxSkip + 1; ++step)
          for (int64_t start = 0; start < tokens - (size - 1) * step; ++start) {
            int64_t j = 0;
            for (; j < size; ++j)
              if (number(x, b * tokens + start + j * step) != pool[a + j]) break;
            count += j == size;
          }
        Real weight = !weights || mode == "TF" ? 1 : weights[term];
        int64_t dest = b * (last + 1) + columns[term];
        put(result, dest, number(result, dest) + weight * (mode == "IDF" ? count != 0 : count));
      }
    }
  }
  if (term != columns.size()) throw Error("extra ngram column");
  return result;
}
} // namespace

Results records(Call call) {
  return {call.name == "ImageDecoder" ? decode(call) : ngrams(call)};
}
} // namespace tspc::reference
