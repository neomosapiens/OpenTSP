// Shared output dimensions and lattice mapping for spatial windows.
#ifndef TSPC_REFERENCE_GEOMETRY_H
#define TSPC_REFERENCE_GEOMETRY_H
#include "Operators.h"

namespace tspc::reference {
inline int64_t dimension(__int128 n) {
  if (n < 0 || n > INT64_MAX)
    throw Error("invalid window dimension");
  return n;
}

struct Geometry {
  Extents kernel, stride, dilation, pads, output;
  bool transpose;

  Geometry(Call call, Dims spatial, Dims filter = {}) {
    transpose = call.name == "ConvTranspose";
    size_t rank = spatial.size();
    auto source = filter.empty() ? spatial : filter;
    kernel = call.array("kernel_shape", Extents(source.begin(), source.end()));
    stride = call.array("strides", Extents(rank, 1));
    dilation = call.array("dilations", Extents(rank, 1));
    pads = call.array("pads", Extents(rank * 2, 0));
    auto extra = call.array("output_padding", Extents(rank, 0));
    if (kernel.size() != rank || stride.size() != rank || dilation.size() != rank ||
        pads.size() != rank * 2 || extra.size() != rank || (!filter.empty() && Dims(kernel) != source))
      throw Error("inconsistent spatial dimensions");
    auto policy = call.text("auto_pad", "NOTSET");
    auto requested = call.array("output_shape");
    bool same = policy == "SAME_UPPER" || policy == "SAME_LOWER";
    if (!requested.empty() && (!transpose || requested.size() != rank))
      throw Error("invalid requested spatial dimensions");
    bool ceil = call.integer("ceil_mode");
    for (auto [i, n] : llvm::enumerate(spatial)) {
      if (kernel[i] <= 0 || stride[i] <= 0 || dilation[i] <= 0)
        throw Error("invalid kernel or step");
      __int128 size = __int128(kernel[i] - 1) * dilation[i] + 1;
      __int128 total = __int128(pads[i]) + pads[i + rank];
      if (same || !requested.empty()) {
        auto target = !requested.empty() ? __int128(requested[i]) : transpose ?
                      __int128(n) * stride[i] : (__int128(n) + stride[i] - 1) / stride[i];
        total = transpose ? __int128(n - 1) * stride[i] + extra[i] + size - target :
                            std::max<__int128>(0, (target - 1) * stride[i] + size - n);
        // A larger requested transpose domain leaves trailing positions
        // with no input contribution. Only the overlapping core needs pads.
        total = std::max<__int128>(total, 0);
        bool lower = transpose ? policy != "SAME_UPPER" : policy == "SAME_LOWER";
        pads[i] = dimension((total + int(lower)) / 2);
        pads[i + rank] = dimension(total - pads[i]);
        output.push_back(dimension(target));
      } else if (transpose) {
        output.push_back(dimension(__int128(n - 1) * stride[i] + extra[i] + size - total));
      } else {
        auto left = n + total - size + (ceil ? stride[i] - 1 : 0);
        auto extent = left < 0 ? 0 : left / stride[i] + 1;
        if (ceil && extent && (extent - 1) * stride[i] >= __int128(n) + pads[i])
          --extent;
        output.push_back(dimension(extent));
      }
    }
  }

  bool locate(Dims y, Dims k, Dims shape, Extents &x) const {
    for (size_t d = 0; d < kernel.size(); ++d) {
      auto delta = __int128(k[d]) * dilation[d] - pads[d];
      auto pos = transpose ? y[d + 2] - delta : __int128(y[d + 2]) * stride[d] + delta;
      if (transpose && pos % stride[d])
        return false;
      if (transpose)
        pos /= stride[d];
      if (pos < 0 || pos >= shape[d + 2])
        return false;
      x[d + 2] = pos;
    }
    return true;
  }
};
} // namespace tspc::reference
#endif
