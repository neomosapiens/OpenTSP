// Exact logical codes. The observation ABI uses one byte per sub-byte
// element, as in a NumPy array. This is not a device storage encoding.
#include "Operators.h"
#include "tspc/Source/Import.h"
#include "tspc/Source/Elements.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/APFloat.h"
#include <cmath>

using namespace mlir;
namespace tspc::reference {
namespace {
int64_t readCode(const Tensor &tensor, int64_t pos, IntegerType type) {
  if (type.getWidth() == 32)
    return type.isUnsigned() ? int64_t(tensor.read<uint32_t>(pos)) : int64_t(tensor.read<int32_t>(pos));
  int64_t value = type.getWidth() <= 8 ? tensor.read<uint8_t>(pos) : tensor.read<uint16_t>(pos);
  int64_t range = int64_t(1) << type.getWidth();
  if (value >= range)
    throw Error("invalid logical integer code");
  return !type.isUnsigned() && value >= range / 2 ? value - range : value;
}

int64_t nearestEven(double x, int64_t lo, int64_t hi) {
  if (std::isnan(x))
    throw Error("undefined integer quantization of NaN");
  if (x <= double(lo))
    return lo;
  if (x >= double(hi))
    return hi;
  auto integral = int64_t(std::floor(x));
  double remainder = x - double(integral);
  return integral + int64_t(remainder > .5 || (remainder == .5 && integral % 2 != 0));
}

llvm::APFloat readAPFloat(const Tensor &tensor, int64_t pos, FloatType type) {
  uint64_t bits = 0;
  switch (tensor.width()) {
  case 1: bits = tensor.read<uint8_t>(pos); break;
  case 2: bits = tensor.read<uint16_t>(pos); break;
  case 4: bits = tensor.read<uint32_t>(pos); break;
  case 8: bits = tensor.read<uint64_t>(pos); break;
  default: throw Error("unsupported float quantization width");
  }
  return llvm::APFloat(type.getFloatSemantics(), llvm::APInt(type.getWidth(), bits));
}

llvm::APFloat rounded(const Tensor &tensor, int64_t pos, FloatType type) {
  auto mode = llvm::APFloat::rmNearestTiesToEven;
  if (auto from = dyn_cast<FloatType>(tensor.element)) {
    auto value = readAPFloat(tensor, pos, from);
    bool lost;
    value.convert(type.getFloatSemantics(), mode, &lost);
    return value;
  }
  llvm::APFloat value(type.getFloatSemantics());
  value.convertFromAPInt(llvm::APInt(32, tensor.read<uint32_t>(pos)), true, mode);
  return value;
}

double divideInSourceDtype(const Tensor &x, int64_t i, const Tensor &scales, int64_t j, FloatType precision) {
  if (precision) {
    auto a = rounded(x, i, precision);
    a.divide(rounded(scales, j, precision), llvm::APFloat::rmNearestTiesToEven);
    return a.convertToDouble();
  }
  if (auto ft = dyn_cast<FloatType>(x.element); ft && scales.element == x.element) {
    llvm::APFloat a = readAPFloat(x, i, ft);
    llvm::APFloat b = readAPFloat(scales, j, ft);
    a.divide(b, llvm::APFloat::rmNearestTiesToEven);
    return a.convertToDouble();
  }
  return double(number(x, i)) / double(number(scales, j));
}

struct Scales {
  int64_t inner = 0, width = 1, groups = 1, block = 1;
  bool perAxis = false;
  Scales(Application op, ArrayRef<int64_t> input, ArrayRef<int64_t> shape) {
    if (shape.empty() || (shape.size() == 1 && shape.front() == 1))
      return;
    int64_t axis = op.integer("axis").value_or(1);
    if (axis < 0)
      axis += int64_t(input.size());
    if (axis < 0 || size_t(axis) >= input.size())
      throw Error("invalid quantization axis");
    inner = elements(input.drop_front(axis + 1));
    width = input[axis];
    block = op.integer("block_size").value_or(0);
    if (!block) {
      if (shape.size() != 1 || shape.front() != width)
        throw Error("invalid per-axis scale shape");
      perAxis = true;
      return;
    }
    if (block < 0 || shape.size() != input.size())
      throw Error("invalid quantization block");
    groups = width / block + (width % block != 0);
    for (auto [i, n] : llvm::enumerate(shape))
      if (n != (int64_t(i) == axis ? groups : input[i]))
        throw Error("invalid blocked scale shape");
  }
  int64_t position(int64_t i) const {
    if (!inner)
      return 0;
    auto item = i / inner;
    if (perAxis)
      return item % width;
    return (item / width * groups + (item % width) / block) * inner + i % inner;
  }
};
} // namespace

Tensor quantize(Application op, ArrayRef<Tensor> args) {
  bool encode = op.getKind() == "QuantizeLinear";
  auto &x = args[0];
  auto &scales = args[1];
  Tensor out(getElementTypeOrSelf(op.getResult(0)), x.shape);
  auto type = encode ? out.element : x.element;
  auto code = dyn_cast<IntegerType>(type);
  auto operand = [&](Type t) { return isa<FloatType>(t) || (encode && t.isInteger(32)); };
  FloatType precision;
  if (int64_t named = encode ? op.integer("precision").value_or(0) : 0)
    precision = dyn_cast_if_present<FloatType>(source::elementType(op->getContext(), int(named)));
  if (!operand(scales.element) || !operand((encode ? x : out).element) ||
      (encode && op.integer("precision").value_or(0) && !precision))
    throw Error("invalid quantization precision");
  if (args.size() == 3 && ((args[2].shape != scales.shape && !(args[2].count() == 1 && scales.count() == 1)) ||
                           args[2].element != type))
    throw Error("mismatched zero point");
  Scales map(op, x.shape, scales.shape);
  if (!code) {
    for (int64_t i = 0; i < x.count(); ++i) {
      int64_t j = map.position(i);
      if (encode) {
        Real zero = args.size() == 3 ? number(args[2], j) : 0;
        Real scaled = divideInSourceDtype(x, i, scales, j, precision);
        convert(out, i, scaled + zero, op.integer("saturate").value_or(1));
      } else {
        Real scale = number(scales, j);
        Real zero = args.size() == 3 ? number(args[2], j) : 0;
        Real value = number(x, i);
        put(out, i, (value - zero) * scale);
      }
    }
    return out;
  }
  if (code.getWidth() > (encode ? 16u : 32u))
    throw Error("unhandled quantization width");
  int64_t range = int64_t(1) << code.getWidth();
  int64_t lo = code.isUnsigned() ? 0 : -range / 2;
  int64_t hi = lo + range - 1;
  for (int64_t i = 0; i < x.count(); ++i) {
    auto j = map.position(i);
    int64_t zero = args.size() == 3 ? readCode(args[2], j, code) : 0;
    if (encode) {
      double scaled = divideInSourceDtype(x, i, scales, j, precision);
      auto clipped = nearestEven(scaled, lo - zero, hi - zero) + zero;
      if (code.getWidth() <= 8)
        out.write<uint8_t>(i, clipped & (range - 1));
      else
        out.write<uint16_t>(i, clipped & (range - 1));
    } else if (code.getWidth() == 32) {
      double xf = double(float(readCode(x, i, code)));
      if (args.size() == 3) {
        double dx = xf - double(zero);
        put(out, i, Real(dx * double(number(scales, j))));
      } else {
        put(out, i, float(xf) * float(number(scales, j)));
      }
    } else {
      auto centered = readCode(x, i, code) - zero;
      put(out, i, float(centered) * float(number(scales, j)));
    }
  }
  return out;
}
} // namespace tspc::reference
