#include "Operators.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::reference {
Tensor concatenate(ArrayRef<Tensor> args, int64_t axis) {
  if (args.empty())
    throw Error("missing Concat operands");
  auto shape = args.front().shape;
  if (axis < 0)
    axis += int64_t(shape.size());
  if (axis < 0 || size_t(axis) >= shape.size())
    throw Error("invalid Concat axis");
  shape[axis] = 0;
  for (auto &arg : args) {
    if (arg.shape.size() != shape.size())
      throw Error("invalid Concat rank");
    for (auto [i, d] : llvm::enumerate(arg.shape)) {
      if (int64_t(i) == axis) {
        if (shape[i] > INT64_MAX - d)
          throw Error("Concat extent overflow");
        shape[i] += d;
      } else if (d != shape[i])
        throw Error("invalid Concat extent");
    }
  }
  Tensor result(args.front().element, shape);
  if (result.count()) {
    auto rows = elements(ArrayRef<int64_t>(shape).take_front(axis));
    int64_t to = 0;
    for (int64_t i = 0; i < rows; ++i)
      for (auto &arg : args) {
        auto n = arg.count() / rows;
        result.copyFrom(to, arg, i * n, n);
        to += n;
      }
  }
  return result;
}

Tensor metadata(Application op, ArrayRef<Tensor> args) {
  auto &data = args[0];
  StringRef kind = op.getKind();
  auto type = getElementTypeOrSelf(op.getResult(0));
  int64_t rank = data.shape.size();
  if (kind == "Size") {
    Tensor result(type, {});
    result.write<int64_t>(0, data.count());
    return result;
  }
  if (kind == "Shape") {
    auto bound = [&](StringRef key, int64_t d) {
      auto n = op.integer(key).value_or(d);
      return std::clamp<int64_t>(n < 0 ? n + rank : n, 0, rank);
    };
    auto start = bound("start", 0);
    Tensor result(type, {std::max<int64_t>(0, bound("end", rank) - start)});
    for (int64_t i = 0; i < result.count(); ++i)
      result.write<int64_t>(i, data.shape[start + i]);
    return result;
  }
  if (kind == "Reshape") {
    if (args.size() != 2 || args[1].shape.size() != 1)
      throw Error("invalid Reshape operand");
    Extents requested;
    for (int64_t i = 0; i < args[1].count(); ++i)
      requested.push_back(args[1].read<int64_t>(i));
    auto shape = ir::resolveReshape(data.shape, requested, op.integer("allowzero").value_or(0));
    if (failed(shape))
      throw Error("invalid Reshape dimensions");
    Tensor result = data;
    result.shape = std::move(*shape);
    return result;
  }
  if (kind != "NonZero")
    throw Error("unhandled reference metadata operation");
  int64_t live = 0;
  for (int64_t i = 0; i < data.count(); ++i)
    live += number(data, i) != 0;
  Tensor result(type, {rank, live});
  int64_t col = 0;
  for (int64_t i = 0; i < data.count(); ++i) {
    if (number(data, i) == 0)
      continue;
    int64_t remaining = i;
    for (int64_t axis = rank; axis-- > 0;) {
      result.write<int64_t>(axis * live + col, remaining % data.shape[axis]);
      remaining /= data.shape[axis];
    }
    ++col;
  }
  return result;
}
} // namespace tspc::reference
