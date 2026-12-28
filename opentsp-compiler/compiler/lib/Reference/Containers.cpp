#include "Operators.h"
#include "tspc/Source/Import.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
namespace tspc::reference {
namespace {
int64_t offset(const Tensor &value, int64_t n, bool insertion) {
  if (value.count() != 1 || (!value.element.isInteger(32) && !value.element.isInteger(64)))
    throw Error("invalid sequence position");
  int64_t pos = value.element.isInteger(64) ? value.read<int64_t>(0) : value.read<int32_t>(0);
  if (pos < 0)
    pos += n;
  if (pos < 0 || pos > n || (!insertion && pos == n))
    throw Error("sequence index out of range");
  return pos;
}
} // namespace

Tensor container(Application op, ArrayRef<Tensor> args) {
  auto kind = op.getKind();
  Tensor result;
  result.element = getElementTypeOrSelf(op.getResult(0));
  if (kind == "SequenceConstruct" || kind == "Optional" || kind == "SequenceEmpty") {
    result.members.assign(args.begin(), args.end());
    return result;
  }
  if (kind == "SplitToSequence") {
    auto &x = args[0];
    auto k = axis(op.integer("axis").value_or(0), x.shape.size());
    auto n = x.shape[k];
    auto keep = args.size() > 1 || op.integer("keepdims").value_or(1);
    Extents sizes;
    if (args.size() > 1 && !args[1].shape.empty()) {
      sizes = indices(args[1]);
    } else {
      auto step = args.size() > 1 ? int64_t(number(args[1], 0)) : 1;
      if (step <= 0) throw Error("nonpositive sequence split size");
      for (int64_t left = n; left > 0; left -= std::min(step, left))
        sizes.push_back(std::min(step, left));
    }
    int64_t cursor = 0;
    int64_t inner = elements(Dims(x.shape).drop_front(k + 1));
    int64_t outer = elements(Dims(x.shape).take_front(k));
    for (auto count : sizes) {
      if (count < 0 || count > n - cursor) throw Error("invalid sequence chunk");
      auto dims = x.shape;
      dims[k] = count;
      if (!keep) dims.erase(dims.begin() + k);
      Tensor item(x.element, dims);
      for (int64_t row = 0; row < outer; ++row)
        item.copyFrom(row * count * inner, x, (row * n + cursor) * inner, count * inner);
      result.members.push_back(std::move(item));
      cursor += count;
    }
    if (cursor != n) throw Error("incomplete sequence partition");
    return result;
  }
  if (kind == "OptionalHasElement") {
    Tensor flag(result.element, {});
    flag.write<uint8_t>(0, !args.empty() && (!isa<source::OptionalType>(args[0].element) ||
                                              !args[0].members.empty()));
    return flag;
  }
  if (args.empty())
    throw Error("missing source container");
  auto &entries = args.front().members;
  if (kind == "OptionalGetElement") {
    if (!isa<source::OptionalType>(args.front().element))
      return args.front();
    if (entries.empty())
      throw Error("empty optional");
    return entries.front();
  }
  if (kind == "SequenceLength") {
    Tensor n(result.element, {});
    n.write<int64_t>(0, entries.size());
    return n;
  }
  if (kind == "SequenceAt")
    return entries.at(offset(args[1], entries.size(), false));
  if (kind == "SequenceInsert" || kind == "SequenceErase") {
    auto &updated = result.members;
    updated = entries;
    if (kind == "SequenceInsert") {
      size_t pos = args.size() == 3 ? offset(args[2], entries.size(), true) : entries.size();
      updated.insert(updated.begin() + pos, args[1]);
    } else {
      if (entries.empty())
        throw Error("cannot erase from empty sequence");
      size_t pos = args.size() == 2 ? offset(args[1], entries.size(), false) : entries.size() - 1;
      updated.erase(updated.begin() + pos);
    }
    return result;
  }
  if (kind == "ConcatFromSequence" && !entries.empty()) {
    int64_t axis = op.integer("axis").value();
    if (!op.integer("new_axis").value_or(0))
      return concatenate(entries, axis);
    Results items(entries.begin(), entries.end());
    int64_t rank = items.front().shape.size();
    if (axis < 0)
      axis += rank + 1;
    if (axis < 0 || axis > rank)
      throw Error("invalid stacked axis");
    for (auto &t : items) {
      if (t.shape != entries.front().shape)
        throw Error("different shapes in stacked sequence");
      t.shape.insert(t.shape.begin() + axis, 1);
    }
    return concatenate(items, axis);
  }
  throw Error("missing IR observation for " + kind.str());
}
} // namespace tspc::reference
