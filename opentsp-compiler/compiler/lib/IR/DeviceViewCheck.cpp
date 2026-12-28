#include "DeviceViewCheck.h"
#include "DeviceAxes.h"

using namespace mlir;
namespace tspc::ir {
DeviceViewCheck::DeviceViewCheck(DeviceEmitter &device, Location loc)
    : device(device), b(device.b), loc(loc), words(b, loc, device.lanes),
      zero(words.constant(0)), one(words.constant(1)) {}

void DeviceViewCheck::validate(Value ok) {
  device.status.include(b, loc, arith::SubIOp::create(b, loc, one, ok), 1, 2);
}

LogicalResult DeviceViewCheck::units(const DeviceTensor &axes, ArrayRef<int64_t> larger,
                                       ArrayRef<int64_t> smaller) {
  if (axes.capacity < 0 || size_t(axes.capacity) + smaller.size() != larger.size())
    return failure();
  // Count consumed surviving axes. A true membership bit must remove a
  // singleton. Otherwise the next surviving extent must match. Matching
  // the final length also detects duplicate and out-of-range axes.
  DeviceAxes set(device, loc, larger.size(), axes);
  SmallVector<Value> state(smaller.size() + 1, zero);
  state[0] = one;
  for (auto [i, n] : llvm::enumerate(larger)) {
    auto remove = words.mask(set.member(i));
    for (size_t j = std::min(smaller.size(), i + 1) + 1; j--;) {
      Value skip = n == 1 ? state[j] : zero;
      Value keep = j && smaller[j - 1] == n ? state[j - 1] : zero;
      state[j] = arith::SelectOp::create(b, loc, remove, skip, keep);
    }
  }
  validate(state.back());
  return success();
}

LogicalResult DeviceViewCheck::lengths(const DeviceTensor &input, ArrayRef<int64_t> expected,
                                         ArrayRef<int64_t> repeat) {
  if (int64_t(expected.size()) != input.capacity || (!repeat.empty() && repeat.size() != expected.size()))
    return failure();
  for (auto [i, size] : llvm::enumerate(expected)) {
    auto value = input.read(device.moves, loc, SmallVector<int64_t>(device.lanes, i));
    if (!value.high)
      return failure();
    if (size < 0) {
      // Only for a zero source dimension. Any nonnegative repeat is
      // legal, including a repeat that cannot be narrowed to i32.
      device.status.include(b, loc, words.less(value, words.integer(0)), 1, 2);
      continue;
    }
    auto same = words.equal(value, words.integer(size));
    if (!repeat.empty() && repeat[i] && size != 1)
      same = arith::AddIOp::create(b, loc, same, words.equal(value, words.integer(1)));
    validate(same);
  }
  return success();
}
} // namespace tspc::ir
