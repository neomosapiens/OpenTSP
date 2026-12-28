#include "DeviceAxes.h"

using namespace mlir;
namespace tspc::ir {
DeviceAxes::DeviceAxes(DeviceEmitter &device, Location loc, int64_t rank, const DeviceTensor &input)
    : b(device.b), loc(loc), words(b, loc, device.lanes), count(input.capacity) {
  present.assign(rank, words.constant(0));
  for (int64_t j = 0; j < count; ++j) {
    auto x = input.read(device.moves, loc, SmallVector<int64_t>(device.lanes, j));
    auto literal = [&](int64_t n) { return x.high ? words.integer(n) : DeviceValue(words.constant(n)); };
    for (int64_t axis = 0; axis < rank; ++axis) {
      auto positive = words.equal(x, literal(axis));
      auto negative = words.equal(x, literal(axis - rank));
      Value hit = arith::AddIOp::create(b, loc, positive, negative);
      present[axis] = arith::SelectOp::create(b, loc, words.mask(hit), hit, present[axis]);
    }
  }
}

void DeviceAxes::subsets(llvm::function_ref<void(ArrayRef<int64_t>, Value)> visit) {
  SmallVector<int64_t> selected;
  auto choose = [&](auto &self, int64_t start, Value active) -> void {
    int64_t remaining = count - selected.size();
    if (!remaining)
      return visit(selected, active);
    for (int64_t i = start; i <= int64_t(present.size()) - remaining; ++i) {
      selected.push_back(i);
      Value match = arith::MulIOp::create(b, loc, active, present[i]);
      self(self, i + 1, match);
      selected.pop_back();
    }
  };
  choose(choose, 0, words.constant(1));
}
} // namespace tspc::ir
