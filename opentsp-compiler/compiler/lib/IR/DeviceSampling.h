#ifndef TSPC_IR_DEVICESAMPLING_H
#define TSPC_IR_DEVICESAMPLING_H
#include "DeviceArithmetic.h"
#include "DeviceParameters.h"
#include "DeviceVectors.h"

namespace tspc::ir {
struct DeviceSampling : DeviceVectors {
  using DeviceVectors::DeviceVectors;
  using Shape = llvm::ArrayRef<int64_t>;
  using Weights = llvm::SmallVector<Value, 4>;

  DeviceValue sample(const DeviceTensor &src, Shape base, Shape spatial, llvm::ArrayRef<Weights> weights,
                     bool nearest);
  Value before(Value a, Value d) {
    return mlir::arith::CmpFOp::create(b, loc, mlir::arith::CmpFPredicate::OLT, a, d);
  }
  Value filter(Value distance, bool cubic, float a) {
    auto one = c(1), zero = c(0);
    if (!cubic)
      return max(zero, sub(one, distance));
    // The factored outer polynomial is well conditioned close to 2.
    auto inner = add(one, mul(mul(distance, distance), sub(mul(c(a + 2), distance), c(a + 3))));
    auto gap = sub(c(2), distance);
    auto outer = mul(mul(c(a), sub(distance, one)), mul(gap, gap));
    return select(before(distance, one), inner, select(before(distance, c(2)), outer, zero));
  }

};
} // namespace tspc::ir
#endif
