// RUN: tspc-opt %s --emit-bytecode | tspc-opt --verify-roundtrip | FileCheck %s
// Two public results may alias one SSA value. Their names and positions survive.
module {
  // CHECK-LABEL: func.func @twice
  func.func @twice(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
      attributes {tsp.signature = {
        inputs = [{name = "x", ordinal = 0 : i64, role = "data", type = tensor<4xf32>}],
        outputs = [{name = "left", ordinal = 0 : i64, role = "data", type = tensor<4xf32>},
                   {name = "right", ordinal = 1 : i64, role = "data", type = tensor<4xf32>}]
      }} {
    // CHECK-SAME: name = "left", ordinal = 0
    // CHECK-SAME: name = "right", ordinal = 1
    // CHECK: return %[[X:[a-zA-Z0-9_]+]], %[[X]] : tensor<4xf32>, tensor<4xf32>
    return %x, %x : tensor<4xf32>, tensor<4xf32>
  }
}
