// RUN: tspc-opt %s --tsp-structure --tsp-distribute --tsp-tile --emit-bytecode | tspc-opt --verify-roundtrip | FileCheck %s
// CHECK: tsp.layout = {
// CHECK-SAME: lanes = 320 : i64
// CHECK-SAME: outputs = [array<i64: 0, 4>, array<i64: 0, 5>, array<i64: 1, 6>, array<i64: 1, 7>, array<i64: 2, 8>, array<i64: 2, 9>, array<i64: 3, 0>, array<i64: 3, 1>]
// CHECK-SAME: windows = [array<i64: 0, 0, 320>, array<i64: 0, 320, 1>,
// CHECK-SAME: array<i64: 4, 0, 320>, array<i64: 4, 320, 1>]
// CHECK-SAME: entry = @tile, level = 3 : i64, revision = 3 : i64
// CHECK: func.func @tile(
// CHECK: %[[A:.*]] = arith.addf %arg0, %arg2 : vector<320xf32>
// CHECK: %[[B:.*]] = arith.addf %arg1, %arg3 : vector<320xf32>
// CHECK: %[[C:.*]] = arith.addf %arg0, %arg2 : vector<320xf32>
// CHECK: %[[D:.*]] = arith.addf %arg1, %arg3 : vector<320xf32>
// CHECK: %[[E:.*]] = arith.subf %[[C]], %arg0 : vector<320xf32>
// CHECK: %[[F:.*]] = arith.subf %[[D]], %arg1 : vector<320xf32>
// CHECK: return %[[A]], %[[B]], %[[C]], %[[D]], %[[E]], %[[F]], %arg0, %arg1
module attributes {tsp.program = {entry = @compute, level = 0 : i64, revision = 0 : i64,
    source = "624e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @compute(%x: tensor<321xf32>, %y: tensor<321xf32>)
      -> (tensor<321xf32>, tensor<321xf32>, tensor<321xf32>, tensor<321xf32>) attributes {tsp.signature = {
    inputs = [{ordinal = 0 : i64, role = "data", type = tensor<321xf32>},
              {ordinal = 1 : i64, role = "data", type = tensor<321xf32>}],
    outputs = [{ordinal = 0 : i64, role = "data", type = tensor<321xf32>},
               {ordinal = 1 : i64, role = "data", type = tensor<321xf32>},
               {ordinal = 2 : i64, role = "data", type = tensor<321xf32>},
               {ordinal = 3 : i64, role = "data", type = tensor<321xf32>}]}} {
    %v0 = stablehlo.add %x, %y : tensor<321xf32>
    %v1 = stablehlo.add %x, %y : tensor<321xf32>
    %v2 = stablehlo.subtract %v1, %x : tensor<321xf32>
    return %v0, %v1, %v2, %x : tensor<321xf32>, tensor<321xf32>, tensor<321xf32>, tensor<321xf32>
  }
}
