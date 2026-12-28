// RUN: tspc-opt %s --tsp-structure --tsp-distribute --tsp-tile --tsp-schedule --emit-bytecode | tspc-opt --verify-roundtrip | FileCheck %s
// CHECK: entry = @tile, level = 4 : i64, revision = 4 : i64
// CHECK-SAME: tsp.schedule = {arguments = [array<i64: 0, 0, 0, 1, 2, 3>, array<i64: 1, 0, 44, 45, 46, 47>]
// CHECK-SAME: instructions = [{cycle =
// CHECK-SAME: queue =
// CHECK-SAME: text = "read
// CHECK-SAME: pages = 0 : i64
// CHECK-SAME: results = [array<i64: 0, 4096,
// CHECK-SAME: array<i64: 1, 0, 0, 1, 2, 3>]
module attributes {tsp.program = {entry = @pair, level = 0 : i64, revision = 0 : i64,
    source = "e24e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @pair(%x: tensor<16xf32>, %y: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) attributes {
    tsp.signature = {inputs = [{ordinal = 0 : i64, role = "data", type = tensor<16xf32>},
                               {ordinal = 1 : i64, role = "data", type = tensor<16xf32>}],
                     outputs = [{ordinal = 0 : i64, role = "data", type = tensor<16xf32>},
                                {ordinal = 1 : i64, role = "data", type = tensor<16xf32>}]}} {
    %z = stablehlo.subtract %x, %y : tensor<16xf32>
    return %z, %x : tensor<16xf32>, tensor<16xf32>
  }
}
