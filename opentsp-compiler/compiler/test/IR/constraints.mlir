// RUN: tspc-opt %s --verify-roundtrip --emit-bytecode | tspc-opt --tsp-structure | FileCheck %s
// RUN: tspc-opt %s --tsp-structure --emit-bytecode | tspc-opt --verify-roundtrip | FileCheck %s
// CHECK: tsp.facts = {dimensions = [array<i64: 0, 0, 0, 0, 24, 4>, array<i64: 1, 0, 0, 0, 24, 4>, array<i64: 2, 0, 0, 0, 24, 4>], revision = 7 : i64}
// CHECK-SAME: origins = [array<i64: 0, 0, 1, 0>]
// CHECK: stablehlo.subtract
// CHECK-SAME: tsp.slots = {inputs = array<i64: 0, -1, 1>, outputs = array<i64: -1, 0, -1>}
module attributes {
  tsp.program = {entry = @run, level = 0 : i64, revision = 6 : i64,
    source = "a24e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64},
  tsp.constraints = [{symbol = "batch", min = 0 : i64, max = 24 : i64, multiple = 4 : i64,
                      axes = [array<i64: 0, 0>, array<i64: 1, 0>]}]} {
  func.func @run(%a: tensor<?x3xf32>, %b: tensor<?x3xf32>) -> tensor<?x3xf32> attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "data", type = tensor<?x3xf32>},
                {ordinal = 1 : i64, role = "data", type = tensor<?x3xf32>}],
      outputs = [{ordinal = 0 : i64, role = "data", type = tensor<?x3xf32>}]}} {
    %v = stablehlo.subtract %a, %b {tsp.slots = {inputs = array<i64: 0, -1, 1>, outputs = array<i64: -1, 0, -1>}} : tensor<?x3xf32>
    return %v : tensor<?x3xf32>
  }
}
