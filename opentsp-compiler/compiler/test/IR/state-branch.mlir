// RUN: tspc-opt %s --tsp-structure --emit-bytecode | tspc-opt --verify-roundtrip | FileCheck %s
// The true arm creates SSA value 5, the false arm yields state 0. The
// postdominating load must refer to version 4 selected at the join.
// CHECK: effects = [array<i64: 0, 0, 5>]
// CHECK-SAME: effects = [array<i64: 0, 4, 4>]
// CHECK: scf.if
// CHECK: tensor.extract
module attributes {tsp.program = {entry = @update, level = 0 : i64, revision = 3 : i64,
    source = "524e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @update(%s: tensor<8xi32>, %i: index, %v: i32, %c: i1) -> (tensor<8xi32>, i32) attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "state", type = tensor<8xi32>},
                {ordinal = 1 : i64, role = "index", type = index}, {ordinal = 2 : i64, role = "data", type = i32},
                {ordinal = 3 : i64, role = "condition", type = i1}],
      outputs = [{ordinal = 0 : i64, role = "state", type = tensor<8xi32>},
                 {ordinal = 1 : i64, role = "data", type = i32}]}} {
    %next = scf.if %c -> tensor<8xi32> {
      %new = tensor.insert %v into %s[%i] : tensor<8xi32>
      scf.yield %new : tensor<8xi32>
    } else {
      scf.yield %s : tensor<8xi32>
    }
    %current = tensor.extract %next[%i] : tensor<8xi32>
    return %next, %current : tensor<8xi32>, i32
  }
}
