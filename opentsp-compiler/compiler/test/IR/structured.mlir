// RUN: tspc-opt %s --verify-roundtrip --emit-bytecode | tspc-opt | FileCheck %s
// CHECK: level = 1 : i64
// CHECK-SAME: effects = [array<i64: 0, 0, 0>]
// CHECK-SAME: effects = [array<i64: 0, 0, 4>]
// CHECK-SAME: effects = [array<i64: 0, 4, 4>]
// CHECK: return %{{.*}}, %{{.*}}, %{{.*}} : i32, i32, tensor<8xi32>
module attributes {
  tsp.program = {entry = @advance, level = 1 : i64, revision = 1 : i64,
    source = "524e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64},
  tsp.graph = {revision = 1 : i64, types = [tensor<8xi32>, index, i32, i32, tensor<8xi32>, i32],
    operations = ["tensor.extract", "tensor.insert", "tensor.extract", "func.return"],
    uses = [array<i64: 0, 1>, array<i64: 2, 0, 1>, array<i64: 4, 1>, array<i64: 3, 5, 4>], captures = []},
  tsp.rules = [
    {origins = [array<i64: 0, 0, 0, 0>], strategy = "read", policy = "strict", effects = [array<i64: 0, 0, 0>]},
    {origins = [array<i64: 0, 1, 0, 0>], strategy = "update", policy = "strict", effects = [array<i64: 0, 0, 4>]},
    {origins = [array<i64: 0, 2, 0, 0>], strategy = "read", policy = "strict", effects = [array<i64: 0, 4, 4>]},
    {origins = [array<i64: 0, 3, -1, -1>], strategy = "return", policy = "strict", effects = []}]} {
  func.func @advance(%state: tensor<8xi32>, %i: index, %v: i32) -> (i32, i32, tensor<8xi32>) attributes {tsp.signature = {
    inputs = [{ordinal = 0 : i64, role = "state", type = tensor<8xi32>},
              {ordinal = 1 : i64, role = "index", type = index}, {ordinal = 2 : i64, role = "data", type = i32}],
    outputs = [{ordinal = 0 : i64, role = "data", type = i32}, {ordinal = 1 : i64, role = "data", type = i32},
               {ordinal = 2 : i64, role = "state", type = tensor<8xi32>}]}} {
    %old = tensor.extract %state[%i] : tensor<8xi32>
    %updated = tensor.insert %v into %state[%i] : tensor<8xi32>
    %new = tensor.extract %updated[%i] : tensor<8xi32>
    return %old, %new, %updated : i32, i32, tensor<8xi32>
  }
}
