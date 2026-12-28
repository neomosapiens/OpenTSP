// RUN: tspc-opt %s --verify-roundtrip --emit-bytecode | tspc-opt | FileCheck %s
// CHECK: tsp.distribution = {inputs = array<i64: 3, 7>, locals = [array<i64: 0>, array<i64: 1, 2>]
// CHECK-SAME: outputs = array<i64: 7, 3, 7, 7>
// CHECK-SAME: owners = array<i64: 3, 7, 3, 7>
// CHECK-SAME: returns = [array<i64: 2, 0, 3, 7>, array<i64: 2, 1, 2, 3>, array<i64: 2, 2, 3, 7>, array<i64: 2, 3, 0, 7>]
// CHECK-SAME: transfers = [array<i64: 1, 7, 3, 0, 1>, array<i64: 2, 3, 7, 1, 0>, array<i64: 0, 3, 7, 1, 1>, array<i64: 0, 3, 7, 2, 3>]
module attributes {
  tsp.program = {entry = @mix, level = 2 : i64, revision = 2 : i64,
    source = "524e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64},
  tsp.graph = {revision = 2 : i64, types = [i32, i32, i32, i32], captures = [],
    operations = ["arith.addi", "arith.subi", "func.return"],
    uses = [array<i64: 0, 1>, array<i64: 2, 0>, array<i64: 3, 2, 3, 0>]},
  tsp.rules = [
    {origins = [array<i64: 0, 0, 0, 0>], strategy = "elementwise", policy = "strict", effects = []},
    {origins = [array<i64: 0, 1, 0, 0>], strategy = "elementwise", policy = "strict", effects = []},
    {origins = [array<i64: 0, 2, -1, -1>], strategy = "return", policy = "strict", effects = []}],
  tsp.distribution = {revision = 2 : i64, ranks = array<i64: 3, 7>,
    placement = array<i64: 3, 7, 7>, inputs = array<i64: 3, 7>, outputs = array<i64: 7, 3, 7, 7>,
    owners = array<i64: 3, 7, 3, 7>, locals = [array<i64: 0>, array<i64: 1, 2>],
    transfers = [array<i64: 1, 7, 3, 0, 1>, array<i64: 2, 3, 7, 1, 0>,
                 array<i64: 0, 3, 7, 1, 1>, array<i64: 0, 3, 7, 2, 3>],
    returns = [array<i64: 2, 0, 3, 7>, array<i64: 2, 1, 2, 3>, array<i64: 2, 2, 3, 7>, array<i64: 2, 3, 0, 7>]}} {
  func.func @mix(%x: i32, %y: i32) -> (i32, i32, i32, i32) attributes {tsp.signature = {
    inputs = [{ordinal = 0 : i64, role = "data", type = i32}, {ordinal = 1 : i64, role = "data", type = i32}],
    outputs = [{ordinal = 0 : i64, role = "data", type = i32}, {ordinal = 1 : i64, role = "data", type = i32},
               {ordinal = 2 : i64, role = "data", type = i32}, {ordinal = 3 : i64, role = "data", type = i32}]}} {
    %a = arith.addi %x, %y : i32
    %s = arith.subi %a, %x : i32
    return %s, %a, %s, %x : i32, i32, i32, i32
  }
}
