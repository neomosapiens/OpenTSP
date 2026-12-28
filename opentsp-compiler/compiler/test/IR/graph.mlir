// RUN: tspc-opt %s --verify-roundtrip | FileCheck %s
// RUN: tspc-opt %s --tsp-index --emit-bytecode | tspc-opt | FileCheck %s
// CHECK: captures = [array<i64: 0, 0, 1, 0, 1>, array<i64: 0, 0, 1, 1, 2>, array<i64: 0, 1, 3, 0, 1>]
// CHECK-SAME: uses = [array<i64: 0>, array<i64: 1, 2>, array<i64: 4>, array<i64: 1>, array<i64: 3, 1, 3>]
module attributes {
    tsp.program = {entry = @select, level = 0 : i64, revision = 3 : i64,
      source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64},
    tsp.graph = {revision = 3 : i64, types = [i1, i32, i32, i32, i32],
      operations = ["scf.if", "arith.subi", "scf.yield", "scf.yield", "func.return"],
      uses = [array<i64: 0>, array<i64: 1, 2>, array<i64: 4>, array<i64: 1>, array<i64: 3, 1, 3>],
      captures = [array<i64: 0, 0, 1, 0, 1>, array<i64: 0, 0, 1, 1, 2>, array<i64: 0, 1, 3, 0, 1>]}} {
  func.func @select(%c: i1, %x: i32, %y: i32) -> (i32, i32, i32) attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "condition", type = i1}, {ordinal = 1 : i64, role = "data", type = i32},
                {ordinal = 2 : i64, role = "data", type = i32}],
      outputs = [{ordinal = 0 : i64, role = "data", type = i32}, {ordinal = 1 : i64, role = "data", type = i32},
                 {ordinal = 2 : i64, role = "data", type = i32}]}} {
    %result = scf.if %c -> i32 {
      %d = arith.subi %x, %y : i32
      scf.yield %d : i32
    } else {
      scf.yield %x : i32
    }
    return %result, %x, %result : i32, i32, i32
  }
}
