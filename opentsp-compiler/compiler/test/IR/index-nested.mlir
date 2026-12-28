// RUN: tspc-opt %s --tsp-index --emit-bytecode | tspc-opt --verify-roundtrip | FileCheck %s
// Both repeated uses inside the nested branch cross two lexical boundaries.
// CHECK: captures = [array<i64: 0, 0, 1, 0, 0>, array<i64: 1, 0, 2, 0, 1>, array<i64: 0, 0, 2, 0, 1>, array<i64: 1, 0, 2, 1, 1>, array<i64: 0, 0, 2, 1, 1>]
// CHECK-SAME: operations = ["scf.if", "scf.if", "arith.addi", "scf.yield", "scf.yield", "func.return"]
// CHECK-SAME: types = [i1, i32, i32]
// CHECK-SAME: uses = [array<i64: 0>, array<i64: 0>, array<i64: 1, 1>, array<i64>, array<i64>, array<i64>]
module attributes {tsp.program = {entry = @outer, level = 0 : i64, revision = 2 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @outer(%c: i1, %x: i32) attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "condition", type = i1}, {ordinal = 1 : i64, role = "data", type = i32}],
      outputs = []}} {
    scf.if %c {
      scf.if %c {
        %v = arith.addi %x, %x : i32
      }
    }
    return
  }
}
