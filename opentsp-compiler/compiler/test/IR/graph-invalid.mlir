// RUN: tspc-opt %s --split-input-file --verify-diagnostics
// expected-error @+1 {{stale graph revision}}
module attributes {
    tsp.program = {entry = @forward, level = 0 : i64, revision = 4 : i64,
      source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64},
    tsp.graph = {revision = 3 : i64, types = [i32], operations = ["func.return"],
      uses = [array<i64: 0>], captures = []}} {
  func.func @forward(%x: i32) -> i32 attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "data", type = i32}],
      outputs = [{ordinal = 0 : i64, role = "data", type = i32}]}} {
    return %x : i32
  }
}
// -----
// expected-error @+1 {{inconsistent graph uses}}
module attributes {
    tsp.program = {entry = @diff, level = 0 : i64, revision = 0 : i64,
      source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64},
    tsp.graph = {revision = 0 : i64, types = [i32, i32, i32], operations = ["arith.subi", "func.return"],
      uses = [array<i64: 0, 1>, array<i64: 2>], captures = []}} {
  func.func @diff(%x: i32, %y: i32) -> i32 attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "data", type = i32}, {ordinal = 1 : i64, role = "data", type = i32}],
      outputs = [{ordinal = 0 : i64, role = "data", type = i32}]}} {
    %result = arith.subi %y, %x : i32
    return %result : i32
  }
}
// -----
// expected-error @+1 {{inconsistent graph captures}}
module attributes {
    tsp.program = {entry = @choose, level = 0 : i64, revision = 0 : i64,
      source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64},
    tsp.graph = {revision = 0 : i64, types = [i1, i32, i32], operations = ["scf.if", "scf.yield", "scf.yield", "func.return"],
      uses = [array<i64: 0>, array<i64: 1>, array<i64: 1>, array<i64: 2>],
      captures = [array<i64: 0, 0, 1, 0, 1>]}} {
  func.func @choose(%c: i1, %x: i32) -> i32 attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "condition", type = i1}, {ordinal = 1 : i64, role = "data", type = i32}],
      outputs = [{ordinal = 0 : i64, role = "data", type = i32}]}} {
    %v = scf.if %c -> i32 {
      scf.yield %x : i32
    } else {
      scf.yield %x : i32
    }
    return %v : i32
  }
}
