// RUN: tspc-opt %s --emit-bytecode | tspc-opt --verify-roundtrip | FileCheck %s
// A dynamic tensor remains independent of any specific physical profile.
// CHECK: entry = @inference, level = 0 : i64, revision = 7 : i64
module attributes {tsp.program = {entry = @inference, level = 0 : i64, revision = 7 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @inference(%x: tensor<?xf32>) -> tensor<?xf32> attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "data", type = tensor<?xf32>}],
      outputs = [{ordinal = 0 : i64, role = "data", type = tensor<?xf32>}]}} {
    // CHECK: stablehlo.add %[[X:[a-zA-Z0-9_]+]], %[[X]] : tensor<?xf32>
    %y = stablehlo.add %x, %x : tensor<?xf32>
    return %y : tensor<?xf32>
  }
}
