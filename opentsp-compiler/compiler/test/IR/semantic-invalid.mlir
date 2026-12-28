// RUN: tspc-opt %s --split-input-file --verify-diagnostics
// expected-error @+1 {{undefined program entry}}
module attributes {tsp.program = {entry = @unknown, level = 0 : i64, revision = 0 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {}
// -----
// expected-error @+1 {{requires tsp.signature}}
module attributes {tsp.program = {entry = @run, level = 0 : i64, revision = 1 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @run() { return }
}
// -----
// expected-error @+1 {{unsupported program version}}
module attributes {tsp.program = {entry = @run, level = 0 : i64, revision = 1 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 2 : i64}} {
  func.func @run() attributes {tsp.signature = {inputs = [], outputs = []}} { return }
}
// -----
// expected-error @+1 {{invalid program level}}
module attributes {tsp.program = {entry = @run, level = 5 : i64, revision = 1 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @run() attributes {tsp.signature = {inputs = [], outputs = []}} { return }
}
// -----
// expected-error @+1 {{invalid program revision}}
module attributes {tsp.program = {entry = @run, level = 0 : i64, revision = -1 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @run() attributes {tsp.signature = {inputs = [], outputs = []}} { return }
}
// -----
// expected-error @+1 {{invalid source digest}}
module attributes {tsp.program = {entry = @run, level = 0 : i64, revision = 1 : i64,
    source = "not-a-digest", version = 1 : i64}} {
  func.func @run() attributes {tsp.signature = {inputs = [], outputs = []}} { return }
}
// -----
module attributes {tsp.program = {entry = @run, level = 0 : i64, revision = 1 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  // expected-error @+1 {{illegal in IR-0}}
  tsp_tile.resident @w : tensor<320x768xf16> role "weight" arg 0
  func.func @run() attributes {tsp.signature = {inputs = [], outputs = []}} { return }
}
// -----
module attributes {tsp.program = {entry = @run, level = 1 : i64, revision = 1 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @run() attributes {tsp.signature = {inputs = [], outputs = []}} {
    // expected-error @+1 {{illegal in IR-1}}
    %x = stablehlo.custom_call @unknown() : () -> tensor<i32>
    return
  }
}
// -----
// expected-error @+1 {{IR-2 requires a distributed plan}}
module attributes {tsp.program = {entry = @run, level = 2 : i64, revision = 1 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @run() attributes {tsp.signature = {inputs = [], outputs = []}} { return }
}
