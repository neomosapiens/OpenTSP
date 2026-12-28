// RUN: tspc-opt %s --split-input-file --verify-diagnostics
module {
  // expected-error @+1 {{output port count}}
  func.func @lost(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
      attributes {tsp.signature = {
        inputs = [{name = "x", ordinal = 0 : i64, role = "data", type = tensor<4xf32>}],
        outputs = [{name = "left", ordinal = 0 : i64, role = "data", type = tensor<4xf32>}]
      }} {
    return %x, %x : tensor<4xf32>, tensor<4xf32>
  }
}
// -----
module {
  // expected-error @+1 {{output port ordinal}}
  func.func @duplicate() -> (i32, i32) attributes {tsp.signature = {inputs = [], outputs = [
      {ordinal = 0 : i64, role = "data", type = i32},
      {ordinal = 0 : i64, role = "data", type = i32}]}} {
    %v = arith.constant 0 : i32
    return %v, %v : i32, i32
  }
}
// -----
module {
  // expected-error @+1 {{input port type}}
  func.func @wrong(%arg: tensor<?xi64>) attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "index", type = tensor<?xi32>}], outputs = []}} {
    return
  }
}
// -----
module {
  // expected-error @+1 {{duplicate input port name}}
  func.func @alias(%arg: i32, %other: i32) attributes {tsp.signature = {inputs = [
      {ordinal = 0 : i64, role = "data", type = i32, name = "n"},
      {ordinal = 1 : i64, role = "index", type = i32, name = "n"}], outputs = []}} {
    return
  }
}
// -----
module {
  // expected-error @+1 {{input port role}}
  func.func @unknown(%arg: i32) attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "mystery", type = i32}], outputs = []}} {
    return
  }
}
// -----
module {
  // expected-error @+1 {{invalid output port record}}
  func.func @malformed() -> i32 attributes {tsp.signature = {inputs = [], outputs = ["abc"]}} {
    %v = arith.constant 0 : i32
    return %v : i32
  }
}
// -----
module {
  // expected-error @+1 {{requires inputs and outputs}}
  func.func @unsigned() attributes {tsp.signature = {inputs = []}} {
    return
  }
}
