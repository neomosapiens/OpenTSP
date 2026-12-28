// RUN: tspc-opt %s -split-input-file -verify-diagnostics
module {
  tsp_tile.resident @w : tensor<320x768xf16> role "weight" arg 0
  func.func @rows(%x: vector<320xf16>) -> vector<320xf32> {
    // expected-error @+1 {{at most mxm.f16_rows rows}}
    %y = tsp_tile.matvec @w[0 len 320, 0 len 320], %x : vector<320xf16> -> vector<320xf32>
    return %y : vector<320xf32>
  }
}
// -----
module {
  tsp_tile.resident @w : tensor<320x768xf16> role "weight" arg 0
  func.func @write_weight(%x: vector<320xf16>, %r: i32) {
    // expected-error @+1 {{only state residents are written}}
    tsp_tile.write_row %x, @w[%r, 0 len 320] : vector<320xf16>
    return
  }
}
