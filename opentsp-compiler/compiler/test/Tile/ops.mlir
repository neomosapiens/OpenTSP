// RUN: tspc-opt %s | tspc-opt | FileCheck %s
module {
  tsp_tile.resident @w : tensor<320x768xf16> role "weight" arg 7
  tsp_tile.resident @b : tensor<768xf32> role "weight" arg 8
  tsp_tile.resident @kpool : tensor<256x768xf16> role "state" arg 5
  // CHECK-LABEL: func.func @piece
  func.func @piece(%x: vector<320xf16>, %slot: i32) -> vector<320xf32> {
    // CHECK: tsp_tile.matvec @w[0 len 160, 320 len 320]
    %y = tsp_tile.matvec @w[0 len 160, 320 len 320], %x : vector<320xf16> -> vector<320xf32>
    // CHECK: tsp_tile.load @b[0, 640 len 128]
    %bias = tsp_tile.load @b[0, 640 len 128] : vector<320xf32>
    %z = arith.addf %y, %bias : vector<320xf32>
    // CHECK: tsp_tile.reduce_bcast "add"
    %s = tsp_tile.reduce_bcast "add" %z : vector<320xf32>
    %t = tsp_tile.shift %s by -160 : vector<320xf32>
    %d = tsp_tile.matvec_dyn [%x, %x], %x : (vector<320xf16>, vector<320xf16>), vector<320xf16> -> vector<320xf32>
    // CHECK: tsp_tile.write_row
    tsp_tile.write_row %x, @kpool[%slot, 0 len 320] : vector<320xf16>
    %r = arith.addf %t, %d : vector<320xf32>
    return %r : vector<320xf32>
  }
}
