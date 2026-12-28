// SPDX-License-Identifier: Apache-2.0
module tb_lane (input logic clk, input logic [31:0] in_[4], output logic [31:0] r);
    vxm_lane dut (.clk, .fn(in_[0][5:0]), .t(in_[0][11:8]), .d(in_[0][15:12]), .x(in_[1]), .y(in_[2]), .m(in_[3]), .r);
endmodule
