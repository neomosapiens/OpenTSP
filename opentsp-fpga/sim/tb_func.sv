// SPDX-License-Identifier: Apache-2.0
module tb_func (input logic clk, input logic [31:0] in_[2], output logic [31:0] r);
    logic valid, busy;
    logic [4:0] tag;
    vxm_func dut (.clk, .reset(1'b0), .in_valid(1'b1), .fn(2'(in_[0] - 21)), .in_tag('0), .x(in_[1]), .out_valid(valid), .out_tag(tag), .r, .busy);
endmodule
