// SPDX-License-Identifier: Apache-2.0
module tb_dot (input logic clk, input logic [31:0] in_[32], output logic [31:0] r);
    logic [31:0][15:0] w, x;
    for (genvar i = 0; i < 32; i++) begin : g_in
        assign w[i] = in_[i/2][16*(i%2)+:16];
        assign x[i] = in_[16+i/2][16*(i%2)+:16];
    end
    logic phase = 0;
    always_ff @(posedge clk) phase <= ~phase;
    mxm_dot dut (.clk, .w(phase ? {w[31:24],w[15:8]} : {w[23:16],w[7:0]}),
                 .x(phase ? {x[31:24],x[15:8]} : {x[23:16],x[7:0]}), .r);
endmodule
