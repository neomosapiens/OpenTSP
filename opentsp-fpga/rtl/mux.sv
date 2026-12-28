// SPDX-License-Identifier: Apache-2.0
// Wide selections from Gowin's logic cells: a cell of eight LUTs has dedicated multiplexers that join its outputs, so that 4 to 1
// takes two LUTs a bit, 8 to 1 four and 32 to 1 sixteen. The open-source mapper does not find these by itself.

module mux4 #(
    parameter int W = 8
) (
    input  logic [3:0][W-1:0] x,
    input  logic [1:0]        s,
    output logic [W-1:0]      y
);
`ifdef GOWIN
    for (genvar b = 0; b < W; b++) begin : g_bit
        wire l0, l1;
        LUT3 #(.INIT(8'hCA)) u0 (.F(l0), .I0(x[0][b]), .I1(x[1][b]), .I2(s[0]));
        LUT3 #(.INIT(8'hCA)) u1 (.F(l1), .I0(x[2][b]), .I1(x[3][b]), .I2(s[0]));
        MUX2_LUT5 u2 (.O(y[b]), .I0(l0), .I1(l1), .S0(s[1]));
    end
`else
    assign y = x[s];
`endif
endmodule

module mux8 #(
    parameter int W = 8
) (
    input  logic [7:0][W-1:0] x,
    input  logic [2:0]        s,
    output logic [W-1:0]      y
);
`ifdef GOWIN
    logic [W-1:0] m0, m1;
    mux4 #(.W(W)) u0 (.x(x[3:0]), .s(s[1:0]), .y(m0));
    mux4 #(.W(W)) u1 (.x(x[7:4]), .s(s[1:0]), .y(m1));
    for (genvar b = 0; b < W; b++) begin : g_bit
        MUX2_LUT6 u2 (.O(y[b]), .I0(m0[b]), .I1(m1[b]), .S0(s[2]));
    end
`else
    assign y = x[s];
`endif
endmodule

module mux32 #(
    parameter int W = 8
) (
    input  logic [31:0][W-1:0] x,
    input  logic [4:0]         s,
    output logic [W-1:0]       y
);
`ifdef GOWIN
    logic [3:0][W-1:0] m;
    for (genvar i = 0; i < 4; i++) begin : g_part
        mux8 #(.W(W)) u (.x(x[8*i+:8]), .s(s[2:0]), .y(m[i]));
    end
    for (genvar b = 0; b < W; b++) begin : g_bit
        wire h0, h1;
        MUX2_LUT7 u0 (.O(h0), .I0(m[0][b]), .I1(m[1][b]), .S0(s[3]));
        MUX2_LUT7 u1 (.O(h1), .I0(m[2][b]), .I1(m[3][b]), .S0(s[3]));
        MUX2_LUT8 u2 (.O(y[b]), .I0(h0), .I1(h1), .S0(s[4]));
    end
`else
    assign y = x[s];
`endif
endmodule
