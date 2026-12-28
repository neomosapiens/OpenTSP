// SPDX-License-Identifier: Apache-2.0
// Stand-ins for the Gowin primitives that rtl/mul.sv and rtl/mux.sv instantiate, so that the RTL can be simulated the way the board
// build compiles it. They model only the modes used there, and refuse others where a parameter selects them. They are written from
// the function that the RTL relies on, not from Gowin's own simulation models, which are not redistributable.
/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off UNUSEDPARAM */

module LUT3 #(
    parameter logic [7:0] INIT = 0
) (
    output wire F,
    input  wire I0, I1, I2
);
    assign F = INIT[{I2, I1, I0}];
endmodule

module MUX2_LUT5 (output wire O, input wire I0, I1, S0);
    assign O = S0 ? I1 : I0;
endmodule
module MUX2_LUT6 (output wire O, input wire I0, I1, S0);
    assign O = S0 ? I1 : I0;
endmodule
module MUX2_LUT7 (output wire O, input wire I0, I1, S0);
    assign O = S0 ? I1 : I0;
endmodule
module MUX2_LUT8 (output wire O, input wire I0, I1, S0);
    assign O = S0 ? I1 : I0;
endmodule

module ALU #(
    parameter int ALU_MODE = 0
) (
    input  wire I0, I1, I3, CIN,
    output wire COUT, SUM
);
    if (ALU_MODE != 2) begin : g_mode
        $error("only the add and subtract mode is modelled");
    end
    wire half = I0 ^ I1 ^ !I3;                           // I3: 1 adds, 0 subtracts
    assign SUM = half ^ CIN;
    assign COUT = half ? CIN : I0;
endmodule

module MULT27X36 #(
    parameter AREG_CLK = "BYPASS", BREG_CLK = "BYPASS", PREG_CLK = "BYPASS", OREG_CLK = "BYPASS"
) (
    output logic signed [62:0] DOUT,
    input  wire signed [26:0]  A,
    input  wire signed [35:0]  B,
    input  wire signed [25:0]  D,
    input  wire [1:0]          CLK, CE, RESET,
    input  wire                PSEL, PADDSUB
);
    if (PREG_CLK != "CLK0" | OREG_CLK != "CLK0" | AREG_CLK != BREG_CLK) begin : g_mode
        $error("only two registers on CLK0 are modelled, and a third for both operands");
    end
    logic signed [62:0] product;
    logic signed [26:0] a, a1;
    logic signed [35:0] b, b1;
    always_ff @(posedge CLK[0]) if (CE[0]) {a1, b1} <= {A, B};
    assign {a, b} = AREG_CLK == "CLK0" ? {a1, b1} : {A, B};
    always_ff @(posedge CLK[0])
        if (CE[0]) begin
            product <= 63'(a) * 63'(b);
            DOUT <= product;
            if (D != 0 | RESET != 0) $fatal(1, "the pre-adder and the reset are not modelled");
        end
endmodule

module MULT12X12 #(
    parameter AREG_CLK = "BYPASS", BREG_CLK = "BYPASS", PREG_CLK = "BYPASS", OREG_CLK = "BYPASS", OREG_CE = "CE0", OREG_RESET = "RESET0",
    parameter MULT_RESET_MODE = "SYNC"
) (
    output logic signed [23:0] DOUT,
    input  wire signed [11:0]  A, B,
    input  wire [1:0]          CLK, CE, RESET
);
    if (AREG_CLK != "BYPASS" | BREG_CLK != "BYPASS" | PREG_CLK != "BYPASS" | OREG_CLK != "CLK0") begin : g_mode
        $error("only the output register is modelled");
    end
    always_ff @(posedge CLK[0]) if (CE[0]) DOUT <= 24'(A) * 24'(B);
endmodule

module SDPX9B #(
    parameter bit READ_MODE = 0,
    parameter int BIT_WIDTH_0 = 36, BIT_WIDTH_1 = 36,
    parameter bit [2:0] BLK_SEL_0 = 0, BLK_SEL_1 = 0,
    parameter RESET_MODE = "SYNC"
) (
    output logic [35:0] DO,
    input  wire [35:0]  DI,
    input  wire [2:0]   BLKSELA, BLKSELB,
    input  wire [13:0]  ADA, ADB,
    input  wire         CLKA, CLKB, CEA, CEB, OCE, RESET
);
    if (!READ_MODE | BIT_WIDTH_0 != BIT_WIDTH_1 | (BIT_WIDTH_0 != 36 & BIT_WIDTH_0 != 18 & BIT_WIDTH_0 != 9)) begin : g_mode
        $error("only 512 x 36, 1024 x 18 and 2048 x 9 with the output register are modelled");
    end
    logic [8:0] mem[2048] /* verilator public_flat_rd */;
    logic [35:0] r;
    always_ff @(posedge CLKA)
        if (CEA & BLKSELA == BLK_SEL_0) begin
            case (BIT_WIDTH_0)
                36: begin
                    for (int i = 0; i < 4; i++) mem[{ADA[13:5],2'(i)}] <= DI[i*9+:9];
                    if (ADA[3:0] != 4'hF) $fatal(1, "byte writes are not modelled");
                end
                18: begin
                    for (int i = 0; i < 2; i++) mem[{ADA[13:4],1'(i)}] <= DI[i*9+:9];
                    if (ADA[1:0] != 2'b11) $fatal(1, "byte writes are not modelled");
                end
                default: mem[ADA[13:3]] <= DI[8:0];
            endcase
        end
    always_ff @(posedge CLKB) begin
        if (CEB & BLKSELB == BLK_SEL_1) begin
            case (BIT_WIDTH_1)
                36: for (int i = 0; i < 4; i++) r[i*9+:9] <= mem[{ADB[13:5],2'(i)}];
                18: r <= {18'b0, mem[{ADB[13:4],1'b1}], mem[{ADB[13:4],1'b0}]};
                default: r <= {27'b0, mem[ADB[13:3]]};
            endcase
        end
        if (OCE) DO <= r;
        if (RESET) $fatal(1, "the reset is not modelled");
    end
endmodule
