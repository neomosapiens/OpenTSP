// SPDX-License-Identifier: Apache-2.0
// Arithmetic on the Arora V's DSP blocks and carry chains. With GOWIN the primitives are instantiated, so that every tool uses
// them; without it the same function is plain Verilog.

// Signed 27 x 36, two clocks of latency; three with INPUT_REG, which registers the operands in the DSP block.

module mul27x36 #(
    parameter bit INPUT_REG = 0
) (
    input  logic               clk,
    input  logic signed [26:0] a,
    input  logic signed [35:0] b,
    output logic signed [62:0] p
);
`ifdef GOWIN
    if (INPUT_REG) begin : g_in
        MULT27X36 #(.AREG_CLK("CLK0"), .BREG_CLK("CLK0"), .PREG_CLK("CLK0"), .OREG_CLK("CLK0"))
            u (.DOUT(p), .A(a), .B(b), .D(26'b0), .CLK({1'b0, clk}), .CE(2'b11), .RESET(2'b00), .PSEL(1'b0), .PADDSUB(1'b0));
    end else begin : g_no_in
        MULT27X36 #(.PREG_CLK("CLK0"), .OREG_CLK("CLK0"))
            u (.DOUT(p), .A(a), .B(b), .D(26'b0), .CLK({1'b0, clk}), .CE(2'b11), .RESET(2'b00), .PSEL(1'b0), .PADDSUB(1'b0));
    end
`else
    logic signed [26:0] a1;
    logic signed [35:0] b1;
    delay #(.W(63), .N(INPUT_REG)) u_in (.clk, .d({a, b}), .q({a1, b1}));
    logic signed [62:0] q;
    always_ff @(posedge clk) begin
        q <= 63'(a1) * 63'(b1);
        p <= q;
    end
`endif
endmodule

// Unsigned 11 x 11 with one clock of latency.
module mul11x11 (
    input  logic        clk,
    input  logic [10:0] a,
    input  logic [10:0] b,
    output logic [21:0] p
);
`ifdef GOWIN
    logic [23:0] q;
    MULT12X12 #(.AREG_CLK("BYPASS"), .BREG_CLK("BYPASS"), .PREG_CLK("BYPASS"), .OREG_CLK("CLK0"), .OREG_CE("CE0"), .OREG_RESET("RESET0"),
                .MULT_RESET_MODE("SYNC")) u (.DOUT(q), .A({1'b0, a}), .B({1'b0, b}), .CLK({1'b0, clk}), .CE(2'b11), .RESET(2'b00));
    assign p = q[21:0];
`else
    always_ff @(posedge clk) p <= a * b;
`endif
endmodule

// y = sub ? a - b : a + b on one carry chain; synthesis would build two.
module add_sub #(
    parameter int W = 32
) (
    input  logic [W-1:0] a,
    input  logic [W-1:0] b,
    input  logic         sub,
    output logic [W-1:0] y
);
`ifdef GOWIN
    logic [W:0] c;
    assign c[0] = sub;
    for (genvar i = 0; i < W; i++) begin : g_bit
        ALU #(.ALU_MODE(2)) u (.I0(a[i]), .I1(b[i]), .I3(~sub), .CIN(c[i]), .COUT(c[i+1]), .SUM(y[i]));
    end
`else
    assign y = sub ? a - b : a + b;
`endif
endmodule

// Signed A x B of any width from 27 x 36 multipliers. LATENCY is 2 for one multiplier, plus the levels of the adder tree.
module mul_wide #(
    parameter int A = 27,
    parameter int B = 36,
    parameter int LATENCY = 5
) (
    input  logic                  clk,
    input  logic signed [A-1:0]   a,
    input  logic signed [B-1:0]   b,
    output logic signed [A+B-1:0] p
);
    localparam int NA = (A - 1 + 25) / 26, NB = (B - 1 + 34) / 35, P = A + B;
    logic [26*NA:0] xa;
    logic [35*NB:0] xb;
    assign xa = {{26 * NA + 1 - A{a[A-1]}}, a};
    assign xb = {{35 * NB + 1 - B{b[B-1]}}, b};
    logic signed [P-1:0] part[8];
    for (genvar i = 0; i < NA; i++) begin : g_a
        for (genvar j = 0; j < NB; j++) begin : g_b
            logic signed [26:0] ca;
            logic signed [35:0] cb;
            logic signed [62:0] q;
            assign ca = {xa[26*NA] & (i == NA - 1), xa[26*i+:26]};
            assign cb = {xb[35*NB] & (j == NB - 1), xb[35*j+:35]};
            mul27x36 u (.clk, .a(ca), .b(cb), .p(q));
            assign part[i*NB+j] = P'(q) <<< (26 * i + 35 * j);
        end
    end
    for (genvar k = NA * NB; k < 8; k++) begin : g_none
        assign part[k] = '0;
    end
    localparam int LEVELS = $clog2(NA * NB);
    logic signed [P-1:0] sum;
    if (LEVELS == 0) begin : g_0
        assign sum = part[0];
    end else if (LEVELS == 1) begin : g_1
        always_ff @(posedge clk) sum <= part[0] + part[1];
    end else if (LEVELS == 2) begin : g_2
        logic signed [P-1:0] t0, t1;
        always_ff @(posedge clk) begin
            t0  <= part[0] + part[1];
            t1  <= part[2] + part[3];
            sum <= t0 + t1;
        end
    end else begin : g_3
        logic signed [P-1:0] t0, t1, t2, t3, u0, u1;
        always_ff @(posedge clk) begin
            t0  <= part[0] + part[1];
            t1  <= part[2] + part[3];
            t2  <= part[4] + part[5];
            t3  <= part[6] + part[7];
            u0  <= t0 + t1;
            u1  <= t2 + t3;
            sum <= u0 + u1;
        end
    end
    delay #(.W(P), .N(LATENCY - 2 - LEVELS)) u_out (.clk, .d(sum), .q(p));
endmodule

// N clocks of delay. Shift through registers on GW5AST-138B, which has no usable distributed RAM at 0.9 V.
module delay #(
    parameter int W = 1,
    parameter int N = 1
) (
    input  logic         clk,
    input  logic [W-1:0] d,
    output logic [W-1:0] q
);
    if (N == 0) begin : g_wire
        assign q = d;
    end else begin : g_reg
        (* syn_srlstyle = "registers" *) logic [N*W-1:0] r;
        logic [(N+1)*W-1:0] n;
        assign n = {r, d};
        always_ff @(posedge clk) r <= n[N*W-1:0];
        assign q = r[(N-1)*W+:W];
    end
endmodule
