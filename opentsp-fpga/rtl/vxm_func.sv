// SPDX-License-Identifier: Apache-2.0
// The transcendental unit for f32: Exp, TanH and RSqrt, correctly rounded, one result per clock. The latency depends on the
// function, so the issuer lets one function drain before it starts another.
//
//   exp(x)   = 2^k * T1 * T2 * (1 + w)      y = x * log2(e) = k + i1 / 2^9 + i2 / 2^18 + r,  w = 2^r - 1
//   tanh(x)  = (E - 2^-k) / (E + 2^-k)      with E * 2^k = exp(2|x|) from the same pipeline, divided by multiplications
//   rsqrt(x) = R * (1 - e)^(-1/2)           R from a table, e = 1 - x * R^2 exactly, a polynomial in e
//
// The internal error is about 2^-62 for Exp, 2^-54 for TanH and 2^-54 for RSqrt. Whether that is enough is a question about every
// input, which sim/exhaustive.sh answers by trying them all. A name's number is the clock at which the signal is valid.

module vxm_func #(
    parameter int TAG = 5
) (
    input  logic           clk,
    input  logic           reset,
    input  logic           in_valid,
    input  logic [1:0]     fn,                           // 0 tanh, 1 exp, 2 rsqrt: the opcode - 21
    input  logic [TAG-1:0] in_tag,
    input  logic [31:0]    x,
    output logic           out_valid,
    output logic [TAG-1:0] out_tag,
    output logic [31:0]    r,
    output logic           busy
);
    localparam int EXP = 26, TANH = 46, RSQRT = 30;                          // a clock more at the output

    localparam logic signed [72:0] LOG2E = 73'h0B8AA3B295C17F0BBBF;          // 2^71 * log2(e)
    localparam logic signed [50:0] LN2 = 51'h2C5C85FDF473E;                  // 2^50 * ln(2)

    // -- the results that need no arithmetic
    typedef struct packed {
        logic           valid;
        logic [1:0]     fn;
        logic [TAG-1:0] tag;
        logic           sign;
        logic           use_special;
        logic [30:0]    special;
    } entry_t;
    localparam int EW = TAG + 36;
    entry_t e0, le, lt, lr, o;                                               // le, lt, lr: the entry that ends in this clock, per function
    logic nan, inf, zero;
    assign nan = &x[30:23] & |x[22:0];
    assign inf = &x[30:23] & ~|x[22:0];
    assign zero = ~|x[30:0];
    always_comb begin
        e0.valid = in_valid;
        e0.fn = fn;
        e0.tag = in_tag;
        e0.sign = x[31];
        e0.use_special = nan;
        e0.special = 31'h7FC0_0000;
        if (nan) e0.sign = 1'b0;
        else if (fn == 1) begin
            e0.use_special = x[30:23] >= 134;                                // |x| >= 128
            e0.special = x[31] ? '0 : 31'h7F80_0000;
            e0.sign = 1'b0;
        end else if (fn == 0) begin
            e0.use_special = x[30:23] >= 131 | x[30:23] < 115;               // |x| >= 16: one; |x| < 2^-12: x
            e0.special = x[30] ? 31'h3F80_0000 : x[30:0];
        end else begin
            e0.use_special = zero | x[31] | inf;
            if (zero) e0.special = 31'h7F80_0000;
            else if (x[31]) e0.sign = 1'b0;
            else e0.special = '0;
        end
    end
    logic [TANH:1] valid;
    logic [EW-2:0] at_exp, at_rsqrt, at_tanh;                                // without the valid bit, the first one
    always_ff @(posedge clk) valid <= reset ? '0 : {valid[TANH-1:1], in_valid};
    delay #(.W(EW - 1), .N(EXP)) u_line1 (.clk, .d(e0[EW-2:0]), .q(at_exp));
    delay #(.W(EW - 1), .N(RSQRT - EXP)) u_line2 (.clk, .d(at_exp), .q(at_rsqrt));
    delay #(.W(EW - 1), .N(TANH - RSQRT)) u_line3 (.clk, .d(at_rsqrt), .q(at_tanh));
    assign le = {valid[EXP], at_exp};
    assign lr = {valid[RSQRT], at_rsqrt};
    assign lt = {valid[TANH], at_tanh};
    assign busy = |valid;

    // -- y = x * log2(e), or 2|x| * log2(e) for tanh, with 66 fraction bits
    logic signed [97:0] p4;
    logic signed [24:0] m0;
    assign m0 = {1'b0, x[30:23] != 0, x[22:0]};
    mul_wide #(.A(25), .B(73), .LATENCY(4)) u_y (.clk, .a(m0), .b(LOG2E), .p(p4));
    logic [7:0] s4;
    logic neg4;
    logic [7:0] s0;
    assign s0 = (fn == 0 ? 8'd154 : 8'd155) - x[30:23];
    delay #(.W(9), .N(4)) u_s (.clk, .d({x[31] & fn == 1, s0}), .q({neg4, s4}));
    logic [95:0] y5;
    logic [3:0] s5;
    logic neg5, neg6;
    logic [74:0] y6, y7;
    always_ff @(posedge clk) begin
        y5   <= s4[7] ? '0 : p4[95:0] >> {s4[6:4], 4'b0};
        s5   <= s4[3:0];
        neg5 <= neg4;
        y6   <= 75'(y5 >> s5);
        neg6 <= neg5;
        y7   <= neg6 ? -y6 : y6;
    end

    // -- E = 2^fraction(y)
    logic [69:0] t1, t1d;                                                    // 69 fraction bits
    logic [61:0] t2;                                                         // 71
    rom_exp1 u_t1 (.clk, .a(y7[65:57]), .q(t1));
    rom_exp2 u_t2 (.clk, .a(y7[56:48]), .q(t2));
    logic signed [70:0] t1s;
    logic signed [62:0] t2s;
    assign t1s = {1'b0, t1};
    assign t2s = {1'b0, t2};
    logic signed [133:0] t14;
    mul_wide #(.A(71), .B(63), .LATENCY(5)) u_t (.clk, .a(t1s), .b(t2s), .p(t14));
    delay #(.W(70), .N(5)) u_t1d (.clk, .d(t1), .q(t1d));
    logic [69:0] m15, m18, m22;
    always_ff @(posedge clk) m15 <= t1d + 70'(t14[132:71]);

    logic signed [48:0] r7;
    assign r7 = {1'b0, y7[47:0]};
    logic signed [99:0] pz11;                                                // 116 fraction bits
    mul_wide #(.A(49), .B(51), .LATENCY(4)) u_z (.clk, .a(r7), .b(LN2), .p(pz11));
    logic [49:0] z11, z14, z15, z16, z17, w18;                               // 68 fraction bits
    assign z11 = pz11[97:48];
    delay #(.W(50), .N(3)) u_zd (.clk, .d(z11), .q(z14));
    logic signed [35:0] za;
    logic signed [34:0] zb;
    assign za = {1'b0, z11[49:15]};
    assign zb = {1'b0, z11[49:16]};
    logic signed [70:0] zz14;                                                // 105 fraction bits
    mul_wide #(.A(36), .B(35), .LATENCY(3)) u_zz (.clk, .a(za), .b(zb), .p(zz14));
    logic [30:0] zz15, zz16, zz17;                                           // z^2 / 2 with 68
    logic [10:0] third15;                                                    // z / 3 with 30
    logic [21:0] c16;
    mul11x11 u_c (.clk, .a(zz15[30:20]), .b(third15), .p(c16));
    always_ff @(posedge clk) begin                                           // w = z + z^2 / 2 * (1 + z / 3)
        zz15    <= zz14[68:38];
        third15 <= 11'(z14[49:40] + z14[49:42] + z14[49:44] + z14[49:46] + z14[49:48]);
        z15     <= z14;
        zz16    <= zz15;
        z16     <= z15;
        zz17    <= zz16 + 31'(c16[21:10]);
        z17     <= z16;
        w18     <= z17 + 50'(zz17);
    end
    delay #(.W(70), .N(3)) u_m18 (.clk, .d(m15), .q(m18));
    delay #(.W(70), .N(4)) u_m22 (.clk, .d(m18), .q(m22));
    logic signed [52:0] ma;
    logic signed [50:0] wb;
    assign ma = {1'b0, m18[69:18]};
    assign wb = {1'b0, w18};
    logic signed [103:0] mw22;
    mul_wide #(.A(53), .B(51), .LATENCY(4)) u_mw (.clk, .a(ma), .b(wb), .p(mw22));
    logic [68:0] e23;                                                        // 68 fraction bits
    logic signed [8:0] k7, k22, k23;
    assign k7 = y7[74:66];
    delay #(.W(9), .N(15)) u_k (.clk, .d(k7), .q(k22));
    always_ff @(posedge clk) begin
        e23 <= m22[69:1] + 69'(mw22[102:51]);
        k23 <= k22;
    end

    // -- exp: subnormal shift and rounding
    logic [26:0] g24, g25;                                                   // 1.25 and sticky
    logic [4:0] sh24;
    logic over24, over25;
    logic [7:0] ex24, ex25;
    logic [30:0] r_exp;
    logic signed [9:0] deep23;
    assign deep23 = -10'sd126 - 10'(k23);
    always_ff @(posedge clk) begin
        g24    <= {e23[68:43], |e23[42:0]};
        sh24   <= deep23 <= 0 ? '0 : deep23 > 31 ? 5'd31 : deep23[4:0];
        ex24   <= deep23 > 0 ? '0 : 8'(10'(k23) + 10'sd126);                 // the leading one adds the last unit
        over24 <= k23 >= 9'sd128;
        g25    <= {26'(g24[26:1] >> sh24), |(g24 & ~(27'h7FF_FFFE << sh24))};
        ex25   <= ex24;
        over25 <= over24;
        r_exp  <= over25 ? 31'h7F80_0000 : {ex25, 23'b0} + 31'(g25[26:3]) + 31'(g25[2] & (g25[3] | |g25[1:0]));
    end

    // -- tanh: n / d by d -> d * r (1 + e1) (1 + e2 + e2^2) = 1
    logic [68:0] h24;
    logic [68:0] e24;
    logic [69:0] numerator_25, d25, numerator_27, d27;                                         // 68 fraction bits
    always_ff @(posedge clk) begin
        h24 <= 69'(70'h10_0000_0000_0000_0000 >> k23[5:0]);
        e24 <= e23;
        numerator_25 <= 70'(e24) - 70'(h24);
        d25 <= 70'(e24) + 70'(h24);
    end
    delay #(.W(140), .N(2)) u_nd (.clk, .d({numerator_25, d25}), .q({numerator_27, d27}));
    logic [13:0] q27;
    rom_recip u_recip (.clk, .a({d25[69], d25[67:59]}), .q(q27));
    logic signed [14:0] qs;
    logic signed [70:0] ns, ds;
    assign qs = {1'b0, q27};
    assign ns = {1'b0, numerator_27};
    assign ds = {1'b0, d27};
    logic signed [85:0] numerator_30, d30;                                            // 82 fraction bits
    mul_wide #(.A(15), .B(71), .LATENCY(3)) u_n1 (.clk, .a(qs), .b(ns), .p(numerator_30));
    mul_wide #(.A(15), .B(71), .LATENCY(3)) u_d1 (.clk, .a(qs), .b(ds), .p(d30));
    logic signed [70:0] numerator_31, numerator_34, numerator_35, numerator_38, numerator_42;                             // 69 fraction bits
    logic signed [69:0] e31;                                                 // 78 fraction bits
    logic signed [17:0] f31;                                                 // 26 fraction bits, below e31
    assign f31 = e31[69:52];
    always_ff @(posedge clk) begin
        numerator_31 <= numerator_30[83:13];
        e31 <= 70'((86'sh40_0000_0000_0000_0000_0000 >>> 0) - d30 >>> 4);
    end
    logic signed [88:0] nf34;                                                // 95
    logic signed [87:0] ef34;                                                // 104
    mul_wide #(.A(18), .B(71), .LATENCY(3)) u_n2 (.clk, .a(f31), .b(numerator_31), .p(nf34));
    mul_wide #(.A(18), .B(70), .LATENCY(3)) u_e2 (.clk, .a(f31), .b(e31), .p(ef34));
    logic [51:0] low34;
    delay #(.W(71), .N(3)) u_n34 (.clk, .d(numerator_31), .q(numerator_34));
    delay #(.W(52), .N(3)) u_l34 (.clk, .d(e31[51:0]), .q(low34));
    logic signed [61:0] e35, e37;                                            // 78
    always_ff @(posedge clk) begin
        numerator_35 <= numerator_34 + 71'(nf34 >>> 26);
        e35 <= 62'($signed({10'b0, low34})) + 62'(ef34 >>> 26);
    end
    logic signed [26:0] ea;                                                  // 43
    logic signed [35:0] eb;                                                  // 43
    assign ea = e35[61:35];
    assign eb = 36'(ea);
    logic signed [62:0] ee37;                                                // 86
    mul27x36 u_ee (.clk, .a(ea), .b(eb), .p(ee37));
    delay #(.W(62), .N(2)) u_e37 (.clk, .d(e35), .q(e37));
    delay #(.W(71), .N(3)) u_n38 (.clk, .d(numerator_35), .q(numerator_38));
    delay #(.W(71), .N(4)) u_n42 (.clk, .d(numerator_38), .q(numerator_42));
    logic signed [45:0] g38;                                                 // 62
    always_ff @(posedge clk) g38 <= 46'(e37 >>> 16) + 46'(ee37 >>> 24);
    logic signed [51:0] nt;                                                  // 50
    assign nt = numerator_38[70:19];
    logic signed [97:0] ng42;                                                // 112
    mul_wide #(.A(46), .B(52), .LATENCY(4)) u_ng (.clk, .a(g38), .b(nt), .p(ng42));
    logic [69:0] q43, q44, q45;                                              // 69
    logic [3:0] lz44, lz45;
    logic [30:0] r_tanh;
    always_ff @(posedge clk) begin
        q43  <= 70'(numerator_42 + 71'(ng42 >>> 43));
        q44  <= q43;
        lz44 <= 4'd15;
        for (int i = 0; i < 15; i++) if (q43[55+i]) lz44 <= 4'(14 - i);
        q45  <= q44 << lz44;
        lz45 <= lz44;
        r_tanh <= {8'd126 - 8'(lz45), 23'b0} + 31'(q45[69:46]) + 31'(q45[45] & (q45[46] | |q45[44:0]));
    end

    // -- rsqrt
    logic [23:0] m1, m2;
    logic [7:0] ex1;
    logic [4:0] lz1;
    logic signed [9:0] u1, u2;                                               // exponent of the value
    assign u1 = 10'(ex1) - 10'(lz1) - 10'sd127;
    always_ff @(posedge clk) begin
        m1  <= {x[30:23] != 0, x[22:0]};
        ex1 <= x[30:23] == 0 ? 8'd1 : x[30:23];
        lz1 <= '0;
        for (int i = 0; i < 24; i++) if ({x[30:23] != 0, x[22:0]} >> i == 24'd1) lz1 <= 5'(23 - i);
        m2  <= m1 << lz1;
        u2  <= u1;
    end
    logic [15:0] c4, c8, c25, c28;                                           // the table's estimate, 16 fraction bits
    rom_rsqrt u_rsqrt (.clk, .a({u2[0], m2[22:14]}), .q(c4));
    logic signed [26:0] ca;
    logic signed [35:0] cb;
    assign ca = {11'b0, c4};
    assign cb = {20'b0, c4};
    logic signed [62:0] cc6, pe8;                                            // 32 and 55
    mul27x36 u_cc (.clk, .a(ca), .b(cb), .p(cc6));
    logic [24:0] m6;                                                         // in [1, 4), 23
    delay #(.W(25), .N(4)) u_m6 (.clk, .d(u2[0] ? {m2, 1'b0} : {1'b0, m2}), .q(m6));
    logic signed [26:0] ma6;
    logic signed [35:0] cc6s;
    assign ma6 = {2'b0, m6};
    assign cc6s = {4'b0, cc6[31:0]};
    mul27x36 u_pe (.clk, .a(ma6), .b(cc6s), .p(pe8));
    logic signed [46:0] e9, e13, e16, e21;                                   // 55
    logic signed [26:0] e10t, e13t;                                          // 35
    always_ff @(posedge clk) e9 <= 47'(63'sh80_0000_0000_0000 - pe8);
    logic signed [26:0] e9t;
    logic signed [26:0] e10;
    assign e9t = e9[46:20];
    logic signed [35:0] p4_10;                                               // 22
    always_ff @(posedge clk) begin
        p4_10 <= 36'sd1146880 + 36'((36'(e9t >>> 13) * 36'sd63) >>> 8);      // 35/128 + 63/256 e
        e10   <= e9t;
    end
    logic signed [62:0] t12, t15_;                                           // 57 and 68
    mul27x36 u_p3 (.clk, .a(e10), .b(p4_10), .p(t12));
    logic signed [35:0] p3_13;                                               // 33
    always_ff @(posedge clk) p3_13 <= 36'sh0_A000_0000 + 36'(t12 >>> 24);
    delay #(.W(27), .N(3)) u_e13t (.clk, .d(e10), .q(e13t));
    mul27x36 u_p2 (.clk, .a(e13t), .b(p3_13), .p(t15_));
    logic signed [45:0] p2_16;                                               // 44
    always_ff @(posedge clk) p2_16 <= 46'sh600_0000_0000 + 46'(t15_ >>> 24);
    delay #(.W(47), .N(7)) u_e16 (.clk, .d(e9), .q(e16));
    logic signed [92:0] t20;                                                 // 99
    mul_wide #(.A(47), .B(46), .LATENCY(4)) u_p1 (.clk, .a(e16), .b(p2_16), .p(t20));
    logic signed [53:0] p1_21;                                               // 52
    always_ff @(posedge clk) p1_21 <= 54'sh8_0000_0000_0000 + 54'(t20 >>> 47);
    delay #(.W(47), .N(5)) u_e21 (.clk, .d(e16), .q(e21));
    logic signed [100:0] t25;                                                // 107
    mul_wide #(.A(47), .B(54), .LATENCY(4)) u_h (.clk, .a(e21), .b(p1_21), .p(t25));
    logic signed [48:0] h25;                                                 // 58
    assign h25 = 49'(t25 >>> 49);
    delay #(.W(16), .N(21)) u_c25 (.clk, .d(c4), .q(c25));
    delay #(.W(16), .N(3)) u_c28 (.clk, .d(c25), .q(c28));
    logic signed [16:0] c25s;
    assign c25s = {1'b0, c25};
    logic signed [65:0] t28;                                                 // 74
    mul_wide #(.A(17), .B(49), .LATENCY(3)) u_v (.clk, .a(c25s), .b(h25), .p(t28));
    logic [66:0] v29;                                                        // 66
    logic signed [9:0] u28, u29;
    delay #(.W(10), .N(26)) u_u28 (.clk, .d(u2), .q(u28));
    logic [30:0] r_rsqrt;
    logic [7:0] ex29;
    assign ex29 = 8'(10'sd125 - (u29 >>> 1));                                // the leading one adds the last unit
    always_ff @(posedge clk) begin
        v29 <= {1'b0, c28, 50'b0} + 67'(t28 >>> 8);
        u29 <= u28;
        r_rsqrt <= v29[66] ? {ex29 + 8'd2, 23'b0} : {ex29, 23'b0} + 31'(v29[65:42]) + 31'(v29[41] & (v29[42] | |v29[40:0]));
    end

    // -- one output
    logic [30:0] value;
    always_comb begin
        o = lt;
        o.valid = lt.valid & lt.fn == 0;
        value = r_tanh;
        if (le.valid & le.fn == 1) begin
            o = le;
            value = r_exp;
        end
        if (lr.valid & lr.fn == 2) begin
            o = lr;
            value = r_rsqrt;
        end
    end
    always_ff @(posedge clk) begin
        out_valid <= o.valid & !reset;
        out_tag   <= o.tag;
        r         <= {o.sign, o.use_special ? o.special : value};
    end
endmodule
