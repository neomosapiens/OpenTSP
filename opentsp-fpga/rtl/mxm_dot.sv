// SPDX-License-Identifier: Apache-2.0
// The matrix unit's dot product: 32 products of f16 values, their exact sum and one rounding to f32. Two beats per row, 14 clocks from the second beat.
//
// Every product is an integer in units of 2^-48. The tree keeps a sum and a separate sign for it, s ? -v : v, so that each adder
// adds or subtracts and nothing is ever negated before the end.

module mxm_dot #(
    parameter int N = 16
) (
    input  logic             clk,
    input  logic [N-1:0][15:0] w,
    input  logic [N-1:0][15:0] x,
    output logic [31:0]      r
);
    localparam int L = $clog2(N), W = 80 + L + 2;

    // 1: operands
    logic [N-1:0][10:0] mw, mx;
    logic [N-1:0][5:0] e1;
    logic [N-1:0] s1, nan1, inf1;
    always_ff @(posedge clk)
        for (int i = 0; i < N; i++) begin
            mw[i]   <= {w[i][14:10] != 0, w[i][9:0]};
            mx[i]   <= {x[i][14:10] != 0, x[i][9:0]};
            e1[i]   <= 6'(w[i][14:10]) - 6'(w[i][14:10] != 0) + 6'(x[i][14:10]) - 6'(x[i][14:10] != 0);
            s1[i]   <= w[i][15] ^ x[i][15];
            inf1[i] <= &w[i][14:10] | &x[i][14:10];
            nan1[i] <= (&w[i][14:10] & (|w[i][9:0] | x[i][14:0] == 0)) | (&x[i][14:10] & (|x[i][9:0] | w[i][14:0] == 0));
        end

    // 2: each operand is shifted by a part of the exponent, so that the multiplier does most of the alignment; 3, 4: product
    logic [N-1:0][26:0] a_in, b_in;
    logic [N-1:0] far2, far3, far4, s2, s3, s4, s5;
    logic [N-1:0][52:0] p4;
    logic [N-1:0][79:0] m5;
    for (genvar i = 0; i < N; i++) begin : g_mul
        logic signed [62:0] q;
        assign a_in[i] = 27'(mw[i]) << e1[i][3:0];
        assign b_in[i] = e1[i][4] ? {mx[i], 16'b0} : 27'(mx[i]);
        mul27x36 #(.INPUT_REG(1)) u (.clk, .a(a_in[i]), .b({9'b0, b_in[i]}), .p(q));             // operands registered in its input
        assign p4[i] = q[52:0];
    end
    always_ff @(posedge clk) begin
        s2 <= s1;
        s3 <= s2;
        s4 <= s3;
        s5 <= s4;
        far3 <= far2;
        far4 <= far3;
        for (int i = 0; i < N; i++) begin
            far2[i] <= e1[i][5];
            // 5: the last 32 positions
            m5[i][52:32] <= far4[i] ? p4[i][20:0] : p4[i][52:32];
            m5[i][31:0]  <= p4[i][31:0];
            m5[i][79:53] <= p4[i][47:21];
            if (far4[i]) m5[i][31:0] <= '0;
            if (!far4[i]) m5[i][79:53] <= '0;
        end
    end

    // 6 .. 5+L: the tree
    logic signed [W-1:0] v[2 * N];                       // node 1 is the root, the leaves are N .. 2N-1
    logic s[2 * N];
    for (genvar i = 0; i < N; i++) begin : g_leaf
        assign v[N+i] = W'({1'b0, m5[i]});
        assign s[N+i] = s5[i];
    end
    for (genvar k = 1; k < N; k++) begin : g_node
        logic signed [W-1:0] t;
        add_sub #(.W(W)) u (.a(v[2*k]), .b(v[2*k+1]), .sub(s[2*k] ^ s[2*k+1]), .y(t));
        always_ff @(posedge clk) begin
            s[k] <= s[2*k];
            v[k] <= t;
        end
    end
    assign v[0] = '0;
    assign s[0] = 1'b0;

    // special values travel beside the products
    logic nan2, pos2, neg2, all2;
    always_ff @(posedge clk) begin
        nan2 <= |nan1;
        pos2 <= |(inf1 & ~s1);
        neg2 <= |(inf1 & s1);
        all2 <= &s1;
    end
    logic [3:0] f_root;
    delay #(.W(4), .N(L + 3)) u_flags (.clk, .d({nan2 | (pos2 & neg2), pos2, neg2, all2}), .q(f_root));

    // Combine adjacent partials at full precision before rounding. Only
    // the second beat carries a valid result. Cross-beat infinities of
    // opposite signs yield a NaN just like those within a beat.
    logic signed [W-1:0] previous, total, combined;
    logic previous_sign, total_sign;
    logic [3:0] previous_flags, flags;
    logic pos, neg;
    assign pos = previous_flags[2] | f_root[2];
    assign neg = previous_flags[1] | f_root[1];
    add_sub #(.W(W)) u_merge (.a(previous), .b(v[1]), .sub(previous_sign ^ s[1]), .y(combined));
    always_ff @(posedge clk) begin
        previous <= v[1];
        previous_sign <= s[1];
        previous_flags <= f_root;
        total <= combined;
        total_sign <= previous_sign;
        flags <= {previous_flags[3] | f_root[3] | (pos & neg), pos, neg, previous_flags[0] & f_root[0]};
    end

    // sign and magnitude, leading zeros, shift, rounding
    logic [W-2:0] a0, a1, normalised_2;
    logic g0, g1, g2;
    logic [6:0] z1, z2;
    logic [3:0] f0, f1, f2;
    logic zero2;
    always_ff @(posedge clk) begin
        a0 <= total[W-1] ? (W-1)'(-total) : total[W-2:0];
        g0 <= total_sign ^ total[W-1];
        f0 <= flags;

        a1 <= a0;
        g1 <= g0;
        f1 <= f0;
        z1 <= 7'(W - 2);
        for (int i = 0; i < W - 1; i++) if (a0[i]) z1 <= 7'(W - 2 - i);

        normalised_2 <= a1 << z1;
        z2 <= z1;
        g2 <= g1;
        f2 <= f1;
        zero2 <= a1 == 0;

        if (f2[3]) r <= 32'h7FC0_0000;
        else if (f2[2] | f2[1]) r <= {f2[1], 31'h7F80_0000};
        else if (zero2) r <= {f2[0], 31'b0};
        else r <= {g2, 8'(127 - 48 + W - 2) - {1'b0, z2}, normalised_2[W-3-:23]} + 32'(normalised_2[W-26] & (normalised_2[W-25] | |normalised_2[W-27:0]));
    end
endmodule
