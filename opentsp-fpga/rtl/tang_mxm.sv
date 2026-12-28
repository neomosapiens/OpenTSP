// SPDX-License-Identifier: Apache-2.0
// The matrix unit: f16 weights from streams, two groups of eight dot-product lanes, and accumulators in f32.
//
// An install consumes eight pairs of planes. One row spans two beats:
// lanes 0..7 and 16..23, then lanes 8..15 and 24..31. At most three ABCs
// wait for one running ABC. With the next matrix being filled this needs
// at most five distinct buffers. Eight fit the same RAM address width.
// The 32 results become available together before ACC reads one per clock.

module tang_mxm (
    input  logic         clk,
    input  logic         reset,
    input  logic         advance,                        // an architectural cycle ends
    // installs
    input  logic         iw_push,
    input  logic [14:0]  iw_group,                       // the first pair of planes
    output logic         iw_room,
    output logic         iw_overdue,                     // the cycle must not end before an install has been read
    output logic         iw_pending,
    output logic [14:0]  iw_read,                        // the pair to read
    input  logic         iw_take,
    // products
    input  logic         abc_push,
    output logic         abc_open_t,                     // there will be room for one in the next clock, if one is pushed in this
    output logic         abc_open_n,                     // one, and if none is
    input  logic         w_valid,                        // `pair` holds a row of weights: five clocks after iw_take
    input  logic         x_valid,                        // `pair` holds an operand: five clocks after abc_push
    input  logic [1:0][255:0] pair,
    // accumulates
    output logic         acc_ready,
    input  logic         acc_push,
    input  logic         acc_add,                        // accumulate, else replace
    input  logic         acc_index,
    output logic         acc_valid,                      // lane k in clock 13 + k after acc_push
    output logic [4:0]   acc_lane,
    output logic [31:0]  acc_value,
    output logic         idle
);
`include "tang.svh"
    // -- installs: {group, buffer, first row}
    logic [23:0] iw_fifo[4];
    logic [2:0] iw_wp, iw_rp;
    logic [2:0] row;                                                         // the pair of the install at the head
    logic [3:0] age;                                                         // cycles since the install at the head
    logic [3:0] buffer;
    logic fresh;                                                             // the next install begins a matrix
    logic [5:0] rows;                                                        // rows of the current matrix
    logic [14:0] head_group;
    logic [3:0] head_buffer;
    logic [1:0] head_row;
    assign {head_group, head_buffer, head_row} = iw_fifo[iw_rp[1:0]][20:0];
    logic [2:0] iw_fill;
    always_ff @(posedge clk) iw_fill <= reset ? '0 : iw_fill + 3'(iw_push) - 3'(iw_last);
    assign iw_room = iw_fill < 2;
    assign iw_pending = iw_fill != 0;
    assign iw_overdue = iw_fill > 1 | (iw_pending & age >= 12);
    assign iw_read = {head_group[14], head_group[13:9] + {1'b0, row, 1'b0}, head_group[8:0]};
    logic [3:0] w_buffer;
    logic [4:0] w_row;
    delay #(.W(9), .N(5)) u_w (.clk, .d({head_buffer, head_row, row}), .q({w_buffer, w_row}));
    logic iw_last, w_last;
    assign iw_last = iw_take & row == 7;
    delay #(.W(1), .N(7)) u_last (.clk, .d(iw_last & !reset), .q(w_last));

    // -- products: {buffer, rows, installs that must be complete}
    logic [14:0] job_fifo[4];                                               // products count modulo 32: up to 25 can be in flight
    logic [4:0] job_wp, job_rp, x_wp;
    logic [4:0] installs, installed;                                         // counters, modulo 32
    logic [3:0] job_buffer;
    logic [5:0] job_rows;
    logic [4:0] job_installs, beyond;                                        // beyond: installs complete since
    assign {job_buffer, job_rows, job_installs} = job_fifo[job_rp[1:0]];
    logic run, start;
    logic [5:0] r;
    logic [4:0] id;                                                          // of the product in the engine
    logic [3:0] e_buffer;
    logic [5:0] e_rows;
    assign beyond = installed - job_installs;
    assign start = job_rp != x_wp & !beyond[4] & (!run | r == 63);
    logic [2:0] job_fill;
    assign abc_open_t = job_fill < 3'd2;
    assign abc_open_n = job_fill < 3'd3;
    always_ff @(posedge clk) job_fill <= reset ? '0 : job_fill + 3'(abc_push) - 3'(start);

    logic [31:0] ready;                                                      // all rows are out
    logic [22:0] commits;                                                    // ABCs of the last cycles, newest first
    logic abc_now;
    logic [4:0] newest;                                                      // the product of the newest ABC that has committed
    logic done0;
    logic a_run;
    logic [4:0] a_row;
    // as the next clock will find it; in the clock after `newest` moves it is not known yet
    always_ff @(posedge clk) acc_ready <= ready[newest] & (!a_run | a_row >= 30) & !acc_push & !(advance & commits[22]) & !reset;
    logic [4:0] done_id;
    always_ff @(posedge clk) begin
        if (iw_push) begin
            iw_fifo[iw_wp[1:0]] <= {3'b0, iw_group, fresh ? buffer + 4'd1 : buffer, fresh ? 2'd0 : rows[4:3]};
            iw_wp <= iw_wp + 3'd1;
            if (fresh) buffer <= buffer + 4'd1;
            rows <= fresh ? 6'd8 : rows + 6'd8;
            fresh <= 1'b0;
            installs <= installs + 5'd1;
        end
        if (iw_take) row <= row + 3'd1;
        if (iw_last) iw_rp <= iw_rp + 3'd1;
        if (w_last) installed <= installed + 5'd1;
        if (iw_fill == 0 | iw_last) age <= '0;
        else if (advance & !(&age)) age <= age + 4'd1;

        if (abc_push) begin
            job_fifo[job_wp[1:0]] <= {buffer, rows, installs};
            job_wp <= job_wp + 5'd1;
            fresh <= 1'b1;
            ready[job_wp] <= 1'b0;
        end
        if (x_valid) x_wp <= x_wp + 5'd1;
        if (start) begin
            job_rp <= job_rp + 5'd1;
            id <= job_rp;
            e_buffer <= job_buffer;
            e_rows <= job_rows;
            run <= 1'b1;
            r <= '0;
        end else if (run) begin
            r <= r + 6'd1;
            if (r == 63) run <= 1'b0;
        end
        if (done0) ready[done_id] <= 1'b1;
        abc_now <= (abc_now | abc_push) & !advance;
        if (advance) begin
            commits <= {commits[21:0], abc_now | abc_push};
            if (commits[22]) newest <= newest + 5'd1;
        end
        if (reset) begin
            iw_wp <= '0;
            iw_rp <= '0;
            row <= '0;
            fresh <= 1'b1;
            buffer <= '0;
            rows <= '0;
            installs <= '0;
            installed <= '0;
            job_wp <= '0;
            job_rp <= '0;
            x_wp <= '0;
            run <= 1'b0;
            ready <= '0;
            commits <= '0;
            abc_now <= 1'b0;
            newest <= '1;                                                    // no ABC yet: never ready
        end
    end

    // -- operands: read when the product starts, so that they are at the engine with its first row
    (* syn_ramstyle = "registers" *) logic [511:0] operands[4];
    logic [511:0] x1, x;
    logic start1, start2;
    always_ff @(posedge clk) begin
        if (x_valid) operands[x_wp[1:0]] <= pair;
        if (start) x1 <= operands[job_rp[1:0]];
        start1 <= start;
        start2 <= start1;
        if (start2) x <= x1;
    end

    // Store both halves when the weight pair arrives. The dot pipeline
    // works on the same ordered halves on alternate clocks.
    logic [255:0] first_half, second_half, w;
    logic [511:0] row_data;
    logic phase1, phase2;
    for (genvar s = 0; s < 2; s++) begin : g_half
        for (genvar k = 0; k < 2; k++) begin : g_plane
            assign first_half[128*k+64*s+:64] = pair[k][128*s+:64];
            assign second_half[128*k+64*s+:64] = pair[k][128*s+64+:64];
        end
    end
    always_ff @(posedge clk) begin
        phase1 <= r[0];
        phase2 <= phase1;
    end
    ram_sdp #(.W(512), .A(8)) u_weights (
        .clk, .read_enable(1'b1), .we(w_valid), .wa({w_buffer[2:0],w_row}),
        .d({second_half,first_half}), .ra({e_buffer[2:0],r[5:1]}), .q(row_data));
    assign w = phase2 ? row_data[511:256] : row_data[255:0];
    logic [15:0][15:0] we, xe;
    for (genvar l = 0; l < 16; l++) begin : g_element
        localparam int B = 128*(l/8)+8*(l%8);
        assign we[l] = {w[128+8*l+:8], w[8*l+:8]};
        assign xe[l] = phase2 ? {x[256+B+64+:8], x[B+64+:8]} : {x[256+B+:8], x[B+:8]};
    end
    logic [31:0] product;
    mxm_dot u_dot (.clk, .w(we), .x(xe), .r(product));
    logic p_valid, p_none;
    logic [9:0] p_at;
    delay #(.W(1), .N(16)) u_valid (.clk, .d(run & r[0] & !reset), .q(p_valid));
    delay #(.W(11), .N(16)) u_at (.clk, .d({{1'b0, r[5:1]} >= e_rows, id, r[5:1]}), .q({p_none, p_at}));
    assign done0 = p_valid & p_at[4:0] == 31;
    assign done_id = p_at[9:5];

    // -- accumulate: row k is read in clock 1 + k after acc_push, added from clock 4 + k and written in clock 13 + k
    logic acc_to;
    logic a_add;
    logic a_index;
    logic [4:0] a_id;
    logic [31:0] p2, s2, ax, ay;
    ram_sdp #(.W(32), .A(10)) u_products (.clk, .read_enable(1'b1), .we(p_valid), .wa(p_at), .d(p_none ? 32'd0 : product), .ra({a_id, a_row}), .q(p2));
    // This table is only 64 x 32. Leave block RAM for the wide planes.
    (* syn_ramstyle = "distributed_ram" *) logic [31:0] sums[64];
    logic [31:0] first_sum;
    always_ff @(posedge clk) begin
        if (acc_valid) sums[{acc_to,acc_lane}] <= acc_value;
        first_sum <= sums[{a_index,a_row}];
        s2 <= first_sum;
    end
    logic add3, known3, a_known;
    logic [1:0] known;                                                       // accumulators written since the restart; others are zero
    always_ff @(posedge clk) begin
        if (acc_push) begin
            a_run <= 1'b1;
            a_row <= '0;
            a_id <= newest;
            a_add <= acc_add;
            a_index <= acc_index;
            a_known <= known[acc_index];
            known[acc_index] <= 1'b1;
        end else if (a_run) begin
            a_row <= a_row + 5'd1;
            if (a_row == 31) a_run <= 1'b0;
        end
        if (reset) begin
            a_run <= 1'b0;
            known <= '0;
        end
        ax <= p2;
        ay <= add3 ? (known3 ? s2 : 32'd0) : 32'h8000_0000;             // x + -0 is x
    end
    delay #(.W(2), .N(2)) u_add (.clk, .d({a_add, a_known}), .q({add3, known3}));
    vxm_lane u_adder (.clk, .fn(6'd0), .t(4'd3), .d(4'd3), .x(ax), .y(ay), .m(32'd0), .r(acc_value));
    delay #(.W(1), .N(12)) u_acc_valid (.clk, .d(a_run & !reset), .q(acc_valid));
    delay #(.W(6), .N(12)) u_acc_lane (.clk, .d({a_index, a_row}), .q({acc_to, acc_lane}));

    assign idle = iw_fill == 0 & installs == installed & job_fill == 0 & !run;
endmodule
