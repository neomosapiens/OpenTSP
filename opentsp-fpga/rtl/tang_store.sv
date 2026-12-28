// SPDX-License-Identifier: Apache-2.0
// One 32-byte read path and one independent retirement path. Read operands from the
// committed file; put results in the calendar, never straight into the file. A pending
// word carries {row,stream,diagonal mod 64} as well as all 32 lanes.
module tang_store #(parameter bit DEFER_ACC = 0) (
    input  logic clk, reset, advance,
    input  logic sample,
    input  logic [11:0] address,
    output logic [255:0] q, q_adjacent,                             // four clocks from sample
    input  logic put,
    input  logic [12:0] put_address,                     // group, pair, half, word
    input  logic [255:0] put_data,
    input  logic push, rx_alongside,
    input  logic [11:0] rx_dest,
    input  logic [2:0] source,
    input  logic [11:0] dest,
    input  logic [12:0] get_address,
    input  logic [255:0] result,
    output logic room,                                  // for all sources except SRAM
    input logic [1:0] release_ok,
    input  logic close_cycle,                            // all consumers have sampled
    output logic retiring,
    output logic overflow
);
`include "tang.svh"
    // With deferred writes only committed values occupy this file. All 45 physical
    // gaps fit in 48 diagonals. A value and its successor on the same diagonal cannot
    // be read out of order, even across the 48-, 64- and 192-cycle boundaries.
    logic [5:0] time64, time48;
    function automatic logic [11:0] physical(input logic [11:0] a);
        logic [5:0] gap;
        logic [6:0] pos;
        gap = a[5:0] + time64;
        pos = 7'(gap) + 7'd48 - 7'(time48);
        physical = {pos >= 7'd48 ? 6'(pos - 7'd48) : pos[5:0], a[11:6]};
    endfunction
    always_ff @(posedge clk) begin
        if (advance) begin
            time64 <= time64 + 6'd1;
            time48 <= time48 == 47 ? 0 : time48 + 6'd1;
        end
        if (reset) begin
            time64 <= 0;
            time48 <= 0;
        end
    end

    // Three 2048 x 256 SRAM banks. One bank contains two slices from
    // each generator. Use separate addresses for loads and returning
    // stores. Issue logic waits for older stores to the very same word.
    logic [12:0] a1, r1;
    logic [255:0] d1;
    logic put1;
    logic [2:0][255:0] pairs;
    logic [255:0] selected, slice;
    logic [1:0] sel2, sel3;
    wire [10:0] local_addr = {a1[12:11],a1[8:0]};
    always_ff @(posedge clk) begin
        a1 <= put_address;
        r1 <= get_address;
        put1 <= put & !reset;
        d1 <= put_data;
        sel2 <= r1[10:9];
        sel3 <= sel2;
        selected <= pairs[sel3];
        slice <= selected;
    end
    for (genvar p = 0; p < 3; p++) begin : g_pair
        ram_sdp #(.W(256), .A(11)) u_mem (.clk, .read_enable(1'b1), .we(put1 && a1[10:9] == 2'(p)),
                                            .wa(local_addr), .ra({r1[12:11],r1[8:0]}), .d(d1), .q(pairs[p]));
    end

    // Allocate at issue, align the slot with the slice's five-clock read, and
    // merge the two producer ports. An SRAM return always has priority.
    logic [12:0] reserve_at, retire_at, rx_slot;
    logic drain, due, next_rx;
    logic [4:0] loads;
    // The pending read data and their valid bits wait together
    // when an older operand is still being sampled. Writes stay independent.
    localparam int LAST = 1;
    logic [LAST:0] drains;
    logic step, commit_now;
    logic [24:0] load_dest;
    logic [12:0] wa, ra;
    logic [267:0] wd;
    logic we, get;
    // One ACC at a time. The four slots share the same high address.
    // The later data beats must neither rebook nor extend the tail.
    logic [10:0] acc_base;
    logic [1:0] fill_plane;
    logic book, fill;
    logic [12:0] pending_at;
    assign book = DEFER_ACC && push && source == SR_ACC;
    assign fill = DEFER_ACC && push && source == SR_FILL;
    assign pending_at = fill ? {acc_base,fill_plane} : reserve_at;
    always_ff @(posedge clk) begin
        if (book) begin
            acc_base <= reserve_at[12:2];
            fill_plane <= 0;
        end
        if (fill) fill_plane <= fill_plane + 2'd1;
    end
    assign get = push && source == SR_MEM;
    assign room = !loads[4];
    // A write may overlap samples only at disjoint input gaps.
    // The fixed decoder samples at 16..18,21..22,24..26,38..40,43.
    // RX=5, ACC=2 and TURN=4 are disjoint from every sampler.
    // Only pending SRAM stores could still sample a MEM write's gap.
    // Use the calendar address, never a guessed operand or a program hint.
    logic [1:0] safe0, safe1;
    logic can_write;
    always_ff @(posedge clk) if (step) begin
        safe0[0] <= retire_at[12:4] == 9'b100111100 || retire_at[12:8] == 5'b10010 ||
                    retire_at[12:6] == 7'b1001110;
        safe0[1] <= retire_at[12:9] == 4'b1000;
        safe1 <= safe0;
    end
    assign can_write = close_cycle || |(release_ok & safe1);
    assign step = !drains[LAST] || can_write;
    // If the last current result has left the read port, use the advance
    // edge for one RX of the next date. It stays private until that date.
    assign drain = !reset && ((due && step) || (advance && next_rx));
    assign commit_now = drains[LAST] && can_write;
    // A last ACC, TURN or RX cannot have a reader at its own gap
    // or one gap downstream. The private write can finish one clock
    // into the following date. Its physical diagonal stays constant.
    wire final_disjoint = drains[0] && release_ok[0] && safe0[0];
    assign retiring = due || (drains[0] && !final_disjoint) || !step;
    stream_calendar u_dates (.clk, .reset, .advance, .push(push && !fill), .rx_alongside, .rx_slot, .source, .reservation(reserve_at), .drain,
                             .due, .next_rx, .retire(retire_at), .overflow);
    delay #(.W(25), .N(5)) u_load (.clk, .d({reserve_at,dest}), .q(load_dest));
    always_ff @(posedge clk) begin
        loads <= reset ? '0 : {loads[3:0], get};
        if (reset) drains <= '0;
        else if (step) drains <= {drains[LAST-1:0], drain};
        we <= !reset && (loads[4] || rx_alongside || (push && !get && !book));
        if (loads[4]) {wa,wd} <= {load_dest,slice};
        else {wa,wd} <= {rx_alongside ? rx_slot : pending_at, rx_alongside ? rx_dest : dest, result};
    end
    assign ra = retire_at;
    // The VXM ring has 4096 entries and the other producers fit in
    // 1024. Put the high segment in a shallower bank to avoid wasting RAM.
    logic [1:0][267:0] pending;
    logic [1:0] bank2, bank3;
    logic [267:0] item, other;
    for (genvar b = 0; b < 2; b++) begin : g_pending
        ram_sdp #(.W(268), .A(11)) u_ram (.clk, .read_enable(step), .we(we && wa[12:11] == 2'(b)), .wa(wa[10:0]), .d(wd),
                                            .ra(ra[10:0]), .q(pending[b]));
    end
    ram_sdp #(.W(268), .A(10)) u_other (.clk, .read_enable(step), .we(we && wa[12]), .wa(wa[9:0]), .d(wd), .ra(ra[9:0]), .q(other));
    always_ff @(posedge clk) if (step) begin
        bank2 <= ra[12:11];
        bank3 <= bank2;
    end
    assign item = bank3[1] ? other : pending[bank3[0]];

    // Address and write ports both have an input register. A last
    // old-date sample reaches the RAM on commit_now at the latest.
    // Apply the commit one edge later, ahead of any next-date read.
    logic [11:0] rd, wr;
    logic part2, part3, odd2, odd3;
    logic write_valid;
    logic [255:0] write_data;
    always_ff @(posedge clk) begin
        write_valid <= commit_now && !reset;
        wr <= physical(item[267:256]);
        write_data <= item[255:0];
    end
    always_ff @(posedge clk) begin
        rd <= physical(address);
        part2 <= rd[11];
        part3 <= part2;
        odd2 <= rd[0];
        odd3 <= odd2;
    end
    // Same diagonal, two streams at once. With an odd start the even
    // plane comes from the next pair. No stream storage is replicated.
    logic [1:0][255:0] low_words, high_words;
    for (genvar parity = 0; parity < 2; parity++) begin : g_parity
        wire [4:0] pair_id = rd[5:1] + 5'(parity == 0 && rd[0]);
        wire selected_part = write_valid && wr[0] == 1'(parity);
        ram_sdp #(.W(256), .A(10)) u_low (.clk, .read_enable(1'b1), .we(selected_part && !wr[11]),
            .wa(wr[10:1]), .d(write_data), .ra({rd[10:6],pair_id}), .q(low_words[parity]));
        ram_sdp #(.W(256), .A(9)) u_high (.clk, .read_enable(1'b1), .we(selected_part && wr[11]),
            .wa(wr[9:1]), .d(write_data), .ra({rd[9:6],pair_id}), .q(high_words[parity]));
    end
    always_ff @(posedge clk) begin
        q <= part3 ? high_words[odd3] : low_words[odd3];
        q_adjacent <= part3 ? high_words[!odd3] : low_words[!odd3];
    end
`ifdef TANG_CHECK
`include "reuse_check.svh"
`endif
`ifdef VERILATOR
    logic sampled;
    always_ff @(posedge clk) sampled <= sample && !reset;
    always_ff @(posedge clk) if (!reset) begin
        if (sampled && write_valid && rd[11:6] == wr[11:6])
            $fatal(1, "physical read overlaps retirement on the same diagonal");
        if (advance && (!step || due)) $fatal(1,"bad calendar lookahead");
        if (advance && (retiring || (push && source != SR_RX))) $fatal(1,"incomplete architectural cycle");
        if (drain && we && wa == ra) $fatal(1, "pending RAM conflict");
        if (put && get && put_address == get_address) $fatal(1, "conflicting slice accesses");
        if (loads[4] && push && !get) $fatal(1, "calendar producer conflict");
        if (sample && (address[5:0] + time64) > 6'd44) $fatal(1, "invalid sample gap");
        if (commit_now && (item[261:256] + time64) > 6'd44) $fatal(1, "invalid commit gap");
        if (rx_alongside && (!get || !room || D_C2C > D_MEM)) $fatal(1,"illegal coissue");
        if (commit_now && sample && item[261:256] == address[5:0])
            $fatal(1, "non-disjoint same-cycle sample");
        if (sample && release_ok[0] &&
            ((address[5:0] + time64) == 6'd2 || (address[5:0] + time64) == 6'd4 || (address[5:0] + time64) == 6'd5))
            $fatal(1,"unexpected input gap");
    end
`endif
endmodule
