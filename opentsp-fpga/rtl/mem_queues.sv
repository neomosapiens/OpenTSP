// SPDX-License-Identifier: Apache-2.0
// The queues of the six SRAM slices of one bank group (slice mod 4): their text becomes a stream of reads and writes in
// time order, one per clock, ahead of the machine's own cycle counter.
//
// The decoder parses a reference and its loop records into a descriptor for the path (slice, read or write). Every path has one
// running loop and one waiting descriptor. A loop level holds the distance D to the next reference when that level advances, which
// is one cycle plus the countdowns of the level and of all inner ones.
//
// Supported: Read, Write, Countdown, Step, StreamStep, Iterations and NOP, one instruction per parcel. As everywhere in the
// prototype, a program must dispatch at the cycles its text names: a reference that would wait for its path is not modelled.

module mem_queues (
    input  logic        clk,
    input  logic        reset,
    input  logic        restart,
    input  logic        load_valid,
    input  logic [2:0]  load_queue,
    input  logic [31:0] load_unit,
    output logic        load_ready,
    // one entry per clock: kind, cycles since the entry before, and for a reference: write, slice, word, bank, stream register word
    output logic        out_valid,
    output logic [1:0]  out_kind,
    output logic [3:0]  out_wait,
    output logic [23:0] out_data,
    output logic [4:0]  out_config,                      // ticks through first cycle without an AGT record
    input  logic        out_ready,
    output logic        error
);
`include "tang.svh"
    localparam int NQ = 6, NP = 12;                                          // path = {slice, write}

    // -- the text
    logic open, u_valid, is_nop, u_record, none_left, take;
    logic [2:0] q;
    logic [31:0] u;
    logic [NQ-1:0][7:0] written;
    iq_store #(.NQ(NQ)) u_iq (.clk, .reset, .restart, .load_valid, .load_queue, .load_unit, .load_ready, .text_valid(1'b0), .text_queue('0),
                              .text_unit('0), .open, .queue(q), .at(rd[q]), .unit_valid(u_valid), .unit_data(u), .unit_nop(is_nop),
                              .unit_record(u_record), .none_left, .take, .written);

    // -- per path
    logic [NP-1:0] active, waiting, side, first, due;                        // side: which descriptor runs
    logic [NP-1:0][T-1:0] at;                                                // cycle of the next reference
    logic [T-1:0] w_at[16];                                                  // of the waiting loop's first
    logic [NP-1:0][3:0] last, zero, near;                                    // per level: at its last iteration; index 0; D below 4
    logic [NP-1:0][3:0] one, w_one, w_near;                                  // one: the level has a single iteration
    // from `last`, a clock later but before the next reference: the level that advances, whether none does, and whether what
    // follows is not known yet and may be close
    logic [NP-1:0][1:0] level_of;
    logic [NP-1:0] ends, soon;

    // -- the decoder
    logic [NQ-1:0][7:0] rd;
    logic [NQ-1:0] blocked, blocked_path;
    logic [NQ-1:0] behind, want;                                             // behind: there is text to read; a clock late
    logic [T-1:0] c_last[8], c_nops[8];                                      // per queue: cycle of the last dispatch, NOPs since
    logic [NQ-1:0] fresh;                                                    // neither is set yet
    logic busy, reading;                                                     // the reader is on queue q; its text is there
    logic [1:0] q_waiting, q_side;                                           // of its two paths, a clock late
    logic [T-1:0] t_last, nops;
    logic have_high;
    logic [31:0] high;
    logic building;                                                          // a descriptor is open
    logic [3:0] b_path;
    logic [4:0] b_length, e_config;
    (* syn_ramstyle = "registers" *) logic [4:0] config_length[32];
    logic b_side;
    logic [1:0] level;
    logic any_field;
    logic [1:0] field;                                                       // the last field written in this level
    logic [18:0] reach;
    logic [8:0] step;
    logic [4:0] sstep;
    logic [15:0] iters;
    logic [3:0] b_one, b_near;

    for (genvar i = 0; i < NQ; i++) begin : g_want
        assign want[i] = behind[i] & !(blocked[i] & waiting[{3'(i), blocked_path[i]}]);
    end

    logic is_high, is_ref, is_record, same_level;
    logic [5:0] opcode;
    logic [1:0] f;
    logic [15:0] value;
    assign opcode = high[27:22];
    assign is_high = u[30:28] == 3'd1;
    assign is_ref = opcode[5:1] == 0;
    assign value = u[31:16];
    always_comb begin
        is_record = 1'b1;
        case (opcode)
            6'd5: f = 2'd0;
            6'd6: f = 2'd1;
            6'd11: f = 2'd2;
            6'd7: f = 2'd3;
            default: begin
                f = 2'd0;
                is_record = 1'b0;
            end
        endcase
    end
    assign same_level = !any_field | f > field;

    // Close the final level before indexing the path table. A whole-word
    // assignment followed by a variable bit write to that same word lost
    // the final loop level in the native synthesized netlist.
    wire [3:0] final_mask = any_field ? (4'b0001 << level) : 4'b0000;
    wire [3:0] final_one = (b_one & ~final_mask) | (final_mask & {4{iters == 16'd1}});
    wire [3:0] final_near = (b_near & ~final_mask) | (final_mask & {4{reach < 19'd4}});

    // An instruction is complete when its second unit is offered: u is then the low half.
    logic whole, level_we, close, leave, stuck;
    logic [3:0] path;
    assign path = {q, opcode[0]};
    assign whole = reading & u_valid & have_high;
    assign stuck = whole & is_ref & !building & q_waiting[opcode[0]];
    // a record that does not come next ends the descriptor
    assign close = reading & building & !have_high & (none_left | (u_valid & !u_record));
    assign level_we = close | (whole & building & is_record & !same_level);
    assign take = reading & u_valid & !stuck & !close;
    assign leave = reading & !building & (stuck | none_left) & !(have_high & !stuck);

    logic [15:0] at_least_one;
    assign at_least_one = value == 0 ? 16'd1 : value;

    logic [2:0] pick;
    logic any_want;
    always_comb begin
        pick = '0;
        any_want = 1'b0;
        for (int i = NQ - 1; i >= 0; i--)
            if (want[i]) begin
                pick = 3'(i);
                any_want = 1'b1;
            end
    end
    logic start;
    assign start = !busy & any_want;
    assign open = busy & !reading;                                           // the clock after the start

    // the memory of the loop levels, {path, side, level}: distance, iterations, stream step, step
    (* ram_style = "block", syn_ramstyle = "block_ram" *) logic [48:0] levels[128];
    logic [13:0] bases[32];                                                  // {path, side}: stream reference and word
    logic [6:0] lv_ra;
    logic [48:0] lv;
    always_ff @(posedge clk) begin
        if (level_we) levels[{b_path, b_side, level}] <= {reach, iters, sstep, step};
        lv <= levels[lv_ra];
    end

    // -- the next reference. Local time `now` moves on when nothing is due and nothing that might be due next is unknown.
    logic [T-1:0] now, now1;
    logic running;
    logic [3:0] p0, p1;
    logic [1:0] k0, k1;
    logic issue, v1, soon0, more;
    logic [3:0] one1;
    logic [T-1:0] t1;
    logic [16:0] index1;
    logic [15:0] index[64];
    logic advance, unknown, unknown1, filler, finished, closing;
    logic [3:0] since;
    logic [NP-1:0] rest, idle_waiting, grant;
    logic any_due;
    pick #(.N(NP)) u_due (.v(due), .d(soon), .any(any_due), .more, .index(p0), .first(grant), .y(soon0));
    assign k0 = level_of[p0];
    always_ff @(posedge clk)
        for (int p = 0; p < NP; p++) begin
            level_of[p] <= !last[p][0] ? 2'd0 : !last[p][1] ? 2'd1 : !last[p][2] ? 2'd2 : 2'd3;
            ends[p] <= &last[p];
            soon[p] <= !last[p][0] ? near[p][0] : !last[p][1] ? near[p][1] : !last[p][2] ? near[p][2] : !last[p][3] ? near[p][3] : waiting[p];
        end
    assign issue = any_due & out_ready;
    assign lv_ra = {p0, side[p0], k0};
    assign rest = due & ~(grant & {NP{out_ready}});
    assign idle_waiting = ~active & waiting;
    // one waiting loop at a time becomes active, in the clock after it is chosen
    logic [3:0] pa_next;
    logic [NP-1:0] chosen, starts;                                           // starts: a bit for the path whose loop becomes active
    logic [3:0] w_one0, w_near0;
    logic [T-1:0] w_at0;
    pick #(.N(NP)) u_waiting (.v(idle_waiting), .d('0), .any(), .more(), .index(pa_next), .first(chosen), .y());
    always_ff @(posedge clk) begin
        starts <= starts != 0 | restart | reset ? '0 : chosen;
        w_one0 <= w_one[pa_next];
        w_near0 <= w_near[pa_next];
        w_at0 <= w_at[pa_next];
    end
    logic hold;                                                              // soon0, one clock later
    assign unknown = |idle_waiting | busy | any_want;                        // when it rises, `hold` covers the first clock
    assign finished = !unknown1 & !hold & active == 0 & !v1;
    assign advance = running & !more & !soon0 & !unknown1 & !hold & out_ready;
    assign filler = running & since == 15 & !any_due & out_ready;
    assign closing = running & finished & !any_due & out_ready & !filler;

    logic [T-1:0] t_new;
    assign t_new = t_last + 1'b1 + nops;
    always_ff @(posedge clk) begin
        if (start) begin
            busy <= 1'b1;
            q <= pick;
        end
        reading <= busy;
        for (int i = 0; i < NQ; i++) behind[i] <= rd[i] != written[i];
        q_waiting <= {waiting[{q, 1'b1}], waiting[{q, 1'b0}]};
        q_side <= {side[{q, 1'b1}], side[{q, 1'b0}]};
        if (open) begin
            t_last <= fresh[q] ? '1 : c_last[q];                             // the cycle before the first
            nops <= fresh[q] ? '0 : c_nops[q];
            fresh[q] <= 1'b0;
            have_high <= 1'b0;
            building <= 1'b0;
        end
        if (take) rd[q] <= rd[q] + 8'd1;
        if (take & !have_high) begin
            high <= u;
            have_high <= is_high;
            if (is_nop) nops <= nops + T'(u[15:0]);
        end
        if (take & have_high) begin
            have_high <= 1'b0;
            nops <= '0;
            t_last <= t_new;
            if (is_ref) begin
                building <= 1'b1;
                b_path <= path;
                b_length <= 1;
                b_side <= !q_side[opcode[0]];
                w_at[path] <= t_new;
                bases[{path, !q_side[opcode[0]]}] <= {u[31:26], high[7:0]};
                level <= '0;
                any_field <= 1'b0;
                reach <= 19'd1;
                step <= '0;
                sstep <= '0;
                iters <= 16'd2;
                b_one <= 4'b1111;                                            // levels that do not exist never advance
                b_near <= '0;
            end else if (is_record & building) begin
                b_length <= b_length + 5'd1;
                any_field <= 1'b1;
                field <= f;
                if (!same_level) begin
                    level <= level + 1'b1;
                    b_one[level] <= iters == 1;
                    b_near[level] <= reach < 4;
                    step <= '0;
                    sstep <= '0;
                    iters <= 16'd2;
                end
                case (f)
                    2'd0: reach <= reach + 19'(at_least_one);
                    2'd1: step <= value[8:0];
                    2'd2: sstep <= value[4:0];
                    default: iters <= at_least_one;
                endcase
            end
        end
        if (close) begin
            // Even a lone reference opens a configuration. Its closing tick
            // is observable at quiescence. Iterations do not open new ones.
            config_length[{b_path,b_side}] <= b_length;
            building <= 1'b0;
            waiting[b_path] <= 1'b1;
            w_one[b_path] <= final_one;
            w_near[b_path] <= final_near;
        end
        if (leave) begin
            busy <= 1'b0;
            reading <= 1'b0;
            c_last[q] <= t_last;
            c_nops[q] <= nops;
            blocked[q] <= stuck;
            blocked_path[q] <= path[0];
            if (stuck) rd[q] <= rd[q] - 8'd1;                                // read the reference again later
        end
        if (whole & !is_ref & !(is_record & building)) error <= 1'b1;
        if (!whole & take & !is_high & !is_nop) error <= 1'b1;

        // -- the running loops
        for (int p = 0; p < NP; p++) begin
            if (starts[p]) begin
                active[p] <= 1'b1;
                waiting[p] <= 1'b0;
                side[p] <= !side[p];
                first[p] <= 1'b1;
                last[p] <= w_one0;
                zero[p] <= 4'b1111;
                near[p] <= w_near0;
                one[p] <= w_one0;
            end
            if (v1 & p1 == 4'(p)) at[p] <= t1 + T'(lv[48:30]);
            else if (starts[p]) at[p] <= w_at0;
            if (grant[p] & out_ready) begin
                if (ends[p]) active[p] <= 1'b0;
                first[p] <= 1'b0;
            end
        end
        if (v1) begin
            for (int i = 0; i < 4; i++) begin
                if (i < int'(k1)) begin
                    last[p1][i] <= one1[i];
                    zero[p1][i] <= 1'b1;
                end
            end
            zero[p1][k1] <= 1'b0;
            last[p1][k1] <= index1 + 16'd2 >= {1'b0, lv[29:14]};
        end

        if (reset | restart) begin
            busy <= 1'b0;
            reading <= 1'b0;
            building <= 1'b0;
            behind <= '1;
            rd <= '0;
            blocked <= '0;
            active <= '0;
            waiting <= '0;
            error <= 1'b0;
            fresh <= '1;
        end
        if (reset) side <= '0;
    end
    // the running loop's reference: from the descriptor for the first one, then moved by the steps
    logic [13:0] current[16];
    logic [5:0] ref0, ref1;
    logic [7:0] word0, word1;
    assign {ref0, word0} = first[p0] ? bases[{p0, side[p0]}] : current[p0];
    logic [15:0] index_old;
    assign index_old = index[{p1, k1}];
    logic zero1;
    assign index1 = zero1 ? '0 : {1'b0, index_old};
    always_ff @(posedge clk) begin
        v1 <= issue & !ends[p0] & !restart;
        hold <= issue & soon0;
        unknown1 <= unknown;
        p1 <= p0;
        k1 <= k0;
        t1 <= now;
        one1 <= one[p0];
        zero1 <= zero[p0][k0];
        ref1 <= ref0;
        word1 <= word0;
        if (v1) begin
            index[{p1, k1}] <= index1[15:0] + 16'd1;
            current[p1] <= {ref1[5], ref1[4:0] + lv[13:9], word1 + lv[7:0]};
        end
        if (advance) begin
            now <= now1;
            now1 <= now1 + 1'b1;
        end
        for (int p = 0; p < NP; p++) due[p] <= advance ? active[p] & at[p] == now1 & !(v1 & p1 == 4'(p)) : rest[p];
        since <= any_due | since == 15 ? (out_ready & running ? 4'(advance) : since) : advance ? since + 4'd1 : since;
        if (reset | restart) begin
            v1 <= 1'b0;
            hold <= 1'b0;
            unknown1 <= 1'b1;
            now <= '1;
            now1 <= '0;
            due <= '0;
            since <= '0;
            running <= restart;
        end
        if (closing) running <= 1'b0;
    end

    // -- the entry: the gap of the slice's station gives the diagonal of the value
    logic [5:0] diagonal;
    logic [2:0] quad;
    logic e_valid;
    logic [1:0] e_kind;
    logic [3:0] e_wait, e_path;
    logic [5:0] e_ref, e_now;
    logic [7:0] e_word;
    logic east;
    logic [1:0] ring;
    assign quad = e_path[3:1];
    assign east = quad >= 3;
    assign ring = 2'(east ? quad - 3'd3 : quad);
    // the row that flows toward the slice's own side counts down with the ring
    assign diagonal = (east ^ !e_ref[5] ? 6'(GAP_MEM_UP) - 6'(ring) : 6'(GAP_MEM_DOWN) + 6'(ring)) - e_now
                      - (e_path[0] ? 6'd0 : 6'(D_MEM));
    logic [1:0] bank;
    assign bank = e_ref[1:0] + diagonal[1:0];
    always_ff @(posedge clk) begin
        e_valid <= (issue | filler | closing) & !restart & !reset;
        e_kind <= issue ? EVENT : filler ? WAIT : END;
        e_wait <= since;
        e_config <= first[p0] ? config_length[{p0,side[p0]}] : 0;
        out_config <= e_config;
        e_path <= p0;
        e_ref <= ref0;
        e_word <= word0;
        e_now <= now[5:0];
        out_valid <= e_valid & !restart & !reset;
        out_kind <= e_kind;
        out_wait <= e_wait;
        out_data <= {e_path[0], quad, e_word, bank, e_ref, diagonal[5:2]};
    end
endmodule
