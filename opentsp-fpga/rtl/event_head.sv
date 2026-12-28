// SPDX-License-Identifier: Apache-2.0
// The events of one queue generator, in time order, as the issue stage sees them. Each entry waits `w` cycles after the one before.
// `due` holds while the first entry is an event of the current cycle; `ok` says that the cycle may end once that event is taken.
//
// A class is any property of an event, such as its kind or a bank that it reads. While a class is not open its bit stays zero, so
// the issue stage starts each clock from registers that say what can go and what it needs.
//
// `take` and `advance` come late in a clock. The next state is therefore computed for each of their values, and they only select.

module event_head #(
    parameter int W = 32,
    parameter int C = 1,                                 // classes of events
    parameter int DEPTH = 16
) (
    input  logic         clk,
    input  logic         restart,
    input  logic         in_valid,
    input  logic [1:0]   in_kind,
    input  logic [3:0]   in_wait,
    input  logic [W-1:0] in_data,
    output logic         in_ready,
    output logic [C-1:0] due,                            // a bit per class: the current event has it, and it is open
    output logic [W-1:0] data,
    output logic [W-1:0] n_data,                         // of the entry after it
    input  logic [C-1:0] h_class,                        // the classes of `data` and `n_data`
    input  logic [C-1:0] n_class,
    input  logic [C-1:0] open_t,                         // open in the next clock, if an event is taken in this one, and if not
    input  logic [C-1:0] open_n,
    input  logic         take,                           // the event is issued
    output logic         ok,
    output logic         done,                           // no event will follow
    input  logic         advance                         // the cycle ends
);
`include "tang.svh"
    localparam int A = $clog2(DEPTH);
    (* syn_ramstyle = "block_ram" *) logic [W+5:0] fifo[DEPTH];
    logic [A:0] wp, rp;
    logic [A:0] fill;
    assign fill = wp - rp;
    always_ff @(posedge clk) in_ready <= fill < (A + 1)'(DEPTH - 4);         // up to four entries are on their way


    // The entry after the first one, and the first one. A wait at the head joins the entry behind it, so that the FIFO moves
    // without knowing whether the cycle ends.
    logic n_valid, h_valid;
    logic [1:0] n_kind, h_kind;
    logic [3:0] n_wait;
    logic [4:0] count, total;                            // cycles until the head is due; with the next entry's
    logic n_zero, n_one, zero;                           // the wait of the next entry, and of the head, is zero; or one
    // Decode the wait from the registered RAM output. Pull only reads
    // existing entries, distinct from the current write position.
    assign n_zero = n_wait == 0;
    assign n_one = n_wait == 1;
    assign done = h_valid & h_kind == END;
    logic follow;                                        // the entry after the first may start waiting now
    assign follow = n_valid & (!n_zero | n_kind == END);
    // Report whether anything can still follow the present event at
    // this date. The caller checks due separately before advancing.
    // No action of the current issue arbiter is on this lookahead path.
    assign ok = h_valid & (h_kind == END | !zero | (follow & (h_kind == EVENT)));

    logic joins, pull;                                   // joins: the next entry becomes the head, though no event is taken
    assign joins = n_valid & (!h_valid | (h_kind == WAIT & !count[4]));
    assign pull = wp != rp & (!n_valid | joins | take);
    assign total = count + {1'b0, n_wait};
    // the head's next state: [advance], for an event that is taken (its count is zero) and otherwise
    logic [1:0][4:0] count_t, count_n;
    logic [1:0] zero_t, zero_n;
    logic [1:0][C-1:0] due_t, due_n;
    logic [C-1:0] class_t, class_n;
    always_comb begin
        class_t = n_valid & n_kind == EVENT ? n_class & open_t : '0;
        class_n = open_n & (joins ? (n_kind == EVENT ? n_class : '0) : h_valid & h_kind == EVENT ? h_class : '0);
        count_t[0] = n_valid ? {1'b0, n_wait} : 5'd0;
        count_t[1] = n_valid ? {1'b0, n_wait} - 5'd1 : 5'd0;
        zero_t = n_valid ? {n_one, n_zero} : 2'b11;
        count_n[0] = joins ? total : count;
        count_n[1] = joins ? total - 5'd1 : zero ? count : count - 5'd1;
        zero_n[0] = joins ? total == 0 : zero;
        zero_n[1] = joins ? total == 1 : zero | count == 1;
        for (int a = 0; a < 2; a++) begin
            due_t[a] = zero_t[a] ? class_t : '0;
            due_n[a] = zero_n[a] ? class_n : '0;
        end
    end
    always_ff @(posedge clk) begin
        if (in_valid) fifo[wp[A-1:0]] <= {in_kind, in_wait, in_data};
        if (in_valid) wp <= wp + 1'b1;
        if (pull) begin
            {n_kind, n_wait, n_data} <= fifo[rp[A-1:0]];
            rp <= rp + 1'b1;
        end
        if (pull) n_valid <= 1'b1;
        else if (joins | take) n_valid <= 1'b0;
        if (!h_valid | h_kind == WAIT | take) data <= n_data;
        if (joins | take) h_kind <= n_kind;
        h_valid <= take ? n_valid : h_valid | joins;
        count <= take ? (advance ? count_t[1] : count_t[0]) : advance ? count_n[1] : count_n[0];
        zero <= take ? (advance ? zero_t[1] : zero_t[0]) : advance ? zero_n[1] : zero_n[0];
        due <= take ? (advance ? due_t[1] : due_t[0]) : advance ? due_n[1] : due_n[0];
        if (restart) begin
            wp <= '0;
            rp <= '0;
            n_valid <= 1'b0;
            h_valid <= 1'b0;
            due <= '0;
            count <= '0;
            zero <= 1'b1;
        end
    end
endmodule
