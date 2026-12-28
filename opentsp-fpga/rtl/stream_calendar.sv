// SPDX-License-Identifier: Apache-2.0
// An issued result reserves a physical slot by architectural commit date. The slot is
// not a stream address: an arbitrarily long wait cannot expose the result to a reader.
// Each class has more dates than its maximum delay. There is no dynamic free list.
//
// 0..4095       64 dates x 64 VXM byte streams (both rows, one station)
// 4096..4607    16 dates x 32 MEM reads (24 active slices)
// 4608..4863    64 dates x 4 ACC planes
// 4864..4991    32 dates x 4 Distribute queues
// 4992..5055    16 dates x 4 Shift/Permute positions
// 5056..5071     4 dates x 4 host receive positions
//
// A count is advanced exactly once per architectural cycle. On issue, allocate with
// the old count. After the cycle's final operand sample, drain slot zero, one plane
// per clock. Commit order between non-colliding words is unobservable. A conflict
// at one gap/stream/date is not a legal input program (OTS-E-SRF-002).
module stream_calendar (
    input  logic clk, reset, advance,
    input  logic push, rx_alongside,
    output logic [12:0] rx_slot,
    input  logic [2:0] source,
    output logic [12:0] reservation,
    input  logic drain,
    output logic due, next_rx,
    output logic [12:0] retire,
    output logic overflow
);
`include "tang.svh"
    logic [5:0] tick;
    logic [6:0] vx[0:D_FUNC];
    logic [5:0] mem[0:D_MEM];
    logic [2:0] acc[0:D_ACC], dst[0:D_SXM], cross_[0:D_CROSS], rx[0:D_C2C];
    logic [5:0] have;
    logic [5:0] select_one;
    assign have = {rx[0] != 0, cross_[0] != 0, dst[0] != 0, acc[0] != 0, mem[0] != 0, vx[0] != 0};
    assign select_one = have & (6'd0 - have);
    assign due = |have;
    // Nothing can be added to next date at this point (minimum delay 2).
    // The last entry was written to RAM no later than the previous edge.
    // An RX reserved on the last edge of a date reaches RAM one
    // physical clock later. Skip speculative prefetch on that edge.
    logic late_rx;
    wire take_rx = push && source == SR_RX;
    always_ff @(posedge clk) late_rx <= !reset && advance && take_rx;
    assign next_rx = rx[1] != 0 && !late_rx;
    assign rx_slot = {9'b100111100, tick[1:0] + 2'(D_C2C), rx[D_C2C][1:0]};

    always_comb begin
        case (source)
            SR_LANE: reservation = {1'b0, tick + 6'(D_VXM), vx[D_VXM][5:0]};
            SR_FUNC: reservation = {1'b0, tick + 6'(D_FUNC), vx[D_FUNC][5:0]};
            SR_MEM:  reservation = {4'b1000, tick[3:0] + 4'(D_MEM), mem[D_MEM][4:0]};
            SR_ACC:  reservation = {5'b10010, tick + 6'(D_ACC), acc[D_ACC][1:0]};
            SR_DST:  reservation = {6'b100110, tick[4:0] + 5'(D_SXM), dst[D_SXM][1:0]};
            SR_TURN: reservation = {7'b1001110, tick[3:0] + 4'(D_CROSS), cross_[D_CROSS][1:0]};
            default: reservation = rx_slot;
        endcase
        case (select_one)
            6'd1:  retire = {1'b0, tick, vx[0][5:0] - 6'd1};
            6'd2:  retire = {4'b1000, tick[3:0], mem[0][4:0] - 5'd1};
            6'd4:  retire = {5'b10010, tick, acc[0][1:0] - 2'd1};
            6'd8:  retire = {6'b100110, tick[4:0], dst[0][1:0] - 2'd1};
            6'd16: retire = {7'b1001110, tick[3:0], cross_[0][1:0] - 2'd1};
            6'd32: retire = {9'b100111100, tick[1:0], rx[0][1:0] - 2'd1};
            default: retire = {9'b100111100, tick[1:0] + 2'd1, rx[1][1:0] - 2'd1};
        endcase
    end

    // The taps for today and for allocating a slot always use the
    // current date. Only internal delay elements use yesterday's enable.
    // On consecutive advances the next tap is two elements ahead of
    // the delayed array. Capture each far end before it is overwritten.
    logic shift;
    logic [6:0] vx_far, vx_mid;
    logic [5:0] mem_far;
    logic [2:0] acc_far, dst_far, cross_far;
    always_ff @(posedge clk) begin
        shift <= advance && !reset;
        vx_far <= vx[D_FUNC];
        vx_mid <= vx[D_VXM];
        mem_far <= mem[D_MEM];
        acc_far <= acc[D_ACC];
        dst_far <= dst[D_SXM];
        cross_far <= cross_[D_CROSS];
        if (shift) begin
            for (int i = 1; i < D_VXM-1; i++) vx[i] <= vx[i+1];
            vx[D_VXM-1] <= vx_mid;
            for (int i = D_VXM+1; i < D_FUNC-1; i++) vx[i] <= vx[i+1];
            vx[D_FUNC-1] <= vx_far;
            for (int i = 1; i < D_MEM-1; i++) mem[i] <= mem[i+1];
            mem[D_MEM-1] <= mem_far;
            for (int i = 1; i < D_ACC-1; i++) acc[i] <= acc[i+1];
            acc[D_ACC-1] <= acc_far;
            for (int i = 1; i < D_SXM-1; i++) dst[i] <= dst[i+1];
            dst[D_SXM-1] <= dst_far;
            for (int i = 1; i < D_CROSS-1; i++) cross_[i] <= cross_[i+1];
            cross_[D_CROSS-1] <= cross_far;
        end
        if (advance) begin
            tick <= tick + 6'd1;
            vx[0] <= shift ? vx[2] : vx[1];
            vx[D_VXM] <= shift ? vx[D_VXM+2] : vx[D_VXM+1];
            mem[0] <= shift ? mem[2] : mem[1];
            acc[0] <= shift ? acc[2] : acc[1];
            dst[0] <= shift ? dst[2] : dst[1];
            cross_[0] <= shift ? cross_[2] : cross_[1];
            rx[0] <= rx[1] - 3'(next_rx);
            rx[1] <= rx[2] + 3'(take_rx);
            if (take_rx && rx[2][2]) overflow <= 1;
            vx[D_FUNC] <= '0;
            mem[D_MEM] <= '0;
            acc[D_ACC] <= '0;
            dst[D_SXM] <= '0;
            cross_[D_CROSS] <= '0;
            rx[D_C2C] <= '0;
        end else begin
            if (drain) begin
                if (select_one[0]) vx[0] <= vx[0] - 7'd1;
                if (select_one[1]) mem[0] <= mem[0] - 6'd1;
                if (select_one[2]) acc[0] <= acc[0] - 3'd1;
                if (select_one[3]) dst[0] <= dst[0] - 3'd1;
                if (select_one[4]) cross_[0] <= cross_[0] - 3'd1;
                if (select_one[5]) rx[0] <= rx[0] - 3'd1;
            end
            if (rx_alongside) begin
                rx[D_C2C] <= rx[D_C2C] + 3'd1;
                if (rx[D_C2C][2]) overflow <= 1;
            end
            if (push) begin
                case (source)
                    SR_LANE: begin vx[D_VXM] <= vx[D_VXM] + 7'd1; if (vx[D_VXM][6]) overflow <= 1; end
                    SR_FUNC: begin vx[D_FUNC] <= vx[D_FUNC] + 7'd1; if (vx[D_FUNC][6]) overflow <= 1; end
                    SR_MEM:  begin mem[D_MEM] <= mem[D_MEM] + 6'd1; if (mem[D_MEM][5]) overflow <= 1; end
                    SR_ACC:  begin acc[D_ACC] <= acc[D_ACC] + 3'd1; if (acc[D_ACC][2]) overflow <= 1; end
                    SR_DST:  begin dst[D_SXM] <= dst[D_SXM] + 3'd1; if (dst[D_SXM][2]) overflow <= 1; end
                    SR_TURN: begin cross_[D_CROSS] <= cross_[D_CROSS] + 3'd1; if (cross_[D_CROSS][2]) overflow <= 1; end
                    SR_RX:   begin rx[D_C2C] <= rx[D_C2C] + 3'd1; if (rx[D_C2C][2]) overflow <= 1; end
                    default: overflow <= 1;
                endcase
            end
        end
        if (reset) begin
            overflow <= 0;
            tick <= 0;
            for (int i = 0; i <= D_FUNC; i++) vx[i] <= 0;
            for (int i = 0; i <= D_MEM; i++) mem[i] <= 0;
            for (int i = 0; i <= D_ACC; i++) acc[i] <= 0;
            for (int i = 0; i <= D_SXM; i++) dst[i] <= 0;
            for (int i = 0; i <= D_CROSS; i++) cross_[i] <= 0;
            for (int i = 0; i <= D_C2C; i++) rx[i] <= 0;
        end
    end
endmodule
