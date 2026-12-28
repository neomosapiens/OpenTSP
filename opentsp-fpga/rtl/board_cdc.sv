// SPDX-License-Identifier: Apache-2.0
// Ordered dual-clock queue. Each pointer crosses as registered Gray code. Only a word whose
// write has crossed both synchronizers can be read; output stays put while stalled.
// Assert both resets together and release each synchronously with its own clock.
module board_fifo #(
    parameter int W = 256, A = 7,
    parameter bit DDR_WRITER = 1'b0
) (
    input  logic         wclk, wrst, wvalid,
    input  logic [W-1:0] wd,
    output logic         wready,
    input  logic         rclk, rrst, rready,
    output logic         rvalid,
    output logic [W-1:0] rd
);
    (* syn_ramstyle = "block_ram" *) logic [W-1:0] mem[1 << A];
    logic [A:0] wp, rp, wg, rg;
    (* async_reg = "true", syn_preserve = 1 *) logic [A:0] w1, w2, r1, r2;
    // A 100 MHz rising edge can coincide with the 50 MHz sampling edge.
    // Present each DDR-side Gray pointer from the intervening falling edge.
    // Crossings still use two sampling registers in each destination, and
    // only the clock of the source changes the exported pointer.
    logic [A:0] wg_out, rg_out;
    if (DDR_WRITER) begin : g_write
        always_ff @(negedge wclk) wg_out <= wg;
        assign rg_out = rg;
    end else begin : g_read
        always_ff @(negedge rclk) rg_out <= rg;
        assign wg_out = wg;
    end
    logic push, pop;
    assign wready = !wrst && wg != {~r2[A:A-1], r2[A-2:0]};
    assign push = wvalid && wready;
    assign pop = (!rvalid || rready) && rg != w2 && !rrst;

    function automatic logic [A:0] gray(input logic [A:0] n);
        gray = n ^ (n >> 1);
    endfunction
    always_ff @(posedge wclk) begin
        r1 <= rg_out;
        r2 <= r1;
        if (push) begin
            wp <= wp + 1'b1;
            wg <= gray(wp + 1'b1);
        end
        if (wrst) begin
            wp <= '0;
            wg <= '0;
            r1 <= '0;
            r2 <= '0;
        end
    end
    always_ff @(posedge wclk) if (push) mem[wp[A-1:0]] <= wd;
    always_ff @(posedge rclk) if (pop) rd <= mem[rp[A-1:0]];
    always_ff @(posedge rclk) begin
        w1 <= wg_out;
        w2 <= w1;
        if (pop) begin
            rp <= rp + 1'b1;
            rg <= gray(rp + 1'b1);
        end
        if (!rvalid || rready) rvalid <= pop;
        if (rrst) begin
            rp <= '0;
            rg <= '0;
            rvalid <= '0;
            w1 <= '0;
            w2 <= '0;
        end
    end
endmodule

module board_cdc (
    input  logic clk, reset, user_clk, user_reset,
    input  logic mem_valid, mem_write,
    output logic mem_ready,
    input  logic [24:0] mem_address,
    input  logic [255:0] mem_data,
    input  logic [31:0] mem_bytes,
    output logic mem_got,
    output logic [255:0] mem_got_data,
    output logic request, write,
    input  logic accept,
    output logic [24:0] address,
    output logic [255:0] data,
    output logic [31:0] bytes,
    input  logic valid,
    input  logic [255:0] result,
    output logic overflow
);
    board_fifo #(.W(314)) u_cmd (
        .wclk(clk), .wrst(reset), .wvalid(mem_valid), .wready(mem_ready), .wd({mem_write, mem_address, mem_bytes, mem_data}),
        .rclk(user_clk), .rrst(user_reset), .rready(accept), .rvalid(request), .rd({write, address, bytes, data})
    );
    // tang_board reserves a tag before every read and stops at 60. Even when the
    // board clock stops, 128 entries are more than all outstanding replies.
    logic room;
    board_fifo #(.W(256), .DDR_WRITER(1'b1)) u_reply (
        .wclk(user_clk), .wrst(user_reset), .wvalid(valid), .wready(room), .wd(result),
        .rclk(clk), .rrst(reset), .rready(1'b1), .rvalid(mem_got), .rd(mem_got_data)
    );
    always_ff @(posedge user_clk) begin
        if (valid && !room) overflow <= 1'b1;
        if (user_reset) overflow <= 1'b0;
    end
`ifdef VERILATOR
    always_ff @(posedge user_clk) if (!user_reset && valid && !room) $fatal(1, "DDR reply FIFO overflow");
`endif
endmodule
