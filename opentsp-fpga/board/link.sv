// SPDX-License-Identifier: Apache-2.0
// Dedicated GW_JTAG user registers. ER1 selects UART and reports board state.
// ER2 carries the same byte protocol over two independent 9-bit streams.
// The debugger clocks the TAP intermittently. No system clock depends on TCK.
module tang_link (
    input wire clk, reset,
    input wire tck_pad_i, tms_pad_i, tdi_pad_i,
    output wire tdo_pad_o,
    input wire [7:0] status,
    output wire active,
    output wire got,
    output wire [7:0] got_data,
    input wire put,
    input wire [7:0] put_data,
    output wire room
);
    wire tck, capture, er1, er2, tdi, serial_out;
    logic [31:0] info;
    GW_JTAG u_jtag (
        .tck_pad_i, .tms_pad_i, .tdi_pad_i, .tdo_pad_o,
        .tck_o(tck), .tdi_o(tdi), .test_logic_reset_o(), .run_test_idle_er1_o(), .run_test_idle_er2_o(),
        .shift_dr_capture_dr_o(capture), .pause_dr_o(), .update_dr_o(),
        .enable_er1_o(er1), .enable_er2_o(er2), .tdo_er1_i(info[0]), .tdo_er2_i(serial_out));

    // GW_JTAG registers TDI on the rising edge. The falling edge samples
    // the stable bit. Capture and shift share an indication, capture comes first.
    (* async_reg = "true", syn_preserve = 1 *) logic [2:0] tr;
    always_ff @(negedge tck or posedge reset)
        if (reset) tr <= '1;
        else tr <= {tr[1:0], 1'b0};
    wire t_reset = tr[2];
    (* async_reg = "true", syn_preserve = 1 *) logic [7:0] s1, s2;
    (* async_reg = "true", syn_preserve = 1 *) logic [1:0] enabled;
    logic select_jtag, shift, overrun;
    always_ff @(posedge clk) begin
        enabled <= reset ? 2'b00 : {enabled[0], select_jtag};
    end
    assign active = enabled[1];
    always_ff @(negedge tck) begin
        s1 <= status;
        s2 <= s1;
        shift <= capture;
        if (er1 && capture)
            info <= shift ? {tdi,info[31:1]} : {16'h5453, s2, 6'b100101, overrun, !t_reset};
        if (t_reset || (er1 && capture)) select_jtag <= 1'b0;
        else if (er2 && capture) select_jtag <= 1'b1;
    end

    logic [3:0] index;
    logic [7:0] receive, send;
    wire transferring = er2 && capture && shift && !t_reset;
    wire last = transferring && index == 8;
    wire ready, valid;
    wire [7:0] data;
    // Only a complete symbol consumes a FIFO entry. A short tail at the
    // end of a scan can therefore be discarded in both directions.
    assign serial_out = index == 0 ? data[0] : send[0];
    always_ff @(negedge tck) begin
        if (!transferring || last) index <= 0;
        else index <= index + 1'b1;
        if (transferring) begin
            receive <= {tdi, receive[7:1]};
            send <= index == 0 ? {valid, data[7:1]} : {1'b0, send[7:1]};
        end
        if (t_reset) overrun <= 1'b0;
        else if (last && tdi && !ready) overrun <= 1'b1;
    end
    board_fifo #(.W(8),.A(10),.DDR_WRITER(1'b1)) u_rx (
        .wclk(~tck), .wrst(t_reset), .wvalid(last && tdi), .wready(ready), .wd(receive),
        .rclk(clk), .rrst(reset), .rready(1'b1), .rvalid(got), .rd(got_data)
    );
    board_fifo #(.W(8),.A(11)) u_tx (
        .wclk(clk), .wrst(reset), .wvalid(put && active), .wready(room), .wd(put_data),
        .rclk(~tck), .rrst(t_reset), .rready(last && send[0]), .rvalid(valid), .rd(data)
    );
endmodule
