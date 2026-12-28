// SPDX-License-Identifier: Apache-2.0
// The board controller and OpenTSP run from the 50 MHz crystal. DDR3 runs with a
// 100 MHz user port. Only ordered FIFOs and synchronized status cross between them.

module tang138k_top (
`ifdef TANG_JTAG
    input wire tck_pad_i, tms_pad_i, tdi_pad_i,
    output wire tdo_pad_o,
`endif
    input  wire         sys_clk,                         // 50 MHz
    input  wire         rst_n,                           // a button
    input  wire         uart_rx,
    output wire         uart_tx,
    output wire [5:0]   led,                             // lit when low
    output wire [14:0]  ddr_addr,
    output wire [2:0]   ddr_bank,
    output wire         ddr_cs, ddr_ras, ddr_cas, ddr_we, ddr_ck, ddr_ck_n, ddr_cke, ddr_odt, ddr_reset_n,
    output wire [3:0]   ddr_dm,
    inout  wire [31:0]  ddr_dq,
    inout  wire [3:0]   ddr_dqs, ddr_dqs_n
);
    wire clk100, memory_clk, pll_lock, pll_stop, clk;
    Gowin_PLL u_pll (.lock(pll_lock), .clkout0(), .clkout1(clk100), .clkout2(memory_clk), .clkin(sys_clk), .reset(1'b0), .enclk0(1'b1),
                     .enclk1(1'b1), .enclk2(pll_stop));

    // -- the memory port. A command goes to the controller when it takes both the command and, for a write, the data.
    logic mem_present, mem_valid, mem_ready, mem_write, mem_got;
    logic [24:0] mem_address;
    logic [255:0] mem_data, mem_got_data;
    logic [31:0] mem_bytes;
    wire cmd_ready, data_ready, calibrated;
    wire rd_valid;
    wire [255:0] rd_data;
    wire request, write, overflow;
    wire [24:0] address;
    wire [255:0] data;
    wire [31:0] bytes;
    wire accept = cmd_ready & (data_ready | ~write) & calibrated;
    wire fire = request & accept;
    // The clock divider and DDR3 calibration require a continuous reference.
    // Hold the controller in reset through startup and synchronize release.
    logic [20:0] bootdelay;
    (* async_reg = "true", syn_preserve = 1 *) logic [2:0] release_pipe;
    always_ff @(posedge sys_clk or negedge rst_n) begin
        if (!rst_n) begin
            bootdelay <= '0;
            release_pipe <= '0;
        end else begin
            if (!bootdelay[20]) bootdelay <= bootdelay + 1'b1;
            release_pipe <= {release_pipe[1:0],bootdelay[20]};
        end
    end
    wire reset_n = release_pipe[2] & pll_lock & calibrated;
    (* async_reg = "true", syn_preserve = 1 *) logic [3:0] core_up, ddr_up;
    always_ff @(posedge sys_clk or negedge reset_n)
        if (!reset_n) core_up <= '0;
        else core_up <= {core_up[2:0], 1'b1};
    always_ff @(posedge clk or negedge reset_n)
        if (!reset_n) ddr_up <= '0;
        else ddr_up <= {ddr_up[2:0], 1'b1};
    wire reset = !core_up[3];
    assign mem_present = !reset;
    board_cdc u_bridge (.clk(sys_clk), .reset, .user_clk(clk), .user_reset(!ddr_up[3]),
                       .mem_valid, .mem_write, .mem_ready, .mem_address, .mem_data, .mem_bytes, .mem_got, .mem_got_data,
                       .request, .write, .accept, .address, .data, .bytes, .valid(rd_valid), .result(rd_data), .overflow);
    D3_400 u_ddr3 (
        .memory_clk, .pll_stop, .clk(clk100), .rst_n(release_pipe[2]), .pll_lock, .clk_out(clk), .ddr_rst(), .init_calib_complete(calibrated),
        .cmd_ready, .cmd({2'b00, ~write}), .cmd_en(fire), .addr({1'b0, address, 3'b000}),
        .wr_data_rdy(data_ready), .wr_data(data), .wr_data_en(fire & write),
        .wr_data_end(fire & write), .wr_data_mask(~bytes),
        .rd_data, .rd_data_valid(rd_valid), .rd_data_end(), .sr_req(1'b0), .ref_req(1'b0), .sr_ack(), .ref_ack(), .burst(1'b0),
        .O_ddr_addr(ddr_addr), .O_ddr_ba(ddr_bank), .O_ddr_cs_n(ddr_cs), .O_ddr_ras_n(ddr_ras), .O_ddr_cas_n(ddr_cas), .O_ddr_we_n(ddr_we),
        .O_ddr_clk(ddr_ck), .O_ddr_clk_n(ddr_ck_n), .O_ddr_cke(ddr_cke), .O_ddr_odt(ddr_odt), .O_ddr_reset_n(ddr_reset_n),
        .O_ddr_dqm(ddr_dm), .IO_ddr_dq(ddr_dq), .IO_ddr_dqs(ddr_dqs), .IO_ddr_dqs_n(ddr_dqs_n));

    logic [3:0] lights;
    tang_board #(.DIVISOR(25)) u_board (.clk(sys_clk), .reset, .rx(uart_rx), .tx(uart_tx), .lights, .mem_present,
`ifdef TANG_JTAG
                                        .tck_pad_i,.tms_pad_i,.tdi_pad_i,.tdo_pad_o,
                                        .status({pll_lock,calibrated,ddr_up[3],overflow,lights}),
`endif
                                        .mem_valid, .mem_ready, .mem_write, .mem_address, .mem_data, .mem_bytes, .mem_got, .mem_got_data);

    // Memory training, boot, generation, error, heartbeat, and sticky response overflow.
    logic [25:0] beat;
    always_ff @(posedge sys_clk) beat <= beat + 26'd1;
    assign led = ~{overflow, beat[25], lights};
endmodule
