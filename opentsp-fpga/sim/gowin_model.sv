// SPDX-License-Identifier: Apache-2.0
// Stand-ins for the two modules that Gowin EDA generates, for simulating and linting board/top.sv. The memory is ideal: it is
// trained after a few clocks, refuses commands now and then, and answers reads in order. It is one gigabyte in 256-bit bursts, of
// which the model keeps the first 64 MB. The user port follows Sipeed's pro_ddr_test; Gowin's own model was not available.
/* verilator lint_off DECLFILENAME */

module Gowin_PLL (
    input  wire clkin, reset, enclk0, enclk1, enclk2,
    output wire lock, clkout0, clkout1, clkout2
);
    assign lock = !reset;
    assign {clkout0, clkout1, clkout2} = {clkin & enclk0, clkin & enclk1, clkin & enclk2};
endmodule

module D3_400 (
    input  wire         memory_clk, clk, rst_n, pll_lock,
    output wire         pll_stop, clk_out, ddr_rst,
    output logic        init_calib_complete,
    output logic        cmd_ready,
    input  wire [2:0]   cmd,
    input  wire         cmd_en,
    input  wire [28:0]  addr,                            // in 32-bit words
    output logic        wr_data_rdy,
    input  wire [255:0] wr_data,
    input  wire         wr_data_en, wr_data_end,
    input  wire [31:0]  wr_data_mask,                    // bytes to keep
    output logic [255:0] rd_data,
    output logic        rd_data_valid, rd_data_end,
    input  wire         sr_req, ref_req, burst,
    output wire         sr_ack, ref_ack,
    output wire [14:0]  O_ddr_addr,
    output wire [2:0]   O_ddr_ba,
    output wire         O_ddr_cs_n, O_ddr_ras_n, O_ddr_cas_n, O_ddr_we_n, O_ddr_clk, O_ddr_clk_n, O_ddr_cke, O_ddr_odt, O_ddr_reset_n,
    output wire [3:0]   O_ddr_dqm,
    inout  wire [31:0]  IO_ddr_dq,
    inout  wire [3:0]   IO_ddr_dqs, IO_ddr_dqs_n
);
    localparam int LATENCY = 24;
    assign clk_out = clk;
    assign pll_stop = 1'b1;
    assign ddr_rst = !rst_n;
    assign {sr_ack, ref_ack} = '0;
    assign {O_ddr_addr, O_ddr_ba, O_ddr_cs_n, O_ddr_ras_n, O_ddr_cas_n, O_ddr_we_n, O_ddr_clk, O_ddr_clk_n, O_ddr_cke, O_ddr_odt, O_ddr_reset_n,
            O_ddr_dqm} = '0;
    logic [255:0] mem[1 << 21] /* verilator public_flat_rw */;
    logic [255:0] data[LATENCY];
    logic [LATENCY-1:0] valid;
    logic [15:0] noise;
    logic [7:0] age;
    always_ff @(posedge clk) begin
        age <= init_calib_complete ? age : age + 8'd1;
        init_calib_complete <= init_calib_complete | &age;
        noise <= {noise[14:0], noise[15] ^ noise[13] ^ noise[12] ^ noise[10]};
        cmd_ready <= init_calib_complete & noise[1:0] != 0;
        wr_data_rdy <= init_calib_complete & noise[6:4] != 0;
        valid <= {valid[LATENCY-2:0], cmd_en & cmd == 1};
        for (int i = 1; i < LATENCY; i++) data[i] <= data[i-1];
        if (cmd_en) begin
            if (!cmd_ready) $fatal(1, "a command that the controller cannot take");
            if (addr[2:0] != 0 | addr[28:24] != 0) $fatal(1, "address %x", addr);
            if (cmd == 0) begin
                if (!wr_data_en | !wr_data_end | !wr_data_rdy) $fatal(1, "a write without its data");
                for (int i = 0; i < 32; i++) if (!wr_data_mask[i]) mem[addr[23:3]][8*i+:8] <= wr_data[8*i+:8];
            end else data[0] <= mem[addr[23:3]];
        end
        {rd_data_valid, rd_data_end, rd_data} <= {{2{valid[LATENCY-1]}}, data[LATENCY-1]};
        if (!rst_n) begin
            {init_calib_complete, age, valid, cmd_ready, wr_data_rdy} <= '0;
            noise <= 16'h1234;
        end
    end
endmodule
