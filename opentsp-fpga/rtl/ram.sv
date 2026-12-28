// SPDX-License-Identifier: Apache-2.0
// Block RAM whose data comes two clocks after the address, the second one in the block's own output register. With GOWIN the
// primitives are instantiated, because the open-source mapper builds that register from logic cells.

// One write and one read port. A read of the word that is written in the same clock returns nothing defined.
module ram_sdp #(
    parameter int W = 256,
    parameter int A = 9                                  // at most 9: blocks of 512 x 36; 10: 1024 x 18; 11: 2048 x 9
) (
    input  logic         clk,
    input  logic         we, read_enable,
    input  logic [A-1:0] wa,
    input  logic [W-1:0] d,
    input  logic [A-1:0] ra,
    output logic [W-1:0] q
);
`ifdef GOWIN
    localparam int B = A == 11 ? 9 : A == 10 ? 18 : 36, N = (W + B - 1) / B;
    logic [N*B-1:0] wide_d, wide_q;
    logic [13:0] write_address, read_address;
    assign wide_d = (N * B)'(d);
    assign q = wide_q[W-1:0];
    assign write_address = A == 11 ? {11'(wa), 3'b001} :
                           A == 10 ? {10'(wa), 4'b0011} : {9'(wa), 5'b01111};
    assign read_address = A == 11 ? {11'(ra), 3'b000} :
                          A == 10 ? {10'(ra), 4'b0000} : {9'(ra), 5'b00000};
    for (genvar i = 0; i < N; i++) begin : g_part
        logic [35:0] o;
        SDPX9B #(.READ_MODE(1'b1), .BIT_WIDTH_0(B), .BIT_WIDTH_1(B), .BLK_SEL_0(3'b000), .BLK_SEL_1(3'b000), .RESET_MODE("SYNC"))
            u (.BLKSELA(3'b000), .BLKSELB(3'b000), .CLKA(clk), .CEA(we), .ADA(write_address), .DI(36'(wide_d[B*i+:B])),
               .CLKB(clk), .CEB(read_enable), .RESET(1'b0), .OCE(read_enable), .ADB(read_address), .DO(o));
        assign wide_q[B*i+:B] = o[B-1:0];
    end
`else
    logic [W-1:0] mem[1 << A] /* verilator public_flat_rd */;
    logic [W-1:0] r;
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= d;
        if (read_enable) begin
            r <= mem[ra];
            q <= r;
        end
    end
`endif
endmodule
