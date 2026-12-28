// SPDX-License-Identifier: Apache-2.0
// The switch unit: Shift, Permute, Distribute and LoadMap on one stream, eight lanes per clock, so an operation starts every fourth
// clock at the earliest. The operand is there five clocks after the operation and stays for four; the result is complete in clock 9
// only. The sixteen maps are shared by all queues.

module tang_sxm (
    input  logic         clk,
    input  logic         reset,
    input  logic         start,
    input  logic [2:0]   op,                             // 0 shift, 1 permute, 2 distribute, 5 load map
    input  logic [9:0]   param,                          // shift: {down, distance}; else the map in the low bits
    input  logic [255:0] x,
    output logic [255:0] r
);
    localparam logic [2:0] PERMUTE = 1, DISTRIBUTE = 2, LOAD = 5;
    logic start3, start4;
    logic [2:0] op3, op4;
    logic [9:0] param3, param4;
    delay #(.W(14), .N(3)) u_op (.clk, .d({start & !reset, op, param}), .q({start3, op3, param3}));
    logic [31:0][5:0] entry, value;                                          // {32 or more, lane}
    (* syn_ramstyle = "registers" *) logic [191:0] maps[16];
    logic [15:0] loaded;                                                     // since the restart; the others are the identity
    logic [191:0] same;
    for (genvar l = 0; l < 32; l++) begin : g_same
        assign same[6*l+:6] = 6'(l);
    end
    logic load5;
    logic [1:0] beat, beat5;
    always_ff @(posedge clk) begin
        start4 <= start3;
        load5 <= start4 & op4 == LOAD;
        if (load5) begin
            maps[param4[3:0]] <= value;
            loaded[param4[3:0]] <= 1'b1;
        end
        if (start3) {op4, param4, entry} <= {op3, param3, loaded[param3[3:0]] ? maps[param3[3:0]] : same};
        if (reset) loaded <= '0;
        beat <= start3 ? 2'd0 : beat + 2'd1;                                 // valid from clock 4
        beat5 <= beat;
    end
    for (genvar l = 0; l < 32; l++) begin : g_value
        assign value[l] = {|x[8*l+5+:3], x[8*l+:5]};
    end

    logic [7:0][7:0] bytes;
    for (genvar p = 0; p < 8; p++) begin : g_lane
        logic [4:0] lane;
        logic [5:0] e, moved;
        logic [4:0] from;
        logic zero;
        logic [7:0] v;
        assign lane = {beat, 3'(p)};
        assign e = entry[lane];
        assign moved = param4[9] ? {1'b0, lane} + {1'b0, param4[4:0]} : {1'b0, lane} - {1'b0, param4[4:0]};
        mux32 u_from (.x, .s(from), .y(v));
        always_ff @(posedge clk) begin
            case (op4)
                PERMUTE: {zero, from} <= e;
                DISTRIBUTE: {zero, from} <= {|e[5:4], lane[4], e[3:0]};
                default: {zero, from} <= {moved[5] | (|param4[8:5]), moved[4:0]};
            endcase
        end
        assign bytes[p] = zero ? 8'd0 : v;
    end
    always_ff @(posedge clk) r[{beat5, 6'b0}+:64] <= bytes;
endmodule
