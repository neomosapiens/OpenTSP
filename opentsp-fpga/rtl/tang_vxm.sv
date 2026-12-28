// SPDX-License-Identifier: Apache-2.0
// Two physical element pipelines, one per superlane. A 32-byte plane arrives
// per beat. No global bank rotator: the read port already returns planes in
// increasing stream order. Both superlanes retain the original reduction order.
module tang_vxm (
    input  logic clk, reset, clear,
    input  logic feed,
    input  logic [3:0] plane,
    input  logic [255:0] data,
    input  logic start,
    input  logic [1:0] kind,                  // lanes, function, reduce
    input  logic [5:0] fn,
    input  logic [3:0] t, d,
    output logic [3:0][255:0] result,
    output logic done
);
    localparam logic [1:0] LANES = 0, FUNC = 1, REDUCE = 2;
    localparam int LATENCY = 9;
    logic [11:0][255:0] operands;
    logic [11:0] present;
    logic [4:0] lane;
    logic run, folding;
    logic [1:0][31:0] x, y, mask, r, sum;
    logic [3:0] index, index1;
    logic high, issuing, reduce, input_valid;
    logic [6:0] tag;
    logic valid, fold;
    logic [3:0] pos;
    logic [1:0] mode;

    assign index = lane[3:0];
    assign issuing = run && !folding;
    assign reduce = kind == REDUCE;
    always_ff @(posedge clk) begin
        if (feed) begin
            operands[plane] <= data;
            present[plane] <= 1'b1;
        end
        if (clear || reset) present <= '0;
        index1 <= index;
        high <= lane[4];
        mode <= kind;
        input_valid <= issuing && !reset;
    end

    // A register boundary between the byte selectors and each arithmetic unit.
    for (genvar s = 0; s < 2; s++) begin : g_lane
        for (genvar k = 0; k < 4; k++) begin : g_byte
            always_ff @(posedge clk) begin
                x[s][8*k+:8] <= present[k]   ? operands[k][128*s+8*index+:8]   : '0;
                y[s][8*k+:8] <= present[4+k] ? operands[4+k][128*s+8*index+:8] : '0;
                mask[s][8*k+:8] <= present[8+k] ? operands[8+k][128*s+8*index+:8] : '0;
            end
        end
        vxm_lane u_lane (.clk, .fn, .t, .d, .x(reduce ? sum[s] : x[s]), .y(reduce ? x[s] : y[s]), .m(mask[s]), .r(r[s]));
    end
    delay #(.W(7), .N(LATENCY)) u_tag (.clk, .d({input_valid && mode != FUNC, mode == REDUCE, high, index1}), .q(tag));
    assign {valid,fold,pos} = {tag[6:5],tag[3:0]};

    logic [31:0] value;
    logic [4:0] dest;
    logic complete;
    vxm_func #(.TAG(5)) u_func (.clk, .reset, .in_valid(input_valid && mode == FUNC), .fn(fn[1:0]),
                     .in_tag({high,index1}), .x(x[high]), .out_valid(complete), .out_tag(dest), .r(value), .busy());

    // Reduction starts with lane zero, then consumes lanes 1..15 left to right.
    // Only the two leading lanes of a reduced result are nonzero.
    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (start) begin
            run <= 1'b1;
            folding <= 1'b0;
            lane <= 0;
        end
        if (issuing) begin
            lane <= lane + 5'd1;
            if (reduce) folding <= 1'b1;
            if (lane == (kind == FUNC ? 5'd31 : 5'd15)) run <= 1'b0;
        end
        if (input_valid && mode == REDUCE && index1 == 0) sum <= x;
        if (valid && !fold) begin
            for (int s = 0; s < 2; s++) begin
                for (int k = 0; k < 4; k++) result[k][s*128+8*pos+:8] <= r[s][k*8+:8];
            end
            if (pos == 15) done <= 1'b1;
        end
        if (valid && fold) begin
            folding <= 1'b0;
            if (pos != 0) sum <= r;
            if (pos == 15) begin
                for (int k = 0; k < 4; k++) result[k] <= {120'd0,r[1][k*8+:8],120'd0,r[0][k*8+:8]};
                done <= 1'b1;
            end
        end
        if (complete) begin
            for (int k = 0; k < 4; k++) result[k][8*dest+:8] <= value[8*k+:8];
            if (dest == 31) done <= 1'b1;
        end
        if (reset) begin
            done <= 1'b0;
            folding <= 1'b0;
            run <= 1'b0;
            lane <= 0;
        end
    end
endmodule
