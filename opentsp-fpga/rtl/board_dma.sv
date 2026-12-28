// SPDX-License-Identifier: Apache-2.0
// Address generation for one direction of the DMA engine: up to four nested loops over DDR vectors, displaced by the layer and by
// the position or token number. A descriptor is one vector of eight 32-bit words, first word in the low bits:
//
//   0  base (25 bits), index at bit 26 (0 none, 1 position, 2 token), byte lane at bit 28, host at bit 29
//   1  stride per layer          2, 3  strides per 32 and per 1 of the index
//   4..7  the loops, outer first: {count (20 bits), stride (12 bits)}
//
// `lane` asks to write only the byte lane index mod 32; `host` marks vectors for the host, which have no address.

module dma_address (
    input  logic         clk,
    input  logic         reset,
    input  logic         start,                          // `descriptor` is valid; only when idle
    input  logic [255:0] descriptor,
    input  logic [5:0]   layer,
    input  logic [15:0]  position,
    input  logic [15:0]  token,
    output logic         idle,
    output logic         valid,                          // an address is offered
    output logic [24:0]  address,
    output logic         lane,
    output logic         host,
    output logic [4:0]   lane_number,
    input  logic         take
);
    logic [255:0] d;
    logic [2:0] phase;                                                       // 0 idle, 1..5 displacement, 6 running
    logic [15:0] index;
    logic [24:0] factor_a;
    logic signed [62:0] product;                                             // two clocks after its factors
    logic [10:0] factor_b;
    logic [3:0][24:0] at;                                                    // where each level's loop is; 0 the outermost
    logic [3:0][19:0] left;
    logic [3:0][19:0] count;
    logic [3:0][11:0] stride;
    for (genvar i = 0; i < 4; i++) begin : g_level
        assign count[i] = d[128+32*i+12+:20];
        assign stride[i] = d[128+32*i+:12];
    end
    assign idle = phase == 0;
    assign valid = phase == 6;
    assign address = at[3];
    assign lane = d[28];
    assign host = d[29];
    assign lane_number = index[4:0];
    always_comb begin
        case (phase)
            3'd1: begin factor_a = d[32+:25]; factor_b = {5'd0, layer}; end
            3'd2: begin factor_a = d[64+:25]; factor_b = index[15:5]; end
            default: begin factor_a = d[96+:25]; factor_b = {6'd0, index[4:0]}; end
        endcase
    end
    logic [1:0] level;                                                       // the innermost loop that goes on
    assign level = left[3] != 0 ? 2'd3 : left[2] != 0 ? 2'd2 : left[1] != 0 ? 2'd1 : 2'd0;
    logic last;
    assign last = left[3] == 0 & left[2] == 0 & left[1] == 0 & left[0] == 0;
    logic [24:0] next;
    assign next = at[level] + {13'd0, stride[level]};
    mul27x36 u_product (.clk, .a({2'b0, factor_a}), .b({25'd0, factor_b}), .p(product));
    always_ff @(posedge clk) begin
        case (phase)
            3'd0:
                if (start) begin
                    d <= descriptor;
                    index <= descriptor[26] ? position : descriptor[27] ? token : 16'd0;
                    phase <= 3'd1;
                end
            3'd1: begin
                at[0] <= d[24:0];
                phase <= 3'd2;
            end
            3'd2: phase <= 3'd3;
            3'd3, 3'd4: begin
                at[0] <= at[0] + product[24:0];
                phase <= phase + 3'd1;
            end
            3'd5: begin
                for (int i = 0; i < 4; i++) begin
                    at[i] <= at[0] + product[24:0];
                    left[i] <= count[i] - 20'd1;
                end
                phase <= 3'd6;
            end
            default:
                if (take) begin
                    for (int i = 0; i < 4; i++) begin
                        if (i >= int'(level)) at[i] <= next;
                        if (i == int'(level)) left[i] <= left[i] - 20'd1;
                        if (i > int'(level)) left[i] <= count[i] - 20'd1;
                    end
                    if (last) phase <= 3'd0;
                end
        endcase
        if (reset) phase <= '0;
    end
endmodule

// One direction of the DMA engine: `count` descriptors from DDR, one after another. Each is fetched through `fetch`.
module dma_channel (
    input  logic         clk,
    input  logic         reset,
    input  logic         start,
    input  logic [24:0]  first,                          // address of the first descriptor
    input  logic [7:0]   count,
    input  logic [5:0]   layer,
    input  logic [15:0]  position,
    input  logic [15:0]  token,
    output logic         idle,
    output logic         fetch,
    output logic [24:0]  fetch_address,
    input  logic         fetch_ready,
    input  logic         got,
    input  logic [255:0] got_data,
    output logic         valid,
    output logic [24:0]  address,
    output logic         lane,
    output logic         host,
    output logic [4:0]   lane_number,
    input  logic         take
);
    logic [7:0] left;
    logic waiting, loops_idle;
    logic [5:0] layer_now;
    assign idle = left == 0 & !waiting & loops_idle & !got;
    assign fetch = left != 0 & !waiting & loops_idle;
    always_ff @(posedge clk) begin
        if (start) begin
            left <= count;
            fetch_address <= first;
            layer_now <= layer;
        end else if (fetch & fetch_ready) begin
            waiting <= 1'b1;
            left <= left - 8'd1;
            fetch_address <= fetch_address + 25'd1;
        end
        if (got) waiting <= 1'b0;
        if (reset) begin
            left <= '0;
            waiting <= 1'b0;
        end
    end
    dma_address u_address (.clk, .reset, .start(got), .descriptor(got_data), .layer(layer_now), .position, .token, .idle(loops_idle), .valid,
                           .address, .lane, .host, .lane_number, .take);
endmodule
