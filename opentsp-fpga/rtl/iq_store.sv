// SPDX-License-Identifier: Apache-2.0
// The instruction text of a group of queues: 128 units of 32 bits per queue. The next stage loads after drain.
// A reader streams the units of one queue, one per clock after two clocks of latency. The reader decides late in a clock whether it
// takes a unit, so everything here that depends on `take` has it as the last selection.

module iq_store #(
    parameter int NQ = 6,
    parameter int QB = $clog2(NQ)
) (
    input  logic          clk,
    input  logic          reset,
    input  logic          restart,                       // publish the preloaded queue lengths
    // stage text, while the machine is stopped
    input  logic          load_valid,
    input  logic [QB-1:0] load_queue,
    input  logic [31:0]   load_unit,
    output logic          load_ready,
    // text fetched by the running stage
    input  logic          text_valid,
    input  logic [QB-1:0] text_queue,
    input  logic [31:0]   text_unit,
    // the reader: `open` starts at unit `at` of `queue`, which stays until the next one; `take` consumes the offered unit
    input  logic          open,
    input  logic [QB-1:0] queue,
    input  logic [7:0]    at,
    output logic          unit_valid,
    output logic [31:0]   unit_data,
    output logic          unit_nop,                      // it is a NOP, or a record of a reference's loops
    output logic          unit_record,
    output logic          none_left,                     // everything written has been taken; a clock late, and so is what is written
    input  logic          take,
    output logic [NQ-1:0][7:0] written                   // units written to the running side, modulo 256
);
    (* ram_style = "block", syn_ramstyle = "block_ram" *) logic [31:0] mem[(1 << QB) * 128];
    logic [NQ-1:0][7:0] loaded;
    logic we;
    logic [QB+6:0] wa;
    logic [31:0] wd;
    assign load_ready = !text_valid;
    always_comb begin
        we = text_valid | load_valid;
        wa = text_valid ? {text_queue, written[text_queue][6:0]} : {load_queue, loaded[load_queue][6:0]};
        wd = text_valid ? text_unit : load_unit;
    end
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wd;
        if (text_valid) written[text_queue] <= written[text_queue] + 8'd1;
        else if (load_valid) loaded[load_queue] <= loaded[load_queue] + 8'd1;
        if (restart) begin
            written <= loaded;
            loaded <= '0;
        end
        if (reset) begin
            written <= '0;
            loaded <= '0;
        end
    end

    // Two units may be on their way when the consumer stops, so four registers catch them.
    logic [7:0] next, taken, end_;
    logic [1:0] coming;                                  // reads in the RAM's two stages
    logic [31:0] ram;
    logic [33:0] out;                                    // {record, NOP, unit}
    logic [3:0][33:0] fifo;
    logic [4:0] have;                                    // one bit is set: the number of units
    logic [4:0][33:0] ahead;                             // the FIFO and an empty place
    logic [6:0] near;                                    // `have` with a zero on either side
    assign ahead = {34'b0, fifo};
    assign near = {1'b0, have, 1'b0};
    logic issue, room;
    assign room = have[0] | have[1] | (have[2] & !(&coming)) | (have[3] & coming == 0);
    assign issue = next != end_ & room & !open;
    assign unit_valid = !have[0];
    assign {unit_record, unit_nop, unit_data} = fifo[0];
    always_ff @(posedge clk) begin
        end_ <= written[queue];
        ram <= mem[{queue, next[6:0]}];
        out <= {ram[30:26] == 5'b00100 & (ram[25] | (ram[24] & (ram[23] | ram[22]))), ram[30:16] == 0, ram};
        coming <= {coming[0], issue};
        if (issue) next <= next + 8'd1;
        if (take) taken <= taken + 8'd1;
        none_left <= taken == end_ & !take & !open;
        for (int i = 0; i < 4; i++) begin
            if (take) fifo[i] <= coming[1] & have[i+1] ? out : ahead[i+1];
            else if (coming[1] & have[i]) fifo[i] <= out;
        end
        for (int i = 0; i < 5; i++)
            if (take) have[i] <= coming[1] ? near[i+1] : near[i+2];
            else have[i] <= coming[1] ? near[i] : near[i+1];
        if (open) begin
            next <= at;
            taken <= at;
            coming <= '0;
            have <= 5'd1;
        end
    end
endmodule
