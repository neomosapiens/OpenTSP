// SPDX-License-Identifier: Apache-2.0
// Black-box dual-clock check for RTL and the native Gowin synthesis netlist.
// Fill a stopped reader to backpressure, then mix reads and masked writes. Use
// non-coincident edges; a second run with +SLOW reverses which clock is faster.
`timescale 1ns/1ps
module tb_cdc;
    logic clk = 0, user_clk = 0, reset = 1, user_reset = 1;
    logic mem_valid = 0, mem_write, accept = 0, valid = 0;
    logic [24:0] mem_address;
    logic [31:0] mem_bytes;
    logic [255:0] mem_data, result;
    wire mem_ready, mem_got, request, write, overflow;
    wire [24:0] address;
    wire [31:0] bytes;
    wire [255:0] mem_got_data, data;
    board_cdc dut (.*);
    integer sent = 0, seen = 0, got = 0, stalls = 0, age = 0;
    logic [15:0] noise = 'h13;
    logic fault;
    initial forever #7 clk = ~clk;
    initial begin
        #0.5;
        forever begin
            if ($test$plusargs("SLOW")) #11; else #4;
            user_clk = ~user_clk;
        end
    end
    function automatic [255:0] pattern(input integer id);
        for (int p = 0; p < 8; p++) pattern[32*p+:32] = 32'h9e3779b9 * (id + p*103);
    endfunction
    function automatic [313:0] command(input integer id);
        command = {id < 1024 || id[0], 25'(id * 3617), id * 32'h3713, pattern(id)};
    endfunction

    always @(negedge clk) if (!reset) begin
        mem_valid = sent < 3072 && sent < 1024 + 2*(got+60);
        {mem_write, mem_address, mem_bytes, mem_data} = command(sent);
    end
    always @(posedge clk) if (!reset) begin
        if (mem_valid && mem_ready) sent++;
        if (mem_valid && !mem_ready) stalls++;
        if (mem_got) begin
            if (mem_got_data !== pattern(1024 + 2*got)) $fatal(1, "reply mismatch at %0d", got);
            got++;
        end
    end
    always @(negedge user_clk) if (!user_reset) begin
        noise = {noise[14:0], noise[15]^noise[13]^noise[12]^noise[10]};
        age++;
        accept = age > 430 && |noise[1:0];
    end
    always @(posedge user_clk) if (!user_reset) begin
        valid <= request && accept && !write;
        result <= pattern(seen) ^ 256'(fault && seen == 1028);
        if (request) begin
            if ({write,address,bytes,data} !== command(seen)) $fatal(1, "request mismatch at %0d", seen);
            if (accept) seen++;
        end
        if (overflow !== 0) $fatal(1, "unexpected overflow");
    end
    initial begin
        fault = $test$plusargs("FAULT");
        repeat (25) @(negedge clk);
        reset = 0;
        repeat (4) @(negedge user_clk);
        user_reset = 0;
        wait (got == 1024 && seen == 3072);
        repeat (20) @(negedge clk);
        if (sent != 3072 || seen != sent || got != 1024 || stalls == 0 || request || mem_got) $fatal(1,"incomplete check");
        $display("passed %0d commands, %0d replies, %0d stalls", seen, got, stalls);
        $finish;
    end
    initial #1000000 $fatal(1,"timeout");
endmodule
