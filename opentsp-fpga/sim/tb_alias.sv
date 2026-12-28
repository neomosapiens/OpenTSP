// SPDX-License-Identifier: Apache-2.0
// Standalone native-netlist smoke test. Same program as tests/test_stream.py,
// with E:0 reused by both reads and an Rx stalled in the middle of copy.
`timescale 1ns/1ps
module tb_alias;
    logic clk = 0, reset = 1, start = 0, load_valid = 0, in_valid = 0, out_ready = 1;
    logic [255:0] in_data = 0;
    logic [7:0] load_queue = 0;
    logic [31:0] load_unit = 0;
    wire done, load_ready, in_ready, in_taken, out_valid, cycle_end;
    wire [7:0] error;
    wire [255:0] out_data;
    tang_core dut (.*);
    integer outputs = 0, cycles = 0, receives = 0, ticks = 0;
    always #10 clk = ~clk;
    always @(posedge clk) if (!reset) begin
        ticks++;
        if (ticks > 2048) $fatal(1, "timeout");
        if (error !== 0) $fatal(1, "error bits %b", error);
        if (cycle_end) cycles++;
        if (in_taken) receives++;
        if (out_valid) begin
            if (outputs >= 2 || out_data !== (outputs == 0 ? {32{8'h11}} : {32{8'h22}}))
                $fatal(1,"output %0d mismatch at clock %0d: %h", outputs, ticks, out_data);
            outputs++;
        end
    end
    task automatic load(input integer queue, input logic [31:0] value);
        begin
            load_valid = 1;
            load_queue = queue[7:0];
            load_unit = value;
            while (load_ready !== 1) @(negedge clk);
            @(negedge clk);
            load_valid = 0;
        end
    endtask
    task automatic run_stage;
        begin
            start = 1;
            @(negedge clk);
            start = 0;
        end
    endtask
    task automatic vector_in(input logic [7:0] value);
        begin
            in_valid = 1;
            in_data = {32{value}};
            while (in_ready !== 1) @(negedge clk);
            @(negedge clk);
            in_valid = 0;
        end
    endtask
    task automatic finish_stage;
        begin
            while (done !== 1) @(negedge clk);
            repeat (4) @(negedge clk);
            $display("stage done, clocks=%0d cycles=%0d", ticks, cycles);
        end
    endtask
    initial begin
        repeat (32) @(negedge clk);
        reset = 0;
        repeat (3) @(negedge clk);
        load(8,13); load(8,'h10400000); load(8,'h60000000);
        load(44,22); load(44,'h10400000); load(44,'h60000000);
        load(128,'h51406000); load(128,'hc00010);
        run_stage();
        vector_in('h11); vector_in('h22);
        finish_stage();

        load(0,12); load(0,'h10400001); load(0,0);
        load(8,'h10000000); load(8,0);
        load(44,8); load(44,'h10000000); load(44,0);
        load(52,20); load(52,'h10400001); load(52,0);
        load(128,10); load(128,'h51406000);
        run_stage();
        repeat (160) @(negedge clk);
        if (done !== 0) $fatal(1,"stage completed before Rx");
        vector_in('h33);
        finish_stage();

        load(0,7); load(0,'h10000001); load(0,'h80000000);
        load(52,'h10000001); load(52,'h80000000);
        load(126,31); load(126,'h51808000); load(126,'hc00010);
        run_stage();
        finish_stage();
        if (receives != 3 || outputs != 2) $fatal(1,"transfer count mismatch");
        if (cycles != 76) $fatal(1,"wrong architectural cycles: %0d", cycles);
        $display("passed 0x2211, all 64 output bytes match");
        $finish;
    end
endmodule
