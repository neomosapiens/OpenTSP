// SPDX-License-Identifier: Apache-2.0
// Black-box address loop test. Compile against mem_queues RTL or use a
// Gowin synthesis netlist with mem_queues as its top and the vendor library.
// The last loop level is the one closed by the end of each queue image.
`timescale 1ns/1ps
module tb_agt;
    logic clk = 0, reset = 1, restart = 0, load_valid = 0, out_ready = 1;
    logic [2:0] load_queue = 0;
    logic [31:0] load_unit = 0;
    wire load_ready, out_valid, error;
    wire [1:0] out_kind;
    wire [3:0] out_wait;
    wire [23:0] out_data;
    wire [4:0] out_config;
    mem_queues dut (.*);
    always #10 clk = ~clk;
    initial #5000000 $fatal(1, "timeout");
    integer checks = 0;
    logic fault;

    task automatic load(input logic [31:0] value);
        begin
            load_valid = 1;
            load_unit = value;
            while (load_ready !== 1) @(negedge clk);
            @(negedge clk);
            load_valid = 0;
        end
    endtask

    task automatic check_path(input integer q, input logic wr, input integer levels);
        integer n, i, seen, date_, ring, gap;
        logic [5:0] stream, diag;
        logic [23:0] expected, observed;
        begin
            load_queue = q[2:0];
            load(7);
            load(wr ? 32'h10400009 : 32'h10000009);
            load(wr ? 32'h60000000 : 32'h80000000);
            n = 1;
            for (i = 0; i < levels; i++) begin
                load(32'h11800000); load(32'h00010000); // Step 1 from the last word
                load(32'h11c00000); load(32'h00030000); // Iterations 3
                n = n * 3;
            end
            stream = wr ? 6'd24 : 6'd32;
            ring = q % 3;
            gap = ((q >= 3) ^ wr) ? 18 - ring : 24 + ring;
            restart = 1;
            @(negedge clk);
            restart = 0;
            seen = 0;
            date_ = -1;
            while (!(out_valid === 1 && out_kind === 2)) begin
                if (error !== 0) $fatal(1,"unexpected error on path %0d",q);
                if (out_valid === 1) begin
                    date_ = date_ + int'(out_wait);
                    if (out_kind === 1) begin
                        diag = 6'(gap - date_ - (wr ? 0 : 10));
                        expected = {wr, q[2:0], 8'(9+seen), stream[1:0]+diag[1:0], stream, diag[5:2]};
                        observed = out_data ^ 24'(fault && checks == 1);
                        if (date_ != 7 + seen || observed !== expected ||
                            out_config !== (seen == 0 ? 5'(1+2*levels) : 5'd0))
                            $fatal(1,"AGT mismatch at q=%0d wr=%b levels=%0d event=%0d data=%h expected=%h date=%0d cfg=%0d",
                                   q,wr,levels,seen,observed,expected,date_,out_config);
                        seen++;
                        checks++;
                    end else if (out_kind !== 0) $fatal(1,"bad event type");
                end
                @(negedge clk);
            end
            if (seen != n || error !== 0)
                $fatal(1,"AGT count mismatch at q=%0d wr=%b levels=%0d got=%0d expected=%0d",q,wr,levels,seen,n);
            repeat (4) @(negedge clk);
        end
    endtask

    initial begin
        fault = $test$plusargs("FAULT");
        repeat (32) @(negedge clk);
        reset = 0;
        repeat (3) @(negedge clk);
        for (int q = 0; q < 6; q++)
            for (int n = 0; n <= 4; n++) begin
                check_path(q,1'b0,n);
                check_path(q,1'b1,n);
            end
        $display("passed %0d AGT references on 12 paths",checks);
        $finish;
    end
endmodule
