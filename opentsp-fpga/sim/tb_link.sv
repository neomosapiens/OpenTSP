// SPDX-License-Identifier: Apache-2.0
// Stub only the user data phase of GW_JTAG. Keep the boundary register on
// TDO and sample TDI on TCK's rising edge, as observed on the 138K Pro.
`timescale 1ns/1ps
module GW_JTAG (
    input wire tck_pad_i, tms_pad_i, tdi_pad_i,
    output logic tdo_pad_o,
    output wire tck_o, test_logic_reset_o, run_test_idle_er1_o, run_test_idle_er2_o,
    output logic tdi_o,
    output wire shift_dr_capture_dr_o, pause_dr_o, update_dr_o, enable_er1_o, enable_er2_o,
    input wire tdo_er1_i, tdo_er2_i
);
    assign tck_o = tck_pad_i;
    assign shift_dr_capture_dr_o = !tms_pad_i;
    assign enable_er2_o = 1;
    assign {test_logic_reset_o,run_test_idle_er1_o,run_test_idle_er2_o,pause_dr_o,update_dr_o,enable_er1_o} = '0;
    always @(posedge tck_pad_i) tdi_o <= tdi_pad_i;
    always @(negedge tck_pad_i) tdo_pad_o <= tdo_er2_i;
endmodule

module tb_link;
    logic clk = 0, reset = 1, put = 0;
    logic tck_pad_i = 0, tms_pad_i = 1, tdi_pad_i = 0;
    logic [7:0] put_data = 0;
    wire [7:0] got_data;
    wire tdo_pad_o, got, room, active;
    wire [7:0] status = 8'he1;
    tang_link dut (.*);
    localparam int N = 4099;
    integer produced = 0, received = 0, sent = 0, returned = 0, stalls = 0;
    integer half;
    logic fault;
    always #10 clk = !clk;
    function automatic [7:0] pattern(input integer n);
        pattern = 8'(n*73 + 7*(n>>8) + 209);
    endfunction
    always @(negedge clk) begin
        put = !reset && active && room && produced < N;
        put_data = pattern(produced);
    end
    always @(posedge clk) begin
        if (put) produced++;
        if (active && !room) stalls++;
        if (got) begin
            if (received >= N || got_data !== pattern(received+1)) $fatal(1, "RX mismatch at %0d", received);
            received++;
        end
    end
    task automatic tick(input logic idle, input logic tdi, output logic tdo);
        tms_pad_i = idle;
        tdi_pad_i = tdi;
        #(half) tck_pad_i = 1;
        #1 tdo = tdo_pad_o;
        #(half-1) tck_pad_i = 0;
        #1;
    endtask
    task automatic burst(input integer symbols, input integer tail);
        logic tmp;
        logic [8:0] out, reply;
        tick(0,0,tmp); // capture
        for (int i = 0; i < symbols; i++) begin
            out = sent < N && i%11 != 1 ? {1'b1,pattern(sent+1)} : 9'b0;
            if (out[8]) sent++;
            for (int k = 0; k < 9; k++) begin
                tick(0,out[k],tmp);
                if (k != 0) reply[k-1] = tmp;
                else if (i != 0) begin
                    reply[8] = tmp;
                    check_byte(reply);
                end
            end
        end
        // This tail has no full symbol, so it must not advance either FIFO.
        tick(0,0,reply[8]);
        check_byte(reply);
        repeat (tail) tick(0,1,tmp);
        repeat (3) tick(1,0,tmp);
    endtask
    task automatic check_byte(input logic [8:0] reply);
        if (reply[8]) begin
            if (returned >= N || (reply[7:0] ^ 8'(fault && returned == 17)) !== pattern(returned))
                $fatal(1,"TX mismatch at %0d", returned);
            returned++;
        end
    endtask
    logic unused_bit;
    initial begin
        fault = $test$plusargs("FAULT");
        half = $test$plusargs("FAST") ? 20 : 41;
        repeat (12) tick(1,0,unused_bit);
        reset = 0;
        repeat (12) tick(1,0,unused_bit);
        burst(7,1);
        #62000;  // stop TCK until output backpressure reaches the producer
        for (int b = 0; b < 100; b++) burst(50+(b%17), b%7);
        repeat (20) @(negedge clk);
        if (sent!=N || received!=N || produced!=N || returned!=N || stalls == 0 || !active)
            $fatal(1,"incomplete transfer %0d %0d %0d %0d %0d",sent,received,produced,returned,stalls);
        $display("passed %0d bytes each way, %0d stalls",N,stalls);
        $finish;
    end
endmodule
