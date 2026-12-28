// SPDX-License-Identifier: Apache-2.0
// Black-box stream test for either RTL or a Gowin synthesis netlist. Use -s tb_store.
// Mix two VXM latencies at the same date with all five other producer classes.
// Four ACC streams remain visible until the very cycle of their replacement.
`timescale 1ns/1ps
module tb_store;
    logic clk = 0, reset = 1, advance = 0, sample = 0, put = 0, push = 0, close_cycle = 0;
    logic [11:0] address = 0, dest = 0;
    logic [12:0] put_address = 0, get_address = 0;
    logic [255:0] put_data = 0, result = 0;
    logic [2:0] source = 0;
    wire [255:0] q, q_adjacent;
    wire room, retiring, overflow;
    logic rx_alongside = 0;
    logic [1:0] release_ok = '0;
    logic [11:0] rx_dest = 0;
    tang_store dut (.*);
    always #10 clk = ~clk;
    initial #10000000 $fatal(1, "timeout");
    integer now_ = 0, checks = 0, window, i;
    logic fault, pair_fault;

    function automatic [255:0] pattern(input integer id);
        for (int p = 0; p < 8; p++) pattern[32*p+:32] = 32'h91d3b117 * (id + 29*p);
    endfunction
    function automatic [11:0] key(input integer stream, gap, t);
        key = {stream[5:0], 6'(gap-t)};
    endfunction
    function automatic [12:0] port(input integer k);
        port = {2'(k/6), 2'(k%6/2), k[0], 8'(k*71+43)};
    endfunction
    task automatic issue(input integer kind, stream, gap, latency, id);
        begin
            while (kind != 0 && !room) @(negedge clk);
            source = kind[2:0];
            dest = key(stream,gap,now_+latency);
            result = pattern(id);
            push = 1;
            @(negedge clk);
            push = 0;
        end
    endtask
    task automatic check(input integer stream, gap, id);
        begin
            address = key(stream,gap,now_);
            sample = 1;
            @(negedge clk);
            sample = 0;
            repeat (3) @(negedge clk);
            checks++;
            if ((q ^ 256'(fault && checks == 2)) !== pattern(id))
                $fatal(1, "stream mismatch at t=%0d stream=%0d gap=%0d got %h want %h", now_, stream, gap, q ^ 256'(fault && checks == 2), pattern(id));
        end
    endtask
    task automatic check_pair(input integer stream, gap, id, other);
        begin
            check(stream, gap, id);
            checks++;
            if ((q_adjacent ^ 256'(pair_fault)) !== pattern(other))
                $fatal(1,"adjacent mismatch at t=%0d stream=%0d",now_,stream);
        end
    endtask
    task automatic advance_to(input integer target);
        begin
            while (now_ < target) begin
                close_cycle = 1;
                while (retiring) @(negedge clk);
                advance = 1;
                @(negedge clk);
                if (overflow !== 0) $fatal(1,"calendar overflow in cycle %0d", now_);
                advance = 0;
                close_cycle = 0;
                now_++;
            end
        end
    endtask
    integer base, at;
    initial begin
        fault = $test$plusargs("FAULT");
        pair_fault = $test$plusargs("PAIR_FAULT");
        repeat (10) @(negedge clk);
        reset = 0;
        for (window = 0; window < 4; window++) begin
            base = window * 1000;
            at = 67 + 69 * window;
            advance_to(at-65);
            for (i = 0; i < 4; i++) issue(4, i, 2, 46, base+400+i);
            advance_to(at-60);
            for (i = 0; i < 32; i++) issue(3, i, 21, 60, base+i);
            advance_to(at-46);
            for (i = 0; i < 4; i++) issue(4, 32+i, 2, 46, base+100+i);
            advance_to(at-24);
            for (i = 32; i < 64; i++) issue(2, i, 21, 24, base+i);
            advance_to(at-16);
            for (i = 0; i < 4; i++) issue(5, 36+i, 39, 16, base+120+i);
            advance_to(at-12);
            for (i = 0; i < 4; i++) issue(6, 40+i, 4, 12, base+140+i);
            advance_to(at-11);
            for (i = 0; i < 24; i++) begin
                put_address = port(i);
                put_data = pattern(base+200+i);
                put = 1;
                @(negedge clk);
                put = 0;
            end
            advance_to(at-10);
            for (i = 0; i < 24; i++) begin
                get_address = port(i);
                issue(0, 8+i, 7+i%12, 10, 0);
            end
            advance_to(at-2);
            for (i = 0; i < 4; i++) issue(1, 44+i, 5, 2, base+160+i);
            advance_to(at);
            repeat (37) @(negedge clk);
            for (i = 0; i < 4; i++) check(i, 21, base+400+i);
            advance_to(at+1);
            for (i = 0; i < 64; i++) check(i, 22, base+i);
            for (i = 0; i < 24; i++) check(8+i, 8+i%12, base+200+i);
            for (i = 0; i < 4; i++) begin
                check(32+i, 3, base+100+i);
                check(36+i, 40, base+120+i);
                check(40+i, 5, base+140+i);
                check(44+i, 6, base+160+i);
            end
        end
        if (checks != 432) $fatal(1,"incomplete checks");
        // Reserve two MEM returns and two RX results in two issue clocks.
        // Let the disjoint commits drain before explicitly closing the date.
        // Exercise paired operands with both parities on either side of wrap.
        release_ok = 2'b11;
        for (window = 0; window < 8; window++) begin
            at = 383 + 48 * window;
            base = 5000 + 4 * window;
            advance_to(at-1);
            for (i = 0; i < 2; i++) begin
                put_address = port(i);
                put_data = pattern(base+i);
                put = 1;
                @(negedge clk);
                put = 0;
            end
            advance_to(at);
            for (i = 0; i < 2; i++) begin
                while (!room) @(negedge clk);
                get_address = port(i);
                rx_dest = key(24 + window%2 + i,5,now_+2);
                rx_alongside = 1;
                issue(0, window%2 + i,16,10,base+2+i);
                rx_alongside = 0;
            end
            advance_to(at+2);
            repeat (8) @(negedge clk);
            if (retiring) $fatal(1,"RX release blocked");
            advance_to(at+3);
            check_pair(24 + window%2,6,base+2,base+3);
            advance_to(at+10);
            repeat (8) @(negedge clk);
            advance_to(at+11);
            check_pair(window%2,17,base,base+1);
        end
        if (checks != 464) $fatal(1,"incomplete paired checks");
        $display("passed %0d stream comparisons", checks);
        $finish;
    end
endmodule
