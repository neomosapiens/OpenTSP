// SPDX-License-Identifier: Apache-2.0
// A UART, 8N1, with DIVISOR clocks per bit. The receiver samples in the middle of a bit; the transmitter has a small FIFO.

module uart #(
    parameter int DIVISOR = 33
) (
    input  logic       clk,
    input  logic       reset,
    input  logic       rx,
    output logic       tx,
    output logic       got,                              // one clock per received byte
    output logic [7:0] got_data,
    input  logic       put,                              // only when `room`
    input  logic [7:0] put_data,
    output logic       room
);
    localparam int B = $clog2(DIVISOR + 1);
    logic [2:0] line;
    logic [B-1:0] rx_wait, tx_wait;
    logic [3:0] rx_bit, tx_bit;                                              // rx: 0 idle, 1 start bit, 2..9 data, 10 stop bit
    logic [7:0] rx_shift;
    logic [8:0] tx_shift;
    always_ff @(posedge clk) begin
        line <= {line[1:0], rx};
        got <= 1'b0;
        rx_wait <= rx_wait - 1'b1;
        if (rx_bit == 0) begin
            rx_wait <= B'(DIVISOR / 2 - 1);
            if (!line[2]) rx_bit <= 4'd1;
        end else if (rx_wait == 0) begin
            rx_wait <= B'(DIVISOR - 1);
            rx_bit <= rx_bit + 4'd1;
            rx_shift <= {line[2], rx_shift[7:1]};
            if (rx_bit == 1 & line[2]) rx_bit <= 4'd0;                       // a glitch
            if (rx_bit == 10) begin
                rx_bit <= 4'd0;
                got <= line[2];
                got_data <= rx_shift;
            end
        end
        if (reset) begin
            line <= '1;
            rx_bit <= '0;
            got <= 1'b0;
        end
    end

    logic [7:0] fifo[16];
    logic [4:0] wp, rp;
    always_ff @(posedge clk) begin
        room <= wp - rp < 5'd12;                         // some bytes may still be on their way
        if (put) fifo[wp[3:0]] <= put_data;
        if (put) wp <= wp + 5'd1;
        if (tx_bit == 0) begin
            tx <= 1'b1;
            if (wp != rp) begin
                tx <= 1'b0;
                tx_shift <= {1'b1, fifo[rp[3:0]]};
                rp <= rp + 5'd1;
                tx_bit <= 4'd10;
                tx_wait <= B'(DIVISOR - 1);
            end
        end else if (tx_wait != 0) tx_wait <= tx_wait - 1'b1;
        else begin
            {tx_shift, tx} <= {1'b1, tx_shift};
            tx_wait <= B'(DIVISOR - 1);
            tx_bit <= tx_bit - 4'd1;
        end
        if (reset) begin
            wp <= '0;
            rp <= '0;
            tx_bit <= '0;
            tx <= 1'b1;
        end
    end
endmodule
