// SPDX-License-Identifier: Apache-2.0
// The entries of the unit queues' generators, {cycle modulo 64, queue, high unit, low unit}, become the events of the issue stage.
// `bad` marks an instruction that the prototype does not have.

// The sixteen vector queues.
module decode_vxm (
    input  logic [73:0]  in,
    output logic [90:0]  out
);
`include "tang.svh"
    logic [5:0] now, opcode;
    logic [3:0] queue, t, d, mode;
    logic [31:0] hi, lo;
    assign {now, queue, hi, lo} = in;
    assign opcode = hi[27:22];
    assign t = {lo[23:22], hi[21:20]};
    assign mode = lo[27:24];
    function automatic logic [2:0] bytes(input logic [3:0] a);
        case (a)
            4'd0, 4'd4, 4'd8, 4'd11, 4'd12: bytes = 3'd1;
            4'd1, 4'd5, 4'd6, 4'd9:         bytes = 3'd2;
            default:                        bytes = 3'd4;
        endcase
    endfunction

    logic bad, fetch;
    logic [1:0] kind;                                                        // 0 lanes, 1 function, 2 reduce, 3 fetch
    logic [5:0] fn;
    logic [3:0] from, to;
    logic [1:0] operands;
    always_comb begin
        fetch = hi[30:28] == 0;
        bad = fetch ? opcode != 4 : hi[30:28] != 2 | lo[18:16] != 0 | t > 12;
        kind = 2'd0;
        fn = opcode;
        from = t;
        to = t;
        operands = 2'd1;
        case (opcode)
            6'd14, 6'd15, 6'd16, 6'd20: ;
            6'd17: begin fn = 6'd40; operands = 2'd2; end
            6'd18: begin fn = 6'd41; operands = 2'd3; end
            6'd19: begin fn = 6'd32 + 6'(mode); operands = 2'd2; bad = bad | mode > 5; end
            6'd21, 6'd22, 6'd23: begin kind = 2'd1; fn = opcode - 6'd21; bad = bad | t != 3; end
            6'd25: begin fn = 6'd42; from = 4'd0; to = 4'd3; end
            6'd26: begin fn = 6'd42; from = 4'd3; to = 4'd0; end
            6'd27: begin fn = 6'd42; from = 4'd0; to = 4'd1; end
            6'd28: begin fn = 6'd42; from = 4'd1; to = 4'd0; end
            6'd29: begin fn = 6'd42; from = 4'd0; to = 4'd2; end
            6'd30: begin fn = 6'd42; from = 4'd2; to = 4'd0; end
            6'd31: begin fn = 6'd42; from = 4'd1; to = 4'd3; end
            6'd32: begin fn = 6'd42; from = 4'd3; to = 4'd1; end
            6'd33: begin
                kind = 2'd2;
                fn = mode == 0 ? 6'd0 : 6'd8 + 6'(mode);                     // add, max, min
                bad = bad | mode > 2;
            end
            6'd34: begin fn = 6'd42; to = mode; bad = bad | mode > 12; end
            default: begin operands = 2'd2; bad = bad | (!fetch & opcode > 13); end
        endcase
        if (fetch) kind = 2'd3;
    end

    logic [14:0] a, b, m, dst;
    logic [5:0] here, sa, sb, sm, sd;
    assign here = 6'(GAP_VXM) - now;                                         // a chained operand was committed here a cycle ago
    assign sd = hi[19:14];
    assign sa = fetch ? hi[15:10] : hi[13:8];
    assign sb = hi[7:2];
    assign sm = {hi[1:0], lo[31:28]};
    assign a = group(sa[5], sa[4:0], here + 6'(!fetch & lo[21]), fetch ? 3'd1 : bytes(from));
    assign b = group(sb[5], sb[4:0], here + 6'(lo[20]), operands < 2 ? 3'd0 : bytes(from));
    assign m = group(sm[5], sm[4:0], here + 6'(lo[19]), operands < 3 ? 3'd0 : bytes(from));
    assign dst = group(sd[5], sd[4:0], here - 6'(kind == 1 ? D_FUNC : D_VXM), fetch ? 3'd0 : bytes(to));
    assign out = {bad, kind, fn, from, to, queue, operands, a, b, m, dst, banks(a), banks(dst)};
endmodule

// The matrix and switch queues: 0 IWS, 1 ABC, 2 ACC, 4..7 Distribute, 8..10 Shift and Permute.
module decode_unit (
    input  logic [73:0] in,
    output logic [58:0] out
);
`include "tang.svh"
    logic [5:0] now, opcode;
    logic [3:0] queue;
    logic [31:0] hi, lo;
    assign {now, queue, hi, lo} = in;
    assign opcode = hi[27:22];
    logic bad;
    logic [2:0] kind;                                                        // 0 IWS, 1 ABC, 2 ACC, 3 fetch, 4 SXM, 5 LoadMap
    logic [14:0] src, dst;
    logic [9:0] param;
    logic [5:0] ss, sd, g_in, g_out;
    logic mxm;
    assign mxm = queue < 4;
    assign g_in = mxm ? 6'(GAP_MXM_IN) : queue < 8 ? 6'(GAP_DST) : 6'(GAP_TURN_IN);
    assign g_out = mxm ? 6'(GAP_ACC) : queue < 8 ? 6'(GAP_DST) : 6'(GAP_TURN_OUT);
    always_comb begin
        ss = hi[19:14];
        sd = hi[19:14];
        dst = '0;
        param = {hi[7:0], lo[31:30]};
        bad = 1'b0;
        if (hi[30:28] == 0) begin
            kind = 3'd3;
            bad = opcode != 4;
            ss = hi[15:10];
            src = group(ss[5], ss[4:0], g_in - now, 3'd1);
        end else if (mxm) begin
            kind = {1'b0, queue[1:0]};
            bad = hi[30:28] != 3 | opcode != 6'(queue) + 6'd1 | hi[21:20] != (queue == 2 ? 2'd3 : 2'd1)
                | (queue == 0 & !hi[13]) | (queue == 2 ? hi[11:8] != 0 : hi[12]);
            src = queue == 2 ? 15'd0 : group(ss[5], ss[4:0], g_in - now, 3'd2);
            if (queue == 2) dst = group(sd[5], sd[4:0], g_out - now - 6'(D_ACC), 3'd4);
            param = {8'd0, hi[13:12]};                                       // accumulate, accumulator
        end else begin
            kind = opcode == 5 ? 3'd5 : 3'd4;
            bad = hi[30:28] != 4 | (opcode > 2 & opcode != 5);
            ss = hi[13:8];
            src = group(ss[5], ss[4:0], g_in - now, 3'd1);
            if (opcode != 5) dst = group(sd[5], sd[4:0], g_out - now - 6'(opcode == 2 ? D_SXM : D_CROSS), 3'd1);
        end
    end
    assign out = {bad, kind, queue, src, dst, banks(src), banks(dst), opcode[2:0], param};
endmodule

// The host queues: 0, 1 and 4 send, 2, 3 and 5 receive.
module decode_link (
    input  logic [72:0] in,
    output logic [20:0] out
);
`include "tang.svh"
    logic [5:0] now;
    logic [2:0] queue;
    logic [31:0] hi, lo;
    assign {now, queue, hi, lo} = in;
    logic bad, rx;
    logic [14:0] g;
    assign rx = queue == 2 | queue == 3 | queue == 5;
    assign bad = hi[30:22] != (rx ? {3'd5, 6'd5} : {3'd5, 6'd6});
    assign g = group(hi[15], hi[14:10], rx ? 6'(GAP_RX) - now - 6'(D_C2C) : 6'(GAP_TX) - now, 3'd1);
    assign out = {bad, rx, g, banks(g)};
endmodule
