// SPDX-License-Identifier: Apache-2.0
// Constants, types and functions of the core, included in the body of its modules. tests/test_rtl.py compares the profile's values
// with config/tang138k.json.
/* verilator lint_off UNUSEDPARAM */

// cycles from the dispatch of an instruction to the commit of its result
localparam int D_MEM = 10, D_VXM = 24, D_FUNC = 60, D_SXM = 16, D_CROSS = 12, D_C2C = 2, D_ABC = 24, D_ACC = 46, D_FETCH = 28;

localparam int D_IW = 14, FETCH_BYTES = 16, MAP_READY = 12;

// stream register gaps, counted downstream on each row
localparam int GAP_VXM = 21, GAP_MXM_IN = 43, GAP_ACC = 2, GAP_DST = 39, GAP_TURN_IN = 40, GAP_TURN_OUT = 4, GAP_TX = 38, GAP_RX = 5;
localparam int GAP_MEM_UP = 18, GAP_MEM_DOWN = 24;

localparam int T = 20;                               // bits of a cycle number within a stage

// What a queue generator says about its next entry.
localparam logic [1:0] WAIT = 0, EVENT = 1, END = 2;

// A group of 1, 2 or 4 consecutive streams on one diagonal. A value keeps its diagonal d = gap - cycle while it flows.
// The queue generators still encode the low bits as (stream + d) mod 4.
// {row (1: W), first stream, d, number of streams (0 for none)}
localparam int GROUP = 15;
function automatic logic [14:0] group(input logic row, input logic [4:0] s, input logic [5:0] d, input logic [2:0] n);
    group = {row, s, d, n};
endfunction

// Which banks a group touches, and the word in bank b: stream s + k with k = b - s - d.
function automatic logic [3:0] banks(input logic [14:0] g);
    logic [1:0] first;
    first = g[10:9] + g[4:3];
    case (g[2:0])
        3'd0: banks = 4'b0000;
        3'd1: banks = 4'b0001 << first;
        3'd2: banks = first == 3 ? 4'b1001 : 4'b0011 << first;
        default: banks = 4'b1111;
    endcase
endfunction
function automatic logic [9:0] word(input logic [1:0] b, input logic [14:0] g);
    logic [1:0] k;
    k = b - g[10:9] - g[4:3];
    word = {g[14], g[13:9] + {3'b0, k}, g[8:5]};
endfunction

// Result classes in the commit calendar. None shares a slot with another
// producer class. Ordinary and function VXM results share a station and date.
localparam logic [2:0] SR_MEM = 0, SR_RX = 1, SR_LANE = 2, SR_FUNC = 3, SR_ACC = 4, SR_DST = 5, SR_TURN = 6, SR_FILL = 7;
