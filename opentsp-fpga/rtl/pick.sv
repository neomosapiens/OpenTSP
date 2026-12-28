// SPDX-License-Identifier: Apache-2.0
// The lowest set bit of v, in groups of four so that it takes few levels of logic, and the bit of d in its place.

module pick #(
    parameter int N = 16                                 // at most 16
) (
    input  logic [N-1:0] v,
    input  logic [N-1:0] d,
    output logic         any,
    output logic         more,                           // two or more bits are set
    output logic [3:0]   index,                          // valid if any
    output logic [N-1:0] first,
    output logic         y                               // any & d[index]
);
    logic [15:0] x, e;
    logic [3:0] some, two, sel, ahead;                   // per group; ahead: a lower group has a bit
    logic [3:0][1:0] low;
    logic [15:0] mine;
    assign x = 16'(v);
    assign e = 16'(d);
    for (genvar g = 0; g < 4; g++) begin : g_group
        logic [3:0] a, b;
        assign a = x[4*g+:4];
        assign b = e[4*g+:4];
        assign some[g] = |a;
        assign two[g] = (a[0] & a[1]) | (a[2] & a[3]) | ((a[0] | a[1]) & (a[2] | a[3]));
        assign low[g] = {!a[0] & !a[1], !a[0] & (a[1] | !a[2])};
        assign sel[g] = a[0] ? b[0] : a[1] ? b[1] : a[2] ? b[2] : a[3] & b[3];
        assign mine[4*g+:4] = a & {!(a[0] | a[1] | a[2]), !(a[0] | a[1]), !a[0], 1'b1} & {4{!ahead[g]}};
    end
    assign ahead = {some[0] | some[1] | some[2], some[0] | some[1], some[0], 1'b0};
    assign any = |some;
    assign more = |two | (some[0] & some[1]) | (some[2] & some[3]) | ((some[0] | some[1]) & (some[2] | some[3]));
    assign index = some[0] ? {2'd0, low[0]} : some[1] ? {2'd1, low[1]} : some[2] ? {2'd2, low[2]} : {2'd3, low[3]};
    assign y = some[0] ? sel[0] : some[1] ? sel[1] : some[2] ? sel[2] : sel[3];
    assign first = N'(mine);
endmodule
