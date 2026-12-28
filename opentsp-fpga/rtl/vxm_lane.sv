// SPDX-License-Identifier: Apache-2.0
// One lane of the vector unit: every per-lane operation of the base ISA except the transcendentals, for the thirteen base
// element types. One operation per clock, nine clocks of latency.
//
// Operands are zero-extended elements. fn: 0..13 binary and 14, 15, 16, 20 unary as the VXM opcodes; 32..37 compare
// (eq ne lt le gt ge); 40 mask (y != 0 ? x : 0); 41 select (m != 0 ? x : y); 42 convert from type t to type d.
// The result has type d for a conversion and type t otherwise.
//
// All float results take one path: the exact value (-1)^neg * mag * 2^e, with a sticky last bit where alignment dropped
// bits, is normalized and rounded once, to nearest even, into the destination format. Subnormals are kept.

module vxm_lane (
    input  logic        clk,
    input  logic [5:0]  fn,
    input  logic [3:0]  t, d,
    input  logic [31:0] x, y, m,
    output logic [31:0] r
);
    localparam logic [3:0] I8 = 0, F16 = 1, I32 = 2, F32 = 3, U8 = 4, I16 = 5, U16 = 6, U32 = 7, B8 = 8, B16 = 9, B32 = 10,
                           E4M3 = 11, E5M2 = 12;

    function automatic logic is_float(input logic [3:0] a); is_float = a == F16 || a == F32 || a == E4M3 || a == E5M2; endfunction
    function automatic logic is_bool(input logic [3:0] a); is_bool = a == B8 || a == B16 || a == B32; endfunction
    function automatic logic is_unsigned(input logic [3:0] a); is_unsigned = a == U8 || a == U16 || a == U32; endfunction
    function automatic logic [1:0] size(input logic [3:0] a);                             // 0, 1, 2: 8, 16, 32 bits
        case (a) I8, U8, B8, E4M3, E5M2: size = 0; F16, I16, U16, B16: size = 1; default: size = 2; endcase
    endfunction
    function automatic logic [31:0] ones(input logic [1:0] s);
        case (s) 0: ones = 32'hff; 1: ones = 32'hffff; default: ones = 32'hffff_ffff; endcase
    endfunction

    function automatic logic [31:0] highest(input logic [3:0] a);                         // of an integer type
        highest = is_unsigned(a) ? ones(size(a)) : ones(size(a)) >> 1;
    endfunction
    function automatic logic [31:0] lowest(input logic [3:0] a);
        lowest = is_unsigned(a) ? 0 : ones(size(a)) ^ (ones(size(a)) >> 1);
    endfunction
    function automatic logic [3:0] result(input logic [13:0] o);                          // the type of the result
        result = o[13:8] == 42 ? o[3:0] : o[7:4];
    endfunction

    // A float operand as sign, class and mag * 2^e with mag left-justified in 24 bits; e is kept with an offset of 149.
    typedef struct packed {logic neg, nan, inf, zero; logic [23:0] mag; logic [8:0] e;} num_t;
    function automatic logic [36:0] unpack(input logic [3:0] a, input logic [31:0] v);
        logic neg, top;
        logic [7:0] ex;
        logic [22:0] fr;
        logic [8:0] offset;
        case (a)
            F16:     begin neg = v[15]; ex = {3'b0, v[14:10]}; fr = {v[9:0], 13'b0}; top = &v[14:10]; offset = 9'd111; end
            E4M3:    begin neg = v[7]; ex = {4'b0, v[6:3]}; fr = {v[2:0], 20'b0}; top = &v[6:0]; offset = 9'd119; end
            E5M2:    begin neg = v[7]; ex = {3'b0, v[6:2]}; fr = {v[1:0], 21'b0}; top = &v[6:2]; offset = 9'd111; end
            default: begin neg = v[31]; ex = v[30:23]; fr = v[22:0]; top = &v[30:23]; offset = 9'd0 - 9'd1; end
        endcase
        // neg, nan, inf, zero, mag, e: the weight of the last bit of mag, + 149
        unpack = {neg, top && fr != 0, top && fr == 0, ex == 0 && fr == 0, ex != 0, fr, offset + (ex == 0 ? 9'd1 : {1'b0, ex})};
    endfunction

    // 1: decode.
    logic [7:1][13:0] op;                                                                  // fn, t, d
    num_t a1, b1;
    logic signed [32:0] ka1, kb1, ma1, mb1;                                               // comparison keys, multiplier operands
    logic [31:0] x1, y1;
    logic sel1, tx1, ty1;
    num_t ua, ub;
    logic signed [32:0] ix, iy;
    logic [31:0] mask0, sign0;

    function automatic logic signed [32:0] widen(input logic [3:0] a, input logic [31:0] v);
        case (a)
            I8:      widen = {{25{v[7]}}, v[7:0]};
            I16:     widen = {{17{v[15]}}, v[15:0]};
            I32:     widen = {v[31], v};
            default: widen = {1'b0, v};
        endcase
    endfunction

    always_comb begin
        ua = unpack(t, x);
        ub = unpack(t, y);
        ix = widen(t, x);
        iy = widen(t, y);
        mask0 = ones(size(t));
        sign0 = mask0 ^ (mask0 >> 1);
    end
    always_ff @(posedge clk) begin
        op[1] <= {fn, t, d};
        for (int i = 2; i <= 7; i++) op[i] <= op[i - 1];
        a1 <= ua;
        b1 <= ub;
        if (fn == 3) b1.neg <= ~ub.neg;
        x1 <= x;
        y1 <= y;
        tx1 <= |x;
        ty1 <= |y;
        sel1 <= fn == 40 ? |y : |m;
        ka1 <= is_float(t) ? {1'b0, x & ~sign0} : ix;
        kb1 <= fn == 42 ? 33'sd0 : is_float(t) ? {1'b0, y & ~sign0} : iy;
        ma1 <= is_float(t) ? {9'b0, ua.mag} : ix;
        mb1 <= is_float(t) ? {9'b0, ub.mag} : iy;
    end

    // 2: order the operands, exponent difference, partial products.
    num_t a2, b2, big2, small2;
    logic lt2, eq2, sel2, tx2, ty2;
    logic [8:0] d2;
    logic [31:0] x2, y2;
    logic signed [32:0] ia2, ib2;
    logic signed [62:0] p0_3, p1_3;                                                       // products, at stage 3
    mul27x36 low (.clk, .a({1'b0, mb1[25:0]}), .b({{3{ma1[32]}}, ma1}), .p(p0_3));
    mul27x36 high (.clk, .a({{20{mb1[32]}}, mb1[32:26]}), .b({{3{ma1[32]}}, ma1}), .p(p1_3));
    wire below = ka1 < kb1;
    always_ff @(posedge clk) begin
        a2 <= a1;
        b2 <= b1;
        big2 <= below ? b1 : a1;
        small2 <= below ? a1 : b1;
        d2 <= below ? b1.e - a1.e : a1.e - b1.e;
        lt2 <= below;
        eq2 <= ka1 == kb1;
        {sel2, tx2, ty2, x2, y2} <= {sel1, tx1, ty1, x1, y1};
        ia2 <= ka1;
        ib2 <= kb1;
    end

    // 3: align the smaller operand; integer sum; operations that only choose or change bits.
    logic [26:0] big3, small3;
    logic neg3, sub3, choose3;
    logic [8:0] e3, pe3;
    logic [31:0] pick3;
    logic signed [33:0] sum3;
    logic pneg3;
    logic special3;                                                                       // the result is known without arithmetic
    logic [31:0] value3;
    logic fnan3, finf3, finfneg3, fzero3, fzneg3;
    logic src_nan3, src_inf3, src_neg3;

    logic [26:0] shifted;
    logic lost, less, equal, truth, fcmp_nan;
    logic [31:0] mask2;
    logic [3:0] t2, d2t;
    logic [5:0] f2;
    logic negmin;
    always_comb begin
        {f2, t2, d2t} = op[2];
        mask2 = ones(size(t2));
        shifted = d2[8:5] != 0 ? 27'd0 : {small2.mag, 3'b0};
        lost = d2[8:5] != 0 && small2.mag != 0;
        for (int i = 4; i >= 0; i--)
            if (d2[i]) begin
                lost = lost || (shifted & ((27'd1 << (1 << i)) - 27'd1)) != 0;
                shifted = shifted >> (1 << i);
            end
        fcmp_nan = a2.nan || b2.nan;
        if (is_float(t2)) begin
            equal = eq2 && (a2.neg == b2.neg || a2.zero);
            less  = !equal && (a2.neg != b2.neg ? a2.neg : a2.neg ? !lt2 : lt2);
        end else begin
            equal = is_bool(t2) ? tx2 == ty2 : eq2;
            less  = lt2;
        end
        case (f2[2:0])
            0:       truth = equal;
            1:       truth = !equal;
            2:       truth = less;
            3:       truth = less || equal;
            4:       truth = !less && !equal;
            default: truth = !less;
        endcase
        if (is_float(t2) && fcmp_nan) truth = f2[2:0] == 1;
        // max prefers x when x > y, or on a tie unless x is negative; min mirrors it.
        negmin = f2 == 10;
        choose3 = equal ? a2.neg == negmin : less == negmin;
        if (is_float(t2) && a2.nan) choose3 = 0;
        else if (is_float(t2) && b2.nan) choose3 = 1;
    end

    function automatic logic [31:0] canon(input logic [3:0] a);
        case (a) F16: canon = 32'h7e00; E4M3: canon = 32'h7f; E5M2: canon = 32'h7e; default: canon = 32'h7fc0_0000; endcase
    endfunction
    function automatic logic [31:0] infinity(input logic [3:0] a, input logic n);
        case (a)
            F16:     infinity = {16'b0, n, 15'h7c00};
            E4M3:    infinity = {24'b0, n, 7'h7e};
            E5M2:    infinity = {24'b0, n, 7'h7c};
            default: infinity = {n, 31'h7f80_0000};
        endcase
    endfunction
    function automatic logic [31:0] signed_zero(input logic [3:0] a, input logic n);
        case (size(a)) 0: signed_zero = {24'b0, n, 7'b0}; 1: signed_zero = {16'b0, n, 15'b0}; default: signed_zero = {n, 31'b0}; endcase
    endfunction

    always_ff @(posedge clk) begin
        big3 <= {big2.mag, 3'b0};
        small3 <= {shifted[26:1], shifted[0] | lost};
        neg3 <= big2.neg;
        sub3 <= big2.neg != small2.neg;
        e3 <= big2.e;
        pe3 <= a2.e + b2.e;
        pneg3 <= a2.neg != b2.neg;
        case (f2)
            3, 4, 5: sum3 <= ia2 - ib2;
            15:      sum3 <= -ia2;
            16:      sum3 <= ia2[32] ? -ia2 : ia2;
            20:      sum3 <= ia2[32] ? 34'sd0 : ia2;
            42:      sum3 <= ia2;
            default: sum3 <= ia2 + ib2;
        endcase
        {src_nan3, src_inf3, src_neg3} <= {a2.nan, a2.inf, a2.neg};
        // Results without arithmetic.
        special3 <= 1;
        value3 <= 0;
        if (f2 >= 32 && f2 < 40) value3 <= truth ? mask2 : 0;
        else if (f2 == 40) value3 <= sel2 ? x2 : 0;
        else if (f2 == 41) value3 <= sel2 ? x2 : y2;
        else if (f2 == 42 && is_bool(d2t)) value3 <= (is_float(t2) ? !a2.zero : tx2) ? ones(size(d2t)) : 0;
        else if (f2 == 42 && is_bool(t2) && !is_float(d2t)) value3 <= {31'b0, tx2};
        else if (is_bool(t2) && f2 != 42)
            case (f2)
                11:      value3 <= tx2 && ty2 ? mask2 : 0;
                12:      value3 <= tx2 || ty2 ? mask2 : 0;
                13:      value3 <= tx2 != ty2 ? mask2 : 0;
                14:      value3 <= tx2 ? 0 : mask2;
                default: value3 <= 0;
            endcase
        else if (f2 == 9 || f2 == 10) value3 <= is_float(t2) && a2.nan && b2.nan ? canon(t2) : choose3 ? x2 : y2;
        else if (is_float(t2))
            case (f2)
                15:      value3 <= a2.nan ? canon(t2) : x2 ^ (mask2 ^ (mask2 >> 1));
                16:      value3 <= a2.nan ? canon(t2) : x2 & (mask2 >> 1);
                20:      value3 <= a2.nan ? canon(t2) : a2.neg ? 0 : x2;
                0, 3, 6, 42: special3 <= 0;
                default: value3 <= 0;
            endcase
        else
            case (f2)
                11:      value3 <= x2 & y2;
                12:      value3 <= x2 | y2;
                13:      value3 <= x2 ^ y2;
                14:      value3 <= ~x2 & mask2;
                0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 20, 42: special3 <= 0;
                default: value3 <= 0;
            endcase
        // Float results that are a NaN, an infinity or a zero by their operands.
        fnan3 <= a2.nan || (f2 != 42 && b2.nan) || (f2 == 6 ? (a2.inf && b2.zero) || (a2.zero && b2.inf)
                                                            : f2 != 42 && a2.inf && b2.inf && a2.neg != b2.neg);
        finf3 <= a2.inf || (f2 != 42 && b2.inf);
        finfneg3 <= f2 == 42 ? a2.neg : f2 == 6 ? a2.neg != b2.neg : a2.inf ? a2.neg : b2.neg;
        fzneg3 <= f2 == 42 ? a2.neg : f2 == 6 ? a2.neg != b2.neg : a2.neg && b2.neg && a2.zero && b2.zero;
        if (f2 == 42 && !is_float(t2)) {fnan3, finf3, fzneg3} <= 0;
        if (f2 == 42 && is_bool(t2)) sum3 <= {33'b0, tx2};
    end

    // 4: add, or complete the product; integer results.
    logic [47:0] mag4;
    logic signed [10:0] e4;                                                               // weight of the last bit of mag4, plus 149
    logic neg4;
    logic signed [65:0] int4;
    logic [5:0] f3;
    logic [3:0] t3;
    logic [27:0] total;
    logic signed [65:0] product;
    logic keep4, nan4, inf4, infneg4, zneg4, src_nan4, src_inf4, src_neg4;
    logic [31:0] value4;
    always_comb begin
        f3 = op[3][13:8];
        t3 = op[3][7:4];
        total = sub3 ? {1'b0, big3} - {1'b0, small3} : {1'b0, big3} + {1'b0, small3};
        product = 66'(p0_3) + (66'(p1_3) <<< 26);
    end
    always_ff @(posedge clk) begin
        int4 <= f3 >= 6 && f3 <= 8 ? product : 66'(sum3);
        if (f3 == 6) begin
            mag4 <= product[47:0];
            e4 <= $signed({2'b0, pe3}) - 11'sd149;
            neg4 <= pneg3;
        end else if (f3 == 42 && !is_float(t3)) begin
            mag4 <= 48'(sum3[33] ? -sum3 : sum3);
            e4 <= 11'sd149;
            neg4 <= sum3[33];
        end else if (f3 == 42) begin
            mag4 <= {24'b0, big3[26:3]};
            e4 <= $signed({2'b0, e3});
            neg4 <= src_neg3;
        end else begin
            mag4 <= {20'b0, total};
            e4 <= $signed({2'b0, e3}) - 11'sd3;
            neg4 <= neg3 && total != 0;
        end
        {keep4, value4, nan4, inf4, infneg4, zneg4} <= {special3, value3, fnan3, finf3, finfneg3, fzneg3};
        {src_nan4, src_inf4, src_neg4} <= {src_nan3, src_inf3, src_neg3};
    end

    // 5: leading zeros; clamp the integers.
    logic [47:0] mag5;
    logic [5:0] lz5;
    logic signed [10:0] over5, denormal5;                                                 // exponent terms of stage 6
    logic signed [10:0] emin4, bits4;
    logic neg5, keep5, nan5, inf5, infneg5, zneg5, src_nan5, src_inf5, src_neg5, zero5;
    logic [31:0] value5, int5;
    logic [3:0] rt3;
    logic clamp4;                                                                         // an integer result that saturates
    logic over, under;
    logic [31:0] hi4, lo4, m4;
    always_comb begin
        under = int4[65] && (lo4 == 0 || !(&(int4[64:0] | {33'b0, hi4})));
        over = !int4[65] && |(int4[64:0] & ~{33'b0, hi4});
    end
    // What depends only on the operation is decoded a stage before its use.
    // The smallest normal exponent + 149, and the fraction bits; for an integer result the unit has exponent 0.
    assign rt3 = result(op[3]);
    always_ff @(posedge clk) begin
        case (rt3)
            F16:     begin emin4 <= 11'sd135; bits4 <= 11'sd10; end
            E4M3:    begin emin4 <= 11'sd143; bits4 <= 11'sd3; end
            E5M2:    begin emin4 <= 11'sd135; bits4 <= 11'sd2; end
            F32:     begin emin4 <= 11'sd23; bits4 <= 11'sd23; end
            default: begin emin4 <= 11'sd149; bits4 <= 11'sd0; end
        endcase
        m4 <= ones(size(rt3));
        hi4 <= highest(rt3);
        lo4 <= lowest(rt3);
        clamp4 <= op[3][13:8] == 1 || op[3][13:8] == 4 || op[3][13:8] == 7 || op[3][13:8] == 42;
    end
    // The first digit of four bits that is not zero, and the first bit in it; all digits at once, because a search by halves is
    // one long path. 48 if there is none.
    function automatic logic [5:0] leading_zeros(input logic [47:0] v);
        logic [15:0][3:0] digit;                                                          // the last one has the leading bits
        logic [15:0][1:0] bit_in;
        logic [3:0][1:0] digit_in, bit_of;
        logic [15:0] none;
        logic [1:0] group, place;
        digit = {v, 16'hffff};
        for (int k = 0; k < 16; k++) begin
            none[k] = digit[k] == 0;
            bit_in[k] = digit[k][3] ? 2'd0 : digit[k][2] ? 2'd1 : digit[k][1] ? 2'd2 : 2'd3;
        end
        for (int g = 0; g < 4; g++) begin
            digit_in[g] = !none[4*g+3] ? 2'd0 : !none[4*g+2] ? 2'd1 : !none[4*g+1] ? 2'd2 : 2'd3;
            bit_of[g] = bit_in[{2'(g), ~digit_in[g]}];
        end
        group = !(&none[15:12]) ? 2'd0 : !(&none[11:8]) ? 2'd1 : !(&none[7:4]) ? 2'd2 : 2'd3;
        place = ~group;                                                                   // an index of its own: tools differ on the width of `[~group]`
        leading_zeros = {group, digit_in[place], bit_of[place]};
    endfunction
    always_ff @(posedge clk) begin
        mag5 <= mag4;
        lz5 <= leading_zeros(mag4);
        zero5 <= mag4 == 0;
        over5 <= e4 + (11'sd47 - emin4);                                                  // exponent of bit 47 over the smallest normal
        denormal5 <= (emin4 - bits4 + 11'sd34) - e4;                                      // distance if the unit is that of a subnormal
        int5 <= int4[31:0] & m4;
        if (clamp4) begin
            if (over) int5 <= hi4;
            if (under) int5 <= lo4;
        end
        {neg5, keep5, value5, nan5, inf5, infneg5, zneg5} <= {neg4, keep4, value4, nan4, inf4, infneg4, zneg4};
        {src_nan5, src_inf5, src_neg5} <= {src_nan4, src_inf4, src_neg4};
    end

    // 6: the distance to shift, so that the last kept bit lands on bit 2.
    logic [47:0] mag6;
    logic [6:0] shift6;
    logic neg6, known6;                                                                   // known: value6 is the final result
    logic [31:0] value6, base6;
    logic fromfloat6, huge6, zero6;                                                       // fromfloat: float to integer, round to units
    logic [3:0] rt5;
    logic [4:0] mbits5;
    logic signed [10:0] over_min, distance5, span5;
    logic toint5, convert5;                                                               // convert: from a float
    always_ff @(posedge clk) begin
        rt5 <= result(op[4]);
        toint5 <= !is_float(result(op[4]));
        convert5 <= op[4][13:8] == 42 && is_float(op[4][7:4]);
        case (result(op[4]))
            F16:     begin mbits5 <= 10; span5 <= 11'sd29; end
            E4M3:    begin mbits5 <= 3; span5 <= 11'sd14; end
            E5M2:    begin mbits5 <= 2; span5 <= 11'sd29; end
            F32:     begin mbits5 <= 23; span5 <= 11'sd253; end
            default: begin mbits5 <= 0; span5 <= 11'sd33; end
        endcase
    end
    always_comb begin
        over_min = over5 - $signed({5'b0, lz5});                                          // exponent of the leading bit, likewise
        distance5 = toint5 || over_min < 0 ? denormal5 : $signed({4'b0, 7'd81 - {2'b0, mbits5} - {1'b0, lz5}});
    end
    always_ff @(posedge clk) begin
        mag6 <= mag5;
        shift6 <= distance5 > 127 ? 7'd127 : distance5[6:0];                              // never negative unless the result is huge
        base6 <= toint5 ? 0 : (over_min < 0 ? 32'd0 : 32'(over_min)) << mbits5;
        fromfloat6 <= toint5;
        neg6 <= src_inf5 && toint5 ? src_neg5 : neg5;
        zero6 <= zero5 || src_nan5;
        huge6 <= toint5 ? src_inf5 || (!zero5 && !src_nan5 && over_min > span5) : over_min > span5;
        known6 <= keep5 || (toint5 ? !convert5 : nan5 || inf5 || zero5);
        value6 <= keep5 ? value5 : toint5 ? int5 : nan5 ? canon(rt5) : inf5 ? infinity(rt5, infneg5) : signed_zero(rt5, zneg5);
    end

    // 7: shift so that the last kept bit is bit 2: 1 is the half, 0 the sticky.
    logic [35:0] q7;
    logic neg7, known7, fromfloat7, huge7;
    logic [31:0] value7, base7;
    logic [83:0] wide;
    logic gone;
    always_comb begin
        wide = {mag6, 36'b0};
        gone = 0;
        for (int i = 6; i >= 0; i--)
            if (shift6[i]) begin
                gone = gone || (wide & ((84'd1 << (1 << i)) - 84'd1)) != 0;
                wide = wide >> (1 << i);
            end
    end
    always_ff @(posedge clk) begin
        q7 <= fromfloat6 && zero6 ? 36'b0 : {wide[35:1], wide[0] | gone};
        {neg7, known7, fromfloat7, value7, huge7, base7} <= {neg6, known6, fromfloat6, value6, huge6, base6};
    end

    // 8: round.
    logic [33:0] whole8;
    logic neg8, known8, fromfloat8, huge8;
    logic [31:0] value8;
    always_ff @(posedge clk) begin
        whole8 <= q7[35:2] + (fromfloat7 ? 34'b0 : {2'b0, base7}) + 34'(q7[1] & (q7[0] | q7[2]));
        {neg8, known8, fromfloat8, huge8, value8} <= {neg7, known7, fromfloat7, huge7, value7};
    end

    // 9: overflow and packing.
    logic [31:0] inf8, zero8, m8, hi8, lo8, magnitude;                                    // zero: with the sign of the result
    always_ff @(posedge clk) begin
        inf8 <= infinity(result(op[7]), 1'b0);
        zero8 <= signed_zero(result(op[7]), neg7);
        m8 <= ones(size(result(op[7])));
        hi8 <= highest(result(op[7]));
        lo8 <= lowest(result(op[7]));
    end
    always_comb begin
        magnitude = huge8 || whole8[31:0] > inf8 ? inf8 : whole8[31:0];
    end
    always_ff @(posedge clk) begin
        if (known8) r <= value8;
        else if (fromfloat8) begin
            if (neg8) r <= huge8 || whole8 > {2'b0, lo8} ? lo8 : -whole8[31:0] & m8;
            else r <= huge8 || whole8 > {2'b0, hi8} ? hi8 : whole8[31:0];
        end else r <= magnitude | zero8;
    end
endmodule
