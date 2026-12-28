// SPDX-License-Identifier: Apache-2.0
// The tang138k OpenTSP core: 24 SRAM slices, the vector, matrix and switch units, the stream registers, and the host FIFOs.
//
// Seven independent hardware generators sort local queue events. The front end
// issues into one 32-byte operand port, one result port and a separate commit
// pipeline. No consumer can see results that are due in a later logical cycle.
// All generators and execution units observe the same advance pulse.

module tang_core (
    input  logic         clk,
    input  logic         reset,
    input  logic         load_valid,
    input  logic [7:0]   load_queue,
    input  logic [31:0]  load_unit,
    output logic         load_ready,
    input  logic         start,
    output logic         done,
    output logic [7:0]   error,                          // sticky: instruction not supported, one bit per generator
    // host to chip: valid and ready
    input  logic         in_valid,
    input  logic [255:0] in_data,
    output logic         in_ready,
    output logic         in_taken,                       // a vector left the ingress FIFO
    // chip to host
    output logic         out_valid,
    output logic [255:0] out_data,
    input  logic         out_ready,
    output logic         cycle_end                       // an architectural cycle ends, for counters
);
`include "tang.svh"
    logic running;
    logic restart;
    logic egress_room;
    always_ff @(posedge clk) restart <= start & !reset;

    // -- queue generators ---------------------------------------------------------------------------------------------------------
    logic [6:0] head_ok, head_done, head_take, gen_error;
    logic advance;
    logic text_valid, text_end;
    logic text_unit_queues;                                                  // the fetched text is for the matrix or switch queues
    logic [3:0] text_queue;
    logic [31:0] text_unit;

    logic [3:0] load_mem;
    logic load_v, load_u, load_c;
    logic [2:0] load_slice, load_link;
    logic [3:0] load_unit_queue;
    logic [6:0] ready;
    always_comb begin
        for (int g = 0; g < 4; g++) load_mem[g] = load_valid & load_queue < 88 & load_queue[1:0] == 2'(g);
        load_slice = load_queue >= 44 ? 3'(load_queue[5:2] - 4'd8) : load_queue[4:2];
        load_v = load_valid & load_queue >= 88 & load_queue < 104;
        load_u = load_valid & load_queue >= 104 & load_queue < 126;
        load_c = load_valid & load_queue >= 126;
        case (load_queue)                                                    // 104..106, 116..119, 122..124
            8'd104: load_unit_queue = 4'd0;
            8'd105: load_unit_queue = 4'd1;
            8'd106: load_unit_queue = 4'd2;
            8'd122: load_unit_queue = 4'd8;
            8'd123: load_unit_queue = 4'd9;
            8'd124: load_unit_queue = 4'd10;
            default: load_unit_queue = {2'b01, load_queue[1:0]};
        endcase
        case (load_queue)
            8'd126: load_link = 3'd0;
            8'd127: load_link = 3'd1;
            8'd128: load_link = 3'd2;
            8'd129: load_link = 3'd3;
            8'd140: load_link = 3'd4;
            default: load_link = 3'd5;
        endcase
        load_ready = &ready & !start & !restart & !running & !reset;
    end

    localparam logic [1:0] LANES = 0, FUNC = 1, REDUCE = 2, FETCH = 3;       // kinds of the vector unit's events
    localparam logic [2:0] U_IWS = 0, U_ABC = 1, U_ACC = 2, U_FETCH = 3, U_SXM = 4, U_MAP = 5;
    logic [3:0] m_due, m_reads, m_writes;
    logic v_due, u_due, c_due;
    logic [3:0][28:0] m_event;
    for (genvar g = 0; g < 4; g++) begin : g_mem_queues
        logic v, r;
        logic [1:0] k;
        logic [3:0] w;
        logic [23:0] d;
        logic [4:0] cfg;
        mem_queues u_queues (.clk, .reset, .restart, .load_valid(load_mem[g] & load_ready), .load_queue(load_slice), .load_unit,
                             .load_ready(ready[g]), .out_valid(v), .out_kind(k), .out_wait(w), .out_data(d), .out_config(cfg), .out_ready(r),
                             .error(gen_error[g]));
        // Classify each memory head before it reaches arbitration.
        logic [28:0] next_data;
        logic [1:0] ready_kind;
        assign m_due[g] = |ready_kind;
        assign {m_writes[g],m_reads[g]} = ready_kind;
        event_head #(.W(29), .C(2)) u_head (.clk, .restart(restart | reset), .in_valid(v), .in_kind(k), .in_wait(w), .in_data({cfg,d}), .in_ready(r),
                                   .due(ready_kind), .data(m_event[g]), .n_data(next_data),
                                   .h_class({m_event[g][23], !m_event[g][23]}), .n_class({next_data[23], !next_data[23]}),
                                   .open_t(2'b11), .open_n(2'b11), .take(head_take[g]), .ok(head_ok[g]), .done(head_done[g]),
                                     .advance);
    end

    logic [90:0] v_event;
    logic [58:0] u_event;
    logic [20:0] c_event;
    if (1) begin : g_vxm_queues
        logic v, r, v1;
        logic [1:0] k, k1;
        logic [3:0] w, w1;
        logic [73:0] d;
        logic [90:0] e, e1;
        unit_queues #(.NQ(16)) u_queues (.clk, .reset, .restart, .load_valid(load_v & load_ready), .load_queue(load_queue[3:0] ^ 4'd8), .load_unit,
                                         .load_ready(ready[4]), .text_valid(text_valid & !text_unit_queues), .text_queue, .text_unit,
                                         .text_end(text_end & !text_unit_queues), .out_valid(v), .out_kind(k), .out_wait(w),
                                         .out_data(d), .out_ready(r), .error(gen_error[4]));
        decode_vxm u_decode (.in(d), .out(e));
        always_ff @(posedge clk) begin
            v1 <= v & !restart & !reset;
            {k1, w1, e1} <= {k, w, e};
        end
        event_head #(.W(91), .C(1)) u_head (.clk, .restart(restart | reset), .in_valid(v1), .in_kind(k1), .in_wait(w1), .in_data(e1), .in_ready(r),
                                   .due(v_due), .data(v_event), .n_data(), .h_class(1'b1), .n_class(1'b1),
                                   .open_t(1'b1), .open_n(1'b1), .take(head_take[4]), .ok(head_ok[4]), .done(head_done[4]), .advance);
    end
    if (1) begin : g_unit_queues
        logic v, r, v1;
        logic [1:0] k, k1;
        logic [3:0] w, w1;
        logic [73:0] d;
        logic [58:0] e, e1;
        unit_queues #(.NQ(11)) u_queues (.clk, .reset, .restart, .load_valid(load_u & load_ready), .load_queue(load_unit_queue), .load_unit,
                                         .load_ready(ready[5]), .text_valid(text_valid & text_unit_queues), .text_queue, .text_unit,
                                         .text_end(text_end & text_unit_queues), .out_valid(v), .out_kind(k), .out_wait(w),
                                         .out_data(d), .out_ready(r), .error(gen_error[5]));
        decode_unit u_decode (.in(d), .out(e));
        always_ff @(posedge clk) begin
            v1 <= v & !restart & !reset;
            {k1, w1, e1} <= {k, w, e};
        end
        event_head #(.W(59), .C(1)) u_head (.clk, .restart(restart | reset), .in_valid(v1), .in_kind(k1), .in_wait(w1), .in_data(e1), .in_ready(r),
                                   .due(u_due), .data(u_event), .n_data(), .h_class(1'b1), .n_class(1'b1),
                                   .open_t(1'b1), .open_n(1'b1), .take(head_take[5]), .ok(head_ok[5]), .done(head_done[5]), .advance);
    end
    if (1) begin : g_link_queues
        logic v, r, v1;
        logic [1:0] k, k1;
        logic [3:0] w, w1;
        logic [72:0] d;
        logic [20:0] e, e1;
        unit_queues #(.NQ(6)) u_queues (.clk, .reset, .restart, .load_valid(load_c & load_ready), .load_queue(load_link), .load_unit,
                                        .load_ready(ready[6]), .text_valid(1'b0), .text_queue(3'd0), .text_unit(32'd0), .text_end(1'b0),
                                        .out_valid(v), .out_kind(k), .out_wait(w), .out_data(d), .out_ready(r), .error(gen_error[6]));
        decode_link u_decode (.in(d), .out(e));
        always_ff @(posedge clk) begin
            v1 <= v & !restart & !reset;
            {k1, w1, e1} <= {k, w, e};
        end
        event_head #(.W(21), .C(1)) u_head (.clk, .restart(restart | reset), .in_valid(v1), .in_kind(k1), .in_wait(w1), .in_data(e1), .in_ready(r),
                                   .due(c_due), .data(c_event), .n_data(), .h_class(1'b1), .n_class(1'b1),
                                   .open_t(1'b1), .open_n(1'b1), .take(head_take[6]), .ok(head_ok[6]), .done(head_done[6]), .advance);
    end

    // -- the events, by field ------------------------------------------------------------------------------------------------------
    logic v_bad, u_bad, c_bad, c_rx;
    logic [1:0] v_kind, v_operands;
    logic [5:0] v_fn;
    logic [3:0] v_t, v_d, v_queue, va_banks, vd_banks;
    logic [14:0] va, vb, vm, vd;
    assign {v_bad, v_kind, v_fn, v_t, v_d, v_queue, v_operands, va, vb, vm, vd, va_banks, vd_banks} = v_event;
    logic [2:0] u_kind, u_op;
    logic [3:0] u_queue, us_banks, ud_banks;
    logic [14:0] us, ud;
    logic [9:0] u_param;
    assign {u_bad, u_kind, u_queue, us, ud, us_banks, ud_banks, u_op, u_param} = u_event;
    logic [14:0] cg;
    logic [3:0] cg_banks;
    assign {c_bad, c_rx, cg, cg_banks} = c_event;

    // Stream operands live on architectural diagonals. A queue encodes the stream and
    // diagonal; the two low bits of a MEM diagonal are recovered from its bank code.
    function automatic logic [11:0] plane_of(input logic [14:0] g, input logic [3:0] n);
        plane_of = {g[14], g[13:9] + 5'(n), g[8:3]};
    endfunction
    logic [1:0] mg;
    logic [28:0] me;
    logic [11:0] m_key;
    logic [12:0] slice_addr;
    // Pick at most one SRAM read and one stream operand for a store.
    // The two queues differ in generator id, hence cannot alias.
    logic [1:0] wg;
    logic [28:0] wm;
    assign mg = m_reads[0] ? 0 : m_reads[1] ? 1 : m_reads[2] ? 2 : 3;
    assign wg = m_writes[0] ? 0 : m_writes[1] ? 1 : m_writes[2] ? 2 : 3;
    assign wm = m_event[wg];
    assign me = m_event[mg];
    assign m_key = {me[9:0], me[11:10] - me[5:4]};
    assign slice_addr = {mg,me[22:12]};

    // Operand pipeline. Store returns after four clocks, with the same tag.
    localparam logic [3:0] NONE = 0, STORE = 1, SEND = 2, V_IN = 3, X_IN = 4, WEIGHT = 6,
                           VECTOR = 7, FIRST = 8, SECOND = 9;
    logic [3:0] request, rsp;
    logic [12:0] tag, rsp_tag;
    logic [11:0] address, dest;
    logic [255:0] q, result, q_adjacent;
    logic rx_alongside;
    logic push, room, retiring, overflow, close_cycle, no_more_reads, store_hazard;
    logic [2:0] source;
    logic [3:0] live;
    logic clear, active;
    assign clear = reset | restart;
    assign active = running & !clear;
    always_ff @(posedge clk) live <= clear ? '0 : {live[2:0], request != NONE};
    logic [3:0] response;
    delay #(.W(17), .N(4)) u_response (.clk, .d({request,tag}), .q({response,rsp_tag}));
    assign rsp = live[3] ? response : NONE;
    tang_store #(.DEFER_ACC(1)) u_store (.clk, .reset(clear), .advance(cycle_end), .sample(request != NONE), .address, .q, .q_adjacent, .put(rsp == STORE),
                        .put_address(rsp_tag), .put_data(q), .rx_alongside, .rx_dest(plane_of(cg,0)), .push, .source, .dest, .get_address(slice_addr), .result,
                        .room, .release_ok({!(|m_writes) && &head_ok[3:0],1'b1}), .close_cycle(no_more_reads), .retiring, .overflow);

    // Each operand plane is read exactly once. The VXM queue head stays stable
    // through execution. All four planes are individual calendar reservations.
    logic v_clear, v_start, v_done;
    logic [3:0][255:0] v_result;
    logic [1:0] operand, plane;
    logic [14:0] v_source;
    assign v_source = operand == 0 ? va : operand == 1 ? vb : vm;
    tang_vxm u_vxm (.clk, .reset(clear), .clear(v_clear), .feed(rsp == V_IN), .plane(rsp_tag[3:0]), .data(q),
                    .start(v_start), .kind(v_kind), .fn(v_fn), .t(v_t), .d(v_d), .result(v_result), .done(v_done));

    // The switch input stays stable through all four beats.
    logic [255:0] sx, switched;
    logic [3:0] sx_count;
    tang_sxm u_sxm (.clk, .reset(clear), .start(rsp == X_IN), .op(u_op), .param(u_param), .x(sx), .r(switched));
    always_ff @(posedge clk) begin
        if (rsp == X_IN) sx <= q;
        sx_count <= rsp == X_IN ? 4'd10 : sx_count == 0 ? 0 : sx_count - 4'd1;
        if (clear) sx_count <= 0;
    end

    // One request samples both byte planes. One extra register keeps
    // the original five-clock alignment with matrix row and buffer tags.
    logic iw_push, iw_room, iw_pending, iw_take, abc_push, abc_room, acc_ready, acc_push, acc_valid, mxm_idle;
    // A stream install consumes exactly eight adjacent-plane samples.
    // Drop the issue lock on the eighth, while its tag is still in flight.
    logic [2:0] installed;
    always_ff @(posedge clk) begin
        if (iw_take) installed <= installed + 3'd1;
        if (clear || iw_push) installed <= 0;
    end
    logic [14:0] iw_read;
    logic [511:0] pair;
    logic w_valid, x_valid;
    logic [4:0] acc_lane;
    logic [31:0] acc_value;
    logic [3:0][255:0] acc_result;
    // Reserve the four planes now. Only one ACC can be in flight. Its
    // 32 lanes complete at clocks 13..44. Date D_ACC may not be entered
    // before the data have reached the pending RAM.
    logic acc_busy, acc_returning;
    logic [1:0] acc_plane;
    logic [14:0] acc_dest;
    logic [5:0] acc_age;
    always_ff @(posedge clk) begin
        if (cycle_end && acc_busy) acc_age <= acc_age + 6'd1;
        if (acc_push) begin
            acc_busy <= 1;
            acc_age <= 0;
            acc_dest <= ud;
        end
        if (acc_busy && acc_valid && acc_lane == 31) begin
            acc_returning <= 1;
            acc_plane <= 0;
        end
        if (push && source == SR_FILL) begin
            acc_plane <= acc_plane + 2'd1;
            if (acc_plane == 3) begin
                acc_returning <= 0;
                acc_busy <= 0;
            end
        end
        if (clear) begin
            acc_busy <= 0;
            acc_returning <= 0;
        end
    end
    always_ff @(posedge clk) begin
        pair <= {q_adjacent, q};
        w_valid <= rsp == WEIGHT && !clear;
        x_valid <= rsp == VECTOR && !clear;
        if (acc_valid)
            for (int k = 0; k < 4; k++) acc_result[k][8*acc_lane+:8] <= acc_value[8*k+:8];
    end
    tang_mxm u_mxm (.clk, .reset(clear), .advance(cycle_end), .iw_push, .iw_group(us), .iw_room, .iw_overdue(), .iw_pending,
                    .iw_read, .iw_take, .abc_push, .abc_open_t(), .abc_open_n(abc_room), .w_valid, .x_valid, .pair, .acc_ready, .acc_push, .acc_add(u_param[1]),
                    .acc_index(u_param[0]), .acc_valid, .acc_lane, .acc_value, .idle(mxm_idle));

    // The ingress memory's two output registers are an elastic FIFO.
    // in_level includes both registers, unread excludes them. The block
    // memory never fetches the word being written on the same edge.
    logic [8:0] in_wp, in_rp;
    logic [9:0] in_level, unread;
    logic in_put, rx_go, shift_in, fetch_in;
    logic [1:0] front;
    logic [255:0] in2;
    assign in_ready = !in_level[9];
    assign in_put = in_valid & in_ready;
    assign in_taken = rx_go;
    assign shift_in = !front[1] || rx_go;
    assign fetch_in = shift_in && unread != 0;
    ram_sdp #(.W(256), .A(9)) u_ingress (.clk, .read_enable(shift_in), .we(in_put),
                                        .wa(in_wp), .d(in_data), .ra(in_rp), .q(in2));
    always_ff @(posedge clk) begin
        if (in_put) in_wp <= in_wp + 9'd1;
        if (fetch_in) in_rp <= in_rp + 9'd1;
        if (shift_in) front <= {front[0],unread != 0};
        unread <= unread + 10'(in_put) - 10'(fetch_in);
        in_level <= in_level + 10'(in_put) - 10'(rx_go);
        if (reset) begin
            in_wp <= '0;
            in_rp <= '0;
            in_level <= '0;
            unread <= '0;
            front <= '0;
        end
    end
`ifdef TANG_CHECK
    logic [255:0] ingress_reference [512];
    logic [8:0] logical_read;
    always_ff @(posedge clk) begin
        if (reset) logical_read <= 0;
        else begin
            if (in_put) ingress_reference[in_wp] <= in_data;
            if (unread + 10'(front[0]) + 10'(front[1]) != in_level || in_level > 512)
                $fatal(1, "bad ingress occupancy");
            if (fetch_in && in_put && in_wp == in_rp) $fatal(1, "ingress collision");
            if (rx_go) begin
                if (!front[1] || in2 !== ingress_reference[logical_read]) $fatal(1, "ingress mismatch");
                logical_read <= logical_read + 9'd1;
            end
        end
    end
`endif

    (* syn_ramstyle = "block_ram" *) logic [255:0] egress[512];
    logic [8:0] out_wp, out_rp, out_have;
    logic [9:0] egress_used;
    logic out_pop, out_read, out_coming;
    logic [255:0] out_ram;
    assign out_pop = out_valid & out_ready;
    assign out_read = out_have != 0 & !out_coming & (!out_valid | out_pop);
    always_ff @(posedge clk) begin
        egress_room <= egress_used < 10'd500;
        if (rsp == SEND) begin
            egress[out_wp] <= q;
            out_wp <= out_wp + 9'd1;
        end
        egress_used <= egress_used + 10'(request == SEND) - 10'(out_pop);
        out_have <= out_have + 9'(rsp == SEND) - 9'(out_read);
        out_coming <= out_read;
        if (out_read) out_rp <= out_rp + 9'd1;
        out_ram <= egress[out_rp];
        if (out_pop) out_valid <= 1'b0;
        if (out_coming) begin
            out_valid <= 1'b1;
            out_data <= out_ram;
        end
        if (reset) begin
            out_wp <= '0;
            out_rp <= '0;
            out_have <= '0;
            egress_used <= '0;
            out_coming <= 1'b0;
            out_valid <= 1'b0;
            egress_room <= 1'b0;
        end
    end

    // Ifetch has two distinct samples on adjacent architectural cycles. Keep
    // the second request across any stretching of the first cycle.
    logic fetch_pending, second_now, text_busy;
    logic [11:0] next_key;
    logic [511:0] fetched;
    logic [3:0] text_at;
    assign text_valid = text_busy && !(&text_unit);
    assign text_end = text_busy && &text_at;
    assign text_unit = fetched[31:0];
    always_ff @(posedge clk) begin
        if (request == FIRST) begin
            text_unit_queues <= head_take[5];
            text_queue <= head_take[5] ? u_queue : v_queue;
            next_key <= {address[11:6],address[5:0] - 6'd1};
            fetch_pending <= 1;
        end
        if (advance) begin
            second_now <= fetch_pending;
            fetch_pending <= 0;
        end
        if (request == SECOND) second_now <= 0;
        if (rsp == FIRST) fetched[255:0] <= q;
        if (rsp == SECOND) begin
            fetched[511:256] <= q;
            text_at <= 0;
            text_busy <= 1;
        end
        if (text_busy) begin
            fetched <= fetched >> 32;
            text_at <= text_at + 4'd1;
            if (&text_at) text_busy <= 0;
        end
        if (clear) begin
            text_busy <= 0;
            fetch_pending <= 0;
            second_now <= 0;
        end
    end


    // Port control is independent of the seven instruction sequencers. SRAM
    // reads and stream samples each sustain one whole vector per clock. A head
    // remains asserted across stalls; only a granted request consumes it.
    localparam logic [3:0] IDLE = 0, WEIGHTS = 1, ACC_BOOK = 4,
                           VX_READ = 6, VX_FEED = 7, VX_RUN = 8, VX_OUT = 9, SWITCH = 10, WAIT_TEXT = 11;
    logic [3:0] state, next;
    logic [1:0] next_plane, next_operand;
    logic final_operand;
    // Decode link availability without waiting for the slice arbiter.
    // FIRST steals the second sample of a fetch, so it excludes a
    // simultaneous receive. All other uses of the immediate write port
    // are identified by state and the valid flags below.
    logic link_blocked, first_wanted;
    assign first_wanted = !fetch_pending && !(|m_due) &&
                          (v_due ? v_kind == FETCH : u_due && u_kind == U_FETCH);
    assign link_blocked = (state == IDLE && !text_busy && !second_now && (acc_returning || first_wanted)) ||
                          state == ACC_BOOK || state == VX_OUT ||
                          (state == SWITCH && sx_count == 1 && u_kind == U_SXM);
    assign final_operand = 3'(plane) + 3'd1 == v_source[2:0];

    always_comb begin
        head_take = 0;
        request = NONE;
        address = 0;
        tag = 0;
        source = SR_MEM;
        dest = 0;
        push = 0;
        result = 0;
        rx_go = 0;
        v_clear = 0;
        v_start = 0;
        abc_push = 0;
        acc_push = 0;
        iw_push = 0;
        iw_take = 0;
        next_plane = plane;
        next_operand = operand;
        next = state;
        case (state)
            IDLE: if (active && !text_busy) begin
                next_plane = 0;
                next_operand = 0;
                if (second_now) begin
                    request = SECOND;
                    address = next_key;
                    next = WAIT_TEXT;
                end else if (acc_returning) begin
                    if (room) begin
                        push = 1;
                        source = SR_FILL;
                        dest = plane_of(acc_dest,4'(acc_plane));
                        result = acc_result[acc_plane];
                    end
                end else if (|m_due) begin
                    if (|m_writes) begin
                        request = STORE;
                        address = {wm[9:0], wm[11:10] - wm[5:4]};
                        tag = {wg, wm[22:12]};
                        head_take[wg] = 1;
                    end
                    if ((|m_reads) && !store_hazard) begin
                        source = SR_MEM;
                        push = 1;
                        dest = m_key;
                        head_take[mg] = 1;
                    end
                end else if (c_due && !c_rx && egress_room) begin
                    request = SEND;
                    address = plane_of(cg,0);
                    head_take[6] = 1;
                end else if (v_due && v_kind != FETCH) begin
                    v_clear = 1;
                    next = VX_READ;
                end else if (!fetch_pending && ((v_due && v_kind == FETCH) || (u_due && u_kind == U_FETCH))) begin
                    request = FIRST;
                    address = v_due ? plane_of(va,0) : plane_of(us,0);
                    head_take[4] = v_due;
                    head_take[5] = !v_due;
                end else if (u_due) begin
                    case (u_kind)
                        U_IWS: if (iw_room) begin
                            iw_push = 1;
                            head_take[5] = 1;
                            next = WEIGHTS;
                        end
                        U_ABC: if (abc_room) begin
                            request = VECTOR;
                            address = plane_of(us,0);
                            abc_push = 1;
                            head_take[5] = 1;
                        end
                        U_ACC: if (acc_ready && !acc_busy) begin
                            acc_push = 1;
                            next = ACC_BOOK;
                        end
                        U_SXM,U_MAP: begin
                            request = X_IN;
                            address = plane_of(us,0);
                            next = SWITCH;
                        end
                        default: ;
                    endcase
                end
            end
            WEIGHTS: if (iw_pending) begin
                iw_take = 1;
                if (&installed) next = IDLE;
                request = WEIGHT;
                address = plane_of(iw_read,0);
            end else next = IDLE;
            ACC_BOOK: if (room) begin
                push = 1;
                source = SR_ACC;
                dest = plane_of(ud,4'(plane));
                next_plane = plane + 2'd1;
                if (plane == 3) begin
                    head_take[5] = 1;
                    next = IDLE;
                end
            end
            VX_READ: begin
                request = V_IN;
                address = plane_of(v_source,4'(plane));
                tag = {9'd0,operand,plane};
                next_plane = plane + 2'd1;
                if (final_operand) begin
                    next_plane = 0;
                    next_operand = operand + 2'd1;
                    if (operand + 2'd1 == v_operands) next = VX_FEED;
                end
            end
            VX_FEED: if (live == 0) begin
                v_start = 1;
                next = VX_RUN;
            end
            VX_RUN: if (v_done) next = VX_OUT;
            VX_OUT: if (room) begin
                push = 1;
                source = v_kind == FUNC ? SR_FUNC : SR_LANE;
                dest = plane_of(vd,4'(plane));
                result = v_result[plane];
                next_plane = plane + 2'd1;
                if (3'(plane) + 3'd1 == vd[2:0]) begin
                    head_take[4] = 1;
                    next = IDLE;
                end
            end
            SWITCH: if (sx_count == 1 && room) begin
                push = u_kind == U_SXM;
                source = u_op == 2 ? SR_DST : SR_TURN;
                dest = plane_of(ud,0);
                result = switched;
                head_take[5] = 1;
                next = IDLE;
            end
            WAIT_TEXT: if (rsp == SECOND) next = IDLE;
            default: next = IDLE;
        endcase
        // An SRAM read reserves a future return. Ingress can use the
        // current write port in parallel if no older load is returning.
        rx_alongside = 0;
        if (active && !link_blocked && c_due && c_rx && front[1] && room) begin
            rx_go = 1;
            rx_alongside = push;
            if (!push) begin
                source = SR_RX;
                push = 1;
                dest = plane_of(cg,0);
            end
            result = in2;
            head_take[6] = 1;
        end
    end

`ifdef VERILATOR
    always_ff @(posedge clk) if (active && c_due && c_rx && front[1] && room) begin
        if (rx_go != ((!push || source == SR_MEM || source == SR_RX) && request != FIRST))
            $fatal(1,"link grant prediction mismatch");
    end
`endif
    // Cycle c always samples all operands before retiring writes for c.
    // Empty cycles do not scan the queues or the calendar. Matrix products
    // can execute in parallel with later installs and other units.
    // The sequencers start at -1. Consuming their initial wait brings the
    // heads to cycle zero without aging the machine. Track the last required
    // commit even when the last instruction has already left the queues.
    // A fetch takes two beats, then the IQ accepts 64 bytes at 16 bytes/cycle.
    // This includes an all-padding fetch at the end of a program.
    logic primed, ending;
    logic [5:0] tail, latency;
    logic [3:0] quiet;
    always_comb begin
        latency = 0;
        if (push && source != SR_FILL) begin
            case (source)
                SR_MEM:  latency = 6'(D_MEM);
                SR_RX:   latency = 6'(D_C2C);
                SR_LANE: latency = 6'(D_VXM);
                SR_FUNC: latency = 6'(D_FUNC);
                SR_ACC:  latency = 6'(D_ACC);
                SR_DST:  latency = 6'(D_SXM);
                default: latency = 6'(D_CROSS);
            endcase
        end else if (request == FIRST) latency = 6'(D_FETCH + 64 / FETCH_BYTES);
        // A map, weight install or ABC only sets the first legal consumer
        // cycle. None puts a result into the architectural commit queue.
        // Retire physical work via mxm_idle without aging the program.
    end
    // AGT record lengths progress in parallel with value latencies.
    // Retain their maximum implicitly, avoiding a serial comparator
    // after arbitration of a simultaneous slice read and write.
    logic [3:0][4:0] agt_tail;
    wire draining_tail = tail != 0 || |agt_tail;
    for (genvar t = 0; t < 4; t++) begin : g_agt_tail
        wire [4:0] len = m_event[t][28:24];
        always_ff @(posedge clk) begin
            if (head_take[t] && len > agt_tail[t]) agt_tail[t] <= len - 5'(cycle_end);
            else if (cycle_end && agt_tail[t] != 0) agt_tail[t] <= agt_tail[t] - 5'd1;
            if (clear) agt_tail[t] <= 0;
        end
    end
    always_ff @(posedge clk) begin
        if (advance) primed <= 1;
        if (latency > tail) tail <= latency - 6'(cycle_end);
        else if (cycle_end && tail != 0) tail <= tail - 6'd1;
        if (clear) begin
            primed <= 0;
            tail <= 0;
        end
    end
    // A final SRAM load or ingress consume has no stream-file operand.
    // Even if an input is delayed, the only remaining operations can
    // be a receive or a load. A generator with an unknown successor
    // at this date still holds off retirement. Only close_cycle can
    // advance time, and it additionally requires all seven heads idle.
    assign no_more_reads = state == IDLE && !second_now && !text_busy &&
                           !(|m_writes) && !v_due && !u_due && (!c_due || c_rx) && &head_ok;
    // STORE and tagged matrix operands may outlive this date. A pending
    // write cannot be bypassed by a load of the same SRAM word.
    logic [3:0] stores, pending_put;
    logic [12:0] store_tag[4];
    always_ff @(posedge clk) begin
        stores <= clear ? '0 : {stores[2:0], request == STORE || request == WEIGHT || request == VECTOR};
        pending_put <= clear ? '0 : {pending_put[2:0], request == STORE};
        store_tag[0] <= tag;
        for (int i = 1; i < 4; i++) store_tag[i] <= store_tag[i-1];
    end
    always_comb begin
        store_hazard = 0;
        for (int i = 0; i < 4; i++)
            if (pending_put[i] && store_tag[i] == slice_addr) store_hazard = 1;
    end
    // A last STORE may supply an operand in the clock that advances
    // the date. There can be no additional same-date event on these
    // heads and the calendar holds off any conflicting stream write.
    // A potentially final store with an empty tail is accepted
    // without advancing: the stage can finish when its END becomes
    // visible. An accepted RX always contributes to the tail.
    wire sole_store = !(|m_reads) && (m_due & (m_due - 4'd1)) == 0 &&
                      (!(|m_due) || c_due || draining_tail);
    assign close_cycle = active && !acc_returning && !(acc_busy && acc_age == 6'(D_ACC-1)) &&
                         state == IDLE && !(|(live & ~stores)) && !second_now && !text_busy &&
                         sole_store && !v_due && !u_due && (!c_due || (c_rx && front[1] && room)) && &head_ok;
    assign ending = &head_done && !fetch_pending && !draining_tail;
    assign advance = close_cycle && !retiring && !ending;
    assign cycle_end = advance && primed;
    assign done = !running && !start;
`ifdef VERILATOR
    always_ff @(posedge clk) if (advance) begin
        if (m_due != head_take[3:0] || c_due != head_take[6] || u_due || v_due || (request != NONE && request != STORE))
            $fatal(1, "unfinished issue at date boundary");
        if (cycle_end && push && source != SR_RX) $fatal(1, "unexpected producer at date boundary");
    end
`endif
    always_ff @(posedge clk) begin
        state <= next;
        operand <= next_operand;
        plane <= next_plane;
        quiet <= ending && close_cycle && !retiring && mxm_idle ? quiet + 4'd1 : 0;
        if (&quiet) running <= 0;
        if (start) running <= 1;
        error[3:0] <= error[3:0] | gen_error[3:0];
        error[4] <= error[4] | gen_error[4] | (v_due && v_bad);
        error[5] <= error[5] | gen_error[5] | (u_due && u_bad);
        error[6] <= error[6] | gen_error[6] | (c_due && c_bad);
        error[7] <= error[7] | overflow;
        if (clear) begin
            state <= IDLE;
            quiet <= '0;
            operand <= 0;
            plane <= 0;
        end
        if (reset) begin
            running <= 0;
            error <= 0;
        end
    end
endmodule
