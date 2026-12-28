// SPDX-License-Identifier: Apache-2.0
// Everything on the FPGA except the vendor's memory controller and clocks: the core, the DMA engine, the sequencer that runs the
// stages of a program token by token, and the host's link. The memory is one port of 32-byte vectors; read data comes back in order.
//
// The host puts one image into the memory: the weights and tables, and the program, whose parts are vectors of eight 32-bit words
// (program/image.py):
//   header        addresses of the boot, prompt and generate lists, positions, end-of-text token
//   list          one word per step, {1, layer (6 bits), 0, address of the stage (24 bits)}, ended by a zero word
//   stage         address and number of vectors of its text; numbers of transfers in (bits 7..0) and out (15..8)
//   transfers     follow the stage: those in, then those out (board_dma.sv)
//   text          a stream of words: {queue (8 bits), units (24 bits)} and that many units, again; the rest is zero
// Text for the next stage may enter the prefetch FIFO during a run. The IQ loads only between runs.
//
// The host's commands, in bytes, words little-endian:
//   W address count data...        store vectors; answers K and a checksum
//   R address count                answers with the data
//   C address count                reads vectors; answers K and their checksum
//   G header prompt limit tokens   prompt and limit (16 bits each), then the prompt's tokens (16 bits each): runs the prompt and
//                                  generates up to `limit` tokens. Answers T and a token for each, then D, five bytes of clocks since
//                                  the command, and four bytes of architectural cycles
//   S                              answers S, the error bits, and {memory ready, running, booted}
//   X                              stops whatever runs, forgets errors and boots again at the next G; no answer
// The checksum is rotate-left-by-one and add, over the 32-bit words. That of W covers what arrived, that of C what the memory holds.
// When the bytes of a command stop coming for 2^TIMEOUT clocks, the board drops the command and answers E.

module tang_board #(
    parameter int DIVISOR = 33,                          // clocks per bit of the host's link
    parameter int TIMEOUT = 26                           // log2 of the clocks to wait for the host's next byte
) (
`ifdef TANG_JTAG
    input wire tck_pad_i, tms_pad_i, tdi_pad_i,
    output wire tdo_pad_o,
    input wire [7:0] status,
`endif
    input  logic         clk,
    input  logic         reset,
    input  logic         rx,
    output logic         tx,
    output logic [3:0]   lights,                         // error, running, booted, memory ready
    input  logic         mem_present,                    // the memory is initialized
    output logic         mem_valid,
    input  logic         mem_ready,
    output logic         mem_write,
    output logic [24:0]  mem_address,
    output logic [255:0] mem_data,
    output logic [31:0]  mem_bytes,                      // the bytes to write
    input  logic         mem_got,
    input  logic [255:0] mem_got_data
);
    // -- the core
    logic core_reset, load_valid, load_ready, start, done, in_valid, in_taken, out_valid, out_ready, cycle_end;
    logic in_room;                                                           // always: `places` counts
    logic [7:0] load_queue, error;
    logic [31:0] load_unit;
    logic [255:0] in_data, out_data;
    tang_core u_core (.clk, .reset(core_reset), .load_valid, .load_queue, .load_unit, .load_ready, .start, .done, .error, .in_valid, .in_data,
                      .in_ready(in_room), .in_taken, .out_valid, .out_data, .out_ready, .cycle_end);

    // -- what runs
    logic [24:0] header, boot_list, prompt_list, generate_list;
    logic [15:0] positions, end_token, position, token, next_token, prompt_count, limit, generated;
    logic [15:0] tokens[2048];
    logic booted, booting, running;
    logic [5:0] layer;

    // -- memory requests: writes of results, descriptors, the sequencer, text, the core's input, and the host
    localparam logic [2:0] TO_CORE = 0, TO_IN = 1, TO_OUT = 2, TO_SEQUENCER = 3, TO_TEXT = 4, TO_HOST = 5;
    logic w_request, i_fetch, o_fetch, s_request, t_request, r_request, h_request, h_write;
    logic [24:0] w_address, i_address, o_address, s_address, t_address, r_address, h_address;
    logic [255:0] w_data, h_data;
    logic [31:0] w_bytes;
    logic [2:0] tags[64];
    logic [6:0] tag_wp, tag_rp;
    logic read_room, issue;
    logic [6:0] grant;
    logic [2:0] tag, got_tag;
    assign read_room = !(tag_wp - tag_rp >= 7'd60);
    always_comb begin
        grant = '0;
        tag = TO_CORE;
        if (w_request) grant[0] = 1'b1;
        else if (h_request & (h_write | read_room)) begin grant[1] = 1'b1; tag = TO_HOST; end
        else if (read_room) begin
            if (o_fetch) begin grant[2] = 1'b1; tag = TO_OUT; end
            else if (i_fetch) begin grant[3] = 1'b1; tag = TO_IN; end
            else if (s_request) begin grant[4] = 1'b1; tag = TO_SEQUENCER; end
            else if (t_request) begin grant[5] = 1'b1; tag = TO_TEXT; end
            else if (r_request) grant[6] = 1'b1;
        end
        if (!issue) grant = '0;
    end
    assign issue = !mem_valid | mem_ready;
    always_ff @(posedge clk) begin
        if (issue) begin
            mem_valid <= grant != 0;
            mem_write <= grant[0] | (grant[1] & h_write);
            mem_address <= grant[0] ? w_address : grant[1] ? h_address : grant[2] ? o_address : grant[3] ? i_address : grant[4] ? s_address
                           : grant[5] ? t_address : r_address;
            mem_data <= grant[0] ? w_data : h_data;
            mem_bytes <= grant[0] ? w_bytes : '1;
        end
        if (grant[6:2] != 0 | (grant[1] & !h_write)) begin
            tags[tag_wp[5:0]] <= tag;
            tag_wp <= tag_wp + 7'd1;
        end
        if (mem_got) tag_rp <= tag_rp + 7'd1;
        if (reset) begin
            mem_valid <= 1'b0;
            tag_wp <= '0;
            tag_rp <= '0;
        end
    end
    // read data, one clock later, with its destination
    logic got;
    logic [255:0] got_data;
    always_ff @(posedge clk) begin
        got <= mem_got & !reset;
        got_tag <= tags[tag_rp[5:0]];
        got_data <= mem_got_data;
    end

    // -- the stream into the core: as many reads as its FIFO has places
    logic in_start, in_idle, r_valid, r_lane, r_host;                        // the last two mean nothing here
    logic [4:0] r_lane_number;
    logic [24:0] in_first;
    logic [7:0] in_count, out_count;
    logic [9:0] places;
    dma_channel u_in (.clk, .reset(core_reset), .start(in_start), .first(in_first), .count(in_count), .layer, .position, .token, .idle(in_idle),
                      .fetch(i_fetch), .fetch_address(i_address), .fetch_ready(grant[3]), .got(got & got_tag == TO_IN), .got_data,
                      .valid(r_valid), .address(r_address), .lane(r_lane), .host(r_host), .lane_number(r_lane_number),
                      .take(grant[6]));
    assign r_request = r_valid & places != 0;
    assign in_valid = got & got_tag == TO_CORE;
    assign in_data = got_data;
    always_ff @(posedge clk) begin
        places <= places - 10'(grant[6]) + 10'(in_taken);
        if (core_reset) places <= 10'd512;
    end

    // -- the stream out of the core: to the memory, or two vectors with the bytes of the next token
    logic out_start, out_idle, o_valid, o_lane, o_host, o_high;
    logic [4:0] o_lane_number;
    logic [24:0] out_first, o_to;
    dma_channel u_out (.clk, .reset(core_reset), .start(out_start), .first(out_first), .count(out_count), .layer, .position, .token,
                       .idle(out_idle), .fetch(o_fetch), .fetch_address(o_address), .fetch_ready(grant[2]), .got(got & got_tag == TO_OUT),
                       .got_data, .valid(o_valid), .address(o_to), .lane(o_lane), .host(o_host), .lane_number(o_lane_number),
                       .take(out_ready & out_valid));
    assign out_ready = o_valid & (o_host | !w_request | grant[0]);
    always_ff @(posedge clk) begin
        if (grant[0]) w_request <= 1'b0;
        if (out_valid & out_ready) begin
            if (o_host) begin
                if (o_high) next_token[15:8] <= out_data[7:0];
                else next_token[7:0] <= out_data[7:0];
                o_high <= !o_high;
            end else begin
                w_request <= 1'b1;
                w_address <= o_to;
                w_data <= out_data;
                w_bytes <= o_lane ? 32'd1 << o_lane_number : '1;
            end
        end
        if (core_reset) begin
            w_request <= 1'b0;
            o_high <= 1'b0;
        end
    end

    // -- text into the core: the vectors of a stage's text through a small FIFO
    logic text_start, text_idle;
    logic [24:0] text_first;
    logic [15:0] text_count;                                                 // vectors
    logic [15:0] text_left, text_coming;
    (* syn_ramstyle = "block_ram" *) logic [255:0] text_fifo[16];
    logic [4:0] text_wp, text_rp, text_places;
    logic [2:0] text_word;
    logic [23:0] units_left;
    logic [31:0] word;
    logic have_word, word_taken;
    assign t_request = text_left != 0 & text_places != 0;
    // Read ahead as the last unit of the current vector is consumed.
    // If the next vector arrives at that very edge, wait for it to
    // be resident. This avoids a read/write collision in the RAM.
    logic [255:0] text_vector;
    wire [4:0] next_rp = text_rp + 5'(word_taken && text_word == 7);
    always_ff @(posedge clk) begin
        have_word <= !core_reset && text_wp != next_rp;
        if (text_wp != next_rp) text_vector <= text_fifo[next_rp[3:0]];
    end
    assign word = text_vector[{text_word, 5'b0}+:32];
    assign load_unit = word;
    assign load_valid = have_word & units_left != 0;
    assign word_taken = have_word & (units_left == 0 | load_ready);
    assign text_idle = text_left == 0 && text_coming == 0 && text_wp == text_rp;
    always_ff @(posedge clk) begin
        if (text_start) begin
            t_address <= text_first;
            text_left <= text_count;
        end else if (grant[5]) begin
            t_address <= t_address + 25'd1;
            text_left <= text_left - 16'd1;
        end
        text_coming <= text_coming + 16'(grant[5]) - 16'(got & got_tag == TO_TEXT);
        if (got & got_tag == TO_TEXT) begin
            text_fifo[text_wp[3:0]] <= got_data;
            text_wp <= text_wp + 5'd1;
        end
        text_places <= text_places - 5'(grant[5]) + 5'(word_taken & text_word == 7);
        if (word_taken) begin
            text_word <= text_word + 3'd1;
            if (text_word == 7) text_rp <= text_rp + 5'd1;
            if (units_left != 0) units_left <= units_left - 24'd1;
            else {load_queue, units_left} <= word;
        end
        if (core_reset) begin
            text_left <= '0;
            text_coming <= '0;
            text_wp <= '0;
            text_rp <= '0;
            text_places <= 5'd16;
            text_word <= '0;
            units_left <= '0;
        end
    end

    // -- the sequencer
    typedef enum logic [3:0] {IDLE, HEADER, TOKEN, LIST, STEP, STAGE, TEXT, WAIT_DONE, GO, LAST_DONE, NEXT, FINISH} state_t;
    state_t state;
    logic asked;                                                             // the request for a vector is out
    logic go, finished;
    logic [24:0] list, stage;
    logic [255:0] steps;
    logic [2:0] step;
    logic [31:0] step_word;
    logic [5:0] step_layer;
    logic s_got, all_done, list_end;
    logic [7:0] n_in, n_out;
    logic say_token;
    assign s_got = got & got_tag == TO_SEQUENCER;
    assign step_word = steps[{step, 5'b0}+:32];
    assign list_end = !step_word[31];
    assign all_done = done & in_idle & out_idle & !w_request & !out_valid & !start;
    assign s_request = (state == HEADER | state == LIST | state == STAGE) & !asked;
    assign s_address = state == HEADER ? header : state == LIST ? list : stage;
    always_ff @(posedge clk) begin
        {start, in_start, out_start, text_start, finished, say_token} <= '0;
        if (grant[4]) asked <= 1'b1;
        if (s_got) asked <= 1'b0;
        case (state)
            IDLE:
                if (go) begin
                    state <= HEADER;
                    position <= '0;
                    generated <= '0;
                    running <= 1'b1;
                end
            HEADER:
                if (s_got) begin
                    boot_list <= got_data[24:0];
                    prompt_list <= got_data[32+:25];
                    generate_list <= got_data[64+:25];
                    positions <= got_data[96+:16];
                    end_token <= got_data[128+:16];
                    booting <= !booted;
                    state <= TOKEN;
                end
            TOKEN: begin
                token <= tokens[position[10:0]];
                list <= booting ? boot_list : position + 16'd1 < prompt_count ? prompt_list : generate_list;
                state <= position == positions ? FINISH : LIST;
            end
            LIST:
                if (s_got) begin
                    steps <= got_data;
                    step <= '0;
                    list <= list + 25'd1;
                    state <= STEP;
                end
            STEP: begin
                stage <= {1'b0, step_word[23:0]};
                step_layer <= step_word[30:25];
                state <= list_end ? LAST_DONE : STAGE;
            end
            STAGE:
                if (s_got) begin
                    text_first <= got_data[24:0];
                    text_count <= got_data[32+:16];
                    n_in <= got_data[64+:8];
                    n_out <= got_data[72+:8];
                    text_start <= 1'b1;
                    state <= TEXT;
                end
            TEXT: if (!text_start & text_idle) state <= WAIT_DONE;
            WAIT_DONE: if (all_done) state <= GO;
            GO: begin
                start <= 1'b1;
                in_start <= 1'b1;
                out_start <= 1'b1;
                in_first <= stage + 25'd1;
                in_count <= n_in;
                out_first <= stage + 25'd1 + 25'(n_in);
                out_count <= n_out;
                layer <= step_layer;
                step <= step + 3'd1;
                state <= step == 7 ? LIST : STEP;
            end
            LAST_DONE: if (all_done) state <= NEXT;
            NEXT:
                if (booting) begin
                    booting <= 1'b0;
                    booted <= 1'b1;
                    state <= TOKEN;
                end else begin
                    position <= position + 16'd1;
                    state <= TOKEN;
                    if (position + 16'd1 >= prompt_count) begin
                        generated <= generated + 16'd1;
                        say_token <= 1'b1;
                        if (generated + 16'd1 == limit | next_token == end_token) state <= FINISH;
                    end
                end
            FINISH: begin
                finished <= 1'b1;
                running <= 1'b0;
                state <= IDLE;
            end
            default: state <= IDLE;
        endcase
        if (core_reset) begin
            state <= IDLE;
            asked <= 1'b0;
            booted <= 1'b0;
            booting <= 1'b0;
            running <= 1'b0;
        end
    end

    // -- the host's link
    logic h_got, h_put, h_room;
    logic [7:0] h_byte, h_out;
`ifdef TANG_JTAG
    logic j_active, j_got, j_room, u_got, u_room;
    logic [7:0] j_data, u_data;
    tang_link u_link (.clk, .reset, .tck_pad_i, .tms_pad_i, .tdi_pad_i, .tdo_pad_o, .status,
                      .active(j_active), .got(j_got), .got_data(j_data), .put(h_put), .put_data(h_out), .room(j_room));
    uart #(.DIVISOR(DIVISOR)) u_uart (.clk, .reset, .rx, .tx, .got(u_got), .got_data(u_data),
                                      .put(h_put && !j_active), .put_data(h_out), .room(u_room));
    assign h_got = j_active ? j_got : u_got;
    assign h_byte = j_active ? j_data : u_data;
    assign h_room = j_active ? j_room : u_room;
`else
    uart #(.DIVISOR(DIVISOR)) u_uart (.clk, .reset, .rx, .tx, .got(h_got), .got_data(h_byte), .put(h_put), .put_data(h_out), .room(h_room));
`endif

    typedef enum logic [3:0] {COMMAND, ARGUMENTS, STORE, FETCH_, SEND, ADD, PROMPT, RUN, ANSWER, ABORT} host_t;
    host_t h_state;
    logic [7:0] command;
    logic [5:0] have;                                                        // bytes of the arguments or of a vector
    logic [63:0] arguments;
    logic [31:0] h_left, sum, sum_next;
    logic h_asked, soft_reset, pending, ended;
    logic listening;                                                         // the rest of a command is due
    logic [TIMEOUT:0] silence;
    logic [2:0] drained;                                                     // clocks without a memory request on its way
    logic [79:0] answer;
    logic [3:0] answer_left;
    logic [15:0] prompt_at;
    logic [39:0] clocks;
    logic [31:0] cycles;
    logic any_error;
    logic [15:0] said;
    assign core_reset = reset | soft_reset;
    assign any_error = error != 0;
    assign lights = {any_error, running, booted, mem_present};
    assign sum_next = {sum[30:0], sum[31]} + (h_state == ADD ? h_data[31:0] : {h_byte, h_data[255-:24]});
    assign listening = h_state == ARGUMENTS | h_state == STORE | h_state == PROMPT;
    always_ff @(posedge clk) begin
        h_put <= 1'b0;
        go <= 1'b0;
        soft_reset <= 1'b0;
        if (running) clocks <= clocks + 40'd1;
        if (running & cycle_end) cycles <= cycles + 32'd1;
        if (finished) ended <= 1'b1;
        if (grant[1]) h_request <= 1'b0;
        case (h_state)
            COMMAND:
                if (h_got) begin
                    command <= h_byte;
                    have <= '0;
                    sum <= '0;
                    case (h_byte)
                        "W", "R", "C", "G": h_state <= ARGUMENTS;
                        "S": begin
                            answer <= {56'd0, {5'd0, mem_present, running, booted}, error, "S"};
                            answer_left <= 4'd3;
                            h_state <= ANSWER;
                        end
                        default: ;
                    endcase
                end
            ARGUMENTS:
                if (h_got) begin
                    arguments <= {h_byte, arguments[63:8]};
                    have <= have + 6'd1;
                    if (have == 7) begin
                        have <= '0;
                        h_address <= arguments[8+:25];
                        h_left <= {h_byte, arguments[63:40]};
                        header <= arguments[8+:25];
                        prompt_count <= arguments[40+:16];
                        limit <= {h_byte, arguments[63:56]};
                        prompt_at <= '0;
                        h_asked <= 1'b0;
                        h_state <= command == "W" ? STORE : command == "G" ? PROMPT : FETCH_;
                    end
                end
            STORE: begin
                if (h_got) begin
                    h_data <= {h_byte, h_data[255:8]};
                    have <= have + 6'd1;
                    if (have[1:0] == 3) sum <= sum_next;
                    if (have == 31) begin
                        have <= '0;
                        h_request <= 1'b1;
                        h_write <= 1'b1;
                        h_left <= h_left - 32'd1;
                    end
                end
                if (grant[1]) h_address <= h_address + 25'd1;
                if (h_left == 0 & !h_request) begin
                    answer <= {40'd0, sum, "K"};
                    answer_left <= 4'd5;
                    h_state <= ANSWER;
                end
            end
            FETCH_: begin
                if (h_left == 0) begin
                    answer <= {40'd0, sum, "K"};
                    answer_left <= 4'd5;
                    h_state <= command == "C" ? ANSWER : COMMAND;
                end else if (!h_asked) begin
                    h_request <= 1'b1;
                    h_write <= 1'b0;
                    h_asked <= 1'b1;
                end
                if (got & got_tag == TO_HOST) begin
                    h_data <= got_data;
                    h_asked <= 1'b0;
                    h_address <= h_address + 25'd1;
                    h_left <= h_left - 32'd1;
                    have <= '0;
                    h_state <= command == "C" ? ADD : SEND;
                end
            end
            SEND:
                if (h_room & !h_put) begin
                    h_put <= 1'b1;
                    h_out <= h_data[7:0];
                    h_data <= {8'd0, h_data[255:8]};
                    have <= have + 6'd1;
                    if (have == 31) h_state <= FETCH_;
                end
            ADD: begin
                sum <= sum_next;
                h_data <= {32'd0, h_data[255:32]};
                have <= have + 6'd1;
                if (have == 7) h_state <= FETCH_;
            end
            PROMPT: begin
                if (h_got) begin
                    have <= have ^ 6'd1;
                    arguments[7:0] <= h_byte;
                    if (have[0]) prompt_at <= prompt_at + 16'd1;
                end
                clocks <= '0;
                cycles <= '0;
                pending <= 1'b0;
                ended <= 1'b0;
                if (prompt_at == prompt_count) begin
                    go <= 1'b1;
                    h_state <= RUN;
                end
            end
            RUN: begin
                // at most one token waits here: the next one is a hundred thousand clocks away
                if (say_token) begin
                    said <= next_token;
                    pending <= 1'b1;
                end else if (pending) begin
                    answer <= {56'd0, said, "T"};
                    answer_left <= 4'd3;
                    pending <= 1'b0;
                    h_state <= ANSWER;
                end else if (ended) begin
                    answer <= {cycles, clocks, "D"};
                    command <= "D";
                    answer_left <= 4'd10;
                    h_state <= ANSWER;
                end
            end
            ANSWER:
                if (answer_left == 0) h_state <= command == "G" ? RUN : COMMAND;
                else if (h_room & !h_put) begin
                    h_put <= 1'b1;
                    h_out <= answer[7:0];
                    answer <= {8'd0, answer[79:8]};
                    answer_left <= answer_left - 4'd1;
                end
            ABORT: begin                                                     // until the answers to all reads are in
                soft_reset <= 1'b1;
                if (&drained) begin
                    soft_reset <= 1'b0;
                    h_state <= COMMAND;
                end
            end
            default: h_state <= COMMAND;
        endcase
        silence <= listening & !h_got ? silence + 1'b1 : '0;
        if (listening & silence[TIMEOUT]) begin
            answer <= {72'd0, "E"};
            answer_left <= 4'd1;
            command <= "E";
            h_state <= ANSWER;
        end
        if (h_got & h_byte == "X" & !listening) h_state <= ABORT;
        drained <= h_state == ABORT & !h_request & !mem_valid & tag_wp == tag_rp & !got ? drained + 3'd1 : '0;
        if (reset) begin
            h_state <= COMMAND;
            drained <= '0;
            h_request <= 1'b0;
            soft_reset <= 1'b0;
        end
    end

    // the tokens: the prompt from the host, then what the program finds
    always_ff @(posedge clk)
        if (h_state == PROMPT & h_got & have[0]) tokens[prompt_at[10:0]] <= {h_byte, arguments[7:0]};
        else if (state == NEXT & !booting & position + 16'd1 >= prompt_count) tokens[position[10:0] + 11'd1] <= next_token;
endmodule
