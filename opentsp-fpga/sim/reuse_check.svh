// SPDX-License-Identifier: Apache-2.0
// Included by tang_store in checked simulations. Reuse of a diagonal is legal.
// Track issue and retirement with full dates and keep a separate 64-diagonal
// reference file. No lookup here uses the hardware's 48-diagonal function.
/* verilator lint_off BLKSEQ */
int generation = 0, date_now;
logic carried;
int life[5120], date_of[5120], count_due[64];
logic [267:0] expected_item[5120];
logic deferred[5120];
logic [12:0] flight[LAST+1];
logic [255:0] sram_image[8192], reference_data[4096], response_data[4];
int reference_date[4096], reference_epoch[4096];
logic compare_word[4], compare_other[4];
logic [255:0] other_data[4];
wire [11:0] adjacent = {address[11:6] + 6'd1, address[5:0]};

function automatic int latency(input logic [2:0] origin);
    case (origin)
        SR_LANE: return D_VXM;
        SR_FUNC: return D_FUNC;
        SR_MEM:  return D_MEM;
        SR_ACC:  return D_ACC;
        SR_DST:  return D_SXM;
        SR_TURN: return D_CROSS;
        default: return D_C2C;
    endcase
endfunction

always @(posedge clk) begin
    if (reset) begin
        carried = 0;
        generation++;
        date_now = 0;
        for (int i = 0; i < 64; i++) count_due[i] = 0;
        for (int i = 0; i < 4; i++) begin compare_word[i] = 0; compare_other[i] = 0; end
    end else begin
        if (put) sram_image[put_address] = put_data;
        if (fill) begin
            if (pending_at >= 5120 || life[pending_at] != generation || !deferred[pending_at] ||
                date_of[pending_at] <= date_now || expected_item[pending_at][267:256] !== dest)
                $fatal(1, "bad ACC fill in cycle %0d", date_now);
            deferred[pending_at] = 0;
            expected_item[pending_at][255:0] = result;
        end else if (push) begin
            int commit;
            commit = date_now + latency(source);
            if (reserve_at >= 5120 || life[reserve_at] == generation) $fatal(1, "occupied reservation %0d", reserve_at);
            life[reserve_at] = generation;
            deferred[reserve_at] = book;
            date_of[reserve_at] = commit;
            count_due[commit & 63]++;
            expected_item[reserve_at] = {dest, source == SR_MEM ? sram_image[get_address] : result};
        end
        if (rx_alongside) begin
            int arrival;
            arrival = date_now + D_C2C;
            if (!get || rx_slot == reserve_at || life[rx_slot] == generation) $fatal(1,"double reservation");
            life[rx_slot] = generation;
            date_of[rx_slot] = arrival;
            deferred[rx_slot] = 0;
            count_due[arrival & 63]++;
            expected_item[rx_slot] = {rx_dest, result};
        end
        if (compare_other[3] && q_adjacent !== other_data[3]) $fatal(1,"incorrect paired read in cycle %0d",date_now);
        if (compare_word[3] && q !== response_data[3]) $fatal(1, "incorrect stream operand in cycle %0d", date_now);
        for (int i = 3; i > 0; i--) begin
            compare_other[i] = compare_other[i-1];
            other_data[i] = other_data[i-1];
            compare_word[i] = compare_word[i-1];
            response_data[i] = response_data[i-1];
        end
        if (sample && ((reference_epoch[address] == generation && reference_date[address] == date_now) ||
                       (reference_epoch[adjacent] == generation && reference_date[adjacent] == date_now)))
            $fatal(1,"operand read after early commit on same date");
        compare_word[0] = sample && reference_epoch[address] == generation &&
                          date_now - reference_date[address] <= 44;
        response_data[0] = reference_data[address];
        compare_other[0] = sample && reference_epoch[adjacent] == generation &&
                           date_now - reference_date[adjacent] <= 44;
        other_data[0] = reference_data[adjacent];

        if (carried && !commit_now) $fatal(1, "late commit missed its slot");
        if (commit_now) begin
            logic [12:0] slot;
            logic [11:0] key;
            slot = flight[LAST];
            key = item[267:256];
            if (life[slot] != generation || deferred[slot] || date_of[slot] != date_now - int'(carried) || expected_item[slot] !== item)
                $fatal(1, "unexpected commit in cycle %0d, slot %0d", date_now, slot);
            if (reference_epoch[key] == generation && reference_date[key] == date_of[slot])
                $fatal(1, "duplicate stream commit in cycle %0d", date_now);
            if (carried && sample && (key == address || key == adjacent))
                $fatal(1,"late commit interferes with operand sample");
            count_due[date_of[slot] & 63]--;
            life[slot] = 0;
            reference_epoch[key] = generation;
            reference_date[key] = date_of[slot];
            reference_data[key] = item[255:0];
        end
        if (drain && (life[retire_at] != generation || date_of[retire_at] != date_now + int'(advance) ||
                     deferred[retire_at])) $fatal(1, "wrong pending read in cycle %0d",date_now);
        if (step) begin
            for (int i = LAST; i > 0; i--) flight[i] = flight[i-1];
            flight[0] = retire_at;
        end
        if (carried && count_due[(date_now-1)&63] != 0) $fatal(1,"unretired late result");
        carried = advance && final_disjoint;
        if (advance) begin
            if (count_due[date_now & 63] != int'(carried)) $fatal(1, "missed commit in cycle %0d", date_now);
            date_now++;
        end
    end
end
/* verilator lint_on BLKSEQ */
