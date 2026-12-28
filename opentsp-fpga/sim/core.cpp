// SPDX-License-Identifier: Apache-2.0
// Runs a program on the core RTL with a software model of the board around it, as tang-sim does on the ISS.
//   core FLAT_PROGRAM DDR_IMAGE [--check DUMP] [--stages N] [--gaps SEED] [--delay-last CLOCKS] COUNT TOKEN...
// --check compares the whole SRAM after every stage with a dump of `tang-sim --dump` for the same tokens. --gaps makes the memory
// deliver and accept vectors at random times. --delay-last holds back the last input in each stage. Prints the generated tokens and the clocks per stage.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "Vtang_core.h"
#include "Vtang_core___024root.h"
#include "verilated.h"

using std::string;
using std::vector;
struct Transfer {
    uint64_t base = 0, layer = 0, index = 0, row0 = 0, row1 = 0, lane = 0;
    bool host = false;
    vector<std::pair<uint64_t, uint64_t>> levels;
    uint64_t counter(uint64_t position, uint64_t token) const { return index == 1 ? position : index == 2 ? token : 0; }
    vector<uint64_t> addresses(uint64_t l, uint64_t position, uint64_t token) const {
        uint64_t i = counter(position, token);
        vector<uint64_t> out{base + layer * l + row0 * (i >> 5) + row1 * (i & 31)};
        for (auto [count, stride] : levels) {
            vector<uint64_t> next;
            for (uint64_t a : out) for (uint64_t k = 0; k < count; k++) next.push_back(a + k * stride);
            out = next;
        }
        return out;
    }
};
struct Stage { vector<std::pair<int, uint32_t>> text; vector<Transfer> in, out; uint64_t runs = 0, clocks = 0, cycles = 0, waits = 0; };
struct Step { string name; uint64_t layer; };

static std::map<string, Stage> stages;
static vector<Step> boot, prompt_steps, generate_steps;
static vector<uint8_t> ddr;
static VerilatedContext context;
static Vtang_core* top;
static uint32_t gaps = 0, noise = 1;
static uint64_t delay_last = 0;
static std::ifstream dump;
static bool check = false;

static uint32_t random32() { noise ^= noise << 13; noise ^= noise >> 17; noise ^= noise << 5; return noise; }
static void clock_() { top->clk = 0; top->eval(); top->clk = 1; top->eval(); }

static void load(const char* path) {
    std::ifstream f(path);
    string line, word;
    Stage* st = nullptr;
    while (std::getline(f, line)) {
        std::istringstream s(line);
        s >> word;
        if (word == "stage") { s >> word; st = &stages[word]; }
        else if (word == "queue") {
            int q; s >> q;
            while (s >> word) st->text.push_back({q, (uint32_t)strtoul(word.c_str(), nullptr, 16)});
        } else if (word == "in" || word == "out") {
            Transfer t;
            if (line == "out host") t.host = true;
            else {
                uint64_t a, b;
                s >> t.base >> t.layer >> t.index >> t.row0 >> t.row1 >> t.lane;
                while (s >> a >> b) t.levels.push_back({a, b});
            }
            (word == "in" ? st->in : st->out).push_back(t);
        } else {
            auto& steps = word == "boot" ? boot : word == "prompt" ? prompt_steps : generate_steps;
            string name; uint64_t layer;
            while (s >> name >> layer) steps.push_back({name, layer});
        }
    }
}

static const uint32_t* slice_word(int slice, int word) {
    auto* r = top->rootp;
#ifdef GOWIN_CELLS                                       // 29 blocks of 9 bits hold a word
#define BLOCK(p, i) r->tang_core__DOT__u_store__DOT__g_pair__BRA__##p##__KET____DOT__u_mem__DOT__g_part__BRA__##i##__KET____DOT__u__DOT__mem[at]
#define JOIN(p) join({BLOCK(p, 0), BLOCK(p, 1), BLOCK(p, 2), BLOCK(p, 3), BLOCK(p, 4), BLOCK(p, 5), BLOCK(p, 6), BLOCK(p, 7), BLOCK(p, 8), BLOCK(p, 9), BLOCK(p, 10), BLOCK(p, 11), BLOCK(p, 12), BLOCK(p, 13), BLOCK(p, 14), BLOCK(p, 15), BLOCK(p, 16), BLOCK(p, 17), BLOCK(p, 18), BLOCK(p, 19), BLOCK(p, 20), BLOCK(p, 21), BLOCK(p, 22), BLOCK(p, 23), BLOCK(p, 24), BLOCK(p, 25), BLOCK(p, 26), BLOCK(p, 27), BLOCK(p, 28)})
    static uint32_t row[9];
    auto join = [](std::initializer_list<uint64_t> blocks) {
        memset(row, 0, sizeof row);
        int bit = 0;
        for (uint64_t b : blocks) for (int i = 0; i < 9; i++, bit++) row[bit / 32] |= (uint32_t)(b >> i & 1) << bit % 32;
        return (const uint32_t*)row;
    };
#else
#define JOIN(p) r->tang_core__DOT__u_store__DOT__g_pair__BRA__##p##__KET____DOT__u_mem__DOT__mem[at].data()
#endif
    int g = slice % 4, k = slice >= 44 ? 3 + (slice - 44) / 4 : slice / 4, at = g * 512 + (k & 1) * 256 + word;
    return k / 2 == 0 ? JOIN(0) : k / 2 == 1 ? JOIN(1) : JOIN(2);
}

static bool compare(const string& name, uint64_t layer) {
    char head[17] = {};
    dump.read(head, 16);
    char want_head[32];
    snprintf(want_head, sizeof want_head, "%-12s%4d", name.c_str(), (int)layer);
    if (strcmp(head, want_head)) { printf("the dump holds stage '%s', expected '%s'\n", head, want_head); return false; }
    int wrong = 0;
    for (int s = 0; s < 56; s = s == 11 ? 44 : s + 1)
        for (int w = 0; w < 256; w++) {
            uint32_t want[8];
            dump.read((char*)want, 32);
            const uint32_t* got = slice_word(s, w);
            if (memcmp(want, got, 32) && wrong++ < 8) {
                printf("%s %d: slice %d word %d:\n  got ", name.c_str(), (int)layer, s, w);
                for (int i = 0; i < 8; i++) printf(" %08x", got[i]);
                printf("\n  want");
                for (int i = 0; i < 8; i++) printf(" %08x", want[i]);
                printf("\n");
            }
        }
    if (wrong) printf("%s %d: %d words differ\n", name.c_str(), (int)layer, wrong);
    return !wrong;
}

static bool run(const Step& step, uint64_t position, uint64_t token, vector<vector<uint8_t>>& kept) {
    Stage& st = stages[step.name];
    vector<uint64_t> in;
    for (auto& t : st.in) for (uint64_t a : t.addresses(step.layer, position, token)) in.push_back(a);
    struct Out { bool host; int lane; uint64_t a; };
    vector<Out> out;
    for (auto& t : st.out) {
        if (t.host) { out.push_back({true, -1, 0}); out.push_back({true, -1, 0}); continue; }       // a token: two bytes
        for (uint64_t a : t.addresses(step.layer, position, token)) out.push_back({false, t.lane ? (int)(t.counter(position, token) % 32) : -1, a});
    }
    for (size_t i = 0; i < st.text.size();) {
        top->load_valid = 1;
        top->load_queue = st.text[i].first;
        top->load_unit = st.text[i].second;
        top->eval();
        if (top->load_ready) i++;
        clock_();
    }
    top->load_valid = 0;
    top->start = 1;
    clock_();
    top->start = 0;
    size_t sent = 0, got = 0;
    uint64_t quiet = 0;
    for (uint64_t c = 0;; c++) {
        bool give = sent < in.size() && (sent + 1 < in.size() || c >= delay_last) && (!gaps || random32() % 4);
        bool take = !gaps || random32() % 4;
        top->in_valid = give;
        if (give) memcpy(top->in_data.data(), &ddr[in[sent] * 32], 32);
        top->out_ready = take;
        top->clk = 0;
        top->eval();
        bool taken = give && top->in_ready, given = take && top->out_valid;
        if (given) {
            if (got >= out.size()) { printf("%s: too many vectors sent\n", step.name.c_str()); return false; }
            const uint8_t* v = (const uint8_t*)top->out_data.data();
            Out o = out[got++];
            if (o.host) kept.push_back(vector<uint8_t>(v, v + 32));
            else if (o.lane >= 0) ddr[o.a * 32 + o.lane] = v[o.lane];
            else memcpy(&ddr[o.a * 32], v, 32);
        }
        st.cycles += top->cycle_end;
        quiet = top->cycle_end ? 0 : quiet + 1;
        top->clk = 1;
        top->eval();
        sent += taken;
        st.clocks++;
        if (top->error) { printf("%s %d: error %02x after %llu clocks\n", step.name.c_str(), (int)step.layer, top->error, (unsigned long long)c); return false; }
        if (quiet > 20000) { printf("%s %d: no cycle ended for %llu clocks\n", step.name.c_str(), (int)step.layer, (unsigned long long)quiet); return false; }
        if (top->done && got == out.size() && !top->out_valid) break;
    }
    top->in_valid = 0;
    st.runs++;
    if (sent != in.size()) { printf("%s: %zu vectors left\n", step.name.c_str(), in.size() - sent); return false; }
    return true;
}

int main(int argc, char** argv) {
    context.commandArgs(argc, argv);
    vector<string> args;
    long limit = -1;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--check") { dump.open(argv[++i], std::ios::binary); check = true; }
        else if (a == "--stages") limit = atol(argv[++i]);
        else if (a == "--delay-last") delay_last = std::stoull(argv[++i]);
        else if (a == "--gaps") { gaps = 1; noise = atoi(argv[++i]) * 2654435761u | 1; }
        else args.push_back(a);
    }
    load(args.at(0).c_str());
    std::ifstream image(args.at(1), std::ios::binary);
    ddr.assign(std::istreambuf_iterator<char>(image), {});
    size_t count = atol(args.at(2).c_str());
    vector<uint64_t> tokens;
    for (size_t i = 3; i < args.size(); i++) tokens.push_back(atol(args[i].c_str()));
    size_t given = tokens.size();
    top = new Vtang_core{&context};
    top->reset = 1;
    for (int i = 0; i < 4; i++) clock_();
    top->reset = 0;
    vector<vector<uint8_t>> kept;
    bool good = run(boot.at(0), 0, 0, kept);
    for (size_t p = 0; good && limit && p < given - 1 + count; p++) {
        kept.clear();
        for (auto& step : p + 1 < given ? prompt_steps : generate_steps) {
            good = run(step, p, tokens[p], kept) && (!check || compare(step.name, step.layer));
            if (!good || !--limit) break;
        }
        if (kept.size() == 2) { tokens.push_back(kept[0][0] | kept[1][0] << 8); printf("token %d\n", (int)tokens.back()); fflush(stdout); }
    }
    printf("%-14s %6s %12s %12s\n", "stage", "runs", "cycles", "clocks");
    uint64_t clocks = 0, cycles = 0;
    for (auto& [name, st] : stages) if (st.runs) {
        printf("%-14s %6llu %12.0f %12.0f\n", name.c_str(), (unsigned long long)st.runs, (double)st.cycles / st.runs, (double)st.clocks / st.runs);
        clocks += st.clocks; cycles += st.cycles;
    }
    printf("total %llu cycles, %llu clocks\n%s\n", (unsigned long long)cycles, (unsigned long long)clocks, good ? "passed" : "FAILED");
    return !good;
}
