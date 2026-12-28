// SPDX-License-Identifier: Apache-2.0
// Runs the board's logic from its serial line, with a model of the DDR memory behind the vector port.
//   board IMAGE HEADER [OPTIONS] COUNT TOKEN...     generates COUNT tokens
//   board IMAGE --serial [OPTIONS]                  connects the serial line to standard input and output, for host/tang.py
// Options: --efficiency PERCENT, --latency CLOCKS, --seed N, --flip VECTOR, --stuck VECTOR, --lose BYTE, --expect TOKEN,TOKEN...
// The memory accepts a request in PERCENT of the clocks at random and answers reads in order after CLOCKS. In the first form, a few
// vectors are written and read back over the serial line before the run, past the end of the image. --flip inverts bit 6 of byte 1 of
// a vector of the image, for an adverse control of --expect; --stuck does so whenever the vector is written. --lose drops one byte that
// the host sends, counted from zero.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <poll.h>
#include <unistd.h>
#ifdef BOARD_TOP                                                                   // board/top.sv with sim/gowin_model.sv
#include "Vtang138k_top.h"
#include "Vtang138k_top___024root.h"
typedef Vtang138k_top Board;
#define rx uart_rx
#define tx uart_tx
#else
#include "Vtang_board.h"
typedef Vtang_board Board;
#endif
#include "verilated.h"

static VerilatedContext context;
static Board* top;
static std::vector<uint8_t> memory;
static uint32_t noise = 1, percent = 75, latency = 40;
static uint64_t now = 0, reads = 0, writes = 0;
static long stuck = -1, lose = -1;
struct Read { uint64_t at; std::vector<uint8_t> data; };
static std::deque<Read> reading;
static std::deque<uint8_t> to_board, from_board;

static uint32_t random32() { noise ^= noise << 13; noise ^= noise >> 17; noise ^= noise << 5; return noise; }

// The host's end of the serial line, DIVISOR clocks per bit.
static void serial() {
    static int tx_bit = 0, tx_wait = 0, rx_bit = 0, rx_wait = 0;
    static uint32_t tx_shift = ~0u, rx_shift = 0;
    if (tx_wait) tx_wait--;
    else {
        if (tx_bit) { tx_shift = tx_shift >> 1 | 1u << 31; tx_bit--; }
        if (!tx_bit && !to_board.empty()) { tx_shift = ~0u << 9 | to_board.front() << 1; to_board.pop_front(); tx_bit = 10; }
        tx_wait = tx_bit ? DIVISOR - 1 : 0;
    }
    top->rx = tx_bit ? tx_shift & 1 : 1;
    if (!rx_bit) { if (!top->tx) { rx_bit = 1; rx_wait = DIVISOR + DIVISOR / 2; } }
    else if (--rx_wait == 0) {
        if (rx_bit <= 8) rx_shift = rx_shift >> 1 | (top->tx ? 0x80 : 0);
        rx_wait = DIVISOR;
        if (rx_bit++ == 9) { from_board.push_back(rx_shift); rx_bit = 0; }
    }
}

#ifdef BOARD_TOP
static auto& ddr() { return top->rootp->tang138k_top__DOT__u_ddr3__DOT__mem; }
static int lights() { return ~top->led & 15; }
static void clock_() {
    serial();
    top->sys_clk = 0;
    top->eval();
    top->sys_clk = 1;
    top->eval();
    now++;
}
static void begin() {
    for (size_t i = 0; i < memory.size() / 32; i++) memcpy(ddr()[i].data(), &memory[32 * i], 32);
    top->rst_n = 0;
    for (int i = 0; i < 8; i++) clock_();
    top->rst_n = 1;
    for (int i = 0; i < (1 << 21) && !(lights() & 1); i++) clock_();
    if (!(lights() & 1)) { fprintf(stderr, "memory not ready after reset\n"); exit(1); }
    for (int i = 0; i < 32; i++) clock_();
}
#else
static int lights() { return top->lights; }
static void clock_() {
    serial();
    top->mem_ready = random32() % 100 < percent;
    top->mem_got = !reading.empty() && reading.front().at <= now;
    if (top->mem_got) { memcpy(top->mem_got_data.data(), reading.front().data.data(), 32); reading.pop_front(); }
    top->clk = 0;
    top->eval();
    if (top->mem_valid && top->mem_ready) {
        uint64_t a = (uint64_t)top->mem_address * 32;
        if (a + 32 > memory.size() && lose >= 0) {                           // a lost byte may turn anything into an address
            if (!top->mem_write) reading.push_back({now + latency, std::vector<uint8_t>(32)});
        } else if (a + 32 > memory.size()) { printf("address %x is outside the memory\n", (unsigned)top->mem_address); exit(1); }
        else if (top->mem_write) {
            const uint8_t* d = (const uint8_t*)top->mem_data.data();
            for (int i = 0; i < 32; i++) if (top->mem_bytes >> i & 1) memory[a + i] = d[i];
            if (top->mem_address == stuck) memory[a + 1] ^= 0x40;
            writes++;
        } else {
            reading.push_back({now + latency, {memory.begin() + a, memory.begin() + a + 32}});
            reads++;
        }
    }
    top->clk = 1;
    top->eval();
    now++;
}

static void begin() {
    top->mem_present = 1;
    top->reset = 1;
    for (int i = 0; i < 8; i++) clock_();
    top->reset = 0;
}
#endif

static uint8_t receive() {
    // Includes prefill before the first token. Preserve the short watchdog for
    // status and memory transactions, and bound a stuck generation as well.
    uint64_t begin_wait = now;
    bool generating = false;
    for (; from_board.empty(); clock_()) {
        generating |= (lights() & 4) != 0;
        if (now - begin_wait > (generating ? 8192000000ULL : 8000000ULL)) {
            printf("no answer from the board; lights %x\nFAILED\n", lights());
            exit(1);
        }
    }
    uint8_t b = from_board.front();
    from_board.pop_front();
    return b;
}
static uint64_t receive(int n) { uint64_t v = 0; for (int i = 0; i < n; i++) v |= (uint64_t)receive() << 8 * i; return v; }
static void send(uint64_t v, int n) { for (int i = 0; i < n; i++) to_board.push_back(v >> 8 * i); }
static void expect(const char* what, uint64_t got, uint64_t want) {
    if (got != want) { printf("%s: %llx, expected %llx\nFAILED\n", what, (unsigned long long)got, (unsigned long long)want); exit(1); }
}

// Standard input and output are the serial line. Time stands still when nothing has happened for longer than the board waits for a byte.
static int bridge() {
    const uint64_t still = 20000;
    long received = 0;
    uint64_t busy = now;
    bool open = true;
    while (true) {
        if (now % 1024 == 0 || now - busy > still) {
            pollfd p{0, POLLIN, 0};
            bool idle = now - busy > still;
            if (idle && !open) return 0;
            if (open && poll(&p, 1, idle ? -1 : 0) > 0) {
                uint8_t buffer[4096];
                ssize_t n = read(0, buffer, sizeof buffer);
                if (n <= 0) open = false;
                else for (ssize_t i = 0; i < n; i++) if (received++ != lose) to_board.push_back(buffer[i]);
                busy = now;
            }
        }
        if (!to_board.empty() || lights() & 4) busy = now;
#ifndef BOARD_TOP
        // A long C command reads DDR without setting the inference-running LED.
        if (top->mem_valid || !reading.empty()) busy = now;
#endif
        clock_();
        if (!from_board.empty()) {
            if (write(1, &from_board.front(), 1) != 1) return 0;
            from_board.pop_front();
            busy = now;
        }
    }
}

int main(int argc, char** argv) {
    std::vector<std::string> args;
    long flip = -1;
    bool pipe = false;
    std::string expected, found;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--efficiency") percent = atoi(argv[++i]);
        else if (a == "--latency") latency = atoi(argv[++i]);
        else if (a == "--seed") noise = atoi(argv[++i]) * 2654435761u | 1;
        else if (a == "--flip") flip = atol(argv[++i]);
        else if (a == "--stuck") stuck = atol(argv[++i]);
        else if (a == "--lose") lose = atol(argv[++i]);
        else if (a == "--expect") expected = argv[++i];
        else if (a == "--serial") pipe = true;
        else args.push_back(a);
    }
    std::ifstream f(args.at(0), std::ios::binary);
    memory.assign(std::istreambuf_iterator<char>(f), {});
    uint32_t spare = memory.size() / 32;
    memory.resize(memory.size() + 32 * 16);
    if (flip >= 0) memory[flip * 32 + 1] ^= 0x40;
    top = new Board{&context};
    top->rx = 1;
    begin();
    for (int i = 0; i < 100 * DIVISOR; i++) clock_();
    from_board.clear();                                                      // the line's state before the reset

    if (pipe) return bridge();

    uint32_t sum = 0, header = atol(args.at(1).c_str());
    std::vector<uint32_t> words;
    send('W', 1); send(spare, 4); send(3, 4);
    for (int i = 0; i < 24; i++) {
        words.push_back(random32());
        send(words.back(), 4);
        sum = (sum << 1 | sum >> 31) + words.back();
    }
    expect("store", receive(), 'K');
    expect("checksum", receive(4), sum);
    send('R', 1); send(spare, 4); send(3, 4);
    for (uint32_t w : words) expect("read back", receive(4), w);
    send('S', 1);
    expect("status", receive(3), 0x040053);

    size_t limit = atol(args.at(2).c_str());
    send('G', 1); send(header, 4); send(args.size() - 3, 2); send(limit, 2);
    for (size_t i = 3; i < args.size(); i++) send(atol(args[i].c_str()), 2);
    printf("tokens");
    uint64_t start = now;
    while (true) {
        uint8_t b = receive();
        if (b == 'D') break;
        expect("answer", b, 'T');
        std::string token = std::to_string(receive(2));
        printf(" %s", token.c_str());
        found += (found.empty() ? "" : ",") + token;
        fflush(stdout);
    }
    uint64_t clocks = receive(5), cycles = receive(4);
    printf("\n%llu clocks, %llu cycles; %llu vectors read, %llu written; %llu clocks outside\n", (unsigned long long)clocks, (unsigned long long)cycles,
           (unsigned long long)reads, (unsigned long long)writes, (unsigned long long)(now - start));
    send('S', 1);
    expect("status", receive(3), 0x050053);
    if (!expected.empty() && found != expected) { printf("expected %s\nFAILED\n", expected.c_str()); return 1; }
    printf("passed\n");
}
