// SPDX-License-Identifier: Apache-2.0
// Loads queue text into one queue generator and prints its events: "cycle data" in hex. Input: lines "queue unit".
// Built with -DUNIT=Vmem_queues or -DUNIT=Vunit_queues. Several stages are separated by the line "end".
#include <cstdint>
#include <cstdio>
#include <vector>
#include "verilated.h"
#define STR2(x) #x
#define STR(x) STR2(x)
#include STR(UNIT.h)

template <class T> static void hex(const T& v) { printf("%016llx", (unsigned long long)v); }
template <std::size_t N> static void hex(const VlWide<N>& v) {
    for (int i = N - 1; i >= 0; i--) printf("%08x", v[i]);
}

int main() {
    VerilatedContext context;
    UNIT u{&context};
    auto clock = [&] { u.clk = 0; u.eval(); u.clk = 1; u.eval(); };
    u.reset = 1; clock(); clock(); u.reset = 0;
    char line[64];
    uint32_t seed = 1;
    while (true) {
        std::vector<std::pair<int, uint32_t>> text;
        bool any = false;
        while (fgets(line, sizeof line, stdin) && line[0] != 'e') {
            unsigned q, x;
            if (sscanf(line, "%u %x", &q, &x) == 2) text.push_back({q, x});
            any = true;
        }
        if (!any && feof(stdin)) return 0;
        for (auto [q, x] : text) { u.load_valid = 1; u.load_queue = q; u.load_unit = x; clock(); }
        u.load_valid = 0;
        u.restart = 1; clock(); u.restart = 0;
        long cycle = -1, clocks = 0, last = 0;
        while (true) {
            seed = seed * 1664525 + 1013904223;
            u.out_ready = (seed >> 28) != 0;
            clock();
            clocks++;
            if (clocks > 3000000 || u.error) { printf("%s\n", u.error ? "error" : "stuck"); return 1; }
            if (!u.out_valid) continue;
            cycle += u.out_wait;
            if (u.out_kind == 2) break;
            if (u.out_kind == 0) continue;
            printf("%ld ", cycle); hex(u.out_data); printf("\n");
            last = cycle;
        }
        printf("end %ld %ld\n", last, clocks);
    }
}
