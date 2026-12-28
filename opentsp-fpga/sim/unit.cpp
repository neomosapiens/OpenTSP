// SPDX-License-Identifier: Apache-2.0
// Feeds one vector at a time from stdin (tang-vectors) into an arithmetic unit and compares its results.
// Build with -DUNIT=Vname -DINPUTS=n -DLATENCY=n; the unit has ports clk, in_ (INPUTS words) and r.
#include <cstdint>
#include <cstdio>
#include <deque>
#include <vector>
#include "verilated.h"
#define STR2(x) #x
#define STR(x) STR2(x)
#include STR(UNIT.h)

int main() {
    VerilatedContext context;
    UNIT unit{&context};
    struct Pending { std::vector<uint32_t> in; uint32_t want; bool real; };
    std::deque<Pending> pending;
    uint64_t checked = 0, wrong = 0;
    std::vector<uint32_t> word(INPUTS + 1);
    for (int drain = LATENCY; drain;) {
        bool real = fread(word.data(), 4, INPUTS + 1, stdin) == INPUTS + 1;
        if (!real) drain--;
        for (int i = 0; i < INPUTS; i++) unit.in_[i] = word[i];
        pending.push_back({{word.begin(), word.end() - 1}, word[INPUTS], real});
        unit.clk = 0; unit.eval();
        unit.clk = 1; unit.eval();
        const uint32_t result = unit.r;
#ifdef TWO_BEATS
        // A complete result appears on beat zero of the next pair after
        // the 14-clock pipeline has consumed beat one.
        unit.clk = 0; unit.eval();
        unit.clk = 1; unit.eval();
#endif
        if (pending.size() < LATENCY) continue;
        Pending p = pending.front();
        pending.pop_front();
        if (!p.real) continue;
        checked++;
        if (result != p.want && wrong++ < 12) {
            for (uint32_t v : p.in) printf("%08x ", v);
            printf(": %08x, expected %08x\n", result, p.want);
        }
    }
    printf("%llu vectors, %llu wrong\n", (unsigned long long)checked, (unsigned long long)wrong);
    return wrong || !checked;
}
