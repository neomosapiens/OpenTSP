# SPDX-License-Identifier: Apache-2.0
"""FPGA clocks of the TinyStories program under the microarchitecture of docs/fpga-prototype.md, counted on the actual schedule.

usage: clocks.py [DDR_EFFICIENCY] [CLOCK_MHZ]

An architectural cycle takes one clock, or as many as its busiest shared resource needs:
  - a stream register bank serves one read and one write per clock; bank = (stream + gap - cycle) mod 4;
  - the VXM passes the 32 lanes of a vector in 4 clocks, the transcendental unit in 32;
  - the operand reads of ABC and IWS use idle ports and are not counted here (docs, section 6.2).
A stage that streams from DDR lasts at least as long as its transfer at DDR_EFFICIENCY vectors per clock. Loading the queues and
filling the ingress FIFO come on top. This is a model of a design, not a measurement.
"""
import collections
import sys

import tinystories
from stage import PROFILE

LANE_CLOCKS = 4
SLOW = ("exp", "tanh", "rsqrt", "log")
RESTART = 32                                            # restart, start doorbell and pipeline fill


def core(st):
    """(architectural cycles, clocks) of a stage."""
    reads, writes, vxm = (collections.defaultdict(collections.Counter) for _ in range(3))
    last = PROFILE.layout["mxm_in_gap"]
    for kind, cycle, _, stream, g in st.ports:
        if kind == "r" and g != last:
            reads[cycle][(stream + g - cycle) % 4] += 1
        if kind == "w":
            writes[cycle][(stream + g - cycle) % 4] += 1
    for q in range(88, 104):
        lines = st.text.get(q, {})
        for c, text in lines.items():
            if text.startswith("repeat"):
                continue
            n = 1 + (int(lines[c + 1].split()[1].strip(","), 16) if lines.get(c + 1, "").startswith("repeat") else 0)
            for i in range(n):
                vxm[c + i]["slow" if text.split(".")[0] in SLOW else "fast"] += 1
    clocks = 0
    for c in set(reads) | set(writes) | set(vxm):
        ports = max([1, *reads[c].values(), *writes[c].values()])
        clocks += max(ports, LANE_CLOCKS * vxm[c]["fast"], 32 * vxm[c]["slow"]) - 1
    if st.name == "head":                               # three operations, later two, on every row group (kernels.best_of_groups)
        clocks += tinystories.GROUPS * (3 * LANE_CLOCKS - 1 + 2 * LANE_CLOCKS - 1)
    return st.end + 1, st.end + 1 + clocks


def main(efficiency=0.75, mhz=100.0):
    efficiency, mhz = float(efficiency), float(mhz)
    distinct, prompt, generate = tinystories.stages()
    table = {}
    for st in distinct:
        cycles, clocks = core(st)
        vectors = sum(n for _, n, _ in st.host_in)
        sent = sum(n for _, n, _ in st.host_out)
        units = sum(map(len, st.image().values()))
        load = units / 8 / efficiency + RESTART + min(vectors, 256) / efficiency
        table[st.name] = cycles, clocks, vectors, sent, max(clocks, vectors / efficiency) + load
    print(f"{'stage':14}{'runs':>5}{'cycles':>9}{'clocks':>9}{'ratio':>7}{'in':>8}{'out':>5}{'with DDR':>10}{'share':>8}")
    runs = collections.Counter(name for name, _ in generate)
    whole = sum(runs[n] * table[n][4] for n in runs)
    for name, (cycles, clocks, vectors, sent, spent) in table.items():
        print(f"{name:14}{runs[name]:5}{cycles:9}{clocks:9}{clocks / cycles:7.2f}{vectors:8}{sent:5}{spent:10.0f}{runs[name] * spent / whole:8.1%}")
    for title, steps in (("generate", generate), ("prompt", prompt)):
        clocks = sum(table[n][4] for n, _ in steps)
        print(f"{title}: {clocks:.0f} clocks, {clocks / mhz / 1000:.2f} ms, {mhz * 1e6 / clocks:.1f} tokens/s at {mhz:g} MHz and "
              f"{efficiency:.0%} of the DDR peak; core alone {sum(table[n][1] for n, _ in steps)} clocks")


if __name__ == "__main__":
    main(*sys.argv[1:])
