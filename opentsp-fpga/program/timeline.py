# SPDX-License-Identifier: Apache-2.0
"""The instruction timeline of a queue image: which instruction a queue dispatches in which cycle, by the rules of
opentsp-arch-spec/docs/microarchitecture.md section 3. It is written from the text alone, without the scheduler that made the
image, and serves to check and debug the RTL's queue generators. Fetched text must be appended by the caller."""
from heapq import merge

SETTINGS = {5: "countdown", 6: "step", 11: "streamstep", 7: "iterations"}


def parcels(units):
    """(cycle, instruction, high unit, low unit) of every dispatch; the instruction is "repeat", "fetch" or "unit"."""
    t, i, free, last = -1, 0, 0, None
    nops = 0
    while i < len(units):
        u = units[i]
        i += 1
        if u >> 16 == 0:
            nops += u & 0xffff
            continue
        low = 0
        if u >> 28 & 7 in (1, 2, 4):
            low = units[i]
            i += 1
        t = max(t + 1 + nops, free)
        nops = 0
        kind = {3: "repeat", 4: "fetch"}.get(u >> 22 & 0x1ff, "unit")
        if kind == "repeat":
            n, period = u >> 4 & 0xfff, (u & 15) + 1
            first = max(t, last[0] + period)
            for k in range(n):
                yield first + k * period, *last[1:]
            last = (first + (n - 1) * period, *last[1:])
            free = last[0] + 1
        else:
            last = (t, kind, u, low)
            free = t + 1
            yield last


def references(units):
    """(cycle, write, word, row and stream) of every SRAM reference of a slice's queue, in time order."""
    loops, path = [], None
    for t, _, high, low in parcels(units):
        op = high >> 22 & 63
        if op < 2:
            path = {"t": t, "write": op, "word": high & 0xffff, "stream": low >> 26, "levels": []}
            loops.append(path)
            seen = 9
        else:
            name, value = SETTINGS[op], low >> 16 & 0xffff
            rank = list(SETTINGS.values()).index(name)
            if rank <= seen:
                path["levels"].append({"countdown": 0, "step": 0, "streamstep": 0, "iterations": 2})
            seen = rank
            path["levels"][-1][name] = max(value, 1) if name in ("countdown", "iterations") else value
    return merge(*(_walk(p) for p in loops), key=lambda e: e[0])


def _walk(p):
    levels, index = p["levels"], [0] * len(p["levels"])
    t, word, stream = p["t"], p["word"], p["stream"]
    while True:
        yield t, p["write"], word & 0xff, stream
        t += 1
        for i, lv in enumerate(levels):
            t += lv["countdown"]
            if index[i] + 1 < lv["iterations"]:
                index[i] += 1
                word, stream = word + lv["step"], stream & 32 | (stream + lv["streamstep"]) & 31
                break
            index[i] = 0
        else:
            return
