# SPDX-License-Identifier: Apache-2.0
"""Propose placements for 16 staging slices using a legacy bank contention heuristic.

Run weight_map.py [SEED] [SECONDS] > candidate.json. Lower scores are a search hint.
Verify candidates on the ISS and timed RTL before adopting one. The current registered
operand and calendar ports can overlap traffic that the original scoring model serialized.
"""
import json
import math
import random
import sys
import time

from stage import IWS, RX, delay, gap

SLICES = [(h, quad, j) for h, quad, j in [("E", q, j) for q in range(3) for j in range(3)] + [("W", 0, 0), ("W", 0, 1), ("W", 1, 0),
          ("W", 1, 1), ("W", 1, 2), ("W", 2, 0), ("W", 2, 1)]]
SLACK, STEPS = 12, 15000


def cost(places, off):
    """Heuristic cost per 16 dates, or None for an invalid staging interval."""
    groups, write, read = ([[0] * 4 for _ in range(16)] for _ in range(3))
    for t in range(16):
        write[t][(24 + gap(RX["E"], "E", "write") - t - delay("pci_receive")) % 4] += 1
    for v, (h, quad, j) in enumerate(places):
        e, w = GAPS[h, quad]
        put = v + delay("pci_receive") + e - gap(RX["E"], "E", "write")
        get = off - delay("read") - (gap(IWS, "W", "read") - w)
        apart = get - put
        # after the first loop's five records; and the four words of a slice alternate between its banks
        if not 5 < apart < 64 or apart % 32 == 0:
            return None
        groups[put % 16][j] += 1
        groups[get % 16][j] += 1
        read[put % 16][(24 + e - put) % 4] += 1
        write[get % 16][(v + w - get - delay("read")) % 4] += 1
    clocks = [max(1, *g, *w, *r) for g, w, r in zip(groups, write, read)]
    lost = sum(clocks) - 16
    left, first, late = 8, gap(IWS, "W", "read") - off, 0
    for i in range(1, 33):
        t = (off + i) % 16
        a = (first + 2 * (8 - left)) % 4
        for _ in range(clocks[t]):
            if left and not read[t][a] and not read[t][(a + 1) % 4]:
                left -= 1
                a = (a + 2) % 4
        if not left:
            late = max(0, i - SLACK)
            break
    return lost + 2 * late + i / 100


GAPS = {(h, q): tuple(gap((44 if h == "E" else 0) + 4 * q, row, "read") for row in "EW") for h in "EW" for q in range(3)}


def search(seed, seconds):
    """Simulated annealing from random starts."""
    rng, best, end = random.Random(seed), None, time.monotonic() + seconds
    while best is None or time.monotonic() < end:
        off, places = rng.randrange(60, 100), SLICES[:]
        score = lambda p: 99 if (c := cost(p, off)) is None else c
        for _ in range(3000):                                                 # a feasible start
            rng.shuffle(places)
            now = score(places)
            if now < 99:
                break
        for i in range(STEPS):
            a, b = rng.sample(range(16), 2)
            places[a], places[b] = places[b], places[a]
            new = score(places)
            if new <= now or rng.random() < math.exp((now - new) / (1.01 - i / STEPS)):
                now = new
                if best is None or now < best[0]:
                    best = now, off, places[:]
            else:
                places[a], places[b] = places[b], places[a]
    return best


if __name__ == "__main__":
    score, off, places = search(int(sys.argv[1]) if len(sys.argv) > 1 else 103, float(sys.argv[2]) if len(sys.argv) > 2 else 100)
    print(f"{score:.2f} heuristic cost per 16 dates", file=sys.stderr)
    print(json.dumps({"off": off, "map": [[v, h, q, j] for v, (h, q, j) in enumerate(places)]}))
