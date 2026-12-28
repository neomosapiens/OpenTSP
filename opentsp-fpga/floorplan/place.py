# SPDX-License-Identifier: Apache-2.0
"""Pin the block RAMs of the synthesized prototype to the GW5AST-138C floorplan of docs/fpga-prototype.md.

usage: place.py IN.json OUT.json [MODULE]   (Yosys netlist in, the same netlist with nextpnr BEL attributes out)

Every block has a wanted position: that of the lanes whose bits it holds, or of the unit it belongs to. The blocks then take the
sites that make the sum of the distances small. DSP blocks are left to the placer, which cannot take positions for paired ones."""
import json
import re
import sys

FIRST_COLUMN, LANE = 34, 9                               # a tile is four lanes, 36 columns
COLUMNS = range(1, 179, 3)
OUTER = (1, 4, 85, 88, 91, 94, 175, 178)
MISSING = {9: (), 27: OUTER, 45: (1, 178), 63: (1, 178), 81: OUTER, 99: ()}      # columns without a block RAM in each band
SITES = [(c, r) for r, missing in MISSING.items() for c in COLUMNS if c not in missing]


def lane_position(byte, rows):
    """Bytes 0..15 lie in the upper half of the die, 16..31 in the lower half."""
    return FIRST_COLUMN + LANE * (byte % 16), rows[byte >= 16]


def wanted(name):
    """(column, row) for a block RAM. ram.sv and Yosys split a memory by bits: 18 to a block of 1024 words, 36 to one of 512."""
    piece = int((re.findall(r"g_part\[(\d+)\]", name) or [name.rsplit(".", 1)[1]])[0])
    if ".u_store.g_bank" in name:
        return lane_position((18 * piece + 9) / 8, (45, 63))
    if ".u_store.g_group" in name:
        return lane_position((36 * piece + 18) / 8, (27, 81))
    if ".u_mxm.u_weights" in name:
        return lane_position(min((36 * piece + 18) / 16, 31), (45, 63))
    if ".u_mxm." in name:
        return 106, 54
    if ".u_ingress" in name or ".egress" in name:
        return 16, 45 if piece < 4 else 63
    if ".u_func." in name:
        return 106, 99
    if "_queues" in name:
        return 90, 9
    return 16, 99                                        # board logic


def distance(a, b):
    return (abs(a[0] - b[0]) + abs(a[1] - b[1])) ** 1.5


def assign(blocks):
    """{block: site}, by placing blocks one by one and then moving or swapping while it helps."""
    want = {b: wanted(b) for b in blocks}
    free, at = set(SITES), {}
    for b in sorted(blocks, key=lambda b: min(distance(want[b], s) for s in SITES), reverse=True):
        at[b] = min(free, key=lambda s: (distance(want[b], s), s))
        free.remove(at[b])
    better = True
    while better:
        better = False
        for b in blocks:
            for s in sorted(free):
                if distance(want[b], s) < distance(want[b], at[b]) - 1e-6:
                    free.add(at[b])
                    free.remove(s)
                    at[b], better = s, True
            for c in blocks:
                now = distance(want[b], at[b]) + distance(want[c], at[c])
                if distance(want[b], at[c]) + distance(want[c], at[b]) < now - 1e-6:
                    at[b], at[c], better = at[c], at[b], True
    return at, sum(distance(want[b], at[b]) ** (1 / 1.5) for b in blocks) / len(blocks)


def main(source, target, module=None):
    with open(source) as f:
        design = json.load(f)
    module = module or next(n for n, m in design["modules"].items() if int(m.get("attributes", {}).get("top", "0"), 2))
    cells = design["modules"][module]["cells"]
    at, mean = assign(sorted(n for n, c in cells.items() if re.fullmatch(r"(DP|SDP|SP)(X9)?B?", c["type"])))
    for name, (column, row) in at.items():
        cells[name]["attributes"]["BEL"] = f"X{column}Y{row}/BSRAM"
    with open(target, "w") as f:
        json.dump(design, f)
    print(f"pinned {len(at)} block RAMs, on average {mean:.0f} sites from where they are wanted")


if __name__ == "__main__":
    main(*sys.argv[1:])
