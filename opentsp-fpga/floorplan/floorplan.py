# SPDX-License-Identifier: Apache-2.0
"""Pin the hard blocks of the synthesized datapath skeleton to the GW5AST-138C floorplan of docs/fpga-prototype.md.

usage: floorplan.py IN.json OUT.json   (Yosys netlist in, the same netlist with nextpnr BEL attributes out)

A tile is four lanes: 36 columns, 12 block RAMs per band. Superlane 0 uses bands 27 and 45, superlane 1 bands 63 and 81.
Bands 27 and 81 have fewer block RAMs; the five that do not fit per superlane go to bands 9 and 99.
"""
import json
import re
import sys

FIRST_COLUMN, TILE_COLUMNS, PITCH = 34, 36, 3
INNER, OUTER, SPILL, DSP_ROW = (45, 63), (27, 81), (9, 99), 54
OUTER_MISSING = {1, 4, 85, 88, 91, 94, 175, 178}      # block RAM sites that bands 27 and 81 lack


def site(cell, kind):
    """(column, row, BEL name) of a hard block, or None for a block that is left to the placer."""
    index = [int(i) for i in re.findall(r"\[(\d+)\]", cell)]
    if cell.startswith("fifo"):
        return FIRST_COLUMN - 12 + PITCH * (index[0] % 4), INNER[index[0] // 4], "BSRAM"
    if not cell.startswith("hf"):
        return None
    half, tile, *rest = index
    x, unit = FIRST_COLUMN + TILE_COLUMNS * tile, cell.split(".u.", 1)[1]
    if unit.startswith("srf"):                         # bank b, lane pair k
        return x + PITCH * (rest[0] + 8 * rest[1]), INNER[half], "BSRAM"
    if unit.startswith("wst"):
        return x + PITCH * (4 + rest[0]), INNER[half], "BSRAM"
    if unit.startswith("mem"):                         # bank b, slice pair s
        column = x + PITCH * (rest[0] + 4 * rest[1])
        return column, (SPILL if column in OUTER_MISSING else OUTER)[half], "BSRAM"
    if kind == "MULT12X12":
        return x + PITCH * (1 + rest[0] // 2 + 2 * half), DSP_ROW, f"MULT12X120{rest[0] % 2}"
    return None


def main(source, target):
    with open(source) as f:
        design = json.load(f)
    used = set()
    for name, cell in design["modules"]["top"]["cells"].items():
        if cell["type"] not in ("SDPX9B", "MULT12X12"):
            continue
        place = site(name, cell["type"])
        if place is None:
            continue
        if place in used:
            sys.exit(f"{name}: site {place} is taken")
        used.add(place)
        cell["attributes"]["BEL"] = "X{}Y{}/{}".format(*place)
    with open(target, "w") as f:
        json.dump(design, f)
    print(f"pinned {len(used)} blocks")


if __name__ == "__main__":
    main(*sys.argv[1:])
