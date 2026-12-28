# SPDX-License-Identifier: Apache-2.0
"""Summarize the Xlb3 Gowin placement export for the FPGA design guide.

Usage: python3 opentsp-site/placement.py BUILD/impl/pnr/tang138k.posp > placement.csv
The column is empty when the tool supplies only a row-local resource index.
"""
import csv
from pathlib import Path
import re
import sys

HEAD = ("kind", "row", "site", "side", "column", "owner", "instance")
LOCATION = re.compile(r"(\S+) PLACE_(BSRAM|DSP)_R(\d+)\[(\d+)\](?:\[([AB])\])?(?: //R(\d+)C(\d+)(?:\[\d+\])?)?")


def classify(name):
    if name.startswith("u_ddr3/"):
        # Only the controller hierarchy is needed for the board mapping.
        return "ddr", "u_ddr3"
    if name.startswith("u_bridge/"):
        return "bridge", name
    if name.startswith(("u_board/u_in/", "u_board/u_out/")):
        return "dma", name
    if name.startswith("u_board/u_core/"):
        part = name.split("/", 2)[2]
        if part.startswith("u_store/g_pair"):
            return "sram", name
        if part.startswith(("u_store/g_pending", "u_store/u_other/")):
            return "pending", name
        if part.startswith("u_store/g_parity"):
            return "committed", name
        if part.startswith("u_mxm/"):
            return "mxm", name
        if part.startswith("u_vxm/"):
            return "vxm", name
        if part.startswith(("u_ingress/", "egress_")):
            return "io", name
        if part.startswith("g_") and "_queues" in part:
            return "queues", name
    if name.startswith(("u_board/u_link/", "u_board/text_fifo_", "u_board/tokens_")):
        return "board", name
    raise ValueError(f"unclassified RTL instance {name}")


def collect(lines):
    locations = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        match = LOCATION.fullmatch(line)
        if match is None:
            raise ValueError(f"unexpected placement syntax {line}")
        name, kind, row, index, side, check_row, column = match.groups()
        key = int(row), kind, int(index), side or ""
        if check_row and check_row != row:
            raise ValueError(f"grid row disagreement for {name}")
        if key in locations:
            raise ValueError(f"duplicate placement {key}")
        locations[key] = (kind, int(row), int(index), side or "", column or "", *classify(name))
    if not locations:
        raise ValueError("empty placement")
    return [locations[k] for k in sorted(locations)]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rows = collect(Path(sys.argv[1]).read_text().splitlines())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEAD)
    writer.writerows(rows)
