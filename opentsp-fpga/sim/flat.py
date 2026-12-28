# SPDX-License-Identifier: Apache-2.0
"""Writes a program.json as plain text for the C++ benches.   usage: flat.py PACKAGE_DIR > FILE

stage NAME / queue NUMBER UNIT... / in TRANSFER / out TRANSFER | host, then the step lists: boot, prompt, generate NAME LAYER...
A TRANSFER is: base, layer, index (0 none, 1 position, 2 token), the two row strides, lane, then (count, stride) pairs."""
import json
import os
import sys


def transfer(t):
    levels = [x for lv in t["levels"] for x in lv]
    return " ".join(map(str, [t["base"], t["layer"], {None: 0, "position": 1, "token": 2}[t["index"]], *t["row"], int(t["lane"]), *levels]))


def main(package):
    with open(os.path.join(package, "program.json")) as f:
        program = json.load(f)
    for name, st in program["stages"].items():
        print("stage", name)
        for q, units in st["images"].items():
            print("queue", q, *(f"{u:x}" for u in units))
        for t in st["in"]:
            print("in", transfer(t["transfer"]))
        for t in st["out"]:
            print("out", transfer(t["transfer"]) if t["transfer"] else "host")
    print("boot", *program["boot"])
    for steps in ("prompt", "generate"):
        print(steps, *(f"{n} {layer}" for n, layer in program[steps]))


if __name__ == "__main__":
    main(sys.argv[1])
