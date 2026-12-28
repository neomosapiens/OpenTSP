# SPDX-License-Identifier: Apache-2.0
"""The memory image that the board runs from: ddr.bin, then program.json in the format of rtl/tang_board.sv.

usage: image.py PACKAGE_DIR                writes image.bin and image.json there"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "host"))

from tang import checksum                                                               # noqa: E402

INDEX = {None: 0, "position": 1, "token": 2}
VECTOR = 32


def descriptor(t):
    """A DMA transfer (tinystories.desc), or None for the token that goes to the host: two vectors."""
    if t is None:
        return struct.pack("<8I", 1 << 29, 0, 0, 0, *[1 << 12] * 3, 2 << 12)
    levels = [(1, 0)] * (4 - len(t["levels"])) + [tuple(lv) for lv in t["levels"]]
    if len(levels) > 4 or any(count >= 1 << 20 or stride >= 1 << 12 for count, stride in levels) or max(t["base"], t["layer"], *t["row"]) >= 1 << 25:
        raise ValueError(f"the DMA engine cannot do {t}")
    return struct.pack("<8I", t["base"] | INDEX[t["index"]] << 26 | t["lane"] << 28, t["layer"], *t["row"],
                       *[count << 12 | stride for count, stride in levels])


def pad(data):
    return data + bytes(-len(data) % VECTOR)


def program(p, at, end_token=50256):
    """The program p as bytes for vector address `at`, and the address of its header."""
    out = bytearray()
    here = lambda: at + len(out) // VECTOR
    stages = {}
    for name, st in p["stages"].items():
        text = here()
        words = [w for q, units in st["images"].items() for w in (int(q) << 24 | len(units), *units)]
        out += pad(struct.pack(f"<{len(words)}I", *words))
        count = here() - text
        stages[name] = here()
        out += pad(struct.pack("<3I", text, count, len(st["in"]) | len(st["out"]) << 8))
        for t in st["in"] + st["out"]:
            out += descriptor(t["transfer"])
    lists = []
    for steps in ([p["boot"]], p["prompt"], p["generate"]):
        lists.append(here())
        out += pad(struct.pack(f"<{len(steps) + 1}I", *[1 << 31 | layer << 25 | stages[name] for name, layer in steps], 0))
    header = here()
    out += pad(struct.pack("<5I", *lists, p["positions"], end_token))
    return bytes(out), header


def main(package):
    with open(os.path.join(package, "ddr.bin"), "rb") as f:
        data = f.read()
    with open(os.path.join(package, "program.json")) as f:
        p = json.load(f)
    text, header = program(p, len(data) // VECTOR, p.get("end_token", 50256))
    with open(os.path.join(package, "image.bin"), "wb") as f:
        f.write(data + text)
    image = data + text
    meta = {"header": header, "positions": p["positions"], "vectors": len(image) // VECTOR,
            "checksum": checksum(image)}
    if "vocabulary" in p:
        meta["vocabulary"] = p["vocabulary"]
    if "kv_vectors" in p:
        # The cache is written by a running program. Check the immutable prefix and suffix on every launch.
        lo, hi = p["kv_vectors"]
        if not 0 < lo < hi <= len(data) // VECTOR:
            raise ValueError("invalid KV vector interval")
        meta["fixed"] = [[0, lo, checksum(image[:lo * VECTOR])],
                         [hi, meta["vectors"] - hi, checksum(image[hi * VECTOR:])]]
    with open(os.path.join(package, "image.json"), "w") as f:
        json.dump(meta, f)


if __name__ == "__main__":
    main(sys.argv[1])
