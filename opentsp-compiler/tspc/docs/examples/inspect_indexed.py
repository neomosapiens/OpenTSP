# SPDX-License-Identifier: Apache-2.0
"""Read an indexed TSPC package without connecting to a board or running code from it."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    state = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            state.update(chunk)
    return state.hexdigest()


def inspect(directory, stats=None):
    """Check recorded identities, header offsets, entry lists and optional ISS counters."""
    report = json.loads((directory / "lowering.json").read_bytes())
    require(report["route"] == "indexed-dma-v1" and report["plan"]["level"] == 4,
            "expected an indexed-dma-v1 package from scheduled IR-4")
    for name in ("image.bin", "image.json", "program.json", "flat", "ddr.bin"):
        require(digest(directory / name) == report["artifacts"][name], f"digest mismatch for {name}")
    image = json.loads((directory / "image.json").read_bytes())
    require(image == report["image"], "link metadata mismatch")
    program = json.loads((directory / "program.json").read_bytes())
    native = report["native_manifest"]
    require(native["ir_sha256"] == report["semantics"], "IR-4 identity mismatch")
    require(native["machine_sha256"] == report["machine"], "machine identity mismatch")
    sequence = program["generate"]
    require(program["prompt"] == sequence[:native["prefix"]], "unexpected prefill prefix")
    names = [name for name, _ in sequence]
    stages = native["stages"]
    require([s["name"] for s in stages] == names + [program["boot"][0]], "stage order mismatch")
    require(sum(s["last"] + 1 for s in stages[:-1]) == report["schedule_span"], "issue span mismatch")
    path = directory / "image.bin"
    require(path.stat().st_size == image["vectors"] * 32, "incorrect linked length")
    require((directory / "ddr.bin").stat().st_size == report["image_bytes"], "incorrect data length")
    with path.open("rb") as binary:
        binary.seek(image["header"] * 32)
        boot, prompt, generate, positions, stop = struct.unpack("<5I", binary.read(20))
        require(positions == image["positions"] == program["positions"], "position count mismatch")
        require(stop == program["end_token"] == report["plan"]["end_token"], "stop index mismatch")
        for offset, count in ((boot, 1), (prompt, native["prefix"]), (generate, len(names))):
            require(report["image_bytes"] <= offset * 32 < image["header"] * 32, "invalid list offset")
            binary.seek(offset * 32)
            words = struct.unpack(f"<{count + 1}I", binary.read((count + 1) * 4))
            require(all(w >> 31 for w in words[:-1]) and words[-1] == 0, "invalid list terminator")
    print(f"{report['profile']}  IR-4 r{native['revision']}  {image['vectors']} vectors")
    print(f"entry vectors  boot {boot}  prefill {prompt}  decode {generate}  header {image['header']}")
    print(f"stages  prefill {native['prefix']}  decode {len(names)}  refills {native['pages']}")
    print(f"schedule_span {report['schedule_span']}  image {report['artifacts']['image.bin']}")
    if stats is None:
        return
    rows = [line.split() for line in stats.read_text().splitlines() if line.strip()]
    require(names and len(rows) >= len(names), "no full decode step in the statistics")
    groups = defaultdict(lambda: [0, 0, 0, 0])
    for (name, layer), stage, row in zip(sequence, stages, rows[-len(names):]):
        require(len(row) == 5 and row[0] == name and int(row[1]) == layer, "different stage order in stats")
        totals = groups[stage["role"]]
        totals[0] += 1
        for i, value in enumerate(row[2:], 1):
            totals[i] += int(value)
    print("last decode   stages  cycles  reads  writes")
    for role, fields in groups.items():
        print(f"{role:12}", *fields)
    print(f"{'total':12}", *map(sum, zip(*groups.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--stats", type=Path, help="TSV from tang-sim for this package")
    args = parser.parse_args()
    try:
        inspect(args.package, args.stats)
    except (OSError, KeyError, TypeError, ValueError, IndexError, struct.error) as exc:
        print(f"inspect_indexed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
