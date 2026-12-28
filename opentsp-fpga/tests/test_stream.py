# SPDX-License-Identifier: Apache-2.0
"""The second Read targets the first Read's stream diagonal, but not until after its consumer.
A host Rx between issue and consumption must be safe under arbitrary physical stalls. Exercise
both sides of each address wrap with the same legal schedule. Requires sim/build.sh binaries."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

FPGA = Path(__file__).resolve().parents[1]
ISS = Path(os.environ.get("TANG_SIM", FPGA.parent / "target/release/tang-sim"))


# Boot fills slices 8 and 44 with 0x11 and 0x22. Read at 0,8 and Write at 12,20.
# The control uses E:1 for the second pair. Report returns the two low bytes.
def package(d: Path, separate: bool, count: int, shift: int) -> None:
    def inbound(cycle: int, base: int, n: int) -> dict:
        t = dict(base=base, levels=[[n, 1]], layer=0, index=None, row=[0, 0], lane=False)
        return dict(cycle=cycle, vectors=n, transfer=t)

    def stage(words: dict, reads: list, writes: list) -> dict:
        return {"images": words, "in": reads, "out": writes}

    plane = 0x04000000 if separate else 0
    first = [inbound(1, 2, 1)] if count == 2 else []
    receive = [1, 0x51406400, 8, 0x51406000] if count == 2 else [10, 0x51406000]
    stages = {
        "boot": stage({8: [13, 0x10400000, 0x60000000], 44: [22, 0x10400000, 0x60000000],
                       128: [0x51406000, 0xc00010]}, [inbound(0, 0, 2)], []),
        "copy": stage({0: [12, 0x10400001, 0], 8: [0x10000000, 0], 44: [8, 0x10000000, plane],
                       52: [20, 0x10400001, plane], 128: receive}, first + [inbound(10, 2, 1)], []),
        "report": stage({0: [7, 0x10000001, 0x80000000], 52: [0x10000001, 0x80000000],
                         126: [31, 0x51808000, 0xc00010]}, [], [dict(cycle=31, vectors=2, transfer=None)]),
    }
    if shift:
        for seq in stages["copy"]["images"].values():
            if seq[0] < (1 << 16):
                seq[0] += shift
            else:
                seq.insert(0, shift)
        for transfer in stages["copy"]["in"]:
            transfer["cycle"] += shift
    steps = [["copy", 0], ["report", 0]]
    data = dict(stages=stages, boot=["boot", 0], prompt=steps, generate=steps, positions=1)
    (d / "program.json").write_text(json.dumps(data))
    (d / "ddr.bin").write_bytes(b"".join(bytes([v]) * 32 for v in (0x11, 0x22, 0x33)) + bytes(32 * 64 * 12))


def invoke(*args) -> str:
    r = subprocess.run([str(x) for x in args], capture_output=True, text=True, timeout=90)
    if r.returncode:
        raise RuntimeError(f"{r.args} rc={r.returncode}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def token(s: str) -> int:
    m = re.search(r"^tokens (\d+)$", s, re.M)
    if not m:
        raise RuntimeError(s)
    return int(m[1])


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = Path(os.environ["TANG_RTL_BUILD"]).resolve()

    def run_case(self, d, shift, count, separate):
        package(d, separate, count, shift)
        dump, flat = d / "sram.bin", d / "program.txt"
        reference = invoke(ISS, FPGA / "config/tang138k.json", d, "--dump", dump, 1, 0)
        expected = token(reference)
        cycles = int(re.search(r"^total .*cycles: (\d+)", reference, re.M)[1])
        self.assertEqual(cycles, 76 + shift)
        self.assertEqual(expected, 0x2211)
        flat.write_text(invoke(sys.executable, FPGA / "sim/flat.py", d))
        for name, delay in (("core", 160), ("cells", 4096)):
            result = invoke(self.tools / name, flat, d / "ddr.bin", "--check", dump, "--delay-last", delay, 1, 0)
            self.assertIn("passed", result)
            self.assertIn(f"token {expected}\n", result)
            self.assertIn(f"total {cycles} cycles,", result)

        if not shift:
            invoke(sys.executable, FPGA / "program/image.py", d)
            header = json.loads((d / "image.json").read_text())["header"]
            for name, delay in (("board", 0), ("board", 30), ("board", 35), ("top", 0)):
                options = ["--latency", delay, "--efficiency", 100] if delay else []
                result = invoke(self.tools / name, d / "image.bin", header, *options, 1, 0)
                self.assertIn("passed", result)
                self.assertEqual(token(result), expected)
                self.assertIn(f", {cycles} cycles;", result)

    def test_same_diagonal(self):
        for shift in (0, 1, 15, 31, 47, 48, 49, 60, 63, 64, 91, 120, 191, 192):
            for count in (1, 2):
                for separate in (False, True) if not shift else (False,):
                    with self.subTest(shift=shift, count=count, separate=separate), tempfile.TemporaryDirectory() as work:
                        self.run_case(Path(work), shift, count, separate)


if __name__ == "__main__":
    unittest.main()
