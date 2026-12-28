# SPDX-License-Identifier: Apache-2.0
"""The core RTL's queue generators against the instruction timeline of every TinyStories stage, and the RTL's constants against the
profile. Needs Verilator. The arithmetic units have their own check, sim/units.sh."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
RTL, SIM = os.path.join(HERE, "..", "rtl"), os.path.join(HERE, "..", "sim")
sys.path.insert(0, os.path.join(HERE, "..", "program"))

import timeline                                                                         # noqa: E402
import tinystories                                                                      # noqa: E402
from stage import ACC, DST, IWS, PROFILE, RX, SHF, TX, VXM, delay, gap                  # noqa: E402

FETCHES = ("head",)                                                                      # stages whose VXM text is fetched


def build(scratch, top, *options):
    out = os.path.join(scratch, top)
    subprocess.run(["verilator", "--cc", "--exe", "--build", "-O3", "--assert", "-Wall", "-Wno-PINCONNECTEMPTY", "-Wno-UNUSEDSIGNAL", "-Wno-UNUSEDPARAM",
                    "-Wno-DECLFILENAME", "-Wno-WIDTHEXPAND", f"-I{RTL}", "-Mdir", out, "--top-module", top, "-CFLAGS", f"-O2 -DUNIT=V{top}", "-o", top,
                    *options, *(os.path.join(RTL, f) for f in ("pick.sv", "iq_store.sv", top + ".sv")), os.path.join(SIM, "queues.cpp")],
                   check=True, capture_output=True)
    return os.path.join(out, top)


def events(binary, images):
    """For every image ({queue number in the generator: units}): the generator's sorted (cycle, entry) list."""
    text = "".join("".join(f"{q} {u:x}\n" for q, units in image.items() for u in units) + "end\n" for image in images)
    run = subprocess.run([binary], input=text, capture_output=True, text=True, check=True)
    out = [[]]
    for line in run.stdout.splitlines():
        a, b, *_ = line.split()
        if a == "end":
            out.append([])
        else:
            out[-1].append((int(a), int(b, 16)))
    return [sorted(x) for x in out[:-1]]


class Rtl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        distinct = tinystories.stages()[0]
        cls.stages = [tinystories.boot(distinct)[0]] + distinct

    def test_constants_follow_the_profile(self):
        with open(os.path.join(RTL, "tang.svh")) as f:
            got = {k: int(v) for k, v in re.findall(r"\b((?:D|GAP)_\w+) = (\d+)", f.read())}
        want = {"D_IW": delay("iw"), "D_MEM": delay("read"), "D_VXM": delay("add.f32"), "D_FUNC": delay("exp.f32"), "D_SXM": delay("distribute"),
                "D_CROSS": delay("shift"), "D_C2C": delay("pci_receive"), "D_ABC": delay("abc"), "D_ACC": delay("acc"),
                "D_FETCH": PROFILE.icu["fetch_latency"], "GAP_VXM": gap(VXM[0], "W", "read"), "GAP_MXM_IN": gap(IWS, "W", "read"),
                "GAP_ACC": gap(ACC, "E", "write"), "GAP_DST": gap(DST[0], "W", "read"), "GAP_TURN_IN": gap(SHF[0], "W", "read"),
                "GAP_TURN_OUT": gap(SHF[0], "E", "write"), "GAP_TX": gap(TX["W"], "W", "read"), "GAP_RX": gap(RX["E"], "E", "write"),
                "GAP_MEM_UP": gap(0, "E", "read"), "GAP_MEM_DOWN": gap(0, "W", "read")}
        self.assertEqual(got, want)

    def test_memory_references(self):
        binary = build(self.scratch.name, "mem_queues")
        for group in range(4):
            slices = [group + 4 * k for k in (0, 1, 2, 11, 12, 13)]
            images = [{i: st.image().get(s, []) for i, s in enumerate(slices)} for st in self.stages]
            for st, image, got in zip(self.stages, images, events(binary, images)):
                want = []
                for i, s in enumerate(slices):
                    for t, write, word, stream in timeline.references(image[i]):
                        diagonal = (gap(s, "EW"[stream >> 5], "read") - t - (0 if write else delay("read"))) % 64
                        want.append((t, write << 23 | i << 20 | word << 12 | (stream + diagonal & 3) << 10 | stream << 4 | diagonal >> 2))
                self.assertEqual(got, sorted(want), f"{st.name}, group {group}")

    def test_vector_instructions(self):
        binary = build(self.scratch.name, "unit_queues", "-GNQ=16")
        stages = [st for st in self.stages if st.name not in FETCHES]
        images = [{q - VXM[0]: units for q, units in st.image().items() if q in VXM} for st in stages]
        for st, image, got in zip(stages, images, events(binary, images)):
            want = sorted((t, t % 64 << 68 | q << 64 | high << 32 | low) for q, units in image.items()
                          for t, _, high, low in timeline.parcels(units))
            self.assertEqual(got, want, st.name)


if __name__ == "__main__":
    unittest.main()
