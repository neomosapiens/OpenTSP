# SPDX-License-Identifier: Apache-2.0
"""Legal programs at the corners of the core's counters and of its state after a restart, on the RTL and on the instruction set
simulator: the same SRAM after every stage and the same total cycles. Random programs hardly ever get here.

    test_corners.py [--core SIMULATOR]

Needs Verilator and `cargo build --release -p tang-sim`. TANG_RTL_BUILD names a directory with the output of sim/build.sh."""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "program")]

import test_random                                                                      # noqa: E402
from kernels import load_maps, send                                                     # noqa: E402
from stage import ABC, ACC, DST, IWS, PRM, SHF, VXM, Arr, Op, Ref, Stage, delay, gap    # noqa: E402
from test_random import FINITE, MAP_SLICE, MAPS, NEAR                                    # noqa: E402

WEIGHTS, OPERAND = NEAR[:16], NEAR[16:18]
RESULT = (48, 49, 50, 51)


class Program(test_random.Program):
    """The random programs' data, with the given stages."""

    def __init__(self, stages):
        super().__init__(5, stages=0)
        for i, build in enumerate(stages):
            self.stages.append(Stage(f"corner{i}"))
            build(self, self.stages[-1])
        self.zones = [len(self.data)]
        send(self.stages[-1], Arr((8, 9), 0, 1), None)


def installs(p, o, cycle, n, period, word=FINITE):
    w = p.read(o, Ref(Arr(WEIGHTS, word, 1), 0, ((1, n),)), "W", IWS, cycle, period)
    w.streams = range(0, 16)
    o.unit((IWS,), cycle, lambda q: f"iw.f16 W:{w.base}", n, period)


def products(p, o, cycle, n, mode="replace", word=0):
    """n products in n cycles, and their accumulates as soon as possible."""
    x = p.read(o, Ref(Arr(OPERAND, FINITE, 1), 0, ((1, n),)), "W", ABC, cycle)
    x.streams = range(16, 32)
    o.unit((ABC,), cycle, lambda q: f"abc.f16 W:{x.base}", n)
    y = o.value("E", 4, gap(ACC, "E", "write"), cycle + delay("abc") + delay("acc"), n, op="acc")
    o.unit((ACC,), cycle + delay("abc"), lambda q: f"acc.f32 E:{y.base}, {mode}, 0", n)
    o.write(y, Ref(Arr(RESULT, word, 1), 0, ((1, n),)))


def matrix(n, mode="replace", word=0, after=0):
    """One matrix, n products in a row, and `after` installs of the next matrix right behind them."""
    def build(p, st):
        o, use = Op(), 3 + delay("iw")
        installs(p, o, 0, 4, 1)
        products(p, o, use, n, mode, word)
        if after:
            installs(p, o, use + n, after, 1, FINITE + 8)
        st.place(o)
    return build


def terminal_matrix(count, issue_product):
    """Readiness dates with no consumer do not postpone quiescence."""
    def build(p, st):
        o = Op()
        installs(p, o, 0, count, 1)
        if issue_product:
            cycle = count - 1 + delay("iw")
            x = p.read(o, Ref(Arr(OPERAND, FINITE, 1), 0, ((1, 1),)), "W", ABC, cycle)
            x.streams = range(16, 32)
            o.unit((ABC,), cycle, lambda q: f"abc.f16 W:{x.base}", 1)
        st.place(o)
    return build


def maps(p, st):
    load_maps(st, [(DST[0], m, m) for m in range(8)] + [(PRM[0], 8 + m, 8 + m) for m in range(8)], Arr((MAP_SLICE,), MAPS, 16))


def permute(p, st):
    o = Op()
    v = p.read(o, Ref(Arr((4,), FINITE, 1), 0, ((1, 1),)), "W", PRM[0], 0)
    w = o.value("E", 1, gap(PRM[0], "E", "write"), delay("permute"), 1, op="permute")
    o.unit(PRM, 0, lambda q: f"permute W:{v.base}, 0x9, E:{w.base}", 1)
    o.write(w, Ref(Arr((48,), 3, 1), 0, ((1, 1),)))
    st.place(o)


def distribute(p, st):
    o = Op()
    v = p.read(o, Ref(Arr((4,), FINITE, 1), 0, ((1, 1),)), "W", DST[0], 0)
    d = o.value("W", 1, gap(DST[0], "W", "write"), delay("distribute"), 1, op="distribute")
    o.unit(DST, 0, lambda q: f"distribute W:{v.base}, 0x3, W:{d.base}", 1)
    cycle = o.meet(d, SHF[0])
    w = o.value("E", 1, gap(SHF[0], "E", "write"), cycle + delay("shift"), 1, op="shift")
    o.unit(SHF, cycle, lambda q: f"shift W:{d.base}, up, 0x0, E:{w.base}", 1)
    o.write(w, Ref(Arr((48,), 3, 1), 0, ((1, 1),)))
    st.place(o)


def additions(*cycles):
    """An addition at each cycle, all from one queue."""
    def build(p, st):
        for i, cycle in enumerate(cycles):
            o = Op()
            a = p.read(o, Ref(Arr((0, 1, 2, 3), i, 1), 0, ((1, 1),)), "E", VXM[0], 0)
            w = o.value("E", 4, gap(VXM[0], "E", "write"), delay("add.i32"), 1, op="add.i32")
            o.unit(VXM[:1], 0, lambda q, a=a, w=w: f"add.i32 E:{w.base}, E:{a.base}, E:{a.base}", 1)
            o.write(w, Ref(Arr(RESULT, i, 1), 0, ((1, 1),)))
            st.place(o, cycle)
    return build


def waits(levels):
    """Reads in a nest whose every level waits as long as it can, and a write of its own for each value."""
    def build(p, st):
        first = delay("read") + gap(6, "W", "read") - gap(2, "W", "write")
        st.put(2, 0, "read 0x0, W:3, 0x0")
        for i in range(levels):
            for k, text in enumerate(("countdown 0xffff", "step 0x1", "iterations 0x2")):
                st.put(2, 1 + 3 * i + k, text)
        for i in range(2 ** levels):                        # as each level starts again, its wait comes on top
            cycle = sum(65535 * bin(k ^ (k + 1)).count("1") + 1 for k in range(i))
            st.put(6, first + cycle, f"write {0x80 + i:#x}, W:3, 0x0")
    return build


CORNERS = {
    "an accumulator is zero after a restart": [matrix(1), matrix(1, "accumulate", 4)],
    "a map is the identity after a restart": [maps, distribute, permute],
    "a map is the identity at first": [distribute, permute],
    "no consumer of a partial matrix": [terminal_matrix(1, False), additions(0)],
    "no consumer of a complete matrix": [terminal_matrix(4, False), additions(0)],
    "no consumer of a product": [terminal_matrix(4, True), additions(0)],
    "eight products at once": [matrix(8)],
    "as many products as the delay allows": [matrix(12)],
    "installs overtake waiting products": [matrix(3, after=4)],
    "installs overtake two waiting products": [matrix(2, after=4)],
    "a queue starts after 2^19 cycles": [additions(530000)],
    "a queue rests for more than 2^19 cycles": [additions(0, 530000)],
    "waits of two loop levels": [waits(2)],
    "waits of three loop levels": [waits(3)],
}


class Corners(unittest.TestCase):
    core = None

    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.scratch, tools = scratch.name, os.environ.get("TANG_RTL_BUILD") or os.path.join(scratch.name, "rtl")
        if cls.core is None:
            cls.core = os.path.join(tools, "core")
            if "TANG_RTL_BUILD" not in os.environ:
                subprocess.run(["bash", os.path.join(HERE, "..", "sim", "build.sh"), tools, "core"], check=True)

    def test_corners(self):
        for name, stages in CORNERS.items():
            with self.subTest(name):
                iss, rtl = test_random.run(Program(stages), self.core, self.scratch)
                self.assertEqual((iss.returncode, iss.stderr), (0, ""), "the program is not legal")
                self.assertEqual(rtl.returncode, 0, (rtl.stdout + rtl.stderr)[-1500:])
                self.assertEqual(*test_random.cycle_counts(iss, rtl))


if __name__ == "__main__":
    if "--core" in sys.argv:
        at = sys.argv.index("--core")
        Corners.core = sys.argv[at + 1]
        del sys.argv[at:at + 2]
    unittest.main()
