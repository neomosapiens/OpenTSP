# SPDX-License-Identifier: Apache-2.0
"""Random programs on the core RTL and on the instruction set simulator: the same SRAM after every stage and the same total cycles. The TinyStories program uses
few of the types and conversions; these programs use every vector operation, type and conversion that the core has, chained operands,
random loop nests, maps, shifts, matrix products and host transfers, packed as densely as the scheduler can place them.

    test_random.py --core SIMULATOR [--seed N] [--count N] [--gaps N]     more programs than the test runs

Needs Verilator and `cargo build --release -p tang-sim`. TANG_RTL_BUILD names a directory with the output of sim/build.sh."""
import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "program")]

from kernels import load_maps, receive, send                                            # noqa: E402
from stage import ABC, ACC, DST, IWS, PRM, SHF, VXM, Arr, Op, Ref, ScheduleError, Stage, delay, gap       # noqa: E402
from test_program import PROFILE, SIM                                                   # noqa: E402
from tinystories import desc                                                            # noqa: E402

QUADS = [tuple(range(s, s + 4)) for s in (0, 4, 8, 44, 48, 52)]
SLICES = [s for q in QUADS for s in q]
WORDS = [*range(16), *range(128, 144)]                      # the words in use, in both banks
MAP_SLICE, MAPS = 46, 200
FINITE = 16                                                 # and 15 more words: f16 numbers that nothing replaces, for products
NEAR = [s for s in SLICES if gap(s, "W", "write") < gap(IWS, "W", "read")]       # upstream of the matrix unit
WIDTH = {"i8": 1, "u8": 1, "b8": 1, "e4m3": 1, "e5m2": 1, "f16": 2, "i16": 2, "u16": 2, "b16": 2, "i32": 4, "f32": 4, "u32": 4, "b32": 4}
ANY = list(WIDTH)
NUMBER = [t for t in ANY if t[0] != "b"]
INTEGER = [t for t in ANY if t[0] in "iu"]
SIGNED = ["i8", "i16", "i32", "f16", "f32", "e4m3", "e5m2"]
VECTOR_OPS = {                                              # operation: (types, operands)
    **{op: (NUMBER, 2) for op in ("add", "sub", "mul", "max", "min")},
    **{op + kind: (INTEGER, 2) for op in ("add", "sub", "mul") for kind in ("_sat", "_mod")},
    **{op: (INTEGER + ["b8", "b16", "b32"], 2) for op in ("and", "or", "xor")}, "not": (INTEGER + ["b8", "b16", "b32"], 1),
    **{op: (SIGNED, 1) for op in ("neg", "abs", "relu")}, "mask": (ANY, 2), "select": (ANY, 3),
    **{f"cmp.{mode}": (ANY, 2) for mode in ("eq", "ne")}, **{f"cmp.{mode}": (NUMBER, 2) for mode in ("lt", "le", "gt", "ge")},
    **{op: (["f32"], 1) for op in ("exp", "tanh", "rsqrt")}, **{f"reduce.{mode}": (NUMBER, 1) for mode in ("add", "max", "min")},
}
STAGES, OPERATIONS = 12, 40
ZONE = 64                                                   # DDR vectors that a stage may write


class Program:
    """A package of random stages. `used` counts what they contain."""

    def __init__(self, seed, stages=STAGES):
        self.rng, self.used = random.Random(seed), collections.Counter()
        self.data = []                                      # DDR vectors
        self.stages = [self.boot()]
        self.zones = [len(self.data) + i * ZONE for i in range(stages)]
        while len(self.stages) <= stages:
            self.stages.append(self.stage(len(self.stages) - 1))

    # -- operands
    def quad_words(self):
        """One vector of four byte planes, as a type would fill them, with many special values."""
        r = np.random.default_rng(self.rng.getrandbits(32))
        kind = self.rng.randrange(5)
        if kind == 0:
            v = r.integers(0, 2**32, 32, dtype=np.uint32)
        elif kind == 1:
            special = np.array([0, 1 << 31, 0x7f800000, 0xff800000, 0x7fc00000, 0x3f800000, 1, 0x7f7fffff, 0x42b17218], np.uint32)
            v = np.where(r.random(32) < 0.3, r.choice(special, 32), (r.standard_normal(32) * 8).astype(np.float32).view(np.uint32))
        elif kind == 2:
            special = np.array([0, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x3c00, 1, 0x7bff], np.uint16)
            v = np.where(r.random(64) < 0.3, r.choice(special, 64), (r.standard_normal(64) * 8).astype(np.float16).view(np.uint16))
        elif kind == 3:
            v = r.integers(-300, 300, 32, dtype=np.int32)
        else:
            v = r.choice(np.array([0, 1, 0x7f, 0x80, 0xff, 0x7e, 0x3c], np.uint8), 128)
        return [p.tobytes() for p in np.ascontiguousarray(v).view(np.uint8).reshape(32, 4).T]

    def finite(self):
        """Two vectors of f16 numbers, large and small, that keep a sum of products finite: elsewhere a NaN hides most of them."""
        r = np.random.default_rng(self.rng.getrandbits(32))
        v = (r.standard_normal(64) * 2.0 ** r.integers(-24, 7, 64)).astype(np.float16)
        return [p.tobytes() for p in np.ascontiguousarray(v).view(np.uint8).reshape(32, 4).T]

    def slices(self, width):
        """The slices of an operand's planes, in one hemisphere; usually those that hold whole values."""
        quad = self.rng.randrange(6)
        if self.rng.random() < 0.7:
            first = self.rng.randrange(0, 4, width)
            return QUADS[quad][first:first + width]
        return tuple(self.rng.sample(SLICES[quad // 3 * 12:][:12], width))

    def ref(self, width, n, slices=None, words=WORDS):
        """n references in a random loop nest."""
        while True:
            inner = self.rng.choice([k for k in range(1, n + 1) if n % k == 0])
            step = lambda: self.rng.choice([1, 1, 0, -1, 2, 3, 128, -127, 129])
            r = Ref(Arr(slices or self.slices(width), self.rng.choice(words), 1), 0, ((step(), inner), (step(), n // inner)))
            if all(r.arr.base + i in words for i in r.index()):
                return r

    # -- operations: each builds an Op, or raises ScheduleError when its random choices cannot work
    @staticmethod
    def read(o, r, row, queue, cycle, period=1):
        if any(gap(s, row, "write") >= gap(queue, row, "read") for s in r.arr.slices):
            raise ScheduleError("not upstream")
        return o.read(r, row, queue, cycle, period)

    def vector(self, o, cycle, n, chained=None):
        """One vector instruction at `cycle`, whose first operand may be the value of the one before; returns its own value."""
        op = self.rng.choice([*VECTOR_OPS, *["convert"] * 8])
        if op == "convert":
            t, kind = self.rng.choice(ANY), self.rng.choice(ANY)
            name, short, dst, count = f"convert.{t}.{kind}", f"conv_{t}_{kind}.{t}", WIDTH[kind], 1
            if self.rng.random() < 0.5 and f"conv_{t}_{kind}" in (
                    "conv_i8_f32", "conv_f32_i8", "conv_i8_f16", "conv_f16_i8", "conv_i8_i32", "conv_i32_i8", "conv_f16_f32", "conv_f32_f16"):
                name = short
        else:
            types, count = VECTOR_OPS[op]
            t = self.rng.choice(types)
            name, dst = f"{op}.{t}", WIDTH[t]
        operands, spot = [], self.rng.randrange(count)
        for i in range(count):
            if chained is not None and i == spot:
                if chained.width != WIDTH[t]:
                    raise ScheduleError("the chained value has another width")
                operands.append((chained, ".chain"))
            else:
                operands.append((self.read(o, self.ref(WIDTH[t], n), self.rng.choice("EW"), VXM[0], cycle), ""))
        row = self.rng.choice("EW")
        out = o.value(row, dst, gap(VXM[0], row, "write"), cycle + delay(name), n, op=name)
        queues = self.rng.sample(VXM, len(VXM))
        o.unit(queues, cycle, lambda q: f"{name} {row}:{out.base}, " + ", ".join(f"{v.row}:{v.base}{c}" for v, c in operands), n)
        o.names.append(name + (" chained" if chained else ""))
        return out, cycle + delay(name) + 1

    def store(self, o, v, n):
        for _ in range(8):
            r = self.ref(v.width, n)
            if all(gap(s, v.row, "read") > v.gap for s in r.arr.slices):
                return o.write(v, r)
        raise ScheduleError("no slices downstream")

    def vectors(self, o):
        n = self.rng.choice([1, 1, 2, 3, 4, 8])
        v, cycle = self.vector(o, 0, n)
        if self.rng.random() < 0.4:
            first = v
            if self.rng.random() < 0.5:
                self.store(o, first, n)
            v, _ = self.vector(o, cycle, n, first)
            first.last = max(first.last, first.gap + 1)
        self.store(o, v, n)

    def switch(self, o):
        """A shift or a permute, of a stored value or of a Distribute's result."""
        n, what = self.rng.choice([1, 2, 4, 8]), self.rng.choice(["shift", "permute"])
        queues = {"shift": self.rng.sample(SHF, len(SHF)), "permute": list(PRM)}[what]
        if self.rng.random() < 0.4:
            first, number = self.rng.sample(DST, len(DST)), self.rng.randrange(8)
            v = self.read(o, self.ref(1, n), "W", first[0], 0)
            w = o.value("W", 1, gap(first[0], "W", "write"), delay("distribute"), n, op="distribute")
            o.unit(first, 0, lambda q, v=v, w=w: f"distribute W:{v.base}, {number:#x}, W:{w.base}", n)
            o.names.append("distribute")
            v, cycle = w, o.meet(w, queues[0])
        else:
            v, cycle = self.read(o, self.ref(1, n), "W", queues[0], 0), 0
        w = o.value("E", 1, gap(queues[0], "E", "write"), cycle + delay(what), n, op=what)
        extra = f"{self.rng.choice(['up', 'down'])}, {self.rng.randrange(32):#x}" if what == "shift" else f"{8 + self.rng.randrange(8):#x}"
        o.unit(queues, cycle, lambda q: f"{what} W:{v.base}, {extra}, E:{w.base}", n)
        self.store(o, w, n)
        o.names.append(what)

    def product(self, o):
        """Matrices of 32 x 32 f16, one every 64 cycles, with one or two products each."""
        blocks, per = self.rng.choice([1, 2, 3]), self.rng.choice([1, 2])
        words = self.rng.choice([WORDS, *[range(FINITE, FINITE + 16)] * 5])
        w = self.read(o, self.ref(16, 4 * blocks, tuple(self.rng.sample(NEAR, 16)), words), "W", IWS, 0, 16)
        w.streams = range(0, 16)
        o.unit((IWS,), 0, lambda q: f"iw.f16 W:{w.base}", 4 * blocks, 16)
        fresh = [True, True]
        for b in range(blocks):
            use = 64 * b + 48 + delay("iw")
            x = self.read(o, self.ref(2, per, words=words), "W", ABC, use)
            x.streams = range(16, 32)
            o.unit((ABC,), use, lambda q, x=x: f"abc.f16 W:{x.base}", per)
            for j in range(per):
                a, cycle = self.rng.randrange(2), use + delay("abc") + 32 * j
                mode = "replace" if fresh[a] or self.rng.random() < 0.3 else "accumulate"
                fresh[a] = False
                y = o.value("E", 4, gap(ACC, "E", "write"), cycle + delay("acc"), 1, op="acc")
                o.unit((ACC,), cycle, lambda q, y=y, mode=mode, a=a: f"acc.f32 E:{y.base}, {mode}, {a}", 1)
                self.store(o, y, 1)
                o.names.append(mode)

    # -- stages
    def boot(self):
        st = Stage("boot")
        for quad in QUADS:
            for base in (0, 128):
                receive(st, [Arr(quad, base, 16)], desc(len(self.data), (64, 1)))
                for _ in range(16):
                    self.data += self.quad_words()
            receive(st, [Arr(quad, FINITE, 16)], desc(len(self.data), (64, 1)))
            for _ in range(16):
                self.data += self.finite()
        receive(st, [Arr((MAP_SLICE,), MAPS, 16)], desc(len(self.data), (16, 1)))
        for i in range(16):                                 # Distribute: any lane or none; Permute: no lane twice
            lanes = [self.rng.randrange(18) for _ in range(32)] if i < 8 else self.rng.sample(range(40), 32)
            self.data.append(bytes(lanes))
        return st

    def stage(self, number):
        """Random operations, each at the first cycle at which it fits, or some way behind."""
        st, last, moved = Stage(f"random{number}"), number == STAGES - 1, 0
        load_maps(st, [(q, m + 8 * (q in PRM), m + 8 * (q in PRM)) for q in (DST[0], PRM[0]) for m in range(8)],
                  Arr((MAP_SLICE,), MAPS, 16))
        used, products = collections.Counter(), 0
        for i in range(OPERATIONS):
            kind = self.rng.choices(["vectors", "switch", "product", "receive", "send"], [16, 5, 1 if products < 2 else 0, 1, 1])[0]
            for _ in range(200):
                at = self.rng.choice([0, max(0, st.end - self.rng.randrange(120))])
                o = Op()
                o.names = []
                try:
                    if kind in ("receive", "send"):
                        width, n = self.rng.choice([1, 2, 4]), self.rng.choice([1, 2, 4])
                        if last or moved + width * n > ZONE:
                            break
                        if kind == "receive":
                            base = self.rng.randrange((self.zones[number] if number else len(self.data)) - width * n)
                            word = self.rng.choice([w for w in WORDS if w + n - 1 in WORDS])
                            receive(st, [Arr(self.slices(width), word, n)], desc(base, (width * n, 1)), at)
                        else:
                            send(st, self.ref(width, n), desc(self.zones[number] + moved, (width * n, 1)))
                            moved += width * n
                        o.names = [kind]
                    else:
                        getattr(self, kind)(o)
                        st.place(o, max(at, getattr(st, "maps_ready", 0) if kind == "switch" else 0))
                        products += kind == "product"
                except ScheduleError:
                    continue
                used.update(o.names)
                break
        if last:
            send(st, Arr((0, 1), 0, 1), None)
        try:
            st.image()
        except ScheduleError:                               # a queue's text is too long
            return self.stage(number)
        self.used += used
        return st

    def write(self, out):
        records = {}
        for st in self.stages:
            order = lambda moves: [{"cycle": c, "vectors": n, "transfer": d} for c, n, d in sorted(moves, key=lambda m: m[0])]
            records[st.name] = {"images": {str(q): u for q, u in st.image().items()}, "in": order(st.host_in), "out": order(st.host_out)}
        names = [[st.name, 0] for st in self.stages]
        with open(os.path.join(out, "program.json"), "w") as f:
            json.dump({"stages": records, "boot": names[0], "prompt": names[1:], "generate": names[1:], "positions": 1}, f)
        with open(os.path.join(out, "ddr.bin"), "wb") as f:
            f.write(b"".join(self.data) + bytes(32 * ZONE * STAGES))


def run(program, core, scratch, *options):
    """Runs a program on both; returns the simulator's result and the core's."""
    program.write(scratch)
    at = lambda name: os.path.join(scratch, name)
    call = lambda *args: subprocess.run([str(a) for a in args], capture_output=True, text=True)
    iss = call(SIM, PROFILE, scratch, "--dump", at("dump"), 1, 0)
    with open(at("program.txt"), "w") as f:
        subprocess.run([sys.executable, os.path.join(HERE, "..", "sim", "flat.py"), scratch], check=True, stdout=f)
    return iss, call(core, at("program.txt"), at("ddr.bin"), "--check", at("dump"), *options, 1, 0)


def cycle_counts(iss, rtl):
    """Compare architectural time, irrespective of stalls on the physical data paths."""
    expected = re.search(r"^total .*cycles: (\d+)", iss.stdout, re.M)
    observed = re.search(r"^total (\d+) cycles,", rtl.stdout, re.M)
    if not expected or not observed:
        raise ValueError("missing ISS or RTL cycle count")
    return int(expected[1]), int(observed[1])


def compare(seed, core, scratch, *options):
    """The program of a seed: (what it contains, the simulator's result, the core's result)."""
    program = Program(seed)
    return program.used, *run(program, core, scratch, *options)


class Random(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.scratch, cls.tools = scratch.name, os.environ.get("TANG_RTL_BUILD") or os.path.join(scratch.name, "rtl")
        if "TANG_RTL_BUILD" not in os.environ:
            for kind in ("core", "cells"):
                subprocess.run(["bash", os.path.join(HERE, "..", "sim", "build.sh"), cls.tools, kind], check=True)

    def test_random_programs(self):
        total = collections.Counter()
        for seed in range(1, 25):
            options = [[], ["--gaps", seed]][seed % 2]
            used, iss, rtl = compare(seed, os.path.join(self.tools, ("core", "cells")[seed % 3 == 0]), self.scratch, *options)
            self.assertEqual((iss.returncode, iss.stderr), (0, ""), f"seed {seed}: the program is not legal")
            self.assertEqual(rtl.returncode, 0, f"seed {seed}: {rtl.stdout[-2000:]}")
            self.assertEqual(*cycle_counts(iss, rtl), msg=f"seed {seed}")
            total += used
        kinds = {name.split()[0] for name in total}
        self.assertEqual({f"{op}.{t}" for op, (types, _) in VECTOR_OPS.items() for t in types} - kinds, set())
        self.assertEqual({"shift", "permute", "distribute", "replace", "accumulate", "receive", "send"} - kinds, set())
        self.assertGreater(sum(name.endswith("chained") for name in total), 100)

    def test_a_wrong_bit_is_found(self):
        compare(1, os.path.join(self.tools, "core"), self.scratch)
        dump = os.path.join(self.scratch, "dump")
        with open(dump, "r+b") as f:
            f.seek(5 * (16 + 24 * 256 * 32) + 16 + 3 * 256 * 32 + 7 * 32)            # stage 5, the fourth slice, word 7
            byte = f.read(1)[0]
            f.seek(-1, os.SEEK_CUR)
            f.write(bytes([byte ^ 4]))
        rtl = subprocess.run([os.path.join(self.tools, "core"), *(os.path.join(self.scratch, n) for n in ("program.txt", "ddr.bin")),
                              "--check", dump, "1", "0"], capture_output=True, text=True)
        self.assertEqual(rtl.returncode, 1)
        self.assertIn("random5 0: slice 3 word 7:", rtl.stdout)


if __name__ == "__main__":
    if "--core" not in sys.argv:
        unittest.main()
    a = argparse.ArgumentParser()
    a.add_argument("--core", required=True)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--count", type=int, default=1)
    a.add_argument("--gaps", type=int, default=0)
    a = a.parse_args()
    total = collections.Counter()
    for seed in range(a.seed, a.seed + a.count):
        with tempfile.TemporaryDirectory() as d:
            used, iss, rtl = compare(seed, a.core, d, *(["--gaps", a.gaps] if a.gaps else []))
        total += used
        if iss.returncode or rtl.returncode:
            sys.exit(f"seed {seed}\n{iss.stderr[-600:]}{rtl.stdout[-2500:]}{rtl.stderr[-500:]}")
        expected, observed = cycle_counts(iss, rtl)
        if observed != expected:
            sys.exit(f"seed {seed}: {observed} architectural cycles, expected {expected}")
    print(sum(total.values()), "operations of", len(total), "kinds agree")
