# SPDX-License-Identifier: Apache-2.0
"""The TinyStories program on the simulated tang138k chip, with random weights of the model's shapes: every stage must run without
a diagnostic and give the bits of the NumPy model, and the checks must catch injected faults.

Needs `cargo build --release -p tang-sim`. TANG_SIM names another binary.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "program"))

import reference                                                                        # noqa: E402
import tinystories                                                                      # noqa: E402
from stage import Arr, ScheduleError                                                    # noqa: E402

SIM = os.environ.get("TANG_SIM", os.path.join(ROOT, "target", "release", "tang-sim"))
PROFILE = os.path.join(HERE, "..", "config", "tang138k.json")
PROMPT = [7, 50256, 1234]


def random_checkpoint(seed=1):
    rng = np.random.default_rng(seed)
    weight = lambda *shape: (rng.standard_normal(shape) * 0.08).astype(np.float32)
    p = {"transformer.wte.weight": weight(50257, 256), "transformer.wpe.weight": weight(2048, 256)}
    for i in range(8):
        h = f"transformer.h.{i}."
        for n in ("ln_1", "ln_2"):
            p[h + n + ".weight"], p[h + n + ".bias"] = 1 + weight(256), weight(256)
        for n in ("q", "k", "v", "out"):
            p[h + f"attn.attention.{n}_proj.weight"] = weight(256, 256)
        p[h + "mlp.c_fc.weight"], p[h + "mlp.c_proj.weight"] = weight(1024, 256), weight(256, 1024)
        p[h + "attn.attention.out_proj.bias"], p[h + "mlp.c_proj.bias"], p[h + "mlp.c_fc.bias"] = weight(256), weight(256), weight(1024)
    p["transformer.ln_f.weight"], p["transformer.ln_f.bias"] = 1 + weight(256), weight(256)
    return p


class Program(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.package, cls.dump = cls.scratch.name, os.path.join(cls.scratch.name, "dump")
        cls.tensors = random_checkpoint()
        tinystories.build(cls.tensors, cls.package)
        run = cls.sim("--dump", cls.dump, "2", *PROMPT)
        if run.returncode:
            raise AssertionError(run.stderr)
        cls.tokens = [int(t) for t in run.stdout.splitlines()[0].split()[1:]]

    @classmethod
    def sim(cls, *args):
        return subprocess.run([SIM, PROFILE, cls.package, *map(str, args)], capture_output=True, text=True)

    def test_every_stage_is_bit_exact(self):
        count, arrays, _, wrong = reference.compare(self.tensors, self.dump, PROMPT + self.tokens)
        self.assertEqual(wrong, [])
        self.assertEqual((count, arrays), (4, 4 * 82))

    def test_the_comparison_catches_one_wrong_bit(self):
        step = tinystories.stages()[1].index(("norm_1", 7))                       # in the first token; word 160 of slice 4 holds x
        at = step * reference.STEP + 16 + (reference.SLICES.index(4) * 256 + 160) * 32 + 9
        with open(self.dump, "r+b") as f:
            f.seek(at)
            byte = f.read(1)[0]
            f.seek(at)
            f.write(bytes([byte ^ 1]))
            f.flush()
            wrong = reference.compare(self.tensors, self.dump, PROMPT + self.tokens)[3]
            f.seek(at)
            f.write(bytes([byte]))
        self.assertEqual(wrong, ["position 0 norm_1 7 x: 1 of 256 differ"])

    def test_a_late_stream_is_reported(self):
        run = self.sim("--late", 200, "1", *PROMPT)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("OTS-E-TIM-001", run.stderr)

    def test_coincident_head_fetches_are_refused(self):
        with patch.dict(tinystories.TEXTS, head=(80, 7, 48, 38)):
            with self.assertRaisesRegex(ScheduleError, "simultaneous Ifetch"):
                tinystories.head()

    def test_matrix_text_footprint(self):
        t = tinystories
        stages = [t.queries(), t.scores(), t.attention(), t.dense("out", 8, 8, 24 * 512),
                  t.dense("expand", 32, 8, 32 * 512), t.dense("contract", 8, 32, 64 * 512), t.head()]
        t.boot(stages)
        self.assertEqual(stages[3].fetch_cycles, {})
        words = {(s, a) for st in stages for s, a, _ in getattr(st, "words", [])}
        occupied = set(range(80, 124)) | set(range(152, 256))
        self.assertEqual(words, {(t.MXM_TEXT, a) for a in occupied})
        self.assertEqual(stages[0].words, stages[4].words)
        self.assertEqual(stages[0].words, stages[6].words)

    def test_two_uses_of_a_port_are_refused(self):
        st = tinystories.Stage("clash")
        with self.assertRaises(ScheduleError):
            tinystories.vop(st, "add.f32", Arr((0, 1, 2, 3), 10, 4), Arr((4, 5, 6, 7), 10, 4), Arr((4, 5, 6, 7), 20, 4))


class HeadSchedule(unittest.TestCase):
    """Exercise refills, the mask-free padded vocabulary convention and the lowest-id tie break."""

    def run_case(self, groups, winners):
        t = tinystories
        load = t.Stage("input")
        t.receive(load, [Arr(t.INPUT, 0, 8)], t.desc(512 * groups, (16, 1)))
        head, pick = t.head(groups), t.pick()
        boot, payload = t.boot([head, pick])
        stages = {}
        for st in (boot, load, head, pick):
            def moves(plan):
                return [dict(cycle=c, vectors=n, transfer=d) for c, n, d in sorted(plan, key=lambda x: x[0])]
            stages[st.name] = {"images": st.image(), "in": moves(st.host_in), "out": moves(st.host_out)}
        plan = [["input", 0], ["head", 0], ["pick", 0]]
        program = dict(boot=["boot", 0], prompt=plan, generate=plan, stages=stages, positions=1)
        # Only the very last input lane is nonzero, so dropping the last
        # column block or losing the last ACC chunk changes the winner.
        weights = np.zeros((32 * groups, 256), dtype="<f2")
        weights[list(winners), -1] = 1
        x = np.zeros((8, 32), dtype="<f2")
        x[-1, -1] = 1
        with tempfile.TemporaryDirectory() as work:
            with open(os.path.join(work, "ddr.bin"), "wb") as f:
                f.write(t.blocks(weights))
                for row in x:
                    f.writelines(t.planes(row))
                f.seek(t.CONSTANTS * 32)
                f.write(payload)
            with open(os.path.join(work, "program.json"), "w") as f:
                json.dump(program, f)
            result = subprocess.run([SIM, PROFILE, work, "1", "0"], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines()[0], f"tokens {min(winners)}")

    def test_refill_boundaries(self):
        for groups in (1, 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 17):
            with self.subTest(groups=groups):
                self.run_case(groups, [32 * groups - 1])

    def test_ties_across_refills(self):
        self.run_case(11, [31, 32, 8 * 32 + 31])
        self.run_case(12, range(11 * 32 + 16, 12 * 32))


if __name__ == "__main__":
    unittest.main()
