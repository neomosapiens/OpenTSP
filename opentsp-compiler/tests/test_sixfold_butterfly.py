"""Regression tests for contiguous unmerged butterfly reduction lowering (S01 / six-word recovery)."""

import argparse
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor

ARGS = argparse.Namespace(
    driver=Path(os.environ["TSPC_IMPORT"]),
    opt=Path(os.environ["TSPC_OPT"]),
    sched=Path(os.environ["TSPC_SCHED"]),
)


def _six_model():
    return model(
        [
            h.make_node("Neg", ["x"], ["a"]),
            h.make_node("Abs", ["x"], ["c"]),
            h.make_node("ReduceSum", ["a", "ax"], ["b"], keepdims=0),
            h.make_node("ReduceSum", ["c", "ax"], ["d"], keepdims=0),
            h.make_node("Add", ["b", "d"], ["z"]),
        ],
        [tensor("x", [4, 16], T.FLOAT)],
        [tensor("z", [], T.FLOAT)],
        [h.make_tensor("ax", T.INT64, [2], [0, 1])],
    )


def _sum_model(shape, dtype, axes):
    return model(
        [h.make_node("ReduceSum", ["x", "ax"], ["y"], keepdims=0)],
        [tensor("x", list(shape), dtype)],
        [tensor("y", [], dtype)],
        [h.make_tensor("ax", T.INT64, [len(axes)], list(axes))],
    )


def _balanced_sum_f32(vals):
    """Exact streaming BalancedFold binary-counter sum matching DeviceTensor.h + DeviceFold.cpp (+0.0 identity)."""
    slots = []
    for v in vals:
        cur = np.float32(v)
        i = 0
        while i < len(slots) and slots[i] is not None:
            cur = np.float32(slots[i] + cur)
            slots[i] = None
            i += 1
        if i == len(slots):
            slots.append(cur)
        else:
            slots[i] = cur
    acc = None
    for s in slots:
        if s is not None:
            acc = s if acc is None else np.float32(s + acc)
    return np.float32(np.float32(0.0) + acc) if acc is not None else np.float32(0.0)


def _assert_exact_bytes(tc, got, expected):
    tc.assertEqual(np.asarray(got).tobytes(), np.asarray(expected).tobytes())


class TestSixfoldButterfly(unittest.TestCase):
    def test_01_six_word_recovery_and_caps_mini(self):
        m = _six_model()
        raw = m.SerializeToString(deterministic=True)
        x = ((np.arange(64) % 9) - 4).reshape(4, 16).astype(np.float32)
        ref = np.asarray(ReferenceEvaluator(m).run(None, {"x": x})[0], dtype=np.float32)
        self.assertEqual(ref.tobytes().hex(), "00001443")
        self.assertEqual(float(ref), 148.0)

        # Confirm unmerged butterfly lowering + disjoint-lane frontier packing in tile IR.
        with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
            f.write(raw)
            f.flush()
            imp = subprocess.run([str(ARGS.driver), "--format=onnx", f.name], capture_output=True, check=True, timeout=60)
            tile = subprocess.run(
                [str(ARGS.opt), "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile"],
                input=imp.stdout,
                capture_output=True,
                check=True,
                timeout=60,
            )
        tile_txt = tile.stdout.decode()
        shifts = re.findall(r"tsp_tile\.shift %[^ ]+ by (-?\d+)", tile_txt)
        # Per ReduceSum: 4 chunks * 4 butterfly shifts (-1,-2,-4,-8) + pack (+15) + unpack (-15) = 18 shifts.
        self.assertEqual(
            shifts,
            (["-1", "-2", "-4", "-8"] * 3 + ["15", "-1", "-2", "-4", "-8", "-15"]) * 2,
        )

        # SRAM=5..10 all compile and execute on real ISS to exact 148.0 (00001443).
        for cap in (5, 6, 7, 8, 9, 10):
            for mode in ("mandatory", "selected"):
                opts = f"sram-words={cap}" + (" mandatory-only=true" if mode == "mandatory" else "")
                with self.subTest(cap=cap, mode=mode):
                    elf, man, _ = d.compile_program(ARGS, "mini", mode, raw, schedule_opts=opts)
                    got = d.execute("mini", elf, man, {"x": x}, {"z": ref})
                    self.assertGreater(got["cycles"], 0)

    def test_02_non_power_of_two_lengths_no_lane_leak(self):
        # Lengths covering short/odd/non-power-of-two/VL+-1 and multi-chunk dyadic frontier (stack depth >= 3).
        for length in (3, 5, 7, 15, 16, 17, 31, 33, 63, 65, 80, 113, 319, 320, 321):
            m = _sum_model([length], T.FLOAT, [0])
            raw = m.SerializeToString(deterministic=True)
            vals = ((np.arange(length, dtype=np.int32) * 7 + 3) % 13 - 6).astype(np.float32)
            vals[-1] = np.float32(1024.5)  # odd tail must not be dropped or doubled
            expected = np.asarray(_balanced_sum_f32(vals), dtype=np.float32)
            profiles = ("mini", "ref") if length in (3, 5, 7, 15, 16, 17, 63, 65, 80, 319, 320, 321) else ("mini",)
            for profile in profiles:
                with self.subTest(length=length, profile=profile):
                    elf, man, _ = d.compile_program(ARGS, profile, "mandatory", raw)
                    got = d.execute(
                        profile,
                        elf,
                        man,
                        {"x": vals},
                        {"y": expected},
                        comparator=lambda _, a, b: _assert_exact_bytes(self, a, b),
                    )
                    self.assertGreater(got["cycles"], 0)

    def test_05_pairwise_cancellation_subnormal_and_deep_frontier(self):
        # Pairwise cancellation [2^25, 1, -2^25, 1]: sequential gives 1.0, BalancedFold gives 0.0.
        m_c = _sum_model([80], T.FLOAT, [0])  # 5 chunks on mini (triggers multi-level pack + odd tail)
        raw_c = m_c.SerializeToString(deterministic=True)
        arr = np.zeros(80, dtype=np.float32)
        arr[0] = np.float32(2.0**25)
        arr[1] = np.float32(1.0)
        arr[2] = np.float32(-(2.0**25))
        arr[3] = np.float32(1.0)
        # Subnormal at chunk boundary
        sub = np.nextafter(np.float32(0.0), np.float32(1.0))
        arr[64] = sub
        arr[79] = sub
        expected = np.asarray(_balanced_sum_f32(arr), dtype=np.float32)
        for profile in ("mini", "ref"):
            for mode in ("mandatory", "selected"):
                with self.subTest(profile=profile, mode=mode):
                    elf, man, _ = d.compile_program(ARGS, profile, mode, raw_c)
                    got = d.execute(
                        profile,
                        elf,
                        man,
                        {"x": arr},
                        {"y": expected},
                        comparator=lambda _, a, b: _assert_exact_bytes(self, a, b),
                    )
                    self.assertGreater(got["cycles"], 0)

        # ArgMax multi-part value (Parts.size() == 2: extremum + index) across 5 chunks (80 elements).
        m_am = model(
            [h.make_node("ArgMax", ["x"], ["y"], axis=0, keepdims=0)],
            [tensor("x", [80], T.FLOAT)],
            [tensor("y", [], T.INT64)],
        )
        raw_am = m_am.SerializeToString(deterministic=True)
        xa = ((np.arange(80) * 37) % 101).astype(np.float32)
        xa[51] = np.float32(999.0)
        xa[69] = np.float32(999.0)  # tie: first index 51 must win
        ref_am = np.asarray(ReferenceEvaluator(m_am).run(None, {"x": xa})[0], dtype=np.int64)
        self.assertEqual(int(ref_am), 51)
        for profile in ("mini", "ref"):
            with self.subTest(op="ArgMax", profile=profile):
                elf, man, _ = d.compile_program(ARGS, profile, "mandatory", raw_am)
                got = d.execute(
                    profile,
                    elf,
                    man,
                    {"x": xa},
                    {"y": ref_am},
                    comparator=lambda _, a, b: _assert_exact_bytes(self, a, b),
                )
                self.assertGreater(got["cycles"], 0)

    def test_03_cancellation_nonfinite_and_signed_zero_f32(self):
        m = _sum_model([64], T.FLOAT, [0])
        raw = m.SerializeToString(deterministic=True)
        # Cancellation: large values cancel pairwise inside BalancedFold tree, preserving tiny signal.
        cancel = np.zeros(64, dtype=np.float32)
        cancel[0] = np.float32(1e8)
        cancel[1] = np.float32(-1e8)
        cancel[2] = np.float32(0.5)
        cancel[63] = np.float32(0.25)

        pinf = np.zeros(64, dtype=np.float32)
        pinf[17] = np.float32(np.inf)

        ninf = np.zeros(64, dtype=np.float32)
        ninf[33] = np.float32(-np.inf)

        nan_cancel = np.zeros(64, dtype=np.float32)
        nan_cancel[0] = np.float32(np.inf)
        nan_cancel[1] = np.float32(-np.inf)

        neg_zero = np.full(64, np.float32(-0.0), dtype=np.float32)

        for name, arr in (
            ("cancel", cancel),
            ("pinf", pinf),
            ("ninf", ninf),
            ("inf_minus_inf_nan", nan_cancel),
            ("neg_zero", neg_zero),
        ):
            expected = np.asarray(_balanced_sum_f32(arr), dtype=np.float32)
            with self.subTest(case=name):
                elf, man, _ = d.compile_program(ARGS, "mini", "mandatory", raw, schedule_opts="sram-words=6 mandatory-only=true")
                if name == "inf_minus_inf_nan":
                    def _cmp(_, a, b):
                        self.assertTrue(np.isnan(a) and np.isnan(b), (a, b))
                else:
                    def _cmp(_, a, b):
                        _assert_exact_bytes(self, a, b)
                got = d.execute("mini", elf, man, {"x": arr}, {"y": expected}, comparator=_cmp)
                self.assertGreater(got["cycles"], 0)

    def test_04_f64_and_i64_contiguous_reductions(self):
        # f64 exact power-of-two accumulation (no rounding loss).
        m64 = _sum_model([17], T.DOUBLE, [0])
        raw64 = m64.SerializeToString(deterministic=True)
        x64 = np.array([2.0**40] + [1.0] * 15 + [-(2.0**40)], dtype=np.float64)
        expected64 = np.asarray(15.0, dtype=np.float64)
        elf, man, _ = d.compile_program(ARGS, "mini", "mandatory", raw64)
        got = d.execute(
            "mini",
            elf,
            man,
            {"x": x64},
            {"y": expected64},
            comparator=lambda _, a, b: _assert_exact_bytes(self, a, b),
        )
        self.assertGreater(got["cycles"], 0)

        # i64 exact sum across non-power-of-two length including large magnitude values.
        mi64 = _sum_model([35], T.INT64, [0])
        rawi64 = mi64.SerializeToString(deterministic=True)
        xi64 = np.arange(1, 36, dtype=np.int64)
        xi64[0] = np.int64(1 << 45)
        xi64[-1] = np.int64(-(1 << 45))
        expectedi64 = np.asarray(xi64.sum(dtype=np.int64), dtype=np.int64)
        elf, man, _ = d.compile_program(ARGS, "mini", "mandatory", rawi64)
        got = d.execute(
            "mini",
            elf,
            man,
            {"x": xi64},
            {"y": expectedi64},
            comparator=lambda _, a, b: _assert_exact_bytes(self, a, b),
        )
        self.assertGreater(got["cycles"], 0)


if __name__ == "__main__":
    unittest.main()
