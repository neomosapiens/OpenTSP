#!/usr/bin/env python3
"""Regression tests for _assert_runs_match state count, order, dtype, and identity checks."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import compiler_perf_comparison_check as q  # noqa: E402


def _make_stateful_run(steps: int = 4) -> dict:
    outputs = [[np.array([float(s), float(s) + 0.5], dtype=np.float32)] for s in range(steps)]
    states = [
        {
            "l0_conv": np.full((2, 2), float(s) + 1.0, dtype=np.float32),
            "l1_kpool": np.full((2, 2), float(s) + 10.0, dtype=np.float16),
        }
        for s in range(steps)
    ]
    return {
        "outputs": outputs,
        "states": states,
        "cycles": [100 + s for s in range(steps)],
        "resident_bytes": 64,
    }


def _make_stateless_run(steps: int = 4) -> dict:
    return {
        "outputs": [[np.array([s, s + 1], dtype=np.int32)] for s in range(steps)],
        "states": [],
        "cycles": [50 for _ in range(steps)],
        "resident_bytes": 32,
    }


def _stateful_expectation() -> q.RunExpectation:
    return q.RunExpectation(
        steps=4,
        expect_state=True,
        state_pool_names=("l0_conv", "l1_kpool"),
        output_count=1,
        output_dtypes=("float32",),
        state_dtypes={"l0_conv": "float32", "l1_kpool": "float16"},
    )


def _stateless_expectation() -> q.RunExpectation:
    return q.RunExpectation(
        steps=4,
        expect_state=False,
        state_pool_names=(),
        output_count=1,
        output_dtypes=("int32",),
        state_dtypes={},
    )


class TestPerfStateCountMatching(unittest.TestCase):
    def test_stateful_exact_match_and_reordered_dict_accepted(self):
        inc = _make_stateful_run(4)
        cand = copy.deepcopy(inc)
        # Causally valid reordered dict insertion order must be accepted and hash identically.
        cand["states"] = [{k: s[k] for k in reversed(list(s.keys()))} for s in cand["states"]]
        q._assert_runs_match(inc, cand, expected=_stateful_expectation())
        q._assert_runs_match(inc, cand)

        a0, a1 = {"chips": 1}, {"chips": 1}
        q._record_run(a0, inc, 1, 1e9)
        q._record_run(a1, cand, 1, 1e9)
        self.assertEqual(a0["result_sha256"], a1["result_sha256"])

    def test_stateful_truncation_one_or_both_sides_rejected(self):
        inc = _make_stateful_run(4)
        exp = _stateful_expectation()
        for cnt in (3, 2, 1, 0):
            with self.subTest(side="one", count=cnt):
                cand = copy.deepcopy(inc)
                cand["states"] = cand["states"][:cnt]
                with self.assertRaises(AssertionError):
                    q._assert_runs_match(inc, cand, expected=exp)
                with self.assertRaises(AssertionError):
                    q._assert_runs_match(inc, cand)
            with self.subTest(side="both", count=cnt):
                both = copy.deepcopy(inc)
                both["states"] = both["states"][:cnt]
                with self.assertRaises(AssertionError):
                    q._assert_runs_match(both, copy.deepcopy(both), expected=exp)
                if cnt > 0:
                    with self.assertRaises(AssertionError):
                        q._assert_runs_match(both, copy.deepcopy(both))

    def test_zero_length_cannot_certify_requested_nonempty_state(self):
        empty_inc = copy.deepcopy(_make_stateful_run(4))
        empty_cand = copy.deepcopy(_make_stateful_run(4))
        empty_inc["states"] = []
        empty_cand["states"] = []
        with self.assertRaises(AssertionError):
            q._assert_runs_match(empty_inc, empty_cand, expected=_stateful_expectation())

        # Also rejected even without RunExpectation if expect_state flag is set.
        flagged = copy.deepcopy(empty_inc)
        flagged["expect_state"] = True
        with self.assertRaises(AssertionError):
            q._assert_runs_match(flagged, copy.deepcopy(empty_cand))

    def test_extra_step_and_reordered_steps_rejected(self):
        inc = _make_stateful_run(4)
        exp = _stateful_expectation()

        extra = copy.deepcopy(inc)
        extra["states"].append(copy.deepcopy(inc["states"][-1]))
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, extra, expected=exp)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, extra)

        reordered = copy.deepcopy(inc)
        reordered["states"][1], reordered["states"][2] = reordered["states"][2], reordered["states"][1]
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, reordered, expected=exp)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, reordered)

    def test_omitted_extra_and_swapped_layer_pool_rejected(self):
        inc = _make_stateful_run(4)
        exp = _stateful_expectation()

        # Omit one layer pool on step 2 only (both sides, so witness count cannot come from measured subset).
        both_omit = copy.deepcopy(inc)
        del both_omit["states"][2]["l1_kpool"]
        with self.assertRaises(AssertionError):
            q._assert_runs_match(both_omit, copy.deepcopy(both_omit), expected=exp)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(both_omit, copy.deepcopy(both_omit))

        # Extra unexpected layer pool on step 0.
        extra_pool = copy.deepcopy(inc)
        extra_pool["states"][0]["l2_extra"] = np.zeros((2, 2), dtype=np.float32)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, extra_pool, expected=exp)

        # Swapped values across two layers changes result_sha256 even if same shape/dtype.
        same_dtype_inc = _make_stateful_run(4)
        for st in same_dtype_inc["states"]:
            st["l1_kpool"] = st["l1_kpool"].astype(np.float32)
        swapped = copy.deepcopy(same_dtype_inc)
        swapped["states"][0]["l0_conv"], swapped["states"][0]["l1_kpool"] = (
            swapped["states"][0]["l1_kpool"],
            swapped["states"][0]["l0_conv"],
        )
        with self.assertRaises(AssertionError):
            q._assert_runs_match(same_dtype_inc, swapped)
        a0, a1 = {"chips": 1}, {"chips": 1}
        q._record_run(a0, same_dtype_inc, 1, 1e9)
        q._record_run(a1, swapped, 1, 1e9)
        self.assertNotEqual(a0["result_sha256"], a1["result_sha256"])

    def test_strict_dtype_and_shape_enforced(self):
        inc = _make_stateful_run(4)
        exp = _stateful_expectation()

        # State dtype drift (float16 -> float32) rejected even with identical numeric values.
        cand_dt = copy.deepcopy(inc)
        cand_dt["states"][0]["l1_kpool"] = cand_dt["states"][0]["l1_kpool"].astype(np.float32)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, cand_dt, expected=exp)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, cand_dt)

        # Output dtype drift (float32 -> float64) rejected even with identical numeric values.
        out_dt = copy.deepcopy(inc)
        out_dt["outputs"][0][0] = out_dt["outputs"][0][0].astype(np.float64)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, out_dt, expected=exp)

        # Both sides drifted to wrong dtype rejected by RunExpectation.
        both_dt = copy.deepcopy(inc)
        for st in both_dt["states"]:
            st["l1_kpool"] = st["l1_kpool"].astype(np.float32)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(both_dt, copy.deepcopy(both_dt), expected=exp)

        # Shape broadcast (1, 2) vs (2,) rejected.
        cand_sh = copy.deepcopy(inc)
        cand_sh["outputs"][0][0] = cand_sh["outputs"][0][0].reshape(1, 2)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, cand_sh, expected=exp)

    def test_stateless_preserved_and_unexpected_state_rejected(self):
        inc = _make_stateless_run(4)
        exp = _stateless_expectation()
        q._assert_runs_match(inc, copy.deepcopy(inc), expected=exp)
        q._assert_runs_match(inc, copy.deepcopy(inc))

        # Unexpected state on stateless fixture must fail.
        leaked = copy.deepcopy(inc)
        leaked["states"] = [{"unexpected": np.zeros((1,), dtype=np.int32)}]
        with self.assertRaises(AssertionError):
            q._assert_runs_match(leaked, copy.deepcopy(leaked), expected=exp)

        # Wrong output dtype on stateless fixture must fail.
        dt_bad = copy.deepcopy(inc)
        dt_bad["outputs"][0][0] = dt_bad["outputs"][0][0].astype(np.int64)
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, dt_bad, expected=exp)

    def test_cycles_length_mismatch_rejected(self):
        inc = _make_stateful_run(4)
        bad = copy.deepcopy(inc)
        bad["cycles"] = bad["cycles"][:2]
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, bad, expected=_stateful_expectation())

    def test_expectation_from_case_uses_external_metadata(self):
        exp_pipe = q._run_expectation_from_case({"kind": "pipeline_mlir"}, {})
        self.assertFalse(exp_pipe.expect_state)
        self.assertEqual(exp_pipe.state_pool_names, ())
        self.assertEqual(exp_pipe.output_dtypes, ("int32",))

        exp_sys = q._run_expectation_from_case(
            {"kind": "hybrid_system"},
            {"specs": [("x", [1, 4], "f32", "runtime"), ("w", [4, 4], "f16", "weight"), ("l0_rec", [1, 4], "f32", "state"), ("l1_kpool", [8, 4], "f16", "state")]},
        )
        self.assertTrue(exp_sys.expect_state)
        self.assertEqual(exp_sys.state_pool_names, ("l0_rec", "l1_kpool"))
        self.assertEqual(exp_sys.state_dtypes, {"l0_rec": "float32", "l1_kpool": "float16"})

    def test_overflow_complex_bool_cycles_and_hash_collision_defects_fixed(self):
        # float64 overflow-to-inf under float32 downcast must not falsely match.
        with self.assertRaises(AssertionError):
            q._assert_outputs_match([np.array([1e39], dtype=np.float64)], [np.array([2e39], dtype=np.float64)])
        # complex imaginary part must not be discarded by float32 downcast.
        with self.assertRaises(AssertionError):
            q._assert_outputs_match([np.array([1.0 + 1.0j], dtype=np.complex64)], [np.array([1.0 + 999.0j], dtype=np.complex64)])
        # Non-finite policy preserved: nan==nan accepted, inf!=-inf, inf!=finite, nan!=finite rejected.
        q._assert_outputs_match([np.array([np.nan], dtype=np.float32)], [np.array([np.nan], dtype=np.float32)])
        for a, b in (
            (np.inf, -np.inf),
            (np.inf, 1.0),
            (np.nan, 1.0),
        ):
            with self.assertRaises(AssertionError):
                q._assert_outputs_match([np.array([a], dtype=np.float32)], [np.array([b], dtype=np.float32)])
        # resident_bytes rejects bool/float coercion.
        inc = _make_stateless_run(4)
        cand = _make_stateless_run(4)
        inc["resident_bytes"], cand["resident_bytes"] = 1, True
        with self.assertRaises(AssertionError):
            q._assert_runs_match(inc, cand, expected=_stateless_expectation())
        # cycles rejects bool, negative, zero, float.
        for bad_cyc in ([True, 1, 1, 1], [-1, 1, 1, 1], [0, 1, 1, 1], [1.0, 1, 1, 1]):
            c = _make_stateless_run(4)
            c["cycles"] = bad_cyc
            with self.assertRaises(AssertionError):
                q._assert_runs_match(_make_stateless_run(4), c, expected=_stateless_expectation())
        # Contradictory RunExpectation rejected.
        with self.assertRaises(AssertionError):
            q._assert_runs_match(_make_stateless_run(4), _make_stateless_run(4),
                                 expected=q.RunExpectation(steps=4, expect_state=False, state_pool_names=("l0_kpool",)))
        with self.assertRaises(AssertionError):
            q._assert_runs_match(_make_stateful_run(4), _make_stateful_run(4),
                                 expected=q.RunExpectation(steps=4, expect_state=True, state_pool_names=("l0_conv", "l1_kpool"), state_dtypes={"l0_conv": "float32"}))
        # Length-prefixed _record_run eliminates NUL-byte key/value boundary collision.
        r1 = {"outputs": [], "states": [{"a": np.frombuffer(b"b\x00\x02", dtype=np.uint8)}], "cycles": [1], "resident_bytes": 1}
        r2 = {"outputs": [], "states": [{"a\x00b": np.frombuffer(b"\x02", dtype=np.uint8)}], "cycles": [1], "resident_bytes": 1}
        a1, a2 = {"chips": 1}, {"chips": 1}
        q._record_run(a1, r1, 1, 1e9)
        q._record_run(a2, r2, 1, 1e9)
        self.assertNotEqual(a1["result_sha256"], a2["result_sha256"])


if __name__ == "__main__":
    unittest.main()
