"""Offline CPU regression tests for `_native_abi` lane interval coverage and dtype roundtrips."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import _native_abi, machine  # noqa: E402


def _make_bindings(code, n, vl, string_capacity=0):
    if code == "none":
        return []
    if code == "string":
        byte_n = n * string_capacity
        b = [[0, s, min(vl, byte_n - s), 0] for s in range(0, byte_n, vl)]
        b += [[0, s, min(vl, n - s), 1] for s in range(0, n, vl)]
        return b
    if code in ("i64", "u64", "f64"):
        return [[0, s, min(vl, n - s), w] for s in range(0, n, vl) for w in (0, 1)]
    return [[0, s, min(vl, n - s)] for s in range(0, n, vl)]


def _simple_abi(vl, code, shape, *, inputs=None, outputs=None, string_capacity=None):
    port = {"name": "v", "dtype": code, "shape": list(shape), "role": "data"}
    if string_capacity is not None:
        port["string_capacity"] = string_capacity
    n = 0 if code == "none" else math.prod(shape)
    b = _make_bindings(code, n, vl, string_capacity or 0)
    return {
        "version": 1,
        "rank": 0,
        "lanes": vl,
        "inputs": b if inputs is None else inputs,
        "outputs": b if outputs is None else outputs,
        "input_types": [dict(port, name="x")],
        "output_types": [dict(port, name="y")],
    }


class NativeAbiLaneCoverageTests(unittest.TestCase):
    def test_caps29_invalid_lane_intervals_refused_across_profiles(self):
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            bad_cases = (
                ("output_count_0", _simple_abi(vl, "i32", [vl], outputs=[[0, 0, 0]]), "outputs"),
                ("input_count_0", _simple_abi(vl, "i32", [vl], inputs=[[0, 0, 0]]), "inputs"),
                ("count_gt_vl", _simple_abi(vl, "i32", [vl], outputs=[[0, 0, vl + 1]]), "outputs"),
                ("missing_tail", _simple_abi(vl, "i32", [vl], outputs=[[0, 0, vl - 1]]), "outputs"),
                ("overlap", _simple_abi(vl, "i32", [vl], outputs=[[0, 0, vl - 2], [0, vl - 4, 4]]), "outputs"),
                ("dup_interval", _simple_abi(vl, "i32", [vl], outputs=[[0, 0, vl], [0, 0, vl]]), "outputs"),
                ("empty_bindings_nonempty_port", _simple_abi(vl, "i32", [vl], outputs=[]), "outputs"),
                ("multivec_missing_chunk", _simple_abi(vl, "i32", [vl * 2], outputs=[[0, 0, vl]]), "outputs"),
                ("wide_missing_hi", _simple_abi(vl, "f64", [4], outputs=[[0, 0, 4, 0]]), "outputs"),
                ("wide_bad_word", _simple_abi(vl, "f64", [4], outputs=[[0, 0, 4, 0], [0, 0, 4, 2]]), "outputs"),
                ("wide_missing_word_field", _simple_abi(vl, "f64", [4], outputs=[[0, 0, 4]]), "outputs"),
                ("nonwide_with_word_field", _simple_abi(vl, "i32", [4], outputs=[[0, 0, 4, 0]]), "outputs"),
                ("bool_start", _simple_abi(vl, "i32", [vl], outputs=[[0, False, vl]]), "outputs"),
                ("bool_lanes", dict(_simple_abi(vl, "i32", [1]), lanes=True), "outputs"),
                ("string_missing_lengths", _simple_abi(vl, "string", [2], string_capacity=4, outputs=[[0, 0, 8, 0]]), "outputs"),
                ("string_short_bytes", _simple_abi(vl, "string", [2], string_capacity=4, outputs=[[0, 0, 7, 0], [0, 0, 2, 1]]), "outputs"),
                ("zero_shape_nonzero_binding", _simple_abi(vl, "i32", [0], outputs=[[0, 0, 0]]), "outputs"),
                ("none_with_binding", _simple_abi(vl, "none", [], outputs=[[0, 0, 1]]), "outputs"),
            )
            for label, abi, direction in bad_cases:
                with self.subTest(profile=profile, case=label):
                    with self.assertRaises(ValueError):
                        _native_abi._slot_uses(abi, direction)
                    if direction == "outputs":
                        with self.assertRaises(ValueError):
                            _native_abi.decode_outputs(abi, lambda idx, dt: np.ones(vl, dtype=dt))
                    else:
                        with self.assertRaises(ValueError):
                            _native_abi.encode_inputs(abi, {"x": np.ones(vl, dtype=np.int32)})

    def test_dtype_shape_and_profile_roundtrips_with_exact_lane_coverage(self):
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            cases = (
                ("f16", [vl + 1]),
                ("f32", [vl * 2 + 5]),
                ("f64", [5]),
                ("i64", [5]),
                ("u64", [5]),
                ("bf16", [7]),
                ("i32", []),
                ("i32", [0]),
                ("i32", [0, 4]),
                ("i1", [9]),
                ("i8", [9]),
                ("u8", [9]),
                ("i16", [9]),
                ("u16", [9]),
                ("u32", [9]),
                ("i2", [9]),
                ("u2", [9]),
                ("i4", [9]),
                ("u4", [9]),
                ("f4E2M1FN", [9]),
                ("f8E4M3FN", [9]),
                ("f8E5M2", [9]),
            )
            for code, shape in cases:
                with self.subTest(profile=profile, dtype=code, shape=shape):
                    abi = _simple_abi(vl, code, shape)
                    self.assertEqual(len(_native_abi._slot_uses(abi, "inputs")), len(abi["inputs"]))
                    self.assertEqual(len(_native_abi._slot_uses(abi, "outputs")), len(abi["outputs"]))
                    dt = _native_abi.abi_dtype_to_np(code)
                    n = math.prod(shape)
                    if n == 0:
                        x = np.zeros(shape, dtype=dt)
                    elif code == "i1":
                        x = np.array([i % 2 == 0 for i in range(n)], dtype=dt).reshape(shape)
                    elif code == "i2":
                        x = np.array([-2, -1, 0, 1, -2, -1, 0, 1, 0], dtype=dt).reshape(shape)
                    elif code == "u2":
                        x = np.array([0, 1, 2, 3, 0, 1, 2, 3, 1], dtype=dt).reshape(shape)
                    elif code == "i4":
                        x = np.array([-8, -1, 0, 7, -4, 3, -2, 5, 1], dtype=dt).reshape(shape)
                    elif code == "u4":
                        x = np.array([0, 1, 7, 15, 2, 8, 11, 14, 3], dtype=dt).reshape(shape)
                    elif code in ("f4E2M1FN", "f8E4M3FN", "f8E5M2", "bf16", "f16", "f32", "f64"):
                        x = np.arange(1, n + 1, dtype=np.float32).astype(dt).reshape(shape)
                    else:
                        x = np.arange(1, n + 1, dtype=dt).reshape(shape)
                    enc = _native_abi.encode_inputs(abi, {"x": x})
                    out, st = _native_abi.decode_outputs(
                        abi, lambda idx, rdt, _e=enc: _e[idx].astype(rdt) if _e[idx].dtype != rdt else _e[idx]
                    )
                    self.assertEqual(st, 0)
                    self.assertEqual(out["y"].shape, tuple(shape))
                    self.assertEqual(out["y"].dtype, dt)
                    self.assertEqual(out["y"].tobytes(), x.tobytes())

    def test_reordered_chunks_extents_status_seed_string_and_output_alias(self):
        vl = machine.load("mini").vlanes
        # Reordered multi-vec chunks covering [0, 2*vl) pass exact interval partition.
        abi_reord = _simple_abi(vl, "i32", [vl * 2], outputs=[[0, vl, vl], [0, 0, vl]])
        self.assertEqual(len(_native_abi._slot_uses(abi_reord, "outputs")), 2)

        # Legitimate string with string_capacity=0 (word 0 empty, word 1 covers lengths).
        abi_str0 = _simple_abi(vl, "string", [2], string_capacity=0)
        self.assertEqual(len(_native_abi._slot_uses(abi_str0, "outputs")), 1)

        # Dynamic capacity + extents + seed + status + legal aliased homes across distinct output ports.
        abi_dyn = {
            "version": 1,
            "rank": 0,
            "lanes": vl,
            "inputs": [[0, 0, vl]],
            "outputs": [[0, 0, vl], [1, 0, vl]],
            "input_types": [{"name": "x", "dtype": "i32", "shape": [-1], "capacity": vl, "extents": [[0, 1, 2]], "role": "data"}],
            "output_types": [
                {"name": "y0", "dtype": "i32", "shape": [-1], "capacity": vl, "extents": [[0, 2, 3]], "role": "data"},
                {"name": "y1", "dtype": "i32", "shape": [-1], "capacity": vl, "extents": [[0, 4, 5]], "role": "data"},
            ],
            "random_seed": {"arg": 3, "lane": 0},
            "status": {"result": 6, "lane": 0},
        }
        shared_out = {"addr": 130, "slices": [0, 1], "dtype": "i32"}
        manifest = {
            "args": [{"index": i, "home": {"addr": 128 + i * 2, "slices": [0, 1], "dtype": "i32"}} for i in range(4)],
            "results": [dict(shared_out), dict(shared_out)] + [
                {"addr": 132 + i, "slices": [0, 1], "dtype": "i32"} for i in range(5)
            ],
        }
        bound = _native_abi.bind_ports(abi_dyn, manifest, [], [])
        _native_abi.check_argument_homes(bound)
        self.assertEqual(bound["outputs_vectors"][0]["homes"], bound["outputs_vectors"][1]["homes"])


if __name__ == "__main__":
    unittest.main()
