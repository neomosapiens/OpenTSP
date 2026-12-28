"""Offline CPU regression tests for strict optional tags, pre-IO slot validation, and root-aware defaults."""
import base64
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import _native_abi, machine  # noqa: E402
from tspc.faults import DeviceFault  # noqa: E402


class NativeAbiTagsSlotsDefaultsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_optional_output_tag_requires_strict_full_width_zero_or_one(self):
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            abi = {
                "version": 4,
                "rank": 0,
                "lanes": vl,
                "input_types": [],
                "inputs": [],
                "output_types": [
                    {"name": "opt", "dtype": "i64", "shape": []},
                    {"dtype": "f32", "shape": [2]},
                ],
                "output_tree": [[2, 0, 1], [0, 1, 0]],
                "outputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 2, 0]],
            }
            payload = np.array([3.25, -1.5], np.float32)

            def make_reader(tag_val, _vl=vl, _p=payload):
                u64 = int(tag_val) & 0xFFFFFFFFFFFFFFFF
                lo, hi = u64 & 0xFFFFFFFF, u64 >> 32

                def _read(idx, dt):
                    vec = np.zeros(_vl, np.uint32)
                    if idx == 0:
                        vec[0] = lo
                        return vec.view(dt)
                    if idx == 1:
                        vec[0] = hi
                        return vec.view(dt)
                    out = np.zeros(_vl, np.float32)
                    out[:2] = _p
                    return out.view(dt)

                return _read

            out0, st0 = _native_abi.decode_outputs(abi, make_reader(0))
            self.assertEqual(st0, 0)
            self.assertIsNone(out0["opt"])

            out1, st1 = _native_abi.decode_outputs(abi, make_reader(1))
            self.assertEqual(st1, 0)
            self.assertEqual(out1["opt"].tobytes(), payload.tobytes())

            for bad_tag in (-1, 2, 1 << 32, (1 << 32) + 1):
                with self.subTest(profile=profile, tag=bad_tag):
                    with self.assertRaisesRegex(RuntimeError, "optional output tag"):
                        _native_abi.decode_outputs(abi, make_reader(bad_tag))

            # Inactive nested optional descendant with garbage tag must be ignored when outer tag is 0.
            abi_nested = {
                "version": 4,
                "rank": 0,
                "lanes": vl,
                "input_types": [],
                "inputs": [],
                "output_types": [
                    {"name": "outer", "dtype": "i64", "shape": []},
                    {"dtype": "i64", "shape": []},
                    {"dtype": "f32", "shape": [1]},
                ],
                "output_tree": [[2, 0, 1], [2, 1, 1], [0, 2, 0]],
                "outputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [1, 0, 1, 1], [2, 0, 1, 0]],
            }

            def read_outer_zero(idx, dt, _vl=vl):
                vec = np.zeros(_vl, np.uint32)
                if idx in (2, 3):  # inactive inner optional tag = 0x1_0000_0002
                    vec[0] = 2 if idx == 2 else 1
                return vec.view(dt)

            nested_out, st_n = _native_abi.decode_outputs(abi_nested, read_outer_zero)
            self.assertEqual(st_n, 0)
            self.assertIsNone(nested_out["outer"])

    def test_encode_and_decode_reject_slot_collisions_and_holes_before_io_preserving_status_order(self):
        # 1. encode_inputs extent collision -> ValueError before overwriting payload slot 0.
        abi_ext = {
            "version": 3,
            "rank": 0,
            "lanes": 4,
            "input_types": [
                {"name": "x", "dtype": "f32", "shape": [-1], "capacity": 4, "extents": [[0, 0, 1]], "role": "data"},
            ],
            "inputs": [[0, 0, 4, 0]],
            "output_types": [],
            "outputs": [],
        }
        with self.assertRaisesRegex(ValueError, "names one vector twice"):
            _native_abi.encode_inputs(abi_ext, {"x": np.array([1.0, 2.0], np.float32)})

        # 2. encode_inputs extent hole (gap at index 1) -> ValueError.
        abi_hole = {
            "version": 3,
            "rank": 0,
            "lanes": 4,
            "input_types": [
                {"name": "x", "dtype": "f32", "shape": [-1], "capacity": 4, "extents": [[0, 2, 3]], "role": "data"},
            ],
            "inputs": [[0, 0, 4, 0]],
            "output_types": [],
            "outputs": [],
        }
        with self.assertRaisesRegex(ValueError, "without a meaning"):
            _native_abi.encode_inputs(abi_hole, {"x": np.array([1.0, 2.0], np.float32)})

        # 3. encode_inputs random_seed collision -> ValueError.
        abi_seed = {
            "version": 1,
            "rank": 0,
            "lanes": 4,
            "input_types": [{"name": "x", "dtype": "f32", "shape": [2], "role": "data"}],
            "inputs": [[0, 0, 2]],
            "output_types": [],
            "outputs": [],
            "random_seed": {"arg": 0, "lane": 0},
        }
        with self.assertRaisesRegex(ValueError, "names one vector twice"):
            _native_abi.encode_inputs(abi_seed, {"x": np.array([1.0, 2.0], np.float32)}, random_seed=7)

        # 4. decode_outputs status collision -> ValueError with ZERO read_slot_fn calls.
        reads = []
        abi_stat_coll = {
            "version": 3,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": [
                {"name": "y", "dtype": "f32", "shape": [-1], "capacity": 4, "extents": [[0, 1, 2]]},
            ],
            "outputs": [[0, 0, 4, 0]],
            "status": {"result": 0, "lane": 0, "codes": {"index_out_of_range": 1}},
        }

        def record_read(idx, dt):
            reads.append(idx)
            return np.array([1, 0, 0, 0], np.int32).view(dt)

        with self.assertRaisesRegex(ValueError, "names one vector twice"):
            _native_abi.decode_outputs(abi_stat_coll, record_read)
        self.assertEqual(reads, [])

        # 5. Valid ABI with status != 0 still raises DeviceFault reading ONLY status slot 3.
        abi_stat_ok = {
            "version": 3,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": [
                {"name": "y", "dtype": "f32", "shape": [-1], "capacity": 4, "extents": [[0, 1, 2]]},
            ],
            "outputs": [[0, 0, 4, 0]],
            "status": {"result": 3, "lane": 0, "codes": {"index_out_of_range": 1}},
        }
        with self.assertRaises(DeviceFault):
            _native_abi.decode_outputs(abi_stat_ok, record_read)
        self.assertEqual(reads, [3])

    def test_decode_defaults_uses_root_nodes_not_anonymous_children(self):
        val = np.array([3.5], np.float32)
        rec = {
            "inputs": [
                {"name": "opt", "shape": [], "dtype": "optional"},
                {"name": "input_2", "shape": [1], "dtype": "float32"},
            ],
            "vector_abi": {
                "version": 4,
                "rank": 0,
                "lanes": 4,
                "input_types": [
                    {"name": "opt", "dtype": "i64", "shape": [], "role": "data"},
                    {"name": "input_2", "dtype": "f32", "shape": [1], "role": "data"},
                    {"dtype": "i32", "shape": [1], "role": "data"},  # anonymous child at flat slot 2
                ],
                "input_tree": [[2, 0, 1], [0, 2, 0], [0, 1, 0]],
                "inputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [2, 0, 1, 0]],
                "output_types": [],
                "outputs": [],
            },
            "defaults": {
                "input_2": {
                    "shape": [1],
                    "dtype": "float32",
                    "data": base64.b64encode(val.tobytes()).decode("ascii"),
                },
            },
        }
        got = _native_abi.decode_defaults(rec)
        self.assertEqual(list(got), ["input_2"])
        self.assertEqual(got["input_2"].tobytes(), val.tobytes())

        # Unnamed root at root_idx=1 maps to "input_1" (not flat slot index), and dtype mismatch still fails.
        rec_unnamed = {
            "inputs": [
                {"name": "opt", "shape": [], "dtype": "optional"},
                {"name": "input_1", "shape": [1], "dtype": "float32"},
            ],
            "vector_abi": {
                "version": 4,
                "rank": 0,
                "lanes": 4,
                "input_types": [
                    {"name": "opt", "dtype": "i64", "shape": [], "role": "data"},
                    {"dtype": "i32", "shape": [1], "role": "data"},  # anonymous child at flat slot 1
                    {"dtype": "f32", "shape": [1], "role": "data"},  # unnamed root 1 at flat slot 2
                ],
                "input_tree": [[2, 0, 1], [0, 1, 0], [0, 2, 0]],
                "inputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [2, 0, 1, 0]],
                "output_types": [],
                "outputs": [],
            },
            "defaults": {
                "input_1": {
                    "shape": [1],
                    "dtype": "float32",
                    "data": base64.b64encode(val.tobytes()).decode("ascii"),
                },
            },
        }
        got_u = _native_abi.decode_defaults(rec_unnamed)
        self.assertEqual(got_u["input_1"].tobytes(), val.tobytes())

        # Wrong dtype on root input_2 is still rejected.
        rec_bad = dict(rec)
        rec_bad["inputs"] = [rec["inputs"][0], {"name": "input_2", "shape": [1], "dtype": "int32"}]
        rec_bad["defaults"] = {
            "input_2": {
                "shape": [1],
                "dtype": "int32",
                "data": base64.b64encode(np.array([7], np.int32).tobytes()).decode("ascii"),
            }
        }
        with self.assertRaisesRegex(ValueError, "dtype disagrees"):
            _native_abi.decode_defaults(rec_bad)


if __name__ == "__main__":
    unittest.main()
