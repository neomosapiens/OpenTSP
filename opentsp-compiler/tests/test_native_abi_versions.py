"""Durable offline CPU regression tests for versioned global split vector_abi (v1..v4)."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import _native_abi, machine  # noqa: E402


class NativeAbiVersionedSplitTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_v1_and_unversioned_keep_triples_and_reject_word_field(self):
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            for ver_fields in ({}, {"version": 1}):
                abi = {
                    **ver_fields,
                    "rank": 0,
                    "lanes": vl,
                    "input_types": [{"name": "x", "dtype": "f32", "shape": [2], "role": "data"}],
                    "output_types": [{"name": "y", "dtype": "f32", "shape": [2]}],
                    "inputs": [[0, 0, 2]],
                    "outputs": [[0, 0, 2]],
                }
                self.assertEqual(_native_abi._slot_uses(abi, "inputs")[0]["word"], [])
                self.assertEqual(_native_abi._slot_uses(abi, "outputs")[0]["word"], [])
                x = np.array([1.25, -2.5], np.float32)
                enc = _native_abi.encode_inputs(abi, {"x": x})
                out, st = _native_abi.decode_outputs(abi, lambda idx, dt, _e=enc: _e[idx].view(dt))
                self.assertEqual(st, 0)
                self.assertEqual(out["y"].tobytes(), x.tobytes())

                bad_in = dict(abi, inputs=[[0, 0, 2, 0]])
                bad_out = dict(abi, outputs=[[0, 0, 2, 0]])
                with self.assertRaisesRegex(ValueError, "word does not match port dtype"):
                    _native_abi._slot_uses(bad_in, "inputs")
                with self.assertRaisesRegex(ValueError, "word does not match port dtype"):
                    _native_abi._slot_uses(bad_out, "outputs")

    def test_v2_v3_v4_require_global_word0_quadruples_in_both_directions(self):
        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes

            # v2 cross-direction: bf16 output forces split on ordinary f32 input (and vice versa with bool).
            abi_v2 = {
                "version": 2,
                "rank": 0,
                "lanes": vl,
                "input_types": [{"name": "x", "dtype": "f32", "shape": [2], "role": "data"}],
                "output_types": [{"name": "y", "dtype": "bf16", "shape": [2]}],
                "inputs": [[0, 0, 2, 0]],
                "outputs": [[0, 0, 2, 0]],
            }
            self.assertEqual(_native_abi._slot_uses(abi_v2, "inputs")[0]["word"], [0])
            self.assertEqual(_native_abi._slot_uses(abi_v2, "outputs")[0]["word"], [0])
            x = np.array([3.0, -4.0], np.float32)
            enc = _native_abi.encode_inputs(abi_v2, {"x": x})
            self.assertEqual(enc[0][:2].tobytes(), x.tobytes())

            # Reverse direction: i1 input forces split on ordinary f32 output.
            abi_v2_rev = {
                "version": 2,
                "rank": 0,
                "lanes": vl,
                "input_types": [{"name": "c", "dtype": "i1", "shape": [2], "role": "data"}],
                "output_types": [{"name": "y", "dtype": "f32", "shape": [2]}],
                "inputs": [[0, 0, 2, 0]],
                "outputs": [[0, 0, 2, 0]],
            }
            self.assertEqual(_native_abi._slot_uses(abi_v2_rev, "inputs")[0]["word"], [0])
            self.assertEqual(_native_abi._slot_uses(abi_v2_rev, "outputs")[0]["word"], [0])
            enc_rev = _native_abi.encode_inputs(abi_v2_rev, {"c": np.array([True, False], np.bool_)})
            self.assertEqual(enc_rev[0][:2].tolist(), [1, 0])

            # v3 dynamic input forces split on static f32 output.
            abi_v3 = {
                "version": 3,
                "rank": 0,
                "lanes": vl,
                "input_types": [
                    {
                        "name": "x",
                        "dtype": "f32",
                        "shape": [-1],
                        "capacity": 4,
                        "extents": [[0, 1, 2]],
                        "role": "data",
                    }
                ],
                "output_types": [{"name": "y", "dtype": "f32", "shape": [2]}],
                "inputs": [[0, 0, 4, 0]],
                "outputs": [[0, 0, 2, 0]],
            }
            self.assertEqual(_native_abi._slot_uses(abi_v3, "inputs")[0]["word"], [0])
            self.assertEqual(_native_abi._slot_uses(abi_v3, "outputs")[0]["word"], [0])

            # v4 tree forces split on adjacent ordinary f32 input/output.
            abi_v4 = {
                "version": 4,
                "rank": 0,
                "lanes": vl,
                "input_types": [
                    {"name": "opt", "dtype": "i64", "shape": [], "role": "data"},
                    {"dtype": "f32", "shape": [2], "role": "data"},
                ],
                "input_tree": [[2, 0, 1], [0, 1, 0]],
                "inputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 2, 0]],
                "output_types": [{"name": "y", "dtype": "f32", "shape": [2]}],
                "outputs": [[0, 0, 2, 0]],
            }
            self.assertEqual(_native_abi._slot_uses(abi_v4, "inputs")[2]["word"], [0])
            self.assertEqual(_native_abi._slot_uses(abi_v4, "outputs")[0]["word"], [0])

            # Every v2/v3/v4 ABI must reject ordinary 3-tuples and ordinary word != 0.
            for abi, direction, bad_in, bad_out in (
                (abi_v2, "inputs", [[0, 0, 2]], [[0, 0, 2, 0]]),
                (abi_v2, "inputs", [[0, 0, 2, 1]], [[0, 0, 2, 0]]),
                (abi_v2_rev, "outputs", [[0, 0, 2, 0]], [[0, 0, 2]]),
                (abi_v2_rev, "outputs", [[0, 0, 2, 0]], [[0, 0, 2, 1]]),
                (abi_v3, "outputs", [[0, 0, 4, 0]], [[0, 0, 2]]),
                (abi_v4, "inputs", [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 2]], [[0, 0, 2, 0]]),
                (abi_v4, "outputs", [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 2, 0]], [[0, 0, 2]]),
            ):
                bad = dict(abi, inputs=bad_in, outputs=bad_out)
                with self.subTest(profile=profile, version=abi["version"], direction=direction):
                    with self.assertRaisesRegex(ValueError, "word does not match port dtype"):
                        _native_abi._slot_uses(bad, direction)

    def test_unknown_or_non_int_versions_do_not_blanket_enable_split(self):
        vl = machine.load("mini").vlanes
        for bad_ver in (0, 5, True, "2", 2.0):
            abi = {
                "version": bad_ver,
                "rank": 0,
                "lanes": vl,
                "input_types": [{"name": "x", "dtype": "f32", "shape": [2], "role": "data"}],
                "output_types": [{"name": "y", "dtype": "f32", "shape": [2]}],
                "inputs": [[0, 0, 2, 0]],
                "outputs": [[0, 0, 2, 0]],
            }
            with self.subTest(version=bad_ver):
                with self.assertRaisesRegex(ValueError, "word does not match port dtype"):
                    _native_abi._slot_uses(abi, "inputs")


if __name__ == "__main__":
    unittest.main()
