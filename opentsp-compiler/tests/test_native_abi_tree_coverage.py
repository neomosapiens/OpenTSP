"""Offline CPU regression tests for bijective `parse_tree` slot coverage and strict validation."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import _native_abi, machine  # noqa: E402


class NativeAbiTreeCoverageTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def test_parse_tree_rejects_bool_kind_and_invalid_container_type(self):
        ports = [{"name": "y", "dtype": "f32", "shape": [2]}]
        for bad_kind in (False, True, 0.0, "0"):
            with self.subTest(bad_kind=bad_kind):
                with self.assertRaisesRegex(ValueError, "bounds"):
                    _native_abi.parse_tree([[bad_kind, 0, 0]], ports)

        seq_ports = [
            {"name": "s", "dtype": "i64", "shape": []},
            {"dtype": "f32", "shape": [2]},
        ]
        with self.assertRaisesRegex(ValueError, "bounds"):
            _native_abi.parse_tree([[True, 0, 1], [0, 1, 0]], seq_ports)
        with self.assertRaisesRegex(ValueError, "bounds"):
            _native_abi.parse_tree([[1, 0, True], [0, 1, 0]], seq_ports)
        with self.assertRaisesRegex(ValueError, "bounds"):
            _native_abi.parse_tree([[0, False, 0]], ports)

        for bad_tree in ({}, "[]", b"[]", 123, (x for x in [])):
            with self.subTest(bad_tree=type(bad_tree).__name__):
                with self.assertRaisesRegex(ValueError, "invalid vector_abi container tree"):
                    _native_abi.parse_tree(bad_tree, ports)

        # decode_outputs fails before reading status or payload when kind is bool.
        reads = []
        abi = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": ports,
            "output_tree": [[False, 0, 0]],
            "outputs": [[0, 0, 2, 0]],
            "status": {"result": 1, "lane": 0, "codes": {}},
        }
        with self.assertRaisesRegex(ValueError, "bounds"):
            _native_abi.decode_outputs(abi, lambda i, dt: (reads.append(i), np.zeros(4, dt))[1])
        self.assertEqual(reads, [])

    def test_parse_tree_enforces_bijective_slot_coverage_across_api_surfaces(self):
        # Missing output slot (including empty tree and zero-width none / dynamic extents).
        abi_drop_out = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": [
                {"name": "y", "dtype": "f32", "shape": [2]},
                {"name": "dropped", "dtype": "f32", "shape": [2]},
            ],
            "output_tree": [[0, 0, 0]],
            "outputs": [[0, 0, 2, 0], [1, 0, 2, 0]],
            "status": {"result": 2, "lane": 0, "codes": {}},
        }
        reads = []
        with self.assertRaisesRegex(ValueError, r"missing ports: \[1\]"):
            _native_abi.public_ports(abi_drop_out, "outputs")
        with self.assertRaisesRegex(ValueError, r"missing ports: \[1\]"):
            _native_abi.decode_outputs(abi_drop_out, lambda i, dt: (reads.append(i), np.zeros(4, dt))[1])
        self.assertEqual(reads, [])

        abi_empty_tree = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": [{"name": "dropped", "dtype": "f32", "shape": [2]}],
            "output_tree": [],
            "outputs": [[0, 0, 2, 0]],
        }
        with self.assertRaisesRegex(ValueError, r"missing ports: \[0\]"):
            _native_abi.public_ports(abi_empty_tree, "outputs")

        # Dropped zero-width ("none") child and dropped dynamic output with extents.
        with self.assertRaisesRegex(ValueError, r"missing ports: \[1\]"):
            _native_abi.parse_tree(
                [[0, 0, 0]],
                [{"name": "y", "dtype": "f32", "shape": [2]}, {"dtype": "none", "shape": []}],
            )
        abi_drop_dyn = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": [
                {"name": "y", "dtype": "f32", "shape": [2]},
                {"name": "d", "dtype": "f32", "shape": [-1], "capacity": 4, "extents": [[0, 2, 3]]},
            ],
            "output_tree": [[0, 0, 0]],
            "outputs": [[0, 0, 2, 0], [1, 0, 4, 0]],
        }
        with self.assertRaisesRegex(ValueError, r"missing ports: \[1\]"):
            _native_abi.decode_outputs(abi_drop_dyn, lambda i, dt: np.zeros(4, dt))

        # Duplicate output slot with anonymous names (would otherwise return slot 0 twice).
        abi_dup_out = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": [{"dtype": "f32", "shape": [2]}, {"dtype": "f32", "shape": [2]}],
            "output_tree": [[0, 0, 0], [0, 0, 0]],
            "outputs": [[0, 0, 2, 0], [1, 0, 2, 0]],
        }
        with self.assertRaisesRegex(ValueError, "duplicate vector_abi tree slot 0"):
            _native_abi.decode_outputs(abi_dup_out, lambda i, dt: np.zeros(4, dt))

        # Self-referencing optional header slot 0 -> child slot 0.
        abi_self = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [],
            "inputs": [],
            "output_types": [{"name": "o", "dtype": "i64", "shape": []}, {"dtype": "f32", "shape": [2]}],
            "output_tree": [[2, 0, 1], [0, 0, 0]],
            "outputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 2, 0]],
        }
        with self.assertRaisesRegex(ValueError, "duplicate vector_abi tree slot 0"):
            _native_abi.decode_outputs(abi_self, lambda i, dt: np.zeros(4, dt))

        # Duplicate / dropped input slots (including dropped weight port).
        abi_dup_in = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [
                {"dtype": "f32", "shape": [2], "role": "data"},
                {"dtype": "i32", "shape": [2], "role": "data"},
            ],
            "input_tree": [[0, 0, 0], [0, 0, 0]],
            "inputs": [[0, 0, 2, 0], [1, 0, 2, 0]],
            "output_types": [],
            "outputs": [],
        }
        with self.assertRaisesRegex(ValueError, "duplicate vector_abi tree slot 0"):
            _native_abi.public_ports(abi_dup_in, "inputs")
        with self.assertRaisesRegex(ValueError, "duplicate vector_abi tree slot 0"):
            _native_abi.zeros_feeds(abi_dup_in)
        with self.assertRaisesRegex(ValueError, "duplicate vector_abi tree slot 0"):
            _native_abi.validate_feeds(abi_dup_in, {"input_0": np.zeros(2, np.float32), "input_1": np.zeros(2, np.float32)})
        with self.assertRaisesRegex(ValueError, "duplicate vector_abi tree slot 0"):
            _native_abi.encode_inputs(abi_dup_in, {"input_0": np.zeros(2, np.float32), "input_1": np.zeros(2, np.float32)})

        abi_drop_w = {
            "version": 4,
            "rank": 0,
            "lanes": 4,
            "input_types": [
                {"name": "x", "dtype": "f32", "shape": [2], "role": "data"},
                {"name": "w", "dtype": "f32", "shape": [2], "role": "weight"},
            ],
            "input_tree": [[0, 0, 0]],
            "inputs": [[0, 0, 2, 0], [1, 0, 2, 0]],
            "output_types": [],
            "outputs": [],
        }
        with self.assertRaisesRegex(ValueError, r"missing ports: \[1\]"):
            _native_abi.verify_embedded_weights({}, abi_drop_w)

        # Arity, bounds, truncated, trailing, and unknown-kind checks stay rejected.
        bad_trees = [
            ([[0, 0, 1]], "zero children"),
            ([[2, 0, 0]], "one child"),
            ([[2, 0, 2], [0, 1, 0], [0, 2, 0]], "one child"),
            ([[1, 0, 2], [0, 1, 0]], "truncated"),
            ([[0, 2, 0]], "bounds"),
            ([[0, -1, 0]], "bounds"),
            ([[3, 0, 0]], "unknown"),
        ]
        for tree, pattern in bad_trees:
            with self.subTest(bad_tree=tree):
                with self.assertRaisesRegex(ValueError, pattern):
                    _native_abi.parse_tree(
                        tree,
                        [
                            {"dtype": "i64", "shape": []},
                            {"dtype": "f32", "shape": [2]},
                        ],
                    )

    def test_valid_structured_zero_width_empty_seq_and_shared_homes_preserved(self):
        # Empty tree with zero ports is valid.
        self.assertEqual(_native_abi.parse_tree([], []), [])
        # Absent tree preserves flat v1-v4 semantics.
        self.assertEqual(
            _native_abi.parse_tree(None, [{"dtype": "f32", "shape": [2]}, {"dtype": "none", "shape": []}]),
            [("leaf", 0, ()), ("leaf", 1, ())],
        )

        for profile in ("mini", "ref"):
            vl = machine.load(profile).vlanes
            # Root 0: optional(sequence(count=0)) (slots 0, 1)
            # Root 1: sequence(count=2) of [none child (slot 3), dynamic f32 child (slot 4)] (header slot 2)
            # Root 2: f32 leaf (slot 5) sharing physical home with root 1's child in manifest
            abi = {
                "version": 4,
                "rank": 0,
                "lanes": vl,
                "input_types": [
                    {"name": "opt_empty_seq", "dtype": "i64", "shape": [], "role": "data"},
                    {"dtype": "i64", "shape": [], "role": "data"},
                ],
                "input_tree": [[2, 0, 1], [1, 1, 0]],
                "inputs": [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [1, 0, 1, 1]],
                "output_types": [
                    {"name": "opt_empty", "dtype": "i64", "shape": []},  # slot 0
                    {"dtype": "i64", "shape": []},  # slot 1 (empty seq)
                    {"name": "mixed_seq", "dtype": "i64", "shape": []},  # slot 2
                    {"dtype": "none", "shape": []},  # slot 3 (zero-width child)
                    {"dtype": "f32", "shape": [-1], "capacity": 2, "extents": [[0, 8, 9]]},  # slot 4
                    {"name": "tail", "dtype": "f32", "shape": [2]},  # slot 5
                ],
                "output_tree": [
                    [2, 0, 1], [1, 1, 0],
                    [1, 2, 2], [0, 3, 0], [0, 4, 0],
                    [0, 5, 0],
                ],
                "outputs": [
                    [0, 0, 1, 0], [0, 0, 1, 1],
                    [1, 0, 1, 0], [1, 0, 1, 1],
                    [2, 0, 1, 0], [2, 0, 1, 1],
                    [4, 0, 2, 0],
                    [5, 0, 2, 0],
                ],
            }
            payload = np.array([2.5, -0.0], np.float32)

            def _read(idx, dt, _vl=vl):
                u = np.zeros(_vl, np.uint32)
                if idx == 0:
                    u[0] = 1
                    return u.view(dt)
                if idx == 2:
                    u[0] = 0
                    return u.view(dt)
                if idx == 4:
                    u[0] = 2
                    return u.view(dt)
                if idx == 8:
                    u[0] = 1  # dynamic child len = 1
                    return u.view(dt)
                if idx in (6, 7):
                    out = np.zeros(_vl, np.float32)
                    out[:2] = payload
                    return out.view(dt)
                return u.view(dt)

            pub_in = _native_abi.public_ports(abi, "inputs")
            pub_out = _native_abi.public_ports(abi, "outputs")
            self.assertEqual([p["name"] for p in pub_in], ["opt_empty_seq"])
            self.assertEqual([p["name"] for p in pub_out], ["opt_empty", "mixed_seq", "tail"])

            enc = _native_abi.encode_inputs(abi, {"opt_empty_seq": []})
            self.assertEqual(int(enc[0][0]), 1)
            self.assertEqual(int(enc[2][0]), 0)

            dec, st = _native_abi.decode_outputs(abi, _read)
            self.assertEqual(st, 0)
            self.assertEqual(dec["opt_empty"], [])
            self.assertEqual(len(dec["mixed_seq"]), 2)
            self.assertIsNone(dec["mixed_seq"][0])
            self.assertEqual(dec["mixed_seq"][1].tobytes(), payload[:1].tobytes())
            self.assertEqual(dec["tail"].tobytes(), payload.tobytes())

            # Shared physical home between slot 4 (vec 6) and slot 5 (vec 7) is legal.
            manifest = {
                "args": [{"index": i, "addr": i, "slices": [0], "dtype": "i32"} for i in range(4)],
                "results": [
                    {"addr": 10 + i, "slices": [0], "dtype": "f32" if i in (6, 7) else "i32"}
                    for i in range(10)
                ],
            }
            manifest["results"][7]["addr"] = manifest["results"][6]["addr"]
            bound = _native_abi.bind_ports(abi, manifest, pub_in, pub_out)
            self.assertEqual(bound["outputs_vectors"][6]["homes"], bound["outputs_vectors"][7]["homes"])


if __name__ == "__main__":
    unittest.main()
