"""Focused CPU-only regressions for tspc.session legacy tag and string replay parity.

Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
import subprocess
import sys
import unittest

import ml_dtypes
import numpy as np

from tspc import _native_abi
from tspc.contracts import canonical, decode, digest
from tspc.faults import AdmissionError
from tspc.session import _pack, _restore_output_values, _unpack


class SessionLegacyCompatTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook

        def capture(args):
            self._unraisables.append(repr(args.exc_value))

        sys.unraisablehook = capture

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_fresh_subprocess_float8_e5m2_unpack_lazy_import(self):
        code = (
            "import sys\n"
            "assert 'ml_dtypes' not in sys.modules\n"
            "from tspc.session import _unpack\n"
            "out = _unpack({'x': {'shape': [1], 'dtype': 'float8_e5m2', 'data': '3c'}})\n"
            "assert out['x'].dtype.name == 'float8_e5m2'\n"
            "assert out['x'].tobytes().hex() == '3c'\n"
            "assert 'ml_dtypes' in sys.modules\n"
        )
        subprocess.run([sys.executable, "-u", "-B", "-c", code], check=True, timeout=15)

    def test_legacy_f1_tag_requires_unambiguous_1byte_float_metadata(self):
        abi_e5 = [{"name": "y", "role": "data", "dtype": "f8E5M2", "shape": [1]}]
        tree_e5 = _native_abi.parse_tree([[0, 0, 0]], abi_e5, allow_empty_optional=True)[0]
        got_tree = _unpack(
            {"y": {"shape": [1], "dtype": "<f1", "data": "3c"}},
            output_trees={"y": tree_e5},
            port_types=abi_e5,
        )
        self.assertEqual(got_tree["y"].dtype, np.dtype(ml_dtypes.float8_e5m2))
        self.assertEqual(got_tree["y"].tobytes().hex(), "3c")

        got_sig = _unpack(
            {"y": {"shape": [1], "dtype": "<f1", "data": "3c"}},
            sig_by_name={"y": {"name": "y", "dtype": "float8_e5m2"}},
        )
        self.assertEqual(got_sig["y"].dtype, np.dtype(ml_dtypes.float8_e5m2))
        self.assertEqual(got_sig["y"].tobytes().hex(), "3c")

        # Without metadata or with a non-float/void-kind ABI (e.g. f8E4M3FN), <f1 must stay rejected.
        with self.assertRaises(AdmissionError):
            _unpack({"y": {"shape": [1], "dtype": "<f1", "data": "3c"}})
        with self.assertRaises(AdmissionError):
            _unpack(
                {"y": {"shape": [1], "dtype": "<f1", "data": "3c"}},
                output_trees={"y": tree_e5},
                port_types=[{"name": "y", "role": "data", "dtype": "f8E4M3FN", "shape": [1]}],
            )
        with self.assertRaises(AdmissionError):
            _unpack(
                {"y": {"shape": [1], "dtype": "<f1", "data": "3c"}},
                sig_by_name={"y": {"name": "y", "dtype": "int8"}},
            )

    def test_optional_wrapping_sequence_preserves_legacy_v2_child_metadata(self):
        bf = np.array([1.5, -2.0], dtype=ml_dtypes.bfloat16)
        abi_os = [
            {"name": "y", "dtype": "none", "shape": []},
            {"dtype": "none", "shape": []},
            {"dtype": "bf16", "shape": [2]},
        ]
        root_os = _native_abi.parse_tree([[2, 0, 1], [1, 1, 1], [0, 2, 0]], abi_os, allow_empty_optional=True)[0]
        packed = {"y": {"container": "sequence", "items": [{"shape": [2], "dtype": "<V2", "data": bf.tobytes().hex()}]}}
        got = _unpack(packed, output_trees={"y": root_os}, port_types=abi_os)
        self.assertEqual(got["y"][0].dtype, np.dtype(ml_dtypes.bfloat16))
        self.assertEqual(got["y"][0].tobytes(), bf.tobytes())

    def test_restore_output_values_matches_valid_abi_tree_string_types_recursively(self):
        # Top-level string leaf descriptor and matching array with valid UTF-8, empty, and invalid byte.
        leaf_types = [
            {"name": "s", "role": "data", "dtype": "string", "shape": [4], "capacity": 4, "string_capacity": 8}
        ]
        leaf_abi = {"output_types": leaf_types, "output_tree": [[0, 0, 0]]}
        leaf_root = _native_abi.parse_tree(leaf_abi["output_tree"], leaf_types, allow_empty_optional=True)[0]
        leaf_ports = _native_abi.public_ports(leaf_abi, "outputs")
        self.assertEqual(leaf_ports[0]["dtype"], "string")

        val = np.array(["a", "", "caf\u00e9", b"\xff"], dtype=object)
        packed = decode(canonical(_pack({"s": val})))
        restored = _restore_output_values(
            packed,
            {"s": {"name": "s", "dtype": "string", "shape": [4]}},
            output_trees={"s": leaf_root},
            port_types=leaf_types,
            output_order=["s"],
            vector_abi=leaf_abi,
        )
        self.assertEqual(restored["s"].dtype, np.dtype(object))
        self.assertEqual(restored["s"].shape, (4,))
        self.assertEqual(list(restored["s"]), ["a", "", "caf\u00e9", b"\xff"])
        self.assertEqual([type(x) for x in restored["s"]], [str, str, str, bytes])

        # Raw _unpack and non-vector_abi restore keep every string element as bytes (sj40 contract).
        raw_up = _unpack(packed)
        self.assertTrue(all(type(x) is bytes for x in raw_up["s"]))
        plain_restored = _restore_output_values(packed, {"s": {"name": "s", "dtype": "string", "shape": [4]}})
        self.assertTrue(all(type(x) is bytes for x in plain_restored["s"]))

        # Nested output with matching valid tree descriptor: sequence([leaf, optional(leaf), sequence([leaf])])
        nested_types = [
            {"name": "n", "dtype": "none", "shape": []},
            {"dtype": "string", "shape": [4], "capacity": 4, "string_capacity": 8},
            {"dtype": "none", "shape": []},
            {"dtype": "string", "shape": [4], "capacity": 4, "string_capacity": 8},
            {"dtype": "none", "shape": []},
            {"dtype": "string", "shape": [4], "capacity": 4, "string_capacity": 8},
        ]
        nested_tree = [
            [1, 0, 3],
            [0, 1, 0],
            [2, 2, 1],
            [0, 3, 0],
            [1, 4, 1],
            [0, 5, 0],
        ]
        nested_abi = {"output_types": nested_types, "output_tree": nested_tree}
        nested_root = _native_abi.parse_tree(nested_tree, nested_types, allow_empty_optional=True)[0]
        nested_ports = _native_abi.public_ports(nested_abi, "outputs")
        self.assertEqual(nested_ports[0]["container"], "sequence")
        self.assertEqual(nested_ports[0]["capacity"], 3)

        # Include a second numeric output to verify output_order preservation alongside nested strings.
        num = np.array([1.5], dtype=np.float32)
        nested_packed = decode(canonical(_pack({"z": num, "n": [val, None, [val]]})))
        nested_restored = _restore_output_values(
            nested_packed,
            {"n": {"name": "n", "dtype": "sequence", "shape": []}, "z": {"name": "z", "dtype": "float32", "shape": [1]}},
            output_trees={"n": nested_root},
            port_types=nested_types,
            output_order=["n", "z"],
            vector_abi=nested_abi,
        )
        self.assertEqual(list(nested_restored), ["n", "z"])
        self.assertEqual(nested_restored["z"].dtype, np.float32)
        self.assertEqual(nested_restored["z"].tobytes(), num.tobytes())
        seq_out = nested_restored["n"]
        self.assertIsInstance(seq_out, list)
        self.assertEqual(len(seq_out), 3)
        self.assertEqual([type(x) for x in seq_out[0]], [str, str, str, bytes])
        self.assertEqual(list(seq_out[0]), ["a", "", "caf\u00e9", b"\xff"])
        self.assertIsNone(seq_out[1])
        self.assertEqual([type(x) for x in seq_out[2][0]], [str, str, str, bytes])
        self.assertEqual(list(seq_out[2][0]), ["a", "", "caf\u00e9", b"\xff"])

    def test_historical_dtype_str_digest_remains_distinct_from_dtype_name(self):
        # Documents that legacy HEAD dtype.str digests (<V2, <f1) are not silently conflated with new dtype.name tags.
        bf = np.array([1.5, -2.0], dtype=ml_dtypes.bfloat16)
        e5 = np.frombuffer(b"\x3c", dtype=ml_dtypes.float8_e5m2).copy()
        for arr in (bf, e5):
            new_pk = _pack({"x": arr})
            old_pk = {"x": {"shape": arr.shape, "dtype": arr.dtype.str, "data": arr.tobytes().hex()}}
            self.assertNotEqual(digest(["st", 1, 0, new_pk]), digest(["st", 1, 0, old_pk]))


if __name__ == "__main__":
    unittest.main()
