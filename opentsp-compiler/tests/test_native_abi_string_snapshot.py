"""Focused CPU-only regressions for immutable string snapshotting in _native_abi.validate_feeds.

Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
import sys
import unittest

import numpy as np

from tspc import _native_abi
from tspc._execution import prepare
from tspc.contracts import digest
from tspc.session import _pack


class NativeAbiStringSnapshotTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook

        def capture(args):
            self._unraisables.append(repr(args.exc_value))

        sys.unraisablehook = capture

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_mutating_object_array_and_bytearray_after_prepare_does_not_alter_admitted_key_or_packet(self):
        abi = {
            "version": 4,
            "input_types": [
                {"name": "s", "role": "data", "dtype": "string", "shape": [2], "capacity": 2, "string_capacity": 8},
                {"name": "seq", "dtype": "none", "shape": []},
                {"dtype": "string", "shape": [1], "capacity": 1, "string_capacity": 4},
                {"dtype": "none", "shape": []},
                {"dtype": "string", "shape": [1], "capacity": 1, "string_capacity": 8},
            ],
            "input_tree": [[0, 0, 0], [1, 1, 2], [0, 2, 0], [2, 3, 1], [0, 4, 0]],
            "output_types": [],
        }
        sig = [{"name": "s", "dtype": "string", "shape": [2]}, {"name": "seq", "dtype": "sequence", "shape": []}]
        ba_utf8 = bytearray("caf\u00e9".encode("utf-8"))
        ba_bad = bytearray(b"\xff\x00")
        arr = np.empty((2,), dtype=object)
        arr[0] = ba_utf8
        arr[1] = ba_bad

        ba_seq0 = bytearray(b"x")
        arr_seq0 = np.empty((1,), dtype=object)
        arr_seq0[0] = ba_seq0
        arr_seq1 = np.empty((1,), dtype=object)
        arr_seq1[0] = "ok"

        admitted = prepare(sig, {"s": arr, "seq": [arr_seq0, arr_seq1]}, vector_abi=abi)
        self.assertIsNot(admitted["s"], arr)
        self.assertIsNot(admitted["seq"][0], arr_seq0)
        self.assertIsNot(admitted["seq"][1], arr_seq1)
        self.assertEqual(admitted["s"].shape, (2,))
        self.assertEqual(admitted["s"].dtype, np.dtype(object))
        self.assertEqual([type(x) for x in admitted["s"]], [bytes, bytes])
        self.assertEqual(list(admitted["s"]), ["caf\u00e9".encode("utf-8"), b"\xff\x00"])
        self.assertIs(type(admitted["seq"][0][0]), bytes)
        self.assertIs(type(admitted["seq"][1][0]), str)

        before_pack = _pack(admitted)
        before_key = digest(before_pack)

        # Mutate every caller container and bytearray cell after prepare (even exceeding string_capacity).
        ba_utf8[:] = b"MUTATED_TOO_LONG"
        ba_bad[:] = b"Z"
        arr[0] = "changed"
        ba_seq0[:] = b"OVERCAP"
        arr_seq0[0] = "nope"
        arr_seq1[0] = "nope"

        after_pack = _pack(admitted)
        self.assertEqual(after_pack, before_pack)
        self.assertEqual(digest(after_pack), before_key)
        self.assertEqual(list(admitted["s"]), ["caf\u00e9".encode("utf-8"), b"\xff\x00"])
        self.assertEqual(list(admitted["seq"][0]), [b"x"])
        self.assertEqual(list(admitted["seq"][1]), ["ok"])

    def test_scalar_noncontig_empty_and_cell_kinds_preserved_without_aliasing(self):
        abi = {
            "version": 4,
            "input_types": [
                {"name": "sc", "role": "data", "dtype": "string", "shape": [], "capacity": 1, "string_capacity": 8},
                {"name": "nc", "role": "data", "dtype": "string", "shape": [3, 2], "capacity": 6, "string_capacity": 8},
                {"name": "em", "role": "data", "dtype": "string", "shape": [0, 2], "capacity": 4, "string_capacity": 4},
                {"name": "ks", "role": "data", "dtype": "string", "shape": [4], "capacity": 4, "string_capacity": 8},
            ],
            "input_tree": [[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]],
            "output_types": [],
        }
        ba_sc = bytearray(b"a\x00b")
        sc = np.empty((), dtype=object)
        sc[()] = ba_sc

        base_nc = np.array([["a", "b", "c"], ["d", "e", "f"]], dtype=object)
        nc = base_nc.T
        self.assertFalse(nc.flags.c_contiguous)

        em = np.empty((0, 2), dtype=object)

        ks = np.empty((4,), dtype=object)
        ks[0] = "u\u00e9"
        ks[1] = np.str_("np")
        ks[2] = b"\xfe\x01"
        ks[3] = np.bytes_(b"nb")

        admitted = _native_abi.validate_feeds(abi, {"sc": sc, "nc": nc, "em": em, "ks": ks})
        ba_sc[:] = b"OVER"
        sc[()] = "other"
        base_nc[0, 0] = "Z"
        ks[0] = "X"

        self.assertEqual(admitted["sc"].shape, ())
        self.assertEqual(admitted["sc"].item(), b"a\x00b")
        self.assertIs(type(admitted["sc"].item()), bytes)

        self.assertEqual(admitted["nc"].shape, (3, 2))
        self.assertTrue(admitted["nc"].flags.c_contiguous)
        self.assertEqual(admitted["nc"].tolist(), [["a", "d"], ["b", "e"], ["c", "f"]])

        self.assertEqual(admitted["em"].shape, (0, 2))
        self.assertIsNot(admitted["em"], em)

        self.assertEqual(list(admitted["ks"]), ["u\u00e9", "np", b"\xfe\x01", b"nb"])
        self.assertEqual([type(x) for x in admitted["ks"]], [str, str, bytes, bytes])

        # Capacity rejection still fires cleanly before returning snapshot.
        over = np.empty((), dtype=object)
        over[()] = bytearray(b"123456789")
        with self.assertRaises(ValueError):
            _native_abi.validate_feeds(
                {
                    "version": 4,
                    "input_types": [abi["input_types"][0]],
                    "input_tree": [[0, 0, 0]],
                    "output_types": [],
                },
                {"sc": over},
            )


if __name__ == "__main__":
    unittest.main()
