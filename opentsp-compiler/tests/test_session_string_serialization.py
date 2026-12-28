"""Focused CPU-only regressions for canonical value-based string serialization in tspc.session.

Exercises tspc._execution.prepare -> tspc.session._pack -> contracts.canonical/decode -> _unpack
per tspc/docs/native-structure/README.md. Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
import json
import subprocess
import sys
import unittest

import ml_dtypes
import numpy as np

from tspc._execution import prepare
from tspc.contracts import canonical, decode, digest
from tspc.faults import AdmissionError
from tspc.session import _pack, _unpack


def _vabi_string(name="s", shape=(2,), cap=4, str_cap=16):
    return {
        "version": 4,
        "input_types": [
            {"name": name, "role": "data", "dtype": "string", "shape": list(shape), "capacity": cap, "string_capacity": str_cap}
        ],
        "output_types": [],
    }


class SessionStringJournalTests(unittest.TestCase):
    def _assert_string_array_equal(self, got, want_bytes, want_shape):
        self.assertIsInstance(got, np.ndarray)
        self.assertEqual(got.dtype, np.dtype(object))
        self.assertEqual(got.shape, tuple(want_shape))
        flat = list(got.ravel(order="C"))
        self.assertEqual(flat, list(want_bytes))
        self.assertTrue(all(type(x) is bytes for x in flat))

    def test_prepare_pack_canonical_unpack_fresh_equal_bytes_and_str(self):
        sig = [{"name": "s", "dtype": "string", "shape": [2]}]
        vabi = _vabi_string(shape=(2,))
        a = np.array([b"hi\x00\xff", b""], dtype=object)
        b = np.array([bytes(bytearray(b"hi\x00\xff")), bytes(bytearray(b""))], dtype=object)
        pa = prepare(sig, {"s": a}, vector_abi=vabi)
        pb = prepare(sig, {"s": b}, vector_abi=vabi)
        pka = _pack(pa)
        pkb = _pack(pb)
        self.assertEqual(pka["s"]["dtype"], "string")
        self.assertEqual(pka["s"]["strings"], ["686900ff", ""])
        self.assertNotIn("data", pka["s"])
        self.assertEqual(digest(pka), digest(pkb))

        up = _unpack(decode(canonical(pka)))
        self.assertEqual(list(up), ["s"])
        self._assert_string_array_equal(up["s"], [b"hi\x00\xff", b""], (2,))

        # Multibyte UTF-8 str round-trips as exact UTF-8 bytes and matches equal bytes digest.
        s_str = np.array(["caf\u00e9", "\U0001f680"], dtype=object)
        s_byt = np.array(["caf\u00e9".encode("utf-8"), "\U0001f680".encode("utf-8")], dtype=object)
        pk_str = _pack(prepare(sig, {"s": s_str}, vector_abi=vabi))
        pk_byt = _pack(prepare(sig, {"s": s_byt}, vector_abi=vabi))
        self.assertEqual(digest(pk_str), digest(pk_byt))
        up_str = _unpack(decode(canonical(pk_str)))
        self._assert_string_array_equal(up_str["s"], [b"caf\xc3\xa9", b"\xf0\x9f\x9a\x80"], (2,))

        # Distinct byte values (incl. embedded NUL / empty / invalid UTF-8) give distinct digests.
        digs = {
            digest(_pack(prepare(sig, {"s": np.array(pair, dtype=object)}, vector_abi=vabi)))
            for pair in (
                [b"", b""],
                [b"\x00", b""],
                [b"a", b""],
                [b"a\x00", b""],
                [b"\xff", b""],
                [b"\xfe", b""],
            )
        }
        self.assertEqual(len(digs), 6)

    def test_scalar_zero_size_noncontiguous_and_containers(self):
        # 0-D scalar bytes (with NUL).
        sc = np.array(b"ab\x00c", dtype=object)
        pk_sc = _pack(prepare([{"name": "s", "dtype": "string", "shape": []}], {"s": sc}, vector_abi=_vabi_string(shape=(), cap=1)))
        self.assertEqual(pk_sc["s"], {"shape": (), "dtype": "string", "strings": ["61620063"]})
        self._assert_string_array_equal(_unpack(decode(canonical(pk_sc)))["s"], [b"ab\x00c"], ())

        # Zero-sized tensors emit empty strings array.
        z = np.empty((0, 2), dtype=object)
        pk_z = _pack(prepare([{"name": "s", "dtype": "string", "shape": [0, 2]}], {"s": z}, vector_abi=_vabi_string(shape=(0, 2), cap=4)))
        self.assertEqual(pk_z["s"], {"shape": (0, 2), "dtype": "string", "strings": []})
        self._assert_string_array_equal(_unpack(decode(canonical(pk_z)))["s"], [], (0, 2))

        # Non-C-contiguous transpose preserves row-major order.
        raw_nc = np.array([[b"a", b"b"], [b"c", b"d"]], dtype=object).T
        self.assertFalse(raw_nc.flags.c_contiguous)
        pk_nc = _pack({"s": raw_nc})
        self.assertEqual(pk_nc["s"]["strings"], ["61", "63", "62", "64"])
        self._assert_string_array_equal(_unpack(decode(canonical(pk_nc)))["s"], [b"a", b"c", b"b", b"d"], (2, 2))

        # Optional (None) and nested sequence containers with ordered output dict keys.
        ordered = {
            "opt_none": None,
            "seq_empty": [],
            "seq_mixed": [np.array([b"x\x00"], dtype=object), None, np.array(["\u00e9"], dtype=object)],
        }
        pk_c = _pack(ordered)
        up_c = _unpack(decode(canonical(pk_c)))
        self.assertEqual(list(up_c), ["opt_none", "seq_empty", "seq_mixed"])
        self.assertIsNone(up_c["opt_none"])
        self.assertEqual(up_c["seq_empty"], [])
        self.assertEqual(len(up_c["seq_mixed"]), 3)
        self._assert_string_array_equal(up_c["seq_mixed"][0], [b"x\x00"], (1,))
        self.assertIsNone(up_c["seq_mixed"][1])
        self._assert_string_array_equal(up_c["seq_mixed"][2], [b"\xc3\xa9"], (1,))

    def test_cross_process_fresh_heap_digest_and_roundtrip(self):
        code = (
            "import json, numpy as np\n"
            "from tspc.contracts import canonical, digest\n"
            "from tspc.session import _pack\n"
            "arr = np.array([bytes(bytearray(b'k\\x00\\xff')), 'caf\\u00e9'], dtype=object)\n"
            "pk = _pack({'s': arr})\n"
            "print(json.dumps({'digest': digest(pk), 'hex': canonical(pk).hex()}))\n"
        )
        r1 = json.loads(subprocess.check_output([sys.executable, "-u", "-B", "-c", code], text=True, timeout=15))
        r2 = json.loads(subprocess.check_output([sys.executable, "-u", "-B", "-c", code], text=True, timeout=15))
        self.assertEqual(r1["digest"], r2["digest"])
        self.assertEqual(r1["hex"], r2["hex"])
        up = _unpack(decode(bytes.fromhex(r1["hex"])))
        self._assert_string_array_equal(up["s"], [b"k\x00\xff", b"caf\xc3\xa9"], (2,))

    def test_rejects_legacy_object_and_malformed_journal_payloads(self):
        bad_payloads = [
            {"s": {"shape": [2], "dtype": "|O", "data": "00" * 16}},
            {"s": {"shape": [2], "dtype": "<O", "data": "00" * 16}},
            {"s": {"shape": [2], "dtype": ">O", "data": "00" * 16}},
            {"s": {"shape": [2], "dtype": "object", "data": "00" * 16}},
            {"s": {"shape": [1], "dtype": "string", "strings": ["61"], "data": "61"}},
            {"s": {"shape": [1], "dtype": "string"}},
            {"s": {"shape": [0, 2], "dtype": "string", "strings": ["61"]}},
            {"s": {"shape": [2], "dtype": "string", "strings": ["61"]}},
            {"s": {"shape": [-1], "dtype": "string", "strings": []}},
            {"s": {"shape": [True], "dtype": "string", "strings": ["61"]}},
            {"s": {"shape": [1], "dtype": "string", "strings": ["6"]}},
            {"s": {"shape": [1], "dtype": "string", "strings": ["61 62"]}},
            {"s": {"shape": [1], "dtype": "string", "strings": ["zz"]}},
            {"s": {"shape": [1], "dtype": "string", "strings": [61]}},
            {"s": {"shape": [1], "dtype": "<f4", "data": "00000000", "strings": []}},
            {"s": {"shape": [1], "dtype": "<f4"}},
            {"s": "not-a-dict"},
            {"s": {"dtype": 123, "shape": [1], "data": "00"}},
        ]
        for idx, bad in enumerate(bad_payloads):
            with self.subTest(bad_idx=idx, bad=bad):
                with self.assertRaises(AdmissionError):
                    _unpack(bad)

        # Reject non-string Python objects inside object-dtype arrays on _pack.
        for bad_item in (123, None, object()):
            arr = np.empty((1,), dtype=object)
            arr[0] = bad_item
            with self.assertRaises(ValueError):
                _pack({"s": arr})

    def test_preserves_numeric_noncontig_bf16_and_legacy_v2_compat(self):
        # Standard <f4 digest & signed zero / NaN bits preserved.
        f32 = np.array([-0.0, 0.0], dtype=np.float32)
        pk_f = _pack({"x": f32})
        self.assertEqual(pk_f["x"]["dtype"], "<f4")
        up_f = _unpack(decode(canonical(pk_f)))
        self.assertEqual(up_f["x"].tobytes(), f32.tobytes())

        # Non-contiguous numeric array preserves C-order bytes.
        nc = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32).T
        self.assertFalse(nc.flags.c_contiguous)
        up_nc = _unpack(decode(canonical(_pack({"n": nc}))))
        np.testing.assert_array_equal(up_nc["n"], nc)
        self.assertEqual(up_nc["n"].tobytes(), nc.tobytes(order="C"))

        # bfloat16 uses dtype.name and legacy "|V2" still decodes via spec / output_trees.
        bf = np.array([1.5, -2.0], dtype=ml_dtypes.bfloat16)
        pk_bf = _pack({"y": bf})
        self.assertEqual(pk_bf["y"]["dtype"], "bfloat16")
        up_bf = _unpack(decode(canonical(pk_bf)))
        self.assertEqual(up_bf["y"].dtype, np.dtype(ml_dtypes.bfloat16))
        self.assertEqual(up_bf["y"].tobytes(), bf.tobytes())

        legacy_v2 = {"y": {"shape": [2], "dtype": "|V2", "data": bf.tobytes().hex()}}
        up_leg = _unpack(legacy_v2, sig_by_name={"y": {"name": "y", "dtype": "bfloat16"}})
        self.assertEqual(up_leg["y"].dtype, np.dtype(ml_dtypes.bfloat16))
        self.assertEqual(up_leg["y"].tobytes(), bf.tobytes())


if __name__ == "__main__":
    unittest.main()
