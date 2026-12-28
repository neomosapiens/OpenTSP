"""Focused CPU-only regressions for tspc.session journal dtype tags and payload validation.

Pure CPU test requiring no torch, native tools, or ISS simulation.
"""
import sys
import unittest

import ml_dtypes
import numpy as np

from tspc.contracts import canonical, decode, digest
from tspc.faults import AdmissionError
from tspc.session import _pack, _unpack


_STD_DTYPES = (
    ("bool", np.dtype("bool"), np.array([True, False], dtype=np.bool_)),
    ("int8", np.dtype("int8"), np.array([-128, 127], dtype=np.int8)),
    ("int16", np.dtype("int16"), np.array([-32768, 32767], dtype=np.int16)),
    ("int32", np.dtype("int32"), np.array([-2147483648, 2147483647], dtype=np.int32)),
    ("int64", np.dtype("int64"), np.array([-2**63, 2**63 - 1], dtype=np.int64)),
    ("uint8", np.dtype("uint8"), np.array([0, 255], dtype=np.uint8)),
    ("uint16", np.dtype("uint16"), np.array([0, 65535], dtype=np.uint16)),
    ("uint32", np.dtype("uint32"), np.array([0, 2**32 - 1], dtype=np.uint32)),
    ("uint64", np.dtype("uint64"), np.array([0, 2**64 - 1], dtype=np.uint64)),
    ("float16", np.dtype("float16"), np.array([-0.0, 1.5], dtype=np.float16)),
    ("float32", np.dtype("float32"), np.array([-0.0, float("nan")], dtype=np.float32)),
    ("float64", np.dtype("float64"), np.array([-0.0, float("inf")], dtype=np.float64)),
)

_ML_DTYPE_NAMES = (
    "bfloat16",
    "int2",
    "uint2",
    "int4",
    "uint4",
    "float4_e2m1fn",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
)


class SessionJournalTypesTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook

        def capture(args):
            self._unraisables.append(repr(args.exc_value))

        sys.unraisablehook = capture

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def _roundtrip(self, arr):
        pk = _pack({"x": arr})
        raw = canonical(pk)
        up = _unpack(decode(raw))
        self.assertEqual(list(up), ["x"])
        return pk["x"], up["x"]

    def test_standard_numpy_dtypes_shapes_and_preserves_str_tags(self):
        for name, dt, vec in _STD_DTYPES:
            for kind, arr in (
                ("1d", vec),
                ("0d", np.array(vec[0], dtype=dt)),
                ("empty", np.empty((0, 2), dtype=dt)),
            ):
                with self.subTest(dtype=name, kind=kind):
                    entry, got = self._roundtrip(arr)
                    self.assertEqual(entry["dtype"], dt.str)
                    self.assertEqual(got.dtype, dt)
                    self.assertEqual(got.shape, arr.shape)
                    self.assertEqual(got.tobytes(), arr.tobytes())

    def test_ml_dtypes_including_float8_e5m2_roundtrip_by_name(self):
        for name in _ML_DTYPE_NAMES:
            dt = np.dtype(getattr(ml_dtypes, name))
            raw_bytes = bytes((0x00, 0x3C, 0x7F, 0xFF))[: dt.itemsize * 2]
            vec = np.frombuffer(raw_bytes, dtype=dt).copy()
            for kind, arr in (
                ("1d", vec),
                ("0d", np.array(vec[0], dtype=dt)),
                ("empty", np.empty((0, 2), dtype=dt)),
            ):
                with self.subTest(dtype=name, kind=kind):
                    entry, got = self._roundtrip(arr)
                    self.assertEqual(entry["dtype"], name)
                    self.assertEqual(got.dtype, dt)
                    self.assertEqual(got.shape, arr.shape)
                    self.assertEqual(got.tobytes(), arr.tobytes())

    def test_extra_numpy_dtypes_and_noncontiguous_preserve_bytes_and_tags(self):
        cases = (
            ("be_f32", np.array([1.25, -0.0], dtype=">f4"), ">f4"),
            ("fixed_S4", np.array([b"ab", b"xy\x00z"], dtype="|S4"), "|S4"),
            ("fixed_U2", np.array(["a", "\u00e9"], dtype="<U2"), "<U2"),
            ("noncontig_T", np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32).T, "<f4"),
        )
        for label, arr, want_tag in cases:
            with self.subTest(case=label):
                entry, got = self._roundtrip(arr)
                self.assertEqual(entry["dtype"], want_tag)
                self.assertEqual(got.dtype, arr.dtype)
                self.assertEqual(got.shape, arr.shape)
                self.assertEqual(got.tobytes(), arr.tobytes(order="C"))

    def test_pack_rejects_non_ndarray_scalars_consistent_with_prepare(self):
        for bad in (
            np.int32(3),
            np.float32(1.0),
            ml_dtypes.bfloat16(1.0),
            ml_dtypes.float8_e5m2(1.0),
            b"hi",
            "hi",
        ):
            with self.subTest(type=type(bad).__name__):
                with self.assertRaises(ValueError):
                    _pack({"x": bad})

    def test_legacy_v1_v2_void_decode_compat(self):
        bf = np.array([1.5, -2.0], dtype=ml_dtypes.bfloat16)
        up_bf = _unpack(
            {"y": {"shape": [2], "dtype": "|V2", "data": bf.tobytes().hex()}},
            sig_by_name={"y": {"name": "y", "dtype": "bfloat16"}},
        )
        self.assertEqual(up_bf["y"].dtype, np.dtype(ml_dtypes.bfloat16))
        self.assertEqual(up_bf["y"].tobytes(), bf.tobytes())

        e5m2 = np.frombuffer(bytes([0x3C, 0xBC]), dtype=ml_dtypes.float8_e5m2).copy()
        up_e5 = _unpack(
            {"y": {"shape": [2], "dtype": "|V1", "data": e5m2.tobytes().hex()}},
            sig_by_name={"y": {"name": "y", "dtype": "float8_e5m2"}},
        )
        self.assertEqual(up_e5["y"].dtype, np.dtype(ml_dtypes.float8_e5m2))
        self.assertEqual(up_e5["y"].tobytes(), e5m2.tobytes())

        # Void tag with output_trees / port_types path also preserves bfloat16 bytes.
        up_tree = _unpack(
            {"y": {"shape": [2], "dtype": "<V2", "data": bf.tobytes().hex()}},
            output_trees={"y": ("leaf", 0, ())},
            port_types=[{"dtype": "bf16"}],
        )
        self.assertEqual(up_tree["y"].dtype, np.dtype(ml_dtypes.bfloat16))
        self.assertEqual(up_tree["y"].tobytes(), bf.tobytes())

    def test_historical_f32_digest_unchanged(self):
        arr = np.array([1.0, -0.0], dtype=np.float32)
        pk = _pack({"x": arr})
        self.assertEqual(pk, {"x": {"shape": (2,), "dtype": "<f4", "data": arr.tobytes().hex()}})
        self.assertEqual(
            digest(pk),
            digest({"x": {"shape": (2,), "dtype": "<f4", "data": "0000803f00000080"}}),
        )

    def test_malformed_numeric_and_sequence_payloads_raise_admission_error(self):
        cases = (
            ("seq_missing_items", {"container": "sequence"}),
            ("seq_items_str", {"container": "sequence", "items": "abc"}),
            ("seq_items_int", {"container": "sequence", "items": 42}),
            ("seq_unknown_container", {"container": "tuple", "items": []}),
            ("num_bad_shape_neg", {"shape": [-1], "dtype": "<f4", "data": ""}),
            ("num_bad_shape_bool", {"shape": [True], "dtype": "<f4", "data": "00000000"}),
            ("num_bad_shape_int", {"shape": 1, "dtype": "<f4", "data": "00000000"}),
            ("num_bad_data_type", {"shape": [1], "dtype": "<f4", "data": 123}),
            ("num_bad_hex", {"shape": [1], "dtype": "<f4", "data": "zzzzzzzz"}),
            ("num_odd_hex", {"shape": [1], "dtype": "<f4", "data": "000"}),
            ("num_short_bytes", {"shape": [2], "dtype": "<f4", "data": "00000000"}),
            ("num_extra_bytes", {"shape": [1], "dtype": "<f4", "data": "0000000000000000"}),
            ("num_unknown_dtype", {"shape": [1], "dtype": "not_a_dtype", "data": "00000000"}),
            ("num_bad_void_dtype", {"shape": [1], "dtype": "|Vbad", "data": "00"}),
        )
        for label, payload in cases:
            with self.subTest(case=label):
                with self.assertRaises(AdmissionError):
                    _unpack({"x": payload})


if __name__ == "__main__":
    unittest.main()
