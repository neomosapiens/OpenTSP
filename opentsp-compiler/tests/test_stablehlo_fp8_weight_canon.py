"""CPU regression tests for logical f8E4M3FN weight canonicalization in _validate_stablehlo_ir0."""

import sys
import unittest

import ml_dtypes
import numpy as np
from mlir import ir
from mlir.dialects import stablehlo

from tspc import _native_abi as na, machine, pipeline


def _verify_src(src):
    with ir.Context() as ctx:
        if ctx.allow_unregistered_dialects:
            raise AssertionError("source StableHLO must forbid unregistered dialects")
        stablehlo.register_dialect(ctx)
        mod = ir.Module.parse(src, context=ctx)
        if not mod.operation.verify():
            raise AssertionError("source StableHLO failed verify()")


def _ir0(ty, *, role="weight", arg_attr=""):
    aa = f" {arg_attr}" if arg_attr else ""
    return (
        f"module attributes {{tsp.program = {{entry = @main}}}} {{\n"
        f"  func.func @main(%w: {ty}{aa}) -> ({ty}) "
        f'attributes {{tsp.signature = {{inputs = [{{ordinal = 0 : i64, type = {ty}, role = "{role}", name = "w"}}], '
        f'outputs = [{{ordinal = 0 : i64, type = {ty}, role = "data", name = "y"}}]}} }} {{\n'
        f"    return %w : {ty}\n"
        f"  }}\n"
        f"}}\n"
    )


class StableHloFp8WeightCanonTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig = sys.unraisablehook
        sys.unraisablehook = lambda a: self._unraisables.append(repr(a.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def test_all_256_bytes_typed_and_uint8_identical_without_caller_mutation(self):
        src = """
module {
  func.func @main(%w: tensor<256xf8E4M3FN> {opentsp.name = "w", opentsp.role = "weight"}) -> tensor<256xf8E4M3FN> {
    return %w : tensor<256xf8E4M3FN>
  }
}
"""
        _verify_src(src)
        ir0 = _ir0("tensor<256xf8E4M3FN>")
        raw = bytes(range(256))
        caller_u8 = np.frombuffer(raw, dtype=np.uint8).copy()
        caller_fp8 = np.frombuffer(raw, dtype=ml_dtypes.float8_e4m3fn).copy()

        wc_u8 = {"w": caller_u8}
        wc_fp8 = {"w": caller_fp8}
        self.assertEqual(pipeline._validate_stablehlo_ir0(ir0, wc_u8, None), (["w"], ["y"]))
        self.assertEqual(pipeline._validate_stablehlo_ir0(ir0, wc_fp8, None), (["w"], ["y"]))

        # Caller array untouched (still uint8 with identical bytes), map entry canonicalized to float8_e4m3fn.
        self.assertEqual(caller_u8.dtype, np.dtype(np.uint8))
        self.assertEqual(caller_u8.tobytes(), raw)
        self.assertEqual(wc_u8["w"].dtype, np.dtype(ml_dtypes.float8_e4m3fn))
        self.assertEqual(wc_fp8["w"].dtype, np.dtype(ml_dtypes.float8_e4m3fn))
        self.assertEqual(wc_u8["w"].tobytes(), raw)
        self.assertEqual(wc_fp8["w"].tobytes(), raw)
        self.assertFalse(np.shares_memory(caller_u8, wc_u8["w"]))

        enc_u8, dg_u8 = na.encode_embedded_weights(wc_u8)
        enc_fp8, dg_fp8 = na.encode_embedded_weights(wc_fp8)
        self.assertEqual(enc_u8, enc_fp8)
        self.assertEqual(dg_u8, dg_fp8)
        self.assertEqual(enc_u8["w"]["dtype"], "float8_e4m3fn")

        for prof in ("mini", "ref"):
            with self.subTest(profile=prof):
                vl = machine.load(prof).vlanes
                bindings = [[0, off, min(vl, 256 - off), 0] for off in range(0, 256, vl)]
                abi = {
                    "version": 2,
                    "rank": 0,
                    "lanes": vl,
                    "inputs": bindings,
                    "input_types": [{"name": "w", "role": "weight", "shape": [256], "dtype": "f8E4M3FN"}],
                    "outputs": bindings,
                    "output_types": [{"name": "y", "role": "data", "shape": [256], "dtype": "f8E4M3FN"}],
                }
                na.verify_embedded_weights({"weights": enc_u8, "weight_digests": dg_u8}, abi)
                na.verify_embedded_weights({"weights": enc_fp8, "weight_digests": dg_fp8}, abi)
                v_u8 = na.encode_inputs(abi, {}, embedded_weights=wc_u8)
                v_fp8 = na.encode_inputs(abi, {}, embedded_weights=wc_fp8)
                for idx in sorted(v_u8):
                    self.assertEqual(v_u8[idx].tobytes(), v_fp8[idx].tobytes())
                dec, st = na.decode_outputs(abi, lambda idx, dt: v_u8[idx].view(dt) if v_u8[idx].dtype != np.dtype(dt) else v_u8[idx])
                self.assertEqual(st, 0)
                self.assertEqual(dec["y"].dtype, np.dtype(ml_dtypes.float8_e4m3fn))
                self.assertEqual(dec["y"].tobytes(), raw)

    def test_strided_readonly_empty_and_scalar_uint8(self):
        # Strided non-contiguous view
        base = np.arange(8, dtype=np.uint8)
        strided = base[::2]
        self.assertFalse(strided.flags.c_contiguous)
        wc_s = {"w": strided}
        pipeline._validate_stablehlo_ir0(_ir0("tensor<4xf8E4M3FN>"), wc_s, None)
        self.assertEqual(wc_s["w"].dtype, np.dtype(ml_dtypes.float8_e4m3fn))
        self.assertEqual(wc_s["w"].tobytes(), bytes([0, 2, 4, 6]))

        # Read-only uint8
        ro = np.array([0x38, 0x80], dtype=np.uint8)
        ro.setflags(write=False)
        wc_ro = {"w": ro}
        pipeline._validate_stablehlo_ir0(_ir0("tensor<2xf8E4M3FN>"), wc_ro, None)
        self.assertEqual(ro.dtype, np.dtype(np.uint8))
        self.assertEqual(wc_ro["w"].tobytes(), b"\x38\x80")

        # Empty (0, 4) and rank-0 scalar ()
        wc_e = {"w": np.empty((0, 4), dtype=np.uint8)}
        pipeline._validate_stablehlo_ir0(_ir0("tensor<0x4xf8E4M3FN>"), wc_e, None)
        self.assertEqual(wc_e["w"].shape, (0, 4))
        self.assertEqual(wc_e["w"].dtype, np.dtype(ml_dtypes.float8_e4m3fn))

        wc_0 = {"w": np.array(0x80, dtype=np.uint8)}
        pipeline._validate_stablehlo_ir0(_ir0("tensor<f8E4M3FN>"), wc_0, None)
        self.assertEqual(wc_0["w"].shape, ())
        self.assertEqual(wc_0["w"].tobytes(), b"\x80")

    def test_wrong_types_shape_and_non_inferred_paths_unchanged(self):
        ir0_fp8 = _ir0("tensor<4xf8E4M3FN>")
        for bad in (
            np.zeros(4, np.int8),
            np.zeros(4, np.float16),
            np.zeros(4, np.float32),
            np.zeros(4, ml_dtypes.bfloat16),
            np.zeros(4, ml_dtypes.float8_e5m2),
            np.zeros(4, np.bool_),
            np.zeros((2, 2), np.uint8),
        ):
            with self.subTest(bad_dt=str(bad.dtype), bad_sh=bad.shape):
                with self.assertRaisesRegex(ValueError, "weight signature mismatch for w"):
                    pipeline._validate_stablehlo_ir0(ir0_fp8, {"w": bad}, None)

        u8 = np.array([0x38, 0x80], np.uint8)
        fp8 = u8.view(ml_dtypes.float8_e4m3fn)

        # ui8 stays uint8 (rejects float8_e4m3fn)
        wc_ui8 = {"w": u8}
        pipeline._validate_stablehlo_ir0(_ir0("tensor<2xui8>"), wc_ui8, None)
        self.assertEqual(wc_ui8["w"].dtype, np.dtype(np.uint8))
        with self.assertRaises(ValueError):
            pipeline._validate_stablehlo_ir0(_ir0("tensor<2xui8>"), {"w": fp8}, None)

        # Explicit opentsp.dtype="e4m3" override on f32 and f8E4M3FN stays uint8 untouched.
        for ty in ("tensor<2xf32>", "tensor<2xf8E4M3FN>"):
            ir0_ov = _ir0(ty, arg_attr='{opentsp.dtype = "e4m3"}')
            wc_ov = {"w": u8}
            pipeline._validate_stablehlo_ir0(ir0_ov, wc_ov, None)
            self.assertEqual(wc_ov["w"].dtype, np.dtype(np.uint8))
            with self.assertRaises(ValueError):
                pipeline._validate_stablehlo_ir0(ir0_ov, {"w": fp8}, None)

        # Runtime f8E4M3FN remains unaffected.
        self.assertEqual(pipeline._validate_stablehlo_ir0(_ir0("tensor<2xf8E4M3FN>", role="data"), {}, None), (["w"], ["y"]))


if __name__ == "__main__":
    unittest.main()
