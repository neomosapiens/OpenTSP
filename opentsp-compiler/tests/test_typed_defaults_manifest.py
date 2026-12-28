"""End-to-end tests for native typed --defaults-manifest emission and reconciliation."""

import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc import _native_abi, pipeline as tspc_pipeline
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, decode
from tspc.deployment import ISSDriver, _validate, load
from tspc.pipeline import compile_onnx


class TypedDefaultsManifestTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_adversarial_quoted_unicode_backslash_names(self):
        """Native typed JSON manifest preserves quotes, backslashes, Unicode, and attribute-like names."""
        names = [
            'tsp_source.initializers = []',
            'a"b\\c\nλ',
        ]
        for nm in names:
            for profile in ("mini", "ref"):
                with self.subTest(name=nm, profile=profile), tempfile.TemporaryDirectory() as td:
                    g = h.make_graph(
                        [h.make_node("Identity", [nm], ["Y"])],
                        "g_esc",
                        [h.make_tensor_value_info(nm, T.FLOAT, [1])],
                        [h.make_tensor_value_info("Y", T.FLOAT, [1])],
                        [nh.from_array(np.array([3.5], np.float32), nm)],
                    )
                    job = compile_onnx(
                        h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10),
                        work_dir=td,
                        config=DeploymentConfig(profile=profile),
                    )
                    with load(job) as hnd:
                        np.testing.assert_array_equal(hnd.invoke({}).outputs["Y"], np.array([3.5], np.float32))
                        np.testing.assert_array_equal(
                            hnd.invoke({nm: np.array([-2.25], np.float32)}).outputs["Y"],
                            np.array([-2.25], np.float32),
                        )

    def test_rank0_zero_extent_bf16_i64_and_f16_defaults(self):
        """Rank-0 scalar, float16, int64, and bfloat16 defaults round-trip natively with exact bytes."""
        import ml_dtypes

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            s0 = np.array(4.0, np.float32)
            f16 = np.array([1.5], np.float16)
            i64 = np.array([42], np.int64)
            bf16 = np.array([3.0], ml_dtypes.bfloat16)
            g = h.make_graph(
                [
                    h.make_node("Identity", ["s0"], ["ys0"]),
                    h.make_node("Identity", ["f16"], ["yf16"]),
                    h.make_node("Identity", ["i64"], ["yi64"]),
                    h.make_node("Identity", ["bf16"], ["ybf16"]),
                ],
                "g_dtypes",
                [
                    h.make_tensor_value_info("s0", T.FLOAT, []),
                    h.make_tensor_value_info("f16", T.FLOAT16, [1]),
                    h.make_tensor_value_info("i64", T.INT64, [1]),
                    h.make_tensor_value_info("bf16", T.BFLOAT16, [1]),
                ],
                [
                    h.make_tensor_value_info("ys0", T.FLOAT, []),
                    h.make_tensor_value_info("yf16", T.FLOAT16, [1]),
                    h.make_tensor_value_info("yi64", T.INT64, [1]),
                    h.make_tensor_value_info("ybf16", T.BFLOAT16, [1]),
                ],
                [
                    nh.from_array(s0, "s0"),
                    nh.from_array(f16, "f16"),
                    nh.from_array(i64, "i64"),
                    nh.from_array(bf16, "bf16"),
                ],
            )
            mp = p / "dtypes.onnx"
            onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
            job = compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile="mini"))
            with load(job) as hnd:
                out = hnd.invoke({}).outputs
            self.assertEqual((out["ys0"].dtype, out["ys0"].shape, out["ys0"].tobytes()), (s0.dtype, s0.shape, s0.tobytes()))
            self.assertEqual((out["yf16"].dtype, out["yf16"].shape, out["yf16"].tobytes()), (f16.dtype, f16.shape, f16.tobytes()))
            self.assertEqual((out["yi64"].dtype, out["yi64"].shape, out["yi64"].tobytes()), (i64.dtype, i64.shape, i64.tobytes()))
            self.assertEqual((out["ybf16"].dtype, out["ybf16"].shape, out["ybf16"].tobytes()), (bf16.dtype, bf16.shape, bf16.tobytes()))

            # Zero-extent default emitted cleanly by native tspc-import --defaults-manifest.
            z0 = np.empty((0,), np.float32)
            gz = h.make_graph(
                [h.make_node("Shape", ["z"], ["sz"])],
                "g_zero",
                [h.make_tensor_value_info("z", T.FLOAT, [0])],
                [h.make_tensor_value_info("sz", T.INT64, [1])],
                [nh.from_array(z0, "z")],
            )
            mz = p / "zero.onnx"
            mj = p / "zero_defaults.json"
            onnx.save_model(h.make_model(gz, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mz)
            subprocess.check_call(
                [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mj}", str(mz)],
                stdout=subprocess.DEVNULL,
            )
            zdoc = tspc_pipeline._load_defaults_manifest(mj)
            self.assertEqual(zdoc["z"]["shape"], [0])
            self.assertEqual(zdoc["z"]["dtype"], "float32")
            self.assertEqual(base64.b64decode(zdoc["z"]["data"]), b"")

    def test_tamper_rejection_manifest_and_admission(self):
        """Single-field tampering of defaults manifest and sealed bundle is rejected."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            g = h.make_graph(
                [h.make_node("Add", ["x", "w"], ["y"])],
                "g_tamp",
                [h.make_tensor_value_info("x", T.FLOAT, [1]), h.make_tensor_value_info("w", T.FLOAT, [1])],
                [h.make_tensor_value_info("y", T.FLOAT, [1])],
                [nh.from_array(np.array([4.0], np.float32), "w")],
            )
            mp = p / "m.onnx"
            mj = p / "m.json"
            onnx.save_model(h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10), mp)
            subprocess.check_call(
                [os.environ["TSPC_IMPORT"], "--format=onnx", f"--defaults-manifest={mj}", str(mp)],
                stdout=subprocess.DEVNULL,
            )
            orig = json.loads(mj.read_text())

            # Bad format, bad model digest, duplicate ordinal, wrong payload digest, wrong byte length
            for tag, mutate in (
                ("format", lambda d: d.__setitem__("format", "wrong")),
                ("dup_ord", lambda d: d["defaults"].append(dict(d["defaults"][0]))),
                ("name_ord", lambda d: d["defaults"][0].__setitem__("name", "x")),
                ("sha", lambda d: d["defaults"][0].__setitem__("sha256", "0" * 64)),
                ("len", lambda d: d["defaults"][0].__setitem__("data", base64.b64encode(b"\x00\x00").decode())),
            ):
                bad = json.loads(json.dumps(orig))
                mutate(bad)
                bp = p / f"bad_{tag}.json"
                bp.write_text(json.dumps(bad))
                with self.subTest(manifest_tamper=tag), self.assertRaises(CompilationError):
                    tspc_pipeline._load_defaults_manifest(bp)

            # Admission rejects defaults with missing port, wrong dtype, wrong shape, bad size even when resealed!
            job = compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile="mini"))
            decode(job.path.read_bytes())
            for tag, mutate in (
                ("missing_port", lambda r: r["defaults"].__setitem__("ghost", dict(r["defaults"]["w"]))),
                ("wrong_dtype", lambda r: r["defaults"]["w"].__setitem__("dtype", "int32")),
                ("wrong_shape", lambda r: r["defaults"]["w"].__setitem__("shape", [2])),
                ("bad_size", lambda r: r["defaults"]["w"].__setitem__("data", base64.b64encode(b"\x00").decode())),
            ):
                bad = decode(job.path.read_bytes())
                mutate(bad)
                bad["provenance"]["build"] = build_seal(bad)
                with self.subTest(admit_tamper=tag), self.assertRaises(ValueError):
                    _validate(bad, ISSDriver("mini", 1).describe())

            # Genuine deployment without defaults key still decodes cleanly to {}.
            no_def = {"inputs": [{"name": "x", "shape": [1], "dtype": "float32"}]}
            self.assertEqual(_native_abi.decode_defaults(no_def), {})


if __name__ == "__main__":
    unittest.main()
