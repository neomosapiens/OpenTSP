"""Regression tests for ONNX v21 GroupNormalization stage-1 stash_type output boundary before affine."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import ml_dtypes as ml
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _make_model(nodes, name, inputs, outputs, initializers=None, opset=21):
    m = h.make_model(
        h.make_graph(nodes, name, inputs, outputs, initializers or []),
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


def _assert_bytes(test, got, want, label):
    test.assertEqual(set(got.keys()), set(want.keys()), f"{label}: keys")
    for k in want:
        a, w = got[k], want[k]
        test.assertEqual(a.shape, w.shape, f"{label}/{k}: shape {a.shape} != {w.shape}")
        test.assertEqual((a.dtype, a.tobytes()), (w.dtype, w.tobytes()), f"{label}/{k}: bytes")


def _check_attempts(test, job, profile):
    bundle = json.loads(Path(job.path).read_text())
    atts = bundle.get("attempts", [])
    test.assertGreaterEqual(len(atts), 2, f"expected >=2 attempts ({profile}): {atts}")
    for att in atts:
        if isinstance(att, dict) and (att.get("verdict") or att.get("reason") or att.get("error")):
            test.fail(f"optimizer failure/fallback ({profile}): {att}")
    plans = [a.get("plan") for a in atts if isinstance(a, dict)]
    test.assertGreaterEqual(len(set(plans)), 2, f"expected distinct plan digests ({profile}): {plans}")
    winners = [a for a in atts if isinstance(a, dict) and a.get("plan") == job.plan]
    test.assertEqual(len(winners), 1, f"expected unique winner {job.plan} in {atts}")
    test.assertEqual(winners[0].get("binding"), bundle.get("binding"))
    test.assertEqual(winners[0].get("cycles"), bundle.get("cycles"))


class GroupNormStashBoundaryTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(str(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [], f"unraisables: {self._unraisables}")

    def test_f64_stash1_normalized_boundary_and_equal_zero(self):
        x = np.array([[[-1.0, 1.0]]], dtype=np.float64)
        scale = np.array([1.0], dtype=np.float64)
        bias = np.array([-0.3333333432674407958984375], dtype=np.float64)
        s1 = (x.astype(np.float32) / np.float32(3.0)).astype(np.float64)
        want_y = (s1 * scale.reshape(1, 1, 1) + bias.reshape(1, 1, 1)).astype(np.float64)
        want_eq0 = np.array([[[False, True]]], dtype=np.bool_)
        model = _make_model(
            [
                h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=1, epsilon=8.0, stash_type=1),
                h.make_node("Equal", ["y", "zero"], ["eq0"]),
            ],
            "c09_s3_f64_stash1",
            [
                h.make_tensor_value_info("x", T.DOUBLE, [1, 1, 2]),
                h.make_tensor_value_info("scale", T.DOUBLE, [1]),
                h.make_tensor_value_info("bias", T.DOUBLE, [1]),
            ],
            [
                h.make_tensor_value_info("y", T.DOUBLE, [1, 1, 2]),
                h.make_tensor_value_info("eq0", T.BOOL, [1, 1, 2]),
            ],
            [nh.from_array(np.array(0.0, dtype=np.float64), "zero")],
        )
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                    if opt:
                        _check_attempts(self, job, profile)
                    with load(job) as handle:
                        got = handle.invoke({"x": x, "scale": scale, "bias": bias}).outputs
                        _assert_bytes(self, got, {"y": want_y, "eq0": want_eq0}, f"{profile}/{opt}")

    def test_stash_types_1_10_11_16_normalized_boundary(self):
        # X=[-1, 1], groups=1, eps=8 -> exact normalized is ±1/3.
        # stash=1 (f32), 10 (f16), 16 (bf16) must round ±1/3 through stash_type before casting to X (f64);
        # stash=11 (f64) keeps full binary64 ±1/3.
        x = np.array([[[-1.0, 1.0]]], dtype=np.float64)
        scale = np.array([1.0], dtype=np.float64)
        for st_code, st_dt in ((1, np.float32), (10, np.float16), (16, ml.bfloat16), (11, np.float64)):
            s1_pos = np.array(1.0 / 3.0, dtype=np.float64).astype(st_dt).astype(np.float64)
            bias = np.array([-float(s1_pos)], dtype=np.float64)
            s1 = np.array([[[-float(s1_pos), float(s1_pos)]]], dtype=np.float64)
            want_y = (s1 * scale.reshape(1, 1, 1) + bias.reshape(1, 1, 1)).astype(np.float64)
            want_eq0 = np.array([[[False, True]]], dtype=np.bool_)
            model = _make_model(
                [
                    h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"],
                                num_groups=1, epsilon=8.0, stash_type=st_code),
                    h.make_node("Equal", ["y", "zero"], ["eq0"]),
                ],
                f"c09_s3_stash_{st_code}",
                [
                    h.make_tensor_value_info("x", T.DOUBLE, [1, 1, 2]),
                    h.make_tensor_value_info("scale", T.DOUBLE, [1]),
                    h.make_tensor_value_info("bias", T.DOUBLE, [1]),
                ],
                [
                    h.make_tensor_value_info("y", T.DOUBLE, [1, 1, 2]),
                    h.make_tensor_value_info("eq0", T.BOOL, [1, 1, 2]),
                ],
                [nh.from_array(np.array(0.0, dtype=np.float64), "zero")],
            )
            for profile in ("mini", "ref"):
                with self.subTest(stash_type=st_code, profile=profile), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True))
                    _check_attempts(self, job, profile)
                    with load(job) as handle:
                        got = handle.invoke({"x": x, "scale": scale, "bias": bias}).outputs
                        _assert_bytes(self, got, {"y": want_y, "eq0": want_eq0}, f"st{st_code}/{profile}")


if __name__ == "__main__":
    unittest.main()
