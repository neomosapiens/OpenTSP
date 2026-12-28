"""Durable public regression tests for ONNX ScatterND and ScatterElements max/min ordering.

Covers FP64, BF16 (when NumPy/ONNX bfloat16 is available), F16, F32, I64, I32 across negative values,
swapped signs, positive controls, signed zeros, NaNs, duplicate updates, negative axes, untouched sites,
and vector tails (>16 lanes on mini), comparing raw .tobytes() against independent oracles.
Zero skips, zero xfails, zero reference overrides.
"""
import math
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as oh
from onnx.reference import ReferenceEvaluator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _make_scatter_model(op: str, dt_on: int, d_shape, idx_shape, u_shape, reduction: str, axis: int = 0):
    attrs = {"reduction": reduction}
    if op == "ScatterElements":
        attrs["axis"] = axis
    node = oh.make_node(op, ["data", "indices", "updates"], ["y"], **attrs)
    model = oh.make_model(
        oh.make_graph(
            [node],
            f"{op}_{reduction}",
            [
                oh.make_tensor_value_info("data", dt_on, list(d_shape)),
                oh.make_tensor_value_info("indices", T.INT64, list(idx_shape)),
                oh.make_tensor_value_info("updates", dt_on, list(u_shape)),
            ],
            [oh.make_tensor_value_info("y", dt_on, list(d_shape))],
        ),
        opset_imports=[oh.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


class ScatterReductionSemanticsTest(unittest.TestCase):
    def _check(self, op, dt_on, dt_np, data, idx, upd, reduction, profile, optimize, axis=0, want=None):
        model = _make_scatter_model(op, dt_on, data.shape, idx.shape, upd.shape, reduction, axis=axis)
        feed = {"data": data, "indices": idx, "updates": upd}
        if want is None:
            want = np.asarray(ReferenceEvaluator(model).run(None, feed)[0], dtype=dt_np)
        cfg = DeploymentConfig(profile=profile, optimize=optimize)
        with tempfile.TemporaryDirectory() as td:
            bundle = compile_onnx(model, work_dir=td, config=cfg)
            with load(bundle) as handle:
                res = handle.invoke(feed)
                self.assertEqual(res.cycles, bundle.cycles)
                got = res.outputs["y"]
                self.assertEqual(got.dtype, want.dtype)
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(
                    got.tobytes(),
                    want.tobytes(),
                    f"{op} {reduction} {dt_np} {profile} opt={optimize} got={got} ({got.tobytes().hex()}) want={want} ({want.tobytes().hex()})",
                )

    def test_f64_negative_swapped_and_controls(self):
        cases = [
            ("neg", -2.0, -1.0),
            ("swap", -1.0, -2.0),
            ("pos", 2.0, 1.0),
            ("mixed_np", -2.5, 1.5),
            ("mixed_pn", 1.5, -2.5),
            ("neg_zero_pos_zero", -0.0, 0.0),
            ("pos_zero_neg_zero", 0.0, -0.0),
            ("nan_upd", -2.0, float("nan")),
            ("nan_data", float("nan"), -1.0),
        ]
        for op in ("ScatterND", "ScatterElements"):
            for red in ("max", "min"):
                for label, d_val, u_val in cases:
                    data = np.array([d_val], np.float64)
                    upd = np.array([u_val], np.float64)
                    idx = np.array([[0]], np.int64) if op == "ScatterND" else np.array([0], np.int64)
                    # Matches Reference/Indexed.cpp std::max/std::min (a < b ? b : a / b < a ? b : a)
                    if math.isnan(d_val) or math.isnan(u_val):
                        want_v = d_val
                    elif red == "max":
                        want_v = u_val if d_val < u_val else d_val
                    else:
                        want_v = u_val if u_val < d_val else d_val
                    want = np.array([want_v], np.float64)
                    for profile in ("mini", "ref"):
                        for opt in (False, True):
                            with self.subTest(op=op, red=red, label=label, profile=profile, opt=opt):
                                self._check(op, T.DOUBLE, np.float64, data, idx, upd, red, profile, opt, want=want)

    def test_f32_and_f16_controls_plus_tail_dups_neg_axis(self):
        # 19 elements (>16 mini lanes) with untouched sites, duplicate writes, and negative axis
        for dt_on, dt_np in ((T.FLOAT, np.float32), (T.FLOAT16, np.float16)):
            data = np.linspace(-9.0, 9.0, 19, dtype=dt_np)
            idx_nd = np.array([[-1], [0], [0], [17]], np.int64)
            upd = np.array([-1.0, -2.0, -0.5, 10.0], dtype=dt_np)
            idx_el = np.array([-1, 0, 0, 17], np.int64)
            for red in ("max", "min"):
                for profile in ("mini", "ref"):
                    for opt in (False, True):
                        with self.subTest(op="ScatterND", dt=dt_np.__name__, red=red, profile=profile, opt=opt):
                            self._check("ScatterND", dt_on, dt_np, data, idx_nd, upd, red, profile, opt)
                        with self.subTest(op="ScatterElements", dt=dt_np.__name__, red=red, profile=profile, opt=opt):
                            self._check("ScatterElements", dt_on, dt_np, data, idx_el, upd, red, profile, opt, axis=-1)

    def test_bf16_negative_swapped_and_controls(self):
        bf16 = np.dtype("bfloat16")
        cases = [
            ("neg", -2.0, -1.0),
            ("swap", -1.0, -2.0),
            ("pos", 2.0, 1.0),
            ("neg_zero_pos_zero", -0.0, 0.0),
            ("nan_upd", -2.0, float("nan")),
        ]
        for op in ("ScatterND", "ScatterElements"):
            for red in ("max", "min"):
                for label, d_val, u_val in cases:
                    data = np.array([d_val], dtype=bf16)
                    upd = np.array([u_val], dtype=bf16)
                    idx = np.array([[0]], np.int64) if op == "ScatterND" else np.array([0], np.int64)
                    if math.isnan(d_val) or math.isnan(u_val):
                        want_v = d_val
                    elif red == "max":
                        want_v = u_val if d_val < u_val else d_val
                    else:
                        want_v = u_val if u_val < d_val else d_val
                    want = np.array([want_v], dtype=bf16)
                    for profile in ("mini", "ref"):
                        for opt in (False, True):
                            with self.subTest(op=op, red=red, label=label, profile=profile, opt=opt):
                                self._check(op, T.BFLOAT16, bf16, data, idx, upd, red, profile, opt, want=want)

    def test_integer_scatter_i64_and_i32_preserved(self):
        for dt_on, dt_np in ((T.INT64, np.int64), (T.INT32, np.int32)):
            hi = (1 << 40) if dt_np is np.int64 else 1000
            data = np.array([-2 * hi, -hi, 0, hi, 2 * hi], dtype=dt_np)
            idx = np.array([[-1], [0], [0], [2]], np.int64)
            upd = np.array([-hi, -hi, 3 * hi, -5], dtype=dt_np)
            for red in ("max", "min"):
                for profile in ("mini", "ref"):
                    for opt in (False, True):
                        with self.subTest(dt=dt_np.__name__, red=red, profile=profile, opt=opt):
                            self._check("ScatterND", dt_on, dt_np, data, idx, upd, red, profile, opt)


if __name__ == "__main__":
    unittest.main()
