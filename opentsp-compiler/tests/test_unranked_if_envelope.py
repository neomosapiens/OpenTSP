"""Durable tests: finite unranked rank-envelope propagation through unary ops, Reshape, Shape(start/end), and nested If."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.contracts import CompilationError, DeploymentConfig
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


class UnrankedIfEnvelopeTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(str(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [], f"unraisables: {self._unraisables}")

    def test_unary_shape_preserving_ops_to_shape_size(self):
        t5_val = (np.arange(120, dtype=np.float32).reshape(2, 3, 2, 5, 2) - 60.0)
        t0_val = np.array(-7.0, dtype=np.float32)
        tg = h.make_graph(
            [h.make_node("Constant", [], ["t5"], value=nh.from_array(t5_val))],
            "t", [], [h.make_tensor_value_info("t5", T.FLOAT, [2, 3, 2, 5, 2])],
        )
        fg = h.make_graph(
            [h.make_node("Constant", [], ["t0"], value=nh.from_array(t0_val))],
            "f", [], [h.make_tensor_value_info("t0", T.FLOAT, [])],
        )
        for op_name in ("Neg", "Abs", "Identity"):
            model = _make_model(
                [
                    h.make_node("If", ["cond"], ["v"], then_branch=tg, else_branch=fg),
                    h.make_node(op_name, ["v"], ["mv"]),
                    h.make_node("Shape", ["mv"], ["sv"]),
                    h.make_node("Size", ["mv"], ["sz"]),
                ],
                f"g8_{op_name.lower()}_shape_size",
                [h.make_tensor_value_info("cond", T.BOOL, [])],
                [
                    h.make_tensor_value_info("sv", T.INT64, [None]),
                    h.make_tensor_value_info("sz", T.INT64, []),
                ],
            )
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(op=op_name, profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                        job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                        if opt:
                            _check_attempts(self, job, profile)
                        with load(job) as handle:
                            _assert_bytes(
                                self,
                                handle.invoke({"cond": np.array(True)}).outputs,
                                {"sv": np.array([2, 3, 2, 5, 2], dtype=np.int64), "sz": np.array(120, dtype=np.int64)},
                                f"{op_name}/{profile}/{opt}/T",
                            )
                            _assert_bytes(
                                self,
                                handle.invoke({"cond": np.array(False)}).outputs,
                                {"sv": np.array([], dtype=np.int64), "sz": np.array(1, dtype=np.int64)},
                                f"{op_name}/{profile}/{opt}/F",
                            )

    def test_unary_and_direct_reshape_to_fixed_rank1_values(self):
        t5_val = (np.arange(120, dtype=np.float32).reshape(2, 3, 2, 5, 2) - 40.5)
        t0_val = np.array(-7.25, dtype=np.float32)
        tg = h.make_graph(
            [h.make_node("Constant", [], ["t5"], value=nh.from_array(t5_val))],
            "t", [], [h.make_tensor_value_info("t5", T.FLOAT, [2, 3, 2, 5, 2])],
        )
        fg = h.make_graph(
            [h.make_node("Constant", [], ["t0"], value=nh.from_array(t0_val))],
            "f", [], [h.make_tensor_value_info("t0", T.FLOAT, [])],
        )
        for use_neg in (True, False):
            nodes = [h.make_node("If", ["cond"], ["v"], then_branch=tg, else_branch=fg)]
            src = "v"
            if use_neg:
                nodes.append(h.make_node("Neg", ["v"], ["nv"]))
                src = "nv"
            nodes.append(h.make_node("Reshape", [src, "sh"], ["rv"]))
            model = _make_model(
                nodes,
                "g8_neg_reshape" if use_neg else "g8_direct_reshape",
                [h.make_tensor_value_info("cond", T.BOOL, [])],
                [h.make_tensor_value_info("rv", T.FLOAT, [None])],
                [nh.from_array(np.array([-1], dtype=np.int64), "sh")],
            )
            want_t = (-t5_val if use_neg else t5_val).reshape(-1)
            want_f = (-t0_val if use_neg else t0_val).reshape(-1)
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(use_neg=use_neg, profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                        job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                        if opt:
                            _check_attempts(self, job, profile)
                        with load(job) as handle:
                            _assert_bytes(self, handle.invoke({"cond": np.array(True)}).outputs, {"rv": want_t}, "T")
                            _assert_bytes(self, handle.invoke({"cond": np.array(False)}).outputs, {"rv": want_f}, "F")

    def test_shape_start_end_clamping_on_unranked_if(self):
        t5_val = np.arange(120, dtype=np.float32).reshape(2, 3, 2, 5, 2)
        t0_val = np.array(3.0, dtype=np.float32)
        tg = h.make_graph(
            [h.make_node("Constant", [], ["t5"], value=nh.from_array(t5_val))],
            "t", [], [h.make_tensor_value_info("t5", T.FLOAT, [2, 3, 2, 5, 2])],
        )
        fg = h.make_graph(
            [h.make_node("Constant", [], ["t0"], value=nh.from_array(t0_val))],
            "f", [], [h.make_tensor_value_info("t0", T.FLOAT, [])],
        )
        cases = [
            ({"start": 1, "end": 4}, [3, 2, 5], []),
            ({"start": -2}, [5, 2], []),
            ({"start": 1, "end": 99}, [3, 2, 5, 2], []),
            ({"start": 3, "end": 2}, [], []),
            ({"start": -100, "end": 2}, [2, 3], []),
        ]
        for attrs, want_t, want_f in cases:
            model = _make_model(
                [
                    h.make_node("If", ["cond"], ["v"], then_branch=tg, else_branch=fg),
                    h.make_node("Shape", ["v"], ["sv"], **attrs),
                ],
                "g8_shape_slice",
                [h.make_tensor_value_info("cond", T.BOOL, [])],
                [h.make_tensor_value_info("sv", T.INT64, [None])],
            )
            for profile in ("mini", "ref"):
                with self.subTest(attrs=attrs, profile=profile), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True))
                    _check_attempts(self, job, profile)
                    with load(job) as handle:
                        _assert_bytes(
                            self,
                            handle.invoke({"cond": np.array(True)}).outputs,
                            {"sv": np.array(want_t, dtype=np.int64)},
                            f"{attrs}/{profile}/T",
                        )
                        _assert_bytes(
                            self,
                            handle.invoke({"cond": np.array(False)}).outputs,
                            {"sv": np.array(want_f, dtype=np.int64)},
                            f"{attrs}/{profile}/F",
                        )

    def test_nested_if_rank6_scalar_neg_reshape_and_shape(self):
        t6_val = (np.arange(12, dtype=np.float32).reshape(1, 2, 1, 3, 1, 2) - 5.0)
        t2_val = np.array([[1.0, -2.0], [3.0, -4.0]], dtype=np.float32)
        t0_val = np.array(9.5, dtype=np.float32)
        inner_t = h.make_graph(
            [h.make_node("Constant", [], ["t6"], value=nh.from_array(t6_val))],
            "it", [], [h.make_tensor_value_info("t6", T.FLOAT, [1, 2, 1, 3, 1, 2])],
        )
        inner_f = h.make_graph(
            [h.make_node("Constant", [], ["t2"], value=nh.from_array(t2_val))],
            "if", [], [h.make_tensor_value_info("t2", T.FLOAT, [2, 2])],
        )
        outer_t = h.make_graph(
            [h.make_node("If", ["c2"], ["iv"], then_branch=inner_t, else_branch=inner_f)],
            "ot", [], [h.make_tensor_value_info("iv", T.FLOAT, None)],
        )
        outer_f = h.make_graph(
            [h.make_node("Constant", [], ["t0"], value=nh.from_array(t0_val))],
            "of", [], [h.make_tensor_value_info("t0", T.FLOAT, [])],
        )
        model = _make_model(
            [
                h.make_node("If", ["c1"], ["v"], then_branch=outer_t, else_branch=outer_f),
                h.make_node("Neg", ["v"], ["nv"]),
                h.make_node("Shape", ["nv"], ["sv"]),
                h.make_node("Size", ["nv"], ["sz"]),
                h.make_node("Reshape", ["nv", "sh"], ["rv"]),
            ],
            "g8_nested_if",
            [h.make_tensor_value_info("c1", T.BOOL, []), h.make_tensor_value_info("c2", T.BOOL, [])],
            [
                h.make_tensor_value_info("sv", T.INT64, [None]),
                h.make_tensor_value_info("sz", T.INT64, []),
                h.make_tensor_value_info("rv", T.FLOAT, [None]),
            ],
            [nh.from_array(np.array([-1], dtype=np.int64), "sh")],
        )
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                    if opt:
                        _check_attempts(self, job, profile)
                    with load(job) as handle:
                        for c1, c2, want_sh, want_arr in (
                            (True, True, [1, 2, 1, 3, 1, 2], -t6_val),
                            (True, False, [2, 2], -t2_val),
                            (False, True, [], -t0_val),
                            (False, False, [], -t0_val),
                        ):
                            _assert_bytes(
                                self,
                                handle.invoke({"c1": np.array(c1), "c2": np.array(c2)}).outputs,
                                {
                                    "sv": np.array(want_sh, dtype=np.int64),
                                    "sz": np.array(want_arr.size, dtype=np.int64),
                                    "rv": want_arr.reshape(-1),
                                },
                                f"{profile}/{opt}/{c1}/{c2}",
                            )

    def test_negative_declared_rank1_output_mismatch_rejected(self):
        # Negative guard: if IR/output forces a ranked [?] (rank 1) result, a rank-5 branch must fail.
        t5 = h.make_node("Constant", [], ["t5"], value=nh.from_array(np.ones((1, 1, 1, 1, 1), dtype=np.float32)))
        t1 = h.make_node("Constant", [], ["t1"], value=nh.from_array(np.ones((1,), dtype=np.float32)))
        tg = h.make_graph([t5], "t", [], [h.make_tensor_value_info("t5", T.FLOAT, [1, 1, 1, 1, 1])])
        fg = h.make_graph([t1], "f", [], [h.make_tensor_value_info("t1", T.FLOAT, [1])])
        model = _make_model(
            [h.make_node("If", ["cond"], ["v"], then_branch=tg, else_branch=fg),
             h.make_node("Neg", ["v"], ["y"])],
            "g8_neg_rank1_mismatch",
            [h.make_tensor_value_info("cond", T.BOOL, [])],
            [h.make_tensor_value_info("y", T.FLOAT, [None])],
        )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CompilationError) as ctx:
                compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", optimize=False))
            self.assertIn("no declared bound", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
