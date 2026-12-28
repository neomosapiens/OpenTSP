"""Durable regression suite for rank-dependent If joins (if5, if5_false, if4, rank 6, scalar, Size, guards)."""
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
from onnx.reference import ReferenceEvaluator

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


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


def _assert_bytes(test, got, want, label):
    test.assertEqual(set(got.keys()), set(want.keys()), f"{label}: keys")
    for k in want:
        a, w = got[k], want[k]
        test.assertEqual(a.shape, w.shape, f"{label}/{k}: shape {a.shape} != {w.shape}")
        test.assertEqual((a.dtype, a.tobytes()), (w.dtype, w.tobytes()), f"{label}/{k}: bytes")


def _make_if_shape_model(name, rank, include_size=False, no_rank_dims=None, x_shape=(1,)):
    no_dims = list(x_shape) if no_rank_dims is None else list(no_rank_dims)
    inits = [nh.from_array(np.ones(rank, np.int64), "dims")]
    if no_rank_dims is not None:
        inits.append(nh.from_array(np.array(no_dims, np.int64), "nodims"))
        no = h.make_graph(
            [h.make_node("Reshape", ["x", "nodims"], ["same"])],
            "no", [], [h.make_tensor_value_info("same", T.FLOAT, no_dims)],
        )
    else:
        no = h.make_graph(
            [h.make_node("Identity", ["x"], ["same"])],
            "no", [], [h.make_tensor_value_info("same", T.FLOAT, list(x_shape))],
        )
    yes = h.make_graph(
        [h.make_node("Reshape", ["x", "dims"], ["reshaped"])],
        "yes", [], [h.make_tensor_value_info("reshaped", T.FLOAT, [1] * rank)],
    )
    nodes = [h.make_node("If", ["pred"], ["v"], then_branch=yes, else_branch=no),
             h.make_node("Shape", ["v"], ["y"])]
    outs = [h.make_tensor_value_info("y", T.INT64, [None])]
    if include_size:
        nodes.append(h.make_node("Size", ["v"], ["sz"]))
        outs.append(h.make_tensor_value_info("sz", T.INT64, []))
    m = h.make_model(
        h.make_graph(
            nodes, name,
            [h.make_tensor_value_info("x", T.FLOAT, list(x_shape)),
             h.make_tensor_value_info("pred", T.BOOL, [])],
            outs, inits,
        ),
        opset_imports=[h.make_opsetid("", 18)], ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


class UnrankedIfJoinsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(str(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [], f"unraisables: {self._unraisables}")

    def test_if4_if5_both_arms_mini_ref_opt(self):
        for rank in (4, 5):
            model = _make_if_shape_model(f"if{rank}", rank, include_size=True)
            ref = ReferenceEvaluator(model)
            feeds = [
                {"x": np.array([3.0], np.float32), "pred": np.array(True)},
                {"x": np.array([3.0], np.float32), "pred": np.array(False)},
            ]
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(rank=rank, profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                        job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                        if opt:
                            _check_attempts(self, job, profile)
                        with load(job) as handle:
                            for fd in feeds:
                                want = dict(zip(("y", "sz"), ref.run(None, fd), strict=True))
                                _assert_bytes(self, handle.invoke(fd).outputs, want, f"if{rank}/{profile}/{opt}")

    def test_if6_vs_scalar_both_arms_and_size(self):
        model = _make_if_shape_model("if6_scalar", 6, include_size=True, no_rank_dims=[])
        ref = ReferenceEvaluator(model)
        feeds = [
            {"x": np.array([7.0], np.float32), "pred": np.array(True)},
            {"x": np.array([7.0], np.float32), "pred": np.array(False)},
        ]
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                    if opt:
                        _check_attempts(self, job, profile)
                    with load(job) as handle:
                        for fd in feeds:
                            want = dict(zip(("y", "sz"), ref.run(None, fd), strict=True))
                            _assert_bytes(self, handle.invoke(fd).outputs, want, f"if6_scalar/{profile}/{opt}")

    def test_ir0_ir1_none_and_all_roundtrip(self):
        for rank in (4, 5, 6):
            model = _make_if_shape_model(f"ir_if{rank}", rank, include_size=True,
                                         no_rank_dims=[] if rank == 6 else None)
            raw = model.SerializeToString(deterministic=True)
            ir0 = subprocess.run(
                [os.environ["TSPC_IMPORT"], "--format=onnx"],
                input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=15,
            ).stdout
            for mode in ("none", "all"):
                with self.subTest(rank=rank, mode=mode):
                    ir1 = subprocess.run(
                        [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
                         f"--tsp-optimize=passes={mode}", "--mlir-print-op-generic"],
                        input=ir0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                    )
                    self.assertEqual(ir1.returncode, 0, ir1.stderr.decode("utf-8", "replace"))
                    chk = subprocess.run(
                        [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--verify-roundtrip"],
                        input=ir1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                    )
                    self.assertEqual(chk.returncode, 0, chk.stderr.decode("utf-8", "replace"))

    def test_negative_unranked_arithmetic_consumer_still_rejected(self):
        # Guard check: non-shape ops on unranked If outputs MUST remain rejected (no unbounded inference!).
        yes = h.make_graph(
            [h.make_node("Reshape", ["x", "dims"], ["reshaped"])],
            "yes", [], [h.make_tensor_value_info("reshaped", T.FLOAT, [1, 1, 1, 1, 1])],
        )
        no = h.make_graph(
            [h.make_node("Identity", ["x"], ["same"])],
            "no", [], [h.make_tensor_value_info("same", T.FLOAT, [1])],
        )
        model = h.make_model(
            h.make_graph(
                [h.make_node("If", ["pred"], ["v"], then_branch=yes, else_branch=no),
                 h.make_node("Neg", ["v"], ["y"])],
                "neg_unranked_arith",
                [h.make_tensor_value_info("x", T.FLOAT, [1]),
                 h.make_tensor_value_info("pred", T.BOOL, [])],
                [h.make_tensor_value_info("y", T.FLOAT, [None])],
                [nh.from_array(np.ones(5, np.int64), "dims")],
            ),
            opset_imports=[h.make_opsetid("", 18)], ir_version=10,
        )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CompilationError) as ctx:
                compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", optimize=False))
            self.assertIn("no declared bound", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
