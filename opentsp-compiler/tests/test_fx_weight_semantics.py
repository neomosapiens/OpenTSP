"""Durable public-API regressions for compile_fx runtime vs weight role semantics parity."""
import tempfile
import unittest

import ml_dtypes
import numpy as np
import torch

from tspc.contracts import DeploymentConfig, decode
from tspc.deployment import load
from tspc.pipeline import compile_fx


def _to_np(tensor):
    z = tensor.detach().cpu().contiguous()
    if z.dtype == torch.bfloat16:
        return z.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return z.numpy()


class _Binary(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, w):
        return self.fn(x, w)


class FxWeightSemanticsTest(unittest.TestCase):
    def _check_pair(self, fn, x, w_example, w_actual, *, dtype_str, profile, x_name="x", w_name="w"):
        specs = [
            (x_name, list(x.shape), dtype_str, "runtime"),
            (w_name, list(w_actual.shape), dtype_str, "weight"),
        ]
        specs_rt = [
            (x_name, list(x.shape), dtype_str, "runtime"),
            (w_name, list(w_actual.shape), dtype_str, "runtime"),
        ]
        expected = _to_np(fn(x, w_actual))
        cfg = DeploymentConfig(profile=profile)
        with tempfile.TemporaryDirectory() as rt_dir, tempfile.TemporaryDirectory() as wt_dir:
            dep_rt = compile_fx(_Binary(fn), specs_rt, (x, w_actual), config=cfg, work_dir=rt_dir)
            dep_wt = compile_fx(
                _Binary(fn),
                specs,
                (x, w_example),
                weights={w_name: _to_np(w_actual)},
                config=cfg,
                work_dir=wt_dir,
            )
            self.assertEqual(dep_rt.route, "static")
            self.assertEqual(dep_wt.route, "static")
            rec_wt = decode(dep_wt.path.read_bytes())
            self.assertEqual([p["name"] for p in rec_wt["inputs"]], [x_name])
            self.assertEqual([p["name"] for p in rec_wt["outputs"]], ["output_0"])
            if "." not in w_name and w_name != "step":
                self.assertIn(w_name, rec_wt.get("weights", {}))
                self.assertIn(w_name, rec_wt.get("weight_digests", {}))
            else:
                self.assertEqual(len(rec_wt.get("weights", {})), 1)
                self.assertEqual(len(rec_wt.get("weight_digests", {})), 1)
            with load(dep_rt) as prt, load(dep_wt) as pwt:
                got_rt = prt.invoke({x_name: _to_np(x), w_name: _to_np(w_actual)}).outputs["output_0"]
                got_wt = pwt.invoke({x_name: _to_np(x)}).outputs["output_0"]
            self.assertEqual(got_wt.dtype, expected.dtype)
            self.assertEqual(got_wt.shape, expected.shape)
            self.assertEqual(got_wt.dtype, got_rt.dtype)
            self.assertEqual(got_wt.shape, got_rt.shape)
            if expected.dtype.kind == "f" and np.isnan(expected).any():
                self.assertTrue(np.array_equal(np.isnan(got_wt), np.isnan(expected)))
                self.assertTrue(np.array_equal(np.isnan(got_rt), np.isnan(expected)))
            else:
                self.assertEqual(got_wt.tobytes(), got_rt.tobytes(), f"weight != runtime: {got_wt} vs {got_rt}")
                self.assertEqual(got_wt.tobytes(), expected.tobytes(), f"weight != eager: {got_wt} vs {expected}")

    def test_f16_runtime_and_weight_parity(self):
        cases = (
            ("sum", lambda x, w: (x * w).sum(-1), torch.tensor([[60000, 60000, -60000.0]], dtype=torch.float16)),
            ("cancel", lambda x, w: (x * w).sum(-1), torch.tensor([[60000, 60000, -60000, -60000.0]], dtype=torch.float16)),
            ("empty_mean", lambda x, w: (x * w).mean(-1), torch.empty((2, 0), dtype=torch.float16)),
            ("softmax", lambda x, w: torch.softmax(x * w, -1), torch.linspace(-1, 2, 33, dtype=torch.float16).reshape(3, 11)),
            ("relu_neg_zero", lambda x, w: torch.relu(x * w), torch.tensor([[-0.0, 0.0, -1.0]], dtype=torch.float16)),
        )
        for profile in ("mini", "ref"):
            for name, fn, x in cases:
                with self.subTest(profile=profile, case=name):
                    # Pass zeros as example weight and ones as actual weight to prove examples are never baked.
                    self._check_pair(fn, x, torch.zeros_like(x), torch.ones_like(x), dtype_str="f16", profile=profile)

    def test_bf16_non_identifier_names_and_weight_changes(self):
        x = torch.tensor([[1.0, -2.0, 3.0, 0.5]], dtype=torch.bfloat16)
        w_example = torch.zeros_like(x)
        w_actual = torch.tensor([[2.0, 1.0, -1.0, 4.0]], dtype=torch.bfloat16)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                self._check_pair(
                    lambda a, b: (a * b).sum(-1),
                    x,
                    w_example,
                    w_actual,
                    dtype_str="bf16",
                    profile=profile,
                    x_name="x-0",
                    w_name="layer-0/w",
                )

    def test_weight_validation_rejects_bad_kwargs(self):
        x = torch.ones((2, 2), dtype=torch.float32)
        w = torch.ones((2, 2), dtype=torch.float32)
        specs = [("x", [2, 2], "f32", "runtime"), ("w", [2, 2], "f32", "weight")]
        cfg = DeploymentConfig(profile="mini")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                compile_fx(_Binary(lambda a, b: a + b), specs, (x, w), config=cfg, work_dir=td)
            with self.assertRaises(ValueError):
                compile_fx(_Binary(lambda a, b: a + b), specs, (x, w), weights={}, config=cfg, work_dir=td)
            with self.assertRaises(ValueError):
                compile_fx(_Binary(lambda a, b: a + b), specs, (x, w), weights={"w": w.numpy(), "extra": w.numpy()}, config=cfg, work_dir=td)
            with self.assertRaises(ValueError):
                compile_fx(_Binary(lambda a, b: a + b), specs, (x, w), weights={"w": np.ones((2, 3), np.float32)}, config=cfg, work_dir=td)
            with self.assertRaises(ValueError):
                compile_fx(_Binary(lambda a, b: a + b), specs, (x, w), weights={"w": np.ones((2, 2), np.float16)}, config=cfg, work_dir=td)
            with self.assertRaises(TypeError):
                compile_fx(_Binary(lambda a, b: a + b), specs, (x, w), weights=[w.numpy()], config=cfg, work_dir=td)

    def test_mutated_buffer_step_ports_and_repeat(self):
        class Acc(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.tensor([2.0, 3.0], dtype=torch.float32))

            def forward(self, x):
                self.counter.add_(x)
                return self.counter * 2.0

        x = torch.tensor([1.0, 4.0], dtype=torch.float32)
        c0 = np.array([2.0, 3.0], np.float32)
        c1 = np.array([3.0, 7.0], np.float32)
        y1 = np.array([6.0, 14.0], np.float32)
        c2 = np.array([4.0, 11.0], np.float32)
        y2 = np.array([8.0, 22.0], np.float32)

        for profile in ("mini", "ref"):
            for optimize in (False, True):
                cfg = DeploymentConfig(profile=profile, optimize=optimize)
                # 1. Explicit backward-compatible output_names.
                with self.subTest(profile=profile, optimize=optimize, mode="named"), tempfile.TemporaryDirectory() as td:
                    dep = compile_fx(
                        Acc(),
                        [("x", [2], "f32", "data")],
                        (x,),
                        output_names=("counter_next", "user_output"),
                        work_dir=td,
                        config=cfg,
                    )
                    rec = decode(dep.path.read_bytes())
                    self.assertEqual([p["name"] for p in rec["inputs"]], ["step.counter", "x"])
                    self.assertEqual([p["name"] for p in rec["outputs"]], ["counter_next", "user_output"])
                    with load(dep) as p:
                        r1 = p.invoke({"step.counter": c0, "x": x.numpy()}).outputs
                        self.assertEqual(r1["counter_next"].tobytes(), c1.tobytes())
                        self.assertEqual(r1["user_output"].tobytes(), y1.tobytes())
                        r2 = p.invoke({"step.counter": r1["counter_next"], "x": x.numpy()}).outputs
                        self.assertEqual(r2["counter_next"].tobytes(), c2.tobytes())
                        self.assertEqual(r2["user_output"].tobytes(), y2.tobytes())
                # 2. Default output_names after final functionalization.
                with self.subTest(profile=profile, optimize=optimize, mode="default"), tempfile.TemporaryDirectory() as td:
                    dep = compile_fx(Acc(), [("x", [2], "f32", "data")], (x,), work_dir=td, config=cfg)
                    rec = decode(dep.path.read_bytes())
                    self.assertEqual([p["name"] for p in rec["inputs"]], ["step.counter", "x"])
                    self.assertEqual([p["name"] for p in rec["outputs"]], ["step.counter", "output_0"])
                    with load(dep) as p:
                        r1 = p.invoke({"step.counter": c0, "x": x.numpy()}).outputs
                        self.assertEqual(r1["step.counter"].tobytes(), c1.tobytes())
                        self.assertEqual(r1["output_0"].tobytes(), y1.tobytes())
                        r2 = p.invoke({"step.counter": r1["step.counter"], "x": x.numpy()}).outputs
                        self.assertEqual(r2["step.counter"].tobytes(), c2.tobytes())
                        self.assertEqual(r2["output_0"].tobytes(), y2.tobytes())

    def test_weight_named_step_does_not_collide(self):
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
        w = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
        self._check_pair(lambda a, b: a + b, x, torch.zeros_like(w), w, dtype_str="f32", profile="mini", x_name="x", w_name="step")

    def test_combined_mutation_and_nonidentifier_input(self):
        import inspect
        from tspc.pipeline import compile_export

        # Public compile_export must not expose private internal control parameters.
        self.assertFalse(any(p.startswith("_") for p in inspect.signature(compile_export).parameters))

        class Acc(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.tensor([2.0, 3.0], dtype=torch.float32))

            def forward(self, x):
                self.counter.add_(x)
                return self.counter * 2.0

        x = torch.tensor([1.0, 4.0], dtype=torch.float32)
        c0 = np.array([2.0, 3.0], np.float32)
        c1 = np.array([3.0, 7.0], np.float32)
        y1 = np.array([6.0, 14.0], np.float32)
        c2 = np.array([4.0, 11.0], np.float32)
        y2 = np.array([8.0, 22.0], np.float32)

        for profile in ("mini", "ref"):
            for optimize in (False, True):
                cfg = DeploymentConfig(profile=profile, optimize=optimize)
                with self.subTest(profile=profile, optimize=optimize, mode="default"), tempfile.TemporaryDirectory() as td:
                    dep = compile_fx(Acc(), [("input/x", [2], "f32", "data")], (x,), work_dir=td, config=cfg)
                    rec = decode(dep.path.read_bytes())
                    self.assertEqual([p["name"] for p in rec["inputs"]], ["step.counter", "input/x"])
                    self.assertEqual([p["name"] for p in rec["outputs"]], ["step.counter", "output_0"])
                    self.assertEqual(rec["input_aliases"], {"__tspc_arg_0": "input/x"})
                    with load(dep) as p:
                        r1 = p.invoke({"step.counter": c0, "input/x": x.numpy()}).outputs
                        self.assertEqual(r1["step.counter"].tobytes(), c1.tobytes())
                        self.assertEqual(r1["output_0"].tobytes(), y1.tobytes())
                        r2 = p.invoke({"step.counter": r1["step.counter"], "input/x": x.numpy()}).outputs
                        self.assertEqual(r2["step.counter"].tobytes(), c2.tobytes())
                        self.assertEqual(r2["output_0"].tobytes(), y2.tobytes())
                        with self.assertRaises(ValueError):
                            p.invoke({"step.counter": c0, "__tspc_arg_0": x.numpy()})
                with self.subTest(profile=profile, optimize=optimize, mode="named"), tempfile.TemporaryDirectory() as td:
                    dep = compile_fx(
                        Acc(),
                        [("input/x", [2], "f32", "data")],
                        (x,),
                        output_names=("counter_next", "user_output"),
                        work_dir=td,
                        config=cfg,
                    )
                    rec = decode(dep.path.read_bytes())
                    self.assertEqual([p["name"] for p in rec["inputs"]], ["step.counter", "input/x"])
                    self.assertEqual([p["name"] for p in rec["outputs"]], ["counter_next", "user_output"])
                    with load(dep) as p:
                        r1 = p.invoke({"step.counter": c0, "input/x": x.numpy()}).outputs
                        self.assertEqual(r1["counter_next"].tobytes(), c1.tobytes())
                        self.assertEqual(r1["user_output"].tobytes(), y1.tobytes())

        # Data alias colliding with state port must be rejected.
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                compile_fx(Acc(), [("step.counter", [2], "f32", "data")], (x,), work_dir=td, config=DeploymentConfig(profile="mini"))

    def test_alias_edge_cases(self):
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
        w = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
        cfg = DeploymentConfig(profile="mini")
        # 1. Unicode non-identifier names.
        self._check_pair(lambda a, b: a + b, x, torch.zeros_like(w), w, dtype_str="f32", profile="mini", x_name="输入/α", w_name="权重/β")
        # 2. Competing sanitized names: __tspc_arg_0 alongside x-0.
        with tempfile.TemporaryDirectory() as td:
            dep = compile_fx(
                _Binary(lambda a, b: a - b),
                [("__tspc_arg_0", [1, 2], "f32", "runtime"), ("x-0", [1, 2], "f32", "runtime")],
                (x, w),
                work_dir=td,
                config=cfg,
            )
            rec = decode(dep.path.read_bytes())
            self.assertEqual([p["name"] for p in rec["inputs"]], ["__tspc_arg_0", "x-0"])
            with load(dep) as p:
                got = p.invoke({"__tspc_arg_0": x.numpy(), "x-0": w.numpy()}).outputs["output_0"]
                want = (x - w).numpy()
                self.assertEqual(got.tobytes(), want.tobytes())
        # 3. Empty and duplicate argument names rejected.
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                compile_fx(_Binary(lambda a, b: a + b), [("", [1, 2], "f32", "runtime"), ("w", [1, 2], "f32", "runtime")], (x, w), work_dir=td, config=cfg)
            with self.assertRaises(ValueError):
                compile_fx(_Binary(lambda a, b: a + b), [("dup", [1, 2], "f32", "runtime"), ("dup", [1, 2], "f32", "runtime")], (x, w), work_dir=td, config=cfg)


if __name__ == "__main__":
    unittest.main()
