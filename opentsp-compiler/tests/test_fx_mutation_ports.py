"""Declared weight mutation, runtime mutation alias, and collision regressions."""

import sys
import tempfile
import unittest

import numpy as np
import torch

from tspc.contracts import DeploymentConfig, build_seal, decode
from tspc.deployment import load
from tspc.pipeline import compile_export, compile_fx


class FxMutationPortsTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_mutated_declared_weight_preserves_supplied_value_and_carries_step2(self):
        for profile in ("mini", "ref"):
            for wn in ("w", "a.b", "training", "_parameters", "step", "__tspc_weight_1", "ω_α"):
                with self.subTest(profile=profile, w_name=wn), tempfile.TemporaryDirectory() as td:
                    def step(x, w):
                        w.add_(x)
                        return w * 2.0

                    x_ex = torch.tensor([1.0], dtype=torch.float32)
                    w_ex = torch.tensor([0.0], dtype=torch.float32)
                    w_sup = np.array([5.0], np.float32)
                    w_sup_orig = w_sup.copy()
                    x_orig = x_ex.clone()
                    w_ex_orig = w_ex.clone()

                    dep = compile_fx(
                        step,
                        [("x", [1], "f32", "runtime"), (wn, [1], "f32", "weight")],
                        (x_ex, w_ex),
                        weights={wn: w_sup},
                        work_dir=td,
                        config=DeploymentConfig(profile=profile),
                    )
                    # Caller inputs/examples/weights remain untouched.
                    self.assertEqual(w_sup.tobytes(), w_sup_orig.tobytes())
                    self.assertTrue(torch.equal(x_ex, x_orig))
                    self.assertTrue(torch.equal(w_ex, w_ex_orig))

                    rec = decode(dep.path.read_bytes())
                    self.assertIn("defaults", rec)
                    self.assertIn("defaults_digest", rec["plan"])
                    self.assertEqual(rec["provenance"]["build"], build_seal(rec))
                    in_names = [p["name"] for p in rec["inputs"]]
                    out_names = [p["name"] for p in rec["outputs"]]
                    self.assertEqual(in_names, [wn, "x"])
                    self.assertEqual(out_names, [wn, "output_0"])
                    self.assertIn(wn, rec["defaults"])

                    with load(dep) as hnd:
                        # Step 1 omitting mutated weight uses supplied [5.0], NOT example [0.0].
                        r1 = hnd.invoke({"x": np.array([1.0], np.float32)}).outputs
                        self.assertEqual(r1[wn].tobytes(), np.array([6.0], np.float32).tobytes())
                        self.assertEqual(r1["output_0"].tobytes(), np.array([12.0], np.float32).tobytes())
                        # Step 2 explicit carry by user's original logical name.
                        r2 = hnd.invoke({wn: r1[wn], "x": np.array([1.0], np.float32)}).outputs
                        self.assertEqual(r2[wn].tobytes(), np.array([7.0], np.float32).tobytes())
                        self.assertEqual(r2["output_0"].tobytes(), np.array([14.0], np.float32).tobytes())

    def test_mutated_declared_weight_changes_when_supplied_bytes_change(self):
        def step(x, w):
            w.add_(x)
            return w * 2.0

        x_ex = torch.tensor([1.0], dtype=torch.float32)
        w_ex = torch.tensor([0.0], dtype=torch.float32)
        ids = []
        for val in (5.0, 9.0):
            with tempfile.TemporaryDirectory() as td:
                dep = compile_fx(
                    step,
                    [("x", [1], "f32", "runtime"), ("w", [1], "f32", "weight")],
                    (x_ex, w_ex),
                    weights={"w": np.array([val], np.float32)},
                    work_dir=td,
                    config=DeploymentConfig(profile="mini"),
                )
                ids.append(dep.identity)
                with load(dep) as hnd:
                    r1 = hnd.invoke({"x": np.array([1.0], np.float32)}).outputs
                    self.assertEqual(r1["w"].tobytes(), np.array([val + 1.0], np.float32).tobytes())
                    self.assertEqual(r1["output_0"].tobytes(), np.array([(val + 1.0) * 2.0], np.float32).tobytes())
        self.assertNotEqual(ids[0], ids[1])

    def test_mutated_runtime_input_alias_survives_default_and_named_outputs(self):
        def step(x):
            x.add_(1.0)
            return x * 2.0

        x_ex = torch.tensor([3.0], dtype=torch.float32)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile, mode="default"), tempfile.TemporaryDirectory() as td:
                dep = compile_fx(
                    step,
                    [("input/x", [1], "f32", "runtime")],
                    (x_ex,),
                    work_dir=td,
                    config=DeploymentConfig(profile=profile),
                )
                rec = decode(dep.path.read_bytes())
                self.assertEqual([p["name"] for p in rec["inputs"]], ["input/x"])
                self.assertEqual([p["name"] for p in rec["outputs"]], ["input/x", "output_0"])
                self.assertEqual(rec["input_aliases"], {"__tspc_arg_0": "input/x"})
                with load(dep) as hnd:
                    r1 = hnd.invoke({"input/x": np.array([3.0], np.float32)}).outputs
                    self.assertEqual(r1["input/x"].tobytes(), np.array([4.0], np.float32).tobytes())
                    self.assertEqual(r1["output_0"].tobytes(), np.array([8.0], np.float32).tobytes())
                    r2 = hnd.invoke({"input/x": r1["input/x"]}).outputs
                    self.assertEqual(r2["input/x"].tobytes(), np.array([5.0], np.float32).tobytes())
                    self.assertEqual(r2["output_0"].tobytes(), np.array([10.0], np.float32).tobytes())

            with self.subTest(profile=profile, mode="named"), tempfile.TemporaryDirectory() as td:
                dep = compile_fx(
                    step,
                    [("input/x", [1], "f32", "runtime")],
                    (x_ex,),
                    output_names=("x_next", "y"),
                    work_dir=td,
                    config=DeploymentConfig(profile=profile),
                )
                rec = decode(dep.path.read_bytes())
                self.assertEqual([p["name"] for p in rec["inputs"]], ["input/x"])
                self.assertEqual([p["name"] for p in rec["outputs"]], ["x_next", "y"])

    def test_combined_state_buffer_immutable_weight_and_ordinary_compile_export(self):
        class Acc(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.tensor([2.0], dtype=torch.float32))

            def forward(self, x, k):
                self.counter.add_(x)
                return self.counter * k

        x = torch.tensor([1.0], dtype=torch.float32)
        k_ex = torch.tensor([0.0], dtype=torch.float32)
        k_sup = np.array([5.0], np.float32)
        with tempfile.TemporaryDirectory() as td:
            dep = compile_fx(
                Acc(),
                [("x", [1], "f32", "runtime"), ("k", [1], "f32", "weight")],
                (x, k_ex),
                weights={"k": k_sup},
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            rec = decode(dep.path.read_bytes())
            self.assertEqual([p["name"] for p in rec["inputs"]], ["step.counter", "x"])
            self.assertEqual([p["name"] for p in rec["outputs"]], ["step.counter", "output_0"])
            self.assertEqual(list(rec["weights"]), ["k"])
            self.assertNotIn("defaults", rec)
            with load(dep) as hnd:
                r1 = hnd.invoke({"step.counter": np.array([2.0], np.float32), "x": np.array([1.0], np.float32)}).outputs
                self.assertEqual(r1["step.counter"].tobytes(), np.array([3.0], np.float32).tobytes())
                self.assertEqual(r1["output_0"].tobytes(), np.array([15.0], np.float32).tobytes())

        # Ordinary compile_export updated buffer stays unchanged (no implicit defaults injected).
        class BufMod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.tensor([2.0], dtype=torch.float32))

            def forward(self, x):
                self.counter.add_(x)
                return self.counter * 2.0

        with tempfile.TemporaryDirectory() as td:
            ep = torch.export.export(BufMod(), (x,), strict=False)
            dep = compile_export(ep, work_dir=td, config=DeploymentConfig(profile="mini"))
            rec = decode(dep.path.read_bytes())
            self.assertNotIn("defaults", rec)
            self.assertEqual([p["name"] for p in rec["inputs"]], ["counter", "x"])

    def test_runtime_tspc_weight_1_with_a_dot_b_collision(self):
        x_ex = torch.tensor([1.0], dtype=torch.float32)
        w_ex = torch.tensor([0.0], dtype=torch.float32)
        w_sup = np.array([5.0], np.float32)
        specs = [("__tspc_weight_1", [1], "f32", "runtime"), ("a.b", [1], "f32", "weight")]
        # 1. Immutable weight 'a.b' + runtime '__tspc_weight_1'.
        with tempfile.TemporaryDirectory() as td:
            dep = compile_fx(
                lambda x, w: x + w,
                specs,
                (x_ex, w_ex),
                weights={"a.b": w_sup},
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            rec = decode(dep.path.read_bytes())
            self.assertEqual([p["name"] for p in rec["inputs"]], ["__tspc_weight_1"])
            self.assertEqual([p["name"] for p in rec["outputs"]], ["output_0"])
            with load(dep) as hnd:
                got = hnd.invoke({"__tspc_weight_1": np.array([1.0], np.float32)}).outputs["output_0"]
                self.assertEqual(got.tobytes(), np.array([6.0], np.float32).tobytes())
        # 2. Mutated weight 'a.b' + runtime '__tspc_weight_1'.
        def step_mut(x, w):
            w.add_(x)
            return w * 2.0

        with tempfile.TemporaryDirectory() as td:
            dep = compile_fx(
                step_mut,
                specs,
                (x_ex, w_ex),
                weights={"a.b": w_sup},
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            rec = decode(dep.path.read_bytes())
            self.assertEqual([p["name"] for p in rec["inputs"]], ["a.b", "__tspc_weight_1"])
            self.assertEqual([p["name"] for p in rec["outputs"]], ["a.b", "output_0"])
            with load(dep) as hnd:
                r1 = hnd.invoke({"__tspc_weight_1": np.array([1.0], np.float32)}).outputs
                self.assertEqual(r1["a.b"].tobytes(), np.array([6.0], np.float32).tobytes())
                self.assertEqual(r1["output_0"].tobytes(), np.array([12.0], np.float32).tobytes())
                r2 = hnd.invoke({"a.b": r1["a.b"], "__tspc_weight_1": np.array([1.0], np.float32)}).outputs
                self.assertEqual(r2["a.b"].tobytes(), np.array([7.0], np.float32).tobytes())
                self.assertEqual(r2["output_0"].tobytes(), np.array([14.0], np.float32).tobytes())

    def test_state_aliases_named_outputs_mixed_buffer_and_tamper_controls(self):
        import copy
        from tspc.deployment import ISSDriver, _validate

        class Mix(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.tensor([2.0], dtype=torch.float32))

            def forward(self, x, w_mut, k):
                self.counter.add_(x)
                w_mut.add_(k)
                return self.counter + w_mut

        x = torch.tensor([1.0], dtype=torch.float32)
        z = torch.tensor([0.0], dtype=torch.float32)
        with tempfile.TemporaryDirectory() as td:
            dep = compile_fx(
                Mix(),
                [("input/x", [1], "f32", "runtime"), ("a.b", [1], "f32", "weight"), ("k", [1], "f32", "weight")],
                (x, z, z),
                weights={"a.b": np.array([5.0], np.float32), "k": np.array([3.0], np.float32)},
                output_names=("ab_next", "cnt_next", "y"),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            rec = decode(dep.path.read_bytes())
            self.assertEqual([p["name"] for p in rec["inputs"]], ["a.b", "step.counter", "input/x"])
            self.assertEqual([p["name"] for p in rec["outputs"]], ["ab_next", "cnt_next", "y"])
            self.assertEqual(list(rec["weights"]), ["k"])
            self.assertEqual(list(rec["defaults"]), ["a.b"])
            self.assertIn("state_aliases", rec)
            self.assertIn("input_aliases", rec)
            with load(dep) as hnd:
                r1 = hnd.invoke({"step.counter": np.array([2.0], np.float32), "input/x": np.array([1.0], np.float32)}).outputs
                self.assertEqual(r1["cnt_next"].tobytes(), np.array([3.0], np.float32).tobytes())
                self.assertEqual(r1["ab_next"].tobytes(), np.array([8.0], np.float32).tobytes())
                self.assertEqual(r1["y"].tobytes(), np.array([11.0], np.float32).tobytes())
                r2 = hnd.invoke({"step.counter": r1["cnt_next"], "a.b": r1["ab_next"], "input/x": np.array([1.0], np.float32)}).outputs
                self.assertEqual(r2["cnt_next"].tobytes(), np.array([4.0], np.float32).tobytes())
                self.assertEqual(r2["ab_next"].tobytes(), np.array([11.0], np.float32).tobytes())
                self.assertEqual(r2["y"].tobytes(), np.array([15.0], np.float32).tobytes())

            snap = ISSDriver("mini", 1).describe()
            # 1. Plan-only state_aliases rejected.
            b1 = copy.deepcopy(rec)
            del b1["state_aliases"]
            b1["provenance"]["build"] = build_seal(b1)
            with self.assertRaisesRegex(ValueError, "state_aliases"):
                _validate(b1, snap)
            # 2. Top-level state_aliases without plan entry rejected.
            b2 = copy.deepcopy(rec)
            del b2["plan"]["state_aliases"]
            b2["provenance"]["build"] = build_seal(b2)
            with self.assertRaisesRegex(ValueError, "state_aliases"):
                _validate(b2, snap)
            # 3. state_aliases targeting a data port rejected.
            b3 = copy.deepcopy(rec)
            b3["state_aliases"]["__tspc_arg_0"] = "bad_data"
            b3["plan"]["state_aliases"] = [list(p) for p in sorted(b3["state_aliases"].items())]
            b3["provenance"]["build"] = build_seal(b3)
            with self.assertRaisesRegex(ValueError, "state_aliases"):
                _validate(b3, snap)
            # 4. Data-only input_aliases trying to rename a state port still rejected.
            b4 = copy.deepcopy(rec)
            b4["input_aliases"]["step.counter"] = "evil"
            b4["plan"]["input_aliases"] = [list(p) for p in sorted(b4["input_aliases"].items())]
            b4["provenance"]["build"] = build_seal(b4)
            with self.assertRaisesRegex(ValueError, "non-state data inputs"):
                _validate(b4, snap)
            # 5. state_aliases value missing from defaults rejected.
            b5 = copy.deepcopy(rec)
            del b5["defaults"]
            del b5["plan"]["defaults_digest"]
            b5["provenance"]["build"] = build_seal(b5)
            with self.assertRaisesRegex(ValueError, "state_aliases"):
                _validate(b5, snap)


if __name__ == "__main__":
    unittest.main()
