"""Early versions of ONNX operators, which have attributes where later versions have operands."""

import os
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from tspc._native_abi import decode_defaults
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

F = np.float32
X = np.random.default_rng(0).normal(size=(2, 3, 4)).astype(F)


class History(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("TSPC_OPT"):
            raise AssertionError("missing required native OpenTSP tool environment variable: TSPC_OPT")

    def check(self, op, versions, want, *more, x=X, **attrs):
        nodes = [h.make_node(op, ["x", *(f"c{i}" for i in range(len(more)))], ["y"], **attrs)]
        ports = [h.make_tensor_value_info(n, h.np_dtype_to_tensor_dtype(v.dtype), v.shape) for n, v in (("x", x), ("y", want))]
        constants = [nh.from_array(c, f"c{i}") for i, c in enumerate(more)]
        for version in versions:
            model = h.make_model(h.make_graph(nodes, "g", ports[:1], ports[1:], constants),
                                 opset_imports=[h.make_opsetid("", version)], ir_version=8)
            with self.subTest(op, version=version, x=x.dtype.name, **attrs), tempfile.TemporaryDirectory() as folder:
                with load(compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile="mini"))) as run:
                    got = run.invoke({"x": x}).outputs["y"]
                self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
                np.testing.assert_allclose(got, want, rtol=1e-6)

    def test_slice(self):
        self.check("Slice", (1, 9), X[:, :, 1:3], axes=[2], starts=[1], ends=[3])
        self.check("Slice", (1, 9), X[0:1, 1:3], starts=[0, 1], ends=[1, 3])
        self.check("Slice", (9,), X[:, -2:], axes=[-2], starts=[-2], ends=[2**31 - 1])

    def test_pad(self):
        want = np.pad(X, ((0, 0), (0, 0), (1, 2)), constant_values=1.5)
        self.check("Pad", (1,), want, paddings=[0, 0, 1, 0, 0, 2], value=1.5)
        self.check("Pad", (2, 10), want, pads=[0, 0, 1, 0, 0, 2], value=1.5)
        self.check("Pad", (9,), np.pad(X, ((0, 0), (0, 0), (1, 2)), mode="reflect"), pads=[0, 0, 1, 0, 0, 2], mode="reflect")
        self.check("Pad", (9,), np.pad(X[:, :, 1:], ((0, 0), (0, 1), (0, 0))), pads=[0, 0, -1, 0, 1, 0])
        for kind in (np.float16, np.float64):
            x = X.astype(kind)
            want = np.pad(x, ((0, 0), (0, 0), (1, 2)), constant_values=F(.1))
            self.check("Pad", (9,), want, x=x, pads=[0, 0, 1, 0, 0, 2], value=.1)

    def test_upsample(self):
        x = X.reshape(1, 2, 3, 4)
        self.check("Upsample", (7, 8), x.repeat(2, 2).repeat(2, 3), x=x, scales=[1., 1., 2., 2.])
        line = [np.interp(np.minimum(np.arange(8) / 2, 3), np.arange(4), r) for r in x.reshape(-1, 4)]
        self.check("Upsample", (7,), np.stack(line).reshape(1, 2, 3, 8).astype(F), x=x, scales=[1., 1., 1., 2.], mode="linear")

    def test_reshape_concat_and_slopes(self):
        self.check("Reshape", (1, 4), X.reshape(2, -1), shape=[0, -1], consumed_inputs=[0])
        self.check("Concat", (1,), np.concatenate([X, X + 1], 1), X + 1)
        slope = np.array([1, 2, 3], F)
        self.check("PRelu", (1, 6), np.where(X < 0, X * slope[:, None], X), slope)
        self.check("PRelu", (6,), np.where(X < 0, X * F(.5), X), np.array([.5], F))

    def test_pool_ignores_a_window_in_the_trailing_padding(self):
        x = X.reshape(1, 1, 4, 6)[..., :5]
        blocks = [[x[0, 0, i:i + 2, j:j + 2] for j in (0, 2, 4)] for i in (0, 2)]
        attrs = dict(x=x, kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 1, 1], ceil_mode=1)
        self.check("MaxPool", (10, 12, 21, 22), np.array([[[[b.max() for b in r] for r in blocks]]], F), **attrs)
        self.check("AveragePool", (10, 21, 22), np.array([[[[b.mean() for b in r] for r in blocks]]], F), **attrs)

    def test_input_with_an_initializer(self):
        ports = [h.make_tensor_value_info(n, 1, s) for n, s in (("x", [2, 2]), ("w", [2]), ("y", [2, 2]))]
        w = np.array([3, -1], F)
        model = h.make_model(h.make_graph([h.make_node("Mul", ["x", "w"], ["y"])], "g", ports[:2], ports[2:],
                                          [nh.from_array(w, "w")]), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        x = X[0, :2, :2]
        with tempfile.TemporaryDirectory() as folder:
            bundle = compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile="mini"))
            with load(bundle) as run:
                np.testing.assert_array_equal(run.invoke({"x": x}).outputs["y"], x * w)
                np.testing.assert_array_equal(run.invoke({"x": x, "w": w + 1}).outputs["y"], x * (w + 1))
                np.testing.assert_array_equal(run.invoke({"x": x}).outputs["y"], x * w)
                with self.assertRaises(ValueError):
                    run.invoke({"w": w})
        good = {"w": {"shape": [2], "dtype": "float32", "data": "AABAQAAAgL8="}}
        ports = [dict(name="x", shape=[2, 2], dtype="float32"), dict(name="w", shape=[2], dtype="float32")]
        np.testing.assert_array_equal(decode_defaults({"inputs": ports, "defaults": good})["w"], w)
        for forged in ({"z": good["w"]}, {"x": good["w"]}, {"w": dict(good["w"], dtype="int32")},
                       {"w": dict(good["w"], shape=[1])}, {"w": dict(good["w"], data="AABAQA==")}):
            with self.subTest(forged), self.assertRaisesRegex(ValueError, "input default"):
                decode_defaults({"inputs": ports, "defaults": forged})

    def test_upgraded_nodes_in_a_branch(self):
        """An upgraded node in a branch, whose result has the extent of another upgraded node."""
        part = h.make_node("Slice", ["x"], ["t"], axes=[2], starts=[0], ends=[2])
        branch = [h.make_graph([h.make_node("Pad", ["t"], [n], pads=[0, 0, 0, 0, 0, k])], n,
                               [], [h.make_tensor_value_info(n, 1, [2, 3, 2 + k])]) for n, k in (("p", 1), ("q", 1))]
        nodes = [part, h.make_node("If", ["c"], ["y"], then_branch=branch[0], else_branch=branch[1])]
        ports = [h.make_tensor_value_info("x", 1, X.shape), h.make_tensor_value_info("c", 9, [])]
        model = h.make_model(h.make_graph(nodes, "g", ports, [h.make_tensor_value_info("y", 1, [2, 3, 3])]),
                             opset_imports=[h.make_opsetid("", 9)], ir_version=8)
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile="mini"))) as run:
                got = run.invoke({"x": X, "c": np.array(True)}).outputs["y"]
        np.testing.assert_array_equal(got, np.pad(X[:, :, :2], ((0, 0), (0, 0), (0, 1))))

    def _run_checked(self, model, feeds, profile, want):
        onnx.checker.check_model(model, full_check=True)
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile=profile))) as run:
                got = run.invoke(feeds).outputs
        self.assertEqual(set(got.keys()), set(want.keys()))
        for name, expected in want.items():
            self.assertEqual((got[name].dtype, got[name].shape), (expected.dtype, expected.shape))
            self.assertEqual(got[name].tobytes(), expected.tobytes())

    def test_lifted_names_do_not_capture_bindings(self):
        """Legacy attribute lifting and PRelu slope expansion must use fresh names per graph."""
        x = np.array([6, 7, 8], dtype=np.int64)
        n_val = np.array([41], dtype=np.int64)
        s_coll = "main/0  ai.onnx::Slice/starts"
        s_coll_1 = s_coll + "#1"
        i64 = onnx.TensorProto.INT64
        tvi = lambda name, shape, dtype=i64: h.make_tensor_value_info(name, dtype, shape)

        for profile in ("mini", "ref"):
            # Name collision repro: control and colliding input name on both profiles.
            for label, n_name in (("control", "separate"), ("input_collision", s_coll)):
                with self.subTest(case=label, profile=profile):
                    nodes = [h.make_node("Slice", ["x"], ["y"], starts=[1], ends=[2]),
                             h.make_node("Add", [n_name, n_name], ["z"])]
                    model = h.make_model(
                        h.make_graph(nodes, "sample", [tvi("x", [3]), tvi(n_name, [1])],
                                     [tvi("y", [1]), tvi("z", [1])]),
                        opset_imports=[h.make_opsetid("", 9)], ir_version=8)
                    self._run_checked(model, {"x": x, n_name: n_val}, profile,
                                      {"y": np.array([7], np.int64), "z": np.array([82], np.int64)})

            # Colliding with both base name and first suffix (#1).
            with self.subTest(case="suffix_collision", profile=profile):
                m_val = np.array([5], dtype=np.int64)
                nodes = [h.make_node("Slice", ["x"], ["y"], starts=[1], ends=[2]),
                         h.make_node("Add", [s_coll, s_coll_1], ["z"])]
                model = h.make_model(
                    h.make_graph(nodes, "sample", [tvi("x", [3]), tvi(s_coll, [1]), tvi(s_coll_1, [1])],
                                 [tvi("y", [1]), tvi("z", [1])]),
                    opset_imports=[h.make_opsetid("", 9)], ir_version=8)
                self._run_checked(model, {"x": x, s_coll: n_val, s_coll_1: m_val}, profile,
                                  {"y": np.array([7], np.int64), "z": np.array([46], np.int64)})

            # Outer input captured as a free reference by nested If branches.
            with self.subTest(case="nested_free_ref_collision", profile=profile):
                then_g = h.make_graph([h.make_node("Identity", [s_coll], ["zt"])], "then_g", [], [tvi("zt", [1])])
                else_g = h.make_graph([h.make_node("Add", [s_coll, s_coll], ["ze"])], "else_g", [], [tvi("ze", [1])])
                nodes = [h.make_node("Slice", ["x"], ["y"], starts=[1], ends=[2]),
                         h.make_node("If", ["c"], ["z"], then_branch=then_g, else_branch=else_g)]
                model = h.make_model(
                    h.make_graph(nodes, "sample",
                                 [tvi("x", [3]), tvi(s_coll, [1]), tvi("c", [], onnx.TensorProto.BOOL)],
                                 [tvi("y", [1]), tvi("z", [1])]),
                    opset_imports=[h.make_opsetid("", 9)], ir_version=8)
                self._run_checked(model, {"x": x, s_coll: n_val, "c": np.array(True)}, profile,
                                  {"y": np.array([7], np.int64), "z": np.array([41], np.int64)})
                self._run_checked(model, {"x": x, s_coll: n_val, "c": np.array(False)}, profile,
                                  {"y": np.array([7], np.int64), "z": np.array([82], np.int64)})

            # Initializer with the lifted attribute name.
            with self.subTest(case="initializer_collision", profile=profile):
                nodes = [h.make_node("Slice", ["x"], ["y"], starts=[1], ends=[2]),
                         h.make_node("Add", [s_coll, s_coll], ["z"])]
                model = h.make_model(
                    h.make_graph(nodes, "sample", [tvi("x", [3])], [tvi("y", [1]), tvi("z", [1])],
                                 [nh.from_array(n_val, s_coll)]),
                    opset_imports=[h.make_opsetid("", 9)], ir_version=8)
                self._run_checked(model, {"x": x}, profile,
                                  {"y": np.array([7], np.int64), "z": np.array([82], np.int64)})

            # Prior node definition with the lifted attribute name of a later Slice.
            with self.subTest(case="definition_collision", profile=profile):
                def_coll = "main/1  ai.onnx::Slice/starts"
                a_val = np.array([20], dtype=np.int64)
                nodes = [h.make_node("Add", ["a", "a"], [def_coll]),
                         h.make_node("Slice", ["x"], ["y"], starts=[1], ends=[2]),
                         h.make_node("Add", [def_coll, def_coll], ["z"])]
                model = h.make_model(
                    h.make_graph(nodes, "sample", [tvi("x", [3]), tvi("a", [1])],
                                 [tvi("y", [1]), tvi("z", [1])]),
                    opset_imports=[h.make_opsetid("", 9)], ir_version=8)
                self._run_checked(model, {"x": x, "a": a_val}, profile,
                                  {"y": np.array([7], np.int64), "z": np.array([80], np.int64)})

            # Nested Slice lifted name collides with enclosing input captured inside the branch.
            with self.subTest(case="nested_branch_lifted_collision", profile=profile):
                inner_coll = "main/0  ai.onnx::If/then_branch/0  ai.onnx::Slice/starts"
                then_g = h.make_graph(
                    [h.make_node("Slice", ["x"], ["yt"], starts=[1], ends=[2]),
                     h.make_node("Add", [inner_coll, inner_coll], ["zt"])],
                    "then_g", [], [tvi("yt", [1]), tvi("zt", [1])])
                else_g = h.make_graph(
                    [h.make_node("Slice", ["x"], ["ye"], starts=[0], ends=[1]),
                     h.make_node("Add", [inner_coll, inner_coll], ["ze"])],
                    "else_g", [], [tvi("ye", [1]), tvi("ze", [1])])
                nodes = [h.make_node("If", ["c"], ["y", "z"], then_branch=then_g, else_branch=else_g)]
                model = h.make_model(
                    h.make_graph(nodes, "sample",
                                 [tvi("x", [3]), tvi(inner_coll, [1]), tvi("c", [], onnx.TensorProto.BOOL)],
                                 [tvi("y", [1]), tvi("z", [1])]),
                    opset_imports=[h.make_opsetid("", 9)], ir_version=8)
                self._run_checked(model, {"x": x, inner_coll: n_val, "c": np.array(True)}, profile,
                                  {"y": np.array([7], np.int64), "z": np.array([82], np.int64)})
                self._run_checked(model, {"x": x, inner_coll: n_val, "c": np.array(False)}, profile,
                                  {"y": np.array([6], np.int64), "z": np.array([82], np.int64)})

            # Legacy PRelu synthetic slope expansion name collides with an unrelated input.
            with self.subTest(case="prelu_slope_collision", profile=profile):
                p_coll = "main/0  ai.onnx::PRelu/slope"
                px = np.array([[[-2.0, 1.0], [4.0, -3.0]]], dtype=np.float32)
                ps = np.array([2.0, 0.5], dtype=np.float32)
                p_want = np.where(px < 0, px * ps[:, None], px).astype(np.float32)
                nodes = [h.make_node("PRelu", ["px", "ps"], ["py"]),
                         h.make_node("Add", [p_coll, p_coll], ["z"])]
                model = h.make_model(
                    h.make_graph(nodes, "sample",
                                 [tvi("px", [1, 2, 2], onnx.TensorProto.FLOAT),
                                  tvi("ps", [2], onnx.TensorProto.FLOAT),
                                  tvi(p_coll, [1])],
                                 [tvi("py", [1, 2, 2], onnx.TensorProto.FLOAT), tvi("z", [1])]),
                    opset_imports=[h.make_opsetid("", 6)], ir_version=8)
                self._run_checked(model, {"px": px, "ps": ps, p_coll: n_val}, profile,
                                  {"py": p_want, "z": np.array([82], np.int64)})


if __name__ == "__main__":
    unittest.main()
