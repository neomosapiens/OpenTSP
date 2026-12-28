"""Portable end-to-end and proof-level tests for zero-capacity collectives."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from tspc import _collective_proof as cp
from tspc.contracts import CompilationError, DeploymentConfig, decode
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _vi(name, shape, dt=T.FLOAT):
    return h.make_tensor_value_info(name, dt, list(shape))


def _make_model(op, in_specs, out_specs, attrs, extra_nodes=None, extra_in=None, extra_out=None):
    inputs = [_vi(n, s, dt) for n, s, dt in in_specs]
    if extra_in:
        inputs.extend(_vi(n, s, dt) for n, s, dt in extra_in)
    nodes = [h.make_node(op, [n for n, _, _ in in_specs], [n for n, _, _ in out_specs], domain="org.opentsp", **attrs)]
    if extra_nodes:
        nodes.extend(extra_nodes)
    outputs = [_vi(n, s, dt) for n, s, dt in out_specs]
    if extra_out:
        outputs.extend(_vi(n, s, dt) for n, s, dt in extra_out)
    g = h.make_graph(nodes, f"zero_cap_{op}", inputs, outputs)
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=8)


def _zero_doc(op="all_reduce", in_specs=None, out_specs=None, attrs=None, ranks=(0, 1)):
    if in_specs is None:
        in_specs = [("x0", [0, 16], "float32"), ("x1", [0, 16], "float32")]
    if out_specs is None:
        out_specs = [("y0", [0, 16], "float32"), ("y1", [0, 16], "float32")]
    if attrs is None:
        attrs = [["ranks", list(ranks)], ["kind", "add"], ["tree", "balanced"]]
    return {
        "inputs": [{"name": n, "shape": s, "dtype": dt} for n, s, dt in in_specs],
        "outputs": [{"name": n, "shape": s, "dtype": dt} for n, s, dt in out_specs],
        "binding": list(ranks),
        "program": {
            "values": [],
            "nodes": [
                {
                    "kind": op,
                    "operands": [n for n, _, _ in in_specs],
                    "results": [n for n, _, _ in out_specs],
                    "attrs": attrs,
                }
            ],
        },
    }


def _assert_raw_equal(tc, got, want, label):
    tc.assertEqual(got.dtype, want.dtype, f"{label}: dtype mismatch {got.dtype} != {want.dtype}")
    tc.assertEqual(got.shape, want.shape, f"{label}: shape mismatch {got.shape} != {want.shape}")
    tc.assertEqual(got.tobytes(), want.tobytes(), f"{label}: raw bytes mismatch")


class CollectiveZeroCapacityTests(unittest.TestCase):
    def _run_case(self, label, op, ranks, in_specs, out_specs, attrs, feeds, expected,
                  profile="mini", optimize=False, extra_nodes=None, extra_in=None, extra_out=None):
        model = _make_model(op, in_specs, out_specs, attrs, extra_nodes, extra_in, extra_out)
        cfg = DeploymentConfig(profile=profile, optimize=optimize, ranks=ranks, binding=tuple(range(ranks)), owners=())
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(model, work_dir=Path(td) / "dep", config=cfg)
            doc = decode(dep.path.read_bytes())
            sys_doc = doc.get("system", {})
            with load(dep) as handle:
                res = handle.invoke(feeds)
            for name, want in expected.items():
                _assert_raw_equal(self, res.outputs[name], want, f"{label}[{name}]")
            return sys_doc, doc, res

    def test_zero_capacity_and_mixed_matrix_across_profiles_and_opt(self):
        x16 = np.arange(16, dtype=np.float32)
        c2 = np.full((16,), 2.0, np.float32)
        e0 = np.zeros((0, 16), np.float32)
        for profile in ("mini", "ref"):
            for opt in (False, True):
                tag = f"{profile}_o{int(opt)}"
                with self.subTest(case="ar_empty_with_live_add", cfg=tag):
                    sd, _, _ = self._run_case(
                        f"ar_empty_add_{tag}", "AllReduce", 2,
                        [("x0", (0, 16), T.FLOAT), ("x1", (0, 16), T.FLOAT)],
                        [("y0", (0, 16), T.FLOAT), ("y1", (0, 16), T.FLOAT)],
                        {"ranks": [0, 1], "kind": "add", "tree": "balanced"},
                        {"x0": e0, "x1": e0, "a0": x16, "b0": c2, "a1": x16, "b1": c2},
                        {"y0": e0, "y1": e0, "z0": x16 + c2, "z1": x16 + c2},
                        profile=profile, optimize=opt,
                        extra_nodes=[h.make_node("Add", ["a0", "b0"], ["z0"]),
                                     h.make_node("Add", ["a1", "b1"], ["z1"])],
                        extra_in=[("a0", (16,), T.FLOAT), ("b0", (16,), T.FLOAT),
                                  ("a1", (16,), T.FLOAT), ("b1", (16,), T.FLOAT)],
                        extra_out=[("z0", (16,), T.FLOAT), ("z1", (16,), T.FLOAT)],
                    )
                    self.assertEqual(sd.get("collective_participation", []), [])

                with self.subTest(case="ar_mixed_empty_live", cfg=tag):
                    sd, _, _ = self._run_case(
                        f"ar_mixed_el_{tag}", "AllReduce", 2,
                        [("x0", (0, 16), T.FLOAT), ("x1", (16,), T.FLOAT),
                         ("y0", (0, 16), T.FLOAT), ("y1", (16,), T.FLOAT)],
                        [("o0", (0, 16), T.FLOAT), ("o1", (16,), T.FLOAT),
                         ("o2", (0, 16), T.FLOAT), ("o3", (16,), T.FLOAT)],
                        {"ranks": [0, 1], "kind": "add", "tree": "balanced"},
                        {"x0": e0, "x1": x16, "y0": e0, "y1": c2},
                        {"o0": e0, "o1": x16 + c2, "o2": e0, "o3": x16 + c2},
                        profile=profile, optimize=opt,
                    )
                    self.assertEqual(len(sd["collective_participation"]), 1)
                    self.assertEqual(sd["collective_participation"][0]["operands"], 2)

                with self.subTest(case="ar_mixed_live_empty", cfg=tag):
                    self._run_case(
                        f"ar_mixed_le_{tag}", "AllReduce", 2,
                        [("x0", (16,), T.FLOAT), ("x1", (0, 16), T.FLOAT),
                         ("y0", (16,), T.FLOAT), ("y1", (0, 16), T.FLOAT)],
                        [("o0", (16,), T.FLOAT), ("o1", (0, 16), T.FLOAT),
                         ("o2", (16,), T.FLOAT), ("o3", (0, 16), T.FLOAT)],
                        {"ranks": [0, 1], "kind": "add", "tree": "balanced"},
                        {"x0": x16, "x1": e0, "y0": c2, "y1": e0},
                        {"o0": x16 + c2, "o1": e0, "o2": x16 + c2, "o3": e0},
                        profile=profile, optimize=opt,
                    )

                with self.subTest(case="ag_mixed_1_1", cfg=tag):
                    sd, _, _ = self._run_case(
                        f"ag_mixed_{tag}", "AllGather", 2,
                        [("x0", (0, 16), T.FLOAT), ("x1", (16,), T.FLOAT)],
                        [("y0", (0, 16), T.FLOAT), ("y1", (16,), T.FLOAT),
                         ("y2", (0, 16), T.FLOAT), ("y3", (16,), T.FLOAT)],
                        {"ranks": [0, 1], "counts": [1, 1]},
                        {"x0": e0, "x1": x16},
                        {"y0": e0, "y1": x16, "y2": e0, "y3": x16},
                        profile=profile, optimize=opt,
                    )
                    self.assertEqual(sd["collective_participation"][0]["counts"], [0, 1])

                with self.subTest(case="rs_mixed_1_1", cfg=tag):
                    sd, _, _ = self._run_case(
                        f"rs_mixed_{tag}", "ReduceScatter", 2,
                        [("x0", (0, 16), T.FLOAT), ("x1", (16,), T.FLOAT),
                         ("y0", (0, 16), T.FLOAT), ("y1", (16,), T.FLOAT)],
                        [("o0", (0, 16), T.FLOAT), ("o1", (16,), T.FLOAT)],
                        {"ranks": [0, 1], "counts": [1, 1], "kind": "add", "tree": "balanced"},
                        {"x0": e0, "x1": x16, "y0": e0, "y1": c2},
                        {"o0": e0, "o1": x16 + c2},
                        profile=profile, optimize=opt,
                    )
                    self.assertEqual(sd["collective_participation"][0]["counts"], [0, 1])

                with self.subTest(case="a2a_0110_mixed", cfg=tag):
                    sd, _, _ = self._run_case(
                        f"a2a_mixed_{tag}", "AllToAll", 2,
                        [("x0", (0, 16), T.FLOAT), ("x1", (16,), T.FLOAT)],
                        [("y0", (16,), T.FLOAT), ("y1", (0, 16), T.FLOAT)],
                        {"ranks": [0, 1], "counts": [0, 1, 1, 0]},
                        {"x0": e0, "x1": x16},
                        {"y0": x16, "y1": e0},
                        profile=profile, optimize=opt,
                    )
                    entry = sd["collective_participation"][0]
                    self.assertEqual(entry["counts"], [0, 0, 1, 0])
                    self.assertEqual(len(entry["transfers"]), 1)
                    self.assertEqual((entry["transfers"][0]["from"], entry["transfers"][0]["to"]), (1, 0))

                with self.subTest(case="g1_ar_and_a2a_empty", cfg=tag):
                    self._run_case(
                        f"g1_ar_{tag}", "AllReduce", 1,
                        [("x0", (0, 16), T.FLOAT)], [("y0", (0, 16), T.FLOAT)],
                        {"ranks": [0], "kind": "add", "tree": "balanced"},
                        {"x0": e0}, {"y0": e0}, profile=profile, optimize=opt,
                    )
                    self._run_case(
                        f"g1_a2a_{tag}", "AllToAll", 1,
                        [("x0", (0, 16), T.FLOAT)], [("y0", (0, 16), T.FLOAT)],
                        {"ranks": [0], "counts": [1]},
                        {"x0": e0}, {"y0": e0}, profile=profile, optimize=opt,
                    )

    def test_dtypes_scalar_and_zero_ownership_live_controls(self):
        # Nonempty scalar [] contributes 1 physical chunk.
        self._run_case(
            "scalar_ar_f32", "AllReduce", 2,
            [("x0", (), T.FLOAT), ("x1", (), T.FLOAT)],
            [("y0", (), T.FLOAT), ("y1", (), T.FLOAT)],
            {"ranks": [0, 1], "kind": "add", "tree": "balanced"},
            {"x0": np.array(1.5, np.float32), "x1": np.array(2.5, np.float32)},
            {"y0": np.array(4.0, np.float32), "y1": np.array(4.0, np.float32)},
        )
        # Zero ownership on nonempty AllGather / ReduceScatter.
        x16 = np.arange(16, dtype=np.float32)
        c2 = np.full((16,), 2.0, np.float32)
        self._run_case(
            "ag_1_0_live", "AllGather", 2,
            [("x0", (16,), T.FLOAT)], [("y0", (16,), T.FLOAT), ("y1", (16,), T.FLOAT)],
            {"ranks": [0, 1], "counts": [1, 0]}, {"x0": x16}, {"y0": x16, "y1": x16},
        )
        self._run_case(
            "rs_1_0_live", "ReduceScatter", 2,
            [("x0", (16,), T.FLOAT), ("x1", (16,), T.FLOAT)], [("y0", (16,), T.FLOAT)],
            {"ranks": [0, 1], "counts": [1, 0], "kind": "add", "tree": "balanced"},
            {"x0": x16, "x1": c2}, {"y0": x16 + c2},
        )
        # Additional dtypes on mixed zero/live AllToAll & AllGather: f16, i32, i8, ui8.
        for label, onnx_dt, np_dt in (
            ("f16", T.FLOAT16, np.float16),
            ("i32", T.INT32, np.int32),
            ("i8", T.INT8, np.int8),
            ("ui8", T.UINT8, np.uint8),
        ):
            live = np.arange(16, dtype=np_dt)
            empty = np.zeros((0, 16), dtype=np_dt)
            with self.subTest(dtype=label, op="a2a"):
                self._run_case(
                    f"a2a_mixed_{label}", "AllToAll", 2,
                    [("x0", (0, 16), onnx_dt), ("x1", (16,), onnx_dt)],
                    [("y0", (16,), onnx_dt), ("y1", (0, 16), onnx_dt)],
                    {"ranks": [0, 1], "counts": [0, 1, 1, 0]},
                    {"x0": empty, "x1": live}, {"y0": live, "y1": empty},
                )
            with self.subTest(dtype=label, op="ag"):
                self._run_case(
                    f"ag_mixed_{label}", "AllGather", 2,
                    [("x0", (0, 16), onnx_dt), ("x1", (16,), onnx_dt)],
                    [("y0", (0, 16), onnx_dt), ("y1", (16,), onnx_dt),
                     ("y2", (0, 16), onnx_dt), ("y3", (16,), onnx_dt)],
                    {"ranks": [0, 1], "counts": [1, 1]},
                    {"x0": empty, "x1": live},
                    {"y0": empty, "y1": live, "y2": empty, "y3": live},
                )

    def test_zero_total_matrix_rejected_and_proof_safety_controls(self):
        # S=0 matrix must remain rejected at importer.
        m_s0 = _make_model(
            "AllToAll", [("x0", (16,), T.FLOAT)], [("y0", (16,), T.FLOAT)],
            {"ranks": [0, 1], "counts": [0, 0, 0, 0]},
        )
        cfg = DeploymentConfig(profile="mini", optimize=False, ranks=2, binding=(0, 1), owners=())
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(CompilationError, r"arity|counts"):
                compile_onnx(m_s0, work_dir=Path(td) / "s0", config=cfg)

        # Valid pure zero-capacity program returns empty productive set (zero peer credit).
        doc = _zero_doc()
        self.assertEqual(cp.verify_collective_participation({"collective_ops": 0, "collective_participation": []}, 2, [], doc=doc, vlanes=16), set())
        self.assertEqual(cp.verify_collective_participation({"collective_ops": 0}, 2, [], doc=doc, vlanes=16), set())

        # Field-specific safety controls (every single one must fail with its specific reason).
        controls = [
            ("fake_entry", {"collective_ops": 1, "collective_participation": [{"id": 0}]}, doc, r"count \(1\) != program collectives \(0\)"),
            ("omitted_live_op", {"collective_ops": 1, "collective_participation": []}, doc, r"invalid collective_participation manifest field"),
            ("local_algo", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(attrs=[["ranks", [0, 1]], ["algorithm", "local"], ["kind", "add"], ["tree", "balanced"]]),
             r"invalid zero-capacity program algorithm 'local'"),
            ("nonstring_algo", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(attrs=[["ranks", [0, 1]], ["algorithm", None], ["kind", "add"], ["tree", "balanced"]]),
             r"invalid algorithm attr"),
            ("forbidden_kind_on_transport", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(op="all_gather", in_specs=[("x0", [0, 16], "float32")],
                       out_specs=[("y0", [0, 16], "float32"), ("y1", [0, 16], "float32")],
                       attrs=[["ranks", [0, 1]], ["counts", [1, 0]], ["kind", "add"]]),
             r"forbidden reduction/tree attrs"),
            ("unknown_dtype", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(in_specs=[("x0", [0, 16], "bogus"), ("x1", [0, 16], "float32")]),
             r"requires known operand and result dtypes"),
            ("missing_operands", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(in_specs=[], out_specs=[]),
             r"requires positive logical operands and results"),
            ("a2a_counts_overclaim", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(op="all_to_all", in_specs=[("x0", [0, 16], "float32")],
                       out_specs=[("y0", [0, 16], "float32")],
                       attrs=[["ranks", [0]], ["counts", [2]]], ranks=(0,)),
             r"counts sum disagrees with logical operands/results"),
            ("ag_counts_overclaim", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(op="all_gather", in_specs=[("x0", [0, 16], "float32")],
                       out_specs=[("y0", [0, 16], "float32"), ("y1", [0, 16], "float32")],
                       attrs=[["ranks", [0, 1]], ["counts", [1, 1]]]),
             r"counts sum disagrees with logical vector count"),
            ("duplicate_attr", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(attrs=[["ranks", [0, 1]], ["kind", "add"], ["kind", "max"], ["tree", "balanced"]]),
             r"duplicate program collective attr"),
            ("negative_rank", {"collective_ops": 0, "collective_participation": []},
             _zero_doc(attrs=[["ranks", [-1, 1]], ["kind", "add"], ["tree", "balanced"]]),
             r"missing or invalid ranks"),
            ("unknown_shape_not_zero", {"collective_ops": 0, "collective_participation": []},
             {"inputs": [{"name": "x0", "dtype": "float32"}, {"name": "x1", "shape": [0, 16], "dtype": "float32"}],
              "outputs": [{"name": "y0", "shape": [0, 16], "dtype": "float32"}, {"name": "y1", "shape": [0, 16], "dtype": "float32"}],
              "binding": [0, 1],
              "program": {"values": [], "nodes": [{"kind": "all_reduce", "operands": ["x0", "x1"], "results": ["y0", "y1"], "attrs": [["ranks", [0, 1]], ["kind", "add"], ["tree", "balanced"]]}]}},
             r"invalid collective_participation manifest field"),
        ]
        for label, man, d, pat in controls:
            with self.subTest(control=label):
                with self.assertRaisesRegex(CompilationError, pat):
                    cp.verify_collective_participation(man, len(d["binding"]), [], doc=d, vlanes=16)


if __name__ == "__main__":
    unittest.main()
