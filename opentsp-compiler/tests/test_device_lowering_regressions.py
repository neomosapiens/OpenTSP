"""Regression tests for F64 leaves, scheduler/pager invariants, and C2C lowering."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root
BASE = HERE.parent
REPO = BASE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import compiler_device_execution as d
import compiler_device_paging
import compiler_device_upstream
from compiler_onnx_import_check import model, tensor
from tspc import _links
from tspc.contracts import CompilationError


def _tool(env_name, name):
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for root in (REPO / "build" / "bin", BASE / "build" / "bin"):
        cand = root / name
        if cand.exists():
            return cand
    return REPO / "build" / "bin" / name


ARGS = argparse.Namespace(
    driver=_tool("TSPC_IMPORT", "tspc-import"),
    opt=_tool("TSPC_OPT", "tspc-opt"),
    sched=_tool("TSPC_SCHED", "tspc-sched"),
    frontier=_tool("TSPC_FRONTIER", "tspc-scheduler-frontier-check"),
)


def _chip_ots(man, chip_idx):
    entry = man["chip"][chip_idx]
    if "ots" in entry:
        return Path(entry["ots"]).read_text()
    return entry["assembly"]


def _load_machine(name):
    return json.loads((native_source_root(HERE) / "compiler" / "machines" / f"{name}.json").read_text())


def _run_sched(mlir_text, machine, extra_args=(), timeout=15):
    args = [str(ARGS.sched), "-", f"--machine={machine}", *extra_args]
    if "--manifest" not in extra_args:
        with tempfile.NamedTemporaryFile(suffix=".json") as man_tmp:
            return subprocess.run([*args, "--manifest", man_tmp.name], input=mlir_text, text=True, capture_output=True, timeout=timeout)
    return subprocess.run(args, input=mlir_text, text=True, capture_output=True, timeout=timeout)


def _sigmoid_f64(x):
    if math.isnan(x):
        return math.nan
    if x >= 0.0:
        if x > 710.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -745.0:
        return 0.0
    e = math.exp(x)
    return e / (1.0 + e)


def _oracle_gelu_f64(x, approximate="none"):
    if math.isnan(x):
        return math.nan
    if math.isinf(x):
        return math.inf if x > 0.0 else math.nan
    if x == 0.0:
        return x
    if approximate == "tanh":
        u = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)
        return x * _sigmoid_f64(2.0 * u)
    if x < 0.0:
        return 0.5 * x * math.erfc(-x / math.sqrt(2.0))
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def _oracle_unary13(op, x, attrs=None):
    attrs = attrs or {}
    if op == "IsInf":
        if not math.isinf(x):
            return False
        if x < 0.0:
            return bool(attrs.get("detect_negative", 1))
        return bool(attrs.get("detect_positive", 1))
    if op == "Relu":
        return math.nan if math.isnan(x) else (0.0 if x <= 0.0 else x)
    if op == "Sign":
        return math.nan if math.isnan(x) else (0.0 if x == 0.0 else (1.0 if x > 0.0 else -1.0))
    if op == "Floor":
        return float(np.floor(np.float64(x)))
    if op == "Ceil":
        return float(np.ceil(np.float64(x)))
    if op == "Round":
        return float(np.rint(np.float64(x)))
    if op == "Sqrt":
        if math.isnan(x) or x < 0.0:
            return math.nan
        return x if (x == 0.0 or math.isinf(x)) else math.sqrt(x)
    if op == "Sin":
        if math.isnan(x) or math.isinf(x):
            return math.nan
        return x if x == 0.0 else math.sin(x)
    if op == "Cos":
        return math.nan if (math.isnan(x) or math.isinf(x)) else math.cos(x)
    if op == "Tan":
        if math.isnan(x) or math.isinf(x):
            return math.nan
        return x if x == 0.0 else math.tan(x)
    if op == "Acos":
        if math.isnan(x) or x < -1.0 or x > 1.0:
            return math.nan
        return math.acos(x)
    if op == "Erf":
        if math.isnan(x) or x == 0.0:
            return x
        return math.erf(x)
    if op == "Sigmoid":
        return _sigmoid_f64(x)
    raise AssertionError(f"unexpected op {op}")


def _assert_f64_close(actual, ref, maxulp):
    actual = np.asarray(actual, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(ref))
    fixed = np.isinf(ref) | (ref == 0.0)
    if np.any(fixed):
        np.testing.assert_array_equal(
            actual[fixed].view(np.uint64),
            ref[fixed].view(np.uint64),
            err_msg=f"inf/signed-zero mismatch: actual={actual[fixed]} ref={ref[fixed]}",
        )
    regular = np.isfinite(ref) & (ref != 0.0)
    if np.any(regular):
        assert np.isfinite(actual[regular]).all(), f"unexpected non-finite outputs: {actual[regular]}"
        assert (actual[regular] != 0.0).all(), f"unexpected underflow to zero: {actual[regular]} vs {ref[regular]}"
        if maxulp == 0:
            np.testing.assert_array_equal(
                actual[regular].view(np.uint64),
                ref[regular].view(np.uint64),
                err_msg=f"exact binary64 mismatch: actual={actual[regular]} ref={ref[regular]}",
            )
        else:
            np.testing.assert_array_max_ulp(actual[regular], ref[regular], maxulp=maxulp)


class TestDeviceLoweringRegressions(unittest.TestCase):
    def test_01_double_thirteen_unary_and_extra_scalar_ops_iss(self):
        exact_vec = np.array(
            [
                -0.0, 0.0, 0.25, -0.25,
                0.5, -0.5, 1.5, -1.5,
                2.5, -2.5, np.nextafter(0.5, 1.0), 4503599627370495.5,
                -4503599627370495.5, np.nan, -np.inf, np.inf,
            ],
            dtype=np.float64,
        )
        trig_vec = np.array(
            [
                0.25, -0.0, 0.0, 1.0,
                -1.0, -0.5, 1.5, -1.5,
                math.pi / 2.0, math.pi, 100.0, 1.0e6,
                1.0e12, np.nan, -np.inf, np.inf,
            ],
            dtype=np.float64,
        )
        sqrt_vec = np.array(
            [
                -0.0, 0.0, 0.25, 1.0,
                2.0, 3.0, 1.0e-300, 1.0e-310,
                1.0e300, -1.0, -np.inf, np.inf,
                np.nan, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0), 0.5,
            ],
            dtype=np.float64,
        )
        acos_vec = np.array(
            [
                -1.0, -0.75, -0.5, -0.25,
                -0.0, 0.0, 0.25, 0.5,
                0.75, 1.0, 1.5, -1.5,
                1.0e-12, -1.0e-12, np.nan, np.inf,
            ],
            dtype=np.float64,
        )
        general_vec = np.array(
            [
                0.25, -0.25, -0.0, 0.0,
                0.5, -0.5, 1.0, -1.0,
                2.5, -2.5, 6.5, -6.5,
                1.0e-12, np.nan, -np.inf, np.inf,
            ],
            dtype=np.float64,
        )

        # 13 unary DOUBLE leaves tested on mini + ref and mandatory + selected.
        unary13 = [
            ("Sin", trig_vec, T.DOUBLE, 4, {}),
            ("Cos", trig_vec, T.DOUBLE, 4, {}),
            ("Sqrt", sqrt_vec, T.DOUBLE, 0, {}),
            ("Erf", general_vec, T.DOUBLE, 4, {}),
            ("Ceil", exact_vec, T.DOUBLE, 0, {}),
            ("Relu", exact_vec, T.DOUBLE, 0, {}),
            ("Sigmoid", general_vec, T.DOUBLE, 4, {}),
            ("Floor", exact_vec, T.DOUBLE, 0, {}),
            ("Round", exact_vec, T.DOUBLE, 0, {}),
            ("IsInf", exact_vec, T.BOOL, 0, {}),
            ("Tan", trig_vec, T.DOUBLE, 4, {}),
            ("Acos", acos_vec, T.DOUBLE, 4, {}),
            ("Sign", exact_vec, T.DOUBLE, 0, {}),
        ]
        for op, vec, out_ty, maxulp, attrs in unary13:
            graph = model(
                [h.make_node(op, ["x"], ["y"], **attrs)],
                [tensor("x", [16], T.DOUBLE)],
                [tensor("y", [16], out_ty)],
                version=18,
            )
            source = graph.SerializeToString(deterministic=True)
            if out_ty == T.BOOL:
                expected = np.array([_oracle_unary13(op, float(v), attrs) for v in vec], dtype=np.bool_)
            else:
                expected = np.array([_oracle_unary13(op, float(v), attrs) for v in vec], dtype=np.float64)
            for profile in d.PROFILES:
                for mode in ("mandatory", "selected"):
                    with self.subTest(group="unary13", op=op, profile=profile, mode=mode):
                        elf, manifest, _ = d.compile_program(ARGS, profile, mode, source)

                        def compare(_, actual, ref, _out_ty=out_ty, _maxulp=maxulp):
                            if _out_ty == T.BOOL:
                                np.testing.assert_array_equal(actual.astype(np.bool_), ref.astype(np.bool_))
                            else:
                                _assert_f64_close(actual, ref, _maxulp)

                        res = d.execute(profile, elf, manifest, {"x": vec}, {"y": expected}, comparator=compare)
                        self.assertGreater(res["cycles"], 0)

        # Check IsInf directional attributes on mini/selected.
        for det_neg, det_pos in ((0, 1), (1, 0)):
            attrs = {"detect_negative": det_neg, "detect_positive": det_pos}
            graph = model(
                [h.make_node("IsInf", ["x"], ["y"], **attrs)],
                [tensor("x", [16], T.DOUBLE)],
                [tensor("y", [16], T.BOOL)],
                version=18,
            )
            source = graph.SerializeToString(deterministic=True)
            expected = np.array([_oracle_unary13("IsInf", float(v), attrs) for v in exact_vec], dtype=np.bool_)
            with self.subTest(group="isinf_attrs", attrs=attrs):
                elf, manifest, _ = d.compile_program(ARGS, "mini", "selected", source)
                res = d.execute("mini", elf, manifest, {"x": exact_vec}, {"y": expected})
                self.assertGreater(res["cycles"], 0)

        # Additional DOUBLE scalar ops reachable through Scalar.cpp / DeviceMap.cpp.
        unit_open = np.array(
            [-0.95, -0.75, -0.5, -0.25, -0.0, 0.0, 0.25, 0.5, 0.75, 0.95, 1.0e-12, -1.0e-12, 0.1, -0.1, np.nan, 0.4],
            dtype=np.float64,
        )
        ge1 = np.array(
            [1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 10.0, 100.0, 1.0 + 1.0e-8, 0.5, -1.0, -np.inf, np.inf, np.nan, 16.0, 2.5],
            dtype=np.float64,
        )
        soft_pos = np.array(
            [0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.5, -2.5, 10.0, -10.0, 1000.0, -1000.0, 1.0e-9, -1.0e-9, np.nan, np.inf],
            dtype=np.float64,
        )
        prelu_slope = np.full(16, 0.25, dtype=np.float64)
        mean_other = np.linspace(-2.0, 3.5, 16, dtype=np.float64)
        extra_specs = [
            ("Reciprocal", [exact_vec], {}, 1, 21, ("mandatory", "selected")),
            ("Softsign", [general_vec], {}, 8, 21, ("mandatory", "selected")),
            ("Mean", [general_vec, mean_other], {}, 4, 21, ("mandatory", "selected")),
            ("Asin", [acos_vec], {}, 4, 21, ("mandatory", "selected")),
            ("Atan", [general_vec], {}, 4, 21, ("mandatory", "selected")),
            ("Sinh", [general_vec], {}, 8, 21, ("selected",)),
            ("Cosh", [general_vec], {}, 8, 21, ("selected",)),
            ("Asinh", [general_vec], {}, 8, 21, ("selected",)),
            ("Acosh", [ge1], {}, 8, 21, ("selected",)),
            ("Atanh", [unit_open], {}, 8, 21, ("selected",)),
            ("Softplus", [soft_pos], {}, 8, 21, ("mandatory", "selected")),
            ("Elu", [general_vec], {"alpha": 1.25}, 8, 21, ("selected",)),
            ("LeakyRelu", [general_vec], {"alpha": 0.2}, 4, 21, ("selected",)),
            ("Selu", [general_vec], {}, 8, 21, ("selected",)),
            ("Gelu", [general_vec], {}, 8, 21, ("mandatory", "selected")),
            ("Gelu", [general_vec], {"approximate": "tanh"}, 8, 21, ("mandatory", "selected")),
            ("HardSigmoid", [general_vec], {}, 8, 21, ("selected",)),
            ("HardSwish", [general_vec], {}, 8, 21, ("selected",)),
            ("Mish", [soft_pos], {}, 12, 21, ("selected",)),
            ("Shrink", [general_vec], {"lambd": 0.5, "bias": 0.125}, 4, 21, ("selected",)),
            ("ThresholdedRelu", [general_vec], {"alpha": 0.5}, 0, 21, ("selected",)),
            ("PRelu", [general_vec, prelu_slope], {}, 4, 21, ("selected",)),
        ]
        for op, args_vecs, attrs, maxulp, opset, modes in extra_specs:
            in_ports = [tensor(f"x{i}", [16], T.DOUBLE) for i in range(len(args_vecs))]
            graph = model(
                [h.make_node(op, [p.name for p in in_ports], ["y"], **attrs)],
                in_ports,
                [tensor("y", [16], T.DOUBLE)],
                version=opset,
            )
            source = graph.SerializeToString(deterministic=True)
            feeds = {p.name: v for p, v in zip(in_ports, args_vecs, strict=True)}
            if op == "Gelu":
                approx = attrs.get("approximate", "none")
                ref_y = np.array([_oracle_gelu_f64(float(v), approx) for v in args_vecs[0]], dtype=np.float64)
            else:
                ref_y = np.asarray(ReferenceEvaluator(graph).run(None, feeds)[0], dtype=np.float64)
            for mode in modes:
                with self.subTest(group="extra_f64", op=op, attrs=attrs, mode=mode):
                    elf, manifest, _ = d.compile_program(ARGS, "mini", mode, source)

                    def compare_extra(_, actual, expected, _maxulp=maxulp):
                        actual = np.asarray(actual, dtype=np.float64)
                        expected = np.asarray(expected, dtype=np.float64)
                        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
                        inf = np.isinf(expected)
                        if np.any(inf):
                            np.testing.assert_array_equal(actual[inf], expected[inf])
                        zeros = expected == 0.0
                        if np.any(zeros):
                            np.testing.assert_array_equal(actual[zeros], expected[zeros])
                        regular = np.isfinite(expected) & (expected != 0.0)
                        if np.any(regular):
                            np.testing.assert_array_max_ulp(actual[regular], expected[regular], maxulp=_maxulp)

                    res = d.execute("mini", elf, manifest, feeds, {"y": ref_y}, comparator=compare_extra)
                    self.assertGreater(res["cycles"], 0)

        # Official ONNX Celu schemas constrain T to tensor(float) only.
        celu_f64 = model(
            [h.make_node("Celu", ["x0"], ["y"], alpha=1.5)],
            [tensor("x0", [16], T.DOUBLE)],
            [tensor("y", [16], T.DOUBLE)],
            version=21,
        ).SerializeToString(deterministic=True)
        with self.subTest(group="celu_schema_rejects_f64"):
            with self.assertRaises(AssertionError) as ctx:
                d.compile_program(ARGS, "mini", "selected", celu_f64)
            self.assertIn("ShapeInferenceError", str(ctx.exception))
            self.assertIn("Celu", str(ctx.exception))

        celu_x = general_vec.astype(np.float32)
        celu_graph = model(
            [h.make_node("Celu", ["x0"], ["y"], alpha=1.5)],
            [tensor("x0", [16], T.FLOAT)],
            [tensor("y", [16], T.FLOAT)],
            version=21,
        )
        celu_src = celu_graph.SerializeToString(deterministic=True)
        celu_ref = np.asarray(ReferenceEvaluator(celu_graph).run(None, {"x0": celu_x})[0], dtype=np.float32)
        for mode in ("mandatory", "selected"):
            with self.subTest(group="celu_f32", mode=mode):
                elf, manifest, _ = d.compile_program(ARGS, "mini", mode, celu_src)

                def compare_celu(_, actual, expected):
                    actual = np.asarray(actual, dtype=np.float32)
                    expected = np.asarray(expected, dtype=np.float32)
                    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
                    inf = np.isinf(expected)
                    if np.any(inf):
                        np.testing.assert_array_equal(actual[inf], expected[inf])
                    zeros = expected == 0.0
                    if np.any(zeros):
                        np.testing.assert_array_equal(actual[zeros], expected[zeros])
                    regular = np.isfinite(expected) & (expected != 0.0)
                    if np.any(regular):
                        np.testing.assert_array_max_ulp(actual[regular], expected[regular], maxulp=8)

                res = d.execute("mini", elf, manifest, {"x0": celu_x}, {"y": celu_ref}, comparator=compare_celu)
                self.assertGreater(res["cycles"], 0)

    def test_02_upstream_rejects_unrelated_full_and_mandatory_passes_flag(self):
        # Subtest A: `"audit queue full"` negative control on 100,000-element Identity.
        x = np.arange(100000, dtype=np.float32)
        graph = model(
            [h.make_node("Identity", ["x"], ["y"])],
            [tensor("x", [100000], T.FLOAT)],
            [tensor("y", [100000], T.FLOAT)],
            version=18,
        )
        dummy_args = argparse.Namespace(
            driver=ARGS.driver, opt=ARGS.opt, sched=ARGS.sched, status=None, runtime_axes=False
        )
        with (
            patch.object(compiler_device_upstream, "args", dummy_args, create=True),
            patch.object(compiler_device_upstream.d, "compile_program", side_effect=AssertionError("audit queue full")),
        ):
            rows = compiler_device_upstream.check(("ctrl/id100k", "numeric", graph, ([x], [x])))
        self.assertEqual(len(rows), d.VARIANTS_PER_CASE)
        for row in rows:
            self.assertIn("failure", row)
            self.assertIn("audit queue full", row["failure"])
            self.assertNotIn("physical_impossibility", row)
            self.assertEqual(row["observed"], {})

        # Subtest B: compiler_device_execution passes mandatory-only=true iff mode == "mandatory",
        # and mandatory route executes compiler_device_paging.paging_case() on mini.
        seen_opt_flags = {}
        orig_invoke = d.invoke

        def spy_invoke(tool, flags, data):
            if Path(tool) == ARGS.opt and "--tsp-schedule" in " ".join(flags):
                seen_opt_flags[current_mode] = list(flags)
            return orig_invoke(tool, flags, data)

        small_g = model(
            [h.make_node("Add", ["a", "b"], ["c"])],
            [tensor("a", [4], T.FLOAT), tensor("b", [4], T.FLOAT)],
            [tensor("c", [4], T.FLOAT)],
            version=18,
        )
        small_src = small_g.SerializeToString(deterministic=True)
        with patch.object(d, "invoke", side_effect=spy_invoke):
            for current_mode in ("mandatory", "selected"):
                d.compile_program(ARGS, "mini", current_mode, small_src)

        mand_sched = [f for f in seen_opt_flags["mandatory"] if f.startswith("--tsp-schedule")]
        sel_sched = [f for f in seen_opt_flags["selected"] if f.startswith("--tsp-schedule")]
        self.assertEqual(len(mand_sched), 1)
        self.assertEqual(len(sel_sched), 1)
        self.assertIn("mandatory-only=true", mand_sched[0])
        self.assertNotIn("mandatory-only=true", sel_sched[0])

        _, p_graph, p_shapes = compiler_device_paging.paging_case()
        elf, manifest, _ = d.compile_program(ARGS, "mini", "mandatory", p_graph.SerializeToString(deterministic=True), p_shapes)
        px = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
        pref = {"y": ReferenceEvaluator(p_graph).run(None, {"x": px})[0]}
        pres = d.execute("mini", elf, manifest, {"x": px}, pref, 0, {"success": 0, "invalid_shape": 2})
        self.assertGreater(pres["cycles"], 0)
        self.assertGreater(manifest["text_blocks"], 0)

    def test_03_scheduler_streams_lt_32_profile(self):
        # Subtest A: streams=8 with matvec (LW needs 16 streams -> must never emit streams >= 8).
        mach8 = _load_machine("mini")
        mach8["profile"] = "test_str8"
        mach8["streams"] = 8
        mlir8 = """module {
  tsp_tile.resident @w : tensor<8x16xf16> role "weight" arg 0
  func.func @tile(%x: vector<16xf16>) -> vector<16xf32> {
    %m = tsp_tile.matvec @w[0 len 8, 0 len 16], %x : vector<16xf16> -> vector<16xf32>
    return %m : vector<16xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "test_str8.json"
            opath = Path(tmp) / "out.ots"
            mpath.write_text(json.dumps(mach8))
            res8 = _run_sched(mlir8, mpath, ["-o", str(opath), "--unpaged"], timeout=15)
            self.assertGreaterEqual(res8.returncode, 0, res8.stderr)
            if res8.returncode == 0:
                streams8 = [int(s) for s in re.findall(r"[EW]:(\d+)", opath.read_text())]
                self.assertTrue(streams8)
                self.assertLess(max(streams8), 8, f"emitted stream >= 8 on 8-stream profile: {max(streams8)}")

        # Subtest B: streams=4 with 2-operand arith.addf on West -> must not emit streams >= 4.
        mach4 = _load_machine("mini")
        mach4["profile"] = "test_str4"
        mach4["streams"] = 4
        mlir4 = """module {
  func.func @tile(%a0: vector<16xf32>, %e0: vector<16xf32>, %a1: vector<16xf32>) -> vector<16xf32> {
    %c = arith.addf %a0, %a1 : vector<16xf32>
    return %c : vector<16xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "test_str4.json"
            opath = Path(tmp) / "out.ots"
            mpath.write_text(json.dumps(mach4))
            res4 = _run_sched(mlir4, mpath, ["-o", str(opath), "--unpaged"], timeout=15)
            self.assertGreaterEqual(res4.returncode, 0, res4.stderr)
            if res4.returncode == 0:
                streams4 = [int(s) for s in re.findall(r"[EW]:(\d+)", opath.read_text())]
                self.assertTrue(streams4)
                self.assertLess(max(streams4), 4, f"emitted stream >= 4 on 4-stream profile: {max(streams4)}")

        # Subtest C: streams=16 with 2 matvecs + VXM addf must succeed with all streams < 16.
        mach16 = _load_machine("mini")
        mach16["profile"] = "test_str16"
        mach16["streams"] = 16
        mlir16 = """module {
  tsp_tile.resident @w0 : tensor<8x16xf16> role "weight" arg 0
  tsp_tile.resident @w1 : tensor<8x16xf16> role "weight" arg 1
  func.func @tile(%x: vector<16xf16>, %y: vector<16xf16>) -> vector<16xf32> {
    %m0 = tsp_tile.matvec @w0[0 len 8, 0 len 16], %x : vector<16xf16> -> vector<16xf32>
    %m1 = tsp_tile.matvec @w1[0 len 8, 0 len 16], %y : vector<16xf16> -> vector<16xf32>
    %s = arith.addf %m0, %m1 : vector<16xf32>
    return %s : vector<16xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "test_str16.json"
            opath = Path(tmp) / "out.ots"
            mpath.write_text(json.dumps(mach16))
            res16 = _run_sched(mlir16, mpath, ["-o", str(opath), "--unpaged"], timeout=15)
            self.assertEqual(res16.returncode, 0, res16.stderr)
            streams16 = [int(s) for s in re.findall(r"[EW]:(\d+)", opath.read_text())]
            self.assertTrue(streams16)
            self.assertLess(max(streams16), 16, f"emitted stream >= 16 on 16-stream profile: {max(streams16)}")

    def test_04_gather_matvec_floor16_no_crash_or_hang(self):
        mach16 = _load_machine("mini")
        mach16["profile"] = "test_sl16"
        mach16["slices_per_hemisphere"] = 16
        mlir16 = """module {
  tsp_tile.resident @w : tensor<6x4xf16> role "weight" arg 0
  func.func @tile(%expert: i32, %x: vector<16xf16>) -> vector<16xf32> {
    %y = tsp_tile.gather_matvec @w[%expert * 3 + 0 len 3, 0 len 4], %x : vector<16xf16> -> vector<16xf32>
    return %y : vector<16xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "test_sl16.json"
            opath = Path(tmp) / "out.ots"
            mpath.write_text(json.dumps(mach16))
            res = _run_sched(mlir16, mpath, ["-o", str(opath), "--unpaged"], timeout=10)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("gather ", opath.read_text())

    def test_05_gather_matvec_reuse_group2_no_hang(self):
        lines = ["module {"] + [
            f'  tsp_tile.resident @w{i} : tensor<6x4xf16> role "weight" arg {i}' for i in range(5)
        ]
        lines.append("  func.func @tile(%expert: i32, %x: vector<16xf16>) -> vector<16xf32> {")
        for i in range(5):
            lines.append(
                f"    %y{i} = tsp_tile.gather_matvec @w{i}[%expert * 3 + 0 len 3, 0 len 4], %x : vector<16xf16> -> vector<16xf32>"
            )
        acc = "%y0"
        for i in range(1, 5):
            lines.append(f"    %s{i} = arith.addf {acc}, %y{i} : vector<16xf32>")
            acc = f"%s{i}"
        lines.append(f"    return {acc} : vector<16xf32>")
        lines.append("  }")
        lines.append("}")
        mlir_g2 = "\n".join(lines) + "\n"
        for extra in (["--chain"], ["--weight-banks=2"], ["--chain", "--weight-banks=2"]):
            with self.subTest(flags=extra), tempfile.TemporaryDirectory() as tmp:
                opath = Path(tmp) / "out.ots"
                res = _run_sched(mlir_g2, "mini", [*extra, "-o", str(opath), "--unpaged"], timeout=6)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("gather ", opath.read_text())

    def test_06_pager_absent_slices_non_mult4(self):
        asm_bin = os.environ["OTS_ASM"]
        lines = [
            "module {",
            "  func.func @tile(%x: vector<16xf32>, %y: vector<16xf32>) -> vector<16xf32> {",
            "    %v0 = arith.addf %x, %y : vector<16xf32>",
        ]
        for i in range(1, 220):
            lines.append(f"    %v{i} = arith.addf %v{i - 1}, %v{i - 1} : vector<16xf32>")
        lines.append("    return %v219 : vector<16xf32>")
        lines.append("  }")
        lines.append("}")
        mlir = "\n".join(lines) + "\n"
        mach18 = _load_machine("mini")
        mach18["profile"] = "test_sl18"
        mach18["slices_per_hemisphere"] = 18
        mach18["iq_units"] = 24
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "test_sl18.json"
            opath = Path(tmp) / "out.ots"
            manpath = Path(tmp) / "man.json"
            mpath.write_text(json.dumps(mach18))
            res = _run_sched(
                mlir,
                mpath,
                ["--chain", "-o", str(opath), "--ots-asm", asm_bin, "--manifest", str(manpath)],
                timeout=20,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            ots = opath.read_text()
            man = json.loads(manpath.read_text())
            self.assertGreater(man["text_blocks"], 0)
            mem_slices = [int(s) for s in re.findall(r"^\s+MEM\[(\d+)\]:", ots, re.M)]
            self.assertTrue(mem_slices)
            for s in mem_slices:
                self.assertLess(s % 44, 18, f"used absent MEM slice {s} in assembly")
            for tw in man["text_words"]:
                self.assertLess(tw["slice"] % 44, 18, f"used absent MEM slice {tw['slice']} in text_words")

    def test_07_pager_fetch_block_bounds(self):
        asm_bin = os.environ["OTS_ASM"]

        def make_vxm_chain(count):
            lines = [
                "module {",
                "  func.func @tile(%x: vector<16xf32>, %y: vector<16xf32>) -> vector<16xf32> {",
                "    %v0 = arith.addf %x, %y : vector<16xf32>",
            ]
            for i in range(1, count):
                lines.append(f"    %v{i} = arith.addf %v{i - 1}, %v{i - 1} : vector<16xf32>")
            lines.append(f"    return %v{count - 1} : vector<16xf32>")
            lines.append("  }")
            lines.append("}")
            return "\n".join(lines) + "\n"

        # Subtest A: oversized fetch_block (4 * 16 = 64 > 2 * VL = 32) rejected cleanly.
        mach_big_fb = _load_machine("mini")
        mach_big_fb["profile"] = "test_fb_big"
        mach_big_fb["fetch_block"] = 16
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "fb_big.json"
            opath = Path(tmp) / "out.ots"
            mpath.write_text(json.dumps(mach_big_fb))
            res = _run_sched(make_vxm_chain(4), mpath, ["-o", str(opath), "--unpaged"], timeout=15)
            self.assertGreater(res.returncode, 0, f"expected clean validation rejection, got rc={res.returncode}")

        # Subtest B: small fetch_block (4 * 2 = 8 < VL = 16) executes without OOB read or crash.
        mach_small_fb = _load_machine("mini")
        mach_small_fb["profile"] = "test_fb_small"
        mach_small_fb["fetch_block"] = 2
        mach_small_fb["iq_units"] = 16
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "fb_small.json"
            opath = Path(tmp) / "out.ots"
            manpath = Path(tmp) / "man.json"
            mpath.write_text(json.dumps(mach_small_fb))
            res = _run_sched(
                make_vxm_chain(64),
                mpath,
                ["--chain", "-o", str(opath), "--ots-asm", asm_bin, "--manifest", str(manpath)],
                timeout=20,
            )
            self.assertGreaterEqual(res.returncode, 0, f"crashed by signal {-res.returncode}: {res.stderr}")
            if res.returncode == 0:
                man = json.loads(manpath.read_text())
                for tw in man["text_words"]:
                    self.assertLessEqual(len(bytes.fromhex(tw["hex"])), 2 * 16)

    def test_08_abc_cap_no_hang(self):
        res = subprocess.run(
            [str(ARGS.frontier), "abc-cap", "plain", "early"],
            text=True,
            capture_output=True,
            timeout=5,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_09_reduce_bcast_large_vl_and_small_slices_no_sigfpe(self):
        # Subtest A: superlanes = 40 (VL = 640 > 32 * 16) in reduce_bcast must succeed cleanly.
        mach40 = _load_machine("test_sl32")
        mach40["profile"] = "test_sl40"
        mach40["superlanes"] = 40
        mach40["vlanes"] = 640
        mach40["fetch_block"] = 320
        mach40["mxm"]["rows"] = 640
        mach40["mxm"]["f16_rows"] = 320
        mlir40 = """module {
  func.func @tile(%a: vector<640xf32>) -> (vector<640xf32>, vector<640xf32>) {
    %r0 = tsp_tile.reduce_bcast "add" %a : vector<640xf32>
    %r1 = tsp_tile.reduce_bcast "max" %a : vector<640xf32>
    return %r0, %r1 : vector<640xf32>, vector<640xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "sl40.json"
            opath = Path(tmp) / "out.ots"
            mpath.write_text(json.dumps(mach40))
            res40 = _run_sched(mlir40, mpath, ["-o", str(opath), "--unpaged"], timeout=15)
            self.assertEqual(res40.returncode, 0, res40.stderr)

        # Subtest B: direct C++ loadMachine + Scheduler on test/mini_small (< 12 slices) must not SIGFPE.
        res_sm_cpp = subprocess.run(
            [str(ARGS.frontier), "small-slices", "plain", "early"],
            text=True,
            capture_output=True,
            timeout=5,
        )
        self.assertEqual(res_sm_cpp.returncode, 0, f"rc={res_sm_cpp.returncode} err={res_sm_cpp.stderr}")

        # Subtest C: tspc-sched rejects test/mini_small cleanly with supported-floor message.
        mlir_sm = """module {
  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
    %c = arith.addf %a, %b : vector<16xf32>
    return %c : vector<16xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            opath = Path(tmp) / "out.ots"
            res_sm = _run_sched(mlir_sm, "test/mini_small", ["-o", str(opath), "--unpaged"], timeout=15)
            self.assertGreater(res_sm.returncode, 0, res_sm.stderr)
            self.assertIn("below supported floor", res_sm.stderr)

    @staticmethod
    def _parse_link_cycles(text):
        cur = None
        sends, recvs = [], []
        for line in text.splitlines():
            m = re.match(r"^bundle @cycle=(\d+)", line)
            if m:
                cur = int(m.group(1))
            elif "C2C." in line:
                if ": send " in line:
                    sends.append(cur)
                elif ": receive " in line:
                    recvs.append(cur)
        return sends, recvs

    def test_10_c2c_send_skew(self):
        mlir_2chip = """module {
  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
    %t0 = arith.addf %a, %b {tsp_part.chip = 0 : i64} : vector<16xf32>
    %t1 = arith.mulf %t0, %a {tsp_part.chip = 1 : i64} : vector<16xf32>
    return %t1 : vector<16xf32>
  }
}
"""
        mach_skew = _load_machine("mini")
        mach_skew["profile"] = "test_send_skew"
        mach_skew["timing"]["send"] = [1, 3]
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "skew.json"
            opath = Path(tmp) / "sys.ots"
            manpath = Path(tmp) / "man.json"
            mpath.write_text(json.dumps(mach_skew))
            res = _run_sched(
                mlir_2chip,
                mpath,
                ["--system", "-o", str(opath), "--unpaged", "--manifest", str(manpath)],
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            man = json.loads(manpath.read_text())
            sends, _ = self._parse_link_cycles(_chip_ots(man, 0))
            _, recvs = self._parse_link_cycles(_chip_ots(man, 1))
            self.assertTrue(sends and recvs)
            self.assertGreaterEqual(recvs[0] - sends[0], 3 + int(mach_skew["c2c"]["link_latency_max"]))

        limits = {
            "cycles_per_vector": 24,
            "link_latency_min": 209,
            "link_latency_max": 228,
            "rx_depth": 16,
            "send_skew": 3,
        }
        topo_no_lat = [((0, 0), (1, 0))]
        t_bad_skew = [
            "bundle @cycle=10 {\n  C2C.E.TX[0]: send 0x1, 0x0, E:0\n}\n",
            "bundle @cycle=238 {\n  C2C.W.RX[0]: receive 0x0, 0x0, W:0\n}\n",
        ]
        with self.assertRaises(CompilationError):
            _links.verify_links(t_bad_skew, topo_no_lat, limits)
        t_good_skew = [
            "bundle @cycle=10 {\n  C2C.E.TX[0]: send 0x1, 0x0, E:0\n}\n",
            "bundle @cycle=241 {\n  C2C.W.RX[0]: receive 0x0, 0x0, W:0\n}\n",
        ]
        _links.verify_links(t_good_skew, topo_no_lat, limits)

    def test_11_c2c_external_per_link_latency(self):
        mlir_2chip = """module {
  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
    %t0 = arith.addf %a, %b {tsp_part.chip = 0 : i64} : vector<16xf32>
    %t1 = arith.mulf %t0, %a {tsp_part.chip = 1 : i64} : vector<16xf32>
    return %t1 : vector<16xf32>
  }
}
"""
        topo500 = {"chips": 2, "links": [{"a": [0, 0], "b": [1, 0], "latency": 500}]}
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "topo500.json"
            opath = Path(tmp) / "sys.ots"
            manpath = Path(tmp) / "man.json"
            tpath.write_text(json.dumps(topo500))
            res = _run_sched(
                mlir_2chip,
                "mini",
                ["--system", f"--topology={tpath}", "-o", str(opath), "--unpaged", "--manifest", str(manpath)],
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            man = json.loads(manpath.read_text())
            sends, _ = self._parse_link_cycles(_chip_ots(man, 0))
            _, recvs = self._parse_link_cycles(_chip_ots(man, 1))
            self.assertTrue(sends and recvs)
            self.assertGreaterEqual(recvs[0] - sends[0], 500)

        limits = {
            "cycles_per_vector": 24,
            "link_latency_min": 209,
            "link_latency_max": 228,
            "rx_depth": 16,
            "send_skew": 3,
        }
        topo_with_lat = [((0, 0), (1, 0), 500)]
        t_bad = [
            "bundle @cycle=10 {\n  C2C.E.TX[0]: send 0x1, 0x0, E:0\n}\n",
            "bundle @cycle=260 {\n  C2C.W.RX[0]: receive 0x0, 0x0, W:0\n}\n",
        ]
        with self.assertRaises(CompilationError):
            _links.verify_links(t_bad, topo_with_lat, limits)
        t_good_lat = [
            "bundle @cycle=10 {\n  C2C.E.TX[0]: send 0x1, 0x0, E:0\n}\n",
            "bundle @cycle=513 {\n  C2C.W.RX[0]: receive 0x0, 0x0, W:0\n}\n",
        ]
        _links.verify_links(t_good_lat, topo_with_lat, limits)

    def test_12_parallel_segment_state_coherence(self):
        seg_lines = [
            "module {",
            "  func.func @tile(%s: vector<16xf32>, %x: vector<16xf32>) -> (vector<16xf32>, vector<16xf32>) {",
            '    %a0 = arith.addf %s, %x {tsp_part.chip = 0 : i64} : vector<16xf32>',
        ]
        for i in range(1, 35):
            seg_lines.append(f"    %a{i} = arith.addf %a{i - 1}, %x {{tsp_part.chip = 0 : i64}} : vector<16xf32>")
        seg_lines.append("    %b0 = arith.addf %s, %x {tsp_part.chip = 1 : i64} : vector<16xf32>")
        for i in range(1, 35):
            seg_lines.append(f"    %b{i} = arith.addf %b{i - 1}, %x {{tsp_part.chip = 1 : i64}} : vector<16xf32>")
        seg_lines.append("    tsp_tile.commit %s, %a34 {tsp_part.chip = 0 : i64} : vector<16xf32>, vector<16xf32>")
        seg_lines.append("    return %a34, %b34 : vector<16xf32>, vector<16xf32>")
        seg_lines.append("  }")
        seg_lines.append("}")
        mlir_seg = "\n".join(seg_lines) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            opath = Path(tmp) / "seg.ots"
            manpath = Path(tmp) / "seg.json"
            res = _run_sched(
                mlir_seg,
                "mini",
                ["--system", "-o", str(opath), "--unpaged", "--manifest", str(manpath)],
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            man = json.loads(manpath.read_text())
            self.assertGreaterEqual(man["transfers"], 1, "expected C2C transfer of committed state %s to chip 1")
            self.assertIn(": send ", _chip_ots(man, 0))
            self.assertIn(": receive ", _chip_ots(man, 1))
            chip1_arg0 = [a for a in man["chip"][1]["args"] if a["index"] == 0]
            self.assertFalse(chip1_arg0, f"chip 1 must not allocate duplicate argHome for %s: {chip1_arg0}")

    def test_13_balanced_budget_scale_retry(self):
        b1_lines = [
            "module {",
            "  func.func @tile(%x: vector<16xf32>, %y: vector<16xf32>) -> vector<16xf32> {",
        ]
        n_live = 1620
        for j in range(n_live):
            b1_lines.append(f"    %l{j} = arith.addf %x, %y : vector<16xf32>")
        acc = "%l0"
        for j in range(1, n_live):
            b1_lines.append(f"    %c{j} = arith.addf {acc}, %l{j} : vector<16xf32>")
            acc = f"%c{j}"
        b1_lines.append(f"    return {acc} : vector<16xf32>")
        b1_lines.append("  }")
        b1_lines.append("}")
        mlir_b1 = "\n".join(b1_lines) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            opath = Path(tmp) / "bal.ots"
            manpath = Path(tmp) / "bal.json"
            res_bal = _run_sched(
                mlir_b1,
                "mini",
                ["--system", "--pipeline-stages=2", "--place-mode=balanced", "-o", str(opath), "--unpaged", "--manifest", str(manpath)],
                timeout=30,
            )
            self.assertEqual(res_bal.returncode, 0, res_bal.stderr)

    def test_14_search_window_zero_unrestricted(self):
        sw_lines = [
            "module {",
            "  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> (vector<16xf32>, vector<16xf32>) {",
        ]
        for k in range(16):
            sw_lines.append(f"    %hold{k} = math.exp %a {{tsp_part.chip = 0 : i64}} : vector<16xf32>")
        prev = "%a"
        for i in range(260):
            sw_lines.append(f"    %ch{i} = arith.addf {prev}, %b {{tsp_part.chip = 0 : i64}} : vector<16xf32>")
            prev = f"%ch{i}"
        sw_lines.append("    %early = arith.mulf %a, %b {tsp_part.chip = 0 : i64} : vector<16xf32>")
        red = prev
        for k in range(16):
            sw_lines.append(f"    %mix{k} = arith.addf {red}, %hold{k} {{tsp_part.chip = 0 : i64}} : vector<16xf32>")
            red = f"%mix{k}"
        sw_lines.append(f"    return {red}, %early : vector<16xf32>, vector<16xf32>")
        sw_lines.append("  }")
        sw_lines.append("}")
        mlir_sw = "\n".join(sw_lines) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            man0 = Path(tmp) / "m0.json"
            out0 = Path(tmp) / "o0.ots"
            res0 = _run_sched(
                mlir_sw,
                "mini",
                ["--system", "--max-chips=1", "--search-window=0", "-o", str(out0), "--unpaged", "--manifest", str(man0)],
                timeout=20,
            )
            self.assertEqual(res0.returncode, 0, res0.stderr)
            asm0 = _chip_ots(json.loads(man0.read_text()), 0)
            mul_cycles = []
            cur = None
            for line in asm0.splitlines():
                m = re.match(r"^bundle @cycle=(\d+)", line)
                if m:
                    cur = int(m.group(1))
                elif "mul.f32" in line:
                    mul_cycles.append(cur)
            self.assertEqual(len(mul_cycles), 1, mul_cycles)
            self.assertLess(
                mul_cycles[0],
                200,
                f"expected --search-window=0 to backfill independent mul.f32 early, got cycle {mul_cycles[0]}",
            )

    def test_15_machine_dynamic_queue_id_above_143(self):
        mach_q = _load_machine("mini")
        mach_q["profile"] = "test_q145"
        mach_q["queues"].append([144, "VXM[16]", 21, 21, 21, 21])
        mlir_q = """module {
  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
    %s = arith.addf %a, %b : vector<16xf32>
    %p = arith.mulf %s, %b : vector<16xf32>
    return %p : vector<16xf32>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "test_q145.json"
            opath = Path(tmp) / "out.ots"
            mpath.write_text(json.dumps(mach_q))
            res = _run_sched(mlir_q, mpath, ["-o", str(opath), "--unpaged"], timeout=15)
            self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
