"""Tests for unifying public tspc.pipeline APIs onto the native IR-0..IR-4 pipeline."""

import base64
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import ValueInfoProto, checker, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.compilation import file_digest
from tspc.contracts import CompilationError, build_seal, canonical, decode, digest
from tspc.contracts import DeploymentConfig as Config
from tspc.deployment import AdmissionError, ISSDriver, admit, load
from tspc.evaluation import evaluate, observe
from tspc.faults import DeviceFault
from tspc import pipeline
from tspc.pipeline import compile_fx, compile_onnx, compile_stablehlo
from tspc.semantic import import_program

import compiler_device_upcontainers as upcontainers
from compiler_upstream_execution import inventory, numerical, pack
from test_pipeline import N, chain, diamond, model, v


def _to_python_value(val):
    if val is None:
        return None
    if isinstance(val, onnx.TensorProto):
        return nh.to_array(val)
    if isinstance(val, list):
        return [_to_python_value(item) for item in val]
    return np.asarray(val)


def _record_subprocesses(recorder):
    orig_run = subprocess.run

    def wrapped(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", ())
        if isinstance(cmd, (list, tuple)) and cmd:
            recorder.append([os.fspath(x) for x in cmd])
        return orig_run(*args, **kwargs)

    return patch.object(subprocess, "run", side_effect=wrapped)


def _has_opt_flag(argv, flag):
    return any(tok == flag or tok.startswith(flag + "=") for tok in argv)


def _assert_native_provenance(testcase, record):
    prov = record.get("provenance")
    testcase.assertIsInstance(prov, dict, f"missing provenance: {record.keys()}")
    testcase.assertEqual(prov.get("pipeline"), "native-ir0-ir4", f"non-native pipeline provenance: {prov}")
    ir_sha = prov.get("ir_sha256")
    testcase.assertIsInstance(ir_sha, str)
    testcase.assertEqual(len(ir_sha), 64)
    testcase.assertTrue(all(ch in "0123456789abcdef" for ch in ir_sha), ir_sha)
    expected_tools = {
        file_digest(os.environ[env_key])
        for env_key in ("TSPC_IMPORT", "TSPC_OPT", "TSPC_SCHED", "OTS_ASM")
    }
    testcase.assertTrue(
        expected_tools <= set(prov.get("tools", ())),
        f"missing native tool digests in provenance: {prov.get('tools')}",
    )
    abi = record.get("vector_abi")
    testcase.assertIsInstance(abi, dict, "missing vector_abi in native deployment record")
    testcase.assertIn("input_types", abi)
    testcase.assertIn("output_types", abi)


def _assert_all_native_tools_invoked(testcase, calls):
    basenames = {Path(argv[0]).name for argv in calls if argv}
    testcase.assertTrue(
        {"tspc-import", "tspc-opt", "tspc-sched", "ots-asm"} <= basenames,
        f"expected all native tools to be invoked, saw {sorted(basenames)}",
    )
    required_opt_flags = (
        "--tsp-semantics",
        "--tsp-structure",
        "--tsp-distribute",
        "--tsp-tile",
        "--tsp-schedule",
    )
    opt_calls = [argv for argv in calls if argv and Path(argv[0]).name == "tspc-opt"]
    testcase.assertTrue(
        any(all(_has_opt_flag(argv, flag) for flag in required_opt_flags) for argv in opt_calls),
        f"no tspc-opt invocation executed checked IR-0..IR-4 pipeline: {opt_calls}",
    )


def _refined_output_ports(graph):
    ops = [n.op_type for n in graph.graph.node]
    out_ports = list(graph.graph.output)
    if ops == ["OptionalGetElement"] and out_ports and graph.graph.input:
        in_tp = graph.graph.input[0].type
        refined = ValueInfoProto()
        refined.name = out_ports[0].name
        refined.type.CopyFrom(in_tp.optional_type.elem_type if in_tp.HasField("optional_type") else in_tp)
        out_ports[0] = refined
    return out_ports


class PipelineNativeUnificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [k for k in ("TSPC_OPT", "TSPC_IMPORT") if not os.getenv(k)]
        if missing:
            raise AssertionError(f"missing required native OpenTSP tool environment variables: {missing}")

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)

    def test_01_appendix16_runtime_topk_and_nonzero_public_file_and_proto(self):
        # Runtime TopK and NonZero with unbound output shapes.
        vt = h.make_tensor_value_info
        topk_graph = h.make_model(
            h.make_graph(
                [N("TopK", ["x", "k"], ["y", "i"])],
                "TopK",
                [vt("x", T.FLOAT, [4]), vt("k", T.INT64, [1])],
                [vt("y", T.FLOAT, [None]), vt("i", T.INT64, [None])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        checker.check_model(topk_graph, full_check=True)

        nonzero_graph = h.make_model(
            h.make_graph(
                [N("NonZero", ["x"], ["i"])],
                "NonZero",
                [vt("x", T.FLOAT, [4])],
                [vt("i", T.INT64, [1, None])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        checker.check_model(nonzero_graph, full_check=True)

        cases = [
            (
                "TopK",
                topk_graph,
                [
                    {"x": np.array([2, 0, 4, 1], np.float32), "k": np.array([2], np.int64)},
                    {"x": np.array([-3, 5, 1, 5], np.float32), "k": np.array([3], np.int64)},
                ],
                {"x": np.array([2, 0, 4, 1], np.float32), "k": np.array([5], np.int64)},
            ),
            (
                "NonZero",
                nonzero_graph,
                [
                    {"x": np.array([2, 0, 4, 1], np.float32)},
                    {"x": np.array([0, 7, 0, 0], np.float32)},
                    {"x": np.array([0, 0, 0, 0], np.float32)},
                ],
                None,
            ),
        ]

        for name, graph, valid_feeds, fault_feed in cases:
            onnx_path = self.root / f"{name}.onnx"
            onnx.save(graph, onnx_path)
            out_names = [o.name for o in graph.graph.output]

            # Dummy-tools control: rejection must happen in native compilation, not import.
            for route in ("static", "auto"):
                with self.subTest(case=name, dummy_tools=route):
                    with self.assertRaises(CompilationError) as err:
                        compile_onnx(
                            onnx_path,
                            config=Config(route=route),
                            tools=("unused-opt", "unused-sched", "unused-asm"),
                            work_dir=self.root / f"dummy_{name}_{route}",
                        )
                    self.assertEqual(err.exception.phase, "native", str(err.exception))
                    self.assertEqual(err.exception.verdict, "PlanningUnresolved", str(err.exception))

            combos = [
                ("path", onnx_path, "mini", "static"),
                ("path", onnx_path, "mini", "auto"),
                ("path", onnx_path, "ref", "static"),
                ("proto", graph, "mini", "static"),
                ("proto", graph, "mini", "auto"),
            ]
            for src_kind, src, profile, route in combos:
                with self.subTest(case=name, src_kind=src_kind, profile=profile, route=route):
                    dep = compile_onnx(
                        src,
                        work_dir=self.root / f"{name}_{src_kind}_{profile}_{route}",
                        config=Config(profile=profile, route=route),
                    )
                    _assert_native_provenance(self, decode(dep.path.read_bytes()))
                    adm = admit(
                        dep.path,
                        expected_identity=dep.identity,
                        expected_source=dep.source,
                        expected_plan=dep.plan,
                        driver=ISSDriver(profile, 1),
                    )
                    self.assertEqual(adm.identity, dep.identity)
                    with load(dep) as handle:
                        for feed in valid_feeds:
                            res = handle.invoke(feed)
                            self.assertGreater(res.cycles, 0)
                            self.assertEqual(res.cycles, dep.cycles)
                            ref_vals = ReferenceEvaluator(graph).run(None, feed)
                            for out_name, ref_arr in zip(out_names, ref_vals, strict=True):
                                got = res.outputs[out_name]
                                exp = np.asarray(ref_arr)
                                self.assertEqual(got.dtype, exp.dtype)
                                self.assertEqual(got.shape, exp.shape)
                                np.testing.assert_array_equal(got, exp, strict=True)
                    if fault_feed is not None:
                        with load(dep) as fault_handle:
                            with self.assertRaises((DeviceFault, ValueError)):
                                fault_handle.invoke(fault_feed)

    def test_02_public_pipeline_actually_executes_native_ir0_ir4_no_python_bypass(self):
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        configs = [
            (
                "diamond_4r_static",
                diamond(),
                dict(a=x, b=x - 5),
                Config(profile="mini", ranks=4, binding=(2, 0, 3, 1), owners=(0, 1, 2, 3, 0), route="static"),
            ),
            (
                "chain2_1r_static",
                chain(2),
                dict(x0=x, delta=x + 1),
                Config(profile="mini", route="static"),
            ),
            (
                "chain2_1r_auto",
                chain(2),
                dict(x0=x, delta=x + 1),
                Config(profile="mini", route="auto"),
            ),
        ]

        for label, graph, feeds, cfg in configs:
            with self.subTest(label=label):
                calls = []
                with (
                    patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
                    patch(
                        "tspc.semantic.import_program",
                        side_effect=AssertionError("legacy Python importer must not be used"),
                    ),
                    _record_subprocesses(calls),
                ):
                    dep = compile_onnx(graph, work_dir=self.root / label, config=cfg)

                _assert_all_native_tools_invoked(self, calls)
                record = decode(dep.path.read_bytes())
                _assert_native_provenance(self, record)

                e2 = evaluate(dep)
                self.assertEqual(e2["level"], "E2")
                e3 = observe(dep, feeds, scenario="native_check")
                self.assertEqual(e3["level"], "E3")

                expected = ReferenceEvaluator(graph).run(None, feeds)
                with load(dep) as handle:
                    result = handle.invoke(feeds)
                    self.assertGreater(result.cycles, 0)
                    self.assertEqual(result.cycles, dep.cycles)
                    self.assertEqual(len(result.per_chip), cfg.ranks)
                    if cfg.ranks > 1:
                        self.assertGreater(len(result.receives), 0)
                    for spec, ref_arr in zip(graph.graph.output, expected, strict=True):
                        np.testing.assert_allclose(
                            result.outputs[spec.name], np.asarray(ref_arr), atol=2e-5, rtol=2e-5, strict=True
                        )

        with self.assertRaises(CompilationError) as err:
            compile_onnx(
                chain(2),
                work_dir=self.root / "bad_opt_tool",
                config=Config(profile="mini", route="static"),
                tools=("unused-opt", os.environ["TSPC_SCHED"], os.environ["OTS_ASM"]),
            )
        self.assertEqual(err.exception.phase, "native", str(err.exception))

    def test_03_appendix17_all_98_failing_non_image_upstream_onnx_public_api(self):
        # All 98 non-ImageDecoder numeric upstream ONNX cases rejected by legacy importer.
        failing = []
        for name, kind, graph, dataset in inventory():
            if kind != "numeric":
                continue
            if graph.graph.node[0].op_type == "ImageDecoder":
                continue
            try:
                import_program(graph)
            except Exception:
                failing.append((name, graph, dataset))

        self.assertEqual(len(failing), 98, f"expected 98 legacy failing cases, got {len(failing)}")

        def run_case(item):
            name, graph, (xs, ys) = item
            with tempfile.TemporaryDirectory(dir=self.root) as td:
                tdir = Path(td)
                onnx_path = tdir / "g.onnx"
                onnx.save(graph, onnx_path)

                dep = compile_onnx(
                    onnx_path,
                    work_dir=tdir / "default",
                    config=Config(profile="mini", route="auto"),
                )
                rec = decode(dep.path.read_bytes())
                _assert_native_provenance(self, rec)

                spec = upcontainers.derive_case(name, graph, xs, ys)
                need_seq = spec["seq_cap"] is not None and spec["seq_cap"] > 4
                need_elem = spec["elem_cap"] is not None and spec["elem_cap"] > 16
                if need_seq or need_elem:
                    exec_dep = compile_onnx(
                        onnx_path,
                        work_dir=tdir / "exec",
                        config=Config(profile="mini", route="auto"),
                        sequence_capacity=spec["seq_cap"],
                        element_capacity=spec["elem_cap"],
                    )
                else:
                    exec_dep = dep

                feeds = {
                    port.name: _to_python_value(val)
                    for port, val in zip(graph.graph.input, xs, strict=True)
                }
                with load(exec_dep) as handle:
                    res = handle.invoke(feeds)
                    self.assertGreater(res.cycles, 0, name)
                    self.assertEqual(res.cycles, exec_dep.cycles, name)

                out_ports = _refined_output_ports(graph)
                self.assertEqual(set(res.outputs), {p.name for p in out_ports}, name)
                for port, exp_raw in zip(out_ports, ys, strict=True):
                    exp_packed = pack(port.type, exp_raw)
                    got_packed = pack(port.type, res.outputs[port.name])
                    self.assertTrue(
                        numerical(exp_packed, got_packed, spec["exact"]),
                        f"{name} output {port.name} mismatch: expected {exp_packed}, got {got_packed}",
                    )
            return name

        with ThreadPoolExecutor(max_workers=4) as pool:
            completed = list(pool.map(run_case, failing))
        self.assertEqual(len(completed), 98)

    def test_04_stablehlo_and_fx_public_api_native_unification(self):
        # a) Plain StableHLO dot_general + broadcast + add (unsupported by legacy hlo_adapter).
        hlo_dot = """module {
  func.func public @main(%x: tensor<2x3xf32>, %w: tensor<3x4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {
    %dot = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %b2 = stablehlo.broadcast_in_dim %b, dims = [1] : (tensor<4xf32>) -> tensor<2x4xf32>
    %out = stablehlo.add %dot, %b2 : tensor<2x4xf32>
    return %out : tensor<2x4xf32>
  }
}"""
        x_dot = np.arange(6, dtype=np.float32).reshape(2, 3) - 2
        w_dot = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.5
        b_dot = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)

        calls = []
        with (
            patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
            patch("tspc.hlo_adapter.import_module", side_effect=AssertionError("legacy Python hlo_adapter must not be used")),
            _record_subprocesses(calls),
        ):
            dep_dot = compile_stablehlo(
                hlo_dot,
                output_names=("out",),
                work_dir=self.root / "hlo_dot",
                config=Config(route="static"),
            )
        _assert_all_native_tools_invoked(self, calls)
        _assert_native_provenance(self, decode(dep_dot.path.read_bytes()))
        admit(
            dep_dot.path,
            expected_identity=dep_dot.identity,
            expected_source=dep_dot.source,
            expected_plan=dep_dot.plan,
            driver=ISSDriver("mini", 1),
        )
        with load(dep_dot) as inst:
            got = inst.invoke({"input_0": x_dot, "input_1": w_dot, "input_2": b_dot}).outputs["out"]
            np.testing.assert_allclose(got, x_dot @ w_dot + b_dot, rtol=1e-5, atol=1e-5, strict=True)

        # b) Weighted StableHLO with explicit opentsp.name and opentsp.role.
        hlo_weighted = """module {
  func.func public @main(
      %x: tensor<1x2xf32> {opentsp.name = "x", opentsp.role = "runtime"},
      %w: tensor<1x2xf32> {opentsp.name = "w", opentsp.role = "weight"}
  ) -> tensor<1x2xf32> {
    %v = stablehlo.add %x, %w : tensor<1x2xf32>
    return %v : tensor<1x2xf32>
  }
}"""
        xw = np.array([[1.5, -2.25]], dtype=np.float32)
        ww = np.array([[3.0, 4.5]], dtype=np.float32)
        calls_w = []
        with (
            patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
            patch("tspc.hlo_adapter.import_module", side_effect=AssertionError("legacy Python hlo_adapter must not be used")),
            _record_subprocesses(calls_w),
        ):
            dep_w = compile_stablehlo(
                hlo_weighted,
                weights={"w": ww},
                output_names=("y",),
                work_dir=self.root / "hlo_weighted",
                config=Config(route="static"),
            )
        _assert_all_native_tools_invoked(self, calls_w)
        _assert_native_provenance(self, decode(dep_w.path.read_bytes()))
        admit(
            dep_w.path,
            expected_identity=dep_w.identity,
            expected_source=dep_w.source,
            expected_plan=dep_w.plan,
            driver=ISSDriver("mini", 1),
        )
        with load(dep_w) as inst:
            np.testing.assert_array_equal(inst.invoke({"x": xw}).outputs["y"], xw + ww, strict=True)

        # c) Invalid signature rejections.
        bad_mod = """module {func.func @main(
            %a:tensor<1x2xf32>{opentsp.name="x",opentsp.role="runtime"},
            %b:tensor<1x2xf32>{opentsp.name="s",opentsp.role="ROLE"}) -> tensor<1x2xf32> {
            %v=stablehlo.add %a,%b : tensor<1x2xf32>
            return %v : tensor<1x2xf32>
        }}"""
        for role, weights in (
            ("state", {}),
            ("weight", {"s": np.ones((1, 2), np.float64)}),
            ("weight", {"s": np.ones((2, 1), np.float32)}),
            ("weight", {"s": np.ones((1, 2), np.float32), "other": np.ones(2, np.float32)}),
        ):
            with self.subTest(bad_role=role, bad_weights=list(weights)):
                with self.assertRaises(ValueError):
                    compile_stablehlo(
                        bad_mod.replace("ROLE", role),
                        weights=weights,
                        config=Config(route="static"),
                        work_dir=self.root / "bad_sig",
                    )

        # d) compile_fx (torch.relu(x @ w.T + b)) through native IR-0..IR-4.
        import torch

        class LinearRelu(torch.nn.Module):
            def forward(self, x, w, b):
                return torch.relu(x @ w.T + b)

        xt = torch.tensor([[1.0, -2.0, 3.0], [0.5, 2.0, -1.0]], dtype=torch.float32)
        wt = torch.tensor([[1.0, 0.5, -1.0], [-2.0, 1.5, 0.25]], dtype=torch.float32)
        bt = torch.tensor([0.5, -0.25], dtype=torch.float32)
        specs = [("x", [2, 3], "f32", "runtime"), ("w", [2, 3], "f32", "weight"), ("b", [2], "f32", "weight")]
        calls_fx = []
        with (
            patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
            patch("tspc.hlo_adapter.import_module", side_effect=AssertionError("legacy Python hlo_adapter must not be used")),
            _record_subprocesses(calls_fx),
        ):
            dep_fx = compile_fx(
                LinearRelu(),
                specs,
                (xt, wt, bt),
                weights={"w": wt.numpy(), "b": bt.numpy()},
                work_dir=self.root / "fx_linear_relu",
                config=Config(route="static"),
            )
        _assert_all_native_tools_invoked(self, calls_fx)
        _assert_native_provenance(self, decode(dep_fx.path.read_bytes()))
        admit(
            dep_fx.path,
            expected_identity=dep_fx.identity,
            expected_source=dep_fx.source,
            expected_plan=dep_fx.plan,
            driver=ISSDriver("mini", 1),
        )
        with load(dep_fx) as inst:
            got_fx = inst.invoke({"x": xt.numpy()}).outputs["output_0"]
            ref_fx = np.maximum(0.0, xt.numpy() @ wt.numpy().T + bt.numpy())
            np.testing.assert_allclose(got_fx, ref_fx, rtol=1e-5, atol=1e-5, strict=True)

    def test_05_native_admission_tamper_resistance_and_external_weights(self):
        # Part A: Tamper resistance on native unified distributed & dynamic artifacts.
        dist_cfg = Config(profile="mini", ranks=4, binding=(2, 0, 3, 1), owners=(0, 1, 2, 3, 0), route="static")
        dep_dist = compile_onnx(diamond(), work_dir=self.root / "tamper_dist", config=dist_cfg)
        rec_dist = decode(dep_dist.path.read_bytes())
        _assert_native_provenance(self, rec_dist)

        drv_dist = ISSDriver("mini", 4)
        for label, mutator in (
            ("vector_abi", lambda r: r["vector_abi"].update(rank=9)),
            ("object_digests", lambda r: r.__setitem__("object_digests", ["0" * 64] * len(r["object_digests"]))),
            ("objects", lambda r: r["objects"].__setitem__(0, base64.b64encode(b"tampered").decode())),
            ("provenance", lambda r: r["provenance"].update(pipeline="legacy-python")),
            ("receives", lambda r: r["receives"].pop()),
            ("results", lambda r: r["system"]["results"][0].update(chip=99)),
        ):
            mutated = deepcopy(rec_dist)
            mutator(mutated)
            payload = canonical(mutated)
            mpath = self.root / f"tamper_dist_{label}.json"
            mpath.write_bytes(payload)
            with (
                self.subTest(artifact="distributed", mutation=label),
                patch.object(drv_dist, "create", side_effect=AssertionError("must reject before device creation")),
            ):
                with self.assertRaises(AdmissionError):
                    admit(mpath, expected_identity=sha256(payload).hexdigest(), driver=drv_dist)

        vt = h.make_tensor_value_info
        topk_graph = h.make_model(
            h.make_graph(
                [N("TopK", ["x", "k"], ["y", "i"])],
                "TopK",
                [vt("x", T.FLOAT, [4]), vt("k", T.INT64, [1])],
                [vt("y", T.FLOAT, [None]), vt("i", T.INT64, [None])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        dep_topk = compile_onnx(topk_graph, work_dir=self.root / "tamper_topk", config=Config(route="static"))
        rec_topk = decode(dep_topk.path.read_bytes())
        _assert_native_provenance(self, rec_topk)
        drv_topk = ISSDriver("mini", 1)
        for label, mutator in (
            ("vector_abi", lambda r: r["vector_abi"]["output_types"][0].update(capacity=999)),
            ("object_digests", lambda r: r["object_digests"].__setitem__(0, "f" * 64)),
            ("objects", lambda r: r["objects"].__setitem__(0, base64.b64encode(b"tampered").decode())),
            ("provenance", lambda r: r["provenance"].update(ir_sha256="a" * 64)),
        ):
            mutated = deepcopy(rec_topk)
            mutator(mutated)
            payload = canonical(mutated)
            mpath = self.root / f"tamper_topk_{label}.json"
            mpath.write_bytes(payload)
            with (
                self.subTest(artifact="dynamic_topk", mutation=label),
                patch.object(drv_topk, "create", side_effect=AssertionError("must reject before device creation")),
            ):
                with self.assertRaises(AdmissionError):
                    admit(mpath, expected_identity=sha256(payload).hexdigest(), driver=drv_topk)

        # Part B: External weights (small + 2 GiB sparse) via native IR-0..IR-4 without legacy bypass.
        ext_dir = self.root / "ext_small"
        ext_dir.mkdir(parents=True, exist_ok=True)
        ext_model_path = ext_dir / "model.onnx"
        w1 = np.arange(6, dtype=np.float32).reshape(2, 3)
        ext_m = model([N("Add", ["x", "w"], ["z"])], [v("x")], [v("z")], [nh.from_array(w1, "w")])
        onnx.save_model(ext_m, ext_model_path, save_as_external_data=True, location="weights", size_threshold=0)

        with (
            patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
            patch("tspc.semantic.import_program", side_effect=AssertionError("legacy Python importer must not be used")),
        ):
            dep_ext1 = compile_onnx(ext_model_path, work_dir=ext_dir / "out1", config=Config(route="static"))
        _assert_native_provenance(self, decode(dep_ext1.path.read_bytes()))
        x_in = np.ones((2, 3), dtype=np.float32)
        with load(dep_ext1) as inst:
            np.testing.assert_array_equal(inst.invoke({"x": x_in}).outputs["z"], x_in + w1, strict=True)

        w2 = (w1 + 10.0).astype(np.float32)
        (ext_dir / "weights").write_bytes(w2.tobytes(order="C"))
        with (
            patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
            patch("tspc.semantic.import_program", side_effect=AssertionError("legacy Python importer must not be used")),
        ):
            dep_ext2 = compile_onnx(ext_model_path, work_dir=ext_dir / "out2", config=Config(route="static"))
        self.assertNotEqual(dep_ext2.source, dep_ext1.source)
        self.assertNotEqual(dep_ext2.identity, dep_ext1.identity)
        with load(dep_ext2) as inst:
            np.testing.assert_array_equal(inst.invoke({"x": x_in}).outputs["z"], x_in + w2, strict=True)

        (ext_dir / "weights").write_bytes(b"short")
        with self.assertRaises((CompilationError, ValueError, OSError)):
            compile_onnx(ext_model_path, work_dir=ext_dir / "out_trunc", config=Config(route="static"))

        # Large 2 GiB sparse external weight (Gather(w, [-1]) + x).
        large_dir = self.root / "ext_large"
        large_dir.mkdir(parents=True, exist_ok=True)
        count = 2**29 + 1
        weight = T(name="w", data_type=T.FLOAT, dims=[count], data_location=T.EXTERNAL)
        for k, val in dict(location="data.bin", offset=0, length=count * 4).items():
            weight.external_data.add(key=k, value=str(val))
        with (large_dir / "data.bin").open("wb") as f:
            f.seek((count - 1) * 4)
            f.write(np.array([7], "<f4").tobytes())
        idx = nh.from_array(np.array([-1], np.int64), "idx")
        large_m = model(
            [N("Gather", ["w", "idx"], ["picked"]), N("Add", ["picked", "x"], ["z"])],
            [v("x", (1,))],
            [v("z", (1,))],
            [weight, idx],
        )
        large_path = large_dir / "large.onnx"
        large_path.write_bytes(large_m.SerializeToString())
        with (
            patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
            patch("tspc.semantic.import_program", side_effect=AssertionError("legacy Python importer must not be used")),
        ):
            dep_large = compile_onnx(large_path, work_dir=large_dir / "out")
        _assert_native_provenance(self, decode(dep_large.path.read_bytes()))
        self.assertLess(dep_large.path.stat().st_size, 1 << 20)
        with load(dep_large) as inst:
            np.testing.assert_array_equal(
                inst.invoke({"x": np.array([2], "f")}).outputs["z"],
                np.array([9.0], dtype=np.float32),
                strict=True,
            )

        # Part C: Multi-chip org.opentsp collectives via native IR-0..IR-4 without legacy bypass.
        xc = np.arange(6, dtype="f").reshape(2, 3)
        yc = xc - 4
        for op, extras, expected in (
            ("AllReduce", {}, [xc * xc + yc + yc, xc * xc + yc + yc]),
            ("AllGather", dict(vectors=2, counts=[1, 1]), [xc * xc, yc + yc, xc * xc, yc + yc]),
            ("ReduceScatter", dict(counts=[1, 0]), [xc * xc + yc + yc]),
            ("AllToAll", {}, [xc * xc, yc + yc, yc + yc, xc * xc]),
        ):
            with self.subTest(collective=op):
                ins = ["xx", "yy"] if op != "AllToAll" else ["xx", "yy", "yy", "xx"]
                outs = [f"c{i}" for i in range(len(expected))]
                cm = model(
                    [
                        N("Mul", ["x", "x"], ["xx"]),
                        N("Add", ["y", "y"], ["yy"]),
                        N(op, ins, outs, domain="org.opentsp", ranks=[1, 0], **extras),
                        N("Add", [outs[0], "x"], ["total"]),
                    ],
                    [v("x"), v("y")],
                    [v(name) for name in outs] + [v("total")],
                )
                cm.opset_import.append(h.make_opsetid("org.opentsp", 1))
                with (
                    patch("tspc.vector_ir.Builder", side_effect=AssertionError("legacy Python Builder must not be used")),
                    patch(
                        "tspc.semantic.import_program",
                        side_effect=AssertionError("legacy Python importer must not be used"),
                    ),
                ):
                    cdep = compile_onnx(
                        cm,
                        work_dir=self.root / f"coll_{op}",
                        config=Config(ranks=2, binding=(1, 0), owners=(1, 0, 1, 1)),
                    )
                _assert_native_provenance(self, decode(cdep.path.read_bytes()))
                with load(cdep) as handle:
                    res = handle.invoke(dict(x=xc, y=yc))
                    self.assertGreater(len(res.receives), 0)
                    for key, ref in zip(outs, expected, strict=True):
                        np.testing.assert_array_equal(res.outputs[key], ref)
                    np.testing.assert_array_equal(res.outputs["total"], expected[0] + xc)

    def test_06_bundle_is_bound_to_the_ports_it_was_compiled_with(self):
        # Each mutation keeps the bundle well formed and is resealed with a valid outer digest.
        vt = h.make_tensor_value_info
        graph = h.make_model(
            h.make_graph(
                [N("Add", ["a", "b"], ["sum"]), N("Sub", ["a", "b"], ["difference"])],
                "ports",
                [vt("a", T.FLOAT, [2, 3]), vt("b", T.FLOAT, [2, 3])],
                [vt("sum", T.FLOAT, [2, 3]), vt("difference", T.FLOAT, [2, 3])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )

        def rename(r):
            r["outputs"][0].update(name="difference")
            r["outputs"][1].update(name="sum")

        mutations = dict(
            swapped_results=lambda r: r["native_manifest"]["results"].reverse(),
            duplicated_result=lambda r: r["native_manifest"]["results"].__setitem__(
                1, deepcopy(r["native_manifest"]["results"][0])
            ),
            aliased_input=lambda r: r["native_manifest"]["args"][1].update(
                home=deepcopy(r["native_manifest"]["args"][0]["home"])
            ),
            zeroed_assembly=lambda r: r["assembly"].__setitem__(0, "0" * 64),
            foreign_assembly=lambda r: r["assembly"].__setitem__(0, "1" * 64),
            null_tools=lambda r: r["provenance"].update(tools=[None] * len(r["provenance"]["tools"])),
            null_ir=lambda r: r["provenance"].update(ir_sha256=None),
            renamed_outputs=rename,
        )
        a, b = np.full((2, 3), 5, np.float32), np.full((2, 3), 2, np.float32)
        native = pipeline.compile_group
        for profile in ("mini", "ref"):
            for mode in ("mandatory", "selected"):

                def group(ir0, target, tools, opts, merge=mode == "selected"):
                    return native(ir0, target, tools, dict(opts, merge=merge))

                with patch.object(pipeline, "compile_group", side_effect=group):
                    dep = compile_onnx(
                        graph, work_dir=self.root / f"ports_{profile}_{mode}", config=Config(profile=profile)
                    )
                record = decode(dep.path.read_bytes())
                with load(dep) as handle:
                    outputs = handle.invoke({"a": a, "b": b}).outputs
                self.assertEqual(outputs["sum"].tobytes(), (a + b).tobytes())
                self.assertEqual(outputs["difference"].tobytes(), (a - b).tobytes())
                driver = ISSDriver(profile, 1)
                for label, mutate in mutations.items():
                    mutated = deepcopy(record)
                    mutate(mutated)
                    self.assertNotEqual(mutated, record, label)
                    payload = canonical(mutated)
                    path = self.root / f"ports_{label}.json"
                    path.write_bytes(payload)
                    with (
                        self.subTest(profile=profile, mode=mode, mutation=label),
                        patch.object(driver, "create", side_effect=AssertionError("must reject before device creation")),
                        self.assertRaises(AdmissionError),
                    ):
                        admit(path, expected_identity=sha256(payload).hexdigest(), driver=driver)

    def test_08_invalid_extents_and_producers_stay_rejected(self):
        # Empty tensors and omitted results are valid. These controls differ from a valid case in one field.
        def graph(nodes, inputs, outputs):
            def ports(entries):
                return [h.make_tensor_value_info(n, kind, shape) for n, kind, shape in entries]

            return h.make_model(
                h.make_graph(nodes, "extents", ports(inputs), ports(outputs)),
                opset_imports=[h.make_opsetid("", 18)],
            )

        a, y, empty = ("a", T.FLOAT, [2, 3]), ("y", T.FLOAT, [2, 3]), ("e", T.FLOAT, [0, 3])
        valid = graph(
            [N("Neg", ["a"], ["n"]), N("Abs", ["n"], ["y"]), N("Neg", ["e"], ["z"])],
            [a, empty], [y, ("z", T.FLOAT, [0, 3])],
        )  # fmt: skip

        def port(side, extent):
            def change(record):
                for part in (record, record["program"]):
                    part[side][0]["shape"][0] = extent

            return change

        mutations = {
            "same": (lambda r: None, None),
            "producer": (lambda r: r["program"]["nodes"][1].update(results=["n"]), "duplicate producer"),
            "input empty": (port("inputs", 0), "input ports differ"),
            "output empty": (port("outputs", 0), "output ports differ"),
            "negative": (port("inputs", -1), "tensor extent"),
            "truth value": (port("inputs", True), "tensor extent"),
        }
        x, none = np.arange(-3, 3, dtype=np.float32).reshape(2, 3), np.zeros((0, 3), np.float32)
        native = pipeline.compile_group
        for profile in ("mini", "ref"):
            for merge in (False, True):

                def group(ir0, target, tools, opts, merge=merge):
                    return native(ir0, target, tools, dict(opts, merge=merge))

                with patch.object(pipeline, "compile_group", side_effect=group):
                    dep = compile_onnx(
                        valid, work_dir=self.root / f"extents_{profile}_{merge}", config=Config(profile=profile)
                    )
                with load(dep) as handle:
                    outputs = handle.invoke({"a": x, "e": none}).outputs
                    self.assertEqual(outputs["y"].tobytes(), np.abs(x).tobytes())
                    self.assertEqual(outputs["z"].shape, (0, 3))
                    for feeds in ({"a": none, "e": none}, {"a": x, "e": x}, {"a": x, "e": none.T}):
                        with self.assertRaisesRegex(ValueError, "invalid input"):
                            handle.invoke(feeds)
                record, driver = decode(dep.path.read_bytes()), ISSDriver(profile, 1)
                for label, (mutate, message) in mutations.items():
                    forged = deepcopy(record)
                    mutate(forged)
                    forged["semantics"] = digest(forged["program"])
                    forged["provenance"]["build"] = build_seal(forged)
                    payload = canonical(forged)
                    path = dep.path.with_name("forged.json")
                    path.write_bytes(payload)
                    with self.subTest(profile=profile, merge=merge, mutation=label):
                        if message is None:
                            admit(path, expected_identity=sha256(payload).hexdigest(), driver=driver)
                            continue
                        with self.assertRaisesRegex(AdmissionError, message):
                            admit(path, expected_identity=sha256(payload).hexdigest(), driver=driver)

        half = ("y", T.FLOAT, [1, 3])
        invalid = {
            "two producers": (graph([N("Neg", ["a"], ["y"]), N("Abs", ["a"], ["y"])], [a], [y]), "single static"),
            "one node twice": (graph([N("Split", ["a"], ["y", "y"], num_outputs=2)], [a], [half]), "single static"),
            "lost rows": (graph([N("Neg", ["a"], ["y"])], [a], [("y", T.FLOAT, [0, 3])]), "ShapeInferenceError"),
            "choice from nothing": (
                graph([N("ArgMax", ["e"], ["y"], axis=0)], [empty], [("y", T.INT64, [1, 3])]),
                "empty set",
            ),
        }
        for label, (refused, message) in invalid.items():
            with self.subTest(graph=label), self.assertRaisesRegex(CompilationError, message):
                compile_onnx(refused, work_dir=self.root / label.replace(" ", "_"), config=Config(profile="mini"))

    def test_07_automatic_route_records_when_it_leaves_the_native_pipeline(self):
        # These settings select another compiler, which used to show only in internal fields.
        graph = model([N("Add", ["x", "y"], ["z"])], [v("x"), v("y")], [v("z")])
        x, y = np.arange(6, dtype=np.float32).reshape(2, 3), np.full((2, 3), 2, np.float32)
        for label, config, pipeline_name, reason in (
            ("default", Config(), "native-ir0-ir4", None),
            ("scratch_slots", Config(scratch_slots=3), "reference", "scratch_slots"),
            ("host_transfer", Config(policy="host-transfer"), "compatibility", "host-transfer"),
            ("named", Config(route="reference"), "reference", None),
        ):
            with self.subTest(label):
                dep = compile_onnx(graph, work_dir=self.root / f"route_{label}", config=config)
                record = decode(dep.path.read_bytes())
                self.assertEqual(dep.pipeline, pipeline_name)
                self.assertEqual(record["provenance"]["pipeline"], pipeline_name)
                self.assertEqual(record["provenance"]["departure"], dep.departure)
                if reason is None:
                    self.assertIsNone(dep.departure)
                else:
                    self.assertIn(reason, dep.departure)
                with load(dep) as handle:
                    self.assertEqual(handle.invoke({"x": x, "y": y}).outputs["z"].tobytes(), (x + y).tobytes())
                for field in ("pipeline", "departure"):
                    mutated = deepcopy(record)
                    mutated["provenance"][field] = "native-ir0-ir4" if pipeline_name == "reference" else "other"
                    payload = canonical(mutated)
                    path = self.root / f"route_{label}_{field}.json"
                    path.write_bytes(payload)
                    with self.assertRaises(AdmissionError):
                        admit(path, expected_identity=sha256(payload).hexdigest(), driver=ISSDriver("mini", 1))


if __name__ == "__main__":
    unittest.main()
