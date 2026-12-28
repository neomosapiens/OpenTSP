#!/usr/bin/env python3
"""Regression tests for compiler tool output hygiene."""

from __future__ import annotations

import gc
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import weakref

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
REPO_ROOT = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from tspc import iss  # noqa: E402
from tspc.contracts import DeploymentConfig  # noqa: E402
from tspc.deployment import load  # noqa: E402
from tspc.pipeline import compile_onnx  # noqa: E402


def _tool_bin(env_name: str, default_rel: str) -> str:
    return os.environ.get(env_name, str(REPO_ROOT / default_rel))


def _make_add_model() -> onnx.ModelProto:
    model = h.make_model(
        h.make_graph(
            [h.make_node("Add", ["x", "y"], ["z"])],
            "hygiene_add",
            [
                h.make_tensor_value_info("x", T.FLOAT, [2, 3]),
                h.make_tensor_value_info("y", T.FLOAT, [2, 3]),
            ],
            [h.make_tensor_value_info("z", T.FLOAT, [2, 3])],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model


class ToolOutputHygieneTest(unittest.TestCase):
    def setUp(self) -> None:
        self._unraisables: list[str] = []
        self._prev_unraisablehook = sys.unraisablehook

        def _fail_hook(args: sys.UnraisableHookArgs) -> None:
            self._unraisables.append(
                f"{args.exc_type.__name__}: {args.exc_value} "
                f"(obj={args.object!r}, msg={args.err_msg!r})"
            )

        sys.unraisablehook = _fail_hook

    def tearDown(self) -> None:
        try:
            gc.enable()
            gc.collect()
            if self._unraisables:
                msgs = "; ".join(self._unraisables)
                self._unraisables.clear()
                self.fail(f"Unraisable exception(s) raised: {msgs}")
        finally:
            sys.unraisablehook = self._prev_unraisablehook

    def _consume_unraisables(self) -> list[str]:
        items = list(self._unraisables)
        self._unraisables.clear()
        return items

    def test_01_worker_thread_compile_and_invoke_no_cross_thread_iss_drop_or_cycle_retention(
        self,
    ) -> None:
        model = _make_add_model()
        x = np.array([[0.0, -0.0, 1.5], [-2.25, 3.75, -0.5]], dtype=np.float32)
        y = np.array([[-0.0, -0.0, -1.5], [4.25, -3.75, 0.25]], dtype=np.float32)
        feeds = {"x": x, "y": y}
        expected_bytes = (x + y).tobytes()

        with TemporaryDirectory(prefix="tspc-hygiene-t1-") as td:
            root = Path(td)
            worker_result: dict[str, object] = {}
            worker_exc: list[BaseException] = []

            def worker() -> None:
                gc.disable()
                try:
                    dep = compile_onnx(
                        model,
                        work_dir=root / "worker_dep",
                        config=DeploymentConfig(profile="mini", route="auto"),
                    )
                    with load(dep) as hdl:
                        got = hdl.invoke(feeds)
                        if got.outputs["z"].tobytes() != expected_bytes:
                            raise AssertionError(
                                f"bit-exact mismatch: got={got.outputs['z']!r}, expected={(x + y)!r}"
                            )
                    worker_result["dep"] = dep
                except BaseException as exc:  # pragma: no cover - propagated on join
                    worker_exc.append(exc)

            with self.subTest("worker_cross_thread_drop"):
                t = threading.Thread(target=worker)
                t.start()
                t.join()
                try:
                    gc.enable()
                    gc.collect()
                finally:
                    gc.enable()
                if worker_exc:
                    raise worker_exc[0]
                self.assertEqual(
                    self._consume_unraisables(),
                    [],
                    "Expected 0 unraisable exceptions when GC collects on main thread after worker",
                )

            with self.subTest("main_thread_cycle_retention"):
                dep = worker_result.get("dep")
                if dep is None:
                    dep = compile_onnx(
                        model,
                        work_dir=root / "main_dep",
                        config=DeploymentConfig(profile="mini", route="auto"),
                    )
                sys_cls = iss.load_binding().System
                gc.collect()
                baseline_systems = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                )
                was_enabled = gc.isenabled()
                gc.disable()
                try:
                    hdl = load(dep)
                    engine = getattr(hdl, "_engine", None)
                    fenced = getattr(hdl, "_fenced", None)
                    engine_ref = weakref.ref(engine) if engine is not None else None
                    fenced_ref = weakref.ref(fenced) if fenced is not None else None
                    del engine, fenced
                    got = hdl.invoke(feeds)
                    self.assertEqual(got.outputs["z"].tobytes(), expected_bytes)
                    hdl.close()
                    del got
                    del hdl
                    live_systems = sum(
                        1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                    )
                    if engine_ref is not None:
                        self.assertIsNone(
                            engine_ref(),
                            "hdl._engine remained alive via reference cycle before gc.collect()",
                        )
                    if fenced_ref is not None:
                        self.assertIsNone(
                            fenced_ref(),
                            "hdl._fenced remained alive via reference cycle before gc.collect()",
                        )
                    self.assertEqual(
                        live_systems,
                        baseline_systems,
                        "Leaked _tsp_iss.System instance(s) before gc.collect()",
                    )
                finally:
                    if was_enabled:
                        gc.enable()
                    gc.collect()

            with self.subTest("unclosed_main_thread_drop"):
                gc.collect()
                baseline_systems = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                )
                hdl = load(dep)
                got = hdl.invoke(feeds)
                self.assertEqual(got.outputs["z"].tobytes(), expected_bytes)
                del got
                del hdl
                gc.collect()
                self.assertEqual(self._consume_unraisables(), [])
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                    baseline_systems,
                )

            with self.subTest("unclosed_worker_thread_main_gc"):
                gc.collect()
                baseline_systems = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                )
                chip_cls = iss.load_binding().Chip
                baseline_chips = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, chip_cls)
                )
                worker_err: list[BaseException] = []

                def unclosed_worker() -> None:
                    gc.disable()
                    try:
                        h_plain = load(dep)
                        res_plain = h_plain.invoke(feeds)
                        if res_plain.outputs["z"].tobytes() != expected_bytes:
                            raise AssertionError("bit-exact mismatch on unclosed worker handle")

                        h_cyc = load(dep)
                        h_cyc._test_cycle = h_cyc
                        res_cyc = h_cyc.invoke(feeds)
                        if res_cyc.outputs["z"].tobytes() != expected_bytes:
                            raise AssertionError("bit-exact mismatch on cyclic unclosed handle")

                        m_cyc = iss.Machine("mini")
                        m_cyc._test_cycle = m_cyc
                    except BaseException as exc:  # pragma: no cover
                        worker_err.append(exc)

                t_unclosed = threading.Thread(target=unclosed_worker)
                t_unclosed.start()
                t_unclosed.join()
                try:
                    gc.enable()
                    gc.collect()
                finally:
                    gc.enable()
                if worker_err:
                    raise worker_err[0]
                self.assertEqual(self._consume_unraisables(), [])
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                    baseline_systems,
                )
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, chip_cls)),
                    baseline_chips,
                )

            with self.subTest("dp_runtime_partial_init_unwind"):
                from tspc.runtime import DpRuntime

                tspc_sched = _tool_bin("TSPC_SCHED", "build/bin/tspc-sched")
                ots_asm = _tool_bin("OTS_ASM", "build/bin/ots-asm")
                self.assertTrue(Path(tspc_sched).is_file(), f"missing TSPC_SCHED at {tspc_sched}")
                self.assertTrue(Path(ots_asm).is_file(), f"missing OTS_ASM at {ots_asm}")

                dp_root = root / "dp_unwind"
                dp_root.mkdir()
                dp_mlir = dp_root / "prog.mlir"
                dp_mlir.write_text(
                    "module {\n"
                    '  tsp_tile.resident @pool : tensor<8x16xf16> role "state" arg 0\n'
                    "  func.func @tile(%x: vector<320xf16>, %slot: i32) -> vector<320xf32> {\n"
                    "    tsp_tile.write_row %x, @pool[%slot, 0 len 16] : vector<320xf16>\n"
                    "    %out = tsp_tile.matvec @pool[0 len 8, 0 len 16], %x : vector<320xf16> -> vector<320xf32>\n"
                    "    return %out : vector<320xf32>\n"
                    "  }\n"
                    "}\n",
                    encoding="utf-8",
                )
                dp_manifest = dp_root / "prog.json"
                dp_sched = subprocess.run(
                    [
                        tspc_sched,
                        str(dp_mlir),
                        "--system",
                        "--ots-asm",
                        ots_asm,
                        "--manifest",
                        str(dp_manifest),
                        "-o",
                        str(dp_root / "prog.ots"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(dp_sched.returncode, 0, dp_sched.stderr)
                manifest = json.loads(dp_manifest.read_text(encoding="utf-8"))

                gc.collect()
                baseline_systems = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                )
                baseline_chips = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, chip_cls)
                )
                with self.assertRaises(KeyError):
                    DpRuntime(
                        manifest,
                        [{"pool": np.zeros((8, 16), dtype=np.float16)}, {}],
                        ots_asm,
                        dp_replicas=2,
                    )
                gc.collect()
                self.assertEqual(self._consume_unraisables(), [])
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                    baseline_systems,
                )
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, chip_cls)),
                    baseline_chips,
                )

    def test_02_zero_block_identity_fails_bad_assembler_and_cleans_scratch(self) -> None:
        tspc_opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
        tspc_sched = _tool_bin("TSPC_SCHED", "build/bin/tspc-sched")
        self.assertTrue(Path(tspc_opt).is_file(), f"missing TSPC_OPT at {tspc_opt}")
        self.assertTrue(Path(tspc_sched).is_file(), f"missing TSPC_SCHED at {tspc_sched}")

        mlir_src = (
            'func.func @main(%x: tensor<1x4xf32> {opentsp.name = "x", opentsp.role = "runtime"}) '
            "-> tensor<1x4xf32> {\n"
            "  return %x : tensor<1x4xf32>\n"
            "}\n"
        )
        with TemporaryDirectory(prefix="tspc-hygiene-t2-") as td:
            root = Path(td)
            mlir_path = root / "identity.mlir"
            mlir_path.write_text(mlir_src, encoding="utf-8")

            opt_proc = subprocess.run(
                [tspc_opt, str(mlir_path), "--tspc-lower-general=machine=ref"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                opt_proc.returncode,
                0,
                f"tspc-opt failed: stdout={opt_proc.stdout!r}, stderr={opt_proc.stderr!r}",
            )

            with self.subTest("bin_false"):
                scratch = root / "scratch_false"
                scratch.mkdir()
                env = dict(os.environ, TMPDIR=str(scratch))
                sched_proc = subprocess.run(
                    [
                        tspc_sched,
                        "--system",
                        "-",
                        "-o",
                        str(root / "stage"),
                        "--manifest",
                        str(root / "stage.json"),
                        "--ots-asm",
                        "/bin/false",
                    ],
                    input=opt_proc.stdout,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertNotEqual(
                    sched_proc.returncode,
                    0,
                    f"tspc-sched must fail with --ots-asm /bin/false on 0-block identity; stderr={sched_proc.stderr!r}",
                )
                self.assertIn("ots-asm asm --input failed", sched_proc.stderr)
                self.assertFalse((root / "stage").exists())
                self.assertFalse((root / "stage.json").exists())
                self.assertEqual(list(scratch.iterdir()), [])

            with self.subTest("wrapper_invoked"):
                scratch = root / "scratch_wrapper"
                scratch.mkdir()
                wrapper = root / "bad_ots_asm.py"
                marker = root / "wrapper_marker.json"
                wrapper.write_text(
                    f"#!{sys.executable}\n"
                    "import json\n"
                    "from pathlib import Path\n"
                    "import sys\n"
                    f"marker = Path({str(marker)!r})\n"
                    f"scratch = Path({str(scratch)!r}).resolve()\n"
                    "argv = sys.argv[1:]\n"
                    "input_exists = (\n"
                    "    len(sys.argv) >= 4\n"
                    '    and sys.argv[1] == "asm"\n'
                    '    and sys.argv[2] == "--input"\n'
                    "    and Path(argv[2]).is_file()\n"
                    "    and Path(argv[2]).resolve().is_relative_to(scratch)\n"
                    ")\n"
                    'marker.write_text(json.dumps({"argv": argv, "input_exists": input_exists}), encoding="utf-8")\n'
                    "sys.exit(7)\n",
                    encoding="utf-8",
                )
                wrapper.chmod(0o755)
                env = dict(os.environ, TMPDIR=str(scratch))
                sched_proc = subprocess.run(
                    [
                        tspc_sched,
                        "--system",
                        "-",
                        "-o",
                        str(root / "stage_wrap"),
                        "--manifest",
                        str(root / "stage_wrap.json"),
                        "--ots-asm",
                        str(wrapper),
                    ],
                    input=opt_proc.stdout,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertNotEqual(
                    sched_proc.returncode,
                    0,
                    f"tspc-sched must fail with bad assembler wrapper; stderr={sched_proc.stderr!r}",
                )
                self.assertIn("ots-asm asm --input failed", sched_proc.stderr)
                self.assertTrue(marker.is_file(), "assembler wrapper was not invoked")

                marker_data = json.loads(marker.read_text(encoding="utf-8"))
                self.assertEqual(marker_data["argv"][:2], ["asm", "--input"])
                self.assertIs(marker_data["input_exists"], True)
                self.assertEqual(list(scratch.iterdir()), [])

            with self.subTest("silent_noop_true"):
                scratch = root / "scratch_true"
                scratch.mkdir()
                env = dict(os.environ, TMPDIR=str(scratch))
                sched_proc = subprocess.run(
                    [
                        tspc_sched,
                        "--system",
                        "-",
                        "-o",
                        str(root / "stage_true"),
                        "--manifest",
                        str(root / "stage_true.json"),
                        "--ots-asm",
                        "/bin/true",
                    ],
                    input=opt_proc.stdout,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertNotEqual(
                    sched_proc.returncode,
                    0,
                    f"tspc-sched must reject silent no-op --ots-asm /bin/true; stderr={sched_proc.stderr!r}",
                )
                self.assertEqual(list(scratch.iterdir()), [])

    def test_03_torch_schema_and_source_inventory_deterministic_after_torch_export(
        self,
    ) -> None:
        tspc_import = _tool_bin("TSPC_IMPORT", "build/bin/tspc-import")
        self.assertTrue(Path(tspc_import).is_file(), f"missing TSPC_IMPORT at {tspc_import}")

        child_code = """
import copy
import json
import subprocess
import sys
import torch

for p in (sys.argv[2], sys.argv[3]):
    if p not in sys.path:
        sys.path.insert(0, p)

import compiler_torch_schema_check as tsc
import compiler_source_inventory as csi

driver = sys.argv[1]
failures = []


def check_stage(stage):
    expected_schemas = tsc.expected()
    schema_doc = json.loads(subprocess.check_output([driver, "--torch-schemas"], text=True))
    assert (schema_doc["torch"], schema_doc["export"], schema_doc["aten"]) == (
        "2.13.0",
        [8, 20],
        10,
    ), schema_doc
    actual_schemas = schema_doc["operators"]

    missing = sorted(expected_schemas.keys() - actual_schemas.keys())
    extra = sorted(actual_schemas.keys() - expected_schemas.keys())
    changed = sorted(
        k
        for k in expected_schemas.keys() & actual_schemas.keys()
        if actual_schemas[k] != expected_schemas[k]
    )
    if missing or extra or changed or actual_schemas != expected_schemas:
        failures.append(
            f"[{stage}] torch-schemas mismatch: "
            f"missing={len(missing)} {missing[:5]}, "
            f"extra={len(extra)} {extra[:5]}, "
            f"changed={len(changed)} {changed[:5]}"
        )

    auth = csi.external()
    actual_inv = json.loads(subprocess.check_output([driver, "--source-inventory"], text=True))
    inv_diff = csi.compare(auth, actual_inv, actual_inv)
    if inv_diff != []:
        failures.append(f"[{stage}] source-inventory compare(auth, actual, actual) mismatch: {inv_diff}")

    altered = copy.deepcopy(actual_inv)
    del altered["collectives"]["all_reduce"]
    neg_diff = csi.compare(auth, altered, actual_inv)
    neg_both = csi.compare(auth, altered, altered)
    if neg_diff != ["collectives"] or neg_both != ["collectives"]:
        failures.append(
            f"[{stage}] negative control collectives/all_reduce failed: "
            f"compare(auth, altered, actual)={neg_diff}, compare(auth, altered, altered)={neg_both}"
        )
    return expected_schemas


pre_expected = check_stage("pre_export")
ep = torch.export.export(torch.nn.Linear(2, 3), (torch.ones((1, 2)),))
assert ep is not None
post_expected = check_stage("post_export")

import torchvision  # noqa: E402,F401
import torchvision.ops  # noqa: E402,F401
import torchaudio  # noqa: E402,F401

ext_expected = check_stage("post_extensions")

if pre_expected != post_expected or pre_expected != ext_expected:
    other = ext_expected if pre_expected == post_expected else post_expected
    added = sorted(other.keys() - pre_expected.keys())
    removed = sorted(pre_expected.keys() - other.keys())
    modified = sorted(
        k for k in pre_expected.keys() & other.keys() if pre_expected[k] != other[k]
    )
    failures.append(
        f"pre_export != post_export/post_extensions expected(): added={len(added)} {added[:5]}, "
        f"removed={len(removed)} {removed[:5]}, modified={len(modified)} {modified[:5]}"
    )

if failures:
    raise AssertionError("\\n".join(failures))
"""
        pre_ext_code = """
import json
import subprocess
import sys
import torch
import torchvision  # noqa: F401
import torchvision.ops  # noqa: F401
import torchaudio  # noqa: F401

for p in (sys.argv[2], sys.argv[3]):
    if p not in sys.path:
        sys.path.insert(0, p)

import compiler_torch_schema_check as tsc

expected_schemas = tsc.expected()
schema_doc = json.loads(subprocess.check_output([sys.argv[1], "--torch-schemas"], text=True))
actual_schemas = schema_doc["operators"]
missing = sorted(expected_schemas.keys() - actual_schemas.keys())
extra = sorted(actual_schemas.keys() - expected_schemas.keys())
changed = sorted(
    k for k in expected_schemas.keys() & actual_schemas.keys() if actual_schemas[k] != expected_schemas[k]
)
if missing or extra or changed or actual_schemas != expected_schemas:
    raise AssertionError(
        f"[pre_imported_extensions] torch-schemas mismatch: "
        f"missing={len(missing)} {missing[:5]}, "
        f"extra={len(extra)} {extra[:5]}, "
        f"changed={len(changed)} {changed[:5]}"
    )
"""
        distributed_ext_code = """
import importlib
import json
import subprocess
import sys
import warnings

import torch
import torch.nn.functional as F
import torchvision  # noqa: F401
import torchvision.models  # noqa: F401
import torchvision.ops  # noqa: F401
import torchaudio  # noqa: F401

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    importlib.import_module("torch.distributed._tensor")
    importlib.import_module("torch.distributed._ops.device_mesh")
    importlib.import_module("torch.distributed.pipelining")

q = torch.ones((1, 2, 4, 8), dtype=torch.float32)
_ = F.scaled_dot_product_attention(q, q, q)

for p in (sys.argv[2], sys.argv[3]):
    if p not in sys.path:
        sys.path.insert(0, p)

import compiler_torch_schema_check as tsc

expected_schemas = tsc.expected()
schema_doc = json.loads(subprocess.check_output([sys.argv[1], "--torch-schemas"], text=True))
assert (schema_doc["torch"], schema_doc["export"], schema_doc["aten"]) == (
    "2.13.0",
    [8, 20],
    10,
), schema_doc
actual_schemas = schema_doc["operators"]
missing = sorted(expected_schemas.keys() - actual_schemas.keys())
extra = sorted(actual_schemas.keys() - expected_schemas.keys())
changed = sorted(
    k for k in expected_schemas.keys() & actual_schemas.keys() if actual_schemas[k] != expected_schemas[k]
)
if missing or extra or changed or actual_schemas != expected_schemas:
    raise AssertionError(
        f"[distributed_vision_sdpa] torch-schemas mismatch: "
        f"missing={len(missing)} {missing[:5]}, "
        f"extra={len(extra)} {extra[:5]}, "
        f"changed={len(changed)} {changed[:5]}"
    )
"""
        with self.subTest("post_export_and_extensions"):
            proc = subprocess.run(
                [sys.executable, "-B", "-c", child_code, tspc_import, str(ROOT), str(TESTS)],
                capture_output=True,
                text=True,
                env=dict(os.environ),
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Subprocess check failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

        with self.subTest("pre_imported_extensions"):
            proc_pre = subprocess.run(
                [sys.executable, "-B", "-c", pre_ext_code, tspc_import, str(ROOT), str(TESTS)],
                capture_output=True,
                text=True,
                env=dict(os.environ),
            )
            self.assertEqual(
                proc_pre.returncode,
                0,
                f"Pre-imported extensions check failed (rc={proc_pre.returncode}):\nSTDOUT:\n{proc_pre.stdout}\nSTDERR:\n{proc_pre.stderr}",
            )

        with self.subTest("distributed_vision_sdpa"):
            proc_dist = subprocess.run(
                [sys.executable, "-B", "-c", distributed_ext_code, tspc_import, str(ROOT), str(TESTS)],
                capture_output=True,
                text=True,
                env=dict(os.environ),
            )
            self.assertEqual(
                proc_dist.returncode,
                0,
                f"Distributed/vision/SDPA check failed (rc={proc_dist.returncode}):\nSTDOUT:\n{proc_dist.stdout}\nSTDERR:\n{proc_dist.stderr}",
            )

    def test_04_unclosed_bundle_loader_and_provision_unwind_no_unraisables(self) -> None:
        from unittest.mock import patch

        from tspc.faults import DeviceFault
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
        from tspc.tensor import compile_tensor_program

        tspc_opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
        tspc_sched = _tool_bin("TSPC_SCHED", "build/bin/tspc-sched")
        ots_asm = _tool_bin("OTS_ASM", "build/bin/ots-asm")
        source = (
            'module { func.func @main(%x: tensor<2x3xf32> {opentsp.name="x", opentsp.role="runtime"}) '
            "-> tensor<2x3xf32> {\n"
            "  %y = stablehlo.negate %x : tensor<2x3xf32>\n"
            "  return %y : tensor<2x3xf32>\n"
            "} }\n"
        )
        x = np.array([[1.25, -0.0, 3.5], [-4.0, 0.0, -2.5]], dtype=np.float32)
        expected_bytes = (-x).tobytes()
        sys_cls = iss.load_binding().System

        with TemporaryDirectory(prefix="tspc-hygiene-t4-") as td:
            root = Path(td)
            manifest_path = compile_tensor_program(
                source, tspc_opt, tspc_sched, ots_asm, work_dir=root / "bundle", profile="mini"
            )
            manifest = DeploymentManifest.read(manifest_path)
            topology = manifest.topology()

            with self.subTest("unclosed_bundle_cluster_worker_to_main_gc"):
                gc.collect()
                baseline_systems = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                )
                worker_err: list[BaseException] = []

                def cluster_worker() -> None:
                    gc.disable()
                    try:
                        adm = admit_cluster(manifest, range(topology["chips"]), topology)
                        cluster = BundleLoader(ots_asm).load(adm, {}.__getitem__)
                        cluster._test_cycle = cluster
                        res = cluster.invoke_replica(0, {"x": x})
                        if res.outputs["output_0"].tobytes() != expected_bytes:
                            raise AssertionError("unclosed BundleLoader cluster output mismatch")
                    except BaseException as exc:  # pragma: no cover
                        worker_err.append(exc)

                t = threading.Thread(target=cluster_worker)
                t.start()
                t.join()
                try:
                    gc.enable()
                    gc.collect()
                finally:
                    gc.enable()
                if worker_err:
                    raise worker_err[0]
                self.assertEqual(self._consume_unraisables(), [])
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                    baseline_systems,
                )

            with self.subTest("failing_provision_worker_to_main_gc"):
                gc.collect()
                baseline_systems = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                )
                worker_err = []

                def failing_worker() -> None:
                    gc.disable()
                    try:
                        adm = admit_cluster(manifest, range(topology["chips"]), topology)
                        with patch(
                            "tspc.executor.ClusterExecutor",
                            side_effect=RuntimeError("injected provisioning failure"),
                        ):
                            try:
                                BundleLoader(ots_asm).load(adm, {}.__getitem__)
                            except DeviceFault as fault:
                                if "injected provisioning failure" not in str(fault):
                                    raise AssertionError(f"unexpected fault: {fault}") from fault
                            else:
                                raise AssertionError("expected provisioning failure")
                    except BaseException as exc:  # pragma: no cover
                        worker_err.append(exc)

                t = threading.Thread(target=failing_worker)
                t.start()
                t.join()
                try:
                    gc.enable()
                    gc.collect()
                finally:
                    gc.enable()
                if worker_err:
                    raise worker_err[0]
                self.assertEqual(self._consume_unraisables(), [])
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                    baseline_systems,
                )

            with self.subTest("unclosed_create_system_worker_to_main_gc"):
                gc.collect()
                baseline_systems = sum(
                    1 for obj in gc.get_objects() if isinstance(obj, sys_cls)
                )
                worker_err = []

                def create_worker() -> None:
                    gc.disable()
                    try:
                        dev = iss.create_system("mini", 1)
                        dev._test_cycle = dev
                        if not callable(getattr(dev, "replace_objects", None)):
                            raise AssertionError("missing replace_objects on create_system")
                    except BaseException as exc:  # pragma: no cover
                        worker_err.append(exc)

                t = threading.Thread(target=create_worker)
                t.start()
                t.join()
                try:
                    gc.enable()
                    gc.collect()
                finally:
                    gc.enable()
                if worker_err:
                    raise worker_err[0]
                self.assertEqual(self._consume_unraisables(), [])
                self.assertEqual(
                    sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                    baseline_systems,
                )

    def test_05_nested_observer_and_always_thread_bound_lifecycle(self) -> None:
        from opentsp_adapters.observer import ObservedDevice
        from tspc.runtime_authority import FencedDevice, _BoundDeviceSystem

        sys_cls = iss.load_binding().System

        with self.subTest("nested_observed_device_preserves_proxy_and_fence"):
            gc.collect()
            baseline_systems = sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls))
            obs = ObservedDevice(ObservedDevice(iss.create_system("mini", 1)))
            self.assertIs(type(obs.raw), iss._ThreadBoundSystem)
            obs.restart()
            obs.close()
            del obs

            raw_bound = iss.create_system("mini", 1)
            fenced = FencedDevice(raw_bound, chips=1)
            fenced.arm(1)
            obs_fenced = ObservedDevice(ObservedDevice(fenced.device_view(1)))
            self.assertIs(type(obs_fenced.raw), _BoundDeviceSystem)
            obs_fenced.restart()
            obs_fenced.close()
            del obs_fenced, fenced, raw_bound
            gc.collect()
            self.assertEqual(self._consume_unraisables(), [])
            self.assertEqual(
                sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                baseline_systems,
            )

        with self.subTest("create_system_always_thread_bound_false_worker_drop"):
            gc.collect()
            baseline_systems = sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls))
            dev = iss.create_system("mini", 1, always_thread_bound=False)
            self.assertIs(type(dev), iss._ThreadBoundSystem)
            holder = [dev]
            del dev
            worker_err: list[BaseException] = []

            def drop_worker() -> None:
                try:
                    obj = holder.pop()
                    obj._test_cycle = obj
                    obj.restart()
                    del obj
                    gc.collect()
                except BaseException as exc:  # pragma: no cover
                    worker_err.append(exc)

            t = threading.Thread(target=drop_worker)
            t.start()
            t.join()
            gc.collect()
            if worker_err:
                raise worker_err[0]
            self.assertEqual(self._consume_unraisables(), [])
            self.assertEqual(
                sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                baseline_systems,
            )

    def test_06_runtime_main_pin_worker_drop_under_observe_methods(self) -> None:
        from unittest.mock import patch
        from qualification_observations import observe_methods
        from tspc import _graph_runtime, machine, runtime, step_args
        from tspc.compilation import NativeCompilationError
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
        from tspc.onnx import import_onnx
        from tspc.tensor import _compile_tensor_program

        tspc_opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
        tspc_sched = _tool_bin("TSPC_SCHED", "build/bin/tspc-sched")
        ots_asm = _tool_bin("OTS_ASM", "build/bin/ots-asm")
        sys_cls = iss.load_binding().System
        source = (
            'module { func.func @main(%x: tensor<1x4xf32> {opentsp.name="x", opentsp.role="runtime"}) '
            "-> tensor<1x4xf32> {\n"
            "  %y = stablehlo.negate %x : tensor<1x4xf32>\n"
            "  return %y : tensor<1x4xf32>\n"
            "} }\n"
        )
        x = np.array([[1.25, -0.0, 3.5, -2.5]], dtype=np.float32)
        z = np.array([[0.5, 0.0, -1.0, 0.25]], dtype=np.float32)
        expected_neg = (-x).tobytes()
        expected_graph = ((-x) + z).tobytes()

        graph_model = h.make_model(
            h.make_graph(
                [
                    h.make_node("Neg", ["x"], ["neg_x"]),
                    h.make_node("Add", ["neg_x", "z"], ["out"]),
                ],
                "hygiene_t6_graph",
                [
                    h.make_tensor_value_info("x", T.FLOAT, [1, 4]),
                    h.make_tensor_value_info("z", T.FLOAT, [1, 4]),
                ],
                [h.make_tensor_value_info("out", T.FLOAT, [1, 4])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(graph_model)

        with TemporaryDirectory(prefix="tspc-hygiene-t6-") as td:
            root = Path(td)
            lowered = subprocess.check_output(
                [tspc_opt, "--tspc-lower-general=machine=mini"],
                input=source,
                text=True,
            )
            sched_in = root / "stage.l1.mlir"
            sched_in.write_text(lowered, encoding="utf-8")
            manifest_path = root / "stage.json"
            sched_proc = subprocess.run(
                [
                    tspc_sched,
                    "--system",
                    str(sched_in),
                    "--machine=mini",
                    "--ots-asm",
                    ots_asm,
                    "--manifest",
                    str(manifest_path),
                    "-o",
                    str(root / "stage"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sched_proc.returncode, 0, sched_proc.stderr)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            compiled_objects = runtime.assemble_objects(manifest, ots_asm)
            obs_path = root / "methods.jsonl"
            vl = machine.load("mini").vlanes
            listing = step_args.arg_listing(lowered)
            args = step_args.l1_args(listing, {"x": x}, vl, lambda _: [])

            graph_program = import_onnx(graph_model)

            def _force_graph_split(src: str, *a, **kw):
                if src == graph_program.source:
                    raise NativeCompilationError(
                        ["controlled-resource-failure"],
                        1,
                        "",
                        "forced whole-graph split for GraphExecutor lifecycle matrix",
                    )
                return _compile_tensor_program(src, *a, **kw)

            with patch("tspc.tensor._compile_tensor_program", side_effect=_force_graph_split):
                graph_manifest = DeploymentManifest.read(
                    graph_program.compile(
                        tspc_opt,
                        tspc_sched,
                        ots_asm,
                        work_dir=root / "graph",
                        profile="mini",
                        compilation_mode="auto",
                    )
                )
            graph_topo = graph_manifest.topology()
            self.assertEqual(graph_manifest.data.get("execution_kind"), "tensor_graph")
            graph_kernel_count = len(graph_manifest.data["nodes"])
            self.assertGreaterEqual(graph_kernel_count, 2)

            def _run_on_thread(on_main: bool, fn):
                if on_main:
                    return fn()
                box: list[object] = []
                err: list[BaseException] = []

                def _target() -> None:
                    try:
                        box.append(fn())
                    except BaseException as exc:  # pragma: no cover
                        err.append(exc)

                t = threading.Thread(target=_target)
                t.start()
                t.join()
                if err:
                    raise err[0]
                return box[0] if box else None

            gc.collect()
            baseline_systems = sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls))
            test_case_ref = self
            # Each of the 8 GraphExecutor creations runs timing.calibrate(rt, ...)
            # (1 Runtime.step per kernel) during BundleLoader.load in addition to
            # 1 Runtime.step per kernel during ge.invoke_replica(0, ...).
            expected_steps = 8 * (1 + 2 + 2 * graph_kernel_count)

            with observe_methods(obs_path) as obs_result_cls:
                class _RuntimeProbe(unittest.TestCase):
                    def runTest(self) -> None:
                        for create_main in (True, False):
                            for invoke_main in (True, False):
                                for drop_main in (True, False):
                                    # 1. Runtime
                                    was_enabled = gc.isenabled()
                                    gc.disable()
                                    try:
                                        rt = _run_on_thread(
                                            create_main,
                                            lambda: runtime.Runtime(
                                                manifest, {}, ots_asm, objects=compiled_objects
                                            ),
                                        )
                                        test_case_ref.assertIs(type(rt.sys), iss._ThreadBoundSystem)
                                        test_case_ref.assertIs(type(rt.sys._state.raw), sys_cls)

                                        def _invoke_rt(_rt=rt):
                                            outputs, cycles = _rt.step(args, [None])
                                            test_case_ref.assertGreater(cycles, 0)
                                            got = step_args.logits_of(outputs, 1, 4, vl)
                                            test_case_ref.assertEqual(got.tobytes(), expected_neg)

                                        _run_on_thread(invoke_main, _invoke_rt)
                                        rt._test_cycle = rt
                                        rt_holder = [rt]
                                        del rt

                                        def _drop_rt(_h=rt_holder):
                                            obj = _h.pop()
                                            del obj
                                            gc.collect()

                                        _run_on_thread(drop_main, _drop_rt)
                                    finally:
                                        if was_enabled:
                                            gc.enable()

                                    # 2. DpRuntime (2 replicas)
                                    was_enabled = gc.isenabled()
                                    gc.disable()
                                    try:
                                        dp = _run_on_thread(
                                            create_main,
                                            lambda: runtime.DpRuntime(
                                                manifest,
                                                {},
                                                ots_asm,
                                                dp_replicas=2,
                                                objects=compiled_objects,
                                            ),
                                        )
                                        test_case_ref.assertEqual(len(dp.runtimes), 2)
                                        for rep in dp.runtimes:
                                            test_case_ref.assertIs(type(rep.sys), iss._ThreadBoundSystem)
                                            test_case_ref.assertIs(type(rep.sys._state.raw), sys_cls)

                                        def _invoke_dp(_dp=dp):
                                            for rank in (0, 1):
                                                outputs, cycles = _dp.step_replica(rank, args, [None])
                                                test_case_ref.assertGreater(cycles, 0)
                                                got = step_args.logits_of(outputs, 1, 4, vl)
                                                test_case_ref.assertEqual(got.tobytes(), expected_neg)

                                        _run_on_thread(invoke_main, _invoke_dp)
                                        dp._test_cycle = dp
                                        dp_holder = [dp]
                                        del dp

                                        def _drop_dp(_h=dp_holder):
                                            obj = _h.pop()
                                            del obj
                                            gc.collect()

                                        _run_on_thread(drop_main, _drop_dp)
                                    finally:
                                        if was_enabled:
                                            gc.enable()

                                    # 3. GraphExecutor
                                    was_enabled = gc.isenabled()
                                    gc.disable()
                                    try:
                                        def _create_ge():
                                            adm = admit_cluster(
                                                graph_manifest, range(graph_topo["chips"]), graph_topo
                                            )
                                            return BundleLoader(ots_asm).load(
                                                adm, graph_program.weights.__getitem__
                                            )

                                        ge = _run_on_thread(create_main, _create_ge)
                                        test_case_ref.assertIsInstance(ge, _graph_runtime.GraphExecutor)
                                        test_case_ref.assertIs(type(ge.device), iss._ThreadBoundSystem)
                                        test_case_ref.assertIs(type(ge.device._state.raw), sys_cls)

                                        def _invoke_ge(_ge=ge):
                                            res = _ge.invoke_replica(0, {"x": x, "z": z})
                                            test_case_ref.assertGreater(res.cycles, 0)
                                            test_case_ref.assertEqual(
                                                res.outputs["out"].tobytes(), expected_graph
                                            )

                                        _run_on_thread(invoke_main, _invoke_ge)
                                        ge._test_cycle = ge
                                        ge_holder = [ge]
                                        del ge

                                        def _drop_ge(_h=ge_holder):
                                            obj = _h.pop()
                                            del obj
                                            gc.collect()

                                        _run_on_thread(drop_main, _drop_ge)
                                    finally:
                                        if was_enabled:
                                            gc.enable()
                        gc.collect()

                probe_res = unittest.TextTestRunner(
                    stream=io.StringIO(), resultclass=obs_result_cls
                ).run(_RuntimeProbe())
                self.assertTrue(
                    probe_res.wasSuccessful(),
                    f"Runtime probe failed: errors={probe_res.errors}, failures={probe_res.failures}",
                )

            records = [
                json.loads(line)
                for line in obs_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["outcome"], "passed")
            self.assertEqual(records[0]["iss_steps"], expected_steps)
            self.assertGreater(records[0]["iss_cycles"], 0)
            self.assertEqual(self._consume_unraisables(), [])
            self.assertEqual(
                sum(1 for obj in gc.get_objects() if isinstance(obj, sys_cls)),
                baseline_systems,
            )

    def test_07_sched_missing_tile_balanced_no_retry_clean_stderr(self) -> None:
        tspc_opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
        tspc_sched = _tool_bin("TSPC_SCHED", "build/bin/tspc-sched")
        ots_asm = _tool_bin("OTS_ASM", "build/bin/ots-asm")
        self.assertTrue(Path(tspc_opt).is_file(), f"missing TSPC_OPT at {tspc_opt}")
        self.assertTrue(Path(tspc_sched).is_file(), f"missing TSPC_SCHED at {tspc_sched}")
        missing_tile_mlir = (
            "module {\n"
            "  func.func @not_tile(%x: vector<16xf32>) -> vector<16xf32> {\n"
            "    return %x : vector<16xf32>\n"
            "  }\n"
            "}\n"
        )
        identity_mlir = (
            'func.func @main(%x: tensor<1x4xf32> {opentsp.name = "x", opentsp.role = "runtime"}) '
            "-> tensor<1x4xf32> {\n"
            "  return %x : tensor<1x4xf32>\n"
            "}\n"
        )
        with TemporaryDirectory(prefix="tspc-hygiene-t7-") as td:
            root = Path(td)
            proc = subprocess.run(
                [
                    tspc_sched,
                    "--system",
                    "-",
                    "-o",
                    str(root / "missing_tile"),
                    "--manifest",
                    str(root / "missing_tile.json"),
                    "--ots-asm",
                    ots_asm,
                    "--machine=mini",
                    "--place-mode=balanced",
                ],
                input=missing_tile_mlir.encode("utf-8"),
                text=False,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn(b"\x00", proc.stderr)
            stderr_txt = proc.stderr.decode("utf-8", errors="strict")
            self.assertEqual(stderr_txt.count("retrying unpinned defaults"), 0, stderr_txt)
            self.assertEqual(list(root.glob("missing_tile*")), [])

            for idx, bad_window in enumerate(("-2", "0x10", "+5", "abc", "")):
                with self.subTest(search_window_invalid=bad_window):
                    bad_proc = subprocess.run(
                        [
                            tspc_sched,
                            "--system",
                            "-",
                            "-o",
                            str(root / f"sw_bad_{idx}"),
                            "--manifest",
                            str(root / f"sw_bad_{idx}.json"),
                            "--ots-asm",
                            ots_asm,
                            "--machine=mini",
                            "--place-mode=balanced",
                            f"--search-window={bad_window}",
                        ],
                        input=missing_tile_mlir.encode("utf-8"),
                        text=False,
                        capture_output=True,
                        check=False,
                    )
                    self.assertNotEqual(bad_proc.returncode, 0)
                    self.assertNotIn(b"\x00", bad_proc.stderr)
                    bad_err = bad_proc.stderr.decode("utf-8", errors="strict")
                    self.assertIn("invalid --search-window", bad_err, bad_err)
                    self.assertEqual(list(root.glob(f"sw_bad_{idx}*")), [])

            opt_proc = subprocess.run(
                [tspc_opt, "--tspc-lower-general=machine=mini"],
                input=identity_mlir.encode("utf-8"),
                text=False,
                capture_output=True,
                check=False,
            )
            self.assertNotIn(b"\x00", opt_proc.stderr)
            opt_err = opt_proc.stderr.decode("utf-8", errors="strict")
            self.assertEqual(opt_proc.returncode, 0, opt_err)
            lowered_identity = opt_proc.stdout

            for idx, good_window in enumerate(("-1", "0", "adaptive")):
                with self.subTest(search_window_valid=good_window):
                    good_proc = subprocess.run(
                        [
                            tspc_sched,
                            "--system",
                            "-",
                            "-o",
                            str(root / f"sw_ok_{idx}"),
                            "--manifest",
                            str(root / f"sw_ok_{idx}.json"),
                            "--machine=mini",
                            "--unpaged",
                            f"--search-window={good_window}",
                        ],
                        input=lowered_identity,
                        text=False,
                        capture_output=True,
                        check=False,
                    )
                    self.assertNotIn(b"\x00", good_proc.stderr)
                    good_err = good_proc.stderr.decode("utf-8", errors="strict")
                    self.assertEqual(good_proc.returncode, 0, good_err)

            with self.subTest(hard_failure_bin_false_no_retry=True):
                false_proc = subprocess.run(
                    [
                        tspc_sched,
                        "--system",
                        "-",
                        "-o",
                        str(root / "hard_false"),
                        "--manifest",
                        str(root / "hard_false.json"),
                        "--ots-asm",
                        "/bin/false",
                        "--machine=mini",
                    ],
                    input=lowered_identity,
                    text=False,
                    capture_output=True,
                    check=False,
                )
                self.assertNotEqual(false_proc.returncode, 0)
                self.assertNotIn(b"\x00", false_proc.stderr)
                false_err = false_proc.stderr.decode("utf-8", errors="strict")
                self.assertNotIn("retrying unpinned defaults", false_err, false_err)
                self.assertNotIn("instruction paging cannot progress", false_err, false_err)
                self.assertEqual(false_err.count("ots-asm asm --input failed"), 1, false_err)
                self.assertEqual(list(root.glob("hard_false*")), [])

            with self.subTest(hard_failure_missing_ots_asm_no_retry=True):
                noasm_proc = subprocess.run(
                    [
                        tspc_sched,
                        "--system",
                        "-",
                        "-o",
                        str(root / "hard_noasm"),
                        "--manifest",
                        str(root / "hard_noasm.json"),
                        "--machine=mini",
                    ],
                    input=lowered_identity,
                    text=False,
                    capture_output=True,
                    check=False,
                )
                self.assertNotEqual(noasm_proc.returncode, 0)
                self.assertNotIn(b"\x00", noasm_proc.stderr)
                noasm_err = noasm_proc.stderr.decode("utf-8", errors="strict")
                self.assertNotIn("retrying unpinned defaults", noasm_err, noasm_err)
                self.assertNotIn("instruction paging cannot progress", noasm_err, noasm_err)
                self.assertIn("paging needs --ots-asm", noasm_err, noasm_err)
                self.assertEqual(list(root.glob("hard_noasm*")), [])

        tspc_opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
        tspc_import = _tool_bin("TSPC_IMPORT", "build/bin/tspc-import")
        garbage = b"\x00\xff\xfe garbage \x00"
        for label, cmd in (
            ("tspc-opt_garbage_stderr", [tspc_opt, "--tsp-semantics"]),
            ("tspc-import_garbage_stderr", [tspc_import, "--format=stablehlo"]),
        ):
            with self.subTest(label=label):
                proc = subprocess.run(cmd, input=garbage, text=False, capture_output=True, check=False)
                self.assertNotEqual(proc.returncode, 0, label)
                self.assertNotIn(b"\x00", proc.stderr, proc.stderr)
                proc.stderr.decode("utf-8", errors="strict")

        with self.subTest(label="tspc-opt_sigabrt_preserves_sanitized_crash_trace"):
            import fcntl
            import select

            proc = subprocess.Popen(
                [tspc_opt, "--tsp-semantics"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                assert proc.stdin is not None
                stdin_fd = proc.stdin.fileno()
                f_getpipe_sz = getattr(fcntl, "F_GETPIPE_SZ", 1032)
                try:
                    pipe_cap = int(fcntl.fcntl(stdin_fd, f_getpipe_sz))
                except OSError:
                    pipe_cap = 1048576
                # Writing strictly more than the pipe buffer proves tspc-opt finished
                # startup, installSanitizedStderr(), and MlirOptMain signal handler
                # installation and is actively draining stdin before SIGABRT is sent.
                target_bytes = max(pipe_cap, 65536) + 131072
                chunk = b"// ready\n" * 4096
                os.set_blocking(stdin_fd, False)
                written = 0
                deadline = time.monotonic() + 15.0
                while written < target_bytes:
                    rc_early = proc.poll()
                    if rc_early is not None:
                        _, err_early = proc.communicate(timeout=5)
                        self.fail(
                            f"tspc-opt exited early (rc={rc_early}) after {written} bytes "
                            f"before readiness: stderr={err_early!r}"
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.fail(
                            f"timed out waiting for tspc-opt to drain stdin "
                            f"({written}/{target_bytes} bytes)"
                        )
                    _, writable, _ = select.select([], [stdin_fd], [], min(remaining, 0.25))
                    if not writable:
                        continue
                    need = min(len(chunk), target_bytes - written)
                    try:
                        n = os.write(stdin_fd, chunk[:need])
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        rc_bp = proc.poll()
                        _, err_bp = proc.communicate(timeout=5)
                        self.fail(
                            f"tspc-opt closed stdin early (rc={rc_bp}) after {written} bytes: "
                            f"stderr={err_bp!r}"
                        )
                    self.assertGreater(n, 0, "unexpected zero-byte write to tspc-opt stdin")
                    written += n

                self.assertIsNone(proc.poll(), "tspc-opt exited before SIGABRT was sent")
                proc.send_signal(signal.SIGABRT)
                proc.stdin.close()
                proc.stdin = None
                _, err = proc.communicate(timeout=5)
                self.assertEqual(proc.returncode, -signal.SIGABRT, f"unexpected rc={proc.returncode}, stderr={err!r}")
                self.assertGreater(len(err), 0, "SIGABRT crash trace was dropped")
                self.assertNotIn(b"\x00", err, err)
                err_text = err.decode("utf-8", errors="strict")
                self.assertTrue(
                    "Stack dump:" in err_text or "AddressSanitizer" in err_text,
                    f"SIGABRT stderr missing crash trace marker: {err_text!r}",
                )
            finally:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    proc.stdin = None
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate(timeout=5)

        asan_dir_env = os.environ.get("TSPC_BUILD_ASAN")
        asan_bin = (
            Path(asan_dir_env)
            if asan_dir_env
            else Path(tspc_opt).resolve().parents[2].parent / "build-asan" / "bin"
        )
        if asan_bin.is_dir():
            asan_garbage = b"\xff\xfe\x00garbage\xc3(\xa0\xa1\x00ML\xefR\n"
            asan_env = dict(
                os.environ,
                ASAN_OPTIONS="allow_user_poisoning=1:detect_leaks=1:halt_on_error=1:abort_on_error=0",
                UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1",
            )
            for label, cmd in (
                ("asan_tspc-opt_garbage_stderr", [str(asan_bin / "tspc-opt"), "--tsp-semantics"]),
                ("asan_tspc-import_garbage_stderr", [str(asan_bin / "tspc-import"), "--format=stablehlo"]),
            ):
                with self.subTest(label=label):
                    bin_path = Path(cmd[0])
                    self.assertTrue(bin_path.is_file(), f"missing ASan binary {bin_path}")
                    proc = subprocess.run(
                        cmd,
                        input=asan_garbage,
                        text=False,
                        capture_output=True,
                        check=False,
                        env=asan_env,
                    )
                    self.assertNotEqual(proc.returncode, 0, label)
                    self.assertNotIn(b"\x00", proc.stderr, proc.stderr)
                    proc.stderr.decode("utf-8", errors="strict")
                    nm_proc = subprocess.run(
                        ["nm", "--defined-only", str(bin_path)],
                        text=True,
                        capture_output=True,
                        check=False,
                        timeout=30,
                    )
                    self.assertEqual(nm_proc.returncode, 0, f"nm failed on {bin_path}: {nm_proc.stderr}")
                    self.assertNotIn(
                        "__asan_default_options",
                        nm_proc.stdout,
                        f"ASan binary {bin_path} must not bake __asan_default_options",
                    )


if __name__ == "__main__":
    unittest.main()
