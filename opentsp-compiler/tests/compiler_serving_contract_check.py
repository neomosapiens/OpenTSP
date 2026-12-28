"""Serving contract checks for isolation, direct non-language ONNX, standalone collectives,
cross-process ledger reconciliation, and all five host/device breach-injection controls.
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from onnx import TensorProto, helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _require_code(exc, expected):
    from opentsp_adapters.observer import HostPolicyViolation

    if not isinstance(exc, HostPolicyViolation) or exc.code != expected:
        raise AssertionError(f"expected HostPolicyViolation({expected!r}), got {exc!r}")


def _vision_signal_onnx():
    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4])
    y0_info = helper.make_tensor_value_info("Y0", TensorProto.FLOAT, [1, 2, 2, 2])
    y1_info = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [1, 2])
    w_conv = np.linspace(-0.2, 0.3, 2 * 1 * 3 * 3, dtype=np.float32).reshape(2, 1, 3, 3)
    b_conv = np.array([0.1, -0.05], dtype=np.float32)
    w_gemm = np.linspace(-0.1, 0.2, 8 * 2, dtype=np.float32).reshape(8, 2)
    init_wc = helper.make_tensor("Wc", TensorProto.FLOAT, w_conv.shape, w_conv.flatten().tolist())
    init_bc = helper.make_tensor("Bc", TensorProto.FLOAT, b_conv.shape, b_conv.flatten().tolist())
    init_wg = helper.make_tensor("Wg", TensorProto.FLOAT, w_gemm.shape, w_gemm.flatten().tolist())
    init_sh = helper.make_tensor("Sh", TensorProto.INT64, [2], [1, 8])
    nodes = [
        helper.make_node("Conv", ["X", "Wc", "Bc"], ["conv_out"], pads=[0, 0, 0, 0]),
        helper.make_node("Relu", ["conv_out"], ["Y0"]),
        helper.make_node("Reshape", ["Y0", "Sh"], ["flat"]),
        helper.make_node("MatMul", ["flat", "Wg"], ["Y1"]),
    ]
    graph = helper.make_graph(nodes, "vision_signal_multiout", [x_info], [y0_info, y1_info],
                              [init_wc, init_bc, init_wg, init_sh])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    x_val = np.linspace(0.1, 1.6, 16, dtype=np.float32).reshape(1, 1, 4, 4)
    y0_ref = np.zeros((1, 2, 2, 2), dtype=np.float32)
    for oc in range(2):
        for oh in range(2):
            for ow in range(2):
                acc = float((x_val[0, 0, oh : oh + 3, ow : ow + 3] * w_conv[oc, 0]).sum() + b_conv[oc])
                y0_ref[0, oc, oh, ow] = max(acc, 0.0)
    y1_ref = (y0_ref.reshape(1, 8) @ w_gemm).astype(np.float32)
    return model, x_val, {"Y0": y0_ref, "Y1": y1_ref}


def check_core_isolation():
    code = """
import sys
import tspc.runtime_authority
import tspc.deployment
import tspc.session
import tspc.variants
import opentsp_adapters.observer
forbidden = ('vllm', 'sglang', 'executor', 'cp_core', 'torch', 'onnx', 'mlir', 'transformers')
loaded = [name for name in forbidden if name in sys.modules]
if loaded:
    raise AssertionError(f'core/observer leaked heavy imports: {loaded}')
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=dict(os.environ, PYTHONPATH=str(ROOT)),
        check=True,
    )
    return {"passed": True}


def check_direct_non_language():
    from opentsp_adapters.observer import (
        DispatchAudit,
        HostDeviceLedger,
        HostExecutionGuard,
        ModelValueTaint,
        observe_iss_binding,
        reconcile_ledger,
    )
    from tspc.contracts import DeploymentConfig
    from tspc.deployment import ISSDriver, admit, load
    from tspc.pipeline import compile_onnx

    model, x_val, expected = _vision_signal_onnx()
    summary = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ledger_path = root / "direct.jsonl"
        ledger = HostDeviceLedger(ledger_path)
        with observe_iss_binding(ledger):
            for profile in ("ref", "mini"):
                dep = compile_onnx(model, work_dir=root / f"nl_{profile}",
                                   config=DeploymentConfig(profile=profile))
                drv = ISSDriver(profile, 1)
                admit(dep.path, expected_identity=dep.identity, driver=drv)
                # Legitimate preprocessing step before device guard, tracked via ModelValueTaint.
                tainted_in = ModelValueTaint.taint_array(x_val.copy(), source="vision_preprocess", ledger=ledger)
                raw_feed = np.asarray(tainted_in, dtype=np.float32)
                with load(dep, driver=drv) as loaded:
                    with (
                        HostExecutionGuard(ledger=ledger, strict_math=True, disallow_undeclared_reads=True),
                        DispatchAudit(ledger=ledger) as audit,
                    ):
                        audit.select("direct_static_invoke", authorized=True)
                        with ledger.trace_step(
                            "direct",
                            input_digest=HostDeviceLedger.digest_arrays({"X": raw_feed}),
                            batch_info={"profile": profile, "kind": "non_language"},
                            source_digest=dep.identity,
                            expected_chips=1,
                        ) as step_ctx:
                            res = loaded.invoke({"X": raw_feed})
                            step_ctx["output_digest"] = HostDeviceLedger.digest_arrays(res.outputs)
                tainted_out = {
                    k: ModelValueTaint.taint_array(v.copy(), source=f"device_output:{k}", ledger=ledger)
                    for k, v in res.outputs.items()
                }
                for key, exp in expected.items():
                    np.testing.assert_allclose(np.asarray(tainted_out[key]), exp, atol=1e-5, rtol=1e-5)
                assert res.cycles > 0
                summary[profile] = {"route": dep.route, "cycles": int(res.cycles)}
        recon = reconcile_ledger(
            ledger_path,
            min_host_steps=2,
            min_device_runs=2,
            require_output_digest=True,
        )
        summary["ledger"] = recon
    return summary


def _collective_expected(spec, buffers):
    dtype = np.float16 if spec.dtype == "f16" else np.float32
    if spec.operation in ("all_reduce", "reduce_scatter"):
        stacked = np.stack(buffers)
        reduced = (stacked.max(axis=0) if spec.kind == "max"
                   else stacked.astype(np.float64).sum(axis=0)).astype(dtype)
        if spec.operation == "all_reduce":
            return tuple(reduced.copy() for _ in spec.chips)
        offsets = np.cumsum((0, *spec.counts))
        return tuple(reduced[a:b].copy() for a, b in zip(offsets, offsets[1:]))
    if spec.operation == "all_gather":
        gathered = np.concatenate(buffers, axis=0)
        return tuple(gathered.copy() for _ in spec.chips)
    return tuple(
        np.stack([buffers[src][dst] for src in range(len(spec.chips))])
        for dst in range(len(spec.chips))
    )


def check_standalone_collectives(env_tools):
    from opentsp_adapters.observer import (
        HostDeviceLedger,
        HostExecutionGuard,
        ObservedDriverFactory,
        reconcile_ledger,
    )
    from tspc.collective_runtime import CollectiveLibrary, CollectiveSpec

    results = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ledger_path = root / "collectives.jsonl"
        ledger = HostDeviceLedger(ledger_path)
        library = CollectiveLibrary(
            root / "cache",
            tspc_opt=env_tools["TSPC_OPT"],
            tspc_sched=env_tools["TSPC_SCHED"],
            ots_asm=env_tools["OTS_ASM"],
        )
        host_steps = 0
        for profile in ("ref", "mini"):
            for dtype in ("f16", "f32"):
                for op in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all"):
                    extra = {"counts": [0, 2, 1]} if op in ("reduce_scatter", "all_gather") else {}
                    if op in ("all_reduce", "reduce_scatter"):
                        extra.update(kind="max" if op == "reduce_scatter" else "add", tree="linear")
                    spec = CollectiveSpec(op, chips=[2, 0, 1], vectors=3, dtype=dtype, profile=profile, **extra)
                    artifact = library.compile(spec)
                    art_digest = json.loads(artifact.read_text())["key"]
                    driver = ObservedDriverFactory(ledger, profile=profile, source_digest=art_digest)
                    comm = library.load(artifact, device_driver=driver)
                    try:
                        buffers = tuple(
                            ((np.arange(np.prod(shape)).reshape(shape) % 7 - 3 + r * 2) / 8).astype(
                                np.float16 if dtype == "f16" else np.float32
                            )
                            for r, shape in enumerate(spec.input_shapes)
                        )
                        expected = _collective_expected(spec, buffers)
                        with HostExecutionGuard(ledger=ledger, strict_math=True, disallow_undeclared_reads=True):
                            with ledger.trace_step(
                                "collective",
                                input_digest=HostDeviceLedger.digest_arrays(
                                    {f"r{i}": buf for i, buf in enumerate(buffers)}
                                ),
                                batch_info={"operation": op, "profile": profile, "dtype": dtype},
                                source_digest=art_digest,
                                expected_chips=len(spec.chips),
                            ) as step_ctx:
                                res = comm.invoke(buffers)
                                step_ctx["output_digest"] = HostDeviceLedger.digest_arrays(res.outputs)
                        host_steps += 1
                        assert res.cycles > 0
                        for actual, want in zip(res.outputs, expected, strict=True):
                            np.testing.assert_array_equal(actual.view(np.uint8), want.view(np.uint8))
                        results[f"{profile}_{dtype}_{op}"] = int(res.cycles)
                    finally:
                        comm.close()
        recon = reconcile_ledger(
            ledger_path,
            min_host_steps=host_steps,
            min_device_runs=host_steps,
            require_output_digest=True,
        )
    return {"ops_verified": len(results), "cycles": results, "ledger": recon}


def _subprocess_worker_task(ledger_path_str, op_dir_str, env_tools, queue):
    try:
        os.environ.update(env_tools)
        os.environ["OPENTSP_OBSERVATION_LOG"] = ledger_path_str
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from opentsp_adapters.observer import HostDeviceLedger, HostExecutionGuard, ObservedDriverFactory
        from tspc.collective_runtime import CollectiveLibrary, CollectiveSpec

        ledger = HostDeviceLedger.from_env()
        assert ledger is not None
        lib = CollectiveLibrary(
            Path(op_dir_str) / "sub_cache",
            tspc_opt=env_tools["TSPC_OPT"],
            tspc_sched=env_tools["TSPC_SCHED"],
            ots_asm=env_tools["OTS_ASM"],
        )
        spec = CollectiveSpec("all_reduce", chips=[1, 0], vectors=2, dtype="f32", profile="ref")
        art = lib.compile(spec)
        art_digest = json.loads(art.read_text())["key"]
        comm = lib.load(art, device_driver=ObservedDriverFactory(ledger, profile="ref", source_digest=art_digest))
        try:
            bufs = tuple(np.full(s, float(i + 1), dtype=np.float32) for i, s in enumerate(spec.input_shapes))
            with HostExecutionGuard(ledger=ledger, strict_math=True, disallow_undeclared_reads=True):
                with ledger.trace_step(
                    "collective_subprocess",
                    input_digest=HostDeviceLedger.digest_arrays({"b0": bufs[0], "b1": bufs[1]}),
                    source_digest=art_digest,
                    expected_chips=2,
                ) as step_ctx:
                    out = comm.invoke(bufs)
                    step_ctx["output_digest"] = HostDeviceLedger.digest_arrays(out.outputs)
            np.testing.assert_allclose(out.outputs[0], np.full(spec.output_shapes[0], 3.0, np.float32))
            queue.put({"pid": os.getpid(), "tid": threading.get_ident(), "cycles": int(out.cycles)})
        finally:
            comm.close()
    except BaseException as exc:
        queue.put({"error": f"{type(exc).__name__}: {exc}"})


def check_cross_thread_and_subprocess_ledger(env_tools):
    from opentsp_adapters.observer import HostDeviceLedger, ObservedDriverFactory, reconcile_ledger
    from tspc.collective_runtime import CollectiveLibrary, CollectiveSpec

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ledger_path = root / "cross_proc.jsonl"
        ledger = HostDeviceLedger(ledger_path)
        thread_out = {}

        def thread_work():
            lib = CollectiveLibrary(
                root / "thread_cache",
                tspc_opt=env_tools["TSPC_OPT"],
                tspc_sched=env_tools["TSPC_SCHED"],
                ots_asm=env_tools["OTS_ASM"],
            )
            spec = CollectiveSpec("all_reduce", chips=[0, 1], vectors=2, dtype="f32", profile="ref")
            art = lib.compile(spec)
            art_digest = json.loads(art.read_text())["key"]
            comm = lib.load(art, device_driver=ObservedDriverFactory(ledger, profile="ref", source_digest=art_digest))
            try:
                bufs = tuple(np.full(s, float(i + 2), dtype=np.float32) for i, s in enumerate(spec.input_shapes))
                with ledger.trace_step(
                    "collective_thread",
                    input_digest="thread",
                    source_digest=art_digest,
                    expected_chips=2,
                ) as step_ctx:
                    out = comm.invoke(bufs)
                    step_ctx["output_digest"] = HostDeviceLedger.digest_arrays(out.outputs)
                thread_out.update(pid=os.getpid(), tid=threading.get_ident(), cycles=int(out.cycles))
            finally:
                comm.close()

        t = threading.Thread(target=thread_work)
        t.start()
        t.join()
        assert thread_out and "tid" in thread_out and thread_out["tid"] != threading.get_ident()

        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_subprocess_worker_task, args=(str(ledger_path), str(root), env_tools, q))
        p.start()
        sub_out = q.get(timeout=120)
        p.join(timeout=30)
        assert p.exitcode == 0 and "error" not in sub_out, sub_out
        assert sub_out["pid"] != os.getpid()

        recon = reconcile_ledger(
            ledger_path,
            min_host_steps=2,
            min_device_runs=2,
            require_pids=[os.getpid(), sub_out["pid"]],
            require_subprocesses=True,
            require_output_digest=True,
        )
        assert len(recon["tids"]) >= 2
        return {"thread": thread_out, "subprocess": sub_out, "ledger": recon}


def _subproc_math_breach(ledger_path_str, queue):
    try:
        os.environ["OPENTSP_OBSERVATION_LOG"] = ledger_path_str
        os.environ["OPENTSP_HOST_GUARD"] = "1"
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from opentsp_adapters.observer import HostDeviceLedger, HostExecutionGuard, HostPolicyViolation, ModelValueTaint

        ledger = HostDeviceLedger.from_env()
        arr = ModelValueTaint.taint_array(np.ones((2, 4), np.float32), source="subproc_activation", ledger=ledger)
        try:
            with HostExecutionGuard.from_env(ledger=ledger):
                _ = arr @ np.ones((4, 2), np.float32)
            queue.put({"code": None})
        except HostPolicyViolation as exc:
            queue.put({"code": exc.code})
    except BaseException as exc:
        queue.put({"error": f"{type(exc).__name__}: {exc}"})


def check_negative_controls_5(env_tools):
    from opentsp_adapters.observer import (
        DispatchAudit,
        HostDeviceLedger,
        HostExecutionGuard,
        HostPolicyViolation,
        ModelValueTaint,
        ObservedDevice,
        authenticate_engine,
        reconcile_ledger,
    )
    from tspc import iss

    verified = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ledger = HostDeviceLedger(root / "neg.jsonl")

        # 1. ENGINE_STUB_DETECTED
        for stub in (SimpleNamespace(LLM=lambda *a, **k: None), MagicMock()):
            try:
                authenticate_engine("vllm", stub, ledger=ledger)
                raise AssertionError("stub engine was accepted")
            except HostPolicyViolation as exc:
                _require_code(exc, "ENGINE_STUB_DETECTED")
        try:
            ObservedDevice(SimpleNamespace(run=lambda **k: {"reason": "done"}), ledger=ledger)
            raise AssertionError("fake device was accepted")
        except HostPolicyViolation as exc:
            _require_code(exc, "ENGINE_STUB_DETECTED")
        verified["ENGINE_STUB_DETECTED"] = True

        # 2. ABSENT_WORKER_TRACE (missing worker + forged unrelated/duplicate rows)
        absent_path = root / "absent.jsonl"
        absent_ledger = HostDeviceLedger(absent_path)
        absent_ledger.record_host_step("sglang", input_digest="untraced_step")
        try:
            reconcile_ledger(absent_path, min_host_steps=1, min_device_runs=1, require_subprocesses=True)
            raise AssertionError("missing worker device trace was accepted")
        except HostPolicyViolation as exc:
            _require_code(exc, "ABSENT_WORKER_TRACE")
        forged_path = root / "forged_ledger.jsonl"
        h_ev = dict(pid=10, tid=1, event="host_step")
        r_ev = dict(pid=20, tid=2, event="device_run", cycles=1, device_class="ISS")
        forged_path.write_text("".join(json.dumps(x) + "\n" for x in ([{**h_ev, "pid": 10 + i} for i in range(3)] + [r_ev] * 3)))
        try:
            reconcile_ledger(forged_path, min_host_steps=3, min_device_runs=3, require_subprocesses=True)
            raise AssertionError("forged unrelated-PID duplicate device trace was accepted")
        except HostPolicyViolation as exc:
            _require_code(exc, "ABSENT_WORKER_TRACE")
        verified["ABSENT_WORKER_TRACE"] = True

        # 3. UNDECLARED_HOST_READ
        raw_sys = iss.load_binding().System("ref", 1)
        obs = ObservedDevice(raw_sys, ledger=ledger)
        try:
            with HostExecutionGuard(ledger=ledger, disallow_undeclared_reads=True):
                obs.read_words(0, 0, 0, 1)
            raise AssertionError("undeclared host read succeeded")
        except HostPolicyViolation as exc:
            _require_code(exc, "UNDECLARED_HOST_READ")
        finally:
            obs.close()
        verified["UNDECLARED_HOST_READ"] = True

        # 4. HOST_MODEL_ARITHMETIC across main thread, worker thread, and spawned subprocess
        def run_math_breach(out_box):
            arr = ModelValueTaint.taint_array(np.ones((2, 4), np.float32), source="activation", ledger=ledger)
            try:
                with HostExecutionGuard(ledger=ledger, strict_math=True):
                    _ = np.matmul(arr, np.ones((4, 2), np.float32))
                out_box["code"] = None
            except HostPolicyViolation as exc:
                out_box["code"] = exc.code

        main_box = {}
        run_math_breach(main_box)
        assert main_box.get("code") == "HOST_MODEL_ARITHMETIC", main_box

        thr_box = {}
        t = threading.Thread(target=run_math_breach, args=(thr_box,))
        t.start()
        t.join()
        assert thr_box.get("code") == "HOST_MODEL_ARITHMETIC", thr_box

        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_subproc_math_breach, args=(str(root / "neg.jsonl"), q))
        p.start()
        sub_box = q.get(timeout=60)
        p.join(timeout=30)
        assert p.exitcode == 0 and sub_box.get("code") == "HOST_MODEL_ARITHMETIC", sub_box
        verified["HOST_MODEL_ARITHMETIC"] = {"main": True, "thread": True, "subprocess": True}

        # 5. UNAUTHORIZED_DATA_DEPENDENT_DISPATCH
        tainted_logits = ModelValueTaint.taint_array(np.array([0.1, 0.9], np.float32), source="logits", ledger=ledger)
        try:
            with DispatchAudit(ledger=ledger) as audit:
                audit.select("dynamic_branch_kernel", condition_value=tainted_logits)
            raise AssertionError("unauthorized data-dependent dispatch succeeded")
        except HostPolicyViolation as exc:
            _require_code(exc, "UNAUTHORIZED_DATA_DEPENDENT_DISPATCH")
        verified["UNAUTHORIZED_DATA_DEPENDENT_DISPATCH"] = True

    return verified


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        ap.add_argument("--" + flag, type=Path, required=True)
    args = ap.parse_args()
    env_tools = {
        "TSPC_IMPORT": str(args.driver),
        "TSPC_OPT": str(args.opt),
        "TSPC_SCHED": str(args.sched),
        "OTS_ASM": os.environ["OTS_ASM"],
    }
    os.environ.update(env_tools)

    report = {
        "core_isolation": check_core_isolation(),
        "direct_non_language": check_direct_non_language(),
        "standalone_collectives": check_standalone_collectives(env_tools),
        "cross_process_ledger": check_cross_thread_and_subprocess_ledger(env_tools),
        "negative_controls": check_negative_controls_5(env_tools),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
