#!/usr/bin/env python3
"""End-to-end verification for optimization ablations, cost accounting, region cache, and isolation."""

import argparse
import json
import os
from pathlib import Path
import resource
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from tspc_layout import candidate_site_root, is_source_root, native_source_root  # noqa: E402
if is_source_root(ROOT) and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import compiler_device_execution as d  # noqa: E402
from compiler_onnx_import_check import model, tensor  # noqa: E402


def compile_ir4_mode(args, profile, raw, *, opt_arg="passes=all", sched_extra=()):
    root = d.invoke(args.driver, ["--format=onnx"], raw)
    cmd = [
        args.opt,
        f"--tspc-machine={profile}",
        "--tsp-semantics",
        "--tsp-structure",
        f"--tsp-optimize={opt_arg}",
        "--tsp-distribute",
        "--tsp-tile",
        "--tsp-schedule",
    ]
    proc = subprocess.run(cmd, input=root, capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(f"tspc-opt failed ({opt_arg}): {proc.stderr.decode(errors='replace')[:800]}")
    return proc.stdout


def compile_and_run_iss(args, profile, g, feeds, *, opt_arg="passes=all", extra_sched=()):
    raw = g.SerializeToString(deterministic=True)
    with TemporaryDirectory(prefix="tspc-opt-iss-") as td:
        td_path = Path(td)
        rep = td_path / "opt_report.json"
        ir4 = compile_ir4_mode(args, profile, raw, opt_arg=f"{opt_arg} report={rep}")
        # Extract native scheduled deployment using compiler_device_execution helpers.
        elf, manifest, info = d.compile_program(args, profile, "selected", raw)
        ref = {o.name: val for o, val in zip(g.graph.output, ReferenceEvaluator(g).run(None, feeds))}
        res = d.execute(profile, elf, manifest, feeds, ref)
        report = json.loads(rep.read_text()) if rep.is_file() else {}
        return {"cycles": int(res["cycles"]), "ir4_bytes": len(ir4), "report": report, **res}


def check_ablation_and_patterns(args):
    """Compare mandatory (poisoned optional), individual pass families, and integrated paths."""
    modes = [
        ("mandatory", "poison-optional=true"),
        ("canonicalize", "passes=canonicalize"),
        ("const-prop", "passes=const-prop"),
        ("cse-dce", "passes=cse-dce"),
        ("layout-simplify", "passes=layout-simplify"),
        ("fuse", "passes=fuse"),
        ("remat", "passes=remat"),
        ("pattern-impl", "passes=pattern-impl"),
        ("integrated", "passes=all"),
    ]

    # Unfamiliar non-LLM DAG embedding RMSNorm-like + SwiGLU-like + multi-branch residual on odd shape [2, 37].
    rng = np.random.default_rng(707)
    x_val = rng.normal(0.0, 0.5, (2, 37)).astype(np.float32)
    g_val = rng.normal(1.0, 0.1, (1, 37)).astype(np.float32)
    w_val = rng.normal(0.0, 0.2, (37, 19)).astype(np.float32)
    b_val = rng.normal(0.0, 0.1, (1, 19)).astype(np.float32)

    eps = np.array([1e-5], dtype=np.float32)
    two = np.array([2.0], dtype=np.float32)
    three = np.array([3.0], dtype=np.float32)

    unfamiliar = model(
        [
            h.make_node("Add", ["c2", "c3"], ["k5"]),
            h.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
            h.make_node("Transpose", ["xt"], ["xid"], perm=[1, 0]),
            h.make_node("Mul", ["xid", "xid"], ["xsq"]),
            h.make_node("ReduceMean", ["xsq", "rm_axes"], ["mean"], keepdims=1),
            h.make_node("Add", ["mean", "eps"], ["meps"]),
            h.make_node("Sqrt", ["meps"], ["rms"]),
            h.make_node("Div", ["xid", "rms"], ["normed"]),
            h.make_node("Mul", ["normed", "gamma"], ["scaled"]),
            h.make_node("MatMul", ["scaled", "w"], ["proj1"]),
            h.make_node("MatMul", ["scaled", "w"], ["proj2"]),
            h.make_node("Add", ["proj1", "bias"], ["lin1"]),
            h.make_node("Add", ["proj2", "bias"], ["lin2"]),
            h.make_node("Sigmoid", ["lin1"], ["sig"]),
            h.make_node("Mul", ["lin1", "sig"], ["swish"]),
            h.make_node("Add", ["swish", "lin2"], ["out_sum"]),
        ],
        [
            tensor("x", [2, 37], T.FLOAT),
            tensor("gamma", [1, 37], T.FLOAT),
            tensor("w", [37, 19], T.FLOAT),
            tensor("bias", [1, 19], T.FLOAT),
        ],
        [
            tensor("out_sum", [2, 19], T.FLOAT),
            tensor("proj1", [2, 19], T.FLOAT),  # Extra observer on MatMul output (must survive!)
        ],
        [
            nh.from_array(np.array([1], dtype=np.int64), "rm_axes"),
            nh.from_array(eps, "eps"),
            nh.from_array(two, "c2"),
            nh.from_array(three, "c3"),
        ],
        version=18,
    )
    raw = unfamiliar.SerializeToString(deterministic=True)
    feeds = {"x": x_val, "gamma": g_val, "w": w_val, "bias": b_val}
    ref_vals = ReferenceEvaluator(unfamiliar).run(None, feeds)

    ablation = {}
    d.invoke(args.driver, ["--format=onnx"], raw)
    for label, opt_arg in modes:
        t0 = time.monotonic()
        with TemporaryDirectory(prefix=f"tspc-ablate-{label}-") as td:
            rep = Path(td) / "report.json"
            ir4 = compile_ir4_mode(args, "mini", raw, opt_arg=f"{opt_arg} report={rep}")
            elapsed = time.monotonic() - t0
            rep_data = json.loads(rep.read_text())
            if label == "mandatory":
                assert rep_data.get("poisoned_optional") is True, rep_data
            def _compare_f32(_, actual, ref):
                np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5, equal_nan=True)

            # Verify full ISS execution using each mode's actual optimization flags.
            elf, manifest, _ = d.compile_program(args, "mini", "base", raw, opt_arg=opt_arg)
            res = d.execute("mini", elf, manifest, feeds, {"out_sum": ref_vals[0], "proj1": ref_vals[1]}, comparator=_compare_f32)
            ablation[label] = {
                "compile_s": round(elapsed, 4),
                "ir4_bytes": len(ir4),
                "operations": len(re.findall(rb"^    %", ir4, re.M)),
                "cycles": int(res["cycles"]),
                "passes_applied": rep_data.get("passes_applied", []),
                "declined": rep_data.get("declined", []),
                "patterns_matched": rep_data.get("patterns_matched", 0),
                "fused_groups": rep_data.get("fused_groups", 0),
            }

    def _compare_f32(_, actual, ref):
        np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5, equal_nan=True)

    # Decline pattern provider explicitly and confirm exact fallback parity.
    decline_ir4 = compile_ir4_mode(args, "mini", raw, opt_arg="passes=all decline-provider=pattern-impl")
    assert b"tsp.opt_stats" in decline_ir4
    elf_dec, man_dec, _ = d.compile_program(args, "mini", "base", raw, opt_arg="passes=all decline-provider=pattern-impl")
    res_dec = d.execute("mini", elf_dec, man_dec, feeds, {"out_sum": ref_vals[0], "proj1": ref_vals[1]}, comparator=_compare_f32)
    ablation["declined_pattern_impl"] = {"cycles": int(res_dec["cycles"]), "ir4_bytes": len(decline_ir4)}
    assert "fuse" in ablation["fuse"]["passes_applied"], ablation["fuse"]
    assert ablation["fuse"]["fused_groups"] >= 1, ablation["fuse"]
    assert "pattern-impl" in ablation["pattern-impl"]["passes_applied"], ablation["pattern-impl"]
    assert ablation["pattern-impl"]["patterns_matched"] >= 1, ablation["pattern-impl"]
    assert ablation["const-prop"]["cycles"] <= ablation["mandatory"]["cycles"], ablation
    assert ablation["remat"]["cycles"] <= ablation["mandatory"]["cycles"], ablation
    # Not the bytes of IR-4: they also count the paging instructions, which a shorter program can need more of.
    assert 0 < ablation["integrated"]["operations"] <= ablation["mandatory"]["operations"], ablation
    assert ablation["integrated"]["cycles"] <= ablation["mandatory"]["cycles"]
    return ablation


def check_mini_transpose_single_kernel(args):
    """Verify mini [3, 129] F32 transpose compiles to 1 kernel (no 51-kernel split)."""
    from tspc import pipeline, tensor as tspc_tensor
    from tspc.contracts import DeploymentConfig
    from tspc.deployment import load
    from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster

    tr = model(
        [h.make_node("Transpose", ["x"], ["y"], perm=[1, 0])],
        [tensor("x", [3, 129], T.FLOAT)],
        [tensor("y", [129, 3], T.FLOAT)],
    )
    x = np.arange(3 * 129, dtype=np.float32).reshape(3, 129)
    ots_asm = os.environ.get("OTS_ASM", "ots-asm")
    # 1. Direct tensor.compile_tensor_program movement verification
    l0 = (
        "module @tr {\n"
        '  func.func @main(%x: tensor<3x129xf32> {opentsp.name = "x", opentsp.role = "runtime"}) -> tensor<129x3xf32> {\n'
        '    %y = "stablehlo.transpose"(%x) <{permutation = array<i64: 1, 0>}> : (tensor<3x129xf32>) -> tensor<129x3xf32>\n'
        "    return %y : tensor<129x3xf32>\n"
        "  }\n"
        "}\n"
    )
    with TemporaryDirectory(prefix="tspc-tr3x129-") as td:
        tdir = Path(td) / "tensor"
        manifest_path = tspc_tensor.compile_tensor_program(
            l0, args.opt, args.sched, ots_asm, work_dir=tdir, profile="mini", output_names=["y"], compilation_mode="auto"
        )
        man = DeploymentManifest.read(manifest_path)
        assert man.data["execution_kind"] == "tensor", (
            f"expected 1-kernel tensor execution for mini 3x129 transpose, got {man.data['execution_kind']} "
            f"with {len(man.data.get('nodes', []))} kernels"
        )
        topo = man.topology()
        adm = admit_cluster(man, range(topo["chips"]), topo, profile="mini")
        cli = BundleLoader(ots_asm).load(adm, lambda _: None)
        try:
            got_t = cli.invoke_replica(0, {"x": x})
            np.testing.assert_array_equal(got_t.outputs["y"], x.T)
        finally:
            cli.close()

        pdir = Path(td) / "pipeline"
        dep = pipeline.compile_onnx(
            tr,
            work_dir=pdir,
            config=DeploymentConfig(profile="mini", ranks=1, stages=1, policy="device-resident", route="auto"),
            tools=(args.opt, args.sched, ots_asm),
        )
        with load(dep) as hdl:
            got = hdl.invoke({"x": x})
            np.testing.assert_array_equal(got.outputs["y"], x.T)
            return {
                "tensor_kind": man.data["execution_kind"],
                "tensor_cycles": int(got_t.cycles),
                "pipeline_route": dep.route,
                "pipeline_cycles": int(got.cycles),
            }


def check_cost_model_and_accounting(args):
    """Verify 13-costs.md EvaluationRequest/Evaluation, ExecutionEnvelope overlap, and negative controls."""
    from tspc import evaluation as E

    req = E.EvaluationRequest(
        program_identity="a" * 64,
        configuration={"profile": "ref", "ranks": 2, "stages": 2},
        target_snapshot="b" * 64,
        scenario_grid=[
            E.Scenario(name="decode_b1", batch_rows=1, token_count=1, context_length=32, state_occupancy=1, distribution="uniform"),
            E.Scenario(name="prefill_32", batch_rows=1, token_count=32, context_length=32, state_occupancy=1, distribution="uniform"),
        ],
        requested_level="E2",
        objective="latency",
        search_limits={"max_candidates": 8},
    )
    ev = E.evaluate_request(
        req,
        work_flops={"decode_b1": 1e9, "prefill_32": 32e9},
        required_bytes={"decode_b1": 1e6, "prefill_32": 4e6},
        peak_rate=1e12,
        peak_bw=1e9,
        group_costs=[
            E.GroupCost(group_id=0, start_cycles=0, duration_cycles=12, resources=("chip0", "vxm0")),
            E.GroupCost(group_id=1, start_cycles=15, duration_cycles=9, resources=("chip1", "vxm1")),
        ],
        transfer_costs=[
            E.TransferCost(edge="0->1", bytes=320 * 4, hops=1, start_cycles=12, duration_cycles=3, resource="c2c_0_1"),
        ],
    )
    # Costs that a caller writes down are no evidence of a schedule.
    assert ev.attained_level == "E1"
    E.verify_evaluation_accounting(ev.to_dict())

    # 13-costs.md worked two-stage overlap check:
    # Serial: 12 + 3 + 9 = 24 us; arrivals [0, 6, 12, 18] meeting 32 us -> 1 serial vs 2 pipelined.
    serial_env = E.build_execution_envelope(
        program_identity="a" * 64,
        target_sha256="b" * 64,
        scheduler_policy="serial",
        credits={"stage0": 1, "stage1": 1},
        transfer_modes=("c2c",),
        variant_combination=("default",),
        population="synthetic_2stage",
        stage_durations=[12, 9],
        transfer_duration=3,
        independent_resources=False,
        max_inflight=1,
    )
    pipe_env = E.build_execution_envelope(
        program_identity="a" * 64,
        target_sha256="b" * 64,
        scheduler_policy="pipelined",
        credits={"stage0": 2, "stage1": 2},
        transfer_modes=("c2c",),
        variant_combination=("default",),
        population="synthetic_2stage",
        stage_durations=[12, 9],
        transfer_duration=3,
        independent_resources=True,
        max_inflight=2,
    )
    assert serial_env.initiation_interval == 24 and not serial_env.initiation_interval_proved
    assert pipe_env.initiation_interval == 12 and pipe_env.initiation_interval_proved
    s_rep = E.replay_envelope_arrivals(serial_env, [0, 6, 12, 18], deadline=32)
    p_rep = E.replay_envelope_arrivals(pipe_env, [0, 6, 12, 18], deadline=32)
    assert s_rep["responses"] == [24, 42, 60, 78] and s_rep["meeting_deadline"] == 1
    assert p_rep["meeting_deadline"] == 2 and p_rep["responses"] == [24, 30, 36, 42]

    # Chapter 13 Validation Negative Controls: every one MUST fail accounting checks!
    controls_killed = []

    # (1) Corrupt cache / envelope digest
    bad_key = ev.to_dict()
    bad_key["envelope"]["envelope_digest"] = "0" * 64
    try:
        E.verify_evaluation_accounting(bad_key)
        raise AssertionError("corrupt envelope digest passed")
    except ValueError:
        controls_killed.append("corrupt_cache_key")

    # (2) Double-count overlapped transfer / summed chip durations
    bad_overlap = ev.to_dict()
    bad_overlap["elapsed_span_cycles"] = 27
    bad_overlap["overlap_double_counted"] = True
    try:
        E.verify_evaluation_accounting(bad_overlap)
        raise AssertionError("double-counted overlap passed")
    except ValueError:
        controls_killed.append("double_counted_overlap")

    # (3) Replace missing scenario with zero
    bad_zero = ev.to_dict()
    bad_zero["scenario_costs"]["decode_b1"] = 0
    try:
        E.verify_evaluation_accounting(bad_zero)
        raise AssertionError("zeroed missing scenario passed")
    except ValueError:
        controls_killed.append("zero_missing_scenario")

    # (4) E3 ISS claiming hardware service verdict
    bad_hw = ev.to_dict()
    bad_hw["attained_level"] = "E3"
    bad_hw["evidence_domain"] = "ISS"
    bad_hw["hardware_claim"] = True
    try:
        E.verify_evaluation_accounting(bad_hw)
        raise AssertionError("ISS hardware claim passed")
    except ValueError:
        controls_killed.append("iss_as_hardware")

    # (5) Boolean overlap flag claiming proved initiation interval without reservation proof
    try:
        E.build_execution_envelope(
            program_identity="a" * 64,
            target_sha256="b" * 64,
            scheduler_policy="serial",
            credits={"stage0": 1},
            transfer_modes=("c2c",),
            variant_combination=("default",),
            population="bad",
            stage_durations=[12, 9],
            transfer_duration=3,
            independent_resources=False,
            max_inflight=1,
            claim_proved_overlap=True,
        )
        raise AssertionError("unproved overlap claim accepted")
    except ValueError:
        controls_killed.append("unproved_overlap_claim")

    # (6) evaluate_request cannot fabricate E3/ISS executed status
    from tspc import pipeline
    from tspc.contracts import DeploymentConfig

    graph = model(
        [h.make_node("Mul", ["x", "y"], ["p"]), h.make_node("Add", ["p", "x"], ["out"])],
        [tensor("x", [2, 37], T.FLOAT), tensor("y", [2, 37], T.FLOAT)],
        [tensor("out", [2, 37], T.FLOAT)],
    )
    with TemporaryDirectory(prefix="tspc-opt-") as td:
        dep = pipeline.compile_onnx(
            graph, work_dir=Path(td) / "work", config=DeploymentConfig(profile="mini"),
            tools=(args.opt, args.sched, os.environ["OTS_ASM"]),
        )
        compiled = E.evaluate(dep)
        req_e3 = E.EvaluationRequest(
            program_identity=compiled["source"],
            configuration={"profile": "mini"},
            target_snapshot=compiled["machine"],
            scenario_grid=[E.Scenario(name="example")],
            requested_level="E3",
        )
        ev_e3 = E.evaluate_request(
            req_e3,
            work_flops={"example": 1e6},
            required_bytes={"example": 1e3},
            peak_rate=1e12,
            peak_bw=1e9,
            deployment=dep,
        )
        assert ev_e3.attained_level == "E2", ev_e3.attained_level
        assert ev_e3.evidence_domain == "scheduled", ev_e3.evidence_domain
        assert ev_e3.elapsed_span_cycles == compiled["cycles"], ev_e3
        assert E.verify_evaluation_accounting(ev_e3.to_dict(), deployment=dep)
        # (6b) The same claim without its artifact, or with other costs than the artifact's, is refused.
        record = ev_e3.to_dict()
        for forged, artifact in (
            (record, None),
            ({**ev.to_dict(), "attained_level": "E2"}, None),
            ({**ev.to_dict(), "attained_level": "E2", "deployment": dep.identity}, dep),
            ({**record, "elapsed_span_cycles": 1}, dep),
        ):
            try:
                E.verify_evaluation_accounting(forged, deployment=artifact)
            except ValueError:
                continue
            raise AssertionError("level E2 accepted without the schedule of its artifact")
        controls_killed.append("e2_without_artifact")
    try:
        E.evaluate_request(
            req_e3,
            work_flops={"example": 1e6},
            required_bytes={"example": 1e3},
            peak_rate=1e12,
            peak_bw=1e9,
            group_costs=[E.GroupCost(0, 0, 100)],
            transfer_costs=[],
            evidence_domain="ISS",
        )
        raise AssertionError("estimate stamped as ISS")
    except ValueError:
        controls_killed.append("estimate_as_iss")

    # (7) understated elapsed_span_cycles rejected
    bad_span = ev_e3.to_dict()
    bad_span["elapsed_span_cycles"] = 1
    try:
        E.verify_evaluation_accounting(bad_span)
        raise AssertionError("understated elapsed_span_cycles passed")
    except ValueError:
        controls_killed.append("understated_elapsed_span")

    # (8) Mixed credits {"stage0": 2, "stage1": 1} cannot claim proved overlap
    mixed_cred = ev.to_dict()
    mixed_cred_env = E.build_execution_envelope(
        program_identity="a" * 64,
        target_sha256="b" * 64,
        scheduler_policy="pipelined",
        credits={"stage0": 2, "stage1": 1},
        transfer_modes=("c2c",),
        variant_combination=("default",),
        population="bad_mixed",
        stage_durations=[12, 9],
        transfer_duration=3,
        independent_resources=True,
        max_inflight=2,
    ).to_dict()
    mixed_cred["envelope"] = mixed_cred_env
    try:
        E.verify_evaluation_accounting(mixed_cred)
        raise AssertionError("mixed-credit proved overlap passed")
    except ValueError:
        controls_killed.append("mixed_credit_overlap_claim")

    # (9) Bottleneck transfer_duration bounds initiation_interval
    xfer_bottleneck = E.build_execution_envelope(
        program_identity="a" * 64,
        target_sha256="b" * 64,
        scheduler_policy="pipelined",
        credits={"stage0": 2, "stage1": 2},
        transfer_modes=("c2c",),
        variant_combination=("default",),
        population="xfer_bound",
        stage_durations=[12, 9],
        transfer_duration=20,
        independent_resources=True,
        max_inflight=2,
    )
    assert xfer_bottleneck.initiation_interval == 20, xfer_bottleneck

    return {"controls_killed": controls_killed, "serial_responses": s_rep["responses"], "pipe_responses": p_rep["responses"]}


def check_region_cache_and_concurrency():
    """Verify 07-optimization.md RegionCache key sensitivity, cancellation safety, and relocation."""
    from tspc.artifact_cache import RegionCache, region_cache_key

    base_desc = {
        "canonical_structure": "sha256:struct1",
        "ports": [("x", [1, 16], "f32", "data"), ("y", [1, 16], "f32", "data")],
        "constants": "sha256:const1",
        "numerical_policy": "strict",
        "guard": "none",
        "distribution": "local",
        "layout": "row",
        "provider": "mandatory",
        "toolchain": "tc1",
        "target_sha256": "tgt1",
        "timing_digest": "time1",
    }
    k0 = region_cache_key(**base_desc)
    perturbations = {
        "numerical_policy": "fast",
        "ports": [("y", [1, 16], "f32", "data"), ("x", [1, 16], "f32", "data")],
        "provider": "declined",
        "canonical_structure": "sha256:struct2",
        "timing_digest": "time2",
    }
    for field, val in perturbations.items():
        alt = dict(base_desc, **{field: val})
        assert region_cache_key(**alt) != k0, f"region_cache_key ignored {field}"
    assert region_cache_key(**base_desc, region_id="r0") != region_cache_key(**base_desc, region_id="r1")

    with TemporaryDirectory(prefix="tspc-rcache-") as td:
        root_a = Path(td) / "cache_a"
        root_b = Path(td) / "cache_b"
        rc = RegionCache(root_a, max_entries=8)
        calls = 0

        def build_ok(dpath):
            nonlocal calls
            calls += 1
            (dpath / "region.json").write_text(json.dumps({"key": k0, "ok": True}))

        def validate_ok(idx):
            data = json.loads(idx.read_text())
            if data.get("key") != k0 or not data.get("ok"):
                raise ValueError("corrupt region cache entry")

        p1 = rc.get_or_build(k0, "region.json", build_ok, validate_ok)
        p2 = rc.get_or_build(k0, "region.json", build_ok, validate_ok)
        assert p1 == p2 and calls == 1

        # Cancellation / failed build leaves ZERO cache entries behind.
        k_fail = region_cache_key(**dict(base_desc, guard="fail"))
        try:
            rc.get_or_build(k_fail, "region.json", lambda d: (_ for _ in ()).throw(RuntimeError("cancelled")), validate_ok)
            raise AssertionError("cancelled build unexpectedly published")
        except RuntimeError:
            pass
        assert not (root_a / k_fail).exists()
        assert not list(root_a.glob(".building-*"))

        # Relocate cache directory and reopen safely.
        root_a.rename(root_b)
        rc2 = RegionCache(root_b, max_entries=8)
        p3 = rc2.get_or_build(k0, "region.json", build_ok, validate_ok)
        assert p3.is_file() and calls == 1

        # Verify BoundedRegionCompiler compiles multiple regions concurrently under cap.
        from tspc.artifact_cache import BoundedRegionCompiler

        brc = BoundedRegionCompiler(rc2, max_workers=2)
        regs = [
            {"key": region_cache_key(**dict(base_desc, guard=f"g{i}")), "id": i}
            for i in range(4)
        ]

        def build_reg(dpath, reg):
            (dpath / "region.json").write_text(json.dumps({"id": reg["id"], "ok": True}))

        def val_reg(idx, reg):
            if json.loads(idx.read_text()).get("id") != reg["id"]:
                raise ValueError("mismatched region entry")

        compiled = brc.compile_regions(regs, build_reg, val_reg)
        assert len(compiled) == 4 and all(p.is_file() for p in compiled)
    return {"keys_checked": len(perturbations) + 1, "relocated_hit": True, "bounded_compiled": 4}


def check_isolation_and_no_model_packages(args):
    """Verify native compilation runs with zero opentsp_models / torch / transformers dependencies."""
    # Static audit over C++ compiler & core Python compiler modules.
    forbidden_native = ("opentsp_models", "qwen", "deepseek", "kimi", "mixtral", "gemma")
    py_core = [
        "artifact_cache.py", "runtime_authority.py", "compilation.py", "coordinator.py",
        "decoder.py", "deployment.py", "distribution.py", "evaluation.py",
        "graph.py", "hlo_adapter.py", "loader.py", "native_pipeline.py",
        "onnx.py", "pipeline.py", "runtime.py", "semantic.py",
        "specialization.py", "staged.py", "tensor.py", "workloads.py",
    ]
    site_root = candidate_site_root(TESTS)
    native_root = native_source_root(TESTS)
    comp_dir = native_root / "compiler"
    assert comp_dir.is_dir(), f"missing native compiler directory: {comp_dir}"
    native_files = sorted(f for f in comp_dir.rglob("*") if f.is_file() and f.suffix in (".h", ".cpp", ".td"))
    assert native_files, f"no native compiler files found under {comp_dir}"
    checked = 0
    for f in native_files:
        checked += 1
        low = f.read_text(errors="ignore").lower()
        for pat in forbidden_native:
            assert pat not in low, f"model reference {pat!r} in native C++ file {f}"
    for name in py_core:
        f = site_root / "tspc" / name
        assert f.is_file(), f"missing core runtime module: {f}"
        checked += 1
        text = f.read_text(errors="ignore")
        low = text.lower()
        for pat in ("qwen", "deepseek", "kimi", "mixtral", "gemma"):
            assert pat not in low, f"model reference {pat!r} in {f}"
        assert "opentsp_models" not in text, f"opentsp_models imported in core module {f}"

    # Subprocess execution with opentsp_models / torch completely blocked.
    code = f"""
import sys
class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'transformers') or fullname.startswith('opentsp_models'):
            raise ModuleNotFoundError('blocked by isolation check: ' + fullname)
sys.meta_path.insert(0, Blocker())
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from onnx import TensorProto as T, helper as h
from tspc import evaluation, pipeline, artifact_cache
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
g = h.make_model(h.make_graph([h.make_node('Add', ['x', 'y'], ['z'])], 'iso',
    [h.make_tensor_value_info('x', T.FLOAT, [1, 16]), h.make_tensor_value_info('y', T.FLOAT, [1, 16])],
    [h.make_tensor_value_info('z', T.FLOAT, [1, 16])]), opset_imports=[h.make_opsetid('', 18)])
with TemporaryDirectory() as td:
    dep = pipeline.compile_onnx(g, work_dir=td, config=DeploymentConfig(profile='mini'),
                                tools=({str(args.opt)!r}, {str(args.sched)!r}, {os.environ.get('OTS_ASM', 'ots-asm')!r}))
    x = np.ones((1, 16), np.float32)
    y = np.full((1, 16), 2.0, np.float32)
    with load(dep) as hdl:
        res = hdl.invoke({{'x': x, 'y': y}})
        np.testing.assert_array_equal(res.outputs['z'], x + y)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"model-blocked subprocess failed:\n{proc.stderr}"
    return {"files_audited": checked, "subprocess_isolated": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--opt", required=True)
    ap.add_argument("--sched", required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    from optimization_history_check import verify_new_compositions

    out = {
        "ablation": check_ablation_and_patterns(args),
        "mini_transpose_3x129": check_mini_transpose_single_kernel(args),
        "cost_model": check_cost_model_and_accounting(args),
        "region_cache": check_region_cache_and_concurrency(),
        "isolation": check_isolation_and_no_model_packages(args),
        "gap_compositions": verify_new_compositions(args),
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(out, indent=2) + "\n")
    print("Optimization, cost-model, cache, and isolation checks passed")


if __name__ == "__main__":
    main()
