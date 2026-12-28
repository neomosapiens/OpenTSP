"""PP16 qualification contract, DeviceIO boundary, and negative-control checks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import numpy as np

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from tspc_layout import candidate_site_root, is_source_root, native_source_root  # noqa: E402
if is_source_root(ROOT) and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _check_rows1_device_io_crossing_16(ots_asm: str) -> dict:
    """Verify rows=1 hybrid greedy decoder passes DeviceIO strictly across 16-token page boundaries."""
    import torch
    from opentsp_adapters.compiled_chip import CompiledChip
    from opentsp_vllm.contracts import PlanRequest
    from qwen35_device_io import DeviceIO, verify_io
    from qwen35_vllm_validation import guard_host_dispatch
    from tspc import pipeline
    from tspc.contracts import DeploymentConfig
    from tspc.decoder import DecoderSpec
    from tspc.model_binding import write_binding
    from opentsp_models import qwen3_5 as Q
    from tspc.quantization import QuantizationSpec
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_checkpoint, prepare_checkpoint

    cfg = Q.Config({
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "intermediate_size": 32,
        "vocab_size": 32,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 2,
        "tie_word_embeddings": True,
        "max_position_embeddings": 64,
        "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5, "rope_theta": 10000.0},
    })
    rng = np.random.default_rng(7)
    specs = Q.arg_specs(cfg, 1, 4, 64, 3)
    tensors, act_scales = {}, {}
    for name, shape, dtype, role in specs:
        if role != "weight":
            continue
        if name.startswith("l") and name.endswith("_dt_bias"):
            tensors[name] = rng.normal(0.0, 0.05, shape).astype(np.float32)
        elif name.startswith("l") and name.endswith("_A_log"):
            tensors[name] = np.zeros(shape, np.float32)
        else:
            tensors[name] = rng.normal(0.0, 0.05, shape).astype(np.float32)
        if dtype == "f16" and len(shape) == 2 and name != "wte":
            act_scales[name] = None

    qspec = QuantizationSpec(
        version=2,
        weight_bits=4,
        activation_bits=8,
        resident_weight_bits=8,
        accumulator_bits=32,
        group_size=8,
        group_axis=1,
        scheme="symmetric",
        activation="dynamic_symmetric_per_row",
        activation_scaling="square_rsqrt_f32",
        rounding="nearest_even",
        packing="signed_low_even_nibble_v1",
        scale_dtype="f32",
    )

    with TemporaryDirectory(prefix="tspc-qwen-rows1-") as td:
        work = Path(td)
        raw_cp = work / "raw_cp"
        pkg_dir = work / "pkg"
        bundle_dir = work / "bundle"
        prepare_checkpoint(raw_cp, tensors, act_scales, qspec, provenance={"source": "unit"}, exception_dtypes={"wte": "f16"})
        tok_payload = json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {str(i): i for i in range(32)}, "merges": []}}).encode()
        tok_cfg_payload = json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}).encode()
        package_checkpoint(
            QuantizedCheckpoint(raw_cp),
            pkg_dir,
            {
                "config.json": json.dumps(cfg.to_json()).encode(),
                "tokenizer.json": tok_payload,
                "tokenizer_config.json": tok_cfg_payload,
            },
        )
        cp = QuantizedCheckpoint(pkg_dir)
        dec = DecoderSpec(
            cfg.layers, cfg.vocab, 64, 3, 32,
            output_mode="greedy_id", derived_weights=("rope_cos_table", "rope_sin_table"),
        )
        step = Q.Step(
            cfg, dec.rows, dec.slots // dec.page_size, dec.slots, dec.sequence_slots,
            quantization=cp.spec, precision_exceptions={"wte": "f16"},
            input_mode="token_ids", context_bound=dec.context, vocab_argmax=True,
        )
        dtypes = {"i32": torch.int32, "f32": torch.float32, "f16": torch.float16, "i8": torch.int8}
        examples = [torch.empty(shape, dtype=dtypes[dt], device="meta") for _, shape, dt, _ in step.specs]
        cfg_dep = DeploymentConfig(profile="ref", ranks=2, stages=2)
        dep_path = pipeline.compile_fx(step, step.specs, examples, work_dir=bundle_dir, config=cfg_dep, decoder=dec, weights=cp)
        write_binding(bundle_dir, json.loads(dep_path.read_text()), cfg)

        chip = CompiledChip(dep_path, pkg_dir, ots_asm=ots_asm)
        steps_io = []
        forbidden_calls = []
        try:
            chip.load_model(str(pkg_dir))
            (stage,) = chip._replica.program.stages
            stage.runtime.sys = DeviceIO(stage.runtime)
            tokens = [1] * 18
            for pos in range(18):
                pages = [1] if pos < 16 else [1, 2]
                plan = chip.plan_step([PlanRequest("r0", tokens[: pos + 1], pages, pos, 1)])
                stage.runtime.sys.begin(pos)
                with guard_host_dispatch(forbidden_calls):
                    res = chip.step(plan)
                io = stage.runtime.sys.finish()
                assert res.logits is None and res.sampled_token_ids.shape == (1,) and res.cycles > 0
                steps_io.append({"position": pos, "host_io": io})
            verify_io(steps_io)
            assert not forbidden_calls
            return {"steps": len(steps_io), "cycles": int(res.cycles), "input_words": steps_io[0]["host_io"]["input_words"]}
        finally:
            chip.close()


def _check_observed_device_device_io_compat() -> dict:
    """Verify ObservedDevice exposes ISS activity/chip attrs for DeviceIO composition."""
    from opentsp_adapters.observer import HostDeviceLedger, ObservedDriverFactory
    from qwen35_device_io import DeviceIO

    with TemporaryDirectory(prefix="tspc-qwen-obs-") as td:
        ledger = HostDeviceLedger(Path(td) / "obs.jsonl")
        factory = ObservedDriverFactory(ledger, profile="ref")
        obs_dev = factory("ref", [0])
        try:
            assert obs_dev.chips == 1
            obs_dev.set_activity_counting(True)
            assert obs_dev.activity_issued(0) == 0
            h = NS(slices=[0, 1, 2, 3], addr=8)
            rt = NS(
                sys=obs_dev,
                results=[(0, h)],
                machine=NS(vlanes=320),
                patches=[[]],
                views=[NS(args=[(0, h)], runtime=[], gmaps=[])],
            )
            dio = DeviceIO(rt)
            assert dio.chips == 1
            assert dio.activity_issued(0) == 0
            return {"chips": obs_dev.chips, "activity_issued_0": obs_dev.activity_issued(0)}
        finally:
            obs_dev.close()


def _check_no_model_name_dispatch() -> dict:
    """Verify core compiler and runtime contain zero Qwen-specific branches or names."""
    site_root = candidate_site_root(TESTS)
    native_root = native_source_root(TESTS)
    native_targets = (native_root / "compiler" / "lib", native_root / "compiler" / "tools")
    py_names = ("decoder.py", "pipeline.py", "loader.py", "runtime.py", "deployment.py")
    py_targets = [site_root / "tspc" / name for name in py_names]
    missing = [str(p) for p in py_targets if not p.is_file()]
    assert not missing, f"missing required runtime files: {missing}"
    native_files = []
    for target in native_targets:
        assert target.is_dir(), f"missing native compiler directory: {target}"
        found = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix in (".h", ".cpp", ".td", ".py"))
        assert found, f"no native compiler files found under {target}"
        native_files.extend(found)
    files = [*native_files, *py_targets]
    hits = [str(f) for f in files if "qwen" in f.read_text(errors="ignore").lower()]
    assert not hits, f"unexpected model-name references in compiler/runtime: {hits}"
    return {"checked_files": len(files), "hits": 0}


def _check_receipt_readers_and_controls() -> dict:
    """Verify portable campaign readers, synthetic fixture, host sampling guard, and 35+ mutations."""
    import qwen35_campaign_verify as cv
    from qwen35_vllm_validation import guard_host_dispatch

    # Confirm guard_host_dispatch blocks host matrix ops in called frames and np.argmax.
    calls = []
    a = np.ones((2, 2), np.float32)

    def _called_matmul():
        return a @ a

    try:
        with guard_host_dispatch(calls):
            _called_matmul()
    except AssertionError as exc:
        assert "online host model operation" in str(exc), exc
    else:
        raise AssertionError("guard_host_dispatch failed to catch host matmul")
    try:
        with guard_host_dispatch(calls):
            _ = np.argmax(a)
    except AssertionError as exc:
        assert "online host model operation" in str(exc), exc
    else:
        raise AssertionError("guard_host_dispatch failed to catch np.argmax")

    with TemporaryDirectory(prefix="tspc-qwen-synth-") as td:
        tmp = Path(td)
        receipts, base = cv.build_synthetic_campaign(tmp, src_root=ROOT, tests_root=TESTS)
        summary = cv.verify_campaign_directory(receipts, base, src_root=ROOT, tests_root=TESTS)
        mut_res = cv.run_mutations(receipts, base, src_root=ROOT, tests_root=TESTS)

        # Explicitly verify substituted reference with high aggregate quality still fails.
        qpath = base / "reference-v3-reporting-2a3472d" / "quality.json"
        saved_q = qpath.read_bytes()
        try:
            qdata = json.loads(saved_q)
            qdata["quality"] = {"teacher_forced_greedy_agreement": 0.95, "mean_next_token_nll_increase": 0.001}
            qpath.write_text(json.dumps(qdata))
            try:
                cv.verify_campaign_directory(receipts, base, src_root=ROOT, tests_root=TESTS)
            except (ValueError, AssertionError) as exc:
                assert "identity mismatch" in str(exc) or "hash mismatch" in str(exc), exc
            else:
                raise AssertionError("substituted reference accepted despite mismatched digest")
        finally:
            qpath.write_bytes(saved_q)

        return {
            "synthetic_summary": {"prefixes": summary["prefixes"], "public_steps": summary["public_steps"]},
            "mutants_killed": mut_res["mutants_killed"],
            "substituted_high_quality_ref_rejected": True,
        }


def _check_frozen_legacy14_evidence(ev_base: Path | None = None) -> dict:
    """Verify legacy 14-group evidence remains valid and strictly rejected by generated_trace."""
    from opentsp_adapters.campaign_verify import verify_legacy_separation
    from qwen35_generated import generated_trace

    if ev_base is None:
        env_dir = os.environ.get("OPENTSP_LEGACY14_EVIDENCE_DIR", "").strip()
        if not env_dir:
            raise FileNotFoundError(
                "the archived 14-group evidence is missing: pass --legacy-evidence-dir or set OPENTSP_LEGACY14_EVIDENCE_DIR"
            )
        ev_base = Path(env_dir)
    report_path = ev_base / "final-8616a15-campaign" / "full-realization" / "report.json"
    policy_path = ev_base / "final-policy-g8-mixed.json"
    missing = [str(path) for path in (report_path, policy_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"the archived 14-group evidence is missing: {', '.join(missing)}")
    legacy = json.loads(report_path.read_text())
    policy = json.loads(policy_path.read_text())
    return {"source": "external_archive", **verify_legacy_separation(legacy, policy, generated_trace)}


def _scan_s3_unread_overwrites(stage_json_path: Path, bank1_base: int) -> list:
    """Detect bank-1 s3 mask slots overwritten while an earlier s3 read is still pending."""
    stage = json.loads(stage_json_path.read_text())
    hazards = []
    for chip_idx, chip in enumerate(stage.get("chip", [])):
        arg_cells = {
            (sl, chip_arg["home"]["addr"])
            for chip_arg in chip.get("args", [])
            for sl in chip_arg["home"]["slices"]
        }
        ots_lines = (stage_json_path.parent / chip["ots"]).read_text().splitlines()
        cur_cycle = -1
        last_select_cycle = -1
        for line in ots_lines:
            mc = re.match(r"bundle @cycle=(\d+)", line)
            if mc:
                cur_cycle = int(mc.group(1))
            elif "select.i8" in line:
                last_select_cycle = max(last_select_cycle, cur_cycle)
        if last_select_cycle < 0:
            continue
        cur_cycle = -1
        events: dict[tuple[int, int], list[tuple[int, str]]] = {}
        for line in ots_lines:
            mc = re.match(r"bundle @cycle=(\d+)", line)
            if mc:
                cur_cycle = int(mc.group(1))
                if cur_cycle > last_select_cycle + 20:
                    break
                continue
            mm = re.search(r"MEM\[(\d+)\]:\s*(read|write)\s+0x([0-9a-fA-F]+)", line)
            if mm:
                s, op, addr = int(mm.group(1)), mm.group(2), int(mm.group(3), 16)
                if addr >= bank1_base and (s, addr) not in arg_cells:
                    events.setdefault((s, addr), []).append((cur_cycle, op))
        for (s, addr), evs in sorted(events.items()):
            if s % 4 != 3:
                continue
            e0 = events.get((s - 3, addr), [])
            for idx in range(len(evs) - 2):
                c1, op1 = evs[idx]
                c2, op2 = evs[idx + 1]
                c3, op3 = evs[idx + 2]
                if op1 == "write" and op2 == "write" and op3 == "read":
                    if not any(op == "read" and c1 <= cyc <= c2 for cyc, op in e0):
                        hazards.append((chip_idx, s, hex(addr), c1, c2, c3))
    return hazards


def _check_indexed_rows_mask_reuse(opt_bin: str, sched_bin: str, ots_asm: str) -> dict:
    """Regression check: partial-slice select.i8 reads must pin all 4 mask slices against reuse."""
    from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
    from tspc.tensor import compile_tensor_program

    rows, cols = 20480, 64  # 64 chunks of 320 rows -> exercises freeWords mask reuse across chunks
    rng = np.random.default_rng(6605)
    # Distinct non-zero f16 rows so any wrong-row or summed-row lookup is immediately detected.
    table = (rng.normal(0.0, 1.0, (rows, cols))).astype(np.float16)
    l0 = f"""module @indexed_rows_mask_reuse {{
  func.func private @read_rows_0(%table: tensor<{rows}x{cols}xf16>, %indices: tensor<1xi32>) -> tensor<1x{cols}xf16> {{
    %v0 = stablehlo.constant dense<0> : tensor<i32>
    %v1 = stablehlo.broadcast_in_dim %v0, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %v2 = stablehlo.compare LT, %indices, %v1, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %v3 = stablehlo.constant dense<{rows}> : tensor<i32>
    %v4 = stablehlo.broadcast_in_dim %v3, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %v5 = stablehlo.add %indices, %v4 : tensor<1xi32>
    %v6 = stablehlo.select %v2, %v5, %indices : tensor<1xi1>, tensor<1xi32>
    %v7 = stablehlo.reshape %v6 : (tensor<1xi32>) -> tensor<1x1xi32>
    %v8 = "stablehlo.gather"(%table, %v7) {{
      dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0],
        start_index_map = [0], index_vector_dim = 1>,
      slice_sizes = array<i64: 1, {cols}>, indices_are_sorted = false
    }} : (tensor<{rows}x{cols}xf16>, tensor<1x1xi32>) -> tensor<1x{cols}xf16>
    return %v8 : tensor<1x{cols}xf16>
  }}
  func.func @main(
      %idx: tensor<1xi32> {{opentsp.role = "runtime", opentsp.name = "idx"}},
      %table: tensor<{rows}x{cols}xf16> {{opentsp.role = "weight", opentsp.name = "table"}}) -> tensor<1x{cols}xf32> {{
    %v8 = "stablehlo.composite"(%table, %idx) {{
      name = "opentsp.read_rows",
      composite_attributes = {{}},
      decomposition = @read_rows_0,
      version = 1 : i32
    }} : (tensor<{rows}x{cols}xf16>, tensor<1xi32>) -> tensor<1x{cols}xf16>
    %v9 = stablehlo.convert %v8 : (tensor<1x{cols}xf16>) -> tensor<1x{cols}xf32>
    return %v9 : tensor<1x{cols}xf32>
  }}
}}"""
    with TemporaryDirectory(prefix="tspc-qwen-maskreuse-") as td:
        work = Path(td)
        dep_path = compile_tensor_program(
            l0, opt_bin, sched_bin, ots_asm,
            work_dir=work, profile="test/w15", output_names=["row"],
            chip_budget=1, weight_banks=2, compilation_mode="optimized",
        )
        hazards = []
        for st_path in sorted(work.rglob("stage.json")):
            hazards.extend(_scan_s3_unread_overwrites(st_path, bank1_base=0x4000))
        assert not hazards, f"unread s3 mask overwrite hazards detected: {hazards[:5]}"

        manifest = DeploymentManifest.read(dep_path)
        cluster = BundleLoader(ots_asm).load(
            admit_cluster(manifest, range(manifest.topology()["chips"]), manifest.topology()),
            {"table": table}.__getitem__,
        )
        try:
            probe_tokens = [k * 320 + 205 for k in range(rows // 320)]  # includes 5965 and 6605
            for tok in probe_tokens:
                res = cluster.invoke_replica(0, {"idx": np.array([tok], dtype=np.int32)})
                actual = res.outputs["row"].reshape(cols)
                expected = table[tok].astype(np.float32)
                np.testing.assert_array_equal(
                    actual.view(np.uint32), expected.view(np.uint32),
                    err_msg=f"indexed_rows lookup corrupted for token {tok} (chunk {tok // 320})",
                )
            return {"rows": rows, "cols": cols, "probed": len(probe_tokens), "s3_hazards": 0}
        finally:
            cluster.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", default=os.environ.get("TSPC_IMPORT"))
    parser.add_argument("--opt", default=os.environ.get("TSPC_OPT"))
    parser.add_argument("--sched", default=os.environ.get("TSPC_SCHED"))
    parser.add_argument("--asm", default=os.environ.get("OTS_ASM"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--legacy-evidence-dir",
        type=Path,
        default=Path(os.environ["OPENTSP_LEGACY14_EVIDENCE_DIR"]) if os.environ.get("OPENTSP_LEGACY14_EVIDENCE_DIR") else None,
    )
    args = parser.parse_args()
    if args.driver:
        os.environ["TSPC_IMPORT"] = str(args.driver)
    if args.opt:
        os.environ["TSPC_OPT"] = str(args.opt)
    if args.sched:
        os.environ["TSPC_SCHED"] = str(args.sched)
    ots_asm = args.asm or os.environ.get("OTS_ASM")
    if not ots_asm:
        raise RuntimeError("OTS_ASM must be set or passed via --asm")
    os.environ["OTS_ASM"] = str(ots_asm)

    opt_bin = args.opt or os.environ.get("TSPC_OPT")
    sched_bin = args.sched or os.environ.get("TSPC_SCHED")
    if not (opt_bin and sched_bin):
        raise RuntimeError("TSPC_OPT and TSPC_SCHED must be set or passed via --opt/--sched")

    rows1 = _check_rows1_device_io_crossing_16(str(ots_asm))
    mask_reuse = _check_indexed_rows_mask_reuse(str(opt_bin), str(sched_bin), str(ots_asm))
    obs_compat = _check_observed_device_device_io_compat()
    no_model_name = _check_no_model_name_dispatch()
    readers = _check_receipt_readers_and_controls()
    legacy14 = _check_frozen_legacy14_evidence(args.legacy_evidence_dir)
    passed = bool(
        rows1["steps"] == 18
        and rows1["cycles"] > 0
        and mask_reuse["s3_hazards"] == 0
        and obs_compat["chips"] == 1
        and no_model_name["hits"] == 0
        and readers["mutants_killed"] >= 41
        and readers["substituted_high_quality_ref_rejected"] is True
        and legacy14.get("verified") is True
    )
    if not passed:
        raise AssertionError("one or more PP16 qualification checks failed verification")
    report = {
        "rows1_device_io_crossing_16": rows1,
        "indexed_rows_mask_reuse": mask_reuse,
        "observed_device_device_io_compat": obs_compat,
        "no_model_name_dispatch": no_model_name,
        "separate_receipt_readers_and_controls": readers,
        "frozen_legacy14_evidence": legacy14,
        "passed": passed,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
