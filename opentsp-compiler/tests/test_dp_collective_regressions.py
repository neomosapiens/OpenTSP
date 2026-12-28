"""Regression suite for DP/collective invariants and collective preload admission."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from ledger_tampering import check_tampering  # noqa: E402


def _reference_digests(base: Path) -> dict:
    reference = base / "reference-v3-reporting-2a3472d"
    return {
        **{name: sha256((reference / name).read_bytes()).hexdigest() for name in ("quality.json", "quantized.npz")},
        "2026-12-qwen35-state-fidelity-policy.json": sha256(
            (base / "2026-12-qwen35-state-fidelity-policy.json").read_bytes()
        ).hexdigest(),
    }


def _require_external_evidence_dir(env_name: str, label: str, required: tuple[str, ...]) -> Path:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        raise AssertionError(f"{label} is not configured: set {env_name} to the directory containing archived inputs")
    base = Path(raw)
    if not base.is_dir():
        raise AssertionError(f"{label} directory does not exist: {base} (from {env_name})")
    missing = [rel for rel in required if not (base / rel).is_file()]
    if missing:
        raise AssertionError(f"{label} is missing required file(s) in {base}: {missing}")
    return base


class DpCollectiveRegressionTests(unittest.TestCase):
    def _env_tools(self):
        missing = [k for k in ("TSPC_IMPORT", "TSPC_OPT", "TSPC_SCHED", "OTS_ASM") if not os.environ.get(k)]
        if missing:
            raise RuntimeError(f"missing native tool env vars: {missing}")
        return {k: os.environ[k] for k in ("TSPC_IMPORT", "TSPC_OPT", "TSPC_SCHED", "OTS_ASM")}

    def _collective_expected(self, spec, buffers):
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

    def _make_dense_gpt2(self, model_dir: Path, *, seed: int = 7):
        import torch
        from safetensors.torch import save_file

        model_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "architectures": ["GPT2LMHeadModel"],
            "model_type": "gpt2",
            "vocab_size": 64,
            "n_positions": 128,
            "n_ctx": 128,
            "n_embd": 32,
            "n_layer": 2,
            "n_head": 2,
            "n_inner": 64,
            "activation_function": "gelu_new",
            "layer_norm_epsilon": 1e-5,
            "tie_word_embeddings": True,
            "bos_token_id": 0,
            "eos_token_id": 0,
        }
        (model_dir / "config.json").write_text(json.dumps(cfg))
        rng = np.random.default_rng(seed)

        def wt(shape):
            return torch.tensor(rng.standard_normal(shape) * 0.05, dtype=torch.float32)

        sd = {
            "transformer.wte.weight": wt((64, 32)),
            "transformer.wpe.weight": wt((128, 32)),
            "transformer.ln_f.weight": torch.ones(32, dtype=torch.float32),
            "transformer.ln_f.bias": torch.zeros(32, dtype=torch.float32),
        }
        for i in range(2):
            sd[f"transformer.h.{i}.ln_1.weight"] = torch.ones(32, dtype=torch.float32)
            sd[f"transformer.h.{i}.ln_1.bias"] = torch.zeros(32, dtype=torch.float32)
            sd[f"transformer.h.{i}.attn.c_attn.weight"] = wt((32, 96))
            sd[f"transformer.h.{i}.attn.c_attn.bias"] = torch.zeros(96, dtype=torch.float32)
            sd[f"transformer.h.{i}.attn.c_proj.weight"] = wt((32, 32))
            sd[f"transformer.h.{i}.attn.c_proj.bias"] = torch.zeros(32, dtype=torch.float32)
            sd[f"transformer.h.{i}.ln_2.weight"] = torch.ones(32, dtype=torch.float32)
            sd[f"transformer.h.{i}.ln_2.bias"] = torch.zeros(32, dtype=torch.float32)
            sd[f"transformer.h.{i}.mlp.c_fc.weight"] = wt((32, 64))
            sd[f"transformer.h.{i}.mlp.c_fc.bias"] = torch.zeros(64, dtype=torch.float32)
            sd[f"transformer.h.{i}.mlp.c_proj.weight"] = wt((64, 32))
            sd[f"transformer.h.{i}.mlp.c_proj.bias"] = torch.zeros(32, dtype=torch.float32)
        save_file(sd, str(model_dir / "model.safetensors"))
        return model_dir

    def test_01_standalone_collective_preload_global_index(self):
        """Standalone permuted collectives with global arg indices admit/execute on ISS, while invalid/swapped/dup preloads fail."""
        tools = self._env_tools()
        from tspc.collective_runtime import CollectiveLibrary, CollectiveSpec
        from tspc.faults import AdmissionError

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = CollectiveLibrary(
                root / "cache",
                tspc_opt=tools["TSPC_OPT"],
                tspc_sched=tools["TSPC_SCHED"],
                ots_asm=tools["OTS_ASM"],
            )
            ar_artifact = None
            for profile in ("mini", "ref"):
                for op in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all"):
                    extra = {"counts": [0, 2, 1]} if op in ("reduce_scatter", "all_gather") else {}
                    if op in ("all_reduce", "reduce_scatter"):
                        extra.update(kind="max" if op == "reduce_scatter" else "add", tree="linear")
                    spec = CollectiveSpec(op, chips=[2, 0, 1], vectors=3, dtype="f32", profile=profile, **extra)
                    artifact = lib.compile(spec)
                    if profile == "mini" and op == "all_reduce":
                        ar_artifact = artifact
                    comm = lib.load(artifact)
                    try:
                        buffers = tuple(
                            ((np.arange(np.prod(shape)).reshape(shape) % 7 - 3 + r * 2) / 8).astype(np.float32)
                            for r, shape in enumerate(spec.input_shapes)
                        )
                        expected = self._collective_expected(spec, buffers)
                        res = comm.invoke(buffers)
                        self.assertGreater(res.cycles, 0)
                        for actual, want in zip(res.outputs, expected, strict=True):
                            np.testing.assert_array_equal(actual.view(np.uint8), want.view(np.uint8))
                    finally:
                        comm.close()

            self.assertIsNotNone(ar_artifact)
            for mutation in ("oob_index", "other_chip_global_index", "duplicate_arg_preload"):
                with self.subTest(mutation=mutation):
                    mdir = root / f"mut_{mutation}"
                    shutil.copytree(ar_artifact.parent, mdir)
                    idx_path = mdir / ar_artifact.name
                    data = json.loads(idx_path.read_text())
                    rel = data["template"]["system_manifest"]
                    system = json.loads((mdir / rel).read_text())
                    arg_chips = [
                        (ci, c["preload"])
                        for ci, c in enumerate(system["chip"])
                        if any(p["kind"] == "arg" for p in c["preload"])
                    ]
                    self.assertGreaterEqual(len(arg_chips), 2)
                    c0, pre0 = arg_chips[0]
                    c1, pre1 = arg_chips[1]
                    p0 = next(p for p in pre0 if p["kind"] == "arg")
                    p1 = next(p for p in pre1 if p["kind"] == "arg")
                    if mutation == "oob_index":
                        p0["index"] = 99999
                    elif mutation == "other_chip_global_index":
                        self.assertNotEqual(p0["index"], p1["index"])
                        p0["index"] = p1["index"]
                    else:
                        pre0.append(dict(p0))
                    (mdir / rel).write_text(json.dumps(system))
                    data["artifacts"][rel] = sha256((mdir / rel).read_bytes()).hexdigest()
                    idx_path.write_text(json.dumps(data))
                    with self.assertRaises(AdmissionError) as ctx:
                        lib.load(idx_path, device_driver=lambda *a, **k: self.fail("device created before admission"))
                    self.assertTrue(ctx.exception.pre_side_effect)

    def test_02_observer_ledger_causal_join_and_tamper_reject(self):
        """Observer rejects synthetic, forged, calibration, and mismatched ledgers, and accepts causally joined runs."""
        tools = self._env_tools()
        from opentsp_adapters.observer import (
            HostDeviceLedger,
            HostPolicyViolation,
            ObservedDevice,
            ObservedDriverFactory,
            reconcile_ledger,
        )
        from tspc import iss
        from tspc.collective_runtime import CollectiveLibrary, CollectiveSpec

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Exact Audit Reproduction Block 22
            p = root / "tampered_ledger.jsonl"
            h = dict(pid=10, tid=1, event="host_step")
            run = dict(pid=20, tid=2, event="device_run", cycles=1, device_class="ISS")
            for n in (2, 3, 4):
                events = [{**h, "pid": 10 + i} for i in range(n)] + [run] * n
                p.write_text("".join(json.dumps(x) + "\n" for x in events))
                with self.subTest(tamper_n=n):
                    with self.assertRaises(HostPolicyViolation) as ctx:
                        reconcile_ledger(p, min_host_steps=n, min_device_runs=n, require_subprocesses=True)
                    self.assertEqual(ctx.exception.code, "ABSENT_WORKER_TRACE")

            # Additional forged ledgers that must all raise ABSENT_WORKER_TRACE
            forged_cases = {
                "missing_trace_id": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "engine": "vllm"},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "device_run", "run_id": "r1",
                         "cycles": 10, "device_class": "iss.System", "chips": 1, "source_digest": "a" * 64},
                    ],
                    {},
                ),
                "duplicate_trace_id": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "dup"},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "dup"},
                        {"seq": 3, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "dup",
                         "run_id": "r1", "cycles": 10, "device_class": "iss.System", "chips": 1},
                    ],
                    {"min_host_steps": 2, "min_device_runs": 1},
                ),
                "duplicate_run_id": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t1"},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t2"},
                        {"seq": 3, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "t1",
                         "run_id": "same_run", "cycles": 10, "device_class": "iss.System", "chips": 1},
                        {"seq": 4, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "t2",
                         "run_id": "same_run", "cycles": 10, "device_class": "iss.System", "chips": 1},
                    ],
                    {"min_host_steps": 2, "min_device_runs": 2},
                ),
                "duplicate_seq_pid_tid": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t1"},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t2"},
                        {"seq": 3, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "t1",
                         "run_id": "r1", "cycles": 10, "device_class": "iss.System", "chips": 1},
                        {"seq": 3, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "t2",
                         "run_id": "r2", "cycles": 10, "device_class": "iss.System", "chips": 1},
                    ],
                    {"min_host_steps": 2, "min_device_runs": 2},
                ),
                "unrelated_third_pid_without_dispatch": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t1"},
                        {"seq": 2, "pid": 200, "tid": 2, "event": "device_run", "trace_id": "t1",
                         "run_id": "r1", "cycles": 10, "device_class": "iss.System", "chips": 1},
                    ],
                    {"min_host_steps": 1, "min_device_runs": 1},
                ),
                "calibration_cannot_cover_execution": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t1"},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "device_run", "trace_id": None,
                         "phase": "calibration", "run_id": "cal1", "cycles": 50,
                         "device_class": "iss.System", "chips": 1},
                    ],
                    {"min_host_steps": 1, "min_device_runs": 1},
                ),
                "mismatched_source_digest": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t1",
                         "source_digest": "a" * 64, "output_digest": "c" * 64},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "t1",
                         "run_id": "r1", "cycles": 10, "device_class": "iss.System", "chips": 1,
                         "source_digest": "b" * 64},
                    ],
                    {"expected_source_digest": "a" * 64, "require_output_digest": True},
                ),
                "mismatched_chips": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t1",
                         "expected_chips": 2, "output_digest": "c" * 64},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "t1",
                         "run_id": "r1", "cycles": 10, "device_class": "iss.System", "chips": 1},
                    ],
                    {"expected_chips": 2, "require_output_digest": True},
                ),
                "missing_output_digest": (
                    [
                        {"seq": 1, "pid": 100, "tid": 1, "event": "host_step", "trace_id": "t1",
                         "source_digest": "a" * 64},
                        {"seq": 2, "pid": 100, "tid": 1, "event": "device_run", "trace_id": "t1",
                         "run_id": "r1", "cycles": 10, "device_class": "iss.System", "chips": 1,
                         "source_digest": "a" * 64},
                    ],
                    {"expected_source_digest": "a" * 64, "require_output_digest": True},
                ),
            }
            for cname, (events, kw) in forged_cases.items():
                fp = root / f"forged_{cname}.jsonl"
                fp.write_text("".join(json.dumps(x) + "\n" for x in events))
                with self.subTest(forged=cname):
                    with self.assertRaises(HostPolicyViolation) as ctx:
                        reconcile_ledger(fp, **kw)
                    self.assertEqual(ctx.exception.code, "ABSENT_WORKER_TRACE")

            # Genuine real-ISS trace_step + ObservedDriverFactory execution
            real_path = root / "real.jsonl"
            ledger = HostDeviceLedger(real_path)
            raw_sys = iss.load_binding().System("ref", 1)
            obs = ObservedDevice(raw_sys, ledger=ledger, profile="ref", chips=1, source_digest="1" * 64)
            obs.close()
            lib = CollectiveLibrary(
                root / "col_cache",
                tspc_opt=tools["TSPC_OPT"],
                tspc_sched=tools["TSPC_SCHED"],
                ots_asm=tools["OTS_ASM"],
            )
            spec = CollectiveSpec("all_reduce", chips=[0, 1], vectors=2, dtype="f32", profile="ref")
            art = lib.compile(spec)
            src_digest = json.loads(art.read_text())["key"]
            driver = ObservedDriverFactory(ledger, profile="ref", source_digest=src_digest)
            comm = lib.load(art, device_driver=driver)
            try:
                bufs = tuple(np.ones(s, dtype=np.float32) * (i + 1) for i, s in enumerate(spec.input_shapes))
                with ledger.trace_step(
                    "collective",
                    input_digest=HostDeviceLedger.digest_arrays(bufs),
                    source_digest=src_digest,
                    expected_chips=2,
                ) as step_ctx:
                    res = comm.invoke(bufs)
                    step_ctx["output_digest"] = HostDeviceLedger.digest_arrays(res.outputs)
            finally:
                comm.close()
            recon = reconcile_ledger(
                real_path,
                min_host_steps=1,
                min_device_runs=1,
                expected_source_digest=src_digest,
                expected_chips=2,
                require_output_digest=True,
            )
            self.assertGreaterEqual(recon["trace_ids_matched"], 1)
            self.assertGreaterEqual(recon["device_runs"], 1)
            self.assertGreaterEqual(recon["output_digests_matched"], 1)

    def test_03_dense_token_ids_zero_host_model_work_and_eager_oracle(self):
        """Dense GPT-2 compiles with input_mode='token_ids', zero host model work, and matches independent eager PyTorch oracle."""
        tools = self._env_tools()
        from opentsp_models import weights as wmod
        from tspc import staged
        from opentsp_models import ModelLayers
        from tspc.loader import DeploymentManifest
        from tspc.model_binding import execution_identity

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            dense_dir = self._make_dense_gpt2(work / "dense_gpt2")
            ml = ModelLayers(str(dense_dir), input_mode="token_ids", context_bound=64)
            plan = {
                "version": 1, "profile": "ref", "rows": 2,
                "input_mode": "token_ids", "output_mode": "greedy_id",
                "capacity": {"context": 64},
                "meshes": [{"name": "m", "axes": [{"name": "tp", "size": 1}], "chips": [0]}],
                "stages": [{"id": 0, "mesh": "m", "mode": "cutter"}],
            }
            comp = staged.compile_plan_compositional(
                ml, plan, tools["TSPC_OPT"], tools["TSPC_SCHED"], tools["OTS_ASM"],
                rows=2, slots=96, state_slots=1, work_dir=work / "dense_bundle",
            )
            from opentsp_adapters._serving_models import open_model
            from opentsp_adapters.campaign_verify import eager_reference_generate_dense
            from opentsp_adapters.compiled_chip import CompiledChip
            from opentsp_adapters.observer import (
                HostDeviceLedger, HostExecutionGuard, HostPolicyViolation, LedgerExpectation, reconcile_ledger,
            )
            from opentsp_vllm.contracts import PlanRequest
            dep_path = Path(comp["deployment_manifest"])
            man = DeploymentManifest.read(dep_path)
            self.assertEqual(man.data["input_mode"], "token_ids")
            self.assertEqual(man.data["output_mode"], "greedy_id")

            dense_model = open_model(dense_dir)
            residents, embed = dense_model.residents(str(dense_dir), man.data)
            self.assertIsNone(embed)
            batch_in = dense_model.batch_inputs([1, 2], [0, 1], embed, man.data)
            self.assertEqual(list(batch_in.keys()), ["token_ids"])
            self.assertEqual(batch_in["token_ids"].dtype, np.int32)
            _ = residents

            shared16 = [((i * 3) % 25) + 1 for i in range(16)]
            prompts = [shared16 + [4], shared16 + [9]]
            oracle = eager_reference_generate_dense(dense_dir, prompts, max_tokens=3)

            # Prove eager oracle really reads checkpoint weights rather than faking fixed outputs.
            corrupt_dir = self._make_dense_gpt2(work / "dense_gpt2_corrupt", seed=99)
            oracle_corrupt = eager_reference_generate_dense(corrupt_dir, prompts, max_tokens=3)
            self.assertNotEqual(oracle, oracle_corrupt)

            ledger_path = work / "dense_token_ids.jsonl"
            ledger = HostDeviceLedger(ledger_path)
            chip = CompiledChip(dep_path, dense_dir, ots_asm=tools["OTS_ASM"], observer=ledger)
            try:
                chip.load_model(str(dense_dir))
                with HostExecutionGuard(
                    ledger=HostDeviceLedger(work / "dense_helper_neg.jsonl"),
                    strict_math=True,
                    disallow_undeclared_reads=True,
                    disallow_model_helpers=True,
                ):
                    for fn_call in (
                        lambda: wmod.embed_row({"wte": np.zeros((4, 4), np.float16)}, 0, 0),
                        lambda: wmod.rope_rows(dense_model.spec, 0) if dense_model.spec.positions == "rope"
                        else wmod.embed_row({"wte": np.zeros((4, 4), np.float16)}, 0, 0),
                        lambda: wmod.row_inputs(dense_model.spec, {"wte": np.zeros((4, 4), np.float16)}, 0, 0),
                    ):
                        with self.assertRaises(HostPolicyViolation) as ctx:
                            fn_call()
                        self.assertEqual(ctx.exception.code, "HOST_MODEL_ARITHMETIC")

                with HostExecutionGuard(
                    ledger=ledger, strict_math=True, disallow_undeclared_reads=True, disallow_model_helpers=True
                ):
                    got = []
                    for idx, prompt in enumerate(prompts):
                        chip.zero_pool()
                        known = list(prompt)
                        gen = []
                        blocks = [1, 2]
                        for pos in range(len(prompt)):
                            plan_step = chip.plan_step([PlanRequest(f"r{idx}", known, blocks, pos, 1)])
                            res = chip.step(plan_step)
                            self.assertIsNone(res.logits)
                            if pos == len(prompt) - 1:
                                tok = int(res.sampled_token_ids[0])
                                gen.append(tok)
                                known.append(tok)
                        for s_i in range(2):
                            pos = len(prompt) + s_i
                            res = chip.step(chip.plan_step([PlanRequest(f"r{idx}", known, blocks, pos, 1)]))
                            self.assertIsNone(res.logits)
                            tok = int(res.sampled_token_ids[0])
                            gen.append(tok)
                            known.append(tok)
                        got.append(gen)

                # Request state leaves through the host only when the caller declares the handoff.
                last = f"r{len(prompts) - 1}"
                fence = HostDeviceLedger(work / "state_transfer.jsonl")
                with HostExecutionGuard(ledger=fence, disallow_undeclared_reads=True):
                    with self.assertRaises(HostPolicyViolation) as ctx:
                        chip.export_request_state(last)
                    self.assertEqual(ctx.exception.code, "UNDECLARED_HOST_READ")
                    with HostExecutionGuard.allow_state_transfer("test handoff"):
                        payload = chip.export_request_state(last)
                    with self.assertRaises(HostPolicyViolation) as ctx:
                        chip.import_request_state("moved", payload, [3, 4])
                    self.assertEqual(ctx.exception.code, "UNDECLARED_HOST_READ")
                    # A declared import merges into the packed destination, and the same state comes back out.
                    with HostExecutionGuard.allow_state_transfer("test handoff"):
                        chip.import_request_state("moved", payload, [3, 4])
                        moved = chip.export_request_state("moved")
                self.assertEqual((moved["position"], moved["prefix"]), (payload["position"], payload["prefix"]))
                self.assertGreater(len(payload["kv_blocks"]), 0)
                self.assertEqual(moved["kv_blocks"].keys(), payload["kv_blocks"].keys())
                for key, spans in payload["kv_blocks"].items():
                    self.assertGreater(len(spans), 0)
                    self.assertTrue(any(array.any() for _, _, array in spans), key)
                    for before, after in zip(spans, moved["kv_blocks"][key], strict=True):
                        self.assertEqual(after[:2], before[:2])
                        self.assertEqual(after[2].tobytes(), before[2].tobytes())
                self.assertEqual([e["event"] for e in fence.read_events()].count("breach"), 2)
                self.assertIn("test handoff", [e.get("reason") for e in fence.read_events()])
            finally:
                chip.close()

            self.assertEqual(got, oracle)
            expected = LedgerExpectation.from_bundle(man, zip(prompts, got, strict=True))
            self.assertGreaterEqual(len(check_tampering(ledger_path, expected)), 13)
            recon = reconcile_ledger(
                ledger_path,
                min_host_steps=len(prompts) * (len(prompts[0]) + 2),
                min_device_runs=len(prompts) * (len(prompts[0]) + 2),
                expected_source_digest=execution_identity(man.data),
                expected_chips=1,
                require_output_digest=True,
            )
            self.assertGreaterEqual(recon["trace_ids_matched"], 38)

    def test_calibration_is_declared_across_the_device_thread(self):
        """A device runs on its own thread. Calibration keeps its label there, and nothing else gets it."""
        import compiler_serving_contract_check as contract
        from opentsp_adapters.observer import (
            HostDeviceLedger, HostPolicyViolation, observe_iss_binding, reconcile_ledger,
        )
        from tspc.contracts import DeploymentConfig
        from tspc.deployment import ISSDriver, load
        from tspc.pipeline import compile_onnx

        served = contract.check_direct_non_language()["ledger"]
        self.assertEqual((served["host_steps"], served["device_runs"]), (2, 2))
        self.assertGreater(served["calibration_runs"], 0)

        model, value, _ = contract._vision_signal_onnx()
        with tempfile.TemporaryDirectory() as folder:
            ledger = HostDeviceLedger(Path(folder) / "undeclared.jsonl")
            with observe_iss_binding(ledger):
                program = compile_onnx(model, work_dir=Path(folder) / "work", config=DeploymentConfig(profile="mini"))
                with load(program, driver=ISSDriver("mini", 1)) as loaded:
                    with ledger.trace_step("direct", input_digest="0" * 64, source_digest=program.identity,
                                           expected_chips=1):
                        loaded.invoke({"X": value})
                    loaded.invoke({"X": value})
            phases = [e["phase"] for e in ledger.read_events() if e["event"] == "device_run"]
            self.assertEqual(phases[-2:], ["execution", "untraced"])
            self.assertEqual(set(phases[:-2]), {"calibration"})
            with self.assertRaises(HostPolicyViolation) as ctx:
                reconcile_ledger(ledger.path)
            self.assertEqual(ctx.exception.code, "ABSENT_WORKER_TRACE")
            self.assertIn("missing trace_id", str(ctx.exception))

    def test_device_only_guard_refuses_host_model_work(self):
        """Host logits sorting and host-built hidden inputs are outside device-only serving."""
        from types import SimpleNamespace

        from opentsp_adapters._serving_models import Qwen35Model
        from opentsp_adapters.observer import HostDeviceLedger, HostExecutionGuard, HostPolicyViolation

        from compiler_serving_engines_check import _ensure_executor_on_path, _verify_executor_origin

        old_path = list(sys.path)
        self.addCleanup(sys.path.__setitem__, slice(None), old_path)
        exec_dir = _ensure_executor_on_path()
        import tspc_backend

        _verify_executor_origin(tspc_backend, "tspc_backend", exec_dir)
        Backend = tspc_backend._DeploymentBackend

        logits = np.array([[0.0, 3.0, 1.0]], np.float32)
        seen = {}
        backend = SimpleNamespace(
            top_k=1, steps=0, cycles=0, predicted=0, runs=0, R=1, deployment={"output_mode": "full_logits"},
            _check_host=Backend._check_host, _runtimes=lambda: [SimpleNamespace(classify=lambda batch: (0, 5))],
            classify=lambda plan: 0,
        )
        batch = SimpleNamespace(slot_mapping=[0])
        result = SimpleNamespace(outputs=logits, cycles=5)

        def sort_on_host():
            seen["ids"] = Backend._pack_outputs(backend, None, [0], [result], [[0]], [batch], 0.0)._ids.tolist()

        def hidden_inputs():
            spec = SimpleNamespace(H=1, Hkv=1, D=2)
            Qwen35Model.batch_inputs(SimpleNamespace(spec=spec), [0], [0], {"wte_f32": np.zeros((1, 2))},
                                     {"input_mode": "hidden_states"})

        sort_on_host()
        self.assertEqual(seen, {"ids": [[1]]})
        with tempfile.TemporaryDirectory() as td:
            ledger = HostDeviceLedger(Path(td) / "guard.jsonl")
            with HostExecutionGuard(ledger=ledger, disallow_model_helpers=True):
                for work in (sort_on_host, hidden_inputs):
                    with self.assertRaises(HostPolicyViolation) as ctx:
                        work()
                    self.assertEqual(ctx.exception.code, "HOST_MODEL_ARITHMETIC")
            self.assertEqual(sum(e["event"] == "breach" for e in ledger.read_events()), 2)

    def test_04_decoder_checked_ir0_ir1_provenance(self):
        """Uncut decoder compile records checked native IR-0 & IR-1 artifacts and admit_cluster rejects tampering."""
        tools = self._env_tools()
        import torch
        from tspc import pipeline
        from tspc.contracts import DeploymentConfig
        from tspc.decoder import DecoderSpec
        from tspc.faults import AdmissionError
        from tspc.loader import DeploymentManifest, admit_cluster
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
        tensors = {name: rng.normal(0.0, 0.05, shape).astype(np.float32)
                   for name, shape, _, role in specs if role == "weight"}
        act_scales = {name: None for name, shape, dt, role in specs
                      if role == "weight" and dt == "f16" and len(shape) == 2 and name != "wte"}
        qspec = QuantizationSpec(
            version=2, weight_bits=4, activation_bits=8, resident_weight_bits=8,
            accumulator_bits=32, group_size=8, group_axis=1, scheme="symmetric",
            activation="dynamic_symmetric_per_row", activation_scaling="square_rsqrt_f32",
            rounding="nearest_even", packing="signed_low_even_nibble_v1", scale_dtype="f32",
        )
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            prepare_checkpoint(work / "raw_cp", tensors, act_scales, qspec,
                               provenance={"source": "unit"}, exception_dtypes={"wte": "f16"})
            package_checkpoint(QuantizedCheckpoint(work / "raw_cp"), work / "pkg",
                               {"config.json": json.dumps(cfg.to_json()).encode()})
            cp = QuantizedCheckpoint(work / "pkg")
            dec = DecoderSpec(cfg.layers, cfg.vocab, 64, 3, 32,
                              derived_weights=("rope_cos_table", "rope_sin_table"))
            step = Q.Step(cfg, dec.rows, 4, 64, 3, quantization=cp.spec,
                          precision_exceptions={"wte": "f16"}, input_mode="token_ids",
                          context_bound=32, vocab_argmax=True)
            dtypes = {"i32": torch.int32, "f32": torch.float32, "f16": torch.float16, "i8": torch.int8}
            examples = [torch.empty(sh, dtype=dtypes[dt], device="meta") for _, sh, dt, _ in step.specs]
            dep_path = pipeline.compile_fx(
                step, step.specs, examples, work_dir=work / "bundle",
                config=DeploymentConfig(profile="ref", ranks=2, stages=2),
                decoder=dec, weights=cp,
                tools=(tools["TSPC_OPT"], tools["TSPC_SCHED"], tools["OTS_ASM"]),
            )
            bundle = DeploymentManifest.read(dep_path)
            checked_ir = bundle.data["decoder_pipeline"].get("checked_ir")
            self.assertIsInstance(checked_ir, dict)
            for k in ("importer", "ir0_sha256", "ir1_sha256"):
                self.assertRegex(checked_ir[k], r"^[0-9a-f]{64}$")
            ir0_path = dep_path.parent / "stage.ir0.mlir"
            ir1_path = dep_path.parent / "stage.ir1.mlir"
            self.assertTrue(ir0_path.is_file() and ir1_path.is_file())
            self.assertEqual(bundle.data["artifacts"].get("stage.ir0.mlir"), checked_ir["ir0_sha256"])
            self.assertEqual(bundle.data["artifacts"].get("stage.ir1.mlir"), checked_ir["ir1_sha256"])
            self.assertEqual(sha256(ir0_path.read_bytes()).hexdigest(), checked_ir["ir0_sha256"])
            self.assertEqual(sha256(ir1_path.read_bytes()).hexdigest(), checked_ir["ir1_sha256"])

            admit_cluster(bundle, range(2), bundle.topology())

            for mode in ("tamper_ir0", "tamper_ir1", "tamper_checked_digest"):
                with self.subTest(mode=mode):
                    mdir = work / f"bad_{mode}"
                    shutil.copytree(dep_path.parent, mdir)
                    if mode == "tamper_ir0":
                        (mdir / "stage.ir0.mlir").write_text("// tampered\n" + (mdir / "stage.ir0.mlir").read_text())
                    elif mode == "tamper_ir1":
                        (mdir / "stage.ir1.mlir").write_text("// tampered\n" + (mdir / "stage.ir1.mlir").read_text())
                    else:
                        d = json.loads((mdir / "deployment.json").read_text())
                        d["decoder_pipeline"]["checked_ir"]["ir1_sha256"] = "0" * 64
                        (mdir / "deployment.json").write_text(json.dumps(d))
                    bad_man = DeploymentManifest.read(mdir / "deployment.json")
                    with self.assertRaises(AdmissionError):
                        admit_cluster(bad_man, range(2), bad_man.topology())

            # Resealed swaps: every file digest agrees, so only the link between the programs can object.
            other = (dep_path.parent / "stage.ir0.mlir").read_text().replace("level = 0", "level = 1", 1)
            for name, files in {
                "empty IR-0": {"stage.ir0.mlir": "module {}\n"},
                "empty IR-1": {"stage.ir1.mlir": "module {}\n"},
                "both empty": {"stage.ir0.mlir": "module {}\n", "stage.ir1.mlir": "module {}\n"},
                "IR-0 posing as IR-1": {"stage.ir1.mlir": other},
                "zero importer": {},
            }.items():
                with self.subTest(resealed=name):
                    mdir = work / ("resealed_" + name.replace(" ", "_"))
                    shutil.copytree(dep_path.parent, mdir)
                    d = json.loads((mdir / "deployment.json").read_text())
                    for file, text in files.items():
                        (mdir / file).write_text(text)
                        digest = sha256(text.encode()).hexdigest()
                        d["artifacts"][file] = digest
                        d["decoder_pipeline"]["checked_ir"][file.split(".")[1] + "_sha256"] = digest
                    if not files:
                        d["decoder_pipeline"]["checked_ir"]["importer"] = "0" * 64
                    (mdir / "deployment.json").write_text(json.dumps(d))
                    bad_man = DeploymentManifest.read(mdir / "deployment.json")
                    with self.assertRaisesRegex(AdmissionError, "checked"):
                        admit_cluster(bad_man, range(2), bad_man.topology())

    def test_05_legacy_campaign_separation_cannot_self_catch(self):
        """Legacy 14-group separation fails loudly when generated_trace falsely accepts, and without its archived evidence."""
        import compiler_qwen_pp16_check as c
        import qwen35_generated as g
        from opentsp_adapters.campaign_verify import build_synthetic_campaign, verify_legacy_separation

        res = c._check_frozen_legacy14_evidence()
        self.assertTrue(res.get("verified"))
        self.assertEqual(res.get("source"), "external_archive")
        self.assertNotIn("skipped_outside_checkout", res)

        with patch.object(g, "generated_trace", return_value=True):
            with self.assertRaises(RuntimeError):
                c._check_frozen_legacy14_evidence()

        with tempfile.TemporaryDirectory() as td:
            receipts, base = build_synthetic_campaign(Path(td), src_root=ROOT, tests_root=TESTS)
            legacy = json.loads((receipts / "legacy14.json").read_text())
            policy = json.loads((base / "final-policy-g8-mixed.json").read_text())
            with self.assertRaises(RuntimeError):
                verify_legacy_separation(legacy, policy, lambda _doc: True)

            missing_dir = Path(td) / "no_legacy14_evidence"
            missing_dir.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "archived 14-group evidence is missing"):
                c._check_frozen_legacy14_evidence(missing_dir)

            env_without = {k: v for k, v in os.environ.items() if k != "OPENTSP_LEGACY14_EVIDENCE_DIR"}
            with patch.dict(os.environ, env_without, clear=True):
                with self.assertRaisesRegex(FileNotFoundError, "archived 14-group evidence is missing"):
                    c._check_frozen_legacy14_evidence()

            invalid_dir = Path(td) / "invalid_legacy14"
            (invalid_dir / "final-8616a15-campaign" / "full-realization").mkdir(parents=True)
            (invalid_dir / "final-policy-g8-mixed.json").write_text(json.dumps(policy))
            bad_legacy = dict(legacy, actual_stage_chips=[])
            (invalid_dir / "final-8616a15-campaign" / "full-realization" / "report.json").write_text(json.dumps(bad_legacy))
            with self.assertRaisesRegex(AssertionError, "legacy 14-group physical chip partition invalid"):
                c._check_frozen_legacy14_evidence(invalid_dir)

    def test_legacy14_receipt_requires_a_chip_for_every_stage(self):
        """The archived 14-stage report is accepted, and no report with an idle or malformed stage is."""
        from opentsp_adapters.campaign_verify import verify_legacy14_receipt

        base = _require_external_evidence_dir(
            "OPENTSP_LEGACY14_EVIDENCE_DIR",
            "archived 14-group evidence",
            ("final-8616a15-campaign/full-realization/report.json", "final-policy-g8-mixed.json"),
        )
        report = json.loads((base / "final-8616a15-campaign/full-realization/report.json").read_text())
        policy = json.loads((base / "final-policy-g8-mixed.json").read_text())
        verify_legacy14_receipt(report, policy)
        good = report["actual_stage_chips"]
        for name, groups in {
            "idle stages": [list(range(16)), *[[] for _ in range(13)]],
            "one idle stage": [[0, 1, 2], [], *good[2:]],
            "stages out of order": [good[1], good[0], *good[2:]],
            "Boolean chip": [[0, True], *good[1:]],
            "chip listed as text": [["0", 1], *good[1:]],
            "bare chip": [[0, 1], 2, *good[2:]],
            "missing": None,
        }.items():
            with self.subTest(name), self.assertRaisesRegex(AssertionError, "physical chip partition"):
                verify_legacy14_receipt({**report, "actual_stage_chips": groups}, policy)

    def test_06_campaign_verifier_vocab_bounds_shared_error_and_rebuild_zeros(self):
        """Zero rebuild hashes, fresh tamper, OOV shared token 248321, in-vocab shared error, and reserved-range drops fail."""
        import qwen35_campaign_verify as cv

        with tempfile.TemporaryDirectory() as td:
            r, b = cv.build_synthetic_campaign(Path(td), src_root=ROOT, tests_root=TESTS)
            summary = cv.verify_campaign_directory(r, b, src_root=ROOT, tests_root=TESTS)
            self.assertEqual(summary["verification_mode"], "receipt_verified_without_raw_npz")
            self.assertEqual(summary["raw_prefixes_recomputed"], 0)
            self.assertEqual(summary["state_tensor_checks"], 4992)
            self.assertEqual(summary["reserved_region_checks"], 7488)
            self.assertEqual(summary["vocabulary_scores"], 12912640)

            def copy_campaign(tag):
                dst = Path(td) / tag
                dst_r = dst / "receipts"
                dst_b = dst / "base"
                shutil.copytree(r, dst_r)
                shutil.copytree(b, dst_b)
                return dst_r, dst_b

            # Rebuild zeros
            r1, b1 = copy_campaign("b23_zeros")
            cv._mutate_json_file(r1 / "rebuild.json", lambda x: x["greedy"].update(fresh="0" * 64, normalized_schedule="0" * 64))
            with self.assertRaises((AssertionError, ValueError)):
                cv.verify_campaign_directory(r1, b1, src_root=ROOT, tests_root=TESTS)

            # Fresh build tamper while keeping hex64 in rebuild.json
            import gzip
            r2, b2 = copy_campaign("b23_fresh_tamper")
            fresh_gz = r2 / "greedy.fresh.json.gz"
            fw = json.loads(gzip.decompress(fresh_gz.read_bytes()))
            fw["assembly"][0] = "f" * 64
            fresh_gz.write_bytes(gzip.compress(json.dumps(fw).encode(), mtime=0))
            with self.assertRaises((AssertionError, ValueError)):
                cv.verify_campaign_directory(r2, b2, src_root=ROOT, tests_root=TESTS)

            # Shared OOV token 248321 across native + env + alt
            nat = json.loads((r / "native.json").read_bytes())
            ix = next(i for i, t in enumerate(nat["prefixes"]) if t["prompt"] == 1 and t["position"] == 0)
            old_tok = json.loads((r / "environment.json").read_bytes())["token_ids"][1][0]

            r3, b3 = copy_campaign("b24_oov")
            cv._mutate_json_file(r3 / "native.json", lambda y: y["prefixes"][ix]["device_greedy"].update(token_id=248321))
            cv._mutate_json_file(r3 / "environment.json", lambda y: y["token_ids"][1].__setitem__(0, 248321))
            cv._mutate_json_file(r3 / "alt.json", lambda y: y["steps"][ix].update(sampled=248321))
            with self.assertRaises((AssertionError, ValueError)):
                cv.verify_campaign_directory(r3, b3, src_root=ROOT, tests_root=TESTS)

            # In-vocab shared wrong token across native + env + alt
            wrong_tok = (old_tok + 1) % 248320
            r4, b4 = copy_campaign("b24_invocab")
            cv._mutate_json_file(r4 / "native.json", lambda y: y["prefixes"][ix]["device_greedy"].update(token_id=wrong_tok))
            cv._mutate_json_file(r4 / "environment.json", lambda y: y["token_ids"][1].__setitem__(0, wrong_tok))
            cv._mutate_json_file(r4 / "alt.json", lambda y: y["steps"][ix].update(sampled=wrong_tok))
            with self.assertRaises((AssertionError, ValueError)):
                cv.verify_campaign_directory(r4, b4, src_root=ROOT, tests_root=TESTS)

            # Reserved-range drop & nonzero despite untouched_usable_cache_slots_checked=True
            r5, b5 = copy_campaign("drop_reserved")
            cv._mutate_json_file(r5 / "native.json", lambda y: y["prefixes"][0]["reserved_ranges"].pop(cv._EXPECTED_RESERVED_RANGES[0]))
            with self.assertRaises((AssertionError, ValueError)):
                cv.verify_campaign_directory(r5, b5, src_root=ROOT, tests_root=TESTS)

            r6, b6 = copy_campaign("nonzero_reserved")
            cv._mutate_json_file(r6 / "native.json", lambda y: y["prefixes"][0]["reserved_ranges"][cv._EXPECTED_RESERVED_RANGES[0]].update(nonzero_bytes=1))
            with self.assertRaises((AssertionError, ValueError)):
                cv.verify_campaign_directory(r6, b6, src_root=ROOT, tests_root=TESTS)

    def test_07_campaign_verifier_raw_npz_and_physical_byte_mutations(self):
        """Raw .npz & physical checkpoint byte mutations with intact JSON metadata are caught by recomputation."""
        from opentsp_adapters.campaign_verify import build_raw_campaign_fixture, verify_campaign_directory

        with tempfile.TemporaryDirectory() as td:
            r, b, ckpt_dir = build_raw_campaign_fixture(Path(td), src_root=ROOT, tests_root=TESTS)
            pins = _reference_digests(b)
            summary = verify_campaign_directory(
                r, b, src_root=ROOT, tests_root=TESTS, require_raw_observations=True, checkpoint_dir=ckpt_dir,
                reference_sha256=pins,
            )
            self.assertEqual(summary["verification_mode"], "raw_recomputed")
            self.assertEqual(summary["raw_prefixes_recomputed"], 104)

            # (a) Flip 1 byte in a raw checkpoint .npy file with quantization.json metadata untouched
            cdir_mut = Path(td) / "mut_ckpt"
            shutil.copytree(ckpt_dir, cdir_mut)
            npy_file = sorted(cdir_mut.glob("*.npy"))[0]
            raw_bytes = bytearray(npy_file.read_bytes())
            raw_bytes[-1] ^= 0x01
            npy_file.write_bytes(bytes(raw_bytes))
            with self.assertRaises((AssertionError, ValueError)):
                verify_campaign_directory(
                    r, b, src_root=ROOT, tests_root=TESTS, require_raw_observations=True, checkpoint_dir=cdir_mut,
                    reference_sha256=pins,
                )

            # Helper to clone raw receipt dir & mutate one raw .npz while optionally updating actual_sha256
            # to prove raw tensor recomputation (not just file digest) catches the mutation.
            def test_raw_npz_mutation(tag, subdir, json_name, mutate_fn):
                sub_root = Path(td) / tag
                r_m = sub_root / "receipts"
                b_m = sub_root / "base"
                shutil.copytree(r, r_m)
                shutil.copytree(b, b_m)
                npz_path = r_m / "raw" / subdir / "actual-teacher-0-0.npz"
                with np.load(npz_path, allow_pickle=False) as arc:
                    arrs = {k: arc[k].copy() for k in arc.files}
                mutate_fn(arrs)
                np.savez(npz_path, **arrs)
                new_sha = sha256(npz_path.read_bytes()).hexdigest()
                # Also update actual_sha256 in report JSON so ONLY raw tensor/reserved recomputation can catch it.
                rep_path = r_m / f"{json_name}.json"
                rep = json.loads(rep_path.read_text())
                rep["prefixes"][0]["actual_sha256"] = new_sha
                rep_path.write_text(json.dumps(rep))
                with self.assertRaises((AssertionError, ValueError)):
                    verify_campaign_directory(
                        r_m, b_m, src_root=ROOT, tests_root=TESTS, require_raw_observations=True, checkpoint_dir=ckpt_dir,
                        reference_sha256=pins,
                    )

            # (b1) Nonzero reserved byte inside actual-teacher-0-0.npz (JSON reserved_ranges still says 0)
            test_raw_npz_mutation(
                "raw_reserved_byte", "native", "native",
                lambda arrs: arrs["l3_kpool_future_usable"].__setitem__((0, 0, 0), np.float16(1.0)),
            )
            # (b2) Signed negative zero -0.0 inside actual-teacher-0-0.npz
            test_raw_npz_mutation(
                "raw_reserved_negzero", "native", "native",
                lambda arrs: arrs["l0_rec_padding"].__setitem__((0, 0, 0), np.float32(-0.0)),
            )
            # (c) Perturb l0_rec state beyond bound while native.json reports max_abs_error=0.0
            test_raw_npz_mutation(
                "raw_state_drift", "native", "native",
                lambda arrs: arrs["l0_rec"].__setitem__((0, 0, 0), arrs["l0_rec"][0, 0, 0] + np.float32(0.05)),
            )
            # (d) Perturb logits beyond 0.05 while diagnostic.json reports max_abs_error=0.0
            test_raw_npz_mutation(
                "raw_logit_drift", "diagnostic", "diagnostic",
                lambda arrs: arrs["logits"].__setitem__(0, arrs["logits"][0] + np.float32(0.2)),
            )

    def test_raw_campaign_recomputes_every_field_from_exact_arrays(self):
        """Arrays that only stand in for the campaign's arrays fail, each for its own reason."""
        from opentsp_adapters.campaign_verify import (
            _EXPECTED_RESERVED_RANGES,
            VOCAB_SIZE_PP16,
            build_raw_campaign_fixture,
            verify_campaign_directory,
        )

        with tempfile.TemporaryDirectory() as td:
            receipts, base, checkpoint = build_raw_campaign_fixture(Path(td), src_root=ROOT, tests_root=TESTS)
            reference = base / "reference-v3-reporting-2a3472d"

            def verify(**changes):
                options = dict(src_root=ROOT, tests_root=TESTS, require_raw_observations=True,
                               checkpoint_dir=checkpoint, reference_sha256=_reference_digests(base))
                return verify_campaign_directory(receipts, base, **{**options, **changes})

            # The counts are sums over the arrays that were read.
            summary = verify()
            sizes = {"scores": 0, "states": 0, "reserved": 0, "zeros": 0}
            for path in (receipts / "raw").glob("*/actual-*.npz"):
                with np.load(path) as archive:
                    for name in archive.files:
                        array = archive[name]
                        if name == "logits":
                            sizes["scores"] += array.size
                        elif name in _EXPECTED_RESERVED_RANGES:
                            sizes["reserved"] += 1
                            sizes["zeros"] += array.nbytes
                        elif name != "sampled_token_ids":
                            sizes["states"] += 1
            self.assertEqual(
                [summary[k] for k in ("vocabulary_scores", "state_tensor_checks", "reserved_region_checks",
                                      "reserved_zero_bytes", "counts_from")],
                [sizes["scores"], sizes["states"], sizes["reserved"], sizes["zeros"], "raw_arrays"])
            self.assertFalse(summary["frozen_reference"])

            # A reference built by a test is never taken for the frozen one, with or without an explicit request.
            for changes in ({}, {"require_raw_observations": False}):
                with self.subTest("fixture reference", **changes), self.assertRaisesRegex(
                        AssertionError, "not the frozen reference"):
                    verify(reference_sha256=None, **changes)

            def change(folder, edit, prefix="teacher-0-0", index=0):
                """Edit one prefix's arrays, and record the new file's digest in its receipt."""
                path, report = receipts / "raw" / folder / f"actual-{prefix}.npz", receipts / f"{folder}.json"
                before = path.read_bytes(), report.read_bytes()
                with np.load(path) as archive:
                    arrays = {name: archive[name].copy() for name in archive.files}
                document = json.loads(before[1])
                edit(arrays, document["prefixes"][index])
                np.savez(path, **arrays)
                document["prefixes"][index]["actual_sha256"] = sha256(path.read_bytes()).hexdigest()
                report.write_text(json.dumps(document))
                try:
                    verify()
                finally:
                    path.write_bytes(before[0])
                    report.write_bytes(before[1])

            def replace(name, function):
                return lambda arrays, entry: arrays.__setitem__(name, function(arrays[name]))

            def empty(arrays, entry):
                for name in _EXPECTED_RESERVED_RANGES:
                    arrays[name] = np.empty(0, np.uint8)
                    entry["reserved_ranges"][name]["bytes"] = 0

            def nudge(arrays, entry):
                arrays["l1_rec"].flat[0] += np.float32(2.0**-12)

            for name, folder, edit, reason in (
                ("empty reserved ranges", "native", empty, r"reserved \S+ is uint8\(0,\)"),
                ("short reserved range", "native", replace("l3_kpool_reserved_48", lambda a: a[:1]), "reserved l3_kpool"),
                ("float64 state", "native", replace("l0_rec", lambda a: a.astype(np.float64)), "raw state l0_rec"),
                ("float32 pool", "diagnostic", replace("l3_vpool", lambda a: a.astype(np.float32)), "raw state l3_vpool"),
                ("second token", "native", replace("sampled_token_ids", lambda a: np.append(a, np.int32(999999))),
                 "not one int32 token"),
                ("fractional token", "native", replace("sampled_token_ids", lambda a: a + 0.9), "not one int32 token"),
                ("negative token", "native", replace("sampled_token_ids", lambda a: a - 2**20), "out of vocab"),
                ("stale state error", "native", nudge, "recorded error of state l1_rec"),
                ("stale logit error", "diagnostic", replace("logits", lambda a: a + np.float32(0.01)),
                 "recorded logit error"),
                ("short logits", "diagnostic", replace("logits", lambda a: a[:256]), "finite float32 scores"),
                ("not a number", "diagnostic", replace("l0_conv", lambda a: a * np.float32("nan")), "not finite"),
                ("extra array", "native", lambda arrays, entry: arrays.update(extra=np.zeros(1)), "array inventory"),
                ("stale reserved size", "native",
                 lambda arrays, entry: entry["reserved_ranges"]["l0_rec_padding"].update(bytes=1), "recorded reserved range"),
            ):
                with self.subTest(name), self.assertRaisesRegex(AssertionError, reason):
                    change(folder, edit)

            extra = receipts / "raw" / "native" / "actual-teacher-9-9.npz"
            extra.write_bytes(b"")
            with self.subTest("unlisted prefix file"), self.assertRaisesRegex(AssertionError, "do not match the campaign"):
                verify()
            extra.unlink()

            # Decode rows are read from generation_logits, whose first row has to continue the prompt.
            path, quality, original = reference / "quantized.npz", reference / "quality.json", {}
            for file in (path, quality, *(receipts / f"{c}.json" for c in ("native", "diagnostic", "public", "alt", "faults"))):
                original[file] = file.read_bytes()
            with np.load(path) as archive:
                rows = {name: archive[name] for name in archive.files}
            self.assertEqual([rows[f"{kind}_{i}"].shape for kind in ("logits", "generation_logits") for i in range(3)],
                             [(n, VOCAB_SIZE_PP16) for n in (17, 11, 18, 3, 3, 3)])
            broken = rows["generation_logits_1"].copy()
            broken[0, 0] = 1.0
            wrong = rows["generation_logits_2"].copy()
            wrong[2, 7] = 9.0
            for name, arrays, reason in (
                ("decode rows appended to the prompt rows",
                 {f"logits_{i}": np.concatenate([rows[f"logits_{i}"], rows[f"generation_logits_{i}"][1:]])
                  for i in range(3)}, "array inventory"),
                ("unrelated generation", {**rows, "generation_logits_1": broken}, "does not continue"),
                ("changed decode decision", {**rows, "generation_logits_2": wrong}, "oracle token decision mismatch"),
            ):
                np.savez_compressed(path, **arrays)
                document = json.loads(original[quality])
                document["references"]["quantized.npz"] = sha256(path.read_bytes()).hexdigest()
                quality.write_text(json.dumps(document))
                with self.subTest(name), self.assertRaisesRegex(AssertionError, reason):
                    verify()
            for file, content in original.items():
                file.write_bytes(content)
            verify()

            for missing in ("greedy", "logits", "control"):
                file = receipts / f"{missing}.fresh.json.gz"
                content = file.read_bytes()
                file.unlink()
                with self.subTest("no fresh witness", case=missing), self.assertRaisesRegex(
                        AssertionError, f"missing fresh rebuild artifact for {missing}"):
                    verify()
                file.write_bytes(content)

    def test_archived_receipts_without_fresh_witnesses_are_rejected(self):
        """The archived PP16 bundles are valid, but nothing shows that a second build reproduced them."""
        import gzip
        import opentsp_adapters.campaign_verify as cv

        evidence = _require_external_evidence_dir(
            "OPENTSP_PP16_EVIDENCE_DIR",
            "archived PP16 evidence",
            ("rebuild.json", "greedy.json", "greedy.json.gz", "greedy.mlir.gz", "logits.json", "logits.json.gz", "logits.mlir.gz", "control.json", "control.json.gz"),
        )
        rebuild = json.loads((evidence / "rebuild.json").read_text())
        for name in ("greedy", "logits", "control"):
            data = json.loads((evidence / f"{name}.json").read_text())
            witness = json.loads(gzip.decompress((evidence / f"{name}.json.gz").read_bytes()))
            cv._check_source_and_rebuild(name, data, witness, evidence, None)
            with self.subTest(name), self.assertRaisesRegex(
                    AssertionError, f"missing fresh rebuild artifact for {name}"):
                cv._check_source_and_rebuild(name, data, witness, evidence, rebuild)

    def test_campaign_state_extents_match_the_archived_deployment(self):
        """The extents derived from the archived PP16 deployment add up to the bytes measured in its raw files."""
        from opentsp_adapters.campaign_verify import _prefix_layout

        evidence = _require_external_evidence_dir(
            "OPENTSP_PP16_EVIDENCE_DIR",
            "archived PP16 evidence",
            ("greedy.json", "greedy.binding.json"),
        )
        data = json.loads((evidence / "greedy.json").read_text())
        model = json.loads((evidence / "greedy.binding.json").read_text())["model_spec"]
        total = 0
        for prompt in (17, 11, 18):
            for position in range(prompt + 2):
                states, reserved = _prefix_layout(data, model, position)
                self.assertEqual((len(states), len(reserved)), (48, 72))
                total += sum(int(np.prod(shape)) * dtype.itemsize for shape, dtype in reserved.values())
        # Both campaigns, 104 prefixes.
        self.assertEqual(2 * total, 2_170_675_200)
        for changed in ({**model, "head_dim": 128}, {**model, "linear_key_head_dim": 64}):
            with self.assertRaisesRegex(AssertionError, "do not match the bound model"):
                _prefix_layout(data, changed, 0)

    def test_08_run_mutations_specific_reasons_and_expanded_controls(self):
        """run_mutations kills >= 41 specific mutations including all new rebuild/token/reserved controls."""
        import qwen35_campaign_verify as cv

        with tempfile.TemporaryDirectory() as td:
            r, b = cv.build_synthetic_campaign(Path(td), src_root=ROOT, tests_root=TESTS)
            res = cv.run_mutations(r, b, src_root=ROOT, tests_root=TESTS)
            self.assertTrue(res["passed"])
            self.assertGreaterEqual(res["mutants_killed"], 41)
            reasons = res["reasons"]
            expected_categories = {
                "authored_cut_owners": "authored cut",
                "empty_stage_rank": "empty or discontinuous stage",
                "relay_only_or_missing_layer": "embedding or head absent",
                "rebuild_zero_digests": "rebuild",
                "rebuild_altered_fresh_assembly": "rebuild",
                "out_of_vocab_shared_token": "vocab",
                "in_vocab_shared_wrong_token": "oracle",
                "reserved_range_nonzero_with_true_flag": "reserved",
            }
            for name, substr in expected_categories.items():
                self.assertIn(name, reasons)
                self.assertIn(substr, reasons[name].lower(), f"{name}: {reasons[name]!r}")


if __name__ == "__main__":
    unittest.main()
