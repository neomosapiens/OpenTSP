"""Three-engine serving qualification (vLLM, SGLang, Porbeagle) on real OpenTSP ISS.

Fails hard if any engine (vllm, sglang, engine/cp_core) is missing; never skips.
Exercises dense + distributed stateful workloads, causal batching (rows > 1), prefill,
decode, prefix/radix cache reuse, branching/fork, KV page crossings (>= 16 tokens),
PD disaggregation, fault recovery, direct non-language ONNX, standalone collectives,
cross-process ledger reconciliation, and all five breach-injection negative controls.
"""

import argparse
from contextlib import ExitStack
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

for path in (str(ROOT), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from ledger_tampering import check_tampering  # noqa: E402
from serving_isolation import verify_isolation  # noqa: E402

os.environ["OPENTSP_VLLM"] = "1"
os.environ["VLLM_PLUGINS"] = "opentsp"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"

_EXECUTOR_FILES = ("engine.py", "contract.py", "tspc_backend.py")
_EXECUTOR_MODULES = ("engine", "contract", "tspc_backend")


def _resolve_executor_dir(executor_dir=None) -> Path:
    raw = str(executor_dir).strip() if executor_dir else os.environ.get("OPENTSP_EXECUTOR_DIR", "").strip()
    if not raw:
        raise FileNotFoundError(
            "missing external executor directory: set OPENTSP_EXECUTOR_DIR to the directory "
            "containing engine.py, contract.py, and tspc_backend.py"
        )
    exec_dir = Path(raw).resolve()
    if not exec_dir.is_dir():
        raise FileNotFoundError(f"missing external executor directory: {exec_dir}")
    missing = [str(exec_dir / name) for name in _EXECUTOR_FILES if not (exec_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "missing external executor files under OPENTSP_EXECUTOR_DIR: " + ", ".join(missing)
        )
    return exec_dir


def _verify_executor_origin(mod, mod_name: str, exec_dir: Path) -> None:
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        raise RuntimeError(
            f"executor module {mod_name} has no file origin under OPENTSP_EXECUTOR_DIR ({exec_dir})"
        )
    resolved = Path(mod_file).resolve()
    if not resolved.is_relative_to(exec_dir):
        raise RuntimeError(
            f"executor module {mod_name} resolved outside OPENTSP_EXECUTOR_DIR ({exec_dir}): {resolved}"
        )


def _ensure_executor_on_path(executor_dir=None) -> Path:
    exec_dir = _resolve_executor_dir(executor_dir)
    for mod_name in _EXECUTOR_MODULES:
        existing = sys.modules.get(mod_name)
        if existing is not None:
            _verify_executor_origin(existing, mod_name, exec_dir)
    exec_str = str(exec_dir)
    if exec_str in sys.path:
        sys.path.remove(exec_str)
    sys.path.insert(0, exec_str)
    return exec_dir


def _require_engines(executor_dir=None):
    exec_dir = _ensure_executor_on_path(executor_dir)
    required = {
        "vllm": importlib.import_module("vllm"),
        "opentsp_vllm": importlib.import_module("opentsp_vllm"),
        "sglang": importlib.import_module("sglang"),
        "engine": importlib.import_module("engine"),
        "cp_core": importlib.import_module("cp_core"),
        "tspc_backend": importlib.import_module("tspc_backend"),
    }
    for mod_name in ("engine", "tspc_backend"):
        _verify_executor_origin(required[mod_name], mod_name, exec_dir)
    return required


def _tok_json(vocab):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok = Tokenizer(WordLevel({f"t{i}": i for i in range(vocab)}, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    return tok.to_str()


def _prompt_text(ids):
    return " ".join(f"t{i}" for i in ids)


def _prepare_bundles(work: Path):
    import torch
    from safetensors.torch import save_file
    import opentsp_models
    from tspc import staged
    from tspc.contracts import DeploymentConfig
    from tspc.decoder import DecoderSpec
    from tspc.loader import DeploymentManifest
    from tspc.model_binding import write_binding
    from opentsp_models import qwen3_5 as Q
    from tspc.pipeline import compile_fx
    from tspc.quantization import QuantizationSpec
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_checkpoint, prepare_checkpoint

    bundles = {}
    ots_asm = os.environ["OTS_ASM"]
    tspc_opt = os.environ["TSPC_OPT"]
    tspc_sched = os.environ["TSPC_SCHED"]

    # 1. Bundle A: Compact 2-layer dense GPT-2 HF model (rows=2, slots=96, full_logits)
    dense_model = work / "dense_gpt2_model"
    dense_model.mkdir(parents=True, exist_ok=True)
    dense_cfg = {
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
    (dense_model / "config.json").write_text(json.dumps(dense_cfg))
    (dense_model / "tokenizer.json").write_text(_tok_json(64))
    (dense_model / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    rng = np.random.default_rng(7)
    def wt(shape): return torch.tensor(rng.standard_normal(shape) * 0.05, dtype=torch.float32)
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
    save_file(sd, str(dense_model / "model.safetensors"))
    ml = opentsp_models.ModelLayers(str(dense_model), input_mode="token_ids", context_bound=64)
    dense_plan = {
        "version": 1, "profile": "ref", "rows": 2,
        "input_mode": "token_ids", "output_mode": "greedy_id",
        "capacity": {"context": 64},
        "meshes": [{"name": "m", "axes": [{"name": "tp", "size": 1}], "chips": [0]}],
        "stages": [{"id": 0, "mesh": "m", "mode": "cutter"}],
    }
    dense_comp = staged.compile_plan_compositional(
        ml, dense_plan, tspc_opt, tspc_sched, ots_asm,
        rows=2, slots=96, state_slots=1, work_dir=work / "dense_bundle",
    )
    bundles["dense"] = {
        "bundle": Path(dense_comp["deployment_manifest"]),
        "model": dense_model,
    }

    logits_comp = staged.compile_plan_compositional(
        ml, dict(dense_plan, output_mode="full_logits"), tspc_opt, tspc_sched, ots_asm,
        rows=2, slots=96, state_slots=1, work_dir=work / "dense_logits_bundle",
    )
    bundles["dense_logits"] = {
        "bundle": Path(logits_comp["deployment_manifest"]),
        "model": dense_model,
    }

    # 2. Bundle B: Distributed Stateful PP2 uncut Qwen3.5 w4a8 (rows=2, slots=96, state_slots=4, greedy_id)
    q_raw = {
        "model_type": "qwen3_5_text",
        "architectures": ["Qwen3_5ForCausalLM"],
        "hidden_size": 16, "intermediate_size": 32, "vocab_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
        "linear_num_key_heads": 2, "linear_num_value_heads": 2,
        "linear_key_head_dim": 4, "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4, "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    }
    cfg = Q.Config(q_raw)
    precision = QuantizationSpec(version=2, group_size=16, activation="dynamic_symmetric_per_row",
                                 activation_scaling="square_rsqrt_f32")
    rng_q = np.random.default_rng(317)
    # Large enough that the recurrent state decides the tokens: at 0.025 a request reading another's state still
    # produced the right ones.
    tensors = {name: (rng_q.standard_normal(shape) * 0.6).astype(np.float32)
               for name, shape, _, role in Q.arg_specs(cfg, 2, 6, 96, 4) if role == "weight"}
    selected = {name: None for name, _, dtype, role in Q.arg_specs(cfg, 2, 6, 96, 4)
                if role == "weight" and dtype == "f16" and name != "wte"}
    prepare_checkpoint(work / "q_ckpt", tensors, selected, precision, provenance={"kind": "synthetic_fixture"},
                       exception_dtypes={"wte": "f16"})
    ckpt = QuantizedCheckpoint(work / "q_ckpt")
    q_model = work / "q_model"
    package_checkpoint(ckpt, q_model, {
        "config.json": json.dumps(q_raw).encode(),
        "tokenizer.json": _tok_json(32).encode(),
        "tokenizer_config.json": json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}).encode(),
    })
    step = Q.Step(cfg, 2, 6, 96, 4, quantization=ckpt.spec, precision_exceptions={"wte": "f16"},
                  input_mode="token_ids", context_bound=48, vocab_argmax=True)
    types = dict(f32=torch.float32, f16=torch.float16, i8=torch.int8, i32=torch.int32)
    args = [torch.empty(shape, device="meta", dtype=types[t]) for _, shape, t, _ in step.specs]
    decoder = DecoderSpec(cfg.layers, cfg.vocab, 96, 4, 48, rows=2,
                          derived_weights=("rope_cos_table", "rope_sin_table"))
    q_dep = compile_fx(step, step.specs, args, decoder=decoder, weights=ckpt,
                       config=DeploymentConfig(profile="ref", ranks=2, stages=2),
                       work_dir=work / "qwen35_pp2_bundle")
    q_man = DeploymentManifest.read(q_dep)
    write_binding(q_dep.parent, q_man.data, cfg)
    bundles["qwen35_pp2"] = {
        "bundle": q_dep.parent / "deployment.json",
        "model": q_model,
    }

    # 3. Bundle C: Porbeagle DP=2 hybrid (2 replicas x 2 stages, rows=2, slots=64, state_slots=4)
    import opentsp_models
    cfg_dp = Q.Config(dict(q_raw, num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                           vocab_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                           linear_num_key_heads=2, linear_num_value_heads=2,
                           linear_key_head_dim=8, linear_value_head_dim=8,
                           layer_types=["linear_attention", "full_attention"]))
    ml_dp = opentsp_models.ModelLayers.from_spec("qwen3_5", cfg_dp, input_mode="token_ids", context_bound=64)
    dp_plan = {
        "version": 1, "profile": "ref", "dp_replicas": 2, "weight_banks": 2,
        "input_mode": "token_ids", "output_mode": "greedy_id",
        "capacity": {"context": 64},
        "meshes": [{"name": f"m{i}", "axes": [{"name": "tp", "size": 1}], "chips": [i]} for i in range(2)],
        "stages": [{"id": i, "mesh": f"m{i}", "mode": "explicit", "first_layer": i, "end_layer": i + 1}
                   for i in range(2)],
    }
    dp_comp = staged.compile_plan_compositional(
        ml_dp, dp_plan, tspc_opt, tspc_sched, ots_asm,
        rows=2, slots=64, state_slots=4, work_dir=work / "qwen35_dp2_bundle",
    )
    bundles["qwen35_dp2"] = {
        "bundle": Path(dp_comp["deployment_manifest"]),
        "cfg": cfg_dp,
    }
    return bundles


def _oracle_generate(kind, model_dir, prompt_list, max_tokens=3):
    from opentsp_adapters.campaign_verify import eager_reference_generate_dense, eager_reference_generate_qwen35

    if kind == "dense":
        return eager_reference_generate_dense(model_dir, prompt_list, max_tokens=max_tokens)
    return eager_reference_generate_qwen35(model_dir, prompt_list, max_tokens=max_tokens)


def verify_vllm(bundles, work: Path):
    from opentsp_adapters.compiled_chip import CompiledChip, engine_kwargs
    from opentsp_adapters.observer import (
        HostDeviceLedger, HostExecutionGuard, LedgerExpectation, authenticate_engine, reconcile_ledger,
    )
    from tspc.loader import DeploymentManifest
    from tspc.model_binding import execution_identity
    from vllm import LLM, SamplingParams
    import vllm

    auth = authenticate_engine("vllm", vllm)
    results = {"auth": auth}
    shared16 = [((i * 3) % 25) + 1 for i in range(16)]
    prompts_dense = [shared16 + [4], shared16 + [9], shared16 + [12]]
    prompts_qwen = [shared16 + [3], shared16 + [7], shared16 + [11]]

    for kind, prompts in (("dense", prompts_dense), ("qwen35_pp2", prompts_qwen)):
        info = bundles[kind]
        man = DeploymentManifest.read(info["bundle"])
        src_digest = execution_identity(man.data)
        topo_chips = man.topology()["chips"]
        oracle = _oracle_generate(kind, info["model"], prompts, max_tokens=3)
        ledger_path = work / f"vllm_{kind}.jsonl"
        old_log = os.environ.get("OPENTSP_OBSERVATION_LOG")
        old_strict = os.environ.get("OPENTSP_STRICT_STEP_GUARD")
        os.environ["OPENTSP_OBSERVATION_LOG"] = str(ledger_path)
        os.environ["OPENTSP_STRICT_STEP_GUARD"] = "1"
        try:
            kw = engine_kwargs(
                info["bundle"], info["model"],
                max_num_seqs=2, max_num_batched_tokens=2, enable_prefix_caching=True,
                num_gpu_blocks=5,
            )
            llm = LLM(model=str(info["model"]), **kw)
            try:
                sp = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
                # Guard online generation strictly after one-time resident loading on both dense and hybrid.
                with HostExecutionGuard(
                    ledger=HostDeviceLedger(ledger_path),
                    strict_math=True,
                    disallow_model_helpers=True,
                    disallow_undeclared_reads=True,
                ):
                    # Wave 1 populates prefix cache; Wave 2 runs 2 requests concurrently (causal batching + prefix reuse + branch/fork).
                    out1 = llm.generate([{"prompt_token_ids": prompts[0]}], sp, use_tqdm=False)
                    out2 = llm.generate([{"prompt_token_ids": prompts[1]}, {"prompt_token_ids": prompts[2]}], sp, use_tqdm=False)
                all_out = out1 + out2
                got = [list(o.outputs[0].token_ids) for o in all_out]
                assert got == oracle, f"vLLM {kind} mismatch: got={got} oracle={oracle}"
            finally:
                llm.llm_engine.engine_core.shutdown()
        finally:
            if old_log is None:
                os.environ.pop("OPENTSP_OBSERVATION_LOG", None)
            else:
                os.environ["OPENTSP_OBSERVATION_LOG"] = old_log
            if old_strict is None:
                os.environ.pop("OPENTSP_STRICT_STEP_GUARD", None)
            else:
                os.environ["OPENTSP_STRICT_STEP_GUARD"] = old_strict

        expected = LedgerExpectation.from_bundle(man, zip(prompts, got, strict=True))
        recon = reconcile_ledger(
            ledger_path,
            min_host_steps=3,
            min_device_runs=3,
            expected_source_digest=src_digest,
            expected_chips=topo_chips,
            expected=expected,
        )
        tampering = check_tampering(ledger_path, expected)
        # PD disaggregation across two separate CompiledChip instances + fault recovery check under strict guards.
        pd_ledger_path = work / f"vllm_{kind}_pd.jsonl"
        pd_ledger = HostDeviceLedger(pd_ledger_path)
        producer = CompiledChip(info["bundle"], info["model"], observer=pd_ledger)
        consumer = CompiledChip(info["bundle"], info["model"], observer=pd_ledger)
        try:
            producer.load_model(str(info["model"]))
            consumer.load_model(str(info["model"]))
            from opentsp_vllm.contracts import PlanRequest

            p0 = prompts[0]
            first_gen = []
            with HostExecutionGuard(
                ledger=pd_ledger,
                strict_math=True,
                disallow_model_helpers=True,
                disallow_undeclared_reads=True,
            ):
                for pos in range(len(p0)):
                    res = producer.step(producer.plan_step([PlanRequest("pd-req", p0, [1, 2], pos, 1)]))
                    if pos == len(p0) - 1:
                        assert res.logits is None
                        first_gen.append(int(res.sampled_token_ids[0]))
                with HostExecutionGuard.allow_state_transfer("vllm prefill/decode handoff"):
                    state_payload = producer.export_request_state("pd-req")
                    consumer.import_request_state("pd-req-c", state_payload, [3, 4])
                known = list(p0) + first_gen
                for step_i in range(2):
                    pos = len(p0) + step_i
                    res = consumer.step(consumer.plan_step([PlanRequest("pd-req-c", known, [3, 4], pos, 1)]))
                    assert res.logits is None
                    tok = int(res.sampled_token_ids[0])
                    first_gen.append(tok)
                    known.append(tok)
            assert first_gen == oracle[0], f"vLLM PD disagg {kind} mismatch: {first_gen} vs {oracle[0]}"

            # Fault injection + clean recovery
            from tspc.faults import DeviceFault
            producer._failed_io(DeviceFault(
                "CHIP_EXECUTION_ERROR", "injected fault", scope="replica", recoverable=False, pre_side_effect=False
            ))
            assert producer.failure is not None
        finally:
            producer.close()
            consumer.close()

        pd_recon = reconcile_ledger(
            pd_ledger_path,
            min_host_steps=len(prompts[0]) + 2,
            min_device_runs=len(prompts[0]) + 2,
            expected_source_digest=src_digest,
            expected_chips=topo_chips,
            expected=LedgerExpectation.from_bundle(man, [(prompts[0], first_gen)]),
        )
        rec_chip = CompiledChip(info["bundle"], info["model"], observer=pd_ledger)
        try:
            rec_chip.load_model(str(info["model"]))
            from opentsp_vllm.contracts import PlanRequest

            p0 = prompts[0]
            recovered = []
            with HostExecutionGuard(
                ledger=pd_ledger,
                strict_math=True,
                disallow_model_helpers=True,
                disallow_undeclared_reads=True,
            ):
                for pos in range(len(p0)):
                    res = rec_chip.step(rec_chip.plan_step([PlanRequest("rec-req", p0, [1, 2], pos, 1)]))
                    if pos == len(p0) - 1:
                        recovered.append(int(res.sampled_token_ids[0]))
                known = list(p0) + recovered
                for step_i in range(2):
                    res = rec_chip.step(rec_chip.plan_step([PlanRequest("rec-req", known, [1, 2], len(p0) + step_i, 1)]))
                    recovered.append(int(res.sampled_token_ids[0]))
                    known.append(recovered[-1])
        finally:
            rec_chip.close()
        assert recovered == oracle[0]
        results[kind] = {"oracle": oracle, "ledger": recon, "tampering_rejected": tampering, "pd_disagg": first_gen, "pd_ledger": pd_recon, "fault_recovered": True}
    return results


def verify_sglang(bundles, work: Path):
    import sglang
    from opentsp_adapters.observer import (
        HostDeviceLedger, HostExecutionGuard, LedgerExpectation, authenticate_engine, reconcile_ledger,
    )
    from opentsp_adapters.sglang_backend import OpenTspModelRunner, launch_sglang_engine
    from tspc.loader import DeploymentManifest
    from tspc.model_binding import execution_identity

    auth = authenticate_engine("sglang", sglang)
    results = {"auth": auth}
    shared16 = [((i * 3) % 25) + 1 for i in range(16)]
    prompts_dense = [shared16 + [4], shared16 + [9], shared16 + [12]]
    prompts_qwen = [shared16 + [3], shared16 + [7], shared16 + [11]]

    for kind, prompts in (("dense", prompts_dense), ("qwen35_pp2", prompts_qwen)):
        info = bundles[kind]
        man = DeploymentManifest.read(info["bundle"])
        src_digest = execution_identity(man.data)
        topo_chips = man.topology()["chips"]
        oracle = _oracle_generate(kind, info["model"], prompts, max_tokens=3)
        ledger_path = work / f"sglang_{kind}.jsonl"
        with launch_sglang_engine(
            info["bundle"], info["model"], observation_log=ledger_path,
            strict_host_guard=True,
        ) as eng:
            # Wave 1: seed radix cache with shared 16-token prefix
            r1 = eng.generate(
                input_ids=[prompts[0]],
                sampling_params={"temperature": 0.0, "max_new_tokens": 3, "ignore_eos": True},
            )
            # Wave 2: causal batching + radix prefix hit + fork/branch + page crossing >= 16
            r2 = eng.generate(
                input_ids=[prompts[1], prompts[2]],
                sampling_params={"temperature": 0.0, "max_new_tokens": 3, "ignore_eos": True},
            )
            got = [out["output_ids"][:3] for out in (r1 + r2)]
            assert got == oracle, f"SGLang {kind} mismatch: got={got} oracle={oracle}"

        expected = LedgerExpectation.from_bundle(man, zip(prompts, got, strict=True))
        recon = reconcile_ledger(
            ledger_path,
            min_host_steps=3,
            min_device_runs=3,
            require_subprocesses=True,
            expected_source_digest=src_digest,
            expected_chips=topo_chips,
            expected=expected,
        )
        tampering = check_tampering(ledger_path, expected)
        assert len(recon["device_pids"]) >= 1
        # Verify SGLang worker PD state transfer under strict host guard & causal ledger reconciliation.
        pd_ledger_path = work / f"sglang_{kind}_pd.jsonl"
        pd_ledger = HostDeviceLedger(pd_ledger_path)
        p_runner = OpenTspModelRunner.standalone(info["bundle"], info["model"], observation_log=pd_ledger_path)
        c_runner = OpenTspModelRunner.standalone(info["bundle"], info["model"], observation_log=pd_ledger_path)
        try:
            p0 = prompts[0]
            with HostExecutionGuard(
                ledger=pd_ledger,
                strict_math=True,
                disallow_model_helpers=True,
                disallow_undeclared_reads=True,
            ):
                with HostExecutionGuard.allow_state_transfer("sglang prefill/decode handoff"):
                    toks, st = p_runner.prefill_and_export("sgl-pd", p0)
                    c_runner.import_and_register("sgl-pd-c", st, dst_blocks=[3, 4])
                known = list(p0) + [toks[0]]
                for _ in range(2):
                    toks.append(c_runner.decode_next("sgl-pd-c", known))
                    known.append(toks[-1])
            assert toks == oracle[0], f"SGLang PD mismatch: {toks} vs {oracle[0]}"
        finally:
            p_runner.close()
            c_runner.close()
        pd_recon = reconcile_ledger(
            pd_ledger_path,
            min_host_steps=3,
            min_device_runs=3,
            expected_source_digest=src_digest,
            expected_chips=topo_chips,
            expected=LedgerExpectation.from_bundle(man, [(prompts[0], toks)]),
        )
        results[kind] = {"oracle": oracle, "ledger": recon, "tampering_rejected": tampering, "pd_disagg": toks, "pd_ledger": pd_recon}
    return results


def verify_porbeagle(bundles, work: Path, executor_dir=None):
    exec_dir = _ensure_executor_on_path(executor_dir)
    import cp_core
    from engine import Engine
    _verify_executor_origin(sys.modules["engine"], "engine", exec_dir)
    from tspc.loader import DeploymentManifest, admit_cluster
    from tspc import staged
    from tspc.model_binding import execution_identity
    from tspc_backend import TspcBackend
    from opentsp_adapters._serving_models import open_model
    from opentsp_adapters.observer import (
        HostDeviceLedger,
        HostExecutionGuard,
        LedgerExpectation,
        ObservedDriverFactory,
        authenticate_engine,
        reconcile_ledger,
    )

    auth = authenticate_engine("porbeagle", (Engine, cp_core, TspcBackend))
    results = {"auth": auth}
    shared16 = [((i * 3) % 25) + 1 for i in range(16)]
    prompts_dense = [shared16 + [4], shared16 + [9]]
    prompts_qwen = [shared16 + [3], shared16 + [7]]

    for kind, prompts in (("dense", prompts_dense), ("qwen35_pp2", prompts_qwen)):
        info = bundles[kind]
        oracle = _oracle_generate(kind, info["model"], prompts, max_tokens=3)
        ledger_path = work / f"porbeagle_{kind}.jsonl"
        ledger = HostDeviceLedger(ledger_path)
        model = open_model(info["model"])
        manifest = DeploymentManifest.read(info["bundle"])
        src_digest = execution_identity(manifest.data)
        topo = manifest.topology()
        resident, embed = model.residents(str(info["model"]), manifest.data)
        assert embed is None, f"expected device-resident input_mode='token_ids' for {kind}"

        driver = ObservedDriverFactory(ledger, profile=manifest.data["profile"], source_digest=src_digest)
        be = TspcBackend.from_deployment(
            manifest, resident, None, os.environ["OTS_ASM"],
            allocated_chips=range(topo["chips"]), topology=topo,
            device_driver=driver, observer=ledger, snapshot_interval=1,
        )
        try:
            with HostExecutionGuard(
                ledger=ledger,
                strict_math=True,
                disallow_model_helpers=True,
                disallow_undeclared_reads=True,
            ):
                eng = Engine(be, num_blocks=4, chunk=2, budget=4, max_running=2, validate=True)
                eng.add(1, prompts[0], 3)
                eng.run()
                eng.add(2, prompts[1], 3)
                eng.run()
                got = [eng.core.tokens(1)[-3:], eng.core.tokens(2)[-3:]]
                assert got == oracle[:2], f"Porbeagle {kind} mismatch: got={got} oracle={oracle[:2]}"

                # PD disaggregation transfer + fault recovery on second backend
                be2 = TspcBackend.from_deployment(
                    manifest, resident, None, os.environ["OTS_ASM"],
                    allocated_chips=range(topo["chips"]), topology=topo,
                    device_driver=driver, observer=ledger,
                )
                try:
                    with HostExecutionGuard.allow_state_transfer("porbeagle prefill/decode handoff"):
                        snap = be.export_request_state(rank=0)
                        be2.import_request_state(snap, rank=0)
                    be2._step_failed = True
                    assert not be2.health()
                    be2.reset()
                    assert be2.health()
                    with HostExecutionGuard.allow_state_transfer("porbeagle recovery"):
                        be2.import_request_state(snap, rank=0)
                finally:
                    be2.close()
        finally:
            be.close()

        expected = LedgerExpectation.from_bundle(manifest, zip(prompts, got, strict=True))
        recon = reconcile_ledger(
            ledger_path,
            min_host_steps=4,
            min_device_runs=4,
            require_pids=[os.getpid()],
            expected_source_digest=src_digest,
            expected_chips=topo["chips"],
            expected=expected,
        )
        tampering = check_tampering(ledger_path, expected)
        results[kind] = {"oracle": oracle[:2], "ledger": recon, "tampering_rejected": tampering}

    # Also test DP=2 Hybrid with token_ids (zero host input builder) + sessions/forking on Porbeagle Engine + real ISS
    dp_info = bundles["qwen35_dp2"]
    dp_ledger_path = work / "porbeagle_dp2.jsonl"
    dp_ledger = HostDeviceLedger(dp_ledger_path)
    dp_man = DeploymentManifest.read(dp_info["bundle"])
    dp_src_digest = execution_identity(dp_man.data)
    dp_topo = dp_man.topology()
    dp_adm = admit_cluster(dp_man, range(dp_topo["chips"]), dp_topo)
    weights = {}
    for stage in dp_man.data["stages"]:
        tmpl = dp_adm.templates[stage["tmpl_key"]]
        syn = staged._synthesize_stage_args(tmpl.arg_specs, seed=1 + stage["stage_id"])
        for n, _, _, role in tmpl.arg_specs:
            if role == "weight":
                weights[stage["sym_remap"].get(n, n)] = syn[n]

    dp_driver = ObservedDriverFactory(dp_ledger, profile=dp_man.data["profile"], source_digest=dp_src_digest)
    dp_be = TspcBackend.from_deployment(
        dp_man, weights.__getitem__, None, os.environ["OTS_ASM"],
        allocated_chips=range(dp_topo["chips"]), topology=dp_topo,
        device_driver=dp_driver, observer=dp_ledger, snapshot_interval=1,
    )
    try:
        with HostExecutionGuard(
            ledger=dp_ledger,
            strict_math=True,
            disallow_model_helpers=True,
            disallow_undeclared_reads=True,
        ):
            eng = Engine(dp_be, chunk=16, budget=32, max_running=4, validate=True, reclaim_on_expire=True)
            eng.core.add_session(1, [7] * 17, 2)
            eng.core.add_session(2, [8] * 17, 2)
            eng.run()
            eng.core.fork(3, 2)
            eng.core.resume(3, [10], 1)
            eng.run()
            assert len(eng.core.tokens(3)) >= 19
    finally:
        dp_be.close()
    results["qwen35_dp2"] = reconcile_ledger(
        dp_ledger_path,
        min_host_steps=3,
        min_device_runs=3,
        require_pids=[os.getpid()],
        expected_source_digest=dp_src_digest,
        require_output_digest=True,
    )
    return results


def verify_engine_negative_controls(bundles, work: Path):
    from opentsp_adapters.compiled_chip import CompiledChip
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
    from opentsp_adapters.sglang_backend import _subproc_guard_breach_probe
    from opentsp_models import weights as wmod

    results = {}
    info = bundles["qwen35_pp2"]
    ledger_path = work / "eng_neg.jsonl"
    ledger = HostDeviceLedger(ledger_path)

    # 1. ENGINE_STUB_DETECTED
    for name in ("vllm", "sglang", "porbeagle"):
        try:
            authenticate_engine(name, SimpleNamespace(step=lambda *a: None, Magic=MagicMock()), ledger=ledger)
            raise AssertionError(f"stub accepted for {name}")
        except HostPolicyViolation as exc:
            assert exc.code == "ENGINE_STUB_DETECTED", exc
    results["ENGINE_STUB_DETECTED"] = True

    # A scheduler process that cannot find the plugin would serve from the host CPU.
    from opentsp_adapters.sglang_backend import launch_sglang_engine
    saved = os.environ.get("SGLANG_PLUGINS")
    os.environ["SGLANG_PLUGINS"] = "another-plugin"
    try:
        with launch_sglang_engine(info["bundle"], info["model"]):
            raise AssertionError("SGLang launched without the OpenTSP plugin")
    except RuntimeError as exc:
        assert "does not find the opentsp plugin" in str(exc), exc
    finally:
        os.environ.pop("SGLANG_PLUGINS")
        if saved is not None:
            os.environ["SGLANG_PLUGINS"] = saved
    results["SGLANG_WITHOUT_PLUGIN"] = True

    # 2. ABSENT_WORKER_TRACE (worker subprocess missing device logs)
    absent = work / "absent_eng.jsonl"
    al = HostDeviceLedger(absent)
    al.record_host_step("sglang_worker", input_digest="req0")
    try:
        reconcile_ledger(absent, min_host_steps=1, min_device_runs=1, require_subprocesses=True)
        raise AssertionError("absent sglang worker trace accepted")
    except HostPolicyViolation as exc:
        assert exc.code == "ABSENT_WORKER_TRACE", exc
    results["ABSENT_WORKER_TRACE"] = True

    # 3. UNDECLARED_HOST_READ (raw SRAM read inside HostExecutionGuard)
    chip = CompiledChip(info["bundle"], info["model"], device_driver=None)
    chip.load_model(str(info["model"]))
    try:
        raw_sys = chip._replica.program.stages[0].runtime.sys
        if not isinstance(raw_sys, ObservedDevice):
            obs = ObservedDevice(raw_sys, ledger=ledger)
        else:
            obs = raw_sys
        try:
            with HostExecutionGuard(ledger=ledger, disallow_undeclared_reads=True):
                obs.read_words(0, 0, 0, 1)
            raise AssertionError("undeclared host read succeeded")
        except HostPolicyViolation as exc:
            assert exc.code == "UNDECLARED_HOST_READ", exc
    finally:
        chip.close()
    results["UNDECLARED_HOST_READ"] = True

    # 4. HOST_MODEL_ARITHMETIC in main, worker thread, and spawned subprocess
    with HostExecutionGuard(ledger=ledger, disallow_model_helpers=True, strict_math=True):
        try:
            wmod.row_inputs(None, None, 0, 0)
            raise AssertionError("host model helper succeeded under guard")
        except HostPolicyViolation as exc:
            assert exc.code == "HOST_MODEL_ARITHMETIC", exc
    thr_err = {}

    def _thr():
        try:
            arr = ModelValueTaint.taint_array(np.ones((2, 2), np.float32), source="qwen_logits", ledger=ledger)
            with HostExecutionGuard(ledger=ledger, strict_math=True):
                _ = arr @ np.ones((2, 2), np.float32)
        except HostPolicyViolation as exc:
            thr_err["code"] = exc.code

    t = threading.Thread(target=_thr)
    t.start()
    t.join()
    assert thr_err.get("code") == "HOST_MODEL_ARITHMETIC", thr_err

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_subproc_guard_breach_probe, args=(str(ledger_path), q))
    p.start()
    sub = q.get(timeout=60)
    p.join(timeout=30)
    assert p.exitcode == 0 and sub.get("code") == "HOST_MODEL_ARITHMETIC", sub
    results["HOST_MODEL_ARITHMETIC"] = True

    # 5. UNAUTHORIZED_DATA_DEPENDENT_DISPATCH
    tainted = ModelValueTaint.taint_array(np.array([3], np.int32), source="sampled_id", ledger=ledger)
    try:
        with DispatchAudit(ledger=ledger) as audit:
            audit.select("dynamic_route", condition_value=tainted)
        raise AssertionError("unauthorized data-dependent dispatch succeeded")
    except HostPolicyViolation as exc:
        assert exc.code == "UNAUTHORIZED_DATA_DEPENDENT_DISPATCH", exc
    results["UNAUTHORIZED_DATA_DEPENDENT_DISPATCH"] = True
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--executor-dir", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    exec_dir_arg = args.executor_dir.strip() or None
    if exec_dir_arg:
        os.environ["OPENTSP_EXECUTOR_DIR"] = str(_resolve_executor_dir(exec_dir_arg))
    engines = _require_engines(exec_dir_arg)
    with ExitStack() as stack:
        work = args.work or Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="tspc-serving-")))
        work.mkdir(parents=True, exist_ok=True)
        bundles = _prepare_bundles(work)
        report = {
            "versions": {k: getattr(v, "__version__", "local") for k, v in engines.items()},
            "vllm": verify_vllm(bundles, work),
            "sglang": verify_sglang(bundles, work),
            "porbeagle": verify_porbeagle(bundles, work),
            "isolation": verify_isolation(bundles, work),
            "negative_controls": verify_engine_negative_controls(bundles, work),
        }
        # Also confirm direct non-language + standalone collectives work in the engine environment.
        import compiler_serving_contract_check as sc

        env_tools = {k: os.environ[k] for k in ("TSPC_IMPORT", "TSPC_OPT", "TSPC_SCHED", "OTS_ASM")}
        report["direct_non_language"] = sc.check_direct_non_language()
        report["standalone_collectives"] = sc.check_standalone_collectives(env_tools)
        report["wall_seconds"] = round(time.perf_counter() - t0, 2)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"3-engine serving check PASSED in {report['wall_seconds']}s")


if __name__ == "__main__":
    main()
