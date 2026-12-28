"""The loaders of the Kimi, Qwen4 and DeepSeek step functions refuse what they do not compute."""
import dataclasses
import importlib
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from opentsp_models import deepseek_v41, kimi_linear, qwen4_exp


def _verify_reference_origin(mod, mod_name: str, ref_root: Path) -> None:
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        raise RuntimeError(
            f"reference module {mod_name} has no file origin under OPENTSP_REFERENCE_ROOT ({ref_root})"
        )
    resolved = Path(mod_file).resolve()
    if "opentsp_models" in resolved.parts or not resolved.is_relative_to(ref_root):
        raise RuntimeError(
            f"reference module {mod_name} resolved outside OPENTSP_REFERENCE_ROOT ({ref_root}): {resolved}"
        )


def _load_reference_modules(family: str, required_relpaths, module_names, extra_imports=(), extra_sys_path=()):
    raw = os.environ.get("OPENTSP_REFERENCE_ROOT", "").strip()
    if not raw:
        raise FileNotFoundError(
            f"missing {family} reference directory: set OPENTSP_REFERENCE_ROOT to the directory containing "
            f"models/{family}/ and executor/contract.py"
        )
    ref_root = Path(raw).resolve()
    if not ref_root.is_dir():
        raise FileNotFoundError(f"missing {family} reference root directory: {ref_root}")
    missing = [str(ref_root / rel) for rel in required_relpaths if not (ref_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing {family} reference files under OPENTSP_REFERENCE_ROOT: " + ", ".join(missing)
        )
    for mod_name in module_names:
        existing = sys.modules.get(mod_name)
        if existing is not None:
            _verify_reference_origin(existing, mod_name, ref_root)
    saved_path = list(sys.path)
    try:
        sys.path[:0] = [str(ref_root), *(str(p) for p in extra_sys_path)]
        loaded = {}
        for mod_name in module_names:
            mod = importlib.import_module(mod_name)
            _verify_reference_origin(mod, mod_name, ref_root)
            loaded[mod_name] = mod
        for mod_name in extra_imports:
            loaded[mod_name] = importlib.import_module(mod_name)
        for mod_name in module_names:
            _verify_reference_origin(sys.modules[mod_name], mod_name, ref_root)
    finally:
        sys.path[:] = saved_path
    return loaded

KIMI = dict(
    vocab_size=64, hidden_size=16, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
    intermediate_size=24, hidden_act="situ", activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
    rms_norm_eps=1e-5, q_lora_rank=8, kv_lora_rank=6, qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=4,
    mla_use_nope=True, mla_use_output_gate=True, num_experts=4, num_experts_per_token=2, moe_intermediate_size=6,
    num_shared_experts=2, routed_scaling_factor=1.5, moe_router_activation_func="sigmoid", moe_renormalize=True,
    first_k_dense_replace=1, moe_layer_freq=1, routed_expert_hidden_size=8, latent_moe_use_norm=True,
    attn_res_block_size=2, tie_word_embeddings=False, num_expert_group=1, topk_group=1, bos_token_id=0,
    linear_attn_config=dict(kda_layers=[1, 2], full_attn_layers=[3], num_heads=2, head_dim=4,
                            short_conv_kernel_size=4, gate_lower_bound=-5.0, use_full_rank_gate=True))
QWEN4 = dict(
    vocab_size=64, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
    layer_types=["linear_attention", "indexed_attention"], rope_parameters=dict(rope_type="default", rope_theta=1e4),
    linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=2, linear_num_value_heads=2,
    moe_intermediate_size=8, shared_expert_intermediate_size=8, num_experts=4, num_experts_per_tok=2, hc_count=2,
    hc_lowrank=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
    indexer_compress_ratio=2)
DEEPSEEK = dict(
    vocab_size=64, dim=16, moe_inter_dim=8, n_layers=2, n_heads=2, n_routed_experts=4, n_shared_experts=1,
    n_activated_experts=2, score_func="sqrtsoftplus", q_lora_rank=4, head_dim=8, rope_head_dim=4, o_groups=2,
    o_lora_rank=4, window_size=8, compress_ratios=[0, 0], hc_mult=2, vision_n_layers=0, max_seq_len=64)




def kimi(s):
    held, H, D = {}, s.kda_heads, s.kda_dim
    for l in range(s.layers):
        a, moe, names = kimi_linear._layer_key_map(l)
        for name, shape, _ in kimi_linear.layer_weights(s, l):
            if name == "conv_w":
                held.update({a + f"{x}_conv1d.weight": torch.randn(H * D, 1, s.conv_kernel) for x in "qkv"})
            elif name.startswith(("wuk", "wuv")):
                held[a + "kv_b_proj.weight"] = torch.randn(s.heads * (s.qk_nope + s.v_dim), s.kv_lora)
            elif name in ("w13", "w2"):
                for e in range(s.experts):
                    for part in ("w1", "w3") if name == "w13" else ("w2",):
                        size = [shape[1] // 2, *shape[2:]] if name == "w13" else shape[1:]
                        held[f"{moe}experts.{e}.{part}.weight"] = torch.randn(size)
            else:
                held[names[name]] = torch.randn(shape)
    held.update({"output_attn_res_proj.weight": torch.randn(1, s.hidden), "output_attn_res_norm.weight": torch.ones(s.hidden),
                 "norm.weight": torch.ones(s.hidden), "lm_head.weight": torch.randn(s.vocab, s.hidden)})
    return held


def qwen4(s):
    held = {}
    for l in range(s.layers):
        la, mo, _, names = qwen4_exp._layer_key_map(l)
        special = {"conv_w": la + "conv1d.weight", "w13": mo + "experts.gate_up_proj", "w2": mo + "experts.down_proj"}
        for name, shape, _ in qwen4_exp.layer_weights(s, l):
            held[special.get(name) or names[name]] = torch.randn([s.conv_dim, 1, s.conv_kernel] if name == "conv_w" else shape)
    mixer = "hyper_connection_mixer."
    sizes = {n: shape for n, shape, *_ in qwen4_exp.arg_specs(s, 1, 1, 8, 1) if n.startswith("fin_")}
    held.update({mixer + "hc_norm.weight": torch.ones(sizes["fin_hc_norm"]), "lm_head.weight": torch.randn(s.vocab, s.hidden),
                 mixer + "input_mix_weight_down.weight": torch.randn(sizes["fin_mix_down"]),
                 mixer + "input_mix_weight_up.weight": torch.randn(sizes["fin_mix_up"])})
    return held


def deepseek(s):
    names = dict(attn_norm="attn_norm.weight", ffn_norm="ffn_norm.weight", attn_sink="attn.attn_sink", wq_a="attn.wq_a.weight",
                 q_norm="attn.q_norm.weight", wq_b="attn.wq_b.weight", wkv="attn.wkv.weight", kv_norm="attn.kv_norm.weight",
                 wo_b="attn.wo_b.weight", gate_w="ffn.gate.weight", gate_bias="ffn.gate.bias",
                 **{f"sh_w{i}": f"ffn.shared_experts.w{i}.weight" for i in (1, 2, 3)})
    held = {"norm.weight": torch.ones(s.dim), "head.weight": torch.randn(s.vocab, s.dim)}
    for l in range(s.layers):
        groups = []
        for name, shape, _ in deepseek_v41.layer_weights(s, l):
            if name.startswith("wo_a"):
                groups.append(torch.randn(shape))
            elif name in ("w13", "w2"):
                for e in range(s.experts):
                    for part in ("w1", "w3") if name == "w13" else ("w2",):
                        size = [shape[1] // 2, *shape[2:]] if name == "w13" else shape[1:]
                        held[f"layers.{l}.ffn.experts.{e}.{part}.weight"] = torch.randn(size)
            else:
                held[f"layers.{l}.{names.get(name, name)}"] = torch.randn(shape)
        held[f"layers.{l}.attn.wo_a.weight"] = torch.cat(groups)
    return held


MODELS = dict(kimi=(kimi_linear, KIMI, kimi), qwen4=(qwen4_exp, QWEN4, qwen4), deepseek=(deepseek_v41, DEEPSEEK, deepseek))


class HybridCheckpoints(unittest.TestCase):
    def load(self, module, spec, tensors, **options):
        with tempfile.TemporaryDirectory() as root:
            save_file({name: value.contiguous().clone() for name, value in tensors.items()}, Path(root) / "model.safetensors")
            return module.weights_from_checkpoint(root, spec, **options)

    def test_configurations(self):
        change = dict(
            kimi=[dict(mla_use_nope=False), dict(moe_router_activation_func="softmax"), dict(num_expert_group=2),
                  dict(hidden_act="gelu"), dict(attention_bias=True), dict(use_grouped_topk=1),
                  dict(linear_attn_config=dict(KIMI["linear_attn_config"], full_attn_layers=[2, 3])),
                  dict(linear_attn_config=dict(KIMI["linear_attn_config"], window=4))],
            qwen4=[dict(hidden_act="gelu", output_gate_type="silu"), dict(attention_bias=True),
                   dict(rope_parameters=dict(rope_type="yarn", rope_theta=1e4, factor=4.0)), dict(rope_scaling=dict(factor=2.0)),
                   dict(quantization_config=dict(bits=8))],
            deepseek=[dict(score_func="tanh"), dict(n_shared_experts=2), dict(q_head_norm=True), dict(first_k_dense_replace=1),
                      dict(rope_scaling=dict(type="linear", factor=4.0)), dict(rope_parameters=dict(factor=4.0))])
        for name, (module, config, _) in MODELS.items():
            plain = module.Spec.from_config(config)
            self.assertEqual(plain, module.Spec.from_config({"model_type": name, "text_config": config}))
            for fields in [*change[name], dict(a_new_mechanism=True)]:
                with self.subTest(name, **fields), self.assertRaises(ValueError):
                    module.Spec.from_config({**config, **fields})

    def test_a_needed_field_without_a_value(self):
        needed = dict(kimi="num_hidden_layers", qwen4="indexer_n_heads", deepseek="n_layers")
        for name, (module, config, _) in MODELS.items():
            field = needed[name]
            for case in ({**config, field: None}, {k: v for k, v in config.items() if k != field}):
                with self.subTest(name, null=field in case), self.assertRaisesRegex(ValueError, f"{field} is missing"):
                    module.Spec.from_config(case)

    def test_kimi_step_matches_the_reference(self):
        """The loaded weights give the logits of the external reference, token by token."""
        mods = _load_reference_modules(
            "kimi_linear",
            ("executor/contract.py", "models/kimi_linear/reference.py", "models/kimi_linear/state.py"),
            ("executor.contract", "models.kimi_linear.reference", "models.kimi_linear.state"),
        )
        Reference = mods["models.kimi_linear.reference"].Reference
        SeqState = mods["models.kimi_linear.state"].SeqState
        torch.manual_seed(1)
        spec = kimi_linear.Spec.from_config(KIMI)
        held = {name: value.half().float() * (1 if value.dim() == 1 else 0.25) for name, value in kimi(spec).items()}
        held["embed_tokens.weight"] = torch.randn(spec.vocab, spec.hidden)
        weights = self.load(kimi_linear, spec, held)
        reference, sequence = Reference(spec, held, "cpu", torch.float32), SeqState(spec, "cpu", torch.float32)
        names = kimi_linear.arg_specs(spec, 1, 4, 64, 2)
        step = kimi_linear.Step(spec, 1, 4, 64, 2, f16=False)
        state = {name: torch.zeros(shape) for name, shape, _, role in names if role == "state"}
        for position, token in enumerate((5, 17, 42, 9, 3, 20)):
            inputs = dict(x=held["embed_tokens.weight"][token][None], tables=torch.arange(4, dtype=torch.int32)[None],
                          **{name: torch.tensor([value], dtype=torch.int32) for name, value in
                             dict(pos=position, slots=position, lens=position + 1, sslots=1).items()})
            with torch.no_grad():
                logits, *after = step(*(inputs[n] if role == "runtime" else state[n] if role == "state" else
                                        torch.from_numpy(weights[n]).float() for n, _, _, role in names))
                want = reference.forward(torch.tensor([token]), sequence)
            state = dict(zip(state, after))
            torch.testing.assert_close(logits, want, rtol=1e-4, atol=1e-4)

    def test_checkpoints(self):
        torch.manual_seed(0)
        for name, (module, config, make) in MODELS.items():
            spec = module.Spec.from_config(config)
            held = make(spec)
            whole = self.load(module, spec, held)
            self.assertTrue(all(np.isfinite(value).all() for value in whole.values()))
            layer = next(key for key in sorted(held) if key.startswith("layers.0.") and held[key].dim() == 2)
            base = layer.removesuffix(".weight")
            cases = {"adapter": ({base + ".lora_A.weight": torch.ones(2, 2)}, "does not use"),
                     "bias": ({base + ".bias": torch.ones(2)}, "does not use"),
                     "infinite": ({layer: held[layer] / 0}, "does not fit"),
                     "overflow": ({key: held[key] * 1e6 for key in held if held[key].dim() >= 2}, "does not fit in float16")}
            for case, (change, message) in cases.items():
                with self.subTest(name, case=case), self.assertRaisesRegex(ValueError, message):
                    self.load(module, spec, {**held, **change})
            # A slice reads its own layer, and leaves the others out.
            first = module.Spec.from_config(config, layers=1) if name == "deepseek" else None
            if first:
                part = self.load(module, first, held)
                self.assertEqual({k: v.tobytes() for k, v in part.items()}, {k: whole[k].tobytes() for k in part})


    def test_checkpoints_of_another_model(self):
        """Shapes, layers, experts and the head of a checkpoint have to be those of the configuration."""
        torch.manual_seed(0)
        for name, (module, config, make) in MODELS.items():
            spec = module.Spec.from_config(config)
            head, embedding = ("head", "embed") if name == "deepseek" else ("lm_head", "embed_tokens")
            held = {**make(spec), embedding + ".weight": torch.randn(64, 16)}
            whole = self.load(module, spec, held)
            layer = next(k for k in sorted(held) if k.startswith("layers.0.") and held[k].dim() == 2 and
                         held[k].shape[0] != held[k].shape[1])
            experts = "n_routed_experts" if name == "deepseek" else "num_experts"
            without = {key: value for key, value in held.items() if key != head + ".weight"}
            more = {key.replace("layers.0.", "layers.9."): value for key, value in held.items() if key.startswith("layers.0.")}
            for case, tensors, change, message in (
                    ("transposed", {**held, layer: held[layer].T}, {}, "has shape"),
                    ("more words", {**held, head + ".weight": torch.randn(65, 16)}, {}, "has shape"),
                    ("no head", without, {}, "missing checkpoint tensor"),
                    ("head bias", {**held, head + ".bias": torch.ones(64)}, {}, "does not use"),
                    ("norm bias", {**held, "norm.bias": torch.ones(16)}, {}, "does not use"),
                    ("more layers", {**held, **more}, {}, "does not use"),
                    ("more experts", held, {experts: 2}, "4 experts, and the config 2"),
                    ("tied to another matrix", held, {"tie_word_embeddings": True}, "ties|unsupported"),
                    ("another head", held, {"architectures": ["SomeForSequenceClassification"]}, "unsupported architecture")):
                with self.subTest(name, case=case), self.assertRaisesRegex((ValueError, KeyError), message):
                    self.load(module, module.Spec.from_config({**config, **change}), tensors)
            if name != "deepseek":
                tied = module.Spec.from_config({**config, "tie_word_embeddings": True})
                self.assertEqual(self.load(module, tied, without)["head"].tobytes(),
                                 held[embedding + ".weight"].half().numpy().tobytes())
            # A slice of the layers and experts is asked for, so what it leaves out is no error.
            part = self.load(module, dataclasses.replace(spec, experts=2), held)
            for key, value in part.items():
                self.assertEqual(value.tobytes(), whole[key][:len(value)].tobytes(), key)

    def test_qwen4_step_matches_the_reference(self):
        """With both activations of the output gate, of which a configuration that names none means `silu`."""
        qwen4_mod = f"{__package__}.qwen4_check" if __package__ else "qwen4_check"
        mods = _load_reference_modules(
            "qwen4_exp",
            (
                "executor/contract.py",
                "models/qwen4_exp/check_hf.py",
                "models/qwen4_exp/reference.py",
                "models/qwen4_exp/state.py",
                "models/qwen4_exp/weights.py",
            ),
            (
                "executor.contract",
                "models.qwen4_exp.check_hf",
                "models.qwen4_exp.reference",
                "models.qwen4_exp.state",
                "models.qwen4_exp.weights",
            ),
            extra_imports=(qwen4_mod,),
            extra_sys_path=() if __package__ else (Path(__file__).resolve().parent,),
        )
        Reference = mods["models.qwen4_exp.reference"].Reference
        SeqState = mods["models.qwen4_exp.state"].SeqState
        DictWeights = mods["models.qwen4_exp.weights"].DictWeights
        host_inputs = mods[qwen4_mod].host_inputs
        for change in ({}, {"output_gate_type": "sigmoid"}, {"output_gate_type": "silu"}):
            torch.manual_seed(1)
            spec = qwen4_exp.Spec.from_config({**QWEN4, **change})
            held = {name: value.half().float() * (1 if value.dim() == 1 else .25) for name, value in qwen4(spec).items()}
            held["embed_tokens.weight"] = torch.randn(spec.vocab, spec.hidden)
            weights = self.load(qwen4_exp, spec, held)
            table = DictWeights({name if name == "lm_head.weight" else "model." + name: value for name, value in held.items()},
                                "cpu", torch.float32)
            reference, sequence = Reference(spec, table, "cpu", torch.float32), SeqState(spec, "cpu", torch.float32)
            names = qwen4_exp.arg_specs(spec, 1, 4, 64, 2)
            step = qwen4_exp.Step(spec, 1, 4, 64, 2, f16=False)
            state = {name: torch.zeros(shape) for name, shape, _, role in names if role == "state"}
            for position, token in enumerate((5, 17, 42, 9, 3, 20)):
                inputs = dict(host_inputs(spec, None, None, token, position, 64, 4), x=held["embed_tokens.weight"][token][None])
                with self.subTest(change, position=position), torch.no_grad():
                    logits, *after = step(*(inputs[n] if role == "runtime" else state[n] if role == "state" else
                                            torch.from_numpy(weights[n]).float() for n, _, _, role in names))
                    torch.testing.assert_close(logits, reference.forward(torch.tensor([token]), sequence), rtol=1e-3, atol=1e-3)
                state = dict(zip(state, after))

    def test_stages_match_the_whole_model(self):
        """A model cut at any layers gives the logits of the whole model: a border loses nothing that a later layer reads."""
        from opentsp_models import ModelLayers
        sources = dict(KIMI, num_hidden_layers=5, linear_attn_config=dict(KIMI["linear_attn_config"], kda_layers=[1, 2, 5],
                                                                          full_attn_layers=[3, 4]))
        shared = dict(DEEPSEEK, n_layers=6, compress_ratios=[0, 2, 2, 1, 1, 1], kv_source_layers=[1, 3],
                      index_source_layers=[1, 3, 5], index_n_heads=2, index_head_dim=8, index_topk=2,
                      candidate_source_layer=3, candidate_topk_blocks=2, candidate_block_size=2)
        cases = [("kimi_linear", kimi_linear, KIMI), ("kimi_linear", kimi_linear, sources),
                 ("kimi_linear", kimi_linear, dict(sources, attn_res_block_size=None)),
                 ("kimi_linear", kimi_linear, dict(sources, moe_layer_freq=2)), ("qwen4_exp", qwen4_exp, QWEN4),
                 ("deepseek_v41", deepseek_v41, DEEPSEEK), ("deepseek_v41", deepseek_v41, shared)]
        for family, module, config in cases:
            source = ModelLayers.from_spec(family, module.Spec.from_config(config)).source
            count = len(source.layer_types)
            whole, rng = [(0, count, True)], np.random.default_rng(5)
            cuts = [[(0, k, False), (k, count, True)] for k in range(1, count)] + \
                [[(k, k + 1, False) for k in range(count)] + [(count, count, True)]]
            values = {}

            def value(name, shape, dtype, role, step):
                kind = {"f16": np.float16, "f32": np.float32, "i32": np.int32}[dtype]
                if role == "weight":
                    return (rng.standard_normal(shape) * (.4 if len(shape) > 1 else .1) + (len(shape) == 1)).astype(kind)
                if role == "state" or name == "sslots" or name.startswith(("wmask", "clive", "glive")):
                    return np.zeros(shape, kind)
                if name == "tables":
                    return np.arange(shape[1], dtype=kind)[None]
                if name == "lens":
                    return np.full(shape, step + 1, kind)
                if dtype == "i32":
                    return np.full(shape, step, kind)
                return rng.standard_normal(shape).astype(kind)

            def run(stages, states, step):
                row = None
                for first, end, head in stages:
                    program = source.head_step(1, False) if first == end else \
                        source.stage_step(first, end, 1, 2, 32, 2, head, False)
                    names = [re.sub(r"^l(\d+)_", lambda m: f"l{int(m[1]) + first}_", spec[0]) for spec in program.specs]
                    args = []
                    for name, (_, shape, dtype, role) in zip(names, program.specs):
                        if name == "x" and first:
                            self.assertEqual(list(row.shape), shape)
                            args.append(row)
                            continue
                        held, key = (states, name) if role == "state" else (values, name if role == "weight" else (name, step))
                        if key not in held:
                            held[key] = torch.from_numpy(value(name, shape, dtype, role, step))
                        self.assertEqual(list(held[key].shape), shape, name)
                        args.append(held[key])
                    with torch.no_grad():
                        result = program(*args)
                    row, *after = result if isinstance(result, tuple) else (result,)
                    states.update(zip([n for n, spec in zip(names, program.specs) if spec[3] == "state"], after, strict=True))
                return row.numpy()

            states = {}
            expected = [run(whole, states, step) for step in range(4)]
            self.assertGreater(np.ptp(expected), 0)
            for stages in cuts:
                with self.subTest(family, stages=stages, layers=source.layer_types):
                    states = {}
                    for step in range(4):
                        np.testing.assert_array_equal(run(stages, states, step), expected[step])


if __name__ == "__main__":
    unittest.main()
