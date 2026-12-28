"""How the built-in models describe themselves to the planner (tspc.workloads.ModelSource).

Each source names its layer types, the dimensions that a tensor-parallel degree cuts, and the programs of a layer, of
the head and of a stage. Everything else is read from these programs.
"""
import dataclasses
import json
import os
from hashlib import sha256

import torch

from opentsp_models import deepseek_v41 as D
from opentsp_models import kimi_linear as K
from opentsp_models import qwen3_5 as Q
from opentsp_models import qwen4_exp as Q4
from opentsp_models import transformer as T
from tspc import ops
from opentsp_models.matrix import linear, stage_exceptions
from opentsp_models.spec import from_hf
from tspc.workloads import Split


class _Declared(torch.nn.Module):
    """A step with its argument list, and optionally the greedy token in place of the logits."""

    def __init__(self, step, specs, vocab_argmax=False):
        super().__init__()
        self.inner, self.specs, self.vocab_argmax = step, specs, vocab_argmax

    def forward(self, *args):
        outs = self.inner(*args)
        return (ops.vocab_argmax(outs[0]), *outs[1:]) if self.vocab_argmax else outs


class _NormHead(torch.nn.Module):
    """RMS norm and projection to the vocabulary."""

    def __init__(self, hidden, vocab, eps, R, vocab_argmax=False):
        super().__init__()
        self.eps, self.vocab_argmax = eps, vocab_argmax
        self.specs = [("x", [R, hidden], "f32", "runtime"), ("norm", [hidden], "f32", "weight"),
                      ("head", [vocab, hidden], "f16", "weight")]

    def forward(self, x, norm, head):
        ms = (x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1])
        hh = x * torch.rsqrt(ms + self.eps) * norm
        logits = linear(hh, head)
        return ops.vocab_argmax(logits) if self.vocab_argmax else logits


class Source:
    """The parts of a ModelSource that most models share."""
    family = ""                                       # the name that ModelLayers.from_spec takes
    model_types = ()                                  # the `model_type` values of its configurations
    expert_weights = frozenset(("w13", "w2"))
    replicated_weights = frozenset(("router", "gate_w"))
    experts = moe_inter = moe_hidden = 0
    input_mode, context_bound, quantization, precision_exceptions = "hidden_states", None, None, {}

    @classmethod
    def describes(cls, config):
        """Whether a configuration with an unknown `model_type` has the fields of this model."""
        return False

    @classmethod
    def load(cls, root, config, layers=0, experts=None, **options):
        """The source of a model directory, cut to the first `layers` layers and to `experts` experts."""
        raise NotImplementedError

    def repeats_layer(self, first, end):
        return len(set(self.layer_types[first:end])) == 1


def _fewer_experts(spec, experts):
    return spec if experts is None else dataclasses.replace(spec, experts=int(experts), topk=min(spec.topk, int(experts)))


class _DenseHeadStep(torch.nn.Module):
    def __init__(self, s, R, vocab_argmax=False):
        super().__init__()
        self.s, self.R, self.vocab_argmax = s, R, vocab_argmax
        head_nm = "wte" if s.tied_head else "lm_head"
        specs = [("x", [R, s.hidden], "f32", "runtime"), ("lnf_g", [s.hidden], "f32", "weight")]
        if s.norm == "layernorm":
            specs.append(("lnf_b", [s.hidden], "f32", "weight"))
        specs.append((head_nm, [s.vocab, s.hidden], "f16", "weight"))
        self.specs = specs
        self.names = [a[0] for a in specs]
        self.head_nm = head_nm

    def forward(self, *args):
        a = dict(zip(self.names, args))
        x = T.norm(self.s, a["x"], a["lnf_g"], a.get("lnf_b"))
        logits = T.linear(x, a[self.head_nm])
        return ops.vocab_argmax(logits) if self.vocab_argmax else logits


class Dense(Source):
    family = "dense"

    def __init__(self, spec, input_mode="hidden_states", context_bound=None):
        T.arg_specs(spec, 1, 1, 16, input_mode=input_mode, context_bound=context_bound)
        self.config, self.input_mode, self.context_bound = spec, input_mode, context_bound
        self.layer_types = ["decoder"] * spec.layers
        self.vocab, self.hidden = spec.vocab, spec.hidden
        self.handoff_width = self.head_handoff_width = spec.hidden
        self.signature = (
            f"{spec.family}|h={spec.hidden}|f={spec.ffn}|V={spec.vocab}|H={spec.heads}|Hkv={spec.kv_heads}|D={spec.head_dim}|"
            f"norm={spec.norm}|pos={spec.positions}|mlp={spec.mlp}|qb={int(spec.qkv_bias)}|ob={int(spec.out_bias)}|"
            f"mb={int(spec.mlp_bias)}|qk={int(spec.qk_norm)}|tied={int(spec.tied_head)}")
        if input_mode != "hidden_states":
            self.signature += f"|input={input_mode}|ctx={context_bound}"

    @classmethod
    def load(cls, root, config, layers=0, experts=None, **options):
        spec = from_hf(root)
        return cls(dataclasses.replace(spec, layers=layers) if layers > 0 else spec, **options)

    def splits(self, layer_type):
        s = self.config
        return Split(s.ffn), Split(s.heads, s.q_dim), Split(s.kv_heads, shared=True)

    def layer_step(self, layer_type, n_layers, rows, pages, slots, state_slots):
        return T.Step(dataclasses.replace(self.config, layers=n_layers), rows, pages, slots, include_head=False)

    def head_step(self, rows, vocab_argmax):
        return _DenseHeadStep(self.config, rows, vocab_argmax=vocab_argmax)

    def stage_step(self, first, end, rows, pages, slots, state_slots, include_head, vocab_argmax):
        device = self.input_mode == "token_ids"
        return T.Step(dataclasses.replace(self.config, layers=end - first), rows, pages, slots,
                      input_mode="token_ids" if device and first == 0 else "hidden_states",
                      position_mode="device" if device else "host", context_bound=self.context_bound,
                      include_head=include_head, vocab_argmax=vocab_argmax)

    def repeats_layer(self, first, end):
        return self.input_mode == "hidden_states"


class Qwen35(Source):
    family = "qwen3_5"
    model_types = ("qwen3_5", "qwen3_5_text")

    def __init__(self, config, input_mode="hidden_states", context_bound=None, quantization=None,
                 precision_exceptions=None):
        Q.arg_specs(config, 1, 1, 16, 1, quantization=quantization, input_mode=input_mode,
                    context_bound=context_bound, precision_exceptions=precision_exceptions)
        self.config, self.input_mode, self.context_bound = config, input_mode, context_bound
        self.quantization, self.precision_exceptions = quantization, dict(precision_exceptions or {})
        self.layer_types = list(config.types)
        self.vocab, self.hidden = config.vocab, config.hidden
        self.handoff_width = self.head_handoff_width = config.hidden
        self.signature = (
            f"qwen3_5|h={config.hidden}|f={config.ffn}|V={config.vocab}|H={config.H}|"
            f"Hkv={config.Hkv}|D={config.D}|rot={config.rotary}|Hk={config.Hk}|Hv={config.Hv}|"
            f"Dk={config.Dk}|Dv={config.Dv}|K={config.K}|tied={int(config.tied)}")
        semantics = [config.to_json(), quantization.to_json() if quantization else None, input_mode, context_bound,
                     self.precision_exceptions]
        self.signature += "|semantics=" + sha256(json.dumps(semantics, sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, root, config, layers=0, experts=None, **options):
        return cls(Q.load_config(root, layers=layers), **options)

    def splits(self, layer_type):
        c = self.config
        if layer_type == "full_attention":
            return Split(c.ffn), Split(c.H, c.H * c.D), Split(c.Hkv, shared=True)
        return Split(c.ffn), Split(c.Hk, shared=True), Split(c.Hv, shared=True), Split(c.Hv * c.Dv)

    def _options(self, *, first=False, first_layer=0, end_layer=None):
        device = self.input_mode == 'token_ids'
        end_layer = len(self.layer_types) if end_layer is None else end_layer
        exceptions = stage_exceptions(self.precision_exceptions, first_layer, end_layer)
        if not first:
            exceptions.pop('embedding', None)
        return dict(quantization=self.quantization, input_mode='token_ids' if device and first else 'hidden_states',
                    position_mode='device' if device else 'host', context_bound=self.context_bound,
                    precision_exceptions=exceptions)

    def layer_step(self, layer_type, n_layers, rows, pages, slots, state_slots):
        return Q.Step(self.config.with_layers([layer_type] * n_layers), rows, pages, slots, state_slots,
                      include_head=False, **self._options(end_layer=n_layers))

    def head_step(self, rows, vocab_argmax):
        return Q.Step(self.config.with_layers([]), rows, 1, 16, 1, vocab_argmax=vocab_argmax, **self._options(end_layer=0))

    def stage_step(self, first, end, rows, pages, slots, state_slots, include_head, vocab_argmax):
        return Q.Step(self.config.with_layers(self.layer_types[first:end]), rows, pages, slots, state_slots,
                      include_head=include_head, vocab_argmax=vocab_argmax,
                      **self._options(first=first == 0, first_layer=first, end_layer=end))

    def repeats_layer(self, first, end):
        return False                                  # the options depend on the position of the layer


class _KimiResidualHead(torch.nn.Module):
    """The head behind block residuals: it reads the running sum and all kept blocks."""

    def __init__(self, s, R, vocab_argmax):
        super().__init__()
        s = s.select(s.layers, s.layers)
        self.step, self.vocab_argmax = K.Step(s, R, 1, 1, 1), vocab_argmax
        self.unused = [a for a in K.arg_specs(s, R, 1, 1, 1) if a[3] == "runtime"][1:]
        self.specs = [a for a in K.arg_specs(s, R, 1, 1, 1) if a not in self.unused]

    def forward(self, x, *weights):
        logits, = self.step(x, *[None] * len(self.unused), *weights)
        return ops.vocab_argmax(logits) if self.vocab_argmax else logits


class Kimi(Source):
    family = "kimi_linear"
    model_types = ("kimi_linear",)

    def __init__(self, spec):
        self.config = spec
        self.layer_types = [self._type(l) for l in range(spec.layers)]
        self.vocab, self.hidden = spec.vocab, spec.hidden
        self.handoff_width = max(spec.width_before(l) for l in range(max(1, spec.layers)))
        self.head_handoff_width = spec.width_before(spec.layers)
        self.experts, self.moe_inter = int(spec.experts or 0), int(spec.moe_inter)
        self.moe_hidden = int(spec.latent or spec.hidden)
        self.signature = (
            f"kimi_linear|h={spec.hidden}|V={spec.vocab}|kdaH={spec.kda_heads}|kdaD={spec.kda_dim}|"
            f"K={spec.conv_kernel}|fg={int(spec.full_rank_gate)}|H={spec.heads}|ql={spec.q_lora}|"
            f"kvl={spec.kv_lora}|qn={spec.qk_nope}|qr={spec.qk_rope}|vd={spec.v_dim}|mg={int(spec.mla_gate)}|"
            f"act={spec.act}|inter={spec.inter}|E={self.experts}|topk={spec.topk}|mi={spec.moe_inter}|"
            f"sh={spec.shared}|lat={spec.latent}|ln={int(spec.latent_norm)}|rb={spec.res_block}|tie={int(spec.tie)}")

    def _type(self, l):
        """Layers of one type have the same program. With block residuals that includes the number of kept blocks."""
        s = self.config
        kind = ("kda_" if s.kda[l] else "mla_") + ("moe" if s.is_moe(l) else "dense")
        return kind if s.res_block is None else f"{kind}_{s.blocks_before(l)}" + "_start" * (l % s.res_block == 0)

    @classmethod
    def describes(cls, config):
        return "linear_attn_config" in config

    @classmethod
    def load(cls, root, config, layers=0, experts=None):
        spec = K.Spec.from_config(config)
        if layers > 0:
            spec = dataclasses.replace(spec, layers=layers, kda=spec.kda[:layers])
        return cls(_fewer_experts(spec, experts))

    def splits(self, layer_type):
        s, l = self.config, self.layer_types.index(layer_type)
        mlp = [Split(s.moe_inter)] + [Split(s.moe_inter * s.shared)] * bool(s.shared) if s.is_moe(l) else [Split(s.inter)]
        if s.kda[l]:
            return *mlp, Split(s.kda_heads, shared=True), Split(s.kda_heads * s.kda_dim)
        return *mlp, Split(s.heads), Split(s.heads * s.v_dim)

    def _step(self, spec, rows, pages, slots, state_slots, include_head, vocab_argmax=False):
        shape = (spec, rows, pages, slots, state_slots)
        return _Declared(K.Step(*shape, f16=True, include_head=include_head),
                         K.arg_specs(*shape, include_head=include_head), vocab_argmax and include_head)

    def layer_step(self, layer_type, n_layers, rows, pages, slots, state_slots):
        s, l = self.config, self.layer_types.index(layer_type)
        offset = 0 if s.res_block is None else l
        spec = dataclasses.replace(s, layers=n_layers, kda=(s.kda[l],) * n_layers, offset=offset, moe_freq=1,
                                   first_dense=0 if s.is_moe(l) else offset + n_layers)
        return self._step(spec, rows, pages, slots, state_slots, False)

    def head_step(self, rows, vocab_argmax):
        s = self.config
        if s.res_block is None:
            return _NormHead(s.hidden, s.vocab, s.eps, rows, vocab_argmax)
        return _KimiResidualHead(s, rows, vocab_argmax)

    def stage_step(self, first, end, rows, pages, slots, state_slots, include_head, vocab_argmax):
        return self._step(self.config.select(first, end), rows, pages, slots, state_slots, include_head, vocab_argmax)

    def repeats_layer(self, first, end):
        return self.config.res_block is None and super().repeats_layer(first, end)


def _qwen4_eff_slots_pages(s, slots, pages):
    r = max(1, int(s.idx_ratio))
    s_eff = ((max(slots, r) + r - 1) // r) * r
    p_eff = max(pages, (s_eff + 15) // 16)
    return s_eff, p_eff


class _Qwen4HeadStep(torch.nn.Module):
    def __init__(self, s, R, vocab_argmax=False):
        super().__init__()
        self.s, self.R, self.vocab_argmax = s, R, vocab_argmax
        C = s.hc_count * s.hidden
        self.specs = [
            ("x", [R, C], "f32", "runtime"),
            ("fin_hc_norm", [C], "f32", "weight"),
            ("fin_mix_down", [s.hc_lowrank, C], "f16", "weight"),
            ("fin_mix_up", [C, s.hc_lowrank], "f16", "weight"),
            ("head", [s.vocab, s.hidden], "f16", "weight"),
        ]

    def forward(self, x, fin_hc_norm, fin_mix_down, fin_mix_up, head):
        s, R = self.s, self.R
        xg = x.reshape(R, s.hc_count, s.hidden)
        xn = (
            xg * torch.rsqrt((xg * xg).sum(-1, keepdim=True) * (1.0 / s.hidden) + s.eps)
        ).reshape(R, s.hc_count * s.hidden) * (1.0 + fin_hc_norm)
        md = linear(xn, fin_mix_down) * (1.0 / s.hc_count)
        md = md * Q4.Step.sig(md)
        mu = Q4.Step.sig(linear(md, fin_mix_up)).reshape(
            R, s.hc_count, s.hidden
        )
        mixed = (mu * xn.reshape(R, s.hc_count, s.hidden)).sum(1) * (1.0 / s.hc_count)
        logits = linear(mixed, head)
        return ops.vocab_argmax(logits) if self.vocab_argmax else logits


class Qwen4(Source):
    family = "qwen4_exp"
    model_types = ("qwen4_exp", "qwen4_exp_text")

    def __init__(self, spec):
        self.config = spec
        self.layer_types = [("linear_ple" if l in spec.ple_layers else "linear") if spec.layer_types[l] == "linear"
                            else "indexed" for l in range(spec.layers)]
        self.vocab, self.hidden = spec.vocab, spec.hidden
        self.handoff_width, self.head_handoff_width = spec.hc_count * spec.hidden, spec.hidden
        self.experts, self.moe_inter, self.moe_hidden = int(spec.experts), int(spec.moe_inter), int(spec.hidden)
        self.signature = (
            f"qwen4_exp|h={spec.hidden}|V={spec.vocab}|H={spec.heads}|Hkv={spec.kv_heads}|D={spec.head_dim}|"
            f"rot={spec.rotary_dim}|lk={spec.lin_k_heads}|lv={spec.lin_v_heads}|lkd={spec.lin_k_dim}|"
            f"lvd={spec.lin_v_dim}|ck={spec.conv_kernel}|og={spec.out_gate}|E={spec.experts}|topk={spec.topk}|"
            f"mi={spec.moe_inter}|si={spec.shared_inter}|hc={spec.hc_count}|hcl={spec.hc_lowrank}|"
            f"ple={spec.ple_dim}:{spec.ple_conv_kernel}:{spec.ngram_size}|"
            f"idx={spec.idx_heads}:{spec.idx_dim}:{spec.idx_budget}:{spec.idx_ratio}")

    @classmethod
    def describes(cls, config):
        return "indexer_budget" in config

    @classmethod
    def load(cls, root, config, layers=0, experts=None):
        spec = Q4.Spec.from_config(config)
        if layers > 0:
            spec = dataclasses.replace(spec, layers=layers, layer_types=spec.layer_types[:layers],
                                       ple_layers=tuple(i for i in spec.ple_layers if i < layers))
        return cls(_fewer_experts(spec, experts))

    def splits(self, layer_type):
        s = self.config
        mlp = Split(s.moe_inter), Split(s.shared_inter)
        if layer_type.startswith("linear"):
            return *mlp, Split(s.lin_k_heads, shared=True), Split(s.lin_v_heads, shared=True), \
                Split(s.lin_v_heads * s.lin_v_dim)
        return *mlp, Split(s.heads, s.heads * s.head_dim), Split(s.kv_heads, shared=True)

    def _step(self, spec, rows, pages, slots, state_slots, include_head, vocab_argmax=False, expand_input=True):
        slots, pages = _qwen4_eff_slots_pages(spec, slots, pages)
        shape = (spec, rows, pages, slots, state_slots)
        options = dict(include_head=include_head, expand_input=expand_input)
        return _Declared(Q4.Step(*shape, f16=True, **options), Q4.arg_specs(*shape, **options),
                         vocab_argmax and include_head)

    def layer_step(self, layer_type, n_layers, rows, pages, slots, state_slots):
        kind = "linear" if layer_type.startswith("linear") else "indexed"
        return self._step(dataclasses.replace(self.config, layers=n_layers, layer_types=(kind,) * n_layers,
                                              ple_layers=tuple(range(n_layers)) if layer_type == "linear_ple" else ()),
                          rows, pages, slots, state_slots, False)

    def head_step(self, rows, vocab_argmax):
        return _Qwen4HeadStep(self.config, rows, vocab_argmax=vocab_argmax)

    def stage_step(self, first, end, rows, pages, slots, state_slots, include_head, vocab_argmax):
        s = self.config
        s = dataclasses.replace(s, layers=end - first, layer_types=s.layer_types[first:end],
                                ple_layers=tuple(l - first for l in s.ple_layers if first <= l < end))
        return self._step(s, rows, pages, slots, state_slots, include_head, vocab_argmax, expand_input=first == 0)

    def repeats_layer(self, first, end):
        return first == 0 and super().repeats_layer(first, end)        # only the first stage expands its input


class DeepSeek(Source):
    family = "deepseek_v41"
    model_types = ("deepseek_v41", "deepseek_v41_text")

    def __init__(self, spec):
        self.config = spec
        self.layer_types = [self._type(l) for l in range(spec.layers)]
        self.vocab, self.hidden = spec.vocab, spec.dim
        # The masks of a border depend on the number of slots, so this width leaves them out.
        self.handoff_width = max((sum(n for name, n in spec.border_parts(spec.carried(b), 0) if name not in ("cmask", "cands"))
                                  for b in range(1, spec.layers)), default=spec.hc_mult * spec.dim)
        self.head_handoff_width = spec.dim
        self.experts, self.moe_inter, self.moe_hidden = int(spec.experts), int(spec.moe_inter), int(spec.dim)
        self.signature = (
            f"deepseek_v41|d={spec.dim}|V={spec.vocab}|H={spec.heads}|D={spec.head_dim}|rd={spec.rope_head_dim}|"
            f"ql={spec.q_lora_rank}|og={spec.o_groups}|ol={spec.o_lora_rank}|ws={spec.window_size}|"
            f"E={spec.experts}|se={spec.shared_experts}|ae={spec.activated_experts}|mi={spec.moe_inter}|"
            f"ih={spec.index_heads}:{spec.index_head_dim}:{spec.index_topk}|hc={spec.hc_mult}|"
            f"eng={int(spec.include_engram)}")

    def _type(self, l):
        s = self.config
        if s.compress_ratios[l] == 0:
            kind = "swa"
        else:
            kind = {(True, True): "mla_src", (True, False): "mla_kv", (False, True): "mla_idx", (False, False): "mla"}[
                l in s.kv_source_layers, l in s.index_source_layers]
        return kind + "_eng" * bool(s.include_engram and l in s.engram_layer_ids)

    @classmethod
    def describes(cls, config):
        return "compress_ratios" in config or "o_groups" in config

    @classmethod
    def load(cls, root, config, layers=0, experts=None, include_engram=False):
        path = os.path.join(root, "inference", "config.json")
        if os.path.isfile(path):                      # the arguments of the published reference model
            with open(path) as source:
                config = json.load(source)
        spec = D.Spec.from_config(config, layers=layers if layers > 0 else None, experts=experts,
                                  include_engram=include_engram)
        return cls(dataclasses.replace(spec, activated_experts=min(spec.activated_experts, spec.experts)))

    def splits(self, layer_type):
        s = self.config
        return Split(s.moe_inter), Split(s.o_groups), Split(s.heads, s.heads * s.head_dim)

    def _step(self, spec, rows, pages, slots, state_slots, include_head, vocab_argmax=False):
        shape = (spec, rows, pages, max(slots, 32), state_slots)
        return _Declared(D.Step(*shape, f16=True, include_head=include_head),
                         D.arg_specs(*shape, include_head=include_head), vocab_argmax and include_head)

    def layer_step(self, layer_type, n_layers, rows, pages, slots, state_slots):
        layers = [l for l, kind in enumerate(self.layer_types) if kind == layer_type]
        if len(layers) < n_layers:                    # a repetition that the model does not have, to measure its cost
            layers = layers[:1] * n_layers
        return self._step(self.config.select(layers[:n_layers]), rows, pages, slots, state_slots, False)

    def head_step(self, rows, vocab_argmax):
        return _NormHead(self.config.dim, self.config.vocab, self.config.eps, rows, vocab_argmax)

    def stage_step(self, first, end, rows, pages, slots, state_slots, include_head, vocab_argmax):
        return self._step(self.config.stage(first, end), rows, pages, slots, state_slots, include_head, vocab_argmax)

    def repeats_layer(self, first, end):
        return False                                  # a layer can read what an earlier layer compressed


SOURCES = (Dense, Qwen35, Kimi, Qwen4, DeepSeek)
