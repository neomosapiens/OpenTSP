"""Model definition (not compiler code): Qwen3.5 (`qwen3_5`, text model) as a tspc step function in PyTorch.

Hybrid: Gated DeltaNet layers ("linear_attention") and gated full attention ("full_attention", every
`full_attention_interval`-th layer), zero-centred RMSNorm, SwiGLU MLP and tied embeddings.

Decode of R rows (one token each); the fixed-size state lives in per-sequence slot pools (opentsp.state_read /
state_write at the row's state slot), read and written row by row so rows of one sequence chain:
  conv state  l<i>_conv  [SS, K-1, conv_dim] f32   the last K-1 inputs of the causal depthwise conv
  recurrent   l<i>_rec   [SS, Hv, Dv, Dk]   f32   per v-head S transposed: row dv over the Dk lanes, so both
                                                   contractions (k^T S, q^T S) run along the lanes
Full-attention layers use paged KV pools (opentsp.kv_write / paged_attention), RoPE on the first rotary_dim
features of each head (opentsp.rope_partial). Token input uses device-resident
embedding/position tables; hidden-state input can accept explicit host values.

f16=True rounds the operands of every matrix product to f16 (the TSP's MXM: exact products, one f32 rounding), as
tspc's other step functions do; f16=False is the plain fp32 reference (checked against HF in tests/qwen35_check.py).
"""
import json
import math
import os

import numpy as np
import torch

from tspc import ops
from opentsp_models.matrix import Quantized, linear, quantized_args, rows
from opentsp_models.spec import refuse_unknown
from opentsp_models.weights import _Checkpoint

# Fields that the configuration below interprets.
_CONSUMED = frozenset("""num_hidden_layers hidden_size intermediate_size vocab_size num_attention_heads
    num_key_value_heads head_dim linear_num_key_heads linear_num_value_heads linear_key_head_dim linear_value_head_dim
    linear_conv_kernel_dim hidden_act attention_bias mlp_bias attn_output_gate mamba_ssm_dtype mlp_only_layers
    rope_scaling rms_norm_eps layer_types full_attention_interval rope_parameters rope_theta partial_rotary_factor
    tie_word_embeddings max_position_embeddings architectures""".split())
# Parts of the full model that the text model does not compute, and the fields that belong to them.
_APART = frozenset("""text_config vision_config image_token_id video_token_id vision_start_token_id
    vision_end_token_id language_model_only mtp_num_hidden_layers mtp_use_dedicated_embeddings""".split())
_ARCHITECTURES = ("Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration")


class Config:
    def __init__(self, path_or_dict):
        c = path_or_dict if isinstance(path_or_dict, dict) else json.load(open(os.path.join(path_or_dict, "config.json")))
        t = c.get("text_config", c)
        for part in (c, t):
            refuse_unknown(part, _ARCHITECTURES, _CONSUMED | _APART)
        self.layers, self.hidden, self.ffn, self.vocab = t["num_hidden_layers"], t["hidden_size"], t["intermediate_size"], t["vocab_size"]
        def require(condition, message):
            if not condition: raise ValueError(message)
        require(type(self.layers) is int and self.layers >= 0, 'Qwen layer count must be a nonnegative integer')
        for name in ('hidden_size', 'intermediate_size', 'vocab_size', 'num_attention_heads',
                     'num_key_value_heads', 'head_dim', 'linear_num_key_heads', 'linear_num_value_heads',
                     'linear_key_head_dim', 'linear_value_head_dim', 'linear_conv_kernel_dim'):
            require(type(t[name]) is int and t[name] > 0, f'Qwen {name} must be a positive integer')
        require(t.get('hidden_act', 'silu') == 'silu', 'Qwen source implements the SiLU activation')
        for name, expected in (('attention_bias', False), ('mlp_bias', False), ('attn_output_gate', True)):
            value = t.get(name, expected)
            require(type(value) is bool and value == expected, f'Qwen source does not represent {name}={value!r}')
        require(t.get('mamba_ssm_dtype', 'float32') == 'float32', 'Qwen source uses f32 recurrent state')
        require(t.get('mlp_only_layers', []) == [], 'Qwen source requires its declared hybrid layer types')
        require(t.get('rope_scaling') is None, 'Qwen source does not represent scaled rotary embeddings')
        self.eps = t["rms_norm_eps"]
        require(type(self.eps) in (int, float) and math.isfinite(self.eps) and self.eps > 0,
                'Qwen norm epsilon must be positive and finite')
        self.eps = float(self.eps)
        types = t.get('layer_types')
        if types is None:
            interval = t.get('full_attention_interval', 4)
            require(type(interval) is int and interval > 0, 'Qwen full attention interval must be positive')
            types = ['full_attention' if (i+1) % interval == 0 else 'linear_attention' for i in range(self.layers)]
        require(isinstance(types, (list, tuple)) and len(types) == self.layers and
                all(kind in ('linear_attention', 'full_attention') for kind in types), 'invalid Qwen layer types')
        self.types = list(types)
        self.H, self.Hkv, self.D = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
        rp = t.get("rope_parameters")
        if rp is None: rp = {}
        require(isinstance(rp, dict) and rp.get('rope_type', 'default') == 'default',
                'Qwen source implements default rotary frequencies')
        require(not set(rp)-{'rope_type', 'rope_theta', 'partial_rotary_factor', 'mrope_section', 'mrope_interleaved'},
                'unrepresented Qwen rotary parameters')
        for name in ('rope_theta', 'partial_rotary_factor'):
            require(name not in rp or name not in t or rp[name] == t[name], f'conflicting Qwen {name}')
        factor = rp.get('partial_rotary_factor', t.get('partial_rotary_factor', .25))
        require(type(factor) in (int, float) and math.isfinite(factor) and 0 < factor <= 1 and
                float(self.D*factor).is_integer(), 'invalid Qwen partial rotary geometry')
        self.rotary = int(self.D*factor)
        require(self.rotary > 0 and self.rotary % 2 == 0, 'Qwen rotary dimension must be positive and even')
        theta = rp.get('rope_theta', t.get('rope_theta', 10000000))
        require(type(theta) in (int, float) and math.isfinite(theta) and theta > 0,
                'Qwen rotary theta must be positive and finite')
        self.theta = float(theta)
        self.mrope = {name: list(rp[name]) if isinstance(rp[name], list) else rp[name]
                      for name in ('mrope_section', 'mrope_interleaved') if name in rp}
        if 'mrope_interleaved' in self.mrope:
            require(type(self.mrope['mrope_interleaved']) is bool, 'Qwen mrope_interleaved must be boolean')
        if 'mrope_section' in self.mrope:
            sections = self.mrope['mrope_section']
            require(isinstance(sections, list) and len(sections) == 3 and
                    all(type(n) is int and n > 0 for n in sections) and sum(sections) == self.rotary//2,
                    'invalid Qwen multimodal rotary sections')
        self.Hk, self.Hv = t["linear_num_key_heads"], t["linear_num_value_heads"]
        self.Dk, self.Dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
        self.K = t["linear_conv_kernel_dim"]
        require(self.H % self.Hkv == 0 and self.Hv % self.Hk == 0, 'Qwen key/value head ratios must be integral')
        self.key_dim, self.value_dim = self.Hk * self.Dk, self.Hv * self.Dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.tied = c.get("tie_word_embeddings", t.get("tie_word_embeddings", False))
        require(type(self.tied) is bool and ('tie_word_embeddings' not in t or
                (type(t['tie_word_embeddings']) is bool and t['tie_word_embeddings'] == self.tied)),
                'invalid or conflicting Qwen embedding tying flags')
        self.max_positions = t.get('max_position_embeddings', 32768)
        require(type(self.max_positions) is int and self.max_positions > 0, 'Qwen position capacity must be positive')


    def to_json(self):
        """Canonical semantic config shared by source generation and serving."""
        return {"model_type": "qwen3_5_text", "num_hidden_layers": self.layers,
                "hidden_size": self.hidden, "intermediate_size": self.ffn, "vocab_size": self.vocab,
                "rms_norm_eps": self.eps, "layer_types": list(self.types),
                "num_attention_heads": self.H, "num_key_value_heads": self.Hkv, "head_dim": self.D,
                "linear_num_key_heads": self.Hk, "linear_num_value_heads": self.Hv,
                "linear_key_head_dim": self.Dk, "linear_value_head_dim": self.Dv,
                "linear_conv_kernel_dim": self.K, "tie_word_embeddings": self.tied,
                "hidden_act": "silu", "attention_bias": False, "mlp_bias": False,
                "attn_output_gate": True, "mamba_ssm_dtype": "float32", "mlp_only_layers": [],
                "max_position_embeddings": self.max_positions,
                "rope_parameters": {"rope_type": "default", "partial_rotary_factor": self.rotary/self.D,
                                    "rope_theta": self.theta,
                                    **{name: list(value) if isinstance(value, list) else value
                                       for name, value in self.mrope.items()}}}

    def with_layers(self, types):
        config = self.to_json()
        config.update(layer_types=list(types), num_hidden_layers=len(types))
        return Config(config)


def layer_weights(c, l):
    h, f = c.hidden, c.ffn
    w = [("ln1", [h], "f32")]
    if c.types[l] == "linear_attention":
        w += [("wqkv", [c.conv_dim, h], "f16"), ("wz", [c.value_dim, h], "f16"), ("wb", [c.Hv, h], "f16"),
              ("wa", [c.Hv, h], "f16"), ("conv_w", [c.K, c.conv_dim], "f32"), ("dt_bias", [c.Hv], "f32"),
              ("A_log", [c.Hv], "f32"), ("gnorm", [c.Dv], "f32"), ("wout", [h, c.value_dim], "f16")]
    else:
        w += [("wq", [2 * c.H * c.D, h], "f16"), ("wk", [c.Hkv * c.D, h], "f16"), ("wv", [c.Hkv * c.D, h], "f16"),
              ("q_norm", [c.D], "f32"), ("k_norm", [c.D], "f32"), ("wo", [h, c.H * c.D], "f16")]
    w += [("ln2", [h], "f32"), ("wgate", [f, h], "f16"), ("wup", [f, h], "f16"), ("wdown", [h, f], "f16")]
    return w


def arg_specs(c, R, P, S, SS, *, quantization=None, input_mode='hidden_states', context_bound=None,
              position_mode=None, include_head=True, precision_exceptions=None):
    """(name, shape, dtype, role): runtime rows, then the state, then the weights."""
    args = [("x", [R, c.hidden], "f32", "runtime"),
            ("rope_cos_q", [R, c.H, c.D], "f32", "runtime"), ("rope_sin_q", [R, c.H, c.D], "f32", "runtime"),
            ("rope_cos_k", [R, c.Hkv, c.D], "f32", "runtime"), ("rope_sin_k", [R, c.Hkv, c.D], "f32", "runtime"),
            ("pos", [R], "i32", "runtime"), ("slots", [R], "i32", "runtime"), ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"), ("sslots", [R], "i32", "runtime")]
    for l in range(c.layers):
        if c.types[l] == "linear_attention":
            args += [(f"l{l}_conv", [SS, c.K - 1, c.conv_dim], "f32", "state"),
                     (f"l{l}_rec", [SS, c.Hv, c.Dv, c.Dk], "f32", "state")]
        else:
            args += [(f"l{l}_kpool", [S, c.Hkv, c.D], "f16", "state"), (f"l{l}_vpool", [S, c.Hkv, c.D], "f16", "state")]
    for l in range(c.layers):
        args += [(f"l{l}_{n}", sh, dt, "weight") for n, sh, dt in layer_weights(c, l)]
    args += [("lnf", [c.hidden], "f32", "weight"), ("wte", [c.vocab, c.hidden], "f16", "weight")]
    if input_mode not in ('hidden_states', 'token_ids'):
        raise ValueError('Qwen input_mode must be hidden_states or token_ids')
    position_mode = position_mode or ('device' if input_mode == 'token_ids' else 'host')
    if position_mode not in ('host', 'device'):
        raise ValueError('position_mode must be host or device')
    embedding = 'wte' if c.tied else 'embedding'
    if input_mode == 'token_ids' and not c.tied:
        args.append(('embedding', [c.vocab, c.hidden], 'f16', 'weight'))
    precision_exceptions = {} if precision_exceptions is None else precision_exceptions
    matrices = {n for n, sh, dt, role in args if role == 'weight' and dt == 'f16' and len(sh) == 2}
    if (not isinstance(precision_exceptions, dict) or not set(precision_exceptions) <= matrices
            or any(value != 'f16' for value in precision_exceptions.values())):
        raise ValueError('invalid Qwen precision exceptions')
    if not include_head:
        args = [a for a in args if a[0] != 'lnf' and (a[0] != 'wte' or
                    (input_mode == 'token_ids' and c.tied))]
    if not c.layers and input_mode == 'hidden_states':
        args = [a for a in args if a[3] != 'runtime' or a[0] == 'x']
        position_mode = 'host'
    if quantization is not None:
        from tspc.quantization import QuantizationSpec
        if not isinstance(quantization, QuantizationSpec):
            raise ValueError('Qwen precision requires a validated quantization descriptor')
        expanded = []
        for name, shape, dtype, role in args:
            if role == 'weight' and dtype == 'f16' and len(shape) == 2 and name not in precision_exceptions:
                expanded += quantized_args(name, shape, role, quantization)
            else:
                expanded.append((name, shape, dtype, role))
        args = expanded
    if input_mode == 'token_ids':
        if position_mode != 'device':
            raise ValueError('device token input requires device positions')
        args = [a for a in args if a[0] != 'x']
        args.insert(0, ('token_ids', [R], 'i32', 'runtime'))
        if quantization is not None and embedding not in precision_exceptions:
            groups = (c.hidden+quantization.group_size-1)//quantization.group_size
            args += [(embedding+'_row_scales', [c.vocab, groups], 'f32', 'weight')]
    if position_mode == 'device':
        if type(context_bound) is not int or context_bound < 1:
            raise ValueError('device positions require a positive static context_bound')
        args = [a for a in args if a[0] not in ('rope_cos_q', 'rope_sin_q', 'rope_cos_k', 'rope_sin_k')]
        args += [('rope_cos_table', [context_bound, c.D], 'f32', 'weight'),
                 ('rope_sin_table', [context_bound, c.D], 'f32', 'weight')]
    return args


def device_input_weights(c, weights, quantization, context_bound, *, precision_exceptions=None):
    """Offline resident layout and position constants; never called per token."""
    arg_specs(c, 1, 1, 16, 1, quantization=quantization, input_mode='token_ids', context_bound=context_bound,
              precision_exceptions=precision_exceptions)
    cos, sin = zip(*(rope_rows_np(c, pos, 1) for pos in range(context_bound)))
    embedding = 'wte' if c.tied else 'embedding'
    result = {'rope_cos_table': np.ascontiguousarray(np.stack(cos)[:, 0]),
              'rope_sin_table': np.ascontiguousarray(np.stack(sin)[:, 0])}
    if quantization is not None and embedding not in (precision_exceptions or {}):
        result[embedding+'_row_scales'] = np.ascontiguousarray(weights[embedding+'_scales'].T)
    return result


class Step(torch.nn.Module):
    def __init__(self, c, R, P, S, SS, f16=True, *, quantization=None, input_mode='hidden_states', context_bound=None,
                 position_mode=None, include_head=True, vocab_argmax=False, precision_exceptions=None):
        super().__init__()
        self.c, self.R, self.f16 = c, R, f16
        self.quantization = quantization
        self.precision_exceptions = dict(precision_exceptions or {})
        self.input_mode = input_mode
        self.position_mode = position_mode or ('device' if input_mode == 'token_ids' else 'host')
        self.include_head, self.vocab_argmax = include_head, vocab_argmax
        self.specs = arg_specs(c, R, P, S, SS, quantization=quantization, input_mode=input_mode,
                              context_bound=context_bound, position_mode=position_mode, include_head=include_head,
                              precision_exceptions=precision_exceptions)
        self.names = [a[0] for a in self.specs]

    def r16(self, x):
        return x.half().float() if self.f16 else x

    def matrix(self, args, name):
        if self.quantization is None or name in self.precision_exceptions:
            return args[name]
        return Quantized(self.quantization, args[name], args.get(name+'_scales'), args.get(name+'_activation'),
                         args.get(name+'_row_scales'))

    def project(self, x, args, name):
        return linear(x, self.matrix(args, name), f16=self.f16)

    def initial_arguments(self, args):
        c = self.c
        result = dict(args)
        if self.input_mode == 'token_ids':
            embedding = 'wte' if c.tied else 'embedding'
            result['x'] = rows(self.matrix(args, embedding), args['token_ids'])
        if self.position_mode == 'device' and c.layers:
            cos = ops.read_rows(args['rope_cos_table'], args['pos'])
            sin = ops.read_rows(args['rope_sin_table'], args['pos'])
            result['rope_cos_q'] = cos[:, None, :].expand(self.R, c.H, c.D)
            result['rope_sin_q'] = sin[:, None, :].expand(self.R, c.H, c.D)
            result['rope_cos_k'] = cos[:, None, :].expand(self.R, c.Hkv, c.D)
            result['rope_sin_k'] = sin[:, None, :].expand(self.R, c.Hkv, c.D)
        return result

    def rms1p(self, x, w):                       # zero-centred RMSNorm: x / rms(x) * (1 + w)
        ms = (x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1])
        return x * torch.rsqrt(ms + self.c.eps) * (1.0 + w)

    @staticmethod
    def silu(x):
        return x / (1.0 + torch.exp(-x))

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + torch.exp(-x))

    def l2norm(self, x):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

    def deltanet(self, a, l, xn):
        c, R = self.c, self.R
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        mixed = self.project(xn, a, f"l{l}_wqkv")           # [R, conv_dim]
        z = self.project(xn, a, f"l{l}_wz")                 # [R, value_dim]
        bb = self.project(xn, a, f"l{l}_wb")                # [R, Hv]
        aa = self.project(xn, a, f"l{l}_wa")
        beta = self.sigmoid(bb)
        sp = aa + W("dt_bias")
        g = -torch.exp(W("A_log")) * torch.log(1.0 + torch.exp(sp))   # softplus (no overflow at these magnitudes)
        conv_pool, rec_pool = a[f"l{l}_conv"], a[f"l{l}_rec"]
        outs = []
        ratio = c.Hv // c.Hk
        for r in range(R):
            slot = a["sslots"][r:r + 1]
            cs = ops.state_read(conv_pool, slot)[0]                     # [K-1, conv_dim]
            win = torch.cat([cs, mixed[r:r + 1]], dim=0)                # [K, conv_dim]
            co = self.silu((win * W("conv_w")).sum(0))                  # depthwise causal conv, then SiLU
            conv_pool = ops.state_write(conv_pool, slot, win[1:][None])
            q = co[:c.key_dim].reshape(c.Hk, c.Dk)
            k = co[c.key_dim:2 * c.key_dim].reshape(c.Hk, c.Dk)
            v = co[2 * c.key_dim:].reshape(c.Hv, c.Dv)
            q = self.l2norm(q) * (c.Dk ** -0.5)
            k = self.l2norm(k)
            if ratio > 1:                                               # v-head j reads k-head j // ratio
                q = q[:, None].expand(c.Hk, ratio, c.Dk).reshape(c.Hv, c.Dk)
                k = k[:, None].expand(c.Hk, ratio, c.Dk).reshape(c.Hv, c.Dk)
            st = ops.state_read(rec_pool, slot)[0]                      # [Hv, Dv, Dk] = S^T per head
            st = st * torch.exp(g[r])[:, None, None]
            # contractions along the Dk lanes as batched matmuls (the MXM, operands f16), the update as an outer
            # product of f16 operands (exact in f32) added to the f32 state
            kv_mem = torch.matmul(self.r16(st), self.r16(k)[:, :, None])[..., 0]   # [Hv, Dv] = k^T S
            delta = (v - kv_mem) * beta[r][:, None]
            st = st + self.r16(delta)[:, :, None] * self.r16(k)[:, None, :]
            o = torch.matmul(self.r16(st), self.r16(q)[:, :, None])[..., 0]        # [Hv, Dv] = q^T S
            rec_pool = ops.state_write(rec_pool, slot, st[None])
            zr = z[r].reshape(c.Hv, c.Dv)
            ms = (o * o).sum(-1, keepdim=True) * (1.0 / c.Dv)           # gated RMSNorm per head
            o = o * torch.rsqrt(ms + c.eps) * W("gnorm") * self.silu(zr)
            outs.append(o.reshape(1, c.value_dim))
        o = torch.cat(outs, dim=0)
        return self.project(o, a, f"l{l}_wout"), conv_pool, rec_pool

    def attention(self, a, l, xn):
        c, R = self.c, self.R
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        qg = self.project(xn, a, f"l{l}_wq").reshape(R, c.H, 2 * c.D)
        q, gate = qg[..., :c.D], qg[..., c.D:].reshape(R, c.H * c.D)
        k = self.project(xn, a, f"l{l}_wk").reshape(R, c.Hkv, c.D)
        v = self.project(xn, a, f"l{l}_wv").reshape(R, c.Hkv, c.D)
        q, k = self.rms1p(q, W("q_norm")), self.rms1p(k, W("k_norm"))
        q = ops.rope_partial(q, a["rope_cos_q"], a["rope_sin_q"], c.rotary)
        k = ops.rope_partial(k, a["rope_cos_k"], a["rope_sin_k"], c.rotary)
        kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
        vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
        ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"]).reshape(R, c.H * c.D)
        return self.project(ctx * self.sigmoid(gate), a, f"l{l}_wo"), kl, vl

    def forward(self, *args):
        c = self.c
        a = self.initial_arguments(dict(zip(self.names, args)))
        x, states = a["x"], []
        for l in range(c.layers):
            xn = self.rms1p(x, a[f"l{l}_ln1"])
            if c.types[l] == "linear_attention":
                y, s1, s2 = self.deltanet(a, l, xn)
            else:
                y, s1, s2 = self.attention(a, l, xn)
            x = x + y
            xn = self.rms1p(x, a[f"l{l}_ln2"])
            x = x + self.project(self.silu(self.project(xn, a, f"l{l}_wgate"))
                                  * self.project(xn, a, f"l{l}_wup"), a, f"l{l}_wdown")
            states += [s1, s2]
        if self.include_head:
            x = self.project(self.rms1p(x, a["lnf"]), a, "wte")
            if self.vocab_argmax:
                x = ops.vocab_argmax(x)
        return (x, *states)


HF = {"ln1": "input_layernorm.weight", "ln2": "post_attention_layernorm.weight", "wgate": "mlp.gate_proj.weight",
      "wup": "mlp.up_proj.weight", "wdown": "mlp.down_proj.weight", "wqkv": "linear_attn.in_proj_qkv.weight",
      "wz": "linear_attn.in_proj_z.weight", "wb": "linear_attn.in_proj_b.weight", "wa": "linear_attn.in_proj_a.weight",
      "conv_w": "linear_attn.conv1d.weight", "dt_bias": "linear_attn.dt_bias", "A_log": "linear_attn.A_log",
      "gnorm": "linear_attn.norm.weight", "wout": "linear_attn.out_proj.weight", "wq": "self_attn.q_proj.weight",
      "wk": "self_attn.k_proj.weight", "wv": "self_attn.v_proj.weight", "q_norm": "self_attn.q_norm.weight",
      "k_norm": "self_attn.k_norm.weight", "wo": "self_attn.o_proj.weight"}


def weights_from(state_dict, c, prefix="model.language_model."):
    """{arg name: tensor} of the weights, from an HF state dict (names as Qwen3_5ForCausalLM's text model)."""
    out = {}
    for l in range(c.layers):
        for n, shape, dt in layer_weights(c, l):
            w = state_dict[f"{prefix}layers.{l}.{HF[n]}"].float()
            if n == "conv_w":                                   # [conv_dim, 1, K] -> [K, conv_dim]
                w = w.reshape(c.conv_dim, c.K).t().contiguous()
            out[f"l{l}_{n}"] = w.half() if dt == "f16" else w
    out["lnf"] = state_dict[f"{prefix}norm.weight"].float()
    if c.tied:
        out["wte"] = state_dict[f"{prefix}embed_tokens.weight"].half()
    else:
        head = next((key for key in (f"{prefix}lm_head.weight", "lm_head.weight") if key in state_dict), None)
        if head is None:
            raise ValueError("untied Qwen requires a distinct LM head weight")
        out["wte"] = state_dict[head].half()
        out["embedding"] = state_dict[f"{prefix}embed_tokens.weight"].half()
    return out


def load_config(model_dir, layers=0):
    """Load Qwen3.5 Config from `model_dir`, optionally sliced to the first `layers` layers."""
    full = json.load(open(os.path.join(model_dir, "config.json")))
    tc = dict(full.get("text_config", full))
    if layers and layers > 0:
        tc["num_hidden_layers"] = layers
        if isinstance(tc.get("layer_types"), list):
            tc["layer_types"] = tc["layer_types"][:layers]
    if "text_config" in full:
        return Config({**full, "text_config": tc})
    return Config(tc)


def load_weights(model_dir, c):
    """The weights of a Qwen3.5 checkpoint directory for the first `c.layers` layers. Only tensors of these layers are
    read; other tensors have to belong to later layers or to a part that the text model does not compute."""
    held = _Checkpoint(model_dir)
    prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in held.where) else "model."
    needed = [f"{prefix}norm.weight", f"{prefix}embed_tokens.weight"]
    if not c.tied:
        needed += [k for k in (f"{prefix}lm_head.weight", "lm_head.weight") if k in held][:1]
    needed += [f"{prefix}layers.{l}.{HF[n]}" for l in range(c.layers) for n, _, _ in layer_weights(c, l)]
    sd = {k: torch.from_numpy(held(k)) for k in needed}
    later = [f"{prefix}layers.{l}." for l in range(c.layers, load_config(model_dir).layers)]
    held.finish(("lm_head.weight", f"{prefix}embed_tokens.weight") if c.tied else None,
                ("rotary_emb.inv_freq",), ("mtp.", "model.visual.", *later))
    emb_f32 = np.ascontiguousarray(sd[f"{prefix}embed_tokens.weight"].numpy())
    W_t = weights_from(sd, c, prefix=prefix)
    for name, value in W_t.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"checkpoint weight {name} does not fit in {str(value.dtype).removeprefix('torch.')}")
    return {k: np.ascontiguousarray(v.numpy()) for k, v in W_t.items()}, {"wte_f32": emb_f32}


def rope_rows_np(c, pos, heads):
    """Numpy f32 partial-RoPE cos/sin [heads, D] for position `pos` (matches qwen35_check.py)."""
    rd = c.rotary
    inv = 1.0 / (c.theta ** (np.arange(0, rd, 2, dtype=np.float64) / rd))
    ang = float(pos) * inv
    cos = np.ones(c.D, dtype=np.float64)
    sin = np.zeros(c.D, dtype=np.float64)
    cos[:rd // 2], cos[rd // 2:rd] = np.cos(ang), np.cos(ang)
    sin[:rd // 2], sin[rd // 2:rd] = -np.sin(ang), np.sin(ang)
    return (np.broadcast_to(cos.astype(np.float32)[None], (heads, c.D)).copy(),
            np.broadcast_to(sin.astype(np.float32)[None], (heads, c.D)).copy())
