"""Model definition (not compiler code): Qwen3.8-Flash-Next (`qwen4_exp`, text model) as a tspc step function.

Follows the project's reference (models/qwen4_exp/reference.py, checked against HF), in the TSP's forms:
  - hyper-connections: hc residual streams, grouped norms, the mix and inject gates;
  - Gated DeltaNet layers as in Qwen3.5 (conv window and transposed per-head state in slot pools);
  - QSA indexed attention: the indexer's per-group compressed keys in a group pool (slot space: group g covers KV
    slots g * ratio ..; the page size is a multiple of the ratio), the open group's raw keys in a ring (a slot pool,
    the row's entry replaced by a host one-hot); on a completed group the pooled, normed, rotated key is stored at the
    host-given group slot (a sink slot otherwise); the scores over every group (relu, summed over indexer heads) +
    the host's live-group mask -> opentsp.topk_mask; the chosen groups' tokens and the open group's tokens make an
    additive mask for opentsp.paged_attention_masked; gated output;
  - the MoE: softmax router, opentsp.topk_mask, renormalised; experts as masked dense computation; the shared expert
    with its sigmoid gate;
  - PLE (per-layer n-gram embeddings): the host hashes the n-grams and gives the table rows (`l<i>_ple_emb`); the
    key/value projections, the gate and the dilated depthwise conv (state in a slot pool) run on the chip.
f16=True rounds every matrix product's operands to f16 (the MXM).
"""
import glob
import json
import math
import os
import struct

import numpy as np
import torch

from tspc import ops
from opentsp_models.matrix import linear
from opentsp_models.weights import fitting, refuse_unread, shaped, tied_head

from opentsp_models._qwen4_exp_spec import Spec as _Spec

Spec = _Spec  # Public model configuration type.

BIG = 1.0e30


def layer_weights(s, l):
    H, C = s.hidden, s.hc_count * s.hidden
    w = []
    for hc in ("attn", "mlp"):
        w += [(f"{hc}_hc_norm", [C], "f32"), (f"{hc}_mix_down", [s.hc_lowrank, C], "f16"),
              (f"{hc}_mix_up", [C, s.hc_lowrank], "f16"), (f"{hc}_inject", [s.hc_count, C], "f16")]
    if s.layer_types[l] == "linear":
        w += [("wqkv", [s.conv_dim, H], "f16"), ("wz", [s.lin_value_dim, H], "f16"), ("wb", [s.lin_v_heads, H], "f16"),
              ("wa", [s.lin_v_heads, H], "f16"), ("conv_w", [s.conv_kernel, s.conv_dim], "f32"),
              ("dt_bias", [s.lin_v_heads], "f32"), ("A_log", [s.lin_v_heads], "f32"), ("gnorm", [s.lin_v_dim], "f32"),
              ("wout", [H, s.lin_value_dim], "f16")]
    else:
        w += [("index_qk", [s.idx_heads * s.idx_dim + s.idx_dim, H], "f16"), ("iq_norm", [s.idx_dim], "f32"),
              ("ik_norm", [s.idx_dim], "f32"), ("wq", [2 * s.heads * s.head_dim, H], "f16"),
              ("wk", [s.kv_heads * s.head_dim, H], "f16"), ("wv", [s.kv_heads * s.head_dim, H], "f16"),
              ("q_norm", [s.head_dim], "f32"), ("k_norm", [s.head_dim], "f32"), ("wo", [H, s.heads * s.head_dim], "f16")]
    w += [("router", [s.experts, H], "f16"),
          ("w13", [s.experts, 2 * s.moe_inter, H], "f16"),
          ("w2", [s.experts, H, s.moe_inter], "f16")]
    w += [("sh_gate", [s.shared_inter, H], "f16"), ("sh_up", [s.shared_inter, H], "f16"),
          ("sh_down", [H, s.shared_inter], "f16"), ("sh_g", [1, H], "f16")]
    if l in s.ple_layers:
        w += [("ple_key", [C, s.ple_dim], "f16"), ("ple_val", [H, s.ple_dim], "f16"), ("ple_nkey", [C], "f32"),
              ("ple_nq", [C], "f32"), ("ple_nconv", [C], "f32"), ("ple_conv", [s.ple_conv_kernel, C], "f32")]
    return w


def arg_specs(s, R, P, S, SS, include_head=True, expand_input=True):
    G = S // s.idx_ratio
    x_dim = s.hidden if expand_input else (s.hc_count * s.hidden)
    args = [("x", [R, x_dim], "f32", "runtime"),
            ("rope_cos_q", [R, s.heads, s.head_dim], "f32", "runtime"), ("rope_sin_q", [R, s.heads, s.head_dim], "f32", "runtime"),
            ("rope_cos_k", [R, s.kv_heads, s.head_dim], "f32", "runtime"), ("rope_sin_k", [R, s.kv_heads, s.head_dim], "f32", "runtime"),
            ("rope_cos_iq", [R, s.idx_heads, s.idx_dim], "f32", "runtime"), ("rope_sin_iq", [R, s.idx_heads, s.idx_dim], "f32", "runtime"),
            ("rope_cos_g", [R, 1, s.idx_dim], "f32", "runtime"), ("rope_sin_g", [R, 1, s.idx_dim], "f32", "runtime"),
            ("ring_oh", [R, s.idx_ratio], "f32", "runtime"), ("glive", [R, G], "f32", "runtime"),
            ("open01", [R, S], "f32", "runtime")]
    args += [(f"l{l}_ple_emb", [R, s.ple_dim], "f32", "runtime") for l in s.ple_layers]
    args += [("pos", [R], "i32", "runtime"), ("slots", [R], "i32", "runtime"), ("tables", [R, P], "i32", "runtime"),
             ("lens", [R], "i32", "runtime"), ("sslots", [R], "i32", "runtime"), ("gslots", [R], "i32", "runtime")]
    for l in range(s.layers):
        if s.layer_types[l] == "linear":
            args += [(f"l{l}_conv", [SS, s.conv_kernel - 1, s.conv_dim], "f32", "state"),
                     (f"l{l}_rec", [SS, s.lin_v_heads, s.lin_v_dim, s.lin_k_dim], "f32", "state")]
        else:
            args += [(f"l{l}_kpool", [S, s.kv_heads, s.head_dim], "f16", "state"),
                     (f"l{l}_vpool", [S, s.kv_heads, s.head_dim], "f16", "state"),
                     (f"l{l}_ring", [SS, s.idx_ratio, s.idx_dim], "f32", "state"),
                     (f"l{l}_gkeys", [G + 1, 1, s.idx_dim], "f32", "state")]     # + the sink row
        if l in s.ple_layers:
            args += [(f"l{l}_pconv", [SS, s.ple_conv_state, s.hc_count * s.hidden], "f32", "state")]
    for l in range(s.layers):
        args += [(f"l{l}_{n}", sh, dt, "weight") for n, sh, dt in layer_weights(s, l)]
    if include_head:
        C = s.hc_count * s.hidden
        args += [("fin_hc_norm", [C], "f32", "weight"), ("fin_mix_down", [s.hc_lowrank, C], "f16", "weight"),
                 ("fin_mix_up", [C, s.hc_lowrank], "f16", "weight"), ("head", [s.vocab, s.hidden], "f16", "weight")]
    return args


class Step(torch.nn.Module):
    def __init__(self, s, R, P, S, SS, f16=True, include_head=True, expand_input=True):
        super().__init__()
        self.s, self.R, self.S, self.f16, self.include_head, self.expand_input = s, R, S, f16, include_head, expand_input
        self.names = [a[0] for a in arg_specs(s, R, P, S, SS, include_head=include_head, expand_input=expand_input)]

    def r16(self, x):
        return x.half().float() if self.f16 else x

    def lin(self, x, w):
        return linear(x, w, f16=self.f16)

    @staticmethod
    def sig(x):
        return 1.0 / (1.0 + torch.exp(-x))

    def silu(self, x):
        return x * self.sig(x)

    def rms1p(self, x, w, group=None):                  # Qwen RMSNorm: (1 + w) over the whole feature dim; the
        sh = x.shape                                      # statistics optionally per group of `group` features
        if group is not None:
            x = x.reshape(*sh[:-1], -1, group)
        y = x * torch.rsqrt((x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1]) + self.s.eps)
        return y.reshape(sh) * (1.0 + w)

    def gated_residual(self, a, p, x, combine=True):
        s, R = self.s, x.shape[0]
        xn = self.rms1p(x, a[p + "hc_norm"], group=s.hidden)
        mix = self.silu(self.lin(xn, a[p + "mix_down"]) * (1.0 / s.hc_count))
        mix = self.sig(self.lin(mix, a[p + "mix_up"])).reshape(R, s.hc_count, s.hidden)
        mixed = (mix * xn.reshape(R, s.hc_count, s.hidden)).sum(1) * (1.0 / s.hc_count)
        if not combine:
            return mixed
        inj = 2.0 * self.sig(self.lin(xn, a[p + "inject"]) * (1.0 / s.hc_count))          # [R, hc]
        return mixed, x, inj

    def inject(self, hyper, h, inj):
        s, R = self.s, h.shape[0]
        return hyper + (h[:, None, :] * inj[:, :, None]).reshape(R, s.hc_count * s.hidden)

    def deltanet(self, a, l, h):
        s, R = self.s, self.R
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        mixed, z = self.lin(h, W("wqkv")), self.lin(h, W("wz"))
        beta = self.sig(self.lin(h, W("wb")))
        g = -torch.exp(W("A_log")) * torch.log(1.0 + torch.exp(self.lin(h, W("wa")) + W("dt_bias")))
        conv_pool, rec_pool, outs = a[f"l{l}_conv"], a[f"l{l}_rec"], []
        rep = s.lin_v_heads // s.lin_k_heads
        for r in range(R):
            slot = a["sslots"][r:r + 1]
            win = torch.cat([ops.state_read(conv_pool, slot)[0], mixed[r:r + 1]], dim=0)
            co = self.silu((win * W("conv_w")).sum(0))
            conv_pool = ops.state_write(conv_pool, slot, win[1:][None])
            kd = s.lin_key_dim
            q, k = co[:kd].reshape(s.lin_k_heads, s.lin_k_dim), co[kd:2 * kd].reshape(s.lin_k_heads, s.lin_k_dim)
            v = co[2 * kd:].reshape(s.lin_v_heads, s.lin_v_dim)
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (s.lin_k_dim ** -0.5)
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            if rep > 1:
                q = q[:, None].expand(s.lin_k_heads, rep, s.lin_k_dim).reshape(s.lin_v_heads, s.lin_k_dim)
                k = k[:, None].expand(s.lin_k_heads, rep, s.lin_k_dim).reshape(s.lin_v_heads, s.lin_k_dim)
            st = ops.state_read(rec_pool, slot)[0] * torch.exp(g[r])[:, None, None]
            kv_mem = torch.matmul(self.r16(st), self.r16(k)[:, :, None])[..., 0]
            delta = (v - kv_mem) * beta[r][:, None]
            st = st + self.r16(delta)[:, :, None] * self.r16(k)[:, None, :]
            o = torch.matmul(self.r16(st), self.r16(q)[:, :, None])[..., 0]
            rec_pool = ops.state_write(rec_pool, slot, st[None])
            o = o * torch.rsqrt((o * o).sum(-1, keepdim=True) * (1.0 / s.lin_v_dim) + s.eps) * W("gnorm")
            o = o * (self.silu if s.out_gate == "silu" else self.sig)(z[r].reshape(s.lin_v_heads, s.lin_v_dim))
            outs.append(o.reshape(1, s.lin_value_dim))
        return self.lin(torch.cat(outs, dim=0), W("wout")), [conv_pool, rec_pool]

    def indexed(self, a, l, h):
        s, R, S = self.s, self.R, self.S
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        G, ih, idd = S // s.idx_ratio, s.idx_heads, s.idx_dim
        qk = self.lin(h, W("index_qk"))
        iq = self.rms1p(qk[:, :ih * idd].reshape(R, ih, idd), W("iq_norm"))
        iq = ops.rope_partial(iq, a["rope_cos_iq"], a["rope_sin_iq"], s.rotary_dim)
        raw = qk[:, ih * idd:]
        ring_pool, gkeys = a[f"l{l}_ring"], a[f"l{l}_gkeys"]
        extras = []
        for r in range(R):
            slot = a["sslots"][r:r + 1]
            ring = ops.state_read(ring_pool, slot)[0]                                 # [ratio, idx_dim]
            oh = a["ring_oh"][r]                                                      # [ratio]
            ring = ring * (1.0 - oh)[:, None] + raw[r][None, :] * oh[:, None]
            ring_pool = ops.state_write(ring_pool, slot, ring[None])
            pooled = self.rms1p(ring.sum(0) * (1.0 / s.idx_ratio), W("ik_norm"))
            key = ops.rope_partial(pooled.reshape(1, 1, idd), a["rope_cos_g"][r:r + 1], a["rope_sin_g"][r:r + 1],
                                   s.rotary_dim)
            gkeys = ops.state_write(gkeys, a["gslots"][r:r + 1], key)
            keys = gkeys[:G, 0, :]                                                    # every group's key
            sc = torch.matmul(self.r16(iq[r]), self.r16(keys).t())                     # [ih, G]
            sc = torch.maximum(sc, torch.zeros_like(sc)).sum(0) * (1.0 / math.sqrt(idd))
            sel = ops.topk_mask((sc + a["glive"][r])[None], min(s.idx_block_topk, G))[0]   # [G]
            tok = sel[:, None].expand(G, s.idx_ratio).reshape(S)
            allow = torch.maximum(tok, a["open01"][r])
            extras.append(((allow - 1.0) * BIG)[None])
        extra = torch.cat(extras, dim=0)                                              # [R, S]
        qg = self.lin(h, W("wq")).reshape(R, s.heads, 2 * s.head_dim)
        q, gate = qg[..., :s.head_dim], qg[..., s.head_dim:].reshape(R, s.heads * s.head_dim)
        q = self.rms1p(q, W("q_norm"))
        k = self.rms1p(self.lin(h, W("wk")).reshape(R, s.kv_heads, s.head_dim), W("k_norm"))
        v = self.lin(h, W("wv")).reshape(R, s.kv_heads, s.head_dim)
        q = ops.rope_partial(q, a["rope_cos_q"], a["rope_sin_q"], s.rotary_dim)
        k = ops.rope_partial(k, a["rope_cos_k"], a["rope_sin_k"], s.rotary_dim)
        kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
        vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
        ctx = ops.paged_attention_masked(q, kl, vl, a["tables"], a["lens"], extra).reshape(R, s.heads * s.head_dim)
        return self.lin(ctx * self.sig(gate), W("wo")), [kl, vl, ring_pool, gkeys]

    def moe(self, a, l, h):
        s = self.s
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        lg = self.lin(h, W("router"))
        m = lg.amax(-1, keepdim=True)
        e = torch.exp(lg - m)
        probs = e / e.sum(-1, keepdim=True)
        mask = ops.topk_mask(probs, s.topk)
        w = probs * mask
        if s.norm_topk:
            w = w / w.sum(-1, keepdim=True)
        out = ops.moe_ffn(h, w, W("w13"), W("w2"), act="silu", act_p0=0.0, act_p1=0.0,
                          pre_scale=False, round_f16=self.f16)
        sh = self.lin(self.silu(self.lin(h, W("sh_gate"))) * self.lin(h, W("sh_up")), W("sh_down"))
        return out + self.sig(self.lin(h, W("sh_g"))) * sh

    def ple(self, a, l, x):
        s, R, H, C = self.s, self.R, self.s.hidden, self.s.hc_count * self.s.hidden
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        emb = a[f"l{l}_ple_emb"]
        key = self.rms1p(self.lin(emb, W("ple_key")), W("ple_nkey"), group=H)
        value = self.lin(emb, W("ple_val"))                                           # [R, H]
        query = self.rms1p(x, W("ple_nq"), group=H)
        gate = (key.reshape(R, s.hc_count, H) * query.reshape(R, s.hc_count, H)).sum(-1, keepdim=True) * (1.0 / math.sqrt(H))
        gate = gate * torch.rsqrt(torch.maximum(torch.abs(gate), torch.full_like(gate, 1e-6)))   # sign(g) sqrt|g|
        gv = (self.sig(gate) * value[:, None, :]).reshape(R, C)
        gvn = self.rms1p(gv, W("ple_nconv"), group=H)
        pool, outs = a[f"l{l}_pconv"], []
        K, d = s.ple_conv_kernel, s.ngram_size
        for r in range(R):
            slot = a["sslots"][r:r + 1]
            win = torch.cat([ops.state_read(pool, slot)[0], gvn[r:r + 1]], dim=0)       # [state + 1, C]
            n = win.shape[0]
            taps = torch.cat([win[n - 1 - (K - 1 - j) * d:n - (K - 1 - j) * d] for j in range(K)], dim=0)   # [K, C]
            outs.append(self.silu((taps * W("ple_conv")).sum(0))[None])
            pool = ops.state_write(pool, slot, win[1:][None])
        return gv + torch.cat(outs, dim=0), pool

    def forward(self, *args):
        s = self.s
        a = dict(zip(self.names, args))
        x = torch.cat([a["x"]] * s.hc_count, dim=-1) if self.expand_input else a["x"]
        states = []
        for l in range(s.layers):
            if l in s.ple_layers:
                y, pc = self.ple(a, l, x)
                x = x + y
                pls = [pc]
            else:
                pls = []
            mixed, hyper, inj = self.gated_residual(a, f"l{l}_attn_", x)
            if s.layer_types[l] == "linear":
                h, st = self.deltanet(a, l, mixed)
            else:
                h, st = self.indexed(a, l, mixed)
            x = self.inject(hyper, h, inj)
            mixed, hyper, inj = self.gated_residual(a, f"l{l}_mlp_", x)
            x = self.inject(hyper, self.moe(a, l, mixed), inj)
            states += st + pls
        if not self.include_head:
            return (x, *states)
        mixed = self.gated_residual(a, "fin_", x, combine=False)
        return (self.lin(mixed, a["head"]), *states)


def _layer_key_map(l):
    p = f"layers.{l}."
    m = {}
    for hc, hp in (("attn", "attn_hyper_connection."), ("mlp", "mlp_hyper_connection.")):
        m.update({f"{hc}_hc_norm": p + hp + "hc_norm.weight", f"{hc}_mix_down": p + hp + "input_mix_weight_down.weight",
                  f"{hc}_mix_up": p + hp + "input_mix_weight_up.weight", f"{hc}_inject": p + hp + "block_inject_weight.weight"})
    la, sa, mo, pl = p + "linear_attn.", p + "self_attn.", p + "mlp.", p + "ple."
    m.update({"wqkv": la + "in_proj_qkv.weight", "wz": la + "in_proj_z.weight", "wb": la + "in_proj_b.weight",
              "wa": la + "in_proj_a.weight", "dt_bias": la + "dt_bias", "A_log": la + "A_log", "gnorm": la + "norm.weight",
              "wout": la + "out_proj.weight", "index_qk": sa + "indexer.index_qk_proj.weight",
              "iq_norm": sa + "indexer.q_layernorm.weight", "ik_norm": sa + "indexer.k_layernorm.weight",
              "wq": sa + "q_proj.weight", "wk": sa + "k_proj.weight", "wv": sa + "v_proj.weight",
              "q_norm": sa + "q_norm.weight", "k_norm": sa + "k_norm.weight", "wo": sa + "o_proj.weight",
              "router": mo + "gate.weight", "sh_gate": mo + "shared_expert.gate_proj.weight",
              "sh_up": mo + "shared_expert.up_proj.weight", "sh_down": mo + "shared_expert.down_proj.weight",
              "sh_g": mo + "shared_expert_gate.weight", "ple_key": pl + "key_proj.weight", "ple_val": pl + "value_proj.weight",
              "ple_nkey": pl + "norm_key.weight", "ple_nq": pl + "norm_query.weight", "ple_nconv": pl + "norm_conv.weight"})
    return la, mo, pl, m


def weights_from(get, s, include_head=True):
    """{arg name: tensor} from the checkpoint (`get(name)`, names relative to the text model)."""
    out = {}
    for l in range(s.layers):
        la, mo, pl, m = _layer_key_map(l)
        for n, shape, dt in layer_weights(s, l):
            if n == "conv_w":
                t = get(la + "conv1d.weight").float().reshape(s.conv_dim, s.conv_kernel).t().contiguous()
            elif n == "ple_conv":
                t = get(pl + "conv1d.weight").float().reshape(s.hc_count * s.hidden, s.ple_conv_kernel).t().contiguous()
            elif n == "w13":
                t = get(mo + "experts.gate_up_proj")[:s.experts].float()
            elif n == "w2":
                t = get(mo + "experts.down_proj")[:s.experts].float()
            else:
                t = get(m[n]).float().reshape(shape)
            out[f"l{l}_{n}"] = t.half() if dt == "f16" else t
    if include_head:
        out["fin_hc_norm"] = get("hyper_connection_mixer.hc_norm.weight").float()
        out["fin_mix_down"] = get("hyper_connection_mixer.input_mix_weight_down.weight").half()
        out["fin_mix_up"] = get("hyper_connection_mixer.input_mix_weight_up.weight").half()
        out["head"] = get("embed_tokens.weight" if s.tie else "lm_head.weight").half()
    return out


_ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def _st_header(fn):
    with open(fn, "rb", buffering=0) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def _open_safetensors(model_dir):
    """Return (read_slice(key, leading=None) -> Tensor, set_of_keys) using direct range reads (no mmap)."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    headers = {}
    if os.path.exists(idx_path):
        wmap = json.load(open(idx_path))["weight_map"]
        where = {k: os.path.join(model_dir, fn) for k, fn in wmap.items()}
    else:
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no safetensors files in {model_dir}")
        where = {}
        for fn in files:
            hdr, base = _st_header(fn)
            headers[fn] = (hdr, base)
            for k in hdr:
                if k != "__metadata__":
                    where[k] = fn

    def read_slice(k, leading=None, stored=0):
        fn = where[k]
        if fn not in headers:
            headers[fn] = _st_header(fn)
        hdr, base = headers[fn]
        meta = hdr[k]
        lo, hi = meta["data_offsets"]
        if meta["dtype"] not in _ST_DTYPES:
            raise ValueError(f"checkpoint tensor {k} has type {meta['dtype']}: quantized checkpoints are unsupported")
        tdt = _ST_DTYPES[meta["dtype"]]
        shape = list(meta["shape"])
        if stored and shape and shape[0] != stored:
            raise ValueError(f"checkpoint tensor {k} has {shape[0]} experts, and the config {stored}")
        if leading is not None and shape and leading < shape[0]:
            shape[0] = int(leading)
            nbytes = math.prod(shape) * torch.empty((), dtype=tdt).element_size()
        else:
            nbytes = hi - lo
        if nbytes == 0:
            return torch.empty(shape, dtype=torch.float32)
        buf = bytearray(nbytes)
        view = memoryview(buf)
        with open(fn, "rb", buffering=0) as f:
            f.seek(base + lo)
            got = 0
            while got < nbytes:
                n = f.readinto(view[got:got + (16 << 20)])
                if not n:
                    raise IOError(f"short read of {k} from {fn}")
                got += n
        return torch.frombuffer(buf, dtype=tdt).reshape(shape).float().clone()

    return read_slice, set(where.keys())


def _to_np(t, dt, dtype):
    if dt == "f16":
        arr = t.half().numpy() if dtype == np.float16 else t.float().numpy().astype(dtype)
    else:
        arr = t.float().numpy()
    return np.ascontiguousarray(arr)


def weights_from_checkpoint(model_dir, s, layer_ids=None, dtype=np.float16, include_head=True):
    """Load Qwen3.8-Flash-Next BF16 safetensors weights as numpy arrays.

    Remaps selected `layer_ids` (default `list(range(s.layers))`) to `l0_...`, `l1_...`,
    and slices experts to `s.experts` when `s.experts < checkpoint_num_experts`.
    """
    if layer_ids is None:
        layer_ids = list(range(s.layers))
    if len(layer_ids) != s.layers:
        raise ValueError(f"len(layer_ids)={len(layer_ids)} != s.layers={s.layers}")
    read_slice, keys = _open_safetensors(model_dir)
    prefix = ("model.language_model." if any(k.startswith("model.language_model.") for k in keys)
              else "model." if any(k.startswith("model.") for k in keys) else "")

    read = set()

    def resolve(rel_name):
        for cand in ((prefix + rel_name, rel_name) if prefix else (rel_name,)):
            if cand in keys:
                return cand
        return None

    def get(rel_name, leading=None):
        k = resolve(rel_name)
        if k is None:
            raise KeyError(f"missing checkpoint tensor for {rel_name!r} (prefix={prefix!r})")
        read.add(k)
        return read_slice(k, leading, s.stored_experts if leading is not None else 0)

    out = {}
    for l, src_l in enumerate(layer_ids):
        la, mo, pl, m = _layer_key_map(src_l)
        for n, shape, dt in layer_weights(s, l):
            if n == "conv_w":
                t = shaped(get(la + "conv1d.weight"), [s.conv_dim, s.conv_kernel], la + "conv1d").t().contiguous()
            elif n == "ple_conv":
                t = shaped(get(pl + "conv1d.weight"), [s.hc_count * s.hidden, s.ple_conv_kernel],
                           pl + "conv1d").t().contiguous()
            elif n == "w13":
                if resolve(mo + "experts.gate_up_proj") is not None:
                    t = get(mo + "experts.gate_up_proj", leading=s.experts)
                else:
                    t = torch.stack([torch.cat([get(f"{mo}experts.{e}.gate_proj.weight"),
                                                get(f"{mo}experts.{e}.up_proj.weight")], dim=0)
                                     for e in range(s.experts)], dim=0)
            elif n == "w2":
                if resolve(mo + "experts.down_proj") is not None:
                    t = get(mo + "experts.down_proj", leading=s.experts)
                else:
                    t = torch.stack([get(f"{mo}experts.{e}.down_proj.weight") for e in range(s.experts)], dim=0)
            elif n == "router":
                t = shaped(get(m[n], leading=s.experts), shape, m[n])
            else:
                t = shaped(get(m[n]), shape, m[n])
            out[f"l{l}_{n}"] = _to_np(t, dt, dtype)
    modules = []
    if include_head:
        modules = ["hyper_connection_mixer", "norm", "lm_head"]
        out["fin_hc_norm"] = _to_np(get("hyper_connection_mixer.hc_norm.weight"), "f32", dtype)
        out["fin_mix_down"] = _to_np(get("hyper_connection_mixer.input_mix_weight_down.weight"), "f16", dtype)
        out["fin_mix_up"] = _to_np(get("hyper_connection_mixer.input_mix_weight_up.weight"), "f16", dtype)
        out["head"] = _to_np(tied_head(get, resolve, s.tie, "lm_head.weight", "embed_tokens.weight"), "f16", dtype)
    # The host looks up the n-gram table.
    refuse_unread(keys, read, {prefix, ""}, layer_ids, s, modules, (".ple.ple_embedding.",))
    return fitting(out, {name: shape for name, shape, *_ in arg_specs(s, 1, 1, 8, 1)})
