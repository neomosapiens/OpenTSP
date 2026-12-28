"""Model definition (not compiler code): Kimi-Linear (`kimi_linear`, Kimi-K3's text model) as a tspc step function.

Follows the project's reference (models/kimi_linear/reference.py, checked against the provider's code), in the
TSP's forms:
  - KDA layers: the short causal conv over q, k, v (state: the last K-1 inputs) and the per-channel gated delta rule
    over a per-head state stored transposed (rows over V, the K lanes), both in slot pools;
  - MLA layers (NoPE) in absorbed form: the latent row (normed compressed KV + the shared key part) is the KV pool;
    a head's query is absorbed into latent space (q_nope W_uk, q_rope) and attends over the latents with
    opentsp.paged_attention (K = V = the latent pool; the query pre-scaled so the composite's 1/sqrt(dim) gives the
    model's 1/sqrt(q_dim)); the context's latent part times W_uv;
  - the router: sigmoid scores + correction bias, opentsp.topk_mask, renormalised, scaled; the routed experts as
    masked dense computation (every expert computed, weighted by its routing weight, 0 if not chosen), in the latent
    width with the latent norm; shared experts dense;
  - attention residuals: softmax over the block sums and the prefix sum, scored by a learned direction.
f16=True rounds every matrix product's operands to f16 (the MXM).
"""
import glob
import json
import os

import numpy as np
import torch

from tspc import ops
from opentsp_models.matrix import linear
from opentsp_models.weights import first_experts, fitting, plain, refuse_unread, shaped, tied_head

from opentsp_models._kimi_linear_spec import Spec as _Spec

Spec = _Spec  # Public model configuration type.


def layer_weights(s, l):
    h = s.hidden
    HD = s.kda_heads * s.kda_dim
    w = [("ln1", [h], "f32"), ("ln2", [h], "f32")]
    if s.res_block is not None:
        w += [("sa_res_proj", [h], "f32"), ("sa_res_norm", [h], "f32"), ("mlp_res_proj", [h], "f32"),
              ("mlp_res_norm", [h], "f32")]
    if s.kda[l]:
        w += [("wq", [HD, h], "f16"), ("wk", [HD, h], "f16"), ("wv", [HD, h], "f16"),
              ("conv_w", [s.conv_kernel, 3 * HD], "f32"), ("f_a", [s.kda_dim, h], "f16"), ("f_b", [HD, s.kda_dim], "f16"),
              ("dt_bias", [HD], "f32"), ("A_log", [s.kda_heads], "f32"), ("wb", [s.kda_heads, h], "f16"),
              ("o_norm", [s.kda_dim], "f32"), ("wo", [h, HD], "f16")]
        w += [("g_proj", [HD, h], "f16")] if s.full_rank_gate else [("g_a", [s.kda_dim, h], "f16"), ("g_b", [HD, s.kda_dim], "f16")]
    else:
        n, qd = s.heads, s.qk_nope + s.qk_rope
        if s.q_lora:
            w += [("q_a", [s.q_lora, h], "f16"), ("q_a_norm", [s.q_lora], "f32"), ("q_b", [n * qd, s.q_lora], "f16")]
        else:
            w += [("q_proj", [n * qd, h], "f16")]
        w += [("kv_a", [s.kv_lora + s.qk_rope, h], "f16"), ("kv_a_norm", [s.kv_lora], "f32")]
        for i in range(n):
            w += [(f"wuk{i}", [s.kv_lora, s.qk_nope], "f16"), (f"wuv{i}", [s.v_dim, s.kv_lora], "f16")]
        if s.mla_gate:
            w += [("g_proj", [n * s.v_dim, h], "f16")]
        w += [("wo", [h, n * s.v_dim], "f16")]
    if is_moe(s, l):
        lat = s.latent or h
        w += [("router", [s.experts, h], "f16"), ("e_bias", [s.experts], "f32")]
        if s.latent:
            w += [("rdown", [lat, h], "f16"), ("rup", [h, lat], "f16")]
            if s.latent_norm:
                w += [("rnorm", [lat], "f32")]
        w += [("w13", [s.experts, 2 * s.moe_inter, lat], "f16"),
              ("w2", [s.experts, lat, s.moe_inter], "f16")]
        if s.shared:
            si = s.moe_inter * s.shared
            w += [("s_gate", [si, h], "f16"), ("s_up", [si, h], "f16"), ("s_down", [h, si], "f16")]
    else:
        w += [("wgate", [s.inter, h], "f16"), ("wup", [s.inter, h], "f16"), ("wdown", [h, s.inter], "f16")]
    return w


def is_moe(s, l):
    return s.is_moe(l)


def arg_specs(s, R, P, S, SS, include_head=True, rec_groups=1):
    args = [("x", [R, s.width_before(0)], "f32", "runtime"), ("pos", [R], "i32", "runtime"), ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"), ("lens", [R], "i32", "runtime"), ("sslots", [R], "i32", "runtime")]
    HD = s.kda_heads * s.kda_dim
    for l in range(s.layers):
        if s.kda[l]:
            assert s.kda_heads % rec_groups == 0, f"kda_heads {s.kda_heads} not divisible by rec_groups {rec_groups}"
            args += [(f"l{l}_conv", [SS, s.conv_kernel - 1, 3 * HD], "f32", "state")]
            if rec_groups == 1:
                args += [(f"l{l}_rec", [SS, s.kda_heads, s.kda_dim, s.kda_dim], "f32", "state")]
            else:
                hg = s.kda_heads // rec_groups
                args += [(f"l{l}_rec_{gi}", [SS, hg, s.kda_dim, s.kda_dim], "f32", "state")
                         for gi in range(rec_groups)]
        else:
            args += [(f"l{l}_latpool", [S, 1, s.kv_lora + s.qk_rope], "f16", "state")]
    for l in range(s.layers):
        args += [(f"l{l}_{n}", sh, dt, "weight") for n, sh, dt in layer_weights(s, l)]
    if include_head:
        fin = []
        if s.res_block is not None:
            fin += [("out_res_proj", [s.hidden], "f32"), ("out_res_norm", [s.hidden], "f32")]
        fin += [("norm", [s.hidden], "f32"), ("head", [s.vocab, s.hidden], "f16")]
        args += [(n, sh, dt, "weight") for n, sh, dt in fin]
    return args


class Step(torch.nn.Module):
    def __init__(self, s, R, P, S, SS, f16=True, include_head=True, rec_groups=1):
        super().__init__()
        self.s, self.R, self.f16, self.include_head, self.rec_groups = s, R, f16, include_head, rec_groups
        self.names = [a[0] for a in arg_specs(s, R, P, S, SS, include_head=include_head, rec_groups=rec_groups)]

    def r16(self, x):
        return x.half().float() if self.f16 else x

    def lin(self, x, w):
        return linear(x, w, f16=self.f16)

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + torch.exp(-x))

    def rms(self, x, w, eps):
        ms = (x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1])
        y = x * torch.rsqrt(ms + eps)
        return y * w if w is not None else y

    def act(self, g, u):
        s = self.s
        if s.act != "situ":
            return g * self.sigmoid(g) * u
        a = s.situ_beta * torch.tanh(g * (1.0 / s.situ_beta)) * self.sigmoid(g)
        if s.situ_linear_beta is not None:
            u = s.situ_linear_beta * torch.tanh(u * (1.0 / s.situ_linear_beta))
        return a * u

    def attn_res(self, prefix, blocks, proj, norm):
        vs = blocks + [prefix]
        sw = norm * proj
        logits = [(self.rms(v, None, self.s.eps) * sw).sum(-1, keepdim=True) for v in vs]       # [R, 1] each
        m = logits[0]
        for lg in logits[1:]:
            m = torch.maximum(m, lg)
        es = [torch.exp(lg - m) for lg in logits]
        z = es[0]
        for e in es[1:]:
            z = z + e
        out = (es[0] / z) * vs[0]
        for e, v in zip(es[1:], vs[1:]):
            out = out + (e / z) * v
        return out

    def kda(self, a, l, h):
        s, R = self.s, self.R
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        H, D = s.kda_heads, s.kda_dim
        HD = H * D
        qkv = torch.cat([self.lin(h, W("wq")), self.lin(h, W("wk")), self.lin(h, W("wv"))], dim=-1)    # [R, 3HD]
        g = self.lin(self.lin(h, W("f_a")), W("f_b")) + W("dt_bias")                                 # [R, HD]
        bb = self.sigmoid(self.lin(h, W("wb")))                                                      # [R, H]
        gate = self.lin(h, W("g_proj")) if s.full_rank_gate else self.lin(self.lin(h, W("g_a")), W("g_b"))
        conv_pool = a[f"l{l}_conv"]
        G = self.rec_groups
        rec_pools = [a[f"l{l}_rec"]] if G == 1 else [a[f"l{l}_rec_{gi}"] for gi in range(G)]
        hg = H // G
        outs = []
        for r in range(R):
            slot = a["sslots"][r:r + 1]
            cs = ops.state_read(conv_pool, slot)[0]                       # [K-1, 3HD]
            win = torch.cat([cs, qkv[r:r + 1]], dim=0)
            co = (win * W("conv_w")).sum(0)
            co = co * self.sigmoid(co)                                    # SiLU
            conv_pool = ops.state_write(conv_pool, slot, win[1:][None])
            q, k, v = co[:HD].reshape(H, D), co[HD:2 * HD].reshape(H, D), co[2 * HD:].reshape(H, D)
            A = torch.exp(W("A_log")).reshape(H, 1)
            gr = g[r].reshape(H, D)
            if s.gate_lower_bound is not None:
                lg = s.gate_lower_bound * self.sigmoid(A * gr)
            else:
                lg = -A * torch.log(1.0 + torch.exp(gr))
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (D ** -0.5)
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            dec = torch.exp(lg)
            o_parts = []
            for gi in range(G):
                s0, s1 = gi * hg, (gi + 1) * hg
                st = ops.state_read(rec_pools[gi], slot)[0]               # [hg, V, K] = S^T per head
                st = st * dec[s0:s1][:, None, :]                          # per-channel decay along the K lanes
                kv_mem = torch.matmul(self.r16(st), self.r16(k[s0:s1])[:, :, None])[..., 0]
                u = (v[s0:s1] - kv_mem) * bb[r, s0:s1][:, None]
                st = st + self.r16(u)[:, :, None] * self.r16(k[s0:s1])[:, None, :]
                oh = torch.matmul(self.r16(st), self.r16(q[s0:s1])[:, :, None])[..., 0]
                rec_pools[gi] = ops.state_write(rec_pools[gi], slot, st[None])
                o_parts.append(oh)
            o = torch.cat(o_parts, dim=0) if G > 1 else o_parts[0]
            o = self.rms(o, W("o_norm"), s.eps) * self.sigmoid(gate[r].reshape(H, D))
            outs.append(o.reshape(1, HD))
        return self.lin(torch.cat(outs, dim=0), W("wo")), conv_pool, rec_pools

    def mla(self, a, l, h):
        s, R = self.s, self.R
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        n, qd, L = s.heads, s.qk_nope + s.qk_rope, s.kv_lora + s.qk_rope
        if s.q_lora:
            q = self.lin(self.rms(self.lin(h, W("q_a")), W("q_a_norm"), 1e-6), W("q_b"))
        else:
            q = self.lin(h, W("q_proj"))
        q = q.reshape(R, n, qd)
        ckv = self.lin(h, W("kv_a"))
        c = self.rms(ckv[:, :s.kv_lora], W("kv_a_norm"), 1e-6)
        lat_row = torch.cat([c, ckv[:, s.kv_lora:]], dim=-1).reshape(R, 1, L)
        pool = ops.kv_write(a[f"l{l}_latpool"], lat_row, a["slots"])
        scale = (L / qd) ** 0.5                     # the composite scales by 1/sqrt(L); the model by 1/sqrt(q_dim)
        qa = torch.cat([torch.cat([self.lin(q[:, i, :s.qk_nope], W(f"wuk{i}")), q[:, i, s.qk_nope:]], dim=-1)[:, None]
                        for i in range(n)], dim=1) * scale                                          # [R, n, L]
        ctx = ops.paged_attention(qa, pool, pool, a["tables"], a["lens"])                          # [R, n, L]
        o = torch.cat([self.lin(ctx[:, i, :s.kv_lora], W(f"wuv{i}")) for i in range(n)], dim=-1)  # [R, n * v_dim]
        if s.mla_gate:
            o = o * self.sigmoid(self.lin(h, W("g_proj")))
        return self.lin(o, W("wo")), pool

    def mlp(self, a, l, x):
        s = self.s
        W = lambda n: a[f"l{l}_{n}"]   # noqa: E731
        if not is_moe(s, l):
            return self.lin(self.act(self.lin(x, W("wgate")), self.lin(x, W("wup"))), W("wdown"))
        scores = self.sigmoid(self.lin(x, W("router")))                                # [R, E]
        mask = ops.topk_mask(scores + W("e_bias"), s.topk)
        wts = scores * mask
        if s.topk > 1 and s.renormalize:
            wts = wts / (wts.sum(-1, keepdim=True) + 1e-20)
        wts = wts * s.scaling
        xr = self.lin(x, W("rdown")) if s.latent else x
        if s.act == "situ":
            act, p0, p1 = "situ", float(s.situ_beta), float(s.situ_linear_beta or 0.0)
        else:
            act, p0, p1 = "silu", 0.0, 0.0
        y = ops.moe_ffn(xr, wts, W("w13"), W("w2"), act=act, act_p0=p0, act_p1=p1,
                        pre_scale=False, round_f16=self.f16)
        if s.latent:
            if s.latent_norm:
                y = self.rms(y, W("rnorm"), s.eps)
            y = self.lin(y, W("rup"))
        if s.shared:
            y = y + self.lin(self.act(self.lin(x, W("s_gate")), self.lin(x, W("s_up"))), W("s_down"))
        return y

    def forward(self, *args):
        s = self.s
        a = dict(zip(self.names, args))
        h = s.hidden
        prefix, *blocks = [a["x"][:, i * h:(i + 1) * h] for i in range(1 + s.blocks_before(0))] if s.blocks_before(0) \
            else [a["x"]]
        states = []
        for l in range(s.layers):
            W = lambda n, l=l: a[f"l{l}_{n}"]   # noqa: E731
            if s.res_block is None:
                hh = self.rms(prefix, W("ln1"), s.eps)
            else:
                hh = prefix
                if blocks:
                    hh = self.attn_res(prefix, blocks, W("sa_res_proj"), W("sa_res_norm"))
                if (s.offset + l) % s.res_block == 0:
                    blocks = blocks + [prefix]
                    prefix = None
                hh = self.rms(hh, W("ln1"), s.eps)
            if s.kda[l]:
                m, c1, c2s = self.kda(a, l, hh)
                states += [c1] + c2s
            else:
                m, c1 = self.mla(a, l, hh)
                states += [c1]
            prefix = m if prefix is None else prefix + m
            hh = prefix if s.res_block is None else self.attn_res(prefix, blocks, W("mlp_res_proj"), W("mlp_res_norm"))
            prefix = prefix + self.mlp(a, l, self.rms(hh, W("ln2"), s.eps))
        if not self.include_head:
            return (torch.cat([prefix, *blocks], dim=1) if blocks else prefix, *states)
        hh = prefix if s.res_block is None else self.attn_res(prefix, blocks, a["out_res_proj"], a["out_res_norm"])
        hh = self.rms(hh, a["norm"], s.eps)
        return (self.lin(hh, a["head"]), *states)


def _layer_key_map(l):
    p = f"layers.{l}."
    a, moe = p + "self_attn.", p + "block_sparse_moe."
    m = {"ln1": p + "input_layernorm.weight", "ln2": p + "post_attention_layernorm.weight",
         "sa_res_proj": p + "self_attention_res_proj.weight", "sa_res_norm": p + "self_attention_res_norm.weight",
         "mlp_res_proj": p + "mlp_res_proj.weight", "mlp_res_norm": p + "mlp_res_norm.weight",
         "wq": a + "q_proj.weight", "wk": a + "k_proj.weight", "wv": a + "v_proj.weight", "f_a": a + "f_a_proj.weight",
         "f_b": a + "f_b_proj.weight", "dt_bias": a + "dt_bias", "A_log": a + "A_log", "wb": a + "b_proj.weight",
         "o_norm": a + "o_norm.weight", "wo": a + "o_proj.weight", "g_proj": a + "g_proj.weight",
         "g_a": a + "g_a_proj.weight", "g_b": a + "g_b_proj.weight", "q_a": a + "q_a_proj.weight",
         "q_a_norm": a + "q_a_layernorm.weight", "q_b": a + "q_b_proj.weight", "q_proj": a + "q_proj.weight",
         "kv_a": a + "kv_a_proj_with_mqa.weight", "kv_a_norm": a + "kv_a_layernorm.weight",
         "wgate": p + "mlp.gate_proj.weight", "wup": p + "mlp.up_proj.weight", "wdown": p + "mlp.down_proj.weight",
         "router": moe + "gate.weight", "e_bias": moe + "gate.e_score_correction_bias",
         "rdown": moe + "routed_expert_down_proj.weight", "rup": moe + "routed_expert_up_proj.weight",
         "rnorm": moe + "routed_expert_norm.weight", "s_gate": moe + "shared_experts.gate_proj.weight",
         "s_up": moe + "shared_experts.up_proj.weight", "s_down": moe + "shared_experts.down_proj.weight"}
    return a, moe, m


def weights_from(get, s, include_head=True):
    """{arg name: tensor} from the checkpoint's tensors (`get(name)`, names without the "model." prefix)."""
    out = {}
    H, D = s.kda_heads, s.kda_dim
    for l in range(s.layers):
        a, moe, m = _layer_key_map(l)
        for n, shape, dt in layer_weights(s, l):
            if n == "conv_w":
                cw = torch.cat([get(a + f"{x}_conv1d.weight").float() for x in "qkv"], dim=0)   # [3HD, 1, K]
                t = cw.reshape(3 * H * D, -1).t().contiguous()
            elif n.startswith("wuk") or n.startswith("wuv"):
                i = int(n[3:])
                kvb = get(a + "kv_b_proj.weight").float().reshape(s.heads, s.qk_nope + s.v_dim, s.kv_lora)
                t = kvb[i, :s.qk_nope].t().contiguous() if n.startswith("wuk") else kvb[i, s.qk_nope:].contiguous()
            elif n == "w13":
                t = torch.stack([torch.cat([get(f"{moe}experts.{e}.w1.weight").float(),
                                            get(f"{moe}experts.{e}.w3.weight").float()], dim=0)
                                 for e in range(s.experts)], dim=0)
            elif n == "w2":
                t = torch.stack([get(f"{moe}experts.{e}.w2.weight").float()
                                 for e in range(s.experts)], dim=0)
            else:
                t = get(m[n]).float().reshape(shape)
            out[f"l{l}_{n}"] = t.half() if dt == "f16" else t
    if include_head:
        if s.res_block is not None:
            out["out_res_proj"] = get("output_attn_res_proj.weight").float().reshape(-1)
            out["out_res_norm"] = get("output_attn_res_norm.weight").float()
        out["norm"] = get("norm.weight").float()
        out["head"] = (get("embed_tokens.weight") if s.tie else get("lm_head.weight")).half()
    return out


_FP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _dequant_mxfp4(packed, scale, block=32):
    """Dequantize MXFP4 weight_packed [..., K // 2] U8 + weight_scale [..., K // 32] e8m0 U8 -> fp32."""
    u = packed.view(torch.uint8)
    lut = torch.tensor(_FP4_LUT, dtype=torch.float32, device=u.device)
    vals = torch.stack([lut[(u & 0x0F).long()], lut[((u >> 4) & 0x0F).long()]], dim=-1).flatten(-2)
    if scale.dtype == torch.uint8:
        su = scale.to(torch.int32)
        sf = torch.where(su == 255, torch.tensor(float("nan"), dtype=torch.float32, device=u.device),
                         torch.exp2((su - 127).float()))
    else:
        sf = scale.float()
    slices = tuple(slice(0, d) for d in vals.shape)
    return vals * sf.repeat_interleave(block, dim=-1)[slices]


def _open_safetensors(model_dir):
    """Return (get_raw(key) -> Tensor, set_of_keys) for a sharded or single-file safetensors dir."""
    from safetensors import safe_open
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        wmap = json.load(open(idx_path))["weight_map"]
        handles = {}

        def get_raw(k):
            fn = wmap[k]
            if fn not in handles:
                handles[fn] = safe_open(os.path.join(model_dir, fn), framework="pt")
            return handles[fn].get_tensor(k)
        return get_raw, set(wmap.keys())
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no safetensors files in {model_dir}")
    where = {}
    for fn in files:
        h = safe_open(fn, framework="pt")
        for k in h.keys():
            where[k] = h
    return (lambda k: where[k].get_tensor(k)), set(where.keys())


def _to_np(t, dt, dtype):
    if dt == "f16":
        arr = t.half().numpy() if dtype == np.float16 else t.float().numpy().astype(dtype)
    else:
        arr = t.float().numpy()
    return np.ascontiguousarray(arr)


def weights_from_checkpoint(model_dir, s, layer_ids=None, dtype=np.float16, include_head=True):
    """Load Kimi-K3 weights from safetensors (uncompressed or MXFP4 packed experts) as numpy arrays.

    Remaps selected `layer_ids` (default `list(range(s.layers))`) to `l0_...`, `l1_...`.
    """
    if layer_ids is None:
        layer_ids = list(range(s.layers))
    if len(layer_ids) != s.layers:
        raise ValueError(f"len(layer_ids)={len(layer_ids)} != s.layers={s.layers}")
    get_raw, keys = _open_safetensors(model_dir)
    prefix = ("model.language_model." if any(k.startswith("model.language_model.") for k in keys)
              else "language_model.model." if any(k.startswith("language_model.model.") for k in keys)
              else "model." if any(k.startswith("model.") for k in keys) else "")

    read = set()

    def resolve(rel_name):
        cands = [prefix + rel_name] if prefix else []
        if prefix == "language_model.model.":
            cands.append("language_model." + rel_name)
        cands.append(rel_name)
        for cand in cands:
            if cand in keys:
                return ("raw", cand)
            if cand.endswith(".weight"):
                base = cand[:-len(".weight")]
                if base + ".weight_packed" in keys and base + ".weight_scale" in keys:
                    return ("mxfp4", base + ".weight")
            elif cand + "_packed" in keys and cand + "_scale" in keys:
                return ("mxfp4", cand)
        return None

    def get(rel_name):
        r = resolve(rel_name)
        if r is None:
            raise KeyError(f"missing checkpoint tensor for {rel_name!r} (prefix={prefix!r})")
        kind, base = r
        read.update([base] if kind == "raw" else [base + "_packed", base + "_scale"])
        if kind == "raw":
            return plain(base, get_raw(base))
        return _dequant_mxfp4(get_raw(base + "_packed"), get_raw(base + "_scale"))

    out = {}
    H, D = s.kda_heads, s.kda_dim
    for l, src_l in enumerate(layer_ids):
        a, moe, m = _layer_key_map(src_l)
        kvb = None
        for n, shape, dt in layer_weights(s, l):
            if n == "conv_w":
                cw = torch.cat([get(a + f"{x}_conv1d.weight") for x in "qkv"], dim=0)
                t = shaped(cw, [3 * H * D, s.conv_kernel], a + "conv1d").t().contiguous()
            elif n.startswith("wuk") or n.startswith("wuv"):
                if kvb is None:
                    kvb = shaped(get(a + "kv_b_proj.weight"), [s.heads * (s.qk_nope + s.v_dim), s.kv_lora],
                                 a + "kv_b_proj").reshape(s.heads, -1, s.kv_lora)
                i = int(n[3:])
                t = kvb[i, :s.qk_nope].t().contiguous() if n.startswith("wuk") else kvb[i, s.qk_nope:].contiguous()
            elif n == "w13":
                if resolve(f"{moe}experts.0.w1.weight") is not None:
                    t = torch.stack([torch.cat([get(f"{moe}experts.{e}.w1.weight"),
                                                get(f"{moe}experts.{e}.w3.weight")], dim=0)
                                     for e in range(s.experts)], dim=0)
                elif resolve(f"{moe}experts.gate_up_proj") is not None:
                    t = first_experts(get(f"{moe}experts.gate_up_proj"), s, moe + "experts")
                else:
                    t = first_experts(get(f"{moe}experts.w13_weight"), s, moe + "experts")
            elif n == "w2":
                if resolve(f"{moe}experts.0.w2.weight") is not None:
                    t = torch.stack([get(f"{moe}experts.{e}.w2.weight") for e in range(s.experts)], dim=0)
                elif resolve(f"{moe}experts.down_proj") is not None:
                    t = first_experts(get(f"{moe}experts.down_proj"), s, moe + "experts")
                else:
                    t = first_experts(get(f"{moe}experts.w2_weight"), s, moe + "experts")
            elif n in ("router", "e_bias"):
                t = shaped(first_experts(get(m[n]), s, m[n]), shape, m[n])
            else:
                t = shaped(get(m[n]), shape, m[n])
            out[f"l{l}_{n}"] = _to_np(t, dt, dtype)
    modules = []
    if include_head:
        modules = ["norm", "lm_head", "output_attn_res_proj", "output_attn_res_norm"]
        if s.res_block is not None:
            out["out_res_proj"] = _to_np(get("output_attn_res_proj.weight").reshape(-1), "f32", dtype)
            out["out_res_norm"] = _to_np(get("output_attn_res_norm.weight"), "f32", dtype)
        out["norm"] = _to_np(get("norm.weight"), "f32", dtype)
        out["head"] = _to_np(tied_head(get, resolve, s.tie, "lm_head.weight", "embed_tokens.weight"), "f16", dtype)
    refuse_unread(keys, read, {prefix, "", "language_model."}, layer_ids, s, modules)
    return fitting(out, {name: shape for name, shape, *_ in arg_specs(s, 1, 1, 8, 1)})
