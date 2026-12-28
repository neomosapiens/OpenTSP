"""Model definitions (not compiler code): the step function of a decoder-only transformer of the GPT-2 and
Llama/Qwen families, in PyTorch against opentsp.ops, for tspc's general front end (tspc.fx).

The arguments are those of tspc v2's decoder module (opentsp_models.decoder_module), so the residents, the runtime and the
harnesses are shared:

  step(x[R, h], [rope_cos_q, rope_sin_q, rope_cos_k, rope_sin_k], pos, slots, tables, lens,
       l0_kpool, l0_vpool, ..., <l<i>_ weights>, lnf_g[, lnf_b], head) -> (logits[R, V], l0_kpool', l0_vpool', ...)

Numerics as v2's L0: matrix operands rounded to f16, products and sums in f32; norms, softmax and activations in f32.
"""
import torch

from tspc import ops
from opentsp_models.decoder_module import layer_weight_args
from opentsp_models.matrix import linear, rows


def arg_specs(s, R, P, S, *, input_mode="hidden_states", context_bound=None,
              position_mode=None, include_head=True):
    """(name, shape, dtype, role) of the step's arguments, in order (v2's decoder module)."""
    if input_mode not in ("hidden_states", "token_ids"):
        raise ValueError("dense input_mode must be hidden_states or token_ids")
    position_mode = position_mode or ("device" if input_mode == "token_ids" else "host")
    if position_mode not in ("host", "device"):
        raise ValueError("position_mode must be host or device")
    if input_mode == "token_ids" and position_mode != "device":
        raise ValueError("device token input requires device positions")

    H, Hkv, D, h, L, V = s.heads, s.kv_heads, s.head_dim, s.hidden, s.layers, s.vocab
    args = [("token_ids", [R], "i32", "runtime")] if input_mode == "token_ids" else [("x", [R, h], "f32", "runtime")]
    if s.positions == "rope" and position_mode == "host":
        args += [("rope_cos_q", [R, H, D], "f32", "runtime"), ("rope_sin_q", [R, H, D], "f32", "runtime"),
                 ("rope_cos_k", [R, Hkv, D], "f32", "runtime"), ("rope_sin_k", [R, Hkv, D], "f32", "runtime")]
    args += [("pos", [R], "i32", "runtime"), ("slots", [R], "i32", "runtime"), ("tables", [R, P], "i32", "runtime"),
             ("lens", [R], "i32", "runtime")]
    for l in range(L):
        args += [(f"l{l}_kpool", [S, Hkv, D], "f16", "state"), (f"l{l}_vpool", [S, Hkv, D], "f16", "state")]
    for l in range(L):
        args += [(f"l{l}_{n}", sh, dt, "weight") for n, sh, dt in layer_weight_args(s)]
    if include_head:
        args += [("lnf_g", [h], "f32", "weight")]
        if s.norm == "layernorm":
            args.append(("lnf_b", [h], "f32", "weight"))
        args.append(("wte" if s.tied_head else "lm_head", [V, h], "f16", "weight"))
    elif input_mode == "token_ids" and s.tied_head:
        args.append(("wte", [V, h], "f16", "weight"))
    if input_mode == "token_ids" and not s.tied_head:
        args.append(("embedding", [V, h], "f16", "weight"))
    if position_mode == "device":
        ctx = s.max_positions if context_bound is None else context_bound
        if type(ctx) is not int or ctx < 1:
            raise ValueError("device positions require a positive static context_bound")
        if input_mode == "token_ids" and s.positions == "learned":
            args.append(("wpe", [ctx, h], "f16", "weight"))
        elif s.positions == "rope" and L:
            args += [("rope_cos_table", [ctx, D], "f32", "weight"),
                     ("rope_sin_table", [ctx, D], "f32", "weight")]
    return args


def norm(s, x, g, beta=None):
    h = x.shape[-1]
    d = x - x.sum(-1, keepdim=True) * (1.0 / h) if s.norm == "layernorm" else x
    var = (d * d).sum(-1, keepdim=True) * (1.0 / h)
    y = d * torch.rsqrt(var + s.norm_eps) * g
    return y + beta if beta is not None else y


def head_norm(s, x, g):
    ms = (x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1])
    return x * torch.rsqrt(ms + s.norm_eps) * g


def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))


def silu(x):
    return x / (1.0 + torch.exp(-x))


class Step(torch.nn.Module):
    def __init__(self, s, R, P, S, *, input_mode="hidden_states", context_bound=None,
                 position_mode=None, include_head=True, vocab_argmax=False):
        super().__init__()
        self.s, self.R, self.P, self.S = s, R, P, S
        self.input_mode = input_mode
        self.position_mode = position_mode or ("device" if input_mode == "token_ids" else "host")
        self.include_head = include_head
        self.vocab_argmax = vocab_argmax
        self.specs = arg_specs(
            s, R, P, S,
            input_mode=input_mode,
            context_bound=context_bound,
            position_mode=position_mode,
            include_head=include_head,
        )
        self.names = [a[0] for a in self.specs]
        self.tables = frozenset(("wte" if s.tied_head else "embedding", "wpe")) if input_mode == "token_ids" else frozenset()

    def forward(self, *args):
        s, R = self.s, self.R
        a = dict(zip(self.names, args))
        H, Hkv, D, qd, kd = s.heads, s.kv_heads, s.head_dim, s.q_dim, s.kv_dim
        if self.input_mode == "token_ids":
            emb_name = "wte" if s.tied_head else "embedding"
            x = rows(a[emb_name], a["token_ids"])
            if s.positions == "learned":
                x = x + rows(a["wpe"], a["pos"])
        else:
            x = a["x"]
        if s.positions == "rope" and self.position_mode == "device" and s.layers:
            cos = ops.read_rows(a["rope_cos_table"], a["pos"])
            sin = ops.read_rows(a["rope_sin_table"], a["pos"])
            rope_cos_q = cos[:, None, :].expand(R, H, D)
            rope_sin_q = sin[:, None, :].expand(R, H, D)
            rope_cos_k = cos[:, None, :].expand(R, Hkv, D)
            rope_sin_k = sin[:, None, :].expand(R, Hkv, D)
        else:
            rope_cos_q = a.get("rope_cos_q")
            rope_sin_q = a.get("rope_sin_q")
            rope_cos_k = a.get("rope_cos_k")
            rope_sin_k = a.get("rope_sin_k")

        pools = []
        for l in range(s.layers):
            W = lambda n, l=l: a.get(f"l{l}_{n}")   # noqa: E731
            xn = norm(s, x, W("ln1_g"), W("ln1_b"))
            wqkv, bqkv = W("wqkv"), W("bqkv")

            def proj(lo, hi):
                return linear(xn, wqkv[lo:hi], bqkv[lo:hi] if bqkv is not None else None)
            q = proj(0, qd).reshape(R, H, D)
            k = proj(qd, qd + kd).reshape(R, Hkv, D)
            v = proj(qd + kd, qd + 2 * kd).reshape(R, Hkv, D)
            if s.qk_norm:
                q, k = head_norm(s, q, W("q_norm")), head_norm(s, k, W("k_norm"))
            if s.positions == "rope":
                q = ops.rope(q, rope_cos_q, rope_sin_q)
                k = ops.rope(k, rope_cos_k, rope_sin_k)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            x = x + linear(ctx.reshape(R, qd), W("wo"), W("bo"))
            xn = norm(s, x, W("ln2_g"), W("ln2_b"))
            if s.mlp == "swiglu":
                hdn = silu(linear(xn, W("wgate"))) * linear(xn, W("wup"))
            else:
                hdn = gelu_tanh(linear(xn, W("wup"), W("bup")))
            x = x + linear(hdn, W("wdown"), W("bdown"))
            pools += [kl, vl]
        if not self.include_head:
            return (x, *pools)
        x = norm(s, x, a["lnf_g"], a.get("lnf_b"))
        logits = linear(x, a["wte"] if s.tied_head else a["lm_head"])
        out = ops.vocab_argmax(logits) if self.vocab_argmax else logits
        return (out, *pools)
