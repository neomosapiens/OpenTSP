"""OpenTSP serving ops written as torch custom ops for model step functions.

Each op has a PyTorch reference implementation (eager runs and checks), a fake implementation (torch.export), and a
StableHLO decomposition in tspc.fx (where it becomes a `stablehlo.composite` the lowering pattern-matches). The
semantics are those of tspc v2's L0 composites (opentsp_models/decoder_module.py `_decompositions`):

  kv_write(pool[S, Hkv, D] f16, rows[R, Hkv, D] f32, slots[R] i32) -> pool'      rows rounded to f16, at slots
  paged_attention(q[R, H, D] f32, kpool, vpool, tables[R, P] i32, lens[R] i32) -> [R, H, D] f32
      row r attends to the first lens[r] context positions of its page table (context index c is pool slot
      tables[r, c // 16] * 16 + c % 16); head h reads KV head h // (H / Hkv); scores scaled by D^-1/2, f32 softmax
  rope(x[R, n, D] f32, cos[R, n, D], sin[R, n, D]) -> x * cos + swap_halves(x) * sin  (host-given trigonometry; the
      sign of the rotation folded into sin: rotate-half RoPE)
  rope_partial(x, cos, sin, rd): the same on the first rd features of each head (partial RoPE); the host gives cos = 1,
      sin = 0 beyond rd, so the rest passes through
  state_read(pool[S, *shape] f32, slot[1] i32) -> [1, *shape]               fixed-size per-sequence state (a slot pool)
  state_write(pool[S, *shape], slot[1] i32, x[1, *shape]) -> pool'
"""
import torch

PAGE = 16
SERVING_OPS = set()


def serving_op(name):
    """Register canonical and v0.x compatibility operators with one implementation."""
    def register(fn):
        canonical = torch.library.custom_op(f"opentsp::{name}", fn, mutates_args=())
        legacy = torch.library.custom_op(f"porbeagle::{name}", fn, mutates_args=())
        SERVING_OPS.update(f"{namespace}.{name}.default" for namespace in ("opentsp", "porbeagle"))
        register_canonical_fake = canonical.register_fake

        def register_fake(fake):
            register_canonical_fake(fake)
            legacy.register_fake(fake)
            return fake

        canonical.register_fake = register_fake
        return canonical
    return register


def _check_quantized_signature(op_name, x, weight, scales, group_size, activation_scale=None):
    if (type(group_size) is not int or group_size <= 0
            or x.dtype != torch.float32 or x.ndim < 1
            or weight.dtype != torch.int8 or weight.ndim != 2
            or scales.dtype != torch.float32
            or x.shape[-1] != weight.shape[1]
            or tuple(scales.shape) != ((weight.shape[1] + group_size - 1) // group_size, weight.shape[0])):
        raise ValueError(f'invalid {op_name} signature')
    if any(isinstance(d, int) and d <= 0 for d in (*x.shape, *weight.shape, *scales.shape)):
        raise ValueError(f'{op_name} requires positive tensor dimensions')
    if activation_scale is not None:
        if activation_scale.dtype != torch.float32 or tuple(activation_scale.shape) != (2,):
            raise ValueError(f'invalid {op_name} signature')


def _check_quantized_values(op_name, x, scales, activation_scale=None):
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError(f'{op_name} requires finite activations')
    if not bool(torch.isfinite(scales).all().item()):
        raise ValueError(f'{op_name} requires finite weight scales')
    if activation_scale is not None:
        scale, reciprocal = activation_scale[0], activation_scale[1]
        if not bool(torch.isfinite(activation_scale).all().item()):
            raise ValueError(f'{op_name} requires finite activation scale and reciprocal')
        if not bool((scale > 0).item()):
            raise ValueError(f'{op_name} requires positive activation scale')
        expected_rec = torch.tensor(1.0, dtype=torch.float32, device=scale.device) / scale
        if not bool(torch.isfinite(expected_rec).item()) or not bool((reciprocal == expected_rec).item()):
            raise ValueError(
                f'{op_name} activation reciprocal must be finite and match exact f32 reciprocal of scale'
            )


@serving_op("quantized_linear")
def quantized_linear(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
                     activation_scale: torch.Tensor, group_size: int) -> torch.Tensor:
    """Static symmetric A8 times signed resident I8, with grouped W4 scales.

    Offline preparation expands packed W4 values exactly to I8. Scales are
    [ceil(K/group_size), N]; activation_scale is [scale, f32_reciprocal].
    All floating work and group additions use f32.
    Inputs and positive scales must be finite. A8 rounds ties to even after
    multiplication by the f32 reciprocal, and clips to [-127, 127].
    """
    _check_quantized_signature('quantized_linear', x, weight, scales, group_size, activation_scale)
    _check_quantized_values('quantized_linear', x, scales, activation_scale)
    # The immutable pair contains (scale, exact f32 reciprocal), prepared
    # offline. This avoids approximate reciprocal instructions changing ties.
    scale, reciprocal = activation_scale[0], activation_scale[1]
    q = torch.clamp(torch.round(x * reciprocal), -127, 127).to(torch.int32)
    result = x.new_zeros((*x.shape[:-1], weight.shape[0]))
    for g, start in enumerate(range(0, weight.shape[1], group_size)):
        dot = q[..., start:start+group_size] @ weight[:, start:start+group_size].to(torch.int32).T
        result = result + (dot.float() * scales[g]) * scale
    return result


@quantized_linear.register_fake
def _(x, weight, scales, activation_scale, group_size):
    _check_quantized_signature('quantized_linear', x, weight, scales, group_size, activation_scale)
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@serving_op("quantized_linear_dynamic")
def quantized_linear_dynamic(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
                             group_size: int) -> torch.Tensor:
    """Version-2 quantization policy: native per-row A8, grouped integer dot."""
    _check_quantized_signature('quantized_linear_dynamic', x, weight, scales, group_size)
    _check_quantized_values('quantized_linear_dynamic', x, scales)
    maximum = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(maximum*float(torch.tensor(1/127, dtype=torch.float32)), min=2.**-120)
    root = torch.rsqrt(scale.double()).float()
    reciprocal = root*root
    q = torch.clamp(torch.round(x*reciprocal), -127, 127).to(torch.int32)
    result = x.new_zeros((*x.shape[:-1], weight.shape[0]))
    for g, start in enumerate(range(0, weight.shape[1], group_size)):
        dot = q[..., start:start+group_size] @ weight[:, start:start+group_size].to(torch.int32).T
        result = result + (dot.float()*scales[g])*scale
    return result


@quantized_linear_dynamic.register_fake
def _(x, weight, scales, group_size):
    _check_quantized_signature('quantized_linear_dynamic', x, weight, scales, group_size)
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@serving_op("quantized_linear_groupwise")
def quantized_linear_groupwise(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
                              group_size: int) -> torch.Tensor:
    """Version 3: independent A8 scale for each input row and weight group."""
    _check_quantized_signature('quantized_linear_groupwise', x, weight, scales, group_size)
    _check_quantized_values('quantized_linear_groupwise', x, scales)
    result = x.new_zeros((*x.shape[:-1], weight.shape[0]))
    for index, start in enumerate(range(0, weight.shape[1], group_size)):
        part = x[..., start:start+group_size]
        maximum = part.abs().amax(dim=-1, keepdim=True)
        scale = torch.clamp(maximum*float(torch.tensor(1/127, dtype=torch.float32)), min=2.**-120)
        root = torch.rsqrt(scale.double()).float()
        q = torch.clamp(torch.round(part*(root*root)), -127, 127).to(torch.int32)
        dot = q @ weight[:, start:start+group_size].to(torch.int32).T
        result = result+(dot.float()*scales[index])*scale
    return result


@quantized_linear_groupwise.register_fake
def _(x, weight, scales, group_size):
    _check_quantized_signature('quantized_linear_groupwise', x, weight, scales, group_size)
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@serving_op("read_rows")
def read_rows(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Immutable rank-two row lookup, including Python/ONNX negative indices."""
    return table[indices.long()].clone()


@read_rows.register_fake
def _(table, indices):
    return table.new_empty((*indices.shape, table.shape[1]))


@serving_op("kv_write")
def kv_write(pool: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    out = pool.clone()
    out[slots.long()] = rows.to(pool.dtype)
    return out


@kv_write.register_fake
def _(pool, rows, slots):
    return torch.empty_like(pool)


@serving_op("paged_attention")
def paged_attention(q: torch.Tensor, kpool: torch.Tensor, vpool: torch.Tensor, tables: torch.Tensor,
                    lens: torch.Tensor, page: int = PAGE) -> torch.Tensor:
    R, H, D = q.shape
    Hkv = kpool.shape[1]
    G, P = H // Hkv, tables.shape[1]
    idx = (tables.long()[:, :, None] * page + torch.arange(page)[None, None]).reshape(R, P * page)
    K, V = kpool[idx].float(), vpool[idx].float()                      # [R, C, Hkv, D]
    q4 = q.reshape(R, Hkv, G, D)
    sc = torch.einsum("rkgd,rckd->rkgc", q4, K) * D ** -0.5
    live = torch.arange(P * page)[None, None, None] < lens.long()[:, None, None, None]
    sc = torch.where(live, sc, torch.tensor(float("-inf")))
    p = torch.softmax(sc, dim=-1)
    V = torch.where(live[:, 0, 0, :, None, None], V, 0.0)
    return torch.einsum("rkgc,rckd->rkgd", p, V).reshape(R, H, D)


@paged_attention.register_fake
def _(q, kpool, vpool, tables, lens, page=PAGE):
    return torch.empty_like(q)


@serving_op("rope")
def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    D = x.shape[-1]
    sw = torch.cat([x[..., D // 2:], x[..., :D // 2]], dim=-1)
    return x * cos + sw * sin


@rope.register_fake
def _(x, cos, sin):
    return torch.empty_like(x)


@serving_op("rope_partial")
def rope_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rd: int) -> torch.Tensor:
    sw = torch.cat([x[..., rd // 2:rd], x[..., :rd // 2], x[..., rd:]], dim=-1)
    return x * cos + sw * sin


@rope_partial.register_fake
def _(x, cos, sin, rd):
    return torch.empty_like(x)


@serving_op("state_read")
def state_read(pool: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
    return pool[slot.long()].clone()


@state_read.register_fake
def _(pool, slot):
    return pool.new_empty((slot.shape[0], *pool.shape[1:]))


@serving_op("state_write")
def state_write(pool: torch.Tensor, slot: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = pool.clone()
    out[slot.long()] = x.to(pool.dtype)
    return out


@state_write.register_fake
def _(pool, slot, x):
    return torch.empty_like(pool)


@serving_op("paged_attention_masked")
def paged_attention_masked(q: torch.Tensor, kpool: torch.Tensor, vpool: torch.Tensor, tables: torch.Tensor,
                           lens: torch.Tensor, extra: torch.Tensor, page: int = PAGE) -> torch.Tensor:
    """paged_attention with an additive mask over the pool's slots (extra[R, S], computed on the chip)."""
    R, H, D = q.shape
    Hkv = kpool.shape[1]
    G, P = H // Hkv, tables.shape[1]
    idx = (tables.long()[:, :, None] * page + torch.arange(page)[None, None]).reshape(R, P * page)
    K, V = kpool[idx].float(), vpool[idx].float()
    sc = torch.einsum("rkgd,rckd->rkgc", q.reshape(R, Hkv, G, D), K) * D ** -0.5
    additive = torch.gather(extra, 1, idx)[:, None, None, :]
    sc = sc + additive
    live = torch.arange(P * page)[None, None, None] < lens.long()[:, None, None, None]
    sc = torch.where(live, sc, torch.tensor(float("-inf")))
    live = live & (additive != -float("inf"))
    sc = torch.where(live, sc, torch.tensor(float("-inf")))
    V = torch.where(live[:, 0, 0, :, None, None], V, 0.0)
    return torch.einsum("rkgc,rckd->rkgd", torch.softmax(sc, dim=-1), V).reshape(R, H, D)


@paged_attention_masked.register_fake
def _(q, kpool, vpool, tables, lens, extra, page=PAGE):
    return torch.empty_like(q)


@serving_op("topk_mask")
def topk_mask(x: torch.Tensor, k: int) -> torch.Tensor:
    """[R, E] f32 -> [R, E] f32: 1 on the k largest of each row (ties to the lower index), 0 elsewhere."""
    idx = torch.argsort(-x, dim=-1, stable=True)[:, :k]
    return torch.zeros_like(x).scatter_(1, idx, 1.0)


@topk_mask.register_fake
def _(x, k):
    return torch.empty_like(x)


@serving_op("vocab_argmax")
def vocab_argmax(x: torch.Tensor) -> torch.Tensor:
    """[R, V] f32 -> [R, 2] f32: per-row (max_val, lowest_argmax_idx.float())."""
    vals = x.amax(dim=-1, keepdim=True)
    V = x.shape[-1]
    tie = torch.where(x == vals, torch.arange(V, 0, -1, device=x.device, dtype=torch.int64), 0)
    idx = tie.argmax(dim=-1).to(torch.float32)
    return torch.cat([vals, idx[:, None]], dim=-1)


@vocab_argmax.register_fake
def _(x):
    return x.new_empty((x.shape[0], 2), dtype=torch.float32)


@serving_op("moe_ffn")
def moe_ffn(x: torch.Tensor, weights: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor,
            act: str = "silu", act_p0: float = 0.0, act_p1: float = 0.0,
            pre_scale: bool = False, round_f16: bool = True) -> torch.Tensor:
    is_fp8 = w13.dtype == torch.float8_e4m3fn

    def r16(t):
        if not round_f16:
            return t.float()
        return t.to(torch.float8_e4m3fn).float() if is_fp8 else t.half().float()

    I = w2.shape[2]
    xr = r16(x)
    w1 = w13[:, :I, :].float()
    w3 = w13[:, I:, :].float()
    w2f = w2.float()
    gate = torch.einsum("rh,eih->rei", xr, w1)
    up = torch.einsum("rh,eih->rei", xr, w3)
    if act == "silu":
        if act_p0 > 0:
            up = torch.clamp(up, min=-act_p0, max=act_p0)
            gate = torch.clamp(gate, max=act_p0)
        h = gate * (1.0 / (1.0 + torch.exp(-gate))) * up
    elif act == "situ":
        a = act_p0 * torch.tanh(gate * (1.0 / act_p0)) * (1.0 / (1.0 + torch.exp(-gate)))
        if act_p1 > 0:
            up = act_p1 * torch.tanh(up * (1.0 / act_p1))
        h = a * up
    else:
        raise ValueError(f"unsupported moe_ffn act {act!r}")
    if pre_scale:
        h = h * weights[:, :, None]
        ye = torch.einsum("rei,eoi->reo", r16(h), w2f)
        return ye.sum(dim=1)
    ye = torch.einsum("rei,eoi->reo", r16(h), w2f)
    return (ye * weights[:, :, None]).sum(dim=1)


@moe_ffn.register_fake
def _(x, weights, w13, w2, act="silu", act_p0=0.0, act_p1=0.0, pre_scale=False, round_f16=True):
    return x.new_empty((x.shape[0], w2.shape[1]), dtype=torch.float32)


@serving_op("rope_interleaved")
def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rd: int) -> torch.Tensor:
    D = x.shape[-1]
    tail = x[..., -rd:]
    tail_sw = tail.reshape(*tail.shape[:-1], rd // 2, 2).flip(-1).reshape(tail.shape)
    sw = torch.cat([x[..., :-rd], tail_sw], dim=-1) if rd < D else tail_sw
    return x * cos + sw * sin


@rope_interleaved.register_fake
def _(x, cos, sin, rd):
    return torch.empty_like(x)


def _attn_pool_sink_impl(q: torch.Tensor, kpool: torch.Tensor, vpool: torch.Tensor,
                         mask: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    R, H, D = q.shape
    Hkv = kpool.shape[1]
    G = H // Hkv
    K, V = kpool.float(), vpool.float()
    sc = torch.einsum("rkgd,skd->rkgs", q.reshape(R, Hkv, G, D).float(), K) * (D ** -0.5)
    live = mask != -float("inf")
    sc = torch.where(live[:, None, None, :], sc + mask[:, None, None, :].float(), -float("inf"))
    sk = sink.float().reshape(1, Hkv, G, 1)
    mx = torch.maximum(sc.amax(-1, keepdim=True), sk).clamp_min(-1e30)
    p = torch.exp(sc - mx)
    den = p.sum(-1, keepdim=True) + torch.exp(sk - mx)
    V = torch.where(live[:, :, None, None], V[None], 0.0)
    return torch.einsum("rkgs,rskd->rkgd", p / den, V).reshape(R, H, D)


@serving_op("attn_pool_sink")
def attn_pool_sink(q: torch.Tensor, kpool: torch.Tensor, vpool: torch.Tensor,
                   mask: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    return _attn_pool_sink_impl(q, kpool, vpool, mask, sink)


@attn_pool_sink.register_fake
def _(q, kpool, vpool, mask, sink):
    return torch.empty_like(q)


@serving_op("dual_attn_pool_sink")
def dual_attn_pool_sink(q: torch.Tensor, wpool: torch.Tensor, wmask: torch.Tensor,
                        cpool: torch.Tensor, cmask: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    kp = torch.cat([wpool, cpool], dim=0)
    mask = torch.cat([wmask, cmask], dim=-1)
    return _attn_pool_sink_impl(q, kp, kp, mask, sink)


@dual_attn_pool_sink.register_fake
def _(q, wpool, wmask, cpool, cmask, sink):
    return torch.empty_like(q)
