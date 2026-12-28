"""L0 of a dense decoder: ModelSpec -> StableHLO, one module per step shape class.

The step function computes R token rows of a decoder-only transformer over a paged KV pool:

    @main(tokens[R] i32, pos[R] i32, slots[R] i32, tables[R, P] i32, lens[R] i32,
          kpool[L, S, Hkv, D] f16, vpool[L, S, Hkv, D] f16, <weights>)
        -> (logits[R, V] f32, kpool', vpool')

Row r is the token tokens[r] at position pos[r]; its K and V rows are written to pool slot slots[r];
it attends to the first lens[r] slots of its page table (slot of context index c = tables[r, c // 16]
* 16 + c % 16). Every per-step value is an argument, so the module is valid for every step of its
shape class (R rows, P pages).

Serving ops are `stablehlo.composite`s with plain-StableHLO decompositions (replaceable without
changing semantics, by the StableHLO spec): `opentsp.kv_write`, `opentsp.paged_attention`.
The rest is plain StableHLO, chosen by the ModelSpec's op kinds (norm, positions, mlp), never by
model name.

Numerics of the reference (L0): matrix operands are rounded to f16 (weights are f16; activations
are converted), products and sums in f32. The TSP's exact f16 dot product rounded once to f32 is an
L1 property; L0 -> L1 is checked within the declared tolerance.

Weights are arguments too (resident on the device; bound once at load). Per-layer tensors are
stacked on a leading layer dimension: `weight_args(spec)` lists names and types in order.
"""
import math

from tspc.frontend import B, PAGE, fl, t


def weight_args(s):
    """(name, shape, dtype) of the step function's weight arguments, in order."""
    L, h, f, V = s.layers, s.hidden, s.ffn, s.vocab
    qkv = s.q_dim + 2 * s.kv_dim
    w = [("wte", [V, h], "f16")]
    if s.positions == "learned":
        w.append(("wpe", [s.max_positions, h], "f16"))
    w += [("ln1_g", [L, h], "f32"), ("ln2_g", [L, h], "f32")]
    if s.norm == "layernorm":
        w += [("ln1_b", [L, h], "f32"), ("ln2_b", [L, h], "f32")]
    w += [("wqkv", [L, qkv, h], "f16"), ("wo", [L, h, s.q_dim], "f16")]
    if s.qkv_bias:
        w.append(("bqkv", [L, qkv], "f32"))
    if s.out_bias:
        w.append(("bo", [L, h], "f32"))
    if s.qk_norm:
        w += [("q_norm", [L, s.head_dim], "f32"), ("k_norm", [L, s.head_dim], "f32")]
    if s.mlp == "swiglu":
        w += [("wgate", [L, f, h], "f16"), ("wup", [L, f, h], "f16")]
    else:
        w.append(("wup", [L, f, h], "f16"))
    w.append(("wdown", [L, h, f], "f16"))
    if s.mlp_bias:
        w += [("bup", [L, f], "f32"), ("bdown", [L, h], "f32")]
    w.append(("lnf_g", [h], "f32"))
    if s.norm == "layernorm":
        w.append(("lnf_b", [h], "f32"))
    if not s.tied_head:
        w.append(("lm_head", [V, h], "f16"))
    return w


# ---------------------------------------------------------------------------------------- the step

def _norm(b, s, x, g, beta):
    """LayerNorm (mean and variance) or RMSNorm of x[R, h] in f32; scale g, shift beta (or None)."""
    R, h = b.shape(b.ty(x))[0]
    if s.norm == "layernorm":
        tot = b.reduce(x, 1, "add")
        mean = b.ew("multiply", tot, b.scalar_as(fl(1.0 / h), tot))
        d = b.ew("subtract", x, b.bcast(mean, [R, h], [0]))
    else:
        d = x
    sq = b.reduce(b.ew("multiply", d, d), 1, "add")
    var = b.ew("multiply", sq, b.scalar_as(fl(1.0 / h), sq))
    r = b.ew("rsqrt", b.ew("add", var, b.scalar_as(fl(s.norm_eps), var)))
    y = b.ew("multiply", d, b.bcast(r, [R, h], [0]))
    y = b.ew("multiply", y, b.bcast(g, [R, h], [1]))
    if beta is not None:
        y = b.ew("add", y, b.bcast(beta, [R, h], [1]))
    return y


def _linear(b, x, w, bias=None):
    """x[R, i] f32, w[o, i] f16 -> [R, o] f32: operands rounded to f16, f32 dot."""
    R = b.shape(b.ty(x))[0][0]
    o = b.shape(b.ty(w))[0][0]
    x16 = b.convert(b.convert(x, "f16"), "f32")
    y = b.dot(x16, b.convert(w, "f32"), [R, o], [1], [1])
    if bias is not None:
        y = b.ew("add", y, b.bcast(bias, [R, o], [1]))
    return y


def _gelu_tanh(b, x):
    c0 = b.scalar_as(fl(0.7978845608028654), x)
    c1 = b.scalar_as(fl(0.044715), x)
    half, one = b.scalar_as("0.5", x), b.scalar_as("1.0", x)
    x3 = b.ew("multiply", b.ew("multiply", x, x), x)
    inner = b.ew("multiply", c0, b.ew("add", x, b.ew("multiply", c1, x3)))
    return b.ew("multiply", b.ew("multiply", half, x), b.ew("add", one, b.ew("tanh", inner)))


def _silu(b, x):
    one = b.scalar_as("1.0", x)
    return b.ew("divide", x, b.ew("add", one, b.ew("exponential", b.ew("negate", x))))


def _rope(b, s, x, pos, heads):
    """Rotate-half RoPE of x[R, heads, D] at positions pos[R] (theta^(-2j/D) frequencies, f32)."""
    R, D = b.shape(b.ty(x))[0][0], s.head_dim
    half = D // 2
    j = b.convert(b.iota([half], 0), "f32")
    inv = b.ew("exponential", b.ew("multiply", j, b.scalar_as(fl(-2.0 / D * math.log(s.rope_theta)), j)))
    ang = b.ew("multiply", b.bcast(b.convert(pos, "f32"), [R, half], [0]), b.bcast(inv, [R, half], [1]))
    cos, sin = b.ew("cosine", ang), b.ew("sine", ang)
    cos, sin = (b.bcast(c, [R, heads, half], [0, 2]) for c in (cos, sin))
    x1 = b.slice(x, [0, 0, 0], [R, heads, half])
    x2 = b.slice(x, [0, 0, half], [R, heads, D])
    lo = b.ew("subtract", b.ew("multiply", x1, cos), b.ew("multiply", x2, sin))
    hi = b.ew("add", b.ew("multiply", x2, cos), b.ew("multiply", x1, sin))
    return b.emit(f"stablehlo.concatenate {lo}, {hi}, dim = 2 : ({b.ty(lo)}, {b.ty(hi)}) -> {t([R, heads, D], 'f32')}",
                  t([R, heads, D], "f32"))


def _head_norm(b, s, x, g, heads):
    """RMSNorm of every head of x[R, heads, D] (qk-norm)."""
    R, D = b.shape(b.ty(x))[0][0], s.head_dim
    sq = b.reduce(b.ew("multiply", x, x), 2, "add")
    ms = b.ew("multiply", sq, b.scalar_as(fl(1.0 / D), sq))
    r = b.ew("rsqrt", b.ew("add", ms, b.scalar_as(fl(s.norm_eps), ms)))
    y = b.ew("multiply", x, b.bcast(r, [R, heads, D], [0, 1]))
    return b.ew("multiply", y, b.bcast(g, [R, heads, D], [2]))


def _decompositions(s, R, P, S, page_size=PAGE):
    """The private decomposition functions of the composites, for R rows, P pages, S pool slots."""
    Hkv, D, H = s.kv_heads, s.head_dim, s.heads
    G, C = H // Hkv, P * page_size
    pool_t = t([S, Hkv, D], "f16")
    funcs = []
    # opentsp.kv_write(pool[S, Hkv, D] f16, rows[R, Hkv, D] f32, slots[R] i32) -> pool'
    b = B()
    pool, rows, slots = "%pool", "%rows", "%slots"
    b.types.update({pool: pool_t, rows: t([R, Hkv, D], "f32"), slots: t([R], "i32")})
    new = b.scatter_rows(pool, slots, b.convert(rows, "f16"))
    funcs.append(f"  func.func private @kv_write({pool}: {pool_t}, {rows}: {t([R, Hkv, D], 'f32')}, {slots}: {t([R], 'i32')}) -> {pool_t} {{\n"
                 + "\n".join(b.lines) + f"\n    return {new} : {pool_t}\n  }}")
    # opentsp.paged_attention(q[R, H, D] f32, kpool, vpool, tables[R, P], lens[R]) -> ctx[R, H, D]
    b = B()
    q, kp, vp, tab, lens = "%q", "%kpool", "%vpool", "%tables", "%lens"
    b.types.update({q: t([R, H, D], "f32"), kp: pool_t, vp: pool_t, tab: t([R, P], "i32"), lens: t([R], "i32")})
    pg = b.ew("multiply", b.bcast(tab, [R, P, page_size], [0, 1]), b.splat(page_size, [R, P, page_size], "i32"))
    idx = b.reshape(b.ew("add", pg, b.iota([R, P, page_size], 2)), [R, C])
    K = b.convert(b.gather_rows(kp, idx), "f32")                      # [R, C, Hkv, D]
    Vv = b.convert(b.gather_rows(vp, idx), "f32")
    q4 = b.reshape(q, [R, Hkv, G, D])
    sc = b.dot(q4, K, [R, Hkv, G, C], [3], [3], lb=[0, 1], rb=[0, 2])
    sc = b.ew("multiply", sc, b.scalar_as(fl(D ** -0.5), sc))
    live = b.compare("LT", b.iota([R, Hkv, G, C], 3), b.bcast(lens, [R, Hkv, G, C], [0]))
    sc = b.select(live, sc, b.scalar_as("0xFF800000", sc))
    m = b.reduce(sc, 3, "maximum")
    e = b.ew("exponential", b.ew("subtract", sc, b.bcast(m, [R, Hkv, G, C], [0, 1, 2])))
    z = b.reduce(e, 3, "add")
    p = b.ew("divide", e, b.bcast(z, [R, Hkv, G, C], [0, 1, 2]))
    value_live = b.compare("LT", b.iota([R, C, Hkv, D], 1), b.bcast(lens, [R, C, Hkv, D], [0]))
    Vv = b.select(value_live, Vv, b.scalar_as(fl(0.0), Vv))
    ctx = b.dot(p, Vv, [R, Hkv, G, D], [3], [1], lb=[0, 1], rb=[0, 2])
    ctx = b.reshape(ctx, [R, H, D])
    funcs.append(f"  func.func private @paged_attention({q}: {t([R, H, D], 'f32')}, {kp}: {pool_t}, {vp}: {pool_t}, "
                 f"{tab}: {t([R, P], 'i32')}, {lens}: {t([R], 'i32')}) -> {t([R, H, D], 'f32')} {{\n"
                 + "\n".join(b.lines) + f"\n    return {ctx} : {t([R, H, D], 'f32')}\n  }}")
    if s.positions == "rope":
        # opentsp.rope(x[R, heads, D], cos[R, heads, D], sin[R, heads, D]) -> x * cos + swap_halves(x) * sin, where
        # the host gives cos = cos(p w_j) and sin = -sin(p w_j) on the first half of each head, +sin on the second
        # (rotate-half RoPE with the sign folded into sin): the TSP has no trigonometry, and positions are data
        for name, heads in (("rope_q", H), ("rope_k", Hkv)):
            b = B()
            xt = t([R, heads, D], "f32")
            x_, c_, s_ = "%x", "%cos", "%sin"
            b.types.update({x_: xt, c_: xt, s_: xt})
            x1 = b.slice(x_, [0, 0, 0], [R, heads, D // 2])
            x2 = b.slice(x_, [0, 0, D // 2], [R, heads, D])
            sw = b.emit(f"stablehlo.concatenate {x2}, {x1}, dim = 2 : ({b.ty(x2)}, {b.ty(x1)}) -> {xt}", xt)
            y = b.ew("add", b.ew("multiply", x_, c_), b.ew("multiply", sw, s_))
            funcs.append(f"  func.func private @{name}({x_}: {xt}, {c_}: {xt}, {s_}: {xt}) -> {xt} {{\n"
                         + "\n".join(b.lines) + f"\n    return {y} : {xt}\n  }}")
    return funcs


def _layer(b, s, x, W, a, kl, vl, page_size=PAGE):
    """One decoder layer on x[R, h]. W(name) -> this layer's weight value (or None); a: the runtime
    arguments (pos, slots, tables, lens); kl, vl: this layer's pools. Returns (x', kl', vl')."""
    R = b.shape(b.ty(x))[0][0]
    H, Hkv, D, qd, kd = s.heads, s.kv_heads, s.head_dim, s.q_dim, s.kv_dim
    pool_t = b.ty(kl)
    xn = _norm(b, s, x, W("ln1_g"), W("ln1_b"))
    # Q, K and V as three projections of row slices of the fused resident weight (equivalent to slicing
    # the fused product; every value then starts at feature 0, which keeps the tiling lane-aligned)
    h = s.hidden
    wqkv, bqkv = W("wqkv"), W("bqkv")

    def proj(lo, hi):
        w = b.slice(wqkv, [lo, 0], [hi, h])
        bias = b.slice(bqkv, [lo], [hi]) if bqkv is not None else None
        return _linear(b, xn, w, bias)
    q = b.reshape(proj(0, qd), [R, H, D])
    k = b.reshape(proj(qd, qd + kd), [R, Hkv, D])
    v = b.reshape(proj(qd + kd, qd + 2 * kd), [R, Hkv, D])
    if s.qk_norm:
        q, k = _head_norm(b, s, q, W("q_norm"), H), _head_norm(b, s, k, W("k_norm"), Hkv)
    if s.positions == "rope" and "rope_cos_q" in a:     # host-given trigonometry (decoder_module)
        q = b.composite("opentsp.rope", "rope_q", [q, a["rope_cos_q"], a["rope_sin_q"]], [t([R, H, D], "f32")])[0]
        k = b.composite("opentsp.rope", "rope_k", [k, a["rope_cos_k"], a["rope_sin_k"]], [t([R, Hkv, D], "f32")])[0]
    elif s.positions == "rope":
        q, k = _rope(b, s, q, a["pos"], H), _rope(b, s, k, a["pos"], Hkv)
    kl = b.composite("opentsp.kv_write", "kv_write", [kl, k, a["slots"]], [pool_t])[0]
    vl = b.composite("opentsp.kv_write", "kv_write", [vl, v, a["slots"]], [pool_t])[0]
    ctx = b.composite("opentsp.paged_attention", "paged_attention", [q, kl, vl, a["tables"], a["lens"]],
                      [t([R, H, D], "f32")], attrs=f"page = {page_size} : i64")[0]
    x = b.ew("add", x, _linear(b, b.reshape(ctx, [R, qd]), W("wo"), W("bo")))
    xn = _norm(b, s, x, W("ln2_g"), W("ln2_b"))
    if s.mlp == "swiglu":
        hdn = b.ew("multiply", _silu(b, _linear(b, xn, W("wgate"))), _linear(b, xn, W("wup")))
    else:
        hdn = _gelu_tanh(b, _linear(b, xn, W("wup"), W("bup")))
    x = b.ew("add", x, _linear(b, hdn, W("wdown"), W("bdown")))
    return x, kl, vl


def _signature(args):
    """func arguments with their roles: runtime (per step), weight (resident, bound once), state (resident,
    updated), and their names (the lowering names residents and runtime inputs after them)."""
    return ", ".join(f'%{n}: {t(sh, dt)} {{opentsp.role = "{role}", opentsp.name = "{n}"}}' for n, sh, dt, role in args)


def step_module(s, R, P, slots_total, page_size=PAGE):
    """The StableHLO module of one step shape class: R rows, page tables of P pages, a pool of
    `slots_total` slots per layer. Returns MLIR text."""
    L, V, Hkv, D = s.layers, s.vocab, s.kv_heads, s.head_dim
    S = slots_total
    funcs = _decompositions(s, R, P, S, page_size)
    b = B()
    args = [("tokens", [R], "i32", "runtime"), ("pos", [R], "i32", "runtime"), ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"), ("lens", [R], "i32", "runtime"),
            ("kpool", [L, S, Hkv, D], "f16", "state"), ("vpool", [L, S, Hkv, D], "f16", "state")]
    args += [(n, sh, dt, "weight") for n, sh, dt in weight_args(s)]
    a = {}
    for name, shape, dt, _ in args:
        a[name] = f"%{name}"
        b.types[a[name]] = t(shape, dt)
    x = b.convert(b.gather_rows(a["wte"], a["tokens"]), "f32")
    if s.positions == "learned":
        x = b.ew("add", x, b.convert(b.gather_rows(a["wpe"], a["pos"]), "f32"))
    kpools, vpools = [], []
    for l in range(L):
        W = lambda n: b.take(a[n], l) if n in a else None   # noqa: E731
        x, kl, vl = _layer(b, s, x, W, a, b.take(a["kpool"], l), b.take(a["vpool"], l), page_size)
        kpools.append(kl)
        vpools.append(vl)
    x = _norm(b, s, x, a["lnf_g"], a.get("lnf_b"))
    logits = _linear(b, x, a["lm_head"] if "lm_head" in a else a["wte"])
    stack = lambda ps: b.emit(f"stablehlo.concatenate {', '.join(b.reshape(p_, [1, S, Hkv, D]) for p_ in ps)}, dim = 0 : "  # noqa: E731
                              f"({', '.join([t([1, S, Hkv, D], 'f16')] * len(ps))}) -> {t([L, S, Hkv, D], 'f16')}", t([L, S, Hkv, D], "f16"))
    kout, vout = stack(kpools), stack(vpools)
    res_t = [t([R, V], "f32"), t([L, S, Hkv, D], "f16"), t([L, S, Hkv, D], "f16")]
    main = (f"  func.func public @main({_signature(args)}) -> ({', '.join(res_t)}) {{\n" + "\n".join(b.lines)
            + f"\n    return {logits}, {kout}, {vout} : {', '.join(res_t)}\n  }}")
    return "module @opentsp_step {\n" + "\n".join(funcs + [main]) + "\n}\n"


def layer_weight_args(s):
    """(name, shape, dtype) of one layer's weights (the per-layer entries of `weight_args`, unstacked)."""
    return [(n, sh[1:], dt) for n, sh, dt in weight_args(s) if sh and sh[0] == s.layers and n not in ("wte", "wpe", "lm_head")]


def layer_module(s, R, P, slots_total, page_size=PAGE):
    """One decoder layer as its own module (tspc B1): x[R, h] in, x' and the layer's pools out.

    @main(x[R, h] f32, pos, slots, tables, lens, kpool[S, Hkv, D], vpool, <layer weights>) -> (x', kpool', vpool')"""
    Hkv, D, h = s.kv_heads, s.head_dim, s.hidden
    S = slots_total
    funcs = _decompositions(s, R, P, S, page_size)
    b = B()
    args = [("x", [R, h], "f32", "runtime"), ("pos", [R], "i32", "runtime"), ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"), ("lens", [R], "i32", "runtime"),
            ("kpool", [S, Hkv, D], "f16", "state"), ("vpool", [S, Hkv, D], "f16", "state")]
    args += [(n, sh, dt, "weight") for n, sh, dt in layer_weight_args(s)]
    a = {}
    for name, shape, dt, _ in args:
        a[name] = f"%{name}"
        b.types[a[name]] = t(shape, dt)
    x, kl, vl = _layer(b, s, a["x"], lambda n: a.get(n), a, a["kpool"], a["vpool"], page_size)
    pool_t = t([S, Hkv, D], "f16")
    res_t = [t([R, h], "f32"), pool_t, pool_t]
    main = (f"  func.func public @main({_signature(args)}) -> ({', '.join(res_t)}) {{\n" + "\n".join(b.lines)
            + f"\n    return {x}, {kl}, {vl} : {', '.join(res_t)}\n  }}")
    return "module @opentsp_layer {\n" + "\n".join(funcs + [main]) + "\n}\n"


def decoder_module(s, R, P, slots_total, page_size=PAGE):
    """The decoder of one step shape class as one module (tspc B2): the layers, the final norm and the LM head
    on x[R, h] (the host adds the token and position embeddings, as the contract's op face of the chip says),
    with every layer's weights and KV pools as their own arguments (`l<i>_<name>`), so each is one resident
    tensor the placement pass can put on any chip.

    @main(x[R, h] f32, pos, slots, tables, lens, l0_kpool, l0_vpool, ..., <l<i>_ weights>, lnf_g[, lnf_b], head)
        -> (logits[R, V] f32, l0_kpool', l0_vpool', ...)"""
    L, V, Hkv, D, h = s.layers, s.vocab, s.kv_heads, s.head_dim, s.hidden
    S = slots_total
    funcs = _decompositions(s, R, P, S, page_size)
    b = B()
    pool = [S, Hkv, D]
    args = [("x", [R, h], "f32", "runtime")]
    if s.positions == "rope":                # the host's rotations of this step's positions (row data, like x)
        H = s.heads
        args += [("rope_cos_q", [R, H, D], "f32", "runtime"), ("rope_sin_q", [R, H, D], "f32", "runtime"),
                 ("rope_cos_k", [R, Hkv, D], "f32", "runtime"), ("rope_sin_k", [R, Hkv, D], "f32", "runtime")]
    args += [("pos", [R], "i32", "runtime"), ("slots", [R], "i32", "runtime"),
             ("tables", [R, P], "i32", "runtime"), ("lens", [R], "i32", "runtime")]
    for l in range(L):
        args += [(f"l{l}_kpool", pool, "f16", "state"), (f"l{l}_vpool", pool, "f16", "state")]
    for l in range(L):
        args += [(f"l{l}_{n}", sh, dt, "weight") for n, sh, dt in layer_weight_args(s)]
    args += [("lnf_g", [h], "f32", "weight")]
    if s.norm == "layernorm":
        args.append(("lnf_b", [h], "f32", "weight"))
    head = "wte" if s.tied_head else "lm_head"
    args.append((head, [V, h], "f16", "weight"))
    a = {}
    for name, shape, dt, _ in args:
        a[name] = f"%{name}"
        b.types[a[name]] = t(shape, dt)
    x, pools = a["x"], []
    for l in range(L):
        x, kl, vl = _layer(b, s, x, lambda n, l=l: a.get(f"l{l}_{n}"), a, a[f"l{l}_kpool"], a[f"l{l}_vpool"], page_size)
        pools += [kl, vl]
    x = _norm(b, s, x, a["lnf_g"], a.get("lnf_b"))
    logits = _linear(b, x, a[head])
    pool_t = t(pool, "f16")
    res_t = [t([R, V], "f32")] + [pool_t] * (2 * L)
    main = (f"  func.func public @main({_signature(args)}) -> ({', '.join(res_t)}) {{\n" + "\n".join(b.lines)
            + f"\n    return {', '.join([logits] + pools)} : {', '.join(res_t)}\n  }}")
    return "module @opentsp_decoder {\n" + "\n".join(funcs + [main]) + "\n}\n"
