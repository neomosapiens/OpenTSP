# SPDX-License-Identifier: Apache-2.0
"""TinyStories-8M for the tang138k prototype: the DDR image and the stages that turn one token into the next.

usage: tinystories.py CHECKPOINT_DIR OUTPUT_DIR

Every tensor operation runs on the chip. The host side is a sequencer that starts stages in a fixed order and a DMA engine that
moves vectors between DDR and the chip at addresses computed from the token number, the position and the layer.
"""
import json
import os
import sys

import numpy as np

import kernels as K
from kernels import across, best_of_groups, load_maps, matrix, receive, send, send_lanes, turn, vop
from stage import Arr, ScheduleError, Stage

LAYERS, HEADS, WIDTH, POSITIONS, VOCAB = 8, 16, 256, 256, 50257
GROUPS = -(-VOCAB // 32)
LANES = 32

W0, W1, W2 = (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)
E0, E1, E2 = (44, 45, 46, 47), (48, 49, 50, 51), (52, 53, 54, 55)
RESULT = (2, 3, 7, 10)                                           # near the accumulators; not staging slices: free while weights stream
INPUT = (47, 51)
MXM_TEXT, HEAD_TEXT = 55, 11
HEAD_TEXT_BASE = 64  # 12 words on slice 11, including the final non-looping chunk

# -- DDR, in 32-byte vectors
WTE = 0
WEIGHTS = WTE + GROUPS * 512
PER_LAYER = (24 + 8 + 32) * 512 + 8 * 32 * 64                    # q k v, out, c_fc, c_proj
PARAMS = WEIGHTS + LAYERS * PER_LAYER
PER_LAYER_PARAMS = 80 * 4                                        # out bias, ln_2, c_fc bias, c_proj bias, the next layer norm
LN_1 = PARAMS + LAYERS * PER_LAYER_PARAMS
POSITION = LN_1 + 64
CACHE = POSITION + POSITIONS * 64
CONSTANTS = CACHE + LAYERS * 8192


def desc(base, *levels, layer=0, index=None, row=(0, 0), lane=False):
    """A DMA transfer: nested (count, stride) levels, outer first. index names the counter i ("position" or "token") that adds
    row[0] * (i >> 5) + row[1] * (i & 31) to the address; `layer` is added once per layer; `lane` writes only byte i & 31."""
    return {"base": base, "levels": list(levels), "layer": layer, "index": index, "row": list(row), "lane": lane}


# -- words that keep their place between stages (bank 1 where a slice also stages weights or holds results)
class Fixed:
    x = (Arr(W1, 160, 4), Arr(E1, 160, 4))                       # the residual stream, two halves on separate quads
    mask = (Arr(E2, 130, 4), Arr(E2, 134, 4))                    # +inf at visible positions, -inf at later ones
    minus1, half, one = Arr(E2, 140, 1), Arr(E2, 141, 1), Arr(E2, 142, 1)
    mean, eps, cube, root = Arr(E2, 143, 1), Arr(E2, 144, 1), Arr(E2, 145, 1), Arr(E2, 146, 1)
    inf, minus_inf = Arr(E0, 135, 1), Arr(W0, 135, 1)
    lane, top, scale = Arr(E2, 149, 1), Arr(E2, 150, 1), Arr(E2, 151, 1)      # i32: lane number, largest id, 32
    index = Arr(W2, 130, 8)                                      # f32: the positions 0..255
    heads = Arr((44, 45), 130, 2)                                  # b16: lanes 0..15, lanes 16..31
    heads32 = Arr(E0, 134, 1)                                    # b32: lanes 0..15
    maps = Arr((46,), 140, 17)                                    # SXM maps: lane 0..15, swap
    flag = Arr((0, 1), 130, 1)                                 # b16: position & 16


def constants():
    f = lambda v: np.full(LANES, v, np.float32)
    F = Fixed
    lanes = np.arange(LANES)
    low = lanes < 16
    b16 = lambda m: np.where(m, 0xFFFF, 0).astype("<u2")
    return [
        (F.minus1, [f(-1)]), (F.half, [f(0.5)]), (F.one, [f(1)]), (F.mean, [f(1 / 256)]), (F.eps, [f(1e-5)]),
        (F.cube, [f(0.044715)]), (F.root, [f(np.sqrt(2 / np.pi))]), (F.inf, [f(np.inf)]), (F.minus_inf, [f(-np.inf)]),
        (F.lane, [lanes.astype("<i4")]), (F.top, [np.full(LANES, 2**31 - 1, "<i4")]), (F.scale, [np.full(LANES, 32, "<i4")]),
        (F.index, list(np.arange(256, dtype=np.float32).reshape(8, 32))),
        (F.heads, [b16(low), b16(~low)]), (F.heads32, [np.where(low, -1, 0).astype("<i4")]),
        (F.maps, [np.full(LANES, e, np.uint8) for e in range(16)] + [((lanes + 16) % 32).astype(np.uint8)]),
    ]


def planes(v):
    """The byte planes of one vector, one 32-byte word per plane."""
    v = np.ascontiguousarray(v)
    return [p.tobytes() for p in v.view(np.uint8).reshape(LANES, v.dtype.itemsize).T]


def pair(a, b, n):
    return Arr(*a, n), Arr(*b, n)


def tree(st, op, out, halves, heads, temps):
    """out[h] = op over the vectors of row h; halves are two arrays of `heads` rows. temps: pairs of arrays for the inner levels."""
    m = halves[0].n // heads
    while m > 1:
        m //= 2
        a, b = halves
        nxt = temps.pop(0)
        for j, o in enumerate(nxt):
            lv = lambda x: x.ref(j * m, (1, m), (2 * m, heads)) if heads > 1 else x.ref(j * m, (1, m))
            vop(st, op, o.part(0, m * heads), lv(a), lv(b))
        halves = nxt[0].part(0, m * heads), nxt[1].part(0, m * heads)
    vop(st, op, out, halves[0], halves[1])


def maps(st):
    load_maps(st, [(K.DST[0], 0, 0), (K.PRM[0], K.SWAP_MAP, 16)], Fixed.maps)


def layer_norm(st, x, gain, bias, out):
    """out (two f16 planes) = (x - mean) / sqrt(variance + eps) * gain + bias."""
    F = Fixed
    s, r = Arr(W0, 10, 1), Arr(W2, 10, 1)
    total, two = Arr(E0, 10, 1), (Arr(E1, 10, 1), Arr(W1, 10, 1))
    tree(st, "add.f32", s, x, 1, [pair((E0, 12), (W0, 12), 2), pair((E0, 16), (W0, 16), 1)])
    across(st, "add", "f32", total, s, (r, *two))
    mu, minus = Arr(W0, 20, 1), Arr(W0, 21, 1)
    vop(st, "mul.f32", mu, total, F.mean)
    y = pair((E0, 20), (W2, 20), 4)
    for a, b in zip(y, x):
        vop(st, "sub.f32", a, b, mu.ref(0, (0, 4)))
    sq = pair((E0, 24), (W0, 24), 4)
    for a, b in zip(sq, y):
        vop(st, "mul.f32", a, b, b)
    tree(st, "add.f32", s, sq, 1, [pair((E0, 12), (W0, 12), 2), pair((E0, 16), (W0, 16), 1)])
    across(st, "add", "f32", total, s, (r, *two))
    var, root = Arr(W0, 22, 1), Arr(W0, 23, 1)
    vop(st, "mul.f32", minus, total, F.mean)
    vop(st, "add.f32", var, minus, F.eps)
    vop(st, "rsqrt.f32", root, var)
    for i, (a, b) in enumerate(zip(y, x)):
        z, w = Arr(E2, 20 + 4 * i, 4), Arr(W1, 20 + 4 * i, 4)
        vop(st, "mul.f32", z, a, root.ref(0, (0, 4)))
        vop(st, "mul.f32", w, z, gain.part(4 * i, 4))
        vop(st, "add.f32", Arr(E2, 30 + 4 * i, 4), w, bias.part(4 * i, 4))
        vop(st, "convert.f32.f16", out.part(4 * i, 4), Arr(E2, 30 + 4 * i, 4))


def embed():
    """x = token row + position row; the attention mask of the position."""
    st, F = Stage("embed"), Fixed
    tok, wpe, pos = Arr((52, 53), 40, 8), Arr(W0, 40, 8), Arr(W0, 48, 1)
    receive(st, [wpe, pos], desc(POSITION, (36, 1), index="position", row=(32 * 64, 64)))
    receive(st, [F.flag], desc(POSITION + 36, (2, 1), index="position", row=(32 * 64, 64)))
    receive(st, [tok], desc(WTE, (8, 64), (2, 1), index="token", row=(512, 2)))
    wide, seen = Arr(E0, 40, 8), Arr(W1, 40, 8)
    vop(st, "convert.f16.f32", wide, tok)
    for i, x in enumerate(F.x):
        vop(st, "add.f32", x, wide.part(4 * i, 4), wpe.part(4 * i, 4))
    vop(st, "cmp.le.f32", seen, F.index, pos.ref(0, (0, 8)))
    for i, m in enumerate(F.mask):
        vop(st, "select.f32", m, F.inf.ref(0, (0, 4)), F.minus_inf.ref(0, (0, 4)), seen.part(4 * i, 4))
    return st


def first_norm():
    st = Stage("norm_0")
    gain, bias = Arr(W0, 50, 8), Arr(W2, 50, 8)
    maps(st)
    receive(st, [gain, bias], desc(LN_1, (64, 1)))
    layer_norm(st, Fixed.x, gain, bias, Arr(INPUT, 0, 8))
    return st


def cycle(n, times):
    """n vectors in order, `times` times over."""
    return (1, n), (0, times)


def once(j):
    return [("accumulate" if j else "replace", 0)]


def queries():
    """q, k and v of the position."""
    st = Stage("queries")
    matrix(st, 24, 8, Arr(INPUT, 0, 8), cycle(8, 24), once, text("queries"), desc(WEIGHTS, (24 * 512, 1), layer=PER_LAYER), Arr(RESULT, 0, 24))
    return st


def cache():
    """The new row of K and the new column of V go to DDR; q is split into one vector per head."""
    st, F = Stage("cache"), Fixed
    maps(st)
    qkv = Arr(RESULT, 0, 24)
    q, k, v, swapped = Arr((52, 53), 10, 8), Arr((48, 49), 10, 8), Arr((52, 53), 20, 8), Arr((4, 5), 10, 8)
    for i, a in enumerate((q, k, v)):
        vop(st, "convert.f32.f16", a, qkv.part(8 * i, 8))
    for h in (0, 1):
        vop(st, "mask.f16", Arr(INPUT, 0, 16).ref(h, (2, 8)), q, F.heads.ref(h, (0, 8)))
    base = desc(CACHE, (8, 512), (2, 1), layer=8192, index="position", row=(64, 2))
    send(st, k, base)
    turned = turn(st, v, (swapped, "swap"))
    load_maps(st, [(K.DST[0], e, e) for e in range(16)], F.maps, turned + 32)
    out, flag = Arr((44, 45), 20, 16), F.flag.ref(0, (0, 8))
    vop(st, "select.b16", out.part(0, 8), swapped, v, flag)
    vop(st, "select.b16", out.part(8, 8), v, swapped, flag)
    send_lanes(st, out, desc(CACHE + 4096, (16, 2), (2, 32), (8, 512), (2, 1), layer=8192, index="position", row=(64, 0), lane=True))
    return st


def scores():
    """Every head's query against every cached key: vector 16 * pair + 2 * block + head of the result holds 32 positions."""
    st = Stage("scores")
    matrix(st, 64, 1, Arr(INPUT, 0, 16), ((1, 2), (0, 8), (2, 8)), lambda j: [("replace", 0)] * 2, text("scores"),
           desc(CACHE, (4096, 1), layer=8192), Arr(RESULT, 0, 128))
    return st


SOFTMAX_TEMPS = [((E2, 0), (W1, 170), 32), ((E2, 40), (W1, 210), 16)]
SOFTMAX_ROWS = (Arr(W0, 210, 16), (Arr(W2, 210, 16), Arr(E1, 70, 16), Arr(W1, 230, 16)))
SOFTMAX_EXP = pair((E0, 0), (W0, 140), 64)                       # vectors 0..3 and 4..7 of every head


def rows(a):
    """One vector per head, for each of the head's four."""
    return a.ref(0, (0, 4), (1, 16))


def exponentials():
    """exp(score - largest visible score) of every head; positions after the current one give zero."""
    st, F = Stage("exponentials"), Fixed
    maps(st)
    s, seen, moved = Arr(RESULT, 0, 128), SOFTMAX_EXP, pair((E1, 0), (W2, 140), 64)
    peak, (top, tmp) = Arr(W1, 100, 16), SOFTMAX_ROWS
    for i, a in enumerate(seen):
        vop(st, "min.f32", a, s.ref(8 * i, (2, 4), (1, 2), (16, 8)), F.mask[i].ref(0, (1, 4), (0, 16)))
    tree(st, "max.f32", top, seen, 16, [pair(*x) for x in SOFTMAX_TEMPS])
    across(st, "max", "f32", peak, top, tmp)
    for a, b in zip(moved, seen):
        vop(st, "sub.f32", a, b, rows(peak))
    for a, b in zip(seen, moved):
        vop(st, "exp.f32", a, b)
    return st


def softmax():
    """Every head's exponentials times 1 / their sum, which is rsqrt(sum) squared."""
    st = Stage("softmax")
    maps(st)
    seen, (top, tmp) = SOFTMAX_EXP, SOFTMAX_ROWS
    total, rs, inv, share = Arr(E1, 90, 16), Arr(W2, 230, 16), Arr(E1, 110, 16), pair((W1, 0), (W2, 140), 64)
    tree(st, "add.f32", top, seen, 16, [pair(*x) for x in SOFTMAX_TEMPS])
    across(st, "add", "f32", total, top, tmp)
    vop(st, "rsqrt.f32", rs, total)
    vop(st, "mul.f32", inv, rs, rs)
    for a, b in zip(share, seen):
        vop(st, "mul.f32", a, b, rows(inv))
    for i, a in enumerate(share):
        vop(st, "convert.f32.f16", Arr(INPUT, 0, 128).ref(4 * i, (1, 4), (8, 16)), a)
    return st


def attention():
    """Weights against the transposed V cache; accumulator h sums head h of the pair."""
    st = Stage("attention")
    mode = lambda j: [("accumulate" if j else "replace", h) for h in (0, 1)]
    matrix(st, 8, 8, Arr(INPUT, 0, 128), ((8, 2), (1, 8), (16, 8)), mode, text("attention"), desc(CACHE + 4096, (4096, 1), layer=8192),
           Arr(RESULT, 0, 16))
    return st


def join():
    """Lanes 0..15 of a pair come from its first accumulator, lanes 16..31 from its second."""
    st, F = Stage("join"), Fixed
    y, first, both, low = Arr(RESULT, 0, 16), Arr(E2, 0, 8), Arr(E1, 10, 8), F.heads32.ref(0, (0, 8))
    vop(st, "mask.f32", first, y.ref(0, (2, 8)), low)
    vop(st, "select.f32", both, first, y.ref(1, (2, 8)), low)
    vop(st, "convert.f32.f16", Arr(INPUT, 0, 8), both)
    return st


def dense(name, groups, cols, offset):
    st = Stage(name)
    matrix(st, groups, cols, Arr(INPUT, 0, cols), cycle(cols, groups), once, text(name),
           desc(WEIGHTS + offset, (groups * cols * 64, 1), layer=PER_LAYER), Arr(RESULT, 0, groups))
    return st


def norm(name, offset):
    """x += result + bias, then the layer norm that follows."""
    st, F = Stage(name), Fixed
    b, gain, bias = Arr(E0, 40, 8), Arr(W0, 50, 8), Arr(W2, 50, 8)
    maps(st)
    receive(st, [b, gain, bias], desc(PARAMS + offset, (96, 1), layer=PER_LAYER_PARAMS))
    t = Arr(E2, 40, 8)
    vop(st, "add.f32", t, Arr(RESULT, 0, 8), b)
    for i, x in enumerate(F.x):
        vop(st, "add.f32", x, x, t.part(4 * i, 4))
    layer_norm(st, F.x, gain, bias, Arr(INPUT, 0, 8))
    return st


def gelu():
    """The tanh form: h * (tanh(root * (h * (cube * h^2 + 1))) + 1) / 2."""
    st, F, n = Stage("gelu"), Fixed, 32
    b, h = Arr(E0, 40, n), Arr(E2, 40, n)
    all_ = lambda c: c.ref(0, (0, n))
    receive(st, [b], desc(PARAMS + 96, (n * 4, 1), layer=PER_LAYER_PARAMS))
    vop(st, "add.f32", h, Arr(RESULT, 0, n), b)
    e0, e2, w1 = Arr(W0, 140, n), Arr(W2, 140, n), Arr(E1, 40, n)
    e0b, e2b, w1b = Arr(W0, 180, n), Arr(W2, 180, n), Arr(E1, 80, n)
    vop(st, "mul.f32", e2, h, h)
    vop(st, "mul.f32", e0, e2, all_(F.cube))
    vop(st, "add.f32", w1, e0, all_(F.one))
    vop(st, "mul.f32", e2b, w1, h)
    vop(st, "mul.f32", e0b, e2b, all_(F.root))
    vop(st, "tanh.f32", w1b, e0b)
    vop(st, "add.f32", e2, w1b, all_(F.one))
    vop(st, "mul.f32", e0, e2, h)
    vop(st, "mul.f32", w1, e0, all_(F.half))
    vop(st, "convert.f32.f16", Arr(INPUT, 0, n), w1)
    return st


BEST, GROUP = Arr(RESULT, 10, 1), Arr(RESULT, 11, 1)            # per lane: the best logit; the current and the best row group


def head(groups=GROUPS):
    """The logits, 32 at a time; every lane keeps its best one and the row group it came from."""
    st, F = Stage("head"), Fixed
    vop(st, "max.f32", BEST, F.minus_inf, F.minus_inf)
    vop(st, "xor.i32", GROUP, F.minus_inf, F.minus_inf)
    matrix(st, groups, 8, Arr(INPUT, 0, 8), cycle(8, groups), once, text("head", groups), desc(WTE, (groups * 512, 1)),
           last=lambda st, done: best_of_groups(st, done, 512, BEST, GROUP, (HEAD_TEXT, HEAD_TEXT_BASE)))
    return st


def pick():
    """The token of the largest logit; the lowest number wins a tie. The host reads its two bytes in lane 0."""
    st, F = Stage("pick"), Fixed
    maps(st)
    tmp = Arr(W2, 20, 1), Arr(E1, 20, 1), Arr(W1, 20, 1)
    peak, equal, group = Arr(E2, 20, 1), Arr(E1, 24, 1), Arr(E0, 24, 1)
    across(st, "max", "f32", peak, BEST, tmp)
    vop(st, "cmp.eq.f32", equal, BEST, peak)
    vop(st, "convert.u16.i32", group, GROUP.planes(2, 3))
    first, token, valid = Arr(W0, 24, 1), Arr(W2, 24, 1), Arr(W0, 25, 1)
    vop(st, "mul.i32", first, group, F.scale)
    vop(st, "add.i32", token, first, F.lane)
    vop(st, "select.i32", valid, token, F.top, equal)
    out = Arr(E0, 26, 1)
    across(st, "min", "i32", out, valid, tmp)
    send(st, out.planes(0, 1), None)
    return st


# Matrix text on slice 55. Each entry contains the first word, blocks
# per refill, extra blocks resident at start and fetch phase in cycles.
# Shared 80..115 is checked byte for byte by boot(). Out fits in IQ.
TEXTS = {
    "queries": (80, 7, 48, 48),
    "scores": (116, 3, 30, 58),
    "attention": (152, 3, 30, 58),
    "out": (0, 4, 64, 26),
    "expand": (80, 7, 56, 48),
    "contract": (188, 6, 56, 26),
    "head": (80, 7, 48, 48),
}


def text(name, groups=GROUPS):
    if name == "head" and groups != GROUPS:
        # Short heads for conformance tests need a different final chunk.
        if groups * 8 >= 9 * 7 and groups * 8 % 7 <= 4:
            return MXM_TEXT, 80, 7, 0, 48
        return MXM_TEXT, 80, 4, 0, 26
    return (MXM_TEXT, *TEXTS[name])


def stages():
    """The distinct stages, and the order in which one token runs them: (stage, layer) pairs."""
    out = [embed(), first_norm(), queries(), cache(), scores(), exponentials(), softmax(), attention(), join(), dense("out", 8, 8, 24 * 512), norm("norm_2", 0),
           dense("expand", 32, 8, 32 * 512), gelu(), dense("contract", 8, 32, 64 * 512), norm("norm_1", 224), head(), pick()]
    names = [s.name for s in out]
    prompt = [("embed", 0), ("norm_0", 0)] + [(n, layer) for layer in range(LAYERS) for n in names[2:15]]
    return out, prompt, prompt + [("head", 0), ("pick", 0)]


def boot(others):
    """Constants and fetched text into SRAM, once after reset."""
    st, data, words = Stage("boot"), [], {}
    for s in others:
        for sl, a, units in getattr(s, "words", []) + getattr(s, "more_words", []):
            if words.setdefault((sl, a), units) != units:
                raise ScheduleError(f"two texts at word {a} of slice {sl}")
    runs = []
    for (sl, a), units in sorted(words.items()):
        v = np.array(units, "<u4").view(np.uint8)
        if runs and runs[-1][0].slices == (sl,) and runs[-1][0].base + len(runs[-1][1]) == a:
            runs[-1][1].append(v)
        else:
            runs.append((Arr((sl,), a, 1), [v]))
    for arr, vectors in constants() + [(Arr(r.slices, r.base, len(v)), v) for r, v in runs]:
        receive(st, [arr], desc(CONSTANTS + len(data), (arr.n * len(arr.slices), 1)))
        for v in vectors:
            data += planes(v)
    for s in others:
        lost = set(st.written) & set(s.written)
        if lost:
            raise ScheduleError(f"{s.name} overwrites words of the boot stage: {sorted(lost)[:4]}")
    return st, b"".join(data)


def blocks(w):
    """The DDR layout of a matrix: 32 x 32 blocks of f16, two byte planes per row, column blocks inside row groups."""
    rows, cols = w.shape
    b = w.astype("<f2").view(np.uint8).reshape(rows // 32, 32, cols // 32, 32, 2)
    return b.transpose(0, 2, 1, 4, 3).tobytes()


def f32(*arrays):
    """Vectors of f32 as four byte planes each."""
    v = np.concatenate([np.asarray(a, "<f4").reshape(-1) for a in arrays])
    return v.view(np.uint8).reshape(-1, 32, 4).transpose(0, 2, 1).tobytes()


def ddr_image(p, constant_words):
    """The weights and tables of the checkpoint tensors p at their DDR addresses; the cache is zero."""
    wte = p["transformer.wte.weight"]
    pad = np.repeat(wte[-1:], GROUPS * 32 - VOCAB, 0)             # a copy of the last row never wins: its number is higher
    parts = [blocks(np.concatenate([wte, pad]))]
    h = lambda layer, n: p[f"transformer.h.{layer}.{n}"]
    for layer in range(LAYERS):
        a = "attn.attention."
        parts += [blocks(h(layer, a + n + "_proj.weight")) for n in ("q", "k", "v", "out")]
        parts += [blocks(h(layer, f"mlp.{n}.weight")) for n in ("c_fc", "c_proj")]
    after = [(h(i, "ln_1.weight"), h(i, "ln_1.bias")) for i in range(1, LAYERS)] + [
        (p["transformer.ln_f.weight"], p["transformer.ln_f.bias"])]
    for i in range(LAYERS):
        parts.append(f32(h(i, "attn.attention.out_proj.bias"), h(i, "ln_2.weight"), h(i, "ln_2.bias"), h(i, "mlp.c_fc.bias"),
                         h(i, "mlp.c_proj.bias"), *after[i]))
    parts.append(f32(h(0, "ln_1.weight"), h(0, "ln_1.bias")))
    for i in range(POSITIONS):
        row = f32(p["transformer.wpe.weight"][i], np.full(32, i))
        parts.append(row + (b"\xff" if i & 16 else b"\0") * 64 + bytes((64 - 38) * 32))
    parts += [bytes(LAYERS * 8192 * 32), constant_words]
    image = b"".join(parts)
    assert len(image) == CONSTANTS * 32 + len(constant_words)
    return image


def load(checkpoint):
    """The tensors of a TinyStories-8M checkpoint."""
    import torch
    tensors = torch.load(os.path.join(checkpoint, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    return {k: v.numpy() for k, v in tensors.items() if v.is_floating_point()}


def build(p, out):
    """Write ddr.bin and program.json for the checkpoint tensors p; returns the records of the stages."""
    distinct, prompt, generate = stages()
    first, words = boot(distinct)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "ddr.bin"), "wb") as f:
        f.write(ddr_image(p, words))
    records = {}
    for st in [first] + distinct:
        order = lambda moves: [{"cycle": c, "vectors": n, "transfer": d} for c, n, d in sorted(moves, key=lambda m: m[0])]
        records[st.name] = {"images": {str(q): u for q, u in st.image().items()}, "in": order(st.host_in), "out": order(st.host_out),
                            "vxm_ops": st.vector_ops, "products": getattr(st, "products", 0), "last": st.end}
    with open(os.path.join(out, "program.json"), "w") as f:
        json.dump({"stages": records, "boot": ["boot", 0], "prompt": prompt, "generate": generate, "positions": POSITIONS,
                   "kv_vectors": [CACHE, CONSTANTS]}, f)
    return records


def main(checkpoint, out):
    for name, r in build(load(checkpoint), out).items():
        print(f"{name:14} {r['last']:7} cycles, {sum(m['vectors'] for m in r['in']):7} in, {sum(m['vectors'] for m in r['out']):4} out, "
              f"{r['vxm_ops']:5} vector operations, longest queue {max(map(len, r['images'].values())):3} units")


if __name__ == "__main__":
    main(*sys.argv[1:])
