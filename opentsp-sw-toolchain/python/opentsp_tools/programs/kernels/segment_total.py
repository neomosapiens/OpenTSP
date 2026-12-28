"""segment_total: the total of every segment of four superlanes in every lane of the segment, with one trip to the SXM.

`reduce_bcast` makes a trip per step: rotate by 2 and combine, rotate by 1 and combine, distribute. Its result is
y + rot1(y) with y = x + rot2(x), and a rotation moves whole lanes, so rot1(y) = rot1(x) + rot3(x), each sum the same
operation on the same operands (add, max and min are commutative bit for bit). Here x is distributed first and its three
rotations are made side by side; the VXM then forms (x + rot2(x)) + (rot1(x) + rot3(x)) in two chained steps. The order
of the operations is that of the tree, so every bit of the result is.

softmax and layernorm are those of `softmax.py` and `layernorm.py` on this total, with the same operations in the same order."""
import numpy as np

from opentsp_tools.programs import numerics as nx
from opentsp_tools import stations
from opentsp_tools.programs.kernels.flow import Vec
from opentsp_tools.programs.kernels.reduce_bcast import DIST_MAP, MAP_WORD, ZERO_WORD

ROTATIONS = (2, 1, 3)
MAPS = (1, 2, 4)            # the map ids of the rotations: 1 and 2 are those of `reduce_bcast.load_maps`, 3 the Distribute map
PERMUTE, SELECT, DISTRIBUTE = 124, 125, 116
REDUCED, KEPT = 3, (0, 1, 2, 4)      # west quads of the reduced vector, and of it and its rotations once distributed


def load_third_map(k, t_load):
    """LoadMap of the rotation by 3 beside the maps of `reduce_bcast.load_maps`. Returns the first cycle it may be used."""
    p, b = k.p, k.b
    m = nx.rotation_map(p.vlanes, ROTATIONS[2], 4)
    planes = [(m & 255).astype(np.uint8)] + ([(m >> 8).astype(np.uint8)] if p.vlanes > 256 else [])
    word = MAP_WORD + 2
    for j, pl in enumerate(planes):
        k.extern_word(f"m2{j}", 2 + j, word, bytes(pl))
    vs = [b.read_for(t_load, "loadmap", PERMUTE, [2 + j], [word], "W", 24 + j, addr_text=[f"m2{j}"]) for j in range(len(planes))]
    mnem = "loadmapwide" if len(planes) > 1 else "loadmap"
    b.unit(PERMUTE, mnem, f"{mnem} {MAPS[2]:#x}, " + ", ".join(f"W:{24 + j}" for j in range(len(planes))), vs)
    return t_load + p.superlanes


def _read_plane(f, v, u, t, mnemonic, queue):
    """Byte plane u of the west Vec v on row W, to meet `mnemonic` dispatched at t on `queue`."""
    t_rd = f.b.read_cycle_for(t, mnemonic, queue, v.slices[u], "W")
    s = f.stream_for("W", 1, *stations.commit(f.p, t_rd, "read", v.slices[u], "W"))
    return f.b.read(t_rd, [v.slices[u]], [v.addr], "W", s)


def _move(f, op, queue, text, srcs, row):
    """One SXM instruction that turns the Values `srcs` into one stream of `row`: `text(stream)` is its text."""
    t = f.b.when(srcs[0], op, queue)
    s = f.stream_for(row, 1, *stations.commit(f.p, t, op, queue, row))
    return f.b.unit(queue, op, text(s), srcs, dst=(row, s, 1))[1]


def total(f, op, v, ready, chain=False):
    """`op` (add, max, min) of the f32 Vec or Value v over each segment. `ready` is the first cycle at which every map may be used.
    VXM[0] reduces (`chain`: chained to v), VXM[1] to [3] combine. Returns the Value on row E, for the next operation to chain."""
    b, name = f.b, f"{op}.f32"
    x = f.store(f.vxm(0, f"reduce.{name}", [v], to="W", chain=(0,) if chain else ()), REDUCED, hemi="W")
    g_w, g_r = (stations.need_gap(f.p, q, "W", kind) for q, kind in ((x.slices[0], "write"), (DISTRIBUTE, "read")))
    t0 = max(ready, x.ready + g_r - g_w + f.p.timing("read")[0])
    parts = [Vec(list(range(4 * f.fold(q), 4 * f.fold(q) + 4)), f.addr("W", q, 1), 0, "W") for q in KEPT]

    def keep(part, u, value):
        t = b.write(value, [part.slices[u]], [part.addr])
        part.ready = max(part.ready, t + 1)

    # the permuter and the select take one stream per cycle: a rotation is a cycle per byte plane
    for r, m in enumerate(MAPS):
        for u in range(4):
            y = _read_plane(f, x, u, t0 + 4 * r + u, "distribute", DISTRIBUTE + u)
            y = _move(f, "distribute", DISTRIBUTE + u, lambda s, y=y: f"distribute {y.operand()}, {DIST_MAP:#x}, W:{s}", [y], "W")
            if r == 0:
                zero = b.read_for(b.when(y, "sxselect", SELECT), "sxselect", SELECT, [7], [ZERO_WORD], "W", f.stream("W", 1))
                keep(parts[0], u, _move(f, "sxselect", SELECT, lambda s: f"sxselect {', '.join([y.operand()] * 3)}, {zero.operand()}, E:{s}",
                                        [y, y, y, zero], "E"))
            keep(parts[r + 1], u, _move(f, "permute", PERMUTE, lambda s: f"permute {y.operand()}, {m:#x}, E:{s}", [y], "E"))
    f.k.last = max([f.k.last] + [part.ready - 1 for part in parts])
    same, by2, by1, by3 = parts
    t = max(f.bound(part, name, 88) for part in parts)
    while not (all(f.readable(part, t, name, 88) for part in parts) and b.t.free(89, t) and b.t.free(90, t)):
        t += 1
    return f.vxm(3, name, [f.vxm(1, name, [same, by2], at=t), f.vxm(2, name, [by1, by3], at=t)], chain=(0, 1))


def softmax(f, s, ready, e_quad, to="E", at=0):
    """Softmax of the Vec s, as `softmax.softmax`; the exponentials are kept on east quad `e_quad`. The first operation is at cycle
    `at` or later. Returns the result Value."""
    vx = f.read(s, max(at, f.bound(s, "reduce.max.f32", 88)), "reduce.max.f32", 88)
    e = f.vxm(5, "exp.f32", [f.vxm(4, "sub.f32", [s, total(f, "max", vx, ready)], chain=(1,))], chain=(0,))
    kept = f.store(e, e_quad)
    sums = total(f, "add", e, ready, chain=True)
    r = f.vxm(7, "rsqrt.f32", [f.vxm(6, "mul.f32", [sums, sums], chain=(0, 1))], chain=(0,))
    return f.vxm(8, "mul.f32", [kept, r], chain=(1,), to=to)


def layernorm(f, x, gamma, beta, inv_n, eps, ready, quad=1, to="E", at=0):
    """LayerNorm of the Vec x, as `layernorm.layernorm`; the centred values are kept on east quad `quad`. The first operation is at
    cycle `at` or later. Returns the result Value."""
    vx = f.read(x, max(at, f.bound(x, "reduce.add.f32", 88)), "reduce.add.f32", 88)
    mean = f.vxm(4, "mul.f32", [total(f, "add", vx, ready), inv_n], chain=(0,))
    d = f.vxm(5, "sub.f32", [x, mean], chain=(1,))
    centred = f.store(d, quad)
    var = f.vxm(4, "mul.f32", [total(f, "add", f.vxm(6, "mul.f32", [d, d], chain=(0, 1)), ready, chain=True), inv_n], chain=(0,))
    r = f.vxm(7, "rsqrt.f32", [f.vxm(6, "add.f32", [var, eps], chain=(0,))], chain=(0,))
    scaled = f.vxm(9, "mul.f32", [f.vxm(8, "mul.f32", [centred, r], chain=(1,)), gamma], chain=(0,))
    return f.vxm(10, "add.f32", [scaled, beta], chain=(0,), to=to)
