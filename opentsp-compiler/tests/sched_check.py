"""L3 v0 end to end: L1 programs scheduled by tspc.sched, assembled, run on the ISS, compared BIT FOR BIT
with the L1 interpreter. Usage: sched_check.py TSPC_OPT OTS_ASM [--tspc-sched TSPC_SCHED] [program-name ...]"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tspc import iss, sched, sched_cpp, tile_interp  # noqa: E402
from tspc import tile_ref as T  # noqa: E402

V = "vector<320xf32>"
H = "vector<320xf16>"
PROGRAMS = {
    "vxm": (f"""module {{
  func.func @tile(%a: {V}, %b: {V}) -> ({V}, {H}) {{
    %c = arith.addf %a, %b : {V}
    %k = arith.constant dense<0.5> : {V}
    %d = arith.mulf %c, %k : {V}
    %e = math.exp %d : {V}
    %f = arith.truncf %e : {V} to {H}
    %g = arith.extf %f : {H} to {V}
    %r = math.rsqrt %g : {V}
    %t = math.tanh %r : {V}
    return %t, %f : {V}, {H}
  }}
}}""", {}),
    "matvec": (f"""module {{
  tsp_tile.resident @w : tensor<320x768xf16> role "weight" arg 0
  tsp_tile.resident @b : tensor<768xf32> role "weight" arg 1
  func.func @tile(%x: {V}) -> ({V}) {{
    %x16 = arith.truncf %x : {V} to {H}
    %y0 = tsp_tile.matvec @w[0 len 160, 320 len 320], %x16 : {H} -> {V}
    %y1 = tsp_tile.matvec @w[160 len 128, 320 len 320], %x16 : {H} -> {V}
    %bias = tsp_tile.load @b[0, 320 len 320] : {V}
    %s = arith.addf %y0, %bias : {V}
    %m = arith.constant dense<[{", ".join(["true"] * 100 + ["false"] * 220)}]> : vector<320xi1>
    %z = arith.constant dense<0.0> : {V}
    %sel = arith.select %m, %s, %y1 : vector<320xi1>, {V}
    %u = arith.maxnumf %sel, %z : {V}
    return %u : {V}
  }}
}}""", {"w": lambda rng: (rng.standard_normal((320, 768)) * 0.05).astype(np.float16),
        "b": lambda rng: rng.standard_normal(768).astype(np.float32)}),
    "sxm": (f"""module {{
  func.func @tile(%a: {V}) -> ({V}, {V}, {V}, {V}) {{
    %s1 = tsp_tile.shift %a by 160 : {V}
    %s2 = tsp_tile.shift %a by -16 : {V}
    %r = tsp_tile.reduce "add" %a : {V}
    %d = tsp_tile.distribute_first %a : {V}
    %rb = tsp_tile.reduce_bcast "add" %a : {V}
    %mx = tsp_tile.reduce_bcast "max" %a : {V}
    %t = arith.addf %s1, %s2 : {V}
    return %t, %r, %d, %rb : {V}, {V}, {V}, {V}
  }}
}}""", {}),
    "dyn": (f"""module {{
  tsp_tile.resident @w : tensor<160x320xf16> role "weight" arg 0
  func.func @tile(%p0: {V}, %p1: {V}, %x: {V}) -> ({V}, {V}, {V}, {V}, {V}) {{
    %h0 = arith.truncf %p0 : {V} to {H}
    %h1 = arith.truncf %p1 : {V} to {H}
    %e0 = arith.constant ONEHOT3 : {H}
    %e1 = arith.constant ONEHOT250 : {H}
    %y0 = tsp_tile.matvec_dyn [{", ".join(["%h0"] * 8 + ["%h1"] * 8 + ["%h0"] * 4)}], %e0 : ({", ".join([H] * 20)}), {H} -> {V}
    %y1 = tsp_tile.matvec_dyn [{", ".join(["%h0"] * 8 + ["%h1"] * 8 + ["%h0"] * 4)}], %e1 : ({", ".join([H] * 20)}), {H} -> {V}
    %x16 = arith.truncf %x : {V} to {H}
    %m0 = tsp_tile.matvec @w[0 len 160, 0 len 320], %x16 : {H} -> {V}
    %m1 = tsp_tile.matvec @w[0 len 160, 0 len 320], %h0 : {H} -> {V}
    %s = arith.addf %y0, %y1 : {V}
    return %s, %y0, %y1, %m0, %m1 : {V}, {V}, {V}, {V}, {V}
  }}
}}""".replace("ONEHOT3", "ONEHOT_3").replace("ONEHOT250", "ONEHOT_250"),
            {"w": lambda rng: (rng.standard_normal((160, 320)) * 0.05).astype(np.float16)}),
    "pool": (f"""module {{
  tsp_tile.resident @kpool : tensor<256x768xf16> role "state" arg 0
  tsp_tile.resident @vpool : tensor<256x768xf16> role "state" arg 1
  func.func @tile(%x: {V}, %slot: i32) -> ({V}, {V}, {V}) {{
    %x16 = arith.truncf %x : {V} to {H}
    tsp_tile.write_row %x16, @kpool[%slot, 320 len 320] : {H}
    tsp_tile.write_row %x16, @vpool[%slot, 640 len 128] : {H}
    %y = tsp_tile.matvec @kpool[160 len 96, 320 len 320], %x16 : {H} -> {V}
    %v = tsp_tile.load @vpool[200, 640 len 128] : {H}
    %w = tsp_tile.load @vpool[7, 640 len 128] : {H}
    %v32 = arith.extf %v : {H} to {V}
    %w32 = arith.extf %w : {H} to {V}
    return %y, %v32, %w32 : {V}, {V}, {V}
  }}
}}""", {"kpool": lambda rng: (rng.standard_normal((256, 768)) * 0.3).astype(np.float16),
        "vpool": lambda rng: (rng.standard_normal((256, 768)) * 0.3).astype(np.float16)}),
}
for _n, (_t, _r) in list(PROGRAMS.items()):
    for _i in (3, 250):
        _t = _t.replace(f"ONEHOT_{_i}", "dense<[" + ", ".join(["1.0" if _j == _i else "0.0" for _j in range(320)]) + "]>")
    PROGRAMS[_n] = (_t, _r)


def to_generic(text, tspc_opt):
    return subprocess.run([tspc_opt, "--mlir-print-op-generic", "-"], input=text, check=True, capture_output=True, text=True).stdout


def install_image(W, rows, cols):
    """The words of a 160 x 320 block in install layout: [(slice index in group, word offset, plane bytes)]."""
    out = []
    for r in range(rows):
        j, i = divmod(r, 8)
        row = np.zeros(320, np.float16)
        row[:cols] = W[r]
        lo, hi = iss.planes(row)
        out += [(2 * i, j, lo), (2 * i + 1, j, hi)]
    return out


def run(name, tspc_opt, asm, tspc_sched=None):
    text, res_fns = PROGRAMS[name]
    rng = np.random.default_rng(7)
    residents = {k: f(rng) for k, f in res_fns.items()}
    l1 = to_generic(text, tspc_opt)
    s = sched_cpp.Scheduler(tspc_sched, asm) if tspc_sched else sched.Scheduler()
    prog = s.run(l1)
    ots, text_words = (s.paged()[:2]) if tspc_sched else (prog.ots(), [])
    args = []
    m = iss.Machine()
    SLOT = 200
    for i, h in s.args:
        if h is None:
            args.append(SLOT)
            continue
        v = rng.standard_normal(320).astype(np.float32 if h.dtype == "f32" else np.float16)
        args.append(v)
        m.write_vec(h.slices, h.addr, v)
    for kind, key, h, payload in prog.preload:
        if kind == "const":
            m.write_vec(h.slices, h.addr, payload.astype(np.float32 if h.dtype == "f32" else np.float16))
        elif kind == "bytes":
            for k, data in enumerate(payload):
                m.write_words(h.slices[k], h.addr, data)
        elif kind == "vec":
            sym, row, col, lanes, dt = key
            tab = residents[sym] if residents[sym].ndim == 2 else residents[sym][None]
            m.write_vec(h.slices, h.addr, T.vec(tab[row, col:col + lanes], dt))
        elif kind == "block":
            sym, row, rows, col, cols = key
            g, base = h
            for k, j, data in install_image(residents[sym][row:row + rows, col:col + cols], rows, cols):
                m.write_words(g[k], base + j, data)
    # pools: initial contents in their layouts, and the runtime maps of this step's slot
    for sym, P in s.pools.items():
        tab = residents[sym]
        for k, (pair, base, _) in P["v"].items():
            for r in range(P["rows"]):
                m.write_vec(pair, base + r, T.vec(tab[r, 320 * k:320 * k + min(320, P["cols"] - 320 * k)], "f16"))
        for k, (g, bases, sink, _) in P["k"].items():
            for b0, base in bases.items():
                rows = min(160, P["rows"] - b0)
                for kk, j, data in install_image(tab[b0:b0 + rows, 320 * k:320 * k + min(320, P["cols"] - 320 * k)], rows, min(320, P["cols"] - 320 * k)):
                    m.write_words(g[kk], base + j, data)
    for sl, addr, data in s.map_words(SLOT):
        m.write_words(sl, addr, data)
    for sl, addr, data in text_words:
        m.write_words(sl, addr, data)
    out = m.run(iss.assemble(ots, asm))
    got = [m.read_vec(h.slices, h.addr, np.float32 if h.dtype == "f32" else np.float16) for h in s.results]
    after = {k: v.copy() for k, v in residents.items()}
    want = tile_interp.run(l1, after, args)
    same = all(np.array_equal(g.view(np.uint8), w.view(np.uint8)) for g, w in zip(got, want))
    for sym, P in s.pools.items():                      # the pools after the step
        for k, (pair, base, _) in P["v"].items():
            n = min(320, P["cols"] - 320 * k)
            for r in range(P["rows"]):
                if not np.array_equal(m.read_vec(pair, base + r, np.float16)[:n].view(np.uint16), after[sym][r, 320 * k:320 * k + n].view(np.uint16)):
                    print(f"  V pool {sym} row {r} chunk {k} differs")
                    same = False
        for k, (g, bases, sink, _) in P["k"].items():
            n = min(320, P["cols"] - 320 * k)
            for b0, base in bases.items():
                for r in range(min(160, P["rows"] - b0)):
                    j, i = divmod(r, 8)
                    lo, hi = m.chip.read_words(g[2 * i], base + j, 1), m.chip.read_words(g[2 * i + 1], base + j, 1)
                    row = iss.from_planes([lo, hi], np.float16)[:n]
                    if not np.array_equal(row.view(np.uint16), after[sym][b0 + r, 320 * k:320 * k + n].view(np.uint16)):
                        print(f"  K pool {sym} row {b0 + r} chunk {k} differs")
                        same = False
    print(f"{name} [{'c++' if tspc_sched else 'python'}]: last cycle {prog.last}, ISS cycles {out[1]}, ops {dict(s.stats)}; "
          f"ISS == L1 interpreter: {same}")
    if not same:
        for g, w in zip(got, want):
            bad = np.flatnonzero(g.view(np.uint8 if g.dtype == np.float16 else np.uint32) != w.view(np.uint8 if w.dtype == np.float16 else np.uint32))
            print("  differing lanes:", bad[:10], g[bad[:5]], w[bad[:5]])
    return same


if __name__ == "__main__":
    argv = sys.argv[1:]
    cpp = None
    if "--tspc-sched" in argv:
        i = argv.index("--tspc-sched")
        cpp = argv[i + 1]
        del argv[i:i + 2]
    names = argv[2:] or list(PROGRAMS)
    ok = all([run(n, argv[0], argv[1], cpp) for n in names])
    sys.exit(0 if ok else 1)
