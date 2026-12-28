"""Single-layer end-to-end check: one GPT-2 small layer, one row, one chip.

StableHLO (L0, tspc.frontend) -> tspc-opt --tspc-lower-general=machine=ref (L1) -> tspc.sched (L3 v0) -> paging (OpenTSP's pager)
-> ots-asm -> OpenTSP ISS. One decode step at position n (slot S - 1 - n) from KV pools that hold the earlier tokens
(computed by the tile twin), real weights of layer `--layer`. The ISS output and both pools after the step must be
BIT-IDENTICAL to the L1 interpreter's.

usage: layer_check.py --model .../gpt2 --tspc-opt TSPC_OPT --asm OTS_ASM [--pos 7] [--tspc-sched TSPC_SCHED]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tile_twin_check as twin  # noqa: E402
from sched_check import install_image  # noqa: E402
from tspc import iss, paging, sched, sched_cpp, tile_interp  # noqa: E402
from tspc import tile_ref as T  # noqa: E402
from opentsp_models.decoder_module import layer_module  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--tokens", default="464,3290,286,4881,318,6342,13,383")
    ap.add_argument("--pos", type=int, default=7)
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--out", default="")
    ap.add_argument("--tspc-sched", default="", help="the C++ L3 (default: the Python prototype)")
    ap.add_argument("--sched-arg", action="append", default=[], help="extra tspc-sched flags (e.g. --chain)")
    a = ap.parse_args()
    s_ = from_hf(a.model)
    S, n = a.slots, a.pos
    toks = [int(t) for t in a.tokens.split(",")]
    slot_of = lambda p: S - 1 - p             # noqa: E731
    stamp = {}
    t0 = time.time()
    l1 = subprocess.run([a.tspc_opt, "--tspc-lower-general=machine=ref", "--mlir-print-op-generic", "-"], input=layer_module(s_, 1, S // 16, S),
                        check=True, capture_output=True, text=True).stdout
    stamp["lower_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    if a.tspc_sched:                          # the C++ L3: schedule + page in one tool
        sc = sched_cpp.Scheduler(a.tspc_sched, a.asm, extra=a.sched_arg)
        prog = sc.run(l1)
        ots, text_words, nblocks = sc.paged()
        stamp["tspc_sched_s"] = round(time.time() - t0, 2)
        stamp.update({k: round(v, 3) for k, v in sc.timing.items()})
        n_insns = prog.instructions
    else:                                     # the Python prototype + OpenTSP's pager
        sc = sched.Scheduler()
        prog = sc.run(l1)
        stamp["schedule_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        ots, text_words, nblocks = paging.page(sc)
        stamp["page_s"] = round(time.time() - t0, 1)
        n_insns = sum(len(v) for v in prog.bundles.values())
    t0 = time.time()
    elf = iss.assemble(ots, a.asm)
    stamp["assemble_s"] = round(time.time() - t0, 1)
    # the state before the step: the twin over tokens 0..n-1 (layer 0)
    P = twin.gpt2_params(a.model, s_)
    L = P["layers"][0]
    Kp, Vp = np.zeros((S, s_.kv_dim), np.float16), np.zeros((S, s_.kv_dim), np.float16)
    for pos in range(n):
        x = twin.to_vecs(P["wte"][toks[pos]].astype(np.float32) + P["wpe"][pos].astype(np.float32))
        xn = twin.layernorm(x, *L["ln1"], s_.norm_eps, s_.hidden)
        k, v = twin.linear(L["wk"], L["bk"], xn), twin.linear(L["wv"], L["bv"], xn)
        Kp[slot_of(pos)] = twin.from_vecs([T.to_f16(t) for t in k], s_.kv_dim)
        Vp[slot_of(pos)] = twin.from_vecs([T.to_f16(t) for t in v], s_.kv_dim)
    res = dict(ln1_g=L["ln1"][0], ln1_b=L["ln1"][1], ln2_g=L["ln2"][0], ln2_b=L["ln2"][1],
               wqkv=np.concatenate([L["wq"], L["wk"], L["wv"]]), bqkv=np.concatenate([L["bq"], L["bk"], L["bv"]]),
               wo=L["wo"], bo=L["bo"], wup=L["wu"], bup=L["bu"], wdown=L["wd"], bdown=L["bd"], kpool=Kp.copy(), vpool=Vp.copy())
    x = twin.to_vecs(P["wte"][toks[n]].astype(np.float32) + P["wpe"][n].astype(np.float32))
    mask = np.full(T.VL, -np.inf, np.float32)
    for p_ in range(n + 1):
        mask[slot_of(p_)] = 0
    args = list(x) + [mask, slot_of(n)]
    # the machine
    m = iss.Machine()
    for i, h in sc.args:
        if h is not None:
            m.write_vec(h.slices, h.addr, args[i])
    for kind, key, h, payload in prog.preload:
        if kind == "const":
            m.write_vec(h.slices, h.addr, payload.astype(np.float32 if h.dtype == "f32" else np.float16))
        elif kind == "bytes":
            for k_, data in enumerate(payload):
                m.write_words(h.slices[k_], h.addr, data)
        elif kind == "vec":
            sym, row, col, lanes, dt = key
            tab = res[sym] if res[sym].ndim == 2 else res[sym][None]
            m.write_vec(h.slices, h.addr, T.vec(tab[row, col:col + lanes], dt))
        elif kind == "block":
            sym, row, rows, col, cols = key
            g, base = h
            for kk, j, data in install_image(res[sym][row:row + rows, col:col + cols], rows, cols):
                m.write_words(g[kk], base + j, data)
    for sym, Pl in sc.pools.items():
        tab = res[sym]
        for k_, (pair, base, _) in Pl["v"].items():
            for r in range(Pl["rows"]):
                m.write_vec(pair, base + r, T.vec(tab[r, 320 * k_:320 * k_ + min(320, Pl["cols"] - 320 * k_)], "f16"))
        for k_, (g, bases, sink, _) in Pl["k"].items():
            for b0, base in bases.items():
                rows = min(160, Pl["rows"] - b0)
                cols = min(320, Pl["cols"] - 320 * k_)
                for kk, j, data in install_image(tab[b0:b0 + rows, 320 * k_:320 * k_ + cols], rows, cols):
                    m.write_words(g[kk], base + j, data)
    for sl, addr, data in sc.map_words(slot_of(n)) + text_words:
        m.write_words(sl, addr, data)
    t0 = time.time()
    out = m.run(elf)
    stamp["iss_s"] = round(time.time() - t0, 1)
    got = [m.read_vec(h.slices, h.addr, np.float32) for h in sc.results]
    after = {k: v.copy() for k, v in res.items()}
    t0 = time.time()
    want = tile_interp.run(l1, after, args)
    stamp["interp_s"] = round(time.time() - t0, 1)
    same_out = all(np.array_equal(g.view(np.uint32), w.view(np.uint32)) for g, w in zip(got, want))
    pools_ok = True
    for sym, Pl in sc.pools.items():
        for k_, (pair, base, _) in Pl["v"].items():
            nn = min(320, Pl["cols"] - 320 * k_)
            for r in range(Pl["rows"]):
                pools_ok &= np.array_equal(m.read_vec(pair, base + r, np.float16)[:nn].view(np.uint16), after[sym][r, 320 * k_:320 * k_ + nn].view(np.uint16))
        for k_, (g, bases, sink, _) in Pl["k"].items():
            nn = min(320, Pl["cols"] - 320 * k_)
            for b0, base in bases.items():
                for r in range(min(160, Pl["rows"] - b0)):
                    j, i = divmod(r, 8)
                    row = iss.from_planes([m.chip.read_words(g[2 * i], base + j, 1), m.chip.read_words(g[2 * i + 1], base + j, 1)], np.float16)[:nn]
                    pools_ok &= np.array_equal(row.view(np.uint16), after[sym][b0 + r, 320 * k_:320 * k_ + nn].view(np.uint16))
    report = dict(layer=0, pos=n, slots=S, l1_ops=l1.count("\n"), cycles_scheduled=prog.last, iss_cycles=int(out[1]),
                  impl="c++" if a.tspc_sched else "python", instructions=n_insns, text_blocks=nblocks, ops=dict(sc.stats),
                  outputs_bit_identical=bool(same_out), pools_bit_identical=bool(pools_ok), seconds=stamp)
    print(json.dumps(report, indent=1))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    return 0 if same_out and pools_ok else 1


if __name__ == "__main__":
    sys.exit(main())
