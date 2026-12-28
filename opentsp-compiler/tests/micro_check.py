"""A micro program through every functional unit, for any OpenTSP profile (the profile matrix's check on machines
too small for a whole decoder layer, e.g. mini: 16 lanes, 256 words per slice).

The L1 program (generated for the machine's VL and f16 MXM block rows BR):
  MXM    y  = matvec(W rows 0..BR) x16 + shift(matvec(W rows BR..2BR) x16, BR)   (two blocks packed, as the lowering)
  VXM    s  = y * y;  m = reduce_bcast(add, s) * (1/VL);  r = rsqrt(m + eps);  n = y * r
  VXM    e  = exp(n - reduce_bcast(max, n));  z = select(lanes < VL/2, e, n)
  SXM    p  = permute(z, reverse);  d = distribute_first(p);  q = shift(d, -1)
  MXM    u  = matvec_dyn([trunc(p), trunc(d)], trunc(z))                          (weights installed from streams)
  MEM    write_row(trunc(n), kpool[slot]);  k = load(kpool[3])                     (a state pool at a runtime row)
  return n, e, z, p, d, q, u, k
Checked: every result and the pool, ISS against the L1 interpreter, bit for bit, at two link latencies.

usage: micro_check.py --profile mini --tspc-opt TSPC_OPT --tspc-sched TSPC_SCHED --asm OTS_ASM [--work DIR]
"""
import tempfile
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tspc import machine, runtime, tile_interp, timing  # noqa: E402


def program(VL, BR, S):
    f, h = f"vector<{VL}xf32>", f"vector<{VL}xf16>"
    rev = ", ".join(str(VL - 1 - i) for i in range(VL))
    two = 2 * BR <= VL
    lines = [
        "module {",
        f"  tsp_tile.resident @W : tensor<{2 * BR if two else BR}x{VL}xf16> role \"weight\" arg 1",
        f"  tsp_tile.resident @kpool : tensor<{S}x{VL}xf16> role \"state\" arg 2",
        f"  func.func @tile(%x: {f}, %slot: i32) -> ({f}, {f}, {f}, {f}, {f}, {f}, {f}, {h}) {{",
        f"    %x16 = arith.truncf %x : {f} to {h}",
        f"    %y0 = tsp_tile.matvec @W [0 len {BR}, 0 len {VL}], %x16 : {h} -> {f}",
    ]
    if two:
        lines += [f"    %y1 = tsp_tile.matvec @W [{BR} len {BR}, 0 len {VL}], %x16 : {h} -> {f}",
                  f"    %y1s = tsp_tile.shift %y1 by {BR} : {f}",
                  f"    %y = arith.addf %y0, %y1s : {f}"]
    else:
        lines += [f"    %y = arith.addf %y0, %y0 : {f}"]
    lines += [
        f"    %s = arith.mulf %y, %y : {f}",
        f"    %sum = tsp_tile.reduce_bcast \"add\" %s : {f}",
        f"    %inv = arith.constant dense<{1.0 / VL:.9e}> : {f}",
        f"    %m = arith.mulf %sum, %inv : {f}",
        f"    %eps = arith.constant dense<1.000000e-06> : {f}",
        f"    %me = arith.addf %m, %eps : {f}",
        f"    %r = math.rsqrt %me : {f}",
        f"    %n = arith.mulf %y, %r : {f}",
        f"    %mx = tsp_tile.reduce_bcast \"max\" %n : {f}",
        f"    %nm = arith.subf %n, %mx : {f}",
        f"    %e = math.exp %nm : {f}",
        f"    %mask = arith.constant dense<[{', '.join('true' if i < VL // 2 else 'false' for i in range(VL))}]> : vector<{VL}xi1>",
        f"    %z = arith.select %mask, %e, %n : vector<{VL}xi1>, {f}",
        f"    %p = tsp_tile.permute %z [{rev}] : {f}",
        f"    %d = tsp_tile.distribute_first %p : {f}",
        f"    %q = tsp_tile.shift %d by -1 : {f}",
        f"    %p16 = arith.truncf %p : {f} to {h}",
        f"    %d16 = arith.truncf %d : {f} to {h}",
        f"    %z16 = arith.truncf %z : {f} to {h}",
        f"    %u = tsp_tile.matvec_dyn [%p16, %d16], %z16 : ({h}, {h}), {h} -> {f}",
        f"    %n16 = arith.truncf %n : {f} to {h}",
        f"    tsp_tile.write_row %n16, @kpool [%slot, 0 len {VL}] : {h}",
        f"    %k = tsp_tile.load @kpool [3, 0 len {VL}] : {h}",
        f"    return %n, %e, %z, %p, %d, %q, %u, %k : {f}, {f}, {f}, {f}, {f}, {f}, {f}, {h}",
        "  }",
        "}",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="ref")
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "micro"))
    ap.add_argument("--slot", type=int, default=3)
    a = ap.parse_args()
    m = machine.use(a.profile)
    VL, BR, S = m.vlanes, m.f16_rows, 16
    work = os.path.join(a.work, a.profile.replace("/", "_"))
    os.makedirs(work, exist_ok=True)
    text = program(VL, BR, S)
    l1 = subprocess.run([a.tspc_opt, f"--tspc-machine={a.profile}", "--mlir-print-op-generic", "-"], input=text,
                        capture_output=True, text=True)
    if l1.returncode:
        print(text, l1.stderr)
        return 2
    src = os.path.join(work, "micro.l1.mlir")
    open(src, "w").write(l1.stdout)
    man_path = os.path.join(work, "micro.json")
    subprocess.run([a.tspc_sched, "--system", src, "-o", os.path.join(work, "micro"), "--manifest", man_path,
                    "--ots-asm", a.asm, f"--machine={a.profile}"], check=True)
    rng = np.random.default_rng(0)
    rows = 2 * BR if 2 * BR <= VL else BR
    res0 = {"W": (rng.standard_normal((rows, VL)) * 0.1).astype(np.float16),
            "kpool": (rng.standard_normal((S, VL)) * 0.5).astype(np.float16)}
    x = (rng.standard_normal(VL)).astype(np.float32)
    ref_res = {k: v.copy() for k, v in res0.items()}
    want = tile_interp.run(l1.stdout, ref_res, [x, a.slot])
    man = json.load(open(man_path))
    runs = []
    for lat in (209, 228):
        rt = runtime.Runtime(man, {k: v.copy() for k, v in res0.items()}, a.asm, link_latency=lat)
        run_cycles = timing.calibrate(rt)
        got, cyc = rt.step([x, a.slot], [a.slot])
        same = [np.array_equal(g.view(np.uint32 if g.dtype == np.float32 else np.uint16),
                               w.view(np.uint32 if w.dtype == np.float32 else np.uint16)) for g, w in zip(got, want)]
        pool = rt.pools()["kpool"]
        runs.append(dict(latency=lat, results_bit_identical=sum(same), of=len(same),
                         pool_bit_identical=bool(np.array_equal(pool.view(np.uint16), ref_res["kpool"].view(np.uint16))),
                         cycles=cyc, run_cycles=run_cycles))
    rep = dict(profile=a.profile, vlanes=VL, f16_rows=BR, chips=man["chips"], instructions=[c["instructions"] for c in man["chip"]],
               runs=runs)
    json.dump(rep, open(os.path.join(work, "micro_report.json"), "w"), indent=1)
    ok = all(r["results_bit_identical"] == r["of"] and r["pool_bit_identical"] and r["cycles"] == r["run_cycles"] for r in runs)
    print(f"{a.profile}: VL {VL}, BR {BR}, {man['chips']} chip(s), {sum(rep['instructions'])} instructions, "
          f"{runs[0]['cycles']} cycles: " + ("MICRO BIT-IDENTICAL" if ok else f"MISMATCH {runs}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
