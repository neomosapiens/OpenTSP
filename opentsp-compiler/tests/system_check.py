"""Full-system check: the whole GPT-2 decoder placed on as many chips as it needs (tspc-sched --system), run by the generic runtime
(tspc.runtime) on OpenTSP's lock-step multi-chip ISS, one token at a time.

Per step, the logits must be BIT-IDENTICAL to the L1 interpreter's, and after the last step every KV pool (on
whichever chip holds it) too. The same programs run at the shortest and the longest link latency and under
per-transfer jitter (`--latency`), with identical results: the C2C receives do not depend on the latency.

usage: system_check.py --model .../gpt2 --tspc-opt TSPC_OPT --tspc-sched TSPC_SCHED --asm OTS_ASM
                             [--tokens ...] [--latency 209,228,jitter:7] [--no-interp]
"""
import tempfile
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
import decoder_check as dec  # noqa: E402
import tile_twin_check as twin  # noqa: E402
from tspc import runtime, tile_interp, timing  # noqa: E402


def system_options(spec):
    if spec == "nominal":
        return {}
    if spec.startswith("jitter:"):
        return dict(link_jitter_seed=int(spec.split(":")[1]))
    return dict(link_latency=int(spec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--tokens", default="464,3290,286,4881,318,6342,13,383")
    ap.add_argument("--prompt", default="", help="tokenized with the model's tokenizer (instead of --tokens)")
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--latency", default="209,228,jitter:7")
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "b2"))
    ap.add_argument("--window", type=int, default=0, help="paged attention: P.V over this many pages per row")
    ap.add_argument("--rows", type=int, default=1, help="rows per wave (R): consecutive tokens of the prompt per step")
    ap.add_argument("--budget", type=float, default=1.0, help="scale of the chips' SRAM budget (< 1: more chips, e.g. two nodes)")
    ap.add_argument("--identity-order", action="store_true", help="stage i on chip i (transfers across nodes relay)")
    ap.add_argument("--groups", type=int, default=1, help="row groups pipelined through the chips (tspc-sched --groups)")
    ap.add_argument("--profile", default="ref", help="the OpenTSP profile (machine description): ref, mini, test/sl8, ...")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from tspc import machine
    machine.use(a.profile)
    S = a.slots
    toks = dec.tokens_of(a.model, a)
    PAGES = [9, 2, 14, 5, 11, 0, 7, 13, 3, 15, 6, 1, 10, 4, 12, 8]     # a scattered page table
    slot_of = lambda p: PAGES[p // 16 % len(PAGES)] * 16 + p % 16 if S == 256 else S - 1 - p  # noqa: E731
    os.makedirs(a.work, exist_ok=True)
    stamp = {}
    t0 = time.time()
    dec.WINDOW = a.window
    s, l1 = dec.lower(a.model, a.tspc_opt, S, a.rows, a.window)
    src = os.path.join(a.work, "decoder.l1.mlir")
    open(src, "w").write(l1)
    stamp["lower_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    man_path = os.path.join(a.work, "decoder.json")
    subprocess.run([a.tspc_sched, "--system", src, "-o", os.path.join(a.work, "decoder"), "--manifest", man_path,
                    "--ots-asm", a.asm, f"--budget={a.budget}", f"--machine={a.profile}"] + (["--identity-order"] if a.identity_order else []) + [f"--groups={a.groups}"], check=True)
    stamp["tspc_sched_s"] = round(time.time() - t0, 1)
    man = json.load(open(man_path))
    res0, embed = dec.residents_of(a.model, s, S)

    # the reference: the L1 interpreter, step by step
    t0 = time.time()
    ref_res = {k: v.copy() for k, v in res0.items()}
    R = a.rows
    waves = [[(toks[p], p) for p in range(w, min(w + R, len(toks)))] for w in range(0, len(toks), R)]
    waves = [w for w in waves if len(w) == R]          # whole waves only
    want = []
    for w in waves:
        args, _ = dec.wave_args(s, embed, w, slot_of)
        want.append(tile_interp.run(l1, ref_res, args))
    stamp["interp_s"] = round(time.time() - t0, 1)

    runs = []
    for spec in a.latency.split(","):
        t0 = time.time()
        rt = runtime.Runtime(man, {k: v.copy() for k, v in res0.items()}, a.asm, **system_options(spec))
        load_s = time.time() - t0
        run_cycles = timing.calibrate(rt)          # the timing table's ISS-measured run (padding rows only)
        same, cycles, tokens = [], [], []
        t1 = time.time()
        for k, w in enumerate(waves):
            args, slots = dec.wave_args(s, embed, w, slot_of)
            got, cyc = rt.step(args, slots)
            same.append(all(np.array_equal(g.view(np.uint32), x.view(np.uint32)) for g, x in zip(got, want[k])))
            cycles.append(cyc)
            per = len(got) // R
            tokens += [int(twin.from_vecs(got[r * per:(r + 1) * per], s.vocab).argmax()) for r in range(R)]
        pools = rt.pools()
        pools_same = all(np.array_equal(pools[k].view(np.uint16), ref_res[k].view(np.uint16)) for k in pools)
        runs.append(dict(latency=spec, rows=R, groups=a.groups, window=a.window, patch_sites=rt.patched, steps_bit_identical=sum(same), of=len(same), pools_bit_identical=bool(pools_same),
                         pools=len(pools), cycles_per_step=cycles[-1], greedy_tokens=tokens,
                         timing_table=dict(schedule_end=man["timing_table"]["schedule_end"], run_cycles=run_cycles,
                                           runs_equal_table=sum(c == run_cycles for c in cycles), of=len(cycles)),
                         load_s=round(load_s, 1), run_s=round(time.time() - t1, 1)))
        print(json.dumps(runs[-1]), flush=True)
    report = dict(model=os.path.basename(a.model), profile=a.profile, chips=man["chips"], budget=a.budget, stage_chips=man["stage_chips"],
                  cuts=man["cuts"], transfers=man["transfers"], transferred_planes=man["transferred_planes"],
                  plane_hops=man["plane_hops"], placement_attempts=man["placement_attempts"],
                  instructions=[c["instructions"] for c in man["chip"]], last_cycle=[c["last"] for c in man["chip"]],
                  text_blocks=[c.get("text_blocks") for c in man["chip"]], compile=man["timing"], runs=runs, seconds=stamp)
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    ok = all(r["steps_bit_identical"] == r["of"] and r["pools_bit_identical"] for r in runs)
    print("SYSTEM BIT-IDENTICAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
