"""Analyze where a placed program's cycles go.

Input: the op trace `tspc-sched --system` writes under TSPC_OPTRACE=path (one line per scheduled op: index, chip,
kind, symbol, result-safe cycle, chip's last cycle, operand producer:ready pairs) and the system manifest.

Output (JSON):
- the critical path from the last result back to the step's start, split into op kinds (an op's own time is its
  result's safe cycle minus its latest operand's ready cycle: issue, unit waits and pipeline latency) and chip-to-chip
  transfers (an operand's ready cycle on the consumer minus its producer's safe cycle on another chip);
- the same per layer (an op's layer: the `l<N>_` prefix of the latest weight or pool symbol in program order) and per
  stage;
- per chip: the active window (first op's operand ready -> last result), weight bytes (preloaded blocks), MXM ops;
- the step's end against the manifest's schedule_end.

usage: placement_cycle_breakdown.py TRACE MANIFEST [--out JSON]
"""
import argparse
import collections
import json
import re


def parse(path):
    ops = {}
    order = []
    with open(path) as f:
        head = f.readline().split()
        physical = [int(x) for x in head[head.index("physical") + 1:]]
        for line in f:
            p = line.split()
            i, c, kind, sym, safe, last = int(p[0]), int(p[1]), p[2], p[3], int(p[4]), int(p[5])  # last: instructions so far
            ins = []
            for t in p[6:]:
                a, b = t.rsplit(":", 1)
                ins.append((int(a), int(b)))
            ops[i] = (c, kind, sym, safe, last, ins)
            order.append(i)
    return physical, ops, order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("manifest")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    physical, ops, order = parse(a.trace)
    man = json.load(open(a.manifest))
    stage_of = {c: s for s, c in enumerate(physical)}
    # layer of each op (program order)
    layer, cur = {}, "pre"
    for i in sorted(ops):
        m = re.match(r"l(\d+)_", ops[i][2])
        if m:
            cur = int(m.group(1))
        elif ops[i][2] in ("wte", "lm_head", "lnf_g", "lnf_b"):
            cur = "head"
        layer[i] = cur
    # the critical path: from the latest-finishing op back through each op's latest operand
    end_op = max(ops, key=lambda i: ops[i][3])
    by_kind = collections.Counter()
    by_layer = collections.defaultdict(lambda: collections.Counter())
    by_stage = collections.defaultdict(lambda: collections.Counter())
    path_len, hops = 0, 0
    i = end_op
    total = ops[end_op][3]
    while True:
        c, kind, sym, safe, last, ins = ops[i]
        known = [(r, src) for src, r in ins if src in ops]
        start = max([r for _, r in ins] + [0])
        own = safe - start
        by_kind[kind] += own
        by_layer[layer[i]][kind] += own
        by_stage[stage_of[c]][kind] += own
        path_len += 1
        if not known:
            by_kind["(start)"] += start
            break
        r, src = max(known)
        if r < start:                       # the latest operand is not an op's (an argument / a constant)
            by_kind["(argument wait)"] += start - r
        sc, _, _, ssafe, _, _ = ops[src]
        if sc != c:
            hops += 1
            by_kind["c2c transfer"] += r - ssafe
            by_layer[layer[i]]["c2c transfer"] += r - ssafe
            by_stage[stage_of[c]]["c2c transfer"] += r - ssafe
        elif r != ssafe:
            by_kind["(same-chip copy)"] += r - ssafe
        i = src
    # per chip
    chips = []
    first = {}
    lastr = collections.Counter()
    nmx = collections.Counter()
    for i in order:
        c, kind, sym, safe, last, ins = ops[i]
        st = max([r for _, r in ins] + [0])
        first[c] = min(first.get(c, 1 << 40), st)
        lastr[c] = max(lastr[c], safe)
        if kind in ("tsp_tile.matvec", "tsp_tile.matvec_dyn"):
            nmx[c] += 1
    for c, ch in enumerate(man["chip"]):
        wb = sum(p.get("rows", 0) * p.get("cols", 0) * 2 for p in ch["preload"] if p.get("kind") == "block")
        syms = sorted({p.get("sym") for p in ch["preload"] if p.get("kind") == "block"})
        chips.append({"chip": c, "stage": stage_of.get(c), "start": first.get(c), "end": lastr[c],
                      "window": lastr[c] - first.get(c, 0), "weight_bytes_est": wb, "mxm_ops": nmx[c],
                      "instructions": ch["instructions"], "weights": syms[:3] + (["..."] if len(syms) > 3 else [])})
    rep = {"schedule_end": man.get("timing_table", {}).get("schedule_end"), "critical_path_end": total,
           "critical_path_ops": path_len, "critical_path_c2c_hops": hops,
           "critical_path_by_kind": dict(by_kind.most_common()),
           "critical_path_by_layer": {str(k): dict(v.most_common()) for k, v in by_layer.items()},
           "critical_path_by_stage": {str(k): sum(v.values()) for k, v in sorted(by_stage.items())},
           "chips": sorted(chips, key=lambda x: (x["stage"] is None, x["stage"]))}
    s = {k: v for k, v in rep.items() if k not in ("chips", "critical_path_by_layer")}
    print(json.dumps(s, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
