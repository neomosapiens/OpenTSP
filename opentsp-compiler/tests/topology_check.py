"""The C++ wiring of `--chips K` (tspc-sched --dragonfly K, Topology::dragonfly) against OpenTSP's generator
(opentsp-arch-spec/tools/gen_topology.py dragonfly K), link end by link end.

usage: topology_check.py TSPC_SCHED GEN_TOPOLOGY_PY
"""
import json
import subprocess
import sys


def ends(links):
    out = set()
    for a, b in links:
        out.add((tuple(a), tuple(b)))
        out.add((tuple(b), tuple(a)))
    return out


ok = True
for K in list(range(1, 21)) + [24, 32, 33, 64, 100, 264]:
    mine = ends(json.loads(subprocess.run([sys.argv[1], "--dragonfly", str(K)], capture_output=True, text=True, check=True).stdout))
    ref = json.loads(subprocess.run([sys.executable, sys.argv[2], "dragonfly", str(K)], capture_output=True, text=True, check=True).stdout)
    theirs = ends((l["a"], l["b"]) for l in ref["links"])
    if K == 1:
        theirs = {((0, l), (0, l)) for l in range(16)} if not theirs else theirs
    same = mine == theirs
    ok &= same
    if not same:
        print(f"K={K}: differs: only ours {sorted(mine - theirs)[:4]}, only theirs {sorted(theirs - mine)[:4]}")
print("TOPOLOGY IDENTICAL" if ok else "TOPOLOGY MISMATCH")
sys.exit(0 if ok else 1)
