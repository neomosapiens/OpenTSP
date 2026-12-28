"""Scheduler diff: the C++ L3 (tspc-sched) against its oracle, the Python prototype (tspc/sched.py).

On the same L1 input both must emit the same unpaged text, line for line, and the same homes, preloads and pool
layouts. Programs: the micro programs of sched_check.py and one GPT-2 layer (--model).

usage: sched_diff.py TSPC_OPT TSPC_SCHED [--model .../gpt2] [program-name ...]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import sched_check  # noqa: E402
from tspc import sched  # noqa: E402


def cpp(l1, tspc_sched):
    with tempfile.TemporaryDirectory() as d:
        src, ots, man = (os.path.join(d, n) for n in ("l1.mlir", "p.ots", "m.json"))
        open(src, "w").write(l1)
        t0 = time.time()
        subprocess.run([tspc_sched, src, "-o", ots, "--manifest", man, "--unpaged"], check=True)
        return open(ots).read(), json.load(open(man)), time.time() - t0


def compare(name, l1, tspc_sched):
    t0 = time.time()
    s = sched.Scheduler()
    prog = s.run(l1)
    t_py = time.time() - t0
    want = prog.ots()
    got, man, t_cpp = cpp(l1, tspc_sched)
    ok = got == want
    if not ok:
        a, b = want.splitlines(), got.splitlines()
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print(f"  {name}: first difference at line {i} of {len(a)} (python) / {len(b)} (c++)")
        for k in range(max(0, i - 3), min(i + 3, max(len(a), len(b)))):
            print(f"    py : {a[k] if k < len(a) else ''}\n    c++: {b[k] if k < len(b) else ''}")
    homes_ok = [(i, None if h is None else (list(h.slices), h.addr, h.dtype)) for i, h in s.args] == \
        [(a["index"], None if a["home"] is None else (a["home"]["slices"], a["home"]["addr"], a["home"]["dtype"])) for a in man["args"]]
    homes_ok &= [(list(h.slices), h.addr, h.dtype) for h in s.results] == [(r["slices"], r["addr"], r["dtype"]) for r in man["results"]]
    stats_ok = dict(s.stats) == man["stats"]
    print(f"{name}: text {'identical' if ok else 'DIFFERS'} ({len(want.splitlines())} lines), homes {'ok' if homes_ok else 'DIFFER'}, "
          f"stats {'ok' if stats_ok else 'DIFFER ' + str(dict(s.stats)) + ' vs ' + str(man['stats'])}; "
          f"python {t_py:.2f} s, c++ {t_cpp:.2f} s (schedule {man['timing']['schedule_s']:.3f} s)")
    return ok and homes_ok and stats_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tspc_opt")
    ap.add_argument("tspc_sched")
    ap.add_argument("--model", default="")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    ok = True
    for n in a.names or list(sched_check.PROGRAMS):
        if n == "layer":
            continue
        ok &= compare(n, sched_check.to_generic(sched_check.PROGRAMS[n][0], a.tspc_opt), a.tspc_sched)
    if a.model and (not a.names or "layer" in a.names):
        from opentsp_models.decoder_module import layer_module
        from opentsp_models.spec import from_hf
        s_ = from_hf(a.model)
        l1 = subprocess.run([a.tspc_opt, "--tspc-lower-general=machine=ref", "--mlir-print-op-generic", "-"], input=layer_module(s_, 1, 16, 256),
                            check=True, capture_output=True, text=True).stdout
        ok &= compare("layer", l1, a.tspc_sched)
    print("ALL IDENTICAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
