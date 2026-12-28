"""Follow exported numeric options through bytecode, consumers and exact bypasses."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from compiler_export_numbers import Fill, archive, samples
from compiler_fx_execution import History, encode
from compiler_ir_evaluation import digest, tensor


class Expose(Fill):
    def forward(self, x):
        out = []
        for item in super().forward(x):
            inverse = torch.reciprocal(item)
            out.extend((item, inverse, inverse < 0))
        return tuple(out)


def exact(want, have):
    if want == have:
        return True
    if have.get("dtype") != "float64" or want.get("dtype") != "float64" or want["shape"] != have["shape"]:
        return False
    return all(np.isnan(np.frombuffer(bytes.fromhex(v["bytes"]), np.float64)).all() for v in (want, have))


def observe(key, values):
    x = torch.ones(2, dtype=torch.float64)
    module = Expose(values)
    graph = torch.export.export(module, (x,), strict=False)
    expected = [tensor(v.numpy()) for v in module(x)]
    history = History(graph)
    assert encode(history.run(x)) == expected
    trace = [v for step in history.rows for v in step["results"]]
    assert trace != expected  # The exporter emits all fills before any reciprocal.
    row = dict(id=key, expected=digest(expected), intermediates=digest(trace), matched=True)
    code = archive(graph)
    for command in ([args.driver, "--format=export"], [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]):
        r = subprocess.run(command, input=code, capture_output=True)
        if r.returncode:
            return dict(row, matched=False, stage=command[1], error=r.stderr.decode()[:220])
        code = r.stdout
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory) / "feed.json"
        p.write_text(json.dumps([tensor(x.numpy())]))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            r = subprocess.run([args.evaluator, str(p), "."], input=code, capture_output=True, env=env)
            if r.returncode:
                row[mode] = dict(exit=r.returncode, error=r.stderr.decode()[:200])
                row["matched"] = False
                continue
            d = json.loads(r.stdout)
            got = d["outputs"]
            results = [v for step in d["trace"] for v in step["results"]]
            wrong = [i for i, (w, a) in enumerate(zip(expected, got)) if not exact(w, a)]
            bad = [i for i, (w, a) in enumerate(zip(trace, results)) if not exact(w, a)]
            row[mode] = dict(observed=digest(got), wrong=wrong, wrong_intermediates=bad, visits=len(d["trace"]))
            row["matched"] &= (d["level"] == 1 and d["mode"] == mode and len(expected) == len(got)
                               and not wrong and not bad and len(trace) == len(results) and len(d["dispatch"]) == len(trace)
                               and [r["op"] for r in d["trace"]] == [r["op"] for r in history.rows]
                               and all(mode == "selected" or not s["optional"] and s["provider"] == "mandatory"
                                       for s in d["dispatch"]))
    row["matched"] &= row["mandatory"] == row["selected"]
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("driver", "opt", "evaluator", "report"):
        p.add_argument("--" + name, required=True)
    args = p.parse_args()
    rows = [observe(*case) for case in samples()]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 5 and not failed, f"export scalars, reciprocals or sign decisions changed {failed}"
