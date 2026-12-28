"""Run unmodified computations from the pinned StableHLO interpreter tests."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from compiler_ir_evaluation import digest
from compiler_stable_fixtures import fixtures, judge


def trace_check(case, d, mode):
    if d["mode"] != mode or d["level"] != 1:
        return "wrong policy or stage"
    if mode == "mandatory" and any(r["optional"] or r["provider"] != "mandatory" for r in d["dispatch"]):
        return "optional work"
    history = d["trace"]
    if not history:
        return "empty trace"
    # Retain the lexical order and each result projection of the entry block.
    # Nested invocations may insert additional observations between them.
    entry = case["program"].split('sym_name = "main"', 1)[1].split('"func.return"', 1)[0]
    defs = re.findall(r'^    (%\d+)(?::(\d+))? = "([^"]+)"\(([^)]*)\)(.*)$', entry, re.M)
    values, cursor = {}, len(history)
    for name, arity, op, _, suffix in reversed(defs):
        count = int(arity or 1)
        if op == "func.call":
            op = re.search(r'callee = @([\w.]+)', suffix)[1]
        if op == "stablehlo.composite":
            op = re.search(r'decomposition = @([\w.]+)', suffix)[1]
        while cursor and history[cursor - 1]["op"] != op:
            cursor -= 1
        if not cursor:
            return "missing occurrence " + op
        cursor -= 1
        results = history[cursor]["results"]
        if len(results) != count:
            return f"wrong arity {name}"
        for i, result in enumerate(results):
            values[name + ("#" + str(i) if arity else "")] = result
    if d["outputs"] != [values.get(k) for k in case["bindings"]]:
        return "wrong result routing"
    if any(len(r["results"]) == 0 for r in history if r["op"].startswith("stablehlo.")):
        return "empty intermediate"
    return None


def run(case):
    if "checks" not in case:
        return case
    code = case["program"].encode()
    row = dict(id=case["id"], source=sha256(code).hexdigest(), upstream=case["upstream"],
               checks=case["checks"], bindings=case["bindings"], matched=False)
    for stage, cmd in [("import", [args.driver, "--format=stablehlo", "--entry=main"]),
                       ("legalize", [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"])]:
        r = subprocess.run(cmd, input=code, capture_output=True)
        if r.returncode:
            return dict(row, stage=stage, error=r.stderr.decode(errors="replace")[:450])
        code = r.stdout
    row["structured"] = sha256(code).hexdigest()
    for mode in ("mandatory", "selected"):
        env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
        p = subprocess.run([args.evaluator, feed, "."], input=code, env=env, capture_output=True, timeout=30)
        if p.returncode:
            return dict(row, stage=mode, error=p.stderr.decode(errors="replace")[:320], exit=p.returncode)
        d = json.loads(p.stdout)
        error = trace_check(case, d, mode)
        row[mode] = dict(trace=digest(d["trace"]), dispatch=digest(d["dispatch"]), outputs=d["outputs"],
                         visits=[v["op"] for v in d["trace"]])
        if error:
            return dict(row, stage="trace", error=error)
    if row["mandatory"] != row["selected"]:
        return dict(row, stage="dispatch", error="history or outputs changed")
    error = judge(args, case["checks"], row["mandatory"]["outputs"])
    if error:
        return dict(row, stage="judge", error=error)
    return dict(row, matched=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "evaluator", "report", "source", "tools"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--focus", nargs="+", help="Debug only, require the complete inventory for CTest.")
    args = p.parse_args()
    cases = list(fixtures(args))
    assert len(cases) == len(set(c["id"] for c in cases)) == 560
    assert sum("checks" in c for c in cases) == 502 and sum(len(c.get("checks", [])) for c in cases) == 513
    if args.focus:
        cases = [c for c in cases if c["id"] in args.focus or c["id"].split("/")[0] in args.focus]
        assert cases
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as pool:
        feed = Path(tmp) / "feed.json"
        feed.write_text("[]")
        rows = list(pool.map(run, cases))
    args.report.write_text(json.dumps(rows) + "\n")
    bad = [r for r in rows if r.get("matched") is False]
    failed = Counter(r["stage"] for r in bad)
    assert not bad, f"{len(bad)} StableHLO programs failed {dict(failed)} {bad[0]['id']} {bad[0]['error'][:100]}"
