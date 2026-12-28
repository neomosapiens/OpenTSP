"""Check the upstream sections with manual inputs, probes or printed results."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from compiler_ir_evaluation import tensor
from compiler_stable_fixtures import fixtures, judge


def cases():
    required = {r["id"]: r["upstream"] for r in fixtures(args) if "requires" in r}
    for name in ("after_all", "api_input_arguments", "printing", "tuple_and_get_tuple_element", "probe"):
        path = args.source / "stablehlo/tests/interpret" / (name + ".mlir")
        raw = subprocess.check_output([args.tools / "stablehlo-opt", path, "--mlir-print-op-generic",
                                       "--split-input-file"], text=True)
        for i, block in enumerate(raw.split("// -----")):
            key = f"{name}/{i}"
            if key in required and '"interpreter.run_parallel"' not in block:
                assert sha256(block.encode()).hexdigest() == required[key]
                yield key, block, required[key]


def probe_values(i):
    return {
        1: [tensor(np.ones((3, 1), dtype=bool))],
        2: [tensor(np.array([[-128], [127], [1]], np.int64))],
        3: [tensor(np.array([[32767, 1], [2, 2]], np.uint64))],
        4: [tensor(np.array([3.402e38, -1., 1.], np.float64))],
        5: [dict(dtype="bfloat16", shape=[3], bytes="c03f804040c0")],
        6: [tensor(np.array([2+3j, 4+5j, 6+7j], np.complex64))],
        7: [tensor(np.array([[5], [7], [9]], np.int64))],
        8: [tensor(np.int64(1)), tensor(np.int64(2))],
    }[i]


def compare(key, text, r):
    if not r["trace"] or not r["dispatch"] or r["level"] != 1:
        return "missing execution"
    if r["mode"] == "mandatory" and any(d["optional"] or d["provider"] != "mandatory" for d in r["dispatch"]):
        return "optional dispatch"
    out = r["outputs"]
    if key.startswith("printing/"):
        checks = []
        for name, literal, typ in re.findall(
                r'(%\d+) = "stablehlo.constant"\(\) <\{value = (dense<.*?> : (tensor<.*?>+))\}>', text):
            checks.append(f'"check.expect_eq_const"({name}) <{{value = {literal}}}> : ({typ}) -> ()')
        assert len(checks) == (10, 4, 2)[int(key[-1])]
        return judge(args, checks, out)
    if key == "api_input_arguments/0":
        return None if out == [tensor(np.array([3, 3], np.int32))] else "wrong sum"
    if out:
        return "unexpected result"
    trace = r["trace"]
    if key == "after_all/0":
        if [(e["op"], e["results"]) for e in trace] != [("stablehlo.after_all", [{"token": True}])] * 3:
            return "lost token"
    elif key == "tuple_and_get_tuple_element/0":
        leaf = dict(tuple=[tensor(np.int64(3))])
        nested = dict(tuple=[tensor(np.array([1., 2.])), leaf])
        if [e["results"] for e in trace if e["op"] == "stablehlo.tuple"] != [[leaf], [nested]]:
            return "wrong tuple"
    else:
        probe = re.search(r'"interpreter.probe".*?probe_id = "(.*?)"', text)[1]
        checks = [line for line in text.splitlines() if '"check.expect_serialized_eq"' in line]
        assert all(f'probe_id = "{probe}"' in check for check in checks)
        expected = probe_values(int(key[-1]))
        assert len(checks) == len(expected)
        observations = [e["results"] for e in trace if e["op"] == "stablehlo.optimization_barrier"]
        if observations != [[x] for x in expected]:
            return "wrong probe value or iteration"
        if key == "probe/8" and trace[-1]["results"] != [tensor(np.int64(2))] * 2:
            return "wrong loop carry"


def trial(key, text, upstream):
    row = dict(id=key, upstream=upstream, matched=False)
    # The empty upstream module has no callable. Check the entry requirement.
    if key == "probe/0":
        assert '"func.func"' not in text
        proc = subprocess.run([args.driver, "--format=stablehlo", "--entry=main"], input=text,
                              capture_output=True, text=True)
        return dict(row, diagnostic=proc.stderr[:200],
                    matched=proc.returncode == 1 and "entry" in proc.stderr.lower())
    entry = re.search(r'sym_name = "([^"]+)"', text)[1]
    code = re.sub(r'^ +"check\..*?\n', '', text, flags=re.M)
    # Probe is an interpreter identity. Retain its exact operand and type
    # at the observation point, including each execution inside the loop.
    code = re.sub(r'"interpreter.probe"(\(.*?\)) <\{probe_id = ".*?"\}>',
                  r'"stablehlo.optimization_barrier"\1', code)
    data = code.encode()
    for stage, cmd in [("import", [args.driver, "--format=stablehlo", "--entry=" + entry]),
                       ("structure", [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"])]:
        result = subprocess.run(cmd, input=data, capture_output=True)
        if result.returncode:
            return dict(row, stage=stage, error=result.stderr.decode()[:350])
        data = result.stdout
    row["structured"] = sha256(data).hexdigest()
    feeds = [tensor(np.full(2, k, np.int32)) for k in (1, 2)] if key == "api_input_arguments/0" else []
    with tempfile.TemporaryDirectory() as root:
        feed = Path(root) / "args.json"
        feed.write_text(json.dumps(feeds))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            result = subprocess.run([args.evaluator, feed, root], input=data, capture_output=True, env=env, timeout=10)
            if result.returncode:
                return dict(row, stage=mode, error=result.stderr.decode()[:300])
            r = json.loads(result.stdout)
            row[mode] = dict(outputs=r["outputs"], trace=r["trace"], dispatch=r["dispatch"])
            error = compare(key, text, r)
            if error or r["mode"] != mode:
                return dict(row, stage=mode, error=error or "wrong mode")
    return dict(row, matched=row["mandatory"] == row["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report", "source", "tools"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    rows = [trial(*case) for case in cases()]
    assert len(rows) == len({r["id"] for r in rows}) == 15
    args.report.write_text(json.dumps(rows) + "\n")
    failures = [r["id"] for r in rows if not r["matched"]]
    assert not failures, f"missing or incorrect external observations {failures}"
