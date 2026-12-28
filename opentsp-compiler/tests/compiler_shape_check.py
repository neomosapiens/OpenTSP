"""Compare native shape propagation with independent binding and NumPy rules."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import onnx
from onnx import helper as h

from compiler_onnx_import_check import model, tensor


def import_model(source):
    onnx.checker.check_model(source)
    return subprocess.check_output([args.driver, "--format=onnx"], input=source.SerializeToString()).decode()


def get_shapes(text):
    match = re.search(r'\bshapes = \[((?:array<i64: [^>]*>(?:, )?)*)\]', text)
    if not match:
        raise AssertionError("no semantic shapes")
    rows = [list(map(int, v.split(", "))) for v in re.findall(r"array<i64: ([^>]*)>", match[1])]
    if len({r[0] for r in rows}) != len(rows):
        raise AssertionError("duplicate semantic shape")
    return {r[0]: r[1:] for r in rows}


def compare(name, ir, bindings, expected, issue=None, markers=()):
    option = "--tsp-semantics"
    if bindings:
        option += "=bind=" + ";".join(f"{i}:" + "x".join(map(str, shape)) for i, shape in bindings)
    cmd = [args.opt, "--tsp-index" if args.historical else option]
    got = subprocess.run(cmd, input=ir, capture_output=True, text=True)
    row = dict(id=name, ir=hashlib.sha256(ir.encode()).hexdigest(), bindings=bindings,
               expected=issue or expected, conditions=markers, exit=got.returncode)
    if got.returncode:
        row["actual"] = got.stderr[:360]
        ok = got.returncode == 1 and issue and issue in got.stderr and all(m in got.stderr for m in markers)
    else:
        try:
            actual = get_shapes(got.stdout)
        except AssertionError as problem:
            actual = str(problem)
        row["actual"] = actual
        ok = issue is None and expected == actual and all(m in got.stdout for m in markers)
    row["matched"] = bool(ok)
    rows.append(row)
    return got.stdout


def binary(n, m, out=None, version=18):
    return import_model(model([h.make_node("Add", ["x", "y"], ["z"])],
                              [tensor("x", [n, 2]), tensor("y", [m, 2])], [tensor("z", [out, 2])],
                              version=version))


def main():
    expr = binary("N", "M")
    bounded = expr
    for name, size in (("N", 3), ("M", 4)):
        bounded = bounded.replace(f'max = {2**63-1} : i64, min = 0 : i64, multiple = 1 : i64, symbol = "{name}"',
                                  f'max = {size} : i64, min = {size} : i64, multiple = 1 : i64, symbol = "{name}"')
    assert bounded.count("min = 0 : i64") == 0
    compare("incompatible-exact-bounds", bounded, [], None, "incompatible broadcast")
    compare("residual", expr, [], {i: [-1, 2] for i in range(3)}, markers=['"broadcast"'])
    for left, right in ((3, 3), (1, 3), (3, 1), (1, 0), (0, 1), (0, 0), (0, 3), (3, 4)):
        try:
            shape = list(np.broadcast_shapes((left, 2), (right, 2)))
        except ValueError:
            shape = None
        compare(f"distinct-{left}-{right}", expr, [(0, [left, 2]), (1, [right, 2])],
                {0: [left, 2], 1: [right, 2], 2: shape}, None if shape else "incompatible broadcast")
    compare("one-bound", expr, [(0, [3, 2])], {0: [3, 2], 1: [-1, 2], 2: [3, 2]}, markers=['"broadcast"'])
    shared = binary("N", "N")
    facts = compare("shared-partial", shared, [(0, [3, 2])], {i: [3, 2] for i in range(3)})
    compare("shared-broadcast-would-mask", shared, [(1, [3, 2]), (0, [1, 2])], None, "symbol N",
            ["input 0 axis 0", "input 1 axis 0"])
    compare("fixed-axis", shared, [(0, [1, 4])], None, "fixed dimension")
    compare("bad-rank", shared, [(0, [2])], None, "rank")
    compare("repeated-argument", shared, [(0, [3, 2]), (0, [3, 2])], None, "duplicate")
    compare("bad-argument", shared, [(3, [3, 2])], None, "input ordinal")
    compare("negative-dimension", shared, [(1, [-1, 2])], None, "negative")
    repeated = import_model(model([h.make_node("Identity", ["x"], ["out"])],
                                  [tensor("x", ["S", "S"])], [tensor("out", [None, None])]))
    compare("repeated-axis", repeated, [(0, [1, 3])], None, "symbol S", ["input 0 axis 0", "input 0 axis 1"])
    compare("identity", repeated, [(0, [3, 3])], {0: [3, 3], 1: [3, 3]})
    if not args.historical and facts:
        data = subprocess.check_output([args.opt, "--emit-bytecode"], input=facts.encode())
        checked = subprocess.check_output([args.opt, "--verify-roundtrip"], input=data)
        if get_shapes(checked.decode()) != {i: [3, 2] for i in range(3)}:
            raise AssertionError("semantic facts changed in bytecode")
        changed = facts.replace("array<i64: 2, 3, 2>", "array<i64: 2, 4, 2>")
        assert changed != facts
        bad = subprocess.run([args.opt], input=changed, text=True, capture_output=True)
        rows.append(dict(id="stale-result", expected="stale semantic facts", actual=bad.stderr[:240],
                         matched=bad.returncode == 1 and "stale semantic facts" in bad.stderr))
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    failures = [r["id"] for r in rows if not r["matched"]]
    if failures:
        raise AssertionError(f"{len(failures)} native shape mismatches including {failures[:5]}, "
                             f"first expected {rows[0]['expected']}, exit {rows[0]['exit']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--historical", action="store_true")
    args = p.parse_args()
    rows = []
    main()
