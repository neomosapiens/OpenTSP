"""Require explicit state and rank dependencies on live IR-1 consumers."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import torch

from compiler_collective_source_check import embedded
from compiler_export_check import archive
from compiler_map_legalization import ids
from compiler_stablehlo_import_check import PLAIN
from compiler_state_check import Counter, InputCounter, Aliased


def cases():
    ordinary = [[0, 0, 0, 0, 0], [1, 0, 0, 0, 1], [2, 0, 0, 1, 1],
                [3, 0, 0, 1, 2], [4, 0, 0, 2, 2], [5, 2, 0, 2, 2]]
    functional = [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [5, 0, 0, 0, 1]]
    view = [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [2, 0, 0, 0, 1], [4, 0, 0, 1, 1], [5, 1, 0, 1, 1]]
    x = torch.tensor([1., 3.])
    for source, feeds in [(Counter, (x,)), (InputCounter, (x.clone(), x)), (Aliased, (torch.arange(4.),))]:
        ep = torch.export.export(source(), feeds)
        yield source.__name__, "export", archive(ep), view if source is Aliased else ordinary
        if source is not Aliased:
            yield "functional/" + source.__name__, "export", archive(ep.run_decompositions({})), functional
    yield "ranks", "stablehlo", embedded().encode(), [[0, 0, 0, 1], [1, 1, 0, 1], [2, 1, 1, 2]]
    renamed = PLAIN.replace("%d =", "%s2 = stablehlo.add %x, %y : tensor<321xf32>\n    %d =")
    yield "merge", "stablehlo", renamed.replace("return %d, %s", "return %d, %s2").encode(), []


def check(key, fmt, blob, expected, merge):
    source = subprocess.check_output([args.driver, "--format="+fmt], input=blob)
    cmd = [args.opt, "--tsp-semantics", "--tsp-structure"]
    if merge:
        cmd.append("--tsp-merge")
    if key == "merge":
        cmd.append("--tsp-distribute")
    p = subprocess.run(cmd, input=source, capture_output=True)
    text = p.stdout.decode()
    rules = text.split("tsp.rules = [", 1)[-1].split("\n", 1)[0]
    actual = [[i, *entry] for i, group in enumerate(re.findall(r'tokens = \[(.*?)\]', rules))
              for entry in ids(group)]
    ok = p.returncode == 0 and actual == expected
    controls = []
    if key == "merge":
        ok &= text.count("stablehlo.add %") == 2 - int(merge)
        if merge:
            ok &= "tsp.transform =" in text and "nodes = array<i64: 0, 0, 1, 2>" in text
            edits = [('coverage = "total"', 'coverage = "missing"', "lowering")]
        else:
            edits = []
    elif expected:
        seq = ", ".join(str(n) for n in expected[-1][1:])
        edits = [(f"tokens = [array<i64: {seq}>]", "tokens = []", "token")]
    for old, new, reason in edits if ok else []:
        assert old in text
        bad = subprocess.run([args.opt], input=text.replace(old, new, 1), text=True, capture_output=True)
        controls.append(bad.stderr[:240])
        ok &= bad.returncode == 1 and not bad.stdout and reason in bad.stderr
    return dict(id=key + "/" + str(merge), expected=expected, actual=actual, matched=ok,
                error=p.stderr.decode()[:240], controls=controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    rows = [check(*data, merge) for data in cases() for merge in (False, True)]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 14 or sum(len(r["controls"]) for r in rows) != 13:
        raise AssertionError(f"{len(bad)} broken state, rank or optimized dependencies {bad[:5]}")
