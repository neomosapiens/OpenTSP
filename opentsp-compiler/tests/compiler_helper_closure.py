"""Reconstruct direct callees, lexical children and leaf signatures from examples."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from onnx import helper as h

from compiler_map_legalization import digest
from compiler_onnx_import_check import branched, functions, model, tensor

# This is typed, carries a program source identifier and has a lexically
# resolved callee. It still has no decreasing rank for expansion.
RECURSION = """module attributes {tsp.program = {entry = @cycle, level = 0 : i64, revision = 0 : i64,
    source = "924e66b1019c84a8a8b76623d624df951605046c81adeb3aceef8c99138fd6cc", version = 1 : i64}} {
  func.func @cycle(%x: tensor<?xf32>) -> tensor<?xf32> attributes {tsp.signature = {
      inputs = [{ordinal = 0 : i64, role = "data", type = tensor<?xf32>}],
      outputs = [{ordinal = 0 : i64, role = "data", type = tensor<?xf32>}]}} {
    %y = func.call @cycle(%x) : (tensor<?xf32>) -> tensor<?xf32>
    return %y : tensor<?xf32>
  }
}"""


def inputs():
    yield "calls", functions(), [2, 3, 3, 3, 0, 1, 0, 2, 1, 0, 1, 0, 2, 1, 0], {
        0: [5, 6], 1: [7, 8, 9], 2: [7, 8, 9], 3: [12, 13, 14], 7: [10, 11], 12: [10, 11]}
    yield "arms", branched(), [1, 2, 1, 0, 1, 0, 0], {1: [2, 3, 4, 5]}
    for n in (0, 1, 13):
        g = model([h.make_node("Softsign", ["x"], ["p"]), h.make_node("Softmax", ["p"], ["y"], axis=1)],
                  [tensor("x", [n, 5])], [tensor("y", [n, 5]), tensor("p", [n, 5])])
        yield f"helpers/{n}", g, [1, 1, 0], {}


def check(key, graph, ranks, edges):
    raw = graph.SerializeToString(deterministic=True)
    src = subprocess.check_output([args.driver, "--format=onnx"], input=raw)
    p = subprocess.run([args.opt, "--tsp-semantics", "--tsp-structure"], input=src, capture_output=True)
    text = p.stdout.decode()
    actual = [int(v) for v in re.findall(r"expansion_rank = (\d+) : i64", text)]
    links = {i: list(map(int, row.split(", "))) for i, row in enumerate(
        re.findall(r"members = array<i64(?:: ([^>]+))?>", text)) if row}
    ok = not p.returncode and actual == ranks and links == edges and text.count('coverage = "total"') == len(ranks)
    negatives = [('coverage = "total"', 'coverage = "nonempty"'),
                 ('expansion_rank = 1 : i64', 'expansion_rank = 0 : i64')]
    if key == "arms":
        ok &= 'alternatives = ["false", "true"]' in text
        negatives.append(('alternatives = ["false", "true"]', 'alternatives = ["true"]'))
    if key == "calls":
        negatives.append(("members = array<i64: 10, 11>", "members = array<i64: 10>"))
    if key.startswith("helpers/"):
        # The two operations have four typed scalar steps and four tensor
        # steps. The second step depends on both x and the keepdims max.
        n = key.split("/")[1]
        full, reduced = f"tensor<{n}x5xf32>", f"tensor<{n}x1xf32>"
        expected = [("abs", "f32", "f32"), ("one", "", "f32"), ("add", "f32, f32", "f32"),
                    ("div", "f32, f32", "f32"), ("maximum", full, reduced),
                    ("subtract_exp", f"{full}, {reduced}", full), ("sum", full, reduced),
                    ("divide", f"{full}, {reduced}", full)]
        found = re.findall(r'leaf = "([^"]+)", signature = \(([^)]*)\) -> ([^,}]+)', text)
        ok &= found == expected
        negatives.append(('leaf = "one"', 'leaf = "zero"'))
    controls = []
    if ok:
        for old, new in negatives:
            assert old in text, old
            proc = subprocess.run([args.opt], input=text.replace(old, new, 1), text=True, capture_output=True)
            controls.append(dict(mutation=new, code=proc.returncode, diagnostic=proc.stderr[:220]))
            ok &= proc.returncode == 1 and "structured closure" in proc.stderr and not proc.stdout
    return dict(id=key, source=digest(raw), matched=bool(ok), error=p.stderr.decode()[:200],
                expected=ranks, actual=actual, members=links, controls=controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = [check(*case) for case in inputs()]
    subprocess.run([args.opt], input=RECURSION, text=True, check=True, capture_output=True)
    p = subprocess.run([args.opt, "--tsp-structure"], input=RECURSION, text=True, capture_output=True)
    rows.append(dict(id="cycle", code=p.returncode, error=p.stderr[:230],
                     matched=p.returncode == 1 and "cyclic structured closure" in p.stderr and not p.stdout))
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    if failed or sum(len(r.get("controls", [])) for r in rows) != 15:
        raise AssertionError(f"missing typed helper closure or unchecked recursive call {failed}")
