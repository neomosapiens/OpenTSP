"""A defined StableHLO decomposition is a mandatory path across names and versions."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from compiler_ir_evaluation import tensor, digest


SOURCE = r'''module {
  func.func private @pair(%x: tensor<3xi64>, %y: tensor<3xi64>) -> (tensor<3xi64>, tensor<3xi64>) {
    %s = stablehlo.subtract %x, %y : tensor<3xi64>
    return %s, %x : tensor<3xi64>, tensor<3xi64>
  }
  func.func private @outer(%l: tensor<3xi64>, %r: tensor<3xi64>) -> tensor<3xi64> {
    %v:2 = "stablehlo.composite"(%l, %r) {name = "example.unseen", version = 14 : i32,
      composite_attributes = {label = "v"}, decomposition = @pair}
      : (tensor<3xi64>, tensor<3xi64>) -> (tensor<3xi64>, tensor<3xi64>)
    %m = stablehlo.multiply %v#1, %v#0 : tensor<3xi64>
    return %m : tensor<3xi64>
  }
  func.func @main(%x: tensor<3xi64>, %y: tensor<3xi64>) -> (tensor<3xi64>, tensor<3xi64>) {
    %out = "stablehlo.composite"(%y, %x) {name = "unit.chain", decomposition = @outer}
      : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi64>
    return %out, %x : tensor<3xi64>, tensor<3xi64>
  }
}'''


def check(key, source):
    code = source.encode()
    for stage, cmd in (("import", [args.driver, "--format=stablehlo"]),
                       ("lower", [args.opt, "--tsp-semantics", "--tsp-structure"])):
        p = subprocess.run(cmd, input=code, capture_output=True)
        if p.returncode:
            return dict(id=key, stage=stage, matched=False, diagnostic=p.stderr.decode()[:230])
        code = p.stdout
    text = code.decode()
    expected = [x for x in re.findall(r'name = "([\w.]+)"', source)]
    metadata = all(k in text for k in [*expected, 'label = "v"', "version = 14 : i32"])
    # Both calls retain their decomposition and the original edge direction.
    edges = re.findall(r'(?:func\.)?call @([\w.]+)\((.*?)\)', text)
    x, y = np.array([6, -1, 2]), np.array([-3, -1, 0])
    values = [[tensor(y - x)], [tensor(y - x), tensor(y)], [tensor(y * (y - x))], [tensor(y * (y - x))]]
    outputs = [tensor(y * (y - x)), tensor(x)]
    ok = metadata and [r for r, _ in edges] == ["pair", "outer"]
    row = dict(id=key, metadata=metadata, edges=edges, expected=digest([values, outputs]))
    with tempfile.TemporaryDirectory() as root:
        feed = Path(root) / "input"
        feed.write_text(json.dumps([tensor(x), tensor(y)]))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            p = subprocess.run([args.evaluator, str(feed), "."], input=code, capture_output=True, env=env)
            if p.returncode:
                return dict(row, stage=mode, diagnostic=p.stderr.decode()[:230], matched=False)
            d = json.loads(p.stdout)
            trace = d["trace"]
            ok &= (d["level"] == 1 and d["mode"] == mode and [r["op"] for r in trace] ==
                   ["stablehlo.subtract", "pair", "stablehlo.multiply", "outer"] and
                   [r["results"] for r in trace] == values and d["outputs"] == outputs and
                   [r["opcode"] for r in d["dispatch"]] == ["stablehlo.subtract", "stablehlo.multiply"] and
                   all(mode == "selected" or not x["optional"] and x["provider"] == "mandatory" for x in d["dispatch"]))
            row[mode] = digest([[r["results"] for r in trace], d["outputs"]])
    return dict(row, matched=ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + k, required=True)
    args = parser.parse_args()
    rows = [check("nested", SOURCE), check("renamed", SOURCE.replace("example.unseen", "other.new"))]
    for key, source, message in [
        ("absent", SOURCE.replace("@pair}", "@undefined}"), "does not reference a valid function"),
        ("reserved", SOURCE.replace("example.unseen", "opentsp.missing"), "unknown composite"),
        ("external", re.sub(r"(@pair[^\n]+?) \{\n.*?\n  \}", r"\1", SOURCE, flags=re.S), "defined decomposition")]:
        result = subprocess.run([args.driver, "--format=stablehlo"], input=source.encode(), capture_output=True)
        rows.append(dict(id=key, matched=result.returncode == 1 and message in result.stderr.decode(),
                         diagnostic=result.stderr.decode()[:220]))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    bad = [x["id"] for x in rows if not x["matched"]]
    assert not bad, f"generic decompositions, calls or malformed controls failed {bad}"
