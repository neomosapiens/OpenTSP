"""Check both operations inside every invocation of a distributed fold."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from compiler_ir_evaluation import tensor


def scalar(value):
    return tensor(np.array(value, dtype=np.int64))


def worker(kind, index):
    scatter = kind == "reduce_scatter"
    out = "2x2xi64" if scatter else "2x4xi64"
    attr = ", scatter_dimension = 1 : i64" if scatter else ""
    values = np.arange(index * 8 + 1, index * 8 + 9).reshape((2, 4))
    return f"""module {{
  func.func @main() -> tensor<{out}> {{
    %x = stablehlo.constant dense<{values.tolist()}> : tensor<2x4xi64>
    %r = "stablehlo.{kind}"(%x) <{{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>{attr}}}> ({{
    ^bb0(%a: tensor<i64>, %b: tensor<i64>):
      %s = stablehlo.add %a, %b : tensor<i64>
      %m = stablehlo.multiply %s, %s : tensor<i64>
      stablehlo.return %m : tensor<i64>
    }}) : (tensor<2x4xi64>) -> tensor<{out}>
    return %r : tensor<{out}>
  }}
}}""".encode()


def trial(kind):
    row = dict(id=kind, matched=False)
    with tempfile.TemporaryDirectory() as root:
        files = []
        for rank in range(2):
            data = worker(kind, rank)
            for cmd in [[args.driver, "--format=stablehlo", "--entry=main"],
                        [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]]:
                data = subprocess.check_output(cmd, input=data)
            files.append(data)
        (Path(root) / "peer.mlirbc").write_bytes(files[1])
        feeds = Path(root) / "feeds.json"
        feeds.write_text(json.dumps(dict(replicas=2, partitions=1, infeed=[], additional=["peer.mlirbc"])))
        expected = []
        for rank in range(2):
            active = not (rank and kind == "collective_reduce")
            visits, ops = [], []
            if active:
                for i in range(1, 9):
                    visits.append(dict(start=1 + len(ops), inputs=[scalar(i), scalar(i + 8)],
                                       name="stablehlo." + kind))
                    ops.extend([["stablehlo.add", [scalar(2*i + 8)]],
                                ["stablehlo.multiply", [scalar((2*i + 8)**2)]]])
            y = np.arange(10, 26, 2, dtype=np.int64).reshape(2, 4)**2
            if not active:
                y[:] = 0
            if kind == "reduce_scatter":
                y = y[:, rank*2:rank*2+2]
            expected.append(dict(visits=visits, body=ops, dispatch=ops, outputs=[tensor(y)]))
        row["expected"] = expected
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            proc = subprocess.run([args.evaluator, feeds, root], input=files[0], capture_output=True,
                                  timeout=20, env=env, check=True)
            records = json.loads(proc.stdout)["ranks"]
            actual = []
            for r in records:
                assert r["mode"] == mode and r["level"] == 1
                assert mode != "mandatory" or all(not d["optional"] for d in r["dispatch"])
                actual.append(dict(visits=r.get("region_arguments", []), outputs=r["outputs"],
                                   body=[[t["op"], t["results"]] for t in r["trace"][1:-1]],
                                   dispatch=[[t["opcode"], t["results"]] for t in r["dispatch"][1:-1]]))
            row[mode] = actual
        row["matched"] = row["mandatory"] == row["selected"] == expected
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    rows = [trial(kind) for kind in ("all_reduce", "collective_reduce", "reduce_scatter")]
    args.report.write_text(json.dumps(rows) + "\n")
    assert all(r["matched"] for r in rows), "missing or wrong intermediate collective fold histories"
