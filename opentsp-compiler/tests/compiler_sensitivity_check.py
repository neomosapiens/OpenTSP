"""Check backward precision slices through branches and exact index consumers."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from onnx import helper as h, TensorProto as T
from compiler_onnx_import_check import model, tensor


def record(name, graph, expected):
    text = subprocess.check_output([args.driver, "--format=onnx"], input=graph.SerializeToString())
    verified = subprocess.check_output([args.opt, "--tsp-semantics"], input=text).decode()
    actual = [(int(i), mode, sensitive == "true") for mode, sensitive, i in re.findall(
        r'{mode = "(\w+)", sensitive = (true|false), value = (\d+) : i64}', verified)]
    desired = [(i, "exact" if kind.isupper() else "strict", kind.lower() == "s") for i, kind in enumerate(expected)]
    rows.append(dict(id=name, expected=desired, actual=actual, matched=actual == desired))


def main():
    def arm(name):
        return h.make_graph([h.make_node("Sub", [name, "d"], ["u"])], "arm", [], [tensor("u", [4])])
    inputs = [tensor("x", [4]), tensor("y", [4]), tensor("d", [4]), tensor("c", [], T.BOOL), tensor("data", [4])]
    calls = [h.make_node("If", ["c"], ["z"], then_branch=arm("x"), else_branch=arm("y")),
             h.make_node("ArgMax", ["z"], ["index"], axis=0),
             h.make_node("Gather", ["data", "index"], ["out"])]
    record("rank-in-branches", model(calls, inputs, [tensor("out", [1])]), "sssSosssSo")
    # An integer output is exact even where its unrelated producer cannot
    # influence any decision. Only the Gather address is a sensitive input.
    calls = [h.make_node("Gather", ["x", "i"], ["z"]), h.make_node("Identity", ["j"], ["aux"])]
    inputs = [tensor("x", [3]), tensor("i", [2], T.INT64), tensor("j", [1], T.INT64)]
    record("address", model(calls, inputs, [tensor("z", [2]), tensor("aux", [1], T.INT64)]), "oSOoO")
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad:
        raise AssertionError(f"precision sensitivity lost through {bad}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    main()
