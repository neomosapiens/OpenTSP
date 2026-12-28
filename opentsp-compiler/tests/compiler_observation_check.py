"""Require the source census to detect misplaced calls even if counts agree."""
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import onnx

from compiler_onnx_import_check import branched
from compiler_onnx_population import expected_nodes, observe


def main(args):
    source = branched()
    # Attribute order is not a semantic property. Exercise both serializations.
    rows = []
    for reverse in (False, True):
        if reverse:
            source.graph.node[1].attribute.reverse()
        onnx.checker.check_model(source, full_check=True)
        blob = source.SerializeToString(deterministic=True)
        pair = ("branch", (blob, list(expected_nodes(source.graph, {"": 21}))))
        ir = subprocess.check_output([args.driver, "--format=onnx"], input=blob)
        swaps = {
            "control": ir,
            "arms": ir.replace(b'kind = "Sub"', b'kind = "tmp"').replace(
                b'kind = "Mul"', b'kind = "Sub"').replace(b'kind = "tmp"', b'kind = "Mul"'),
            "labels": ir.replace(b'["else_branch", "then_branch"]', b'["then_branch", "else_branch"]'),
            "inputs": ir.replace(b'input_names = ["sum", "x"]', b'input_names = ["x", "sum"]'),
            "result": ir.replace(b'output_names = ["yes"]', b'output_names = ["no"]', 1),
            "yield": ir.replace(b'<{output_names = ["yes"]}>', b'<{output_names = ["no"]}>'),
        }
        assert len(set(swaps.values())) == len(swaps)
        for key, data in swaps.items():
            with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=data)):
                row = observe(args.driver, pair)
            rows.append(dict(reverse=reverse, case=key, expected="accepted" if key == "control" else "unreconciled",
                             actual=row["status"]))
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    errors = [row for row in rows if row["expected"] != row["actual"]]
    if errors:
        raise AssertionError(f"incorrect census verdicts on {len(errors)} ordered application controls: {errors[:2]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt")
    parser.add_argument("--report", required=True, type=Path)
    main(parser.parse_args())
