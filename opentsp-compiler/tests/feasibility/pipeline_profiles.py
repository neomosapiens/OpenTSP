"""Validate source arithmetic and live link receipts on the native matrix inventory."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx.reference import ReferenceEvaluator
from test_pipeline import Config, compile_onnx, diamond, load
from tspc.contracts import CompilationError


def run(matrix):
    rows = []
    profiles = [r["profile"] for r in matrix["supported"] + matrix["rejected"]]
    if (
        not matrix["passed"]
        or len(set(profiles)) != 30
        or len(matrix["supported"]) != 24
        or len(matrix["rejected"]) != 6
    ):
        raise ValueError("requires full native profile matrix")
    graph = diamond()
    x = np.array([[-3, 2, 4], [7, 9, -2]], np.float32)
    feeds = dict(a=x, b=x[::-1])
    expected = ReferenceEvaluator(graph).run(None, feeds)[0]
    with TemporaryDirectory() as work:
        for i, p in enumerate(profiles):
            c = Config(
                profile=p, ranks=4, owners=(0, 1, 2, 3, 0), binding=(1, 3, 0, 2), route="static"
            )
            try:
                d = compile_onnx(graph, config=c, work_dir=work)
            except CompilationError as e:
                if (
                    i < len(matrix["supported"])
                    or e.phase != "target"
                    or e.verdict != "UnsupportedSignature"
                    or p not in str(e)
                ):
                    raise
                rows.append(dict(profile=p, verdict=e.verdict, diagnostic=str(e)))
                continue
            if i >= len(matrix["supported"]):
                raise AssertionError("unexpected accepted profile " + p)
            ref = compile_onnx(graph, config=Config(profile=p, route="reference"), work_dir=work)
            with load(ref) as device:
                direct = device.invoke(feeds)
                np.testing.assert_array_equal(direct.outputs["z"], expected, strict=True)
            with load(d) as dev:
                result = dev.invoke(feeds)
                np.testing.assert_array_equal(result.outputs["z"], expected, strict=True)
                if len(result.per_chip) != 4 or not result.receives:
                    raise AssertionError("missing link observation")
                rows.append(
                    dict(
                        profile=p,
                        cycles=result.cycles,
                        receives=len(result.receives),
                        deployment=d.identity,
                        reference=ref.identity,
                        reference_cycles=direct.cycles,
                    )
                )
    return rows


if __name__ == "__main__":
    rows = run(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n")
    print(len(rows), "profiles checked")
