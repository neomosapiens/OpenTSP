"""Empty instruction queues, reordered returns and aliases including equal payloads."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from onnx import helper as h, numpy_helper as nh

from compiler_onnx_import_check import model, tensor
import compiler_device_execution as d


def compare(args, profile, mode, kind):
    feeds = {"x": np.arange(19, dtype=np.float32), "y": np.arange(19, dtype=np.float32)}
    initial = nh.from_array(np.arange(19, dtype=np.float32) + 6, "init")
    nodes = [h.make_node(kind, ["y"], ["second"]), h.make_node("Identity", ["x"], ["first"])]
    graph = model(nodes, [tensor(k, [19]) for k in feeds],
                  [tensor(n, [19]) for n in ("second", "init", "first", "x")], [initial])
    raw = graph.SerializeToString(deterministic=True)
    elf, manifest, record = d.compile_program(args, profile, mode, raw)
    assert (record["dispatch"]["recorded"] == 0) == (kind == "Identity")
    labels = ["second", "init", "first", "x"]
    expected = dict(zip(labels, d.ReferenceEvaluator(graph).run(None, feeds), strict=True))
    result = d.execute(profile, elf, manifest, feeds, expected)
    altered = dict(x=-feeds["x"], y=feeds["y"] + 10)
    result2 = d.execute(profile, elf, manifest, altered,
                        dict(zip(labels, d.ReferenceEvaluator(graph).run(None, altered), strict=True)))
    assert result["observed"] != result2["observed"]
    failures = {}
    original = d.invoke
    for what in ("args", "results"):
        def corrupt(tool, flags, data):
            reply = original(tool, flags, data)
            if tool == args.sched:
                path = Path(flags[flags.index("--manifest") + 1])
                manifest = json.loads(path.read_text())
                rows = manifest[what]
                step = (19 + d.PROFILES[profile] - 1) // d.PROFILES[profile]
                if what == "args":
                    rows[0]["home"], rows[step]["home"] = rows[step]["home"], rows[0]["home"]
                else:
                    rows[0], rows[2 * step] = rows[2 * step], rows[0]
                path.write_text(json.dumps(manifest))
            return reply
        with patch.object(d, "invoke", side_effect=corrupt):
            try:
                d.compile_program(args, profile, mode, raw)
            except AssertionError as error:
                assert "physical binding" in str(error)
                failures[what] = str(error)[:100]
        assert what in failures, ("changed physical binding accepted", what)
    return dict(id=f"{kind}/{profile}/{mode}", rejected=failures, replay=result2["observed"], **record, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    rows = [compare(args, profile, mode, op) for op in ("Identity", "Neg")
            for profile in ("ref", "mini") for mode in ("mandatory", "selected")]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
