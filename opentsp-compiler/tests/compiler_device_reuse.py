"""Account for storage reuse on a graph with more temporaries than SRAM."""
import argparse
import json
from pathlib import Path
import subprocess

import compiler_device_execution as d
from compiler_device_order import cases


def compare(args, mode):
    name, graph, feeds = next(row for row in cases() if row[0] == "truth/int64")
    raw = graph.SerializeToString(deterministic=True)
    source = d.invoke(args.driver, ["--format=onnx"], raw)
    flags = ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure"]
    if mode == "selected":
        flags.append("--tsp-merge")
    code = d.invoke(args.opt, flags + ["--tsp-distribute", "--tsp-tile", "--tsp-schedule"], source)
    assert code.count(b"reuse_values = true") == 1, "required value reuse was not recorded"
    wrong = code.replace(b"reuse_values = true", b"reuse_values = false")
    reject = subprocess.run([args.opt, flags[0]], input=wrong, capture_output=True)
    assert reject.returncode == 1 and b"inconsistent schedule reuse_values" in reject.stderr
    elf, manifest, record = d.compile_program(args, "mini", mode, raw)
    checks = []
    for i in range(3):
        alt = {k: v.copy() if not i else (v ^ (0x1110000023 * i)).copy() for k, v in feeds.items()}
        ys = d.ReferenceEvaluator(graph).run(None, alt)
        expected = {o.name: y for o, y in zip(graph.graph.output, ys, strict=True)}
        checks.append(d.execute("mini", elf, manifest, alt, expected))
    assert len({tuple(check["observed"]) for check in checks}) == len(checks)
    return dict(id=f"{name}/mini/{mode}", replays=checks, **record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    args.report.write_text(json.dumps([compare(args, mode) for mode in ("mandatory", "selected")], indent=2) + "\n")
