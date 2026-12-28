"""Measure isolated scheduling CPU time on a queue under severe local text pressure."""
import argparse
import json
from pathlib import Path
import resource

import compiler_device_execution as d
from compiler_device_dynamic_views import cases


def cpu():
    t = resource.getrusage(resource.RUSAGE_CHILDREN)
    return t.ru_utime + t.ru_stime


def main(args):
    graph = next(g for name, g, _ in cases() if name == "tile")
    payload = graph.SerializeToString(deterministic=True)
    root = d.invoke(args.driver, ["--format=onnx"], payload)
    machine = "--tspc-machine=mini"
    tiled = d.invoke(args.opt, [machine, "--tsp-semantics", "--tsp-structure", "--tsp-distribute",
                                "--tsp-tile=sequence-capacity=24", "--emit-bytecode"], root)
    start = cpu()
    code = d.invoke(args.opt, [machine, "--tsp-schedule", "--emit-bytecode"], tiled)
    seconds = cpu() - start
    assert len(code) > len(tiled) and code.startswith(b"ML\xefR")
    args.report.write_text(json.dumps(dict(source=d.digest(payload), tile=d.digest(tiled), code=d.digest(code),
                                           cpu_seconds=seconds, budget=args.seconds)) + "\n")
    assert seconds < args.seconds, ("excessive paging retries", seconds, args.seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("opt", "driver", "report"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=6.)
    main(parser.parse_args())
