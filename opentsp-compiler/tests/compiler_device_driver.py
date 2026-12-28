"""The native entry must inherit every dependency of each nested pass."""
from pathlib import Path
import argparse
import json

from compiler_device_execution import cases, invoke, PROFILES, VARIANTS_PER_CASE, digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for name, graph, _ in cases():
        source = graph.SerializeToString(deterministic=True)
        root = invoke(args.driver, ["--format=onnx"], source)
        for profile in PROFILES:
            common = ["--tspc-machine=" + profile, "--tsp-semantics"]
            for merge in (False, True):
                passes = ["--tsp-structure"] + (["--tsp-merge"] if merge else [])
                passes += ["--tsp-distribute", "--tsp-tile", "--tsp-schedule"]
                required = invoke(args.opt, common + passes, root)
                native = invoke(args.opt, common + ["--tsp-compile=merge=true" if merge else "--tsp-compile"], root)
                assert b"tsp.schedule =" in native and native == required, (name, profile, merge)
                runs.append(dict(id=name, profile=profile, merge=merge, source=digest(source),
                                 expected=digest(required), observed=digest(native)))
    args.report.write_text(json.dumps(runs, indent=2) + "\n")
    assert len(runs) == 6 * VARIANTS_PER_CASE
