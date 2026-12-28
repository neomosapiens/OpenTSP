"""Independent typed dependencies for every projected operator interface."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from onnx import defs, helper as h

from compiler_formal_check import digest
from compiler_onnx_import_check import model, tensor
from compiler_port_closure import cases


def requirements(key, probe):
    name = probe["op"]
    schema = defs.get_schema(name, probe["version"], probe["domain"])
    inputs, outputs = probe["inputs"], probe["outputs"]
    args = list(range(len(inputs)))
    dependencies = {
        "CastLike": [[0]],
        "Softsign": [[0], [], [2, 1], [0, 3]],
        "Reciprocal": [[], [1, 0]],
        "HardSwish": [[0], [0, 1]],
        "Mish": [[0], [1], [0, 2]],
        "Softmax": [[0], [0, 1], [2], [2, 3]],
    }.get(name, [args])
    if name == "Clip" and schema.since_version >= 11:
        dependencies = [[0, 1], [3, 2]]
    if name == "Sum" and len(args) == 3:
        dependencies = [[0, 1], [3, 2]]
    values = list(inputs)
    steps = []
    for refs in dependencies:
        steps.append([refs, [values[i] for i in refs], outputs])
        values.extend(outputs)
    return dict(revision=schema.since_version, steps=steps,
                results=list(range(len(values)-len(outputs), len(values))))


def check_legacy():
    results = []
    for version in (1, 6, 7, 18, 21):
        options = dict(broadcast=1, axis=0) if version < 7 else {}
        g = model([h.make_node("Sub", ["x", "y"], ["z"], **options)],
                  [tensor("x", [2, 3]), tensor("y", [2] if version < 7 else [3])],
                  [tensor("z", [2, 3])], version=version)
        raw = subprocess.check_output([args.driver, "--format=onnx"], input=g.SerializeToString())
        p = subprocess.run([args.opt, "--tsp-semantics", "--tsp-structure"], input=raw, capture_output=True)
        lines = [line for line in p.stdout.decode().splitlines() if '= "tsp_struct.map"(' in line]
        since = defs.get_schema("Sub", version).since_version
        projection = "axis" if version < 7 else "trailing"
        ok = p.returncode == 0 and len(lines) == 1 and f'revision = {since} : i64' in lines[0] and (
            f'projection = "{projection}"' in lines[0]) and (version >= 7 or 'axis = 0 : i64' in lines[0])
        results.append(dict(version=version, since=since, projection=projection, matched=ok, error=p.stderr.decode()[:240]))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for option in ("driver", "opt", "binder"):
        p.add_argument("--" + option, required=True)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    data = list(cases())
    probes = [dict(row, structured=k[3], position=k[4], helpers=True) for k, row in data]
    want = [requirements(*row) for row in data]
    result = subprocess.run([args.binder], input=json.dumps(probes).encode(), capture_output=True, check=True)
    observed = [(row or {}).get("helpers") for row in json.loads(result.stdout)]
    mismatches = [key for (key, _), a, b in zip(data, want, observed, strict=True) if a != b]
    legacy = check_legacy()
    counts = Counter((t, s, i) for row in want for s, step in enumerate(row["steps"])
                     for i, t in enumerate(step[1]))
    args.report.write_text(json.dumps(dict(probes=digest(probes), expected=digest(want), actual=digest(observed),
         edges=sum(counts.values()), types=len(counts), steps=sum(len(r["steps"]) for r in want),
         results=sum(len(r["results"]) for r in want), mismatches=mismatches, versions=legacy))+"\n")
    if len(data) != 15854 or mismatches or not all(v["matched"] for v in legacy):
        raise AssertionError(f"{len(mismatches)} unaccounted helper programs, {sum(not r['matched'] for r in legacy)} wrong broadcast rules")
