"""Find missing physical strategies before scheduling the independent upstream execution corpus."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from compiler_upstream_execution import fingerprint, inventory
from worker_pool import available_jobs


def attempt(item):
    key, group, graph, _ = item
    payload = graph.SerializeToString(deterministic=True)
    row = dict(id=key, classification=group, operators=[n.op_type for n in graph.graph.node],
               source=sha256(payload).hexdigest(), attempts=[])
    root = subprocess.run([args.driver, "--format=onnx"], input=payload, capture_output=True)
    for profile in ("mini", "ref"):
        for mode in ("mandatory", "selected"):
            result = dict(profile=profile, mode=mode)
            flags = ["--tspc-machine=" + profile, "--tsp-semantics", "--tsp-structure"]
            if mode == "selected":
                flags.append("--tsp-merge")
            flags += ["--tsp-distribute", "--tsp-tile", "--emit-bytecode"]
            proc = root if root.returncode else subprocess.run([args.opt, *flags], input=root.stdout, capture_output=True)
            if proc.returncode or not proc.stdout.startswith(b"ML\xefR"):
                msg = proc.stderr.decode(errors="replace")
                hit = re.search(r"error: ([^\n]+)", msg)
                result.update(exit=proc.returncode, error=hit[1][:220] if hit else msg[:220])
            else:
                result["tile"] = sha256(proc.stdout).hexdigest()
            row["attempts"].append(result)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "report"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--operators", nargs="+", help="focused development run only")
    args = parser.parse_args()
    entries = inventory()
    assert len(entries) == 4816 and fingerprint(entries) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    selected = [it for it in entries if not args.operators or it[2].graph.node[0].op_type in args.operators]
    assert selected
    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs)) as pool, args.report.open("w") as stream:
        rows = []
        stream.write("[\n")
        for row in pool.map(attempt, selected):
            if rows:
                stream.write(",\n")
            stream.write(json.dumps(row))
            stream.flush()
            rows.append(row)
        stream.write("\n]\n")
    assert len({r["id"] for r in rows}) == len(rows) == len(selected)
    assert all(len(r["attempts"]) == 4 for r in rows)
    gaps = Counter(((a["exit"], a["error"]) for r in rows for a in r["attempts"] if "tile" not in a))
    assert not gaps, (sum(gaps.values()), gaps.most_common(8))
