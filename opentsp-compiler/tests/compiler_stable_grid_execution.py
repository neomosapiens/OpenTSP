"""Run upstream parallel StableHLO programs through checked per-rank IR-1."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from compiler_ir_evaluation import digest, tensor
from compiler_stable_fixtures import fixtures, judge, CHECK


def split(values):
    return [] if not values else values.split(", ")


def plan(text):
    # Only the external launch construct is replaced. Each entry receives
    # exactly its own operand segment and executes the original function.
    launch = next(line for line in text.splitlines() if '"interpreter.run_parallel"' in line)
    ranks = re.search(r'programs = (\[\[.*?\]\])', launch)[1]
    grid = json.loads(re.sub(r'@([\w.]+)', r'"\1"', ranks))
    assert len({len(row) for row in grid}) == 1
    input_values = split(re.search(r'parallel"\((.*?)\)', launch)[1])
    functions = {m[3]: (split(m[1]), m[2]) for m in re.finditer(
        r'function_type = \((.*?)\) -> (.*?), sym_name = "(.*?)"', text)}
    header = re.search(r'  "func.func"\(\) <\{function_type = \(\) -> (.*?), sym_name = "main".*?\n', text)
    prefix = re.sub(r'    "interpreter.print".*?\n', '', text[:header.start()])
    setup = text[header.end():text.index(launch)]
    workers, cursor = [], 0
    for row in grid:
        for fn in row:
            types, results = functions[fn]
            args = input_values[cursor:cursor + len(types)]
            assert len(args) == len(types)
            cursor += len(types)
            n = len(split(results[1:-1])) if results.startswith("(") else 1
            lhs = "%call" if n == 1 else f"%call:{n}"
            ret = "%call" if n == 1 else ", ".join(f"%call#{i}" for i in range(n))
            rtypes = results if results.startswith("(") else "(" + results + ")"
            code = (prefix + header[0].replace("() -> " + header[1], "() -> " + results) + setup +
                    f'    {lhs} = "func.call"({", ".join(args)}) <{{callee = @{fn}}}> : ({", ".join(types)}) -> {rtypes}\n'
                    f'    "func.return"({ret}) : {rtypes} -> ()\n  }}) : () -> ()\n}}) : () -> ()\n')
            workers.append(code.encode())
    assert cursor == len(input_values)
    checks = [line.strip() for line in text.splitlines() if '"check.' in line]
    slots = [int(CHECK.fullmatch(line)[2].split("#")[1]) for line in checks]
    queue = re.search(r'infeed = \[(.*?)\]', launch)
    return workers, grid, checks, slots, [x[1:] for x in split(queue[1])] if queue else []


def inventory():
    external = {case["id"]: case["upstream"] for case in fixtures(args) if "requires" in case}
    for path in sorted((args.source / "stablehlo/tests/interpret").glob("*.mlir")):
        if not any(k.startswith(path.stem + "/") for k in external):
            continue
        text = subprocess.check_output([args.tools / "stablehlo-opt", path, "--mlir-print-op-generic",
                                        "--split-input-file"], text=True)
        for i, block in enumerate(text.split("// -----")):
            if '"interpreter.run_parallel"' in block:
                key = f"{path.stem}/{i}"
                assert sha256(block.encode()).hexdigest() == external[key]
                yield key, external[key], plan(block)


def trial(case):
    key, original, (sources, grid, checks, slots, queue) = case
    row = dict(id=key, upstream=original, participants=grid, slots=slots, matched=False)
    with tempfile.TemporaryDirectory() as root:
        files, hashes = [], []
        for i, code in enumerate(sources):
            for stage, cmd in [("import", [args.driver, "--format=stablehlo", "--entry=main"]),
                               ("structure", [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"])]:
                r = subprocess.run(cmd, input=code, capture_output=True)
                if r.returncode:
                    return dict(row, stage=stage, rank=i, error=r.stderr.decode()[:320])
                code = r.stdout
            f = Path(root) / f"rank-{i}.mlirbc"
            f.write_bytes(code)
            files.append(f)
            hashes.append(sha256(code).hexdigest())
        row["programs"] = hashes
        cfg = dict(replicas=len(grid), partitions=len(grid[0]), infeed=queue, additional=[f.name for f in files[1:]])
        feed = Path(root) / "grid.json"
        feed.write_text(json.dumps(cfg))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            proc = subprocess.run([args.evaluator, feed, root], input=files[0].read_bytes(), capture_output=True,
                                  env=env, timeout=25)
            if proc.returncode:
                return dict(row, stage=mode, exit=proc.returncode, error=proc.stderr.decode(errors="replace")[:300])
            ranks = json.loads(proc.stdout)["ranks"]
            if len(ranks) != len(sources):
                return dict(row, stage="grid", error="missing rank")
            for i, d in enumerate(ranks):
                if (d["level"] != 1 or d["mode"] != mode or d["rank"] != list(divmod(i, len(grid[0]))) or
                        not d["dispatch"] or not d["trace"] or d["trace"][-1]["op"] != grid[i//len(grid[0])][i%len(grid[0])] or
                        any(mode == "mandatory" and (r["optional"] or r["provider"] != "mandatory") for r in d["dispatch"])):
                    return dict(row, stage="rank", rank=i, error="missing operation or wrong rank policy")
            values = [v for r in ranks for v in r["outputs"]]
            row[mode] = dict(outputs=values, trace=digest([r["trace"] for r in ranks]),
                             dispatch=digest([r["dispatch"] for r in ranks]))
            if checks:
                error = judge(args, checks, [values[i] for i in slots])
                if error:
                    return dict(row, stage="compare", error=error)
            elif key.startswith("printing/"):
                if values != [tensor(np.arange(2, dtype=np.int32))] * 2:
                    return dict(row, stage="print", error="wrong iota")
            elif key.startswith("outfeed/"):
                expected = tensor(np.arange(1, 9, dtype=np.int64).reshape(2, 2, 2))
                if ranks[0].get("outfeed") != [[expected]]:
                    return dict(row, stage="outfeed", error="wrong queue contents")
            else:
                raise AssertionError("missing expected results " + key)
    return dict(row, matched=row["mandatory"] == row["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "evaluator", "report", "source", "tools"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    cases = list(inventory())
    assert len(cases) == 43 and sum(len(c[2][2]) for c in cases) == 145
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(trial, cases))
    args.report.write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed, f"wrong, omitted or unavailable rank observations in {len(failed)} grids {failed[:4]}"
