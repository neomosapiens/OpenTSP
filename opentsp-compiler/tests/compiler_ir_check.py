#!/usr/bin/env python3
"""Run MLIR fixture pipelines and reconcile verified observations with a separate inventory."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


def run(source, directive, tools):
    previous = b""
    for stage in directive.split("|"):
        command = shlex.split(stage)
        if not command or command[0] not in tools:
            raise ValueError(f"unsupported RUN stage: {stage}")
        command = [tools[command[0]], *(str(source) if token == "%s" else token for token in command[1:])]
        if any("%" in token or token in (";", "&&", ">", "<") for token in command):
            raise ValueError(f"unsupported RUN syntax: {stage}")
        # A final success must never hide an earlier failure or crash.
        result = subprocess.run(command, input=previous, capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError(f"{source.name}: {stage} exited {result.returncode}\n"
                               f"{result.stdout.decode(errors='replace')}"
                               f"{result.stderr.decode(errors='replace')}")
        previous = result.stdout


def population(inventory):
    items = json.loads(Path(inventory).read_text())
    required = [(file, kind, key) for file, fields in items.items()
                for kind, cases in fields.items() for key in cases]
    if not required or len(required) != len(set(required)):
        raise ValueError("empty or duplicate case inventory")
    return sorted(required)


def compare(required, observed, failures):
    actual = Counter(observed)
    differences = list(failures)
    for case in sorted(set(required).union(actual)):
        if not actual[case]:
            differences.append(["missing", *case])
        elif case not in required:
            differences.append(["extra", *case])
        if actual[case] > 1:
            differences.append(["duplicate", *case, actual[case]])
    return {"expected": required, "observed": sorted(observed), "differences": differences,
            "passed": not differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tspc-opt", required=True)
    parser.add_argument("--filecheck", required=True)
    parser.add_argument("--test-dir", type=Path, default=Path(__file__).resolve().parents[1] / "compiler/test/Tile")
    parser.add_argument("--inventory", default=os.environ.get("TSPC_IR_INVENTORY"))
    parser.add_argument("--report", type=Path, default=os.environ.get("TSPC_IR_REPORT"))
    args = parser.parse_args()
    tools = {"tspc-opt": args.tspc_opt, "FileCheck": args.filecheck}
    for name, executable in tools.items():
        if not executable or not shutil.which(executable):
            parser.error(f"missing executable for {name}: {executable}")
    if args.report and not args.inventory:
        parser.error("report requires an independent inventory")
    required = population(args.inventory) if args.inventory else []
    observed, failures = [], []
    files = sorted(args.test_dir.glob("*.mlir"))
    if not files:
        failures.append(["missing", "all fixtures"])
    count = 0
    for source in files:
        text = source.read_text()
        directives = [line.split("// RUN:", 1)[1].strip() for line in text.splitlines()
                      if line.startswith("// RUN:")]
        if not directives:
            failures.append(["missing", source.name, "RUN directives"])
            continue
        for directive in directives:
            try:
                run(source, directive, tools)
            except (RuntimeError, ValueError, OSError) as exc:
                failures.append(["failed", source.name, directive, str(exc)])
                continue
            observed.append((source.name, "runs", directive))
            if "--verify-diagnostics" in directive:
                # The diagnostic verifier just matched each individual error.
                for reason in re.findall(r"//\s*expected-error[^\n{]*\{\{(.*?)\}\}", text):
                    observed.append((source.name, "errors", reason))
            count += 1
    if args.inventory:
        comparison = compare(required, observed, failures)
        if args.report:
            args.report.write_text(json.dumps(comparison, indent=2) + "\n")
        failures = comparison["differences"]
    if failures:
        raise SystemExit("\n".join(" ".join(map(str, row)) for row in failures))
    print(f"{args.test_dir.name}: {len(files)} fixtures, {count} RUN pipelines passed")


if __name__ == "__main__":
    main()
