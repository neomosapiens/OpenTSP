"""Preserve the scale, zero point and axis in direct quantized StableHLO."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
import subprocess

from compiler_stable_fixtures import fixtures

QTYPE = re.compile(r'!quant\.uniform<[^>]+>')


def signatures(text):
    # Match each occurrence and each position in the actual op signature.
    # The module also carries a copy of element types in its semantic facts.
    return [{"name": m[1], "slots": QTYPE.findall(m[2])}
            for m in re.finditer(r'^    %.*? = "(stablehlo\.\w+)".*? : (\(.*)$', text, re.M)]


def check(case):
    raw = case["program"].encode()
    expected = signatures(case["program"])
    assert any(r["slots"] for r in expected)
    row = dict(id=case["id"], expected=expected, upstream=case["upstream"], matched=False)
    for stage, command in [
            ("import", [args.driver, "--format=stablehlo"]),
            ("structured", [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]),
            ("roundtrip", [args.opt, "--verify-roundtrip", "--mlir-print-op-generic"])]:
        p = subprocess.run(command, input=raw, capture_output=True)
        if p.returncode:
            return dict(row, stage=stage, error=p.stderr.decode()[:200])
        raw = p.stdout
        row[stage] = sha256(raw).hexdigest()
    have = signatures(raw.decode())
    return dict(row, matched=have == expected, observed=have)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "report", "source", "tools"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    rows = [check(c) for c in fixtures(args) if c["id"].startswith("quantized_ops/")]
    args.report.write_text(json.dumps(rows) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 11 and not bad, f"{len(bad)} quantized StableHLO signatures missing or changed {bad[:3]}"
