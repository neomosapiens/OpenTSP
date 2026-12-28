"""Offline CLI entrypoint for standalone external configurator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contracts import (
    candidate_from_dict,
    candidate_from_evaluation,
    requirements_from_dict,
)
from .planner import configure, evaluate_held_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone OpenTSP external service configurator")
    parser.add_argument("--catalog", type=Path, required=True, help="JSON list of candidate evaluations")
    parser.add_argument("--requirements", type=Path, required=True, help="JSON ServiceRequirements specification")
    parser.add_argument("--held-out", type=Path, default=None, help="Optional held-out observations JSON")
    parser.add_argument("--out", type=Path, required=True, help="Output recommendation report JSON")
    args = parser.parse_args(argv)

    raw_cat = json.loads(args.catalog.read_text())
    candidates = [
        candidate_from_dict(item) if "deployment_id" in item else candidate_from_evaluation(item)
        for item in raw_cat
    ]
    req = requirements_from_dict(json.loads(args.requirements.read_text()))
    report = configure(candidates, req)
    out = report.to_dict()
    if args.held_out is not None:
        held_obs = json.loads(args.held_out.read_text())
        out["calibration"] = evaluate_held_out(report, observed_metrics=held_obs).to_dict()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
