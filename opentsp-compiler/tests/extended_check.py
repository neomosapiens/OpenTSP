#!/usr/bin/env python3
"""Scheduled installed-artifact synthetic campaigns; no model downloads or resume skips.

Selected collective, tensor-parallel, context-parallel, and synthetic generalization
cases complement the installed gate. Model-dependent placement, serving, and context
campaigns plus task-quality metrics remain separate.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from qualification_report import begin
    begin(args.out, "scheduled_extended")
    if not __debug__:
        parser.error("extended qualification requires assertions")
    tools = [os.environ.get(name) for name in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")]
    if any(not tool or not shutil.which(tool) for tool in tools):
        parser.error("TSPC_OPT, TSPC_SCHED and OTS_ASM must name executables")
    import collective_plan_check as c2
    import tensor_parallel_check as c3
    import context_dp_check as c6
    import generalization_check as generalization
    from types import SimpleNamespace

    args.work.mkdir(parents=True, exist_ok=True)
    config = SimpleNamespace(tspc_opt=tools[0], tspc_sched=tools[1], asm=tools[2])
    report = {"tier": "scheduled_extended", "skipped": [], "cases": {}, "passed": False,
              "model_quality": "not_measured", "coverage": {
                  "collectives": "verifier, native collectives, overlap, link safety",
                  "tensor_parallel": "synthetic vocab argmax and TP=1/2/4/8 identity",
                  "context_parallel": "synthetic context parallelism",
                  "generalization": "synthetic Gemma/Cohere/Mixtral and replicated slices"},
              "outside_this_tier": ["model-dependent placement, serving, and context cases",
                                    "Pythia checkpoint/token campaign", "perplexity/task quality"]}

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    def reject_failure(value):
        if isinstance(value, dict):
            if value.get("passed") is False:
                raise AssertionError(value)
            if "cases" in value and not value["cases"]:
                raise AssertionError("empty campaign")
            for child in value.values():
                reject_failure(child)
        elif isinstance(value, list):
            for child in value:
                reject_failure(child)

    campaigns = (
        ("c2_verifier", lambda path: c2.check1_verifier(*tools[:2], path)),
        ("c2_collectives", lambda path: c2.check2_collectives(*tools, path)),
        ("c2_overlap", lambda path: c2.check3_chunked_overlap(*tools, path)),
        ("c2_links", lambda path: c2.check4_link_safety_checker(tools[1])),
        ("c3_vocab", lambda path: c3.check3_vocab_argmax(*tools, path)),
        ("c6_context", lambda path: c6.check1_context_parallelism(*tools, path)),
        ("gemma", lambda path: generalization.run_gemma_suite(config, path)),
        ("cohere", lambda path: generalization.run_cohere_suite(config, path)),
        ("mixtral", lambda path: generalization.run_mixtral_suite(config, path)),
        ("replicated_slice", lambda path: generalization.run_replicated_slice_suite(config, path)),
    )
    for name, run in campaigns:
        print(f"[extended] {name}", flush=True)
        start = time.monotonic()
        try:
            result = run(str(args.work / name))
            reject_failure(result)
            report["cases"][name] = {"passed": True, "seconds": time.monotonic() - start, "result": result}
            save()
        except Exception as error:
            report["cases"][name] = {"passed": False, "error": str(error)}
            save()
            raise
    report["passed"] = True
    save()


if __name__ == "__main__":
    main()
