"""Holdout against the same oracle with renamed values, PP15 and test/w16."""

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

from qwen35_generated import check, observed_links


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bundle", "original", "policy", "model", "reference", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    a = parser.parse_args()
    a.out.write_text('{"passed":false}\n')
    from opentsp_adapters.compiled_chip import CompiledChip
    from opentsp_vllm.contracts import PlanRequest, StepPlanError
    from qwen35_reference_identity import validate_reference_identity
    from tspc.compilation import file_digest, python_identity
    from tspc.loader import _write_json_atomic

    path = a.bundle / "deployment.json"
    data = json.loads(path.read_text())
    original = json.loads((a.original / "deployment.json").read_text())
    new = data["decoder_pipeline"]
    old = original["decoder_pipeline"]
    source = a.original / "stage.l0.mlir"
    renamed = re.sub(
        r"%v(?=[0-9]+\b)",
        "%temporary",
        source.read_text().replace("module @opentsp_step", "module @independent"),
    )
    check(
        file_digest(source) == old["source"]
        and new["source"] != old["source"]
        and renamed == (a.bundle / "stage.l0.mlir").read_text(),
        "not the renamed source",
    )
    check(
        data["profile"] == "test/w16"
        and original["profile"] == "test/w15"
        and new["config"]["stages"] == new["config"]["ranks"] == 15
        and old["config"]["stages"] == 16
        and new["spec"] == old["spec"]
        and new["tools"] == old["tools"]
        and data["quantization"] == original["quantization"],
        "wrong holdout target",
    )
    quality = json.loads((a.reference / "quality.json").read_text())
    validate_reference_identity(quality)
    check(
        quality["passed"]
        and file_digest(a.policy) == quality["policy_sha256"]
        and quality["checkpoint_identity"]
        == data["checkpoint_identity"]
        == original["checkpoint_identity"],
        "wrong reference",
    )
    for name, expected in quality["references"].items():
        check(file_digest(a.reference / name) == expected, "changed oracle")
    tokens = json.loads((a.reference / "tokens.json").read_text())["tokens"]
    check(len(tokens) == 3, "wrong prompt coverage")
    rows = []
    report = dict(
        scope="qwen.renamed15.control",
        passed=False,
        profile=data["profile"],
        python_compiler=python_identity(),
        deployment_sha256=file_digest(path),
        source=new["source"],
        original_source=old["source"],
        checkpoint_identity=data["checkpoint_identity"],
        policy_sha256=quality["policy_sha256"],
        reference_report_sha256=file_digest(a.reference / "quality.json"),
        harness_sha256=file_digest(__file__),
        steps=rows,
    )
    _write_json_atomic(a.out, report)
    trace = {k: new["trace"][k] for k in ("receive_sha256", "receive_count")}
    chip = CompiledChip(path, a.model, ots_asm=os.environ["OTS_ASM"])
    try:
        chip.load_model(str(a.model))
        stages = chip._replica.program.stages
        device = stages[0].runtime.sys
        check(device.chips == 15 and len(stages) == 1, "not a single PP15 system")
        device.set_activity_counting(True)
        with np.load(a.reference / "quantized.npz", allow_pickle=False) as oracle:
            for n, prompt in enumerate(tokens):
                ids = prompt + quality["quantized_generation"][n][:-1]
                for i, token in enumerate(ids):
                    ref = (
                        oracle[f"logits_{n}"][i]
                        if i < len(prompt)
                        else oracle[f"generation_logits_{n}"][i - len(prompt) + 1]
                    )
                    before = [device.activity_issued(c) for c in range(15)]
                    plan = chip.plan_step([PlanRequest(str(n), ids[: i + 1], [1, 2], i, 1)])
                    result = chip.step(plan)
                    work = [device.activity_issued(c) - before[c] for c in range(15)]
                    check(
                        min(work) > 0
                        and result.logits is None
                        and result.sampled_token_ids.tolist() == [int(np.argmax(ref))],
                        "control mismatch",
                    )
                    if i == 0:
                        try:
                            chip.step(plan)
                        except StepPlanError:
                            pass
                        else:
                            raise AssertionError("stale plan accepted")
                        check(
                            [device.activity_issued(c) - before[c] for c in range(15)] == work,
                            "stale plan issued device work",
                        )
                    rows.append(
                        dict(
                            prompt=n,
                            position=i,
                            token=token,
                            sampled=int(result.sampled_token_ids[0]),
                            work=work,
                            cycles=result.cycles,
                            links=observed_links(stages, trace),
                        )
                    )
                    _write_json_atomic(a.out, report)
                    print("control", n, i, "passed", flush=True)
    finally:
        chip.close()
    check(len(rows) == sum(map(len, tokens)) + 6, "incomplete run")
    _write_json_atomic(a.out, dict(report, passed=True))


if __name__ == "__main__":
    main()
