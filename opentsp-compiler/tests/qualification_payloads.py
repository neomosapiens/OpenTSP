"""Recompute numerical evidence from retained, independently hashed payloads."""

import numpy as np
from qualification_observations import require
from tspc.compilation import file_digest


def validate_matrix(report, expected):
    records = report["cases"]
    require(
        report["passed"] is True
        and expected
        and len(expected) == len(set(expected))
        and expected == report["expected_case_ids"] == [r["id"] for r in records],
        "case inventory mismatch",
    )
    for record in records:
        cycles = record.get("native_cycles", record.get("cycles"))
        require(
            record["outcome"] == "passed"
            and type(cycles) is int
            and cycles > 0
            and type(record["chips"]) is int
            and record["chips"] > 0,
            "missing execution " + record["id"],
        )


def validate_prefix(directory, reference, entry, full, policy, state_policy):
    from qwen35_fidelity_validation import (
        compare_greedy_ids,
        compare_logits,
        compare_state_set,
        compare_untouched_states,
    )

    phase, prompt, step = entry["phase"], entry["prompt"], entry["reference_step"]
    name = f"{phase}-{prompt}-{step}.npz"
    actual = directory / ("actual-" + name)
    require(file_digest(actual) == entry["actual_sha256"], "changed device outputs " + name)
    with np.load(reference / "quantized.npz", allow_pickle=False) as logits:
        key = ("logits_" if phase == "teacher" else "generation_logits_") + str(prompt)
        row = logits[key][step]
    layers = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(24)]
    with (
        np.load(actual, allow_pickle=False) as values,
        np.load(reference / "states" / name, allow_pickle=False) as states,
    ):
        payload = "logits" if full else "sampled_token_ids"
        metric = (
            compare_logits(values[payload], row, policy["compiler_fidelity"])
            if full
            else compare_greedy_ids(values[payload], row)
        )
        require(metric == entry["logits" if full else "device_greedy"], "logit metric mismatch " + name)
        measured = compare_state_set({k: values[k] for k in states.files}, dict(states), layers, state_policy)
        require(measured == entry["states"], "state metric mismatch " + name)
        reserved = {
            key + suffix
            for key in states.files
            for suffix in (
                ("_padding",)
                if key.endswith(("_conv", "_rec"))
                else ("_future_usable", "_reserved_0", "_reserved_48")
            )
        }
        require(
            set(values.files) == set(states.files) | reserved | {payload}, "state payload inventory " + name
        )
        compare_untouched_states({k: values[k] for k in reserved})
