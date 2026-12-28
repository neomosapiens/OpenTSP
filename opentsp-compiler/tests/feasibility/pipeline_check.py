"""Reconcile source obligations with independently checked ISS executions."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from onnx_contract_cases import corpus as typed
from onnx_generated_dags import corpus, preserved_case
from tspc.contracts import DeploymentConfig, digest
from tspc.deployment import load
from tspc.pipeline import compile_onnx, evaluate
from worker_pool import worker_pool


def inventory():
    for family, cases, expected in (
        (
            "generated",
            [*corpus(), preserved_case()],
            "0448b52834511cdae63f48416497c5d39055898ebbe0e2ec2be8f7b12e7e104b",
        ),
        (
            "typed",
            list(typed()),
            "67ff5058f545c601c008e5b4e3cb5adc7dc5d8d1d3237e11d1af32231d765044",
        ),
    ):
        names = sorted(c.identity for c in cases)
        if (
            len(set(names)) != len(names)
            or sha256("\n".join(names).encode()).hexdigest() != expected
        ):
            raise ValueError("changed inventory " + family)
        for c in cases:
            for profile in ("mini", "ref"):
                yield family, c, profile


def identity(arrays):
    return digest(
        {k: (v.shape, v.dtype.str, sha256(v.tobytes()).hexdigest()) for k, v in arrays.items()}
    )


def obligation(job):
    family, case, profile = job
    expected = case.expected if family == "generated" else {"out": case.expected}
    return dict(
        family=family,
        case=case.identity,
        profile=profile,
        source=sha256(case.model.SerializeToString(deterministic=True)).hexdigest(),
        inputs=identity(case.feeds),
        expected=identity(expected),
    )


def run(job):
    family, case, profile = job
    row = obligation(job)
    expected = case.expected if family == "generated" else {"out": case.expected}
    try:
        with (
            TemporaryDirectory() as work,
            patch("onnx.reference.ReferenceEvaluator.run", side_effect=AssertionError),
        ):
            d = compile_onnx(
                case.model, work_dir=work, config=DeploymentConfig(profile=profile, route="static")
            )
            with load(d) as inst:
                actual = inst.invoke(case.feeds)
                if (
                    actual.outputs.keys() != expected.keys()
                    or actual.cycles <= 0
                    or actual.cycles != d.cycles
                    or inst.capabilities.policy != "device-resident"
                ):
                    raise ValueError("missing outputs, wrong policy or execution")
                errors = []
                for k, v in expected.items():
                    y = actual.outputs[k]
                    if family == "typed" and v.dtype.kind == "f":
                        np.testing.assert_allclose(y, v, rtol=1e-5, atol=1e-5, strict=True)
                        finite = np.isfinite(v)
                        errors.append(
                            float(np.max(np.abs(y[finite].astype(float) - v[finite]), initial=0))
                        )
                    else:
                        np.testing.assert_array_equal(y, v, strict=True)
            evidence = evaluate(d)
            row.update(
                cycles=actual.cycles,
                result=identity(actual.outputs),
                deployment=d.identity,
                route=d.route,
                error_max=max(errors, default=0),
                provenance=evidence["provenance"],
                image_bytes=evidence["image_bytes"],
                launches=evidence["launches"],
            )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[-500:]}"
    return row


def reconcile(report, jobs):
    # Historical reports predate the additional binding observations.
    if "edge_observations" in report:
        from feasibility.obligations import required_edges, reconcile_edges

        masks = required_edges(("fixed-or-runtime",) * 3)
        problems = reconcile_edges(masks, **report["edge_observations"])
        if problems:
            raise ValueError(f"Concat binding obligations: {problems}")
    rows = report["cases"]
    if len(rows) != 398 or len(jobs) != 398:
        raise ValueError("incomplete coverage")
    for row, job in zip(rows, jobs, strict=True):
        if (
            "error" in row
            or any(row[k] != v for k, v in obligation(job).items())
            or row["provenance"]["compiler"] != report["compiler"]
            or row["cycles"] <= 0
            or row["route"] != "static"
            or (row["family"] == "generated" and row["result"] != row["expected"])
        ):
            raise ValueError(row)


if __name__ == "__main__":
    from tspc.compilation import python_identity

    jobs = list(inventory())
    compiler = python_identity()
    with worker_pool(os.getenv("JOBS", "4")) as pool:
        rows = list(pool.map(run, jobs))
    report = dict(compiler=compiler, cases=rows)
    Path(sys.argv[1]).write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    reconcile(report, jobs)
    print("Matched", len(rows), "source cases")
