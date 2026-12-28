"""Execute the complete generated ONNX inventory in isolated processes."""

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from onnx_generated_dags import corpus, preserved_case

from planner import check
from worker_pool import worker_pool


def execute(job):
    from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
    from tspc.onnx import import_onnx

    case, profile = job
    tools = [os.environ[k] for k in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")]
    with TemporaryDirectory() as work:
        program = import_onnx(case.model)
        m = DeploymentManifest.read(
            program.compile(*tools, work_dir=work, profile=profile, chip_budget=3)
        )
        topo = m.topology()
        cluster = BundleLoader(tools[2]).load(
            admit_cluster(m, range(topo["chips"]), topo), program.weights.__getitem__
        )
        try:
            with patch(
                "onnx.reference.ReferenceEvaluator.run", side_effect=ValueError("host inference")
            ):
                result = cluster.invoke_replica(0, case.feeds)
            check(result.cycles > 0 and set(result.outputs) == set(case.expected), "execution")
            for name, value in case.expected.items():
                np.testing.assert_array_equal(result.outputs[name], value, strict=True)
        finally:
            cluster.close()
        return dict(
            id=case.identity + "/" + profile,
            cycles=result.cycles,
            chip_count=topo["chips"],
            outputs=sorted(case.expected),
            route=m.data["execution_kind"],
            source=sha256(case.model.SerializeToString(deterministic=True)).hexdigest(),
        )


if __name__ == "__main__":
    import sys
    from concurrent.futures import as_completed

    from tspc.compilation import python_identity

    rows = {}
    jobs = [(case, p) for case in [*corpus(), preserved_case()] for p in ("mini", "ref")]
    expected = [case.identity + "/" + p for case, p in jobs]
    check(len(set(expected)) == len(jobs) == 38, "inventory")
    identity = python_identity()
    out = Path(sys.argv[1])

    def publish(done):
        out.write_text(
            json.dumps(
                dict(
                    compiler=identity,
                    complete=done,
                    expected=expected,
                    cases=[rows[k] for k in expected if k in rows],
                ),
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )

    publish(False)
    with worker_pool(os.environ.get("JOBS", "4")) as pool:
        for future in as_completed([pool.submit(execute, j) for j in jobs]):
            row = future.result()
            rows[row["id"]] = row
            publish(False)
    check(set(rows) == set(expected), "coverage")
    publish(True)
