"""Execute upstream ONNX ImageDecoder graphs on the ISS by codec group."""
import argparse
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, numpy_helper

import compiler_device_execution as d
from worker_pool import worker_pool
from compiler_ir_evaluation import tensor
from compiler_upstream_execution import fingerprint, inventory


def to_array(v):
    return numpy_helper.to_array(v) if isinstance(v, TensorProto) else np.asarray(v)


def digest_val(arr):
    return d.digest(np.ascontiguousarray(arr).tobytes())


def check_one(task):
    case_idx, tool_paths, key, source, inputs, expected, profile, mode = task
    tools = argparse.Namespace(driver=Path(tool_paths[0]), opt=Path(tool_paths[1]), sched=Path(tool_paths[2]))
    codes = {"success": 0, "invalid_shape": 2}
    row = dict(
        id=f"{key}/{profile}/{mode}",
        source=d.digest(source),
        comparison=True,
        feeds=[digest_val(x) for x in inputs.values()],
        expected=[digest_val(y) for y in expected.values()],
    )
    observed_tensors = {}
    def compare(port, actual, ref):
        observed_tensors[port] = tensor(actual)
        assert actual.dtype == ref.dtype and actual.shape == ref.shape, (port, actual.dtype, ref.dtype, actual.shape, ref.shape)
        assert np.array_equal(actual, ref), (port, actual[:2, :2].tolist(), ref[:2, :2].tolist())
    try:
        elf, manifest, info = d.compile_program(tools, profile, mode, source)
        row.update(info)
        result = d.execute(profile, elf, manifest, inputs, expected, 0, codes, comparator=compare)
        row.update(cycles=result["cycles"], status=result["status"], observed=result["observed"])
        assert row["observed"] == row["expected"] and row["cycles"] > 0
        assert set(observed_tensors) == set(expected)
    except (AssertionError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        row["failure"] = str(exc)[:700]
    return case_idx, row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--formats", nargs="+", required=True)
    args = parser.parse_args()
    entries = inventory()
    assert len(entries) == 4816 and fingerprint(entries) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [
        item for item in entries
        if [n.op_type for n in item[2].graph.node] == ["ImageDecoder"]
        and any(f"decode_{fmt}_" in item[0] for fmt in args.formats)
    ]
    assert cases, args.formats
    tool_paths = (str(args.driver), str(args.opt), str(args.sched))
    tasks = []
    for idx, (key, _, graph, (xs, ys)) in enumerate(cases):
        source = graph.SerializeToString(deterministic=True)
        inputs = {p.name: to_array(x) for p, x in zip(graph.graph.input, xs, strict=True)}
        expected = {p.name: to_array(y) for p, y in zip(graph.graph.output, ys, strict=True)}
        for profile in d.PROFILES:
            for mode in ("mandatory", "selected"):
                tasks.append((idx, tool_paths, key, source, inputs, expected, profile, mode))
    grouped = [[] for _ in range(len(cases))]
    with worker_pool(args.jobs, "fork") as pool:
        for idx, row in pool.map(check_one, tasks):
            grouped[idx].append(row)
    rows = []
    for idx, group in enumerate(grouped):
        if all("failure" not in r for r in group):
            ref_obs = group[0]["observed"]
            for r in group[1:]:
                assert r["observed"] == ref_obs, (cases[idx][0], r["id"])
        rows.extend(group)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    ids = {f"{c[0]}/{p}/{m}" for c in cases for p in d.PROFILES for m in ("mandatory", "selected")}
    assert len(rows) == len(ids) and {r["id"] for r in rows} == ids
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
