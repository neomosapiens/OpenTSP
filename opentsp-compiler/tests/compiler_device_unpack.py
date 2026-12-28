"""All nine upstream SplitToSequence cases, repeated with live split changes and malformed splits."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from onnx import helper

import compiler_device_execution as d
from compiler_device_state import options
from compiler_upstream_execution import inventory


def prepare(entry):
    name, _, graph, (values, result) = entry
    x = values[0]
    axis = next((helper.get_attribute_value(a) for a in graph.graph.node[0].attribute if a.name == "axis"), 0)
    feeds = {i.name: t for i, t in zip(graph.graph.input, values, strict=True)}
    variable = len(values) == 2
    count = values[1].size if variable and values[1].ndim else x.shape[axis]
    tree = [[1, 0, count], *[[0, i+1, 0] for i in range(count)]]
    dims = list(x.shape)
    dims[axis] = -1
    dynamic = {i+1: (dims, x.size) for i in range(count)} if variable else {}
    tests = []

    def sample(inputs, parts, code=0):
        expected = {graph.graph.output[0].name: np.asarray(len(parts), np.int64)}
        shape = list(x.shape)
        shape[axis] = 0
        for i in range(count):
            expected[i] = parts[i] if i < len(parts) else np.empty(shape, x.dtype)
        tests.append((inputs, expected, code))

    sample(feeds, result[0])
    if variable:
        updated = x[::-1].copy() + 5
        changed = dict(zip(feeds, (updated, values[1]), strict=True))
        key = graph.graph.input[1].name
        if values[1].ndim:
            for split in ([2, 1], [0, 3], [3, 0]):
                sample({**changed, key: np.array(split, values[1].dtype)}, np.split(updated, [split[0]], axis))
            bad = ([1, 1], [-1, 4], [2**32 + 1, 2])
        else:
            for width in (1, 4, 10, 2**32 + 1):
                parts = np.split(updated, list(range(width, x.shape[axis], width)), axis)
                sample({**changed, key: np.asarray(width, values[1].dtype)}, parts)
            bad = (0, -1, -(2**32) + 1)
        for wrong in bad:
            tests.append(({**changed, key: np.asarray(wrong, values[1].dtype)}, tests[0][1], 2))
    else:
        updated = -x[:, ::-1].copy()
        sample({graph.graph.input[0].name: updated}, [np.take(updated, i, axis) for i in range(count)])
    return name, graph.SerializeToString(deterministic=True), tree, dynamic, tests


def check(item):
    name, blob, tree, dynamic, tests = item
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(blob), calls=[
                dict(required=code, feeds=[d.digest(v.tobytes()) for v in data.values()],
                     expected=[] if code else [d.digest(v.tobytes()) for v in ref.values()])
                for data, ref, code in tests])
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, blob)
                row.update(info)
                for (data, ref, code), entry in zip(tests, row["calls"], strict=True):
                    result = d.execute(profile, elf, manifest, data, ref, code if dynamic else None,
                                       {"success": 0, "invalid_shape": 2}, dynamic, output_tree=tree)
                    entry.update(cycles=result["cycles"], observed=result.get("observed", []),
                                 shapes=result.get("dimensions"), status=result["status"])
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:650]
            rows.append(row)
    return rows


if __name__ == "__main__":
    args = options()
    population = [prepare(case) for case in inventory() if case[0].split("/")[1].startswith("test_split_to_sequence")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for result in pool.map(check, population) for row in result]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 9 * d.VARIANTS_PER_CASE
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert sum(len(r["calls"]) for r in rows) == 51 * d.VARIANTS_PER_CASE
    assert all(c["expected"] == c["observed"] and c["cycles"] > 0 for r in rows for c in r["calls"])
