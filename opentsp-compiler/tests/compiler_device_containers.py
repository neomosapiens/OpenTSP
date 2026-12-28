"""Trace all structured container cases to device values, including absent and empty cases."""
from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch

import numpy as np
from onnx import TensorProto as T, helper as h

import compiler_container_check as cases
import compiler_device_execution as d
from compiler_device_state import options
from compiler_onnx_import_check import model, tensor


def population():
    joined = [[0, i, 0] for i in range(4)] + [[1, 4, 3]] + [[0, i, 0] for i in range(5, 8)]
    with patch.object(cases, "observe") as observer:
        cases.sequences()
    assert len(observer.call_args_list) == 12
    for call in observer.call_args_list:
        name, graph, values = call.args[:3]
        feeds = dict(zip((x.name for x in graph.graph.input), values, strict=True))
        x = values[0]
        if name.startswith("sequence-"):
            a, b, index = values
            n, m = len(a), len(b)
            dynamic = {1: ([-1, 2], 2*max(n, m))} if n != m else {}
            samples = []
            for i in (int(index), -3, 2, -1, 1, -4, 3, 2**32, -(2**32)+1):
                valid = -3 <= i < 3
                expected = {"joined": np.concatenate([b, a, b]), "picked": [b, a, b][i if valid else 0],
                            "exists": np.asarray(True), "count": np.int64(3), "s": np.int64(3), 0: a, 1: b, 2: a}
                samples.append(({**feeds, "i": np.asarray(i, np.int64)}, expected, int(not valid)))
            yield name, graph, joined, dynamic, None, samples
        elif name.startswith("stack-"):
            axis = int(name[6:])
            yield name, graph, None, {}, None, [(feeds, {"out": np.stack(values, axis=axis)}, None)]
        elif name == "absent":
            yield name, graph, None, {}, None, [(feeds, {"flag": np.asarray(False), "x": x}, None)]
        elif name == "removed":
            yield name, graph, None, {}, None, [(feeds, {"len": np.asarray(0, np.int64)}, None)]
        else:
            assert name == "empty-read"
            yield name, graph, None, {}, {"success": 0, "invalid_shape": 2}, [(feeds, {"out": x}, 2)]

    graph = model([h.make_node("SequenceConstruct", ["x", "y"], ["s"]),
                   h.make_node("SequenceInsert", ["s", "v", "idx"], ["long"]),
                   h.make_node("SequenceErase", ["long", "del"], ["cut"]),
                   h.make_node("ConcatFromSequence", ["cut"], ["out"], axis=-1)],
                  [tensor(k, [2, 3]) for k in ("x", "y", "v")] + [tensor(k, [], T.INT64) for k in ("idx", "del")],
                  [tensor("out", [2, 6])])
    data = {key: np.arange(6, dtype=np.float32).reshape(2, 3) + j*10 for j, key in enumerate(("x", "y", "v"))}
    samples = []
    for insert in (-3, -2, -1, 0, 1, 2, 3, 2**32):
        for remove in (-4, -3, -1, 0, 1, 2, 3, -(2**32)):
            valid = -2 <= insert <= 2 and -3 <= remove < 3
            pieces = [data["x"], data["y"]]
            if valid:
                pieces.insert(insert, data["v"])
                del pieces[remove]
            samples.append(({**data, "idx": np.int64(insert), "del": np.int64(remove)},
                            {"out": np.concatenate(pieces, -1)}, int(not valid)))
    yield "live-edit", graph, None, {}, None, samples


def check(item):
    name, graph, tree, dynamic, codes, samples = item
    blob = graph.SerializeToString(deterministic=True)
    shapes = [v.shape for v in samples[0][0].values()]
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(blob), calls=[
                dict(required=code or 0, feeds=[d.digest(v.tobytes()) for v in data.values()],
                     expected=[] if code else [d.digest(v.tobytes()) for v in ref.values()])
                for data, ref, code in samples])
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, blob, shapes)
                row.update(info)
                for (data, ref, code), entry in zip(samples, row["calls"], strict=True):
                    result = d.execute(profile, elf, manifest, data, ref, code, codes, dynamic, output_tree=tree)
                    entry.update(cycles=result["cycles"], observed=result.get("observed", []),
                                 shapes=result.get("dimensions"), status=result["status"])
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


if __name__ == "__main__":
    args = options()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for result in pool.map(check, list(population())) for row in result]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 13 * d.VARIANTS_PER_CASE
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert sum(len(r["calls"]) for r in rows) == 124 * d.VARIANTS_PER_CASE
    assert all(c["expected"] == c["observed"] and c["cycles"] > 0 for r in rows for c in r["calls"])
