"""All Unique body fixtures, including declared dynamic inverse indices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import compiler_device_upstream as upstream
import compiler_device_execution as d
from compiler_ir_evaluation import tensor


def check(case):
    key, _, graph, (xs, ys) = case
    source = graph.SerializeToString(deterministic=True)
    inputs = upstream.bindings(graph.graph.input, xs)
    expected = upstream.bindings(graph.graph.output, ys)
    data = next(iter(inputs.values()))
    attributes = {v.name: v.i for v in graph.graph.node[0].attribute}
    width = data.shape[attributes["axis"]] if "axis" in attributes else data.size
    layout = {}
    for k, port in enumerate(graph.graph.output):
        shape = [v.dim_value if v.HasField("dim_value") else -1 for v in port.type.tensor_type.shape.dim]
        if -1 in shape:
            layout[k] = shape, data.size if k == 0 else width
    assert len(layout) in (0, 4)
    codes = None if layout else {"success": 0, "invalid_shape": 2}
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{key}/{profile}/{mode}", source=d.digest(source), comparison=True,
                       feeds=[d.digest(x.tobytes()) for x in inputs.values()],
                       expected={k: tensor(x) for k, x in expected.items()}, observed={}, layout=layout)

            def compare(name, actual, ref):
                row["observed"][name] = tensor(actual)
                assert row["observed"][name] == row["expected"][name], (name, actual, ref)

            try:
                elf, manifest, info = d.compile_program(args, profile, mode, source)
                row.update(info)
                r = d.execute(profile, elf, manifest, inputs, expected, 0 if codes else None,
                              codes, layout, comparator=compare)
                row.update(cycles=r["cycles"], status=r["status"], dimensions=r["dimensions"])
                assert row["expected"] == row["observed"] and row["cycles"] > 0
            except (AssertionError, KeyError, TypeError, ValueError, RuntimeError, StopIteration) as exc:
                row["failure"] = str(exc)[:900]
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    population = upstream.inventory()
    assert len(population) == 4816 and upstream.fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [c for c in population if c[1] == "numeric" and c[2].graph.node[0].op_type == "Unique"]
    assert len(cases) == 19
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [r for group in pool.map(check, cases) for r in group]
    args.report.write_text(json.dumps(rows) + "\n")
    assert len(rows) == 19 * d.VARIANTS_PER_CASE and sum(len(r["layout"]) == 4 for r in rows) == 18 * d.VARIANTS_PER_CASE
    assert {r["id"] for r in rows} == {f"{c[0]}/{p}/{m}" for c in cases for p in d.PROFILES
                                       for m in ("mandatory", "selected")}
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
