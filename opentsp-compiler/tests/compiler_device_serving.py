"""Compile ordinary composite imports and replay changed data on the same instruction image."""
from concurrent.futures import ThreadPoolExecutor
import json

import torch

import compiler_device_execution as d
from compiler_device_pools import source
from compiler_device_state import options
from compiler_serving_semantics import cases, capture


def selected(operators):
    for key, name, fmt, step, args in cases():
        if name in operators:
            yield key, fmt, step, args


def variants(step, inputs):
    yield inputs
    yield (-inputs[0].flip(-1).contiguous(), *inputs[1:])


def prepare(item, feeds):
    name, fmt, step, inputs = item
    blob, names = source(fmt, name.split("/")[0], step, inputs)
    trials = []
    for values in feeds(step, inputs):
        data = {key: x.numpy() for key, x in zip(names, values, strict=True)}
        output = step(*values)
        reference = {i: x.numpy() for i, x in enumerate(output if isinstance(output, tuple) else (output,))}
        trials.append((data, reference))
    return name, fmt, blob, trials


def run(population, count, feeds=variants):
    args = options()
    prepared = [prepare(item, feeds) for item in population]

    def compare(item):
        name, fmt, blob, trials = item
        rows = []
        for profile in d.PROFILES:
            for mode in ("mandatory", "selected"):
                row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(blob), calls=[
                    dict(feeds=[d.digest(t.tobytes()) for t in inputs.values()],
                         expected=[d.digest(t.tobytes()) for t in reference.values()])
                    for inputs, reference in trials])
                try:
                    elf, manifest, info = d.compile_program(args, profile, mode, blob, format_name=fmt)
                    row.update(info)
                    for entry, (inputs, expected) in zip(row["calls"], trials, strict=True):
                        actual = d.execute(profile, elf, manifest, inputs, expected)
                        entry.update(observed=actual["observed"], cycles=actual["cycles"])
                except (AssertionError, RuntimeError, ValueError, KeyError) as error:
                    row["failure"] = str(error)[:690]
                rows.append(row)
        return rows

    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = [row for group in pool.map(compare, prepared) for row in group]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len(rows) == len({row["id"] for row in rows}) == count * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(len(r["calls"]) >= 2 for r in rows)
    assert all(c["observed"] == c["expected"] and c["cycles"] > 0 for r in rows for c in r["calls"])


def selectors():
    yield from selected({"topk_mask", "vocab_argmax", "rope", "rope_partial", "rope_interleaved"})
    # Interleaved equal maxima in a row that crosses vectors on mini.
    x = torch.tensor([[3., -2., 3., -4., -7., 1.] * 3 + [3.], [-1.] * 19])
    for name, scalars in (("topk_mask", [4]), ("vocab_argmax", [])):
        step, args = capture("opentsp", name, [x, *scalars])
        yield f"wide/{name}", "export", step, args


if __name__ == "__main__":
    run(selectors(), 27)
