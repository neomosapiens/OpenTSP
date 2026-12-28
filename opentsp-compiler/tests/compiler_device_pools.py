"""Read, update and fork computed device pools with live row indices."""
from concurrent.futures import ThreadPoolExecutor
import json

import torch

import compiler_device_execution as d
from compiler_device_state import options
from compiler_serving_semantics import Branching, archive, capture, fixtures, fx


def source(fmt, domain, step, inputs):
    if fmt == "export":
        program = torch.export.export(step, inputs, strict=False)
        return archive(program), list(program.graph_signature.user_inputs)
    specs = [(f"a{i}", list(t.shape), fx.DT[t.dtype], "runtime") for i, t in enumerate(inputs)]
    body = fx.module(step, specs, inputs).replace("opentsp.", domain + ".").encode()
    return body, [s[0] for s in specs]


def cases():
    for name, inputs in fixtures().items():
        if name not in ("read_rows", "kv_write", "state_read", "state_write"):
            continue
        for domain in ("opentsp", "porbeagle"):
            step, args = capture(domain, name, inputs)
            for fmt in ("export", "stablehlo"):
                yield f"{domain}/{fmt}/{name}", fmt, step, args, 2 if name == "kv_write" else 1
    pool = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    for name, data in (("read_rows", (pool, torch.tensor([[-1, 0], [-3, 2]]))),
                       ("state_write", (pool, torch.tensor([-3, 1, 0]), pool[:3].flip(0)))):
        step, args = capture("opentsp", name, data)
        yield "opentsp/export/" + name + "-many", "export", step, args, 1
    yield "opentsp/export/fork", "export", Branching(), (pool, torch.tensor([2]),
            torch.tensor([[8, 10, -1.]]), torch.tensor([[-3, -2, 16.]])), 1


def variants(inputs, slot):
    yield inputs, 0
    current = list(inputs)
    current[0] = inputs[0].flip(0) + 1
    current[slot] = torch.full_like(inputs[slot], -inputs[0].shape[0])
    yield tuple(current), 0
    for bad in (inputs[0].shape[0], -inputs[0].shape[0] - 1):
        current[slot] = torch.full_like(inputs[slot], bad)
        yield tuple(current), 1
    if inputs[slot].dtype == torch.int64:
        current[slot] = torch.full_like(inputs[slot], 2**32 + 1)
        yield tuple(current), 1


def prepare(item):
    name, fmt, step, inputs, slot = item
    blob, names = source(fmt, name.split("/")[0], step, inputs)
    trials = []
    for values, status in variants(inputs, slot):
        feeds = {key: x.numpy() for key, x in zip(names, values, strict=True)}
        if not status:
            result = step(*values)
            expected = {i: t.numpy() for i, t in enumerate((result,) if isinstance(result, torch.Tensor) else result)}
        trials.append((feeds, expected, status))
    return name, fmt, blob, trials


def compare(item):
    name, fmt, blob, trials = item
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(blob), calls=[])
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, blob, format_name=fmt)
                row.update(info)
                for feeds, expected, code in trials:
                    actual = d.execute(profile, elf, manifest, feeds, expected, code)
                    row["calls"].append(dict(feeds=[d.digest(t.tobytes()) for t in feeds.values()],
                                             expected=[] if code else [d.digest(t.tobytes()) for t in expected.values()],
                                             observed=actual.get("observed", []), status=actual["status"],
                                             required=code, cycles=actual["cycles"]))
            except (AssertionError, RuntimeError, ValueError, KeyError) as error:
                row["failure"] = str(error)[:680]
            rows.append(row)
    return rows


if __name__ == "__main__":
    args = options()
    prepared = [prepare(item) for item in cases()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(compare, prepared) for row in group]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len(rows) == len({row["id"] for row in rows}) == 19 * d.VARIANTS_PER_CASE
    failures = [row for row in rows if "failure" in row]
    assert not failures, (len(failures), failures[0]["id"], failures[0]["failure"])
    assert all(len(r["calls"]) >= 4 for r in rows)
    assert all(c["observed"] == c["expected"] and c["required"] == c["status"] and c["cycles"] > 0
               for r in rows for c in r["calls"])
