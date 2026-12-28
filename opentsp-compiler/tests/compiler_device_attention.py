"""Trace masked, paged, sink and dual-pool attention over changing runtime contents."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

import compiler_device_execution as d
from compiler_device_pools import source
from compiler_device_serving import selected
from compiler_device_state import options


def trials(key, inputs):
    yield inputs, 0
    values = list(inputs)
    values[0] = -values[0].flip(-1).contiguous()
    if "paged_attention" in key:
        values[3] = values[3].flip(-1).contiguous()
        values[4] = torch.full_like(values[4], 2)
        yield tuple(values), 0
        if values[3].shape[1] > 1:
            # Poison a completely inactive second page.
            saved = values[3].clone()
            values[3] = saved.clone()
            values[3][:, 1] = 1000000
            yield tuple(values), "same"
            values[3] = saved
        valid = values[3].clone()
        for bad in (-1, 1000000):
            values[3] = torch.full_like(valid, bad)
            yield tuple(values), 1
        values[3] = valid
        for bad in (-1, 1000000):
            values[4] = torch.full_like(values[4], bad)
            yield tuple(values), 2
    elif "pool_sink" in key:
        mask = 2 if "dual" in key else 3
        values[mask] = torch.full_like(values[mask], -torch.inf)
        values[1] = torch.full_like(values[1], torch.nan)
        if mask == 3:
            values[2] = torch.full_like(values[2], torch.nan)
        yield tuple(values), 0
    else:
        values[1] = values[1].flip(-1).contiguous()
        yield tuple(values), 0


def prepare(item):
    name, fmt, step, inputs = item
    blob, names = source(fmt, name.split("/")[0], step, inputs)
    tests = []
    for values, code in trials(name, inputs):
        if code == 0:
            expected = step(*values).numpy()
        if code == "same":
            code = 0
        data = {key: x.numpy() for key, x in zip(names, values, strict=True)}
        tests.append((data, {0: expected}, code))
    return name, fmt, blob, tests


def run(operators, count):
    args = options()
    population = [prepare(item) for item in selected(operators)]

    def check(item):
        name, fmt, blob, tests = item
        paged = "paged_attention" in name
        codes = {"success": 0, "index_out_of_range": 1, "invalid_shape": 2}
        rows = []
        for profile in d.PROFILES:
            for mode in ("mandatory", "selected"):
                row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(blob), calls=[
                    dict(feeds=[d.digest(x.tobytes()) for x in data.values()], required=code,
                         expected=[] if code else [d.digest(out[0].tobytes())])
                    for data, out, code in tests])
                try:
                    elf, manifest, info = d.compile_program(args, profile, mode, blob, format_name=fmt)
                    row.update(info)
                    for entry, (data, out, code) in zip(row["calls"], tests, strict=True):
                        def compare(slot, actual, target):
                            assert slot == 0 and actual.dtype == target.dtype and np.isfinite(target).all()
                            np.testing.assert_allclose(actual, target, rtol=2e-5, atol=2e-6, equal_nan=False)
                            entry.update(max_abs=float(np.max(np.abs(actual - target))), reference=target.tobytes().hex(),
                                         execution=actual.tobytes().hex(), dtype=actual.dtype.str)
                        result = d.execute(profile, elf, manifest, data, out, code if paged else None,
                                           codes if paged else None, comparator=compare)
                        entry.update(observed=result.get("observed", []), status=result["status"], cycles=result["cycles"])
                except (AssertionError, RuntimeError, KeyError, ValueError) as error:
                    row["failure"] = str(error)[:660]
                rows.append(row)
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(check, population) for row in group]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == d.VARIANTS_PER_CASE * count, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all((c["status"] or 0) == c["required"] and c["cycles"] > 0 and
               (bool(c["required"]) or ("max_abs" in c and len(c["observed"]) == 1))
               for r in rows for c in r["calls"])


if __name__ == "__main__":
    run({"paged_attention", "paged_attention_masked", "attn_pool_sink", "dual_attn_pool_sink"}, 20)
