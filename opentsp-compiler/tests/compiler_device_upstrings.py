"""Execute all 54 upstream ONNX string graphs on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, numpy_helper

import compiler_device_execution as d
from compiler_upstream_execution import comparison, fingerprint, inventory
from worker_pool import available_jobs


def to_array(value):
    arr = numpy_helper.to_array(value) if isinstance(value, TensorProto) else np.asarray(value)
    if arr.dtype == object or arr.dtype.kind in ("S", "U"):
        return np.asarray(arr, dtype=object)
    return arr


def is_string_port(port):
    return port.type.HasField("tensor_type") and port.type.tensor_type.elem_type == TensorProto.STRING


def utf8_len(val):
    return len(bytes(val) if isinstance(val, (bytes, bytearray, np.bytes_)) else str(val).encode("utf-8"))


def max_string_bytes(arrays):
    best = 0
    for arr in arrays:
        if arr.dtype == object:
            for item in arr.reshape(-1):
                best = max(best, utf8_len(item))
    return best


def derive_case(key, graph, xs, ys):
    in_arrs = [to_array(x) for x in xs]
    out_arrs = [to_array(y) for y in ys]
    str_cap = max(4, max_string_bytes(in_arrs), max_string_bytes(out_arrs))
    input_strings = {i: str_cap for i, p in enumerate(graph.graph.input) if is_string_port(p)}
    output_strings = {i: str_cap for i, p in enumerate(graph.graph.output) if is_string_port(p)}

    output_dynamic = {}
    for i, p in enumerate(graph.graph.output):
        if p.type.HasField("tensor_type") and p.type.tensor_type.HasField("shape"):
            dims = [
                int(dim.dim_value) if (dim.HasField("dim_value") and not dim.dim_param) else -1
                for dim in p.type.tensor_type.shape.dim
            ]
            if any(x == -1 for x in dims):
                output_dynamic[i] = (dims, int(out_arrs[i].size))

    has_nonempty_str_input = any(in_arrs[i].size > 0 for i in input_strings)
    required_status = 0 if has_nonempty_str_input else None
    codes = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3} if has_nonempty_str_input else None
    exact = all(comparison(n.op_type) is True for n in graph.graph.node)

    return dict(
        source=graph.SerializeToString(deterministic=True),
        inputs={p.name: arr for p, arr in zip(graph.graph.input, in_arrs, strict=True)},
        expected={p.name: arr for p, arr in zip(graph.graph.output, out_arrs, strict=True)},
        input_strings=input_strings or None,
        output_strings=output_strings or None,
        output_dynamic=output_dynamic or None,
        str_cap=str_cap,
        required_status=required_status,
        codes=codes,
        exact=exact,
    )


def digest_val(arr):
    if arr.dtype == object:
        parts = []
        for item in arr.reshape(-1):
            b = bytes(item) if isinstance(item, (bytes, bytearray, np.bytes_)) else str(item).encode("utf-8")
            parts.append(len(b).to_bytes(4, "little") + b)
        return d.digest(b"".join(parts))
    return d.digest(arr.tobytes())


def check(case):
    key, _, graph, (xs, ys) = case
    spec = derive_case(key, graph, xs, ys)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{key}/{profile}/{mode}",
                source=d.digest(spec["source"]),
                comparison=spec["exact"],
                feeds=[digest_val(x) for x in spec["inputs"].values()],
                expected=[digest_val(y) for y in spec["expected"].values()],
            )
            try:
                elf, manifest, info = d.compile_program(
                    args,
                    profile,
                    mode,
                    spec["source"],
                    string_capacity=spec["str_cap"],
                )
                row.update(info)
                result = d.execute(
                    profile,
                    elf,
                    manifest,
                    spec["inputs"],
                    spec["expected"],
                    spec["required_status"],
                    spec["codes"],
                    spec["output_dynamic"],
                    input_strings=spec["input_strings"],
                    output_strings=spec["output_strings"],
                )
                row.update(result)
                assert row["observed"] == row["expected"]
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    if all("failure" not in r for r in rows):
        ref_obs = rows[0]["observed"]
        for r in rows[1:]:
            assert r["observed"] == ref_obs, (key, r["id"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    entries = inventory()
    assert len(entries) == 4816 and fingerprint(entries) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [
        item for item in entries
        if any(is_string_port(p) for p in (*item[2].graph.input, *item[2].graph.output))
    ]
    assert len(cases) == 54, len(cases)
    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs)) as pool:
        rows = [row for group in pool.map(check, cases) for row in group]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    ids = {f"{item[0]}/{p}/{m}" for item in cases for p in d.PROFILES for m in ("mandatory", "selected")}
    assert len(rows) == len(ids) == 54 * d.VARIANTS_PER_CASE and {r["id"] for r in rows} == ids
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
