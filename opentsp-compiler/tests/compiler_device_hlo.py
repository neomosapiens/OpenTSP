"""Execute unmodified upstream StableHLO fixtures and composed region graphs on the ISS."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import numpy as np

import compiler_device_execution as d
import compiler_dialect_execution as cde
import compiler_stable_decomposition_check as decomp
import compiler_stable_fixtures as fxs
import compiler_stable_nested_execution as nested
from worker_pool import available_jobs


EXOTIC_ELEMENT = re.compile(r'(?:<|\dx)(?:f6E2M3FN|f6E3M2FN|f8E3M4|f8E4M3|f8E4M3B11FNUZ|f8E5M3FNU)>')

REGION_STEMS = {
    "case",
    "if",
    "map",
    "reduce",
    "reduce_window",
    "scatter",
    "select_and_scatter",
    "sort",
    "while",
}

MLIR_TO_DEVICE = {
    "i1": ("bool", "i1"),
    "i2": ("int2", "i2"),
    "ui2": ("uint2", "u2"),
    "i4": ("int4", "i4"),
    "ui4": ("uint4", "u4"),
    "i8": ("int8", "i8"),
    "ui8": ("uint8", "u8"),
    "i16": ("int16", "i16"),
    "ui16": ("uint16", "u16"),
    "i32": ("int32", "i32"),
    "ui32": ("uint32", "u32"),
    "i64": ("int64", "i64"),
    "ui64": ("uint64", "u64"),
    "f4E2M1FN": ("float4_e2m1fn", "f4E2M1FN"),
    "f8E4M3FN": ("float8_e4m3fn", "f8E4M3FN"),
    "f8E4M3FNUZ": ("float8_e4m3fnuz", "f8E4M3FNUZ"),
    "f8E5M2": ("float8_e5m2", "f8E5M2"),
    "f8E5M2FNUZ": ("float8_e5m2fnuz", "f8E5M2FNUZ"),
    "f8E8M0FNU": ("float8_e8m0fnu", "f8E8M0FNU"),
    "f16": ("float16", "f16"),
    "bf16": ("bfloat16", "bf16"),
    "f32": ("float32", "f32"),
    "f64": ("float64", "f64"),
}


def parse_tensor_type(typ):
    shape_match = re.fullmatch(r"tensor<((?:\d+x)*)(.+)>", typ)
    assert shape_match, f"unexpected StableHLO tensor type: {typ}"
    dims = [int(k) for k in shape_match[1].split("x") if k]
    elem = shape_match[2]
    stable_name, dev_name = MLIR_TO_DEVICE[elem]
    return stable_name, d.DTYPES[dev_name], dims


def fixture_output_specs(case):
    specs = []
    for line in case["checks"]:
        match = fxs.CHECK.fullmatch(line)
        assert match, line
        for typ in match[4].split(", "):
            specs.append(parse_tensor_type(typ))
    return specs


def eligible_fixtures(args):
    cases = list(fxs.fixtures(args))
    assert len(cases) == len(set(c["id"] for c in cases)) == 560
    active = [c for c in cases if "checks" in c]
    assert len(active) == 502 and sum(len(c["checks"]) for c in active) == 513
    eligible = [c for c in active if "complex<" not in c["program"] and not EXOTIC_ELEMENT.search(c["program"])]
    assert len(eligible) == 410, f"expected 410 eligible fixtures, got {len(eligible)}"
    return eligible


def run_fixture(args, case, profile, mode):
    row = dict(id=f"{case['id']}/{profile}/{mode}", source=d.digest(case["program"].encode()))
    try:
        has_while = "stablehlo.while" in case["program"]
        seq_cap = 16 if has_while else None
        elf, manifest, info = d.compile_program(
            args, profile, mode, case["program"].encode(),
            sequence_capacity=seq_cap, format_name="stablehlo", entry="main",
        )
        row.update(info)
        specs = fixture_output_specs(case)
        reference = {i: np.empty(dims, dtype=np_dtype) for i, (_, np_dtype, dims) in enumerate(specs)}
        observed = {}

        def capture(name, actual, _ref):
            observed[name] = np.ascontiguousarray(actual).copy()

        exec_kwargs = dict(comparator=capture)
        if has_while:
            exec_kwargs.update(required_status=0, codes={"success": 0, "capacity_exceeded": 3})
        exec_info = d.execute(profile, elf, manifest, {}, reference, **exec_kwargs)
        actual_payloads = []
        for i, (stable_name, _, dims) in enumerate(specs):
            arr = observed[i]
            actual_payloads.append(
                dict(dtype=stable_name, shape=dims, bytes=arr.view(np.uint8).tobytes().hex())
            )
        error = fxs.judge(args, case["checks"], actual_payloads)
        if error:
            raise AssertionError(f"judge failed: {error}")
        row["observed"] = exec_info["observed"]
        row["cycles"] = exec_info["cycles"]
        assert row["cycles"] > 0
    except (AssertionError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        row["failure"] = str(exc)[:700]
    return row


def run_composed(args, spec, profile, mode):
    name, source, calls, seq_cap = spec
    row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(source), calls=[])
    try:
        elf, manifest, info = d.compile_program(
            args, profile, mode, source, sequence_capacity=seq_cap, format_name="stablehlo", entry="main"
        )
        row.update(info)
        for call in calls:
            req = call.get("required_status")
            res = d.execute(
                profile, elf, manifest, call["inputs"], call["expected"],
                req, call.get("codes"),
            )
            row["calls"].append(
                dict(
                    label=call["label"],
                    required=req,
                    status=res["status"],
                    observed=res.get("observed"),
                    dimensions=res.get("dimensions"),
                    cycles=res["cycles"],
                )
            )
        assert all(c["cycles"] > 0 for c in row["calls"])
    except (AssertionError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        row["failure"] = str(exc)[:700]
    return row


def decode_tensors(serialized):
    return {
        i: np.frombuffer(bytes.fromhex(item["bytes"]), np.int64).reshape(item["shape"]).copy()
        for i, item in enumerate(serialized)
    }


def composed_specs(suite):
    specs = []
    if suite in ("core", "all"):
        x = np.array([1, 2, -3], np.float32)
        y = np.array([4, -2, 0.5], np.float32)
        hlo_codes = {"success": 0, "capacity_exceeded": 3}
        hlo_calls = []
        for count in (-4, 0, 1, 5, 9):
            selected = x - y if count < 0 else x + y
            i = 0
            while i < min(count, 8):
                i += 1
                selected = selected * y
            hlo_calls.append(
                dict(
                    label=f"count-{count}",
                    inputs={0: x, 1: y, 2: np.array(count, np.int64)},
                    expected={0: np.asarray(selected, np.float32), 1: np.array(i, np.int64)},
                    required_status=(3 if count > 8 else 0),
                    codes=hlo_codes,
                )
            )
        specs.append(("controlir/hlo", cde.source.encode(), hlo_calls, 8))

        dx = np.array([6, -1, 2], np.int64)
        dy = np.array([-3, -1, 0], np.int64)
        specs.append(
            (
                "hlodecomp",
                decomp.SOURCE.encode(),
                [dict(label="chain", inputs={0: dx, 1: dy}, expected={0: np.asarray(dy * (dy - dx), np.int64), 1: dx})],
                None,
            )
        )
    if suite in ("regions", "all"):
        nested_calls = []
        for label, values, indices, bias in (
            ("ordered", [1, 2, 3, 4], [0, 2, 3], 1),
            ("duplicates", [4, 2, -9, 2], [3, 3, 0], -3),
            ("ties", [2, 2, 2, 2], [4, -1, 1], 0),
            ("reverse", [5, 4, 3, 2], [2, 0, 9], -5),
        ):
            feeds = [np.asarray(v, dtype=np.int64) for v in (values, [2, 3, -8], indices, bias, 0)]
            feeds[2] = feeds[2].reshape(-1, 1)
            want = nested.reference(*feeds)
            nested_calls.append(
                dict(
                    label=label,
                    inputs={i: arr for i, arr in enumerate(feeds)},
                    expected=decode_tensors(want["outputs"]),
                )
            )
        specs.append(("hlonested", nested.MODEL.encode(), nested_calls, None))
    return specs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "source", "tools", "report"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--suite", choices=("core", "regions", "all"), default="all")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--focus", nargs="+", help="Debug only; CTest runs the complete suite.")
    args = parser.parse_args()

    all_fixtures = eligible_fixtures(args)
    if args.suite == "core":
        selected_fixtures = [c for c in all_fixtures if c["id"].split("/")[0] not in REGION_STEMS]
    elif args.suite == "regions":
        selected_fixtures = [c for c in all_fixtures if c["id"].split("/")[0] in REGION_STEMS]
    else:
        selected_fixtures = all_fixtures
    selected_composed = composed_specs(args.suite)

    if args.focus:
        selected_fixtures = [
            c for c in selected_fixtures if c["id"] in args.focus or c["id"].split("/")[0] in args.focus
        ]
        selected_composed = [
            s for s in selected_composed if s[0] in args.focus or s[0].split("/")[0] in args.focus
        ]
        assert selected_fixtures or selected_composed, f"no cases matched --focus {args.focus}"

    fixture_jobs = [(c, p, m) for c in selected_fixtures for p in d.PROFILES for m in ("mandatory", "selected")]
    composed_jobs = [(s, p, m) for s in selected_composed for p in d.PROFILES for m in ("mandatory", "selected")]

    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs)) as pool:
        fixture_rows = list(pool.map(lambda item: run_fixture(args, *item), fixture_jobs))
        composed_rows = list(pool.map(lambda item: run_composed(args, *item), composed_jobs))

    rows = fixture_rows + composed_rows
    args.report.write_text(json.dumps(rows) + "\n")
    expected_ids = {
        *(f"{c['id']}/{p}/{m}" for c in selected_fixtures for p in d.PROFILES for m in ("mandatory", "selected")),
        *(f"{s[0]}/{p}/{m}" for s in selected_composed for p in d.PROFILES for m in ("mandatory", "selected")),
    }
    assert len(rows) == len(expected_ids) and {r["id"] for r in rows} == expected_ids
    bad = [r for r in rows if "failure" in r]
    failed_stems = Counter(r["id"].rsplit("/", 2)[0] for r in bad)
    assert not bad, f"{len(bad)} failed ({len(failed_stems)} cases): {bad[0]['id']} -> {bad[0]['failure']}"
