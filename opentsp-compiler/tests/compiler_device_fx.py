"""Execute Torch FX historical overloads, foreach lists and PT2 examples on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ml_dtypes import bfloat16
import numpy as np
import torch

import compiler_device_execution as d
import compiler_export_check as cec
import compiler_fx_execution as cfx
import compiler_fx_lists_execution as cfl


def to_numpy(value):
    if value is None:
        return None
    if isinstance(value, str):
        return np.asarray(value, dtype=object)
    if isinstance(value, bool):
        return np.asarray(value, dtype=np.bool_)
    if isinstance(value, int):
        return np.asarray(value, dtype=np.int64)
    if isinstance(value, float):
        return np.asarray(value, dtype=np.float64)
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bfloat16:
            return value.detach().cpu().view(torch.uint16).contiguous().numpy().view(bfloat16)
        return value.detach().cpu().contiguous().numpy()
    return np.ascontiguousarray(value)


def export_feeds(ep, user_args):
    data = iter(user_args)
    state = ep.state_dict
    inputs = {}
    roles = []
    for idx, spec in enumerate(ep.graph_signature.input_specs):
        kind = spec.kind.name
        if kind == "USER_INPUT":
            name = spec.arg.name
            val = next(data)
            role = "data"
        elif kind in ("PARAMETER", "CONSTANT_TENSOR"):
            name = spec.target
            val = state[spec.target] if spec.target in state else ep.constants[spec.target]
            role = "weight"
        elif kind == "BUFFER":
            name = spec.target
            val = state[spec.target] if spec.target in state else ep.constants[spec.target]
            role = "state"
        else:
            raise AssertionError(f"unexpected FX input spec kind {kind}")
        key = name if isinstance(name, str) and name not in inputs else f"arg_{idx}"
        inputs[key] = to_numpy(val.detach().clone())
        roles.append(role)
    assert next(data, None) is None
    return inputs, roles


def check_outputs(outputs_dict, raw_results, extra_checks=None):
    expected = {}
    output_strings = {}
    for idx, item in enumerate(raw_results if isinstance(raw_results, (list, tuple)) else (raw_results,)):
        if item is None:
            expected[idx] = None
        elif isinstance(item, str):
            expected[idx] = np.asarray(item, dtype=object)
            output_strings[idx] = max(1, len(item.encode("utf-8")))
        else:
            expected[idx] = to_numpy(item)
    return expected, output_strings


def expected_digest(value):
    if value is None:
        return d.digest(b"none")
    if value.dtype == object:
        items = [s.encode("utf-8") if isinstance(s, str) else bytes(s) for s in value.reshape(-1)]
        return d.digest(b"".join(len(b).to_bytes(4, "little") + b for b in items))
    return d.digest(value.tobytes())


def compare_port(port, actual, ref, *, signbit_zeros=False):
    if actual.dtype == object:
        assert ref.dtype == object and actual.shape == ref.shape, (port, actual.shape, ref.shape)
        exp = [s.encode("utf-8") if isinstance(s, str) else s for s in ref.reshape(-1)]
        assert list(actual.reshape(-1)) == exp, (port, actual, exp)
        return
    assert actual.dtype == ref.dtype and actual.shape == ref.shape, (port, actual.dtype, ref.dtype, actual.shape, ref.shape)
    if np.issubdtype(ref.dtype, np.floating) or ref.dtype == bfloat16:
        a = actual.astype(np.float64)
        b = ref.astype(np.float64)
        rtol, atol = {
            np.dtype(np.float16): (1e-2, 1e-3),
            np.dtype(bfloat16): (2e-2, 2e-2),
            np.dtype(np.float32): (1e-3, 1e-5),
            np.dtype(np.float64): (1e-8, 1e-10),
        }.get(ref.dtype, (1e-3, 1e-5))
        if not np.array_equal(actual, ref, equal_nan=True):
            assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True), (port, actual, ref)
        if signbit_zeros:
            zero_mask = (b == 0) & np.isfinite(b)
            assert np.array_equal(np.signbit(a[zero_mask]), np.signbit(b[zero_mask])), (port, "signed zero mismatch")
    else:
        assert np.array_equal(actual, ref), (port, actual, ref)


def run_fx_case(args, spec):
    name, source, runs_spec = spec
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(source), calls=[])
            try:
                compile_kw = dict(format_name="export")
                if spec_cap := runs_spec.get("string_capacity"):
                    compile_kw["string_capacity"] = spec_cap
                elf, manifest, info = d.compile_program(args, profile, mode, source, **compile_kw)
                row.update(info)
                for call in runs_spec["calls"]:
                    inputs, input_roles = call["inputs"], call["input_roles"]
                    expected, output_strings = call["expected"], call.get("output_strings") or None
                    observed = {}

                    def cmp(port, actual, ref):
                        observed[port] = actual.copy() if isinstance(actual, np.ndarray) else actual
                        compare_port(port, actual, ref, signbit_zeros=call.get("signbit_zeros", False))

                    res = d.execute(
                        profile, elf, manifest, inputs, expected,
                        call.get("required_status"), call.get("codes"), call.get("dynamic"),
                        comparator=cmp if expected else None,
                        output_strings=output_strings,
                        input_roles=input_roles,
                        output_roles=call.get("output_roles"),
                        state=call.get("state"),
                        state_reads=call.get("state_reads"),
                    )
                    assert set(observed) == {k for k, v in expected.items() if v is not None}, (set(observed), expected.keys())
                    row["calls"].append(
                        dict(
                            label=call["label"],
                            feeds=[d.digest(x.tobytes()) for x in inputs.values()],
                            expected=[expected_digest(v) for v in expected.values()],
                            observed=res["observed"],
                            dimensions=res["dimensions"],
                            cycles=res["cycles"],
                        )
                    )
                assert all(c["cycles"] > 0 for c in row["calls"])
            except (AssertionError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


def build_cases():
    cases = []

    # 1. fxsteps: 69 historical FX overloads (Matrix) + Mixed on 3 seeds
    for label, mod in (("historical", cfx.Matrix()), ("mixed", cfx.Mixed())):
        sample0 = cfx.arguments(0)
        ep = torch.export.export(mod, sample0, strict=False)
        calls = []
        for seed in (0, 31, 654):
            args_seed = cfx.arguments(seed)
            inputs, roles = export_feeds(ep, args_seed)
            expected, _ = check_outputs({}, mod(*args_seed))
            calls.append(dict(label=f"seed-{seed}", inputs=inputs, input_roles=roles, expected=expected))
        cases.append((f"fxsteps/{label}", cec.archive(ep), dict(calls=calls)))

    # 2. fxlists: all 15 _foreach_* Tensor[] overloads (f32 + f64)
    vals_f32 = (
        torch.tensor([1.0, -2.0]),
        torch.tensor([[3.0, 4.0], [-1.0, 2.0]]),
        torch.tensor([2.0, -3.0, 5.0]),
        torch.tensor(2.0),
    )
    vals_f64 = tuple(v.to(torch.float64) for v in vals_f32)
    for dt_name, vals in (("f32", vals_f32), ("f64", vals_f64)):
        for mod_name, mod in (("arithmetic", cfl.Arithmetic()), ("chain", cfl.Chain()), ("extreme", cfl.Extreme())):
            ep = torch.export.export(mod, vals, strict=False)
            inputs, roles = export_feeds(ep, vals)
            expected, _ = check_outputs({}, mod(*vals))
            calls = [dict(label=dt_name, inputs=inputs, input_roles=roles, expected=expected, signbit_zeros=True)]
            cases.append((f"fxlists/{mod_name}/{dt_name}", cec.archive(ep), dict(calls=calls)))

    # 3. fxgraphs: all 7 PT2 export examples (many, lifted, mixed, shared, raw, functional, sparse)
    x23 = torch.arange(6.0).reshape(2, 3)
    y22 = torch.tensor([[2.0, -3.0], [1.0, 0.0]])
    graph_specs = [
        ("many", cec.Many(), (x23, y22), False),
        ("lifted", cec.Lifted(), (x23,), False),
        ("mixed", cec.Mixed(), (x23,), False),
        ("shared", cec.SharedState(), (y22,), False),
        ("raw", cec.Stateful(), (x23,), False),
        ("functional", cec.Stateful(), (x23,), True),
        ("sparse", cec.SparseIndices(), (x23,), False),
    ]
    for gname, mod_cls, base_in, decomp in graph_specs:
        ep = torch.export.export(mod_cls, base_in, strict=False)
        if decomp:
            ep = ep.run_decompositions()
        calls = []
        variants = [
            ("ordinary", base_in),
            ("empty-support", tuple(torch.zeros_like(z) for z in base_in)),
            ("dense", tuple(-z.abs() - 1 for z in base_in)),
        ]
        str_cap = None
        for vname, vin in variants:
            # Fresh model instance when testing stateful mutation
            eval_mod = cec.Stateful() if gname in ("raw", "functional") else mod_cls
            raw_out = eval_mod(*vin)
            if gname == "functional":
                raw_out = (eval_mod.running.detach().clone(), *raw_out)
            inputs, roles = export_feeds(ep, vin)
            expected, out_strings = check_outputs({}, raw_out)
            if out_strings:
                str_cap = max(out_strings.values())
            output_roles = ["state" if s.kind.name == "BUFFER_MUTATION" else "data" for s in ep.graph_signature.output_specs]
            dynamic = {0: ([-1, 2], 12)} if gname == "sparse" else None
            state_commits = [[1, 1]] if gname in ("raw", "functional") else None
            state_reads = {1: to_numpy(eval_mod.running)} if gname in ("raw", "functional") else None
            calls.append(
                dict(
                    label=vname,
                    inputs=inputs,
                    input_roles=roles,
                    output_roles=output_roles,
                    expected=expected,
                    output_strings=out_strings,
                    dynamic=dynamic,
                    state=state_commits,
                    state_reads=state_reads,
                )
            )
        cases.append((f"fxgraphs/{gname}", cec.archive(ep), dict(calls=calls, string_capacity=str_cap)))

    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()

    population = build_cases()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [r for group in pool.map(lambda c: run_fx_case(args, c), population) for r in group]
    Path(args.report).write_text(json.dumps(rows, indent=2) + "\n")
    expected_ids = {f"{name}/{p}/{m}" for name, _, _ in population for p in d.PROFILES for m in ("mandatory", "selected")}
    assert len(rows) == len(expected_ids) and {r["id"] for r in rows} == expected_ids
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
