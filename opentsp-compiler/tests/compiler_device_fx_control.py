"""Execute Torch FX dynamic symbolic expressions, out= destinations, cond and while_loop on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

import compiler_device_execution as d
import compiler_device_fx as dfx
import compiler_export_check as cec
import compiler_export_out_execution as ceo
import compiler_export_symbolic_execution as ces


def run_case(args, case):
    name, source, runs_spec = case
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(source), calls=[])
            try:
                seq_cap = runs_spec.get("sequence_capacity")
                elf, manifest, info = d.compile_program(
                    args, profile, mode, source, sequence_capacity=seq_cap, format_name="export"
                )
                row.update(info)
                for call in runs_spec["calls"]:
                    inputs = call["inputs"]
                    expected = call["expected"]
                    req = call.get("required_status")
                    observed = {}

                    def cmp(port, actual, ref):
                        observed[port] = actual.copy()
                        dfx.compare_port(port, actual, ref)

                    res = d.execute(
                        profile, elf, manifest, inputs, expected,
                        req, call.get("codes"), call.get("dynamic"),
                        comparator=(cmp if (req is None or req == 0) else None),
                        input_dynamic=call.get("input_dynamic"),
                        input_extent_overrides=call.get("input_extent_overrides"),
                        input_roles=call.get("input_roles"),
                        state=call.get("state"),
                        state_reads=call.get("state_reads"),
                    )
                    if req is None or req == 0:
                        assert set(observed) == set(expected), (set(observed), set(expected))
                    row["calls"].append(
                        dict(
                            label=call["label"],
                            required=req,
                            status=res["status"],
                            feeds=[d.digest(x.tobytes()) for x in inputs.values()],
                            expected=[d.digest(v.tobytes()) for v in expected.values()],
                            observed=res.get("observed"),
                            dimensions=res.get("dimensions"),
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

    # 1. fxsymbol/symbols: 16 _operator.* expressions across min=2..max=8 + adverse bounds
    def sym_data(a, b):
        return torch.ones(a, 2), torch.ones(b, 7)

    sym_ep = torch.export.export(
        ces.Symbols(),
        sym_data(4, 3),
        strict=False,
        dynamic_shapes=({0: torch.export.Dim("n", min=2, max=8)}, {0: torch.export.Dim("m", min=2, max=8)}),
    )
    sym_in_dyn = {0: ([-1, 2], 16), 1: ([-1, 7], 56)}
    sym_codes = {"success": 0, "invalid_shape": 2}
    sym_calls = []
    for a, b in ((2, 8), (3, 4), (4, 4), (7, 3), (8, 2)):
        vin = sym_data(a, b)
        inputs, roles = dfx.export_feeds(sym_ep, vin)
        expected, _ = dfx.check_outputs({}, ces.Symbols()(*vin))
        sym_calls.append(
            dict(
                label=f"valid-{a}-{b}",
                inputs=inputs,
                input_roles=roles,
                expected=expected,
                input_dynamic=sym_in_dyn,
                required_status=0,
                codes=sym_codes,
            )
        )
    # Adverse shape controls: < min (a=1, b=1) and > max (a=9 via extent override)
    for label, vin, ovr in (
        ("below-min-n", sym_data(1, 4), None),
        ("below-min-m", sym_data(4, 1), None),
        ("above-max-n", sym_data(2, 4), {0: (2, (9, 2))}),
    ):
        inputs, roles = dfx.export_feeds(sym_ep, vin)
        sym_calls.append(
            dict(
                label=label,
                inputs=inputs,
                input_roles=roles,
                expected=sym_calls[0]["expected"],
                input_dynamic=sym_in_dyn,
                input_extent_overrides=ovr,
                required_status=2,
                codes=sym_codes,
            )
        )
    cases.append(("fxsymbol/symbols", cec.archive(sym_ep), dict(calls=sym_calls)))

    # 2. fxsymbol/split: split, unbind, split_with_sizes, min.dim, max.dim (first-NaN & ties + empty slice)
    x_sp = torch.tensor([[0.0, 3.0, -7.0, -7.0, 1.0], [1.0, 3.0, 4.0, 4.0, 2.0]])
    sp_ep = torch.export.export(ces.Split(), (x_sp,), strict=False)
    sp_calls = []
    for i, feed in enumerate((x_sp, torch.zeros_like(x_sp), x_sp.flip(-1), torch.full_like(x_sp, float("nan")))):
        inputs, roles = dfx.export_feeds(sp_ep, (feed,))
        expected, _ = dfx.check_outputs({}, ces.Split()(feed))
        sp_calls.append(dict(label=f"feed-{i}", inputs=inputs, input_roles=roles, expected=expected))
    cases.append(("fxsymbol/split", cec.archive(sp_ep), dict(calls=sp_calls)))

    # 3. fxout/destinations: scalar_tensor.out, sub.out(alpha=2), add.out(alpha=-1) on transposed dynamic storage view
    def dest_feeds(n, m=None):
        m = n if m is None else m
        return torch.arange(n * 3, dtype=torch.float32).reshape(n, 3), torch.ones(3, m), torch.tensor(-1.0)

    dim = torch.export.Dim("rows", min=2, max=8)
    dest_ep = torch.export.export(ceo.Destinations(), dest_feeds(4), dynamic_shapes=({0: dim}, {1: dim}, {}), strict=False)
    dest_in_dyn = {0: ([-1, 3], 24), 1: ([3, -1], 24)}
    dest_out_dyn = {5: ([-1, 3], 24), 6: ([3, -1], 24), 7: ([3, -1], 24), 8: ([-1, 3], 24), 9: ([-1, 3], 24)}
    dest_codes = {"success": 0, "invalid_shape": 2}
    dest_state = [[1, 2], [2, 2]]
    dest_calls = []
    for n in (2, 4, 7, 8):
        vin = dest_feeds(n)
        inputs, roles = dfx.export_feeds(dest_ep, vin)
        work = [t.clone() for t in vin]
        raw_out = ceo.Destinations()(*work)
        expected, _ = dfx.check_outputs({}, raw_out)
        dest_calls.append(
            dict(
                label=f"rows-{n}",
                inputs=inputs,
                input_roles=roles,
                expected=expected,
                input_dynamic=dest_in_dyn,
                dynamic=dest_out_dyn,
                required_status=0,
                codes=dest_codes,
                state=dest_state,
                state_reads={1: dfx.to_numpy(work[1]), 2: dfx.to_numpy(work[2])},
            )
        )
    # Adverse shape controls on Destinations: shared-symbol mismatch (x rows=4 vs storage cols=5) and below min (1)
    for label, vin in (("mismatch-s24", dest_feeds(4, 5)), ("below-min-1", dest_feeds(1, 1))):
        inputs, roles = dfx.export_feeds(dest_ep, vin)
        dest_calls.append(
            dict(
                label=label,
                inputs=inputs,
                input_roles=roles,
                expected=dest_calls[0]["expected"],
                input_dynamic=dest_in_dyn,
                dynamic=dest_out_dyn,
                required_status=2,
                codes=dest_codes,
                state=dest_state,
                state_reads={1: dfx.to_numpy(vin[1]), 2: dfx.to_numpy(vin[2])},
            )
        )
    cases.append(("fxout/destinations", cec.archive(dest_ep), dict(calls=dest_calls)))

    # 4. fxout/extreme: max.dim_max two-output writable destination mutation
    x_ext = torch.tensor([[1.0, 7.0, 7.0], [-2.0, -1.0, -7.0]])
    ext_in = (x_ext, torch.zeros(2), torch.zeros(2, dtype=torch.int64))
    ext_ep = torch.export.export(ceo.Extreme(), ext_in, strict=False)
    ext_work = [t.clone() for t in ext_in]
    ext_out = ceo.Extreme()(*ext_work)
    ext_inputs, ext_roles = dfx.export_feeds(ext_ep, ext_in)
    ext_expected, _ = dfx.check_outputs({}, ext_out)
    cases.append(
        (
            "fxout/extreme",
            cec.archive(ext_ep),
            dict(
                calls=[
                    dict(
                        label="max-dim-max",
                        inputs=ext_inputs,
                        input_roles=ext_roles,
                        expected=ext_expected,
                        state=[[1, 1], [2, 1]],
                        state_reads={1: dfx.to_numpy(ext_work[1]), 2: dfx.to_numpy(ext_work[2])},
                    )
                ]
            ),
        )
    )

    # 5. controlir/cond: torch.cond across False and True on one compiled image
    x_ctrl = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y_ctrl = torch.tensor([[2.0, -3.0, 0.25], [1.0, 0.0, 2.0]])
    cond_ep = torch.export.export(cec.Conditional(), (torch.tensor(True), x_ctrl, y_ctrl))
    cond_calls = []
    for flag in (False, True):
        vin = (torch.tensor(flag), x_ctrl, y_ctrl)
        inputs, roles = dfx.export_feeds(cond_ep, vin)
        expected, _ = dfx.check_outputs({}, cec.Conditional()(*vin))
        cond_calls.append(dict(label=f"pred-{flag}", inputs=inputs, input_roles=roles, expected=expected))
    cases.append(("controlir/cond", cec.archive(cond_ep), dict(calls=cond_calls)))

    # 6. controlir/loop: torch.while_loop across -2, 0, 1, 2, 7 + overflow 9 -> status 3
    loop_ep = torch.export.export(cec.Loop(), (x_ctrl, torch.tensor(2), y_ctrl))
    loop_codes = {"success": 0, "capacity_exceeded": 3}
    loop_calls = []
    for n in (-2, 0, 1, 2, 7, 9):
        vin = (x_ctrl, torch.tensor(n), y_ctrl)
        inputs, roles = dfx.export_feeds(loop_ep, vin)
        req = 3 if n > 8 else 0
        expected, _ = dfx.check_outputs({}, cec.Loop()(*vin))
        loop_calls.append(
            dict(label=f"trips-{n}", inputs=inputs, input_roles=roles, expected=expected, required_status=req, codes=loop_codes)
        )
    cases.append(("controlir/loop", cec.archive(loop_ep), dict(calls=loop_calls, sequence_capacity=8)))

    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()

    population = build_cases()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [r for group in pool.map(lambda c: run_case(args, c), population) for r in group]
    Path(args.report).write_text(json.dumps(rows, indent=2) + "\n")
    expected_ids = {f"{name}/{p}/{m}" for name, _, _ in population for p in d.PROFILES for m in ("mandatory", "selected")}
    assert len(rows) == len(expected_ids) and {r["id"] for r in rows} == expected_ids
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
