"""Execute non-container-input If, SplitToSequence and Optional* upstream ONNX graphs on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from onnx import ValueInfoProto

import compiler_device_execution as d
from compiler_device_upcontainers import (
    collect_leaves,
    dynamic_leaf_sizes,
    flatten_ports,
    has_container_type,
    has_sequence_type,
    leaf_info,
    to_array,
)
from compiler_ir_evaluation import tensor
from compiler_upstream_execution import comparison, fingerprint, inventory, numerical
from worker_pool import available_jobs


TARGET_OPS = ("If", "OptionalGetElement", "OptionalHasElement", "SplitToSequence")


def digest_tree_val(val):
    if val is None:
        return d.digest(b"none")
    if isinstance(val, list):
        return d.digest(("seq:" + str(len(val))).encode() + b"".join(digest_tree_val(x).encode() for x in val))
    return d.digest(to_array(val).tobytes())


def _refine_leaf_dims(port, dims):
    refined = ValueInfoProto()
    refined.CopyFrom(port)
    tp = refined.type
    while tp.WhichOneof("value") in ("sequence_type", "optional_type"):
        tp = tp.sequence_type.elem_type if tp.HasField("sequence_type") else tp.optional_type.elem_type
    tt = tp.tensor_type
    tt.shape.Clear()
    for dim_val in dims:
        d_proto = tt.shape.dim.add()
        if dim_val >= 0:
            d_proto.dim_value = int(dim_val)
        else:
            d_proto.dim_param = "d"
    return refined


def derive_case(graph, xs, ys):
    nodes = list(graph.graph.node)
    op0 = nodes[0].op_type
    out_ports = list(graph.graph.output)
    has_out_tree = any(has_container_type(p.type) for p in out_ports)
    has_seq_out = any(has_sequence_type(p.type) for p in out_ports)

    out_seq_cap = 1
    required_status = None
    codes = None
    if op0 == "SplitToSequence":
        axis = next((a.i for a in nodes[0].attribute if a.name == "axis"), 0)
        keepdims = next((a.i for a in nodes[0].attribute if a.name == "keepdims"), 1)
        data_arr = to_array(xs[0])
        if axis < 0:
            axis += data_arr.ndim
        if len(xs) >= 2:
            split_arr = to_array(xs[1])
            out_seq_cap = int(split_arr.size) if split_arr.ndim == 1 else int(data_arr.shape[axis])
            out_elem_cap = int(data_arr.size)
            dims = [(-1 if i == axis else dim_v) for i, dim_v in enumerate(data_arr.shape)]
            out_ports[0] = _refine_leaf_dims(out_ports[0], dims)
            required_status = 0
            codes = {"success": 0, "invalid_shape": 2}
        else:
            out_seq_cap = int(data_arr.shape[axis])
            dims = (
                [dim_v for i, dim_v in enumerate(data_arr.shape) if i != axis]
                if keepdims == 0
                else [(1 if i == axis else dim_v) for i, dim_v in enumerate(data_arr.shape)]
            )
            out_ports[0] = _refine_leaf_dims(out_ports[0], dims)
            out_elem_cap = None
    else:
        for idx, (port, y) in enumerate(zip(out_ports, ys, strict=True)):
            if leaf_info(port.type)[1] == ("unranked", 4):
                leaves = []
                collect_leaves(port.type, y, leaves)
                if leaves and len({arr.shape for _, arr in leaves}) == 1:
                    out_ports[idx] = _refine_leaf_dims(port, leaves[0][1].shape)
        if has_seq_out:
            out_seq_cap = max([1, *(len(y) for y in ys if isinstance(y, list))])
        out_dyn = dynamic_leaf_sizes(out_ports, ys)
        out_elem_cap = max([1, *out_dyn]) if out_dyn else None

    inputs = {p.name: to_array(v) for p, v in zip(graph.graph.input, xs, strict=True)}
    expected, raw_out_tree, output_dynamic, _, inactive_outputs = flatten_ports(
        out_ports, ys, 1, out_elem_cap, False, out_seq_slots=out_seq_cap
    )
    exact = all(comparison(n.op_type) is True for n in nodes)
    return dict(
        source=graph.SerializeToString(deterministic=True),
        inputs=inputs,
        expected=expected,
        output_tree=raw_out_tree if has_out_tree else None,
        output_dynamic=output_dynamic or None,
        inactive_outputs=tuple(sorted(inactive_outputs)),
        required_status=required_status,
        codes=codes,
        exact=exact,
    )


def check(case):
    key, _, graph, (xs, ys) = case
    spec = derive_case(graph, xs, ys)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{key}/{profile}/{mode}",
                source=d.digest(spec["source"]),
                comparison=spec["exact"],
                feeds=[d.digest(x.tobytes()) for x in spec["inputs"].values()],
                expected={
                    str(k): tensor(v)
                    for i, (k, v) in enumerate(spec["expected"].items())
                    if i not in spec["inactive_outputs"]
                },
                observed={},
            )

            def compare(port, actual, ref, row=row):
                s_port = str(port)
                value = tensor(actual)
                row["observed"][s_port] = value
                assert numerical(row["expected"][s_port], value, spec["exact"]), (port, actual, ref)

            try:
                elf, manifest, info = d.compile_program(args, profile, mode, spec["source"])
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
                    comparator=compare,
                    output_tree=spec["output_tree"],
                    inactive_outputs=spec["inactive_outputs"],
                )
                row.update(cycles=result["cycles"], status=result["status"])
                assert row["observed"].keys() == row["expected"].keys() and row["cycles"] > 0
            except (AssertionError, KeyError, TypeError, ValueError, RuntimeError, StopIteration) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    population = inventory()
    assert (
        len(population) == 4816
        and fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    )
    cases = [
        c
        for c in population
        if c[1] == "numeric"
        and not any(p.type.WhichOneof("value") in ("sequence_type", "optional_type") for p in c[2].graph.input)
        and c[2].graph.node[0].op_type in TARGET_OPS
    ]
    assert len(cases) == args.count, (len(cases), args.count)
    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs)) as pool, args.report.open("w") as stream:
        rows = []
        stream.write("[\n")
        for group in pool.map(check, cases):
            for row in group:
                if rows:
                    stream.write(",\n")
                stream.write(json.dumps(row))
                rows.append(row)
            stream.flush()
        stream.write("\n]\n")
    assert {r["id"] for r in rows} == {
        f"{c[0]}/{p}/{m}" for c in cases for p in d.PROFILES for m in ("mandatory", "selected")
    }
    assert len(rows) == d.VARIANTS_PER_CASE * args.count
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
