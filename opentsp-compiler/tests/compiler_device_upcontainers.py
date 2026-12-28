"""Execute all 72 upstream ONNX container-input graphs (optional, sequence, SequenceMap) on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, ValueInfoProto, numpy_helper

import compiler_device_execution as d
from compiler_ir_evaluation import tensor
from compiler_upstream_execution import comparison, fingerprint, inventory, numerical
from worker_pool import available_jobs


def to_array(value):
    return numpy_helper.to_array(value) if isinstance(value, TensorProto) else np.asarray(value)


def has_sequence_type(tp):
    if tp.HasField("sequence_type"):
        return True
    if tp.HasField("optional_type"):
        return has_sequence_type(tp.optional_type.elem_type)
    return False


def has_container_type(tp):
    return tp.WhichOneof("value") in ("sequence_type", "optional_type")


def leaf_info(tp):
    if tp.HasField("sequence_type"):
        return leaf_info(tp.sequence_type.elem_type)
    if tp.HasField("optional_type"):
        return leaf_info(tp.optional_type.elem_type)
    tt = tp.tensor_type
    np_dt = np.dtype(
        next(
            k
            for k, v in (
                (np.float32, TensorProto.FLOAT),
                (np.uint8, TensorProto.UINT8),
                (np.int8, TensorProto.INT8),
                (np.uint16, TensorProto.UINT16),
                (np.int16, TensorProto.INT16),
                (np.int32, TensorProto.INT32),
                (np.int64, TensorProto.INT64),
                (np.bool_, TensorProto.BOOL),
                (np.float16, TensorProto.FLOAT16),
                (np.float64, TensorProto.DOUBLE),
                (np.uint32, TensorProto.UINT32),
                (np.uint64, TensorProto.UINT64),
            )
            if v == tt.elem_type
        )
    ) if tt.elem_type != TensorProto.BFLOAT16 else d.DTYPES["bf16"]
    if not tt.HasField("shape"):
        return np_dt, ("unranked", 4), True
    dims = [
        int(dim.dim_value) if (dim.HasField("dim_value") and not dim.dim_param) else -1
        for dim in tt.shape.dim
    ]
    return np_dt, dims, any(x == -1 for x in dims)


def collect_leaves(tp, val, out):
    if tp.HasField("optional_type"):
        if val is not None:
            collect_leaves(tp.optional_type.elem_type, val, out)
        return
    if tp.HasField("sequence_type"):
        for item in val:
            collect_leaves(tp.sequence_type.elem_type, item, out)
        return
    out.append((tp, to_array(val)))


def dynamic_leaf_sizes(ports, vals):
    sizes = []
    for port, raw in zip(ports, vals, strict=True):
        leaves = []
        collect_leaves(port.type, raw, leaves)
        for tp, arr in leaves:
            _, _, is_dyn = leaf_info(tp)
            if is_dyn:
                sizes.append(arr.size)
    return sizes


def placeholder_leaf(tp):
    np_dt, spec, _ = leaf_info(tp)
    if spec == ("unranked", 4):
        return np.zeros((0,), np_dt), (0, ())
    dims = [0 if x == -1 else x for x in spec]
    return np.zeros(dims, np_dt), (len(dims), tuple(dims))


def flatten_ports(ports, vals, seq_slots, leaf_cap, is_input, out_seq_slots=None):
    flat = {}
    tree = []
    dyn = {}
    overrides = {}
    inactive = set()
    child_seq = 0

    def next_key(root_name):
        nonlocal child_seq
        if root_name is not None:
            return root_name
        k = child_seq
        child_seq += 1
        return k

    def visit(tp, val, root_name, cur_active, cur_seq_slots):
        slot = len(flat)
        kind = tp.WhichOneof("value")
        if kind == "optional_type":
            present = cur_active and (val is not None)
            flat[next_key(root_name)] = np.int64(int(present))
            tree.append([2, slot, 1])
            visit(tp.optional_type.elem_type, val if present else None, None, present, cur_seq_slots)
            return
        if kind == "sequence_type":
            length = len(val) if (cur_active and val is not None) else 0
            flat[next_key(root_name)] = np.int64(length)
            tree.append([1, slot, cur_seq_slots])
            elem_tp = tp.sequence_type.elem_type
            for idx in range(cur_seq_slots):
                item_active = cur_active and (idx < length)
                visit(elem_tp, val[idx] if item_active else None, None, item_active, cur_seq_slots)
            return

        np_dt, spec, is_dyn = leaf_info(tp)
        if not is_input and not cur_active:
            inactive.add(slot)
        if cur_active and val is not None:
            arr = to_array(val).astype(np_dt, copy=False)
            extent = (arr.ndim, arr.shape)
        else:
            arr, extent = placeholder_leaf(tp)
        flat[next_key(root_name)] = arr
        tree.append([0, slot, 0])
        if is_dyn:
            assert leaf_cap is not None
            dyn[slot] = (spec, leaf_cap)
            if is_input:
                overrides[slot] = extent

    for port, raw in zip(ports, vals, strict=True):
        slots = seq_slots if is_input else (out_seq_slots if out_seq_slots is not None else seq_slots)
        visit(port.type, raw, port.name, True, slots)

    return flat, tree, dyn, overrides, inactive


def derive_case(key, graph, xs, ys):
    nodes = list(graph.graph.node)
    ops = [n.op_type for n in nodes]
    out_ports = list(graph.graph.output)
    if ops == ["OptionalGetElement"] and out_ports and graph.graph.input:
        in_tp = graph.graph.input[0].type
        refined = ValueInfoProto()
        refined.name = out_ports[0].name
        refined.type.CopyFrom(in_tp.optional_type.elem_type if in_tp.HasField("optional_type") else in_tp)
        out_ports[0] = refined
    has_seq = any(has_sequence_type(p.type) for p in (*graph.graph.input, *out_ports))
    seq_cap = None
    out_seq_cap = None
    if has_seq:
        max_len = 1
        for p, v in zip(graph.graph.input, xs, strict=True):
            if p.type.HasField("sequence_type"):
                max_len = max(max_len, len(v))
            elif p.type.HasField("optional_type") and p.type.optional_type.elem_type.HasField("sequence_type") and v is not None:
                max_len = max(max_len, len(v))
        if ops == ["Loop"]:
            max_len = max(max_len, int(to_array(xs[0]).item()))
        seq_cap = max_len
        if ops == ["Loop"]:
            out_seq_cap = seq_cap + seq_cap
        elif ops == ["SequenceInsert"]:
            out_seq_cap = seq_cap + 1
        else:
            out_seq_cap = seq_cap

    in_dyn_sizes = dynamic_leaf_sizes(graph.graph.input, xs)
    out_dyn_sizes = dynamic_leaf_sizes(out_ports, ys)
    elem_cap = max([1, *in_dyn_sizes]) if in_dyn_sizes else None
    out_elem_cap = elem_cap if elem_cap is not None else (max([1, *out_dyn_sizes]) if out_dyn_sizes else None)

    has_in_tree = any(has_container_type(p.type) for p in graph.graph.input)
    has_out_tree = any(has_container_type(p.type) for p in out_ports)

    inputs, raw_in_tree, input_dynamic, input_overrides, _ = flatten_ports(
        graph.graph.input, xs, seq_cap or 1, elem_cap, True
    )
    expected, raw_out_tree, output_dynamic, _, inactive_outputs = flatten_ports(
        out_ports, ys, seq_cap or 1, out_elem_cap, False, out_seq_slots=out_seq_cap
    )

    if not has_seq:
        codes = {"success": 0, "invalid_shape": 2}
    elif (ops == ["SequenceInsert"] and len(xs) >= 3) or ("SequenceAt" in ops) or (len(nodes) > 1 and ops[-1] == "Loop"):
        codes = {"success": 0, "index_out_of_range": 1, "invalid_shape": 2, "capacity_exceeded": 3}
    else:
        codes = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}

    exact = all(comparison(op) is True for op in ops)
    return dict(
        source=graph.SerializeToString(deterministic=True),
        inputs=inputs,
        expected=expected,
        input_tree=raw_in_tree if has_in_tree else None,
        output_tree=raw_out_tree if has_out_tree else None,
        input_dynamic=input_dynamic or None,
        output_dynamic=output_dynamic or None,
        input_overrides=input_overrides or None,
        inactive_outputs=tuple(sorted(inactive_outputs)),
        seq_cap=seq_cap,
        elem_cap=elem_cap,
        codes=codes,
        exact=exact,
    )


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
                elf, manifest, info = d.compile_program(
                    args,
                    profile,
                    mode,
                    spec["source"],
                    sequence_capacity=spec["seq_cap"],
                    element_capacity=spec["elem_cap"],
                )
                row.update(info)
                result = d.execute(
                    profile,
                    elf,
                    manifest,
                    spec["inputs"],
                    spec["expected"],
                    0,
                    spec["codes"],
                    spec["output_dynamic"],
                    comparator=compare,
                    output_tree=spec["output_tree"],
                    input_tree=spec["input_tree"],
                    input_dynamic=spec["input_dynamic"],
                    input_extent_overrides=spec["input_overrides"],
                    inactive_outputs=spec["inactive_outputs"],
                )
                row.update(cycles=result["cycles"], status=result["status"])
                assert row["observed"].keys() == row["expected"].keys() and row["cycles"] > 0
            except (AssertionError, KeyError, TypeError, ValueError, RuntimeError, StopIteration) as exc:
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
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    population = inventory()
    assert (
        len(population) == 4816
        and fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    )
    cases = [
        c
        for c in population
        if any(p.type.WhichOneof("value") in ("sequence_type", "optional_type") for p in c[2].graph.input)
    ]
    assert len(cases) == 72, len(cases)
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
    assert len({r["id"] for r in rows}) == len(rows) == 72 * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(r["cycles"] > 0 for r in rows)
