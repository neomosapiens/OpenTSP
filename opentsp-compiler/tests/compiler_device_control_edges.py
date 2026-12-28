"""Verify f16/bf16 Range, opset-8 batched Scan, and nested aggregate If joins on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from onnx import TensorProto as T, helper as h

import compiler_device_execution as d
from compiler_device_state import options
import compiler_device_upstream as up
from compiler_onnx_import_check import model, tensor


def half_range(dt, start, limit, delta):
    s = np.array(start, dt)
    l = np.array(limit, dt)
    step = np.array(delta, dt)
    if float(step) == 0.0:
        return np.empty(0, dt)
    count = max(int(np.ceil(np.float32(dt(l - s)) / np.float32(step))), 0)
    out = np.empty(count, dt)
    carry = s.copy()
    for i in range(count):
        out[i] = carry
        carry = dt(carry + step)
    return out


def range_feeds(dt, seed):
    return dict(zip(("start", "limit", "delta"), (np.array(v, dt) for v in seed), strict=True))


def scan_batched_oracle(seq_lens, initial, x, reverse=False):
    batches, length = x.shape[:2]
    y = initial.copy()
    z = np.zeros_like(x)
    for b in range(batches):
        limit = int(seq_lens[b])
        if limit < 0 or limit > length:
            return y, z, True
        carry = initial[b].copy()
        for t in range(limit):
            src = limit - 1 - t if reverse else t
            carry = carry + x[b, src]
            z[b, t] = carry
        y[b] = carry
    return y, z, False


def build_dynamic_range(name, dt, ty):
    graph = model(
        [h.make_node("Range", ["start", "limit", "delta"], ["r"])],
        [tensor(k, [], ty) for k in ("start", "limit", "delta")],
        [tensor("r", [None], ty)],
        version=27,
    )
    cap = 6
    codes = {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}
    samples = []
    for seed, status in (
        ((0.0, 0.3, 0.1), 0),
        ((4.0, 0.0, -1.0), 0),
        ((4.0, 1.0, 1.0), 0),
        ((0.0, 8.0, 1.0), 3),
        ((0.0, 2.0, 0.0), 2),
    ):
        ref = half_range(dt, *seed) if not status else np.empty(0, dt)
        samples.append((range_feeds(dt, seed), {"r": ref}, status))
    return name, graph, None, {0: ([-1], cap)}, codes, cap, samples


def build_batched_scan(name, reverse):
    body = h.make_graph(
        [
            h.make_node("Add", ["sum_in", "next"], ["sum_out"]),
            h.make_node("Identity", ["sum_out"], ["scan_out"]),
        ],
        "body",
        [tensor("sum_in", [2]), tensor("next", [2])],
        [tensor("sum_out", [2]), tensor("scan_out", [2])],
    )
    attrs = {"body": body, "num_scan_inputs": 1}
    if reverse:
        attrs["directions"] = [1]
    graph = model(
        [h.make_node("Scan", ["seq_lens", "initial", "x"], ["y", "z"], **attrs)],
        [tensor("seq_lens", [2], T.INT64), tensor("initial", [2, 2]), tensor("x", [2, 3, 2])],
        [tensor("y", [2, 2]), tensor("z", [2, 3, 2])],
        version=8,
    )
    initial = np.array([[1.0, -2.0], [0.5, 3.0]], np.float32)
    x = np.array(
        [
            [[2.0, 1.0], [-1.0, 4.0], [3.0, -5.0]],
            [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]],
        ],
        np.float32,
    )
    seq_cases = [(2, 0), (1, 3), (2, 5)] if reverse else [(1, 3), (0, 2), (4, 2), (-1, 2)]
    samples = []
    for lens in seq_cases:
        seq = np.array(lens, np.int64)
        y, z, invalid = scan_batched_oracle(seq, initial, x, reverse=reverse)
        samples.append(
            ({"seq_lens": seq, "initial": initial, "x": x}, {"y": y, "z": z}, 2 if invalid else 0)
        )
    return name, graph, None, {}, {"success": 0, "invalid_shape": 2}, None, samples


def population():
    target_ids = {
        "original/test_range_bfloat16_type_positive_delta",
        "original/test_range_float16_type_positive_delta",
        "original/test_scan_sum",
        "opset18/test_if_opt",
        "opset21/test_if_opt",
        "original/test_if_opt",
        "opset18/test_if_seq",
        "opset21/test_if_seq",
        "original/test_if_seq",
    }
    upstream = {cid: (graph, cases) for cid, _, graph, cases in up.inventory() if cid in target_ids}
    assert set(upstream) == target_ids, set(target_ids) - set(upstream)

    for cid in sorted(target_ids):
        graph, cases = upstream[cid]
        inputs0, outputs0 = cases
        if cid == "original/test_range_bfloat16_type_positive_delta":
            samples = [
                (range_feeds(d.bfloat16, (float(inputs0[0]), float(inputs0[1]), float(inputs0[2]))),
                 {"output": outputs0[0]}, 0),
                (range_feeds(d.bfloat16, (5.0, 1.0, -2.0)),
                 {"output": half_range(d.bfloat16, 5.0, 1.0, -2.0)}, 0),
                (range_feeds(d.bfloat16, (1.0, 7.0, 2.0)), {"output": outputs0[0]}, 2),
                (range_feeds(d.bfloat16, (1.0, 5.0, 0.0)), {"output": outputs0[0]}, 2),
            ]
            yield cid, graph, None, {}, {"success": 0, "invalid_shape": 2}, None, samples
        elif cid == "original/test_range_float16_type_positive_delta":
            samples = [
                (range_feeds(np.float16, (float(inputs0[0]), float(inputs0[1]), float(inputs0[2]))),
                 {"output": outputs0[0]}, 0),
                (range_feeds(np.float16, (5.0, 1.0, -2.0)),
                 {"output": half_range(np.float16, 5.0, 1.0, -2.0)}, 0),
                (range_feeds(np.float16, (1.0, 1.003, 0.002)),
                 {"output": half_range(np.float16, 1.0, 1.003, 0.002)}, 0),
                (range_feeds(np.float16, (1.0, 7.0, 2.0)), {"output": outputs0[0]}, 2),
                (range_feeds(np.float16, (1.0, 5.0, 0.0)), {"output": outputs0[0]}, 2),
            ]
            yield cid, graph, None, {}, {"success": 0, "invalid_shape": 2}, None, samples
        elif cid == "original/test_scan_sum":
            init1 = np.array([[10.0, -1.0]], np.float32)
            x1 = np.array([[[2.0, 3.0], [-1.0, 5.0], [4.0, -2.0]]], np.float32)
            y1 = np.array([[15.0, 5.0]], np.float32)
            z1 = np.array([[[12.0, 2.0], [11.0, 7.0], [15.0, 5.0]]], np.float32)
            samples = [
                ({"initial": inputs0[0], "x": inputs0[1]}, {"y": outputs0[0], "z": outputs0[1]}, None),
                ({"initial": init1, "x": x1}, {"y": y1, "z": z1}, None),
            ]
            yield cid, graph, None, {}, None, None, samples
        elif cid.endswith("/test_if_opt"):
            tree = [[2, 0, 1], [1, 1, 1], [0, 2, 0]]
            vals = outputs0[0][0]
            samples = [
                ({"cond": np.array(False)}, {"sequence": np.int64(1), 0: np.int64(1), 1: vals}, None),
                ({"cond": np.array(True)}, {"sequence": np.int64(0), 0: np.int64(0), 1: np.zeros(5, np.float32)}, None),
            ]
            yield cid, graph, tree, {}, None, None, samples
        elif cid.endswith("/test_if_seq"):
            tree = [[1, 0, 1], [0, 1, 0]]
            vals = outputs0[0][0]
            samples = [
                ({"cond": np.array(True)}, {"res": np.int64(1), 0: vals}, None),
                ({"cond": np.array(False)}, {"res": np.int64(1), 0: vals[::-1].copy()}, None),
            ]
            yield cid, graph, tree, {}, None, None, samples

    yield build_dynamic_range("dynamic-range/float16", np.float16, T.FLOAT16)
    yield build_dynamic_range("dynamic-range/bfloat16", d.bfloat16, T.BFLOAT16)
    yield build_batched_scan("opset8-scan-seqlen-fwd", reverse=False)
    yield build_batched_scan("opset8-scan-seqlen-rev", reverse=True)


def check(item):
    name, graph, tree, dynamic, codes, seq_cap, samples = item
    blob = graph.SerializeToString(deterministic=True)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{name}/{profile}/{mode}",
                source=d.digest(blob),
                calls=[
                    dict(
                        required=code or 0,
                        feeds=[d.digest(v.tobytes()) for v in data.values()],
                        expected=[] if code else [d.digest(v.tobytes()) for v in ref.values()],
                    )
                    for data, ref, code in samples
                ],
            )
            try:
                elf, manifest, info = d.compile_program(
                    args, profile, mode, blob, sequence_capacity=seq_cap
                )
                row.update(info)
                for (data, ref, code), entry in zip(samples, row["calls"], strict=True):
                    result = d.execute(
                        profile, elf, manifest, data, ref, code, codes, dynamic, output_tree=tree
                    )
                    entry.update(
                        cycles=result["cycles"],
                        observed=result.get("observed", []),
                        shapes=result.get("dimensions"),
                        status=result["status"],
                    )
            except (AssertionError, RuntimeError, KeyError, ValueError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


if __name__ == "__main__":
    args = options()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for result in pool.map(check, list(population())) for row in result]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 13 * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(c["expected"] == c["observed"] and c["cycles"] > 0 for r in rows for c in r["calls"])
