"""Replay upstream MaxUnpool fixtures and verify bounds, shape guards, scatter wrap and static NonZero."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import compiler_device_execution as d
from compiler_device_state import options
from compiler_onnx_import_check import model, tensor
from compiler_upstream_execution import inventory


def cases():
    inv = {c[0]: c for c in inventory()}
    for prefix in ("opset18", "opset21", "original"):
        for suffix, codes in (
            ("test_maxunpool_export_without_output_shape", {"success": 0, "index_out_of_range": 1}),
            ("test_maxunpool_export_with_output_shape", {"success": 0, "index_out_of_range": 1, "invalid_shape": 2}),
        ):
            key = f"{prefix}/{suffix}"
            _, _, graph, (xs, ys) = inv[key]
            feeds = {p.name: nh.to_array(v) if isinstance(v, T) or hasattr(v, "dims") else np.asarray(v)
                     for p, v in zip(graph.graph.input, xs, strict=True)}
            ref = {p.name: nh.to_array(v) if isinstance(v, T) or hasattr(v, "dims") else np.asarray(v)
                   for p, v in zip(graph.graph.output, ys, strict=True)}
            yield f"upstream/{key}", graph, codes, [(feeds, ref, 0)]

    # Extended output_shape re-striding, duplicate indices (last wins), out-of-range and shape faults.
    g_ext = model(
        [h.make_node("MaxUnpool", ["x", "idx", "out_shape"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
        [tensor("x", [1, 1, 2, 2]), tensor("idx", [1, 1, 2, 2], T.INT64), tensor("out_shape", [4], T.INT64)],
        [tensor("y", [1, 1, 5, 5])], version=21)
    x_dup = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], np.float32)
    idx_dup = np.array([[[[5, 5], [13, 13]]]], np.int64)
    exp_dup = np.zeros((1, 1, 5, 5), np.float32)
    exp_dup[0, 0, 1, 1] = 2.0
    exp_dup[0, 0, 3, 1] = 4.0
    s_ok = np.array([1, 1, 5, 5], np.int64)
    yield "unpool-guards", g_ext, {"success": 0, "index_out_of_range": 1, "invalid_shape": 2}, [
        (dict(x=x_dup, idx=idx_dup, out_shape=s_ok), dict(y=exp_dup), 0),
        (dict(x=x_dup, idx=np.array([[[[-1, 5], [13, 15]]]], np.int64), out_shape=s_ok), dict(y=exp_dup), 1),
        (dict(x=x_dup, idx=np.array([[[[5, 16], [13, 15]]]], np.int64), out_shape=s_ok), dict(y=exp_dup), 1),
        (dict(x=x_dup, idx=idx_dup, out_shape=np.array([1, 1, 4, 4], np.int64)), dict(y=exp_dup), 2),
    ]

    # Float16 MaxUnpool without output_shape.
    g_f16 = model(
        [h.make_node("MaxUnpool", ["x", "idx"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
        [tensor("x", [1, 1, 2, 2], T.FLOAT16), tensor("idx", [1, 1, 2, 2], T.INT64)],
        [tensor("y", [1, 1, 4, 4], T.FLOAT16)], version=21)
    x_h = np.array([[[[1.5, -2.25], [3.0, 4.5]]]], np.float16)
    idx_h = np.array([[[[0, 3], [8, 15]]]], np.int64)
    exp_h = np.zeros((1, 1, 4, 4), np.float16)
    exp_h[0, 0, 0, 0], exp_h[0, 0, 0, 3], exp_h[0, 0, 2, 0], exp_h[0, 0, 3, 3] = 1.5, -2.25, 3.0, 4.5
    yield "unpool-f16", g_f16, {"success": 0, "index_out_of_range": 1}, [
        (dict(x=x_h, idx=idx_h), dict(y=exp_h), 0),
        (dict(x=x_h, idx=np.array([[[[0, 3], [8, 16]]]], np.int64)), dict(y=exp_h), 1),
    ]

    # TensorScatter: linear, circular wrap, omitted write_indices, negative & overflow faults.
    past = np.arange(20, dtype=np.float32).reshape(2, 1, 5, 2)
    upd = np.arange(8, dtype=np.float32).reshape(2, 1, 2, 2) + 100.0
    for mode in ("linear", "circular"):
        g_ts = model(
            [h.make_node("TensorScatter", ["past", "upd", "wi"], ["y"], axis=-2, mode=mode)],
            [tensor("past", [2, 1, 5, 2]), tensor("upd", [2, 1, 2, 2]), tensor("wi", [2], T.INT64)],
            [tensor("y", [2, 1, 5, 2])], version=25)
        def expected_scatter(wi):
            out = past.copy()
            for b in range(2):
                for u in range(2):
                    pos = (wi[b] + u) % 5 if mode == "circular" else wi[b] + u
                    out[b, 0, pos, :] = upd[b, 0, u, :]
            return out
        tests = [
            (dict(past=past, upd=upd, wi=np.array([1, 3], np.int64)), dict(y=expected_scatter([1, 3])), 0),
            (dict(past=past, upd=upd, wi=np.array([-1, 0], np.int64)), dict(y=expected_scatter([0, 0])), 1),
        ]
        if mode == "circular":
            tests.append((dict(past=past, upd=upd, wi=np.array([4, 7], np.int64)), dict(y=expected_scatter([4, 7])), 0))
        else:
            tests.append((dict(past=past, upd=upd, wi=np.array([0, 4], np.int64)), dict(y=expected_scatter([0, 0])), 1))
        yield f"scatter-{mode}", g_ts, {"success": 0, "index_out_of_range": 1}, tests

    g_ts_omit = model(
        [h.make_node("TensorScatter", ["past", "upd"], ["y"], axis=-2)],
        [tensor("past", [2, 1, 5, 2]), tensor("upd", [2, 1, 2, 2])],
        [tensor("y", [2, 1, 5, 2])], version=25)
    exp_omit = past.copy()
    exp_omit[:, 0, 0:2, :] = upd[:, 0, :, :]
    yield "scatter-omitted", g_ts_omit, {"success": 0, "index_out_of_range": 1}, [
        (dict(past=past, upd=upd), dict(y=exp_omit), 0),
    ]

    # Static NonZero: matching count (status 0) and mismatched counts (status 2), including float special values.
    g_nz_bool = model([h.make_node("NonZero", ["x"], ["y"])], [tensor("x", [2, 3], T.BOOL)], [tensor("y", [2, 3], T.INT64)], version=21)
    x_match = np.array([[True, False, True], [False, True, False]], np.bool_)
    y_match = np.array(np.nonzero(x_match), np.int64)
    yield "nonzero-static-bool", g_nz_bool, {"success": 0, "index_out_of_range": 1, "invalid_shape": 2}, [
        (dict(x=x_match), dict(y=y_match), 0),
        (dict(x=np.array([[True, False, False], [False, True, False]], np.bool_)), dict(y=y_match), 2),
        (dict(x=np.array([[True, True, True], [False, True, False]], np.bool_)), dict(y=y_match), 2),
    ]

    g_nz_f32 = model([h.make_node("NonZero", ["x"], ["y"])], [tensor("x", [2, 2])], [tensor("y", [2, 3], T.INT64)], version=21)
    x_f32 = np.array([[-0.0, np.nan], [np.inf, -2.5]], np.float32)
    y_f32 = np.array([[0, 1, 1], [1, 0, 1]], np.int64)
    yield "nonzero-static-f32", g_nz_f32, {"success": 0, "index_out_of_range": 1, "invalid_shape": 2}, [
        (dict(x=x_f32), dict(y=y_f32), 0),
        (dict(x=np.zeros((2, 2), np.float32)), dict(y=y_f32), 2),
    ]


def check(item):
    name, graph, codes, samples = item
    payload = graph.SerializeToString(deterministic=True)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(payload), calls=[
                dict(required=status, feeds=[d.digest(v.tobytes()) for v in feeds.values()],
                     expected=[] if status else [d.digest(v.tobytes()) for v in ref.values()])
                for feeds, ref, status in samples])
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, payload)
                row.update(info)
                for (feeds, ref, status), call in zip(samples, row["calls"], strict=True):
                    res = d.execute(profile, elf, manifest, feeds, ref, status, codes)
                    call.update(cycles=res["cycles"], observed=res.get("observed", []), status=res["status"])
            except (AssertionError, KeyError, ValueError, RuntimeError) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


if __name__ == "__main__":
    args = options()
    population = list(cases())
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [r for group in pool.map(check, population) for r in group]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len(rows) == d.VARIANTS_PER_CASE * len(population) and len({r["id"] for r in rows}) == len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(c["cycles"] > 0 and c["expected"] == c["observed"] and c["required"] == (c["status"] or 0)
               for r in rows for c in r["calls"])
