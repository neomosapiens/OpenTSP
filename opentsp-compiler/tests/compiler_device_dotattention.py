"""Verify ONNX Attention and FlexAttention edge semantics and multi-call execution on the ISS."""
from concurrent.futures import ThreadPoolExecutor
import json

from ml_dtypes import bfloat16
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

import compiler_device_execution as d
from compiler_device_state import options
from compiler_onnx_import_check import model, tensor


def approx(rtol, atol):
    def check(slot, actual, expected):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, (
            slot,
            actual.dtype,
            expected.dtype,
            actual.shape,
            expected.shape,
        )
        a = actual.astype(np.float64)
        e = expected.astype(np.float64)
        np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)

    return check


def run_ref(graph, feeds):
    onnx.checker.check_model(graph, full_check=True)
    vals = ReferenceEvaluator(graph).run(None, feeds)
    out_names = [o.name for o in graph.graph.output if o.name]
    return {name: np.asarray(val) for name, val in zip(out_names, vals, strict=True)}


def population():
    # 1. Attention 3D packed heads + past_key/past_value + is_causal + mode=2 + all 4 outputs
    g_past = model(
        [
            h.make_node(
                "Attention",
                ["Q", "K", "V", "", "past_key", "past_value"],
                ["Y", "present_key", "present_value", "qk_matmul_output"],
                q_num_heads=4,
                kv_num_heads=2,
                is_causal=1,
                qk_matmul_output_mode=2,
            )
        ],
        [
            tensor("Q", [1, 3, 16]),
            tensor("K", [1, 3, 8]),
            tensor("V", [1, 3, 10]),
            tensor("past_key", [1, 2, 2, 4]),
            tensor("past_value", [1, 2, 2, 5]),
        ],
        [
            tensor("Y", [1, 3, 20]),
            tensor("present_key", [1, 2, 5, 4]),
            tensor("present_value", [1, 2, 5, 5]),
            tensor("qk_matmul_output", [1, 4, 3, 5]),
        ],
        version=23,
    )
    rng = np.random.default_rng(101)
    samples_past = []
    for _ in range(2):
        feeds = {
            "Q": rng.standard_normal((1, 3, 16)).astype(np.float32),
            "K": rng.standard_normal((1, 3, 8)).astype(np.float32),
            "V": rng.standard_normal((1, 3, 10)).astype(np.float32),
            "past_key": rng.standard_normal((1, 2, 2, 4)).astype(np.float32),
            "past_value": rng.standard_normal((1, 2, 2, 5)).astype(np.float32),
        }
        samples_past.append((feeds, run_ref(g_past, feeds), None))
    yield "attn-3d-past-present", g_past, approx(1e-4, 1e-5), None, samples_past

    # 2. Attention 4D nonpad_kv_seqlen negative offsets + completely masked batch row
    g_nonpad = model(
        [h.make_node("Attention", ["Q", "K", "V", "", "", "", "nonpad"], ["Y"], is_causal=1)],
        [
            tensor("Q", [2, 2, 4, 4]),
            tensor("K", [2, 2, 4, 4]),
            tensor("V", [2, 2, 4, 4]),
            tensor("nonpad", [2], T.INT64),
        ],
        [tensor("Y", [2, 2, 4, 4])],
        version=25,
    )
    rng = np.random.default_rng(202)
    samples_nonpad = []
    for lens in ([2, 4], [0, 3]):
        v_arr = rng.standard_normal((2, 2, 4, 4)).astype(np.float32)
        if lens[0] == 0:
            v_arr[0, :, :, :] = 100.0
        feeds = {
            "Q": rng.standard_normal((2, 2, 4, 4)).astype(np.float32),
            "K": rng.standard_normal((2, 2, 4, 4)).astype(np.float32),
            "V": v_arr,
            "nonpad": np.array(lens, dtype=np.int64),
        }
        samples_nonpad.append((feeds, run_ref(g_nonpad, feeds), None))
    yield "attn-nonpad-negative-offset", g_nonpad, approx(1e-4, 1e-5), None, samples_nonpad

    # 3. Attention f32 with softcap, softmax_precision=DOUBLE, mode=3 sparse outputs, partial width mask + -inf
    g_f64soft = model(
        [
            h.make_node(
                "Attention",
                ["Q", "K", "V", "attn_mask"],
                ["Y", "", "", "qk"],
                softcap=2.5,
                softmax_precision=T.DOUBLE,
                qk_matmul_output_mode=3,
            )
        ],
        [
            tensor("Q", [1, 2, 3, 4]),
            tensor("K", [1, 2, 3, 4]),
            tensor("V", [1, 2, 3, 4]),
            tensor("attn_mask", [1, 1, 3, 2]),
        ],
        [tensor("Y", [1, 2, 3, 4]), tensor("qk", [1, 2, 3, 3])],
        version=24,
    )
    rng = np.random.default_rng(303)
    samples_f64soft = []
    for m_vals in (
        np.array([[[[0.0, -np.inf], [0.25, -0.5], [-np.inf, -np.inf]]]], dtype=np.float32),
        np.array([[[[-1.0, 0.5], [-np.inf, 0.0], [0.75, -0.25]]]], dtype=np.float32),
    ):
        feeds = {
            "Q": rng.standard_normal((1, 2, 3, 4)).astype(np.float32),
            "K": rng.standard_normal((1, 2, 3, 4)).astype(np.float32),
            "V": rng.standard_normal((1, 2, 3, 4)).astype(np.float32),
            "attn_mask": m_vals,
        }
        samples_f64soft.append((feeds, run_ref(g_f64soft, feeds), None))
    yield "attn-softcap-f64-soft", g_f64soft, approx(1e-4, 1e-5), None, samples_f64soft

    # 4. Attention bf16 with bool mask, left+right window, softcap, mode=1
    g_bf16 = model(
        [
            h.make_node(
                "Attention",
                ["Q", "K", "V", "attn_mask"],
                ["Y", "", "", "qk"],
                left_window_size=1,
                right_window_size=1,
                softcap=3.0,
                qk_matmul_output_mode=1,
            )
        ],
        [
            tensor("Q", [1, 2, 4, 4], T.BFLOAT16),
            tensor("K", [1, 2, 4, 4], T.BFLOAT16),
            tensor("V", [1, 2, 4, 4], T.BFLOAT16),
            tensor("attn_mask", [1, 4, 4], T.BOOL),
        ],
        [tensor("Y", [1, 2, 4, 4], T.BFLOAT16), tensor("qk", [1, 2, 4, 4], T.BFLOAT16)],
        version=25,
    )
    rng = np.random.default_rng(404)
    samples_bf16 = []
    m0 = np.ones((1, 4, 4), dtype=np.bool_)
    m0[0, 0, :] = False
    m1 = np.ones((1, 4, 4), dtype=np.bool_)
    m1[0, 2, 1] = False
    for m_bool in (m0, m1):
        feeds = {
            "Q": rng.standard_normal((1, 2, 4, 4)).astype(np.float32).astype(bfloat16),
            "K": rng.standard_normal((1, 2, 4, 4)).astype(np.float32).astype(bfloat16),
            "V": rng.standard_normal((1, 2, 4, 4)).astype(np.float32).astype(bfloat16),
            "attn_mask": m_bool,
        }
        samples_bf16.append((feeds, run_ref(g_bf16, feeds), None))
    yield "attn-bf16-boolmask", g_bf16, approx(2e-2, 2e-2), None, samples_bf16

    # 5-7. FlexAttention with BOTH score_mod and prob_mod in f32, f64, and f16
    def flex_mod(tag, first, second, dims, prec):
        return h.make_graph(
            [h.make_node(first, ["a", "a"], ["t"]), h.make_node(second, ["t"], ["u"])],
            tag,
            [tensor("a", dims, prec)],
            [tensor("u", dims, prec)],
        )

    def make_flex_both(q_shape, k_shape, v_shape, np_dtype, onnx_ty, soft_prec, seed):
        s_dims = [q_shape[0], q_shape[1], q_shape[2], k_shape[2]]
        node = h.make_node(
            "FlexAttention",
            ["q", "k", "v"],
            ["o"],
            domain="ai.onnx.preview",
            score_mod=flex_mod("before", "Add", "Tanh", s_dims, soft_prec),
            prob_mod=flex_mod("after", "Mul", "Neg", s_dims, soft_prec),
            softmax_precision=soft_prec,
        )
        g = h.make_model(
            h.make_graph(
                [node],
                "flex_both",
                [tensor("q", q_shape, onnx_ty), tensor("k", k_shape, onnx_ty), tensor("v", v_shape, onnx_ty)],
                [tensor("o", [q_shape[0], q_shape[1], q_shape[2], v_shape[3]], onnx_ty)],
            ),
            opset_imports=[h.make_opsetid("ai.onnx.preview", 1), h.make_opsetid("", 21)],
        )
        local_rng = np.random.default_rng(seed)
        samples = []
        for _ in range(2):
            feeds = {
                "q": (local_rng.standard_normal(q_shape) * 0.5).astype(np_dtype),
                "k": (local_rng.standard_normal(k_shape) * 0.5).astype(np_dtype),
                "v": (local_rng.standard_normal(v_shape) * 0.5).astype(np_dtype),
            }
            samples.append((feeds, run_ref(g, feeds), None))
        return g, samples

    g_f32, s_f32 = make_flex_both([2, 4, 3, 6], [2, 2, 5, 6], [2, 2, 5, 5], np.float32, T.FLOAT, T.FLOAT, 505)
    yield "flex-both-mods-f32", g_f32, approx(1e-4, 1e-5), None, s_f32

    g_f64, s_f64 = make_flex_both([1, 2, 3, 4], [1, 2, 4, 4], [1, 2, 4, 4], np.float64, T.DOUBLE, T.DOUBLE, 606)
    yield "flex-both-mods-f64", g_f64, approx(1e-6, 1e-8), None, s_f64

    g_f16, s_f16 = make_flex_both([1, 2, 3, 4], [1, 1, 4, 4], [1, 1, 4, 6], np.float16, T.FLOAT16, T.FLOAT, 707)
    yield "flex-both-mods-f16", g_f16, approx(2e-3, 2e-3), None, s_f16

    # 8. FlexAttention dynamic-region score_mod causal mask (Shape -> Gather -> Range -> Reshape -> GE -> Where)
    c_i2 = h.make_tensor("i2", T.INT64, [], [2])
    c_i3 = h.make_tensor("i3", T.INT64, [], [3])
    c_0 = h.make_tensor("c0", T.INT64, [], [0])
    c_1 = h.make_tensor("c1", T.INT64, [], [1])
    c_qsh = h.make_tensor("qsh", T.INT64, [4], [1, 1, -1, 1])
    c_ksh = h.make_tensor("ksh", T.INT64, [4], [1, 1, 1, -1])
    c_ninf = h.make_tensor("ninf", T.FLOAT, [], [-1e9])
    score_causal = h.make_graph(
        [
            h.make_node("Shape", ["scores"], ["s"]),
            h.make_node("Gather", ["s", "i2"], ["nq"], axis=0),
            h.make_node("Gather", ["s", "i3"], ["nk"], axis=0),
            h.make_node("Range", ["c0", "nq", "c1"], ["rq"]),
            h.make_node("Reshape", ["rq", "qsh"], ["rq4"]),
            h.make_node("Range", ["c0", "nk", "c1"], ["rk"]),
            h.make_node("Reshape", ["rk", "ksh"], ["rk4"]),
            h.make_node("GreaterOrEqual", ["rq4", "rk4"], ["mask"]),
            h.make_node("Where", ["mask", "scores", "ninf"], ["scores_out"]),
        ],
        "causal_mod",
        [tensor("scores", [None, None, None, None], T.FLOAT)],
        [tensor("scores_out", [None, None, None, None], T.FLOAT)],
        [c_i2, c_i3, c_0, c_1, c_qsh, c_ksh, c_ninf],
    )
    g_causal = h.make_model(
        h.make_graph(
            [
                h.make_node(
                    "FlexAttention",
                    ["q", "k", "v"],
                    ["o"],
                    domain="ai.onnx.preview",
                    score_mod=score_causal,
                )
            ],
            "flex_causal",
            [tensor("q", [1, 2, 4, 6]), tensor("k", [1, 2, 4, 6]), tensor("v", [1, 2, 4, 6])],
            [tensor("o", [1, 2, 4, 6])],
        ),
        opset_imports=[h.make_opsetid("ai.onnx.preview", 1), h.make_opsetid("", 21)],
    )
    rng = np.random.default_rng(808)
    codes_causal = {"success": 0, "index_out_of_range": 1, "invalid_shape": 2}
    samples_causal = []
    for _ in range(2):
        feeds = {k: rng.standard_normal((1, 2, 4, 6)).astype(np.float32) for k in "qkv"}
        samples_causal.append((feeds, run_ref(g_causal, feeds), 0))
    yield "flex-causal-dyn-region", g_causal, approx(1e-4, 1e-5), codes_causal, samples_causal


def check(item):
    name, graph, comp, codes, samples = item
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
                elf, manifest, info = d.compile_program(args, profile, mode, blob)
                row.update(info)
                for (data, ref, code), entry in zip(samples, row["calls"], strict=True):
                    port_records = [None] * len(ref)

                    def record_compare(slot, actual, expected, entry=entry, port_records=port_records, ref=ref):
                        comp(slot, actual, expected)
                        idx = list(ref.keys()).index(slot)
                        rec = dict(
                            name=slot,
                            max_abs=float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))),
                            reference=expected.tobytes().hex(),
                            execution=actual.tobytes().hex(),
                            dtype=actual.dtype.str,
                        )
                        port_records[idx] = rec
                        if idx == 0:
                            entry.update(
                                max_abs=rec["max_abs"],
                                reference=rec["reference"],
                                execution=rec["execution"],
                                dtype=rec["dtype"],
                            )

                    result = d.execute(
                        profile,
                        elf,
                        manifest,
                        data,
                        ref,
                        code,
                        codes,
                        comparator=record_compare,
                    )
                    entry["ports"] = port_records
                    entry.update(
                        cycles=result["cycles"],
                        observed=result.get("observed", []),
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
    assert len({r["id"] for r in rows}) == len(rows) == 8 * d.VARIANTS_PER_CASE, len(rows)
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(c["cycles"] > 0 for r in rows for c in r["calls"])
