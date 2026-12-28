"""Durable native ISS regressions for tensor-parallel partial-sum accumulation precision.

Verifies that narrowed-float (F16) TP all_reduce keeps partials in F32 and narrows once at the
logical result, across both vector-unit and F16 matrix-unit paths, downstream Equal/Greater
decisions, intermediate overflow, IEEE edge values, multi-row/tail vectors, and F32 controls.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compiler_device_distributed as dist


def _split_top_level_types(type_list_text):
    return [t.strip() for t in type_list_text.split(",") if t.strip()]


def _expand_result_ssa(lhs, count):
    lhs = lhs.strip()
    if ":" in lhs:
        base, n_str = lhs.rsplit(":", 1)
        assert int(n_str) == count, (lhs, count)
        return {f"{base.strip()}#{i}" for i in range(count)} | {base.strip()}
    return {lhs}


def _check_all_reduce_f32(phys, dtype):
    op_lines = [ln.strip() for ln in phys.splitlines() if not ln.lstrip().startswith("module attributes")]
    ar_lines = [ln for ln in op_lines if "tsp_part.all_reduce" in ln]
    assert ar_lines, "expected tsp_part.all_reduce op in physical IR"
    ar_results = set()
    for ln in ar_lines:
        m = re.match(
            r"^(%\S+)\s*=\s*tsp_part\.all_reduce\b.*?:\s*\(([^)]*)\)\s*->\s*\(([^)]*)\)\s*$",
            ln,
        )
        assert m is not None, f"unrecognized tsp_part.all_reduce op form: {ln[:240]}"
        lhs, args_s, ress_s = m.groups()
        arg_types = _split_top_level_types(args_s)
        res_types = _split_top_level_types(ress_s)
        assert arg_types and len(arg_types) == len(res_types), f"arity mismatch: {ln[:240]}"
        for t in arg_types + res_types:
            assert re.fullmatch(r"vector<\d+xf32>", t), f"non-f32 all_reduce type {t!r}: {ln[:240]}"
        assert arg_types == res_types, f"all_reduce arg/res mismatch: {ln[:240]}"
        ar_results |= _expand_result_ssa(lhs, len(res_types))
    if dtype == np.float16:
        # Trace actual SSA dependency: every all_reduce result (or its direct chain) must feed arith.truncf f32->f16.
        trunc_uses = set()
        for ln in op_lines:
            if "arith.truncf" in ln and re.search(r"vector<\d+xf32>\s+to\s+vector<\d+xf16>", ln):
                rhs = ln.split("=", 1)[-1]
                for tok in re.findall(r"%[\w#]+", rhs):
                    trunc_uses.add(tok)
        matched = ar_results & trunc_uses
        assert matched, f"expected arith.truncf f32->f16 consuming all_reduce result {sorted(ar_results)[:6]}"
    return len(ar_lines)


def _check_raw_bytes(got, want):
    for name, ref in want.items():
        actual = got[name].reshape(ref.shape)
        assert actual.dtype == ref.dtype, (name, actual.dtype, ref.dtype)
        if ref.dtype.kind == "f" and np.isnan(ref).any():
            assert np.array_equal(np.isnan(actual), np.isnan(ref)), (name, actual, ref)
            finite = ~np.isnan(ref)
            assert actual[finite].tobytes() == ref[finite].tobytes(), (name, actual[finite], ref[finite])
        else:
            assert actual.tobytes() == ref.tobytes(), (
                f"{name}: got {actual} ({actual.tobytes().hex()}) != want {ref} ({ref.tobytes().hex()})"
            )


def _two_matmul_model(name, elem_type, k_inner, m_rows, n_out, *, const_v=None, decide=False):
    inputs = [
        h.make_tensor_value_info("x", elem_type, [m_rows, 1] if m_rows == 1 and k_inner in (4, 5) and n_out == 1 else [m_rows, 4]),
        h.make_tensor_value_info("w", elem_type, [1 if (m_rows == 1 and k_inner in (4, 5) and n_out == 1) else 4, k_inner]),
    ]
    inits = []
    if const_v is None:
        inputs.append(h.make_tensor_value_info("v", elem_type, [k_inner, n_out]))
    else:
        inits.append(nh.from_array(const_v, "v"))
    nodes = [
        h.make_node("MatMul", ["x", "w"], ["h"]),
        h.make_node("MatMul", ["h", "v"], ["y"]),
    ]
    outputs = [h.make_tensor_value_info("y", elem_type, [m_rows, n_out])]
    if decide:
        np_dt = np.float16 if elem_type == T.FLOAT16 else np.float32
        inits.append(nh.from_array(np.array(1, dtype=np_dt), "one"))
        inits.append(nh.from_array(np.array(0, dtype=np_dt), "zero"))
        nodes.append(h.make_node("Equal", ["y", "one"], ["eq1"]))
        nodes.append(h.make_node("Greater", ["y", "zero"], ["gt0"]))
        outputs.append(h.make_tensor_value_info("eq1", T.BOOL, [m_rows, n_out]))
        outputs.append(h.make_tensor_value_info("gt0", T.BOOL, [m_rows, n_out]))
    model = h.make_model(h.make_graph(nodes, name, inputs, outputs, inits), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    return model


def _run_case(args, profile, mode, case_name, model, feed, *, expect_dtype):
    raw = model.SerializeToString(deterministic=True)
    out_names = [o.name for o in model.graph.output]
    want = dict(zip(out_names, ReferenceEvaluator(model).run(None, feed), strict=True))
    # Independent check for the canonical cancellation case: 2048 + 1 - 2048 == 1.
    if case_name.startswith("half_cancel"):
        assert want["y"].item() == 1.0, want["y"]
    if "eq1" in want:
        assert bool(want["eq1"].item()) is True and bool(want["gt0"].item()) is True, want

    phys, manifest = dist.compile_dist_program(args, profile, mode, raw, dist_opts="mode=constrained mesh=tp:2")
    assert manifest["chips"] == 2, (case_name, profile, mode, manifest["chips"])
    ar_count = _check_all_reduce_f32(phys, expect_dtype)

    abi, vectors = dist.encode_abi_vectors(manifest, feed, want, dist.d.PROFILES[profile])
    cycles, bufs = dist.preload_and_run_system(profile, manifest, vectors, manifest["results"], want, abi, verify_c2c=True)
    got = {name: bufs[idx].reshape(ref.shape) for idx, (name, ref) in enumerate(want.items())}
    _check_raw_bytes(got, want)
    return {
        "id": f"{case_name}/{profile}/{mode}",
        "chips": manifest["chips"],
        "hops": manifest["plane_hops"],
        "cycles": cycles,
        "all_reduce_count": ar_count,
    }


def _run_all(args):
    results = []
    for profile in ("mini", "ref"):
        for mode in ("mandatory", "selected"):
            # 1. Canonical partial-sum precision case + downstream Equal/Greater exact decision.
            m_cancel = _two_matmul_model("half_cancel_decide", T.FLOAT16, 4, 1, 1, decide=True)
            f_cancel = {
                "x": np.ones((1, 1), np.float16),
                "w": np.array([[2048, 1, -2048, 0]], np.float16),
                "v": np.ones((4, 1), np.float16),
            }
            results.append(_run_case(args, profile, mode, "half_cancel_decide", m_cancel, f_cancel, expect_dtype=np.float16))

            # 2. Constant-weight V (exercises F16 matrixUnitSums path alongside TP all_reduce).
            v_const = np.ones((4, 1), np.float16)
            m_const = _two_matmul_model("half_cancel_const_v", T.FLOAT16, 4, 1, 1, const_v=v_const, decide=True)
            f_const = {"x": np.ones((1, 1), np.float16), "w": np.array([[2048, 1, -2048, 0]], np.float16)}
            results.append(_run_case(args, profile, mode, "half_cancel_const_v", m_const, f_const, expect_dtype=np.float16))

            # 3. Intermediate overflow above FP16 max (65504): (40000 + 40000) + (-40000 + 0) = 40000.
            m_ovf = _two_matmul_model("half_overflow_cancel", T.FLOAT16, 4, 1, 1)
            f_ovf = {
                "x": np.ones((1, 1), np.float16),
                "w": np.array([[40000, 40000, -40000, 0]], np.float16),
                "v": np.ones((4, 1), np.float16),
            }
            results.append(_run_case(args, profile, mode, "half_overflow_cancel", m_ovf, f_ovf, expect_dtype=np.float16))

            # 4. IEEE edge values: signed zeros, Inf, and Inf-Inf=NaN vs direct ReferenceEvaluator output.
            m_edge = _two_matmul_model("half_ieee_edges", T.FLOAT16, 4, 1, 1)
            for tag, w_vals in (
                ("neg_zero", [[-0.0, -0.0, -0.0, -0.0]]),
                ("pos_inf", [[np.inf, 1.0, 0.0, 0.0]]),
                ("inf_cancel_nan", [[np.inf, 0.0, -np.inf, 0.0]]),
            ):
                f_edge = {"x": np.ones((1, 1), np.float16), "w": np.array(w_vals, np.float16), "v": np.ones((4, 1), np.float16)}
                results.append(_run_case(args, profile, mode, f"half_edge_{tag}", m_edge, f_edge, expect_dtype=np.float16))

            # 5. Multi-row and tail-lane vector output (19 cols > 16 lanes on mini).
            x_tail = np.zeros((2, 4), np.float16)
            x_tail[0, 0] = 1.0
            x_tail[1, 1] = 1.0
            w_tail = np.zeros((4, 4), np.float16)
            w_tail[0] = [2048, 1, -2048, 0]
            w_tail[1] = [40000, 40000, -40000, 0]
            v_tail = np.ones((4, 19), np.float16)
            v_tail[:, 18] = 1.0
            m_tail = _two_matmul_model("half_rows_tail", T.FLOAT16, 4, 2, 19)
            results.append(_run_case(args, profile, mode, "half_rows_tail", m_tail, {"x": x_tail, "w": w_tail, "v": v_tail}, expect_dtype=np.float16))

            # 6. F32 control.
            m_f32 = _two_matmul_model("f32_cancel_control", T.FLOAT, 4, 1, 1, decide=True)
            f_f32 = {
                "x": np.ones((1, 1), np.float32),
                "w": np.array([[2048, 1, -2048, 0]], np.float32),
                "v": np.ones((4, 1), np.float32),
            }
            results.append(_run_case(args, profile, mode, "f32_cancel_control", m_f32, f_f32, expect_dtype=np.float32))

            # 7. Balanced-tree boundary preservation (K=5, tp:2 -> [4,1] instead of [3,2]).
            # Products [0, 0, +2^26, -2^26, 1]: [3,2] rounds -2^26+1 to -2^26 in F32 giving Y=0, Equal=False;
            # [4,1] preserves (((0+0)+(2^26-2^26))+1) = 1.0, Equal=True across F16/F32 and constant V.
            for dt_tag, odt, npdt in (("half", T.FLOAT16, np.float16), ("f32", T.FLOAT, np.float32)):
                v5 = np.array([[1], [1], [8192], [8192], [1]], npdt)
                w5 = np.array([[0, 0, 8192, -8192, 1]], npdt)
                x5 = np.ones((1, 1), npdt)
                for cv in (False, True):
                    m5 = _two_matmul_model(
                        f"{dt_tag}_cancel_k5_cv{int(cv)}", odt, 5, 1, 1, const_v=(v5 if cv else None), decide=True
                    )
                    f5 = {"x": x5, "w": w5} if cv else {"x": x5, "w": w5, "v": v5}
                    results.append(_run_case(args, profile, mode, f"{dt_tag}_cancel_k5_cv{int(cv)}", m5, f5, expect_dtype=npdt))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default=os.environ.get("TSPC_IMPORT"))
    parser.add_argument("--opt", default=os.environ.get("TSPC_OPT"))
    parser.add_argument("--sched", default=os.environ.get("TSPC_SCHED"))
    parser.add_argument("--report", type=Path, default=None)
    ns = parser.parse_args()
    out = _run_all(ns)
    text = json.dumps({"tp_partial_precision": out, "count": len(out)}, indent=2) + "\n"
    if ns.report:
        ns.report.write_text(text)
    print(text, end="")
