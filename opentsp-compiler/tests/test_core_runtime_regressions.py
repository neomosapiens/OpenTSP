#!/usr/bin/env python3
"""End-to-end regression suite for core compiler and runtime invariants."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from fractions import Fraction
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
import unittest

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import checker, helper as h
from onnx.reference import ReferenceEvaluator

TESTS = Path(__file__).resolve().parent
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root
ROOT = TESTS.parent
REPO_ROOT = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import compiler_device_execution as cde  # noqa: E402
from compiler_ir_evaluation import tensor as pack_tensor  # noqa: E402
import onnx_generated_dags as ogd  # noqa: E402
from tspc import _links, machine as tspc_machine  # noqa: E402
from tspc.contracts import CompilationError, DeploymentConfig  # noqa: E402
from tspc.deployment import load  # noqa: E402
from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster  # noqa: E402
from tspc.onnx import import_onnx  # noqa: E402
from tspc.pipeline import compile_onnx, compile_stablehlo  # noqa: E402
from worker_pool import worker_pool  # noqa: E402


def _tool_bin(env_name: str, default_rel: str) -> str:
    return os.environ.get(env_name, str(REPO_ROOT / default_rel))


def _worker_jobs(total_tasks: int | None = None) -> int:
    env = os.environ.get("TSPC_TEST_JOBS")
    jobs = int(env) if env is not None else min(64, max(4, (os.cpu_count() or 4) // 2))
    if total_tasks is not None:
        return max(1, min(jobs, total_tasks))
    return max(1, jobs)


def _run_guarded(fn, *args, **kwargs):
    unraisables: list[str] = []
    prev_hook = sys.unraisablehook

    def _hook(hook_args: sys.UnraisableHookArgs) -> None:
        unraisables.append(
            f"{hook_args.exc_type.__name__}: {hook_args.exc_value} "
            f"(obj={hook_args.object!r}, msg={hook_args.err_msg!r})"
        )

    sys.unraisablehook = _hook
    try:
        return fn(*args, **kwargs)
    finally:
        try:
            gc.enable()
            gc.collect()
        finally:
            sys.unraisablehook = prev_hook
        if unraisables:
            raise AssertionError(f"Worker unraisable exception(s): {'; '.join(unraisables)}")


def _eval_ir0_ir1(model: onnx.ModelProto, ordered_feeds: list[np.ndarray]) -> tuple[list[dict], list[dict]]:
    driver = _tool_bin("TSPC_IMPORT", "build/bin/tspc-import")
    opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
    evaluator = _tool_bin("TSPC_IR_CHECK", "build/bin/tspc-ir-check")
    raw = model.SerializeToString(deterministic=True)
    ir0_txt = subprocess.check_output([driver, "--format=onnx"], input=raw)
    ir0_bc = subprocess.check_output([opt, "--tsp-semantics", "--emit-bytecode"], input=ir0_txt)
    ir1_bc = subprocess.check_output([opt, "--tsp-structure", "--emit-bytecode"], input=ir0_bc)
    with TemporaryDirectory(prefix="tspc-rt-ir-") as td:
        fpath = Path(td) / "feeds.json"
        fpath.write_text(json.dumps([pack_tensor(v) for v in ordered_feeds]), encoding="utf-8")
        out0 = json.loads(subprocess.check_output([evaluator, str(fpath), "."], input=ir0_bc))
        out1 = json.loads(subprocess.check_output([evaluator, str(fpath), "."], input=ir1_bc))
    return out0["outputs"], out1["outputs"]


def _eval_stablehlo_ir0_ir1(mlir_src: str, ordered_feeds: list[np.ndarray]) -> tuple[list[dict], list[dict]]:
    driver = _tool_bin("TSPC_IMPORT", "build/bin/tspc-import")
    opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
    evaluator = _tool_bin("TSPC_IR_CHECK", "build/bin/tspc-ir-check")
    ir0_txt = subprocess.check_output([driver, "--format=stablehlo"], input=mlir_src.encode("utf-8"))
    ir0_bc = subprocess.check_output([opt, "--tsp-semantics", "--emit-bytecode"], input=ir0_txt)
    ir1_bc = subprocess.check_output([opt, "--tsp-structure", "--emit-bytecode"], input=ir0_bc)
    with TemporaryDirectory(prefix="tspc-rt-hlo-ir-") as td:
        fpath = Path(td) / "feeds.json"
        fpath.write_text(json.dumps([pack_tensor(v) for v in ordered_feeds]), encoding="utf-8")
        out0 = json.loads(subprocess.check_output([evaluator, str(fpath), "."], input=ir0_bc))
        out1 = json.loads(subprocess.check_output([evaluator, str(fpath), "."], input=ir1_bc))
    return out0["outputs"], out1["outputs"]


def _assert_bit_exact_or_nan(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    self_msg = f"{label}: shape/dtype mismatch {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(self_msg)
    if np.issubdtype(expected.dtype, np.floating) or expected.dtype == ml_dtypes.bfloat16:
        a_f = actual.astype(np.float64)
        e_f = expected.astype(np.float64)
        a_nan = np.isnan(a_f)
        e_nan = np.isnan(e_f)
        if not np.array_equal(a_nan, e_nan):
            raise AssertionError(f"{label}: NaN mask mismatch actual={actual!r} expected={expected!r}")
        if np.all(e_nan):
            return
        if np.any(e_nan):
            keep = ~e_nan.reshape(-1)
            if actual.reshape(-1)[keep].tobytes() != expected.reshape(-1)[keep].tobytes():
                raise AssertionError(
                    f"{label}: non-NaN raw byte mismatch actual={actual.tolist()!r} expected={expected.tolist()!r}"
                )
            return
    if actual.tobytes(order="C") != expected.tobytes(order="C"):
        raise AssertionError(
            f"{label}: raw IEEE bytes mismatch actual={actual.tolist()!r} ({actual.tobytes().hex()}) "
            f"!= expected={expected.tolist()!r} ({expected.tobytes().hex()})"
        )


def _exact_round_ties_to_even_fraction(q: Fraction) -> int:
    sign = -1 if q < 0 else 1
    qa = abs(q)
    fl = qa.numerator // qa.denominator
    rem = qa - fl
    half = Fraction(1, 2)
    if rem > half or (rem == half and (fl & 1)):
        fl += 1
    return sign * fl


def _exact_float_from_fraction(q: Fraction, exp_bits: int, frac_bits: int) -> Fraction | None:
    """Exact IEEE-754 binary round-to-nearest-even from Fraction, returning rounded Fraction (or None on overflow)."""
    if q == 0:
        return Fraction(0)
    sign = -1 if q < 0 else 1
    qa = abs(q)
    bias = (1 << (exp_bits - 1)) - 1
    emin = 1 - bias
    emax = (1 << exp_bits) - 2 - bias
    # Find floor(log2(qa))
    num, den = qa.numerator, qa.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    if e < emin:
        ulp_exp = emin - frac_bits
    else:
        ulp_exp = e - frac_bits
    scaled = qa * Fraction(1, 1) * (Fraction(1 << (-ulp_exp)) if ulp_exp < 0 else Fraction(1, 1 << ulp_exp))
    rounded = _exact_round_ties_to_even_fraction(scaled)
    if rounded == 0:
        return Fraction(0)
    res = Fraction(rounded) * (Fraction(1, 1 << (-ulp_exp)) if ulp_exp < 0 else Fraction(1 << ulp_exp))
    max_normal = Fraction((1 << (frac_bits + 1)) - 1, 1 << frac_bits) * Fraction(1 << emax)
    if res > max_normal:
        return None
    return sign * res


def _exact_quantize_uint16_patterns(
    raw_u16: np.ndarray, np_dtype, scale_val: float, zero_val: int, lo: int, hi: int, out_dtype
) -> np.ndarray:
    """Independent exact rational oracle for QuantizeLinear on finite F16/BF16 patterns."""
    is_bf16 = np_dtype == ml_dtypes.bfloat16
    exp_bits, frac_bits = (8, 7) if is_bf16 else (5, 10)
    scale_arr = np.asarray(scale_val, dtype=np_dtype)
    sf = Fraction(float(scale_arr))
    vals = raw_u16.view(np_dtype)
    out = np.empty(len(raw_u16), dtype=out_dtype)
    for idx, x in enumerate(vals):
        q = Fraction(float(x)) / sf
        rq = _exact_float_from_fraction(q, exp_bits, frac_bits)
        if rq is None:
            code = hi if q > 0 else lo
        else:
            code = _exact_round_ties_to_even_fraction(rq) + zero_val
            code = max(lo, min(hi, code))
        out[idx] = code
    return out


def _opentsp_scalar_min_max(a: np.ndarray, b: np.ndarray, is_max: bool) -> np.ndarray:
    a, b = np.broadcast_arrays(a, b)
    dt = a.dtype
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    out = np.empty_like(a)
    for idx in np.ndindex(a.shape):
        xv = float(af[idx])
        yv = float(bf[idx])
        if np.isnan(xv):
            out[idx] = a[idx]
        elif np.isnan(yv):
            out[idx] = b[idx]
        elif (yv > xv) if is_max else (yv < xv):
            out[idx] = b[idx]
        elif yv == xv and (
            (np.signbit(xv) and not np.signbit(yv)) if is_max else (not np.signbit(xv) and np.signbit(yv))
        ):
            out[idx] = b[idx]
        else:
            out[idx] = a[idx]
    return out.astype(dt, copy=False)


def _opentsp_eval_model(model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    env: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in feeds.items()}
    for init in model.graph.initializer:
        env[init.name] = onnx.numpy_helper.to_array(init)
    opset = model.opset_import[0].version if model.opset_import else 21
    for node in model.graph.node:
        if node.op_type == "Relu":
            x = env[node.input[0]]
            out = np.where(np.isnan(x), x, np.where(x <= 0, np.zeros(x.shape, dtype=x.dtype), x))
            env[node.output[0]] = out.astype(x.dtype, copy=False)
        elif node.op_type in ("Min", "Max"):
            is_max = node.op_type == "Max"
            acc = env[node.input[0]]
            for inp in node.input[1:]:
                acc = _opentsp_scalar_min_max(acc, env[inp], is_max)
            env[node.output[0]] = acc
        elif node.op_type == "Clip":
            x = env[node.input[0]]
            lo = None
            hi = None
            if len(node.input) > 1 and node.input[1]:
                lo = env[node.input[1]]
            elif opset < 11:
                for attr in node.attribute:
                    if attr.name == "min":
                        lo = np.asarray(attr.f, dtype=x.dtype)
            if len(node.input) > 2 and node.input[2]:
                hi = env[node.input[2]]
            elif opset < 11:
                for attr in node.attribute:
                    if attr.name == "max":
                        hi = np.asarray(attr.f, dtype=x.dtype)
            shape = x.shape
            if lo is not None:
                shape = np.broadcast_shapes(shape, lo.shape)
            if hi is not None:
                shape = np.broadcast_shapes(shape, hi.shape)
            if np.issubdtype(x.dtype, np.floating) or x.dtype == ml_dtypes.bfloat16:
                nan_mask = np.broadcast_to(np.isnan(x), shape).copy()
                if lo is not None:
                    nan_mask |= np.broadcast_to(np.isnan(lo), shape)
                if hi is not None:
                    nan_mask |= np.broadcast_to(np.isnan(hi), shape)
                res = np.broadcast_to(x, shape).copy()
                if lo is not None:
                    res = _opentsp_scalar_min_max(res, np.broadcast_to(lo, shape), True)
                if hi is not None:
                    res = _opentsp_scalar_min_max(res, np.broadcast_to(hi, shape), False)
                res = np.where(nan_mask, np.asarray(np.nan, dtype=x.dtype), res)
                env[node.output[0]] = res.astype(x.dtype, copy=False)
            else:
                res = np.broadcast_to(x, shape).copy()
                if lo is not None:
                    res = np.maximum(res, lo)
                if hi is not None:
                    res = np.minimum(res, hi)
                env[node.output[0]] = res.astype(x.dtype, copy=False)
        else:
            in_infos = [
                h.make_tensor_value_info(name, onnx.helper.np_dtype_to_tensor_dtype(env[name].dtype), list(env[name].shape))
                for name in node.input
                if name
            ]
            # Evaluate single node using onnx.reference.ReferenceEvaluator
            node_feeds = {name: env[name] for name in node.input if name}
            sub = h.make_model(
                h.make_graph(
                    [node],
                    "sub",
                    in_infos,
                    [h.make_tensor_value_info(out_n, T.UNDEFINED, None) for out_n in node.output if out_n],
                ),
                opset_imports=[h.make_opsetid("", opset)],
            )
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                outs = ReferenceEvaluator(sub).run(None, node_feeds)
            for out_n, val in zip(node.output, outs, strict=True):
                if out_n:
                    env[out_n] = np.asarray(val)
    return [env[out.name] for out in model.graph.output]


def _exact_nth_root_f64_py(x: float, p: int) -> float:
    import math
    if math.isnan(x) or x == 0.0 or not math.isfinite(x):
        if x < 0.0 and p >= 2 and (p % 2 == 0) and math.isinf(x):
            return float("nan")
        return x
    neg = x < 0.0
    if neg and (p % 2 == 0):
        return float("nan")
    ax = -x if neg else x
    if p <= 1:
        return x
    if p == 2:
        ans = math.sqrt(ax)
        return -ans if neg else ans
    m, e = math.frexp(ax)
    M = int(m * (1 << 53))
    E = e - 53

    def cmp_y(y: float) -> int:
        if y <= 0.0:
            return -1
        ym, ye = math.frexp(y)
        YM = int(ym * (1 << 53))
        YE = ye - 53
        lhs = YM ** p
        rhs = M
        diff = p * YE - E
        if diff >= 0:
            lhs <<= diff
        else:
            rhs <<= (-diff)
        return (lhs > rhs) - (lhs < rhs)

    y = math.cbrt(ax) if p == 3 else math.pow(ax, 1.0 / p)
    if not math.isfinite(y) or y == 0.0:
        q, r = divmod(E, p)
        y = math.ldexp(math.pow(M * (1 << r), 1.0 / p) if r < 500 else math.exp((math.log(M) + r * math.log(2.0)) / p), q)
    while cmp_y(y) > 0:
        ny = math.nextafter(y, 0.0)
        if ny == 0.0:
            break
        y = ny
    while cmp_y(math.nextafter(y, math.inf)) <= 0:
        y = math.nextafter(y, math.inf)
    lo = y
    hi = math.nextafter(lo, math.inf)
    lm, le = math.frexp(lo)
    LM = int(lm * (1 << 53))
    LE = le - 53
    hm, he = math.frexp(hi)
    HM = int(hm * (1 << 53))
    HE = he - 53
    me = min(LE, HE)
    MM = (LM << (LE - me)) + (HM << (HE - me))
    lhs = MM ** p
    rhs = M
    diff = p * (me - 1) - E
    if diff >= 0:
        lhs <<= diff
    else:
        rhs <<= (-diff)
    ans = hi if lhs < rhs else (lo if lhs > rhs else (lo if (LM & 1) == 0 else hi))
    return -ans if neg else ans


def _exact_nth_root_f32_py(acc: float, p: int) -> np.float32:
    """Independent exact correctly-rounded binary32 p-th root oracle using Python ints."""
    import math
    import struct as _struct
    acc_f = _struct.unpack("<f", _struct.pack("<f", acc))[0]
    if p <= 1 or math.isnan(acc_f) or acc_f == 0.0 or not math.isfinite(acc_f):
        if acc_f < 0.0 and p % 2 == 0 and p >= 2 and math.isinf(acc_f):
            return np.float32(np.nan)
        return np.float32(acc_f)
    if p == 2:
        return np.float32(math.sqrt(acc_f))
    neg = acc_f < 0.0
    if neg and p % 2 == 0:
        return np.float32(np.nan)
    ax = -acc_f if neg else acc_f

    def decomp(v_bits: int) -> tuple[int, int]:
        biased = (v_bits >> 23) & 0xFF
        sig = v_bits & 0x7FFFFF
        return (sig, -149) if biased == 0 else ((1 << 23) | sig, biased - 127 - 23)

    ax_bits = _struct.unpack("<I", _struct.pack("<f", ax))[0]
    am, ae = decomp(ax_bits)
    raw_top = am.bit_length() - 1 + ae
    q, r = divmod(raw_top, p)
    m_norm = math.ldexp(am, ae - raw_top)
    y = _struct.unpack("<f", _struct.pack("<f", math.ldexp(math.exp((math.log(m_norm) + r * math.log(2.0)) / p), q)))[0]
    y_bits = (0x3F800000 + (q << 23)) if (not math.isfinite(y) or y == 0.0) else _struct.unpack("<I", _struct.pack("<f", y))[0]

    def cmp_exact(ym: int, ye: int) -> int:
        lhs = ym ** p
        rhs = am
        diff = p * ye - ae
        if diff >= 0:
            lhs <<= diff
        else:
            rhs <<= (-diff)
        return -1 if lhs < rhs else (1 if lhs > rhs else 0)

    while y_bits > 0 and cmp_exact(*decomp(y_bits)) > 0:
        y_bits -= 1
    while y_bits < 0x7F7FFFFF and cmp_exact(*decomp(y_bits + 1)) <= 0:
        y_bits += 1
    lo_bits = y_bits
    hi_bits = lo_bits + 1 if lo_bits < 0x7F7FFFFF else 0x7F800000
    lm, le = decomp(lo_bits)
    hm, he = decomp(hi_bits)
    me = min(le, he)
    mm = (lm << (le - me)) + (hm << (he - me))
    c = cmp_exact(mm, me - 1)
    ans_bits = hi_bits if (c < 0 or (c == 0 and (lm & 1) != 0)) else lo_bits
    if neg:
        ans_bits |= 0x80000000
    return np.float32(_struct.unpack("<f", _struct.pack("<I", ans_bits))[0])


def _uses_opentsp_tie_ops(model: onnx.ModelProto) -> bool:
    return any(n.op_type in ("Relu", "Min", "Max", "Clip") for n in model.graph.node)


def _reference_expected_list(model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    if _uses_opentsp_tie_ops(model):
        return _opentsp_eval_model(model, feeds)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return [np.asarray(v) for v in ReferenceEvaluator(model).run(None, feeds)]


def _verify_onnx_ir0_ir1(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
) -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    model = onnx.ModelProto()
    model.ParseFromString(raw_model)
    checker.check_model(model, full_check=True)
    expected_list = _reference_expected_list(model, feeds)
    expected = {
        port.name: np.asarray(val)
        for port, val in zip(model.graph.output, expected_list, strict=True)
    }
    ordered_feeds = [feeds[inp.name] for inp in model.graph.input]
    ir0_outs, ir1_outs = _eval_ir0_ir1(model, ordered_feeds)
    for port, exp_val, o0, o1 in zip(model.graph.output, expected_list, ir0_outs, ir1_outs, strict=True):
        exp_arr = np.asarray(exp_val)
        arr0 = np.frombuffer(bytes.fromhex(o0["bytes"]), dtype=exp_arr.dtype).reshape(exp_arr.shape)
        arr1 = np.frombuffer(bytes.fromhex(o1["bytes"]), dtype=exp_arr.dtype).reshape(exp_arr.shape)
        _assert_bit_exact_or_nan(arr0, exp_arr, f"IR-0 {port.name}")
        _assert_bit_exact_or_nan(arr1, exp_arr, f"IR-1 {port.name}")
    return model, expected


def _worker_verify_ir0_ir1(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
) -> None:
    _run_guarded(_verify_onnx_ir0_ir1, raw_model, feeds)


def _verify_cross_level_impl(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
    profiles: tuple[str, ...],
    modes: tuple[str, ...],
    include_public: bool,
) -> None:
    model, expected = _verify_onnx_ir0_ir1(raw_model, feeds)

    if include_public:
        for profile in profiles:
            for route in ("auto", "static"):
                with TemporaryDirectory(prefix=f"tspc-rt-pub-{profile}-") as td:
                    dep = compile_onnx(
                        model,
                        work_dir=td,
                        config=DeploymentConfig(profile=profile, route=route),
                    )
                    hdl = load(dep)
                    got = hdl.invoke(feeds)
                    del hdl
                    gc.collect()
                    assert got.cycles == dep.cycles, (got.cycles, dep.cycles)
                    assert got.cycles > 0, got.cycles
                    for port, exp_val in expected.items():
                        _assert_bit_exact_or_nan(
                            got.outputs[port], exp_val, f"public/{profile}/{route}/{port}"
                        )

    args = types.SimpleNamespace(
        driver=Path(_tool_bin("TSPC_IMPORT", "build/bin/tspc-import")),
        opt=Path(_tool_bin("TSPC_OPT", "build/bin/tspc-opt")),
        sched=Path(_tool_bin("TSPC_SCHED", "build/bin/tspc-sched")),
    )
    for profile in profiles:
        for mode in modes:
            elf, manifest, _ = cde.compile_program(args, profile, mode, raw_model)
            observed: dict[str, np.ndarray] = {}

            def cmp(port_name: str, actual: np.ndarray, ref: np.ndarray, _obs=observed, _p=profile, _m=mode) -> None:
                _obs[port_name] = np.asarray(actual)
                _assert_bit_exact_or_nan(_obs[port_name], ref, f"direct/{_p}/{_m}/{port_name}")

            res = cde.execute(profile, elf, manifest, feeds, expected, comparator=cmp)
            assert res["cycles"] > 0, res
            assert set(observed) == set(expected), (set(observed), set(expected))


def _worker_verify_cross_level(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
    profiles: tuple[str, ...] = ("mini", "ref"),
    modes: tuple[str, ...] = ("mandatory", "selected"),
    include_public: bool = True,
) -> None:
    _run_guarded(_verify_cross_level_impl, raw_model, feeds, profiles, modes, include_public)


def _nonfma_conv2d_pad1(x: np.ndarray, w: np.ndarray, b: np.ndarray, *, acc_dtype=None) -> np.ndarray:
    acc_dt = acc_dtype or (np.float64 if x.dtype == np.float64 else np.float32)
    n_b, _, h_in, w_in = x.shape
    out_c, in_c, k_h, k_w = w.shape
    out = np.empty((n_b, out_c, h_in, w_in), dtype=x.dtype)
    x_a = x.astype(acc_dt)
    w_a = w.astype(acc_dt)
    b_a = b.astype(acc_dt)
    for n in range(n_b):
        for oc in range(out_c):
            for oh in range(h_in):
                for ow in range(w_in):
                    acc = acc_dt(0.0)
                    for ic in range(in_c):
                        for kh in range(k_h):
                            ih = oh + kh - 1
                            if ih < 0 or ih >= h_in:
                                continue
                            for kw in range(k_w):
                                iw = ow + kw - 1
                                if iw < 0 or iw >= w_in:
                                    continue
                                prod = acc_dt(x_a[n, ic, ih, iw] * w_a[oc, ic, kh, kw])
                                acc = acc_dt(acc + prod)
                    acc = acc_dt(acc + b_a[oc])
                    out[n, oc, oh, ow] = np.asarray(acc).astype(x.dtype)
    return out


def _verify_nondyadic_window_impl(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
    kind: str,
    dt_name: str,
    max_ulp: int = 0,
) -> None:
    model = onnx.ModelProto()
    model.ParseFromString(raw_model)
    checker.check_model(model, full_check=True)
    exp_onnx = ReferenceEvaluator(model).run(None, feeds)[0]
    ordered = [feeds[i.name] for i in model.graph.input]
    ir0, ir1 = _eval_ir0_ir1(model, ordered)
    ir0_arr = np.frombuffer(bytes.fromhex(ir0[0]["bytes"]), dtype=exp_onnx.dtype).reshape(exp_onnx.shape)
    ir1_arr = np.frombuffer(bytes.fromhex(ir1[0]["bytes"]), dtype=exp_onnx.dtype).reshape(exp_onnx.shape)
    _assert_bit_exact_or_nan(ir1_arr, ir0_arr, f"{kind}_{dt_name}/ir1_vs_ir0")
    if kind == "avgpool":
        _assert_bit_exact_or_nan(ir0_arr, exp_onnx, f"{kind}_{dt_name}/ir0_vs_onnx")
    elif kind == "lppool":
        u_ty = {2: np.uint16, 4: np.uint32, 8: np.uint64}[exp_onnx.dtype.itemsize]
        diff_ulp = np.abs(
            ir0_arr.reshape(-1).view(u_ty).astype(np.int64)
            - exp_onnx.reshape(-1).view(u_ty).astype(np.int64)
        )
        obs_ulp = int(np.max(diff_ulp))
        if obs_ulp > max_ulp:
            raise AssertionError(f"{kind}_{dt_name}/ir0 max_ulp={obs_ulp} > {max_ulp}")
    else:
        exp_nonfma = _nonfma_conv2d_pad1(feeds["x"], feeds["w"], feeds["b"])
        _assert_bit_exact_or_nan(ir0_arr, exp_nonfma, f"{kind}_{dt_name}/ir0_vs_nonfma")
        if dt_name == "float16":
            exp_f64_acc = _nonfma_conv2d_pad1(feeds["x"], feeds["w"], feeds["b"], acc_dtype=np.float64)
            _assert_bit_exact_or_nan(ir0_arr, exp_f64_acc, f"{kind}_{dt_name}/ir0_vs_f64_acc")
            m_f32 = h.make_model(
                h.make_graph(
                    list(model.graph.node),
                    f"{model.graph.name}_f32_ref",
                    [h.make_tensor_value_info(i.name, T.FLOAT, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input],
                    [h.make_tensor_value_info(o.name, T.FLOAT, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output],
                ),
                opset_imports=list(model.opset_import),
            )
            exp_onnx_f32 = ReferenceEvaluator(m_f32).run(
                None, {k: v_arr.astype(np.float32) for k, v_arr in feeds.items()}
            )[0].astype(np.float16)
            _assert_bit_exact_or_nan(ir0_arr, exp_onnx_f32, f"{kind}_{dt_name}/ir0_vs_onnx_f32_acc")
        else:
            rtol, atol = (1e-5, 1e-6) if dt_name == "float32" else (1e-12, 1e-12)
            if not np.allclose(ir0_arr, exp_onnx, rtol=rtol, atol=atol, equal_nan=True):
                raise AssertionError(f"{kind}_{dt_name}/ir0 exceeded dtype tol vs ONNX")
    for prof in ("mini", "ref"):
        with TemporaryDirectory(prefix="tspc-rt-ndwin-") as wdir:
            dep = compile_onnx(model, work_dir=wdir, config=DeploymentConfig(profile=prof, route="auto"))
            with load(dep) as hdl:
                got = hdl.invoke(feeds).outputs[model.graph.output[0].name]
            _assert_bit_exact_or_nan(got, ir0_arr, f"{kind}_{dt_name}/{prof}_vs_ir0")


def _worker_verify_nondyadic_window(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
    kind: str,
    dt_name: str,
    max_ulp: int = 0,
) -> None:
    _run_guarded(_verify_nondyadic_window_impl, raw_model, feeds, kind, dt_name, max_ulp)


def _maxpool_first_tap_impl(
    raw_model: bytes,
    cases: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    profiles: tuple[str, ...] = ("mini", "ref"),
    modes: tuple[str, ...] = ("mandatory", "selected"),
) -> None:
    """Verify default-stride MaxPool strict first-maximum tap semantics (Y == X.flat[Indices]).

    onnx.reference's unit-stride CommonPool._run (_op_common_pool.py:114-182) is not
    used as the unit-stride signed-zero oracle because it calls host-AVX-512 np.max,
    returning Y = +0.0 alongside Indices = 0 on X = [-0.0, +0.0] (contradicting
    Y == X.flat[Indices] and MaxPool._max_pool on strides=[2, 2]) and returning tap 4
    on n = 17 equal zeros.
    """
    model = onnx.ModelProto()
    model.ParseFromString(raw_model)
    checker.check_model(model, full_check=True)

    def _check_outputs(
        outputs: dict[str, np.ndarray],
        feeds: dict[str, np.ndarray],
        expected: dict[str, np.ndarray],
        label: str,
    ) -> None:
        for port, exp_val in expected.items():
            _assert_bit_exact_or_nan(outputs[port], exp_val, f"{label}/{port}")
        x_flat = feeds["x"].reshape(-1)
        win_idx = int(outputs["idx"].reshape(-1)[0])
        assert outputs["m"].tobytes() == x_flat[win_idx].tobytes(), (
            f"{label}: strict first-tap invariant violated: m={outputs['m']!r} "
            f"({outputs['m'].tobytes().hex()}) != x.flat[{win_idx}]={x_flat[win_idx]!r} "
            f"({x_flat[win_idx].tobytes().hex()})"
        )

    for idx_case, (feeds, expected) in enumerate(cases):
        ordered_feeds = [feeds[inp.name] for inp in model.graph.input]
        ir0_outs, ir1_outs = _eval_ir0_ir1(model, ordered_feeds)
        parsed0: dict[str, np.ndarray] = {}
        parsed1: dict[str, np.ndarray] = {}
        for port, o0, o1 in zip(model.graph.output, ir0_outs, ir1_outs, strict=True):
            exp_arr = expected[port.name]
            parsed0[port.name] = np.frombuffer(bytes.fromhex(o0["bytes"]), dtype=exp_arr.dtype).reshape(
                exp_arr.shape
            )
            parsed1[port.name] = np.frombuffer(bytes.fromhex(o1["bytes"]), dtype=exp_arr.dtype).reshape(
                exp_arr.shape
            )
        _check_outputs(parsed0, feeds, expected, f"IR-0/case{idx_case}")
        _check_outputs(parsed1, feeds, expected, f"IR-1/case{idx_case}")

    args = types.SimpleNamespace(
        driver=Path(_tool_bin("TSPC_IMPORT", "build/bin/tspc-import")),
        opt=Path(_tool_bin("TSPC_OPT", "build/bin/tspc-opt")),
        sched=Path(_tool_bin("TSPC_SCHED", "build/bin/tspc-sched")),
    )
    for profile in profiles:
        for mode in modes:
            elf, manifest, _ = cde.compile_program(args, profile, mode, raw_model)
            for idx_case, (feeds, expected) in enumerate(cases):
                observed: dict[str, np.ndarray] = {}

                def cmp(
                    port_name: str,
                    actual: np.ndarray,
                    ref: np.ndarray,
                    _obs=observed,
                    _p=profile,
                    _m=mode,
                    _c=idx_case,
                ) -> None:
                    _obs[port_name] = np.asarray(actual)
                    _assert_bit_exact_or_nan(
                        _obs[port_name], ref, f"direct/{_p}/{_m}/case{_c}/{port_name}"
                    )

                res = cde.execute(profile, elf, manifest, feeds, expected, comparator=cmp)
                assert res["cycles"] > 0, res
                assert set(observed) == set(expected), (set(observed), set(expected))
                _check_outputs(observed, feeds, expected, f"direct/{profile}/{mode}/case{idx_case}")

    for profile in profiles:
        for route in ("auto", "static"):
            with TemporaryDirectory(prefix=f"tspc-rt-mp-firsttap-{profile}-") as td:
                dep = compile_onnx(
                    model,
                    work_dir=td,
                    config=DeploymentConfig(profile=profile, route=route),
                )
                with load(dep) as hdl:
                    for idx_case, (feeds, expected) in enumerate(cases):
                        got = hdl.invoke(feeds)
                        assert got.cycles == dep.cycles, (got.cycles, dep.cycles)
                        assert got.cycles > 0, got.cycles
                        _check_outputs(
                            got.outputs,
                            feeds,
                            expected,
                            f"public/{profile}/{route}/case{idx_case}",
                        )
                gc.collect()


def _worker_verify_maxpool_first_tap(
    raw_model: bytes,
    cases: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    profiles: tuple[str, ...] = ("mini", "ref"),
    modes: tuple[str, ...] = ("mandatory", "selected"),
) -> None:
    _run_guarded(_maxpool_first_tap_impl, raw_model, cases, profiles, modes)


def _check_signed_zero_reciprocal(
    expected: dict[str, np.ndarray],
    c_port: str,
    r_port: str,
    expect_neg: bool,
    label: str,
) -> None:
    c_arr = np.asarray(expected[c_port]).astype(np.float64)
    r_arr = np.asarray(expected[r_port]).astype(np.float64)
    if expect_neg:
        assert np.all(c_arr == 0.0) and np.all(np.signbit(c_arr)), f"{label}: expected -0.0, got {expected[c_port]!r}"
        assert np.all(np.isneginf(r_arr)), f"{label}: expected -inf, got {expected[r_port]!r}"
    else:
        assert np.all(c_arr == 0.0) and np.all(~np.signbit(c_arr)), f"{label}: expected +0.0, got {expected[c_port]!r}"
        assert np.all(np.isposinf(r_arr)), f"{label}: expected +inf, got {expected[r_port]!r}"


def _verify_dynamic_cross_level_impl(
    raw_model: bytes,
    feed_list: list[dict[str, np.ndarray]],
    dynamic_map: dict[int, tuple[list[int], int]] | None,
    profiles: tuple[str, ...],
    modes: tuple[str, ...],
    include_public: bool,
    sign_checks: list[tuple[int, str, str, bool]],
    public_routes: tuple[str, ...] = ("auto", "static"),
) -> None:
    model = onnx.ModelProto()
    model.ParseFromString(raw_model)
    checker.check_model(model, full_check=True)
    expected_list_per_feed: list[dict[str, np.ndarray]] = []
    for f_idx, feeds in enumerate(feed_list):
        raw_expected = _reference_expected_list(model, feeds)
        expected = {
            port.name: np.asarray(val)
            for port, val in zip(model.graph.output, raw_expected, strict=True)
        }
        ordered_feeds = [feeds[inp.name] for inp in model.graph.input]
        ir0_outs, ir1_outs = _eval_ir0_ir1(model, ordered_feeds)
        for port, exp_val, o0, o1 in zip(model.graph.output, raw_expected, ir0_outs, ir1_outs, strict=True):
            exp_arr = np.asarray(exp_val)
            arr0 = np.frombuffer(bytes.fromhex(o0["bytes"]), dtype=exp_arr.dtype).reshape(exp_arr.shape)
            arr1 = np.frombuffer(bytes.fromhex(o1["bytes"]), dtype=exp_arr.dtype).reshape(exp_arr.shape)
            _assert_bit_exact_or_nan(arr0, exp_arr, f"dyn/feed{f_idx}/IR-0/{port.name}")
            _assert_bit_exact_or_nan(arr1, exp_arr, f"dyn/feed{f_idx}/IR-1/{port.name}")
        for check_idx, c_port, r_port, expect_neg in sign_checks:
            if check_idx == f_idx:
                _check_signed_zero_reciprocal(expected, c_port, r_port, expect_neg, f"dyn/feed{f_idx}")
        expected_list_per_feed.append(expected)

    if include_public:
        for profile in profiles:
            for route in public_routes:
                with TemporaryDirectory(prefix=f"tspc-rt-dyn-{profile}-") as td:
                    dep = compile_onnx(
                        model,
                        work_dir=td,
                        config=DeploymentConfig(profile=profile, route=route),
                    )
                    with load(dep) as hdl:
                        for f_idx, (feeds, expected) in enumerate(
                            zip(feed_list, expected_list_per_feed, strict=True)
                        ):
                            got = hdl.invoke(feeds)
                            assert got.cycles > 0, (profile, route, f_idx, got.cycles)
                            for port, exp_val in expected.items():
                                _assert_bit_exact_or_nan(
                                    got.outputs[port],
                                    exp_val,
                                    f"dyn/public/{profile}/{route}/feed{f_idx}/{port}",
                                )

    args = types.SimpleNamespace(
        driver=Path(_tool_bin("TSPC_IMPORT", "build/bin/tspc-import")),
        opt=Path(_tool_bin("TSPC_OPT", "build/bin/tspc-opt")),
        sched=Path(_tool_bin("TSPC_SCHED", "build/bin/tspc-sched")),
    )
    for profile in profiles:
        for mode in modes:
            elf, manifest, _ = cde.compile_program(args, profile, mode, raw_model)
            vabi = manifest["vector_abi"]
            dyn_map_auto = {
                idx: (ot["shape"], ot["capacity"])
                for idx, ot in enumerate(vabi["output_types"])
                if "capacity" in ot
            } or None
            req_status = 0 if "status" in vabi else None
            status_codes = vabi["status"]["codes"] if "status" in vabi else None
            for f_idx, (feeds, expected) in enumerate(
                zip(feed_list, expected_list_per_feed, strict=True)
            ):
                ordered_feed_dict = {inp.name: feeds[inp.name] for inp in model.graph.input}
                observed: dict[str, np.ndarray] = {}

                def cmp(
                    port_name: str,
                    actual: np.ndarray,
                    ref: np.ndarray,
                    _obs=observed,
                    _p=profile,
                    _m=mode,
                    _fi=f_idx,
                ) -> None:
                    _obs[port_name] = np.asarray(actual)
                    _assert_bit_exact_or_nan(_obs[port_name], ref, f"dyn/direct/{_p}/{_m}/feed{_fi}/{port_name}")

                res = cde.execute(
                    profile,
                    elf,
                    manifest,
                    ordered_feed_dict,
                    expected,
                    required_status=req_status,
                    codes=status_codes,
                    dynamic=dynamic_map if dynamic_map is not None else dyn_map_auto,
                    comparator=cmp,
                )
                assert res["cycles"] > 0, res
                assert set(observed) == set(expected), (set(observed), set(expected))


def _worker_verify_dynamic_cross_level(
    raw_model: bytes,
    feed_list: list[dict[str, np.ndarray]],
    dynamic_map: dict[int, tuple[list[int], int]] | None,
    profiles: tuple[str, ...] = ("mini", "ref"),
    modes: tuple[str, ...] = ("mandatory", "selected"),
    include_public: bool = True,
    sign_checks: list[tuple[int, str, str, bool]] | None = None,
    public_routes: tuple[str, ...] = ("auto", "static"),
) -> None:
    _run_guarded(
        _verify_dynamic_cross_level_impl,
        raw_model,
        feed_list,
        dynamic_map,
        profiles,
        modes,
        include_public,
        list(sign_checks or ()),
        public_routes,
    )


def _verify_exact_expected_impl(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
    tag: str,
    check_ir_selected: bool = False,
) -> None:
    model = onnx.ModelProto()
    model.ParseFromString(raw_model)
    checker.check_model(model, full_check=True)
    ordered = [feeds[i.name] for i in model.graph.input]
    ir0_outs, ir1_outs = _eval_ir0_ir1(model, ordered)
    for port, o0, o1 in zip(model.graph.output, ir0_outs, ir1_outs, strict=True):
        exp = expected[port.name]
        a0 = np.frombuffer(bytes.fromhex(o0["bytes"]), dtype=exp.dtype).reshape(exp.shape)
        a1 = np.frombuffer(bytes.fromhex(o1["bytes"]), dtype=exp.dtype).reshape(exp.shape)
        _assert_bit_exact_or_nan(a0, exp, f"{tag}/{port.name}/IR-0")
        _assert_bit_exact_or_nan(a1, exp, f"{tag}/{port.name}/IR-1")
    if check_ir_selected:
        driver = _tool_bin("TSPC_IMPORT", "build/bin/tspc-import")
        opt = _tool_bin("TSPC_OPT", "build/bin/tspc-opt")
        evaluator = _tool_bin("TSPC_IR_CHECK", "build/bin/tspc-ir-check")
        ir0_txt = subprocess.check_output([driver, "--format=onnx"], input=raw_model)
        ir0_bc = subprocess.check_output([opt, "--tsp-semantics", "--emit-bytecode"], input=ir0_txt)
        ir1_bc = subprocess.check_output([opt, "--tsp-structure", "--emit-bytecode"], input=ir0_bc)
        with TemporaryDirectory(prefix="tspc-rt-sel-") as td:
            fpath = Path(td) / "feeds.json"
            fpath.write_text(json.dumps([pack_tensor(v) for v in ordered]), encoding="utf-8")
            sel_env = dict(os.environ, TSPC_CHECK_MODE="selected")
            s0 = json.loads(subprocess.check_output([evaluator, str(fpath), "."], input=ir0_bc, env=sel_env))["outputs"]
            s1 = json.loads(subprocess.check_output([evaluator, str(fpath), "."], input=ir1_bc, env=sel_env))["outputs"]
        for port, o0, o1 in zip(model.graph.output, s0, s1, strict=True):
            exp = expected[port.name]
            a0 = np.frombuffer(bytes.fromhex(o0["bytes"]), dtype=exp.dtype).reshape(exp.shape)
            a1 = np.frombuffer(bytes.fromhex(o1["bytes"]), dtype=exp.dtype).reshape(exp.shape)
            _assert_bit_exact_or_nan(a0, exp, f"{tag}/{port.name}/IR-0-selected")
            _assert_bit_exact_or_nan(a1, exp, f"{tag}/{port.name}/IR-1-selected")
    args = types.SimpleNamespace(
        driver=Path(_tool_bin("TSPC_IMPORT", "build/bin/tspc-import")),
        opt=Path(_tool_bin("TSPC_OPT", "build/bin/tspc-opt")),
        sched=Path(_tool_bin("TSPC_SCHED", "build/bin/tspc-sched")),
    )
    for profile in ("mini", "ref"):
        for mode in ("mandatory", "selected"):
            elf, manifest, _ = cde.compile_program(args, profile, mode, raw_model)
            observed: dict[str, np.ndarray] = {}

            def cmp(port_name: str, actual: np.ndarray, ref: np.ndarray, _obs=observed, _p=profile, _m=mode) -> None:
                _obs[port_name] = np.asarray(actual)
                _assert_bit_exact_or_nan(_obs[port_name], ref, f"{tag}/{_p}/{_m}/{port_name}")

            res = cde.execute(profile, elf, manifest, feeds, expected, comparator=cmp)
            assert res["cycles"] > 0, res
            assert set(observed) == set(expected), (set(observed), set(expected))


def _worker_verify_exact_expected(
    raw_model: bytes,
    feeds: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
    tag: str,
    check_ir_selected: bool = False,
) -> None:
    _run_guarded(_verify_exact_expected_impl, raw_model, feeds, expected, tag, check_ir_selected)


def _worker_verify_dynamic_ir0_ir1(
    raw_model: bytes,
    feed_list: list[dict[str, np.ndarray]],
    sign_checks: list[tuple[int, str, str, bool]] | None = None,
) -> None:
    def _impl() -> None:
        model = onnx.ModelProto()
        model.ParseFromString(raw_model)
        checker.check_model(model, full_check=True)
        for f_idx, feeds in enumerate(feed_list):
            raw_expected = _reference_expected_list(model, feeds)
            expected = {
                port.name: np.asarray(val)
                for port, val in zip(model.graph.output, raw_expected, strict=True)
            }
            ordered_feeds = [feeds[inp.name] for inp in model.graph.input]
            ir0_outs, ir1_outs = _eval_ir0_ir1(model, ordered_feeds)
            for port, exp_val, o0, o1 in zip(model.graph.output, raw_expected, ir0_outs, ir1_outs, strict=True):
                exp_arr = np.asarray(exp_val)
                arr0 = np.frombuffer(bytes.fromhex(o0["bytes"]), dtype=exp_arr.dtype).reshape(exp_arr.shape)
                arr1 = np.frombuffer(bytes.fromhex(o1["bytes"]), dtype=exp_arr.dtype).reshape(exp_arr.shape)
                _assert_bit_exact_or_nan(arr0, exp_arr, f"sym/feed{f_idx}/IR-0/{port.name}")
                _assert_bit_exact_or_nan(arr1, exp_arr, f"sym/feed{f_idx}/IR-1/{port.name}")
            for check_idx, c_port, r_port, expect_neg in sign_checks or ():
                if check_idx == f_idx:
                    _check_signed_zero_reciprocal(expected, c_port, r_port, expect_neg, f"sym/feed{f_idx}")

    _run_guarded(_impl)


def _quantize_sweep_impl(
    name: str,
    tcode: int,
    scale_val: float,
    fin_u16: np.ndarray,
    chunks: np.ndarray,
) -> None:
    dt = np.float16 if name == "f16" else ml_dtypes.bfloat16
    v = h.make_tensor_value_info
    m_sweep = h.make_model(
        h.make_graph(
            [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])],
            f"sweep_{name}",
            [v("x", tcode, [320]), v("s", tcode, []), v("z", T.INT8, [])],
            [v("q", T.INT8, [320])],
        ),
        opset_imports=[h.make_opsetid("", 21)],
    )
    checker.check_model(m_sweep, full_check=True)
    s_arr = np.asarray(scale_val, dtype=dt)
    z_arr = np.asarray(0, dtype=np.int8)
    expected_all = _exact_quantize_uint16_patterns(
        fin_u16, dt, scale_val, 0, -128, 127, np.int8
    )
    with TemporaryDirectory(prefix=f"tspc-rt-sweep-{name}-") as td:
        dep = compile_onnx(
            m_sweep,
            work_dir=td,
            config=DeploymentConfig(profile="ref", route="auto"),
        )
        got_parts = []
        with load(dep) as hdl:
            for row in chunks:
                res = hdl.invoke({"x": row.view(dt), "s": s_arr, "z": z_arr})
                got_parts.append(res.outputs["q"])
        got_all = np.concatenate(got_parts)[: len(fin_u16)]
        mism = int(np.sum(got_all != expected_all))
        assert mism == 0, f"{name} scale={scale_val}: {mism}/{len(fin_u16)} mismatched against exact rational oracle"


def _worker_quantize_sweep(
    name: str, tcode: int, scale_val: float, fin_u16: np.ndarray, chunks: np.ndarray
) -> None:
    _run_guarded(_quantize_sweep_impl, name, tcode, scale_val, fin_u16, chunks)


def _verify_stablehlo_impl(
    mlir_src: str,
    feeds_seq: list[np.ndarray] | tuple[np.ndarray, ...],
    expected_arr: np.ndarray,
    profiles: tuple[str, ...],
    modes: tuple[str, ...],
) -> None:
    ordered_feeds = list(feeds_seq)
    ir0_outs, ir1_outs = _eval_stablehlo_ir0_ir1(mlir_src, ordered_feeds)
    assert len(ir0_outs) == 1 and len(ir1_outs) == 1, (len(ir0_outs), len(ir1_outs))
    arr0 = np.frombuffer(bytes.fromhex(ir0_outs[0]["bytes"]), dtype=expected_arr.dtype).reshape(expected_arr.shape)
    arr1 = np.frombuffer(bytes.fromhex(ir1_outs[0]["bytes"]), dtype=expected_arr.dtype).reshape(expected_arr.shape)
    _assert_bit_exact_or_nan(arr0, expected_arr, "StableHLO IR-0")
    _assert_bit_exact_or_nan(arr1, expected_arr, "StableHLO IR-1")

    public_feeds = {f"input_{idx}": arr for idx, arr in enumerate(ordered_feeds)}
    for profile in profiles:
        for route in ("auto", "static"):
            with TemporaryDirectory(prefix=f"tspc-rt-hlo-pub-{profile}-") as td:
                dep = compile_stablehlo(
                    mlir_src,
                    work_dir=td,
                    output_names=("y",),
                    config=DeploymentConfig(profile=profile, route=route),
                )
                with load(dep) as hdl:
                    got = hdl.invoke(public_feeds)
                assert got.cycles == dep.cycles and got.cycles > 0, (got.cycles, dep.cycles)
                _assert_bit_exact_or_nan(
                    got.outputs["y"], expected_arr, f"StableHLO public/{profile}/{route}"
                )

    args = types.SimpleNamespace(
        driver=Path(_tool_bin("TSPC_IMPORT", "build/bin/tspc-import")),
        opt=Path(_tool_bin("TSPC_OPT", "build/bin/tspc-opt")),
        sched=Path(_tool_bin("TSPC_SCHED", "build/bin/tspc-sched")),
    )
    raw_hlo = mlir_src.encode("utf-8")
    direct_feeds = {idx: arr for idx, arr in enumerate(ordered_feeds)}
    for profile in profiles:
        for mode in modes:
            elf, manifest, _ = cde.compile_program(
                args, profile, mode, raw_hlo, format_name="stablehlo", entry="main"
            )
            observed: dict[object, np.ndarray] = {}

            def cmp(port_name: object, actual: np.ndarray, ref: np.ndarray, _obs=observed, _p=profile, _m=mode) -> None:
                _obs[port_name] = np.asarray(actual)
                _assert_bit_exact_or_nan(_obs[port_name], ref, f"StableHLO direct/{_p}/{_m}/{port_name}")

            res = cde.execute(profile, elf, manifest, direct_feeds, {0: expected_arr}, comparator=cmp)
            assert res["cycles"] > 0, res
            assert 0 in observed, observed


def _worker_verify_stablehlo(
    mlir_src: str,
    feeds_seq: list[np.ndarray] | tuple[np.ndarray, ...],
    expected_arr: np.ndarray,
    profiles: tuple[str, ...] = ("mini", "ref"),
    modes: tuple[str, ...] = ("mandatory", "selected"),
) -> None:
    _run_guarded(_verify_stablehlo_impl, mlir_src, feeds_seq, expected_arr, profiles, modes)


def _worker_verify_stablehlo_ui32(
    mlir_src: str,
    x_arr: np.ndarray,
    expected_arr: np.ndarray,
    profiles: tuple[str, ...] = ("mini", "ref"),
    modes: tuple[str, ...] = ("mandatory", "selected"),
) -> None:
    _run_guarded(_verify_stablehlo_impl, mlir_src, [x_arr], expected_arr, profiles, modes)


def _compile_and_run_dag_impl(
    raw_model: bytes,
    identity: str,
    feeds: dict[str, np.ndarray],
    expected_map: dict[str, np.ndarray],
    profile: str,
    tools: list[str],
    capture_stage: bool,
) -> tuple[str, str] | None:
    model = onnx.ModelProto()
    model.ParseFromString(raw_model)
    captured_stage: tuple[str, str] | None = None
    with TemporaryDirectory(prefix="tspc-rt-dag-") as work:
        program = import_onnx(model)
        # Keep the diagnostics of every scheduler call, and the stages if a follow-up check needs one.
        calls_dir = Path(work) / "calls"
        calls_dir.mkdir()
        spy = Path(work) / "tspc-sched-spy"
        spy.write_text(
            f"""#!{sys.executable}
import shutil, subprocess, sys, tempfile
from pathlib import Path
p = subprocess.run([{tools[1]!r}, *sys.argv[1:]], text=False, capture_output=True)
sys.stdout.buffer.write(p.stdout)
sys.stdout.buffer.flush()
sys.stderr.buffer.write(p.stderr)
sys.stderr.buffer.flush()
slot = Path(tempfile.mkdtemp(prefix="call-", dir={str(calls_dir)!r}))
if {capture_stage!r}:
    for i, a in enumerate(sys.argv):
        if a == "--system" and i + 1 < len(sys.argv):
            shutil.copy2(sys.argv[i + 1], slot / "stage.l1.mlir")
        elif a.startswith("--topology="):
            shutil.copy2(a.split("=", 1)[1], slot / "topology.json")
(slot / "stderr.bin").write_bytes(p.stderr)
sys.exit(p.returncode)
""",
            encoding="utf-8",
        )
        spy.chmod(0o755)
        sched_tool = str(spy)
        manifest = DeploymentManifest.read(
            program.compile(
                tools[0],
                sched_tool,
                tools[2],
                work_dir=work,
                profile=profile,
                chip_budget=3,
                compilation_mode="auto",
            )
        )
        topology = manifest.topology()
        assert topology["chips"] <= 3, topology
        calls = sorted(calls_dir.glob("call-*"))
        assert calls, "no scheduler call was recorded"
        for call in calls:
            stderr = (call / "stderr.bin").read_bytes()
            assert b"\x00" not in stderr, stderr
            text = stderr.decode("utf-8", errors="strict")
            assert "retry" not in text, f"a scheduler call retried: {text}"
            assert "--search-window=-1" not in text, text
        if capture_stage:
            # The largest stage needs the most paging repairs. Equal sizes are ordered by content.
            stages = [
                ((call / "stage.l1.mlir").read_text(encoding="utf-8"),
                 (call / "topology.json").read_text(encoding="utf-8"))
                for call in calls
                if (call / "stage.l1.mlir").exists() and (call / "topology.json").exists()
            ]
            assert stages, "no stage with a topology was recorded"
            captured_stage = max(stages, key=lambda stage: (len(stage[0]), stage))
            # Verify no stale chip .ots files outside [0..chips-1] remain in work_dir.
            extra_ots = [
                str(p.relative_to(work))
                for p in Path(work).rglob("*.chip*.ots")
                if not any(p.name.endswith(f".chip{c}.ots") for c in range(topology["chips"]))
            ]
            assert not extra_ots, f"Stale .ots files left in work_dir: {extra_ots}"
        cluster = BundleLoader(tools[-1]).load(
            admit_cluster(manifest, range(topology["chips"]), topology),
            program.weights.__getitem__,
        )
        try:
            result = cluster.invoke_replica(0, feeds)
            assert result.cycles > 0, result.cycles
            for name, expected in expected_map.items():
                _assert_bit_exact_or_nan(result.outputs[name], expected, f"{identity}/{profile}/{name}")
        finally:
            cluster.close()
    return captured_stage


def _worker_compile_and_run_dag(
    raw_model: bytes,
    identity: str,
    feeds: dict[str, np.ndarray],
    expected_map: dict[str, np.ndarray],
    profile: str,
    tools: list[str],
    capture_stage: bool,
) -> tuple[str, str] | None:
    return _run_guarded(
        _compile_and_run_dag_impl,
        raw_model,
        identity,
        feeds,
        expected_map,
        profile,
        tools,
        capture_stage,
    )


def _dag_partial_impl(l1_src: str, topo_src: str, tools: list[str]) -> None:
    with TemporaryDirectory(prefix="tspc-rt-dag-partial-") as work:
        wdir = Path(work)
        l1_file = wdir / "stage.l1.mlir"
        topo_file = wdir / "topology.json"
        l1_file.write_text(l1_src, encoding="utf-8")
        topo_file.write_text(topo_src, encoding="utf-8")
        partial = subprocess.run(
            [
                tools[1],
                "--system",
                str(l1_file),
                "-o",
                str(wdir / "partial"),
                "--manifest",
                str(wdir / "partial.json"),
                "--ots-asm",
                tools[2],
                "--machine=mini",
                "--weight-banks=1",
                "--groups=1",
                f"--topology={topo_file}",
                "--search-window=512",
                "--precut-reorder=true",
            ],
            text=False,
            capture_output=True,
            check=False,
        )
        assert b"\x00" not in partial.stderr
        partial_err = partial.stderr.decode("utf-8", errors="strict")
        assert partial.returncode == 0, partial_err
        assert "retry" not in partial_err, partial_err
        assert "--search-window=-1" not in partial_err, partial_err
        partial_man = json.loads((wdir / "partial.json").read_text(encoding="utf-8"))
        partial_chips = int(partial_man.get("chips", len(partial_man.get("chip_manifests", []))))
        extra_partial_ots = [
            p.name
            for p in wdir.glob("partial*.ots")
            if not any(p.name == f"partial.chip{c}.ots" for c in range(partial_chips))
        ]
        assert extra_partial_ots == [], extra_partial_ots


def _worker_dag_partial(l1_src: str, topo_src: str, tools: list[str]) -> None:
    _run_guarded(_dag_partial_impl, l1_src, topo_src, tools)


def _dag_all_pinned_impl(l1_src: str, topo_src: str, tools: list[str]) -> None:
    with TemporaryDirectory(prefix="tspc-rt-dag-allpinned-") as work:
        wdir = Path(work)
        l1_file = wdir / "stage.l1.mlir"
        topo_file = wdir / "topology.json"
        l1_file.write_text(l1_src, encoding="utf-8")
        topo_file.write_text(topo_src, encoding="utf-8")
        all_pinned = subprocess.run(
            [
                tools[1],
                "--system",
                str(l1_file),
                "-o",
                str(wdir / "pinned"),
                "--manifest",
                str(wdir / "pinned.json"),
                "--ots-asm",
                tools[2],
                "--machine=mini",
                "--weight-banks=1",
                "--groups=1",
                f"--topology={topo_file}",
                "--search-window=512",
                "--precut-reorder=true",
                "--place-mode=balanced",
            ],
            text=False,
            capture_output=True,
            check=False,
        )
        assert b"\x00" not in all_pinned.stderr
        pinned_err = all_pinned.stderr.decode("utf-8", errors="strict")
        assert all_pinned.returncode == 0, pinned_err
        assert "retry" not in pinned_err, pinned_err
        chips = json.loads((wdir / "pinned.json").read_text(encoding="utf-8"))["chips"]
        assert 1 <= chips <= 3, chips
        assert sorted(p.name for p in wdir.glob("pinned*.ots")) == [f"pinned.chip{c}.ots" for c in range(chips)]


def _worker_dag_all_pinned(l1_src: str, topo_src: str, tools: list[str]) -> None:
    _run_guarded(_dag_all_pinned_impl, l1_src, topo_src, tools)


def _dag_asm_fail_impl(l1_src: str, topo_src: str, tools: list[str]) -> None:
    with TemporaryDirectory(prefix="tspc-rt-dag-asmfail-") as work:
        wdir = Path(work)
        l1_file = wdir / "stage.l1.mlir"
        topo_file = wdir / "topology.json"
        l1_file.write_text(l1_src, encoding="utf-8")
        topo_file.write_text(topo_src, encoding="utf-8")
        asm_fail = subprocess.run(
            [
                tools[1],
                "--system",
                str(l1_file),
                "-o",
                str(wdir / "asmfail"),
                "--manifest",
                str(wdir / "asmfail.json"),
                "--ots-asm",
                "/bin/false",
                "--machine=mini",
                "--weight-banks=1",
                "--groups=1",
                f"--topology={topo_file}",
            ],
            text=False,
            capture_output=True,
            check=False,
        )
        assert asm_fail.returncode != 0
        assert b"\x00" not in asm_fail.stderr
        asm_err = asm_fail.stderr.decode("utf-8", errors="strict")
        assert "ots-asm asm --input failed" in asm_err, asm_err
        assert "retrying unpinned defaults" not in asm_err, asm_err
        assert "instruction paging cannot progress" not in asm_err, asm_err
        assert "--search-window=-1" not in asm_err, asm_err
        assert list(wdir.glob("asmfail*.ots")) == []

        one_chip = subprocess.run(
            [
                tools[1],
                "--system",
                str(l1_file),
                "--cost-only",
                "-o",
                str(wdir / "onechip"),
                "--manifest",
                str(wdir / "onechip.json"),
                "--machine=mini",
                "--max-chips=1",
                "--search-window=adaptive",
            ],
            text=False,
            capture_output=True,
            check=False,
        )
        assert one_chip.returncode != 0
        assert b"\x00" not in one_chip.stderr
        one_chip_err = one_chip.stderr.decode("utf-8", errors="strict")
        assert "more than 1 chips" in one_chip_err, one_chip_err
        assert "retry" not in one_chip_err, one_chip_err
        assert "--search-window=-1" not in one_chip_err, one_chip_err
        assert list(wdir.glob("onechip*")) == []


def _worker_dag_asm_fail(l1_src: str, topo_src: str, tools: list[str]) -> None:
    _run_guarded(_dag_asm_fail_impl, l1_src, topo_src, tools)


def _dag_chip99_impl(tools: list[str]) -> None:
    chip99_mlir = """module {
  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {
    %v0 = "arith.addf"(%a, %b) {tsp_part.chip = 99 : i64} : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>
    return %v0 : vector<16xf32>
  }
}
"""
    with TemporaryDirectory(prefix="tspc-rt-dag-chip99-") as work:
        wdir = Path(work)
        chip99_file = wdir / "explicit_chip99.mlir"
        chip99_file.write_text(chip99_mlir, encoding="utf-8")
        chip99_proc = subprocess.run(
            [
                tools[1],
                "--system",
                str(chip99_file),
                "-o",
                str(wdir / "chip99"),
                "--manifest",
                str(wdir / "chip99.json"),
                "--ots-asm",
                tools[2],
                "--machine=mini",
                "--max-chips=3",
            ],
            text=False,
            capture_output=True,
            check=False,
        )
        assert chip99_proc.returncode != 0
        assert b"\x00" not in chip99_proc.stderr
        chip99_err = chip99_proc.stderr.decode("utf-8", errors="strict")
        assert "more than 3 chips" in chip99_err, chip99_err
        assert chip99_err.count("retrying unpinned defaults") == 0, chip99_err
        assert list(wdir.glob("chip99*.ots")) == []


def _worker_dag_chip99(tools: list[str]) -> None:
    _run_guarded(_dag_chip99_impl, tools)


def _dag_chip0_impl(tools: list[str]) -> None:
    fanout_n = 2600
    c0_lines = [
        "module {",
        "  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {",
        '    %l0 = "arith.addf"(%a, %b) {tsp_part.chip = 0 : i64} : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>',
    ]
    for idx in range(1, fanout_n):
        c0_lines.append(
            f'    %l{idx} = "arith.addf"(%l{idx - 1}, %b) {{tsp_part.chip = 0 : i64}} : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>'
        )
    prev_sum = "%l0"
    for idx in range(1, fanout_n):
        nxt = f"%s{idx}"
        c0_lines.append(
            f'    {nxt} = "arith.addf"({prev_sum}, %l{idx}) {{tsp_part.chip = 0 : i64}} : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>'
        )
        prev_sum = nxt
    c0_lines.extend([f"    return {prev_sum} : vector<16xf32>", "  }", "}"])
    with TemporaryDirectory(prefix="tspc-rt-dag-chip0-") as work:
        wdir = Path(work)
        chip0_file = wdir / "explicit_chip0_overflow.mlir"
        chip0_file.write_text("\n".join(c0_lines) + "\n", encoding="utf-8")
        chip0_proc = subprocess.run(
            [
                tools[1],
                "--system",
                str(chip0_file),
                "-o",
                str(wdir / "chip0fail"),
                "--manifest",
                str(wdir / "chip0fail.json"),
                "--ots-asm",
                tools[2],
                "--machine=mini",
                "--max-chips=3",
            ],
            text=False,
            capture_output=True,
            check=False,
        )
        assert chip0_proc.returncode != 0
        assert b"\x00" not in chip0_proc.stderr
        chip0_err = chip0_proc.stderr.decode("utf-8", errors="strict")
        assert "retry" not in chip0_err, chip0_err
        assert "--precut-reorder=false" not in chip0_err, chip0_err
        assert "--place-mode=legacy" not in chip0_err, chip0_err
        assert list(wdir.glob("chip0fail*.ots")) == []


def _worker_dag_chip0(tools: list[str]) -> None:
    _run_guarded(_dag_chip0_impl, tools)


def _dag_pinned_sched_impl(raw_model: bytes, tools: list[str]) -> None:
    model = onnx.ModelProto()
    model.ParseFromString(raw_model)
    with TemporaryDirectory(prefix="tspc-rt-dag-pin-") as work:
        calls_dir = Path(work) / "calls"
        calls_dir.mkdir()
        pinned_sched = Path(work) / "tspc-sched-pinned"
        pinned_sched.write_text(
            f'''#!/bin/sh
err=$(mktemp "{calls_dir}/call-XXXXXXXX")
"{tools[1]}" "$@" --search-window=512 --precut-reorder=true --place-mode=balanced 2>"$err"
status=$?
cat "$err" >&2
exit $status
''',
            encoding="utf-8",
        )
        pinned_sched.chmod(0o755)
        manifest = DeploymentManifest.read(
            import_onnx(model).compile(
                tools[0],
                str(pinned_sched),
                tools[2],
                work_dir=work,
                profile="mini",
                chip_budget=3,
                compilation_mode="auto",
            )
        )
        assert 1 <= manifest.topology()["chips"] <= 3, manifest.topology()
        calls = sorted(calls_dir.glob("call-*"))
        assert calls, "no scheduler call was recorded"
        for call in calls:
            text = call.read_bytes().decode("utf-8", errors="strict")
            assert "retry" not in text, f"a scheduler call retried: {text}"


def _worker_dag_pinned_sched(raw_model: bytes, tools: list[str]) -> None:
    _run_guarded(_dag_pinned_sched_impl, raw_model, tools)


class CoreRuntimeRegressionsTest(unittest.TestCase):
    _pool: ProcessPoolExecutor | None = None
    _prefetched_dag_batch: tuple[dict, list[str], int] | None = None
    _prefetched_test07_futs: dict | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._pool = worker_pool(_worker_jobs())

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._prefetched_dag_batch is not None:
            for fut in cls._prefetched_dag_batch[0]:
                fut.cancel()
            cls._prefetched_dag_batch = None
        if cls._prefetched_test07_futs is not None:
            for fut in cls._prefetched_test07_futs:
                fut.cancel()
            cls._prefetched_test07_futs = None
        if cls._pool is not None:
            cls._pool.shutdown(wait=True)
            cls._pool = None

    @classmethod
    def _submit_tasks(cls, tasks: list[tuple[str, object, tuple]]) -> dict:
        assert cls._pool is not None
        return {
            cls._pool.submit(fn, *args): label
            for label, fn, args in tasks
        }

    @staticmethod
    def _await_futures(fut_to_label: dict) -> dict[str, object]:
        results: dict[str, object] = {}
        try:
            for fut in as_completed(fut_to_label):
                label = fut_to_label[fut]
                try:
                    results[label] = fut.result()
                except Exception as exc:
                    raise AssertionError(f"[{label}] failed: {exc}") from exc
        except BaseException:
            for fut in fut_to_label:
                fut.cancel()
            raise
        return results

    def _run_parallel(self, tasks: list[tuple[str, object, tuple]]) -> dict[str, object]:
        return self._await_futures(self._submit_tasks(tasks))

    @classmethod
    def _submit_test_06_initial(cls) -> tuple[dict, list[str], int]:
        assert cls._pool is not None
        tools = [
            _tool_bin("TSPC_OPT", "build/bin/tspc-opt"),
            _tool_bin("TSPC_SCHED", "build/bin/tspc-sched"),
            os.environ["OTS_ASM"],
        ]
        cases = [c for c in ogd.corpus() if c.identity.startswith(("float32/3x321/", "float16/3x321/"))]
        cases.append(ogd.preserved_case())
        ref_sample = {"float32/3x321/seed-193", ogd.preserved_case().identity}
        failing_raw = next(c for c in cases if c.identity == "float32/3x321/seed-193").model.SerializeToString(
            deterministic=True
        )
        pending: dict = {}
        for case in cases:
            raw_model = case.model.SerializeToString(deterministic=True)
            profiles = ("mini", "ref") if case.identity in ref_sample else ("mini",)
            for profile in profiles:
                capture_stage = case.identity == "float32/3x321/seed-193" and profile == "mini"
                label = f"{case.identity}:{profile}"
                pending[
                    cls._pool.submit(
                        _worker_compile_and_run_dag,
                        raw_model,
                        case.identity,
                        case.feeds,
                        case.expected,
                        profile,
                        tools,
                        capture_stage,
                    )
                ] = label
        for label, fn, args in (
            ("chip99", _worker_dag_chip99, (tools,)),
            ("chip0", _worker_dag_chip0, (tools,)),
            ("pinned_sched", _worker_dag_pinned_sched, (failing_raw, tools)),
        ):
            pending[cls._pool.submit(fn, *args)] = label
        return pending, tools, len(cases)

    @classmethod
    def _ensure_prefetch(cls) -> None:
        if "OTS_ASM" not in os.environ or cls._pool is None:
            return
        if cls._prefetched_dag_batch is None:
            cls._prefetched_dag_batch = cls._submit_test_06_initial()
        if cls._prefetched_test07_futs is None:
            cls._prefetched_test07_futs = cls._submit_tasks(cls._build_test_07_tasks())

    def setUp(self) -> None:
        self._unraisables: list[str] = []
        self._prev_unraisablehook = sys.unraisablehook

        def _fail_hook(args: sys.UnraisableHookArgs) -> None:
            self._unraisables.append(
                f"{args.exc_type.__name__}: {args.exc_value} "
                f"(obj={args.object!r}, msg={args.err_msg!r})"
            )

        sys.unraisablehook = _fail_hook

    def tearDown(self) -> None:
        try:
            gc.enable()
            gc.collect()
            if self._unraisables:
                msgs = "; ".join(self._unraisables)
                self._unraisables.clear()
                self.fail(f"Unraisable exception(s) raised: {msgs}")
        finally:
            sys.unraisablehook = self._prev_unraisablehook

    def _verify_cross_level(
        self,
        model: onnx.ModelProto,
        feeds: dict[str, np.ndarray],
        *,
        profiles: tuple[str, ...] = ("mini", "ref"),
        modes: tuple[str, ...] = ("mandatory", "selected"),
        include_public: bool = True,
    ) -> None:
        _verify_cross_level_impl(
            model.SerializeToString(deterministic=True),
            feeds,
            profiles,
            modes,
            include_public,
        )

    def test_01_quick_repro_exact_parity(self) -> None:
        v = h.make_tensor_value_info
        q = h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])
        pool = h.make_node("AveragePool", ["x"], ["m"], kernel_shape=[2])
        inv = h.make_node("Reciprocal", ["m"], ["r"])
        cases = [
            (
                21,
                [q],
                [v("x", T.FLOAT16, [3]), v("s", T.FLOAT16, []), v("z", T.INT8, [])],
                [v("q", T.INT8, [3])],
                dict(
                    x=np.array([0.45, 2.25, 2.55078125], np.float16),
                    s=np.array(0.3, np.float16),
                    z=np.array(0, np.int8),
                ),
            ),
            (
                18,
                [pool, inv],
                [v("x", T.FLOAT, [1, 1, 2])],
                [v("m", T.FLOAT, [1, 1, 1]), v("r", T.FLOAT, [1, 1, 1])],
                dict(x=np.full((1, 1, 2), -0.0, np.float32)),
            ),
        ]
        mismatches = 0
        for version, nodes, inputs, outputs, feeds in cases:
            model = h.make_model(
                h.make_graph(nodes, "audit", inputs, outputs),
                opset_imports=[h.make_opsetid("", version)],
            )
            checker.check_model(model, full_check=True)
            with np.errstate(divide="ignore"):
                expected = ReferenceEvaluator(model).run(None, feeds)
            for profile in ("mini", "ref"):
                with TemporaryDirectory(prefix="tspc-rt-quick-") as work:
                    dep = compile_onnx(
                        model,
                        work_dir=work,
                        config=DeploymentConfig(profile=profile, route="auto"),
                    )
                    with load(dep) as run:
                        got = run.invoke(feeds)
                    self.assertEqual(got.cycles, dep.cycles)
                    self.assertGreater(got.cycles, 0)
                    for port, value in zip(outputs, expected, strict=True):
                        actual = got.outputs[port.name]
                        ok = (
                            value.dtype == actual.dtype
                            and value.shape == actual.shape
                            and value.tobytes() == actual.tobytes()
                        )
                        mismatches += int(not ok)
        self.assertEqual(mismatches, 0)

    def test_02_window_signed_zero_across_pool_lp_conv_and_maxpool(self) -> None:
        self._ensure_prefetch()
        v = h.make_tensor_value_info
        tasks: list[tuple[str, object, tuple]] = []

        def enqueue(label: str, model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> None:
            tasks.append((label, _worker_verify_cross_level, (model.SerializeToString(deterministic=True), feeds)))

        # 1. AveragePool (1D, 2D, 3D, non-pow2 kernel, F32, F16, and F64) with all -0.0 -> (+0.0, +inf).
        for dims, kshape, dt, tcode in [
            ([1, 1, 2], [2], np.float32, T.FLOAT),
            ([1, 1, 2, 2], [2, 2], np.float32, T.FLOAT),
            ([1, 1, 2, 2, 2], [2, 2, 2], np.float32, T.FLOAT),
            ([1, 1, 3], [3], np.float32, T.FLOAT),
            ([1, 1, 2, 2], [2, 2], np.float16, T.FLOAT16),
            ([1, 1, 2, 2], [2, 2], np.float64, T.DOUBLE),
        ]:
            out_dims = [1, 1] + [1] * len(kshape)
            m = h.make_model(
                h.make_graph(
                    [
                        h.make_node("AveragePool", ["x"], ["m"], kernel_shape=kshape),
                        h.make_node("Reciprocal", ["m"], ["r"]),
                    ],
                    "avgpool_negzero",
                    [v("x", tcode, dims)],
                    [v("m", tcode, out_dims), v("r", tcode, out_dims)],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(f"avgpool_negzero_{dt.__name__}_{len(kshape)}d_{dims[-1]}", m, {"x": np.full(dims, -0.0, dtype=dt)})

        # F64 AveragePool with count_include_pad=1 and padding.
        m_avg_f64_pad = h.make_model(
            h.make_graph(
                [h.make_node("AveragePool", ["x"], ["m"], kernel_shape=[2, 2], pads=[1, 0, 1, 0], count_include_pad=1)],
                "avgpool_f64_pad",
                [v("x", T.DOUBLE, [1, 1, 2, 3])],
                [v("m", T.DOUBLE, [1, 1, 3, 2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        enqueue(
            "avgpool_f64_pad",
            m_avg_f64_pad,
            {"x": np.array([[[[-0.0, 1.5, -2.25], [3.0, -0.5, 4.25]]]], dtype=np.float64)},
        )

        # 2. GlobalAveragePool (F32 & F64) + LpPool(p=1, p=2) + biasless Conv (F32 & F64) on -0.0.
        for dt, tcode, shape in [
            (np.float32, T.FLOAT, [1, 1, 2, 2]),
            (np.float64, T.DOUBLE, [1, 1, 2, 2]),
        ]:
            m_gap = h.make_model(
                h.make_graph(
                    [h.make_node("GlobalAveragePool", ["x"], ["m"]), h.make_node("Reciprocal", ["m"], ["r"])],
                    f"gap_negzero_{dt.__name__}",
                    [v("x", tcode, shape)],
                    [v("m", tcode, [1, 1, 1, 1]), v("r", tcode, [1, 1, 1, 1])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(f"gap_negzero_{dt.__name__}", m_gap, {"x": np.full(shape, -0.0, dtype=dt)})

        m_gap_f64_vals = h.make_model(
            h.make_graph(
                [h.make_node("GlobalAveragePool", ["x"], ["m"])],
                "gap_f64_vals",
                [v("x", T.DOUBLE, [1, 2, 2, 2])],
                [v("m", T.DOUBLE, [1, 2, 1, 1])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        enqueue(
            "gap_f64_vals",
            m_gap_f64_vals,
            {"x": np.array([[[[1.0, -2.5], [3.25, 0.75]], [[-4.0, 2.0], [1.5, -0.5]]]], dtype=np.float64)},
        )

        for p_norm in (1, 2):
            m_lp = h.make_model(
                h.make_graph(
                    [
                        h.make_node("LpPool", ["x"], ["m"], kernel_shape=[2, 2], p=p_norm),
                        h.make_node("Reciprocal", ["m"], ["r"]),
                    ],
                    f"lppool_p{p_norm}",
                    [v("x", T.FLOAT, [1, 1, 2, 2])],
                    [v("m", T.FLOAT, [1, 1, 1, 1]), v("r", T.FLOAT, [1, 1, 1, 1])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(f"lppool_p{p_norm}", m_lp, {"x": np.full((1, 1, 2, 2), -0.0, dtype=np.float32)})

        for dt, tcode in [(np.float32, T.FLOAT), (np.float64, T.DOUBLE)]:
            m_conv_nobias = h.make_model(
                h.make_graph(
                    [h.make_node("Conv", ["x", "w"], ["m"]), h.make_node("Reciprocal", ["m"], ["r"])],
                    f"conv_nobias_{dt.__name__}",
                    [v("x", tcode, [1, 1, 2, 2]), v("w", tcode, [1, 1, 2, 2])],
                    [v("m", tcode, [1, 1, 1, 1]), v("r", tcode, [1, 1, 1, 1])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(
                f"conv_nobias_{dt.__name__}",
                m_conv_nobias,
                {
                    "x": np.full((1, 1, 2, 2), -0.0, dtype=dt),
                    "w": np.ones((1, 1, 2, 2), dtype=dt),
                },
            )

            # 3. Conv WITH bias: positive inputs + -0.0 bias, non-zero bias on padded windows,
            #    and -0.0 inputs + w=1.0 + bias=-0.0 directly verified against ONNX ReferenceEvaluator.
            m_conv_bias = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Conv", ["x", "w", "b"], ["m"], pads=[0, 1, 0, 1]),
                        h.make_node("Reciprocal", ["m"], ["r"]),
                    ],
                    f"conv_bias_{dt.__name__}",
                    [v("x", tcode, [1, 1, 1, 2]), v("w", tcode, [1, 1, 1, 2]), v("b", tcode, [1])],
                    [v("m", tcode, [1, 1, 1, 3]), v("r", tcode, [1, 1, 1, 3])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(
                f"conv_bias_pos_negzero_{dt.__name__}",
                m_conv_bias,
                {
                    "x": np.array([[[[0.0, 0.0]]]], dtype=dt),
                    "w": np.array([[[[1.0, 1.0]]]], dtype=dt),
                    "b": np.array([-0.0], dtype=dt),
                },
            )
            enqueue(
                f"conv_bias_nonzero_{dt.__name__}",
                m_conv_bias,
                {
                    "x": np.array([[[[-1.5, 2.25]]]], dtype=dt),
                    "w": np.array([[[[0.5, -1.0]]]], dtype=dt),
                    "b": np.array([0.75], dtype=dt),
                },
            )
            enqueue(
                f"conv_bias_negzero_x_negzero_b_{dt.__name__}",
                m_conv_bias,
                {
                    "x": np.array([[[[-0.0, -0.0]]]], dtype=dt),
                    "w": np.array([[[[1.0, 1.0]]]], dtype=dt),
                    "b": np.array([-0.0], dtype=dt),
                },
            )

        # 4. MaxPool preserves signed zero of winning tap (-0.0 vs +0.0) across F32 & F64, including Indices (INT64).
        for dt, tcode in [(np.float32, T.FLOAT), (np.float64, T.DOUBLE)]:
            m_maxpool = h.make_model(
                h.make_graph(
                    [
                        h.make_node("MaxPool", ["x"], ["m"], kernel_shape=[2], strides=[2]),
                        h.make_node("Reciprocal", ["m"], ["r"]),
                    ],
                    f"maxpool_zero_{dt.__name__}",
                    [v("x", tcode, [1, 1, 4])],
                    [v("m", tcode, [1, 1, 2]), v("r", tcode, [1, 1, 2])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(
                f"maxpool_zero_{dt.__name__}",
                m_maxpool,
                {"x": np.array([[[-0.0, -0.0, 0.0, -0.0]]], dtype=dt)},
            )

        m_maxpool_f64_idx_vals = h.make_model(
            h.make_graph(
                [h.make_node("MaxPool", ["x"], ["m", "idx"], kernel_shape=[2, 2], strides=[2, 2])],
                "maxpool_f64_indices_vals",
                [v("x", T.DOUBLE, [1, 1, 2, 4])],
                [v("m", T.DOUBLE, [1, 1, 1, 2]), v("idx", T.INT64, [1, 1, 1, 2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        enqueue(
            "maxpool_f64_indices_vals",
            m_maxpool_f64_idx_vals,
            {"x": np.array([[[[1.25, 3.5, -2.0, 0.5], [-4.0, -1.0, 2.75, 2.5]]]], dtype=np.float64)},
        )

        m_maxpool_f64_idx_zero = h.make_model(
            h.make_graph(
                [
                    h.make_node("MaxPool", ["x"], ["m", "idx"], kernel_shape=[2], strides=[2]),
                    h.make_node("Reciprocal", ["m"], ["r"]),
                ],
                "maxpool_f64_indices_zero",
                [v("x", T.DOUBLE, [1, 1, 4])],
                [v("m", T.DOUBLE, [1, 1, 2]), v("r", T.DOUBLE, [1, 1, 2]), v("idx", T.INT64, [1, 1, 2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        enqueue(
            "maxpool_f64_indices_zero",
            m_maxpool_f64_idx_zero,
            {"x": np.array([[[-0.0, -0.0, 0.0, -0.0]]], dtype=np.float64)},
        )

        # Default-stride MaxPool (strides omitted and strides=[1, 1]) enforces strict
        # first-maximum tap semantics (Y == X.flat[Indices]) across F16, F32, and F64.
        # Note: onnx.reference's unit-stride CommonPool._run (_op_common_pool.py:114-182)
        # is not used here as the signed-zero oracle because it calls host-AVX-512 np.max,
        # returning Y = +0.0 alongside Indices = 0 on X = [-0.0, +0.0] (contradicting
        # Y == X.flat[Indices] and MaxPool._max_pool on strides=[2, 2]) and returning
        # tap 4 on n = 17 equal zeros.
        for dt, tcode in [
            (np.float16, T.FLOAT16),
            (np.float32, T.FLOAT),
            (np.float64, T.DOUBLE),
        ]:
            first_tap_cases = [
                (
                    {"x": np.array([[[[-0.0, 0.0], [-0.0, 0.0]]]], dtype=dt)},
                    {
                        "m": np.array([[[[-0.0]]]], dtype=dt),
                        "r": np.array([[[[-np.inf]]]], dtype=dt),
                        "idx": np.array([[[[0]]]], dtype=np.int64),
                    },
                ),
                (
                    {"x": np.array([[[[0.0, -0.0], [0.0, -0.0]]]], dtype=dt)},
                    {
                        "m": np.array([[[[0.0]]]], dtype=dt),
                        "r": np.array([[[[np.inf]]]], dtype=dt),
                        "idx": np.array([[[[0]]]], dtype=np.int64),
                    },
                ),
                (
                    {"x": np.array([[[[-0.0, -0.0], [-0.0, -0.0]]]], dtype=dt)},
                    {
                        "m": np.array([[[[-0.0]]]], dtype=dt),
                        "r": np.array([[[[-np.inf]]]], dtype=dt),
                        "idx": np.array([[[[0]]]], dtype=np.int64),
                    },
                ),
            ]
            for stride_label, mp_attrs in (("default_stride", {}), ("stride1", {"strides": [1, 1]})):
                m_mp_first_tap = h.make_model(
                    h.make_graph(
                        [
                            h.make_node("MaxPool", ["x"], ["m", "idx"], kernel_shape=[2, 2], **mp_attrs),
                            h.make_node("Reciprocal", ["m"], ["r"]),
                        ],
                        f"maxpool_first_tap_{dt.__name__}_{stride_label}",
                        [v("x", tcode, [1, 1, 2, 2])],
                        [
                            v("m", tcode, [1, 1, 1, 1]),
                            v("r", tcode, [1, 1, 1, 1]),
                            v("idx", T.INT64, [1, 1, 1, 1]),
                        ],
                    ),
                    opset_imports=[h.make_opsetid("", 18)],
                )
                tasks.append(
                    (
                        f"maxpool_first_tap_{dt.__name__}_{stride_label}",
                        _worker_verify_maxpool_first_tap,
                        (m_mp_first_tap.SerializeToString(deterministic=True), first_tap_cases),
                    )
                )

        # Random non-dyadic 1e4-cancellation window regressions (AveragePool, LpPool, Conv).
        rng_nd = np.random.default_rng(55)
        for dt, tcode in ((np.float16, T.FLOAT16), (np.float32, T.FLOAT), (np.float64, T.DOUBLE)):
            for inc in (0, 1):
                x_avg = np.full((1, 2, 4, 5), -0.0, dtype=dt)
                x_avg[0, 1] = (rng_nd.standard_normal((4, 5)) * 5).astype(dt)
                x_avg[0, 1, 0, :2] = -0.0
                m_avg_nd = h.make_model(
                    h.make_graph(
                        [h.make_node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], count_include_pad=inc)],
                        f"avg_nd_{dt.__name__}_{inc}",
                        [v("x", tcode, [1, 2, 4, 5])],
                        [v("y", tcode, [1, 2, 4, 5])],
                    ),
                    opset_imports=[h.make_opsetid("", 13)],
                )
                tasks.append((
                    f"avg_nd_{dt.__name__}_{inc}",
                    _worker_verify_nondyadic_window,
                    (m_avg_nd.SerializeToString(deterministic=True), {"x": x_avg}, "avgpool", dt.__name__),
                ))

        for p_ord in (2, 3, 4):
            for dt, tcode in ((np.float32, T.FLOAT), (np.float64, T.DOUBLE)):
                x_lp = (rng_nd.standard_normal((1, 2, 4, 4)) * 3.7).astype(dt)
                m_lp_nd = h.make_model(
                    h.make_graph(
                        [h.make_node("LpPool", ["x"], ["y"], kernel_shape=[2, 2], p=p_ord)],
                        f"lp{p_ord}_nd_{dt.__name__}",
                        [v("x", tcode, [1, 2, 4, 4])],
                        [v("y", tcode, [1, 2, 3, 3])],
                    ),
                    opset_imports=[h.make_opsetid("", 13)],
                )
                tasks.append((
                    f"lp{p_ord}_nd_{dt.__name__}",
                    _worker_verify_nondyadic_window,
                    (
                        m_lp_nd.SerializeToString(deterministic=True),
                        {"x": x_lp},
                        "lppool",
                        dt.__name__,
                        0 if p_ord <= 2 else (1 if dt == np.float32 else 2),
                    ),
                ))

        # BF16 window ops (opset 22) + exact 0-ULP LpPool (p=2,3,4,5,7),
        # subnormal 2^-1074, near-DBL_MAX, exact powers, and glibc-divergent cbrt(2.0).
        bf_x = np.array([[[[-0.0, 1.5], [-2.0, 3.25]]]], dtype=ml_dtypes.bfloat16)
        bf_negz = np.full((1, 1, 2, 2), -0.0, dtype=ml_dtypes.bfloat16)
        bf_w = np.array([[[[1.0, -0.5], [2.0, 0.25]]]], dtype=ml_dtypes.bfloat16)
        for label, nodes, inputs, feeds, exp_out in [
            (
                "bf16_avgpool_negzero",
                [h.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2])],
                [v("x", T.BFLOAT16, [1, 1, 2, 2])],
                {"x": bf_negz},
                np.full((1, 1, 1, 1), 0.0, dtype=ml_dtypes.bfloat16),
            ),
            (
                "bf16_avgpool_vals",
                [h.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2])],
                [v("x", T.BFLOAT16, [1, 1, 2, 2])],
                {"x": bf_x},
                np.array([[[[(0.0 + 1.5 - 2.0 + 3.25) / 4.0]]]], dtype=ml_dtypes.bfloat16),
            ),
            (
                "bf16_lppool_p1",
                [h.make_node("LpPool", ["x"], ["y"], kernel_shape=[2, 2], p=1)],
                [v("x", T.BFLOAT16, [1, 1, 2, 2])],
                {"x": bf_x},
                np.array([[[[0.0 + 1.5 + 2.0 + 3.25]]]], dtype=ml_dtypes.bfloat16),
            ),
            (
                "bf16_lppool_p2",
                [h.make_node("LpPool", ["x"], ["y"], kernel_shape=[2, 2], p=2)],
                [v("x", T.BFLOAT16, [1, 1, 2, 2])],
                {"x": bf_x},
                np.array([[[[float(np.sqrt(np.float32(0.0 + 2.25 + 4.0 + 10.5625)))]]]], dtype=ml_dtypes.bfloat16),
            ),
            (
                "bf16_conv",
                [h.make_node("Conv", ["x", "w"], ["y"])],
                [v("x", T.BFLOAT16, [1, 1, 2, 2]), v("w", T.BFLOAT16, [1, 1, 2, 2])],
                {"x": bf_x, "w": bf_w},
                np.array([[[[float(np.float32(0.0) + np.float32(-0.75) + np.float32(-4.0) + np.float32(0.8125))]]]], dtype=ml_dtypes.bfloat16),
            ),
            (
                "bf16_maxpool",
                [h.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2])],
                [v("x", T.BFLOAT16, [1, 1, 2, 2])],
                {"x": bf_x},
                np.array([[[[3.25]]]], dtype=ml_dtypes.bfloat16),
            ),
        ]:
            m_bf = h.make_model(
                h.make_graph(nodes, label, inputs, [v("y", T.BFLOAT16, [1, 1, 1, 1])]),
                opset_imports=[h.make_opsetid("", 22)],
            )
            tasks.append((
                label,
                _worker_verify_exact_expected,
                (m_bf.SerializeToString(deterministic=True), feeds, {"y": exp_out}, label, False),
            ))

        # Exact 0-ULP binary64 LpPool tests including values where old 7-step/2-step Newton
        # and glibc math.cbrt(2.0) were off by 1 ULP, exact powers, subnormal 2^-1074, and near-DBL_MAX.
        import math as _math
        for label, p_norm, vals in [
            ("lp_f64_p2_sum3", 2, [1.0, 1.0, 1.0, 0.0]),
            ("lp_f64_p3_sum2_glibc_cbrt2", 3, [1.0, 1.0, 0.0, 0.0]),
            ("lp_f64_p3_sum3_old_red", 3, [1.0, 1.0, 1.0, 0.0]),
            ("lp_f64_p3_sum7_old_red", 3, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
            ("lp_f64_p3_exact_27", 3, [3.0, 0.0, 0.0, 0.0]),
            ("lp_f64_p3_exact_32", 3, [2.0, 2.0, 2.0, 2.0]),
            ("lp_f64_p3_subnormal_2m1074", 3, [_math.ldexp(1.0, -358), 0.0, 0.0, 0.0]),
            ("lp_f64_p3_large_2p1022", 3, [_math.ldexp(1.0, 340)] * 4),
            ("lp_f64_p4_sum7_old_red", 4, [1.0] * 7 + [0.0]),
            ("lp_f64_p4_sum8_old_red", 4, [1.0] * 8),
            ("lp_f64_p4_exact_16", 4, [2.0, 0.0, 0.0, 0.0]),
            ("lp_f64_p5_sum4_old_red", 5, [1.0, 1.0, 1.0, 1.0]),
            ("lp_f64_p5_exact_32", 5, [2.0, 0.0, 0.0, 0.0]),
            ("lp_f64_p7_sum2_old_red", 7, [1.0, 1.0, 0.0, 0.0]),
            ("lp_f64_p7_sum3_old_red", 7, [1.0, 1.0, 1.0, 0.0]),
            ("lp_f64_p7_exact_128", 7, [2.0, 0.0, 0.0, 0.0]),
        ]:
            k_w = len(vals)
            x_arr = np.array(vals, dtype=np.float64).reshape(1, 1, 1, k_w)
            s_val = sum(float(z) ** p_norm for z in vals)
            exp_val = np.array([[[[_exact_nth_root_f64_py(s_val, p_norm)]]]], dtype=np.float64)
            m_lp_ex = h.make_model(
                h.make_graph(
                    [h.make_node("LpPool", ["x"], ["y"], kernel_shape=[1, k_w], p=p_norm)],
                    label,
                    [v("x", T.DOUBLE, [1, 1, 1, k_w])],
                    [v("y", T.DOUBLE, [1, 1, 1, 1])],
                ),
                opset_imports=[h.make_opsetid("", 21)],
            )
            tasks.append((
                label,
                _worker_verify_exact_expected,
                (m_lp_ex.SerializeToString(deterministic=True), {"x": x_arr}, {"y": exp_val}, label, False),
            ))
        self.assertEqual(_exact_nth_root_f64_py(2.0, 3).hex(), "0x1.428a2f98d728bp+0")

        # Exact 0-ULP binary32 LpPool tests covering Q2.62 U64 + exp/log seed bracketing
        # (subnormal 2^-149, FLT_MAX-scale, exact powers, and near-midpoints for p=3,4,5,7).
        import struct as _struct
        def _u32_f32(b: int) -> np.float32:
            return np.float32(_struct.unpack("<f", _struct.pack("<I", b))[0])
        for label, p_norm, vals in [
            ("lp_f32_p3_subnormal_2m149", 3, [_u32_f32(0x268186A0), np.float32(0.0), np.float32(0.0), np.float32(0.0)]),
            ("lp_f32_p3_near_flt_max", 3, [_u32_f32(0x547FFFFF)] * 4),
            ("lp_f32_p3_exact_27", 3, [np.float32(3.0), np.float32(0.0), np.float32(0.0), np.float32(0.0)]),
            ("lp_f32_p3_sum2_midpoint", 3, [np.float32(1.0), np.float32(1.0), np.float32(0.0), np.float32(0.0)]),
            ("lp_f32_p4_exact_16", 4, [np.float32(2.0), np.float32(0.0), np.float32(0.0), np.float32(0.0)]),
            ("lp_f32_p4_sum7_midpoint", 4, [np.float32(1.0)] * 7 + [np.float32(0.0)]),
            ("lp_f32_p5_sum3_midpoint", 5, [np.float32(1.0), np.float32(1.0), np.float32(1.0), np.float32(0.0)]),
            ("lp_f32_p7_sum3_midpoint", 7, [np.float32(1.0), np.float32(1.0), np.float32(1.0), np.float32(0.0)]),
        ]:
            k_w = len(vals)
            x_arr = np.array(vals, dtype=np.float32).reshape(1, 1, 1, k_w)
            p_terms = []
            for z in vals:
                t = np.float32(1.0)
                for _ in range(p_norm):
                    t = np.float32(t * z)
                p_terms.append(t)
            s_val = np.float32(0.0)
            for t in p_terms:
                s_val = np.float32(s_val + t)
            exp_val = np.array([[[[_exact_nth_root_f32_py(float(s_val), p_norm)]]]], dtype=np.float32)
            m_lp_f32 = h.make_model(
                h.make_graph(
                    [h.make_node("LpPool", ["x"], ["y"], kernel_shape=[1, k_w], p=p_norm)],
                    label,
                    [v("x", T.FLOAT, [1, 1, 1, k_w])],
                    [v("y", T.FLOAT, [1, 1, 1, 1])],
                ),
                opset_imports=[h.make_opsetid("", 21)],
            )
            tasks.append((
                label,
                _worker_verify_exact_expected,
                (m_lp_f32.SerializeToString(deterministic=True), {"x": x_arr}, {"y": exp_val}, label, False),
            ))

        for dt, tcode in ((np.float16, T.FLOAT16), (np.float32, T.FLOAT), (np.float64, T.DOUBLE)):
            x_cv = (rng_nd.standard_normal((1, 4, 5, 5)) * np.where(rng_nd.random((1, 4, 5, 5)) < 0.3, 1e2 if dt == np.float16 else 1e4, 1.0)).astype(dt)
            w_cv = rng_nd.standard_normal((3, 4, 3, 3)).astype(dt)
            b_cv = np.array([1e-3, -0.0, 7.25], dtype=dt)
            m_cv_nd = h.make_model(
                h.make_graph(
                    [h.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])],
                    f"conv_nd_{dt.__name__}",
                    [v("x", tcode, [1, 4, 5, 5]), v("w", tcode, [3, 4, 3, 3]), v("b", tcode, [3])],
                    [v("y", tcode, [1, 3, 5, 5])],
                ),
                opset_imports=[h.make_opsetid("", 13)],
            )
            tasks.append((
                f"conv_nd_{dt.__name__}",
                _worker_verify_nondyadic_window,
                (m_cv_nd.SerializeToString(deterministic=True), {"x": x_cv, "w": w_cv, "b": b_cv}, "conv", dt.__name__),
            ))

        x_u = rng_nd.standard_normal((1, 4, 5, 5)).astype(np.float16)
        w_u = (rng_nd.standard_normal((3, 4, 3, 3)) * 0.25).astype(np.float16)
        b_u = np.array([1e-3, -0.0, 0.25], dtype=np.float16)
        m_cv_u = h.make_model(
            h.make_graph(
                [h.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])],
                "conv_nd_float16_unit",
                [v("x", T.FLOAT16, [1, 4, 5, 5]), v("w", T.FLOAT16, [3, 4, 3, 3]), v("b", T.FLOAT16, [3])],
                [v("y", T.FLOAT16, [1, 3, 5, 5])],
            ),
            opset_imports=[h.make_opsetid("", 13)],
        )
        tasks.append((
            "conv_nd_float16_unit",
            _worker_verify_nondyadic_window,
            (m_cv_u.SerializeToString(deterministic=True), {"x": x_u, "w": w_u, "b": b_u}, "conv_unit_f16", "float16"),
        ))

        self._run_parallel(tasks)

    def test_03_source_precision_quantize_and_int32_paths(self) -> None:
        v = h.make_tensor_value_info
        tasks: list[tuple[str, object, tuple]] = []

        def enqueue_xlevel(label: str, model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> None:
            tasks.append((label, _worker_verify_cross_level, (model.SerializeToString(deterministic=True), feeds)))

        # 1. Counterexamples for F16 and BF16 QuantizeLinear -> DequantizeLinear.
        for cid, x_vals, s_val, z_val, dt, tcode in [
            ("f16_qdq", [0.45, 2.25, 2.55078125], 0.3, 0, np.float16, T.FLOAT16),
            ("bf16_qdq", [3.453125, 4.65625, 5.25], 0.3, 0, ml_dtypes.bfloat16, T.BFLOAT16),
            ("f16_odd_zp", [0.45, 2.25, 2.55078125], 0.3, 3, np.float16, T.FLOAT16),
            ("bf16_odd_zp", [3.453125, 4.65625, 5.25], 0.3, -5, ml_dtypes.bfloat16, T.BFLOAT16),
        ]:
            m_qdq = h.make_model(
                h.make_graph(
                    [
                        h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]),
                        h.make_node("DequantizeLinear", ["q", "s", "z"], ["dq"]),
                    ],
                    cid,
                    [v("x", tcode, [3]), v("s", tcode, []), v("z", T.INT8, [])],
                    [v("q", T.INT8, [3]), v("dq", tcode, [3])],
                ),
                opset_imports=[h.make_opsetid("", 21)],
            )
            enqueue_xlevel(
                cid,
                m_qdq,
                {
                    "x": np.array(x_vals, dtype=dt),
                    "s": np.asarray(s_val, dtype=dt),
                    "z": np.asarray(z_val, dtype=np.int8),
                },
            )

        # 2. Exhaustive sweep of ALL 63,488 finite F16 and 65,280 finite BF16 patterns on ref (320-lane public invoke).
        all_u16 = np.arange(65536, dtype=np.uint16)
        for name, dt, tcode in [
            ("f16", np.float16, T.FLOAT16),
            ("bf16", ml_dtypes.bfloat16, T.BFLOAT16),
        ]:
            vals = all_u16.view(dt)
            with np.errstate(invalid="ignore"):
                fin_u16 = all_u16[np.isfinite(vals.astype(np.float64))]
            expected_count = 63488 if name == "f16" else 65280
            self.assertEqual(len(fin_u16), expected_count)
            # Pad to multiple of 320 using 0.0
            pad = (320 - len(fin_u16) % 320) % 320
            padded_u16 = np.concatenate([fin_u16, np.zeros(pad, dtype=np.uint16)])
            chunks = padded_u16.reshape(-1, 320)
            for scale_val in (0.3, 0.5, 0.15, 0.7):
                tasks.append(
                    (
                        f"sweep_{name}_{scale_val}",
                        _worker_quantize_sweep,
                        (name, tcode, scale_val, fin_u16, chunks),
                    )
                )

        # 3. Integer-scale QuantizeLinear (opset 21 scalar and per-axis, including F32-boundary > 2^24 precision test).
        m_int_q_scalar = h.make_model(
            h.make_graph(
                [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])],
                "int32_scale_quant_scalar",
                [v("x", T.INT32, [4]), v("s", T.INT32, []), v("z", T.INT8, [])],
                [v("q", T.INT8, [4])],
            ),
            opset_imports=[h.make_opsetid("", 21)],
        )
        # 100663295 / 67108864 = 1.499999985 -> 1 in F64, whereas F32 rounds x->100663296 -> 1.5 -> 2 (even)!
        enqueue_xlevel(
            "int32_scale_quant_scalar",
            m_int_q_scalar,
            {
                "x": np.array([15, -5, 100663295, 50331651], dtype=np.int32),
                "s": np.asarray(67108864, dtype=np.int32),
                "z": np.asarray(1, dtype=np.int8),
            },
        )

        m_int_q_axis = h.make_model(
            h.make_graph(
                [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], axis=1)],
                "int32_scale_quant_axis",
                [v("x", T.INT32, [2, 4]), v("s", T.INT32, [4]), v("z", T.INT8, [4])],
                [v("q", T.INT8, [2, 4])],
            ),
            opset_imports=[h.make_opsetid("", 21)],
        )
        enqueue_xlevel(
            "int32_scale_quant_axis",
            m_int_q_axis,
            {
                "x": np.array([[15, -5, 100663295, 50331651], [-15, 5, -100663295, 67108864]], dtype=np.int32),
                "s": np.array([2, 2, 67108864, 33554434], dtype=np.int32),
                "z": np.array([0, 1, -2, 3], dtype=np.int8),
            },
        )

        # 4. DequantizeLinear with int32 input (with zero_point and without zero_point, outputting F32/F16/BF16).
        for out_dt, out_code in [(np.float32, T.FLOAT), (np.float16, T.FLOAT16), (ml_dtypes.bfloat16, T.BFLOAT16)]:
            m_dq32_z = h.make_model(
                h.make_graph(
                    [h.make_node("DequantizeLinear", ["x", "s", "z"], ["y"])],
                    f"dq_i32_z_{out_dt.__name__}",
                    [v("x", T.INT32, [4]), v("s", out_code, []), v("z", T.INT32, [])],
                    [v("y", out_code, [4])],
                ),
                opset_imports=[h.make_opsetid("", 21)],
            )
            enqueue_xlevel(
                f"dq_i32_z_{out_dt.__name__}",
                m_dq32_z,
                {
                    "x": np.array([100000001, -5, 3, 7], dtype=np.int32),
                    "s": np.asarray(0.3, dtype=out_dt),
                    "z": np.asarray(1, dtype=np.int32),
                },
            )
            m_dq32_noz = h.make_model(
                h.make_graph(
                    [h.make_node("DequantizeLinear", ["x", "s"], ["y"])],
                    f"dq_i32_noz_{out_dt.__name__}",
                    [v("x", T.INT32, [4]), v("s", out_code, [])],
                    [v("y", out_code, [4])],
                ),
                opset_imports=[h.make_opsetid("", 21)],
            )
            enqueue_xlevel(
                f"dq_i32_noz_{out_dt.__name__}",
                m_dq32_noz,
                {
                    "x": np.array([100000001, -5, 3, 7], dtype=np.int32),
                    "s": np.asarray(0.3, dtype=out_dt),
                },
            )

        # 5. ONNX opset-23 QuantizeLinear(x: int32, y_scale: float32 | float16 | bfloat16).
        for cid, x_arr, s_val, s_dt, s_code, z_arr, out_code, extra_attrs in [
            (
                "op23_i32_f32_scalar",
                np.array([15, -5, 100663295, 50331651], dtype=np.int32),
                67108864.0,
                np.float32,
                T.FLOAT,
                np.asarray(1, dtype=np.int8),
                T.INT8,
                {},
            ),
            (
                "op23_i32_f32_axis1",
                np.array([[15, -5, 100663295, 50331651], [-15, 5, -100663295, 67108864]], dtype=np.int32),
                [2.0, 4.0, 67108864.0, 33554434.0],
                np.float32,
                T.FLOAT,
                np.array([0, 1, -2, 3], dtype=np.int8),
                T.INT8,
                {"axis": 1},
            ),
            (
                "op23_i32_f16_int8_scalar",
                np.array([15, -5, 100663295, -100663295], dtype=np.int32),
                32768.0,
                np.float16,
                T.FLOAT16,
                np.asarray(-2, dtype=np.int8),
                T.INT8,
                {},
            ),
            (
                "op23_i32_f16_int16_precision",
                np.array([100663295, 100655103, -100655103, 50331651], dtype=np.int32),
                16384.0,
                np.float16,
                T.FLOAT16,
                np.asarray(1, dtype=np.int16),
                T.INT16,
                {},
            ),
            (
                "op23_i32_f16_frac_scalar",
                np.array([-7, 0, 3, 10], dtype=np.int32),
                0.3,
                np.float16,
                T.FLOAT16,
                np.asarray(0, dtype=np.int8),
                T.INT8,
                {},
            ),
            (
                "op23_i32_bf16_scalar",
                np.array([15, -5, 100663295, 50331651], dtype=np.int32),
                67108864.0,
                ml_dtypes.bfloat16,
                T.BFLOAT16,
                np.asarray(1, dtype=np.int8),
                T.INT8,
                {},
            ),
            (
                "op23_i32_bf16_axis1",
                np.array([[15, -5, 100663295, 50331651], [-15, 5, -100663295, 67108864]], dtype=np.int32),
                [2.0, 4.0, 67108864.0, 33554432.0],
                ml_dtypes.bfloat16,
                T.BFLOAT16,
                np.array([0, 1, -2, 3], dtype=np.int8),
                T.INT8,
                {"axis": 1},
            ),
            (
                "op23_i32_bf16_frac_scalar",
                np.array([-3, 0, 7, 100663295], dtype=np.int32),
                1.5,
                ml_dtypes.bfloat16,
                T.BFLOAT16,
                np.asarray(0, dtype=np.int8),
                T.INT8,
                {},
            ),
        ]:
            s_arr = np.asarray(s_val, dtype=s_dt)
            s_dims = list(s_arr.shape)
            m_q23 = h.make_model(
                h.make_graph(
                    [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], **extra_attrs)],
                    cid,
                    [v("x", T.INT32, list(x_arr.shape)), v("s", s_code, s_dims), v("z", out_code, s_dims)],
                    [v("q", out_code, list(x_arr.shape))],
                ),
                opset_imports=[h.make_opsetid("", 23)],
            )
            enqueue_xlevel(cid, m_q23, {"x": x_arr, "s": s_arr, "z": z_arr})

        # Without y_zero_point (default uint8) on opset-23 QuantizeLinear(x: int32, y_scale: float32).
        m_q23_noz = h.make_model(
            h.make_graph(
                [h.make_node("QuantizeLinear", ["x", "s"], ["q"])],
                "op23_i32_f32_noz",
                [v("x", T.INT32, [4]), v("s", T.FLOAT, [])],
                [v("q", T.UINT8, [4])],
            ),
            opset_imports=[h.make_opsetid("", 23)],
        )
        enqueue_xlevel(
            "op23_i32_f32_noz",
            m_q23_noz,
            {
                "x": np.array([100663295, 67108864, 0, -5], dtype=np.int32),
                "s": np.asarray(67108864.0, dtype=np.float32),
            },
        )

        # 6. StableHLO !quant.uniform<u32:f32, 0.5:3000000000> end-to-end (IR-0 == IR-1 == Public & Direct Device ISS).
        hlo_2 = """module {
  func.func @main(%x: tensor<2xui32>) -> tensor<2xf32> {
    %q = stablehlo.bitcast_convert %x : (tensor<2xui32>) -> tensor<2x!quant.uniform<u32:f32, 0.5:3000000000>>
    %y = stablehlo.uniform_dequantize %q : (tensor<2x!quant.uniform<u32:f32, 0.5:3000000000>>) -> tensor<2xf32>
    return %y : tensor<2xf32>
  }
}
"""
        hlo_4 = """module {
  func.func @main(%x: tensor<4xui32>) -> tensor<4xf32> {
    %q = stablehlo.bitcast_convert %x : (tensor<4xui32>) -> tensor<4x!quant.uniform<u32:f32, 0.5:3000000000>>
    %y = stablehlo.uniform_dequantize %q : (tensor<4x!quant.uniform<u32:f32, 0.5:3000000000>>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"""
        tasks.append(
            (
                "stablehlo_u32_dequant_2",
                _worker_verify_stablehlo_ui32,
                (
                    hlo_2,
                    np.array([3000000001, 3000000000], dtype=np.uint32),
                    np.array([0.5, 0.0], dtype=np.float32),
                ),
            )
        )
        hlo_4_vals = [3000000001, 3000000000, 2999999999, 4294967295]
        tasks.append(
            (
                "stablehlo_u32_dequant_4",
                _worker_verify_stablehlo_ui32,
                (
                    hlo_4,
                    np.array(hlo_4_vals, dtype=np.uint32),
                    np.array([(val - 3000000000) * 0.5 for val in hlo_4_vals], dtype=np.float32),
                ),
            )
        )

        # 7. StableHLO unsigned & F64 uniform_quantize parity (IR-0 == IR-1 == Public & Direct Device ISS).
        hlo_q_u32_frac = """module {
  func.func @main(%x: tensor<5xf32>) -> tensor<5xui32> {
    %q = stablehlo.uniform_quantize %x : (tensor<5xf32>) -> tensor<5x!quant.uniform<u32:f32, 0.5:3000000000>>
    %y = stablehlo.bitcast_convert %q : (tensor<5x!quant.uniform<u32:f32, 0.5:3000000000>>) -> tensor<5xui32>
    return %y : tensor<5xui32>
  }
}
"""
        hlo_q_u32_per_axis = """module {
  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xui32> {
    %q = stablehlo.uniform_quantize %x : (tensor<2x2xf32>) -> tensor<2x2x!quant.uniform<u32:f32:1, {0.5:10, 0.25:3000000000}>>
    %y = stablehlo.bitcast_convert %q : (tensor<2x2x!quant.uniform<u32:f32:1, {0.5:10, 0.25:3000000000}>>) -> tensor<2x2xui32>
    return %y : tensor<2x2xui32>
  }
}
"""
        hlo_q_u8 = """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xui8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<u8:f32, 0.5:128>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<u8:f32, 0.5:128>>) -> tensor<4xui8>
    return %y : tensor<4xui8>
  }
}
"""
        hlo_q_u32_f64 = """module {
  func.func @main(%x: tensor<5xf64>) -> tensor<5xui32> {
    %q = stablehlo.uniform_quantize %x : (tensor<5xf64>) -> tensor<5x!quant.uniform<u32:f64, 0.5:3000000000>>
    %y = stablehlo.bitcast_convert %q : (tensor<5x!quant.uniform<u32:f64, 0.5:3000000000>>) -> tensor<5xui32>
    return %y : tensor<5xui32>
  }
}
"""
        for label, mlir_src, x_arr, expected_arr in [
            (
                "shlo_q_u32_frac",
                hlo_q_u32_frac,
                np.array([0.25, -0.25, 0.75, -0.75, 128.0], dtype=np.float32),
                np.array([3000000000, 3000000000, 3000000000, 3000000000, 3000000256], dtype=np.uint32),
            ),
            (
                "shlo_q_u32_per_axis",
                hlo_q_u32_per_axis,
                np.array([[0.25, 0.125], [-0.75, -0.375]], dtype=np.float32),
                np.array([[10, 3000000000], [8, 3000000000]], dtype=np.uint32),
            ),
            (
                "u8_inrange_130",
                hlo_q_u8,
                np.array([1.0, 0.25, -0.25, 63.5], dtype=np.float32),
                np.array([130, 128, 128, 255], dtype=np.uint8),
            ),
            (
                "shlo_q_u8_ovf",
                hlo_q_u8,
                np.array([1e12, -1e12, 200.0, -200.0], dtype=np.float32),
                np.array([255, 0, 255, 0], dtype=np.uint8),
            ),
            (
                "shlo_q_u32_f64",
                hlo_q_u32_f64,
                np.array([0.25, -0.25, -0.75, 1e12, -1e12], dtype=np.float64),
                np.array([3000000000, 3000000000, 2999999998, 4294967295, 0], dtype=np.uint32),
            ),
        ]:
            tasks.append((label, _worker_verify_stablehlo_ui32, (mlir_src, x_arr, expected_arr)))

        # 8. Multi-input & per-axis StableHLO quantized add/abs/select/compare/dot_general/convolution.
        hlo_q_add_u8_per_axis = """module {
  func.func @main(%x: tensor<2x2xui8>, %y: tensor<2x2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:128, 0.25:200}>>
    %qy = stablehlo.bitcast_convert %y : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:128, 0.25:200}>>
    %qs = stablehlo.add %qx, %qy : tensor<2x2x!quant.uniform<u8:f32:1, {0.5:128, 0.25:200}>>
    %z = stablehlo.bitcast_convert %qs : (tensor<2x2x!quant.uniform<u8:f32:1, {0.5:128, 0.25:200}>>) -> tensor<2x2xui8>
    return %z : tensor<2x2xui8>
  }
}
"""
        hlo_q_add_i8_per_axis = """module {
  func.func @main(%x: tensor<2x2xi8>, %y: tensor<2x2xi8>) -> tensor<2x2xi8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:f32:1, {0.5:2, 0.25:-4}>>
    %qy = stablehlo.bitcast_convert %y : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:f32:1, {0.5:2, 0.25:-4}>>
    %qs = stablehlo.add %qx, %qy : tensor<2x2x!quant.uniform<i8:f32:1, {0.5:2, 0.25:-4}>>
    %z = stablehlo.bitcast_convert %qs : (tensor<2x2x!quant.uniform<i8:f32:1, {0.5:2, 0.25:-4}>>) -> tensor<2x2xi8>
    return %z : tensor<2x2xi8>
  }
}
"""
        hlo_q_add_u32_per_axis = """module {
  func.func @main(%x: tensor<2x2xui32>, %y: tensor<2x2xui32>) -> tensor<2x2xui32> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui32>) -> tensor<2x2x!quant.uniform<u32:f32:1, {0.5:10, 0.25:3000000000}>>
    %qy = stablehlo.bitcast_convert %y : (tensor<2x2xui32>) -> tensor<2x2x!quant.uniform<u32:f32:1, {0.5:10, 0.25:3000000000}>>
    %qs = stablehlo.add %qx, %qy : tensor<2x2x!quant.uniform<u32:f32:1, {0.5:10, 0.25:3000000000}>>
    %z = stablehlo.bitcast_convert %qs : (tensor<2x2x!quant.uniform<u32:f32:1, {0.5:10, 0.25:3000000000}>>) -> tensor<2x2xui32>
    return %z : tensor<2x2xui32>
  }
}
"""
        hlo_q_add_u32_f64_per_axis = """module {
  func.func @main(%x: tensor<2x2xui32>, %y: tensor<2x2xui32>) -> tensor<2x2xui32> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui32>) -> tensor<2x2x!quant.uniform<u32:f64:1, {0.5:10, 0.25:3000000000}>>
    %qy = stablehlo.bitcast_convert %y : (tensor<2x2xui32>) -> tensor<2x2x!quant.uniform<u32:f64:1, {0.5:10, 0.25:3000000000}>>
    %qs = stablehlo.add %qx, %qy : tensor<2x2x!quant.uniform<u32:f64:1, {0.5:10, 0.25:3000000000}>>
    %z = stablehlo.bitcast_convert %qs : (tensor<2x2x!quant.uniform<u32:f64:1, {0.5:10, 0.25:3000000000}>>) -> tensor<2x2xui32>
    return %z : tensor<2x2xui32>
  }
}
"""
        hlo_q_abs_u8 = """module {
  func.func @main(%x: tensor<4xui8>) -> tensor<4xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<4xui8>) -> tensor<4x!quant.uniform<u8:f32, 0.5:128>>
    %qa = stablehlo.abs %qx : tensor<4x!quant.uniform<u8:f32, 0.5:128>>
    %z = stablehlo.bitcast_convert %qa : (tensor<4x!quant.uniform<u8:f32, 0.5:128>>) -> tensor<4xui8>
    return %z : tensor<4xui8>
  }
}
"""
        hlo_q_select_u8 = """module {
  func.func @main(%p: tensor<2x2xi1>, %x: tensor<2x2xui8>, %y: tensor<2x2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>
    %qy = stablehlo.bitcast_convert %y : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>
    %qs = stablehlo.select %p, %qx, %qy : tensor<2x2xi1>, tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>
    %z = stablehlo.bitcast_convert %qs : (tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>) -> tensor<2x2xui8>
    return %z : tensor<2x2xui8>
  }
}
"""
        hlo_compare_u8 = """module {
  func.func @main(%x: tensor<4xui8>, %y: tensor<4xui8>) -> tensor<4xi1> {
    %qx = stablehlo.bitcast_convert %x : (tensor<4xui8>) -> tensor<4x!quant.uniform<u8:f32, 0.5:128>>
    %qy = stablehlo.bitcast_convert %y : (tensor<4xui8>) -> tensor<4x!quant.uniform<u8:f32, 0.5:128>>
    %c = stablehlo.compare LT, %qx, %qy : (tensor<4x!quant.uniform<u8:f32, 0.5:128>>, tensor<4x!quant.uniform<u8:f32, 0.5:128>>) -> tensor<4xi1>
    return %c : tensor<4xi1>
  }
}
"""
        hlo_compare_u8_diff_scale = """module {
  func.func @main(%x: tensor<2x2xui8>, %y: tensor<2x2xui8>) -> tensor<2x2xi1> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>
    %qy = stablehlo.bitcast_convert %y : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32, 0.25:200>>
    %c = stablehlo.compare LT, %qx, %qy : (tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>, tensor<2x2x!quant.uniform<u8:f32, 0.25:200>>) -> tensor<2x2xi1>
    return %c : tensor<2x2xi1>
  }
}
"""
        hlo_compare_i8_diff_scale = """module {
  func.func @main(%x: tensor<4xi8>, %y: tensor<4xi8>) -> tensor<4xi1> {
    %qx = stablehlo.bitcast_convert %x : (tensor<4xi8>) -> tensor<4x!quant.uniform<i8:f32, 0.5:0>>
    %qy = stablehlo.bitcast_convert %y : (tensor<4xi8>) -> tensor<4x!quant.uniform<i8:f32, 0.25:4>>
    %c = stablehlo.compare LT, %qx, %qy : (tensor<4x!quant.uniform<i8:f32, 0.5:0>>, tensor<4x!quant.uniform<i8:f32, 0.25:4>>) -> tensor<4xi1>
    return %c : tensor<4xi1>
  }
}
"""
        hlo_q_dot_u8_per_axis = """module {
  func.func @main(%x: tensor<2x2xui8>, %w: tensor<2x2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>
    %qw = stablehlo.bitcast_convert %w : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 0.25:0}>>
    %qd = stablehlo.dot_general %qx, %qw, contracting_dims = [1] x [0] : (tensor<2x2x!quant.uniform<u8:f32, 0.5:128>>, tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 0.25:0}>>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:100, 0.25:150}>>
    %z = stablehlo.bitcast_convert %qd : (tensor<2x2x!quant.uniform<u8:f32:1, {0.5:100, 0.25:150}>>) -> tensor<2x2xui8>
    return %z : tensor<2x2xui8>
  }
}
"""
        hlo_q_dot_i8_per_axis = """module {
  func.func @main(%x: tensor<2x2xi8>, %w: tensor<2x2xi8>) -> tensor<2x2xi8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:f32, 0.5:2>>
    %qw = stablehlo.bitcast_convert %w : (tensor<2x2xi8>) -> tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:0}>>
    %qd = stablehlo.dot_general %qx, %qw, contracting_dims = [1] x [0] : (tensor<2x2x!quant.uniform<i8:f32, 0.5:2>>, tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:0}>>) -> tensor<2x2x!quant.uniform<i8:f32:1, {0.5:1, 0.25:-2}>>
    %z = stablehlo.bitcast_convert %qd : (tensor<2x2x!quant.uniform<i8:f32:1, {0.5:1, 0.25:-2}>>) -> tensor<2x2xi8>
    return %z : tensor<2x2xi8>
  }
}
"""
        hlo_q_conv_u8_per_axis = """module {
  func.func @main(%x: tensor<1x1x2x2xui8>, %w: tensor<2x1x2x2xui8>) -> tensor<1x2x1x1xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<1x1x2x2xui8>) -> tensor<1x1x2x2x!quant.uniform<u8:f32, 0.5:128>>
    %qw = stablehlo.bitcast_convert %w : (tensor<2x1x2x2xui8>) -> tensor<2x1x2x2x!quant.uniform<u8:f32:0, {0.5:0, 0.25:0}>>
    %qc = stablehlo.convolution(%qx, %qw) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {} {feature_group_count = 1 : i64, batch_group_count = 1 : i64} : (tensor<1x1x2x2x!quant.uniform<u8:f32, 0.5:128>>, tensor<2x1x2x2x!quant.uniform<u8:f32:0, {0.5:0, 0.25:0}>>) -> tensor<1x2x1x1x!quant.uniform<u8:f32:1, {0.25:120, 0.5:140}>>
    %z = stablehlo.bitcast_convert %qc : (tensor<1x2x1x1x!quant.uniform<u8:f32:1, {0.25:120, 0.5:140}>>) -> tensor<1x2x1x1xui8>
    return %z : tensor<1x2x1x1xui8>
  }
}
"""
        hlo_q_transpose_u8_per_axis_swap = """module {
  func.func @main(%x: tensor<2x3xui8>) -> tensor<3x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x3xui8>) -> tensor<2x3x!quant.uniform<u8:f32:1, {0.5:10, 0.25:20, 0.125:30}>>
    %qt = stablehlo.transpose %qx, dims = [1, 0] : (tensor<2x3x!quant.uniform<u8:f32:1, {0.5:10, 0.25:20, 0.125:30}>>) -> tensor<3x2x!quant.uniform<u8:f32:0, {0.5:10, 0.25:20, 0.125:30}>>
    %z = stablehlo.bitcast_convert %qt : (tensor<3x2x!quant.uniform<u8:f32:0, {0.5:10, 0.25:20, 0.125:30}>>) -> tensor<3x2xui8>
    return %z : tensor<3x2xui8>
  }
}
"""
        hlo_q_transpose_i8_per_axis_deq = """module {
  func.func @main(%x: tensor<2x3xi8>) -> tensor<3x2xf32> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x3xi8>) -> tensor<2x3x!quant.uniform<i8:f32:1, {0.5:2, 0.25:-4, 0.125:8}>>
    %qt = stablehlo.transpose %qx, dims = [1, 0] : (tensor<2x3x!quant.uniform<i8:f32:1, {0.5:2, 0.25:-4, 0.125:8}>>) -> tensor<3x2x!quant.uniform<i8:f32:0, {0.5:2, 0.25:-4, 0.125:8}>>
    %y = stablehlo.uniform_dequantize %qt : (tensor<3x2x!quant.uniform<i8:f32:0, {0.5:2, 0.25:-4, 0.125:8}>>) -> tensor<3x2xf32>
    return %y : tensor<3x2xf32>
  }
}
"""
        hlo_q_reshape_per_axis_preserve_bits = """module {
  func.func @main(%x: tensor<1x2xui8>) -> tensor<2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<1x2xui8>) -> tensor<1x2x!quant.uniform<u8:f32:1, {1.0e+38:0, 0.5:0}>>
    %qr = stablehlo.reshape %qx : (tensor<1x2x!quant.uniform<u8:f32:1, {1.0e+38:0, 0.5:0}>>) -> tensor<2x!quant.uniform<u8:f32:0, {1.0e+38:0, 0.5:0}>>
    %z = stablehlo.bitcast_convert %qr : (tensor<2x!quant.uniform<u8:f32:0, {1.0e+38:0, 0.5:0}>>) -> tensor<2xui8>
    return %z : tensor<2xui8>
  }
}
"""
        hlo_q_bcast_per_axis_preserve_bits = """module {
  func.func @main(%x: tensor<2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2xui8>) -> tensor<2x!quant.uniform<u8:f32:0, {1.0e+38:0, 0.5:0}>>
    %qb = stablehlo.broadcast_in_dim %qx, dims = [1] : (tensor<2x!quant.uniform<u8:f32:0, {1.0e+38:0, 0.5:0}>>) -> tensor<2x2x!quant.uniform<u8:f32:1, {1.0e+38:0, 0.5:0}>>
    %z = stablehlo.bitcast_convert %qb : (tensor<2x2x!quant.uniform<u8:f32:1, {1.0e+38:0, 0.5:0}>>) -> tensor<2x2xui8>
    return %z : tensor<2x2xui8>
  }
}
"""
        hlo_q_dot_k0_per_axis_e2e = """module {
  func.func @main(%x: tensor<2x2xui8>, %w: tensor<2x2xui8>) -> tensor<2x2xui8> {
    %sx = stablehlo.slice %x [0:2, 0:0] : (tensor<2x2xui8>) -> tensor<2x0xui8>
    %sw = stablehlo.slice %w [0:0, 0:2] : (tensor<2x2xui8>) -> tensor<0x2xui8>
    %qx = stablehlo.bitcast_convert %sx : (tensor<2x0xui8>) -> tensor<2x0x!quant.uniform<u8:f32, 0.5:128>>
    %qw = stablehlo.bitcast_convert %sw : (tensor<0x2xui8>) -> tensor<0x2x!quant.uniform<u8:f32:1, {0.5:0, 0.25:0}>>
    %qd = stablehlo.dot_general %qx, %qw, contracting_dims = [1] x [0] : (tensor<2x0x!quant.uniform<u8:f32, 0.5:128>>, tensor<0x2x!quant.uniform<u8:f32:1, {0.5:0, 0.25:0}>>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:100, 0.25:150}>>
    %z = stablehlo.bitcast_convert %qd : (tensor<2x2x!quant.uniform<u8:f32:1, {0.5:100, 0.25:150}>>) -> tensor<2x2xui8>
    return %z : tensor<2x2xui8>
  }
}
"""
        hlo_q_conv_cin0_per_axis_e2e = """module {
  func.func @main(%x: tensor<1x1x2x2xui8>, %w: tensor<2x1x1x1xui8>) -> tensor<1x2x2x2xui8> {
    %sx = stablehlo.slice %x [0:1, 0:0, 0:2, 0:2] : (tensor<1x1x2x2xui8>) -> tensor<1x0x2x2xui8>
    %sw = stablehlo.slice %w [0:2, 0:0, 0:1, 0:1] : (tensor<2x1x1x1xui8>) -> tensor<2x0x1x1xui8>
    %qx = stablehlo.bitcast_convert %sx : (tensor<1x0x2x2xui8>) -> tensor<1x0x2x2x!quant.uniform<u8:f32, 0.5:128>>
    %qw = stablehlo.bitcast_convert %sw : (tensor<2x0x1x1xui8>) -> tensor<2x0x1x1x!quant.uniform<u8:f32:0, {0.5:0, 0.25:0}>>
    %qc = stablehlo.convolution(%qx, %qw) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {} {feature_group_count = 1 : i64, batch_group_count = 1 : i64} : (tensor<1x0x2x2x!quant.uniform<u8:f32, 0.5:128>>, tensor<2x0x1x1x!quant.uniform<u8:f32:0, {0.5:0, 0.25:0}>>) -> tensor<1x2x2x2x!quant.uniform<u8:f32:1, {0.25:120, 0.5:140}>>
    %z = stablehlo.bitcast_convert %qc : (tensor<1x2x2x2x!quant.uniform<u8:f32:1, {0.25:120, 0.5:140}>>) -> tensor<1x2x2x2xui8>
    return %z : tensor<1x2x2x2xui8>
  }
}
"""
        hlo_dot_f32_e2e = """module {
  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = stablehlo.dot %a, %b : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    return %0 : tensor<2x2xf32>
  }
}
"""
        for label, mlir_src, feeds_seq, expected_arr in [
            (
                "shlo_q_add_u8_per_axis",
                hlo_q_add_u8_per_axis,
                [
                    np.array([[130, 204], [126, 240]], dtype=np.uint8),
                    np.array([[132, 208], [120, 240]], dtype=np.uint8),
                ],
                np.array([[134, 212], [118, 255]], dtype=np.uint8),
            ),
            (
                "shlo_q_add_i8_per_axis",
                hlo_q_add_i8_per_axis,
                [
                    np.array([[4, 0], [-6, -20]], dtype=np.int8),
                    np.array([[8, 4], [-10, -120]], dtype=np.int8),
                ],
                np.array([[10, 8], [-18, -128]], dtype=np.int8),
            ),
            (
                "shlo_q_add_u32_per_axis",
                hlo_q_add_u32_per_axis,
                [
                    np.array([[12, 3000000004], [8, 2999999996]], dtype=np.uint32),
                    np.array([[14, 3000000008], [6, 2999999992]], dtype=np.uint32),
                ],
                np.array([[16, 3000000000], [4, 3000000000]], dtype=np.uint32),
            ),
            (
                "shlo_q_add_u32_f64_per_axis",
                hlo_q_add_u32_f64_per_axis,
                [
                    np.array([[12, 3000000004], [8, 2999999996]], dtype=np.uint32),
                    np.array([[14, 3000000008], [6, 2999999992]], dtype=np.uint32),
                ],
                np.array([[16, 3000000012], [4, 2999999988]], dtype=np.uint32),
            ),
            (
                "shlo_q_abs_u8",
                hlo_q_abs_u8,
                [np.array([120, 128, 132, 0], dtype=np.uint8)],
                np.array([136, 128, 132, 255], dtype=np.uint8),
            ),
            (
                "shlo_q_select_u8",
                hlo_q_select_u8,
                [
                    np.array([[True, False], [False, True]], dtype=np.bool_),
                    np.array([[10, 200], [130, 254]], dtype=np.uint8),
                    np.array([[140, 129], [250, 5]], dtype=np.uint8),
                ],
                np.array([[10, 129], [250, 254]], dtype=np.uint8),
            ),
            (
                "shlo_compare_u8",
                hlo_compare_u8,
                [
                    np.array([10, 200, 128, 129], dtype=np.uint8),
                    np.array([200, 10, 128, 255], dtype=np.uint8),
                ],
                np.array([True, False, False, True], dtype=np.bool_),
            ),
            (
                "shlo_compare_u8_diff_scale",
                hlo_compare_u8_diff_scale,
                [
                    np.array([[124, 130], [128, 150]], dtype=np.uint8),
                    np.array([[196, 202], [200, 255]], dtype=np.uint8),
                ],
                np.array([[True, False], [False, True]], dtype=np.bool_),
            ),
            (
                "shlo_compare_i8_diff_scale",
                hlo_compare_i8_diff_scale,
                [
                    np.array([-10, 0, 4, 3], dtype=np.int8),
                    np.array([-12, 2, 12, 9], dtype=np.int8),
                ],
                np.array([True, False, False, False], dtype=np.bool_),
            ),
            (
                "shlo_q_dot_u8_per_axis",
                hlo_q_dot_u8_per_axis,
                [
                    np.array([[130, 132], [126, 130]], dtype=np.uint8),
                    np.array([[2, 4], [4, 0]], dtype=np.uint8),
                ],
                np.array([[110, 154], [102, 146]], dtype=np.uint8),
            ),
            (
                "shlo_q_dot_i8_per_axis",
                hlo_q_dot_i8_per_axis,
                [
                    np.array([[4, 6], [0, 4]], dtype=np.int8),
                    np.array([[2, 4], [4, -4]], dtype=np.int8),
                ],
                np.array([[11, -6], [3, -10]], dtype=np.int8),
            ),
            (
                "shlo_q_conv_u8_per_axis",
                hlo_q_conv_u8_per_axis,
                [
                    np.array([[[[130, 132], [126, 134]]]], dtype=np.uint8),
                    np.array([[[[2, 2], [0, 4]]], [[[4, 4], [4, 0]]]], dtype=np.uint8),
                ],
                np.array([[[[156]], [[144]]]], dtype=np.uint8),
            ),
            (
                "shlo_q_transpose_u8_per_axis_swap",
                hlo_q_transpose_u8_per_axis_swap,
                [np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)],
                np.array([[10, 40], [20, 50], [30, 60]], dtype=np.uint8),
            ),
            (
                "shlo_q_transpose_i8_per_axis_deq",
                hlo_q_transpose_i8_per_axis_deq,
                [np.array([[4, 0, 16], [0, -8, 0]], dtype=np.int8)],
                np.array([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]], dtype=np.float32),
            ),
            (
                "shlo_q_reshape_per_axis_preserve_bits",
                hlo_q_reshape_per_axis_preserve_bits,
                [np.array([[10, 20]], dtype=np.uint8)],
                np.array([10, 20], dtype=np.uint8),
            ),
            (
                "shlo_q_bcast_per_axis_preserve_bits",
                hlo_q_bcast_per_axis_preserve_bits,
                [np.array([10, 20], dtype=np.uint8)],
                np.array([[10, 20], [10, 20]], dtype=np.uint8),
            ),
            (
                "shlo_q_dot_k0_per_axis_e2e",
                hlo_q_dot_k0_per_axis_e2e,
                [np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8)],
                np.array([[100, 150], [100, 150]], dtype=np.uint8),
            ),
            (
                "shlo_q_conv_cin0_per_axis_e2e",
                hlo_q_conv_cin0_per_axis_e2e,
                [np.zeros((1, 1, 2, 2), dtype=np.uint8), np.zeros((2, 1, 1, 1), dtype=np.uint8)],
                np.broadcast_to(np.array([120, 140], dtype=np.uint8).reshape(1, 2, 1, 1), (1, 2, 2, 2)).copy(),
            ),
            (
                "shlo_dot_f32_e2e",
                hlo_dot_f32_e2e,
                [
                    np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                    np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
                ],
                np.array([[19.0, 22.0], [43.0, 50.0]], dtype=np.float32),
            ),
        ]:
            tasks.append((label, _worker_verify_stablehlo, (mlir_src, feeds_seq, expected_arr)))

        # 8b. Non-finite & clamped signed StableHLO uniform_quantize parity (f64/f32 -> i8/i32).
        hlo_q_f64_i8_pos = """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i8<10:100>:f64, 0.5:20>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8<10:100>:f64, 0.5:20>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
"""
        hlo_q_f64_i8_neg = """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i8<-100:-10>:f64, 0.5:-20>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8<-100:-10>:f64, 0.5:-20>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
"""
        hlo_q_f64_i32 = """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i32:f64, 0.5:10>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i32:f64, 0.5:10>>) -> tensor<4xi32>
    return %y : tensor<4xi32>
  }
}
"""
        hlo_q_f32_i8_pos = """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8<10:100>:f32, 0.5:20>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8<10:100>:f32, 0.5:20>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
"""
        for label, mlir_src, x_arr, expected_arr in [
            (
                "shlo_q_f64_i8_pos_nans",
                hlo_q_f64_i8_pos,
                np.array(
                    [0x7ff8000000000000, 0x7fffffffffffffff, 0xffffffffffffffff, 0x7ff0000000000001],
                    dtype=np.uint64,
                ).view(np.float64),
                np.array([10, 10, 10, 10], dtype=np.int8),
            ),
            (
                "shlo_q_f64_i8_neg_nonfinite",
                hlo_q_f64_i8_neg,
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float64),
                np.array([-10, -10, -10, -100], dtype=np.int8),
            ),
            (
                "shlo_q_f64_i32_nonfinite",
                hlo_q_f64_i32,
                np.concatenate([
                    np.array([0x7ff8000000000000, 0x7fffffffffffffff], dtype=np.uint64).view(np.float64),
                    np.array([np.inf, -np.inf], dtype=np.float64),
                ]),
                np.array([0, 0, 2147483647, -2147483648], dtype=np.int32),
            ),
            (
                "shlo_q_f32_i8_pos_nonfinite",
                hlo_q_f32_i8_pos,
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float32),
                np.array([10, 10, 100, 10], dtype=np.int8),
            ),
            # Quantized NaN/Inf regressions: (d) NaN/Inf quantized to non-zero ranges [10,20] / [-20,-10],
            # (c) i32/u32 boundary saturation, and (b) valid differing-qDim per-axis reshape.
            (
                "shlo_q_f64_i8_pos_10_20_nans",
                """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i8<10:20>:f64, 0.5:10>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8<10:20>:f64, 0.5:10>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float64),
                np.array([10, 10, 20, 10], dtype=np.int8),
            ),
            (
                "shlo_q_f64_i8_neg_20_10_nans",
                """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i8<-20:-10>:f64, 0.5:-20>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8<-20:-10>:f64, 0.5:-20>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float64),
                np.array([-10, -10, -10, -20], dtype=np.int8),
            ),
            (
                "shlo_q_f32_i8_pos_10_20_nans",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8<10:20>:f32, 0.5:10>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8<10:20>:f32, 0.5:10>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float32),
                np.array([10, 10, 20, 10], dtype=np.int8),
            ),
            (
                "shlo_q_f32_i8_neg_20_10_nans",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8<-20:-10>:f32, 0.5:-20>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8<-20:-10>:f32, 0.5:-20>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float32),
                np.array([-10, -10, -10, -20], dtype=np.int8),
            ),
            (
                "shlo_q_f64_i32_pos_10_20_nans",
                """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i32<10:20>:f64, 0.5:10>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i32<10:20>:f64, 0.5:10>>) -> tensor<4xi32>
    return %y : tensor<4xi32>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float64),
                np.array([10, 10, 20, 10], dtype=np.int32),
            ),
            (
                "shlo_q_f64_i32_neg_20_10_nans",
                """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i32<-20:-10>:f64, 0.5:-20>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i32<-20:-10>:f64, 0.5:-20>>) -> tensor<4xi32>
    return %y : tensor<4xi32>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float64),
                np.array([-10, -10, -10, -20], dtype=np.int32),
            ),
            (
                "shlo_q_f32_i32_pos_10_20_nans",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i32<10:20>:f32, 0.5:10>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i32<10:20>:f32, 0.5:10>>) -> tensor<4xi32>
    return %y : tensor<4xi32>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float32),
                np.array([10, 10, 20, 10], dtype=np.int32),
            ),
            (
                "shlo_q_f32_i32_neg_20_10_nans",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i32<-20:-10>:f32, 0.5:-20>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i32<-20:-10>:f32, 0.5:-20>>) -> tensor<4xi32>
    return %y : tensor<4xi32>
  }
}
""",
                np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float32),
                np.array([-10, -10, -10, -20], dtype=np.int32),
            ),
            (
                "shlo_q_f64_i32_extremes",
                """module {
  func.func @main(%x: tensor<8xf64>) -> tensor<8xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<8xf64>) -> tensor<8x!quant.uniform<i32:f64, 1.0:0>>
    %y = stablehlo.bitcast_convert %q : (tensor<8x!quant.uniform<i32:f64, 1.0:0>>) -> tensor<8xi32>
    return %y : tensor<8xi32>
  }
}
""",
                np.array([1e20, -1e20, 2147483647.5, -2147483648.5, 4294967295.5, np.nan, np.inf, -np.inf], dtype=np.float64),
                np.array([2147483647, -2147483648, 2147483647, -2147483648, 2147483647, 0, 2147483647, -2147483648], dtype=np.int32),
            ),
            (
                "shlo_q_f64_u32_extremes",
                """module {
  func.func @main(%x: tensor<8xf64>) -> tensor<8xui32> {
    %q = stablehlo.uniform_quantize %x : (tensor<8xf64>) -> tensor<8x!quant.uniform<u32:f64, 1.0:0>>
    %y = stablehlo.bitcast_convert %q : (tensor<8x!quant.uniform<u32:f64, 1.0:0>>) -> tensor<8xui32>
    return %y : tensor<8xui32>
  }
}
""",
                np.array([1e20, -1e20, 2147483647.5, -2147483648.5, 4294967295.5, np.nan, np.inf, -np.inf], dtype=np.float64),
                np.array([4294967295, 0, 2147483648, 0, 4294967295, 0, 4294967295, 0], dtype=np.uint32),
            ),
            (
                "shlo_q_per_axis_f64_i8_pos_10_20_nan",
                """module {
  func.func @main(%x: tensor<2x2xf64>) -> tensor<2x2xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<2x2xf64>) -> tensor<2x2x!quant.uniform<i8<10:20>:f64:1, {0.5:12, 1.0:15}>>
    %y = stablehlo.bitcast_convert %q : (tensor<2x2x!quant.uniform<i8<10:20>:f64:1, {0.5:12, 1.0:15}>>) -> tensor<2x2xi8>
    return %y : tensor<2x2xi8>
  }
}
""",
                np.array([[np.nan, -np.nan], [np.inf, -np.inf]], dtype=np.float64),
                np.array([[10, 10], [20, 10]], dtype=np.int8),
            ),
            (
                "shlo_q_per_axis_f32_i32_neg_20_10_nan",
                """module {
  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<2x2xf32>) -> tensor<2x2x!quant.uniform<i32<-20:-10>:f32:1, {0.5:-12, 1.0:-15}>>
    %y = stablehlo.bitcast_convert %q : (tensor<2x2x!quant.uniform<i32<-20:-10>:f32:1, {0.5:-12, 1.0:-15}>>) -> tensor<2x2xi32>
    return %y : tensor<2x2xi32>
  }
}
""",
                np.array([[np.nan, -np.nan], [np.inf, -np.inf]], dtype=np.float32),
                np.array([[-10, -10], [-10, -20]], dtype=np.int32),
            ),
            (
                "shlo_q_reshape_per_axis_1x2x1_to_2x1",
                """module {
  func.func @main(%x: tensor<1x2x1xui8>) -> tensor<2x1xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<1x2x1xui8>) -> tensor<1x2x1x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>
    %qr = stablehlo.reshape %qx : (tensor<1x2x1x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>) -> tensor<2x1x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>
    %y = stablehlo.bitcast_convert %qr : (tensor<2x1x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>) -> tensor<2x1xui8>
    return %y : tensor<2x1xui8>
  }
}
""",
                np.array([[[10], [20]]], dtype=np.uint8),
                np.array([[10], [20]], dtype=np.uint8),
            ),
            (
                "shlo_q_i8_f32_ties_even",
                """module {
  func.func @main(%x: tensor<6xf32>) -> tensor<6xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<6xf32>) -> tensor<6x!quant.uniform<i8:f32, 0.5:0>>
    %y = stablehlo.bitcast_convert %q : (tensor<6x!quant.uniform<i8:f32, 0.5:0>>) -> tensor<6xi8>
    return %y : tensor<6xi8>
  }
}
""",
                np.array([0.25, -0.25, 0.75, -0.75, 1.25, -1.25], dtype=np.float32),
                np.array([0, 0, 2, -2, 2, -2], dtype=np.int8),
            ),
            (
                "shlo_q_i32_f32_ties_even",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i32:f32, 0.5:0>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i32:f32, 0.5:0>>) -> tensor<4xi32>
    return %y : tensor<4xi32>
  }
}
""",
                np.array([0.25, -0.25, 0.75, 1.25], dtype=np.float32),
                np.array([0, 0, 2, 2], dtype=np.int32),
            ),
            (
                "shlo_q_i32_f32_nondyadic",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i32:f32, 0.3:3>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i32:f32, 0.3:3>>) -> tensor<4xi32>
    return %y : tensor<4xi32>
  }
}
""",
                np.array([-620474.875, -1267446.5, -1225055.875, 762259.6875], dtype=np.float32),
                np.array([-2068246, -4224818, -4083516, 2540868], dtype=np.int32),
            ),
            (
                "shlo_q_i32_f32_large_nondyadic",
                """module {
  func.func @main(%x: tensor<12xf32>) -> tensor<12xi32> {
    %q = stablehlo.uniform_quantize %x : (tensor<12xf32>) -> tensor<12x!quant.uniform<i32:f32, 0.3:3>>
    %y = stablehlo.bitcast_convert %q : (tensor<12x!quant.uniform<i32:f32, 0.3:3>>) -> tensor<12xi32>
    return %y : tensor<12xi32>
  }
}
""",
                np.array(
                    [1e8, -1e8, 3.3e8, 16777217, 0.15, -0.45, 1e9, -7e9, 0.45, 2.5e7, -33554435, 0],
                    dtype=np.float32,
                ),
                np.array(
                    [333333312, -333333312, 1100000000, 55924056, 4, 2, 2147483647, -2147483648, 4, 83333328, -111848112, 3],
                    dtype=np.int32,
                ),
            ),
            (
                "shlo_requant_i32_f32_nondyadic",
                """module {
  func.func @main(%x: tensor<6xi32>) -> tensor<6xi32> {
    %q0 = stablehlo.bitcast_convert %x : (tensor<6xi32>) -> tensor<6x!quant.uniform<i32:f32, 0.3:3>>
    %q = stablehlo.uniform_quantize %q0 : (tensor<6x!quant.uniform<i32:f32, 0.3:3>>) -> tensor<6x!quant.uniform<i32:f32, 0.7:-5>>
    %y = stablehlo.bitcast_convert %q : (tensor<6x!quant.uniform<i32:f32, 0.7:-5>>) -> tensor<6xi32>
    return %y : tensor<6xi32>
  }
}
""",
                np.array([100000000, -100000000, 16777217, 7, -3, 0], dtype=np.int32),
                np.array([42857136, -42857152, 7190229, -3, -8, -6], dtype=np.int32),
            ),
            (
                "shlo_requant_i8_f32_to_i32_f32",
                """module {
  func.func @main(%x: tensor<6xi8>) -> tensor<6xi32> {
    %q0 = stablehlo.bitcast_convert %x : (tensor<6xi8>) -> tensor<6x!quant.uniform<i8:f32, 0.1:3>>
    %q = stablehlo.uniform_quantize %q0 : (tensor<6x!quant.uniform<i8:f32, 0.1:3>>) -> tensor<6x!quant.uniform<i32:f32, 0.3:-2>>
    %y = stablehlo.bitcast_convert %q : (tensor<6x!quant.uniform<i32:f32, 0.3:-2>>) -> tensor<6xi32>
    return %y : tensor<6xi32>
  }
}
""",
                np.array([10, -10, 127, -128, 3, 0], dtype=np.int8),
                np.array([0, -6, 39, -46, -2, -3], dtype=np.int32),
            ),
            (
                "shlo_q_i8_f32_axis_ties_even",
                """module {
  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<2x2xf32>) -> tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:1}>>
    %y = stablehlo.bitcast_convert %q : (tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:1}>>) -> tensor<2x2xi8>
    return %y : tensor<2x2xi8>
  }
}
""",
                np.array([[0.25, 0.125], [-0.75, -0.375]], dtype=np.float32),
                np.array([[0, 2], [-2, 0]], dtype=np.int8),
            ),
            (
                "shlo_q_i8_f64_ties_even",
                """module {
  func.func @main(%x: tensor<6xf64>) -> tensor<6xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<6xf64>) -> tensor<6x!quant.uniform<i8:f64, 0.5:0>>
    %y = stablehlo.bitcast_convert %q : (tensor<6x!quant.uniform<i8:f64, 0.5:0>>) -> tensor<6xi8>
    return %y : tensor<6xi8>
  }
}
""",
                np.array([0.25, -0.25, 0.75, -0.75, 1.25, -1.25], dtype=np.float64),
                np.array([0, 0, 2, -2, 2, -2], dtype=np.int8),
            ),
            (
                "shlo_requant_i8_dyadic",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi8> {
    %q0 = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8:f32, 0.25:0>>
    %q = stablehlo.uniform_quantize %q0 : (tensor<4x!quant.uniform<i8:f32, 0.25:0>>) -> tensor<4x!quant.uniform<i8:f32, 0.5:1>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8:f32, 0.5:1>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
""",
                np.array([0.25, -0.25, 0.75, 1.25], dtype=np.float32),
                np.array([2, 0, 2, 4], dtype=np.int8),
            ),
            (
                "shlo_requant_i8_nondyadic",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi8> {
    %q0 = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8:f32, 0.1:3>>
    %q = stablehlo.uniform_quantize %q0 : (tensor<4x!quant.uniform<i8:f32, 0.1:3>>) -> tensor<4x!quant.uniform<i8:f32, 0.3:-2>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8:f32, 0.3:-2>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
""",
                np.array([0.15, -0.15, 1.25, -3.7], dtype=np.float32),
                np.array([-2, -2, 2, -14], dtype=np.int8),
            ),
        ]:
            tasks.append((label, _worker_verify_stablehlo, (mlir_src, [x_arr], expected_arr)))

        # Opset-21 QuantizeLinear with int32 input & int32 y_scale (exact ONNX == IR-0 == IR-1 == mini == ref).
        m_q21_i32 = h.make_model(
            h.make_graph(
                [h.make_node("QuantizeLinear", ["x", "s", "z"], ["y"])],
                "q21_i32_scale_i32",
                [
                    h.make_tensor_value_info("x", T.INT32, [10]),
                    h.make_tensor_value_info("s", T.INT32, []),
                    h.make_tensor_value_info("z", T.INT8, []),
                ],
                [h.make_tensor_value_info("y", T.INT8, [10])],
            ),
            opset_imports=[h.make_opsetid("", 21)],
            ir_version=10,
        )
        tasks.append((
            "q21_i32_scale_i32",
            _worker_verify_cross_level,
            (
                m_q21_i32.SerializeToString(deterministic=True),
                {
                    "x": np.array([1, 3, 5, -1, -3, -5, 2147483647, -2147483648, 255, -257], dtype=np.int32),
                    "s": np.array(2, dtype=np.int32),
                    "z": np.array(3, dtype=np.int8),
                },
            ),
        ))

        self._run_parallel(tasks)

        # Direct top-level zero-extent StableHLO IR-0 == IR-1 checks (rejected at runtime deployment admission).
        hlo_q_dot_k0_top = """module {
  func.func @main(%a: tensor<2x0xui8>, %b: tensor<0x2xui8>) -> tensor<2x2xui8> {
    %qa = stablehlo.bitcast_convert %a : (tensor<2x0xui8>) -> tensor<2x0x!quant.uniform<u8:f32, 0.5:128>>
    %qb = stablehlo.bitcast_convert %b : (tensor<0x2xui8>) -> tensor<0x2x!quant.uniform<u8:f32, 0.25:0>>
    %q0 = stablehlo.dot_general %qa, %qb, contracting_dims = [1] x [0] : (tensor<2x0x!quant.uniform<u8:f32, 0.5:128>>, tensor<0x2x!quant.uniform<u8:f32, 0.25:0>>) -> tensor<2x2x!quant.uniform<u8:f32, 0.5:100>>
    %z = stablehlo.bitcast_convert %q0 : (tensor<2x2x!quant.uniform<u8:f32, 0.5:100>>) -> tensor<2x2xui8>
    return %z : tensor<2x2xui8>
  }
}
"""
        hlo_f16_dot_k0_top = """module {
  func.func @main(%a: tensor<2x0xf16>, %b: tensor<0x2xf16>) -> tensor<2x2xf16> {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x0xf16>, tensor<0x2xf16>) -> tensor<2x2xf16>
    return %0 : tensor<2x2xf16>
  }
}
"""
        hlo_q_conv_cin0_top = """module {
  func.func @main(%a: tensor<1x0x2x2xui8>, %b: tensor<2x0x1x1xui8>) -> tensor<1x2x2x2xui8> {
    %qa = stablehlo.bitcast_convert %a : (tensor<1x0x2x2xui8>) -> tensor<1x0x2x2x!quant.uniform<u8:f32, 0.5:128>>
    %qb = stablehlo.bitcast_convert %b : (tensor<2x0x1x1xui8>) -> tensor<2x0x1x1x!quant.uniform<u8:f32, 0.25:0>>
    %q0 = stablehlo.convolution(%qa, %qb) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {} {feature_group_count = 1 : i64, batch_group_count = 1 : i64} : (tensor<1x0x2x2x!quant.uniform<u8:f32, 0.5:128>>, tensor<2x0x1x1x!quant.uniform<u8:f32, 0.25:0>>) -> tensor<1x2x2x2x!quant.uniform<u8:f32, 0.5:100>>
    %z = stablehlo.bitcast_convert %q0 : (tensor<1x2x2x2x!quant.uniform<u8:f32, 0.5:100>>) -> tensor<1x2x2x2xui8>
    return %z : tensor<1x2x2x2xui8>
  }
}
"""
        for label, mlir_src, feeds_seq, expected_arr in [
            (
                "shlo_q_dot_k0_u8_top",
                hlo_q_dot_k0_top,
                [np.zeros((2, 0), dtype=np.uint8), np.zeros((0, 2), dtype=np.uint8)],
                np.full((2, 2), 100, dtype=np.uint8),
            ),
            (
                "shlo_f16_dot_k0_top",
                hlo_f16_dot_k0_top,
                [np.zeros((2, 0), dtype=np.float16), np.zeros((0, 2), dtype=np.float16)],
                np.zeros((2, 2), dtype=np.float16),
            ),
            (
                "shlo_q_conv_cin0_u8_top",
                hlo_q_conv_cin0_top,
                [np.zeros((1, 0, 2, 2), dtype=np.uint8), np.zeros((2, 0, 1, 1), dtype=np.uint8)],
                np.full((1, 2, 2, 2), 100, dtype=np.uint8),
            ),
        ]:
            ir0_outs, ir1_outs = _eval_stablehlo_ir0_ir1(mlir_src, feeds_seq)
            self.assertEqual(len(ir0_outs), 1, label)
            self.assertEqual(len(ir1_outs), 1, label)
            arr0 = np.frombuffer(bytes.fromhex(ir0_outs[0]["bytes"]), dtype=expected_arr.dtype).reshape(expected_arr.shape)
            arr1 = np.frombuffer(bytes.fromhex(ir1_outs[0]["bytes"]), dtype=expected_arr.dtype).reshape(expected_arr.shape)
            _assert_bit_exact_or_nan(arr0, expected_arr, f"{label}/IR-0")
            _assert_bit_exact_or_nan(arr1, expected_arr, f"{label}/IR-1")

        # Verify MLIR/StableHLO verifier rejects illegal expressed-type mismatches,
        # illegal per-axis slice/reverse/reshape/broadcast qDim mismatches, and i64 storage.
        driver = _tool_bin("TSPC_IMPORT", "build/bin/tspc-import")
        for label, bad_mlir, expected_substr in [
            (
                "reject_q_f32_to_i8_f64",
                """module {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xi8> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8:f64, 0.3:0>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i8:f64, 0.3:0>>) -> tensor<4xi8>
    return %y : tensor<4xi8>
  }
}
""",
                "Expressed type of result expected to be 'f32', but got 'f64'",
            ),
            (
                "reject_q_slice_per_axis",
                """module {
  func.func @main(%x: tensor<2x2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>
    %qs = stablehlo.slice %qx [0:2, 0:2] : (tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>
    %y = stablehlo.bitcast_convert %qs : (tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>) -> tensor<2x2xui8>
    return %y : tensor<2x2xui8>
  }
}
""",
                "per-tensor integer quantized values",
            ),
            (
                "reject_q_reverse_per_axis",
                """module {
  func.func @main(%x: tensor<2x2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>
    %qr = stablehlo.reverse %qx, dims = [0] : (tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>
    %y = stablehlo.bitcast_convert %qr : (tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>) -> tensor<2x2xui8>
    return %y : tensor<2x2xui8>
  }
}
""",
                "per-tensor integer quantized values",
            ),
            (
                "reject_q_reshape_qdim_mismatch",
                """module {
  func.func @main(%x: tensor<2x2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2x2xui8>) -> tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>
    %qr = stablehlo.reshape %qx : (tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>) -> tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>
    %y = stablehlo.bitcast_convert %qr : (tensor<2x2x!quant.uniform<u8:f32:1, {0.5:0, 1.0:0}>>) -> tensor<2x2xui8>
    return %y : tensor<2x2xui8>
  }
}
""",
                "product of dimensions before quantization dimension must match",
            ),
            (
                "reject_q_bcast_qdim_mismatch",
                """module {
  func.func @main(%x: tensor<2xui8>) -> tensor<2x2xui8> {
    %qx = stablehlo.bitcast_convert %x : (tensor<2xui8>) -> tensor<2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>
    %qb = stablehlo.broadcast_in_dim %qx, dims = [1] : (tensor<2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>) -> tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>
    %y = stablehlo.bitcast_convert %qb : (tensor<2x2x!quant.uniform<u8:f32:0, {0.5:0, 1.0:0}>>) -> tensor<2x2xui8>
    return %y : tensor<2x2xui8>
  }
}
""",
                "result quantization_dimension 0 not same as broadcast_dimensions[0] = 1",
            ),
            (
                "reject_q_i64_storage",
                """module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xi64> {
    %q = stablehlo.uniform_quantize %x : (tensor<4xf64>) -> tensor<4x!quant.uniform<i64:f64, 1.0:0>>
    %y = stablehlo.bitcast_convert %q : (tensor<4x!quant.uniform<i64:f64, 1.0:0>>) -> tensor<4xi64>
    return %y : tensor<4xi64>
  }
}
""",
                "illegal storage type size: 64",
            ),
        ]:
            proc = subprocess.run([driver, "--format=stablehlo"], input=bad_mlir.encode("utf-8"), capture_output=True)
            self.assertNotEqual(proc.returncode, 0, label)
            self.assertNotIn(b"\x00", proc.stderr, label)
            err_txt = proc.stderr.decode("utf-8", errors="strict")
            self.assertIn(expected_substr, err_txt, f"{label}: {err_txt}")

    def test_04_min_max_relu_signed_zero_and_nan_parity(self) -> None:
        v = h.make_tensor_value_info
        tasks: list[tuple[str, object, tuple]] = []

        def enqueue(label: str, model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> None:
            tasks.append((label, _worker_verify_cross_level, (model.SerializeToString(deterministic=True), feeds)))

        for dt, tcode in [
            (np.float32, T.FLOAT),
            (ml_dtypes.bfloat16, T.BFLOAT16),
            (np.float16, T.FLOAT16),
            (np.float64, T.DOUBLE),
        ]:
            for opname in ("Min", "Max"):
                m = h.make_model(
                    h.make_graph(
                        [h.make_node(opname, ["x", "y"], ["m"]), h.make_node("Reciprocal", ["m"], ["r"])],
                        f"{opname}_{dt.__name__}",
                        [v("x", tcode, [4]), v("y", tcode, [4])],
                        [v("m", tcode, [4]), v("r", tcode, [4])],
                    ),
                    opset_imports=[h.make_opsetid("", 18)],
                )
                enqueue(
                    f"{opname}_{dt.__name__}",
                    m,
                    {
                        "x": np.array([-0.0, 0.0, np.nan, 1.0], dtype=dt),
                        "y": np.array([0.0, -0.0, 1.0, np.nan], dtype=dt),
                    },
                )

            m_relu = h.make_model(
                h.make_graph(
                    [h.make_node("Relu", ["x"], ["y"])],
                    f"Relu_{dt.__name__}",
                    [v("x", tcode, [5])],
                    [v("y", tcode, [5])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            relu_feeds = {"x": np.array([-0.0, 0.0, -1.5, 2.25, np.nan], dtype=dt)}
            relu_exp = {"y": np.array([0.0, 0.0, 0.0, 2.25, np.nan], dtype=dt)}
            tasks.append((
                f"Relu_{dt.__name__}_exact_sel",
                _worker_verify_exact_expected,
                (m_relu.SerializeToString(deterministic=True), relu_feeds, relu_exp, f"Relu_{dt.__name__}", True),
            ))
            # 3-input variadic Min/Max signed-zero symmetry across F16/BF16/F32/F64.
            for opname in ("Min", "Max"):
                m3 = h.make_model(
                    h.make_graph(
                        [h.make_node(opname, ["a", "b", "c"], ["m"]), h.make_node("Reciprocal", ["m"], ["r"])],
                        f"{opname}3_{dt.__name__}",
                        [v("a", tcode, [4]), v("b", tcode, [4]), v("c", tcode, [4])],
                        [v("m", tcode, [4]), v("r", tcode, [4])],
                    ),
                    opset_imports=[h.make_opsetid("", 18)],
                )
                enqueue(
                    f"{opname}3_{dt.__name__}",
                    m3,
                    {
                        "a": np.array([-0.0, 0.0, 0.0, -0.0], dtype=dt),
                        "b": np.array([0.0, -0.0, 0.0, -0.0], dtype=dt),
                        "c": np.array([0.0, 0.0, -0.0, -0.0], dtype=dt),
                    },
                )

            # Opset-18 Clip signed-zero ((+0,+0), (-0,-0), (-0,+0), (+0,-0)) -> Reciprocal + NaNs.
            clip_nodes = []
            clip_inputs = [v("x", tcode, [5])]
            clip_outputs = []
            clip_feeds: dict[str, np.ndarray] = {
                "x": np.array([0.0, -0.0, -1.5, 2.25, np.nan], dtype=dt)
            }
            for idx, (lo_val, hi_val) in enumerate([
                (0.0, 0.0),
                (-0.0, -0.0),
                (-0.0, 0.0),
                (0.0, -0.0),
            ]):
                lo_n = f"lo{idx}"
                hi_n = f"hi{idx}"
                c_n = f"c{idx}"
                r_n = f"r{idx}"
                clip_inputs.extend([v(lo_n, tcode, []), v(hi_n, tcode, [])])
                clip_nodes.extend([
                    h.make_node("Clip", ["x", lo_n, hi_n], [c_n]),
                    h.make_node("Reciprocal", [c_n], [r_n]),
                ])
                clip_outputs.extend([v(c_n, tcode, [5]), v(r_n, tcode, [5])])
                clip_feeds[lo_n] = np.asarray(lo_val, dtype=dt)
                clip_feeds[hi_n] = np.asarray(hi_val, dtype=dt)
            m_clip_sz = h.make_model(
                h.make_graph(clip_nodes, f"Clip18_sz_{dt.__name__}", clip_inputs, clip_outputs),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(f"Clip18_signed_zero_{dt.__name__}", m_clip_sz, clip_feeds)

            # Opset-18 Clip with NaN bounds and single-bound variants (min-only, max-only).
            m_clip_bounds = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Clip", ["x", "nan_lo", "pos_hi"], ["c_nlo"]),
                        h.make_node("Clip", ["x", "neg_lo", "nan_hi"], ["c_nhi"]),
                        h.make_node("Clip", ["x", "zero_lo"], ["c_minonly"]),
                        h.make_node("Reciprocal", ["c_minonly"], ["r_minonly"]),
                        h.make_node("Clip", ["x", "", "negzero_hi"], ["c_maxonly"]),
                        h.make_node("Reciprocal", ["c_maxonly"], ["r_maxonly"]),
                    ],
                    f"Clip18_bounds_{dt.__name__}",
                    [
                        v("x", tcode, [5]),
                        v("nan_lo", tcode, []),
                        v("pos_hi", tcode, []),
                        v("neg_lo", tcode, []),
                        v("nan_hi", tcode, []),
                        v("zero_lo", tcode, []),
                        v("negzero_hi", tcode, []),
                    ],
                    [
                        v("c_nlo", tcode, [5]),
                        v("c_nhi", tcode, [5]),
                        v("c_minonly", tcode, [5]),
                        v("r_minonly", tcode, [5]),
                        v("c_maxonly", tcode, [5]),
                        v("r_maxonly", tcode, [5]),
                    ],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(
                f"Clip18_bounds_{dt.__name__}",
                m_clip_bounds,
                {
                    "x": np.array([0.0, -0.0, -1.5, 2.25, np.nan], dtype=dt),
                    "nan_lo": np.asarray(np.nan, dtype=dt),
                    "pos_hi": np.asarray(1.0, dtype=dt),
                    "neg_lo": np.asarray(-1.0, dtype=dt),
                    "nan_hi": np.asarray(np.nan, dtype=dt),
                    "zero_lo": np.asarray(-0.0, dtype=dt),
                    "negzero_hi": np.asarray(-0.0, dtype=dt),
                },
            )

            # Non-scalar and broadcasted opset-18 Clip across all four float dtypes.
            m_clip_dyn = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Clip", ["x_vec", "lo_vec", "hi_vec"], ["c_vec"]),
                        h.make_node("Reciprocal", ["c_vec"], ["r_vec"]),
                        h.make_node("Clip", ["x_22", "lo_21", "hi_21"], ["c_22"]),
                        h.make_node("Reciprocal", ["c_22"], ["r_22"]),
                        h.make_node("Clip", ["x_21a", "lo_s", "hi_21a"], ["c_21a"]),
                        h.make_node("Reciprocal", ["c_21a"], ["r_21a"]),
                        h.make_node("Clip", ["x_21b", "lo_21b", "hi_s"], ["c_21b"]),
                        h.make_node("Reciprocal", ["c_21b"], ["r_21b"]),
                    ],
                    f"Clip18_dyn_{dt.__name__}",
                    [
                        v("x_vec", tcode, [4]),
                        v("lo_vec", tcode, [4]),
                        v("hi_vec", tcode, [4]),
                        v("x_22", tcode, [2, 2]),
                        v("lo_21", tcode, [2, 1]),
                        v("hi_21", tcode, [2, 1]),
                        v("x_21a", tcode, [2, 1]),
                        v("lo_s", tcode, []),
                        v("hi_21a", tcode, [2, 1]),
                        v("x_21b", tcode, [2, 1]),
                        v("lo_21b", tcode, [2, 1]),
                        v("hi_s", tcode, []),
                    ],
                    [
                        v("c_vec", tcode, [4]),
                        v("r_vec", tcode, [4]),
                        v("c_22", tcode, [2, 2]),
                        v("r_22", tcode, [2, 2]),
                        v("c_21a", tcode, [2, 1]),
                        v("r_21a", tcode, [2, 1]),
                        v("c_21b", tcode, [2, 1]),
                        v("r_21b", tcode, [2, 1]),
                    ],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(
                f"clip18_dyn_{dt.__name__}",
                m_clip_dyn,
                {
                    "x_vec": np.array([-0.0, 0.0, 1.0, -2.0], dtype=dt),
                    "lo_vec": np.array([0.0, -0.0, 5.0, np.nan], dtype=dt),
                    "hi_vec": np.array([1.0, -0.0, 2.0, 3.0], dtype=dt),
                    "x_22": np.array([[-0.0, 2.5], [-3.0, 0.0]], dtype=dt),
                    "lo_21": np.array([[0.0], [-1.0]], dtype=dt),
                    "hi_21": np.array([[1.5], [-0.0]], dtype=dt),
                    "x_21a": np.array([[-0.0], [3.0]], dtype=dt),
                    "lo_s": np.asarray(0.0, dtype=dt),
                    "hi_21a": np.array([[-0.0], [1.25]], dtype=dt),
                    "x_21b": np.array([[-2.0], [0.0]], dtype=dt),
                    "lo_21b": np.array([[-0.5], [-0.0]], dtype=dt),
                    "hi_s": np.asarray(-0.0, dtype=dt),
                },
            )

            m_clip_bcast = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Clip", ["x_32", "lo_31", "hi_31"], ["c_32"]),
                        h.make_node("Reciprocal", ["c_32"], ["r_32"]),
                        h.make_node("Clip", ["x_22s", "lo_21s", "hi_s0"], ["c_22s"]),
                        h.make_node("Reciprocal", ["c_22s"], ["r_22s"]),
                    ],
                    f"Clip18_bcast_{dt.__name__}",
                    [
                        v("x_32", tcode, [3, 2]),
                        v("lo_31", tcode, [3, 1]),
                        v("hi_31", tcode, [3, 1]),
                        v("x_22s", tcode, [2, 2]),
                        v("lo_21s", tcode, [2, 1]),
                        v("hi_s0", tcode, []),
                    ],
                    [
                        v("c_32", tcode, [3, 2]),
                        v("r_32", tcode, [3, 2]),
                        v("c_22s", tcode, [2, 2]),
                        v("r_22s", tcode, [2, 2]),
                    ],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            enqueue(
                f"Clip18_bcast_{dt.__name__}",
                m_clip_bcast,
                {
                    "x_32": np.array([[-0.0, 0.0], [0.0, -0.0], [-2.5, 4.0]], dtype=dt),
                    "lo_31": np.array([[0.0], [-0.5], [-1.0]], dtype=dt),
                    "hi_31": np.array([[1.0], [-0.0], [2.0]], dtype=dt),
                    "x_22s": np.array([[-0.0, 0.0], [-2.5, 3.0]], dtype=dt),
                    "lo_21s": np.array([[-0.5], [-0.0]], dtype=dt),
                    "hi_s0": np.asarray(-0.0, dtype=dt),
                },
            )

        # Opset-6 attribute Clip across F16/F32/F64 (signed-zero bounds + NaN -> Reciprocal).
        for dt, tcode in [(np.float32, T.FLOAT), (np.float16, T.FLOAT16), (np.float64, T.DOUBLE)]:
            op6_nodes = []
            op6_outputs = []
            for idx, (lo_val, hi_val) in enumerate([
                (0.0, 0.0),
                (-0.0, -0.0),
                (-0.0, 0.0),
                (0.0, -0.0),
            ]):
                c_n = f"c{idx}"
                r_n = f"r{idx}"
                op6_nodes.extend([
                    h.make_node("Clip", ["x"], [c_n], min=lo_val, max=hi_val),
                    h.make_node("Reciprocal", [c_n], [r_n]),
                ])
                op6_outputs.extend([v(c_n, tcode, [5]), v(r_n, tcode, [5])])
            m_clip6 = h.make_model(
                h.make_graph(op6_nodes, f"Clip6_sz_{dt.__name__}", [v("x", tcode, [5])], op6_outputs),
                opset_imports=[h.make_opsetid("", 6)],
            )
            enqueue(
                f"Clip6_signed_zero_{dt.__name__}",
                m_clip6,
                {"x": np.array([0.0, -0.0, -1.5, 2.25, np.nan], dtype=dt)},
            )

            m_clip6_nonfin = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Clip", ["x"], ["c_min_nan"], min=float("nan")),
                        h.make_node("Reciprocal", ["c_min_nan"], ["r_min_nan"]),
                        h.make_node("Clip", ["x"], ["c_inf"], min=float("-inf"), max=float("inf")),
                        h.make_node("Reciprocal", ["c_inf"], ["r_inf"]),
                    ],
                    f"Clip6_nonfinite_{dt.__name__}",
                    [v("x", tcode, [5])],
                    [
                        v("c_min_nan", tcode, [5]),
                        v("r_min_nan", tcode, [5]),
                        v("c_inf", tcode, [5]),
                        v("r_inf", tcode, [5]),
                    ],
                ),
                opset_imports=[h.make_opsetid("", 6)],
            )
            enqueue(
                f"Clip6_nonfinite_{dt.__name__}",
                m_clip6_nonfin,
                {"x": np.array([0.0, -0.0, -1.5, 2.25, np.nan], dtype=dt)},
            )

        # Fast direct ONNX == IR-0 == IR-1 boundary checks around >= 8192 buffering thresholds.
        def _fill_pattern(shape: tuple[int, ...], vals: tuple[float, ...], dt) -> np.ndarray:
            total = 1
            for dim in shape:
                total *= dim
            pat = np.array(vals, dtype=dt)
            return np.resize(pat, total).reshape(shape)

        float_thresh_cases = [
            ("b3_2730", [3, 2730], [3, 1], [3, 1], (-0.0, -1.5), (0.0, -0.0)),
            ("b3_2731", [3, 2731], [3, 1], [3, 1], (-0.0, -1.5), (0.0, -0.0)),
            ("b2_4096", [2, 4096], [2, 1], [], (-0.5, -1.0), -0.0),
            ("b2_4097", [2, 4097], [2, 1], [], (-0.5, -1.0), -0.0),
            ("b100_100", [100, 100], [100, 1], [], (-0.5, -1.5), 0.0),
            ("b4096_2", [4096, 2], [4096, 1], [4096, 1], (-0.0, -1.5), (0.0, -0.0)),
            ("b4097_2", [4097, 2], [4097, 1], [4097, 1], (-0.0, -1.5), (0.0, -0.0)),
        ]
        boundary_specs = [
            (np.float32, T.FLOAT, float_thresh_cases),
            (np.float64, T.DOUBLE, float_thresh_cases),
            (
                ml_dtypes.bfloat16,
                T.BFLOAT16,
                [
                    ("b2_8191", [2, 8191], [2, 1], [], (-0.5, -1.0), -0.0),
                    ("b2_8192", [2, 8192], [2, 1], [], (-0.5, -1.0), -0.0),
                    ("b2_1_8192", [2, 1, 8192], [2, 1, 1], [], (-0.5, -1.5), 0.0),
                ],
            ),
        ]
        x_pat = (-0.0, 0.0, -2.5, 2.5, -0.5, 0.5, np.nan)
        for dt, tcode, cases in boundary_specs:
            nodes = []
            inputs = []
            outputs = []
            feeds = {}
            for name, x_sh, lo_sh, hi_sh, lo_vals, hi_vals in cases:
                xn, lon, hin = f"x_{name}", f"lo_{name}", f"hi_{name}"
                cn, rn = f"c_{name}", f"r_{name}"
                nodes.extend([
                    h.make_node("Clip", [xn, lon, hin], [cn]),
                    h.make_node("Reciprocal", [cn], [rn]),
                ])
                inputs.extend([
                    v(xn, tcode, x_sh),
                    v(lon, tcode, lo_sh),
                    v(hin, tcode, hi_sh),
                ])
                outputs.extend([v(cn, tcode, x_sh), v(rn, tcode, x_sh)])
                feeds[xn] = _fill_pattern(tuple(x_sh), x_pat, dt)
                feeds[lon] = _fill_pattern(tuple(lo_sh), lo_vals, dt)
                feeds[hin] = (
                    _fill_pattern(tuple(hi_sh), hi_vals, dt)
                    if hi_sh
                    else np.asarray(hi_vals, dtype=dt)
                )
            m_thresh = h.make_model(
                h.make_graph(nodes, f"Clip18_buf_thresh_{dt.__name__}", inputs, outputs),
                opset_imports=[h.make_opsetid("", 18)],
            )
            tasks.append(
                (
                    f"Clip18_buf_thresh_{dt.__name__}",
                    _worker_verify_ir0_ir1,
                    (m_thresh.SerializeToString(deterministic=True), feeds),
                )
            )

        self._run_parallel(tasks)

    def test_05_declared_queue_ids_and_python_c2c_skew(self) -> None:
        sched = _tool_bin("TSPC_SCHED", "build/bin/tspc-sched")
        asm = os.environ["OTS_ASM"]
        base_mini = json.loads((native_source_root(TESTS) / "compiler" / "machines" / "mini.json").read_text(encoding="utf-8"))

        chain_lines = ["module {", "  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> vector<16xf32> {"]
        prev = "%a"
        for i in range(40):
            chain_lines.append(f"    %v{i} = arith.addf {prev}, %b : vector<16xf32>")
            prev = f"%v{i}"
        chain_lines.extend([f"    return {prev} : vector<16xf32>", "  }", "}"])
        mlir_chain = "\n".join(chain_lines) + "\n"

        with TemporaryDirectory(prefix="tspc-rt-qids-") as td:
            root = Path(td)
            # 1. Extended VXM[16]=144 emits VXM[16]: ... instead of 88+16=104 (MXM[0].LW).
            mach_16 = json.loads(json.dumps(base_mini))
            mach_16["profile"] = "test_vxm16"
            mach_16["queues"].append([144, "VXM[16]", 21, 21, 21, 21])
            m16_path = root / "m16.json"
            m16_path.write_text(json.dumps(mach_16), encoding="utf-8")
            ots16 = root / "vxm16.ots"
            man16 = root / "vxm16.json"
            p16 = subprocess.run(
                [sched, "-", f"--machine={m16_path}", "-o", str(ots16), "--manifest", str(man16), "--unpaged"],
                input=mlir_chain,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p16.returncode, 0, p16.stderr)
            txt16 = ots16.read_text(encoding="utf-8")
            self.assertGreater(txt16.count("VXM[16]: add.f32"), 0, txt16)
            self.assertEqual(txt16.count("MXM["), 0, txt16)

            # 2. Non-contiguous VXM[1]=144 (>143) emits VXM[1], assembles cleanly with ots-asm, and runs on ISS!
            mach_nc = json.loads(json.dumps(base_mini))
            mach_nc["profile"] = "test_vxm_nc"
            for q in mach_nc["queues"]:
                if q[1] == "VXM[1]":
                    q[0] = 144
            mnc_path = root / "mnc.json"
            mnc_path.write_text(json.dumps(mach_nc), encoding="utf-8")
            ots_nc = root / "vxm_nc.ots"
            man_nc = root / "vxm_nc.json"
            pnc = subprocess.run(
                [sched, "-", f"--machine={mnc_path}", "-o", str(ots_nc), "--manifest", str(man_nc), "--unpaged"],
                input=mlir_chain,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(pnc.returncode, 0, pnc.stderr)
            txt_nc = ots_nc.read_text(encoding="utf-8")
            self.assertGreater(txt_nc.count("VXM[1]: add.f32"), 0, txt_nc)
            self.assertEqual(txt_nc.count("MXM["), 0, txt_nc)
            elf_nc = root / "vxm_nc.elf"
            asm_proc = subprocess.run([asm, "asm", "-o", str(elf_nc), str(ots_nc)], text=True, capture_output=True)
            self.assertEqual(asm_proc.returncode, 0, asm_proc.stderr)
            chip = None
            from tspc import iss as tspc_iss
            chip = tspc_iss.Machine("mini")
            manifest_nc = json.loads(man_nc.read_text(encoding="utf-8"))
            a_vec = (np.arange(16, dtype=np.float32) - 5.0) * 0.25
            b_vec = (np.arange(16, dtype=np.float32) + 1.0) * 0.5
            for arg, vec in zip(manifest_nc["args"], (a_vec, b_vec), strict=True):
                chip.write_vec(arg["home"]["slices"], arg["home"]["addr"], vec)
            outcome = chip.run(elf_nc.read_bytes())
            self.assertGreater(int(outcome[1] if isinstance(outcome, tuple) else outcome), 0)
            res_home = manifest_nc["results"][0]
            got_vec = chip.read_vec(res_home["slices"], res_home["addr"], np.float32)
            expected_vec = a_vec + np.float32(40.0) * b_vec
            self.assertEqual(got_vec.tobytes(), expected_vec.tobytes())
            del chip

            # 3. Non-contiguous MXM[0] IDs (>143) emit MXM[0].LW/ABC/ACC rather than assuming MxmBase+3*p.
            mach_mxm = json.loads(json.dumps(base_mini))
            mach_mxm["profile"] = "test_mxm_nc"
            for q in mach_mxm["queues"]:
                if q[1] == "MXM[0].LW":
                    q[0] = 144
                elif q[1] == "MXM[0].ABC":
                    q[0] = 145
                elif q[1] == "MXM[0].ACC":
                    q[0] = 146
            mmxm_path = root / "mmxm.json"
            mmxm_path.write_text(json.dumps(mach_mxm), encoding="utf-8")
            mlir_mv = """module {
  tsp_tile.resident @w : tensor<8x16xf16> role "weight" arg 0
  func.func @tile(%x: vector<16xf16>) -> vector<16xf32> {
    %y = tsp_tile.matvec @w[0 len 8, 0 len 16], %x : vector<16xf16> -> vector<16xf32>
    return %y : vector<16xf32>
  }
}
"""
            ots_mv = root / "mv.ots"
            man_mv = root / "mv.json"
            pmv = subprocess.run(
                [sched, "-", f"--machine={mmxm_path}", "-o", str(ots_mv), "--manifest", str(man_mv), "--unpaged"],
                input=mlir_mv,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(pmv.returncode, 0, pmv.stderr)
            txt_mv = ots_mv.read_text(encoding="utf-8")
            self.assertIn("MXM[0].LW:", txt_mv)
            self.assertIn("MXM[0].ABC:", txt_mv)
            self.assertIn("MXM[0].ACC:", txt_mv)
            asm_mv = subprocess.run([asm, "asm", "-o", str(root / "mv.elf"), str(ots_mv)], text=True, capture_output=True)
            self.assertEqual(asm_mv.returncode, 0, asm_mv.stderr)

            # 4. Python machine.load wires timing["send"] & timing["receive"] skew into c2c dict.
            mach_skew = json.loads(json.dumps(base_mini))
            mach_skew["profile"] = "test_skew_py"
            mach_skew["timing"]["send"] = [1, 3]
            mach_skew["timing"]["receive"] = [1, 2]
            msk_path = root / "skew.json"
            msk_path.write_text(json.dumps(mach_skew), encoding="utf-8")
            loaded = tspc_machine.load(str(msk_path))
            self.assertEqual(loaded.c2c["send_skew"], 3)
            self.assertEqual(loaded.c2c["receive_skew"], 2)
            topo = [((0, 0), (1, 0))]
            # send_exec = 10 + 3 = 13; recv_exec = 238 + 2 = 240 -> 240 - 13 = 227 < link_latency_max (228) -> must reject!
            with self.assertRaises(CompilationError):
                _links.verify_links(
                    ["", ""],
                    topo,
                    loaded.c2c,
                    [[0, 10, "send 0x1, 0x0, E:0"], [1, 238, "receive 0x0, 0x0, W:0"]],
                )
            # send_exec = 13; recv_exec = 239 + 2 = 241 -> 241 - 13 = 228 >= 228 -> must pass!
            recvs, peak = _links.verify_links(
                ["", ""],
                topo,
                loaded.c2c,
                [[0, 10, "send 0x1, 0x0, E:0"], [1, 239, "receive 0x0, 0x0, W:0"]],
            )
            self.assertEqual((recvs, peak), ([(1, 239, 0)], 1))

    def test_06_three_chip_generated_dags_and_pinned_flags(self) -> None:
        # Overlap independent tspc-sched checks (chip99, chip0, pinned_sched) with the
        # 7 DAG builds, launching partial/all_pinned/asm_fail immediately once
        # seed-193:mini completes with its captured stage.
        if self.__class__._prefetched_dag_batch is not None:
            pending, tools, n_cases = self.__class__._prefetched_dag_batch
            self.__class__._prefetched_dag_batch = None
        else:
            pending, tools, n_cases = self._submit_test_06_initial()
        self.assertEqual(n_cases, 5)
        assert self._pool is not None

        captured_stage: tuple[str, str] | None = None
        submitted_followups = False
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    label = pending.pop(fut)
                    try:
                        result = fut.result()
                    except Exception as exc:
                        raise AssertionError(f"[{label}] failed: {exc}") from exc
                    if label == "float32/3x321/seed-193:mini":
                        self.assertIsNotNone(result)
                        captured_stage = result  # type: ignore[assignment]
                        l1_src, topo_src = captured_stage
                        for sub_label, sub_fn in (
                            ("partial", _worker_dag_partial),
                            ("all_pinned", _worker_dag_all_pinned),
                            ("asm_fail", _worker_dag_asm_fail),
                        ):
                            pending[self._pool.submit(sub_fn, l1_src, topo_src, tools)] = sub_label
                        submitted_followups = True
        except BaseException:
            for fut in pending:
                fut.cancel()
            raise

        self.assertIsNotNone(captured_stage)
        self.assertTrue(submitted_followups)

    @staticmethod
    def _build_test_07_tasks() -> list[tuple[str, object, tuple]]:
        v = h.make_tensor_value_info
        tasks: list[tuple[str, object, tuple]] = []

        for dt, tcode in [
            (np.float32, T.FLOAT),
            (np.float16, T.FLOAT16),
            (ml_dtypes.bfloat16, T.BFLOAT16),
            (np.float64, T.DOUBLE),
        ]:
            x1d_topk = np.array([-0.0, -0.0, -0.0, -1.0], dtype=dt)
            x_topk_tcode = T.FLOAT if tcode == T.BFLOAT16 else tcode
            x1d_topk_feed = (
                np.array([-0.0, -0.0, -0.0, -1.0], dtype=np.float32)
                if tcode == T.BFLOAT16
                else x1d_topk
            )
            topk_nodes = (
                [
                    h.make_node("TopK", ["x", "k"], ["tf", "idx"]),
                    h.make_node("Cast", ["tf"], ["t"], to=T.BFLOAT16),
                    h.make_node("Clip", ["t", "lo", "hi"], ["c"]),
                    h.make_node("Reciprocal", ["c"], ["r"]),
                ]
                if tcode == T.BFLOAT16
                else [
                    h.make_node("TopK", ["x", "k"], ["t", "idx"]),
                    h.make_node("Clip", ["t", "lo", "hi"], ["c"]),
                    h.make_node("Reciprocal", ["c"], ["r"]),
                ]
            )
            x1d_slice = np.array([-0.0, -0.0, -0.0, 2.0], dtype=dt)
            x2d_slice = np.array(
                [[-0.0, -0.0, -0.0, 2.0], [0.0, -0.0, -0.0, -3.0]], dtype=dt
            )

            # 1. TopK -> Clip -> Reciprocal with lo=[1], hi=[1] (k=[3] -> -0.0/-inf, k=[1] -> -0.0 in f16, +0.0 otherwise).
            m_topk_11 = h.make_model(
                h.make_graph(
                    topk_nodes,
                    f"topk_clip_11_{dt.__name__}",
                    [
                        v("x", x_topk_tcode, [4]),
                        v("k", T.INT64, [1]),
                        v("lo", tcode, [1]),
                        v("hi", tcode, [1]),
                    ],
                    [v("c", tcode, [None]), v("r", tcode, [None])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            tasks.append(
                (
                    f"topk_clip_11_{dt.__name__}",
                    _worker_verify_dynamic_cross_level,
                    (
                        m_topk_11.SerializeToString(deterministic=True),
                        [
                            {
                                "x": x1d_topk_feed,
                                "k": np.array([3], np.int64),
                                "lo": np.array([0.0], dt),
                                "hi": np.array([0.0], dt),
                            },
                            {
                                "x": x1d_topk_feed,
                                "k": np.array([1], np.int64),
                                "lo": np.array([0.0], dt),
                                "hi": np.array([0.0], dt),
                            },
                            {
                                "x": x1d_topk_feed,
                                "k": np.array([4], np.int64),
                                "lo": np.array([0.0], dt),
                                "hi": np.array([0.0], dt),
                            },
                        ],
                        None,
                        ("mini", "ref"),
                        ("mandatory", "selected"),
                        True,
                        [(0, "c", "r", False), (1, "c", "r", False)],
                        ("auto", "static"),
                    ),
                )
            )

            # 2. TopK -> Clip -> Reciprocal with rank-0 scalar bounds (lo=[], hi=[]).
            m_topk_s = h.make_model(
                h.make_graph(
                    topk_nodes,
                    f"topk_clip_scalar_{dt.__name__}",
                    [
                        v("x", x_topk_tcode, [4]),
                        v("k", T.INT64, [1]),
                        v("lo", tcode, []),
                        v("hi", tcode, []),
                    ],
                    [v("c", tcode, [None]), v("r", tcode, [None])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            tasks.append(
                (
                    f"topk_clip_scalar_{dt.__name__}",
                    _worker_verify_dynamic_cross_level,
                    (
                        m_topk_s.SerializeToString(deterministic=True),
                        [
                            {
                                "x": x1d_topk_feed,
                                "k": np.array([3], np.int64),
                                "lo": np.asarray(0.0, dt),
                                "hi": np.asarray(0.0, dt),
                            },
                            {
                                "x": x1d_topk_feed,
                                "k": np.array([1], np.int64),
                                "lo": np.asarray(0.0, dt),
                                "hi": np.asarray(0.0, dt),
                            },
                        ],
                        None,
                        ("mini", "ref"),
                        ("mandatory", "selected"),
                        True,
                        [(0, "c", "r", False), (1, "c", "r", False)],
                        ("auto",),
                    ),
                )
            )

            # 3. Slice -> Clip -> Reciprocal with lo=[1], hi=[1] (OpenTSP-spec: +0.0 regardless of length/dtype).
            m_slice_11 = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Slice", ["x", "starts", "ends"], ["s"]),
                        h.make_node("Clip", ["s", "lo", "hi"], ["c"]),
                        h.make_node("Reciprocal", ["c"], ["r"]),
                    ],
                    f"slice_clip_11_{dt.__name__}",
                    [
                        v("x", tcode, [4]),
                        v("starts", T.INT64, [1]),
                        v("ends", T.INT64, [1]),
                        v("lo", tcode, [1]),
                        v("hi", tcode, [1]),
                    ],
                    [v("c", tcode, [None]), v("r", tcode, [None])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            tasks.append(
                (
                    f"slice_clip_11_{dt.__name__}",
                    _worker_verify_dynamic_cross_level,
                    (
                        m_slice_11.SerializeToString(deterministic=True),
                        [
                            {
                                "x": x1d_slice,
                                "starts": np.array([0], np.int64),
                                "ends": np.array([3], np.int64),
                                "lo": np.array([0.0], dt),
                                "hi": np.array([0.0], dt),
                            },
                            {
                                "x": x1d_slice,
                                "starts": np.array([0], np.int64),
                                "ends": np.array([1], np.int64),
                                "lo": np.array([0.0], dt),
                                "hi": np.array([0.0], dt),
                            },
                        ],
                        None,
                        ("mini", "ref"),
                        ("mandatory", "selected"),
                        True,
                        [(0, "c", "r", False), (1, "c", "r", False)],
                        ("auto",),
                    ),
                )
            )

            # 4. Slice -> Clip -> Reciprocal with rank-0 scalar bounds.
            m_slice_s = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Slice", ["x", "starts", "ends"], ["s"]),
                        h.make_node("Clip", ["s", "lo", "hi"], ["c"]),
                        h.make_node("Reciprocal", ["c"], ["r"]),
                    ],
                    f"slice_clip_scalar_{dt.__name__}",
                    [
                        v("x", tcode, [4]),
                        v("starts", T.INT64, [1]),
                        v("ends", T.INT64, [1]),
                        v("lo", tcode, []),
                        v("hi", tcode, []),
                    ],
                    [v("c", tcode, [None]), v("r", tcode, [None])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            tasks.append(
                (
                    f"slice_clip_scalar_{dt.__name__}",
                    _worker_verify_dynamic_cross_level,
                    (
                        m_slice_s.SerializeToString(deterministic=True),
                        [
                            {
                                "x": x1d_slice,
                                "starts": np.array([0], np.int64),
                                "ends": np.array([3], np.int64),
                                "lo": np.asarray(0.0, dt),
                                "hi": np.asarray(0.0, dt),
                            },
                            {
                                "x": x1d_slice,
                                "starts": np.array([0], np.int64),
                                "ends": np.array([1], np.int64),
                                "lo": np.asarray(0.0, dt),
                                "hi": np.asarray(0.0, dt),
                            },
                        ],
                        None,
                        ("mini", "ref"),
                        ("mandatory", "selected"),
                        True,
                        [(0, "c", "r", False), (1, "c", "r", False)],
                        ("auto",),
                    ),
                )
            )

            # 5. Rank-2 Slice -> Clip -> Reciprocal with bounds [1, 1], [2, 1], and [1, 3].
            for btag, bshape, lo_arr, hi_arr in [
                (
                    "1x1",
                    [1, 1],
                    np.array([[0.0]], dtype=dt),
                    np.array([[0.0]], dtype=dt),
                ),
                (
                    "2x1",
                    [2, 1],
                    np.array([[0.0], [-0.0]], dtype=dt),
                    np.array([[0.0], [0.0]], dtype=dt),
                ),
                (
                    "1x3",
                    [1, 3],
                    np.array([[0.0, -0.0, 0.0]], dtype=dt),
                    np.array([[0.0, 0.0, -0.0]], dtype=dt),
                ),
            ]:
                m_slice2d = h.make_model(
                    h.make_graph(
                        [
                            h.make_node("Slice", ["x", "starts", "ends"], ["s"]),
                            h.make_node("Clip", ["s", "lo", "hi"], ["c"]),
                            h.make_node("Reciprocal", ["c"], ["r"]),
                        ],
                        f"slice2d_clip_{btag}_{dt.__name__}",
                        [
                            v("x", tcode, [2, 4]),
                            v("starts", T.INT64, [2]),
                            v("ends", T.INT64, [2]),
                            v("lo", tcode, bshape),
                            v("hi", tcode, bshape),
                        ],
                        [v("c", tcode, [None, None]), v("r", tcode, [None, None])],
                    ),
                    opset_imports=[h.make_opsetid("", 18)],
                )
                tasks.append(
                    (
                        f"slice2d_clip_{btag}_{dt.__name__}",
                        _worker_verify_dynamic_cross_level,
                        (
                            m_slice2d.SerializeToString(deterministic=True),
                            [
                                {
                                    "x": x2d_slice,
                                    "starts": np.array([0, 0], np.int64),
                                    "ends": np.array([2, 3], np.int64),
                                    "lo": lo_arr,
                                    "hi": hi_arr,
                                },
                                {
                                    "x": x2d_slice,
                                    "starts": np.array([0, 0], np.int64),
                                    "ends": np.array([2, 1], np.int64),
                                    "lo": lo_arr,
                                    "hi": hi_arr,
                                },
                            ],
                            None,
                            ("mini", "ref"),
                            ("mandatory", "selected"),
                            True,
                            None,
                            ("auto", "static") if btag == "2x1" else ("auto",),
                        ),
                    )
                )

            # 6. Unbounded symbolic ONNX == IR-0 == IR-1 parity via _eval_ir0_ir1.
            m_sym = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Clip", ["x", "lo", "hi"], ["c"]),
                        h.make_node("Reciprocal", ["c"], ["r"]),
                    ],
                    f"sym_clip_11_{dt.__name__}",
                    [
                        v("x", tcode, ["N"]),
                        v("lo", tcode, [1]),
                        v("hi", tcode, [1]),
                    ],
                    [v("c", tcode, ["N"]), v("r", tcode, ["N"])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            tasks.append(
                (
                    f"sym_clip_11_{dt.__name__}",
                    _worker_verify_dynamic_ir0_ir1,
                    (
                        m_sym.SerializeToString(deterministic=True),
                        [
                            {
                                "x": np.array([-0.0, -0.0, -0.0], dtype=dt),
                                "lo": np.array([0.0], dt),
                                "hi": np.array([0.0], dt),
                            },
                            {
                                "x": np.array([-0.0], dtype=dt),
                                "lo": np.array([0.0], dt),
                                "hi": np.array([0.0], dt),
                            },
                        ],
                        [(0, "c", "r", False), (1, "c", "r", False)],
                    ),
                )
            )

            m_sym2d = h.make_model(
                h.make_graph(
                    [
                        h.make_node("Clip", ["x", "lo", "hi"], ["c"]),
                        h.make_node("Reciprocal", ["c"], ["r"]),
                    ],
                    f"sym_clip_2d_{dt.__name__}",
                    [
                        v("x", tcode, ["N", "M"]),
                        v("lo", tcode, ["N", 1]),
                        v("hi", tcode, [1, "M"]),
                    ],
                    [v("c", tcode, ["N", "M"]), v("r", tcode, ["N", "M"])],
                ),
                opset_imports=[h.make_opsetid("", 18)],
            )
            tasks.append(
                (
                    f"sym_clip_2d_{dt.__name__}",
                    _worker_verify_dynamic_ir0_ir1,
                    (
                        m_sym2d.SerializeToString(deterministic=True),
                        [
                            {
                                "x": np.array([[-0.0, 0.0, -2.5], [0.0, -0.0, 3.0]], dtype=dt),
                                "lo": np.array([[0.0], [-0.0]], dtype=dt),
                                "hi": np.array([[0.0, -0.0, 1.0]], dtype=dt),
                            },
                        ],
                        None,
                    ),
                )
            )

        # 6b. float64 TopK edge-value ordering (64-bit IEEE-754 key: NaN, inf, signed zeros, subnormal, low-word LSB).
        sub64 = np.finfo(np.float64).smallest_subnormal
        m_topk_f64_edges = h.make_model(
            h.make_graph(
                [h.make_node("TopK", ["x", "k"], ["v", "idx"], axis=0, largest=1)],
                "topk_f64_edges",
                [v("x", T.DOUBLE, [4]), v("k", T.INT64, [1])],
                [v("v", T.DOUBLE, [None]), v("idx", T.INT64, [None])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        tasks.append(
            (
                "topk_f64_edges",
                _worker_verify_dynamic_cross_level,
                (
                    m_topk_f64_edges.SerializeToString(deterministic=True),
                    [
                        {
                            "x": np.array([-np.inf, -0.0, 0.0, np.nan], dtype=np.float64),
                            "k": np.array([4], np.int64),
                        },
                        {
                            "x": np.array([-1.5, -0.0, 2.5, -sub64], dtype=np.float64),
                            "k": np.array([4], np.int64),
                        },
                        {
                            "x": np.array(
                                [1.0, np.nextafter(1.0, 2.0), -1.0, np.nextafter(-1.0, -2.0)],
                                dtype=np.float64,
                            ),
                            "k": np.array([3], np.int64),
                        },
                    ],
                    None,
                    ("mini", "ref"),
                    ("mandatory", "selected"),
                    True,
                    None,
                    ("auto",),
                ),
            )
        )

        return tasks

    def test_07_bounded_dynamic_clip_and_unbounded_diagnostics(self) -> None:
        from tspc import coordinator

        v = h.make_tensor_value_info
        if self.__class__._prefetched_test07_futs is not None:
            futs = self.__class__._prefetched_test07_futs
            self.__class__._prefetched_test07_futs = None
            self._await_futures(futs)
        else:
            self._run_parallel(self._build_test_07_tasks())

        # 7. Public compile_onnx failure diagnostics on unbounded symbolic graph x=["N"].
        m_unbounded = h.make_model(
            h.make_graph(
                [
                    h.make_node("Clip", ["x", "lo", "hi"], ["c"]),
                    h.make_node("Reciprocal", ["c"], ["r"]),
                ],
                "unbounded_clip_diag",
                [v("x", T.FLOAT, ["N"]), v("lo", T.FLOAT, [1]), v("hi", T.FLOAT, [1])],
                [v("c", T.FLOAT, ["N"]), v("r", T.FLOAT, ["N"])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        checker.check_model(m_unbounded, full_check=True)
        for route in ("auto", "static"):
            with TemporaryDirectory(prefix=f"tspc-rt-diag-{route}-") as td:
                with self.assertRaises(CompilationError) as ctx:
                    compile_onnx(
                        m_unbounded,
                        work_dir=td,
                        config=DeploymentConfig(profile="mini", route=route),
                    )
                msg = str(ctx.exception)
                self.assertIn("error:", msg)
                self.assertEqual(msg.count("PlanningUnresolved:"), 1, msg)
                self.assertNotIn("\x00", msg)
                self.assertNotIn("\\00", msg)
                self.assertNotIn("module attributes {", msg)
                self.assertNotIn('"builtin.module"(', msg)

        # Direct unit checks for _format_tool_stderr edge cases.
        bc_dump = (
            "<stdin>:1:1: error: missing runtime shape result descriptor\n"
            "15#-\\1D\\83builtin\\00func\\00junk\n"
        )
        formatted_bc = coordinator._format_tool_stderr(bc_dump)
        self.assertEqual(
            formatted_bc, "<stdin>:1:1: error: missing runtime shape result descriptor"
        )
        self.assertNotIn("\\00", formatted_bc)

        ir_dump = (
            "<stdin>:2:3: error: unsupported op\x00\n"
            "module attributes {foo = 1} {\n  func.func @main() {}\n}\n"
        )
        self.assertEqual(
            coordinator._format_tool_stderr(ir_dump),
            "<stdin>:2:3: error: unsupported op",
        )
        generic_dump = (
            "<stdin>:2:3: error: bad generic op\n"
            'note: see current operation:\n"builtin.module"() ({}) : () -> ()\n'
        )
        self.assertEqual(
            coordinator._format_tool_stderr(generic_dump),
            "<stdin>:2:3: error: bad generic op",
        )
        long_err = "error: leading reason\n" + ("x" * 2000) + "\nfinal summary"
        formatted_long = coordinator._format_tool_stderr(long_err)
        self.assertLessEqual(len(formatted_long), 1500)
        self.assertTrue(formatted_long.startswith("error: leading reason"))
        self.assertTrue(formatted_long.endswith("final summary"))
        only_bc = "15#-\\1D\\83builtin\\00func\\00junk\n"
        formatted_only_bc = coordinator._format_tool_stderr(only_bc)
        self.assertNotIn("\\00", formatted_only_bc)
        self.assertNotIn("\x00", formatted_only_bc)
        escaped_name_err = "error: bad tensor name 'foo\\00bar'\nsecond line of real diagnostic"
        self.assertEqual(coordinator._format_tool_stderr(escaped_name_err), escaped_name_err)

        # Live subprocess checks ensuring invalid UTF-8 child stderr never raises UnicodeDecodeError.
        from unittest.mock import patch
        from tspc import staged
        from tspc.compilation import NativeCompilationError

        bad_stderr_cmd = [
            sys.executable,
            "-c",
            "import sys; sys.stderr.buffer.write(b'error: bad \\xff\\xfe byte\\n'); sys.exit(1)",
        ]
        with self.assertRaises(CompilationError) as ctx_inv:
            coordinator.invoke_tool(bad_stderr_cmd, binary=False)
        self.assertIn("error: bad", str(ctx_inv.exception))

        env_no_log = os.environ.copy()
        env_no_log.pop("TSPC_NATIVE_LOG_DIR", None)
        with patch.dict(os.environ, env_no_log, clear=True):
            with self.assertRaises(NativeCompilationError) as ctx_nolog:
                staged._run_checked(bad_stderr_cmd)
        self.assertIn("error: bad", str(ctx_nolog.exception))

        with TemporaryDirectory(prefix="tspc-rt-stderr-log-") as log_td:
            with patch.dict(os.environ, {"TSPC_NATIVE_LOG_DIR": log_td}):
                with self.assertRaises(NativeCompilationError) as ctx_log:
                    staged._run_checked(bad_stderr_cmd)
            self.assertIn("error: bad", str(ctx_log.exception))


if __name__ == "__main__":
    unittest.main()
