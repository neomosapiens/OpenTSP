"""Mandatory source -> L1 -> native scheduler -> ISS arithmetic regression.

The oracle is NumPy source arithmetic, independent of tile_ref/tile_interp.
Finite division/sqrt use the backend's bounded-precision contract (four f32
ULPs), while NaN/Inf/zero classification and zero sign are exact. Run directly;
missing native tools are an error, never a successful skipped qualification.
"""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


NAMES = ("div", "sqrt", "max", "min", "eq", "ne", "lt", "le", "gt", "ge", "logistic", "div_exp", "div_exp_one", "div_negzero", "silu_source", "div32", "divneg32", "div6")


def checked(command, **kwargs):
    result = subprocess.run(command, text=True, capture_output=True, **kwargs)
    if result.returncode:
        raise RuntimeError(f"command failed: {' '.join(command)}\n{result.stderr[-8000:]}")
    return result


def source(dtype):
    t = f"tensor<1x320x{dtype}>"
    comparisons = "\n".join(
        f"    %p_{name} = stablehlo.compare {name.upper()}, %a, %b, FLOAT : ({t}, {t}) -> tensor<1x320xi1>\n"
        f"    %{name} = stablehlo.select %p_{name}, %a, %b : tensor<1x320xi1>, {t}"
        for name in NAMES[4:10])
    return f'''module {{
  func.func @main(%a: {t} {{opentsp.name = "a", opentsp.role = "runtime"}},
                  %b: {t} {{opentsp.name = "b", opentsp.role = "runtime"}}) -> ({", ".join([t]*len(NAMES))}) {{
    %div = stablehlo.divide %a, %b : {t}
    %sqrt = stablehlo.sqrt %a : {t}
    %max = stablehlo.maximum %a, %b : {t}
    %min = stablehlo.minimum %a, %b : {t}
{comparisons}
    %logistic = stablehlo.logistic %a : {t}
    %den_exp = stablehlo.exponential %b : {t}
    %one = stablehlo.constant dense<1.0> : {t}
    %den_exp_one = stablehlo.add %den_exp, %one : {t}
    %negative_zero = stablehlo.constant dense<-0.0> : {t}
    %div_exp = stablehlo.divide %a, %den_exp : {t}
    %div_exp_one = stablehlo.divide %a, %den_exp_one : {t}
    %div_negzero = stablehlo.divide %a, %negative_zero : {t}
    %negative_a = stablehlo.negate %a : {t}
    %exp_negative_a = stablehlo.exponential %negative_a : {t}
    %silu_den = stablehlo.add %exp_negative_a, %one : {t}
    %silu_source = stablehlo.divide %a, %silu_den : {t}
    %thirty_two = stablehlo.constant dense<32.0> : {t}
    %negative_thirty_two = stablehlo.constant dense<-32.0> : {t}
    %div32 = stablehlo.divide %a, %thirty_two : {t}
    %divneg32 = stablehlo.divide %a, %negative_thirty_two : {t}
    %six = stablehlo.constant dense<6.0> : {t}
    %div6 = stablehlo.divide %a, %six : {t}
    return {", ".join("%"+n for n in NAMES)} : {", ".join([t]*len(NAMES))}
  }}
}}'''


def inputs(dtype):
    dt = np.dtype(dtype)
    info = np.finfo(dt)
    tiny = np.nextafter(dt.type(0), dt.type(1))
    values = np.array([0., -0., 1., -1., 2., -2., np.inf, -np.inf,
                       np.nan, tiny, -tiny, info.tiny, -info.tiny,
                       info.max, -info.max, 1.e-3, -1.e3], dtype=dt)
    # Full Cartesian product includes every sign and operand position, plus
    # ordinary random values rather than only hand-picked exact powers of two.
    a, b = np.repeat(values, len(values)), np.tile(values, len(values))
    rng = np.random.default_rng(173)
    return (np.r_[a, rng.normal(size=320-len(a)).astype(dt)],
            np.r_[b, rng.normal(size=320-len(b)).astype(dt)])


def expected(a, b):
    # Evaluate in f64 then round to f32 to avoid sharing the lowering's formulas.
    with np.errstate(all="ignore"):
        a, b = a.astype(np.float64), b.astype(np.float64)
        out = [a / b, np.sqrt(a), np.maximum(a, b), np.minimum(a, b)]
    # NumPy maximum/minimum choose the second zero on equality. StableHLO's
    # IEEE maximum/minimum order -0 below +0, as the native maxNum/minNum do.
    zeros = (a == 0) & (b == 0)
    out[2][zeros] = np.where(np.signbit(a[zeros]) & np.signbit(b[zeros]), -0., 0.)
    out[3][zeros] = np.where(np.signbit(a[zeros]) | np.signbit(b[zeros]), -0., 0.)
    with np.errstate(all="ignore"):
        out.extend(np.where(fn(a, b), a, b) for fn in
                   (np.equal, np.not_equal, np.less, np.less_equal, np.greater, np.greater_equal))
        e = np.exp(-np.abs(a))
        out.append(np.where(a >= 0, 1 / (1 + e), e / (1 + e)))
        den_exp = np.exp(b).astype(np.float32)
        den_exp_one = (den_exp + np.float32(1)).astype(np.float32)
        out.extend((a / den_exp.astype(np.float64), a / den_exp_one.astype(np.float64),
                    a / np.float64(-0.)))
        silu_exp = np.exp(-a).astype(np.float32)
        silu_den = (silu_exp + np.float32(1)).astype(np.float32)
        out.append(a / silu_den.astype(np.float64))
        out.extend((a / 32., a / -32., a / 6.))
        return [x.astype(np.float32) for x in out]


def assert_source(got, want, name):
    got = np.asarray(got, np.float32)
    for label, fn in (("nan", np.isnan), ("+inf", np.isposinf), ("-inf", np.isneginf)):
        np.testing.assert_array_equal(fn(got), fn(want), err_msg=f"{name}: {label}")
    zero = want == 0
    np.testing.assert_array_equal(got[zero], want[zero], err_msg=f"{name}: zero")
    np.testing.assert_array_equal(np.signbit(got[zero]), np.signbit(want[zero]), err_msg=f"{name}: zero sign")
    finite = np.isfinite(want) & ~zero
    # Keep an explicit ULP limit, including subnormal results.
    tolerance = 4 if name in ("div", "sqrt", "logistic", "div_exp", "div_exp_one", "silu_source", "div6") else 0
    try:
        np.testing.assert_array_max_ulp(got[finite], want[finite], maxulp=tolerance)
    except AssertionError as error:
        raise AssertionError(f"{name}: {error}") from error


def adverse_controls(a, b, want):
    with np.errstate(all="ignore"):
        old = [a * (1 / np.sqrt(b * b)), np.where(a > 0, a / np.sqrt(a), 0),
               np.fmax(a, b), np.fmin(a, b)]
    for name, got, oracle in zip(("div", "sqrt", "max", "min"), old, want):
        try:
            assert_source(got, oracle, name)
        except AssertionError:
            continue
        raise AssertionError(f"adverse control for legacy {name} unexpectedly passed")


def reduction_source():
    return '''module {
  func.func @main(%a: tensor<1x320xf32> {opentsp.name = "a", opentsp.role = "runtime"})
      -> (tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x320xf32>, tensor<1x320xf32>, tensor<1x1xf32>) {
    %three = stablehlo.constant dense<3.0> : tensor<f32>
    %two = stablehlo.constant dense<2.0> : tensor<f32>
    %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %minus_two = stablehlo.constant dense<-2.0> : tensor<f32>
    %pinf = stablehlo.constant dense<0x7F800000> : tensor<f32>
    %negative_zero = stablehlo.constant dense<-0.0> : tensor<f32>
    %sum = stablehlo.reduce(%a init: %three) applies stablehlo.add across dimensions = [1]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<1xf32>
    %max = stablehlo.reduce(%a init: %two) applies stablehlo.maximum across dimensions = [1]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<1xf32>
    %max_neutral = stablehlo.reduce(%a init: %ninf) applies stablehlo.maximum across dimensions = [1]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<1xf32>
    %min = stablehlo.reduce(%a init: %minus_two) applies stablehlo.minimum across dimensions = [1]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<1xf32>
    %min_neutral = stablehlo.reduce(%a init: %pinf) applies stablehlo.minimum across dimensions = [1]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<1xf32>
    %sum_unit = stablehlo.reduce(%a init: %three) applies stablehlo.add across dimensions = [0]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<320xf32>
    %max_unit = stablehlo.reduce(%a init: %two) applies stablehlo.maximum across dimensions = [0]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<320xf32>
    %sum_negative_zero = stablehlo.reduce(%a init: %negative_zero) applies stablehlo.add across dimensions = [1]
        : (tensor<1x320xf32>, tensor<f32>) -> tensor<1xf32>
    %r7 = stablehlo.reshape %sum_negative_zero : (tensor<1xf32>) -> tensor<1x1xf32>
    %r0 = stablehlo.reshape %sum : (tensor<1xf32>) -> tensor<1x1xf32>
    %r1 = stablehlo.reshape %max : (tensor<1xf32>) -> tensor<1x1xf32>
    %r2 = stablehlo.reshape %max_neutral : (tensor<1xf32>) -> tensor<1x1xf32>
    %r3 = stablehlo.reshape %min : (tensor<1xf32>) -> tensor<1x1xf32>
    %r4 = stablehlo.reshape %min_neutral : (tensor<1xf32>) -> tensor<1x1xf32>
    %r5 = stablehlo.reshape %sum_unit : (tensor<320xf32>) -> tensor<1x320xf32>
    %r6 = stablehlo.reshape %max_unit : (tensor<320xf32>) -> tensor<1x320xf32>
    return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7
        : tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x320xf32>, tensor<1x320xf32>, tensor<1x1xf32>
  }
}'''


def check_reductions(args, flags, root):
    from tspc import runtime

    text = reduction_source()
    lowered = checked([args.tspc_opt, *flags, "--tspc-lower-general=machine=ref", "--mlir-print-op-generic"],
                      input=text).stdout
    l1, manifest = root / "reduce.mlir", root / "reduce.json"
    l1.write_text(lowered)
    checked([args.tspc_sched, str(l1), "--system", "--ots-asm", args.asm,
             "--manifest", str(manifest), "-o", str(root / "reduce")])
    rt = runtime.Runtime(json.loads(manifest.read_text()), {}, args.asm)
    cases = [np.tile(np.array([1, -1], np.float32), 160), np.full(320, -5, np.float32),
             np.full(320, -0., np.float32)]
    mixed_zero = np.full(320, -0., np.float32)
    mixed_zero[99] = 0.
    cases.append(mixed_zero)
    for special in (np.nan, np.inf, -np.inf):
        value = np.ones(320, np.float32)
        value[37] = special
        cases.append(value)
    for a in cases:
        outputs, _ = rt.step([a], [0])
        assert len(outputs) == 8
        with np.errstate(all="ignore"):
            total = np.float32(np.sum(a.astype(np.float64)) + 3)
            maximum = np.maximum(np.max(a), np.float32(2))
            neutral = np.max(a)
            minimum = np.minimum(np.min(a), np.float32(-2))
            min_neutral = np.min(a)
            if np.all(a == 0):
                neutral = np.float32(-0. if np.all(np.signbit(a)) else 0.)
                min_neutral = np.float32(-0. if np.any(np.signbit(a)) else 0.)
        for name, got, want in zip(("reduce_sum", "reduce_max", "reduce_max_neutral", "reduce_min", "reduce_min_neutral"),
                                   outputs[:5], (total, maximum, neutral, minimum, min_neutral)):
            padded = np.zeros(320, np.float32)
            padded[0] = want
            assert_source(got, padded, name)
        with np.errstate(all="ignore"):
            assert_source(outputs[5], a + np.float32(3), "reduce_sum_unit")
            assert_source(outputs[6], np.maximum(a, np.float32(2)), "reduce_max_unit")
            negative_total = np.float32(np.sum(a.astype(np.float64)))
            if np.all(a == 0) and np.all(np.signbit(a)):
                negative_total = np.float32(-0.)
            padded = np.zeros(320, np.float32)
            padded[0] = negative_total
            assert_source(outputs[7], padded, "reduce_sum_negative_zero")


def run(args):
    if not __debug__:
        raise RuntimeError("arithmetic qualification requires assertions; python -O is unsupported")
    for tool in (args.tspc_opt, args.tspc_sched, args.asm):
        if not tool or not shutil.which(tool):
            raise RuntimeError(f"required executable is unavailable: {tool}")
    from tspc import runtime

    summary = []
    for dtype in ("float32",):
        a, b = inputs(dtype)
        want = expected(a, b)
        adverse_controls(a.astype(np.float32), b.astype(np.float32), want)
        for route in ("plain", "sharded"):
            with tempfile.TemporaryDirectory(prefix="tspc-arithmetic-") as tmp:
                root = Path(tmp)
                flags = []
                if route == "sharded":
                    plan = {"version": 1, "profile": "ref", "meshes": [
                        {"name": "m", "axes": [{"name": "tp", "size": 1}], "chips": [0]}],
                        "stages": [{"id": 0, "mesh": "m", "mode": "explicit"}]}
                    path = root / "plan.json"
                    path.write_text(json.dumps(plan))
                    flags = [f"--tspc-attach-plan=plan={path} annotate-ops=true"]
                # This probes the primitive runtime ABI, not logical graph
                # transport (which also encodes Boolean/I8 values). Independent
                # native typed-corpus tests execute F16/F32/I32 programs.
                admitted = ("f16", "f32", "i32")
                refused = ("bf16", "f8E4M3FN", "i64")
                for probe_dtype in (*admitted, *refused):
                    probe = (f'module {{ func.func @main(%x: tensor<1x320x{probe_dtype}> '
                             f'{{opentsp.name = "x", opentsp.role = "runtime"}}) '
                             f'-> tensor<1x320x{probe_dtype}> {{ return %x : tensor<1x320x{probe_dtype}> }} }}')
                    result = subprocess.run([args.tspc_opt, *flags, "--tspc-lower-general=machine=ref"],
                                            input=probe, text=True, capture_output=True)
                    if probe_dtype in admitted:
                        assert result.returncode == 0, (probe_dtype, result.stderr)
                    else:
                        assert result.returncode != 0 and "requires f16/f32 tensor data or i32 data/metadata" in result.stderr, (probe_dtype, result.stderr)
                lowered = checked([args.tspc_opt, *flags, "--tspc-lower-general=machine=ref",
                                   "--mlir-print-op-generic"], input=source("f32")).stdout
                if route == "sharded":
                    assert "tsp_part.chip" in lowered, "test did not exercise runSharded"
                l1, manifest = root / "arithmetic.mlir", root / "arithmetic.json"
                l1.write_text(lowered)
                checked([args.tspc_sched, str(l1), "--system", "--ots-asm", args.asm,
                         "--manifest", str(manifest), "-o", str(root / "arithmetic")])
                rt = runtime.Runtime(json.loads(manifest.read_text()), {}, args.asm)
                datasets = [(a, b)]
                logistic_edges = np.resize(np.array([-50, -90, -100, -103, -104, 50, 0, -0.], np.float32), 320)
                datasets.append((logistic_edges, np.ones(320, np.float32)))
                rng = np.random.default_rng(614)
                datasets.append(tuple(rng.integers(0, 2**32, 320, dtype=np.uint32).view(np.float32)
                                      for _ in range(2)))
                multiples = np.tile(np.arange(1, 81, dtype=np.float32), 4)
                signs_a = np.repeat(np.array([1, -1, 1, -1], np.float32), 80)
                signs_b = np.repeat(np.array([1, 1, -1, -1], np.float32), 80)
                tiny = np.nextafter(np.float32(0), np.float32(1))
                for offset in (0, -1):
                    datasets.append((signs_a * multiples * tiny, signs_b * (2 * multiples + offset)))
                for left, right in datasets:
                    outputs, _ = rt.step([left, right], [0])
                    assert len(outputs) == len(NAMES), "lost arithmetic results"
                    for name, got, oracle in zip(NAMES, outputs, expected(left, right)):
                        assert_source(got, oracle, name)
                check_reductions(args, flags, root)
                summary.append({"dtype": dtype, "route": route, "lanes": sum(len(x) for x, _ in datasets),
                                "dtype_acceptances": len(admitted), "dtype_refusals": len(refused),
                                "dtype_probe_scope": "primitive_runtime_abi_compile_admission_only", "passed": True})
    print(json.dumps({"source_oracle": "numpy-f64", "adverse_controls": 4, "cases": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tspc-opt", default=os.environ.get("TSPC_OPT"), required=not os.environ.get("TSPC_OPT"))
    parser.add_argument("--tspc-sched", default=os.environ.get("TSPC_SCHED"), required=not os.environ.get("TSPC_SCHED"))
    parser.add_argument("--asm", default=os.environ.get("OTS_ASM"), required=not os.environ.get("OTS_ASM"))
    run(parser.parse_args())
