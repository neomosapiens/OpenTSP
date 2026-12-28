"""Durable public regression tests for StableHLO batch_norm_inference rounding.

Per https://openxla.org/stablehlo/spec#batch_norm_inference, floating-point
batch_norm_inference computes:
  epsilon_bcast = broadcast_in_dim(constant(epsilon, element_type(operand)), [], type(operand))
  centered = subtract(operand, mean_bcast)
  stddev = sqrt(add(variance_bcast, epsilon_bcast))
  normalized = divide(centered, stddev)
  return add(multiply(scale_bcast, normalized), offset_bcast)
Every step executes and rounds in element_type(operand) (not promoted to f32).

Verifies raw IEEE .tobytes() outputs plus IsInf / Equal decision observers across
mini/ref and optimize=False/True (asserting both compiler attempts execute when
optimize=True), negative feature_index rejection, subnormals, and multi-channel
broadcasting across f16, bf16, f32, and f64.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx  # registers ml_dtypes bfloat16 dtype with NumPy
_ = onnx

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_stablehlo


def _bn_op_oracle(x, scale, offset, mean, variance, epsilon_f32, feature_index, dtype):
    """Independent operation-wise IEEE oracle in element_type(operand)."""
    dt = np.dtype(dtype)
    eps = np.float32(epsilon_f32).astype(dt)
    bcast = [1] * x.ndim
    bcast[feature_index] = x.shape[feature_index]
    sb = scale.astype(dt).reshape(bcast)
    ob = offset.astype(dt).reshape(bcast)
    mb = mean.astype(dt).reshape(bcast)
    vb = variance.astype(dt).reshape(bcast)
    xa = x.astype(dt)
    if dt == np.dtype("bfloat16"):
        # Compute each step in f32 and round back to bf16 (matches IEEE bf16 rounding
        # for sub, add, sqrt, div, mul with >=15 extra significand bits).
        def rbf(v):
            return np.asarray(v, dtype=np.float32).astype(dt).astype(np.float32)

        centered = rbf(xa.astype(np.float32) - mb.astype(np.float32))
        veps = rbf(vb.astype(np.float32) + eps.astype(np.float32))
        stddev = rbf(np.sqrt(veps))
        normed = rbf(centered / stddev)
        scaled = rbf(sb.astype(np.float32) * normed)
        return np.asarray(scaled + ob.astype(np.float32), dtype=np.float32).astype(dt)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        centered = (xa - mb).astype(dt)
        veps = (vb + eps).astype(dt)
        stddev = np.sqrt(veps).astype(dt)
        normed = (centered / stddev).astype(dt)
        scaled = (sb * normed).astype(dt)
        return (scaled + ob).astype(dt)


def _run_hlo(mlir_text, feeds, profile, optimize, require_both_attempts=False):
    with tempfile.TemporaryDirectory() as td:
        cfg = DeploymentConfig(profile=profile, optimize=optimize)
        compiled = compile_stablehlo(mlir_text, work_dir=td, config=cfg)
        if optimize and require_both_attempts:
            bundle = json.loads(Path(compiled.path).read_text())
            attempts = bundle.get("attempts", [])
            assert len(attempts) >= 2, f"expected >=2 attempts under optimize=True ({profile}), got {attempts}"
            for att in attempts:
                if isinstance(att, dict) and (att.get("verdict") or att.get("reason") or att.get("error")):
                    raise AssertionError(f"attempt failed/fell back under optimize=True ({profile}): {att}")
            plans = {a.get("plan") for a in attempts if isinstance(a, dict)}
            assert len(plans) >= 2, f"expected distinct plans under optimize=True ({profile}), got {attempts}"
        with load(compiled) as handle:
            res = handle.invoke(feeds)
            assert res.cycles == compiled.cycles, (res.cycles, compiled.cycles)
            return list(res.outputs.values())


def _bn_mlir(shape, mlir_ty, feat_idx, eps_literal, with_observers=False, target_val="4096.0"):
    s_dim = "x".join(str(d) for d in shape)
    c_dim = shape[feat_idx]
    if not with_observers:
        return (
            "module {\n"
            f'  func.func @main(%x: tensor<{s_dim}x{mlir_ty}> {{opentsp.name = "x"}}, '
            f'%s: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "s"}}, '
            f'%o: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "o"}}, '
            f'%m: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "m"}}, '
            f'%v: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "v"}}) -> tensor<{s_dim}x{mlir_ty}> {{\n'
            f'    %y = "stablehlo.batch_norm_inference"(%x, %s, %o, %m, %v) '
            f'<{{epsilon = {eps_literal} : f32, feature_index = {feat_idx} : i64}}> : '
            f"(tensor<{s_dim}x{mlir_ty}>, tensor<{c_dim}x{mlir_ty}>, tensor<{c_dim}x{mlir_ty}>, "
            f"tensor<{c_dim}x{mlir_ty}>, tensor<{c_dim}x{mlir_ty}>) -> tensor<{s_dim}x{mlir_ty}>\n"
            f"    return %y : tensor<{s_dim}x{mlir_ty}>\n"
            "  }\n"
            "}\n"
        )
    return (
        "module {\n"
        f'  func.func @main(%x: tensor<{s_dim}x{mlir_ty}> {{opentsp.name = "x"}}, '
        f'%s: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "s"}}, '
        f'%o: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "o"}}, '
        f'%m: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "m"}}, '
        f'%v: tensor<{c_dim}x{mlir_ty}> {{opentsp.name = "v"}}) '
        f"-> (tensor<{s_dim}x{mlir_ty}>, tensor<{s_dim}xi1>, tensor<{s_dim}xi1>) {{\n"
        f'    %y = "stablehlo.batch_norm_inference"(%x, %s, %o, %m, %v) '
        f'<{{epsilon = {eps_literal} : f32, feature_index = {feat_idx} : i64}}> : '
        f"(tensor<{s_dim}x{mlir_ty}>, tensor<{c_dim}x{mlir_ty}>, tensor<{c_dim}x{mlir_ty}>, "
        f"tensor<{c_dim}x{mlir_ty}>, tensor<{c_dim}x{mlir_ty}>) -> tensor<{s_dim}x{mlir_ty}>\n"
        f"    %fin = stablehlo.is_finite %y : (tensor<{s_dim}x{mlir_ty}>) -> tensor<{s_dim}xi1>\n"
        f"    %tgt = stablehlo.constant dense<{target_val}> : tensor<{s_dim}x{mlir_ty}>\n"
        f"    %eq = stablehlo.compare EQ, %y, %tgt : (tensor<{s_dim}x{mlir_ty}>, tensor<{s_dim}x{mlir_ty}>) -> tensor<{s_dim}xi1>\n"
        f"    return %y, %fin, %eq : tensor<{s_dim}x{mlir_ty}>, tensor<{s_dim}xi1>, tensor<{s_dim}xi1>\n"
        "  }\n"
        "}\n"
    )


class StableHloBatchNormRoundingTest(unittest.TestCase):
    def test_f16_epsilon_2m26_discriminators_and_observers(self):
        # f16 eps=2^-26 rounds to 0.0 -> var=0 gives +inf (not 8192),
        # var=2^-24 (least positive f16 subnormal) gives 4096 (not 3664).
        eps_lit = "1.490116119384765625e-08"
        x = np.array([[1.0]], dtype=np.float16)
        s = np.array([1.0], dtype=np.float16)
        o = np.array([0.0], dtype=np.float16)
        m = np.array([0.0], dtype=np.float16)
        for label, var_val, want_val, want_fin, want_eq in (
            ("var0_inf", np.float16(0.0), np.float16(np.inf), np.array([[False]]), np.array([[False]])),
            ("var2m24_4096", np.float16(2.0**-24), np.float16(4096.0), np.array([[True]]), np.array([[True]])),
        ):
            v = np.array([var_val], dtype=np.float16)
            want = np.array([[want_val]], dtype=np.float16)
            oracle = _bn_op_oracle(x, s, o, m, v, 2.0**-26, 1, np.float16)
            self.assertEqual(oracle.tobytes(), want.tobytes())
            mlir = _bn_mlir((1, 1), "f16", 1, eps_lit, with_observers=True, target_val="4096.0")
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(case=label, profile=profile, opt=opt):
                        outs = _run_hlo(mlir, {"x": x, "s": s, "o": o, "m": m, "v": v}, profile, opt,
                                        require_both_attempts=True)
                        got_y = np.asarray(outs[0], dtype=np.float16)
                        got_fin = np.asarray(outs[1], dtype=np.bool_)
                        got_eq = np.asarray(outs[2], dtype=np.bool_)
                        self.assertEqual(got_y.tobytes(), want.tobytes(),
                                         f"{label} {profile} opt={opt}: got={got_y.tolist()} want={want.tolist()}")
                        self.assertEqual(got_fin.tobytes(), want_fin.astype(np.bool_).tobytes())
                        self.assertEqual(got_eq.tobytes(), want_eq.astype(np.bool_).tobytes())

    def test_bf16_epsilon_exact_vs_underflow_and_subnormals(self):
        bf16 = np.dtype("bfloat16")
        x = np.array([[1.0]], dtype=bf16)
        s = np.array([1.0], dtype=bf16)
        o = np.array([0.0], dtype=bf16)
        m = np.array([0.0], dtype=bf16)
        # eps=2^-26 is exact in bf16 -> 8192.0; eps=2^-140 rounds to 0 in bf16 -> +inf.
        cases = [
            ("bf16_eps2m26_exact", "1.490116119384765625e-08", 2.0**-26, np.array([0.0], dtype=bf16), np.array([[8192.0]], dtype=bf16)),
            ("bf16_eps2m140_underflow", "7.174648137343064e-43", 2.0**-140, np.array([0.0], dtype=bf16), np.array([[np.inf]], dtype=bf16)),
            ("bf16_min_subnorm_var", "7.174648137343064e-43", 2.0**-140, np.array([2.0**-133], dtype=bf16),
             _bn_op_oracle(x, s, o, m, np.array([2.0**-133], dtype=bf16), 2.0**-140, 1, bf16)),
        ]
        for label, eps_lit, eps_val, v, want in cases:
            mlir = _bn_mlir((1, 1), "bf16", 1, eps_lit)
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(case=label, profile=profile, opt=opt):
                        got = np.asarray(_run_hlo(mlir, {"x": x, "s": s, "o": o, "m": m, "v": v}, profile, opt,
                                                  require_both_attempts=True)[0], dtype=bf16)
                        self.assertEqual(got.tobytes(), want.tobytes(),
                                         f"{label} {profile} opt={opt}: got={got.tobytes().hex()} want={want.tobytes().hex()}")

    def test_multichannel_rounding_f16_bf16_f32_f64(self):
        bf16 = np.dtype("bfloat16")
        x_base = np.array([[[1.0, 2.5], [0.5, -1.25]], [[3.0, -0.5], [1.5, 0.25]]], dtype=np.float32)  # (2,2,2)
        s_base = np.array([1.5, -0.75], dtype=np.float32)
        o_base = np.array([0.25, -0.5], dtype=np.float32)
        m_base = np.array([0.5, 0.125], dtype=np.float32)
        v_base = np.array([2.0**-24, 0.25], dtype=np.float32)
        eps_lit = "1.490116119384765625e-08"
        eps_f32 = 2.0**-26
        for mlir_ty, dt in (("f16", np.float16), ("bf16", bf16), ("f32", np.float32), ("f64", np.float64)):
            x = x_base.astype(dt)
            s = s_base.astype(dt)
            o = o_base.astype(dt)
            m = m_base.astype(dt)
            v = v_base.astype(dt)
            want = _bn_op_oracle(x, s, o, m, v, eps_f32, 1, dt)
            mlir = _bn_mlir((2, 2, 2), mlir_ty, 1, eps_lit)
            for profile in ("mini", "ref"):
                with self.subTest(ty=mlir_ty, profile=profile):
                    got = np.asarray(_run_hlo(mlir, {"x": x, "s": s, "o": o, "m": m, "v": v}, profile, False)[0], dtype=dt)
                    self.assertEqual(got.tobytes(), want.tobytes(),
                                     f"{mlir_ty} {profile}: got={got.tobytes().hex()} want={want.tobytes().hex()}")

    def test_negative_feature_index_rejected(self):
        mlir = _bn_mlir((1, 2), "f16", -1, "1.0e-05")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CompilationError) as ctx:
                compile_stablehlo(mlir, work_dir=td, config=DeploymentConfig(profile="mini", optimize=False))
        self.assertEqual(ctx.exception.phase, "native")
        self.assertEqual(ctx.exception.verdict, "PlanningUnresolved")
        self.assertRegex(
            ctx.exception.reason,
            r"stablehlo\.batch_norm_inference.*feature_index.*non-negative",
        )


if __name__ == "__main__":
    unittest.main()
