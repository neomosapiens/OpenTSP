"""Verify org.opentsp AllReduce/ReduceScatter maxNum semantics bit-exact across oracle == IR-0 == IR-1 == Device ISS.

Independent oracle: opentsp_reference.numerics.fp_max (tspc/docs/numerics/README.md, tspc/docs/collectives/README.md):
  - both NaN (quiet or signaling) -> canonical qNaN (f32: 0x7fc00000, f16: 0x7e00)
  - one NaN (quiet or signaling) -> the other operand
  - max(-0, +0) = +0
  - infinities and subnormals preserved
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

ARGS = None


def _resolve_tool(cli_val: str | None, flag_name: str, env_name: str, expected_name: str) -> pathlib.Path:
    raw = cli_val if cli_val is not None else os.environ.get(env_name)
    if not raw or not str(raw).strip():
        raise RuntimeError(
            f"Missing required tool selector for {expected_name}: pass {flag_name} or set {env_name}"
        )
    p = pathlib.Path(raw)
    if not p.is_absolute():
        raise RuntimeError(
            f"Tool selector for {expected_name} ({flag_name}/{env_name}) must be an absolute path, got {raw!r}"
        )
    real = p.resolve(strict=True)
    if not real.is_file() or not os.access(real, os.X_OK):
        raise RuntimeError(f"Tool {expected_name} at {real} is not an executable file")
    if real.name != expected_name:
        raise RuntimeError(
            f"Tool selector {flag_name}/{env_name} resolved to {real.name!r}, expected {expected_name!r}"
        )
    return real


def _resolve_tools(
    driver: str | None = None,
    opt: str | None = None,
    ir_check: str | None = None,
) -> argparse.Namespace:
    resolved = {
        "driver": _resolve_tool(driver, "--driver", "TSPC_IMPORT", "tspc-import"),
        "opt": _resolve_tool(opt, "--opt", "TSPC_OPT", "tspc-opt"),
        "ir_check": _resolve_tool(ir_check, "--ir-check", "TSPC_IR_CHECK", "tspc-ir-check"),
    }
    parents = {p.parent for p in resolved.values()}
    if len(parents) != 1:
        detail = ", ".join(f"{k}={v}" for k, v in resolved.items())
        raise RuntimeError(f"Tool snapshot mismatch (expected same bin directory): {detail}")
    return argparse.Namespace(**{k: str(v) for k, v in resolved.items()})


def _get_tools() -> argparse.Namespace:
    if ARGS is None:
        return _resolve_tools()
    return _resolve_tools(ARGS.driver, ARGS.opt, ARGS.ir_check)


def _fp_max_bits(a: int, b: int, width: int) -> int:
    """Independent pure-integer IEEE binary16/binary32 fp_max matching opentsp_reference.numerics.fp_max."""
    exp_bits = 5 if width == 16 else 8
    man_bits = 10 if width == 16 else 23
    sign_mask = 1 << (width - 1)
    exp_mask = ((1 << exp_bits) - 1) << man_bits
    man_mask = (1 << man_bits) - 1
    cnan = exp_mask | (1 << (man_bits - 1))  # f16: 0x7e00, f32: 0x7fc00000

    def is_nan(v: int) -> bool:
        return (v & exp_mask) == exp_mask and (v & man_mask) != 0

    def is_zero(v: int) -> bool:
        return (v & ~sign_mask) == 0

    na, nb = is_nan(a), is_nan(b)
    if na and nb:
        return cnan
    if na:
        return b
    if nb:
        return a
    if is_zero(a) and is_zero(b):
        return a if (a & sign_mask) == 0 else b
    # Signed magnitude -> total order integer key for non-NaN non-zero equality
    sa = (a & sign_mask) != 0
    sb = (b & sign_mask) != 0
    ka = -(a & ~sign_mask) if sa else (a & ~sign_mask)
    kb = -(b & ~sign_mask) if sb else (b & ~sign_mask)
    return a if ka >= kb else b


def _reduce_bits(vals: list[int], width: int, tree: str) -> int:
    if tree == "linear":
        acc = vals[0]
        for v in vals[1:]:
            acc = _fp_max_bits(acc, v, width)
        return acc
    cur = list(vals)
    while len(cur) > 1:
        nxt = [_fp_max_bits(cur[i], cur[i + 1], width) if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
        cur = nxt
    return cur[0]


def _make_allreduce(vals: list[int], dt_np, dt_onnx, *, tree: str = "balanced", embedded: bool = False):
    n = len(vals)
    u = np.uint32 if dt_np == np.float32 else np.uint16
    in_infos = [h.make_tensor_value_info(f"x{i}", dt_onnx, [4]) for i in range(n)]
    ar_outs = [f"a{i}" if embedded else f"y{i}" for i in range(n)]
    nodes = [h.make_node("AllReduce", [f"x{i}" for i in range(n)], ar_outs, domain="org.opentsp",
                         ranks=list(range(n)), kind="max", tree=tree)]
    if embedded:
        nodes.extend(h.make_node("Identity", [f"a{i}"], [f"y{i}"]) for i in range(n))
    out_infos = [h.make_tensor_value_info(f"y{i}", dt_onnx, [4]) for i in range(n)]
    g = h.make_graph(nodes, "ar_max", in_infos, out_infos)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)])
    m.ir_version = 9
    feeds = {f"x{i}": np.array([v] * 4, dtype=u).view(dt_np) for i, v in enumerate(vals)}
    return m, feeds


def _make_reducescatter(vals: list[int], dt_np, dt_onnx, *, tree: str = "balanced"):
    n = len(vals)
    assert n == 2
    u = np.uint32 if dt_np == np.float32 else np.uint16
    in_infos = [h.make_tensor_value_info(f"x{i}", dt_onnx, [4]) for i in range(n)]
    out_infos = [h.make_tensor_value_info("y0", dt_onnx, [4])]
    node = h.make_node("ReduceScatter", ["x0", "x1"], ["y0"], domain="org.opentsp",
                       ranks=[0, 1], counts=[1, 0], kind="max", tree=tree)
    g = h.make_graph([node], "rs_max", in_infos, out_infos)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)])
    m.ir_version = 9
    feeds = {f"x{i}": np.array([v] * 4, dtype=u).view(dt_np) for i, v in enumerate(vals)}
    return m, feeds


def _enc(a: np.ndarray) -> dict:
    return {"dtype": a.dtype.name, "shape": list(a.shape), "bytes": a.tobytes().hex()}


def _run_ir(m, feeds: dict[str, np.ndarray], *, level: int, mode: str = "mandatory") -> bytes:
    tools = _get_tools()
    imp = subprocess.run([tools.driver, "--format=onnx"], input=m.SerializeToString(), capture_output=True, check=True).stdout
    opt_flags = ["--tsp-semantics"] if level == 0 else ["--tsp-semantics", "--tsp-structure"]
    st = subprocess.run([tools.opt, *opt_flags], input=imp, capture_output=True, check=True).stdout
    bc = subprocess.run([tools.opt, "--emit-bytecode"], input=st, capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as td:
        fp = pathlib.Path(td) / "feeds.json"
        fp.write_text(json.dumps([_enc(v) for v in feeds.values()]))
        env = dict(os.environ)
        if level == 1:
            env["TSPC_CHECK_MODE"] = mode
            env["TSPC_CHECK_TRAP"] = "1" if mode == "mandatory" else "0"
        p = subprocess.run([tools.ir_check, str(fp), "."], input=bc, capture_output=True, check=True, env=env)
        d = json.loads(p.stdout)
        return bytes.fromhex(d["outputs"][0]["bytes"])


def _run_iss(m, feeds: dict[str, np.ndarray], *, profile: str) -> bytes:
    n = len(feeds)
    with tempfile.TemporaryDirectory() as td:
        cfg = DeploymentConfig(profile=profile, optimize=False, ranks=n, binding=tuple(range(n)))
        dep = compile_onnx(m, work_dir=pathlib.Path(td) / "w", config=cfg)
        with load(dep) as live:
            res = live.invoke(feeds)
            return res.outputs["y0"].tobytes()


class CollectiveMaxNumTest(unittest.TestCase):
    def _assert_all_match(self, name, m, feeds, exp_bits, dt_np, *, profile="mini", check_iss=True):
        u = np.uint32 if dt_np == np.float32 else np.uint16
        exp_bytes = np.array([exp_bits] * 4, dtype=u).view(dt_np).tobytes()
        ir0 = _run_ir(m, feeds, level=0)
        ir1_m = _run_ir(m, feeds, level=1, mode="mandatory")
        ir1_s = _run_ir(m, feeds, level=1, mode="selected")
        self.assertEqual(ir0, exp_bytes, f"{name}: IR-0 {ir0.hex()} != oracle {exp_bytes.hex()}")
        self.assertEqual(ir1_m, exp_bytes, f"{name}: IR-1(mandatory) {ir1_m.hex()} != oracle {exp_bytes.hex()}")
        self.assertEqual(ir1_s, exp_bytes, f"{name}: IR-1(selected) {ir1_s.hex()} != oracle {exp_bytes.hex()}")
        if check_iss:
            iss = _run_iss(m, feeds, profile=profile)
            self.assertEqual(iss, exp_bytes, f"{name}/{profile}: ISS {iss.hex()} != oracle {exp_bytes.hex()}")

    def test_f32_allreduce_maxnum_matrix(self):
        cases = [
            ("qnan_can_vs_3", [0x7fc00000, 0x40400000]),
            ("3_vs_qnan_can", [0x40400000, 0x7fc00000]),
            ("qnan_pay_vs_3", [0x7fc01234, 0x40400000]),
            ("3_vs_qnan_pay", [0x40400000, 0x7fc01234]),
            ("qnan1_vs_qnan2", [0x7fc01234, 0x7fc05678]),
            ("qnan2_vs_qnan1", [0x7fc05678, 0x7fc01234]),
            ("snan_vs_3", [0x7f800001, 0x40400000]),
            ("3_vs_snan", [0x40400000, 0x7f800001]),
            ("neg0_vs_pos0", [0x80000000, 0x00000000]),
            ("pos0_vs_neg0", [0x00000000, 0x80000000]),
            ("ninf_vs_qnan", [0xff800000, 0x7fc01234]),
            ("pinf_vs_qnan", [0x7f800000, 0x7fc01234]),
            ("sub_vs_pos0", [0x00000001, 0x00000000]),
            ("sub_vs_qnan", [0x00000001, 0x7fc01234]),
        ]
        for nm, vals in cases:
            with self.subTest(case=nm):
                m, feeds = _make_allreduce(vals, np.float32, T.FLOAT)
                exp = _reduce_bits(vals, 32, "balanced")
                self._assert_all_match(nm, m, feeds, exp, np.float32, profile="mini")

    def test_f32_ref_profile_and_embedded(self):
        for nm, vals, emb in [
            ("ref_qnan_3", [0x7fc01234, 0x40400000], False),
            ("ref_3_qnan", [0x40400000, 0x7fc01234], True),
            ("ref_qnan_qnan", [0x7fc01234, 0x7fc05678], False),
            ("ref_snan_3", [0x7f800001, 0x40400000], True),
        ]:
            with self.subTest(case=nm):
                m, feeds = _make_allreduce(vals, np.float32, T.FLOAT, embedded=emb)
                exp = _reduce_bits(vals, 32, "balanced")
                self._assert_all_match(nm, m, feeds, exp, np.float32, profile="ref")

    def test_f32_reducescatter_and_4rank_trees(self):
        for nm, vals in [
            ("rs_qnan_3", [0x7fc01234, 0x40400000]),
            ("rs_3_qnan", [0x40400000, 0x7fc01234]),
            ("rs_qnan_qnan", [0x7fc01234, 0x7fc05678]),
        ]:
            with self.subTest(case=nm):
                m, feeds = _make_reducescatter(vals, np.float32, T.FLOAT)
                exp = _reduce_bits(vals, 32, "balanced")
                self._assert_all_match(nm, m, feeds, exp, np.float32, profile="mini")
        for tree in ("balanced", "linear"):
            vals = [0x7fc01234, 0x7fc05678, 0x40000000, 0x40400000]  # [qnan1, qnan2, 2.0, 3.0] -> 3.0 under BOTH trees!
            with self.subTest(tree=tree):
                m, feeds = _make_allreduce(vals, np.float32, T.FLOAT, tree=tree)
                exp = _reduce_bits(vals, 32, tree)
                self._assert_all_match(f"4r_{tree}", m, feeds, exp, np.float32, profile="mini")

    def test_f16_allreduce_maxnum_matrix(self):
        cases = [
            ("f16_qnan_pay_vs_3", [0x7e34, 0x4200]),
            ("f16_3_vs_qnan_pay", [0x4200, 0x7e34]),
            ("f16_qnan1_vs_qnan2", [0x7e11, 0x7e22]),
            ("f16_snan_vs_3", [0x7c01, 0x4200]),
            ("f16_3_vs_snan", [0x4200, 0x7c01]),
            ("f16_neg0_vs_pos0", [0x8000, 0x0000]),
            ("f16_sub_vs_qnan", [0x0001, 0x7e34]),
        ]
        for nm, vals in cases:
            with self.subTest(case=nm):
                m, feeds = _make_allreduce(vals, np.float16, T.FLOAT16)
                exp = _reduce_bits(vals, 16, "balanced")
                self._assert_all_match(nm, m, feeds, exp, np.float16, profile="mini")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", default=None)
    ap.add_argument("--opt", default=None)
    ap.add_argument("--ir-check", default=None)
    cli, rest = ap.parse_known_args()
    ARGS = _resolve_tools(cli.driver, cli.opt, cli.ir_check)
    unittest.main(argv=[sys.argv[0], *rest])
