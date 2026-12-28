"""Quantization decisions are observable codes, not approximate floats."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import tempfile

import ml_dtypes
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from compiler_ir_evaluation import binary, tensor as pack
from compiler_onnx_import_check import model, tensor
import compiler_index_execution as validation

class DequantizeLinear(OpRun):
    # The pinned ReferenceEvaluator starts at DQ-19. Keep the opset-18 graph
    # intact and implement revision 13 in scalar exact arithmetic. Every scale
    # in this population is a power of two.
    op_domain = ""
    op_schema = onnx.defs.get_schema("DequantizeLinear", 18)

    def _run(self, x, scale, zero, axis=1):
        result = np.empty(x.shape, dtype=np.float32)
        for pos in np.ndindex(x.shape):
            i = () if scale.ndim == 0 else (pos[axis],)
            result[pos] = float((int(x[pos]) - int(zero[i])) * Fraction(float(scale[i])))
        return (result,)


CODES = [(np.int8, T.INT8, -128, 127), (np.uint8, T.UINT8, 0, 255),
         (np.int16, T.INT16, -32768, 32767), (np.uint16, T.UINT16, 0, 65535),
         (ml_dtypes.int4, T.INT4, -8, 7), (ml_dtypes.uint4, T.UINT4, 0, 15)]


def sample(version, recipe, dtype, code, lo, hi):
    scales = np.array([1, .5, 2, .25, 4], np.float32)
    z = 3 if lo < 0 else 5
    attr = {}
    if recipe == "scalar":
        scale, zero = np.asarray(.5, np.float32), np.asarray(z, dtype)
    elif recipe == "axis":
        attr = {"axis": -1}
        scale = scales
        zero = np.asarray([z, z+1, z-1, z+2, z-2], dtype)
    else:
        attr = {"axis": 1, "block_size": 3}
        scale = np.asarray([[2, .5], [.5, .25], [.25, 1]], np.float32)
        zero = np.asarray([[z, z+1], [z+2, z-2], [z-1, z]], dtype)
    full = lambda a: np.repeat(a, 3, 1)[:, :5] if recipe == "block" else a
    delta = np.array([[-70000., -3.5, -2.5, -1.5, -.5], [.5, 1.5, 2.5, 3.5, 70000.],
                      [0, 1.4999999, 1.5000001, -2.5000002, 127.5]], np.float32)
    x = delta * full(scale)
    bias = np.zeros((1, 5), np.float32)
    side = np.array([17], np.float32)
    feeds = dict(x=x, bias=bias, scale=scale, zero=zero, side=side)
    calls = [h.make_node("Add", ["x", "bias"], ["pre"]),
             h.make_node("QuantizeLinear", ["pre", "scale", "zero"], ["q"], **attr),
             h.make_node("DequantizeLinear", ["q", "scale", "zero"], ["dq"], **attr),
             h.make_node("Add", ["side", "side"], ["twice"])]
    source = model(calls,
                   [tensor(k, v.shape, code if k == "zero" else T.FLOAT) for k, v in feeds.items()],
                   [tensor("dq", x.shape), tensor("q", x.shape, code), tensor("twice", [1])], version=version)
    onnx.checker.check_model(source, full_check=True)
    pre = x + bias
    codes = np.clip(np.rint(pre / full(scale)).astype(np.int64) + full(zero).astype(np.int64), lo, hi).astype(dtype)
    deq = (codes.astype(np.float32) - full(zero).astype(np.float32)) * full(scale)
    expected = [deq, codes, side + side]
    ref = ReferenceEvaluator(source, new_ops=[DequantizeLinear] if version == 18 else []).run(None, feeds)
    for a, b in zip(ref, expected, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
    text, bc = binary(args, source.SerializeToString(deterministic=True))
    name = f"{version}-{recipe}-{np.dtype(dtype).name}"
    validation.compare(name, bc, feeds.values(), [("Add", [pre]), ("QuantizeLinear", [codes]),
                                                  ("DequantizeLinear", [deq]), ("Add", [side + side])], expected)
    row = validation.rows[-1]
    expected_policy = [(i, "exact" if i in (3, 6) else "strict", i not in (4, 7, 8)) for i in range(9)]
    observed = [(int(i), mode, sensitive == "true") for mode, sensitive, i in re.findall(
        r'{mode = "(\w+)", sensitive = (true|false), value = (\d+) : i64}', text)]
    row.update(policy=expected_policy, observed_policy=observed)
    row["matched"] &= expected_policy == observed
    for key, old, new in [("rounding", 'rounding = "nearest-even"', 'rounding = "toward-zero"'),
                          ("saturation", 'saturate = true', 'saturate = false'),
                          ("sensitive", 'sensitive = true, value = 0', 'sensitive = false, value = 0')]:
        good = False
        if old in text:
            p = subprocess.run([args.opt], input=text.replace(old, new, 1), text=True, capture_output=True)
            good = p.returncode == 1 and "stale semantic facts" in p.stderr
        row[key] = good
        row["matched"] &= good


def run_direct(bc, feeds):
    ir1_bc = subprocess.check_output([args.opt, "--tsp-structure", "--emit-bytecode"], input=bc)
    with tempfile.TemporaryDirectory() as tmp:
        fpath = Path(tmp) / "feeds.json"
        fpath.write_text(json.dumps([pack(v) for v in feeds]))
        p0 = subprocess.run([args.evaluator, str(fpath), "."], input=bc, capture_output=True)
        p1 = subprocess.run([args.evaluator, str(fpath), "."], input=ir1_bc, capture_output=True)
    if p0.returncode != 0 or p1.returncode != 0:
        raise AssertionError(
            f"evaluator failed: ir0={p0.returncode}:{p0.stderr.decode(errors='replace')[:240]} "
            f"ir1={p1.returncode}:{p1.stderr.decode(errors='replace')[:240]}"
        )
    d0, d1 = json.loads(p0.stdout), json.loads(p1.stdout)
    if d0["outputs"] != d1["outputs"]:
        raise AssertionError("IR-0 vs IR-1 quantization output divergence")
    return d0["outputs"]


def check_behavioral_boundaries():
    # Non-power-of-two float32, float16, bfloat16 (including cases where f32 widening flips tie),
    # 1-ULP boundary perturbation across half-to-even ties, and int32 QuantizeLinear/DequantizeLinear.
    cases = [
        ("f32-nonpow2-boundary",
         np.array([0.45, float(np.nextafter(np.float32(0.45), np.float32(1.0))),
                   float(np.nextafter(np.float32(0.45), np.float32(0.0))), 0.75, 0.3], np.float32),
         np.asarray(0.3, np.float32), np.asarray(0, np.int8), T.FLOAT, T.INT8,
         np.float16, np.asarray(0, np.int8), False),
        ("f16-tie-sensitivity",
         np.array([0.45, 2.25, 2.55078125], np.float16),
         np.asarray(0.3, np.float16), np.asarray(0, np.int8), T.FLOAT16, T.INT8,
         np.float16, np.asarray(0, np.int8), True),
        ("bf16-tie-sensitivity",
         np.array([3.453125, 4.65625, 5.25], ml_dtypes.bfloat16),
         np.asarray(0.3, ml_dtypes.bfloat16), np.asarray(0, np.int8), T.BFLOAT16, T.INT8,
         ml_dtypes.bfloat16, np.asarray(0, np.int8), True),
        ("int32-scale-quant",
         np.array([15, -5, 3, 7], np.int32),
         np.asarray(2, np.int32), np.asarray(0, np.int8), T.INT32, T.INT8,
         np.int32, np.asarray(0, np.int8), False),
    ]
    for cid, x, scale, zero, x_code, q_code, _, _, do_dequant in cases:
        nodes = [h.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"])]
        in_info = [tensor("x", x.shape, x_code), tensor("scale", [], x_code), tensor("zero", [], q_code)]
        out_info = [tensor("q", x.shape, q_code)]
        if do_dequant:
            nodes.append(h.make_node("DequantizeLinear", ["q", "scale", "zero"], ["dq"]))
            out_info.append(tensor("dq", x.shape, x_code))
        g = model(nodes, in_info, out_info, version=21)
        onnx.checker.check_model(g, full_check=True)
        feeds_dict = dict(x=x, scale=scale, zero=zero)
        expected = ReferenceEvaluator(g).run(None, feeds_dict)
        _, bc = binary(args, g.SerializeToString(deterministic=True))
        got = run_direct(bc, [x, scale, zero])
        want = [pack(v) for v in expected]
        if got != want:
            raise AssertionError(f"QuantizeLinear mismatch for {cid}: expected {want}, got {got}")

    # Direct DequantizeLinear int32 code + non-power-of-two scale.
    dq_x = np.array([100000001, -5, 3, 7], np.int32)
    dq_s = np.asarray(0.3, np.float32)
    dq_z = np.asarray(1, np.int32)
    g_dq = model([h.make_node("DequantizeLinear", ["x", "s", "z"], ["y"])],
                 [tensor("x", [4], T.INT32), tensor("s", [], T.FLOAT), tensor("z", [], T.INT32)],
                 [tensor("y", [4], T.FLOAT)], version=21)
    onnx.checker.check_model(g_dq, full_check=True)
    dq_expected = ReferenceEvaluator(g_dq).run(None, dict(x=dq_x, s=dq_s, z=dq_z))
    _, dq_bc = binary(args, g_dq.SerializeToString(deterministic=True))
    if run_direct(dq_bc, [dq_x, dq_s, dq_z]) != [pack(v) for v in dq_expected]:
        raise AssertionError("DequantizeLinear(int32) mismatch against ONNX reference")

    # Real 1-ULP boundary flip in float32 around half-to-even tie (x = 1.5 * 0.5 = 0.75 vs nextafter).
    # Choose non-pow-of-two scale s = 3.0 and tie 1.5 * 3.0 = 4.5 (even->2? 4.5/3.0 = 1.5 -> 2).
    s = np.asarray(3.0, np.float32)
    tie = np.float32(4.5)
    above = np.nextafter(tie, np.float32(10.0))
    below = np.nextafter(tie, np.float32(0.0))
    # For scale 3.0: (tie / 3.0) == 1.5 -> rint = 2; (below / 3.0) < 1.5 -> rint = 1!
    g_flip = model([h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])],
                   [tensor("x", [3], T.FLOAT), tensor("s", [], T.FLOAT), tensor("z", [], T.INT8)],
                   [tensor("q", [3], T.INT8)], version=21)
    _, flip_bc = binary(args, g_flip.SerializeToString(deterministic=True))
    vec = np.array([below, tie, above], np.float32)
    ref_flip = ReferenceEvaluator(g_flip).run(None, dict(x=vec, s=s, z=np.asarray(0, np.int8)))
    got_flip = run_direct(flip_bc, [vec, s, np.asarray(0, np.int8)])
    if got_flip != [pack(v) for v in ref_flip]:
        raise AssertionError("1-ULP tie perturbation QuantizeLinear mismatch")
    codes = np.frombuffer(bytes.fromhex(got_flip[0]["bytes"]), dtype=np.int8)
    if list(codes) != [1, 2, 2]:
        raise AssertionError(f"1-ULP boundary failed to distinguish tie from below: {codes.tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--evaluator", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    validation.args, validation.rows = args, []
    for v in (18, 21):
        for recipe in (("scalar", "axis") if v == 18 else ("scalar", "axis", "block")):
            for spec in CODES[:2 if v == 18 else len(CODES)]:
                sample(v, recipe, *spec)
    rows = validation.rows
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    check_behavioral_boundaries()
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 22:
        raise AssertionError(f"{len(bad)} missing or incorrect code, policy or decision checks: {bad[:3]}")
