"""Operators over the element types that ONNX allows, not only the usual ones.

Expected integers come from Python integers, wrapped to the type. Expected reals come from extended precision, because
onnx.reference changes the result type of several reductions and has no answer for some types.
"""
from fractions import Fraction
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import ml_dtypes as ml
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from compiler_ir_evaluation import tensor as pack
from tspc import pipeline
from tspc.contracts import DeploymentConfig
from tspc.deployment import load

INTEGERS = (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64)
AXES = nh.from_array(np.array([1], np.int64), "axes")


def wrap(value, dtype):
    bits = np.dtype(dtype).itemsize * 8
    value = int(value) % (1 << bits)
    return value - (1 << bits) if np.dtype(dtype).kind == "i" and value >> (bits - 1) else value


def ints(rows, dtype):
    out = np.empty(np.shape(rows), dtype)
    for index in np.ndindex(out.shape):
        value = rows
        for i in index:
            value = value[i]
        out[index] = wrap(value, dtype)
    return out


def rows_of(array):
    return [[int(v) for v in row] for row in array]


def extended(array):
    """The exact values in a type with more digits than binary64."""
    return np.asarray(array).astype(np.float64).astype(np.longdouble)


def error(got, want, scale=None):
    """The largest difference in units of the last place of the result, or of `scale`. Special values must agree in
    kind and sign."""
    got, want = np.asarray(got), np.asarray(want)
    wide, exact = extended(got), want.astype(np.longdouble)
    finite = np.isfinite(exact)
    if (np.isnan(wide) != np.isnan(exact)).any() or (wide[np.isinf(exact)] != exact[np.isinf(exact)]).any():
        return math.inf
    if not np.isfinite(wide[finite]).all():
        return math.inf
    info = ml.finfo(got.dtype)
    size = np.abs(exact) if scale is None else np.broadcast_to(scale, exact.shape)
    unit = np.maximum(size[finite], np.longdouble(info.smallest_normal)) * np.longdouble(info.eps)
    return float((np.abs(wide[finite] - exact[finite]) / unit).max(initial=0))


class OperatorTypes(unittest.TestCase):
    def check(self, nodes, feeds, expected, version, constants=(), units=0, device=True, scale=None):
        """IR-0, IR-1 and the public device path in both modes on both machines."""
        def port(name, array):
            return h.make_tensor_value_info(name, h.np_dtype_to_tensor_dtype(np.asarray(array).dtype), np.shape(array))

        def compare(name, got, want, where):
            self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape), (name, where))
            if want.dtype.kind in "iub":
                self.assertEqual(got.tobytes(), want.tobytes(), (name, where, got, want))
            else:
                exact = reals.get(name, want)
                self.assertLessEqual(error(got, exact, scale), units, (name, where, got, exact))

        reals = {k: v[0] for k, v in expected.items() if isinstance(v, tuple)}  # (extended result, element type)
        expected = {k: v[0].astype(np.float64).astype(v[1]) if isinstance(v, tuple) else v for k, v in expected.items()}
        graph = h.make_graph(nodes, "types", [port(k, v) for k, v in feeds.items()],
                             [port(k, v) for k, v in expected.items()], list(constants))
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feed = root / "feeds.json"
            feed.write_text(json.dumps([pack(v) for v in feeds.values()]))
            level = subprocess.check_output([os.environ["TSPC_IMPORT"], "--format=onnx"], input=model.SerializeToString())
            for flag in ("--tsp-semantics", "--tsp-structure"):
                level = subprocess.check_output([os.environ["TSPC_OPT"], flag, "--emit-bytecode"], input=level)
                seen = json.loads(subprocess.check_output([os.environ["TSPC_IR_CHECK"], str(feed), "."], input=level))
                for (name, want), item in zip(expected.items(), seen["outputs"], strict=True):
                    got = np.frombuffer(bytes.fromhex(item["bytes"]), want.dtype).reshape(want.shape)
                    compare(name, got, want, flag)
            native = pipeline.compile_group
            for profile in ("mini", "ref") if device else ():
                for merge in (False, True):
                    group = partial(lambda ir0, target, tools, opts, merge: native(
                        ir0, target, tools, dict(opts, merge=merge)), merge=merge)
                    with patch.object(pipeline, "compile_group", side_effect=group):
                        built = pipeline.compile_onnx(model, work_dir=root / f"{profile}{merge}",
                                                      config=DeploymentConfig(profile=profile))
                    with load(built) as handle:
                        outputs = handle.invoke(feeds).outputs
                    for name, want in expected.items():
                        compare(name, outputs[name], want, (profile, merge))

    def check_many(self, nodes, cases, version, constants=(), device=True):
        """Compile one unchanged graph once per mode/profile and run multiple feeds with per-feed numeric gates."""
        def port(name, array):
            return h.make_tensor_value_info(name, h.np_dtype_to_tensor_dtype(np.asarray(array).dtype), np.shape(array))

        def compare(name, got, want, exact, scale, units, where):
            self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape), (name, where))
            if want.dtype.kind in "iub":
                self.assertEqual(got.tobytes(), want.tobytes(), (name, where, got, want))
            else:
                self.assertLessEqual(error(got, exact, scale), units, (name, where, got, exact))

        def normalize_expected(expected):
            reals = {k: v[0] for k, v in expected.items() if isinstance(v, tuple)}
            mats = {k: v[0].astype(np.float64).astype(v[1]) if isinstance(v, tuple) else v for k, v in expected.items()}
            return reals, mats

        first_feeds, first_exp = cases[0][1], normalize_expected(cases[0][2])[1]
        graph = h.make_graph(nodes, "types", [port(k, v) for k, v in first_feeds.items()],
                             [port(k, v) for k, v in first_exp.items()], list(constants))
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)], ir_version=8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            level = subprocess.check_output([os.environ["TSPC_IMPORT"], "--format=onnx"], input=model.SerializeToString())
            for flag in ("--tsp-semantics", "--tsp-structure"):
                level = subprocess.check_output([os.environ["TSPC_OPT"], flag, "--emit-bytecode"], input=level)
                for tag, feeds, expected, gates in cases:
                    reals, mats = normalize_expected(expected)
                    feed = root / f"feeds_{tag}.json"
                    feed.write_text(json.dumps([pack(v) for v in feeds.values()]))
                    seen = json.loads(subprocess.check_output([os.environ["TSPC_IR_CHECK"], str(feed), "."], input=level))
                    for (name, want), item in zip(mats.items(), seen["outputs"], strict=True):
                        got = np.frombuffer(bytes.fromhex(item["bytes"]), want.dtype).reshape(want.shape)
                        for units, scale in gates:
                            compare(name, got, want, reals.get(name, want), scale, units, (tag, flag, units))
            native = pipeline.compile_group
            for profile in ("mini", "ref") if device else ():
                for merge in (False, True):
                    group = partial(lambda ir0, target, tools, opts, merge: native(
                        ir0, target, tools, dict(opts, merge=merge)), merge=merge)
                    with patch.object(pipeline, "compile_group", side_effect=group):
                        built = pipeline.compile_onnx(model, work_dir=root / f"{profile}{merge}",
                                                      config=DeploymentConfig(profile=profile))
                    with load(built) as handle:
                        for tag, feeds, expected, gates in cases:
                            reals, mats = normalize_expected(expected)
                            outputs = handle.invoke(feeds).outputs
                            for name, want in mats.items():
                                for units, scale in gates:
                                    compare(name, outputs[name], want, reals.get(name, want), scale, units,
                                            (tag, profile, merge, units))

    def test_01_hardmax_flattens_before_opset_13(self):
        x = np.random.default_rng(0).permutation(24).reshape(2, 3, 4).astype(np.float32)
        for version in (9, 11, 12):
            nodes, expected = [], {}
            for axis in (0, 1, 2) if version < 11 else (0, 1, 2, -1, -2, -3):
                first = axis % 3
                flat = x.reshape(math.prod(x.shape[:first]), -1)
                name = f"y{first}{axis < 0:d}"
                nodes.append(h.make_node("Hardmax", ["x"], [name], axis=axis))
                expected[name] = np.eye(flat.shape[1], dtype=np.float32)[flat.argmax(1)].reshape(x.shape)
            with self.subTest(version=version):
                self.check(nodes, dict(x=x), expected, version)

    def test_02_integers(self):
        for dtype in INTEGERS:
            info = np.iinfo(dtype)
            lo, hi = int(info.min), int(info.max)
            x = ints([[lo, 3, 7, hi], [hi - 1, 9, lo + 1, 100]], dtype)
            rows = rows_of(x)
            nodes = [h.make_node("Sign", ["x"], ["sign"]), h.make_node("Shrink", ["x"], ["shrink"], lambd=6.5, bias=2.5),
                     h.make_node("Shrink", ["x"], ["inward"], lambd=-1.0, bias=-3.0),
                     h.make_node("ArgMax", ["x"], ["top"], axis=1), h.make_node("ArgMin", ["x"], ["bottom"], axis=0),
                     h.make_node("ArgMax", ["tied"], ["last"], axis=1, select_last_index=1)]
            tied = ints([[5, 9, 9, 1], [2, 2, 2, 2]], dtype)

            def shrink(v, limit, bias):
                return math.trunc(v + bias) if v < -limit else math.trunc(v - bias) if v > limit else 0

            expected = dict(
                sign=ints([[(v > 0) - (v < 0) for v in row] for row in rows], dtype),
                shrink=ints([[shrink(v, Fraction(13, 2), Fraction(5, 2)) for v in row] for row in rows], dtype),
                inward=ints([[shrink(v, Fraction(-1), Fraction(-3)) for v in row] for row in rows], dtype),
                top=np.array([[row.index(max(row))] for row in rows], np.int64),
                bottom=np.array([[min((0, 1), key=lambda i: rows[i][j]) for j in range(4)]], np.int64),
                last=np.array([[2], [3]], np.int64))
            for name, pick in (("ReduceMax", max), ("ReduceMin", min)) if info.bits != 16 else ():
                nodes.append(h.make_node(name, ["x", "axes"], [name]))
                nodes.append(h.make_node(name, ["none", "axes"], [name + "Empty"]))
                expected[name] = ints([[pick(row)] for row in rows], dtype)
                expected[name + "Empty"] = ints([[lo if pick is max else hi]] * 2, dtype)
            feeds = dict(x=x, tied=tied)
            if info.bits != 16:
                feeds["none"] = np.empty((2, 0), dtype)
            with self.subTest(dtype=dtype.__name__):
                self.check(nodes, feeds, expected, 20, [AXES] if info.bits != 16 else [])

    def accumulate(self, dtype):
        info = np.iinfo(dtype)
        lo, hi = int(info.min), int(info.max)
        x = ints([[hi, 3, hi - 6, 11], [lo + 5, 9, lo + 2, 101]], dtype)
        small = ints([[30, 3, 7, 12], [1, 0, 2, 40]], dtype)
        other = ints([[3, -1 if lo else 4], [hi, 2], [5, 6], [7, hi - 1]], dtype)
        rows, few, right = rows_of(x), rows_of(small), rows_of(other)
        product = [[sum(a * b for a, b in zip(row, column)) for column in zip(*right)] for row in rows]

        def reduce(function, source=rows):
            return ints([[function(row)] for row in source], dtype)

        def mean(row):
            total = wrap(sum(row), np.int64 if lo else np.uint64)
            return math.trunc(Fraction(total, len(row)))

        expected = {
            "ReduceSum": reduce(sum), "ReduceProd": reduce(math.prod), "ReduceMean": reduce(mean),
            "ReduceL1": reduce(lambda row: sum(map(abs, row))),
            "ReduceSumSquare": reduce(lambda row: sum(v * v for v in row)),
            "ReduceL2": reduce(lambda row: math.isqrt(sum(v * v for v in row)), few),
            "ReduceLogSum": reduce(lambda row: int(math.log(sum(row))), few),
            "ReduceLogSumExp": reduce(lambda row: int(max(row) + math.log(sum(math.exp(v - max(row)) for v in row))), few),
            "cumulative": ints([[sum(row[:i + 1]) for i in range(4)] for row in rows], dtype),
            "prelu": ints([[v * -3 if v < 0 else v for v in row] for row in rows], dtype),
            "matmul": ints(product, dtype),
            "gemm": ints([[v + 5 for v in row] for row in product], dtype),
            "scaled": ints([[math.trunc(Fraction(sum(a * b for a, b in zip(row, column)), 2) + Fraction(5, 4))
                             for column in zip(*few)] for row in zip(*few)], dtype)}
        nodes = [h.make_node(name, ["small" if name in ("ReduceL2", "ReduceLogSum", "ReduceLogSumExp") else "x", "axes"],
                             [name]) for name in expected if name.startswith("Reduce")]
        nodes += [h.make_node("CumSum", ["x", "one"], ["cumulative"]), h.make_node("PRelu", ["x", "slope"], ["prelu"]),
                  h.make_node("MatMul", ["x", "other"], ["matmul"]),
                  h.make_node("Gemm", ["x", "other", "five"], ["gemm"]),
                  h.make_node("Gemm", ["small", "small", "five"], ["scaled"], transA=1, alpha=0.5, beta=0.25)]
        constants = [AXES, nh.from_array(np.array(1, np.int64), "one"), nh.from_array(ints([-3], dtype), "slope"),
                     nh.from_array(ints([5], dtype), "five")]
        self.check(nodes, dict(x=x, small=small, other=other), expected, 21, constants)

    def test_03_int32_accumulation_wraps(self):
        self.accumulate(np.int32)

    def test_03_uint32_accumulation_wraps(self):
        self.accumulate(np.uint32)

    def test_03_int64_accumulation_wraps(self):
        self.accumulate(np.int64)

    def test_03_uint64_accumulation_wraps(self):
        self.accumulate(np.uint64)

    def test_04_double_reductions(self):
        x = np.array([[0.1, -2.75, 3e10, 1e-3], [5.5, -0.0, 0.0, -7.25]])
        special = np.array([[1.0, np.nan, np.inf], [-np.inf, -1.0, -np.inf], [-0.5, 0.25, 0.5]])
        small = np.abs(x[:, [0, 1, 3]])
        wide, few = extended(x), extended(small)
        peak = few.max(1, keepdims=True)
        real = {
            "ReduceMean": (wide.mean(1, keepdims=True), np.float64), "ReduceL1": (np.abs(wide).sum(1, keepdims=True), np.float64),
            "ReduceL2": (np.sqrt((wide**2).sum(1, keepdims=True)), np.float64),
            "ReduceSumSquare": ((wide**2).sum(1, keepdims=True), np.float64),
            "ReduceLogSum": (np.log(few.sum(1, keepdims=True)), np.float64),
            "ReduceLogSumExp": (peak + np.log(np.exp(few - peak).sum(1, keepdims=True)), np.float64)}
        nodes = [h.make_node(name, ["small" if "Log" in name else "x", "axes"], [name]) for name in real]
        exact = dict(ReduceMax=np.array([[np.nan], [-1.0], [0.5]]), ReduceMin=np.array([[np.nan], [-np.inf], [-0.5]]),
                     ArgMax=np.array([[1], [1], [2]], np.int64), ArgMin=np.array([[1], [0], [0]], np.int64),
                     hardmax=np.array([[0.0, 0, 1, 0], [1, 0, 0, 0]]))
        nodes += [h.make_node(name, ["special", "axes"], [name]) for name in ("ReduceMax", "ReduceMin")]
        nodes += [h.make_node(name, ["special"], [name], axis=1) for name in ("ArgMax", "ArgMin")]
        nodes += [h.make_node("Hardmax", ["x"], ["hardmax"])]
        self.check(nodes, dict(x=x, special=special, small=small), {**real, **exact}, 21, [AXES], units=8)

    def test_05_normalization(self):
        x = np.random.default_rng(1).normal(size=(2, 4, 3))
        wide, epsilon = extended(x), np.longdouble(np.float32(1e-5))
        scale, bias = np.array([1.5, 0.5, 2.0, -1.0]), np.array([0.25, 0.0, -1.0, 3.0])
        gain, shift = scale[None, :, None], bias[None, :, None]

        def standard(axes, source=wide, extra=epsilon):
            mean = source.mean(axes, keepdims=True)
            return (source - mean) / np.sqrt(((source - mean)**2).mean(axes, keepdims=True) + extra)

        groups = standard((2, 3), wide.reshape(2, 2, 2, 3)).reshape(x.shape)
        squares = np.stack([(wide[:, max(0, c - 1):c + 2]**2).sum(1) for c in range(4)], 1)
        rate, beta = np.longdouble(np.float32(0.1)), np.longdouble(0.75)
        tail = x[0, 0]
        cases = {
            "InstanceNormalization": (["x", "scale", "bias"], {}, standard((2,)) * gain + shift),
            "BatchNormalization": (["x", "scale", "bias", "bias", "variance"], {},
                                   (wide - shift) / np.sqrt(gain**2 + epsilon) * gain + shift),
            "LayerNormalization": (["x", "tail"], dict(stash_type=11), standard((2,)) * tail),
            "RMSNormalization": (["x", "tail"], dict(stash_type=11),
                                 wide / np.sqrt((wide**2).mean(2, keepdims=True) + epsilon) * tail),
            "GroupNormalization": (["x", "scale", "bias"], dict(num_groups=2, stash_type=11), groups * gain + shift),
            "LRN": (["x"], dict(size=3, alpha=0.1), wide / (1 + rate / 3 * squares)**beta),
            "LpNormalization": (["x"], dict(axis=1, p=1), wide / np.abs(wide).sum(1, keepdims=True)),
        }
        constants = [nh.from_array(v, k) for k, v in dict(scale=scale, bias=bias, variance=scale**2, tail=tail).items()]
        for name, (inputs, attributes, want) in cases.items():
            with self.subTest(name):
                self.check([h.make_node(name, inputs, ["y"], **attributes)], dict(x=x), dict(y=(want, np.float64)), 23,
                           [c for c in constants if c.name in inputs], units=64)

    def test_06_centering_keeps_its_type(self):
        """The published function body of this operator is valid for FLOAT only."""
        base = np.random.default_rng(2).normal(size=(2, 3, 2)) * 4
        for dtype, units in ((np.float32, 16), (np.float16, 4), (ml.bfloat16, 4), (np.float64, 64)):
            x = base.astype(dtype)
            wide = extended(x)
            mean = wide.mean((0, 2), keepdims=True)
            want = (wide - mean) / (np.sqrt(((wide - mean)**2).mean((0, 2), keepdims=True)) + np.longdouble(1e-9))
            with self.subTest(np.dtype(dtype).name):
                self.check([h.make_node("MeanVarianceNormalization", ["x"], ["y"], axes=[0, 2])], dict(x=x),
                           dict(y=(want, dtype)), 13, units=units)

    def test_07_group_normalization_between_operators(self):
        """ONNX has no inference function for this operator. Its result needs no declared type.

        An element close to the mean of its group cancels, so the error is relative to the largest input of the group."""
        x = np.random.default_rng(3).normal(size=(1, 4, 2, 2)).astype(np.float32)
        wide = extended(x).reshape(1, 2, 2, 2, 2)
        mean = wide.mean((2, 3, 4), keepdims=True)
        deviation = np.sqrt(((wide - mean)**2).mean((2, 3, 4), keepdims=True) + np.longdouble(np.float32(1e-5)))
        normal = (wide - mean) / deviation
        scale = np.broadcast_to(np.abs(wide).max((2, 3, 4), keepdims=True) / deviation, wide.shape).reshape(x.shape)
        constants = [nh.from_array(np.full(4, v, np.float32), k) for k, v in (("scale", 1), ("bias", 0))]
        nodes = [h.make_node("GroupNormalization", ["x", "scale", "bias"], ["n"], num_groups=2), h.make_node("Neg", ["n"], ["y"])]
        self.check(nodes, dict(x=x), dict(y=(-normal.reshape(x.shape), np.float32)), 21, constants, units=4, scale=scale)
        # Also enforce the recovered prior denominator gate (<= 32) on the exact same seed-3 graph.
        self.check(nodes, dict(x=x), dict(y=(-normal.reshape(x.shape), np.float32)), 21, constants, units=32)

    def _gn_oracle(self, x, num_groups, gamma, beta, eps=1e-5):
        n, c = x.shape[0], x.shape[1]
        spatial = x.shape[2:]
        wide = extended(x).reshape(n, num_groups, c // num_groups, *spatial)
        axes = tuple(range(2, wide.ndim))
        mean = wide.mean(axes, keepdims=True)
        dev = np.sqrt(((wide - mean)**2).mean(axes, keepdims=True) + np.longdouble(np.float32(eps)))
        norm = ((wide - mean) / dev).reshape(x.shape)
        scale = np.broadcast_to(np.abs(wide).max(axes, keepdims=True) / dev, wide.shape).reshape(x.shape)
        bshape = (1, c) + (1,) * len(spatial)
        out = norm * extended(gamma).reshape(bshape) + extended(beta).reshape(bshape)
        return out, scale

    def test_10_group_normalization_offsets_and_reuse(self):
        """Compile GroupNorm->Neg once and evaluate all offset feeds + neg_offset20 with both gates (<= 32, <= 4)."""
        shape = (1, 4, 2, 2)
        ones = np.full(4, 1.0, np.float32)
        zeros = np.full(4, 0.0, np.float32)
        const_id = [nh.from_array(ones, "scale"), nh.from_array(zeros, "bias")]
        nodes_neg = [h.make_node("GroupNormalization", ["x", "scale", "bias"], ["n"], num_groups=2),
                     h.make_node("Neg", ["n"], ["y"])]
        offset_cases = []
        want20 = None
        x20 = None
        for j in (0, 10, 14, 20, 24, 30):
            base = np.float32(2.0 ** j)
            step = np.float32(2.0 ** (j - 23))
            x = (np.full(shape, base, np.float32) +
                 np.array([0, 0, 0, 0, 1, 1, 1, 1] * 2, np.float32).reshape(shape) * step)
            want, scale = self._gn_oracle(x, 2, ones, zeros)
            offset_cases.append((f"offset{j}", dict(x=x), dict(y=(-want, np.float32)), [(32, None), (4, scale)]))
            if j == 20:
                x20, want20 = x, want
                xn = -x
                wn, sn = self._gn_oracle(xn, 2, ones, zeros)
                offset_cases.append(("neg_offset20", dict(x=xn), dict(y=(-wn, np.float32)), [(32, None), (4, sn)]))
        self.check_many(nodes_neg, offset_cases, 21, const_id)
        nodes_reuse = [
            h.make_node("GroupNormalization", ["x", "scale", "bias"], ["n"], num_groups=2),
            h.make_node("Neg", ["n"], ["neg_n"]),
            h.make_node("Add", ["neg_n", "n"], ["sum_n"]),
        ]
        self.check(nodes_reuse, dict(x=x20),
                   dict(neg_n=(-want20, np.float32), sum_n=np.zeros(shape, np.float32)),
                   21, const_id, units=32)

    def test_11_group_normalization_shapes_and_tails(self):
        """Ranks (3D, 4D), groups (1, 2, 4), nontrivial scale/bias, zero variance, tiny range, and tail (17)."""
        ones = np.full(4, 1.0, np.float32)
        zeros = np.full(4, 0.0, np.float32)
        configs = [
            ("zero_var_2e20", (1, 4, 2, 2), 2, np.full((1, 4, 2, 2), np.float32(2.0 ** 20)), ones, zeros),
            ("nontrivial_affine_3d", (1, 4, 5), 2,
             (np.full((1, 4, 5), np.float32(2.0 ** 20)) +
              np.arange(20, dtype=np.float32).reshape(1, 4, 5) * np.float32(0.125)),
             np.array([1.5, -0.5, 2.0, 0.25], np.float32),
             np.array([0.25, -1.0, 0.0, 3.0], np.float32)),
            ("groups1_tail17", (1, 1, 17), 1,
             (np.full((1, 1, 17), np.float32(2.0 ** 20)) +
              np.array([0] * 9 + [1] * 8, np.float32).reshape(1, 1, 17) * np.float32(0.125)),
             np.array([2.0], np.float32),
             np.array([-0.5], np.float32)),
            ("groups4_tiny_range", (1, 4, 2, 1), 4,
             np.array([[[[1e-20], [1e-20 + 1e-27]], [[-1e20], [-1e20 + 1e13]],
                        [[0.0], [-0.0]], [[3.0], [3.0]]]], np.float32),
             ones, zeros),
        ]
        for tag, shp, ng, x, g, b in configs:
            consts = [nh.from_array(g, "scale"), nh.from_array(b, "bias")]
            want, scale = self._gn_oracle(x, ng, g, b)
            nodes = [h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=ng)]
            with self.subTest(case=tag):
                self.check_many(nodes, [(tag, dict(x=x), dict(y=(want, np.float32)), [(32, None), (4, scale)])],
                                21, consts)

    def test_12_group_normalization_dtypes_and_stash(self):
        """Float16, bfloat16, and float64 offset 2^30 vs +1 with explicit stash_type=11 vs paired default stash_type=1."""
        for dt, units_p in ((np.float16, 4), (ml.bfloat16, 4)):
            x = np.array([[[[256.0, 256.0], [256.5, 256.5]],
                           [[128.0, 128.0], [128.5, 128.5]]]], dtype=dt)
            g = np.full(2, 1.0, dtype=dt)
            b = np.full(2, 0.0, dtype=dt)
            consts = [nh.from_array(g, "scale"), nh.from_array(b, "bias")]
            want, _ = self._gn_oracle(x, 2, g, b)
            nodes = [h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=2)]
            with self.subTest(case=f"dtype_{np.dtype(dt).name}"):
                self.check(nodes, dict(x=x), dict(y=(want, dt)), 21, consts, units=units_p)
        # f64 offset 2^30 vs +1: requires stash_type=11 (DOUBLE) to preserve the +1 offset;
        # opset 21 default stash_type=1 (FLOAT) rounds input/stats through f32.
        x64 = (np.full((1, 2, 2, 2), 2.0 ** 30, np.float64) +
               np.array([[[[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [2.0, 2.0]]]], np.float64))
        g64 = np.full(2, 1.0, np.float64)
        b64 = np.full(2, 0.0, np.float64)
        consts64 = [nh.from_array(g64, "scale"), nh.from_array(b64, "bias")]
        want64_s11, _ = self._gn_oracle(x64, 2, g64, b64)
        with self.subTest(case="dtype_float64_stash11"):
            self.check([h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=2, stash_type=11)],
                       dict(x=x64), dict(y=(want64_s11, np.float64)), 21, consts64, units=32)
        want64_s1, _ = self._gn_oracle(x64.astype(np.float32), 2, g64.astype(np.float32), b64.astype(np.float32))
        with self.subTest(case="dtype_float64_stash1_default"):
            self.check([h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=2)],
                       dict(x=x64), dict(y=(want64_s1, np.float64)), 21, consts64, units=32)

    def test_13_group_normalization_stash_stages_and_v18(self):
        """Verify ONNX 1.23.2 GroupNormalization stage-1 stash_type, stage-2 X-dtype affine, and v18."""
        def gn_staged(x, num_groups, gamma, beta, stash_dt, eps=np.float32(1e-5)):
            x_u = x.astype(stash_dt).astype(np.longdouble)
            eps_u = np.asarray(eps, dtype=np.float32).astype(stash_dt).astype(np.longdouble)
            n, c = x.shape[0], x.shape[1]
            spatial = x.shape[2:]
            wide = x_u.reshape(n, num_groups, c // num_groups, *spatial)
            axes = tuple(range(2, wide.ndim))
            mean = wide.mean(axes, keepdims=True)
            dev = np.sqrt(((wide - mean)**2).mean(axes, keepdims=True) + eps_u)
            # ONNX 1.23.2 GroupNormalization-21 function body node [25]: Cast NormalizedNC from stash_type to X dtype
            # BEFORE stage-2 scale/bias affine. Use centered longdouble stats to avoid ReferenceEvaluator's raw f16
            # E[X^2]-E[X]^2 overflow (2048^2 > 65504, 4*128^2 = 65536 > 65504), while rounding normalized stage-1
            # output through stash_dt before casting to x.dtype.
            norm_t = ((wide - mean) / dev).reshape(x.shape).astype(stash_dt).astype(x.dtype)
            bshape = (1, c) + (1,) * len(spatial)
            out = (norm_t * gamma.reshape(bshape)).astype(x.dtype) + beta.reshape(bshape)
            return out.astype(x.dtype)

        # 1. f64 default stash_type=1 (FLOAT) rounds X->f32 in stage 1 (0.0), while stage-2 f64 bias preserves +1!
        x64 = (np.full((1, 2, 2, 2), 2.0 ** 30, np.float64) +
               np.array([[[[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [2.0, 2.0]]]], np.float64))
        g64 = np.array([3.5, -2.25], np.float64)
        b64 = np.array([2.0 ** 30 + 1.0, 2.0 ** 30 + 3.0], np.float64)
        want_s1_aff = gn_staged(x64, 2, g64, b64, np.float32)
        with self.subTest(case="f64_stash1_stage2_affine"):
            self.check([h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=2)],
                       dict(x=x64), dict(y=want_s1_aff), 21,
                       [nh.from_array(g64, "scale"), nh.from_array(b64, "bias")], units=0)
        # 2. f32 with stash_type=10 (FLOAT16) and stash_type=16 (BFLOAT16): rounds X & epsilon to f16/bf16 in stage 1
        x32 = np.array([[[[2048.0, 2048.0], [2049.0, 2049.0]],
                         [[128.0, 128.0], [128.5, 128.5]]]], np.float32)
        g32 = np.array([1.25, -0.75], np.float32)
        b32 = np.array([0.5, -1.5], np.float32)
        for st_code, st_dt, tag in ((10, np.float16, "f32_stash10_f16"), (16, ml.bfloat16, "f32_stash16_bf16")):
            want_low = gn_staged(x32, 2, g32, b32, st_dt)
            if st_code == 10:
                # Independent Decimal proof: f16(±0.25/sqrt(0.0625 + f16(1e-5))) == ±1.0 -> affine -0.75 / -2.25.
                exact_g1 = np.array([[-0.75, -0.75], [-2.25, -2.25]], dtype=np.float32)
                self.assertEqual(want_low[0, 1].astype(np.float32).tobytes(), exact_g1.tobytes())
                # Verify the old omitted-stash_dt rounding would fail the 32-ULP gate (strict detector).
                omitted = np.array([[-0.7500600814819336, -0.7500600814819336],
                                    [-2.2499399185180664, -2.2499399185180664]], dtype=np.float32)
                self.assertNotEqual(omitted.tobytes(), exact_g1.tobytes())
            with self.subTest(case=tag):
                self.check([h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"],
                                        num_groups=2, stash_type=st_code)],
                           dict(x=x32), dict(y=(want_low.astype(np.longdouble), np.float32)), 21,
                           [nh.from_array(g32, "scale"), nh.from_array(b32, "bias")], units=32)
        # 3. Opset 18 GroupNormalization is deprecated/source-illegal in ONNX 1.23.2: verify BOTH onnx.checker and
        # tspc-import reject it, and verify the same per-group values expanded to per-channel on valid v21 (stash_type=11).
        g18 = h.make_graph([h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=2)],
                           "gn18_deprecated",
                           [h.make_tensor_value_info("x", 11, x64.shape)],
                           [h.make_tensor_value_info("y", 11, x64.shape)],
                           [nh.from_array(g64, "scale"), nh.from_array(b64, "bias")])
        m18 = h.make_model(g18, opset_imports=[h.make_opsetid("", 18)], ir_version=8)
        with self.subTest(case="f64_opset18_deprecated_negative"):
            with self.assertRaises(onnx.checker.ValidationError):
                onnx.checker.check_model(m18, full_check=True)
            proc = subprocess.run([os.environ["TSPC_IMPORT"], "--format=onnx"],
                                  input=m18.SerializeToString(), capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("deprecated", proc.stderr.decode(errors="replace").lower())
        g64_ch = np.repeat(g64, x64.shape[1] // 2)
        b64_ch = np.repeat(b64, x64.shape[1] // 2)
        want_v21_exp = gn_staged(x64, 2, g64_ch, b64_ch, np.float64)
        with self.subTest(case="f64_v21_per_group_expanded_stash11"):
            self.check([h.make_node("GroupNormalization", ["x", "scale", "bias"], ["y"],
                                    num_groups=2, stash_type=11)],
                       dict(x=x64), dict(y=(want_v21_exp.astype(np.longdouble), np.float64)), 21,
                       [nh.from_array(g64_ch, "scale"), nh.from_array(b64_ch, "bias")], units=32)
        # 4. f32 offset20 with explicit stash_type=1 preserves GroupNorm cancellation precision (<= 32 prior, <= 4 scale)
        x20 = (np.full((1, 4, 2, 2), np.float32(2.0 ** 20), np.float32) +
               np.array([0, 0, 0, 0, 1, 1, 1, 1] * 2, np.float32).reshape(1, 4, 2, 2) * np.float32(0.125))
        ones = np.full(4, 1.0, np.float32)
        zeros = np.full(4, 0.0, np.float32)
        want20, scale20 = self._gn_oracle(x20, 2, ones, zeros)
        with self.subTest(case="f32_offset20_explicit_stash1"):
            self.check_many(
                [h.make_node("GroupNormalization", ["x", "scale", "bias"], ["n"], num_groups=2, stash_type=1),
                 h.make_node("Neg", ["n"], ["y"])],
                [("offset20_s1", dict(x=x20), dict(y=(-want20, np.float32)), [(32, None), (4, scale20)])],
                21, [nh.from_array(ones, "scale"), nh.from_array(zeros, "bias")])

    def test_08_reduction_over_no_axes(self):
        """The square, the logarithm and the magnitude still apply when noop_with_empty_axes skips the reduction."""
        x = np.array([[1.5, 2.0, 0.25], [4.0, 5.0, 6.0]], np.float32)
        whole = np.array([[3, 0, 7], [-9, 5, -6]], np.int64)
        reals = dict(ReduceL1=extended(-x) * -1, ReduceL2=extended(x), ReduceSumSquare=extended(x)**2,
                     ReduceLogSum=np.log(extended(x)), ReduceLogSumExp=extended(-x), ReduceSum=extended(-x), ReduceMax=extended(-x))
        nodes = [h.make_node("Neg", ["x"], ["n"]), h.make_node("ReduceL1", ["whole", "none"], ["l1"], noop_with_empty_axes=1),
                 h.make_node("ReduceSumSquare", ["whole"], ["squares"], noop_with_empty_axes=1)]
        nodes += [h.make_node(name, ["x" if name == "ReduceLogSum" else "n", "none"], [name], noop_with_empty_axes=1)
                  for name in reals]
        expected = {name: (value, np.float32) for name, value in reals.items()}
        self.check(nodes, dict(x=x, whole=whole), dict(expected, l1=np.abs(whole), squares=whole**2), 21,
                   [nh.from_array(np.empty(0, np.int64), "none")], units=2)

    def test_09_magnitude_of_integers(self):
        feeds, expected, nodes = {}, {}, []
        for dtype in INTEGERS:
            info, name = np.iinfo(dtype), np.dtype(dtype).name
            values = [0, 1, info.max // 2, info.max // 2 + 1, info.max, info.min, info.min + 1]
            feeds[name] = ints(values, dtype)
            expected[f"{name}_abs"] = ints([abs(v) for v in values], dtype)
            nodes.append(h.make_node("Abs", [name], [f"{name}_abs"]))
        self.check(nodes, feeds, expected, 18)


if __name__ == "__main__":
    unittest.main()
