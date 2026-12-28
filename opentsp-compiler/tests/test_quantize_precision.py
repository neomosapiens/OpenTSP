"""Quantization with integer or power-of-two scales or a stated precision, and casts that round once.

The expected values come from rational arithmetic. onnx.reference is not used, because it converts large
quotients through int32 and promotes mixed operands by NumPy rules.
"""
from fractions import Fraction
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import ml_dtypes as ml
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h

from compiler_ir_evaluation import tensor as pack
from tspc import pipeline
from tspc.contracts import DeploymentConfig
from tspc.deployment import load

REAL = {T.FLOAT: np.float32, T.FLOAT16: np.float16, T.BFLOAT16: ml.bfloat16}
# Precision in bits and least exponent of a normal number.
FORMAT = {np.float64: (53, -1022), np.float32: (24, -126), np.float16: (11, -14), ml.bfloat16: (8, -126)}
SCALE = {**REAL, T.INT32: np.int32, T.FLOAT8E8M0: ml.float8_e8m0fnu}
CODES = {T.INT8: np.int8, T.UINT8: np.uint8, T.INT16: np.int16, T.UINT16: np.uint16, T.INT4: ml.int4,
         T.UINT4: ml.uint4, T.INT2: ml.int2, T.UINT2: ml.uint2, T.FLOAT8E4M3FN: ml.float8_e4m3fn,
         T.FLOAT8E4M3FNUZ: ml.float8_e4m3fnuz, T.FLOAT8E5M2: ml.float8_e5m2, T.FLOAT8E5M2FNUZ: ml.float8_e5m2fnuz,
         T.FLOAT4E2M1: ml.float4_e2m1fn}
OPSET = 25


def rounded(value, dtype):
    """`value` to the nearest number of the type, ties to even. The cases stay inside its finite range."""
    digits, least = FORMAT[dtype]
    if not value:
        return value
    exponent = abs(value).numerator.bit_length() - abs(value).denominator.bit_length()
    exponent -= abs(value) < Fraction(2) ** exponent
    unit = Fraction(2) ** (max(exponent, least) - digits + 1)
    return round(value / unit) * unit


def exact(array):
    return [Fraction(int(v)) if array.dtype.kind in "iu" else Fraction(float(v)) for v in array.ravel()]


def whole(dtype):
    return dtype in (ml.int4, ml.uint4, ml.int2, ml.uint2) or np.dtype(dtype).kind in "iu"


def quantized(x, scale, zero, code, precision):
    """The codes for x / scale + zero, with one scale and zero point in each row."""
    integral = np.int32 in (x.dtype.type, scale.dtype.type)
    out = []
    for row, s, z in zip(x, exact(scale), zero, strict=True):
        for v in exact(row):
            if precision:
                q = rounded(rounded(v, REAL[precision]) / rounded(s, REAL[precision]), REAL[precision])
            else:
                q = rounded(v / s, np.float64) if integral else v / s
            if whole(CODES[code]):
                info = ml.iinfo(CODES[code])
                out.append(min(max(round(q) + int(z), int(info.min)), int(info.max)))
            else:
                out.append(nearest(q, CODES[code]))
    return np.array(out).astype(CODES[code]).reshape(x.shape)


def nearest(value, dtype):
    """The nearest finite member of a small float type, ties to an even code. Larger values saturate."""
    width = 4 if dtype is ml.float4_e2m1fn else 8
    codes = np.arange(1 << width, dtype=np.uint8).view(dtype) if width == 8 else np.array(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype)
    best = min(((abs(Fraction(float(c)) - abs(value)), i & 1, float(c)) for i, c in enumerate(codes)
                if np.isfinite(c) and not np.signbit(c)))
    return -best[2] if value < 0 else best[2]


def quantize_cases():
    for data in (*REAL, T.INT32):
        for scale in SCALE:
            for precision in (None, *REAL):
                if precision or T.INT32 in (data, scale) or scale == T.FLOAT8E8M0:
                    yield data, scale, precision


def operands(data, scale, precision):
    rng = np.random.default_rng(data * 100 + scale)
    limit = 2000 if T.FLOAT16 in (data, scale, precision) else 1 << 20
    x = np.array([[0, 7, -5], [3, -1, 9], *rng.integers(-40, 40, (2, 3)), rng.integers(-limit, limit, 3)])
    x = (x * (1 if data == T.INT32 else 0.375)).astype(SCALE[data])
    s = np.array([2, 1, 3, 64, 7] if scale != T.FLOAT8E8M0 else [2, 1, 0.5, 64, 4]).astype(SCALE[scale])
    return x, s


def make(nodes, inputs, outputs):
    graph = h.make_graph(nodes, "quantization", [h.make_tensor_value_info(n, t, s) for n, t, s in inputs],
                         [h.make_tensor_value_info(n, t, s) for n, t, s in outputs])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", OPSET)], ir_version=12)
    onnx.checker.check_model(model, full_check=True)
    return model


class QuantizePrecisionTests(unittest.TestCase):
    def check(self, model, feeds, expected, device=True):
        """Source, IR-0, IR-1 and the public device path give the same bytes."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feed = root / "feeds.json"
            feed.write_text(json.dumps([pack(v) for v in feeds.values()]))
            level = subprocess.check_output([os.environ["TSPC_IMPORT"], "--format=onnx"], input=model.SerializeToString())
            for flag in ("--tsp-semantics", "--tsp-structure"):
                level = subprocess.check_output([os.environ["TSPC_OPT"], flag, "--emit-bytecode"], input=level)
                seen = json.loads(subprocess.check_output([os.environ["TSPC_IR_CHECK"], str(feed), "."], input=level))
                self.assertEqual(seen["outputs"], [pack(v) for v in expected.values()], flag)
            if not device:
                return
            native = pipeline.compile_group
            for profile in ("mini", "ref"):
                for merge in (False, True):
                    group = partial(lambda ir0, target, tools, opts, merge: native(ir0, target, tools, dict(opts, merge=merge)),
                                    merge=merge)
                    with patch.object(pipeline, "compile_group", side_effect=group):
                        built = pipeline.compile_onnx(model, work_dir=root / f"{profile}{merge}",
                                                      config=DeploymentConfig(profile=profile))
                    with load(built) as handle:
                        outputs = handle.invoke(feeds).outputs
                    for name, want in expected.items():
                        self.assertEqual(outputs[name].dtype, want.dtype)
                        self.assertEqual(outputs[name].tobytes(), want.tobytes(), (profile, merge, name))

    def test_01_quantize(self):
        cases = list(quantize_cases())
        self.assertEqual(len(cases), 71)
        for index, (data, scale, precision) in enumerate(cases):
            names = [None if t is None else T.DataType.Name(t) for t in (data, scale, precision)]
            with self.subTest(data=names[0], scale=names[1], precision=names[2]):
                x, s = operands(data, scale, precision)
                attributes = dict(precision=precision) if precision else {}
                feeds, nodes, expected = {"x": x, "s": s}, {}, {}
                for code, dtype in CODES.items():
                    name = T.DataType.Name(code)
                    zero = np.array([0, 1, 1, 0, 1]) if whole(dtype) else np.zeros(5)
                    feeds["z" + name] = zero.astype(dtype)
                    nodes[name] = h.make_node("QuantizeLinear", ["x", "s", "z" + name], [name], axis=0, **attributes)
                    expected[name] = quantized(x, s, zero, code, precision)

                def run(codes, device):
                    names = [T.DataType.Name(c) for c in codes]
                    ports = [("x", data, x.shape), ("s", scale, s.shape)]
                    ports += [("z" + n, c, [5]) for n, c in zip(names, codes)]
                    model = make([nodes[n] for n in names], ports, [(n, c, x.shape) for n, c in zip(names, codes)])
                    used = {n: feeds[n] for n in ("x", "s", *("z" + n for n in names))}
                    self.check(model, used, {n: expected[n] for n in names}, device)

                # Every code at both logical levels. On the device each combination takes two of them in turn, because
                # a division in double takes the scheduler a second for each vector.
                run(list(CODES), False)
                run([list(CODES)[index % 8], list(CODES)[8 + index % 5]], True)

    def test_03_cast_rounds_once(self):
        # The values next to a midpoint of BFLOAT16 or FLOAT16 reach that midpoint if FLOAT is formed in between.
        steps = [(1 << 24) + (1 << 16), (1 << 30) + (1 << 22), (1 << 25) + (3 << 17)]
        whole_values = [s + d for s in steps for d in (-1, 0, 1)]
        large = [(1 << 60) + (1 << 52) + d for d in (-1, 0, 1)]
        tiny = 2.0 ** -40
        reals = [1 + m * 2.0 ** -8 + d for m in (1, 3) for d in (-tiny, 0, tiny)]
        halves = [1 + m * 2.0 ** -11 + d for m in (1, 3) for d in (-tiny, 0, tiny)]
        for code, dtype, values in (
            (T.INT32, np.int32, whole_values + [-v for v in whole_values] + [0, 1, -1, -2**31, 2**31 - 1]),
            (T.UINT32, np.uint32, whole_values + [0, 2**32 - 1, 2**31 + 2**23 + 1]),
            (T.INT64, np.int64, whole_values + [-v for v in whole_values] + large + [-v for v in large] + [0, -2**63]),
            (T.UINT64, np.uint64, whole_values + large + [0, 2**64 - 1]),
            (T.DOUBLE, np.float64, reals + [-v for v in reals] + halves),
            (T.FLOAT, np.float32, [1 + 2.0**-8, 1 + 3 * 2.0**-8, 1 + 2.0**-8 + 2.0**-23, -1 - 2.0**-8 - 2.0**-23]),
        ):
            targets = [T.BFLOAT16] + [T.FLOAT16, T.FLOAT8E5M2] * (code == T.DOUBLE)
            with self.subTest(source=T.DataType.Name(code)):
                x = np.array(values, dtype)
                expected = {}
                for target in targets:
                    if target in REAL:
                        want = [float(rounded(v, REAL[target])) for v in exact(x)]
                        expected[T.DataType.Name(target)] = np.array(want).astype(REAL[target])
                    else:
                        expected[T.DataType.Name(target)] = np.array([nearest(v, CODES[target]) for v in exact(x)], CODES[target])
                model = make([h.make_node("Cast", ["x"], [T.DataType.Name(t)], to=t) for t in targets],
                             [("x", code, x.shape)], [(T.DataType.Name(t), t, x.shape) for t in targets])
                self.check(model, {"x": x}, expected)

    def test_02_dequantize_power_of_two_scale(self):
        x = np.array([[0, 1, -1, 100], [127, -128, 5, 2001], [-1999, 3, 7, 11]], np.int32)
        s = np.array([2, 0.5, 64]).astype(ml.float8_e8m0fnu)
        nodes, expected = [], {}
        for code, dtype in REAL.items():
            name = T.DataType.Name(code)
            nodes.append(h.make_node("DequantizeLinear", ["x", "s"], [name], axis=0, output_dtype=code))
            values = [rounded(v * f, dtype) for row, f in zip(x, exact(s), strict=True) for v in exact(row)]
            expected[name] = np.array([float(v) for v in values]).astype(dtype).reshape(x.shape)
        model = make(nodes, [("x", T.INT32, x.shape), ("s", T.FLOAT8E8M0, s.shape)],
                     [(T.DataType.Name(c), c, x.shape) for c in REAL])
        self.check(model, {"x": x, "s": s}, expected)


class SquareRootTests(unittest.TestCase):
    def test_04_estimate_and_one_step_round_every_significand(self):
        """The argument in DeviceFloat::sqrt, checked for all 2^24 radicands."""
        unit = 1 << 23
        for odd in (0, 1):
            for start in range(0, unit, unit // 4):
                sig = unit + np.arange(start, start + unit // 4, dtype=np.int64)
                n = sig << (23 + odd)
                s = (sig + odd * unit + 126 * unit).astype(np.int32).view(np.float32)
                y = (1 / np.sqrt(s.astype(np.float64))).astype(np.float32)
                q = (s * y).view(np.int32).astype(np.int64) - 126 * unit
                rem = (n - q * q).astype(np.int32)  # wraps like the device
                root = q + (rem > q) - (rem < 1 - q)
                # (root - 1/2)^2 < n < (root + 1/2)^2 over the integers.
                self.assertTrue(((root * root - root < n) & (n <= root * root + root)).all())

    def test_05_square_root_on_device(self):
        rng = np.random.default_rng(5)
        edge = [0, 1, 2, 3, 0x7FFFFF, 0x800000, 0x800001, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x407FFFFF, 0x40800000,
                0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000]  # fmt: skip
        words = np.concatenate([edge, [e | 1 << 31 for e in edge], rng.integers(0, 0x7F800000, 480), 1 << np.arange(32)])
        x = words.astype(np.uint32).view(np.float32).reshape(8, -1)
        with np.errstate(invalid="ignore"):
            want = np.sqrt(x)
        shape = list(x.shape)
        ports = [h.make_tensor_value_info(n, T.FLOAT, shape) for n in "xy"]
        model = h.make_model(h.make_graph([h.make_node("Sqrt", ["x"], ["y"])], "root", ports[:1], ports[1:]),
                             opset_imports=[h.make_opsetid("", 18)])  # fmt: skip
        for profile in ("mini", "ref"):
            with tempfile.TemporaryDirectory() as directory:
                built = pipeline.compile_onnx(model, work_dir=directory, config=DeploymentConfig(profile=profile))
                with load(built) as handle:
                    got = handle.invoke({"x": x}).outputs["y"]
            nan = np.isnan(want)
            np.testing.assert_array_equal(np.isnan(got), nan)
            self.assertEqual(got[~nan].tobytes(), want[~nan].tobytes(), profile)


    def test_08_quotient_on_device(self):
        """DeviceFloat::divide against IEEE division: special values, near midpoints, and subnormal results with ties."""
        rng, count = np.random.default_rng(8), 512
        edge = np.array([0, 1, 3, 0x7FFFFF, 0x800000, 0x800001, 0x7F7FFFFF, 0x7F800000, 0x7FC00000, 0x7F800001,
                         0x3F800000, 0x3F7FFFFF, 0x40400000, 0x34000000, 0x7E800000, 0x400000], np.uint32)
        edge = np.concatenate([edge, edge | 1 << 31]).view(np.float32)
        pairs = [tuple(v.ravel() for v in np.meshgrid(edge, edge))]
        words = lambda: rng.integers(0, 2**32, count, dtype=np.uint32).view(np.float32)
        digits = lambda: rng.integers(1 << 23, 1 << 24, count)
        pairs += [(words(), words()), (digits().astype(np.float32), digits().astype(np.float32))]
        y = digits()
        near = y * (2 * digits() + 1) >> 24  # x / y is close to the middle of two numbers
        pairs += [((near + step).astype(np.float32), y.astype(np.float32)) for step in (0, 1)]
        for y in (np.ones(count), digits() / 2.0**23):
            q = (digits() & -(1 << rng.integers(0, 24, count))) / 2.0**23
            low = np.ldexp(1.0, rng.integers(-151, -124, count))
            pairs.append(((q * y * 2.0**-20).astype(np.float32), (y * 2.0**-20 / low).astype(np.float32)))
        x, y = (np.concatenate(v) for v in zip(*pairs))
        with np.errstate(all="ignore"):
            want = x / y
        self.assertGreater(((want != 0) & (np.abs(want) < 2.0**-126)).sum(), 500)
        ports = [h.make_tensor_value_info(n, T.FLOAT, [len(x)]) for n in "xyz"]
        model = h.make_model(h.make_graph([h.make_node("Div", ["x", "y"], ["z"])], "quotient", ports[:2], ports[2:]),
                             opset_imports=[h.make_opsetid("", 18)])  # fmt: skip
        with tempfile.TemporaryDirectory() as directory:
            with load(pipeline.compile_onnx(model, work_dir=directory, config=DeploymentConfig())) as handle:
                got = handle.invoke({"x": x, "y": y}).outputs["z"]
        nan = np.isnan(want)
        np.testing.assert_array_equal(np.isnan(got), nan)
        self.assertEqual(got[~nan].tobytes(), want[~nan].tobytes())

    def test_06_newton_step_and_one_decision_round_every_cube_root(self):
        """The argument in DeviceWindow.cpp (cubeRoot), checked for all 3 * 2^23 radicands and for poor seeds."""
        unit, part, f32 = 1 << 23, 1 << 20, np.float32
        third = f32(1 / 3)

        def cube(v):  # v^3 for v < 2^26, in units of 2^32, and the rest
            square = v * v
            low = (square & 0xFFFFFFFF) * v
            return (square >> 32) * v + (low >> 32), low & 0xFFFFFFFF

        for r in range(3):
            for start in range(0, unit, part):
                sig = unit + np.arange(start, start + part, dtype=np.int64)
                m = (sig + (126 + r) * unit).astype(np.int32).view(f32)
                seed = np.exp((np.log(m.astype(np.float64)).astype(f32) * third).astype(np.float64)).astype(f32)
                for error in (0, 2**-13, -(2**-13)):
                    y = (seed * f32(1 + error)).astype(f32)
                    w2 = np.square((1 / np.sqrt(y.astype(np.float64))).astype(f32))
                    y = y + (m - y * y * y) * (w2 * w2 * third)
                    near = np.rint(y * f32(unit)).astype(np.int64)
                    # The device uses 64-bit words that wrap. N is sig * 2^(r + 46).
                    u, four_n = near.astype(np.uint64), (sig << (r + 16)).astype(np.uint64) << np.uint64(32)
                    gap = (four_n - u * (u * u * np.uint64(4) + np.uint64(3))).view(np.int64)
                    root = near + np.where(np.abs(gap) > 6 * near * near, np.sign(gap), 0)
                    # (2 root - 1)^3 < 8 N < (2 root + 1)^3, where 8 N is a multiple of 2^32.
                    n, below, (above, rest) = sig << (r + 17), cube(2 * root - 1)[0], cube(2 * root + 1)
                    self.assertTrue(((below < n) & ((n < above) | ((n == above) & (rest > 0)))).all(), (r, error))

    def test_07_window_norm_on_device(self):
        def rounded_root(value, p):
            """The nearest FLOAT to value^(1/p), by integer comparison."""
            if value == 0:
                return np.float32(0)
            value, guess = Fraction(float(value)), np.float32(float(value) ** (1 / p))
            for y in (np.nextafter(guess, np.float32(0)), guess, np.nextafter(guess, np.float32(np.inf))):
                low, high = np.nextafter(y, np.float32(0)), np.nextafter(y, np.float32(np.inf))
                middle = [(Fraction(float(y)) + Fraction(float(v))) / 2 for v in (low, high)]
                if middle[0] ** p < value < middle[1] ** p:
                    return y
            raise AssertionError((value, p))

        for p in (2, 3, 4, 5, 7):
            # Every power is a normal number. The device flushes subnormal products.
            rng = np.random.default_rng(p)
            x = np.concatenate([[0, 1, 2, 0.5, 3, 0.75, 7, 1.25], rng.uniform(0.5, 8, 56),
                                np.exp(rng.uniform(-80 / p, 80 / p, 64))]).astype(np.float32)  # fmt: skip
            x[1::2] *= -1
            power = np.abs(x)
            for _ in range(p - 1):
                power = power * np.abs(x)
            want = np.array([rounded_root(v, p) for v in power], np.float32)
            shape = [1, 1, len(x)]
            ports = [h.make_tensor_value_info(n, T.FLOAT, shape) for n in "xy"]
            node = h.make_node("LpPool", ["x"], ["y"], kernel_shape=[1], p=p)
            model = h.make_model(h.make_graph([node], "norm", ports[:1], ports[1:]),
                                 opset_imports=[h.make_opsetid("", 18)])  # fmt: skip
            for profile in ("mini", "ref"):
                with self.subTest(p=p, profile=profile), tempfile.TemporaryDirectory() as directory:
                    built = pipeline.compile_onnx(model, work_dir=directory, config=DeploymentConfig(profile=profile))
                    with load(built) as handle:
                        got = handle.invoke({"x": x.reshape(shape)}).outputs["y"]
                    self.assertEqual(got.tobytes(), want.tobytes(), np.flatnonzero(got.ravel() != want)[:5])


if __name__ == "__main__":
    unittest.main()
