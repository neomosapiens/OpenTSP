"""Constant-weight contractions on the generic ONNX route use the matrix unit (tspc/docs/numerics/README.md,
"Contractions on the matrix unit").

Each case compiles an ONNX graph with `compile_onnx`, runs it with `load`/`invoke` on the ISS and compares every
output bit with an independent model of the documented rule: exact products and sums of F16 parts as Python
integers, one rounding per hardware block, then the F32 steps of the rule in numpy. NaN outputs compare as NaN.
The cases cross contraction blocks and installed matrix rows, put the weight on either side, and use +-0, +-inf,
NaN, F32 subnormals, F16 rounding ties and F32 values far outside the F16 range.
"""
import glob
import json
import os
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

# lanes (contraction block) and F16 rows per installed matrix of each profile
GEOMETRY = {'mini': (16, 8), 'ref': (320, 160)}
F32 = np.float32


def bits32(x):
    return int(np.asarray(x, F32).view(np.uint32))


def from_bits32(n):
    return np.array([n & 0xFFFFFFFF], np.uint32).view(F32)[0]


def round_f32(n, exponent):
    """n * 2^exponent (n an integer) rounded to F32, nearest even. No overflow or subnormal result here."""
    if n == 0:
        return F32(0)
    sign, n = (-1 if n < 0 else 1), abs(n)
    shift = max(0, n.bit_length() - 24)
    q, r = divmod(n, 1 << shift)
    half = 1 << shift >> 1 if shift else 0
    if shift and (r > half or (r == half and q & 1)):
        q += 1
    return F32(sign * q * 2.0 ** (shift + exponent))


def half_parts(v):
    """An F16 value as (integer, power of two), exact."""
    m, e = np.frexp(np.float64(v))
    return int(m * 2 ** 11), int(e) - 11


def block_dot(row, x):
    """The matrix unit on one block: F16 operands, exact products and sum, one rounding to F32."""
    row, x = np.asarray(row, np.float16), np.asarray(x, np.float16)
    products = []
    for a, b in zip(row.astype(np.float64), x.astype(np.float64)):
        if np.isnan(a) or np.isnan(b) or (np.isinf(a) and b == 0) or (np.isinf(b) and a == 0):
            return F32(np.nan)
        products.append((a, b))
    infinite = {np.sign(a * b) for a, b in products if np.isinf(a) or np.isinf(b)}
    if len(infinite) == 2:
        return F32(np.nan)
    if infinite:
        return F32(infinite.pop() * np.inf)
    total = 0
    for a, b in products:
        (ma, ea), (mb, eb) = half_parts(a), half_parts(b)
        total += (ma * mb) << (ea + eb + 60)
    if total == 0:
        negative = all(np.signbit(a) != np.signbit(b) for a, b in products)
        return F32(-0.0) if negative else F32(0.0)
    return round_f32(total, -60)


class Fold:
    """The device's balanced fold: neighbours first, a term without a neighbour goes to the next level."""

    def __init__(self):
        self.partial = []

    def add(self, term):
        terms = 1
        while self.partial and self.partial[-1][0] == terms:
            term = F32(self.partial.pop()[1] + term)
            terms *= 2
        self.partial.append((terms, term))

    def finish(self):
        result = self.partial.pop()[1]
        while self.partial:
            result = F32(self.partial.pop()[1] + result)
        return result


def blocks(v, lanes):
    """Contraction blocks of `lanes` terms, the last padded with +0."""
    count = max(1, -(-len(v) // lanes))
    out = np.zeros(count * lanes, v.dtype)
    out[:len(v)] = v
    return out.reshape(count, lanes)


def weight_eligible(w):
    w = np.asarray(w, F32)
    largest = float(np.max(np.abs(w))) if w.size else 0.0
    return bool(np.isfinite(w).all()) and (largest == 0 or 2.0 ** -90 <= largest <= 2.0 ** 90)


def split_weight(w):
    w = np.asarray(w, F32)
    largest = float(np.max(np.abs(w)))
    exponent = 0 if largest == 0 else int(np.frexp(largest)[1]) - 1
    with np.errstate(over='ignore', invalid='ignore'):
        s = (w * F32(2.0 ** (14 - exponent))).astype(F32)
        hi = s.astype(np.float16)
        hi = np.where((hi == 0) & (s != 0), np.copysign(np.float16(2.0 ** -24), s), hi).astype(np.float16)
        lo = ((s - hi.astype(F32)).astype(F32) * F32(2048)).astype(F32).astype(np.float16)
    return exponent, hi, lo


def split_stream(x):
    x = np.asarray(x, F32)
    finite = np.isfinite(x)
    largest = np.max(np.where(finite, np.abs(x), F32(0))).astype(F32) if x.size else F32(0)
    field = max(bits32(largest) & 0x7F800000, 21 << 23)
    scale, factor = from_bits32((247 << 23) - (field - (21 << 23))), from_bits32(field - (14 << 23))
    with np.errstate(over='ignore', invalid='ignore'):
        s = (x * scale).astype(F32)
        hi = s.astype(np.float16)
        rest = (s - hi.astype(F32)).astype(F32)
        lo = np.where(finite, (rest * F32(2048)).astype(F32), F32(0)).astype(np.float16)
        fin = np.where(finite, s, F32(0)).astype(np.float16)
    return factor, hi, lo, fin


def unit_f32(x, w, lanes):
    """One output element: the streamed vector x and the weight row w (both F32, along the contraction)."""
    exponent, w_hi, w_lo = split_weight(w)
    factor, x_hi, x_lo, x_fin = split_stream(x)
    fold = Fold()
    for wh, wl, xh, xl, xf in zip(*(blocks(v, lanes) for v in (w_hi, w_lo, x_hi, x_lo, x_fin))):
        with np.errstate(over='ignore', invalid='ignore'):
            cross = F32(block_dot(wh, xl) + block_dot(wl, xf))
            fold.add(F32(F32(block_dot(wh, xh) * F32(2048)) + cross))
    with np.errstate(over='ignore', invalid='ignore'):
        total = F32(F32(fold.finish() * F32(2.0 ** (exponent - 25))) * factor)
        return F32(F32(0) + total)


def unit_f16(x, w, lanes):
    fold = Fold()
    for wb, xb in zip(blocks(np.asarray(w, np.float16), lanes), blocks(np.asarray(x, np.float16), lanes)):
        fold.add(block_dot(wb, xb))
    with np.errstate(over='ignore', invalid='ignore'):
        return F32(F32(0) + fold.finish())


def vector_f32(x, w):
    """The vector-unit rule: F32 products in contraction order, balanced fold, then +0 + sum."""
    fold = Fold()
    with np.errstate(over='ignore', invalid='ignore'):
        for a, b in zip(np.asarray(x, F32), np.asarray(w, F32)):
            fold.add(F32(a * b))
        return F32(F32(0) + fold.finish())


def element(x, w, lanes, half=False):
    if half:
        return unit_f16(x, w, lanes)
    return unit_f32(x, w, lanes) if weight_eligible(w) else vector_f32(x, w)


def same_bits(test, got, want, label):
    got, want = np.asarray(got), np.asarray(want)
    test.assertEqual(got.shape, want.shape, label)
    nan = np.isnan(want)
    test.assertTrue(np.array_equal(np.isnan(got), nan), f'{label}: NaN lanes differ')
    g, w = got[~nan], want[~nan]
    bad = np.flatnonzero(g.view(np.uint16 if g.dtype == np.float16 else np.uint32)
                         != w.view(np.uint16 if w.dtype == np.float16 else np.uint32))
    test.assertEqual(bad.size, 0, f'{label}: {bad.size} of {g.size} differ, first {bad[:4]}: got {g[bad[:4]]} '
                                  f'want {w[bad[:4]]}')


def special_rows(rng, m, k):
    """Rows of the streamed operand: ordinary values and every special class."""
    x = rng.normal(size=(m, k)).astype(F32)
    if k >= 8:
        x[0, :8] = [0.0, -0.0, 1e-40, -3e-39, 1 + 2 ** -11, 1.5 + 2 ** -10, 3e38, -1e10]
    if m > 1:
        x[1, 1] = np.inf
    if m > 2:
        x[2, 2] = np.nan
    if m > 3:
        x[3] = rng.normal(size=k) * F32(1e-40)  # a row of F32 subnormals
    if m > 4:
        x[4] = -0.0  # a row of negative zeros
    if m > 5:
        x[5, :] = rng.normal(size=k) * F32(1e30)
    return x


def special_weight(rng, k, n):
    w = (rng.normal(size=(k, n)) / np.sqrt(k)).astype(F32)
    w[:, 0] = 0.0
    w[:2, 1] = [1e-30, -1.0]                   # an element 2^-99 of its row: hi is the least F16 subnormal
    w[:, 2] = rng.normal(size=k) * F32(1e20)   # far above the F16 range
    w[:, 3] = rng.normal(size=k) * F32(1e-20)  # far below it
    w[1, 4] = -0.0
    w[:, 5] = 1 + 2 ** -11                     # an F16 rounding tie after scaling
    return w


class MatrixUnitContraction(unittest.TestCase):
    def run_graph(self, graph, inputs, profile, *, approximate_f32_matmul=False):
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
        with tempfile.TemporaryDirectory() as work:
            bundle = compile_onnx(
                model,
                work_dir=work,
                config=DeploymentConfig(profile=profile, approximate_f32_matmul=approximate_f32_matmul),
            )
            manifests = []
            for p in glob.glob(os.path.join(work, '*.json')):
                with open(p) as handle:
                    manifests.append(json.load(handle).get('native_manifest', {}))
            stats = {}
            for m in manifests:
                for key, n in m.get('stats', {}).items():
                    stats[key] = stats.get(key, 0) + n
            with load(bundle) as program:
                result = program.invoke(inputs)
        return result.outputs, stats

    def matmul(self, profile, x, w, *, weight_left=False, dtype=TensorProto.FLOAT, approximate_f32_matmul=False):
        a_name, b_name = ('w', 'x') if weight_left else ('x', 'w')
        out = (w @ x if weight_left else x @ w).shape
        graph = helper.make_graph(
            [helper.make_node('MatMul', [a_name, b_name], ['y'])], 'g',
            [helper.make_tensor_value_info('x', dtype, list(x.shape))],
            [helper.make_tensor_value_info('y', dtype, list(out))], [numpy_helper.from_array(w, 'w')])
        return self.run_graph(graph, {'x': x}, profile, approximate_f32_matmul=approximate_f32_matmul)

    def test_f32_matmul_crosses_blocks_and_rows(self):
        rng = np.random.default_rng(1)
        for profile, (lanes, rows) in GEOMETRY.items():
            with self.subTest(profile=profile):
                m, k, n = 6, 2 * lanes + 5, rows + lanes // 2 + 3
                x, w = special_rows(rng, m, k), special_weight(rng, k, n)
                outputs, stats = self.matmul(profile, x, w, approximate_f32_matmul=True)
                self.assertGreater(stats.get('matvec_const', 0), 0, 'the matrix unit is not used')
                want = np.array([[element(x[i], w[:, j], lanes) for j in range(n)] for i in range(m)], F32)
                same_bits(self, outputs['y'], want, profile)

    def test_weight_on_the_left(self):
        rng = np.random.default_rng(2)
        for profile, (lanes, rows) in GEOMETRY.items():
            with self.subTest(profile=profile):
                m, k, n = rows + 1, lanes + 3, 4
                w = special_weight(rng, k, m).T.copy()
                x = special_rows(rng, n, k).T.copy()
                outputs, stats = self.matmul(profile, x, w, weight_left=True, approximate_f32_matmul=True)
                self.assertGreater(stats.get('matvec_const', 0), 0, 'the matrix unit is not used')
                want = np.array([[element(x[:, j], w[i], lanes) for j in range(n)] for i in range(m)], F32)
                same_bits(self, outputs['y'], want, profile)

    def test_f16_matmul_with_special_values(self):
        rng = np.random.default_rng(3)
        for profile, (lanes, rows) in GEOMETRY.items():
            with self.subTest(profile=profile):
                m, k, n = 4, lanes + 7, rows + 2
                x = rng.normal(size=(m, k)).astype(np.float16)
                x[0, :4] = [np.float16(-0.0), np.float16(6e-8), np.float16(65504), np.float16(-1e-5)]
                x[1, 0], x[2, 1] = np.inf, np.nan
                w = (rng.normal(size=(k, n)) / np.sqrt(k)).astype(np.float16)
                w[0, 0], w[1, 1], w[2, 2], w[:, 3] = np.inf, -np.inf, np.nan, np.float16(-0.0)
                outputs, stats = self.matmul(profile, x, w, dtype=TensorProto.FLOAT16)
                self.assertGreater(stats.get('matvec_const', 0), 0, 'the matrix unit is not used')
                want = np.array([[element(x[i], w[:, j], lanes, half=True) for j in range(n)] for i in range(m)],
                                F32).astype(np.float16)
                same_bits(self, outputs['y'], want, profile)

    def test_gemm_and_batched_einsum(self):
        rng = np.random.default_rng(4)
        for profile, (lanes, rows) in GEOMETRY.items():
            with self.subTest(profile=profile, op='Gemm'):
                m, k, n = 3, lanes + 1, rows + 1
                x, wt = special_rows(rng, m, k), special_weight(rng, k, n).T.copy()
                bias = rng.normal(size=n).astype(F32)
                graph = helper.make_graph(
                    [helper.make_node('Gemm', ['x', 'w', 'c'], ['y'], alpha=0.5, beta=2.0, transB=1)], 'g',
                    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [m, k])],
                    [helper.make_tensor_value_info('y', TensorProto.FLOAT, [m, n])],
                    [numpy_helper.from_array(wt, 'w'), numpy_helper.from_array(bias, 'c')])
                outputs, stats = self.run_graph(graph, {'x': x}, profile, approximate_f32_matmul=True)
                self.assertGreater(stats.get('matvec_const', 0), 0, 'the matrix unit is not used')
                with np.errstate(over='ignore', invalid='ignore'):
                    want = np.array([[F32(F32(F32(0.5) * element(x[i], wt[j], lanes)) + F32(F32(2) * bias[j]))
                                      for j in range(n)] for i in range(m)], F32)
                same_bits(self, outputs['y'], want, f'{profile} Gemm')
            with self.subTest(profile=profile, op='Einsum'):
                bsz, i_, j_, k_ = 2, 3, lanes + 2, 5
                x = special_rows(rng, bsz * i_, j_).reshape(bsz, i_, j_)
                w = (rng.normal(size=(bsz, j_, k_)) / np.sqrt(j_)).astype(F32)
                graph = helper.make_graph(
                    [helper.make_node('Einsum', ['x', 'w'], ['y'], equation='bij,bjk->bik')], 'g',
                    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [bsz, i_, j_])],
                    [helper.make_tensor_value_info('y', TensorProto.FLOAT, [bsz, i_, k_])],
                    [numpy_helper.from_array(w, 'w')])
                outputs, stats = self.run_graph(graph, {'x': x}, profile, approximate_f32_matmul=True)
                self.assertGreater(stats.get('matvec_const', 0), 0, 'the matrix unit is not used')
                want = np.array([[[element(x[b, i], w[b, :, c], lanes) for c in range(k_)] for i in range(i_)]
                                 for b in range(bsz)], F32)
                same_bits(self, outputs['y'], want, f'{profile} Einsum')

    def test_zero_size_contraction_and_ineligible_weights(self):
        rng = np.random.default_rng(5)
        for profile, (lanes, rows) in GEOMETRY.items():
            with self.subTest(profile=profile, case='K=0'):
                x, w = np.zeros((3, 0), F32), np.zeros((0, 5), F32)
                outputs, stats = self.matmul(profile, x, w)
                same_bits(self, outputs['y'], np.zeros((3, 5), F32), f'{profile} K=0')
            with self.subTest(profile=profile, case='weight not eligible'):
                k = lanes + 3
                x = special_rows(rng, 3, k)
                w = (rng.normal(size=(k, 4)) / np.sqrt(k)).astype(F32)
                w[0, 1], w[:, 2], w[:, 3] = np.inf, F32(1e30), F32(1e-30)
                outputs, stats = self.matmul(profile, x, w)
                self.assertEqual(stats.get('matvec_const', 0), 0, 'an infinite or out-of-range weight row')
                want = np.array([[vector_f32(x[i], w[:, j]) for j in range(4)] for i in range(3)], F32)
                same_bits(self, outputs['y'], want, f'{profile} vector unit')

    def _run_checked(self, graph, inputs, profile, optimize=False):
        model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 17)])
        onnx.checker.check_model(model, full_check=True)
        with np.errstate(all='ignore'):
            expected_list = ReferenceEvaluator(model).run(None, inputs)
        output_names = [o.name for o in graph.output]
        expected = dict(zip(output_names, expected_list))
        with tempfile.TemporaryDirectory() as work:
            bundle = compile_onnx(model, work_dir=work, config=DeploymentConfig(profile=profile, optimize=optimize))
            with load(bundle) as program:
                result = program.invoke(inputs)
            self.assertEqual(result.cycles, bundle.cycles)
        self.assertEqual(set(result.outputs), set(expected))
        return result.outputs, expected

    def test_dynamic_range_infinity_and_identity(self):
        """Matrix contraction (mat.py): exact source raw-byte parity across wide X/W scales, inf * tiny, identity, and normal."""
        cases = [
            ('x', [[2 ** 60, 1], [0, 1], [-(2 ** 60), -1]], [[0], [1]]),
            ('w', [[0, 2 ** 60], [0, -(2 ** 60)], [1, 0]], [[1], [2 ** -60]]),
            ('inf', [[0, np.inf], [0, -np.inf]], [[2 ** 80], [2 ** -120]]),
            ('identity', [[2 ** 64, 1], [2 ** 12, -1]], [[1, 0], [0, 1]]),
            ('normal', [[1, 2], [3, 4]], [[5, 6], [7, 8]]),
        ]
        for tag, x_data, w_data in cases:
            x = np.array(x_data, dtype=F32)
            w = np.array(w_data, dtype=F32)
            for profile in ('mini', 'ref'):
                for constant in (True, False):
                    for optimize in (False, True):
                        with self.subTest(case=tag, profile=profile, constant=constant, optimize=optimize):
                            inputs = {'x': x} if constant else {'x': x, 'w': w}
                            params = [numpy_helper.from_array(w, 'w')] if constant else []
                            graph = helper.make_graph(
                                [helper.make_node('MatMul', ['x', 'w'], ['y'])], 'c01_range',
                                [helper.make_tensor_value_info(k, TensorProto.FLOAT, list(v.shape))
                                 for k, v in inputs.items()],
                                [helper.make_tensor_value_info('y', TensorProto.FLOAT, [x.shape[0], w.shape[1]])],
                                params)
                            got, want = self._run_checked(graph, inputs, profile, optimize=optimize)
                            self.assertEqual(got['y'].dtype, want['y'].dtype)
                            self.assertEqual(got['y'].shape, want['y'].shape)
                            same_bits(self, got['y'], want['y'], f'contraction {tag} {profile} c={constant} o={optimize}')

    def test_exact_integer_cancellation_and_predicate(self):
        """Integer cancellation (integer_cancel.py): exact n^2 - (n-1)(n+1) == 1 with Greater(y, 0) and reused output."""
        def check_cancel(n, kind, profile, constant, optimize, reuse=False):
            x = np.array([[n, n - 1]], dtype=F32)
            w = np.array([[n], [-n - 1]], dtype=F32)
            self.assertLessEqual(n * n, 2 ** 24)
            self.assertEqual(int(x[0, 0]) * int(w[0, 0]) + int(x[0, 1]) * int(w[1, 0]), 1)
            if kind == 'left':
                x, w = x.T.copy(), w.T.copy()
                node = helper.make_node('MatMul', ['w', 'x'], ['y'])
            elif kind == 'Einsum':
                node = helper.make_node('Einsum', ['x', 'w'], ['y'], equation='ik,kj->ij')
            else:
                node = helper.make_node(kind, ['x', 'w'], ['y'])
            inputs = {'x': x} if constant else {'x': x, 'w': w}
            params = [numpy_helper.from_array(w, 'w')] if constant else []
            params.append(numpy_helper.from_array(np.zeros((1, 1), dtype=F32), 'zero'))
            nodes = [node, helper.make_node('Greater', ['y', 'zero'], ['yes'])]
            outputs = [
                helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1]),
                helper.make_tensor_value_info('yes', TensorProto.BOOL, [1, 1]),
            ]
            if reuse:
                nodes.append(helper.make_node('Add', ['y', 'y'], ['twice']))
                outputs.append(helper.make_tensor_value_info('twice', TensorProto.FLOAT, [1, 1]))
            graph = helper.make_graph(
                nodes, 'c01_cancel',
                [helper.make_tensor_value_info(k, TensorProto.FLOAT, list(v.shape)) for k, v in inputs.items()],
                outputs, params)
            got, want = self._run_checked(graph, inputs, profile, optimize=optimize)
            self.assertEqual(got['y'].dtype, F32)
            self.assertEqual(got['y'].tobytes(), want['y'].tobytes())
            self.assertEqual(got['yes'].dtype, np.bool_)
            self.assertEqual(got['yes'].tobytes(), want['yes'].tobytes())
            if reuse:
                self.assertEqual(got['twice'].dtype, F32)
                self.assertEqual(got['twice'].tobytes(), want['twice'].tobytes())

        for kind in ('MatMul', 'left', 'Gemm', 'Einsum'):
            for profile in ('mini', 'ref'):
                for constant in (True, False):
                    for optimize in (False, True):
                        with self.subTest(n=2049, op=kind, profile=profile, constant=constant, optimize=optimize):
                            check_cancel(2049, kind, profile, constant, optimize, reuse=(kind == 'MatMul'))
        for n in (1023, 2047, 2048, 2050, 2051, 3001, 4095, 4096):
            for profile in ('mini', 'ref'):
                with self.subTest(n=n, op='MatMul', profile=profile, constant=True, optimize=False):
                    check_cancel(n, 'MatMul', profile, True, False)

    def test_high_precision_cancellation_24bit(self):
        """Generalized cancellation: (2^23 + 2^12 + 1) - (2^23 + 2^12) == 1 (breaks any 2-part F16 split even with lo*lo)."""
        x = np.array([[float(2 ** 23 + 2 ** 12 + 1), -float(2 ** 23 + 2 ** 12)]], dtype=F32)
        w = np.array([[1.0], [1.0]], dtype=F32)
        for profile in ('mini', 'ref'):
            for constant in (True, False):
                for optimize in (False, True):
                    with self.subTest(profile=profile, constant=constant, optimize=optimize):
                        inputs = {'x': x} if constant else {'x': x, 'w': w}
                        params = [numpy_helper.from_array(w, 'w')] if constant else []
                        params.append(numpy_helper.from_array(np.zeros((1, 1), dtype=F32), 'zero'))
                        graph = helper.make_graph(
                            [helper.make_node('MatMul', ['x', 'w'], ['y']),
                             helper.make_node('Greater', ['y', 'zero'], ['yes'])], 'c01_24bit',
                            [helper.make_tensor_value_info(k, TensorProto.FLOAT, list(v.shape))
                             for k, v in inputs.items()],
                            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1]),
                             helper.make_tensor_value_info('yes', TensorProto.BOOL, [1, 1])],
                            params)
                        got, want = self._run_checked(graph, inputs, profile, optimize=optimize)
                        self.assertEqual(got['y'].tobytes(), want['y'].tobytes())
                        self.assertEqual(got['yes'].tobytes(), want['yes'].tobytes())

    def test_approximate_f32_matmul_opt_in_config_and_identity(self):
        """Strict default vs explicit opt-in produce distinct identities, recorded flags, and expected semantics."""
        for bad in (1, 0, 'true', None):
            with self.assertRaises(ValueError):
                DeploymentConfig(approximate_f32_matmul=bad)

        x = np.array([[2049.0, 2048.0]], dtype=F32)
        w = np.array([[2049.0], [-2050.0]], dtype=F32)
        graph = helper.make_graph(
            [helper.make_node('MatMul', ['x', 'w'], ['y']),
             helper.make_node('Greater', ['y', 'zero'], ['yes'])],
            'c01_opt_in_split',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1]),
             helper.make_tensor_value_info('yes', TensorProto.BOOL, [1, 1])],
            [numpy_helper.from_array(w, 'w'), numpy_helper.from_array(np.zeros((1, 1), dtype=F32), 'zero')],
        )
        model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 17)])
        onnx.checker.check_model(model, full_check=True)
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as d_strict, tempfile.TemporaryDirectory() as d_approx:
                b_strict = compile_onnx(model, work_dir=d_strict, config=DeploymentConfig(profile=profile))
                b_approx = compile_onnx(
                    model, work_dir=d_approx, config=DeploymentConfig(profile=profile, approximate_f32_matmul=True)
                )
                self.assertNotEqual(b_strict.identity, b_approx.identity)
                rec_strict = json.loads(b_strict.path.read_text())
                rec_approx = json.loads(b_approx.path.read_text())
                self.assertIs(rec_strict['config']['approximate_f32_matmul'], False)
                self.assertIs(rec_approx['config']['approximate_f32_matmul'], True)
                self.assertEqual(rec_strict['native_manifest'].get('stats', {}).get('matvec_const', 0), 0)
                self.assertGreater(rec_approx['native_manifest'].get('stats', {}).get('matvec_const', 0), 0)
                with load(b_strict) as p_strict, load(b_approx) as p_approx:
                    out_strict = p_strict.invoke({'x': x}).outputs
                    out_approx = p_approx.invoke({'x': x}).outputs
                self.assertEqual(out_strict['y'].tobytes(), np.array([[1.0]], dtype=F32).tobytes())
                self.assertEqual(out_strict['yes'].tobytes(), np.array([[True]], dtype=np.bool_).tobytes())
                self.assertEqual(out_approx['y'].tobytes(), np.array([[0.0]], dtype=F32).tobytes())
                self.assertEqual(out_approx['yes'].tobytes(), np.array([[False]], dtype=np.bool_).tobytes())


if __name__ == '__main__':
    unittest.main()
