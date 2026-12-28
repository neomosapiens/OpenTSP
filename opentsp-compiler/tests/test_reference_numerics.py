"""Independent arithmetic counterexamples for the offline model oracle."""
import unittest
import os
import tempfile
import sys
from fractions import Fraction
import numpy as np

# The F32 probability 1/3 as the matrix unit takes it: f16(p) plus f16((p - f16(p)) * 2^11) * 2^-11 (0.33333337).
_P32 = np.float32(1/3)
_P_HIGH = np.float32(np.float16(_P32))
THIRD = np.float32(_P_HIGH+np.float32(np.float32(np.float16((_P32-_P_HIGH)*np.float32(2048)))/np.float32(2048)))


class ReferenceNumerics(unittest.TestCase):
    def dot(self, a, b, lanes=320):
        from reference_numerics import half_matmul
        return half_matmul(np.asarray(a, np.float16), np.asarray(b, np.float16), lanes)

    def test_extreme_cancellation_retains_subnormal_product(self):
        tiny = float(np.nextafter(np.float16(0), np.float16(1)))
        result = self.dot([[65504, 1, -65504]], [[65504], [tiny], [65504]])
        self.assertEqual(float(result[0, 0]), tiny)

    def test_rounding_ties_are_even(self):
        self.assertEqual(float(self.dot([[1, 2**-12]], [[1], [2**-12]])[0, 0]), 1.)
        value = self.dot([[1, 2**-11, 2**-12]], [[1], [2**-12], [2**-12]])
        self.assertEqual(int(value.view(np.uint32)[0, 0]), 0x3f800002)

    def test_block_boundaries_are_semantic(self):
        a, b = np.zeros((1, 17), np.float16), np.ones((17, 1), np.float16)
        a[0, [0, 1, 16]] = [2048, 2**-14, -2048]
        self.assertEqual(float(self.dot(a, b, 16)[0, 0]), 0.)
        self.assertEqual(float(self.dot(a, b, 320)[0, 0]), 2**-14)

    def test_packed_column_offset_changes_partial_rounding(self):
        from reference_numerics import half_matmul
        for lanes, width, offset in ((16, 12, 12), (320, 256, 256)):
            a, b = np.zeros((1, width), np.float16), np.zeros((width, 1), np.float16)
            split = lanes-offset
            a[0, [0, 1, split]] = [65504, 1, -65504]
            b[[0, 1, split], 0] = [65504, 1, 65504]
            self.assertEqual(float(half_matmul(a, b, lanes)[0, 0]), 1.)
            self.assertEqual(float(half_matmul(a, b, lanes, column_offset=offset)[0, 0]), 0.)

    def test_attention_packed_head_and_value_tree_counterexamples(self):
        from reference_numerics import target_attention
        for lanes, width in ((16, 12), (320, 256)):
            q = np.zeros((1, 2, 1, width), np.float32)
            k, v = [np.zeros((1, 2, 3, width), np.float16) for _ in range(2)]
            split = lanes-width
            q[0, 1, 0, [0, 1, split]] = [65504, 1, -65504]
            k[0, 1, 0, [0, 1, split]] = [65504, 1, 65504]
            v[0, 1, 0] = 1
            result, probability = target_attention(q, k, v, None, width**-.5, lanes=lanes)
            expected = np.zeros_like(result); expected[:, 1] = THIRD
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(probability.dtype, np.float32)
            q.fill(0); k.fill(0); v[:, :, 0] = 65504; v[:, :, 1] = 1; v[:, :, 2] = -65504
            result, _ = target_attention(q, k, v, None, width**-.5, lanes=lanes)
            p = THIRD
            target = np.float32(np.float32(np.float32(p*65504)+p)+np.float32(p*-65504))
            np.testing.assert_array_equal(result, np.full_like(result, target))
            v.fill(np.inf)
            with self.assertRaisesRegex(ValueError, 'finite F16 value'):
                target_attention(q, k, v, None, width**-.5, lanes=lanes)

    def test_split_query_keeps_bits_below_half_precision(self):
        from reference_numerics import half_matmul, split_half
        # 1 + 2^-12 rounds to 1 in f16; its low part carries the 2^-12
        high, low = split_half(np.array([[1+2**-12, -3+2**-14]], np.float32))
        self.assertEqual(high.tolist(), [[1., -3.]])
        np.testing.assert_array_equal(half_matmul(high, np.ones((2, 1), np.float16), 16, low=low),
                                      [[np.float32(-2+2**-12+2**-14)]])
        self.assertEqual(split_half(np.float32(1e6))[1], 0)

    def test_broadcast_products_match_fraction_oracle(self):
        rng = np.random.default_rng(791)
        a = (rng.normal(size=(2, 3, 9))*8).astype(np.float16)
        b = (rng.normal(size=(1, 9, 4))/8).astype(np.float16)
        expected = np.empty((2, 3, 4), np.float32)
        for batch, row, col in np.ndindex(expected.shape):
            exact = sum((Fraction(float(a[batch, row, k]))*Fraction(float(b[0, k, col])) for k in range(9)), Fraction())
            expected[batch, row, col] = float(exact)
        np.testing.assert_array_equal(self.dot(a, b), expected)

    def test_signed_zero_and_padding(self):
        full = self.dot(-np.zeros((1, 16)), np.ones((16, 1)), 16)
        ragged = self.dot(-np.zeros((1, 15)), np.ones((15, 1)), 16)
        self.assertTrue(np.signbit(full[0, 0]))
        self.assertFalse(np.signbit(ragged[0, 0]))

    def test_refuses_implicit_precision_and_nonfinite_inputs(self):
        from reference_numerics import half_matmul
        with self.assertRaises(ValueError):
            half_matmul(np.ones((1, 1), np.float32), np.ones((1, 1), np.float16))
        with self.assertRaises(ValueError):
            self.dot([[np.inf]], [[1]])

    def test_full_finite_half_range_against_rational_rounding(self):
        rng = np.random.default_rng(8871)
        bits = rng.integers(0, 65536, size=(2, 4, 33), dtype=np.uint16)
        bits[(bits & 0x7c00) == 0x7c00] &= np.uint16(0xfbff)
        a, b = bits[0].view(np.float16), bits[1].view(np.float16).T
        actual = self.dot(a, b)
        expected = np.empty_like(actual)
        for row, col in np.ndindex(actual.shape):
            value = sum((Fraction(float(x))*Fraction(float(y)) for x, y in zip(a[row], b[:, col])), Fraction())
            nearest = np.float32(float(value))
            candidates = [nearest, np.nextafter(nearest, np.float32(-np.inf)), np.nextafter(nearest, np.float32(np.inf))]
            expected[row, col] = min(candidates, key=lambda x: (abs(Fraction(float(x))-value), int(x.view(np.uint32)) & 1))
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_profile_reduction_folds_chunks_before_lanes(self):
        from reference_numerics import profile_sum
        values = np.zeros((2, 321), np.float32)
        values[:, [0, 1, 320]] = [2**24, -2**24, 1]
        np.testing.assert_array_equal(profile_sum(values, 320), [0., 0.])
        np.testing.assert_array_equal(profile_sum(values, 16), [0., 0.])

    def test_leading_reduction_tree_differs_from_sequential_window_fold(self):
        from reference_numerics import balanced_sum
        value = np.array([[0., 2**24, 1., -2**24]], np.float32)
        np.testing.assert_array_equal(balanced_sum(value, axis=-1), [1.])
        odd = np.array([[2**24, 1., -2**24, 0., 3.]], np.float32)
        np.testing.assert_array_equal(balanced_sum(odd, axis=-1), [3.])
        self.assertFalse(np.signbit(balanced_sum(-np.zeros((1, 4), np.float32), axis=-1)[0]))


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class NativeReferenceNumerics(unittest.TestCase):
    def test_attention_native_packed_qk_and_balanced_value_products(self):
        import torch
        from tspc import ops
        from test_attention_masking import NativeAttentionMasking
        for profile, width, page in (('mini', 12, 4), ('ref', 256, 16)):
            class Step(torch.nn.Module):
                def forward(self, q, kp, vp, tables, lens):
                    return ops.paged_attention(q, kp, vp, tables, lens, page).reshape(1, 2*width)
            values = {'q': torch.zeros((1, 2, width)),
                      'kp': torch.zeros((page, 2, width), dtype=torch.float16),
                      'vp': torch.zeros((page, 2, width), dtype=torch.float16),
                      'tables': torch.zeros((1, 1), dtype=torch.int32),
                      'lens': torch.tensor([3], dtype=torch.int32)}
            split = (16 if profile == 'mini' else 320)-width
            values['q'][0, 1, [0, 1, split]] = torch.tensor([65504., 1., -65504.])
            values['kp'][0, 1, [0, 1, split]] = torch.tensor([65504., 1., 65504.], dtype=torch.float16)
            values['vp'][0, 1] = 1
            specs = [(name, list(v.shape), 'i32' if v.dtype == torch.int32 else 'f16' if v.dtype == torch.float16 else 'f32',
                      'state' if name in ('kp', 'vp') else 'runtime') for name, v in values.items()]
            expected = np.zeros((1, 2*width), np.float32)
            expected[:, width:] = THIRD
            inputs = {name: v.numpy().copy() for name, v in values.items()}
            with self.subTest(profile=profile, contract='packed-QK'):
                NativeAttentionMasking.execute_fixture(self, Step(), values, specs, profile, '',
                    [(inputs, expected, lambda row: [0, 1, 2])], width=2*width)
            values['q'].zero_(); values['kp'].zero_()
            values['vp'][0] = 65504; values['vp'][1] = 1; values['vp'][2] = -65504
            p = THIRD
            target = np.float32(np.float32(np.float32(p*65504)+p)+np.float32(p*-65504))
            self.assertNotEqual(float(target), float(p))
            inputs = {name: v.numpy().copy() for name, v in values.items()}
            with self.subTest(profile=profile, contract='balanced-PV'):
                NativeAttentionMasking.execute_fixture(self, Step(), values, specs, profile, '',
                    [(inputs, np.full((1, 2*width), target, np.float32), lambda row: [0, 1, 2])], width=2*width)

    def test_leading_axis_sum_native_balanced_tree_and_tails(self):
        from test_static_tensor_ops import StaticTensorOps
        for profile, lanes in (('mini', 16), ('ref', 320)):
            width = lanes+1
            small = (np.arange(width)%7+1).astype(np.float32)
            matrix = np.stack([np.zeros(width, np.float32), np.full(width, 2**24, np.float32),
                               small, np.full(width, -2**24, np.float32)])
            body = f'''%matrix = stablehlo.reshape %x : (tensor<1x{matrix.size}xf32>) -> tensor<4x{width}xf32>
              %zero = stablehlo.constant dense<0.0> : tensor<f32>
              %value = stablehlo.reduce(%matrix init: %zero) applies stablehlo.add across dimensions = [0]
                : (tensor<4x{width}xf32>, tensor<f32>) -> tensor<{width}xf32>'''
            with self.subTest(profile=profile):
                StaticTensorOps.run_graph(self, body, [('x', (1, matrix.size), 'runtime')],
                    {'x': matrix.reshape(1, -1)}, small, profile, 'plain')

    def test_exact_half_dot_native_cancellation_and_ties(self):
        from reference_numerics import half_matmul
        saved_path = sys.path[:]
        try:
            from collective_plan_check import compile_and_iss
        finally:
            sys.path[:] = saved_path
        for profile, lanes in (('mini', 16), ('ref', 320)):
            x = np.zeros(lanes, np.float16)
            x[:8] = [65504, 1, -65504, 1, 2**-12, 1, 2**-11, 2**-12]
            w = np.zeros((3, lanes), np.float16)
            w[0, :3] = [65504, 2**-24, 65504]
            w[1, 3:5] = [1, 2**-12]
            w[2, 5:8] = [1, 2**-12, 2**-12]
            expected = half_matmul(x[None], w.T, lanes)[0]
            np.testing.assert_array_equal(expected.view(np.uint32),
                np.array([2**-24, 1, 1+2**-22], np.float32).view(np.uint32))
            source = f"""module {{
              tsp_tile.resident @W : tensor<3x{lanes}xf16> role "weight" arg 1
              func.func @tile(%x: vector<{lanes}xf16>) -> vector<{lanes}xf32> {{
                %result = tsp_tile.matvec @W [0 len 3, 0 len {lanes}], %x
                  : vector<{lanes}xf16> -> vector<{lanes}xf32>
                return %result : vector<{lanes}xf32>
              }} }}"""
            tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                result = compile_and_iss(source, {'W': w}, [x], *tools, work, profile=profile, latencies=('209',))
                actual = result['got'][0][:3]
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_profile_sum_native_chunk_and_superlane_order(self):
        from test_static_tensor_ops import StaticTensorOps
        from reference_numerics import profile_sum
        for profile, lanes in (('mini', 16), ('ref', 320)):
            size = lanes+1
            x = np.zeros((1, size), np.float32)
            x[0, [0, 1, lanes]] = [2**24, -2**24, 1]
            body = f"""%zero = stablehlo.constant dense<0.0> : tensor<f32>
              %value = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [1]
                : (tensor<1x{size}xf32>, tensor<f32>) -> tensor<1xf32>"""
            with self.subTest(profile=profile):
                StaticTensorOps.run_graph(self, body, [('x', x.shape, 'runtime')], {'x': x},
                    profile_sum(x, lanes), profile, 'plain')


if __name__ == '__main__':
    unittest.main()
