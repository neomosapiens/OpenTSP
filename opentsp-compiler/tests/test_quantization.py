"""Independent integer and packing contracts; no model-name dependency."""
import json
import unittest

import numpy as np


class Quantization(unittest.TestCase):
    def test_dynamic_activation_policy_is_a_distinct_versioned_contract(self):
        from tspc.quantization import QuantizationSpec, dynamic_activation_parameters
        spec = QuantizationSpec(version=2, activation='dynamic_symmetric_per_row',
                                activation_scaling='square_rsqrt_f32')
        self.assertNotEqual(spec.identity, QuantizationSpec().identity)
        self.assertEqual(QuantizationSpec.from_json(spec.to_json()), spec)
        values = np.array([[0., 0., 0.], [1., -3., 2.], [1.e-30, -2.e-30, 0.]], np.float32)
        scale, reciprocal = dynamic_activation_parameters(values)
        expected = np.maximum(np.max(np.abs(values), axis=-1, keepdims=True)*np.float32(1/127), np.float32(2.**-120))
        root = (1/np.sqrt(expected.astype(np.float64))).astype(np.float32)
        np.testing.assert_array_equal(scale, expected)
        np.testing.assert_array_equal(reciprocal, root*root)
        self.assertTrue(np.isfinite(reciprocal).all())
        with self.assertRaises(ValueError):
            dynamic_activation_parameters(np.array([[np.nan]], np.float32))

    def test_descriptor_is_versioned_canonical_and_rejects_unknown_semantics(self):
        from tspc.quantization import QuantizationSpec
        spec = QuantizationSpec(group_size=320)
        self.assertEqual(QuantizationSpec.from_json(json.loads(json.dumps(spec.to_json()))), spec)
        self.assertEqual(spec.identity, QuantizationSpec.from_json(spec.to_json()).identity)
        self.assertNotEqual(spec.identity, QuantizationSpec(group_size=128).identity)
        for change in ({'version': 2}, {'group_size': 0}, {'weight_bits': 8},
                       {'activation_bits': 16}, {'rounding': 'truncate'},
                       {'resident_weight_bits': 4}, {'unknown': True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                QuantizationSpec.from_json({**spec.to_json(), **change})

    def test_packing_has_signed_low_even_nibbles_and_clean_odd_tail(self):
        from tspc.quantization import pack_int4, unpack_int4
        values = np.array([[-8, -1, 0, 7, 3], [7, 0, -1, -8, -2]], np.int8)
        packed = pack_int4(values)
        np.testing.assert_array_equal(packed, [[0xf8, 0x70, 0x03], [0x07, 0x8f, 0x0e]])
        np.testing.assert_array_equal(unpack_int4(packed, values.shape), values)
        for bad in (values.astype(np.int32), np.array([[8]], np.int8)):
            with self.assertRaises(ValueError):
                pack_int4(bad)
        bad = packed.copy()
        bad[0, -1] |= 0x80
        with self.assertRaises(ValueError):
            unpack_int4(bad, values.shape)

    def test_grouped_weights_tails_zero_groups_and_independent_reconstruction(self):
        from tspc.quantization import QuantizationSpec, quantize_weights, unpack_int4
        weights = np.array([[0, .5, 1, -1, 7, -7, 2], [0, 0, 0, 0, 0, 0, 0]], np.float32)
        spec = QuantizationSpec(group_size=4)
        packed, scales = quantize_weights(weights, spec)
        integers = unpack_int4(packed, weights.shape)
        np.testing.assert_array_equal(integers, [[0, 3, 7, -7, 7, -7, 2], [0, 0, 0, 0, 0, 0, 0]])
        np.testing.assert_array_equal(scales, [[np.float32(1 / 7), 1], [1, 1]])
        for row in range(2):
            for col in range(7):
                expected = np.clip(np.rint(weights[row, col] / scales[row, col // 4]), -7, 7)
                self.assertEqual(integers[row, col], expected)
        with self.assertRaises(ValueError):
            quantize_weights(np.array([[np.inf]], np.float32), spec)

    def test_static_activation_quantization_is_nearest_even_and_saturating(self):
        from tspc.quantization import quantize_activations
        values = np.array([-1000, -127, -2.5, -1.5, -.5, .5, 1.5, 2.5, 127, 1000], np.float32)
        np.testing.assert_array_equal(quantize_activations(values, np.float32(1)),
                                     [-127, -127, -2, -2, 0, 0, 2, 2, 127, 127])
        for scale in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                quantize_activations(values, scale)

    def test_activation_scaling_order_is_part_of_the_numerical_contract(self):
        from tspc.quantization import quantize_activations
        scale = np.float32(.3)
        values = (np.arange(-126, 127, dtype=np.float32) + np.float32(.5)) * scale
        expected = np.clip(np.rint(values * (np.float32(1) / scale)), -127, 127).astype(np.int8)
        # Division and reciprocal multiplication differ at several rounding ties.
        self.assertTrue(np.any(expected != np.clip(np.rint(values / scale), -127, 127)))
        np.testing.assert_array_equal(quantize_activations(values, scale), expected)


if __name__ == '__main__':
    unittest.main()
