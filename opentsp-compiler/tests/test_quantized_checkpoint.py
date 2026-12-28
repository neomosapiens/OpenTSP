"""Packed checkpoint identity, exact expansion and pre-device corruption checks."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


class QuantizedCheckpointTests(unittest.TestCase):
    def test_explicit_half_exceptions_preserve_storage_and_identity(self):
        from tspc.quantized_checkpoint import prepare_checkpoint, QuantizedCheckpoint
        from tspc.quantization import QuantizationSpec
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'checkpoint'
            values = {'w': np.ones((2, 3), np.float32),
                      'embedding': np.array([[.123456, -0., 65504.]], np.float32)}
            prepare_checkpoint(root, values, {'w': .25}, QuantizationSpec(), provenance={},
                               exception_dtypes={'embedding': 'f16'})
            checkpoint = QuantizedCheckpoint(root)
            self.assertEqual(checkpoint.manifest['bindings']['embedding']['kind'], 'f16')
            actual = checkpoint.resident('embedding')
            self.assertEqual(actual.dtype, np.float16)
            np.testing.assert_array_equal(actual.view(np.uint16), values['embedding'].astype(np.float16).view(np.uint16))
            for exceptions in ({'missing': 'f16'}, {'w': 'f16'}, {'embedding': 'bf16'}):
                with self.subTest(exceptions=exceptions), self.assertRaises(ValueError):
                    prepare_checkpoint(Path(temp)/'invalid', values, {'w': .25}, QuantizationSpec(),
                                       provenance={}, exception_dtypes=exceptions)
            values['embedding'][0, 0] = 1.e30
            with self.assertRaisesRegex(ValueError, 'finite|overflow'):
                prepare_checkpoint(Path(temp)/'overflow', values, {'w': .25}, QuantizationSpec(),
                                   provenance={}, exception_dtypes={'embedding': 'f16'})

    def test_serving_package_is_complete_verified_and_atomic(self):
        from tspc.quantized_checkpoint import prepare_checkpoint, QuantizedCheckpoint, package_checkpoint, package_metadata
        from tspc.quantization import QuantizationSpec
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp)/'source', Path(temp)/'serving'
            prepare_checkpoint(source, {'w': np.ones((2, 3), np.float32)}, {'w': .25},
                               QuantizationSpec(), provenance={})
            checkpoint = QuantizedCheckpoint(source)
            package_checkpoint(checkpoint, output, {'config.json': b'{"model_type":"example"}', 'LICENSE': b'example'})
            self.assertEqual(QuantizedCheckpoint(output).identity, checkpoint.identity)
            np.testing.assert_array_equal(QuantizedCheckpoint(output).resident('w'), checkpoint.resident('w'))
            self.assertEqual((output/'LICENSE').read_bytes(), b'example')
            self.assertEqual(package_metadata(output)['config.json'], b'{"model_type":"example"}')
            (output/'config.json').write_bytes(b'{"model_type":"wrong"}')
            with self.assertRaisesRegex(ValueError, 'metadata digest'):
                package_metadata(output)
            with self.assertRaisesRegex(ValueError, 'exists'):
                package_checkpoint(checkpoint, output, {})
            invalid = Path(temp)/'invalid'
            with self.assertRaisesRegex(ValueError, 'metadata'):
                package_checkpoint(checkpoint, invalid, {'../escape': b'bad'})
            self.assertFalse(invalid.exists())
            payload = source/checkpoint.manifest['bindings']['w']['file']
            payload.write_bytes(payload.read_bytes()+b'corruption')
            with self.assertRaisesRegex(ValueError, 'digest'):
                package_checkpoint(checkpoint, invalid, {'config.json': b'{}'})
            self.assertFalse(invalid.exists())

    def test_dynamic_variant_has_no_static_activation_parameters(self):
        from tspc.quantized_checkpoint import prepare_checkpoint, QuantizedCheckpoint
        from tspc.quantization import QuantizationSpec
        spec = QuantizationSpec(version=2, group_size=2, activation='dynamic_symmetric_per_row',
                                activation_scaling='square_rsqrt_f32')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'checkpoint'
            prepare_checkpoint(root, {'w': np.arange(6, dtype=np.float32).reshape(2, 3)}, {'w': None}, spec, provenance={})
            checkpoint = QuantizedCheckpoint(root)
            self.assertNotIn('w_activation', checkpoint.manifest['bindings'])
            self.assertEqual(checkpoint.resident('w').dtype, np.int8)
            self.assertEqual(checkpoint.resident('w_scales').shape, (2, 2))

    def test_roundtrip_bindings_and_corruption(self):
        from tspc.quantized_checkpoint import prepare_checkpoint, QuantizedCheckpoint
        from tspc.quantization import QuantizationSpec, quantize_weights, unpack_int4
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'checkpoint'
            weights = {'matrix': np.arange(15, dtype=np.float32).reshape(3, 5)/8,
                       'norm': np.ones(3, np.float32)}
            spec = QuantizationSpec(group_size=3)
            prepare_checkpoint(root, weights, {'matrix': .125}, spec, provenance={'source_sha256': 'a'*64})
            checkpoint = QuantizedCheckpoint(root)
            packed, scales = quantize_weights(weights['matrix'], spec)
            np.testing.assert_array_equal(checkpoint.resident('matrix'), unpack_int4(packed, [3, 5]))
            np.testing.assert_array_equal(checkpoint.resident('matrix_scales'), scales.T)
            np.testing.assert_array_equal(checkpoint.resident('matrix_activation'), [.125, 8.])
            np.testing.assert_array_equal(checkpoint.resident('norm'), weights['norm'])
            self.assertEqual(checkpoint.spec, spec)
            self.assertEqual(len(checkpoint.identity), 64)
            payload = root/checkpoint.manifest['bindings']['matrix']['file']
            payload.write_bytes(payload.read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError, 'digest'):
                QuantizedCheckpoint(root).resident('matrix')

    def test_invalid_scales_and_name_collision_leave_no_admitted_checkpoint(self):
        from tspc.quantized_checkpoint import prepare_checkpoint
        from tspc.quantization import QuantizationSpec
        for scale in (0., -1., float('nan'), 1.e-45):
            with self.subTest(scale=scale), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)/'checkpoint'
                with self.assertRaises(ValueError):
                    prepare_checkpoint(root, {'w': np.ones((2, 3), np.float32)}, {'w': scale},
                                       QuantizationSpec(), provenance={})
                self.assertFalse((root/'quantization.json').exists())
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'collision'):
                prepare_checkpoint(Path(temp)/'checkpoint', {'w': np.ones((2, 3), np.float32),
                    'w_scales': np.ones(2, np.float32)}, {'w': .25}, QuantizationSpec(), provenance={})

    def test_manifest_path_escape_and_descriptor_mutation_are_refused(self):
        from tspc.quantized_checkpoint import prepare_checkpoint, QuantizedCheckpoint
        from tspc.quantization import QuantizationSpec
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'checkpoint'
            prepare_checkpoint(root, {'w': np.ones((2, 3), np.float32)}, {'w': .25},
                               QuantizationSpec(), provenance={})
            path = root/'quantization.json'
            manifest = json.loads(path.read_text())
            manifest['bindings']['w']['file'] = '../escape.npy'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'path'):
                QuantizedCheckpoint(root)


if __name__ == '__main__':
    unittest.main()
