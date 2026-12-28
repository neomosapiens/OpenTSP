"""Grouped W4A8 source semantics; integer oracle is independent of lowering."""
import os
import json
from copy import deepcopy
import tempfile
import unittest

import numpy as np


def oracle(x, w, scales, activation_scale, group, reciprocal=None):
    reciprocal = np.float32(1) / np.float32(activation_scale) if reciprocal is None else reciprocal
    q = np.clip(np.rint(x * reciprocal), -127, 127).astype(np.int8)
    result = np.zeros((*x.shape[:-1], w.shape[0]), np.float32)
    for g, start in enumerate(range(0, w.shape[1], group)):
        dot = (q[..., start:start+group].astype(np.int64)
               @ w[:, start:start+group].astype(np.int64).T).astype(np.int32)
        part = dot.astype(np.float32) * scales[g]
        result = result + part * np.float32(activation_scale)
    return result


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native tools, Torch and ISS')
class QuantizedLinear(unittest.TestCase):
    def test_dynamic_group_quantization_is_independent_of_other_group_outliers(self):
        import torch
        from tspc import fx, ops, tensor
        from tspc.quantization import QuantizationSpec
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        group = 7
        rng = np.random.default_rng(6249)
        x = (rng.integers(-7, 8, (2, 19))/8).astype(np.float32)
        x[0, :7] *= np.float32(256)
        x[1, 7:14] = 0
        weight = rng.integers(-7, 8, (3, 19), dtype=np.int8)
        scales = (rng.integers(1, 5, (3, 3))/32).astype(np.float32)
        expected = np.zeros((2, 3), np.float32)
        for index, start in enumerate(range(0, x.shape[1], group)):
            part = x[:, start:start+group]
            a = np.maximum(np.max(np.abs(part), -1, keepdims=True)*np.float32(1/127), np.float32(2.**-120))
            root = (1/np.sqrt(a.astype(np.float64))).astype(np.float32)
            q = np.clip(np.rint(part*(root*root)), -127, 127).astype(np.int64)
            dot = (q @ weight[:, start:start+group].astype(np.int64).T).astype(np.int32)
            expected = expected+(dot.astype(np.float32)*scales[index])*a
        expected = expected+expected
        class Graph(torch.nn.Module):
            def forward(self, x, weight, scales):
                value = ops.quantized_linear_groupwise(x, weight, scales, group)
                return value+value
        precision = QuantizationSpec(version=3, group_size=group, activation='dynamic_symmetric_per_input_group',
                                     activation_scaling='square_rsqrt_f32')
        arguments = [torch.from_numpy(a) for a in (x, weight, scales)]
        np.testing.assert_array_equal(Graph()(*arguments).numpy(), expected)
        specs = [('x', [2, 19], 'f32', 'runtime'), ('weight', [3, 19], 'i8', 'weight'),
                 ('scales', [3, 3], 'f32', 'weight')]
        source = fx.module(Graph(), specs, arguments)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        wrong = QuantizationSpec(version=2, group_size=group, activation='dynamic_symmetric_per_row',
                                 activation_scaling='square_rsqrt_f32')
        with tempfile.TemporaryDirectory() as work, self.assertRaisesRegex(Exception, 'source quantization policy/group'):
            tensor.compile_tensor_program(source, *tools, work_dir=work, profile='mini', quantization=wrong,
                                          compilation_mode='optimized')
        for profile, mode in ((p, m) for p in ('mini', 'ref') for m in ('optimized', 'functional')):
            with self.subTest(profile=profile, mode=mode), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(tensor.compile_tensor_program(source, *tools, work_dir=work,
                    profile=profile, quantization=precision, weight_banks=2, compilation_mode=mode))
                topology = manifest.topology()
                self.assertIn('quantized_w4a8_v3', manifest.data['required_capabilities'])
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                       {'weight': weight, 'scales': scales}.__getitem__)
                try:
                    np.testing.assert_array_equal(cluster.invoke_replica(0, {'x': x}).outputs['output_0'], expected)
                finally:
                    cluster.close()

    def test_dynamic_row_quantization_uses_native_maximum_and_scaling(self):
        import torch
        from tspc import fx, ops, tensor
        from tspc.quantization import QuantizationSpec
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader
        class Graph(torch.nn.Module):
            def forward(self, x, weight, scales):
                return ops.quantized_linear_dynamic(x, weight, scales, 7)
        rng = np.random.default_rng(231)
        x = (rng.standard_normal((3, 37))*3).astype(np.float32)
        x[0] = 0
        x[1] *= np.float32(1.e-30)
        weight = rng.integers(-7, 8, (19, 37), dtype=np.int8)
        scales = (rng.integers(1, 7, (6, 19))/32).astype(np.float32)
        activation = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True)*np.float32(1/127), np.float32(2.**-120))
        root = (1/np.sqrt(activation.astype(np.float64))).astype(np.float32)
        expected = oracle(x, weight, scales, activation, 7, root*root)
        specs = [('x', list(x.shape), 'f32', 'runtime'), ('weight', list(weight.shape), 'i8', 'weight'),
                 ('scales', list(scales.shape), 'f32', 'weight')]
        args = [torch.from_numpy(a) for a in (x, weight, scales)]
        np.testing.assert_array_equal(Graph()(*args).numpy(), expected)
        source = fx.module(Graph(), specs, args)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                precision = QuantizationSpec(version=2, group_size=7, activation='dynamic_symmetric_per_row',
                                             activation_scaling='square_rsqrt_f32')
                manifest = DeploymentManifest.read(tensor.compile_tensor_program(source, *tools, work_dir=work,
                                                  profile=profile, quantization=precision, weight_banks=2))
                self.assertEqual(manifest.data['weight_dtype'], 'w4a8')
                self.assertEqual(manifest.data['quantization'], precision.to_json())
                topology = manifest.topology()
                changed = deepcopy(manifest.data)
                changed['quantization']['group_size'] = 8
                with self.assertRaisesRegex(Exception, 'compiled.*precision'):
                    admit_cluster(DeploymentManifest(manifest.root, changed), range(topology['chips']), topology)
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                      {'weight': weight, 'scales': scales}.__getitem__)
                try:
                    np.testing.assert_array_equal(cluster.replicas[0].invoke({'x': x}).outputs['output_0'], expected)
                finally:
                    cluster.close()

    def test_grouped_matrix_composes_with_residual_and_multiple_uses(self):
        import torch
        from tspc import fx, ops, tensor
        from tspc.quantization import QuantizationSpec
        from tspc.loader import DeploymentManifest, admit_cluster, BundleLoader

        class Graph(torch.nn.Module):
            def __init__(self, group):
                super().__init__()
                self.group = group

            def forward(self, x, w, scales, activation):
                y = ops.quantized_linear(x, w, scales, activation, self.group)
                return y + y * 0.5

        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile, width, outputs, group in (('mini', 1, 1, 7),
                                               ('mini', 37, 1, 7),
                                               ('mini', 37, 19, 7),
                                               ('mini', 37, 3, 33),
                                               ('ref', 643, 325, 320)):
            with self.subTest(profile=profile, group=group), tempfile.TemporaryDirectory() as work:
                rng = np.random.default_rng(2026)
                x = (rng.integers(-300, 300, (2, width)) / 8).astype(np.float32)
                w = rng.integers(-7, 8, (outputs, width), dtype=np.int8)
                scales = (rng.integers(1, 7, ((width+group-1)//group, outputs)) / 32).astype(np.float32)
                scale = np.float32(.3)
                activation = np.array([scale, np.float32(1)/scale], np.float32)
                arrays = [x, w, scales, activation]
                specs = [(n, list(a.shape), d, r) for n, a, d, r in zip(
                    ('input', 'weight', 'scales', 'activation'), arrays,
                    ('f32', 'i8', 'f32', 'f32'), ('runtime', 'weight', 'weight', 'weight'))]
                model = Graph(group)
                args = [torch.from_numpy(a) for a in arrays]
                value = oracle(x, w, scales, activation[0], group)
                expected = value + value * np.float32(.5)
                np.testing.assert_array_equal(model(*args).numpy(), expected)
                source = fx.module(model, specs, args)
                path = tensor.compile_tensor_program(source, *tools, work_dir=work, profile=profile,
                                                     quantization=QuantizationSpec(group_size=group), weight_banks=2)
                manifest = DeploymentManifest.read(path)
                topology = manifest.topology()
                admitted = admit_cluster(manifest, range(topology['chips']), topology)
                # Group semantics must not create a separately padded resident
                # matrix for each group. All groups share aligned VL blocks.
                lanes = 16 if profile == 'mini' else 320
                blocks = []
                for template in manifest.data['templates'].values():
                    system = json.loads((manifest.root/template['system_manifest']).read_text())
                    for chip in system['chip']:
                        blocks.extend(p for p in chip.get('preload', [])
                                      if p.get('kind') == 'block' and p.get('sym', '').startswith('weight'))
                self.assertTrue(blocks)
                self.assertTrue(all(block['col'] % lanes == 0 for block in blocks))
                if profile == 'ref':
                    self.assertTrue(any(min(block['group']) < 44 <= max(block['group']) for block in blocks),
                                    'two-bank realization must exercise a mixed-hemisphere install')
                weights = dict(zip(('weight', 'scales', 'activation'), arrays[1:]))
                cluster = BundleLoader(tools[-1]).load(admitted, weights.__getitem__)
                try:
                    result = cluster.replicas[0].invoke({'input': x})
                    np.testing.assert_array_equal(result.outputs['output_0'], expected)
                finally:
                    cluster.close()


if __name__ == '__main__':
    unittest.main()
