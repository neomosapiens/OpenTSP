"""PyTorch export through admitted tensor execution for static window graphs."""
import os
import tempfile
import unittest

import numpy as np


class FxWindows(unittest.TestCase):
    def capture(self, step, args):
        from tspc import fx
        specs = [(f'a{i}', list(a.shape), 'f32', 'runtime' if i == 0 else 'weight')
                 for i, a in enumerate(args)]
        return fx.module(step, specs, args)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def execute(self, step, args, profile='ref', *, max_ulps=0):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        source = self.capture(step, args)
        expected = step(*args).detach().numpy()
        weights = {f'a{i}': a.detach().numpy() for i, a in enumerate(args) if i}
        with tempfile.TemporaryDirectory() as work:
            bundle = DeploymentManifest.read(compile_tensor_program(source, os.environ['TSPC_OPT'],
                os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], work_dir=work, profile=profile,
                output_names=['result']))
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(bundle, [0], bundle.topology()), weights.__getitem__)
            try:
                actual = cluster.invoke_replica(0, {'a0': args[0].detach().numpy()}).outputs['result']
                if max_ulps:
                    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
                    np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected))
                    exact = (expected == 0) | np.isinf(expected)
                    np.testing.assert_array_equal(actual[exact].view(np.uint32), expected[exact].view(np.uint32))
                    def ordered(values):
                        bits = values.view(np.uint32).astype(np.int64)
                        return np.where(bits & 0x80000000, 0xffffffff-bits, bits+0x80000000)
                    finite = np.isfinite(expected)
                    distance = np.abs(ordered(actual[finite])-ordered(expected[finite]))
                    self.assertLessEqual(int(distance.max(initial=0)), max_ulps)
                else:
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            finally:
                cluster.close()

    def test_export_pad_and_flip(self):
        import torch
        import torch.nn.functional as f
        class Step(torch.nn.Module):
            def forward(self, x):
                return torch.flip(f.pad(x, [-1, 2, 1, 0], value=-0.), [2, 3])
        source = self.capture(Step(), [torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)])
        self.assertIn('stablehlo.pad', source)
        self.assertIn('stablehlo.reverse', source)

    def test_export_convolution_and_pooling(self):
        import torch
        import torch.nn.functional as f
        class Step(torch.nn.Module):
            def forward(self, x, w):
                return f.avg_pool2d(f.max_pool2d(f.conv2d(x, w), 2), 2)
        source = self.capture(Step(), [torch.ones(1, 1, 8, 8), torch.ones(2, 1, 2, 2)])
        self.assertIn('stablehlo.convolution', source)
        self.assertIn('stablehlo.reduce_window', source)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_composed_vision_block(self):
        import torch
        import torch.nn.functional as f
        class Step(torch.nn.Module):
            def forward(self, x, kernel, bias, projection):
                y = f.relu(f.conv2d(x, kernel, bias))
                y = f.avg_pool2d(y, 2, stride=1)
                return f.linear(y.reshape(1, -1), projection)
        args = [(torch.arange(16, dtype=torch.float32)-5).reshape(1, 1, 4, 4)/8,
                torch.tensor([[[[.25, -.125], [.5, .25]]]]), torch.tensor([.125]),
                torch.tensor([[.25, -.5, .5, 1.], [-.25, .5, 1., -.5]])]
        self.execute(Step(), args)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_pad_flip_native_profiles(self):
        import torch
        import torch.nn.functional as f
        class Step(torch.nn.Module):
            def forward(self, x):
                return torch.flip(f.pad(x, [-1, 2, 1, 0], value=-0.), [2, 3])
        x = torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)
        x[0, 0, 0, 1] = -0.
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile):
                self.execute(Step(), [x], profile)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_average_pool_excludes_padding_when_requested(self):
        import torch
        import torch.nn.functional as f
        class Step(torch.nn.Module):
            def forward(self, x):
                return f.avg_pool2d(x, 2, stride=1, padding=1, count_include_pad=False)
        self.execute(Step(), [torch.tensor([[[[1., -2.], [3., 4.]]]])], max_ulps=4)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_padding_nonfinite_values(self):
        import torch
        import torch.nn.functional as f
        class Step(torch.nn.Module):
            def __init__(self, value):
                super().__init__()
                self.value = value
            def forward(self, x):
                return f.pad(x, [1, 1], value=self.value)
        for value in (float('inf'), float('-inf'), float('nan')):
            with self.subTest(value=value):
                self.execute(Step(value), [torch.tensor([[[2.]]])])

    def test_pool_index_outputs_and_ceil_mode_are_explicit_refusals(self):
        import torch
        import torch.nn.functional as f
        class Indices(torch.nn.Module):
            def forward(self, x):
                return f.max_pool2d(x, 2, return_indices=True)
        class Ceil(torch.nn.Module):
            def forward(self, x):
                return f.avg_pool2d(x, 2, ceil_mode=True)
        for step, message in ((Indices(), 'pool index outputs'), (Ceil(), 'ceil_mode')):
            with self.subTest(message=message), self.assertRaisesRegex(NotImplementedError, message):
                self.capture(step, [torch.ones(1, 1, 3, 3)])


if __name__ == '__main__':
    unittest.main()
