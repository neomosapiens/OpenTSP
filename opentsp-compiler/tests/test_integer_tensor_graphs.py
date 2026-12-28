"""Integer tensor data composes without the decoder metadata ABI or f32 rounding."""
import os
from copy import deepcopy
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native tools and ISS')
class IntegerTensorGraphs(unittest.TestCase):
    def test_signed_unsigned_and_exact_integer_comparisons(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        source = '''module {
          func.func @main(%x: tensor<1x7xi32> {opentsp.name = "x", opentsp.role = "runtime"})
              -> (tensor<1x7xi32>, tensor<1x7xi32>, tensor<1x7xi32>) {
            %limit = stablehlo.constant dense<-1> : tensor<1x7xi32>
            %zero = stablehlo.constant dense<0> : tensor<1x7xi32>
            %values = stablehlo.constant dense<[[2147483647, -2147483648, 16777216, 16777216, -7, -2, 0]]> : tensor<1x7xi32>
            %signed = stablehlo.compare LT, %x, %limit, SIGNED : (tensor<1x7xi32>, tensor<1x7xi32>) -> tensor<1x7xi1>
            %unsigned = stablehlo.compare LT, %x, %limit, UNSIGNED : (tensor<1x7xi32>, tensor<1x7xi32>) -> tensor<1x7xi1>
            %equal = stablehlo.compare EQ, %x, %values, SIGNED : (tensor<1x7xi32>, tensor<1x7xi32>) -> tensor<1x7xi1>
            %a = stablehlo.select %signed, %x, %zero : tensor<1x7xi1>, tensor<1x7xi32>
            %b = stablehlo.select %unsigned, %x, %zero : tensor<1x7xi1>, tensor<1x7xi32>
            %c = stablehlo.select %equal, %x, %zero : tensor<1x7xi1>, tensor<1x7xi32>
            return %a, %b, %c : tensor<1x7xi32>, tensor<1x7xi32>, tensor<1x7xi32>
          }
        }'''
        x = np.array([[2147483647, -2147483648, 16777217, 16777216, -7, -1, 0]], np.int32)
        values = np.array([[2147483647, -2147483648, 16777216, 16777216, -7, -2, 0]], np.int32)
        expected = [np.where(x < -1, x, 0), np.where(x.view(np.uint32) < 2**32-1, x, 0),
                    np.where(x == values, x, 0)]
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work, profile=profile))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                try:
                    actual = cluster.replicas[0].invoke({'x': x}).outputs
                    for i, value in enumerate(expected):
                        np.testing.assert_array_equal(actual[f'output_{i}'], value)
                finally:
                    cluster.close()

    def test_wrapping_arithmetic_layout_and_typed_multiple_results(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        source = '''module {
          func.func @main(%x: tensor<2x3xi32> {opentsp.name = "integer/input", opentsp.role = "runtime"})
              -> (tensor<3x2xi32>, tensor<3x2xf32>) {
            %c = stablehlo.constant dense<[[2147483647, -2147483648, 16777217], [3, -7, 1024]]> : tensor<2x3xi32>
            %s = stablehlo.add %x, %c : tensor<2x3xi32>
            %p = stablehlo.multiply %s, %c : tensor<2x3xi32>
            %t = stablehlo.transpose %p, dims = [1, 0] : (tensor<2x3xi32>) -> tensor<3x2xi32>
            %f = stablehlo.convert %t : (tensor<3x2xi32>) -> tensor<3x2xf32>
            return %t, %f : tensor<3x2xi32>, tensor<3x2xf32>
          }
        }'''
        x = np.array([[1, -1, 1], [2147483647, -2147483648, -16777217]], np.int32)
        c = np.array([[2147483647, -2147483648, 16777217], [3, -7, 1024]], np.int64)
        summed = (x.astype(np.int64)+c).astype(np.int32)
        expected = (summed.astype(np.int64)*c).astype(np.int32).T
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                path = compile_tensor_program(source, *tools, work_dir=work, profile=profile,
                                              output_names=('exact', 'converted'))
                manifest = DeploymentManifest.read(path)
                topology = manifest.topology()
                changed = deepcopy(manifest.data)
                changed['required_capabilities'].remove('integer_tensor_results')
                with self.assertRaisesRegex(Exception, 'integer tensor results'):
                    admit_cluster(DeploymentManifest(manifest.root, changed), range(topology['chips']), topology)
                changed = deepcopy(manifest.data)
                changed['tensor_signature']['outputs'][0]['dtype'] = 'f32'
                with self.assertRaisesRegex(Exception, 'compiled results'):
                    admit_cluster(DeploymentManifest(manifest.root, changed), range(topology['chips']), topology)
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                try:
                    actual = cluster.replicas[0].invoke({'integer/input': x}).outputs
                    self.assertEqual(actual['exact'].dtype, np.dtype('int32'))
                    np.testing.assert_array_equal(actual['exact'], expected)
                    np.testing.assert_array_equal(actual['converted'], expected.astype(np.float32))
                finally:
                    cluster.close()


if __name__ == '__main__':
    unittest.main()
