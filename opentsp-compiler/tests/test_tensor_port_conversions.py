"""Lossless transport and source conversions for independently compiled kernels."""
import os
import tempfile
import unittest
import numpy as np


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class TensorPortConversions(unittest.TestCase):
    def execute(self, source, value, expected):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work,
                                                                           profile=profile))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                try:
                    actual = cluster.replicas[0].invoke({'x': value}).outputs
                    for index, array in enumerate(expected):
                        np.testing.assert_array_equal(actual[f'output_{index}'], array)
                finally:
                    cluster.close()

    def test_nonuniform_predicate_constant_preserves_tensor_selection(self):
        source = '''module { func.func @main(%x: tensor<1x5xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x5xf32> {
          %p = stablehlo.constant dense<[[true, false, true, false, false]]> : tensor<1x5xi1>
          %z = stablehlo.constant dense<0.0> : tensor<1x5xf32>
          %r = stablehlo.select %p, %x, %z : tensor<1x5xi1>, tensor<1x5xf32>
          return %r : tensor<1x5xf32> } }'''
        x = np.array([[1., -2., 3., -4., 5.]], np.float32)
        self.execute(source, x, [np.array([[1., 0., 3., 0., 0.]], np.float32)])

    def test_predicate_and_signed_byte_transport(self):
        source = '''module { func.func @main(%x: tensor<1x9xi32>
          {opentsp.name="x", opentsp.role="runtime"}) -> (tensor<1x9xi32>, tensor<1x9xi32>) {
          %p = stablehlo.convert %x : (tensor<1x9xi32>) -> tensor<1x9xi1>
          %b = stablehlo.convert %p : (tensor<1x9xi1>) -> tensor<1x9xi32>
          %i = stablehlo.convert %x : (tensor<1x9xi32>) -> tensor<1x9xi8>
          %r = stablehlo.convert %i : (tensor<1x9xi8>) -> tensor<1x9xi32>
          return %b, %r : tensor<1x9xi32>, tensor<1x9xi32> } }'''
        x = np.array([[-2147483648, -257, -129, -128, -1, 0, 127, 128, 257]], np.int32)
        self.execute(source, x, [(x != 0).astype(np.int32), x.astype(np.int8).astype(np.int32)])

    def test_float_to_integer_truncates_instead_of_rounding_to_nearest(self):
        x = np.array([[-2.5, -1.75, -.75, -.5, -0., .25, .5, .75, 1.75, 2.5,
                       16777216., 2147483520., -2147483648.]], np.float32)
        source = '''module { func.func @main(%x: tensor<1x13xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x13xi32> {
          %v = stablehlo.convert %x : (tensor<1x13xf32>) -> tensor<1x13xi32>
          return %v : tensor<1x13xi32> } }'''
        self.execute(source, x, [np.trunc(x).astype(np.int32)])
