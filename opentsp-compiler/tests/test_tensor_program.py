"""General tensor deployment uses named inputs and outputs without sequence metadata."""
import os
import tempfile
import unittest

import numpy as np


class TensorProgram(unittest.TestCase):
    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_integer_input_conversion_is_device_arithmetic(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        graph = '''module { func.func @main(%indices: tensor<2x3xi32>
          {opentsp.name="indices", opentsp.role="runtime"}) -> tensor<2x3xf32> {
          %values = stablehlo.convert %indices : (tensor<2x3xi32>) -> tensor<2x3xf32>
          return %values : tensor<2x3xf32> } }'''
        values = np.array([[0, -1, 248319], [16777217, -16777217, 2147483647]], np.int32)
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(graph, os.environ['TSPC_OPT'],
                    os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], work_dir=work, profile=profile))
                topology = manifest.topology()
                cluster = BundleLoader(os.environ['OTS_ASM']).load(
                    admit_cluster(manifest, range(topology['chips']), topology), lambda _: None)
                try:
                    actual = cluster.replicas[0].invoke({'indices': values}).outputs['output_0']
                    np.testing.assert_array_equal(actual, values.astype(np.float32))
                    with self.assertRaisesRegex(Exception, 'dtype'):
                        cluster.replicas[0].invoke({'indices': values.astype(np.float32)})
                finally:
                    cluster.close()

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_constant_only_scalar_graph(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        graph = '''module { func.func @main() -> tensor<f32> {
          %value = stablehlo.constant dense<1.0001> : tensor<f32>
          return %value : tensor<f32> } }'''
        with tempfile.TemporaryDirectory() as work:
            manifest = DeploymentManifest.read(compile_tensor_program(graph, os.environ['TSPC_OPT'],
                os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], work_dir=work, profile='mini'))
            topology = manifest.topology()
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(manifest, range(topology['chips']), topology), lambda _: None)
            try:
                np.testing.assert_array_equal(cluster.replicas[0].invoke({}).outputs['output_0'],
                                              np.asarray(1.0001, np.float32))
            finally:
                cluster.close()

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_scalar_broadcast_preserves_full_f32_range_and_zero_sign(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        graph = '''module { func.func @main(%x: tensor<f32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
          %y = stablehlo.broadcast_in_dim %x, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
          return %y : tensor<1x4xf32> } }'''
        with tempfile.TemporaryDirectory() as work:
            manifest = DeploymentManifest.read(compile_tensor_program(graph, os.environ['TSPC_OPT'],
                os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], work_dir=work, output_names=['broadcast']))
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(manifest, [0], manifest.topology()), lambda _: None)
            self.addCleanup(cluster.close)
            for value in (0., -0., 1.e10, -1.e10, 1.e-30, -1.e-30, np.inf, -np.inf, np.nan):
                with self.subTest(value=value):
                    result = cluster.invoke_replica(0, {'x': np.asarray(value, np.float32)})
                    want = np.full((1, 4), value, np.float32)
                    np.testing.assert_array_equal(result.outputs['broadcast'].view(np.uint32), want.view(np.uint32))

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_multiply_padding_cannot_pollute_source_reduction(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        graph = '''module { func.func @main(%x: tensor<1x3xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1xf32> {
          %c = stablehlo.constant dense<0x7F800000> : tensor<1x3xf32>
          %m = stablehlo.multiply %x, %c : tensor<1x3xf32>
          %z = stablehlo.constant dense<0.0> : tensor<f32>
          %s = stablehlo.reduce(%m init: %z) applies stablehlo.add across dimensions = [1]
            : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>
          return %s : tensor<1xf32> } }'''
        with tempfile.TemporaryDirectory() as work:
            manifest = DeploymentManifest.read(compile_tensor_program(graph, os.environ['TSPC_OPT'],
                os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], work_dir=work, output_names=['sum']))
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(manifest, [0], manifest.topology()), lambda _: None)
            self.addCleanup(cluster.close)
            result = cluster.invoke_replica(0, {'x': np.array([[1, 2, 3]], np.float32)})
            np.testing.assert_array_equal(result.outputs['sum'], np.array([np.inf], np.float32))

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_conversions_round_constants_and_resident_weights(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        graph = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}, %w: tensor<1x4xf32>
          {opentsp.name="w", opentsp.role="weight"}) -> (tensor<1x4xf32>, tensor<1x4xf32>) {
          %c = stablehlo.constant dense<1.000244140625> : tensor<1x4xf32>
          %ch = stablehlo.convert %c : (tensor<1x4xf32>) -> tensor<1x4xf16>
          %cf = stablehlo.convert %ch : (tensor<1x4xf16>) -> tensor<1x4xf32>
          %wh = stablehlo.convert %w : (tensor<1x4xf32>) -> tensor<1x4xf16>
          %wf = stablehlo.convert %wh : (tensor<1x4xf16>) -> tensor<1x4xf32>
          %a = stablehlo.add %x, %cf : tensor<1x4xf32>
          %b = stablehlo.add %x, %wf : tensor<1x4xf32>
          return %a, %b : tensor<1x4xf32>, tensor<1x4xf32> } }'''
        weights = np.array([[1.000244140625, 1.0007, -1.000244140625, 7.000244]], np.float32)
        with tempfile.TemporaryDirectory() as work:
            index = compile_tensor_program(graph, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'],
                                           os.environ['OTS_ASM'], work_dir=work, output_names=['constant', 'weight'])
            manifest = DeploymentManifest.read(index)
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(manifest, [0], manifest.topology()), lambda _: weights)
            self.addCleanup(cluster.close)
            result = cluster.invoke_replica(0, {'x': np.zeros((1, 4), np.float32)})
            np.testing.assert_array_equal(result.outputs['constant'], np.ones((1, 4), np.float32))
            np.testing.assert_array_equal(result.outputs['weight'], weights.astype(np.float16).astype(np.float32))

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED')),
                         'requires native compiler')
    def test_selected_realization_accepts_an_independent_provider(self):
        from tspc.realize import verify_selected_plan_cost_only
        class Provider:
            layers, vocab, model_dir = 1, 4, 'external_provider'
            def make_stage_l0(self, *args, **options):
                return '''module { func.func @main(%x: tensor<1x4xf32>
                  {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
                  %y = stablehlo.add %x, %x : tensor<1x4xf32>
                  return %y : tensor<1x4xf32> } }'''
        plan = {'version': 1, 'profile': 'ref', 'meshes': [
            {'name': 'm', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [0]}],
            'stages': [{'id': 0, 'mesh': 'm', 'mode': 'cutter'}]}
        result = verify_selected_plan_cost_only(Provider(), plan, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'])
        self.assertGreater(result['schedule_end'], 0)
        self.assertEqual(result['unique_compiles'], 1)
        self.assertEqual(len(result['stages']), 1)

    @unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native compiler and ISS')
    def test_named_tensor_shapes_and_multiple_results(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        graph = '''module {
  func.func @main(%x: tensor<2x3xf32> {opentsp.role="runtime", opentsp.name="x"})
      -> (tensor<2x3xf32>, tensor<2xf32>) {
    %two = stablehlo.constant dense<2.0> : tensor<2x3xf32>
    %y = stablehlo.multiply %x, %two : tensor<2x3xf32>
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %sum = stablehlo.reduce(%y init: %z) applies stablehlo.add across dimensions = [1]
      : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
    return %y, %sum : tensor<2x3xf32>, tensor<2xf32>
  }
}'''
        with tempfile.TemporaryDirectory() as root:
            index = compile_tensor_program(graph, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'],
                                           os.environ['OTS_ASM'], work_dir=root, output_names=['double', 'sum'])
            bundle = DeploymentManifest.read(index)
            self.assertEqual(bundle.data['contract_version'], '0.2')
            topology = bundle.topology()
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(bundle, range(topology['chips']), topology), lambda _: None)
            self.addCleanup(cluster.close)
            x = np.arange(6, dtype=np.float32).reshape(2, 3)
            result = cluster.replicas[0].invoke({'x': x})
            np.testing.assert_array_equal(result.outputs['double'], x * 2)
            np.testing.assert_array_equal(result.outputs['sum'], (x * 2).sum(axis=1))
            self.assertGreater(result.cycles, 0)
            with self.assertRaisesRegex(Exception, 'shape or dtype'):
                cluster.replicas[0].invoke({'x': x.astype(np.float16)})


if __name__ == '__main__':
    unittest.main()
