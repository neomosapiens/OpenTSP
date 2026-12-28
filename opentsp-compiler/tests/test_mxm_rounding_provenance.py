"""Lossless tail masking must preserve proven MXM operand precision."""
import os
import re
import subprocess
import unittest


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native lowering')
class MxmRoundingProvenance(unittest.TestCase):
    def source(self, kind='rounded'):
        selection = '%xr'
        extra = ''
        if kind == 'unrounded': selection = '%a'
        if kind == 'mixed':
            extra = '''%z = stablehlo.constant dense<0.0> : tensor<1x19xf32>
              %p = stablehlo.compare GT, %x, %z, FLOAT : (tensor<1x19xf32>, tensor<1x19xf32>) -> tensor<1x19xi1>
              %s = stablehlo.select %p, %xr, %a : tensor<1x19xi1>, tensor<1x19xf32>'''
            selection = '%s'
        return f'''module {{ func.func @main(
            %x: tensor<1x19xf32> {{opentsp.role="runtime", opentsp.name="x"}},
            %w: tensor<33x19xf16> {{opentsp.role="weight", opentsp.name="w"}}) -> tensor<1x33xf32> {{
          %bias = stablehlo.constant dense<1.0> : tensor<1x19xf32>
          %a = stablehlo.add %x, %bias : tensor<1x19xf32>
          %h = stablehlo.convert %a : (tensor<1x19xf32>) -> tensor<1x19xf16>
          %xr = stablehlo.convert %h : (tensor<1x19xf16>) -> tensor<1x19xf32>
          %wf = stablehlo.convert %w : (tensor<33x19xf16>) -> tensor<33x19xf32>
          {extra}
          %y = stablehlo.dot_general {selection}, %wf, contracting_dims = [1] x [1]
            : (tensor<1x19xf32>, tensor<33x19xf32>) -> tensor<1x33xf32>
          return %y : tensor<1x33xf32> }} }}'''

    def lower(self, kind):
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini',
            '--tspc-lower-general=machine=mini', '--mlir-print-op-generic'],
            input=self.source(kind), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_rounded_tail_stays_a_resident_mxm_without_scalar_weight_vectors(self):
        source = self.lower('rounded')
        self.assertNotRegex(source, r'"tsp_tile.load"[^\n]*table = @w')
        self.assertRegex(source, r'"tsp_tile.matvec"[^\n]*cols = 3 : i64')
        self.assertRegex(source, r'"tsp_tile.matvec"[^\n]*cols = 16 : i64')

    def test_unrounded_data_and_one_unrounded_select_arm_keep_full_source_precision(self):
        for kind in ('unrounded', 'mixed'):
            with self.subTest(kind=kind):
                source = self.lower(kind)
                self.assertNotIn('"tsp_tile.matvec"', source)
                self.assertGreater(len(re.findall(r'"tsp_tile.load"[^\n]*table = @w', source)), 0)

    @unittest.skipUnless(all(os.environ.get(name) for name in ('TSPC_SCHED', 'OTS_ASM')),
                         'requires scheduler and ISS')
    def test_masked_rounded_tail_executes_against_independent_source_dot(self):
        import tempfile
        import numpy as np
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        x = ((np.arange(19)%7-3)/8).astype(np.float32)[None]
        weights = ((np.arange(33*19).reshape(33, 19)%5-2)/4).astype(np.float16)
        rounded = (x+np.float32(1)).astype(np.float16).astype(np.float64)
        expected = (rounded@weights.astype(np.float64).T).astype(np.float32)
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                manifest = DeploymentManifest.read(compile_tensor_program(self.source(), *tools,
                    work_dir=work, profile=profile, compilation_mode='optimized'))
                topology = manifest.topology()
                cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                       {'w': weights}.__getitem__)
                try:
                    result = cluster.invoke_replica(0, {'x': x})
                    np.testing.assert_array_equal(result.outputs['output_0'], expected)
                    self.assertGreater(result.cycles, 0)
                finally: cluster.close()


if __name__ == '__main__': unittest.main()
