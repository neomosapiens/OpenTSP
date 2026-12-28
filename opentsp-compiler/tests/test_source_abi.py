"""Source wave ABI and legalization preconditions must fail before emission."""
import os
import subprocess
import unittest


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native compiler')
class SourceABI(unittest.TestCase):
    @unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_SCHED', 'OTS_ASM')), 'requires scheduler and ISS')
    def test_integer_only_raw_wave_has_one_numeric_value_per_row(self):
        import tempfile
        import numpy as np
        from collective_plan_check import compile_and_iss
        from tspc import machine, step_args
        self.addCleanup(machine.use, 'ref')
        for profile in ('mini', 'ref'):
            lanes = machine.use(profile).vlanes
            # More wave rows than lanes catches accidental chunks(R) argument
            # packing for scalar-per-row integer tensors.
            rows = lanes+1 if profile == 'mini' else 2
            source = f'''module {{ func.func @main(%indices: tensor<{rows}xi32>
              {{opentsp.name="indices", opentsp.role="runtime"}}) -> tensor<{rows}x2xf32> {{
              %f = stablehlo.convert %indices : (tensor<{rows}xi32>) -> tensor<{rows}xf32>
              %r = stablehlo.broadcast_in_dim %f, dims = [0] : (tensor<{rows}xf32>) -> tensor<{rows}x2xf32>
              return %r : tensor<{rows}x2xf32> }} }}'''
            lowered = subprocess.run([os.environ['TSPC_OPT'], f'--tspc-machine={profile}',
                f'--tspc-lower-general=machine={profile}', '--mlir-print-op-generic'],
                input=source, text=True, capture_output=True)
            self.assertEqual(lowered.returncode, 0, lowered.stderr)
            values = (np.arange(rows)-3).astype(np.int32)
            listing = step_args.arg_listing(lowered.stdout)
            self.assertEqual(sum(d[0] == 'mask' for d in listing), rows)
            args = step_args.l1_args(listing, {'indices': values}, lanes, lambda _: [])
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
                result = compile_and_iss(lowered.stdout, {}, args, *tools, work, profile=profile, latencies=('209',))
                self.assertEqual(len(result['got']), rows)
                for value, output in zip(values, result['got']):
                    expected = np.zeros(lanes, np.float32)
                    expected[:2] = value
                    np.testing.assert_array_equal(output, expected)

    def test_raw_decoder_float_inputs_require_shared_wave_rows(self):
        for extra, body in [
            ('%w: tensor<3x1xf32> {opentsp.name="w", opentsp.role="runtime"}',
             '%v = stablehlo.add %x, %x : tensor<1x4xf32>'),
            ('%w: tensor<4xf32> {opentsp.name="w", opentsp.role="runtime"}',
             '%v = stablehlo.add %x, %x : tensor<1x4xf32>'),
        ]:
            source=f'''module {{ func.func @main(%x: tensor<1x4xf32>
              {{opentsp.name="x", opentsp.role="runtime"}}, {extra}) -> tensor<1x4xf32> {{
              {body}
              return %v : tensor<1x4xf32> }} }}'''
            for flag in ('--tspc-lower-general=machine=mini','--tspc-partition=machine=mini'):
                with self.subTest(extra=extra,flag=flag):
                    result=subprocess.run([os.environ['TSPC_OPT'],'--tspc-machine=mini',flag],input=source,text=True,capture_output=True)
                    self.assertNotEqual(result.returncode,0,result.stdout)
                    self.assertIn('shared leading wave rows',result.stderr)

    def test_weight_first_partition_infers_rows_from_runtime(self):
        source='''module { func.func @main(%w: tensor<4xf32> {opentsp.name="w", opentsp.role="weight"},
          %x: tensor<1x4xf32> {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
          %b = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<4xf32>) -> tensor<1x4xf32>
          %v = stablehlo.add %x, %b : tensor<1x4xf32>
          return %v : tensor<1x4xf32> } }'''
        result=subprocess.run([os.environ['TSPC_OPT'],'--tspc-machine=mini','--tspc-partition=machine=mini','--mlir-print-op-generic'],input=source,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        from mlir import ir
        from mlir.dialects import stablehlo
        with ir.Context() as ctx:
            stablehlo.register_dialect(ctx); ctx.allow_unregistered_dialects=True
            module=ir.Module.parse(result.stdout)
            plan=ir.DictAttr(module.operation.attributes['tsp_part.plan'])
            self.assertEqual(ir.IntegerAttr(plan['rows']).value,1)

    def test_residual_partition_is_independent_of_resident_argument_order(self):
        body = []
        value = '%x'
        for i in range(4):
            body.append(f'%d{i} = stablehlo.dot_general {value}, %w, contracting_dims = [1] x [1] : '
                        '(tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>')
            body.append(f'%r{i} = stablehlo.add {value}, %d{i} : tensor<1x2xf32>')
            value = f'%r{i}'
        signatures = [
            '%x: tensor<1x2xf32> {opentsp.name="x", opentsp.role="runtime"}',
            '%w: tensor<2x2xf32> {opentsp.name="w", opentsp.role="weight"}']
        stages = []
        from mlir import ir
        from mlir.dialects import stablehlo
        for arguments in (signatures, signatures[::-1]):
            source = ('module { func.func @main(' + ', '.join(arguments) + ') -> tensor<1x2xf32> {\n'
                      + '\n'.join(body) + '\n return %r3 : tensor<1x2xf32> } }')
            result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini',
                '--tspc-partition=machine=mini stages=2', '--mlir-print-op-generic'],
                input=source, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with ir.Context() as ctx:
                stablehlo.register_dialect(ctx); ctx.allow_unregistered_dialects = True
                module = ir.Module.parse(result.stdout)
                main = next(op for op in module.body.operations if op.operation.name == 'func.func')
                stages.append([ir.IntegerAttr(op.attributes['tsp_part.stage']).value
                               for op in main.regions[0].blocks[0].operations if op.operation.name != 'func.return'])
        self.assertEqual(stages[0], stages[1])
        self.assertEqual(set(stages[0]), {0, 1})

    def test_constant_only_partition_has_one_row(self):
        source = '''module { func.func @main() -> tensor<1x2xf32> {
          %v = stablehlo.constant dense<1.0> : tensor<1x2xf32>
          return %v : tensor<1x2xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini',
                                 '--tspc-partition=machine=mini', '--mlir-print-op-generic'],
                                input=source, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('rows = 1 : i64', result.stdout)

    def test_source_legalization_requires_replicated_operands(self):
        for metadata in ('dims = [{axes = [], open = false}, {axes = ["tp"], open = false}]',
                         'dims = [{axes = [], open = false}, {axes = [], open = false}], partial = [{axis = "tp", kind = "sum"}]'):
            source=f'''module {{ tsp_part.mesh @m axes [{{name="tp", size=2 : i64}}]
              func.func @main(%x: tensor<1x3xf32>
              {{tsp_part.sharding = {{mesh=@m, {metadata}}}}}) -> tensor<1x5xf32> {{
              %z = stablehlo.constant dense<0.0> : tensor<f32>
              %r = stablehlo.pad %x, %z, low = [0,1], high = [0,1], interior = [0,0]
                : (tensor<1x3xf32>, tensor<f32>) -> tensor<1x5xf32>
              return %r : tensor<1x5xf32> }} }}'''
            for indirect in (False, True):
                candidate = source.replace('%r = stablehlo.pad %x',
                    '%v = stablehlo.add %x, %x : tensor<1x3xf32>\n %r = stablehlo.pad %v') if indirect else source
                result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                        input=candidate, text=True, capture_output=True)
                with self.subTest(metadata=metadata, indirect=indirect):
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn('nonreplicated shardings', result.stderr)

if __name__=='__main__':unittest.main()
