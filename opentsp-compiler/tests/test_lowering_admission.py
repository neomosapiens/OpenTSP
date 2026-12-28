"""Unsupported source ABI combinations fail before native lowering mutates IR."""
import os
import subprocess
import unittest


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native compiler')
class LoweringAdmission(unittest.TestCase):
    def lower(self, source, flags=()):
        return subprocess.run([os.environ['TSPC_OPT'], *flags, '--tspc-lower-general=machine=ref', '--mlir-print-op-generic'],
                              input=source, text=True, capture_output=True)

    def test_unsupported_function_structure_rejects_without_asserting(self):
        argument = '%x: tensor<1x4xf32> {opentsp.name="x", opentsp.role="runtime"}'
        sources = [f'module {{ func.func private @main({argument}) -> tensor<1x4xf32> }}',
                   f'''module {{ func.func @main({argument}) -> tensor<1x4xf32> {{
                     cf.br ^next
                   ^next:
                     return %x : tensor<1x4xf32>
                   }} }}''']
        for source in sources:
            with self.subTest(source=source):
                result = self.lower(source)
                self.assertGreater(result.returncode, 0, result.stderr)
                self.assertIn('single-block static function', result.stderr)

    def test_dynamic_result_rejects_with_source_domain_diagnostic(self):
        source = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x?xf32> {
          %y = stablehlo.convert %x : (tensor<1x4xf32>) -> tensor<1x?xf32>
          return %y : tensor<1x?xf32> } }'''
        result = self.lower(source)
        self.assertGreater(result.returncode, 0, result.stderr)
        self.assertIn('results require positive static ranked tensor shapes', result.stderr)

    def test_static_shape_role_and_names_refuse(self):
        base = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
          return %x : tensor<1x4xf32> } }'''
        for source, message in ((base.replace('"runtime"', '"unknown"'), 'unsupported argument role'),
                                (base.replace('1x4', '1x?'), 'positive static'),
                                (base.replace('"x"', '""'), 'unique nonempty')):
            with self.subTest(message=message):
                result = self.lower(source)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_weight_rank_and_dtype_refuse_before_native_storage_mapping(self):
        source = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}, %w: WEIGHT
          {opentsp.name="w", opentsp.role="weight"}) -> tensor<1x4xf32> {
          return %x : tensor<1x4xf32> } }'''
        for weight in ('tensor<f32>', 'tensor<2x4xbf16>', 'tensor<2x4xi64>', 'tensor<2x4xf64>'):
            with self.subTest(weight=weight):
                result = self.lower(source.replace('WEIGHT', weight))
                self.assertGreater(result.returncode, 0, result.stderr)
                self.assertIn('weight', result.stderr)

    def test_positive_strided_slice_is_admitted(self):
        source = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x2xf32> {
          %s = stablehlo.slice %x [0:1, 0:4:2] : (tensor<1x4xf32>) -> tensor<1x2xf32>
          return %s : tensor<1x2xf32> } }'''
        result = self.lower(source)
        self.assertEqual(result.returncode, 0, result.stderr)
        # Native/source stride semantics are exercised by the composed ONNX
        # slice/pad/cast and functional permutation campaigns.

    def test_half_arithmetic_is_admitted_and_total_order_refuses(self):
        source = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
          %h = stablehlo.convert %x : (tensor<1x4xf32>) -> tensor<1x4xf16>
          %c = stablehlo.constant dense<0.000244140625> : tensor<1x4xf16>
          %s = stablehlo.add %h, %c : tensor<1x4xf16>
          %f = stablehlo.convert %s : (tensor<1x4xf16>) -> tensor<1x4xf32>
          return %f : tensor<1x4xf32> } }'''
        result = self.lower(source)
        self.assertEqual(result.returncode, 0, result.stderr)
        total = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
          %zero = stablehlo.constant dense<0.0> : tensor<1x4xf32>
          %p = stablehlo.compare LT, %x, %zero, TOTALORDER : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
          %y = stablehlo.select %p, %x, %zero : tensor<1x4xi1>, tensor<1x4xf32>
          return %y : tensor<1x4xf32> } }'''
        result = self.lower(total)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('TOTALORDER comparisons are not supported', result.stderr)

    def test_integer_conversion_is_admitted_and_unimplemented_types_refuse(self):
        source = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
          %h = stablehlo.convert %x : (tensor<1x4xf32>) -> tensor<1x4xTYPE>
          %y = stablehlo.convert %h : (tensor<1x4xTYPE>) -> tensor<1x4xf32>
          return %y : tensor<1x4xf32> } }'''
        for dtype in ('bf16', 'i32', 'i64'):
            with self.subTest(dtype=dtype):
                result = self.lower(source.replace('TYPE', dtype))
                if dtype == 'i32':
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('conversions support only f32, f16 and f8E4M3FN', result.stderr)

    def test_explicit_state_layout_overrides_argument_spelling(self):
        source = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}, %s: tensor<8x2x4xf16>
          {opentsp.name="arbitrary", opentsp.role="state", opentsp.state_kind="kv_pool"}) -> tensor<1x4xf32> {
          return %x : tensor<1x4xf32> } }'''
        kv = self.lower(source)
        self.assertEqual(kv.returncode, 0, kv.stderr)
        self.assertIn('tensor<8x8xf16>', kv.stdout)
        sequence = self.lower(source.replace('"kv_pool"', '"sequence"').replace('"arbitrary"', '"misleading_pool"'))
        self.assertEqual(sequence.returncode, 0, sequence.stderr)
        self.assertIn('tensor<16x4xf16>', sequence.stdout)
        import numpy as np
        from tspc import step_args
        values = np.arange(64, dtype=np.float16).reshape(8, 2, 4)
        kv_resident = step_args.residents([('arbitrary', [8, 2, 4], 'f16', 'state')],
                                           {'arbitrary': values}, 320, kv.stdout)
        sequence_resident = step_args.residents([('misleading_pool', [8, 2, 4], 'f16', 'state')],
                                                 {'misleading_pool': values}, 320, sequence.stdout)
        np.testing.assert_array_equal(kv_resident['arbitrary'], values.reshape(8, 8))
        np.testing.assert_array_equal(sequence_resident['misleading_pool'], values.reshape(16, 4))
        invalid = self.lower(source.replace('"kv_pool"', '"unknown"'))
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('opentsp.state_kind', invalid.stderr)


if __name__ == '__main__':
    unittest.main()
