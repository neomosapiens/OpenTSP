"""Static vision/audio windows checked against independent source loops."""
import os
import subprocess
import tempfile
import unittest

import numpy as np


def tensor(shape):
    return 'tensor<' + 'x'.join(map(str, [*shape, 'f32'])) + '>'


def convolution(x, weights, strides, padding, lhs_dilation, rhs_dilation, reversal, groups):
    """N,C,spatial and O,I,spatial source oracle, with f64 exact-dyadic sums."""
    spatial = x.shape[2:]
    kernel = weights.shape[2:]
    output = tuple(((n-1)*ld+1+lo+hi-((k-1)*rd+1))//s+1
                   for n, k, s, (lo, hi), ld, rd in zip(spatial, kernel, strides, padding, lhs_dilation, rhs_dilation))
    result = np.zeros((x.shape[0], weights.shape[0], *output), np.float32)
    per_input, per_output = x.shape[1]//groups, weights.shape[0]//groups
    for b in range(x.shape[0]):
        for o in range(weights.shape[0]):
            group = o//per_output
            for position in np.ndindex(output):
                acc = np.float64(0)
                for c in range(per_input):
                    for window in np.ndindex(kernel):
                        source = tuple(p*s-lo+(k-1-w if rev else w)*rd
                                       for p, s, (lo, _), w, k, rd, rev in
                                       zip(position, strides, padding, window, kernel, rhs_dilation, reversal))
                        if any(i < 0 or i % d or i//d >= n for i, d, n in zip(source, lhs_dilation, spatial)):
                            continue
                        source = tuple(i//d for i, d in zip(source, lhs_dilation))
                        acc += np.float64(x[(b, group*per_input+c, *source)]) * np.float64(weights[(o, c, *window)])
                result[(b, o, *position)] = acc
    return result


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native legalization')
class WindowLegalizationClosure(unittest.TestCase):
    def legalize(self, source, *, max_operations=150):
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors',
                                 '--mlir-print-op-generic'], input=source, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        self.assertLess(result.stdout.count('"stablehlo.'), max_operations)
        return result.stdout

    def test_composed_reverses_do_not_consume_a_graph_expansion_budget(self):
        self.legalize('''module { func.func @main(%x: tensor<20000xf32>) -> tensor<20000xf32> {
          %a = stablehlo.reverse %x, dims = [0] : tensor<20000xf32>
          %b = stablehlo.reverse %a, dims = [0] : tensor<20000xf32>
          return %b : tensor<20000xf32> } }''')

    def test_vision_convolution_legalization_scales_with_kernel_not_output_volume(self):
        text = self.legalize('''module { func.func @main(%x: tensor<1x3x64x64xf32>,
          %w: tensor<8x3x3x3xf32>) -> tensor<1x8x62x62xf32> {
          %v = stablehlo.convolution(%x, %w) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1],
          window = {} {feature_group_count = 1 : i64, batch_group_count = 1 : i64}
          : (tensor<1x3x64x64xf32>, tensor<8x3x3x3xf32>) -> tensor<1x8x62x62xf32>
          return %v : tensor<1x8x62x62xf32> } }''')
        self.assertNotIn('"stablehlo.convolution"', text)

    def test_vision_pool_legalization_scales_with_window_not_output_volume(self):
        text = self.legalize('''module { func.func @main(%x: tensor<1x3x128x128xf32>)
          -> tensor<1x3x126x126xf32> {
          %z = stablehlo.constant dense<0.0> : tensor<f32>
          %v = "stablehlo.reduce_window"(%x, %z) ({
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %s = stablehlo.add %a, %b : tensor<f32>
              stablehlo.return %s : tensor<f32>
          }) {window_dimensions = array<i64: 1, 1, 3, 3>}
          : (tensor<1x3x128x128xf32>, tensor<f32>) -> tensor<1x3x126x126xf32>
          return %v : tensor<1x3x126x126xf32> } }''')
        self.assertNotIn('"stablehlo.reduce_window"', text)


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class WindowOps(unittest.TestCase):
    def execute(self, body, x, expected, *, weights=None, profile='ref'):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        arguments = f'%x: {tensor(x.shape)} {{opentsp.name="x", opentsp.role="runtime"}}'
        if weights is not None:
            arguments += f', %w: {tensor(weights.shape)} {{opentsp.name="w", opentsp.role="weight"}}'
        source = f'''module {{ func.func @main({arguments}) -> {tensor(expected.shape)} {{
          {body}
          return %value : {tensor(expected.shape)}
        }} }}'''
        with tempfile.TemporaryDirectory() as work:
            index = compile_tensor_program(source, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'],
                                           os.environ['OTS_ASM'], work_dir=work, profile=profile,
                                           output_names=['result'])
            bundle = DeploymentManifest.read(index)
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(bundle, [0], bundle.topology()), lambda _: weights)
            try:
                actual = cluster.invoke_replica(0, {'x': x}).outputs['result']
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            finally:
                cluster.close()

    def conv_case(self, x, weights, *, strides=None, padding=None, lhs_dilation=None,
                  rhs_dilation=None, reversal=None, groups=1, channels_last=False, profile='ref'):
        rank = x.ndim-2
        strides = strides or [1]*rank
        padding = padding or [(0, 0)]*rank
        lhs_dilation = lhs_dilation or [1]*rank
        rhs_dilation = rhs_dilation or [1]*rank
        reversal = reversal or [False]*rank
        expected = convolution(x, weights, strides, padding, lhs_dilation, rhs_dilation, reversal, groups)
        if channels_last:
            x = np.ascontiguousarray(np.moveaxis(x, 1, -1))
            weights = np.ascontiguousarray(np.moveaxis(weights, (0, 1), (-1, -2)))
            expected = np.ascontiguousarray(np.moveaxis(expected, 1, -1))
            lhs, rhs, out = ['b', *range(rank), 'f'], [*range(rank), 'i', 'o'], ['b', *range(rank), 'f']
        else:
            lhs, rhs, out = ['b', 'f', *range(rank)], ['o', 'i', *range(rank)], ['b', 'f', *range(rank)]
        dims = lambda xs: '['+', '.join(map(str, xs))+']'
        body = f'''%value = stablehlo.convolution(%x, %w)
          dim_numbers = {dims(lhs)}x{dims(rhs)}->{dims(out)},
          window = {{stride = {strides}, pad = {list(map(list, padding))},
            lhs_dilate = {lhs_dilation}, rhs_dilate = {rhs_dilation}, reverse = {list(map(int, reversal))}}}
          {{feature_group_count = {groups} : i64, batch_group_count = 1 : i64}}
          : ({tensor(x.shape)}, {tensor(weights.shape)}) -> {tensor(expected.shape)}'''
        self.execute(body, x, expected, weights=weights, profile=profile)

    def test_one_dimensional_convolution_profiles(self):
        x = np.array([[[1., -.5, 2.]]], np.float32)
        weights = np.array([[[.5, 1.]], [[-.25, .5]]], np.float32)
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile):
                self.conv_case(x, weights, profile=profile)

    def test_grouped_dilated_reversed_audio_convolution(self):
        x = (np.arange(10, dtype=np.float32) % 7 - 3).reshape(1, 2, 5) / 4
        weights = (np.arange(8, dtype=np.float32) % 5 - 2).reshape(4, 1, 2) / 8
        self.conv_case(x, weights, strides=[2], padding=[(1, 0)], lhs_dilation=[2],
                       rhs_dilation=[2], reversal=[True], groups=2)

    def test_grouped_two_dimensional_channels_last_convolution(self):
        x = (np.arange(18, dtype=np.float32) % 7 - 3).reshape(1, 2, 3, 3) / 4
        weights = (np.arange(16, dtype=np.float32) % 5 - 2).reshape(4, 1, 2, 2) / 8
        self.conv_case(x, weights, groups=2, channels_last=True)

    def test_three_dimensional_kernel_resident(self):
        x = (np.arange(8, dtype=np.float32) - 3).reshape(1, 1, 2, 2, 2) / 4
        weights = (np.arange(16, dtype=np.float32) % 5 - 2).reshape(2, 1, 2, 2, 2) / 8
        self.conv_case(x, weights)

    def test_pointwise_convolution_profiles(self):
        x = np.array([[[1., -.5, 2.]]], np.float32)
        weights = np.array([[[.5]], [[-.25]]], np.float32)
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile):
                self.conv_case(x, weights, profile=profile)

    def test_batched_convolution_with_negative_asymmetric_padding(self):
        x = (np.arange(10, dtype=np.float32) - 3).reshape(2, 1, 5) / 4
        weights = np.array([[[.5, -.25]], [[1., .5]]], np.float32)
        self.conv_case(x, weights, padding=[(-1, 2)], strides=[2])

    def test_convolution_declared_f16_operand_conversion(self):
        x = np.array([[[1.0007, -2.001, .3333]]], np.float32)
        weights = np.array([[[.3333, .10001]], [[-1.0007, .5003]]], np.float32)
        expected = convolution(x.astype(np.float16).astype(np.float32),
                               weights.astype(np.float16).astype(np.float32),
                               [1], [(0, 0)], [1], [1], [False], 1)
        body = '''%xh = stablehlo.convert %x : (tensor<1x1x3xf32>) -> tensor<1x1x3xf16>
          %xr = stablehlo.convert %xh : (tensor<1x1x3xf16>) -> tensor<1x1x3xf32>
          %wh = stablehlo.convert %w : (tensor<2x1x2xf32>) -> tensor<2x1x2xf16>
          %wr = stablehlo.convert %wh : (tensor<2x1x2xf16>) -> tensor<2x1x2xf32>
          %value = stablehlo.convolution(%xr, %wr) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0],
          window = {} {feature_group_count = 1 : i64, batch_group_count = 1 : i64}
          : (tensor<1x1x3xf32>, tensor<2x1x2xf32>) -> tensor<1x2x2xf32>'''
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile):
                self.execute(body, x, expected, weights=weights, profile=profile)

    def test_f32_convolution_preserves_range_without_implicit_operand_rounding(self):
        x = np.array([[[1.e10, 1.e-10, 1.0001]]], np.float32)
        for profile in ('mini', 'ref'):
            for weights in (np.array([[[1.]], [[-2.]]], np.float32),
                            np.array([[[1., 0.]], [[0., 1.]]], np.float32)):
                with self.subTest(profile=profile, kernel=weights.shape[-1]):
                    self.conv_case(x, weights, profile=profile)

    def test_pool_nan_and_signed_zero_policy(self):
        x = np.array([[[-0., 0., np.nan]]], np.float32)
        for kind, initial in (('maximum', '0xFF800000'), ('minimum', '0x7F800000')):
            body = f'''%init = stablehlo.constant dense<{initial}> : tensor<f32>
              %value = "stablehlo.reduce_window"(%x, %init) ({{
                ^bb0(%left: tensor<f32>, %right: tensor<f32>):
                  %v = stablehlo.{kind} %left, %right : tensor<f32>
                  stablehlo.return %v : tensor<f32>
              }}) {{window_dimensions = array<i64: 1, 1, 1>}}
              : (tensor<1x1x3xf32>, tensor<f32>) -> tensor<1x1x3xf32>'''
            for profile in ('mini', 'ref'):
                with self.subTest(kind=kind, profile=profile):
                    self.execute(body, x, x, profile=profile)

    def test_non_default_convolution_precision_is_rejected(self):
        source = '''module { func.func @main(%x: tensor<1x1x3xf32>, %w: tensor<1x1x2xf32>)
          -> tensor<1x1x2xf32> {
          %value = stablehlo.convolution(%x, %w) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0],
            window = {} {feature_group_count = 1 : i64, batch_group_count = 1 : i64,
            precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]}
            : (tensor<1x1x3xf32>, tensor<1x1x2xf32>) -> tensor<1x1x2xf32>
          return %value : tensor<1x1x2xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                input=source, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('DEFAULT convolution precision', result.stderr)

    def test_reduce_window_custom_body_is_rejected(self):
        source = '''module { func.func @main(%x: tensor<3xf32>) -> tensor<2xf32> {
          %init = stablehlo.constant dense<0.0> : tensor<f32>
          %value = "stablehlo.reduce_window"(%x, %init) ({
            ^bb0(%left: tensor<f32>, %right: tensor<f32>):
              %v = stablehlo.subtract %left, %right : tensor<f32>
              stablehlo.return %v : tensor<f32>
          }) {window_dimensions = array<i64: 2>} : (tensor<3xf32>, tensor<f32>) -> tensor<2xf32>
          return %value : tensor<2xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                input=source, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('canonical add/maximum/minimum', result.stderr)

    def test_pool_base_and_window_dilations(self):
        x = np.array([[[1., 2., 3.]]], np.float32)
        expected = np.array([[[0., 3., 0., 5.]]], np.float32)
        body = '''%init = stablehlo.constant dense<0.0> : tensor<f32>
          %value = "stablehlo.reduce_window"(%x, %init) ({
            ^bb0(%left: tensor<f32>, %right: tensor<f32>):
              %v = stablehlo.add %left, %right : tensor<f32>
              stablehlo.return %v : tensor<f32>
          }) {window_dimensions = array<i64: 1, 1, 2>, base_dilations = array<i64: 1, 1, 2>,
              window_dilations = array<i64: 1, 1, 2>, padding = dense<[[0, 0], [0, 0], [1, 0]]> : tensor<3x2xi64>}
              : (tensor<1x1x3xf32>, tensor<f32>) -> tensor<1x1x4xf32>'''
        self.execute(body, x, expected)

    def test_reduce_windows_include_initializer_and_padding(self):
        x = np.array([[[[-2., 1., 3.], [4., -5., 2.], [0., 6., -1.]]]], np.float32)
        window, strides, padding = [1, 1, 2, 2], [1, 1, 1, 2], [(0, 0), (0, 0), (1, 0), (0, 1)]
        for kind, initial in (('add', 2.), ('maximum', -np.inf), ('minimum', np.inf)):
            expected = np.empty((1, 1, 3, 2), np.float32)
            for position in np.ndindex(expected.shape):
                acc = np.float32(initial)
                for offset in np.ndindex(tuple(window)):
                    source = tuple(p*s-lo+w for p, s, (lo, _), w in zip(position, strides, padding, offset))
                    value = x[source] if all(0 <= i < n for i, n in zip(source, x.shape)) else np.float32(initial)
                    acc = {'add': np.add, 'maximum': np.maximum, 'minimum': np.minimum}[kind](acc, value)
                expected[position] = acc
            literal = '0xFF800000' if initial == -np.inf else '0x7F800000' if initial == np.inf else '2.0'
            body = f'''%init = stablehlo.constant dense<{literal}> : tensor<f32>
              %value = "stablehlo.reduce_window"(%x, %init) ({{
                ^bb0(%left: tensor<f32>, %right: tensor<f32>):
                  %v = stablehlo.{kind} %left, %right : tensor<f32>
                  stablehlo.return %v : tensor<f32>
              }}) {{window_dimensions = array<i64: 1, 1, 2, 2>, window_strides = array<i64: 1, 1, 1, 2>,
                    padding = dense<{list(map(list, padding))}> : tensor<4x2xi64>}}
                 : ({tensor(x.shape)}, tensor<f32>) -> {tensor(expected.shape)}'''
            with self.subTest(kind=kind):
                self.execute(body, x, expected)


if __name__ == '__main__':
    unittest.main()
