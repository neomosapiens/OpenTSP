"""Constant-index gather geometry, clamping and bit-preserving movement."""
import os
import subprocess
import unittest

import numpy as np
import test_static_tensor_ops as support


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class StaticGather(unittest.TestCase):
    run_graph = support.StaticTensorOps.run_graph

    def operand(self):
        x = np.arange(12, dtype=np.float32).reshape(1, 4, 3) / 4
        x[0, 0, 0] = -0.
        x.view(np.uint32)[0, 3, 1] = 0x7fc00007
        return x

    def check(self, body, x, expected):
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime')], {'x': x}, expected, profile, route)

    def test_collapsed_rows_clamp_negative_and_oversized_indices(self):
        x = self.operand()
        body = '''%indices = stablehlo.constant dense<[[3], [-1], [99]]> : tensor<3x1xi64>
          %value = "stablehlo.gather"(%x, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], collapsed_slice_dims = [1],
              start_index_map = [1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1, 3>,
            indices_are_sorted = false} : (tensor<1x4x3xf32>, tensor<3x1xi64>) -> tensor<1x3x3xf32>'''
        self.check(body, x, x[:, [3, 0, 3], :].copy())

    def test_index_vector_dimension_can_precede_two_batch_dimensions(self):
        x = self.operand()
        body = '''%indices = stablehlo.constant dense<[[[1, 3], [0, -3]]]> : tensor<1x2x2xi32>
          %value = "stablehlo.gather"(%x, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [1, 3], collapsed_slice_dims = [1],
              start_index_map = [1], index_vector_dim = 0>, slice_sizes = array<i64: 1, 1, 3>,
            indices_are_sorted = false} : (tensor<1x4x3xf32>, tensor<1x2x2xi32>) -> tensor<2x1x2x3xf32>'''
        self.check(body, x, x[0, [1, 3, 0, 0], :].reshape(2, 1, 2, 3).copy())

    def test_implicit_scalar_index_vectors(self):
        x = self.operand()
        body = '''%indices = stablehlo.constant dense<[-1, 99]> : tensor<2xi64>
          %value = "stablehlo.gather"(%x, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], collapsed_slice_dims = [1],
              start_index_map = [1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1, 3>,
            indices_are_sorted = false} : (tensor<1x4x3xf32>, tensor<2xi64>) -> tensor<1x2x3xf32>'''
        self.check(body, x, x[:, [0, 3], :].copy())

    def test_multiaxis_windows_clamp_whole_slice(self):
        x = self.operand()
        body = '''%indices = stablehlo.constant dense<[[0, 0], [99, -2]]> : tensor<2x2xi32>
          %value = "stablehlo.gather"(%x, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [1, 2, 3],
              start_index_map = [1, 2], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2, 2>,
            indices_are_sorted = false} : (tensor<1x4x3xf32>, tensor<2x2xi32>) -> tensor<2x1x2x2xf32>'''
        self.check(body, x, np.stack([x[:, :2, :2], x[:, 2:4, :2]]))

    def test_reused_index_constant_is_retained_until_last_gather(self):
        x = self.operand()
        body = '''%indices = stablehlo.constant dense<[[3], [0]]> : tensor<2x1xi64>
          %a = "stablehlo.gather"(%x, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], collapsed_slice_dims = [1],
              start_index_map = [1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1, 3>,
            indices_are_sorted = false} : (tensor<1x4x3xf32>, tensor<2x1xi64>) -> tensor<1x2x3xf32>
          %b = "stablehlo.gather"(%x, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], collapsed_slice_dims = [1],
              start_index_map = [1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1, 3>,
            indices_are_sorted = false} : (tensor<1x4x3xf32>, tensor<2x1xi64>) -> tensor<1x2x3xf32>
          %value = stablehlo.concatenate %a, %b, dim = 1
            : (tensor<1x2x3xf32>, tensor<1x2x3xf32>) -> tensor<1x4x3xf32>'''
        self.check(body, x, x[:, [3, 0, 3, 0], :].copy())

    def test_runtime_indices_refuse_before_layout_selection(self):
        source = '''module { func.func @main(%x: tensor<1x4x3xf32>, %indices: tensor<2x1xi32>)
          -> tensor<1x2x3xf32> {
          %value = "stablehlo.gather"(%x, %indices) {
            dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], collapsed_slice_dims = [1],
              start_index_map = [1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1, 3>,
            indices_are_sorted = false} : (tensor<1x4x3xf32>, tensor<2x1xi32>) -> tensor<1x2x3xf32>
          return %value : tensor<1x2x3xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                input=source, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('compile-time integer indices', result.stderr)


if __name__ == '__main__':
    unittest.main()
