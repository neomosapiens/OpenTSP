"""Typed source contracts compose without a float-only optimized kernel."""
import os
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class TypedFunctionalClosure(unittest.TestCase):
    def execute(self, source, feeds, expected, weights=None, chip_budget=1, modes=('optimized', 'functional')):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            for mode in modes:
                with self.subTest(profile=profile, mode=mode), tempfile.TemporaryDirectory() as work:
                    manifest = DeploymentManifest.read(compile_tensor_program(source, *tools,
                        work_dir=work, profile=profile, compilation_mode=mode, chip_budget=chip_budget))
                    topology = manifest.topology()
                    cluster = BundleLoader(tools[-1]).load(
                        admit_cluster(manifest, range(topology['chips']), topology), (weights or {}).__getitem__)
                    try:
                        actual = cluster.invoke_replica(0, feeds).outputs['output_0']
                        self.assertEqual(actual.dtype, expected.dtype)
                        np.testing.assert_array_equal(actual.view(f'u{actual.dtype.itemsize}'),
                                                      expected.view(f'u{expected.dtype.itemsize}'))
                    finally:
                        cluster.close()

    def test_static_gather_preserves_integer_and_half_data(self):
        for dtype, array in (
            ('i32', np.array([[2147483647, -2147483648, 16777217], [3, -7, 1024]], np.int32)),
            ('f16', np.array([[0x8000, 0x0001, 0x7e07], [0xfe13, 0x7d05, 0x3c00]], np.uint16).view(np.float16))):
            source = '''module { func.func @main(%x: tensor<2x3xTYPE>
                {opentsp.name="x", opentsp.role="runtime"}) -> tensor<3x3xTYPE> {
              %i = stablehlo.constant dense<[[1], [0], [1]]> : tensor<3x1xi32>
              %y = "stablehlo.gather"(%x, %i) {
                dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0],
                  start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>,
                indices_are_sorted = false} : (tensor<2x3xTYPE>, tensor<3x1xi32>) -> tensor<3x3xTYPE>
              return %y : tensor<3x3xTYPE> } }'''.replace('TYPE', dtype)
            with self.subTest(dtype=dtype):
                self.execute(source, {'x': array}, array[[1, 0, 1]].copy())

    def test_multiple_axis_reductions_accept_runtime_initializer_and_source_dtype(self):
        for dtype, array, init in (
            ('i32', np.array([2147483647, 2, 16777217, -5, -2147483648, -3,
                              9, 7, -3, 1, 5, 11], np.int32).reshape(2, 3, 2), np.array(13, np.int32)),
            ('f16', (np.arange(12, dtype=np.float16)/8).reshape(2, 3, 2), np.array(.25, np.float16)),
            ('f32', (np.arange(12, dtype=np.float32)/8).reshape(2, 3, 2), np.array(.25, np.float32))):
            source = '''module { func.func @main(
                %x: tensor<2x3x2xTYPE> {opentsp.name="x", opentsp.role="runtime"},
                %init: tensor<TYPE> {opentsp.name="init", opentsp.role="runtime"}) -> tensor<3xTYPE> {
              %r = stablehlo.reduce(%x init: %init) applies stablehlo.add across dimensions = [0, 2]
                : (tensor<2x3x2xTYPE>, tensor<TYPE>) -> tensor<3xTYPE>
              %y = stablehlo.add %r, %r : tensor<3xTYPE>
              return %y : tensor<3xTYPE> } }'''.replace('TYPE', dtype)
            expected = np.full(3, init, dtype=array.dtype)
            with np.errstate(over='ignore'):
                for a in range(2):
                    for b in range(2):
                        expected = (expected+array[a, :, b]).astype(array.dtype)
                expected = (expected+expected).astype(array.dtype)
            with self.subTest(dtype=dtype):
                self.execute(source, {'x': array, 'init': init}, expected)

    def test_integer_division_truncates_without_float_rounding(self):
        source = '''module { func.func @main(
            %x: tensor<9xi32> {opentsp.name="x", opentsp.role="runtime"},
            %y: tensor<9xi32> {opentsp.name="y", opentsp.role="runtime"}) -> tensor<9xi32> {
          %q = stablehlo.divide %x, %y : tensor<9xi32>
          return %q : tensor<9xi32> } }'''
        x = np.array([2147483647, -2147483648, -2147483648, 16777217, -16777217, 7, -7, 0, 3], np.int32)
        y = np.array([3, 3, -2147483648, 1, 1, -3, -3, 17, 2147483647], np.int32)
        expected = np.array([(abs(int(a))//abs(int(b)))*(-1 if (a < 0) != (b < 0) else 1)
                             for a, b in zip(x, y)], np.int32)
        self.execute(source, {'x': x, 'y': y}, expected)

    def test_integer_contraction_accumulates_with_exact_wrapping_semantics(self):
        source = '''module { func.func @main(
            %x: tensor<2x3xi32> {opentsp.name="x", opentsp.role="runtime"},
            %y: tensor<3x2xi32> {opentsp.name="y", opentsp.role="runtime"}) -> tensor<2x2xi32> {
          %q = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0]
            : (tensor<2x3xi32>, tensor<3x2xi32>) -> tensor<2x2xi32>
          return %q : tensor<2x2xi32> } }'''
        x = np.array([[2147483647, 2, 16777217], [-2147483648, 7, -11]], np.int32)
        y = np.array([[3, -3], [16777217, 1], [-7, 13]], np.int32)
        expected = (x.astype(np.int64)@y.astype(np.int64)).astype(np.int32)
        self.execute(source, {'x': x, 'y': y}, expected)


if __name__ == '__main__':
    unittest.main()
