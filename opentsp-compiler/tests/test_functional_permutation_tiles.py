"""Wide tensor movement must not require a monolithic permutation expansion."""
import os
import tempfile
import unittest

import numpy as np


def movement_values(shape, dtype):
    values = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    if dtype == np.bool_:
        return ((values*7+values//5)%11 < 5)
    values = values.astype(dtype)
    if dtype == np.float16:
        values.flat[:4] = np.array([0x8000, 0x7e13, 0x0001, 0xfe17], np.uint16).view(np.float16)
    elif dtype == np.float32:
        values.flat[:4] = np.array([0x80000000, 0x7fc00013, 0x00000001, 0xffc00017], np.uint32).view(np.float32)
    elif dtype == np.int32:
        values += np.int32(16777217)
    return values


class PermutationIndexChecks(unittest.TestCase):
    def test_concatenation_maps_every_axis_uneven_inputs_and_vector_tails(self):
        from tspc._functional_movement import concatenation_indices
        for shapes in (((6, 321), (3, 321)), ((2, 1, 3), (2, 4, 3), (2, 2, 3)),
                       ((2, 3, 1), (2, 3, 4)), ((1,), (17,), (2,))):
            axis = next(i for i in range(len(shapes[0])) if len({s[i] for s in shapes}) > 1)
            offset, arrays = 0, []
            for shape in shapes:
                count = int(np.prod(shape))
                arrays.append(np.arange(offset, offset+count).reshape(shape))
                offset += count
            expected = np.concatenate(arrays, axis=axis).reshape(-1).tolist()
            actual = []
            for start in range(0, len(expected), 16):
                actual.extend(concatenation_indices(shapes, axis, start, min(16, len(expected)-start)))
            self.assertEqual(actual, expected)

    def test_concatenation_rejects_invalid_geometry_and_intervals(self):
        from tspc._functional_movement import concatenation_indices
        for shapes, axis, start, count in (([], 0, 0, 0), ([(2, 3), (4, 2)], 0, 0, 1),
                ([(0,)], 0, 0, 0), ([(2,)], True, 0, 1), ([(2,)], 1, 0, 1),
                ([(2,)], 0, -1, 1), ([(2,)], 0, 0, 3)):
            with self.subTest(shapes=shapes, axis=axis, start=start, count=count), self.assertRaises(ValueError):
                concatenation_indices(shapes, axis, start, count)

    def test_bounded_index_maps_cover_rank_scalar_singleton_and_vector_tails(self):
        import itertools
        from tspc._functional_movement import permutation_indices
        for shape in ((), (1,), (17,), (1, 3), (3, 321), (2, 3, 5)):
            for order in itertools.permutations(range(len(shape))):
                source = np.arange(np.prod(shape, dtype=int)).reshape(shape)
                expected = source.transpose(order).reshape(-1).tolist()
                actual = []
                for start in range(0, len(expected), 16):
                    actual.extend(permutation_indices(list(shape), list(order), start, min(16, len(expected)-start)))
                self.assertEqual(actual, expected)

    def test_boolean_data_detects_a_dropped_or_wrong_permutation(self):
        values = movement_values((3, 17, 5), np.bool_)
        expected = values.transpose(2, 0, 1).reshape(-1)
        self.assertTrue(values.any())
        self.assertTrue((~values).any())
        self.assertFalse(np.array_equal(values.reshape(-1), expected))
        self.assertFalse(np.array_equal(values.transpose(1, 2, 0).reshape(-1), expected))

    def test_malformed_or_out_of_bounds_intervals_refuse(self):
        from tspc._functional_movement import permutation_indices
        for shape, order, start, count in (([2, 3], [0, 0], 0, 1), ([0], [0], 0, 0),
                                          ([2], [0], -1, 1), ([2], [0], 0, 3)):
            with self.subTest(shape=shape, order=order, start=start, count=count), self.assertRaises(ValueError):
                permutation_indices(shape, order, start, count)


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires typed MLIR bindings')
class PermutationIRChecks(unittest.TestCase):
    def test_reshape_composition_keeps_one_exact_stage_anchor(self):
        from mlir import ir
        from mlir.dialects import stablehlo
        from tspc._functional_movement import collapse_reshape_chains
        source = """module { func.func @main(%x: tensor<1x963xf16>) -> tensor<1x963xf16> {
          %a = stablehlo.reshape %x : (tensor<1x963xf16>) -> tensor<963xf16>
          %b = stablehlo.reshape %a : (tensor<963xf16>) -> tensor<321x3xf16>
          %c = stablehlo.reshape %b : (tensor<321x3xf16>) -> tensor<1x963xf16>
          return %c : tensor<1x963xf16> } }"""
        with ir.Context() as context:
            stablehlo.register_dialect(context)
            context.allow_unregistered_dialects = True
            module = ir.Module.parse(source)
            collapse_reshape_chains(module.body)
            block = list(module.body.operations)[0].regions[0].blocks[0]
            views = [op for op in block.operations if op.operation.name == 'stablehlo.reshape']
            self.assertEqual(len(views), 1)
            self.assertEqual(views[0].operands[0], block.arguments[0])
            self.assertEqual(views[0].results[0].type, block.arguments[0].type)
            self.assertTrue(module.operation.verify())


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class FunctionalPermutations(unittest.TestCase):
    def test_narrow_movement_composes_constants_padding_indices_and_axis_changes(self):
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            for dtype, spelling, literal in ((np.bool_, 'i1', 'true'), (np.int8, 'i8', '-3')):
                with self.subTest(profile=profile, dtype=spelling):
                    values = np.array([[1, 0, 1], [0, 1, 0]], dtype) if dtype == np.bool_ else np.array(
                        [[-128, 127, -1], [0, 17, -37]], dtype)
                    fill = np.array(True if dtype == np.bool_ else -3, dtype)
                    joined = np.concatenate((values, np.full((2, 1), fill, dtype)), axis=1)
                    padded = np.pad(joined[:, ::-1], ((0, 0), (1, 1)), constant_values=fill)
                    selected = padded[:, ::2][[1, 0, 1]]
                    expected = np.broadcast_to(selected, (2, 3, 3)).transpose(1, 0, 2).reshape(18).copy()
                    source = '''module { func.func @main(%x: tensor<2x3xTYPE>
                        {opentsp.name="x", opentsp.role="runtime"}) -> tensor<18xTYPE> {
                      %c = stablehlo.constant dense<FILL> : tensor<2x1xTYPE>
                      %v = stablehlo.constant dense<FILL> : tensor<TYPE>
                      %j = stablehlo.concatenate %x, %c, dim = 1
                        : (tensor<2x3xTYPE>, tensor<2x1xTYPE>) -> tensor<2x4xTYPE>
                      %r = stablehlo.reverse %j, dims = [1] : tensor<2x4xTYPE>
                      %p = stablehlo.pad %r, %v, low = [0, 1], high = [0, 1], interior = [0, 0]
                        : (tensor<2x4xTYPE>, tensor<TYPE>) -> tensor<2x6xTYPE>
                      %s = stablehlo.slice %p [0:2:1, 0:6:2] : (tensor<2x6xTYPE>) -> tensor<2x3xTYPE>
                      %i = stablehlo.constant dense<[[1], [0], [1]]> : tensor<3x1xi32>
                      %g = "stablehlo.gather"(%s, %i) {
                        dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0],
                          start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>,
                        indices_are_sorted = false} : (tensor<2x3xTYPE>, tensor<3x1xi32>) -> tensor<3x3xTYPE>
                      %b = stablehlo.broadcast_in_dim %g, dims = [1, 2]
                        : (tensor<3x3xTYPE>) -> tensor<2x3x3xTYPE>
                      %t = stablehlo.transpose %b, dims = [1, 0, 2]
                        : (tensor<2x3x3xTYPE>) -> tensor<3x2x3xTYPE>
                      %y = stablehlo.reshape %t : (tensor<3x2x3xTYPE>) -> tensor<18xTYPE>
                      return %y : tensor<18xTYPE> } }'''.replace('TYPE', spelling).replace('FILL', literal)
                    with tempfile.TemporaryDirectory() as work:
                        manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work,
                            profile=profile, compilation_mode='functional', chip_budget=1))
                        cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, [0], manifest.topology()), {})
                        try:
                            result = cluster.invoke_replica(0, {'x': values})
                            actual = result.outputs['output_0']
                            self.assertEqual(actual.dtype, expected.dtype)
                            np.testing.assert_array_equal(actual, expected)
                            self.assertGreater(result.cycles, 0)
                        finally: cluster.close()

    def test_concatenations_preserve_bits_without_multidimensional_layout_blowup(self):
        from tspc.frontend import t
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            for shapes, axis in ((((6, 321), (3, 321)), 0), (((2, 1, 17), (2, 3, 17)), 1),
                                 (((2, 3, 5), (2, 3, 17)), 2)):
                for dtype, spelling in ((np.float32, 'f32'), (np.float16, 'f16'), (np.int32, 'i32'),
                                        (np.bool_, 'i1')):
                    with self.subTest(profile=profile, shapes=shapes, axis=axis, dtype=spelling):
                        arrays = [movement_values(s, dtype) for s in shapes]
                        # Distinct right input catches forwarding the left edge or wrong source offsets.
                        arrays[1] = np.ascontiguousarray(np.flip(arrays[1]))
                        expected = np.concatenate(arrays, axis=axis)
                        types = [t(s, spelling) for s in shapes]
                        result_type = t(expected.shape, spelling)
                        source = f'''module {{ func.func @main(
                          %a: {types[0]} {{opentsp.name="a", opentsp.role="runtime"}},
                          %b: {types[1]} {{opentsp.name="b", opentsp.role="runtime"}}) -> {result_type} {{
                          %y = stablehlo.concatenate %a, %b, dim = {axis}
                            : ({types[0]}, {types[1]}) -> {result_type}
                          return %y : {result_type} }} }}'''
                        with tempfile.TemporaryDirectory() as work:
                            manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work,
                                profile=profile, compilation_mode='functional', chip_budget=3))
                            topology = manifest.topology()
                            cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology), {})
                            try:
                                result = cluster.invoke_replica(0, dict(zip(('a', 'b'), arrays)))
                                actual = result.outputs['output_0']
                                self.assertEqual(actual.dtype, expected.dtype)
                                self.assertEqual(actual.shape, expected.shape)
                                np.testing.assert_array_equal(actual.view(f'u{actual.dtype.itemsize}'),
                                                              expected.view(f'u{expected.dtype.itemsize}'))
                                self.assertGreater(result.cycles, 0)
                            finally: cluster.close()

    def execute(self, shape, permutation, dtype, spelling, profile, *, movement='transpose'):
        from tspc.frontend import t
        from tspc.tensor import compile_tensor_program
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        values = movement_values(shape, dtype)
        out_shape = [shape[i] for i in permutation]
        instruction = (f"stablehlo.transpose %x, dims = [{', '.join(map(str, permutation))}]"
                       if movement == 'transpose' else 'stablehlo.reshape %x')
        source = f'''module {{ func.func @main(%x: {t(shape, spelling)}
          {{opentsp.name="x", opentsp.role="runtime"}}) -> {t(out_shape, spelling)} {{
          %y = {instruction}
            : ({t(shape, spelling)}) -> {t(out_shape, spelling)}
          return %y : {t(out_shape, spelling)} }} }}'''
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            manifest = DeploymentManifest.read(compile_tensor_program(source, *tools, work_dir=work,
                profile=profile, compilation_mode='functional', chip_budget=1))
            cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, [0], manifest.topology()), {})
            try:
                result = cluster.invoke_replica(0, {'x': values})
                actual = result.outputs['output_0']
                expected = np.ascontiguousarray(values.transpose(permutation) if movement == 'transpose'
                                                 else values.reshape(out_shape))
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual.view(f'u{actual.dtype.itemsize}'),
                                              expected.view(f'u{expected.dtype.itemsize}'))
                self.assertGreater(result.cycles, 0)
            finally: cluster.close()

    def test_mini_half_3_by_321_permutation_has_a_functional_device_route(self):
        self.execute((3, 321), (1, 0), np.float16, 'f16', 'mini')

    def test_shape_only_wrapper_roundtrip_is_eliminated_before_device_layout(self):
        self.execute((3, 321), (1, 0), np.float16, 'f16', 'mini', movement='reshape')

    def test_rank_and_dtype_permutation_closure_on_mini_and_ref(self):
        for profile in ('mini', 'ref'):
            for dtype, spelling in ((np.float16, 'f16'), (np.float32, 'f32'), (np.int32, 'i32'),
                                    (np.int8, 'i8'), (np.bool_, 'i1')):
                with self.subTest(profile=profile, dtype=spelling):
                    self.execute((3, 17, 5), (2, 0, 1), dtype, spelling, profile)



if __name__ == '__main__': unittest.main()
