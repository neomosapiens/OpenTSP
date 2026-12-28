"""Independent source semantics for general static tensor operators."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import unittest

import numpy as np


def tensor(shape, dtype='f32'):
    return 'tensor<' + 'x'.join(map(str, [*shape, dtype])) + '>'


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class StaticTensorOps(unittest.TestCase):
    def run_graph(self, body, arguments, values, expected, profile, route):
        from tspc import runtime, staged, step_args
        output_shape = tuple(expected.shape)
        count = int(expected.size)
        parameters = []
        for argument in arguments:
            name, shape, role = argument[:3]
            dtype = argument[3] if len(argument) > 3 else 'f32'
            parameters.append(f'%{name}: {tensor(shape, dtype)} {{opentsp.name="{name}", opentsp.role="{role}"}}')
        parameters = ', '.join(parameters)
        source = f'''module {{ func.func @main({parameters}) -> tensor<1x{count}xf32> {{
          {body}
          %flat = stablehlo.reshape %value : ({tensor(output_shape)}) -> tensor<1x{count}xf32>
          return %flat : tensor<1x{count}xf32>
        }} }}'''
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'source.mlir').write_text(source)
            flags = []
            if route == 'sharded':
                plan = dict(version=1, profile=profile, meshes=[
                    dict(name='m', axes=[dict(name='tp', size=1)], chips=[0])],
                    stages=[dict(id=0, mesh='m', mode='explicit')])
                path = root/'plan.json'
                path.write_text(json.dumps(plan))
                flags.append(f'--tspc-attach-plan=plan={path} annotate-ops=true')
            elif route == 'partitioned':
                flags.append(f'--tspc-partition=tp=2 machine={profile}')
            def command(argv, **kwargs):
                result = subprocess.run(argv, text=True, capture_output=True, **kwargs)
                if result.returncode and os.environ.get('TSPC_TEST_FAILURE_DIR'):
                    shutil.copytree(root, Path(os.environ['TSPC_TEST_FAILURE_DIR'])/f'{profile}-{route}',
                                    dirs_exist_ok=True)
                self.assertEqual(result.returncode, 0, (result.stdout+'\n'+result.stderr)[-8000:])
                return result
            lowered = command([os.environ['TSPC_OPT'], f'--tspc-machine={profile}', *flags,
                f'--tspc-lower-general=machine={profile}', '--mlir-print-op-generic'], input=source).stdout
            l1 = root/'program.mlir'
            l1.write_text(lowered)
            manifest = root/'program.json'
            command([os.environ['TSPC_SCHED'], str(l1), '--system', f'--machine={profile}',
                '--ots-asm', os.environ['OTS_ASM'], '--manifest', str(manifest), '-o', str(root/'program')])
            specs, _, _ = staged._parse_func_specs(source)
            residents = step_args.residents(specs, values, 16 if profile == 'mini' else 320, l1_text=lowered)
            rt = runtime.Runtime(json.loads(manifest.read_text()), residents, os.environ['OTS_ASM'])
            args = step_args.l1_args(step_args.arg_listing(lowered), values, rt.machine.vlanes, lambda _: [])
            outputs, _ = rt.step(args, [None])
            actual = step_args.logits_of(outputs, 1, count, rt.machine.vlanes).reshape(output_shape)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.astype(np.float32).view(np.uint32))

    def test_interior_and_negative_padding_preserve_source_bits(self):
        x = np.array([0., -0., 2., -3., 4., 5.], np.float32).reshape(1, 2, 3)
        x.view(np.uint32)[0, 1, 1] = 0x7fc00007
        low, interior = [0, -1, 2], [0, 1, 2]
        expected = np.full((1, 4, 8), -0., np.float32)
        for index in np.ndindex(x.shape):
            destination = tuple(lo+i*(gap+1) for lo, i, gap in zip(low, index, interior))
            if all(0 <= i < dim for i, dim in zip(destination, expected.shape)):
                expected[destination] = x[index]
        body = '''%padding = stablehlo.constant dense<-0.0> : tensor<f32>
          %value = stablehlo.pad %x, %padding, low = [0, -1, 2], high = [0, 2, -1],
             interior = [0, 1, 2] : (tensor<1x2x3xf32>, tensor<f32>) -> tensor<1x4x8xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime')], {'x': x}, expected, profile, route)

    def test_reverse_across_multiple_axes(self):
        x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
        x[0, 0, 0, 0] = -0.
        x.view(np.uint32)[0, 1, 1, 2] = 0x7fc00007
        expected = np.ascontiguousarray(np.flip(x, axis=(1, 3)))
        body = '%value = stablehlo.reverse %x, dims = [1, 3] : tensor<1x2x3x4xf32>'
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime')], {'x': x}, expected, profile, route)

    def test_padding_can_crop_every_source_element(self):
        x = np.array([[[1., 2., 3.]]], np.float32)
        body = '''%padding = stablehlo.constant dense<-0.0> : tensor<f32>
          %value = stablehlo.pad %x, %padding, low = [0, 0, -5], high = [0, 0, 7],
            interior = [0, 0, 0] : (tensor<1x1x3xf32>, tensor<f32>) -> tensor<1x1x5xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime')], {'x': x},
                                   np.full((1, 1, 5), -0., np.float32), profile, route)

    def test_large_native_reverse_does_not_require_scalar_expansion(self):
        source = '''module { func.func @main(%x: tensor<1x40000xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x40000xf32> {
          %r = stablehlo.reverse %x, dims = [1] : tensor<1x40000xf32>
          return %r : tensor<1x40000xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                input=source, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count('stablehlo.reverse'), 1)

    def test_static_legalization_rejects_dynamic_geometry(self):
        source = '''module { func.func @main(%x: tensor<1x?xf32>) -> tensor<1x?xf32> {
          %r = stablehlo.reverse %x, dims = [1] : tensor<1x?xf32>
          return %r : tensor<1x?xf32> } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-legalize-tensors'],
                                input=source, text=True, capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('requires positive static dimensions', result.stderr)

    def test_computed_contraction_restores_multiple_free_dimensions(self):
        x = (np.arange(24, dtype=np.float32) % 7 - 3).reshape(1, 2, 3, 4) / 4
        w = (np.arange(40, dtype=np.float32) % 5 - 2).reshape(1, 2, 5, 4) / 8
        expected = np.einsum('bijk,blmk->bijlm', x.astype(np.float64), w.astype(np.float64)).astype(np.float32)
        body = f'''%value = stablehlo.dot_general %x, %w, batching_dims = [0] x [0],
          contracting_dims = [3] x [3] : ({tensor(x.shape)}, {tensor(w.shape)}) -> {tensor(expected.shape)}'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'runtime')],
                                   {'x': x, 'w': w}, expected, profile, route)

    def test_contraction_with_only_left_free_output_exceeds_vector_width(self):
        for profile, lanes in (('mini', 16), ('ref', 320)):
            x = ((np.arange((lanes+3)*4) % 5 - 2) / 4).astype(np.float32).reshape(1, lanes+3, 4)
            w = np.array([[1., .5, -.5, 2.]], np.float32)
            expected = np.einsum('bnk,bk->bn', x.astype(np.float64), w.astype(np.float64)).astype(np.float32)
            body = f'''%value = stablehlo.dot_general %x, %w, batching_dims = [0] x [0],
              contracting_dims = [2] x [1] : ({tensor(x.shape)}, {tensor(w.shape)}) -> {tensor(expected.shape)}'''
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'runtime')],
                                   {'x': x, 'w': w}, expected, profile, route)

    def test_computed_contraction_outputs_larger_than_vector_width(self):
        for profile, lanes in (('mini', 16), ('ref', 320)):
            x = ((np.arange(16) % 5 - 2) / 4).astype(np.float32).reshape(1, 2, 8)
            w = ((np.arange((lanes+3)*8) % 7 - 3) / 4).astype(np.float32).reshape(1, lanes+3, 8)
            expected = (x.astype(np.float64) @ w.astype(np.float64).swapaxes(-1, -2)).astype(np.float32)
            body = f'''%value = stablehlo.dot_general %x, %w,
              batching_dims = [0] x [0], contracting_dims = [2] x [2]
              : ({tensor(x.shape)}, {tensor(w.shape)}) -> {tensor(expected.shape)}'''
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'runtime')],
                                   {'x': x, 'w': w}, expected, profile, route)

    def test_generic_rank_three_resident_materialization(self):
        x = np.arange(12, dtype=np.float32).reshape(1, 12) / 4
        w = np.arange(12, dtype=np.float32).reshape(2, 2, 3) / 8
        body = '''%a = stablehlo.reshape %w : (tensor<2x2x3xf32>) -> tensor<1x12xf32>
          %value = stablehlo.add %x, %a : tensor<1x12xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'weight')],
                                   {'x': x, 'w': w}, x+w.reshape(1, 12), profile, route)

    def test_resident_materialization_with_trailing_unit_columns(self):
        for shape in ((4, 1), (2, 2, 1)):
            x = np.arange(4, dtype=np.float32).reshape(1, 4) / 4
            w = np.arange(4, dtype=np.float32).reshape(shape) / 8
            body = f'''%a = stablehlo.reshape %w : ({tensor(shape)}) -> tensor<1x4xf32>
              %value = stablehlo.add %x, %a : tensor<1x4xf32>'''
            for profile in ('mini', 'ref'):
                for route in ('plain', 'sharded'):
                    with self.subTest(shape=shape, profile=profile, route=route):
                        self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'weight')],
                                       {'x': x, 'w': w}, x+w.reshape(1, 4), profile, route)

    def test_rank_three_resident_slice_uses_all_source_axes(self):
        x = np.zeros((1, 4), np.float32)
        w = np.arange(12, dtype=np.float32).reshape(2, 2, 3) / 8
        body = '''%s = stablehlo.slice %w [1:2, 0:2, 1:3] : (tensor<2x2x3xf32>) -> tensor<1x2x2xf32>
          %a = stablehlo.reshape %s : (tensor<1x2x2xf32>) -> tensor<1x4xf32>
          %value = stablehlo.add %x, %a : tensor<1x4xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'weight')],
                                   {'x': x, 'w': w}, w[1:2, :, 1:3].reshape(1, 4), profile, route)

    def test_nonfinite_contraction_padding_cannot_contaminate_reduction(self):
        x = np.array([np.inf, 1., 1., 1.], np.float32).reshape(1, 1, 4)
        w = np.ones((1, 3, 4), np.float32)
        body = '''%d = stablehlo.dot_general %x, %w, batching_dims = [0] x [0],
            contracting_dims = [2] x [2] : (tensor<1x1x4xf32>, tensor<1x3x4xf32>) -> tensor<1x1x3xf32>
          %zero = stablehlo.constant dense<0.0> : tensor<f32>
          %value = stablehlo.reduce(%d init: %zero) applies stablehlo.add across dimensions = [2]
            : (tensor<1x1x3xf32>, tensor<f32>) -> tensor<1x1xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'runtime')],
                                   {'x': x, 'w': w}, np.array([[np.inf]], np.float32), profile, route)

    def test_constant_only_arithmetic_executes_with_device_semantics(self):
        x = np.full((1, 5), -0., np.float32)
        body = '''%a = stablehlo.constant dense<-0.0> : tensor<1x5xf32>
          %b = stablehlo.constant dense<-0.0> : tensor<1x5xf32>
          %c = stablehlo.add %a, %b : tensor<1x5xf32>
          %value = stablehlo.add %x, %c : tensor<1x5xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime')], {'x': x}, x, profile, route)

    def test_explicit_f16_resident_contractions_obey_matrix_operand_conversion(self):
        x = np.array([[1.0007, -.3333, .5003, 2.001]], np.float32)
        w = (np.arange(12, dtype=np.float32).reshape(3, 4)-4)/7
        expected = (x.astype(np.float16).astype(np.float64) @ w.astype(np.float16).astype(np.float64).T).astype(np.float32)
        # Reduced operand precision is part of source semantics only when the
        # graph explicitly requests it; the old test silently imposed it on f32.
        body = '''%xh = stablehlo.convert %x : (tensor<1x4xf32>) -> tensor<1x4xf16>
          %wh = stablehlo.convert %w : (tensor<3x4xf32>) -> tensor<3x4xf16>
          %xf = stablehlo.convert %xh : (tensor<1x4xf16>) -> tensor<1x4xf32>
          %wf = stablehlo.convert %wh : (tensor<3x4xf16>) -> tensor<3x4xf32>
          %value = stablehlo.dot_general %xf, %wf, contracting_dims = [1] x [1]
          : (tensor<1x4xf32>, tensor<3x4xf32>) -> tensor<1x3xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'weight')],
                                   {'x': x, 'w': w}, expected, profile, route)

    def test_nonfinite_resident_contraction_padding_cannot_contaminate_reduction(self):
        x = np.array([[np.inf, 1., 1., 1.]], np.float32)
        w = np.ones((3, 4), np.float16)
        body = '''%wf = stablehlo.convert %w : (tensor<3x4xf16>) -> tensor<3x4xf32>
          %d = stablehlo.dot_general %x, %wf, contracting_dims = [1] x [1]
            : (tensor<1x4xf32>, tensor<3x4xf32>) -> tensor<1x3xf32>
          %zero = stablehlo.constant dense<0.0> : tensor<f32>
          %value = stablehlo.reduce(%d init: %zero) applies stablehlo.add across dimensions = [1]
            : (tensor<1x3xf32>, tensor<f32>) -> tensor<1xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'weight', 'f16')],
                                   {'x': x, 'w': w}, np.array([np.inf], np.float32), profile, route)

    def test_resident_matrix_chunks_keep_nonfinite_valid_rows(self):
        for profile, lanes in (('mini', 16), ('ref', 320)):
            for dtype in ('f16', 'f32'):
                x = np.array([[np.inf, 1., 1., 1.]], np.float32)
                w = np.ones((lanes+3, 4), np.float16 if dtype == 'f16' else np.float32)
                convert = f'%wf = stablehlo.convert %w : ({tensor(w.shape, dtype)}) -> {tensor(w.shape)}' if dtype == 'f16' else ''
                rhs = '%wf' if convert else '%w'
                expected = np.full((1, lanes+3), np.inf, np.float32)
                body = f'''{convert}
                  %value = stablehlo.dot_general %x, {rhs}, contracting_dims = [1] x [1]
                    : ({tensor(x.shape)}, {tensor(w.shape)}) -> {tensor(expected.shape)}'''
                for route in ('plain', 'sharded'):
                    with self.subTest(profile=profile, dtype=dtype, route=route):
                        self.run_graph(body, [('x', x.shape, 'runtime'), ('w', w.shape, 'weight', dtype)],
                                       {'x': x, 'w': w}, expected, profile, route)

    def test_f32_resident_row_parallel_contraction(self):
        x = np.array([[1., -.5, .25, 2.]], np.float32)
        up = (np.arange(32, dtype=np.float32).reshape(8, 4) % 7-3)/4
        down = (np.arange(32, dtype=np.float32).reshape(4, 8) % 5-2)/8
        expected = (np.maximum(x.astype(np.float64) @ up.astype(np.float64).T, 0) @ down.astype(np.float64).T).astype(np.float32)
        body = '''%h = stablehlo.dot_general %x, %up, contracting_dims = [1] x [1]
            : (tensor<1x4xf32>, tensor<8x4xf32>) -> tensor<1x8xf32>
          %zero = stablehlo.constant dense<0.0> : tensor<1x8xf32>
          %active = stablehlo.maximum %h, %zero : tensor<1x8xf32>
          %value = stablehlo.dot_general %active, %down, contracting_dims = [1] x [1]
            : (tensor<1x8xf32>, tensor<4x8xf32>) -> tensor<1x4xf32>'''
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile):
                self.run_graph(body, [('x', x.shape, 'runtime'), ('up', up.shape, 'weight'),
                                      ('down', down.shape, 'weight')],
                               {'x': x, 'up': up, 'down': down}, expected, profile, 'partitioned')

    def test_computed_dot_masks_logical_contracting_tails(self):
        x = np.array([[[1., 2., 3.]]], np.float32)
        y = np.ones_like(x)
        w = np.ones((1, 2, 3), np.float32)
        body = '''%a = stablehlo.divide %x, %y : tensor<1x1x3xf32>
          %b = stablehlo.divide %w, %w : tensor<1x2x3xf32>
          %value = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [2] x [2]
            : (tensor<1x1x3xf32>, tensor<1x2x3xf32>) -> tensor<1x1x2xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('y', y.shape, 'runtime'), ('w', w.shape, 'runtime')],
                                   {'x': x, 'y': y, 'w': w}, np.full((1, 1, 2), 6., np.float32), profile, route)

    def test_resident_dot_masks_logical_contracting_tails(self):
        x = np.array([[1., 2., 3.]], np.float32)
        y = np.ones_like(x)
        w = np.ones((2, 3), np.float16)
        body = '''%a = stablehlo.divide %x, %y : tensor<1x3xf32>
          %wf = stablehlo.convert %w : (tensor<2x3xf16>) -> tensor<2x3xf32>
          %value = stablehlo.dot_general %a, %wf, contracting_dims = [1] x [1]
            : (tensor<1x3xf32>, tensor<2x3xf32>) -> tensor<1x2xf32>'''
        for profile in ('mini', 'ref'):
            for route in ('plain', 'sharded'):
                with self.subTest(profile=profile, route=route):
                    self.run_graph(body, [('x', x.shape, 'runtime'), ('y', y.shape, 'runtime'),
                                          ('w', w.shape, 'weight', 'f16')],
                                   {'x': x, 'y': y, 'w': w}, np.full((1, 2), 6., np.float32), profile, route)


if __name__ == '__main__':
    unittest.main()
