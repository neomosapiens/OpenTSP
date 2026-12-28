"""Native result ABI handles arguments and unit columns without producer ops."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class NativeInputResults(unittest.TestCase):
    def command(self, argv, **kwargs):
        result = subprocess.run(argv, text=True, capture_output=True, **kwargs)
        self.assertEqual(result.returncode, 0, (result.stdout+'\n'+result.stderr)[-8000:])
        return result

    def lower(self, source, root, profile, route, *, rows=1, stage_id=0):
        flags = [f'--tspc-machine={profile}']
        if route == 'sharded':
            plan = {'version': 1, 'profile': profile, 'rows': rows, 'meshes': [
                {'name': 'm', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [0]}],
                'stages': [{'id': stage_id, 'mesh': 'm', 'mode': 'explicit'}]}
            path = root/'plan.json';path.write_text(json.dumps(plan))
            flags.append(f'--tspc-attach-plan=plan={path} annotate-ops=true')
        return self.command([os.environ['TSPC_OPT'], *flags,
            f'--tspc-lower-general=machine={profile}', '--mlir-print-op-generic'], input=source).stdout

    def test_return_without_a_defining_operation_compiles(self):
        for profile in ('mini', 'ref'):
            for dtype in ('f16', 'f32', 'i32'):
                for route in ('plain', 'sharded'):
                    with self.subTest(profile=profile, dtype=dtype, route=route), tempfile.TemporaryDirectory() as work:
                        ty = f'tensor<1x5x{dtype}>'
                        source = f'''module {{ func.func @main(%x: {ty}
                            {{opentsp.name="x", opentsp.role="runtime"}}) -> {ty} {{
                            return %x : {ty} }} }}'''
                        self.lower(source, Path(work), profile, route)

    def execute(self, rows, width, dtype, profile, route, *, view=False, mixed=False, stage_id=0):
        from tspc import machine, runtime, step_args
        host = {'f16': np.float16, 'f32': np.float32, 'i32': np.int32}[dtype]
        if dtype == 'f16':
            bits = np.array([0, 0x8000, 0x7e17, 1, 0x7c00, 0xfc00, 0xfe29, 0x3c00], np.uint16)
            data = np.resize(bits, rows*width).view(host).reshape(rows, width)
        elif dtype == 'f32':
            bits = np.array([0, 0x80000000, 0x7fc00017, 1, 0x7f800000, 0xff800000, 0xffc00029, 0x3f800000], np.uint32)
            data = np.resize(bits, rows*width).view(host).reshape(rows, width)
        else:
            data = np.resize(np.array([-2**31, 2**31-1, 2**24+1, -2**24-1, 0, -7], host), rows*width).reshape(rows, width)
        ty = f'tensor<{rows}x{width}x{dtype}>'
        body, returned = '', '%x'
        if view:
            flat = f'tensor<{rows*width}x{dtype}>'
            body = f'%flat = stablehlo.reshape %x : ({ty}) -> {flat}\n%back = stablehlo.reshape %flat : ({flat}) -> {ty}'
            returned = '%back'
        if mixed:
            body += f'\n%reverse = stablehlo.reverse %x, dims = [1] : {ty}'
        result_types = f'({ty}, {ty})' if mixed else ty
        source = f'''module {{ func.func @main(%x: {ty}
            {{opentsp.name="x", opentsp.role="runtime"}}) -> {result_types} {{
            {body}
            return {returned}{', %reverse' if mixed else ''} : {ty}{', '+ty if mixed else ''}
        }} }}'''
        with tempfile.TemporaryDirectory() as work:
            root = Path(work);lowered = self.lower(source, root, profile, route, rows=rows, stage_id=stage_id)
            if stage_id:
                from mlir import ir
                with ir.Context() as context:
                    context.allow_unregistered_dialects = True
                    module = ir.Module.parse(lowered)
                    function = next(op for op in module.body.operations if op.operation.name == 'func.func')
                    instructions = [op for op in function.regions[0].blocks[0].operations
                                    if op.operation.name not in ('arith.constant', 'func.return')]
                    self.assertTrue(instructions, 'unit-column result must materialize its physical row views')
                    for op in instructions:
                        self.assertEqual(ir.IntegerAttr(op.attributes['tsp_part.stage']).value, stage_id)
            (root/'program.mlir').write_text(lowered)
            manifest = root/'program.json'
            self.command([os.environ['TSPC_SCHED'], str(root/'program.mlir'), '--system',
                f'--machine={profile}', '--ots-asm', os.environ['OTS_ASM'],
                '--manifest', str(manifest), '-o', str(root/'program')])
            rt = runtime.Runtime(json.loads(manifest.read_text()), {}, os.environ['OTS_ASM'])
            try:
                vl = machine.load(profile).vlanes
                args = step_args.l1_args(step_args.arg_listing(lowered), {'x': data}, vl, lambda _: [])
                outputs, _ = rt.step(args, [None]*rows)
                count = rows*((width+vl-1)//vl)
                self.assertEqual(len(outputs), count*(2 if mixed else 1))
                expected = [data, data[:, ::-1]] if mixed else [data]
                for port, value in enumerate(expected):
                    actual = step_args.logits_of(outputs[port*count:(port+1)*count], rows, width, vl)
                    self.assertEqual(actual.dtype, value.dtype)
                    np.testing.assert_array_equal(actual.view(f'u{actual.dtype.itemsize}'), value.view(f'u{value.dtype.itemsize}'))
            finally:
                close = getattr(rt.sys, 'close', None)
                if callable(close): close()

    def test_runtime_arguments_and_view_only_results_preserve_rows_and_bits(self):
        for profile, lanes in (('mini', 16), ('ref', 320)):
            for dtype in ('f16', 'f32', 'i32'):
                for route in ('plain', 'sharded'):
                    for width in (1, lanes+1):
                        for view in (False, True):
                            with self.subTest(profile=profile, dtype=dtype, route=route, width=width, view=view):
                                self.execute(2, width, dtype, profile, route, view=view)

    def test_direct_and_computed_outputs_share_inputs_without_changing_either(self):
        for profile in ('mini', 'ref'):
            for dtype in ('f16', 'f32', 'i32'):
                for route in ('plain', 'sharded'):
                    with self.subTest(profile=profile, dtype=dtype, route=route):
                        self.execute(2, 5, dtype, profile, route, mixed=True)

    def test_return_materialization_keeps_a_nonzero_declared_stage(self):
        for profile, lanes in (('mini', 16), ('ref', 320)):
            for dtype in ('f16', 'f32', 'i32'):
                for rows in (2, lanes+1):
                    for route in ('plain', 'sharded'):
                        with self.subTest(profile=profile, dtype=dtype, rows=rows, route=route):
                            self.execute(rows, 1, dtype, profile, route,
                                         stage_id=7 if route == 'sharded' else 0)


if __name__ == '__main__': unittest.main()
