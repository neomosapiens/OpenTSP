"""Tile MXM operations must themselves return canonical zero inactive lanes."""
import os
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import nullcontext

import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class MxmPrimitiveSemantics(unittest.TestCase):
    def test_fp8_pair_on_each_supported_two_rate_geometry(self):
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        from profile_matrix_check import _discover_profiles, _test_fp8_pair
        from types import SimpleNamespace
        supported, _ = _discover_profiles()
        profiles = [info for info in supported if info['fp8_rate'] >= 2]
        self.assertTrue(profiles)
        args = SimpleNamespace(tspc_opt=os.environ['TSPC_OPT'], tspc_sched=os.environ['TSPC_SCHED'],
                               asm=os.environ['OTS_ASM'])
        with tempfile.TemporaryDirectory() as root:
            for info in profiles:
                with self.subTest(profile=info['profile']):
                    result = _test_fp8_pair(info, args, root)
                    self.assertGreater(result['fp8_pair'], 0)
                    self.assertGreater(result['cycles'], 0)

    def check(self, kind, profiles=('mini', 'ref'), *, subtests=True):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in profiles:
            with (self.subTest(profile=profile) if subtests else nullcontext()), tempfile.TemporaryDirectory() as root:
                lanes = machine.use(profile).vlanes
                half, full = f'vector<{lanes}xf16>', f'vector<{lanes}xf32>'
                x = np.zeros(lanes, np.float16)
                x[:4] = [np.inf, 1., 1., 1.]
                residents = {}
                declaration = ''
                if kind == 'dynamic':
                    parameters = ', '.join(f'%r{i}: {half}' for i in range(3)) + f', %x: {half}'
                    expression = f'tsp_tile.matvec_dyn [%r0, %r1, %r2], %x : ({half}, {half}, {half}), {half} -> {full}'
                    row = np.ones(lanes, np.float16)
                    arguments = [row.copy(), row.copy(), row.copy(), x]
                else:
                    rows = 6 if kind == 'gather' else 3
                    role = 'state' if kind == 'pool' else 'weight'
                    declaration = f'tsp_tile.resident @w : tensor<{rows}x4xf16> role "{role}" arg 0'
                    residents['w'] = np.ones((rows, 4), np.float16)
                    parameters = f'%x: {half}'
                    expression = f'tsp_tile.matvec @w[0 len 3, 0 len 4], %x : {half} -> {full}'
                    arguments = [x]
                    if kind == 'gather':
                        parameters = f'%expert: i32, {parameters}'
                        expression = f'tsp_tile.gather_matvec @w[%expert * 3 + 0 len 3, 0 len 4], %x : {half} -> {full}'
                        arguments = [np.int32(1), x]
                source = f'''module {{ {declaration}
                  func.func @tile({parameters}) -> {full} {{
                    %value = {expression}
                    return %value : {full}
                  }} }}'''
                result = compile_and_iss(source, residents, arguments, *tools, str(Path(root)/kind),
                                         profile=profile, latencies=('209',))
                expected = np.zeros(lanes, np.float32)
                expected[:3] = np.inf
                np.testing.assert_array_equal(result['got'][0].view(np.uint32), expected.view(np.uint32))

    def test_resident_inactive_lanes(self):
        self.check('resident')

    def test_dynamic_inactive_lanes(self):
        self.check('dynamic')

    def test_runtime_indexed_inactive_lanes(self):
        self.check('gather', ('ref',))

    def test_runtime_indexed_small_profile_prefetch_executes(self):
        # Eager prefetch resolves a latest-fetch dead end for this tiny indexed
        # install. Keep native execution and the independent zero-tail oracle.
        self.check('gather', ('mini',), subtests=False)

    def test_mutable_pool_inactive_lanes(self):
        self.check('pool')

    def test_lane_demand_removes_only_unobservable_cleanup(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            lanes = machine.use(profile).vlanes
            half, full = f'vector<{lanes}xf16>', f'vector<{lanes}xf32>'
            bits = ', '.join(['true']*3 + ['false']*(lanes-3))
            mask = f'''%mask = arith.constant dense<[{bits}]> : vector<{lanes}xi1>
              %zero = arith.constant dense<0.0> : {full}'''
            cases = {
                'masked': (f'''{mask}
                  %result = arith.select %mask, %dot, %zero : vector<{lanes}xi1>, {full}''', False),
                'cast_masked': (f'''{mask}
                  %h = arith.truncf %dot : {full} to {half}
                  %f = arith.extf %h : {half} to {full}
                  %result = arith.select %mask, %f, %zero : vector<{lanes}xi1>, {full}''', False),
                'shifted': (f'''%up = tsp_tile.shift %dot by {lanes-3} : {full}
                  %result = tsp_tile.shift %up by {3-lanes} : {full}''', False),
                'reduced': (f'''%result = tsp_tile.reduce_bcast "add" %dot : {full}''', True),
            }
            row = np.ones(lanes, np.float16)
            x = np.zeros(lanes, np.float16)
            x[:4] = [np.inf, 1., 1., 1.]
            for name, (body, required) in cases.items():
                with self.subTest(profile=profile, case=name), tempfile.TemporaryDirectory() as root:
                    source = f'''module {{ func.func @tile(%r0: {half}, %r1: {half}, %r2: {half}, %x: {half}) -> {full} {{
                      %dot = tsp_tile.matvec_dyn [%r0, %r1, %r2], %x : ({half}, {half}, {half}), {half} -> {full}
                      {body}
                      return %result : {full}
                    }} }}'''
                    result = compile_and_iss(source, {}, [row, row.copy(), row.copy(), x], *tools,
                                             root, profile=profile, latencies=('209',))
                    expected = np.full(lanes, np.inf, np.float32) if required else np.zeros(lanes, np.float32)
                    if not required: expected[:3] = np.inf
                    np.testing.assert_array_equal(result['got'][0].view(np.uint32), expected.view(np.uint32))
                    manifest = json.loads((Path(root)/'prog.json').read_text())
                    masks = sum(int(c.get('stats', {}).get('mxm_tail_mask', 0)) for c in manifest['chip'])
                    self.assertEqual(bool(masks), required, f'{name}: cleanup demand was misclassified')


if __name__ == '__main__':
    unittest.main()
