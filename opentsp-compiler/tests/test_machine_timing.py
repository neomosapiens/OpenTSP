"""Typed conversion timing must match the SDK and execute through chains."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class MachineTiming(unittest.TestCase):
    def test_fp8_source_timing_matches_sdk_for_every_profile(self):
        from opentsp_tools import profile
        from tspc import machine
        for path in sorted(Path(machine.MACHINES).glob('*.json')):
            data = json.loads(path.read_text())
            with self.subTest(profile=data['profile']):
                expected = list(profile.load(data['profile']).timing('convert', 'e4m3')[:2])
                self.assertEqual(data['timing'].get('convert.e4m3'), expected)

    def test_fp8_widening_chain_with_distinct_source_override(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        lanes = machine.use('test/convert_src').vlanes
        full, fp8 = f'vector<{lanes}xf32>', f'vector<{lanes}xf8E4M3FN>'
        source = f'''module {{
          func.func @tile(%x: {full}, %z: {full}) -> {full} {{
            %small = arith.truncf %x : {full} to {fp8}
            %wide = arith.extf %small : {fp8} to {full}
            %out = arith.addf %wide, %z : {full}
            return %out : {full}
          }} }}'''
        x = np.full(lanes, 1.5, np.float32)
        z = np.full(lanes, 0.25, np.float32)
        with tempfile.TemporaryDirectory() as root:
            result = compile_and_iss(source, {}, [x, z],
                                     *(os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                                     root, profile='test/convert_src', latencies=('209',))
            np.testing.assert_array_equal(result['got'][0], x + z)


if __name__ == '__main__':
    unittest.main()
