"""Direct Tile memory ranges and load snapshots across aliasing mutations."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class MemoryPrimitiveSemantics(unittest.TestCase):
    def execute(self, dtype, body, args, expected, *, parameters=None, profile='mini'):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        lanes = machine.use(profile).vlanes
        dt = np.float16 if dtype == 'f16' else np.float32
        state = np.full((2, lanes), 9., dt)
        state[:, :3] = [[1., 2., 3.], [4., 5., 6.]]
        vector = f'vector<{lanes}x{dtype}>'
        parameters = parameters or f'%slot: i32, %value: {vector}'
        results = ', '.join([vector]*len(expected))
        source = f'''module {{
          tsp_tile.resident @state : tensor<2x{lanes}x{dtype}> role "state" arg 0
          func.func @tile({parameters}) -> ({results}) {{
            {body.format(vector=vector)}
          }} }}'''
        with tempfile.TemporaryDirectory() as work:
            result = compile_and_iss(source, {'state': state}, args, os.environ['TSPC_OPT'],
                os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], str(Path(work)/'memory'),
                profile=profile, latencies=('209',))
            self.assertEqual(len(result['got']), len(expected))
            for actual, wanted in zip(result['got'], expected):
                np.testing.assert_array_equal(actual.view(np.uint8), wanted.astype(dt).view(np.uint8))

    def test_static_load_honors_column_and_lane_range(self):
        for dtype in ('f16', 'f32'):
            for col in (0, 2):
                with self.subTest(dtype=dtype, col=col):
                    expected = np.zeros(16, np.float32)
                    expected[:3] = [1., 2., 3.] if col == 0 else [3., 9., 9.]
                    body = f'''%read = tsp_tile.load @state[0, {col} len 3] : {{vector}}
                      return %read : {{vector}}'''
                    self.execute(dtype, body, [np.int32(1), np.zeros(16, np.float16 if dtype == 'f16' else np.float32)], [expected])

    def test_runtime_sequence_load_honors_lane_range(self):
        for dtype in ('f16', 'f32'):
            with self.subTest(dtype=dtype):
                expected = np.zeros(16, np.float32)
                expected[:3] = [4., 5., 6.]
                body = '''%read = tsp_tile.state_load @state[%slot * 1 + 0 len 3] : {vector}
                  return %read : {vector}'''
                self.execute(dtype, body, [np.int32(1), np.zeros(16, np.float16 if dtype == 'f16' else np.float32)], [expected])

    def test_runtime_kv_load_honors_column_and_lane_range(self):
        for col in (0, 2):
            with self.subTest(col=col):
                expected = np.zeros(16, np.float32)
                expected[:3] = [4., 5., 6.] if col == 0 else [6., 9., 9.]
                body = f'''%read = tsp_tile.load_slot @state[%slot, {col} len 3] : {{vector}}
                  return %read : {{vector}}'''
                self.execute('f16', body, [np.int32(1), np.zeros(16, np.float16)], [expected])

    def test_partial_sequence_store_preserves_other_lanes(self):
        for dtype in ('f16', 'f32'):
            with self.subTest(dtype=dtype):
                value = np.full(16, np.inf, np.float16 if dtype == 'f16' else np.float32)
                value[:3] = [10., 20., 30.]
                expected = np.full(16, 9., np.float32)
                expected[:3] = value[:3]
                body = '''tsp_tile.state_store %value, @state[%slot * 1 + 0 len 3] : {vector}
                  %read = tsp_tile.state_load @state[%slot * 1 + 0 len 16] : {vector}
                  return %read : {vector}'''
                self.execute(dtype, body, [np.int32(1), value], [expected])

    def test_partial_kv_store_is_explicitly_refused(self):
        import subprocess
        source = """module {
          tsp_tile.resident @state : tensor<2x16xf16> role "state" arg 0
          func.func @tile(%slot: i32, %value: vector<16xf16>) {
            tsp_tile.write_row %value, @state[%slot, 0 len 3] : vector<16xf16>
            return
          } }"""
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini'],
                                input=source, text=True, capture_output=True)
        self.assertGreater(result.returncode, 0)
        self.assertIn('lanes must cover the full resident chunk', result.stderr)

    def test_load_snapshot_survives_aliasing_store(self):
        for dtype in ('f16', 'f32'):
            with self.subTest(dtype=dtype):
                value = np.arange(16, dtype=np.float16 if dtype == 'f16' else np.float32)
                before = np.full(16, 9., np.float32)
                before[:3] = [4., 5., 6.]
                body = '''%before = tsp_tile.state_load @state[%slot * 1 + 0 len 16] : {vector}
                  tsp_tile.state_store %value, @state[%slot * 1 + 0 len 16] : {vector}
                  %after = tsp_tile.state_load @state[%slot * 1 + 0 len 16] : {vector}
                  return %before, %after : {vector}, {vector}'''
                self.execute(dtype, body, [np.int32(1), value], [before, value])

    def test_state_accesses_reject_invalid_types_and_geometry(self):
        import subprocess
        full = 'vector<16xf32>'
        cases = [
            ('state_load', '%slot * 0 + 0 len 3', full, 'state'),
            ('state_load', '%slot * 1 + -1 len 3', full, 'state'),
            ('state_load', '%slot * 1 + 1 len 3', full, 'state'),
            ('state_load', '%slot * 1 + 0 len 0', full, 'state'),
            ('state_load', '%slot * 1 + 0 len 17', full, 'state'),
            ('state_load', '%slot * 3 + 0 len 3', full, 'state'),
            ('state_load', '%slot * 1 + 0 len 3', 'vector<16xf16>', 'state'),
            ('state_load', '%slot * 1 + 0 len 3', full, 'weight'),
            ('load_slot', '%slot, 0 len 3', full, 'state'),
        ]
        for operation, address, vector, role in cases:
            with self.subTest(operation=operation, address=address, vector=vector, role=role):
                source = f'''module {{
                  tsp_tile.resident @s : tensor<2x16xf32> role "{role}" arg 0
                  func.func @tile(%slot: i32) -> {vector} {{
                    %read = tsp_tile.{operation} @s[{address}] : {vector}
                    return %read : {vector}
                  }} }}'''
                result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini'],
                                        input=source, text=True, capture_output=True)
                self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('error:', result.stderr)

    def test_snapshot_and_partial_store_across_profiles(self):
        from tspc import machine
        for profile in ('mini', 'ref', 'test/sl32', 'test/convert_src'):
            lanes = machine.use(profile).vlanes
            for dtype in ('f16', 'f32'):
                with self.subTest(profile=profile, dtype=dtype):
                    dt = np.float16 if dtype == 'f16' else np.float32
                    value = np.full(lanes, np.inf, dt)
                    value[:3] = [10., 20., 30.]
                    before = np.full(lanes, 9., dt)
                    before[:3] = [4., 5., 6.]
                    after = before.copy()
                    after[:3] = value[:3]
                    partial = np.zeros(lanes, dt)
                    partial[:3] = value[:3]
                    body = f'''%before = tsp_tile.state_load @state[%slot * 1 + 0 len {lanes}] : {{vector}}
                      tsp_tile.state_store %value, @state[%slot * 1 + 0 len 3] : {{vector}}
                      %after = tsp_tile.state_load @state[%slot * 1 + 0 len {lanes}] : {{vector}}
                      %partial = tsp_tile.state_load @state[%slot * 1 + 0 len 3] : {{vector}}
                      return %before, %after, %partial : {{vector}}, {{vector}}, {{vector}}'''
                    self.execute(dtype, body, [np.int32(1), value], [before, after, partial], profile=profile)

    def test_grouped_sequence_mutations_keep_source_order(self):
        from kv_scatter_check import KvScatter
        from tspc import machine, runtime
        self.addCleanup(machine.use, 'ref')
        machine.use('ref')
        for dtype in ('f16', 'f32'):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as root:
                vector = f'vector<320x{dtype}>'
                source = f'''module {{
                  tsp_tile.resident @state : tensor<8x16x{dtype}> role "state" arg 0
                  func.func @tile(%x: {vector}, %a: i32, %y: {vector}, %b: i32) -> ({vector}, {vector}) {{
                    tsp_tile.state_store %y, @state[%b * 1 + 0 len 16] : {vector}
                    %before = tsp_tile.state_load @state[%a * 1 + 0 len 16] : {vector}
                    tsp_tile.state_store %x, @state[%a * 1 + 0 len 16] : {vector}
                    %after = tsp_tile.state_load @state[%b * 1 + 0 len 16] : {vector}
                    return %before, %after : {vector}, {vector}
                  }} }}'''
                manifest = KvScatter().compile_system(root, source, '--groups=2')
                dt = np.float16 if dtype == 'f16' else np.float32
                rt = runtime.Runtime(manifest, {'state': np.zeros((8, 16), dt)}, os.environ['OTS_ASM'])
                outputs, _ = rt.step([np.full(320, 3., dt), 3, np.full(320, 2., dt), 3], [0, 0])
                for output, scalar in zip(outputs, (2., 3.)):
                    expected = np.zeros(320, dt)
                    expected[:16] = scalar
                    np.testing.assert_array_equal(output.view(np.uint8), expected.view(np.uint8))

    def test_kv_load_crosses_chunks_and_preserves_bits(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            lanes = machine.use(profile).vlanes
            vector = f'vector<{lanes}xf16>'
            table = np.arange(2*(lanes+3), dtype=np.float16).reshape(2, lanes+3)
            table.view(np.uint16)[1, lanes-1:lanes+1] = [0x8000, 0x7e15]
            for dynamic in (False, True):
                with self.subTest(profile=profile, dynamic=dynamic), tempfile.TemporaryDirectory() as root:
                    operation = 'load_slot' if dynamic else 'load'
                    row = '%slot' if dynamic else '1'
                    source = f'''module {{
                      tsp_tile.resident @state : tensor<2x{lanes+3}xf16> role "state" arg 0
                      func.func @tile(%slot: i32) -> {vector} {{
                        %read = tsp_tile.{operation} @state[{row}, {lanes-2} len 4] : {vector}
                        return %read : {vector}
                      }} }}'''
                    result = compile_and_iss(source, {'state': table}, [np.int32(1)], *tools,
                                             root, profile=profile, latencies=('209',))
                    expected = np.zeros(lanes, np.float16)
                    expected[:4] = table[1, lanes-2:lanes+2]
                    np.testing.assert_array_equal(result['got'][0].view(np.uint16), expected.view(np.uint16))

    def test_kv_snapshot_survives_aliasing_write(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            lanes = machine.use(profile).vlanes
            vector = f'vector<{lanes}xf16>'
            table = np.ones((2, lanes), np.float16)
            value = np.full(lanes, 3., np.float16)
            for dynamic in (False, True):
                with self.subTest(profile=profile, dynamic=dynamic), tempfile.TemporaryDirectory() as root:
                    operation = 'load_slot' if dynamic else 'load'
                    row = '%slot' if dynamic else '1'
                    source = f'''module {{
                      tsp_tile.resident @state : tensor<2x{lanes}xf16> role "state" arg 0
                      func.func @tile(%slot: i32, %value: {vector}) -> ({vector}, {vector}) {{
                        %before = tsp_tile.{operation} @state[{row}, 0 len {lanes}] : {vector}
                        tsp_tile.write_row %value, @state[%slot, 0 len {lanes}] : {vector}
                        %after = tsp_tile.{operation} @state[{row}, 0 len {lanes}] : {vector}
                        return %before, %after : {vector}, {vector}
                      }} }}'''
                    result = compile_and_iss(source, {'state': table}, [np.int32(1), value], *tools,
                                             root, profile=profile, latencies=('209',), runtime_slots=[0])
                    np.testing.assert_array_equal(result['got'][0], table[1])
                    np.testing.assert_array_equal(result['got'][1], value)

    def test_matrix_read_precedes_aliasing_scatter(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as root:
                lanes = machine.use(profile).vlanes
                half, full = f'vector<{lanes}xf16>', f'vector<{lanes}xf32>'
                source = f'''module {{
                  tsp_tile.resident @state : tensor<2x{lanes}xf16> role "state" arg 0
                  func.func @tile(%slot: i32, %x: {half}, %value: {half}) -> ({full}, {full}) {{
                    %before = tsp_tile.matvec @state[0 len 2, 0 len {lanes}], %x : {half} -> {full}
                    tsp_tile.write_row %value, @state[%slot, 0 len {lanes}] : {half}
                    %after = tsp_tile.matvec @state[0 len 2, 0 len {lanes}], %x : {half} -> {full}
                    return %before, %after : {full}, {full}
                  }} }}'''
                x = np.ones(lanes, np.float16)
                table = np.ones((2, lanes), np.float16)
                result = compile_and_iss(source, {'state': table}, [np.int32(1), x, x*3], *tools,
                                         root, profile=profile, latencies=('209',), runtime_slots=[0])
                for actual, second in zip(result['got'], (lanes, 3*lanes)):
                    expected = np.zeros(lanes, np.float32)
                    expected[:2] = [lanes, second]
                    np.testing.assert_array_equal(actual, expected)

    def test_indexed_matrix_cannot_treat_mutable_state_as_immutable_weights(self):
        import subprocess
        source = '''module {
          tsp_tile.resident @state : tensor<4x16xf16> role "state" arg 0
          func.func @tile(%expert: i32, %x: vector<16xf16>) -> vector<16xf32> {
            %read = tsp_tile.gather_matvec @state[%expert * 2 + 0 len 2, 0 len 16], %x
                    : vector<16xf16> -> vector<16xf32>
            return %read : vector<16xf32>
          } }'''
        result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini'],
                                input=source, text=True, capture_output=True)
        self.assertGreater(result.returncode, 0)
        self.assertIn('immutable weight', result.stderr)


if __name__ == '__main__':
    unittest.main()
