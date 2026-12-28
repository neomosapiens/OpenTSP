"""Integer matrix/conversion semantics against independent integer/NumPy oracles."""
import os
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native tools and ISS')
class IntegerMxm(unittest.TestCase):
    def test_raw_bit_reconstruction_preserves_nan_payload_and_live_integer_source(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        self.addCleanup(machine.use, 'ref')
        for profile in ('mini', 'ref'):
            lanes = machine.use(profile).vlanes
            integer, half, full = (f'vector<{lanes}x{t}>' for t in ('i32', 'f16', 'f32'))
            source = f'''module {{ func.func @tile(%x: {integer}) -> ({half}, {full}, {integer}) {{
              %h = tsp_tile.from_bits %x : {integer} -> {half}
              %y = arith.addi %x, %x : {integer}
              %f = tsp_tile.from_bits %y : {integer} -> {full}
              return %h, %f, %x : {half}, {full}, {integer}
            }} }}'''
            x = np.resize(np.array([0x00018000, 0x00010001, 0x7fc07e07, 0xfc00fe13, 0x7f807d05], np.uint32), lanes).view(np.int32)
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                result = compile_and_iss(source, {}, [x], *tools, work, profile=profile, latencies=('209',))
                np.testing.assert_array_equal(result['got'][0].view(np.uint16), x.astype(np.uint16))
                np.testing.assert_array_equal(result['got'][1].view(np.uint32), (x.astype(np.int64)*2).astype(np.uint32))
                np.testing.assert_array_equal(result['got'][2], x)

    def test_integer_comparison_produces_a_usable_select_predicate(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        lanes = machine.use('ref').vlanes
        full, integer = f'vector<{lanes}xf32>', f'vector<{lanes}xi32>'
        source = f'''module {{ func.func @tile(%x: {integer}) -> {full} {{
          %five = arith.constant dense<5> : {integer}
          %one = arith.constant dense<1.0> : {full}
          %zero = arith.constant dense<0.0> : {full}
          %mask = arith.cmpi eq, %x, %five : {integer}
          %result = arith.select %mask, %one, %zero : vector<{lanes}xi1>, {full}
          return %result : {full}
        }} }}'''
        values = (np.arange(lanes)%7).astype(np.int32)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            result = compile_and_iss(source, {}, [values], *tools, work, latencies=('209',))
        np.testing.assert_array_equal(result['got'][0], (values == 5).astype(np.float32))

    def test_narrow_select_cannot_chain_the_wrong_predicate_byte(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        lanes = machine.use('ref').vlanes
        full, integer, byte = (f'vector<{lanes}x{t}>' for t in ('f32', 'i32', 'i8'))
        source = f'''module {{ func.func @tile(%x: {integer}) -> {full} {{
          %five = arith.constant dense<5> : {integer}
          %one = arith.constant dense<1> : {byte}
          %zero = arith.constant dense<0> : {byte}
          %mask = arith.cmpi eq, %x, %five : {integer}
          %selected = arith.select %mask, %one, %zero : vector<{lanes}xi1>, {byte}
          %result = tsp_tile.convert %selected : {byte} -> {full}
          return %result : {full}
        }} }}'''
        values = (np.arange(lanes)%7).astype(np.int32)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            result = compile_and_iss(source, {}, [values], *tools, work, latencies=('209',))
        np.testing.assert_array_equal(result['got'][0], (values == 5).astype(np.float32))

    def test_signed_integer_matrix_rows_tails_and_profiles(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            m = machine.use(profile)
            lanes = m.vlanes
            for rows in (3, min(lanes, m.f16_rows + 1)):
                with self.subTest(profile=profile, rows=rows), tempfile.TemporaryDirectory() as work:
                    source = f'''module {{
                      tsp_tile.resident @w : tensor<{rows}x{lanes}xi8> role "weight" arg 0
                      func.func @tile(%x: vector<{lanes}xi8>) -> vector<{lanes}xi32> {{
                        %y = tsp_tile.matvec @w[0 len {rows}, 0 len {lanes}], %x
                          : vector<{lanes}xi8> -> vector<{lanes}xi32>
                        return %y : vector<{lanes}xi32>
                      }} }}'''
                    rng = np.random.default_rng(81)
                    weights = rng.integers(-128, 128, (rows, lanes), dtype=np.int8)
                    values = rng.integers(-128, 128, lanes, dtype=np.int8)
                    result = compile_and_iss(source, {'w': weights}, [values], *tools, work,
                                             profile=profile, latencies=('209',))
                    expected = np.zeros(lanes, np.int32)
                    expected[:rows] = (weights.astype(np.int64) @ values.astype(np.int64)).astype(np.int32)
                    np.testing.assert_array_equal(result['got'][0], expected)

    def test_target_conversion_rounds_even_saturates_and_preserves_integer_matrix(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        lanes = machine.use('ref').vlanes
        values = np.resize(np.array([-np.inf, -200, -128, -2.5, -1.5, -.5, .5,
                                     1.5, 2.5, 127, 200, np.inf, np.nan], np.float32), lanes)
        source = f'''module {{ func.func @tile(%x: vector<{lanes}xf32>) -> vector<{lanes}xf32> {{
          %a = tsp_tile.convert %x : vector<{lanes}xf32> -> vector<{lanes}xi8>
          %b = tsp_tile.convert %a : vector<{lanes}xi8> -> vector<{lanes}xf32>
          return %b : vector<{lanes}xf32>
        }} }}'''
        expected = np.clip(np.rint(np.nan_to_num(values, nan=0, posinf=127, neginf=-128)), -128, 127)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            result = compile_and_iss(source, {}, [values], *tools, work, latencies=('209',))
        np.testing.assert_array_equal(result['got'][0], expected)

    def test_int32_arithmetic_wrap_and_conversion(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        lanes = machine.use('ref').vlanes
        source = f'''module {{ func.func @tile(%x: vector<{lanes}xi32>) -> vector<{lanes}xf32> {{
          %c = arith.constant dense<1024> : vector<{lanes}xi32>
          %m = arith.muli %x, %c : vector<{lanes}xi32>
          %f = arith.sitofp %m : vector<{lanes}xi32> to vector<{lanes}xf32>
          return %f : vector<{lanes}xf32>
        }} }}'''
        values = np.resize(np.array([5161280, 2147483647, -2147483648, -5161280], np.int32), lanes)
        expected = (values.astype(np.int64) * 1024).astype(np.int32).astype(np.float32)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            result = compile_and_iss(source, {}, [values], *tools, work, latencies=('209',))
        np.testing.assert_array_equal(result['got'][0], expected)

    def test_dynamic_and_indexed_integer_matrix_composition(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        lanes = machine.use('ref').vlanes
        vector, result_type = f'vector<{lanes}xi8>', f'vector<{lanes}xi32>'
        rng = np.random.default_rng(92)
        rows = rng.integers(-8, 8, (6, lanes), dtype=np.int8)
        values = rng.integers(-127, 128, lanes, dtype=np.int8)
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        cases = {
            'dynamic': (f'''module {{ func.func @tile(%a: {vector}, %b: {vector}, %c: {vector}, %x: {vector}) -> {result_type} {{
                %y = tsp_tile.matvec_dyn [%a, %b, %c], %x : ({vector}, {vector}, {vector}), {vector} -> {result_type}
                return %y : {result_type}
              }} }}''', {}, [*rows[:3], values], rows[:3]),
            'indexed': (f'''module {{
              tsp_tile.resident @w : tensor<6x{lanes}xi8> role "weight" arg 0
              func.func @tile(%index: i32, %x: {vector}) -> {result_type} {{
                %y = tsp_tile.gather_matvec @w[%index * 3 + 0 len 3, 0 len {lanes}], %x : {vector} -> {result_type}
                return %y : {result_type}
              }} }}''', {'w': rows}, [np.int32(1), values], rows[3:]),
        }
        for name, (source, residents, args, weights) in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as work:
                result = compile_and_iss(source, residents, args, *tools, work, latencies=('209',))
                expected = np.zeros(lanes, np.int32)
                expected[:3] = (weights.astype(np.int64) @ values.astype(np.int64)).astype(np.int32)
                np.testing.assert_array_equal(result['got'][0], expected)


if __name__ == '__main__':
    unittest.main()
