"""Half vector select must preserve lanes and payload bits at the native boundary."""
import os
import tempfile
import unittest
import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class TileSelect(unittest.TestCase):
    def test_integer_select_constant_and_device_predicates(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for dtype, npdtype in (('i8', np.int8), ('i32', np.int32)):
            for computed in (False, True):
                for profile in ('mini', 'ref'):
                    with self.subTest(dtype=dtype, computed=computed, profile=profile), tempfile.TemporaryDirectory() as root:
                        lanes = machine.use(profile).vlanes
                        vector, full = f'vector<{lanes}x{dtype}>', f'vector<{lanes}xf32>'
                        p = np.where(np.arange(lanes)%2 == 0, -1., 1.).astype(np.float32)
                        condition = p < 0
                        bits = ', '.join('true' if value else 'false' for value in condition)
                        mask = (f'%zero = arith.constant dense<0.0> : {full}\n'
                                f'%mask = arith.cmpf olt, %p, %zero : {full}' if computed else
                                f'%mask = arith.constant dense<[{bits}]> : vector<{lanes}xi1>')
                        source = f'''module {{ func.func @tile(%p: {full}, %x: {vector}, %y: {vector}) -> {vector} {{
                          {mask}
                          %result = arith.select %mask, %x, %y : vector<{lanes}xi1>, {vector}
                          return %result : {vector}
                        }} }}'''
                        x = np.arange(lanes).astype(npdtype)
                        y = (-np.arange(lanes)-1).astype(npdtype)
                        result = compile_and_iss(source, {}, [p, x, y], *tools, root,
                                                 profile=profile, latencies=('209',))
                        np.testing.assert_array_equal(result['got'][0], np.where(condition, x, y))

    def test_half_select(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT','TSPC_SCHED','OTS_ASM')]
        for profile in ('mini','ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as root:
                lanes=machine.use(profile).vlanes
                vector=f'vector<{lanes}xf16>'
                condition=np.arange(lanes)%2==0
                bits=', '.join('true' if v else 'false' for v in condition)
                source=f'''module {{ func.func @tile(%x: {vector}, %y: {vector}) -> {vector} {{
                  %mask = arith.constant dense<[{bits}]> : vector<{lanes}xi1>
                  %result = arith.select %mask, %x, %y : vector<{lanes}xi1>, {vector}
                  return %result : {vector}
                }} }}'''
                x=np.arange(lanes,dtype=np.float16)
                y=-x.copy()
                x.view(np.uint16)[0]=0x7e17
                y.view(np.uint16)[1]=0x8000
                result=compile_and_iss(source,{},[x,y],*tools,root,profile=profile,latencies=('209',))
                expected=np.where(condition,x,y)
                np.testing.assert_array_equal(result['got'][0].view(np.uint16),expected.view(np.uint16))

    def test_half_select_with_device_comparison_mask(self):
        from collective_plan_check import compile_and_iss
        from tspc import machine
        self.addCleanup(machine.use, 'ref')
        tools = [os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        for profile in ('mini', 'ref'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as root:
                lanes = machine.use(profile).vlanes
                half, full = f'vector<{lanes}xf16>', f'vector<{lanes}xf32>'
                source = f'''module {{ func.func @tile(%p: {full}, %x: {half}, %y: {half}) -> {half} {{
                  %zero = arith.constant dense<0.0> : {full}
                  %mask = arith.cmpf olt, %p, %zero : {full}
                  %result = arith.select %mask, %x, %y : vector<{lanes}xi1>, {half}
                  return %result : {half}
                }} }}'''
                p = np.where(np.arange(lanes)%2 == 0, -1., 1.).astype(np.float32)
                p[0] = np.nan
                x = np.arange(lanes, dtype=np.float16)
                y = -x.copy()
                x.view(np.uint16)[2] = 0x7e17
                y.view(np.uint16)[1] = 0x8000
                result = compile_and_iss(source, {}, [p, x, y], *tools, root,
                                         profile=profile, latencies=('209',))
                expected = np.where(p < 0, x, y)
                np.testing.assert_array_equal(result['got'][0].view(np.uint16), expected.view(np.uint16))


if __name__=='__main__':unittest.main()
