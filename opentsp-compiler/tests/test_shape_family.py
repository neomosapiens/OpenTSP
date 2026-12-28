"""Exact static shape selection on admitted ordinary tensor deployments."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def graph(shapes):
    dims='x'.join(map(str,shapes['x']));ty=f'tensor<{dims}xf32>' if dims else 'tensor<f32>'
    return f'''module {{func.func @main(%x: {ty} {{opentsp.name="x",opentsp.role="runtime"}}) -> {ty} {{
      %y = stablehlo.add %x, %x : {ty}
      return %y : {ty} }} }}'''


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT','TSPC_SCHED','OTS_ASM')),'requires native compiler and ISS')
class ShapeFamily(unittest.TestCase):
    def make(self, root, factory=graph, *, profile='mini', **options):
        from tspc.specialization import TensorFamily
        return TensorFamily(factory,[{'x':(1,3)},{'x':(2,5)}],cache_dir=root,
            tspc_opt=os.environ['TSPC_OPT'],tspc_sched=os.environ['TSPC_SCHED'],ots_asm=os.environ['OTS_ASM'],
            profile=profile,output_names=['double'],**options)

    def test_cache_separates_shape_source_profile_and_preserves_ordinary_bundle(self):
        from tspc.loader import DeploymentManifest,admit_cluster
        with tempfile.TemporaryDirectory() as root:
            family=self.make(root)
            first=family.specialize({'x':(1,3)});second=family.specialize({'x':(2,5)})
            self.assertNotEqual(first,second)
            with patch('tspc.tensor.compile_tensor_program',side_effect=AssertionError('compiled cache hit')):
                self.assertEqual(first,family.specialize({'x':(1,3)}))
            changed=self.make(root,lambda shapes:graph(shapes).replace('stablehlo.add','stablehlo.multiply'))
            self.assertNotEqual(first,changed.specialize({'x':(1,3)}))
            self.assertNotEqual(first,self.make(root,profile='ref').specialize({'x':(1,3)}))
            with patch('tspc.specialization.python_identity',return_value='a'*64):
                self.assertNotEqual(first,family.specialize({'x':(1,3)}))
            bundle=DeploymentManifest.read(first)
            self.assertEqual(bundle.data['contract_version'],'0.2')
            admit_cluster(bundle,range(bundle.topology()['chips']),bundle.topology())
            for manifest in (first,second):
                self.assertTrue(manifest.is_file())
            payload=json.loads(first.read_text());payload['tensor_signature']['inputs'][0]['shape']=[1,4]
            first.write_text(json.dumps(payload))
            with self.assertRaises(Exception):family.specialize({'x':(1,3)})

    def test_graph_result_transport_is_a_valid_specialization(self):
        def predicate(shapes):
            shape = 'x'.join(map(str, shapes['x']))
            arg, out = f'tensor<{shape}xf32>', f'tensor<{shape}xi1>'
            return f'''module {{func.func @main(%x: {arg} {{opentsp.name="x",opentsp.role="runtime"}}) -> {out} {{
              %y = stablehlo.compare EQ, %x, %x, FLOAT : ({arg}, {arg}) -> {out}
              return %y : {out} }} }}'''
        with tempfile.TemporaryDirectory() as root:
            family = self.make(root, predicate)
            runner = family.runner()
            try:
                for shape in ((1, 3), (2, 5), (1, 3)):
                    x = np.ones(shape, np.float32)
                    x.flat[0] = np.nan
                    np.testing.assert_array_equal(runner.invoke({'x': x}).outputs['double'], x == x, strict=True)
            finally:
                runner.close()

    def test_switching_reuses_current_variant_and_never_overlaps_allocations(self):
        from test_collective_runtime import CollectiveRuntime
        with tempfile.TemporaryDirectory() as root:
            family=self.make(root);devices=[]
            tracking=CollectiveRuntime().tracking_factory(devices)
            def factory(*args,**kwargs):
                self.assertTrue(all(device.closes==1 for device in devices))
                return tracking(*args,**kwargs)
            runner=family.runner(device_driver=factory)
            try:
                for shape in ((1,3),(1,3),(2,5),(1,3)):
                    value=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)/8
                    np.testing.assert_array_equal(runner.invoke({'x':value}).outputs['double'],value*2)
                self.assertEqual(len(devices),3)
                for inputs in ({'x':np.ones((3,3),np.float32)}, {'x':np.ones((1,3),np.float16)},{}):
                    with self.assertRaises(Exception):runner.invoke(inputs)
                self.assertEqual(len(devices),3)
                self.assertEqual(devices[-1].closes,0)
            finally:runner.close()
            runner.close();self.assertTrue(all(device.closes==1 for device in devices))
            with self.assertRaises(Exception):runner.invoke({'x':np.ones((1,3),np.float32)})

    def test_compilation_failure_leaves_loaded_variant_usable(self):
        from test_collective_runtime import CollectiveRuntime
        with tempfile.TemporaryDirectory() as root:
            family=self.make(root);devices=[]
            runner=family.runner(device_driver=CollectiveRuntime().tracking_factory(devices))
            try:
                value=np.ones((1,3),np.float32)
                runner.invoke({'x':value})
                with patch('tspc.tensor.compile_tensor_program',side_effect=RuntimeError('injected compile failure')):
                    with self.assertRaisesRegex(RuntimeError,'compile failure'):runner.invoke({'x':np.ones((2,5),np.float32)})
                self.assertEqual(devices[0].closes,0)
                np.testing.assert_array_equal(runner.invoke({'x':value}).outputs['double'],value*2)
            finally:runner.close()

    def test_capacity_and_provisioning_failure_leave_no_overlapping_or_live_variant(self):
        from tspc.artifact_cache import CacheCapacityError
        from test_collective_runtime import CollectiveRuntime
        with tempfile.TemporaryDirectory() as root:
            family=self.make(root,max_specializations=2)
            family.specialize({'x':(1,3)});family.specialize({'x':(2,5)})
            changed=self.make(root,lambda shapes:graph(shapes).replace('stablehlo.add','stablehlo.multiply'),max_specializations=2)
            with self.assertRaises(CacheCapacityError):changed.specialize({'x':(1,3)})
            devices=[];tracking=CollectiveRuntime().tracking_factory(devices)
            def factory(*args,**options):
                device=tracking(*args,**options)
                if len(devices)>1:device.mode='stopped'
                return device
            runner=family.runner(device_driver=factory)
            runner.invoke({'x':np.ones((1,3),np.float32)})
            with self.assertRaises(Exception):runner.invoke({'x':np.ones((2,5),np.float32)})
            self.assertEqual([device.closes for device in devices],[1,1])
            with self.assertRaises(Exception):runner.invoke({'x':np.ones((1,3),np.float32)})
            self.assertEqual(len(devices),2)
            runner.close();runner.close()

    def test_scalar_and_multiple_inputs_execute_on_mini_and_ref(self):
        from tspc.specialization import TensorFamily
        def source(shapes):
            size=shapes['x'][0];ty=f'tensor<{size}xf32>'
            return f'''module {{func.func @main(%x:{ty} {{opentsp.name="x",opentsp.role="runtime"}},
              %s:tensor<f32> {{opentsp.name="s",opentsp.role="runtime"}}) -> {ty} {{
              %b=stablehlo.broadcast_in_dim %s, dims=[] : (tensor<f32>) -> {ty}
              %y=stablehlo.multiply %x, %b : {ty}
              return %y : {ty} }} }}'''
        with tempfile.TemporaryDirectory() as root:
            for profile in ('mini','ref'):
                family=TensorFamily(source,[{'x':(3,),'s':()},{'x':(19,),'s':()}],cache_dir=Path(root)/profile,
                    profile=profile,tspc_opt=os.environ['TSPC_OPT'],tspc_sched=os.environ['TSPC_SCHED'],ots_asm=os.environ['OTS_ASM'])
                runner=family.runner()
                try:
                    for size in (3,19,3):
                        value=np.arange(size,dtype=np.float32)/8
                        actual=runner.invoke({'x':value,'s':np.array(.5,np.float32)})
                        np.testing.assert_array_equal(actual.outputs['output_0'],value*.5)
                finally:runner.close()

    def test_source_signature_state_and_control_flow_refuse_before_compile(self):
        def conditional(shapes):
            ty='tensor<1x3xf32>'
            expression=f'''%p = stablehlo.constant dense<true> : tensor<i1>
              %y = stablehlo.if %p -> ({ty}) {{stablehlo.return %x : {ty}}}
                   else {{stablehlo.return %x : {ty}}}'''
            return graph(shapes).replace(f'%y = stablehlo.add %x, %x : {ty}',expression)
        cases=[lambda shapes:graph({'x':(9,3)}),conditional,
               lambda shapes:graph(shapes).replace('opentsp.role="runtime"','opentsp.role="state"'),
               lambda shapes:graph(shapes).replace('stablehlo.add %x, %x : tensor<1x3xf32>', '"opentsp.state_write"(%x, %x) : (tensor<1x3xf32>, tensor<1x3xf32>) -> tensor<1x3xf32>')]
        with tempfile.TemporaryDirectory() as root:
            for index,factory in enumerate(cases):
                family=self.make(Path(root)/str(index),factory)
                with patch('tspc.tensor.compile_tensor_program',side_effect=AssertionError('preflight bypassed')):
                    with self.assertRaisesRegex(ValueError,'source|static|runtime|unsupported'):
                        family.specialize({'x':(1,3)})
                self.assertEqual([p for p in (Path(root)/str(index)).iterdir() if p.is_dir()],[])

    def test_execution_failure_fences_shape_switching_and_close_failure_is_idempotent(self):
        from test_collective_runtime import CollectiveRuntime
        from tspc.faults import DeviceFault
        with tempfile.TemporaryDirectory() as root:
            family=self.make(root);devices=[]
            runner=family.runner(device_driver=CollectiveRuntime().tracking_factory(devices))
            runner.invoke({'x':np.ones((1,3),np.float32)})
            devices[0].mode='stopped'
            with self.assertRaises(DeviceFault):runner.invoke({'x':np.ones((1,3),np.float32)})
            with self.assertRaises(DeviceFault):runner.invoke({'x':np.ones((2,5),np.float32)})
            self.assertEqual(len(devices),1)
            devices[0].mode='close_failure'
            with self.assertRaisesRegex(RuntimeError,'close failure'):runner.close()
            runner.close();self.assertEqual(devices[0].closes,1)


if __name__=='__main__':unittest.main()
