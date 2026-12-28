"""Actual driver kit with adverse adapters; simulated success cannot qualify hardware."""
import os
import tempfile
import unittest


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT','TSPC_SCHED','OTS_ASM')), 'requires native compiler and ISS')
class DriverConformance(unittest.TestCase):
    def test_reference_and_hostile_adapters(self):
        from test_collective_runtime import CollectiveRuntime
        from tspc.driver_conformance import qualify_driver
        with tempfile.TemporaryDirectory() as work:
            library=CollectiveRuntime().library(work)
            for profile in ('mini','ref'):
                result=qualify_driver(library,profile=profile)
                self.assertTrue(result['passed'],result)
                self.assertTrue(result['cleanup_complete'],result)
                self.assertFalse(result['physical_hardware_qualified'])
                self.assertIn('reprovision_after_failure',result['checks'])
            for mode in ('short_read','bad_cycles','borrowed_read','destructive_restart','ignored_limit','close_failure'):
                devices=[];base_factory=CollectiveRuntime().tracking_factory(devices)
                def factory(*args,**kwargs):
                    device=base_factory(*args,**kwargs)
                    if mode in ('short_read','close_failure'):device.mode=mode
                    if mode=='bad_cycles':device.cycles=lambda chip:True
                    if mode=='borrowed_read':
                        read=device.read_words
                        device.read_words=lambda *a:memoryview(read(*a))
                    if mode=='ignored_limit':
                        run=device.run
                        device.run=lambda **kw:run(max_cycles=50_000_000)
                    if mode=='destructive_restart':
                        restart=device.restart;write=device.write_words;address=[]
                        def remember(*a):
                            if a[3] and a[3][0]==19:address[:]=a[:3]
                            return write(*a)
                        def destroy():
                            result=restart()
                            if address:write(*address,bytes(16))
                            return result
                        device.write_words=remember;device.restart=destroy
                    return device
                with self.subTest(mode=mode):
                    result=qualify_driver(library,device_driver=factory,target='hostile '+mode)
                    self.assertFalse(result['passed'],result)
                    self.assertTrue(all(device.closes==1 for device in devices),result)
                    if mode=='close_failure':self.assertFalse(result['cleanup_complete'],result)
