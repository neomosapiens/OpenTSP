"""Raw resident IO remains tied to its Runtime after another profile is selected."""
from types import SimpleNamespace
import unittest

import numpy as np

from tspc import machine,runtime,iss


class RuntimeProfileIO(unittest.TestCase):
    def fixture(self,profile):
        config=machine.load(profile);lanes=config.vlanes;words={}
        class Device:
            def write_words(self,chip,slice_id,address,data):
                if len(data)!=lanes:raise ValueError('wrong device word width')
                words[chip,slice_id,address]=bytes(data)
            def read_words(self,chip,slice_id,address,count):
                return b''.join(words[chip,slice_id,address+i] for i in range(count))
        rt=runtime.Runtime.__new__(runtime.Runtime);rt.machine=config;rt.sys=Device()
        pool={'rows':1,'cols':lanes+3,'v':{0:([0,1],0,0),1:([2,3],0,0)},'k':{}}
        spool={'rows':2,'cols':3,'stride':1,'nq':1,'quads':[[4,5,6,7]],'bases':[0],'dtype':'f32'}
        rt.views=[SimpleNamespace(pools={'kv':pool},spools={'sequence':spool})]
        expected=np.arange(lanes+3,dtype=np.float16)[None]
        for index in range(2):
            row=np.zeros(lanes,np.float16);part=expected[0,index*lanes:(index+1)*lanes];row[:len(part)]=part
            for slice_id,plane in zip(pool['v'][index][0],iss.planes(row)):rt.sys.write_words(0,slice_id,0,plane)
        return rt,pool,spool,expected

    def test_read_and_write_kv_after_profile_switch(self):
        self.addCleanup(machine.use,'ref')
        for profile,other in (('mini','ref'),('ref','mini')):
            with self.subTest(profile=profile):
                rt,pool,_,expected=self.fixture(profile)
                rt.views[0].spools={}
                machine.use(other)
                np.testing.assert_array_equal(rt.read_pool(0,pool),expected)
                machine.use(other)
                rt.write_pool(0,pool,expected+1)
                machine.use(other)
                np.testing.assert_array_equal(rt.pools()['kv'],expected+1)

    def test_sequence_writes_after_profile_switch(self):
        self.addCleanup(machine.use,'ref')
        values=np.arange(6,dtype=np.float32).reshape(2,3)
        for profile,other in (('mini','ref'),('ref','mini')):
            with self.subTest(profile=profile):
                rt,_,spool,_=self.fixture(profile)
                machine.use(other);rt.write_spool(0,spool,values)
                np.testing.assert_array_equal(rt.read_spool(0,spool),values)
                machine.use(other);rt.write_spool_slot(0,spool,1,values[:1]+9)
                np.testing.assert_array_equal(rt.read_spool_slot(0,spool,1),values[:1]+9)


if __name__=='__main__':unittest.main()
