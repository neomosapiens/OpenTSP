"""Reusable synchronous driver qualification on a task-owned compiled workspace.

Run with ``python -m tspc.driver_conformance --help``. A passing ISS report does
not qualify physical hardware. The supplied factory exclusively owns the chosen
allocation for the campaign; it must be safe to restart and reprovision it.
"""
import argparse
import importlib
import json
import os
from pathlib import Path


def qualify_driver(library, *, device_driver=None, target='OpenTSP reference ISS', profile='mini'):
    import numpy as np
    from tspc import iss
    from tspc.collective_runtime import CollectiveSpec
    from tspc.driver import run_cycles, validate_device
    from tspc.faults import DeviceFault
    if not isinstance(target,str) or not target.strip():raise ValueError('an identified driver target is required')
    report={'passed':False,'target':target,'profile':profile,'physical_hardware_qualified':False,
            'checks':[],'cleanup_complete':False}
    devices=[]
    class OwnedDevice:
        def __init__(self,base):self.base=base;self.closes=0;self.writes=0;self.close_success=False
        def __getattr__(self,name):return getattr(self.base,name)
        def write_words(self,*args):self.writes+=1;return self.base.write_words(*args)
        def close(self):
            self.closes+=1
            close=getattr(self.base,'close',None)
            if close:close()
            self.close_success=True
    def factory(config,chips,topology,**options):
        base=(iss.load_binding().System(config,len(chips),**options) if device_driver is None else
              device_driver(config,chips,topology,**options))
        owned=OwnedDevice(base);devices.append(owned)
        try:validate_device(base)
        except Exception:
            owned.close()
            raise
        return owned
    communicators=[]
    try:
        from tspc.compilation import file_digest,python_identity,sdk_identity
        report['compiler']={'python':python_identity(),'sdk':sdk_identity(profile),
            'tools':{name:file_digest(os.environ[name]) for name in ('TSPC_OPT','TSPC_SCHED','OTS_ASM')}}
        spec=CollectiveSpec('all_gather',chips=[0,1],vectors=2,counts=[1,1],profile=profile,dtype='f32')
        artifact=library.compile(spec)
        report['artifact']=str(artifact)
        comm=library.load(artifact,device_driver=factory);communicators.append(comm)
        report['run_cycles']=comm.capabilities['run_cycles']
        report['driver_type']=type(devices[0].base).__module__+'.'+type(devices[0].base).__qualname__
        lanes=spec._lanes
        bits=np.resize(np.array([0,0x80000000,0x7fc00017,1,0x3f800000],np.uint32),lanes).reshape(1,lanes)
        sources=[bits.view(np.float32).copy(),bits[:,::-1].copy().view(np.float32)]
        originals=[source.copy() for source in sources]
        expected=np.concatenate(originals,axis=0).view(np.uint32)
        first=comm.invoke(sources);sources[0][:]=7
        for output in first.outputs:np.testing.assert_array_equal(output.view(np.uint32),expected)
        comm.invoke(sources)
        for output in first.outputs:np.testing.assert_array_equal(output.view(np.uint32),expected)
        report['checks'].append('synchronous_typed_io_and_owned_results')
        rt=comm._runtime;device=devices[0]
        chip,home=rt.results[0]
        slice_id=home.slices[0];address=home.addr
        saved=device.read_words(chip,slice_id,address,1)
        if type(saved) is not bytes or len(saved)!=lanes:raise AssertionError('read_words must return owned exact-length bytes')
        saved_copy=bytes(bytearray(saved))
        patterns=[bytes((i+offset)%256 for i in range(lanes)) for offset in (19,133)]
        for pattern in patterns:
            device.write_words(chip,slice_id,address,pattern)
            observed=device.read_words(chip,slice_id,address,1)
            if type(observed) is not bytes or observed!=pattern:raise AssertionError('write/read completion or ownership failed')
            device.restart()
            if device.read_words(chip,slice_id,address,1)!=pattern:raise AssertionError('restart destroyed SRAM')
        if saved!=saved_copy:raise AssertionError('read buffer changed after overwrite')
        device.write_words(chip,slice_id,address,saved)
        report['checks'].extend(['exact_read_length','restart_preserves_sram','immediate_write_read'])
        recovered=comm.invoke(originals)
        np.testing.assert_array_equal(recovered.outputs[0].view(np.uint32),expected)
        if run_cycles(device,2)!=first.cycles:raise AssertionError('per-chip cycle count changed')
        report['checks'].append('repeatable_completion_and_cycles')
        if first.cycles<=1:raise AssertionError('qualification program must exceed the timeout budget')
        try:comm.invoke(originals,max_cycles=1)
        except DeviceFault as error:
            if error.pre_side_effect or error.recoverable:raise AssertionError('execution timeout was not fenced') from error
        else:raise AssertionError('driver ignored the run cycle limit')
        writes=device.writes
        try:comm.invoke(originals)
        except DeviceFault as error:
            if error.code!='COLLECTIVE_FAILED':raise
        else:raise AssertionError('failed communicator remained usable')
        if device.writes!=writes:raise AssertionError('fenced communicator wrote to the device')
        comm.close();comm.close()
        if device.closes!=1:raise AssertionError('communicator did not release exactly once')
        report['checks'].extend(['cycle_limit','failure_fencing','idempotent_cleanup'])
        fresh=library.load(artifact,device_driver=factory);communicators.append(fresh)
        result=fresh.invoke(originals)
        np.testing.assert_array_equal(result.outputs[0].view(np.uint32),expected)
        report['checks'].append('reprovision_after_failure')
        report['passed']=True
    except Exception as error:
        report['error']=f'{type(error).__name__}: {error}'
    finally:
        failures=[]
        for comm in communicators:
            try:comm.close()
            except Exception as error:failures.append(str(error))
        report['cleanup_complete']=not failures and all(device.closes==1 and device.close_success for device in devices)
        if failures:report['cleanup_errors']=failures
        report['passed']=report['passed'] and report['cleanup_complete']
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--driver',help='module:factory; omit for the reference ISS')
    parser.add_argument('--target',default='OpenTSP reference ISS');parser.add_argument('--profile',default='mini')
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({'passed':False,'status':'running'})+'\n')
    if not __debug__:parser.error('driver qualification requires assertions enabled')
    from tspc.collective_runtime import CollectiveLibrary
    factory=None
    if args.driver:
        module,name=args.driver.rsplit(':',1);factory=getattr(importlib.import_module(module),name)
        if args.target=='OpenTSP reference ISS':parser.error('--target must identify the supplied driver/hardware')
    library=CollectiveLibrary(args.work/'cache',tspc_opt=os.environ['TSPC_OPT'],tspc_sched=os.environ['TSPC_SCHED'],ots_asm=os.environ['OTS_ASM'])
    result=qualify_driver(library,device_driver=factory,target=args.target,profile=args.profile)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
