"""Typed compiled collective programs through artifact admission and real ISS I/O."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class CollectiveRuntime(unittest.TestCase):
    def library(self, root, **options):
        from tspc.collective_runtime import CollectiveLibrary
        return CollectiveLibrary(Path(root)/'cache', tspc_opt=os.environ['TSPC_OPT'],
            tspc_sched=os.environ['TSPC_SCHED'], ots_asm=os.environ['OTS_ASM'], **options)

    def buffers(self, spec, offset=0):
        dtype=np.float16 if spec.dtype=='f16' else np.float32
        return tuple(((np.arange(np.prod(shape)).reshape(shape)%7-3+rank*2)/8+offset).astype(dtype)
                     for rank,shape in enumerate(spec.input_shapes))

    def expected(self, spec, buffers):
        dtype=np.float16 if spec.dtype=='f16' else np.float32
        if spec.operation in ('all_reduce','reduce_scatter'):
            values=np.stack(buffers)
            result=(values.max(axis=0) if spec.kind=='max' else values.astype(np.float64).sum(axis=0)).astype(dtype)
            if spec.operation=='all_reduce':return tuple(result.copy() for _ in spec.chips)
            offsets=np.cumsum((0,*spec.counts));return tuple(result[a:b].copy() for a,b in zip(offsets,offsets[1:]))
        if spec.operation=='all_gather':
            result=np.concatenate(buffers,axis=0);return tuple(result.copy() for _ in spec.chips)
        return tuple(np.stack([buffers[source][destination] for source in range(len(spec.chips))])
                     for destination in range(len(spec.chips)))

    def check_result(self, result, expected):
        self.assertIs(type(result.cycles),int)
        self.assertGreaterEqual(result.cycles,0)
        self.assertEqual(len(result.outputs),len(expected))
        for actual,wanted in zip(result.outputs,expected):
            self.assertEqual(actual.dtype,wanted.dtype)
            self.assertEqual(actual.shape,wanted.shape)
            np.testing.assert_array_equal(actual.view(np.uint8),wanted.view(np.uint8))

    def test_all_four_operations_have_typed_reusable_rank_buffers(self):
        from tspc.collective_runtime import CollectiveSpec
        from tspc.faults import DeviceFault
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root)
            for profile in ('mini','ref'):
                for dtype in ('f16','f32'):
                    for operation in ('all_reduce','reduce_scatter','all_gather','all_to_all'):
                        with self.subTest(profile=profile,dtype=dtype,operation=operation):
                            options={'counts':[0,2,1]} if operation in ('reduce_scatter','all_gather') else {}
                            if operation in ('all_reduce','reduce_scatter'):
                                options.update(kind='max' if operation=='reduce_scatter' else 'add',tree='linear')
                            spec=CollectiveSpec(operation,chips=[2,0,1],vectors=3,dtype=dtype,profile=profile,**options)
                            artifact=library.compile(spec)
                            communicator=library.load(artifact)
                            try:
                                self.assertEqual(communicator.spec,spec)
                                for offset in (0,.125):
                                    buffers=self.buffers(spec,offset)
                                    self.check_result(communicator.invoke(buffers),self.expected(spec,buffers))
                            finally:communicator.close()
                            communicator.close()
                            with self.assertRaises(DeviceFault) as fault:communicator.invoke(buffers)
                            self.assertEqual(fault.exception.code,'COLLECTIVE_CLOSED')

    def test_each_algorithm_executes_with_zero_owner_counts(self):
        from tspc.collective_runtime import CollectiveSpec
        from tspc.collectives import _ALGORITHMS
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root,max_specializations=128)
            for profile in ('mini','ref'):
                for dtype in ('f16','f32'):
                    for operation,algorithms in _ALGORITHMS.items():
                        for algorithm in algorithms:
                            with self.subTest(profile=profile,dtype=dtype,operation=operation,algorithm=algorithm):
                                options={'counts':[0,1,1]} if operation in ('reduce_scatter','all_gather') else {}
                                spec=CollectiveSpec(operation,chips=[1,2,0],vectors=2,dtype=dtype,
                                                    profile=profile,algorithm=algorithm,**options)
                                communicator=library.load(library.compile(spec))
                                try:
                                    buffers=self.buffers(spec)
                                    self.check_result(communicator.invoke(buffers),self.expected(spec,buffers))
                                finally:communicator.close()

    def test_transport_collectives_preserve_nan_and_signed_zero_bits(self):
        from tspc.collective_runtime import CollectiveSpec
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root)
            for dtype in ('f16','f32'):
                bits=np.array([0,0x8000,0x7e17,1],np.uint16) if dtype=='f16' else np.array([0,0x80000000,0x7fc00017,1],np.uint32)
                for operation in ('all_gather','all_to_all'):
                    options={'counts':[0,1]} if operation=='all_gather' else {}
                    spec=CollectiveSpec(operation,chips=[1,0],vectors=1,dtype=dtype,profile='mini',**options)
                    buffers=tuple(np.resize(bits,int(np.prod(shape))).view(np.float16 if dtype=='f16' else np.float32).reshape(shape)
                                  for shape in spec.input_shapes)
                    communicator=library.load(library.compile(spec))
                    try:self.check_result(communicator.invoke(buffers),self.expected(spec,buffers))
                    finally:communicator.close()

    def test_reduction_rounding_follows_rank_tree_for_every_algorithm(self):
        from tspc.collective_runtime import CollectiveSpec
        from tspc.collectives import _ALGORITHMS
        with tempfile.TemporaryDirectory() as root:
            library = self.library(root, max_specializations=128)
            for profile in ('mini', 'ref'):
                for dtype in ('f16', 'f32'):
                    host = np.float16 if dtype == 'f16' else np.float32
                    large = 2.**(11 if dtype == 'f16' else 24)
                    for operation in ('all_reduce', 'reduce_scatter'):
                        for algorithm in _ALGORITHMS[operation]:
                            for tree in ('linear', 'balanced'):
                                with self.subTest(profile=profile, dtype=dtype, operation=operation,
                                                  algorithm=algorithm, tree=tree):
                                    options = {'counts': [0, 1, 0, 1, 1]} if operation == 'reduce_scatter' else {}
                                    spec = CollectiveSpec(operation, chips=[4, 1, 3, 0, 2], vectors=3,
                                        dtype=dtype, profile=profile, kind='add', tree=tree,
                                        algorithm=algorithm, **options)
                                    buffers = [np.full(shape, value, host) for shape, value in
                                               zip(spec.input_shapes, (large, 1., 1., -large, 0.), strict=True)]
                                    for rank, value in enumerate(buffers):
                                        value[:, 1] = host(-0.)
                                        value[:, 2] = np.nextafter(host(0), host(1))
                                        value[:, 3] = host(np.nan)
                                        value[:, 4] = np.finfo(host).max
                                        # A separate odd-tail witness distinguishes adjacent
                                        # pairing from recursively splitting at floor(N/2).
                                        value[:, 5] = host((large, 1., 1., 0., -large)[rank])

                                    def add(left, right):
                                        with np.errstate(over='ignore', invalid='ignore'):
                                            value = (left.astype(np.float64)+right.astype(np.float64)).astype(host)
                                        value[np.isnan(value)] = host(np.nan)
                                        return value
                                    def balanced(values):
                                        level = list(values)
                                        while len(level) > 1:
                                            level = [add(level[i], level[i+1]) if i+1 < len(level) else level[i]
                                                     for i in range(0, len(level), 2)]
                                        return level[0].copy()
                                    linear = buffers[0].copy()
                                    for value in buffers[1:]: linear = add(linear, value)
                                    reduced = balanced(buffers) if tree == 'balanced' else linear
                                    self.assertEqual(float(linear[0, 0]), 0.)
                                    self.assertEqual(float(balanced(buffers)[0, 0]), 1.,
                                                     'the witness must distinguish the declared trees')
                                    self.assertEqual(float(balanced(buffers)[0, 5]), 0.,
                                                     'odd ranks must follow adjacent pairing with a carried tail')
                                    if operation == 'all_reduce':
                                        expected = tuple(reduced.copy() for _ in spec.chips)
                                    else:
                                        offsets = np.cumsum((0, *spec.counts))
                                        expected = tuple(reduced[a:b].copy() for a, b in zip(offsets, offsets[1:]))
                                    communicator = library.load(library.compile(spec))
                                    try:self.check_result(communicator.invoke(buffers), expected)
                                    finally:communicator.close()

    def test_reduction_max_nonfinite_and_signed_zero_policy(self):
        from tspc.collective_runtime import CollectiveSpec
        with tempfile.TemporaryDirectory() as root:
            library = self.library(root)
            for profile in ('mini', 'ref'):
                for dtype in ('f16', 'f32'):
                    host = np.float16 if dtype == 'f16' else np.float32
                    for operation in ('all_reduce', 'reduce_scatter'):
                        with self.subTest(profile=profile, dtype=dtype, operation=operation):
                            options = {'counts': [0, 1, 0, 1, 1]} if operation == 'reduce_scatter' else {}
                            spec = CollectiveSpec(operation, chips=[4, 1, 3, 0, 2], vectors=3,
                                dtype=dtype, profile=profile, kind='max', tree='balanced', **options)
                            buffers = [np.full(shape, -rank-1., host) for rank, shape in enumerate(spec.input_shapes)]
                            buffers[0][:, 0] = host(np.nan)
                            for rank, value in enumerate(buffers):
                                value[:, 1] = host(-0.)
                                value[:, 2] = np.nextafter(host(0), host(1))
                                value[:, 3] = host(np.nan)
                            expected_value = np.full(spec.input_shapes[0], -1., host)
                            expected_value[:, 0] = host(-2.)
                            expected_value[:, 1] = host(-0.)
                            expected_value[:, 2] = np.nextafter(host(0), host(1))
                            expected_value[:, 3] = host(np.nan)
                            if operation == 'all_reduce':
                                expected = tuple(expected_value.copy() for _ in spec.chips)
                            else:
                                offsets = np.cumsum((0, *spec.counts))
                                expected = tuple(expected_value[a:b].copy() for a, b in zip(offsets, offsets[1:]))
                            communicator = library.load(library.compile(spec))
                            try:self.check_result(communicator.invoke(buffers), expected)
                            finally:communicator.close()

    def test_imported_topology_owns_idle_nodes_and_rejects_short_allocation(self):
        from tspc.collective_runtime import CollectiveSpec
        from tspc.faults import AdmissionError
        from tspc import topology
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root)
            spec=CollectiveSpec('all_reduce',chips=[1,0],vectors=1,dtype='f16',profile='mini')
            artifact=library.compile(spec,topology=topology.dragonfly_topology(4))
            with self.assertRaises(AdmissionError):library.load(artifact,allocated_chips=[0,1])
            communicator=library.load(artifact)
            try:
                self.assertEqual(len(communicator.capabilities['allocated_chips']),4)
                buffers=self.buffers(spec)
                self.check_result(communicator.invoke(buffers),self.expected(spec,buffers))
            finally:communicator.close()

    def test_cache_reuse_capacity_and_failed_compilation_publication(self):
        from tspc.collective_runtime import CollectiveSpec,CollectiveLibrary
        from tspc.artifact_cache import CacheCapacityError
        from tspc.compilation import NativeCompilationError
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root,max_specializations=1,max_vectors=4)
            spec=CollectiveSpec('all_reduce',chips=[0,1],vectors=1,profile='mini')
            first=library.compile(spec)
            with patch('tspc.staged._run_checked',side_effect=AssertionError('recompiled cache hit')):
                self.assertEqual(library.compile(spec),first)
                with self.assertRaises(CacheCapacityError):
                    library.compile(CollectiveSpec('all_reduce',chips=[0,1],vectors=2,profile='mini'))
                with self.assertRaises(ValueError):
                    library.compile(CollectiveSpec('all_reduce',chips=[0,1],vectors=5,profile='mini'))
            broken=CollectiveLibrary(Path(root)/'broken',tspc_opt='/bin/false',tspc_sched=os.environ['TSPC_SCHED'],ots_asm=os.environ['OTS_ASM'])
            with self.assertRaises(NativeCompilationError):broken.compile(spec)
            self.assertEqual([p for p in (Path(root)/'broken').iterdir() if p.is_dir()],[])

    def test_mutated_artifacts_and_native_result_contract_reject_before_factory(self):
        from tspc.collective_runtime import CollectiveSpec
        from tspc.faults import AdmissionError
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root)
            artifact=library.compile(CollectiveSpec('all_reduce',chips=[1,0],vectors=2,profile='mini'))
            from tspc.artifact_cache import artifact_key
            library.load(artifact, expected_execution_sha256=artifact_key(json.loads(artifact.read_text()))).close()
            with self.assertRaises(AdmissionError):
                library.load(artifact, expected_execution_sha256='0'*64)
            for mutation in ('version','rows','assembly','dtype','owner','local_result','preload_index','invalid_ir','duplicate','swap'):
                with self.subTest(mutation=mutation):
                    directory=Path(root)/mutation;shutil.copytree(artifact.parent,directory)
                    index=directory/artifact.name;data=json.loads(index.read_text())
                    if mutation=='version':data['version']=999
                    elif mutation=='rows':data['rows']=True
                    elif mutation=='assembly':
                        path=next(p for p in data['artifacts'] if p.endswith('.ots'))
                        (directory/path).write_text('changed assembly')
                    else:
                        path=data['template']['system_manifest'];system=json.loads((directory/path).read_text())
                        if mutation=='duplicate':
                            system['results'][1]['home']=system['results'][0]['home']
                        elif mutation=='swap':
                            system['results'][0],system['results'][1]=system['results'][1],system['results'][0]
                        elif mutation=='dtype':system['results'][0]['home']['dtype']='f16'
                        elif mutation=='owner':system['results'][0]['chip']=(system['results'][0]['chip']+1)%system['chips']
                        elif mutation=='local_result':
                            chip=system['results'][0]['chip'];system['chip'][chip]['results'].append(dict(system['results'][0]['home']))
                        elif mutation=='preload_index':
                            next(p for c in system['chip'] for p in c['preload'] if p['kind']=='arg')['index']=99999
                        elif mutation=='invalid_ir':
                            path=data['template']['l1_mlir'];(directory/path).write_text('invalid MLIR')
                        if mutation!='invalid_ir':(directory/path).write_text(json.dumps(system))
                        data['artifacts'][path]=sha256((directory/path).read_bytes()).hexdigest()
                    index.write_text(json.dumps(data))
                    with self.assertRaises(AdmissionError) as fault:
                        library.load(index,device_driver=lambda *a,**k:self.fail('device created before admission'))
                    self.assertTrue(fault.exception.pre_side_effect)

    def test_changed_python_and_missing_assembler_refuse_before_factory(self):
        from tspc.collective_runtime import CollectiveSpec,load_collective
        from tspc.faults import AdmissionError
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root)
            artifact=library.compile(CollectiveSpec('all_reduce',chips=[0,1],vectors=1,profile='mini'))
            factory=lambda *a,**k:self.fail('device created before environment admission')
            with patch('tspc.compilation.python_identity',return_value='0'*64):
                with self.assertRaises(AdmissionError):library.load(artifact,device_driver=factory)
            with self.assertRaises(AdmissionError):
                load_collective(artifact,Path(root)/'missing-assembler',device_driver=factory)

    def tracking_factory(self, devices):
        from tspc import iss
        def factory(profile,chips,topology,**options):
            base=iss.load_binding().System(profile,len(chips),**options)
            class Device:
                def __init__(self):self.writes=0;self.mode=None;self.closes=0
                def load_object(self,*args):return base.load_object(*args)
                def write_words(self,*args):self.writes+=1;return base.write_words(*args)
                def read_words(self,*args):return b'' if self.mode=='short_read' else base.read_words(*args)
                def restart(self):return base.restart()
                def run(self,**kwargs):return {'reason':'limit'} if self.mode=='stopped' else base.run(**kwargs)
                def cycles(self,chip):return base.cycles(chip)+(1 if self.mode=='timing' else 0)
                def close(self):
                    self.closes+=1
                    if self.mode=='close_failure':raise RuntimeError('injected close failure')
            device=Device();devices.append(device);return device
        return factory

    def test_invalid_buffers_are_preflighted_and_execution_failures_fence(self):
        from tspc.collective_runtime import CollectiveSpec
        from tspc.faults import DeviceFault
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root);spec=CollectiveSpec('all_reduce',chips=[0,1],vectors=1,profile='mini')
            artifact=library.compile(spec)
            for mode in ('stopped','timing','short_read'):
                devices=[];communicator=library.load(artifact,device_driver=self.tracking_factory(devices))
                try:
                    buffers=self.buffers(spec);writes=devices[0].writes
                    for invalid in (buffers[:1],(buffers[0].astype(np.float16),buffers[1]),(buffers[0][:,:-1],buffers[1])):
                        with self.assertRaises(DeviceFault) as fault:communicator.invoke(invalid)
                        self.assertEqual(fault.exception.code,'INVALID_COLLECTIVE_BUFFER')
                        self.assertTrue(fault.exception.pre_side_effect)
                        self.assertEqual(devices[0].writes,writes)
                    self.check_result(communicator.invoke(buffers),self.expected(spec,buffers))
                    devices[0].mode=mode
                    with self.assertRaises(DeviceFault) as fault:communicator.invoke(buffers)
                    self.assertFalse(fault.exception.pre_side_effect)
                    self.assertFalse(fault.exception.recoverable)
                    writes=devices[0].writes
                    with self.assertRaises(DeviceFault) as fault:communicator.invoke(buffers)
                    self.assertEqual(fault.exception.code,'COLLECTIVE_FAILED')
                    self.assertEqual(devices[0].writes,writes)
                finally:communicator.close()
                self.assertEqual(devices[0].closes,1)

    def test_close_failure_still_fences_retained_communicator(self):
        from tspc.collective_runtime import CollectiveSpec
        from tspc.faults import DeviceFault
        with tempfile.TemporaryDirectory() as root:
            library=self.library(root);devices=[]
            artifact=library.compile(CollectiveSpec('all_reduce',chips=[0],vectors=1,profile='mini'))
            communicator=library.load(artifact,device_driver=self.tracking_factory(devices))
            devices[0].mode='close_failure'
            with self.assertRaisesRegex(RuntimeError,'close failure'):communicator.close()
            communicator.close();self.assertEqual(devices[0].closes,1)
            with self.assertRaises(DeviceFault) as fault:communicator.invoke([np.ones((1,16),np.float32)])
            self.assertEqual(fault.exception.code,'COLLECTIVE_CLOSED')


if __name__=='__main__':unittest.main()
