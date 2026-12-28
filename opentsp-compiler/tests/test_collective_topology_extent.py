"""Imported collective wiring owns its complete local topology, including idle nodes."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class CollectiveTopologyExtent(unittest.TestCase):
    def compile(self, root, *, max_chips=None, emit=False):
        from tspc import collectives, topology
        source=collectives.all_reduce([1,0],1,lanes=16,kind='add',tree='linear',algorithm='tree')
        lowered=subprocess.run([os.environ['TSPC_OPT'],'--tspc-machine=mini','--mlir-print-op-generic'],
                               input=source,text=True,capture_output=True,check=True).stdout
        (root/'program.mlir').write_text(lowered)
        graph=topology.dragonfly_topology(4)
        (root/'topology.json').write_text(json.dumps(graph))
        command=[os.environ['TSPC_SCHED'],'--system',str(root/'program.mlir'),'--machine=mini',
                 f'--topology={root/"topology.json"}']
        if emit:
            command += ['-o',str(root/'program'),'--manifest',str(root/'program.json'),
                        '--ots-asm',os.environ['OTS_ASM']]
        else: command.append('--cost-only')
        if max_chips is not None:command.append(f'--max-chips={max_chips}')
        return subprocess.run(command,text=True,capture_output=True)

    def test_imported_topology_extent_cannot_exceed_explicit_chip_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            result=self.compile(Path(temp),max_chips=2)
        self.assertNotEqual(result.returncode,0,result.stdout)
        self.assertIn('max-chips',result.stderr)

    def test_unused_topology_nodes_remain_in_compiled_allocation(self):
        from tspc import runtime, machine
        self.addCleanup(machine.use,'ref')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            result=self.compile(root,emit=True)
            self.assertEqual(result.returncode,0,result.stderr)
            manifest=json.loads((root/'program.json').read_text())
            self.assertEqual(manifest['chips'],4)
            self.assertEqual(len(manifest['chip']),4)
            rt=runtime.Runtime(manifest,{},os.environ['OTS_ASM'])
            self.addCleanup(lambda: getattr(rt.sys,'close',lambda:None)())
            for _ in range(2):
                outputs,cycles=rt.step([np.full(16,.5,np.float32),np.full(16,1.25,np.float32)],[None])
                self.assertEqual(len(outputs),2)
                for actual in outputs:np.testing.assert_array_equal(actual,np.full(16,1.75,np.float32))
                self.assertIs(type(cycles),int)


if __name__=='__main__':unittest.main()
