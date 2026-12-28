"""Topology/cost search remains usable without optional model dependencies."""
import os
from importlib.resources import files
from pathlib import Path
import subprocess
import sys
import unittest


class WorkloadBoundary(unittest.TestCase):
    def test_search_and_protocol_import_without_torch_or_model_frontend(self):
        root = Path(str(files('tspc'))).parent
        code = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'mlir') or name.startswith('opentsp_models'):
        raise AssertionError('optional model dependency imported: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from tspc import search
from tspc.workloads import WorkloadProvider
assert callable(search.solve_dp)
assert callable(search.dragonfly_topology)
assert WorkloadProvider.__name__ == 'WorkloadProvider'
'''
        result = subprocess.run([sys.executable, '-c', code], env=dict(os.environ, PYTHONPATH=str(root)),
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
