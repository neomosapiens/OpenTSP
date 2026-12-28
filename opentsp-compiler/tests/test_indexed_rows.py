"""Device row lookup accepts computed indices and preserves payload bits."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native tools, Torch and ISS')
class IndexedRows(unittest.TestCase):
    def test_resident_half_lookup_preserves_all_payload_bits(self):
        import torch
        from tspc import fx, ops
        from test_typed_functional_closure import TypedFunctionalClosure
        class Graph(torch.nn.Module):
            def forward(self, indices, values):
                return ops.read_rows(values, indices)
        values = np.resize(np.array([0x8000, 0x0001, 0x7e07, 0xfe13, 0x7d05, 0x3c00], np.uint16),
                           (5, 325)).view(np.float16)
        indices = np.array([4, 1, 4, -1], np.int32)
        source = fx.module(Graph(), [('indices', [4], 'i32', 'runtime'),
                                    ('values', [5, 325], 'f16', 'weight')],
                           [torch.from_numpy(indices), torch.from_numpy(values)])
        # The whole-graph mini schedule exhausts paging text even with two
        # chips. Auto must recover through the functional route on one chip.
        TypedFunctionalClosure.execute(self, source, {'indices': indices}, values[indices].copy(),
                                       {'values': values}, modes=('auto', 'functional'))

    def test_resident_float_and_integer_lookup(self):
        import torch
        from tspc import fx, ops, tensor
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster

        class Graph(torch.nn.Module):
            def forward(self, indices, values):
                return ops.read_rows(values, indices).float()

        for dtype, torchtype in (('f32', torch.float32), ('i8', torch.int8)):
            for profile in ('mini', 'ref'):
                with self.subTest(dtype=dtype, profile=profile), tempfile.TemporaryDirectory() as work:
                    width = 19 if profile == 'mini' else 325
                    values = np.arange(7*width, dtype=np.float32).reshape(7, width)/16
                    if dtype == 'i8':
                        values = (np.arange(7*width).reshape(7, width)%255-128).astype(np.int8)
                    else:
                        values[1, 1] = -0.
                        values[5, 1] = np.float32(1.e30)
                        values[5, 2] = np.float32(1.e-30)
                        values.view(np.uint32)[5, 3] = 0x7fc00037
                    indices = np.array([5, 1, 5, -1], np.int32)
                    specs = [('indices', list(indices.shape), 'i32', 'runtime'),
                             ('values', list(values.shape), dtype, 'weight')]
                    source = fx.module(Graph(), specs, [torch.from_numpy(indices), torch.from_numpy(values).to(torchtype)])
                    path = tensor.compile_tensor_program(source, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'],
                                                         os.environ['OTS_ASM'], work_dir=work, profile=profile)
                    manifest = DeploymentManifest.read(path)
                    topology = manifest.topology()
                    cluster = BundleLoader(os.environ['OTS_ASM']).load(
                        admit_cluster(manifest, range(topology['chips']), topology), lambda _: values)
                    try:
                        actual = cluster.replicas[0].invoke({'indices': indices}).outputs['output_0']
                        if os.environ.get('TSPC_TEST_FAILURE_DIR') and not np.array_equal(actual.view(np.uint32), values[indices].astype(np.float32).view(np.uint32)):
                            shutil.copytree(work, Path(os.environ['TSPC_TEST_FAILURE_DIR'])/f'{dtype}-{profile}', dirs_exist_ok=True)
                        np.testing.assert_array_equal(actual.view(np.uint32), values[indices].astype(np.float32).view(np.uint32))
                    finally:
                        cluster.close()


if __name__ == '__main__':
    unittest.main()
