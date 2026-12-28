"""Readonly sequence state retains declared storage, shape and row stride."""
import os
import subprocess
import tempfile
import unittest

import numpy as np
import torch


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class ReadonlyState(unittest.TestCase):
    def check_roundtrip(self, dtype, width, name):
        from tspc import fx, staged
        from tspc.executor import StepBatch
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

        class Step(torch.nn.Module):
            def forward(self, x, memory):
                return memory.reshape(1, 3*width)[:, :width].float() + x, memory

        dt = torch.float16 if dtype == 'f16' else torch.float32
        memory = torch.cat([torch.arange(1, 2*width+1, dtype=dt).reshape(2, width),
                            torch.zeros((1, width), dtype=dt)])
        x = torch.ones((1, width), dtype=torch.float32)
        graph = fx.module(Step(), [('x', [1, width], 'f32', 'runtime'), (name, [3, width], dtype, 'state')],
                          [x, memory])
        graph = graph.replace('opentsp.role = "state"',
                              'opentsp.role = "state", opentsp.state_kind = "sequence"')
        plan = {'version': 1, 'profile': 'mini', 'page_size': 4, 'rows': 1, 'slots': 16, 'state_slots': 2,
                'groups': 1, 'input_mode': 'hidden_states', 'output_mode': 'full_logits', 'weight_dtype': 'f16',
                'meshes': [{'name': 'm', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [0]}],
                'stages': [{'id': 0, 'mesh': 'm', 'mode': 'cutter'}]}
        with tempfile.TemporaryDirectory() as root:
            index = staged.compile_deployment(graph, plan, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'],
                os.environ['OTS_ASM'], work_dir=root, model_id='readonly_state', vocab_size=width, layers=1)
            manifest = DeploymentManifest.read(index)
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(manifest, [0], manifest.topology()), {}.__getitem__)
            self.addCleanup(cluster.close)
            replica = cluster.replicas[0]
            replica.import_state(0, 0, name, (0, 2), memory[:2].numpy())
            batch = StepBatch({'x': x.numpy()}, np.array([0], np.int32), np.array([[0]], np.int32),
                              np.array([1], np.int32), np.array([0, 1], np.int32),
                              np.array([0], np.int32), np.array([0], np.int32))
            for _ in range(2):
                output = replica.step(batch).outputs
                expected = Step()(x, memory)[0].numpy()
                np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
                restored = replica.export_state(0, 0, name, (0, 2), verify_replicas=True)
                np.testing.assert_array_equal(restored.view(np.uint8), memory[:2].numpy().view(np.uint8))

    def test_readonly_sequence_state_roundtrip(self):
        for dtype in ('f16', 'f32'):
            for width in (4, 19):
                for name in ('memory', 'history_pool'):
                    with self.subTest(dtype=dtype, width=width, name=name):
                        self.check_roundtrip(dtype, width, name)

    def test_sequence_declarations_and_accesses_must_agree(self):
        cases = [(value, 'state', 4, '') for value in
                 ('0 : i64', '-1 : i64', '"bad"', '3 : i64', '1 : i32')]
        cases += [('1 : i64', 'weight', 4, ''), ('1 : i64', 'state', 17, '')]
        cases += [('2 : i64', 'state', 4,
                   '%v = tsp_tile.state_load @s[%slot * 1 + 0 len 4] : vector<16xf16>'),
                  ('1 : i64', 'state', 4,
                   '%v = tsp_tile.load_slot @s[%slot, 0 len 4] : vector<16xf16>'),
                  ('1 : i64', 'state', 4,
                   'tsp_tile.write_row %x, @s[%slot, 0 len 4] : vector<16xf16>'),
                  ('1 : i64', 'state', 4,
                   '%v = tsp_tile.matvec @s[0 len 2, 0 len 4], %x : vector<16xf16> -> vector<16xf32>')]
        for stride, role, cols, body in cases:
            with self.subTest(stride=stride, role=role, cols=cols, body=body):
                source = f'''module {{
                  tsp_tile.resident @s : tensor<4x{cols}xf16> role "{role}" arg 0
                    {{tsp_tile.sequence_stride = {stride}}}
                  func.func @tile(%slot: i32, %x: vector<16xf16>) {{ {body}
                    return
                  }} }}'''
                result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini'],
                                        input=source, text=True, capture_output=True)
                self.assertGreater(result.returncode, 0)
                self.assertIn('sequence', result.stderr)


if __name__ == '__main__':
    unittest.main()
