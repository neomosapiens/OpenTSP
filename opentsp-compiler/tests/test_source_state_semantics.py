"""Source state storage, snapshots and functional-version semantics."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class SourceStateSemantics(unittest.TestCase):
    def check(self, dtype, route, *, old_handle=False, old_handle_only=False,
              whole_snapshot=False, profile='mini', width=4):
        from tspc import fx, ops, runtime, machine, staged, step_args
        self.addCleanup(machine.use, 'ref')
        lanes = machine.use(profile).vlanes

        class Step(torch.nn.Module):
            def forward(self, x, memory, sslots):
                if whole_snapshot:
                    before = memory.reshape(1, 2*width)[:, width:].float()
                else:
                    before = x * 0 if old_handle_only else ops.state_read(memory, sslots).float()
                updated = ops.state_write(memory, sslots, x)
                read_slot = sslots[:1] if old_handle_only else sslots
                after = ops.state_read(memory if old_handle else updated, read_slot).float()
                return before + after * 2, updated

        dt = torch.float16 if dtype == 'f16' else torch.float32
        state = torch.arange(1, 2*width+1, dtype=dt).reshape(2, width)
        value = torch.linspace(-1.0003, 7.001, width, dtype=torch.float32).reshape(1, width)
        slot = torch.tensor([1], dtype=torch.int32)
        model = Step()
        graph = fx.module(model, [('x', [1,width], 'f32', 'runtime'),
                                 ('memory', [2,width], dtype, 'state'), ('sslots', [1], 'i32', 'runtime')],
                          [value, state, slot])
        graph = graph.replace('opentsp.role = "state"', 'opentsp.role = "state", opentsp.state_kind = "sequence"')
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            flags = []
            if route == 'sharded':
                plan = {'version': 1, 'profile': profile,
                        'meshes': [{'name': 'm', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [0]}],
                        'stages': [{'id': 0, 'mesh': 'm', 'mode': 'explicit'}]}
                path = root/'plan.json'; path.write_text(json.dumps(plan))
                flags.append(f'--tspc-attach-plan=plan={path} annotate-ops=true')
            result = subprocess.run([os.environ['TSPC_OPT'], f'--tspc-machine={profile}', *flags,
                f'--tspc-lower-general=machine={profile}', '--mlir-print-op-generic'],
                input=graph, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr[-6000:])
            text = result.stdout
            path = root/'program.mlir'; path.write_text(text)
            manifest = root/'program.json'
            result = subprocess.run([os.environ['TSPC_SCHED'], str(path), '--system', f'--machine={profile}',
                '--ots-asm', os.environ['OTS_ASM'], '--manifest', str(manifest), '-o', str(root/'program')],
                text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr[-6000:])
            specs, _, _ = staged._parse_func_specs(graph)
            values = dict(x=value.numpy(), memory=state.numpy(), sslots=slot.numpy())
            residents = step_args.residents(specs, values, lanes, l1_text=text)
            rt = runtime.Runtime(json.loads(manifest.read_text()), residents, os.environ['OTS_ASM'])
            for index in (1, 0, 1):
                slot[0] = index
                expected, state = model(value, state, slot)
                values.update(memory=state.numpy(), sslots=slot.numpy())
                args = step_args.l1_args(step_args.arg_listing(text), values, lanes, lambda _: [])
                outputs, _ = rt.step(args, [0])
                actual = step_args.logits_of(outputs, 1, width, lanes)
                np.testing.assert_array_equal(actual.view(np.uint32), expected.numpy().view(np.uint32))
                restored = step_args.state_back(specs, rt.pools(), lanes, l1_text=text)['memory']
                np.testing.assert_array_equal(restored.view(np.uint8), state.numpy().view(np.uint8))

    def test_f16_sequence_storage(self):
        for route in ('plain', 'sharded'):
            with self.subTest(route=route): self.check('f16', route)

    def test_f32_sequence_snapshots(self):
        for route in ('plain', 'sharded'):
            with self.subTest(route=route): self.check('f32', route)

    def test_old_functional_handle(self):
        for dtype in ('f16', 'f32'):
            for route in ('plain', 'sharded'):
                for only in (False, True):
                    with self.subTest(dtype=dtype, route=route, only=only):
                        self.check(dtype, route, old_handle=True, old_handle_only=only)

    def test_whole_sequence_view_is_a_snapshot(self):
        for dtype in ('f16', 'f32'):
            for route in ('plain', 'sharded'):
                with self.subTest(dtype=dtype, route=route):
                    self.check(dtype, route, whole_snapshot=True)

    def test_scalar_and_multichunk_sequence_values(self):
        for profile, width in (('mini', 1), ('mini', 19), ('ref', 323)):
            for dtype in ('f16', 'f32'):
                for route in ('plain', 'sharded'):
                    with self.subTest(profile=profile, width=width, dtype=dtype, route=route):
                        self.check(dtype, route, profile=profile, width=width)

    def test_divergent_or_returned_old_state_versions_reject(self):
        from tspc import fx, ops

        class Step(torch.nn.Module):
            def __init__(self, fork):
                super().__init__()
                self.fork = fork
            def forward(self, x, memory, sslots):
                updated = ops.state_write(memory, sslots, x)
                if self.fork:
                    second = ops.state_write(memory, sslots, x + 1)
                    return ops.state_read(second, sslots), updated, second
                return ops.state_read(updated, sslots), memory

        specs = [('x', [1,4], 'f32', 'runtime'), ('memory', [2,4], 'f32', 'state'),
                 ('sslots', [1], 'i32', 'runtime')]
        args = [torch.ones((1,4)), torch.zeros((2,4)), torch.tensor([0], dtype=torch.int32)]
        for fork, message in ((True, 'divergent state writes'), (False, 'older state version')):
            with self.subTest(fork=fork):
                source = fx.module(Step(fork), specs, args)
                result = subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini',
                                         '--tspc-lower-general=machine=mini'],
                                        input=source, text=True, capture_output=True)
                self.assertGreater(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_admitted_two_stage_snapshots_persist(self):
        from mlir import ir
        from mlir.dialects import stablehlo
        from tspc import fx, ops, staged
        from tspc.executor import StepBatch
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

        class Step(torch.nn.Module):
            def forward(self, x, memory, sslots):
                before = ops.state_read(memory, sslots).float()
                updated = ops.state_write(memory, sslots, x)
                after = ops.state_read(updated, sslots).float()
                return before + after*2, updated

        for dtype in ('f16', 'f32'):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as work:
                dt = torch.float16 if dtype == 'f16' else torch.float32
                state = torch.cat([torch.arange(1, 9, dtype=dt).reshape(2, 4), torch.zeros((1, 4), dtype=dt)])
                x = torch.tensor([[1.0003, -1.0003, 7.001, 0.3333]], dtype=torch.float32)
                slot = torch.tensor([1], dtype=torch.int32)
                model = Step()
                graph = fx.module(model, [('x', [1,4], 'f32', 'runtime'),
                                         ('memory', [3,4], dtype, 'state'), ('sslots', [1], 'i32', 'runtime')],
                                  [x, state, slot])
                graph = graph.replace('opentsp.role = "state"',
                                      'opentsp.role = "state", opentsp.state_kind = "sequence"')
                with ir.Context() as context:
                    stablehlo.register_dialect(context)
                    context.allow_unregistered_dialects = True
                    module = ir.Module.parse(graph)
                    main = next(op for op in module.body.operations if op.operation.name == 'func.func'
                                and ir.StringAttr(op.attributes['sym_name']).value == 'main')
                    operations = list(main.regions[0].blocks[0].operations)[:-1]
                    cut = 1 + max(i for i, op in enumerate(operations)
                                  if op.operation.name == 'stablehlo.composite'
                                  and ir.StringAttr(op.attributes['name']).value == 'opentsp.state_read')
                    while cut < len(operations) and operations[cut].operation.name == 'stablehlo.convert':
                        cut += 1
                    self.assertLess(cut, len(operations))
                    count = len(operations)
                plan = {'version': 1, 'profile': 'mini', 'page_size': 4, 'rows': 1, 'slots': 16,
                        'state_slots': 2, 'groups': 1, 'input_mode': 'hidden_states',
                        'output_mode': 'full_logits', 'weight_dtype': 'f16',
                        'meshes': [{'name': f'm{i}', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [i]}
                                   for i in range(2)],
                        'stages': [{'id': 0, 'mesh': 'm0', 'mode': 'explicit', 'first_op': 0, 'end_op': cut},
                                   {'id': 1, 'mesh': 'm1', 'mode': 'explicit', 'first_op': cut, 'end_op': count}]}
                index = staged.compile_deployment(graph, plan, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'],
                    os.environ['OTS_ASM'], work_dir=work, model_id='state_snapshots', vocab_size=4, layers=1)
                manifest = DeploymentManifest.read(index)
                self.assertEqual(len(manifest.data['stages']), 2)
                cluster = BundleLoader(os.environ['OTS_ASM']).load(
                    admit_cluster(manifest, [0, 1], manifest.topology()), {}.__getitem__)
                self.addCleanup(cluster.close)
                replica = cluster.replicas[0]
                replica.import_state(0, 0, 'memory', (0, 2), state[:2].numpy())
                for row in (1, 0, 1):
                    slot[0] = row
                    expected, state = model(x, state, slot)
                    batch = StepBatch({'x': x.numpy()}, np.array([0], np.int32), np.array([[0]], np.int32),
                                      np.array([1], np.int32), np.array([0, 1], np.int32),
                                      slot.numpy().copy(), np.array([0], np.int32))
                    result = replica.step(batch)
                    np.testing.assert_array_equal(result.outputs.view(np.uint32), expected.numpy().view(np.uint32))
                    restored = replica.export_state(0, 0, 'memory', (0, 2), verify_replicas=True)
                    np.testing.assert_array_equal(restored.view(np.uint8), state[:2].numpy().view(np.uint8))


if __name__ == '__main__': unittest.main()
