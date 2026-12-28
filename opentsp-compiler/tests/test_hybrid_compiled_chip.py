"""Hybrid checkpoint/source/SDK binding, real ISS, no online host model helpers."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('opentsp_vllm') and
                     all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires installed SDK, native tools, Torch and ISS')
class HybridCompiledChip(unittest.TestCase):
    def test_quantized_device_greedy_hybrid_uses_sdk_contract(self):
        self._execute({})

    def test_mixed_precision_checkpoint_uses_sdk_without_host_embedding(self):
        self._execute({'wte': 'f16'})

    def test_uncut_decoder_publishes_loads_and_rejects_illegal_rebinding(self):
        self._execute({'wte': 'f16'}, generated=True)

    def _generated(self, root, model, checkpoint, exceptions):
        import torch
        from copy import deepcopy
        from tspc.contracts import DeploymentConfig
        from tspc.decoder import DecoderSpec
        from tspc.loader import DeploymentManifest, admit_cluster, AdmissionError
        from tspc.model_binding import write_binding
        from opentsp_models.qwen3_5 import Step
        from tspc.pipeline import compile_fx

        step = Step(model, 1, 4, 64, 2, quantization=checkpoint.spec, precision_exceptions=exceptions,
                    input_mode='token_ids', context_bound=32, vocab_argmax=True)
        types = dict(f32=torch.float32, f16=torch.float16, i8=torch.int8, i32=torch.int32)
        args = [torch.empty(shape, device='meta', dtype=types[t]) for _, shape, t, _ in step.specs]
        decoder = DecoderSpec(model.layers, model.vocab, 64, 2, 32,
                              derived_weights=('rope_cos_table', 'rope_sin_table'))
        path = compile_fx(step, step.specs, args, decoder=decoder, weights=checkpoint,
                          config=DeploymentConfig(profile='ref', ranks=2, stages=2),
                          work_dir=root/'compile')
        bundle = DeploymentManifest.read(path)
        self.assertEqual(bundle.data['boundaries'], [])
        self.assertEqual(len(bundle.data['decoder_pipeline']['trace']['ranks']), 2)
        self.assertEqual(len(bundle.data['stages']), 1)
        for change in ('unlink', 'order', 'binding', 'output', 'capability'):
            bad = deepcopy(bundle)
            pipeline = bad.data['decoder_pipeline']
            stage = bad.data['stages'][0]
            if change == 'unlink':
                pipeline['trace']['receive_count'] -= 1
            if change == 'order':
                pipeline['trace']['ranks'].reverse()
            if change == 'binding':
                stage['phys_chips'].reverse()
            if change == 'output':
                stage['stage_io']['out_keys'][1:3] = stage['stage_io']['out_keys'][2:0:-1]
            if change == 'capability':
                del bad.data['decoder_pipeline']
            with self.subTest(change=change), self.assertRaises(AdmissionError):
                admit_cluster(bad, range(2), bad.topology())
        write_binding(path.parent, bundle.data, model)
        return path

    def _execute(self, exceptions, generated=False):
        from opentsp_models import qwen3_5 as Q
        from opentsp_models import ModelLayers
        from tspc.quantization import QuantizationSpec
        from tspc.quantized_checkpoint import prepare_checkpoint, package_checkpoint, QuantizedCheckpoint
        from tspc.staged import compile_plan_compositional
        from opentsp_adapters.compiled_chip import CompiledChip
        from opentsp_vllm.contracts import PlanRequest
        from qwen35_check import TINY
        raw = dict(TINY, model_type='qwen3_5_text', hidden_size=16, intermediate_size=32, vocab_size=32,
                   num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                   linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4)
        c = Q.Config(raw)
        precision = QuantizationSpec(version=2, group_size=16, activation='dynamic_symmetric_per_row',
                                     activation_scaling='square_rsqrt_f32')
        rng = np.random.default_rng(317)
        tensors = {name: (rng.standard_normal(shape)*.025).astype(np.float32)
                   for name, shape, _, role in Q.arg_specs(c, 1, 4, 64, 2) if role == 'weight'}
        selected = {name: None for name, _, dtype, role in Q.arg_specs(c, 1, 4, 64, 2)
                    if role == 'weight' and dtype == 'f16' and name not in exceptions}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepare_checkpoint(root/'checkpoint', tensors, selected, precision, provenance={'kind': 'synthetic_fixture'},
                               exception_dtypes=exceptions)
            checkpoint = QuantizedCheckpoint(root/'checkpoint')
            package_checkpoint(checkpoint, root/'model', {'config.json': json.dumps(raw).encode()})
            if generated:
                path = self._generated(root, c, checkpoint, exceptions)
            else:
                provider = ModelLayers.from_spec('qwen3_5', c, quantization=precision,
                                                 precision_exceptions=exceptions, input_mode='token_ids', context_bound=32)
                plan = {'version': 1, 'profile': 'ref', 'weight_banks': 2, 'weight_dtype': 'w4a8',
                        'quantization': precision.to_json(), 'checkpoint_identity': checkpoint.identity,
                        'input_mode': 'token_ids', 'output_mode': 'greedy_id', 'capacity': {'context': 32},
                        'meshes': [{'name': f'm{i}', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [i]} for i in range(2)],
                        'stages': [{'id': i, 'mesh': f'm{i}', 'mode': 'cutter', 'chips': [i],
                                    'first_layer': i*2, 'end_layer': i*2+2} for i in range(2)]}
                result = compile_plan_compositional(provider, plan,
                    *[os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')], rows=1, slots=64,
                    state_slots=2, work_dir=root/'compile')
                path = result['deployment_manifest']
            chip = CompiledChip(path, root/'model')
            self.addCleanup(chip.close)
            self.assertEqual(chip.info.kv_layer_ids, (3,))
            self.assertEqual(chip.info.output_mode, 'greedy_id')
            chip.load_model(root/'model')
            def forbidden(*args, **kwargs):
                self.fail('online host embedding or positional calculation')
            with patch('opentsp_models.weights.row_inputs', forbidden), patch.object(Q, 'rope_rows_np', forbidden):
                first = chip.step(chip.plan_step([PlanRequest('request', (5, 17), (1,), 0, 1)]))
                self.assertIsNone(first.logits)
                self.assertEqual(first.sampled_token_ids.shape, (0,))
                second = chip.step(chip.plan_step([PlanRequest('request', (5, 17), (1,), 1, 1)]))
                self.assertIsNone(second.logits)
                self.assertEqual(second.sampled_token_ids.dtype, np.int32)
                self.assertEqual(second.sampled_token_ids.shape, (1,))
                self.assertTrue(0 <= second.sampled_token_ids[0] < c.vocab)
                # A fresh request resets both KV and recurrent/convolution state.
                replay = chip.step(chip.plan_step([PlanRequest('fresh', (5, 17), (2,), 0, 1)]))
                self.assertEqual(replay.sampled_token_ids.shape, (0,))
                replay = chip.step(chip.plan_step([PlanRequest('fresh', (5, 17), (2,), 1, 1)]))
                np.testing.assert_array_equal(replay.sampled_token_ids, second.sampled_token_ids)
                from opentsp_vllm.contracts import StepPlanError

                def plan(tokens, position, page=1):
                    return chip.plan_step([PlanRequest('reuse', tokens, (page,), position, 1)])

                chip.step(plan((5, 17), 0))
                stale = plan((5, 17), 1)
                with self.assertRaises(StepPlanError):
                    plan((9, 17), 1)
                with self.assertRaises(StepPlanError):
                    plan((5, 17), 1, 2)
                chip.copy_blocks([(1, 2)])
                chip.step(plan((5, 17), 1, 2))
                chip.zero_pool()
                chip.step(plan((8, 19), 0))
                with self.assertRaises(StepPlanError):
                    chip.step(stale)
                current = plan((8, 19), 1)
                chip.zero_blocks([2])
                with self.assertRaises(StepPlanError):
                    chip.step(current)
                result = chip.step(plan((8, 19), 1))
                if exceptions:
                    self.assertEqual(result.sampled_token_ids.tolist(), [19])
                chip.step(plan((5, 17), 0))
                chip.zero_blocks([1])
                with self.assertRaises(StepPlanError):
                    plan((5, 17), 1)


if __name__ == '__main__':
    unittest.main()
