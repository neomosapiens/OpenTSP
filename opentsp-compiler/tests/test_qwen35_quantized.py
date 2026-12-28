"""Quantized Qwen provider uses the shared operation and retains mixed states."""
import importlib.util
import os
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires optional Torch frontend')
class QuantizedQwen(unittest.TestCase):
    def test_precision_exceptions_bind_source_and_provider_identity(self):
        import torch
        from opentsp_models import qwen3_5 as Q
        from opentsp_models import ModelLayers
        from tspc.quantization import QuantizationSpec
        from qwen35_check import TINY
        c = Q.Config(TINY)
        precision = QuantizationSpec(version=2, group_size=16, activation='dynamic_symmetric_per_row',
                                     activation_scaling='square_rsqrt_f32')
        exceptions = {'wte': 'f16', 'l2_wqkv': 'f16'}
        model = Q.Step(c, 1, 2, 32, 2, quantization=precision, precision_exceptions=exceptions,
                       input_mode='token_ids', context_bound=32)
        specs = {name: dtype for name, _, dtype, _ in model.specs}
        self.assertEqual(specs['wte'], 'f16')
        self.assertEqual(specs['l2_wqkv'], 'f16')
        self.assertEqual(specs['l0_wqkv'], 'i8')
        self.assertNotIn('wte_scales', specs)
        self.assertNotIn('wte_row_scales', specs)
        embedding = torch.arange(c.vocab*c.hidden, dtype=torch.float32).reshape(c.vocab, c.hidden).half()/128
        inputs = {'wte': embedding, 'token_ids': torch.tensor([3], dtype=torch.int32),
                  'pos': torch.tensor([0], dtype=torch.int32),
                  'rope_cos_table': torch.ones(32, c.D), 'rope_sin_table': torch.zeros(32, c.D)}
        np.testing.assert_array_equal(model.initial_arguments(inputs)['x'], embedding[[3]].float())
        provider = ModelLayers.from_spec('qwen3_5', c, quantization=precision, precision_exceptions=exceptions,
                                         input_mode='token_ids', context_bound=32)
        control = ModelLayers.from_spec('qwen3_5', c, quantization=precision,
                                        input_mode='token_ids', context_bound=32)
        self.assertNotEqual(provider.arch_sig, control.arch_sig)
        later = provider.make_stage_l0(2, 3, 1, 2, 32, 2)
        self.assertIn('opentsp.name = "l0_wqkv"', later)
        self.assertNotIn('opentsp.name = "l0_wqkv_scales"', later)
        self.assertIn('opentsp.name = "l0_wz_scales"', later)
        with self.assertRaisesRegex(ValueError, 'precision exceptions'):
            Q.Step(c, 1, 2, 32, 2, quantization=precision, precision_exceptions={'typo': 'f16'})

    def test_untied_embedding_and_head_are_distinct_required_bindings(self):
        import torch
        from opentsp_models import qwen3_5 as Q
        from tspc.quantization import QuantizationSpec
        from qwen35_check import TINY
        c = Q.Config(dict(TINY, tie_word_embeddings=False)).with_layers([])
        embedding = torch.full((c.vocab, c.hidden), 2.)
        head = torch.full((c.vocab, c.hidden), 3.)
        state = {'model.language_model.norm.weight': torch.zeros(c.hidden),
                 'model.language_model.embed_tokens.weight': embedding, 'lm_head.weight': head}
        weights = Q.weights_from(state, c)
        self.assertTrue(torch.equal(weights['wte'], head))
        self.assertTrue(torch.equal(weights['embedding'], embedding))
        del state['lm_head.weight']
        with self.assertRaisesRegex(ValueError, 'untied.*head'):
            Q.weights_from(state, c)
        spec = QuantizationSpec(group_size=16)
        model = Q.Step(c, 1, 2, 32, 2, quantization=spec, input_mode='token_ids', context_bound=32,
                       include_head=False)
        self.assertIn('embedding', model.names)
        self.assertNotIn('wte', model.names)
        inputs = {'embedding': torch.full((c.vocab, c.hidden), 2, dtype=torch.int8),
                  'embedding_row_scales': torch.full((c.vocab, c.hidden//16), .25),
                  'token_ids': torch.tensor([7], dtype=torch.int32)}
        result = model.initial_arguments(inputs)
        np.testing.assert_array_equal(result['x'].numpy(), np.full((1, c.hidden), .5, np.float32))

    @unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native tools and ISS')
    def test_two_stage_device_input_hybrid_executes_without_host_model_arrays(self):
        self._execute_two_stage({})

    @unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native tools and ISS')
    def test_mixed_precision_two_stage_keeps_embedding_and_head_on_devices(self):
        self._execute_two_stage({'wte': 'f16'})

    def _execute_two_stage(self, exceptions):
        import torch
        from tspc import ops
        from tspc.executor import StepBatch
        from opentsp_models import qwen3_5 as Q
        from opentsp_models import ModelLayers
        from tspc.quantization import QuantizationSpec
        from tspc.staged import compile_plan_compositional
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        from qwen35_check import TINY
        c = Q.Config(dict(TINY, hidden_size=16, intermediate_size=32, vocab_size=32,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                          linear_num_key_heads=2, linear_num_value_heads=2,
                          linear_key_head_dim=4, linear_value_head_dim=4))
        precision = QuantizationSpec(version=2, group_size=16, activation='dynamic_symmetric_per_row',
                                     activation_scaling='square_rsqrt_f32')
        source = Q.Step(c, 1, 2, 32, 2, quantization=precision, precision_exceptions=exceptions,
                        input_mode='token_ids', context_bound=32)
        rng = np.random.default_rng(176)
        values = {}
        for name, shape, dtype, role in source.specs:
            if dtype == 'i8':
                value = rng.integers(-7, 8, shape, dtype=np.int8)
            elif dtype == 'i32':
                value = np.zeros(shape, np.int32)
            elif role == 'state':
                value = np.zeros(shape, np.float16 if dtype == 'f16' else np.float32)
            elif name.endswith('_scales'):
                value = np.full(shape, 1./256, np.float32)
            else:
                value = (rng.standard_normal(shape)*.025).astype(np.float16 if dtype == 'f16' else np.float32)
            values[name] = value
        values.update(Q.device_input_weights(c, values, precision, 32, precision_exceptions=exceptions))
        values['token_ids'][:] = 5
        values['slots'][:] = 16
        values['tables'][0] = [1, 0]
        values['lens'][:] = 1
        with torch.no_grad():
            expected_logits = source(*(torch.from_numpy(values[name]) for name in source.names))[0]
            expected = ops.vocab_argmax(expected_logits).numpy()
        provider = ModelLayers.from_spec('qwen3_5', c, quantization=precision,
                                         precision_exceptions=exceptions, input_mode='token_ids', context_bound=32)
        spans = [(0, 2), (2, 4)]+([(4, 4)] if exceptions else [])
        plan = {'version': 1, 'profile': 'ref', 'weight_banks': 2, 'weight_dtype': 'w4a8',
                'quantization': precision.to_json(), 'input_mode': 'token_ids', 'output_mode': 'greedy_id',
                'meshes': [{'name': f'm{i}', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [i]} for i in range(len(spans))],
                'stages': [{'id': i, 'mesh': f'm{i}', 'mode': 'cutter', 'chips': [i],
                            'first_layer': first, 'end_layer': end, **({'template': 'head'} if first == end else {})}
                           for i, (first, end) in enumerate(spans)]}
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            result = compile_plan_compositional(provider, plan, *tools, rows=1, slots=32, state_slots=2,
                                                work_dir=work)
            manifest = DeploymentManifest.read(result['deployment_manifest'])
            topology = manifest.topology()
            self.assertEqual(topology['chips'], len(spans))
            runtime = {name: values[name] for name, _, _, role in source.specs if role == 'runtime'}
            self.assertTrue(all(value.dtype == np.int32 for value in runtime.values()))
            cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(len(spans)), topology), values.__getitem__)
            try:
                batch = StepBatch({'token_ids': runtime['token_ids']}, runtime['slots'], runtime['tables'],
                                  runtime['lens'], np.array([0, 1], np.int32), runtime['sslots'],
                                  np.array([0], np.int32))
                actual = cluster.replicas[0].step(batch).outputs
                np.testing.assert_array_equal(actual, expected[:, 1].astype(np.int32))
            finally:
                cluster.close()

    def test_pipeline_provider_preserves_quantization_and_device_inputs(self):
        from opentsp_models import qwen3_5 as Q
        from opentsp_models import ModelLayers
        from tspc.quantization import QuantizationSpec
        from qwen35_check import TINY
        c = Q.Config(TINY)
        precision = QuantizationSpec(version=2, group_size=16, activation='dynamic_symmetric_per_row',
                                     activation_scaling='square_rsqrt_f32')
        provider = ModelLayers.from_spec('qwen3_5', c, quantization=precision,
                                         input_mode='token_ids', context_bound=32)
        self.assertEqual(Q.Config(c.to_json()).to_json(), c.to_json())
        self.assertEqual(c.with_layers(c.types[2:]).types, c.types[2:])
        sources = [provider.make_stage_l0(0, 2, 1, 2, 32, 2),
                   provider.make_stage_l0(2, 4, 1, 2, 32, 2),
                   provider.make_stage_l0(4, 4, 1, 2, 32, 2, include_head=True, vocab_argmax=True)]
        for source in sources:
            self.assertIn('name = "opentsp.quantized_linear_dynamic"', source)
        self.assertIn('name = "opentsp.read_rows"', sources[0])
        self.assertIn('"token_ids"', sources[0])
        self.assertNotIn('"token_ids"', sources[1])
        self.assertNotIn('"rope_cos_q"', sources[1])
        self.assertIn('name = "opentsp.read_rows"', sources[1])
        self.assertIn('name = "opentsp.vocab_argmax"', sources[2])
        self.assertNotIn('name = "opentsp.read_rows"', sources[2])
        other = Q.Config(c.to_json())
        other.theta *= 2
        changed = ModelLayers.from_spec('qwen3_5', other, quantization=precision,
                                        input_mode='token_ids', context_bound=32)
        self.assertNotEqual(provider.arch_sig, changed.arch_sig)
        with self.assertRaisesRegex(ValueError, 'descriptor'):
            ModelLayers.from_spec('qwen3_5', c, weight_dtype='w4a8')

    @unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                         'requires native tools and ISS')
    def test_device_token_and_position_entry_executes_on_iss(self):
        import torch
        from tspc import fx, tensor
        from opentsp_models import qwen3_5 as Q
        from tspc.quantization import QuantizationSpec
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        from qwen35_check import TINY
        c, quantization = Q.Config(TINY), QuantizationSpec(group_size=16)
        rows = 2
        step = Q.Step(c, rows, 2, 32, 2, quantization=quantization, input_mode='token_ids', context_bound=32)

        class Entry(torch.nn.Module):
            def forward(self, token_ids, pos, wte, wte_row_scales, rope_cos_table, rope_sin_table):
                args = dict(token_ids=token_ids, pos=pos, wte=wte, wte_row_scales=wte_row_scales,
                            rope_cos_table=rope_cos_table, rope_sin_table=rope_sin_table)
                result = step.initial_arguments(args)
                return result['x'], result['rope_cos_q'], result['rope_sin_k']

        rng = np.random.default_rng(213)
        weight = rng.integers(-7, 8, (c.vocab, c.hidden), dtype=np.int8)
        scales = rng.uniform(.001, .05, (4, c.vocab)).astype(np.float32)
        values = dict(token_ids=np.array([5, 17], np.int32), pos=np.array([0, 7], np.int32), wte=weight,
                      **Q.device_input_weights(c, {'wte_scales': scales}, quantization, 32))
        names = ('token_ids', 'pos', 'wte', 'wte_row_scales', 'rope_cos_table', 'rope_sin_table')
        specs = [(name, list(values[name].shape), 'i32' if name in names[:2] else 'i8' if name == 'wte' else 'f32',
                  'runtime' if name in names[:2] else 'weight') for name in names]
        model = Entry()
        args = [torch.from_numpy(values[name]) for name in names]
        expected = [v.numpy() for v in model(*args)]
        source = fx.module(model, specs, args)
        with tempfile.TemporaryDirectory() as work:
            manifest = DeploymentManifest.read(tensor.compile_tensor_program(source, os.environ['TSPC_OPT'],
                os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], work_dir=work, profile='ref'))
            topology = manifest.topology()
            cluster = BundleLoader(os.environ['OTS_ASM']).load(
                admit_cluster(manifest, range(topology['chips']), topology), values.__getitem__)
            try:
                actual = cluster.replicas[0].invoke({name: values[name] for name in names[:2]}).outputs
                for index, want in enumerate(expected):
                    np.testing.assert_array_equal(actual[f'output_{index}'], want)
            finally:
                cluster.close()

    def test_token_input_uses_device_lookup_and_admitted_position_tables(self):
        import torch
        from opentsp_models import qwen3_5 as Q
        from tspc.quantization import QuantizationSpec
        from qwen35_check import TINY
        c, spec = Q.Config(TINY), QuantizationSpec(group_size=16)
        model = Q.Step(c, 2, 2, 32, 2, quantization=spec, input_mode='token_ids', context_bound=32)
        kinds = {n: (sh, dt, role) for n, sh, dt, role in
                 Q.arg_specs(c, 2, 2, 32, 2, quantization=spec, input_mode='token_ids', context_bound=32)}
        self.assertNotIn('x', kinds)
        self.assertNotIn('rope_cos_q', kinds)
        self.assertEqual(kinds['token_ids'], ([2], 'i32', 'runtime'))
        self.assertEqual(kinds['wte_row_scales'], ([c.vocab, 4], 'f32', 'weight'))
        rng = np.random.default_rng(142)
        weights = rng.integers(-7, 8, (c.vocab, c.hidden), dtype=np.int8)
        scales = rng.uniform(.001, .05, (4, c.vocab)).astype(np.float32)
        tables = Q.device_input_weights(c, {'wte_scales': scales}, spec, 32)
        args = {name: torch.from_numpy(value.copy()) for name, value in tables.items()}
        args.update(wte=torch.from_numpy(weights), token_ids=torch.tensor([5, 17], dtype=torch.int32),
                    pos=torch.tensor([0, 7], dtype=torch.int32))
        original = Q.rope_rows_np
        def forbidden(*args, **kwargs):
            raise AssertionError('online model attempted host positional calculation')
        Q.rope_rows_np = forbidden
        try:
            result = model.initial_arguments(args)
        finally:
            Q.rope_rows_np = original
        expected = weights[[5, 17]].astype(np.float32)*np.repeat(scales[:, [5, 17]].T, 16, axis=1)
        np.testing.assert_array_equal(result['x'].numpy(), expected)
        cos, sin = original(c, 7, c.H)
        np.testing.assert_array_equal(result['rope_cos_q'][1].numpy(), cos)
        np.testing.assert_array_equal(result['rope_sin_q'][1].numpy(), sin)

    def test_full_tiny_hybrid_provider_exports_integer_projections(self):
        from tspc.quantization import QuantizationSpec
        self._assert_full_tiny(QuantizationSpec(group_size=16))

    def test_dynamic_tiny_hybrid_provider_exports_integer_projections(self):
        from tspc.quantization import QuantizationSpec
        self._assert_full_tiny(QuantizationSpec(version=2, group_size=16, activation='dynamic_symmetric_per_row',
                                               activation_scaling='square_rsqrt_f32'))

    def _assert_full_tiny(self, quantization):
        import torch
        from tspc import fx
        from opentsp_models import qwen3_5 as Q
        from qwen35_check import TINY
        c = Q.Config(TINY)
        specs = Q.arg_specs(c, 1, 2, 32, 2, quantization=quantization)
        kinds = {n: (sh, dt, role) for n, sh, dt, role in specs}
        self.assertEqual(kinds['wte'], ([c.vocab, c.hidden], 'i8', 'weight'))
        self.assertEqual(kinds['wte_scales'], ([4, c.vocab], 'f32', 'weight'))
        if quantization.version == 1:
            self.assertEqual(kinds['l0_wqkv_activation'], ([2], 'f32', 'weight'))
        else:
            self.assertNotIn('l0_wqkv_activation', kinds)
        self.assertEqual(kinds['l0_rec'][2], 'state')
        self.assertEqual(kinds['l3_kpool'][2], 'state')
        rng = np.random.default_rng(101)
        args = []
        for name, shape, dtype, role in specs:
            if dtype == 'i8':
                tensor = torch.from_numpy(rng.integers(-7, 8, shape, dtype=np.int8))
            elif dtype == 'i32':
                tensor = torch.zeros(shape, dtype=torch.int32)
                if name == 'lens': tensor.fill_(1)
            elif name.endswith('_activation'):
                tensor = torch.tensor([.25, 4.])
            elif name.endswith('_scales'):
                tensor = torch.full(shape, 1./64)
            elif role == 'state':
                tensor = torch.zeros(shape, dtype=torch.float16 if dtype == 'f16' else torch.float32)
            else:
                tensor = torch.from_numpy((rng.standard_normal(shape)*.025).astype(np.float32))
            args.append(tensor)
        model = Q.Step(c, 1, 2, 32, 2, quantization=quantization)
        with torch.no_grad():
            outputs = model(*args)
        self.assertEqual(list(outputs[0].shape), [1, c.vocab])
        self.assertEqual(len(outputs), 1+2*c.layers)
        self.assertTrue(all(torch.isfinite(value).all() for value in outputs))
        source = fx.module(model, specs, args)
        name = 'quantized_linear' if quantization.version == 1 else 'quantized_linear_dynamic'
        self.assertIn(f'name = "opentsp.{name}"', source)
        self.assertIn('tensor<256x64xi8>', source)


if __name__ == '__main__':
    unittest.main()
