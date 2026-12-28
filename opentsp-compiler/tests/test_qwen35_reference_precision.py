"""Independent oracle precision and state-layout tests; no compiler operations."""
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


class ReferencePrecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise AssertionError('missing required dependency: torch')

    def test_scope_half_projection_uses_declared_precision_without_retyping_other_dots(self):
        from qwen35_reference_precision import source_precision
        from qwen35_quantized_reference import ReferenceHalfLinear
        from types import SimpleNamespace
        original = torch.matmul
        a = torch.tensor([[65504., 1., -65504.]])
        b = torch.tensor([[65504.], [2**-24], [65504.]])
        module = SimpleNamespace(weight=b.T)
        baseline = original(a, b)
        with source_precision():
            self.assertIs(torch.matmul, original, 'runtime values must not choose a source dtype')
            torch.testing.assert_close(torch.matmul(a, b), baseline, rtol=0, atol=0)
            self.assertEqual(float(ReferenceHalfLinear.forward(module, a)[0, 0]), 2**-24)
        self.assertIs(torch.matmul, original)

    def test_scope_sum_is_profile_ordered_and_leaves_other_axes_unchanged(self):
        from qwen35_reference_precision import source_precision
        x = torch.zeros((2, 321), dtype=torch.float32)
        x[:, [0, 1, 320]] = torch.tensor([2**24, -2**24, 1.])
        saved = x.sum(dim=0)
        with source_precision():
            torch.testing.assert_close(x.sum(-1), torch.zeros(2), rtol=0, atol=0)
            torch.testing.assert_close(x.sum(dim=0), saved, rtol=0, atol=0)
            self.assertEqual(x.sum().ndim, 0)
            from reference_numerics import profile_sum
            values = np.random.default_rng(719).normal(size=(3, 2048)).astype(np.float32)
            np.testing.assert_array_equal(torch.from_numpy(values).sum(-1).numpy(), profile_sum(values))

    def test_scope_pointwise_forms_and_exception_cleanup(self):
        from qwen35_reference_precision import source_precision
        original = (torch.exp, torch.rsqrt, torch.nn.functional.silu, torch.Tensor.sum)
        x = torch.tensor([-8.125, -.3125, .03125, 2.75])
        denominator = 1+torch.exp(-x.double()).float()
        root = torch.rsqrt(denominator.double()).float()
        with self.assertRaisesRegex(RuntimeError, 'cleanup-control'):
            with source_precision():
                torch.testing.assert_close(torch.nn.functional.silu(x), (x*root)*root, rtol=0, atol=0)
                torch.testing.assert_close(x.sigmoid(), root*root, rtol=0, atol=0)
                raise RuntimeError('cleanup-control')
        self.assertEqual((torch.exp, torch.rsqrt, torch.nn.functional.silu, torch.Tensor.sum), original)

    def test_delta_rule_rounds_operands_and_preserves_state_without_aliasing(self):
        from qwen35_reference_precision import delta_rule
        rng = np.random.default_rng(2308)
        q, k = [rng.normal(size=(1, 3, 2, 4)).astype(np.float32)*.3 for _ in range(2)]
        v = rng.normal(size=(1, 3, 2, 5)).astype(np.float32)*.2
        g = np.full((1, 3, 2), -.125, np.float32)
        beta = np.full_like(g, .75)
        state = rng.normal(size=(1, 2, 4, 5)).astype(np.float32)*.1
        saved = state.copy()
        expected_state, rows = state.copy(), []
        half = lambda value: value.astype(np.float16).astype(np.float32)
        for i in range(3):
            expected_state *= np.exp(g[:, i])[..., None, None]
            memory = (half(expected_state)*half(k[:, i])[..., None]).sum(-2, dtype=np.float32)
            delta = (v[:, i]-memory)*beta[:, i, :, None]
            expected_state += half(k[:, i])[..., None]*half(delta)[..., None, :]
            rows.append((half(expected_state)*half(q[:, i]*np.float32(.5))[..., None]).sum(-2, dtype=np.float32))
        arguments = [torch.from_numpy(x) for x in (q, k, v, g, beta)]
        initial = torch.from_numpy(state)
        result, final = delta_rule(*arguments, initial_state=initial, output_final_state=True)
        np.testing.assert_allclose(result.numpy(), np.stack(rows, axis=1), rtol=2.e-6, atol=1.e-7)
        np.testing.assert_allclose(final.numpy(), expected_state, rtol=2.e-6, atol=1.e-7)
        np.testing.assert_array_equal(state, saved)
        first, carry = delta_rule(*[x[:, :1] for x in arguments], initial_state=initial, output_final_state=True)
        rest, end = delta_rule(*[x[:, 1:] for x in arguments], initial_state=carry, output_final_state=True)
        torch.testing.assert_close(torch.cat([first, rest], dim=1), result, rtol=0, atol=0)
        torch.testing.assert_close(end, final, rtol=0, atol=0)
        self.assertIsNone(delta_rule(*arguments, output_final_state=False)[1])

    def test_attention_rounds_keys_values_and_splits_queries_and_probabilities(self):
        from qwen35_reference_precision import attention
        from types import SimpleNamespace
        rng = np.random.default_rng(132)
        q = torch.tensor(rng.normal(size=(1, 4, 2, 8)), dtype=torch.float32)
        k, v = [torch.tensor(rng.normal(size=(1, 2, 3, 8)), dtype=torch.float32) for _ in range(2)]
        mask = torch.tensor([[[[0., 0., -float('inf')], [0., 0., 0.]]]])
        module = SimpleNamespace(num_key_value_groups=2, training=False)
        result, probability = attention(module, q, k, v, mask, scaling=8**-.5)
        kh = k.half().float().repeat_interleave(2, dim=1)
        vh = v.half().float().repeat_interleave(2, dim=1)
        # the query enters as two f16 parts: hi = f16(q), lo = f16((q - hi) * 2^11); one block, so hi.k + (lo.k) * 2^-11
        q_high = q.half()
        q_low = ((q-q_high.float())*2048).half()
        def dot(a):
            return (a.double() @ kh.double().transpose(-2, -1)).float()
        qk = dot(q_high)+dot(q_low)*np.float32(1/2048)
        expected_probability = (qk*8**-.5+mask).softmax(-1)
        # An independent scalar evaluation binds the source reciprocal law;
        # PyTorch's fused softmax remains an accuracy comparison, not a bit oracle.
        scores = (qk*8**-.5+mask).numpy()
        expected_p = np.empty_like(scores)
        for index in np.ndindex(scores.shape[:-1]):
            row = scores[index]
            e = np.exp((row-row.max()).astype(np.float64)).astype(np.float32)
            denominator = np.float32(0)
            for value in e: denominator = np.float32(denominator+value)
            root = np.float32(1/np.sqrt(float(np.float32(denominator*denominator))))
            expected_p[index] = e*root
        np.testing.assert_array_equal(probability.numpy(), expected_p)
        torch.testing.assert_close(probability, expected_probability, rtol=3.e-7, atol=1.e-7)
        p_high = expected_p.astype(np.float16).astype(np.float32)
        p = np.float32(p_high+np.float32(((expected_p-p_high)*np.float32(2048)).astype(np.float16).astype(np.float32)/np.float32(2048)))
        vv = vh.numpy()
        first = np.float32(p[..., 0, None]*vv[:, :, None, 0, :]+p[..., 1, None]*vv[:, :, None, 1, :])
        expected = torch.from_numpy(np.float32(first+p[..., 2, None]*vv[:, :, None, 2, :])).transpose(1, 2).contiguous()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        # the fixture separates the two-part probabilities from f16 ones
        p16 = expected_p.astype(np.float16).astype(np.float32)
        first16 = np.float32(p16[..., 0, None]*vv[:, :, None, 0, :]+p16[..., 1, None]*vv[:, :, None, 1, :])
        rounded = torch.from_numpy(np.float32(first16+p16[..., 2, None]*vv[:, :, None, 2, :])).transpose(1, 2)
        self.assertGreater(float((result-rounded).abs().max()), 1.e-6)

    def test_attention_uses_packed_kv_blocks_and_balanced_value_products(self):
        from qwen35_reference_precision import attention
        from types import SimpleNamespace
        module = SimpleNamespace(num_key_value_groups=1, training=False)
        q = torch.zeros((1, 2, 1, 256))
        k, v = [torch.zeros((1, 2, 3, 256)) for _ in range(2)]
        q[0, 1, 0, [0, 1, 64]] = torch.tensor([65504., 1., -65504.])
        k[0, 1, 0, [0, 1, 64]] = torch.tensor([65504., 1., 65504.])
        v[0, 1, 0] = 1
        result, _ = attention(module, q, k, v, None, scaling=1/16)
        third = np.float32(1/3)
        third_high = np.float32(np.float16(third))
        third = np.float32(third_high+np.float32(np.float16((third-third_high)*np.float32(2048)))/np.float32(2048))
        expected = torch.zeros((1, 1, 2, 256)); expected[:, :, 1] = float(third)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        q.zero_(); k.zero_(); v[:, :, 0] = 65504; v[:, :, 1] = 1; v[:, :, 2] = -65504
        result, _ = attention(module, q, k, v, None, scaling=1/16)
        p = third
        target = np.float32(np.float32(np.float32(p*65504)+p)+np.float32(p*-65504))
        self.assertNotEqual(float(target), float(p), 'fixture must distinguish an exact full dot')
        torch.testing.assert_close(result, torch.full_like(result, float(target)), rtol=0, atol=0)

    def test_convolution_window_order_and_cached_history(self):
        import transformers.models.qwen3_5.modeling_qwen3_5 as hf
        from qwen35_reference_precision import source_precision
        x = torch.tensor([[[2**24, -2**24, 1., 2., 3.]]])
        weight = torch.ones((1, 3))
        expected = np.array([[[2**24, 0, 1., -2**24+3, 6.]]], np.float32)
        originals = (hf.causal_conv1d_fn, hf.causal_conv1d_update)
        with source_precision():
            result = hf.causal_conv1d_fn(x, weight)
            np.testing.assert_array_equal(result.numpy(), expected)
            state = torch.zeros((1, 1, 3))
            rows = [hf.causal_conv1d_update(x[..., i:i+1], state, weight) for i in range(5)]
            torch.testing.assert_close(torch.cat(rows, -1), result, rtol=0, atol=0)
            torch.testing.assert_close(state, x[..., -3:], rtol=0, atol=0)
        self.assertEqual((hf.causal_conv1d_fn, hf.causal_conv1d_update), originals)

    def test_four_tap_convolution_uses_balanced_source_reduction_at_third_token(self):
        import transformers.models.qwen3_5.modeling_qwen3_5 as hf
        from qwen35_reference_precision import source_precision
        x = torch.tensor([[[2**24, 1., -2**24]]])
        weight = torch.ones((1, 4))
        with source_precision():
            expected = torch.tensor([[[2**24, 2**24, 1.]]])
            torch.testing.assert_close(hf.causal_conv1d_fn(x, weight), expected, rtol=0, atol=0)
            state = torch.zeros((1, 1, 4))
            rows = [hf.causal_conv1d_update(x[..., i:i+1], state, weight) for i in range(3)]
            torch.testing.assert_close(torch.cat(rows, -1), expected, rtol=0, atol=0)

    def test_text_rotary_constants_and_multimodal_refusal(self):
        import math
        from types import SimpleNamespace as NS
        import transformers.models.qwen3_5.modeling_qwen3_5 as hf
        from qwen35_reference_precision import source_precision
        module = NS(rope_type='default', attention_scaling=1, inv_freq=torch.ones(2),
                    config=NS(rope_parameters={'rope_theta': 10000}))
        original = hf.Qwen3_5TextRotaryEmbedding.forward
        with source_precision():
            cosine, sine = hf.Qwen3_5TextRotaryEmbedding.forward(module, torch.zeros(1), torch.tensor([[3]]))
            np.testing.assert_array_equal(cosine.numpy(), np.array([[[math.cos(3), math.cos(.03)]*2]], np.float32))
            np.testing.assert_array_equal(sine.numpy(), np.array([[[math.sin(3), math.sin(.03)]*2]], np.float32))
            with self.assertRaisesRegex(ValueError, 'image/video'):
                hf.Qwen3_5TextRotaryEmbedding.forward(module, torch.zeros(1), torch.tensor([[[0]], [[1]], [[2]]]))
        self.assertIs(hf.Qwen3_5TextRotaryEmbedding.forward, original)

    def test_precision_scope_restores_hf_functions_after_exception(self):
        import transformers.models.qwen3_5.modeling_qwen3_5 as hf
        from qwen35_reference_precision import source_precision, delta_rule, attention
        original = (hf.torch_chunk_gated_delta_rule, hf.torch_recurrent_gated_delta_rule, hf.eager_attention_forward)
        with self.assertRaisesRegex(RuntimeError, 'control'):
            with source_precision():
                self.assertIs(hf.torch_chunk_gated_delta_rule, delta_rule)
                self.assertIs(hf.torch_recurrent_gated_delta_rule, delta_rule)
                self.assertIs(hf.eager_attention_forward, attention)
                raise RuntimeError('control')
        self.assertEqual((hf.torch_chunk_gated_delta_rule, hf.torch_recurrent_gated_delta_rule, hf.eager_attention_forward), original)

    def test_cache_mapping_keeps_only_required_conv_history_and_transposes_recurrence(self):
        from types import SimpleNamespace as NS
        from qwen35_reference_precision import snapshot_states
        conv = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
        rec = torch.arange(48, dtype=torch.float32).reshape(1, 2, 3, 8)
        key = torch.arange(20, dtype=torch.float32).reshape(1, 1, 4, 5)/7
        cache = NS(layers=[NS(conv_states=[conv], recurrent_states=[rec]), NS(keys=key, values=-key)])
        config = NS(layers=2, types=['linear_attention', 'full_attention'], K=4)
        states = snapshot_states(cache, config)
        np.testing.assert_array_equal(states['l0_conv'], conv[..., 1:].transpose(-2, -1).numpy())
        np.testing.assert_array_equal(states['l0_rec'], rec.transpose(-2, -1).numpy())
        np.testing.assert_array_equal(states['l1_kpool'], key.transpose(1, 2).half().numpy())
        np.testing.assert_array_equal(states['l1_vpool'], -states['l1_kpool'])
        conv.zero_(); rec.zero_(); key.zero_()
        self.assertNotEqual(float(states['l0_rec'].sum()), 0.)
        self.assertNotEqual(float(states['l1_kpool'].sum()), 0.)

    def test_actual_hf_prefill_and_cached_decode_produce_all_state_classes(self):
        from types import SimpleNamespace as NS
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        from qwen35_reference_precision import snapshot_states, source_precision
        from qwen35_check import TINY
        cfg = Qwen3_5TextConfig(**dict(TINY, num_hidden_layers=2,
            layer_types=['linear_attention', 'full_attention'], _attn_implementation='eager'))
        model = Qwen3_5ForCausalLM(cfg).float().eval()
        config = NS(layers=2, types=cfg.layer_types, K=cfg.linear_conv_kernel_dim)
        with source_precision(), torch.no_grad():
            first = model(torch.tensor([[5]]), use_cache=True)
            before = snapshot_states(first.past_key_values, config)
            second = model(torch.tensor([[6]]), past_key_values=first.past_key_values, use_cache=True)
            after = snapshot_states(second.past_key_values, config)
        self.assertEqual(set(after), {'l0_conv', 'l0_rec', 'l1_kpool', 'l1_vpool'})
        self.assertEqual(after['l0_conv'].shape, (1, 3, 128))
        self.assertEqual(after['l0_rec'].shape, (1, 4, 16, 16))
        self.assertEqual(after['l1_kpool'].shape, (1, 2, 1, 32))
        np.testing.assert_array_equal(before['l1_kpool'], after['l1_kpool'][:, :1])
        self.assertGreater(float(np.max(np.abs(after['l0_rec']-before['l0_rec']))), 0.)


if __name__ == '__main__': unittest.main()
