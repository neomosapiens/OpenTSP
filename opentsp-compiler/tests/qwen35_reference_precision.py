"""Offline HF oracle for the frozen OpenTSP arithmetic and state contract.

No compiler operations or source Step implementation are used here. The scoped
patch is for a serial reference campaign only, never a serving implementation.
Original HF quality evaluation runs outside this scope.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch
from qwen35_reference_numerics import half_dot, target_arithmetic


POLICY = {
    "attention": "f16_qkv_packed_kv_feature_block_qk_f32_softmax_f16_probability_value_products_balanced_f32_tree",
    "convolution": "f32_window_products_balanced_leading_axis_sum_then_initializer_once",
    "f32_leading_sum": "adjacent_pair_balanced_f32_tree_odd_term_carried_initializer_once",
    "f32_sum": "fold_vector_chunks_lane_wise_then_ascending_superlane16_then_ascending_partials",
    "half_dot": "exact_products_exact_sum_then_rne_f32_per_vector_block_ordered_f32_block_accumulation",
    "normalization": "f32_profile_ordered_squared_sum_rsqrt_then_declared_weight_and_gate_order",
    "pointwise": "f32_source_operation_boundaries_exp_log_rsqrt_rounded_from_wide_reference",
    "projection": "checkpoint_bound_w4a8_or_explicit_f16_exception",
    "rotary": "default_partial_rope_f64_frequency_and_trigonometry_rounded_to_f32",
    "sigmoid": "source_reciprocal_form_rsqrt_denominator_squared",
    "silu": "source_division_form_x_times_rsqrt_denominator_twice",
    "softplus": "source_log_of_f32_one_plus_f32_exp",
    "state_layout": "conv_last_k_minus_one_time_channel_recurrent_transposed_kv_time_head_dim",
    "target": {
        "profile": "test/w15",
        "superlane_lanes": 16,
        "vector_lanes": 320
    },
    "version": 3
}


def delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False,
               use_qk_l2norm_in_kernel=False, **kwargs):
    """Sequential delta rule with explicit operand rounding at every product.

    Inputs use HF's [batch,time,head,feature] layout; state is [B,H,Dk,Dv].
    This also implements the chunk API: chunk size changes execution, not the
    source recurrence or its precision. The campaign uses one token per call.
    """
    if kwargs.get('cu_seqlens') is not None:
        raise ValueError('offline precision reference requires ordinary unpadded sequences')
    original_dtype = query.dtype
    query, key, value, g, beta = [x.float() for x in (query, key, value, g, beta)]
    if use_qk_l2norm_in_kernel:
        query = query*torch.rsqrt((query*query).sum(-1, keepdim=True)+1.e-6)
        key = key*torch.rsqrt((key*key).sum(-1, keepdim=True)+1.e-6)
    query = query*(query.shape[-1]**-.5)
    shape = (value.shape[0], value.shape[2], key.shape[-1], value.shape[-1])
    state = (torch.zeros(shape, dtype=torch.float32, device=value.device)
             if initial_state is None else initial_state.float().clone())
    rounded = lambda x: x.half().float()
    rows = []
    for i in range(value.shape[1]):
        state = state*g[:, i].exp()[..., None, None]
        k = rounded(key[:, i])
        memory = half_dot(k.unsqueeze(-2), rounded(state)).squeeze(-2)
        delta = (value[:, i]-memory)*beta[:, i, :, None]
        state = state+k.unsqueeze(-1)*rounded(delta).unsqueeze(-2)
        rows.append(half_dot(rounded(query[:, i]).unsqueeze(-2), rounded(state)).squeeze(-2))
    return torch.stack(rows, dim=1).to(original_dtype), state if output_final_state else None


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if dropout or module.training:
        raise ValueError('offline precision reference supports evaluation without dropout')
    if query.shape[1] != key.shape[1]*module.num_key_value_groups:
        raise ValueError('reference attention head grouping differs from the model')
    from reference_numerics import target_attention
    result, probability = target_attention(query.detach().numpy(), key.detach().numpy(),
        value.detach().numpy(), None if attention_mask is None else attention_mask.detach().numpy(),
        scaling, lanes=POLICY['target']['vector_lanes'])
    return torch.from_numpy(result).transpose(1, 2).contiguous(), torch.from_numpy(probability)


@contextmanager
def source_precision():
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf
    with target_arithmetic(), patch.object(hf, 'torch_chunk_gated_delta_rule', delta_rule), \
         patch.object(hf, 'torch_recurrent_gated_delta_rule', delta_rule), \
         patch.object(hf, 'eager_attention_forward', attention):
        yield


def snapshot_states(cache, config):
    """Copy one sequence's HF caches into the source's logical state layout."""
    states = {}
    if len(cache.layers) != config.layers:
        raise ValueError('reference cache does not cover every source layer')
    for i, kind in enumerate(config.types):
        layer = cache.layers[i]
        if kind == 'linear_attention':
            conv = layer.conv_states[0]
            rec = layer.recurrent_states[0]
            states[f'l{i}_conv'] = conv[..., -(config.K-1):].transpose(-2, -1).float().numpy().copy()
            states[f'l{i}_rec'] = rec.transpose(-2, -1).float().numpy().copy()
        elif kind == 'full_attention':
            states[f'l{i}_kpool'] = layer.keys.transpose(1, 2).half().numpy().copy()
            states[f'l{i}_vpool'] = layer.values.transpose(1, 2).half().numpy().copy()
        else:
            raise ValueError(f'unsupported reference cache kind {kind}')
    return states
