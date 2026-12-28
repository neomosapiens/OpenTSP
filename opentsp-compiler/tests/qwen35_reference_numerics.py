"""Scoped target arithmetic for the independent, serial CPU HF oracle."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import numpy as np
import torch
from reference_numerics import half_matmul, profile_sum, balanced_sum

LANES = 320


def half_dot(a, b):
    return torch.from_numpy(half_matmul(a.detach().half().numpy(), b.detach().half().numpy(), LANES))


@contextmanager
def target_arithmetic():
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf
    from qwen35_quantized_reference import ReferenceHalfLinear
    originals = {name: getattr(torch, name) for name in ('exp', 'log', 'rsqrt', 'sigmoid')}
    original_sum = torch.Tensor.sum
    original_silu, original_softplus = torch.nn.functional.silu, torch.nn.functional.softplus
    def wide(name, value):
        return originals[name](value.double()).float() if value.dtype == torch.float32 else originals[name](value)
    def exp(value): return wide('exp', value)
    def rsqrt(value): return wide('rsqrt', value)
    def sigmoid(value):
        if value.dtype != torch.float32: return originals['sigmoid'](value)
        root = rsqrt(1+exp(-value))
        return root*root
    def silu(value, inplace=False):
        if value.dtype != torch.float32: return original_silu(value, inplace=inplace)
        if inplace: raise ValueError('reference scope forbids in-place SiLU')
        root = rsqrt(1+exp(-value))
        return torch.where(value.abs() < 2.**-64, value*.5, (value*root)*root)
    def softplus(value, beta=1, threshold=20):
        if value.dtype != torch.float32: return original_softplus(value, beta, threshold)
        if beta != 1: raise ValueError('source softplus requires beta=1')
        return wide('log', 1+exp(value))
    def sum_last(value, dim=None, keepdim=False, **kwargs):
        if (value.device.type != 'cpu' or value.dtype != torch.float32 or
                dim not in (-1, value.ndim-1) or kwargs.get('dtype') not in (None, torch.float32)):
            return original_sum(value, dim=dim, keepdim=keepdim, **kwargs)
        result = torch.from_numpy(np.asarray(profile_sum(value.detach().numpy(), LANES)))
        return result.unsqueeze(-1) if keepdim else result
    def rms(module, value):
        variance = sum_last(value*value, dim=-1, keepdim=True)*(1/value.shape[-1])
        return value*rsqrt(variance+module.eps)
    def gated(module, value, gate):
        x = value.float()
        variance = sum_last(x*x, dim=-1, keepdim=True)*(1/x.shape[-1])
        return (((x*rsqrt(variance+module.variance_epsilon))*module.weight)*silu(gate.float())).to(value.dtype)
    def conv_windows(value, weight, bias, activation):
        width = weight.shape[-1]
        products = value.unfold(-1, width, 1)*weight[None, :, None, :]
        result = torch.from_numpy(np.asarray(balanced_sum(products.detach().numpy(), axis=-1)))
        if bias is not None: result = result+bias[None, :, None]
        if activation is not None:
            if activation not in ('silu', 'swish'): raise ValueError('unsupported convolution activation')
            result = silu(result)
        return result
    def conv(value, weight, bias=None, activation=None, **kwargs):
        padded = torch.nn.functional.pad(value.float(), (weight.shape[-1]-1, 0))
        return conv_windows(padded, weight.float(), bias, activation).to(value.dtype)
    def conv_update(value, state, weight, bias=None, activation=None):
        combined = torch.cat([state, value], dim=-1).float()
        state.copy_(combined[..., -state.shape[-1]:])
        return conv_windows(combined, weight.float(), bias, activation)[..., -value.shape[-1]:].to(value.dtype)
    def rotary(module, value, position_ids):
        if module.rope_type != 'default' or module.attention_scaling != 1:
            raise ValueError('reference supports declared default text RoPE only')
        positions = position_ids.expand(3, -1, -1)
        if not torch.equal(positions[0], positions[1]) or not torch.equal(positions[0], positions[2]):
            raise ValueError('text reference cannot qualify image/video position axes')
        width = module.inv_freq.numel()*2
        theta = module.config.rope_parameters['rope_theta']
        frequencies = 1/(float(theta)**(np.arange(0, width, 2, dtype=np.float64)/width))
        angles = positions[0].detach().numpy()[..., None].astype(np.float64)*frequencies
        cosine, sine = [torch.from_numpy(fn(angles).astype(np.float32)) for fn in (np.cos, np.sin)]
        return torch.cat([cosine, cosine], -1).to(value.dtype), torch.cat([sine, sine], -1).to(value.dtype)
    replacements = [(torch, 'exp', exp), (torch.Tensor, 'exp', exp),
        (torch, 'rsqrt', rsqrt), (torch, 'sigmoid', sigmoid), (torch.Tensor, 'sigmoid', sigmoid),
        (torch.nn.functional, 'silu', silu), (torch.nn.functional, 'softplus', softplus),
        (torch.Tensor, 'sum', sum_last), (hf.Qwen3_5RMSNorm, '_norm', rms),
        (hf.Qwen3_5RMSNormGated, 'forward', gated),
        (hf, 'causal_conv1d_fn', conv), (hf, 'causal_conv1d_update', conv_update),
        (hf.Qwen3_5TextRotaryEmbedding, 'forward', rotary),
        (ReferenceHalfLinear, 'forward', lambda module, value: half_dot(value, module.weight.T))]
    with ExitStack() as stack:
        for target, name, replacement in replacements:
            stack.enter_context(patch.object(target, name, replacement))
        yield
