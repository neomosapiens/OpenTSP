"""Independent HF quantized oracle and quality measurement, offline only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from opentsp_models import qwen3_5 as Q
from tspc.quantized_checkpoint import QuantizedCheckpoint


class ReferenceLinear(torch.nn.Module):
    """Exact grouped integer dots using independently arranged f32 BLAS.

    Every integer group sum is below 2^24, so all products and partial sums are
    exactly representable in f32. This oracle never calls the compiler op.
    """
    def __init__(self, checkpoint, name):
        super().__init__()
        weight = checkpoint.resident(name)
        outputs, width = weight.shape
        group = checkpoint.spec.group_size
        if group*127*7 >= 2**24:
            raise ValueError('reference BLAS integer exactness bound exceeded')
        groups = (width+group-1)//group
        padded = np.zeros((outputs, groups*group), np.float32)
        padded[:, :width] = weight
        self.register_buffer('weight', torch.from_numpy(padded.reshape(outputs, groups, group).transpose(1, 0, 2).copy()))
        self.register_buffer('scales', torch.from_numpy(checkpoint.resident(name+'_scales').copy()))
        self.dynamic = checkpoint.spec.version in (2, 3)
        self.groupwise = checkpoint.spec.version == 3
        self.register_buffer('activation', torch.empty(0) if self.dynamic else
                             torch.from_numpy(checkpoint.resident(name+'_activation').copy()))
        self.width, self.group, self.groups, self.outputs = width, group, groups, outputs

    def forward(self, x):
        if self.groupwise:
            padded = torch.nn.functional.pad(x.float(), (0, self.groups*self.group-self.width))
            grouped = padded.reshape(-1, self.groups, self.group).transpose(0, 1)
            maximum = grouped.abs().amax(dim=-1, keepdim=True)
            scale = torch.clamp(maximum*float(np.float32(1/127)), min=2.**-120)
            root = torch.rsqrt(scale.double()).float()
            q = torch.clamp(torch.round(grouped*(root*root)), -127, 127)
            dots = torch.bmm(q, self.weight.transpose(1, 2))
            result = torch.zeros((grouped.shape[1], self.outputs), dtype=torch.float32, device=x.device)
            for g in range(self.groups):
                result = result+(dots[g]*self.scales[g])*scale[g]
            return result.reshape(*x.shape[:-1], self.outputs)
        if self.dynamic:
            maximum = x.float().abs().amax(dim=-1, keepdim=True)
            scale = torch.clamp(maximum*float(np.float32(1/127)), min=2.**-120)
            root = torch.rsqrt(scale.double()).float()
            reciprocal = root*root
        else:
            scale, reciprocal = self.activation[0], self.activation[1]
        quantized = torch.clamp(torch.round(x.float()*reciprocal), -127, 127)
        quantized = torch.nn.functional.pad(quantized, (0, self.groups*self.group-self.width))
        values = quantized.reshape(-1, self.groups, self.group).transpose(0, 1)
        dots = torch.bmm(values, self.weight.transpose(1, 2))
        result = torch.zeros((values.shape[1], self.outputs), dtype=torch.float32, device=x.device)
        if self.dynamic:
            scale = scale.reshape(-1, 1)
        for g in range(self.groups):
            result = result + (dots[g]*self.scales[g])*scale
        return result.reshape(*x.shape[:-1], self.outputs)


class ReferenceHalfLinear(torch.nn.Module):
    """Independent mixed-precision exception: f16 operands, f32 dot/result."""
    def __init__(self, checkpoint, name):
        super().__init__()
        weight = checkpoint.resident(name)
        if weight.dtype != np.float16:
            raise ValueError('reference floating projection requires an explicit f16 binding')
        self.register_buffer('weight', torch.from_numpy(weight.astype(np.float32)))

    def forward(self, x):
        return torch.nn.functional.linear(x.half().float(), self.weight)


def load_reference(base, checkpoint):
    full = json.loads((base/'config.json').read_text())
    tc = dict(full['text_config'], tie_word_embeddings=True, _attn_implementation='eager')
    config = Q.Config(full)
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**tc))
    # Rotary frequencies are nonpersistent buffers, absent from the checkpoint.
    model.model.rotary_emb = type(model.model.rotary_emb)(model.config)
    # Bind every nonprojection parameter explicitly. Projections are replaced by
    # independent integer-dot modules; the embedding uses the same admitted W4.
    source = base/'model.safetensors-00001-of-00001.safetensors'
    normals = {}
    with safe_open(source, framework='pt') as handle:
        for name, parameter in model.named_parameters():
            if name == 'model.embed_tokens.weight' or (parameter.ndim == 2 and 'conv1d' not in name):
                continue
            key = name.replace('model.', 'model.language_model.', 1)
            normals[name] = handle.get_tensor(key).float()
    result = model.load_state_dict(normals, strict=False, assign=True)
    if result.unexpected_keys:
        raise ValueError(f'unexpected independent reference weights: {result.unexpected_keys}')
    for layer in range(config.layers):
        for name, _, dtype in Q.layer_weights(config, layer):
            if dtype == 'f16':
                module_name = f'model.layers.{layer}.{Q.HF[name].removesuffix(".weight")}'
                key = f'l{layer}_{name}'
                implementation = ReferenceLinear if checkpoint.manifest['bindings'][key]['kind'] == 'packed_w4' else ReferenceHalfLinear
                model.set_submodule(module_name, implementation(checkpoint, key))
    implementation = ReferenceLinear if checkpoint.manifest['bindings']['wte']['kind'] == 'packed_w4' else ReferenceHalfLinear
    model.lm_head = implementation(checkpoint, 'wte')
    packed = checkpoint.resident('wte')
    if packed.dtype == np.float16:
        embedding = packed.astype(np.float32)
    else:
        scales = checkpoint.resident('wte_scales')
        embedding = np.empty(packed.shape, np.float32)
        group = checkpoint.spec.group_size
        for g, start in enumerate(range(0, packed.shape[1], group)):
            embedding[:, start:start+group] = packed[:, start:start+group].astype(np.float32)*scales[g, :, None]
    model.model.embed_tokens = torch.nn.Embedding.from_pretrained(torch.from_numpy(embedding), freeze=True)
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError('independent reference has unbound parameters')
    return model.eval(), config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--variant', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    policy = json.loads((args.variant/'policy.json').read_text())
    checkpoint = QuantizedCheckpoint(args.variant/'checkpoint')
    hf, _ = load_reference(args.base, checkpoint)
    original = np.load(args.variant/'original-heldout.npz', allow_pickle=False)
    arrays, agrees, count, nll_increase = {}, 0, 0, []
    with torch.no_grad():
        for index, tokens in enumerate(policy['tokens']['heldout']):
            past, rows = None, []
            for token in tokens:
                out = hf(torch.tensor([[token]]), past_key_values=past, use_cache=True)
                past = out.past_key_values
                rows.append(out.logits[0, -1].float().numpy().copy())
            values = np.stack(rows)
            baseline = original[f'logits_{index}']
            arrays[f'logits_{index}'] = values
            agrees += int(np.sum(values.argmax(-1) == baseline.argmax(-1)))
            count += len(tokens)
            target = torch.tensor(tokens[1:])
            quant_nll = torch.nn.functional.cross_entropy(torch.from_numpy(values[:-1]), target, reduction='none')
            base_nll = torch.nn.functional.cross_entropy(torch.from_numpy(baseline[:-1]), target, reduction='none')
            nll_increase.extend((quant_nll-base_nll).tolist())
            print('quantized heldout', index+1, 'tokens', len(tokens), flush=True)
    np.savez(args.variant/'quantized-heldout.npz', **arrays)
    criteria = policy['quality_criteria']
    quality = {'greedy_agreement': agrees/count, 'tokens': count, 'mean_next_token_nll_increase': float(np.mean(nll_increase))}
    quality['passed'] = (quality['greedy_agreement'] >= criteria['teacher_forced_greedy_agreement_min']
                         and quality['mean_next_token_nll_increase'] <= criteria['mean_next_token_nll_increase_max'])
    report = {'version': 1, 'checkpoint_identity': checkpoint.identity, 'quality': quality,
              'compiler_fidelity_measured': False, 'device_execution_measured': False}
    (args.variant/'quality.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if not quality['passed']:
        raise SystemExit('quantization quality failed the frozen criteria')


if __name__ == '__main__':
    main()
