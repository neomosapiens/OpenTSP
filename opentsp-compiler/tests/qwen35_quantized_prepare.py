"""Offline, pinned full-checkpoint calibration/preparation; not an inference backend.

The corpus and quality criteria are written before measurements. The compiler
receives only the resulting generic quantized checkpoint and source graph.
"""
import argparse
from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from opentsp_models import qwen3_5 as Q
from tspc.quantization import QuantizationSpec
from tspc.quantized_checkpoint import prepare_checkpoint


CALIBRATION = (
    'A compiler translates a computation graph into instructions. The graph may branch and join.',
    'Explain why water freezes into ice when the temperature falls below its freezing point.',
    'Write a Python function that computes the sum of the squares of the integers in a list.',
    'The train leaves the station at noon and travels sixty kilometers in one hour. Its average speed is',
    'Translate into French: The library is open today, and the books are on the table.',
    'In a neural network, attention combines information from different positions in a sequence.',
)
HELDOUT = (
    'The capital of France is Paris. The capital of Japan is',
    'A triangle has three sides. A square has four sides. A pentagon has',
    'def multiply(a, b):\n    return a * b\n\nThe function multiply(6, 7) returns',
)
SOURCE_SHA256 = 'aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'
REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'


class CanonicalWeights(Mapping):
    """Lazy mapping: keep preparation independent of full-matrix residency."""
    def __init__(self, handle, config):
        self.handle, self.config = handle, config
        self.bindings = {'lnf': 'model.language_model.norm.weight',
                         'wte': 'model.language_model.embed_tokens.weight'}
        for layer in range(config.layers):
            for name, _, _ in Q.layer_weights(config, layer):
                self.bindings[f'l{layer}_{name}'] = f'model.language_model.layers.{layer}.{Q.HF[name]}'

    def __len__(self):
        return len(self.bindings)

    def __iter__(self):
        return iter(self.bindings)

    def __getitem__(self, name):
        tensor = self.handle.get_tensor(self.bindings[name]).float()
        if name.endswith('_conv_w'):
            tensor = tensor.reshape(self.config.conv_dim, self.config.K).T.contiguous()
        return tensor.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--group-size', type=int, default=320)
    parser.add_argument('--activation', choices=('static', 'dynamic', 'groupwise'), default='static')
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.base/'model.safetensors-00001-of-00001.safetensors'
    digest = sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): digest.update(block)
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError('full checkpoint digest does not match pinned source')
    full = json.loads((args.base/'config.json').read_text())
    config = Q.Config(full)
    precision = {} if args.activation == 'static' else dict(version=3 if args.activation == 'groupwise' else 2,
                                                          activation='dynamic_symmetric_per_input_group' if args.activation == 'groupwise' else 'dynamic_symmetric_per_row',
                                                          activation_scaling='square_rsqrt_f32')
    quantization = QuantizationSpec(group_size=args.group_size, **precision)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(args.base/'tokenizer.json'))
    corpus = {'calibration': [tokenizer.encode(s, add_special_tokens=False)[:32] for s in CALIBRATION],
              'heldout': [tokenizer.encode(s, add_special_tokens=False)[:32] for s in HELDOUT]}
    policy = {'version': 1, 'source_revision': REVISION, 'source_sha256': SOURCE_SHA256,
              'quantization': quantization.to_json(), 'activation_margin': 1.125 if quantization.version == 1 else None,
              'calibration_text': list(CALIBRATION), 'heldout_text': list(HELDOUT), 'tokens': corpus,
              'quality_criteria': {'teacher_forced_greedy_agreement_min': .8,
                                   'mean_next_token_nll_increase_max': .5},
              'compiler_fidelity': {'greedy_agreement_min': 1., 'logit_max_abs_error_max': .05},
              'quality_and_compiler_fidelity_are_separate': True}
    policy_path = args.out/'policy.json'
    encoded = json.dumps(policy, sort_keys=True, indent=2, allow_nan=False)+'\n'
    if policy_path.exists() and policy_path.read_text() != encoded:
        raise ValueError('refusing to change a frozen validation policy')
    policy_path.write_text(encoded)
    print('frozen policy', sha256(encoded.encode()).hexdigest(), flush=True)
    text = dict(full['text_config'])
    text['tie_word_embeddings'] = True
    text['_attn_implementation'] = 'eager'
    hf = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text)).float().eval()
    with safe_open(source, framework='pt') as handle:
        state = {key.replace('model.language_model.', 'model.'): handle.get_tensor(key).float()
                 for key in handle.keys() if key.startswith('model.language_model.')}
        result = hf.load_state_dict(state, strict=False)
        if set(result.missing_keys) - {'lm_head.weight'} or result.unexpected_keys:
            raise ValueError(f'incomplete independent model load: {result}')
        del state
        hf.lm_head.weight = hf.model.embed_tokens.weight
        maximum, hooks = {}, []
        def capture(name):
            def observe(module, inputs):
                value = inputs[0].detach().float()
                if not torch.isfinite(value).all():
                    raise ValueError(f'nonfinite calibration activation: {name}')
                maximum[name] = max(maximum.get(name, 0.), float(value.abs().max()))
            return observe
        for name, module in hf.named_modules():
            if isinstance(module, torch.nn.Linear):
                hooks.append(module.register_forward_pre_hook(capture(name)))
        with torch.no_grad():
            for index, tokens in enumerate(corpus['calibration']):
                past = None
                for token in tokens:
                    output = hf(torch.tensor([[token]]), past_key_values=past, use_cache=True)
                    past = output.past_key_values
                print('calibrated', index+1, 'tokens', len(tokens), flush=True)
        for hook in hooks: hook.remove()
        calibration = {}
        for layer in range(config.layers):
            for name, _, dtype in Q.layer_weights(config, layer):
                if dtype == 'f16':
                    module = f'model.layers.{layer}.{Q.HF[name].removesuffix(".weight")}'
                    calibration[f'l{layer}_{name}'] = max(maximum[module]*1.125/127, 1.e-12)
        calibration['wte'] = max(maximum['lm_head']*1.125/127, 1.e-12)
        calibration_path = args.out/'calibration.json'
        calibration_path.write_text(json.dumps({'maximum': maximum, 'activation_scales': calibration},
                                                sort_keys=True, indent=2, allow_nan=False)+'\n')
        original = {}
        with torch.no_grad():
            for index, tokens in enumerate(corpus['heldout']):
                past, logits = None, []
                for token in tokens:
                    output = hf(torch.tensor([[token]]), past_key_values=past, use_cache=True)
                    past = output.past_key_values
                    logits.append(output.logits[0, -1].float().numpy().copy())
                original[f'logits_{index}'] = np.stack(logits)
                print('original heldout', index+1, flush=True)
        np.savez(args.out/'original-heldout.npz', **original)
        del hf
        selection = calibration if quantization.version == 1 else {name: None for name in calibration}
        prepare_checkpoint(args.out/'checkpoint', CanonicalWeights(handle, config), selection,
                           quantization, provenance={'model': 'Qwen/Qwen3.5-2B', 'revision': REVISION,
                               'source_sha256': SOURCE_SHA256, 'policy_sha256': sha256(encoded.encode()).hexdigest(),
                               'calibration_sha256': sha256(calibration_path.read_bytes()).hexdigest()})
        print('prepared full W4 checkpoint', flush=True)


if __name__ == '__main__':
    main()
