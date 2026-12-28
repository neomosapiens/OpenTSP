"""Measure the frozen fresh quality policy with independent offline HF models.

This creates reference data only. It never qualifies compiler/device/serving
execution and does not change the selected quantization or frozen thresholds.
"""
import argparse
from contextlib import nullcontext
import gc
from hashlib import sha256
import json
from pathlib import Path

def _argument_parser(bootstrap=False):
    """Create the CLI grammar shared by bootstrap and normal execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--precision-policy', choices=('hf-f32', 'source-f16'), default=None if bootstrap else 'hf-f32')
    parser.add_argument('--numerical-policy', type=Path, help='frozen complete target numerical reference policy, required for source-f16')
    parser.add_argument('--save-states', action='store_true')
    return parser


from qualification_report import early_begin
early_begin(enabled=__name__ == '__main__', output_flag='--out', tier='offline_quality_reference', suffix='quality.json', parser_factory=lambda: _argument_parser(bootstrap=True))

import numpy as np
import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from tspc.quantized_checkpoint import QuantizedCheckpoint
from qwen35_quantized_reference import load_reference


def load_original(base):
    full = json.loads((base/'config.json').read_text())
    config = Qwen3_5TextConfig(**dict(full['text_config'], tie_word_embeddings=True, _attn_implementation='eager'))
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(config)
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    with safe_open(base/'model.safetensors-00001-of-00001.safetensors', framework='pt') as handle:
        state = {name.replace('model.language_model.', 'model.'): handle.get_tensor(name).float()
                 for name in handle.keys() if name.startswith('model.language_model.')}
    result = model.load_state_dict(state, strict=False, assign=True)
    if set(result.missing_keys)-{'lm_head.weight'} or result.unexpected_keys:
        raise ValueError(f'incomplete original model load: {result}')
    model.lm_head.weight = model.model.embed_tokens.weight
    if any(p.is_meta for p in model.parameters()):
        raise ValueError('unbound original model parameter')
    return model.eval()


def evaluate(model, token_sequences, generate, *, state_dir=None, state_config=None):
    arrays, generations = {}, []
    def save_state(cache, index, step, phase):
        if state_dir is not None:
            from qwen35_reference_precision import snapshot_states
            state_dir.mkdir(parents=True, exist_ok=True)
            np.savez(state_dir/f'{phase}-{index}-{step}.npz', **snapshot_states(cache, state_config))
    with torch.no_grad():
        for index, tokens in enumerate(token_sequences):
            past, rows = None, []
            for step, token in enumerate(tokens):
                output = model(torch.tensor([[token]]), past_key_values=past, use_cache=True)
                past = output.past_key_values
                save_state(past, index, step, 'teacher')
                row = output.logits[0, -1].float().numpy().copy()
                if not np.isfinite(row).all():
                    raise ValueError('nonfinite independent reference logits')
                rows.append(row)
            arrays[f'logits_{index}'] = np.stack(rows)
            generated, generation_rows = [], []
            for step in range(generate):
                generation_rows.append(output.logits[0, -1].float().numpy().copy())
                token = int(output.logits[0, -1].argmax())
                generated.append(token)
                if step+1 < generate:
                    output = model(torch.tensor([[token]]), past_key_values=past, use_cache=True)
                    past = output.past_key_values
                    save_state(past, index, step+1, 'decode')
            arrays[f'generation_logits_{index}'] = np.stack(generation_rows)
            generations.append(generated)
            print('reference prompt', index, 'tokens', len(tokens), 'generated', generated, flush=True)
    return arrays, generations


def main():
    parser = _argument_parser()
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out/'quality.json'
    report_path.write_text(json.dumps({'passed': False, 'status': 'incomplete'})+'\n')
    from qwen35_reference_identity import reference_identity
    identity = reference_identity()
    if args.save_states and (args.out/'states').exists():
        raise ValueError('state reference output must be a new directory; preserve earlier measurements')
    torch.set_num_threads(8)
    frozen = args.policy.read_bytes()
    policy = json.loads(frozen)
    numerical = None
    if args.precision_policy == 'source-f16':
        from qwen35_reference_precision import POLICY
        if args.numerical_policy is None:
            raise ValueError('source-f16 requires the frozen complete numerical policy')
        numerical_bytes = args.numerical_policy.read_bytes()
        numerical = json.loads(numerical_bytes)
        if (numerical['precision_policy'] != POLICY or
                numerical['parent_policy_sha256'] != sha256(frozen).hexdigest() or
                numerical['checkpoint_identity'] != policy['checkpoint_identity'] or
                numerical['quality_criteria'] != policy['quality_criteria'] or
                numerical['compiler_fidelity'] != policy['compiler_fidelity'] or
                numerical['changes_to_thresholds_checkpoint_or_program'] is not False):
            raise ValueError('complete numerical policy differs from the unchanged target and thresholds')
    source = args.base/'model.safetensors-00001-of-00001.safetensors'
    digest = sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    if digest.hexdigest() != policy['source_sha256']:
        raise ValueError('original checkpoint differs from frozen policy')
    checkpoint = QuantizedCheckpoint(args.checkpoint)
    if checkpoint.identity != policy['checkpoint_identity'] or checkpoint.spec.to_json() != policy['quantization']:
        raise ValueError('quantized checkpoint differs from frozen policy')
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(args.base/'tokenizer.json'))
    tokens = [tokenizer.encode(text, add_special_tokens=policy['tokenization']['add_special_tokens'])
              for text in policy['prompts']]
    count = policy['generation']['max_tokens']
    if any(not row or len(row)+count > policy['context'] for row in tokens):
        raise ValueError('frozen prompts do not fit the admitted context without truncation')
    (args.out/'tokens.json').write_text(json.dumps({'policy_sha256': sha256(frozen).hexdigest(), 'tokens': tokens}, indent=2)+'\n')
    print('policy', sha256(frozen).hexdigest(), 'prompt lengths', list(map(len, tokens)), flush=True)
    original = load_original(args.base)
    baseline, original_generation = evaluate(original, tokens, count)
    np.savez(args.out/'original.npz', **baseline)
    del original
    gc.collect()
    quantized, config = load_reference(args.base, checkpoint)
    from qwen35_reference_precision import POLICY, source_precision
    with source_precision() if args.precision_policy == 'source-f16' else nullcontext():
        variant, quantized_generation = evaluate(quantized, tokens, count,
            state_dir=args.out/'states' if args.save_states else None, state_config=config)
    np.savez(args.out/'quantized.npz', **variant)
    agrees, total, nll_increase = 0, 0, []
    for index, row in enumerate(tokens):
        base, quant = baseline[f'logits_{index}'], variant[f'logits_{index}']
        if base.shape != quant.shape or len(base) != len(row):
            raise ValueError('reference row coverage mismatch')
        agrees += int(np.sum(base.argmax(-1) == quant.argmax(-1)))
        total += len(row)
        targets = torch.tensor(row[1:])
        left = torch.nn.functional.cross_entropy(torch.from_numpy(base[:-1]), targets, reduction='none')
        right = torch.nn.functional.cross_entropy(torch.from_numpy(quant[:-1]), targets, reduction='none')
        nll_increase.extend((right-left).tolist())
    quality = {'teacher_forced_greedy_agreement': agrees/total, 'teacher_forced_tokens': total,
               'mean_next_token_nll_increase': float(np.mean(nll_increase))}
    criteria = policy['quality_criteria']
    passed = (quality['teacher_forced_greedy_agreement'] >= criteria['teacher_forced_greedy_agreement_min'] and
              quality['mean_next_token_nll_increase'] <= criteria['mean_next_token_nll_increase_max'])
    if args.policy.read_bytes() != frozen:
        raise ValueError('frozen policy changed during measurement')
    if numerical is not None and args.numerical_policy.read_bytes() != numerical_bytes:
        raise ValueError('frozen numerical policy changed during measurement')
    # Bind the helper and numerical HF implementations, not just this launcher.
    import importlib
    dependencies = {}
    for name in ('qwen35_quantized_reference', 'qwen35_reference_precision',
                 'qwen35_reference_numerics', 'reference_numerics', 'qwen35_reference_identity',
                 'opentsp_models.qwen3_5', 'tspc.quantized_checkpoint', 'tspc.quantization',
                 'transformers.models.qwen3_5.modeling_qwen3_5',
                 'transformers.models.qwen3_5.configuration_qwen3_5',
                 'transformers.cache_utils', 'transformers.modeling_rope_utils',
                 'transformers.masking_utils', 'transformers.activations', 'torch.nn.functional'):
        path = Path(importlib.import_module(name).__file__).resolve()
        dependencies[name] = {'path': str(path), 'sha256': sha256(path.read_bytes()).hexdigest()}
    import transformers
    if reference_identity() != identity:
        raise ValueError('independent reference identity changed during measurement')
    report = {'version': 1, 'passed': passed,
              'reference_identity': identity,
              'numerical_policy': numerical,
              'numerical_policy_sha256': sha256(numerical_bytes).hexdigest() if numerical is not None else None,
              'scope': 'offline_quality_precision_reverification' if args.precision_policy == 'source-f16' else 'fresh_offline_quantization_quality',
              'precision_policy': POLICY if args.precision_policy == 'source-f16' else 'hf_f32_except_checkpoint_projections',
              'policy_sha256': sha256(frozen).hexdigest(), 'checkpoint_identity': checkpoint.identity,
              'source_sha256': digest.hexdigest(), 'quality': quality, 'criteria': criteria,
              'source_metadata': {name: sha256((args.base/name).read_bytes()).hexdigest() for name in
                                  ('config.json', 'tokenizer.json', 'tokenizer_config.json')},
              'torch_version': torch.__version__,
              'transformers_version': transformers.__version__, 'numpy_version': np.__version__,
              'reference_dependencies': dependencies,
              'state_references': {path.name: sha256(path.read_bytes()).hexdigest()
                                   for path in sorted((args.out/'states').glob('*.npz'))} if args.save_states else {},
              'reference_code_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'original_generation': original_generation, 'quantized_generation': quantized_generation,
              'prompt_token_counts': list(map(len, tokens)), 'compiler_fidelity': False,
              'device_execution': False, 'serving_execution': False,
              'references': {name: sha256((args.out/name).read_bytes()).hexdigest() for name in
                             ('tokens.json', 'original.npz', 'quantized.npz')}}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit('fresh quality failed the frozen policy')


if __name__ == '__main__':
    main()
