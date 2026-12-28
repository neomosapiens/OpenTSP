"""Compile and admit the complete Qwen PP16 source; execution is a separate gate."""
import argparse
import json
import os
from pathlib import Path
import time

def _argument_parser(bootstrap=False):
    """Create the CLI grammar shared by bootstrap and normal execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--profile', default=None if bootstrap else 'test/w15')
    parser.add_argument('--first-stage-only', action='store_true')
    parser.add_argument('--cost-only', action='store_true')
    return parser


from qualification_report import early_begin
early_begin(enabled=__name__ == '__main__', output_flag='--work', tier='full_qwen35_realization', suffix='report.json', parser_factory=lambda: _argument_parser(bootstrap=True))

import torch

from opentsp_models import ModelLayers
from tspc.loader import DeploymentManifest, admit_cluster
from opentsp_models.qwen3_5 import Config
from tspc.quantized_checkpoint import QuantizedCheckpoint
from tspc.staged import compile_plan_compositional


def main():
    parser = _argument_parser()
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    # Invalidate a previous result before any dependency/source/target work.
    report_path = args.work/'report.json'
    report_path.write_text(json.dumps({'passed': False, 'status': 'incomplete'})+'\n')
    torch.set_num_threads(2)
    c, checkpoint = Config(str(args.base)), QuantizedCheckpoint(args.checkpoint)
    if c.layers != 24 or c.vocab != 248320 or c.hidden != 2048 or checkpoint.spec.version not in (2, 3):
        raise ValueError('this campaign requires complete Qwen3.5-2B and the dynamic W4A8 variant')
    exceptions = {name: 'f16' for name, binding in checkpoint.manifest['bindings'].items()
                  if binding['kind'] == 'f16' and len(binding['shape']) == 2}
    provider = ModelLayers.from_spec('qwen3_5', c, quantization=checkpoint.spec, precision_exceptions=exceptions,
                                     input_mode='token_ids', context_bound=32)
    spans, first = [], 0
    for width in ([1]+[2]*11+[1] if 'wte' in exceptions else [1]+[2]*10+[1]*3):
        spans.append((first, first+width))
        first += width
    if first != c.layers:
        raise ValueError('pipeline does not cover all layers exactly once')
    spans.append((first, first))
    plan = {'version': 1, 'profile': args.profile, 'rows': 1, 'weight_banks': 2,
            'weight_dtype': 'w4a8', 'quantization': checkpoint.spec.to_json(), 'input_mode': 'token_ids',
            'checkpoint_identity': checkpoint.identity, 'capacity': {'context': 32},
            'output_mode': 'greedy_id', 'meshes': [], 'stages': []}
    allocations = ([[0, 1]]+[[i] for i in range(2, 14)]+[[14, 15]] if 'wte' in exceptions
                   else [[0, 1]]+[[i] for i in range(2, 16)])
    for i, ((first, end), allocation) in enumerate(zip(spans, allocations, strict=True)):
        plan['meshes'].append({'name': f'm{i}', 'axes': [{'name': 'tp', 'size': 1}], 'chips': allocation[:1]})
        stage = {'id': i, 'mesh': f'm{i}', 'mode': 'cutter', 'chips': allocation,
                 'first_layer': first, 'end_layer': end}
        if first == end:
            stage['template'] = 'head'
        plan['stages'].append(stage)
    if args.first_stage_only:
        if not args.cost_only:
            raise ValueError('partial probing requires --cost-only; it cannot publish a full deployment')
        plan['meshes'], plan['stages'] = plan['meshes'][:1], plan['stages'][:1]
    (args.work/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    print('realizing', len(plan['stages']), 'stages', 'profile', args.profile, flush=True)
    started = time.monotonic()
    result = compile_plan_compositional(provider, plan,
        *[os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')], rows=1, slots=64,
        state_slots=2, vocab_argmax=True, work_dir=args.work, cost_only=args.cost_only)
    actual = [stage['phys_chips'] for stage in result['stages']]
    if actual != allocations[:len(plan['stages'])]:
        raise ValueError('realization differs from the exact physical pipeline allocation')
    if not args.cost_only:
        manifest = DeploymentManifest.read(result['deployment_manifest'])
        topology = manifest.topology()
        if topology['chips'] != 16:
            raise ValueError('full deployment did not realize exactly sixteen chips')
        admit_cluster(manifest, range(16), topology)
        for template in result['templates'].values():
            if any(chip['instructions'] <= 0 or
                   sum(chip.get('stats', {}).get(op, 0) for op in ('abc', 'vxm')) <= 0
                   for chip in template['manifest']['chip']):
                raise ValueError('pipeline allocation contains a chip without numerical instructions')
    report = {'passed': True, 'scope': 'first_stage_cost' if args.first_stage_only else 'full_model_realization',
              'cost_only': args.cost_only, 'profile': args.profile, 'checkpoint_identity': checkpoint.identity,
              'quantization': checkpoint.spec.to_json(), 'actual_stage_chips': actual,
              'precision_exceptions': exceptions,
              'source_stages': len(actual), 'physical_pipeline_partitions': sum(map(len, actual)),
              'tensor_parallelism': 1, 'source_layers': c.layers,
              'realized_layer_spans': [[stage['first_layer'], stage['end_layer']] for stage in plan['stages']],
              'realized_layers': sum(stage['end_layer']-stage['first_layer'] for stage in plan['stages']),
              'compile_seconds': time.monotonic()-started,
              'deployment': result.get('deployment_manifest'), 'device_execution': False,
              'serving_execution': False, 'compiler_fidelity': False}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
