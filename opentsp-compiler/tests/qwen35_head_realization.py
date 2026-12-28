"""Realize the complete quantized vocabulary head; a component capacity check.

This script does not count as full-model or serving execution evidence.
"""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from tspc import fx
from tspc.tensor import compile_tensor_program
from tspc.loader import DeploymentManifest, admit_cluster
from opentsp_models.qwen3_5 import Config, Step
from tspc.quantized_checkpoint import QuantizedCheckpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--profile', default='test/w15')
    args = parser.parse_args()
    torch.set_num_threads(2)
    c, checkpoint = Config(str(args.base)), QuantizedCheckpoint(args.checkpoint)
    if checkpoint.spec.version not in (2, 3):
        raise ValueError('head realization expects the admitted dynamic A8 variant')
    exceptions = {'wte': 'f16'} if checkpoint.manifest['bindings']['wte']['kind'] == 'f16' else {}
    step = Step(c.with_layers([]), 1, 1, 16, 1, quantization=checkpoint.spec,
                precision_exceptions=exceptions, vocab_argmax=True)
    types = {'f32': torch.float32, 'f16': torch.float16, 'i8': torch.int8}
    examples = [torch.zeros(1, dtype=types[dtype]).expand(shape) for _, shape, dtype, _ in step.specs]
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work/'report.json').write_text(json.dumps({'passed': False, 'status': 'incomplete'})+'\n')
    source = fx.module(step, step.specs, examples)
    chip_budget = 2 if exceptions else 1
    (args.work/'source.mlir').write_text(source)
    started = time.monotonic()
    print('compiling full head', c.vocab, c.hidden, 'profile', args.profile, flush=True)
    path = compile_tensor_program(source, os.environ['TSPC_OPT'], os.environ['TSPC_SCHED'], os.environ['OTS_ASM'],
                                  work_dir=args.work, profile=args.profile, chip_budget=chip_budget, weight_banks=2,
                                  quantization=None if exceptions else checkpoint.spec)
    manifest = DeploymentManifest.read(path)
    topology = manifest.topology()
    if not 1 <= topology['chips'] <= chip_budget:
        raise ValueError('head realization exceeds its declared chip allocation')
    admit_cluster(manifest, range(topology['chips']), topology)
    report = {'component': 'full_vocabulary_head', 'checkpoint_identity': checkpoint.identity,
              'quantization': checkpoint.spec.to_json(), 'profile': args.profile, 'realized_chips': topology['chips'],
              'component_weight_dtype': 'f16' if exceptions else 'w4a8', 'precision_exceptions': exceptions,
              'vocab': c.vocab, 'hidden': c.hidden, 'compile_seconds': time.monotonic()-started,
              'deployment': str(path), 'compiled_and_admitted': True,
              'device_execution': False, 'full_model_execution': False, 'serving_execution': False}
    (args.work/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
