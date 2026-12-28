"""Full-logit and all-state ISS fidelity against the frozen independent oracle.

The default requires a separately admitted full-logit diagnostic deployment.
An explicit supplemental mode checks the original greedy bundle at every prefix.
Actual vLLM serving remains a separate campaign.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

def _argument_parser(bootstrap=False):
    """Create the CLI grammar shared by bootstrap and normal execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated', action='store_true', help='require the uncut generated PP16 deployment')
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--state-policy', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device-greedy-state', action='store_true', help='supplemental original-bundle token/state checks; does not replace full logits')
    return parser


from qualification_report import early_begin
early_begin(enabled=__name__ == '__main__', output_flag='--out', tier='full_qwen35_fidelity', suffix='report.json', parser_factory=lambda: _argument_parser(bootstrap=True))

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_state(actual, expected, kind, policy):
    require(kind in policy['max_abs_error_max'], 'unqualified state class')
    require(expected.dtype == (np.float32 if kind in ('conv', 'rec') else np.float16), 'wrong reference state precision')
    require(actual.shape == expected.shape and actual.dtype == expected.dtype, 'state shape/dtype mismatch')
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), 'nonfinite state values')
    left, right = actual.astype(np.float64), expected.astype(np.float64)
    error = left-right
    absolute = float(np.abs(error).max(initial=0))
    norm = float(np.linalg.norm(right.reshape(-1)))
    difference = float(np.linalg.norm(error.reshape(-1)))
    relative = difference/norm if norm else (0. if difference == 0 else float('inf'))
    require(absolute <= policy['max_abs_error_max'][kind] and relative <= policy['relative_l2_error_max'],
            f'{kind} state fidelity failed: max_abs={absolute}, relative_l2={relative}')
    return {'max_abs_error': absolute, 'relative_l2_error': relative}


def compare_logits(actual, expected, policy):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype, 'logit shape/dtype mismatch')
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), 'nonfinite logits')
    absolute = float(np.abs(actual.astype(np.float64)-expected.astype(np.float64)).max(initial=0))
    agreement = int(np.argmax(actual)) == int(np.argmax(expected))
    require(absolute <= policy['logit_max_abs_error_max'] and
            int(agreement) >= policy['greedy_agreement_min'],
            f'logit fidelity failed: max_abs={absolute}, greedy_agreement={agreement}')
    return {'max_abs_error': absolute, 'greedy_agreement': agreement}


def compare_state_set(actual, expected, layer_types, policy):
    required = {f'l{i}_{suffix}' for i, kind in enumerate(layer_types)
                for suffix in (('conv', 'rec') if kind == 'linear_attention' else ('kpool', 'vpool'))}
    require(len(layer_types) == policy['layers'] and len(required) == policy['state_tensors_per_prefix'] and
            set(actual) == set(expected) == required, 'state prefix does not cover every layer and state tensor')
    return {name: compare_state(actual[name], expected[name], name.rsplit('_', 1)[1], policy)
            for name in sorted(required)}


def compare_greedy_ids(actual, expected):
    require(isinstance(expected, np.ndarray) and expected.ndim == 1 and expected.size > 0
            and expected.dtype == np.float32 and np.isfinite(expected).all(), 'invalid reference vocabulary logits')
    require(isinstance(actual, np.ndarray) and actual.shape == (1,) and actual.dtype == np.int32,
            'missing exact device greedy ID')
    token = int(actual[0])
    require(0 <= token < expected.size and token == int(np.argmax(expected)),
            'device greedy ID differs from independent reference')
    return {'greedy_agreement': True, 'token_id': token}


def compare_untouched_states(values):
    require(bool(values), 'missing untouched state coverage')
    for name, value in values.items():
        require(value.size > 0, 'empty untouched state: '+name)
        require(not np.any(value.view(np.uint8)), 'untouched state changed: '+name)
    return {name: {'bytes': value.nbytes, 'nonzero_bytes': 0} for name, value in sorted(values.items())}


def main():
    parser = _argument_parser()
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out/'report.json'
    mode = 'greedy_id' if args.device_greedy_state else 'full_logits'
    report = {'passed': False, 'status': 'incomplete',
              'scope': ('full_qwen35_device_greedy_and_state_fidelity' if args.device_greedy_state
                        else 'full_qwen35_logits_and_state_fidelity'),
              'full_logits_checked': not args.device_greedy_state, 'output_mode': mode, 'prefixes': []}
    def publish():
        report_path.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+'\n')
    publish()
    require(__debug__, 'qualification requires assertions enabled in dependencies')
    from tspc.compilation import file_digest, python_identity
    from tspc.loader import DeploymentManifest, admit_cluster
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_metadata
    from qwen35_reference_precision import POLICY
    from opentsp_adapters.compiled_chip import CompiledChip
    from opentsp_vllm.contracts import PlanRequest
    policy_bytes, state_bytes = args.policy.read_bytes(), args.state_policy.read_bytes()
    policy, state_policy = json.loads(policy_bytes), json.loads(state_bytes)
    require(state_policy['parent_policy_sha256'] == sha256(policy_bytes).hexdigest() and
            state_policy['checkpoint_identity'] == policy['checkpoint_identity'], 'state policy target mismatch')
    quality = json.loads((args.reference/'quality.json').read_text())
    from qwen35_reference_identity import validate_reference_identity
    validate_reference_identity(quality)
    require(quality['passed'] and quality['precision_policy'] == POLICY and
            quality['scope'] == 'offline_quality_precision_reverification' and
            quality['policy_sha256'] == sha256(policy_bytes).hexdigest(), 'independent precision/quality is unqualified')
    checkpoint = QuantizedCheckpoint(args.model)
    package_metadata(args.model)
    require(checkpoint.identity == policy['checkpoint_identity'] == quality['checkpoint_identity'],
            'checkpoint differs from the frozen oracle')
    for name, digest in quality['references'].items():
        require(file_digest(args.reference/name) == digest, 'changed reference artifact: '+name)
    for name, digest in quality['state_references'].items():
        require(file_digest(args.reference/'states'/name) == digest, 'changed state reference: '+name)
    tokens = json.loads((args.reference/'tokens.json').read_text())['tokens']
    require(len(tokens) == len(policy['prompts']) == 3, 'incomplete reference prompt coverage')
    manifest_path = args.bundle/'deployment.json' if args.bundle.is_dir() else args.bundle
    manifest = DeploymentManifest.read(manifest_path)
    data = manifest.data
    require(args.generated == ('decoder_pipeline' in data), 'campaign and deployment kind disagree')
    transport = None
    if args.generated:
        from qwen35_generated import generated_trace, observed_links
        transport = generated_trace(data)
    require(data['layers'] == policy['layers'] == 24 and data['vocab_size'] == 248320 and
            manifest.topology()['chips'] == 16 and data['output_mode'] == mode and
            data['input_mode'] == 'token_ids' and data['checkpoint_identity'] == checkpoint.identity,
            'fidelity requires a complete PP16 device-input deployment matching the selected output mode')
    admit_cluster(manifest, range(16), manifest.topology())
    report.update(policy_sha256=sha256(policy_bytes).hexdigest(), state_policy_sha256=sha256(state_bytes).hexdigest(),
        checkpoint_identity=checkpoint.identity, deployment_sha256=file_digest(manifest_path),
        reference_report_sha256=file_digest(args.reference/'quality.json'), harness_sha256=file_digest(__file__),
        python_compiler=python_identity(), actual_iss_chips=16, layers=24, vocab=248320,
        serving_execution=False, whole_compiler_readiness=False,
        untouched_usable_cache_slots_checked=True)
    if args.generated:
        report['scope'] = 'qwen.generated16.native' if args.device_greedy_state else 'qwen.generated16.logits'
    publish()
    chip = CompiledChip(manifest_path, args.model, ots_asm=os.environ['OTS_ASM'])
    started = time.monotonic()
    try:
        chip.load_model(str(args.model))
        replica = chip._replica
        stage_list = replica.program.stages
        require(sorted(c for stage in stage_list for c in stage.stage['phys_chips']) == list(range(16)),
                'runtime did not allocate exactly sixteen chips')
        for stage in stage_list:
            require(stage.runtime.sys.chips == len(stage.stage['phys_chips']), 'actual stage chip count mismatch')
            stage.runtime.sys.set_activity_counting(True)
        state_locations = {name: sid for sid, name in replica.state_tensors}
        require(len(state_locations) == len(replica.state_tensors) == state_policy['state_tensors_per_prefix'],
                'runtime state coverage mismatch')
        reference_logits = np.load(args.reference/'quantized.npz', allow_pickle=False)
        def execute(known, prompt, position, phase, ref_step, expected_logits):
            before = {(stage.stage['stage_id'], i): stage.runtime.sys.activity_issued(i)
                      for stage in stage_list for i in range(stage.runtime.sys.chips)}
            result = chip.step(chip.plan_step([PlanRequest(f'fidelity-{prompt}', list(known), [1, 2], position, 1)]))
            if args.device_greedy_state:
                require(result.logits is None, 'greedy bundle unexpectedly returned host logits')
                payload = {'sampled_token_ids': result.sampled_token_ids}
            else:
                require(result.logits.shape == (1, data['vocab_size']), 'missing full vocabulary result')
                payload = {'logits': result.logits[0]}
            filename = f'{phase}-{prompt}-{ref_step}.npz'
            require(filename in quality['state_references'], 'missing exact prefix state reference')
            with np.load(args.reference/'states'/filename, allow_pickle=False) as archive:
                expected_states = {name: archive[name] for name in archive.files}
            actual_states, reserved_states = {}, {}
            for name, sid in state_locations.items():
                suffix = name.rsplit('_', 1)[1]
                if suffix in ('conv', 'rec'):
                    actual_states[name] = replica.export_state(sid, 0, name, (0, 1), verify_replicas=True)
                    reserved_states[name+'_padding'] = replica.export_state(sid, 0, name,
                        (data['state_slots'], 1), verify_replicas=True)
                else:
                    actual_states[name] = replica.export_state(sid, 0, name, (16, position+1), verify_replicas=True)[None]
                    future = 16+position+1
                    reserved_states[name+'_future_usable'] = replica.export_state(sid, 0, name,
                        (future, data['slots']-16-future), verify_replicas=True)
                    for start in (0, data['slots']-16):
                        reserved_states[name+f'_reserved_{start}'] = replica.export_state(sid, 0, name,
                            (start, 16), verify_replicas=True)
            # Retain exact bytes before checking, so a failure is independently inspectable.
            actual_path = args.out/f'actual-{phase}-{prompt}-{ref_step}.npz'
            np.savez(actual_path, **payload, **actual_states, **reserved_states)
            measured = []
            for stage in stage_list:
                for i, physical in enumerate(stage.stage['phys_chips']):
                    issued = stage.runtime.sys.activity_issued(i)-before[stage.stage['stage_id'], i]
                    cycles = stage.runtime.sys.cycles(i)
                    require(issued > 0 and cycles > 0, 'a physical chip executed no instructions')
                    measured.append({'physical_chip': physical, 'cycles': cycles, 'issued_instructions': issued})
            entry = {'prompt': prompt, 'position': position, 'phase': phase, 'reference_step': ref_step,
                     'actual_sha256': file_digest(actual_path), 'chips': measured, 'passed': False}
            if args.generated:
                entry['links'] = observed_links(stage_list, transport)
            report['prefixes'].append(entry)
            publish()
            entry['reserved_ranges'] = compare_untouched_states(reserved_states)
            if args.device_greedy_state:
                entry['device_greedy'] = compare_greedy_ids(result.sampled_token_ids, expected_logits)
            else:
                entry['logits'] = compare_logits(result.logits[0], expected_logits, policy['compiler_fidelity'])
            entry['states'] = compare_state_set(actual_states, expected_states, chip._model.spec.types, state_policy)
            entry['passed'] = True
            publish()
            print('fidelity prefix', prompt, phase, ref_step, 'position', position, 'passed', flush=True)
        for prompt, row in enumerate(tokens):
            for position in range(len(row)):
                execute(row[:position+1], prompt, position, 'teacher', position, reference_logits[f'logits_{prompt}'][position])
            known = list(row)
            for step in range(1, policy['generation']['max_tokens']):
                known.append(quality['quantized_generation'][prompt][step-1])
                execute(known, prompt, len(known)-1, 'decode', step,
                        reference_logits[f'generation_logits_{prompt}'][step])
        require(len(report['prefixes']) == sum(map(len, tokens))+len(tokens)*(policy['generation']['max_tokens']-1),
                'teacher/decode prefix coverage incomplete')
        require(args.policy.read_bytes() == policy_bytes and args.state_policy.read_bytes() == state_bytes,
                'frozen policies changed during execution')
    finally:
        chip.close()
    report.update(passed=True, status='complete', elapsed_seconds=time.monotonic()-started)
    publish()


if __name__ == '__main__':
    main()
