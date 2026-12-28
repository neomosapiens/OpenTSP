"""Actual vLLM validation of the full Qwen3.5-2B W4A8 PP16 bundle.

The independent precision-matched reference must already pass the frozen
quality policy. This campaign validates greedy serving and hardware placement;
complete logits/state fidelity is a separate mandatory campaign.
"""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_outputs(outputs, tokens, expected):
    require(len(outputs) == len(tokens) == len(expected) > 0, 'engine output coverage mismatch')
    for output, prompt, generated in zip(outputs, tokens, expected, strict=True):
        require(output.finished and list(output.prompt_token_ids) == prompt,
                'engine did not finish the exact CPU-tokenized prompt')
        require(len(output.outputs) == 1, 'engine returned an unexpected candidate count')
        result = output.outputs[0]
        require(list(result.token_ids) == generated, 'actual engine differs from independent quantized reference')
        require(result.finish_reason == 'length', 'engine did not finish at the requested generation length')


def validate_request_bindings(bindings, outputs):
    """Bind chip-side internal IDs to outputs using observed upstream identity."""
    require(len(bindings) == len(outputs) >= 4, 'request identity coverage mismatch')
    public = {}
    for output in outputs:
        identity = output.request_id
        require(isinstance(identity, str) and identity and identity not in public,
                'invalid or duplicate public request identity')
        public[identity] = output
    lengths, external_ids = {}, set()
    for binding in bindings:
        require(isinstance(binding, dict) and
                {'external_id', 'internal_id', 'prompt_token_ids'} <= binding.keys(),
                'incomplete upstream request binding')
        external, internal = binding['external_id'], binding['internal_id']
        require(isinstance(external, str) and external in public and external not in external_ids and
                isinstance(internal, str) and internal and internal not in lengths,
                'unknown or duplicate upstream request identity')
        output = public[external]
        require(binding['prompt_token_ids'] == list(output.prompt_token_ids) and len(output.outputs) == 1,
                'upstream request prompt/output binding mismatch')
        external_ids.add(external)
        lengths[internal] = len(output.prompt_token_ids)+len(output.outputs[0].token_ids)-1
    require(external_ids == set(public), 'public request identity coverage mismatch')
    return lengths


@contextmanager
def observe_request_bindings(bindings, publish=lambda: None):
    """Observe the real processor after it assigns IDs, forwarding it unchanged."""
    from vllm.v1.engine.input_processor import InputProcessor
    original = InputProcessor.assign_request_id
    def observed(request):
        result = original(request)
        bindings.append({'external_id': request.external_req_id, 'internal_id': request.request_id,
                         'prompt_token_ids': list(request.prompt_token_ids)})
        publish()
        return result
    with patch.object(InputProcessor, 'assign_request_id', staticmethod(observed)):
        yield


def validate_steps(steps, request_lengths, *, transport=None):
    """Validate the frozen sequential, three-token PP16 qualification policy."""
    require(len(request_lengths) == 4 and len(steps) == sum(request_lengths.values()),
            'incomplete four-request execution')
    order = list(dict.fromkeys(s['request'] for s in steps))
    require(set(order) == set(request_lengths), 'unknown or missing request')
    cursor = 0
    mapping = [0, *range(14), 13] if transport is None else list(range(16))
    for request in order:
        length = request_lengths[request]
        require(type(length) is int and 3 <= length <= 32, 'invalid request length')
        pages = []
        for pos, step in enumerate(steps[cursor:cursor+length]):
            require(step['request'] == request and type(step['position']) is int and step['position'] == pos,
                    'interleaved or out-of-order request')
            require(step['emits_token'] is (pos >= length-3), 'emission outside the generation window')
            table = step['block_table']
            require(isinstance(table, list) and len(table) == pos//16+1 and
                    all(type(p) is int and 1 <= p <= 2 for p in table) and
                    len(set(table)) == len(table) and table[:len(pages)] == pages, 'invalid KV page history')
            pages = table
            maxima = {}
            chips = step['chips']
            require(len(chips) == 16 and all(type(c[k]) is int for c in chips for k in
                    ('physical_chip', 'stage', 'cycles', 'issued_instructions')), 'invalid ISS counters')
            for index, chip in enumerate(sorted(chips, key=lambda c: c['physical_chip'])):
                stage = mapping[index]
                require(index == chip['physical_chip'] and chip['stage'] == stage and
                        chip['cycles'] > 0 and chip['issued_instructions'] > 0, 'incorrect PP16 stage or idle chip')
                maxima[stage] = max(maxima.get(stage, 0), chip['cycles'])
            if transport is not None:
                require(step.get('links') == transport, 'missing generated link observations')
            cycles = sum(maxima.values()) if transport is None else max(maxima.values())
            require(type(step['cycles']) is int and step['cycles'] == cycles,
                    'step time disagrees with stage maxima')
        cursor += length
    require(max(request_lengths.values()) > 16, 'campaign never crossed a page')


def validate_execution(steps, bindings, outputs, *, transport=None):
    validate_steps(steps, validate_request_bindings(bindings, outputs), transport=transport)
    public = {o.request_id: o for o in outputs}
    sources = {b['internal_id']: public[b['external_id']] for b in bindings}
    for step in steps:
        request = sources[step['request']]
        prompt = list(request.prompt_token_ids)
        tokens = prompt + list(request.outputs[0].token_ids)
        i = step['position']
        require(len(tokens) == len(prompt)+3 and type(step['consumed']) is int and
                step['consumed'] == tokens[i], 'device input disagrees with public token stream')
        require(isinstance(step['sampled'], list) and all(type(v) is int for v in step['sampled']) and
                step['sampled'] == ([tokens[i+1]] if step['emits_token'] else []),
                'device greedy result disagrees with public output')


@contextmanager
def guard_host_dispatch(calls):
    """Detect infix matrix products and native ndarray methods in the synchronous step."""
    import dis
    import sys
    import numpy as np
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def products(code):
        return {i.offset for i in dis.get_instructions(code)
                if i.opname in ('BINARY_MATRIX_MULTIPLY', 'INPLACE_MATRIX_MULTIPLY') or
                (i.opname == 'BINARY_OP' and i.argrepr in ('@', '@='))}

    def reject(name):
        calls.append(name)
        raise AssertionError('online host model operation '+name)

    def trace(frame, event, arg):
        if event == 'call':
            if not products(frame.f_code):
                return None
            frame.f_trace_lines = True
            frame.f_trace_opcodes = True
        elif event == 'line' and any(i.offset in products(frame.f_code) and
                                    i.positions.lineno == frame.f_lineno
                                    for i in dis.get_instructions(frame.f_code)):
            reject('@')
        elif event == 'opcode' and frame.f_lasti in products(frame.f_code):
            reject('@')
        return trace

    def profile(frame, event, func):
        if event == 'c_call' and getattr(func, '__name__', '') in ('dot', 'argmax', '__matmul__') and isinstance(
                getattr(func, '__self__', None), np.ndarray):
            reject(func.__name__)

    prior = sys.gettrace(), sys.getprofile()
    try:
        sys.settrace(trace)
        sys.setprofile(profile)
        yield
    finally:
        sys.setprofile(prior[1])
        sys.settrace(prior[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated', action='store_true', help='require the uncut generated PP16 deployment')
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'passed': False, 'status': 'incomplete'})+'\n')
    require(__debug__, 'qualification requires Python assertions enabled in dependencies')
    os.environ['OPENTSP_VLLM'] = '1'
    # Qualify the declared platform without unrelated installed application plugins.
    os.environ['VLLM_PLUGINS'] = 'opentsp'
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '0'
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    require(version('vllm') == '0.32.0', 'this campaign requires qualified actual vLLM 0.32.0')
    # Keep actual-engine SDK controls mandatory without making the compiler's
    # installed core qualification depend on an optional serving engine.
    from vllm_compiled_output_check import CompiledOutputContract
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CompiledOutputContract)
    require(suite.countTestCases() == 5, 'SDK contract control inventory changed without qualification')
    sdk_result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(sdk_result.wasSuccessful() and not sdk_result.skipped and sdk_result.testsRun == 5,
            'required actual-SDK contract controls did not pass')
    from tspc.compilation import file_digest, python_identity
    from tspc.loader import DeploymentManifest, admit_cluster
    from tspc.quantized_checkpoint import QuantizedCheckpoint, package_metadata
    from qwen35_reference_precision import POLICY
    policy_bytes = args.policy.read_bytes()
    policy = json.loads(policy_bytes)
    quality = json.loads((args.reference/'quality.json').read_text())
    from qwen35_reference_identity import validate_reference_identity
    validate_reference_identity(quality)
    require(quality['passed'] and quality['scope'] == 'offline_quality_precision_reverification'
            and quality['precision_policy'] == POLICY, 'independent reference precision/quality is unqualified')
    require(quality['policy_sha256'] == sha256(policy_bytes).hexdigest(), 'reference policy changed')
    checkpoint = QuantizedCheckpoint(args.model)
    package_metadata(args.model)
    require(checkpoint.identity == policy['checkpoint_identity'] == quality['checkpoint_identity'],
            'serving checkpoint differs from independent reference')
    for name, digest in quality['references'].items():
        require(file_digest(args.reference/name) == digest, f'reference artifact changed: {name}')
    tokens = json.loads((args.reference/'tokens.json').read_text())['tokens']
    expected = quality['quantized_generation']
    require(len(tokens) == len(expected) == len(policy['prompts']) == 3,
            'complete frozen three-prompt policy is required')
    deployment_path = args.bundle/'deployment.json' if args.bundle.is_dir() else args.bundle
    manifest = DeploymentManifest.read(deployment_path)
    data = manifest.data
    require(args.generated == ('decoder_pipeline' in data), 'campaign and deployment kind disagree')
    transport = None
    if args.generated:
        from qwen35_generated import generated_trace, observed_links
        from qwen35_device_io import DeviceIO, verify_io
        transport = generated_trace(data)
    require(data['layers'] == 24 and data['vocab_size'] == 248320 and manifest.topology()['chips'] == 16
            and data['checkpoint_identity'] == checkpoint.identity and data['input_mode'] == 'token_ids'
            and data['output_mode'] == 'greedy_id', 'bundle is not the complete device-input PP16 Qwen case')
    admit_cluster(manifest, range(16), manifest.topology())
    from opentsp_adapters.compiled_chip import CompiledChip, engine_kwargs, serialized_tokenizer
    from vllm import LLM, SamplingParams
    steps, loaded_chips, request_bindings, observed_outputs = [], [], [], []
    from tspc.loader import _write_json_atomic
    inflight = {}
    def publish_progress():
        _write_json_atomic(args.out, {
            'version': 1, 'passed': False, 'status': 'incomplete',
            'scope': 'actual_vllm_full_qwen35_w4a8_pp16_greedy_serving',
            'checkpoint_identity': checkpoint.identity,
            'deployment_sha256': file_digest(deployment_path),
            'harness_sha256': file_digest(__file__), 'plugin_allowlist': ['opentsp'],
            'loaded_allocations': loaded_chips, 'steps': steps, 'inflight': inflight,
            'request_bindings': request_bindings, 'observed_outputs': observed_outputs})
    publish_progress()
    original_load, original_step = CompiledChip.load_model, CompiledChip.step
    def observed_load(chip, *a, **kw):
        result = original_load(chip, *a, **kw)
        physical = []
        for stage in chip._replica.program.stages:
            ids = stage.stage['phys_chips']
            require(stage.runtime.sys.chips == len(ids), 'actual ISS allocation differs from compiled stage')
            stage.runtime.sys.set_activity_counting(True)
            if args.generated:
                stage.runtime.sys = DeviceIO(stage.runtime)
            physical.extend(ids)
        require(sorted(physical) == list(range(16)), 'loaded runtime does not contain exactly sixteen ISS chips')
        loaded_chips.append(physical)
        publish_progress()
        return result
    def observed_step(chip, plan):
        stages = chip._replica.program.stages
        before = {(stage.stage['stage_id'], i): stage.runtime.sys.activity_issued(i)
                  for stage in stages for i in range(stage.runtime.sys.chips)}
        inflight.update(request=plan.lanes[0].req_id, position=plan.lanes[0].position)
        publish_progress()
        start = time.monotonic()
        if args.generated:
            stages[0].runtime.sys.begin(plan.lanes[0].position)
        with guard_host_dispatch(forbidden_calls):
            result = original_step(chip, plan)
        elapsed = time.monotonic()-start
        chips = []
        for stage in stages:
            for i, physical in enumerate(stage.stage['phys_chips']):
                chips.append({'physical_chip': physical, 'stage': physical if args.generated else stage.stage['stage_id'],
                    'cycles': stage.runtime.sys.cycles(i),
                    'issued_instructions': stage.runtime.sys.activity_issued(i)-before[stage.stage['stage_id'], i]})
        lane = plan.lanes[0]
        steps.append({'request': lane.req_id, 'position': lane.position, 'block_table': list(lane.block_table),
                      'consumed': lane.token, 'sampled': result.sampled_token_ids.tolist(),
                      'step_seconds': elapsed, 'elapsed_since_generate': time.monotonic()-generation_start,
                      'emits_token': bool(lane.logits), 'chips': chips, 'cycles': result.cycles})
        if args.generated:
            steps[-1]['links'] = observed_links(stages, transport)
            steps[-1]['host_io'] = stages[0].runtime.sys.finish()
        inflight.clear()
        publish_progress()
        print('actual engine step', len(steps), 'position', lane.position, 'cycles', result.cycles, flush=True)
        return result
    started = time.monotonic()
    with patch.object(CompiledChip, 'load_model', observed_load), patch.object(CompiledChip, 'step', observed_step), \
            observe_request_bindings(request_bindings, publish_progress), serialized_tokenizer(args.model) as directory:
        llm = LLM(model=str(args.model), tokenizer=str(directory), **engine_kwargs(args.bundle, args.model))
        try:
            from tokenizers import Tokenizer
            source = Tokenizer.from_file(str(args.model/'tokenizer.json'))
            tokenizer = llm.get_tokenizer()
            texts = [*policy['prompts'], '中文 العربية में', 'café café', '🧑‍💻', '1.2e-3', '    x = 1']
            checked = []
            for text in texts:
                ids = source.encode(text, add_special_tokens=False).ids
                require(list(tokenizer.encode(text, add_special_tokens=False)) == ids,
                        'vLLM tokenizer changed the serialized checkpoint pipeline')
                checked.append(ids)
            require(checked[:3] == tokens, 'CPU tokenizer differs from the frozen prompts')
            tokenizer_data = dict(serialized_sha256=file_digest(directory/'tokenizer.json'),
                                  configuration_sha256=file_digest(directory/'tokenizer_config.json'),
                                  checked_texts=texts, checked_ids=checked)
            forbidden_calls = []
            def forbidden(*a, **kw):
                forbidden_calls.append(True)
                raise AssertionError('online host model numerical operation')
            guards = {
                'numpy': ('argmax', 'matmul', 'dot', 'einsum'),
                'torch': ('matmul', 'mm', 'bmm', 'softmax', 'Tensor.__matmul__', 'Tensor.matmul', 'Tensor.argmax'),
                'torch.nn.functional': ('linear', 'embedding', 'softmax'),
                'opentsp_models.qwen3_5': ('rope_rows_np', 'device_input_weights'),
                'onnx.reference': ('ReferenceEvaluator.run',),
            }
            with ExitStack() as scope:
                for module, names in guards.items():
                    root = importlib.import_module(module)
                    for name in names:
                        owner, _, attribute = name.rpartition('.')
                        target = getattr(root, owner) if owner else root
                        scope.enter_context(patch.object(target, attribute, forbidden))
                prompts = [*policy['prompts'], policy['prompts'][0]]
                generation_start = time.monotonic()
                outputs = llm.generate(prompts, SamplingParams(temperature=0,
                    max_tokens=policy['generation']['max_tokens'], ignore_eos=True), use_tqdm=False)
            observed_outputs.extend({'request_id': output.request_id, 'finished': output.finished,
                'prompt_token_ids': list(output.prompt_token_ids),
                'candidates': [{'token_ids': list(result.token_ids), 'finish_reason': result.finish_reason}
                               for result in output.outputs]} for output in outputs)
            publish_progress()
            require(not forbidden_calls, 'actual engine performed host model numerics')
            validate_outputs(outputs, [*tokens, tokens[0]], [*expected, expected[0]])
            validate_execution(steps, request_bindings, outputs, transport=transport)
            if args.generated:
                verify_io(steps)
        finally:
            llm.llm_engine.engine_core.shutdown()
    require(args.policy.read_bytes() == policy_bytes, 'frozen policy changed during execution')
    require(os.environ.get('VLLM_PLUGINS') == 'opentsp', 'qualification plugin allowlist changed')
    modules = ('opentsp_adapters.compiled_chip', 'opentsp_adapters._serving_models',
               'opentsp_vllm', 'opentsp_vllm.worker', 'opentsp_vllm.model_runner', 'opentsp_vllm.contracts',
               'opentsp_vllm.compiled_output', 'vllm.v1.engine.input_processor', 'vllm.sampling_params',
               'vllm.v1.engine.core', 'vllm.v1.core.sched.scheduler')
    if args.generated:
        modules += ('qwen35_device_io', 'qwen35_generated', 'tspc.decoder', 'tspc.runtime')
    sources = {name: {'path': importlib.import_module(name).__file__,
                     'sha256': file_digest(importlib.import_module(name).__file__)} for name in modules}
    report = {'version': 1, 'passed': True, 'scope': ('qwen.generated16.public' if args.generated
              else 'actual_vllm_full_qwen35_w4a8_pp16_greedy_serving'),
        'compiler_fidelity': False, 'full_readiness': False, 'actual_iss_chips': 16, 'layers': 24, 'vocab': 248320,
        'engine': 'vllm', 'engine_version': version('vllm'), 'profile': data['profile'],
        'checkpoint_identity': checkpoint.identity, 'deployment_sha256': file_digest(deployment_path),
        'policy_sha256': sha256(policy_bytes).hexdigest(), 'reference_report_sha256': file_digest(args.reference/'quality.json'),
        'harness_sha256': file_digest(__file__), 'python_compiler': python_identity(), 'sources': sources,
        'host_model_numerics': False, 'plugin_allowlist': ['opentsp'], 'host_guards': guards, 'loaded_allocations': loaded_chips,
        'sdk_contract_controls': {'tests_run': sdk_result.testsRun, 'skipped': [], 'passed': True},
        'cpu_tokenizer': tokenizer_data,
        'generated_tokens': [list(output.outputs[0].token_ids) for output in outputs],
        'request_bindings': request_bindings, 'observed_outputs': observed_outputs,
        'finish_reasons': [output.outputs[0].finish_reason for output in outputs], 'steps': steps,
        'initialization_seconds': generation_start-started,
        'first_token_seconds': next(s['elapsed_since_generate'] for s in steps if s['emits_token']),
        'elapsed_seconds': time.monotonic()-started}
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+'\n')
    print('actual vLLM PP16 greedy serving passed; full-logit/state fidelity remains a separate gate', flush=True)


if __name__ == '__main__':
    main()
