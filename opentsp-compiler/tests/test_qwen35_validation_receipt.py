"""Adverse controls for the serving evidence validator, not engine qualification."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

from qwen35_vllm_validation import validate_outputs, validate_steps


class ServingEvidenceChecks(unittest.TestCase):
    def fixture(self):
        lengths = {f'request-{i}': 18 for i in range(4)}
        steps = [{'request': request, 'position': position, 'block_table': [1, 2] if position >= 16 else [1],
                  'emits_token': position >= 15, 'cycles': sum(range(101, 114))+115,
                  'consumed': int(request[-1]) if position < 16 else int(request[-1])+20+(position-16)*10,
                  'sampled': [] if position < 15 else [int(request[-1])+20+(position-15)*10],
                  'chips': [{'physical_chip': chip, 'stage': max(0, min(13, chip-1)), 'cycles': 100+chip, 'issued_instructions': 50+chip}
                            for chip in range(16)]}
                 for request in lengths for position in range(18)]
        return steps, lengths

    def request_fixture(self):
        outputs = [NS(request_id=f'public-{i}-with-hyphens', prompt_token_ids=[i]*16,
                      outputs=[NS(token_ids=[20+i, 30+i, 40+i])]) for i in range(4)]
        bindings = [{'external_id': output.request_id, 'internal_id': f'request-{i}',
                     'prompt_token_ids': list(output.prompt_token_ids)}
                    for i, output in enumerate(outputs)]
        return outputs, bindings

    def test_randomized_internal_request_ids_bind_to_public_outputs_without_order_assumptions(self):
        from qwen35_vllm_validation import validate_request_bindings
        steps, expected = self.fixture()
        outputs, bindings = self.request_fixture()
        lengths = validate_request_bindings([bindings[i] for i in (2, 0, 3, 1)], list(reversed(outputs)))
        self.assertEqual(lengths, expected)
        validate_steps(steps, lengths)

    def test_missing_duplicate_unknown_and_wrong_prompt_request_bindings_refuse(self):
        from qwen35_vllm_validation import validate_request_bindings
        for mutation in ('missing', 'duplicate_external', 'duplicate_internal', 'unknown',
                         'wrong_prompt', 'duplicate_output', 'missing_output', 'empty_internal'):
            outputs, bindings = self.request_fixture()
            if mutation == 'missing': bindings.pop()
            elif mutation == 'duplicate_external': bindings[1]['external_id'] = bindings[0]['external_id']
            elif mutation == 'duplicate_internal': bindings[1]['internal_id'] = bindings[0]['internal_id']
            elif mutation == 'unknown': bindings[1]['external_id'] = 'unknown'
            elif mutation == 'wrong_prompt': bindings[1]['prompt_token_ids'] = [0]*16
            elif mutation == 'duplicate_output': outputs[1].request_id = outputs[0].request_id
            elif mutation == 'missing_output': outputs.pop()
            else: bindings[1]['internal_id'] = ''
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_request_bindings(bindings, outputs)

    def test_generated_launch_has_one_clock_and_a_receive_witness_per_step(self):
        steps, lengths = self.fixture()
        receipt = dict(receive_count=15, receive_sha256='a'*64)
        with self.assertRaises(ValueError):
            validate_steps(steps, lengths, transport=receipt)
        for step in steps:
            step.update(cycles=115, links=receipt.copy())
            for chip in step['chips']:
                chip['stage'] = chip['physical_chip']
        validate_steps(steps, lengths, transport=receipt)
        with self.assertRaises(ValueError):
            validate_steps(steps, lengths)
        for patch in ({'links': None}, {'links': dict(receipt, receive_count=14)}, {'cycles': 116}):
            bad = deepcopy(steps)
            bad[-1].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_steps(bad, lengths, transport=receipt)

    def test_synthetic_complete_validator_fixture(self):
        steps, lengths = self.fixture()
        validate_steps(steps, lengths)
        validate_outputs([NS(finished=True, prompt_token_ids=[1, 2],
                             outputs=[NS(token_ids=[3, 4], finish_reason='length')])], [[1, 2]], [[3, 4]])

    def test_empty_incomplete_idle_and_duplicate_chip_evidence_refuse(self):
        steps, lengths = self.fixture()
        mutations = [[], steps[:-1], steps[1:]]
        for field, value in [('physical_chip', 0), ('issued_instructions', 0), ('cycles', 0)]:
            bad = deepcopy(steps)
            bad[0]['chips'][1][field] = value
            mutations.append(bad)
        bad = deepcopy(steps)
        bad[0]['chips'].pop()
        mutations.append(bad)
        for index, bad in enumerate(mutations):
            with self.subTest(mutation=index), self.assertRaises(ValueError):
                validate_steps(bad, lengths)

    def test_no_page_crossing_request_reuse_or_complete_prefill_decode_cannot_pass(self):
        steps, lengths = self.fixture()
        for mutation in ('pages', 'requests', 'prefill', 'decode', 'order', 'repeat'):
            bad = deepcopy(steps)
            if mutation == 'pages':
                for step in bad: step['block_table'] = [1]
            elif mutation == 'requests':
                for step in bad: step['request'] = 'one'
            elif mutation in ('prefill', 'decode'):
                for step in bad: step['emits_token'] = mutation == 'prefill'
            elif mutation == 'order': bad[0], bad[1] = bad[1], bad[0]
            else: bad[1] = deepcopy(bad[0])
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_steps(bad, lengths)

    def test_step_mutations_and_device_token_reconciliation(self):
        from qwen35_vllm_validation import validate_execution
        outputs, bindings = self.request_fixture()
        steps, _ = self.fixture()
        validate_execution(steps, bindings, outputs)
        for mutation in ('bool', 'null', 'repeated', 'move', 'interleaved', 'early', 'lost',
                         'cycles', 'stage', 'input', 'output'):
            bad = deepcopy(steps)
            if mutation == 'bool': bad[0]['chips'][0]['physical_chip'] = False
            elif mutation == 'null': bad[0]['block_table'] = [0]
            elif mutation == 'repeated': bad[16]['block_table'] = [1, 1]
            elif mutation == 'move': bad[3]['block_table'] = [2]
            elif mutation == 'interleaved': bad[1], bad[18] = bad[18], bad[1]
            elif mutation == 'early': bad[2]['emits_token'] = True
            elif mutation == 'lost': bad[16]['emits_token'] = False
            elif mutation == 'cycles': bad[2]['cycles'] += 1
            elif mutation == 'stage': bad[0]['chips'][0]['stage'] = 1
            elif mutation == 'input': bad[17]['consumed'] += 1
            else: bad[17]['sampled'][0] += 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_execution(bad, bindings, outputs)

    def test_host_operator_and_method_dispatch(self):
        import numpy as np
        from qwen35_vllm_validation import guard_host_dispatch
        x = np.ones((2, 2))
        for f in (lambda: x @ x, lambda: x.dot(x), lambda: x.argmax()):
            calls = []
            with self.assertRaises(AssertionError), guard_host_dispatch(calls):
                f()
            self.assertTrue(calls)

    def test_changed_tokens_tokenizer_finish_or_output_coverage_refuse(self):
        original = NS(finished=True, prompt_token_ids=[1, 2], outputs=[NS(token_ids=[3, 4], finish_reason='length')])
        for mutation in ('tokens', 'prompt', 'finished', 'reason', 'candidates', 'coverage'):
            bad = deepcopy(original)
            if mutation == 'tokens': bad.outputs[0].token_ids = [3, 5]
            elif mutation == 'prompt': bad.prompt_token_ids = [1]
            elif mutation == 'finished': bad.finished = False
            elif mutation == 'reason': bad.outputs[0].finish_reason = 'stop'
            elif mutation == 'candidates': bad.outputs.append(deepcopy(bad.outputs[0]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_outputs([] if mutation == 'coverage' else [bad], [[1, 2]], [[3, 4]])


class SerializedTokenizer(unittest.TestCase):
    def test_cpu_tokenizer_preserves_checkpoint_pipeline_and_lifetime(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from opentsp_adapters.compiled_chip import serialized_tokenizer
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = {'tokenizer_class': 'Qwen2Tokenizer', 'eos_token': '<end>'}
            (directory/'tokenizer_config.json').write_text(json.dumps(config))
            (directory/'tokenizer.json').write_bytes(b'{"model": {}}')
            (directory/'config.json').write_bytes(b'{}')
            with serialized_tokenizer(directory) as path:
                self.assertNotEqual(directory, path)
                self.assertEqual((path/'tokenizer.json').read_bytes(), (directory/'tokenizer.json').read_bytes())
                self.assertEqual(json.loads((path/'tokenizer_config.json').read_text()),
                                 dict(config, tokenizer_class='PreTrainedTokenizerFast'))
            self.assertFalse(path.exists())
            self.assertEqual(json.loads((directory/'tokenizer_config.json').read_text()), config)


if __name__ == '__main__': unittest.main()
