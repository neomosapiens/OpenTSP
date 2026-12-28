"""Required SDK extension controls in the explicit actual-vLLM campaigns.

Engine dependencies are required here; absence fails instead of skipping.
Compiler-only release discovery does not import this optional engine campaign.
"""
from types import SimpleNamespace
import unittest

import numpy as np


class CompiledOutputContract(unittest.TestCase):
    def test_actual_runner_bypasses_sampler_and_preflights_before_state_updates(self):
        from vllm import SamplingParams
        from opentsp_vllm.model_runner import TspModelRunner
        def forbidden(*args, **kwargs):
            self.fail('host sampler or state update reached before required policy validation')
        runner = TspModelRunner.__new__(TspModelRunner)
        runner.chip = SimpleNamespace(info=SimpleNamespace(output_mode='greedy_id'))
        runner.sampler = forbidden
        runner.vocab, runner.max_model_len = 8, 8
        runner.requests = {name: SimpleNamespace(output_token_ids=[]) for name in ('r0', 'r1', 'r2')}
        runner.input_batch = SimpleNamespace(num_reqs=3, req_ids=['r0', 'r1', 'r2'],
            req_id_to_index={'r0': 0, 'r1': 1, 'r2': 2}, num_tokens_no_spec=np.zeros(3, np.int32),
            token_ids_cpu=np.zeros((3, 8), np.int32), is_token_ids=np.zeros((3, 8), bool))
        plan = SimpleNamespace(n_logits=2, logit_req_ids=('r2', 'r0'))
        result = SimpleNamespace(logits=None, sampled_token_ids=np.array([7, 3], np.int32))
        output = runner._sample(plan, result)
        self.assertEqual(output.sampled_token_ids, [[3], [], [7]])
        self.assertEqual(runner.requests['r2'].output_token_ids, [7])
        runner._update_states = forbidden
        scheduled = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(sampling_params=SamplingParams(temperature=1))])
        with self.assertRaisesRegex(ValueError, 'temperature zero'):
            runner.execute_model(scheduled)

    def test_custom_backend_owns_profile_admission(self):
        from opentsp_vllm import options
        config = options.parse({'opentsp': {'chip': 'example.backend:make_chip', 'profile': 'test/w15'}})
        self.assertEqual(config['profile'], 'test/w15')
        with self.assertRaisesRegex(ValueError, 'geometry'):
            options.parse({'opentsp': {'chip': 'iss', 'profile': 'test/w15'}})

    def test_sampling_preflight_allows_only_device_greedy_distribution(self):
        from vllm import SamplingParams
        from opentsp_vllm.compiled_output import validate_greedy_sampling
        validate_greedy_sampling(SamplingParams(temperature=0, max_tokens=100, seed=7, stop=['end']))
        for name, value in (('temperature', 1), ('min_tokens', 1), ('presence_penalty', .1),
                            ('frequency_penalty', .1), ('repetition_penalty', 1.1), ('logprobs', 1),
                            ('allowed_token_ids', [1]), ('bad_words', ['bad']), ('logit_bias', {1: 1.}),
                            ('extra_args', {'unknown_filter': True})):
            params = SamplingParams(temperature=0)
            setattr(params, name, value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_greedy_sampling(params)

    def test_engine_resolved_watermarking_is_distinguished_from_an_active_request(self):
        from vllm import SamplingParams
        from vllm.v1.engine.input_processor import InputProcessor
        from opentsp_vllm.compiled_output import validate_greedy_sampling
        from opentsp_vllm.model_runner import TspModelRunner
        processor = InputProcessor.__new__(InputProcessor)
        processor.vllm_config = SimpleNamespace(watermark_config=None)
        original = SamplingParams(temperature=0)
        request = original.clone()
        processor.apply_watermarking(request, False)
        self.assertIsNone(original.watermarking, 'engine normalization must preserve caller-owned params')
        self.assertIs(request.watermarking, False)
        validate_greedy_sampling(request)
        # A real runner must reject active or malformed watermarking before
        # request state, chip state or a host sampler can be reached.
        runner = TspModelRunner.__new__(TspModelRunner)
        runner.chip = SimpleNamespace(info=SimpleNamespace(output_mode='greedy_id'))
        def forbidden(*args, **kwargs):
            self.fail('unsupported watermarking reached state updates or sampling')
        runner.sampler = forbidden
        def reached_state_boundary(*args):
            raise RuntimeError('accepted request reached state boundary')
        runner._update_states = reached_state_boundary
        accepted = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(sampling_params=request)])
        with self.assertRaisesRegex(RuntimeError, 'accepted request reached state boundary'):
            runner.execute_model(accepted)
        runner._update_states = forbidden
        for value in (True, 0, 1, 'false'):
            rejected = original.clone()
            rejected.watermarking = value
            scheduled = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(sampling_params=rejected)])
            with self.subTest(watermarking=value), self.assertRaisesRegex(ValueError, 'watermarking'):
                runner.execute_model(scheduled)

    def test_integer_result_routes_without_logits_or_host_sampler(self):
        from opentsp_vllm.compiled_output import greedy_rows
        result = SimpleNamespace(logits=None, sampled_token_ids=np.array([7, 3], np.int32))
        self.assertEqual(greedy_rows(result, [2, 0], 3, 8), [[3], [], [7]])
        for ids in (np.array([7, 3], np.int64), np.array([7, 8], np.int32),
                    np.array([-1, 3], np.int32), np.array([[7, 3]], np.int32)):
            result.sampled_token_ids = ids
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                greedy_rows(result, [2, 0], 3, 8)
        result.sampled_token_ids = np.array([7, 3], np.int32)
        result.logits = np.zeros((2, 8), np.float32)
        with self.assertRaises(ValueError):
            greedy_rows(result, [2, 0], 3, 8)


if __name__ == '__main__':
    unittest.main()
