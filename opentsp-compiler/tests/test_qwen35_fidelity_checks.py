"""Synthetic adverse controls for fidelity checks; not device qualification."""
from copy import deepcopy
import unittest
import numpy as np
from qwen35_fidelity_validation import compare_logits, compare_state, compare_state_set, compare_untouched_states


class FidelityChecks(unittest.TestCase):
    def policy(self):
        return {'layers': 2, 'state_tensors_per_prefix': 4, 'relative_l2_error_max': .005,
                'max_abs_error_max': {'conv': .01, 'rec': .003, 'kpool': .015, 'vpool': .015}}

    def test_exact_states_pass_and_missing_extra_or_mistyped_tensors_refuse(self):
        expected = {'l0_conv': np.arange(16, dtype=np.float32).reshape(1, 4, 4),
                    'l0_rec': np.arange(16, dtype=np.float32).reshape(1, 4, 4)/8,
                    'l1_kpool': np.arange(16, dtype=np.float16).reshape(1, 4, 4)/8,
                    'l1_vpool': -np.arange(16, dtype=np.float16).reshape(1, 4, 4)/8}
        types = ['linear_attention', 'full_attention']
        self.assertEqual(len(compare_state_set(expected, expected, types, self.policy())), 4)
        for mutation in ('missing', 'extra', 'shape', 'dtype', 'wrong_name'):
            bad = deepcopy(expected)
            if mutation == 'missing': del bad['l0_rec']
            elif mutation == 'extra': bad['l2_rec'] = bad['l0_rec']
            elif mutation == 'shape': bad['l0_rec'] = bad['l0_rec'].reshape(-1)
            elif mutation == 'dtype': bad['l0_rec'] = bad['l0_rec'].astype(np.float16)
            else: bad['l2_rec'] = bad.pop('l0_rec')
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare_state_set(bad, expected, types, self.policy())

    def test_zeroed_transposed_swapped_and_stale_state_cannot_pass(self):
        expected = np.arange(16, dtype=np.float32).reshape(1, 4, 4)/16
        for mutation, actual in [('zeroed', np.zeros_like(expected)), ('transposed', expected.transpose(0, 2, 1)),
                                  ('swapped_layer', -expected), ('stale_prefix', expected+.1)]:
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare_state(actual, expected, 'rec', self.policy())

    def test_both_error_bounds_and_zero_reference_are_enforced(self):
        for expected, actual in [(np.full((4,), 1.e6, np.float32), np.full((4,), 1.e6+.125, np.float32)),
                                 (np.full((4,), 1.e-5, np.float32), np.full((4,), 2.e-5, np.float32)),
                                 (np.zeros((4,), np.float32), np.full((4,), 1.e-7, np.float32))]:
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                compare_state(actual, expected, 'rec', self.policy())
        self.assertEqual(compare_state(np.zeros((4,), np.float32), np.zeros((4,), np.float32),
                                       'rec', self.policy())['relative_l2_error'], 0.)

    def test_nonfinite_state_and_wrong_precision_refuse(self):
        expected = np.ones((4,), np.float32)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare_state(np.full_like(expected, value), expected, 'rec', self.policy())
        with self.assertRaises(ValueError):
            compare_state(expected.astype(np.float16), expected.astype(np.float16), 'rec', self.policy())

    def test_future_usable_cache_writes_and_reserved_negative_zero_are_detected(self):
        values = {'l3_kpool_future_usable': np.zeros((4, 2, 8), np.float16),
                  'l0_rec_padding': np.zeros((1, 2, 4, 4), np.float32)}
        compare_untouched_states(values)
        for name in values:
            for mutation in ('write', 'negative_zero'):
                bad = {key: array.copy() for key, array in values.items()}
                bad[name].flat[-1] = 1 if mutation == 'write' else -0.
                with self.subTest(name=name, mutation=mutation), self.assertRaises(ValueError):
                    compare_untouched_states(bad)
        with self.assertRaises(ValueError): compare_untouched_states({})

    def test_device_greedy_identity_rejects_wrong_shape_dtype_range_value_and_tie(self):
        from qwen35_fidelity_validation import compare_greedy_ids
        expected = np.array([0., 1., 1., -1.], np.float32)
        self.assertTrue(compare_greedy_ids(np.array([1], np.int32), expected)['greedy_agreement'])
        for actual in (np.array([2], np.int32), np.array([-1], np.int32), np.array([4], np.int32),
                       np.array([1], np.int64), np.array([1.], np.float32), np.array([[1]], np.int32),
                       np.array([], np.int32), np.array([1, 1], np.int32)):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                compare_greedy_ids(actual, expected)
        for invalid in (expected[None], np.array([0., np.nan, 1., -1.], np.float32)):
            with self.assertRaises(ValueError): compare_greedy_ids(np.array([1], np.int32), invalid)

    def test_real_campaign_publishes_success_only_after_cleanup(self):
        import ast
        from copy import deepcopy
        from pathlib import Path
        from types import SimpleNamespace
        import qwen35_fidelity_validation as campaign
        main = next(node for node in ast.parse(Path(campaign.__file__).read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'main')
        index, = [index for index, node in enumerate(main.body) if isinstance(node, ast.Try)
                  and ast.unparse(node.finalbody[0]) == 'chip.close()']
        # Execute the actual campaign's finalization, retaining its completion
        # statements and finally block while substituting numerical work. This
        # isolates publication ordering without mocking a full model result.
        tail = deepcopy(main.body[index:])
        tail[0].body = [node for node in tail[0].body if isinstance(node, ast.Expr)
                       and isinstance(node.value, ast.Call) and
                       ast.unparse(node.value.func) in ('report.update', 'publish')]
        if not tail[0].body: tail[0].body = [ast.Pass()]
        code = compile(ast.fix_missing_locations(ast.Module(body=tail, type_ignores=[])),
                       campaign.__file__, 'exec')
        for close_fails in (False, True):
            with self.subTest(close_fails=close_fails):
                report, publications, closes = {'passed': False}, [], []
                def close():
                    closes.append(report['passed'])
                    if close_fails: raise RuntimeError('injected cleanup failure')
                scope = {'report': report, 'publish': lambda: publications.append(dict(report)),
                         'chip': SimpleNamespace(close=close), 'started': 0,
                         'time': SimpleNamespace(monotonic=lambda: 1)}
                if close_fails:
                    with self.assertRaisesRegex(RuntimeError, 'cleanup failure'): exec(code, scope)
                    self.assertIs(report['passed'], False)
                    self.assertFalse(any(item['passed'] for item in publications))
                else:
                    exec(code, scope)
                    self.assertIs(report['passed'], True)
                    self.assertTrue(publications[-1]['passed'])
                self.assertEqual(closes, [False], 'success must remain false until cleanup completes')

    def test_logits_need_full_shape_finite_values_error_bound_and_greedy_identity(self):
        expected = np.array([0., 1., 1.01, -1.], np.float32)
        policy = {'logit_max_abs_error_max': .05, 'greedy_agreement_min': 1.}
        self.assertTrue(compare_logits(expected, expected, policy)['greedy_agreement'])
        for actual in (expected[:2], expected+.1, np.array([0., 1.02, 1.01, -1.], np.float32),
                       np.full_like(expected, np.nan)):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                compare_logits(actual, expected, policy)


if __name__ == '__main__': unittest.main()
