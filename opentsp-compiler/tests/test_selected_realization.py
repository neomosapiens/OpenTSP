"""Selected-stage realization must fail closed and account for repeated stages."""
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from tspc.realize import verify_selected_plan_cost_only


class SelectedRealization(unittest.TestCase):
    def test_compiles_full_stages_and_counts_repeated_templates(self):
        compiled = {'unique_compiles': 1, 'templates': {'t': {'cost': {'chips': 2, 'schedule_end': 91}}},
                    'stages': [{'stage_id': 0, 'tmpl_key': 't'}, {'stage_id': 1, 'tmpl_key': 't'}]}
        stub = ModuleType('tspc.staged')
        stub.compile_plan_compositional = lambda *a, **kw: compiled
        with patch.dict(sys.modules, {'tspc.staged': stub}):
            result = verify_selected_plan_cost_only(object(), {}, 'opt', 'sched')
        self.assertEqual(result['schedule_end'], 182)
        self.assertEqual(result['unique_compiles'], 1)
        self.assertFalse(result['numerically_verified'])
        self.assertEqual(result['evidence'], 'native_stage_schedules')

    def test_native_failure_propagates(self):
        stub = ModuleType('tspc.staged')
        def fail(*a, **kw):
            self.assertTrue(kw['cost_only'])
            self.assertIsNone(a[4])
            raise RuntimeError('stage exceeds resource limits')
        stub.compile_plan_compositional = fail
        with patch.dict(sys.modules, {'tspc.staged': stub}):
            with self.assertRaisesRegex(RuntimeError, 'resource limits'):
                verify_selected_plan_cost_only(object(), {}, 'opt', 'sched')


if __name__ == '__main__':
    unittest.main()
