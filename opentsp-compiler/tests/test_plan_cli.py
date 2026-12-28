"""The installed planner publishes realized facts and modeled costs separately."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class PlannerCLI(unittest.TestCase):
    def test_installed_entry_point_persists_realization_and_analysis(self):
        from tspc import plan_cli, search
        provider = SimpleNamespace(arch_sig='independent', layers=2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            argv = ['tspc-plan', '--model', 'independent', '--plan', str(root/'plan.json'),
                    '--analysis', str(root/'analysis.json'), '--tspc-opt', sys.executable,
                    '--tspc-sched', sys.executable]
            plan = dict(version=1, profile='ref', meshes=[], stages=[])
            analysis = dict(evidence='native_stage_schedules', predicted_cycles=150,
                            realization_attempts=2, realization_rejections=[{'stage_id': 0}],
                            selected_realization={'schedule_end': 91,
                                'timing_domain': 'device_schedule_excluding_host_forwarding'})
            with patch.object(sys, 'argv', argv), patch.object(
                    plan_cli, 'load_provider', lambda *_a: provider), patch.object(
                    search, 'CostCache', lambda *_a, **_kw: object()), patch(
                    'tspc.realize.solve_realized_plan', return_value=(plan, analysis)) as solve:
                self.assertEqual(plan_cli.main(), 0)
            self.assertEqual(solve.call_count, 1)
            saved = json.loads((root/'plan.json').read_text())
            report = json.loads((root/'analysis.json').read_text())
            self.assertEqual(saved['qualification']['realization']['schedule_end'], 91)
            self.assertEqual(saved['qualification']['realization_attempts'], 2)
            self.assertTrue(report['passed'])
            self.assertEqual(report['predicted_cycles'], 150)
            self.assertEqual(report['selected_realization']['schedule_end'], 91)

    def test_native_failure_invalidates_previous_analysis_without_replacing_valid_plan(self):
        from tspc import plan_cli, search
        from tspc.compilation import RealizationFailure
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'analysis.json').write_text(json.dumps({'passed': True, 'stale': True}))
            (root/'plan.json').write_text('previous valid plan')
            argv = ['tspc-plan', '--model', 'independent', '--plan', str(root/'plan.json'),
                    '--analysis', str(root/'analysis.json'), '--tspc-opt', sys.executable,
                    '--tspc-sched', sys.executable]
            with patch.object(sys, 'argv', argv), patch.object(
                    plan_cli, 'load_provider', lambda *_a: object()), patch.object(
                    search, 'CostCache', lambda *_a, **_kw: object()), patch(
                    'tspc.realize.solve_realized_plan', side_effect=RealizationFailure('all failed', [{'stage_id': 0}])):
                with self.assertRaises(RealizationFailure):
                    plan_cli.main()
            report = json.loads((root/'analysis.json').read_text())
            self.assertFalse(report['passed'])
            self.assertNotIn('stale', report)
            self.assertEqual(report['realization_rejections'], [{'stage_id': 0}])
            self.assertEqual((root/'plan.json').read_text(), 'previous valid plan')


if __name__ == '__main__':
    unittest.main()
