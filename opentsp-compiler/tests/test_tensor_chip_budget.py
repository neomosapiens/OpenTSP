"""Cutter realization cannot exceed or misreport the supplied allocation."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class TensorBudgetPolicy(unittest.TestCase):
    def test_invalid_chip_budget_rejects_before_tools_or_source_parsing(self):
        from tspc.tensor import compile_tensor_program
        for budget in (0, -1, True, 1.5, 513):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, 'chip_budget'):
                compile_tensor_program('', '/absent', '/absent', '/absent', work_dir='/absent', chip_budget=budget)


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires installed compiler Python dependencies')
class StageAllocation(unittest.TestCase):
    def compile_fake(self, actual, allocation, mode='cutter', *, stage_allocation=False):
        from tspc import staged
        plan = {'version': 1, 'profile': 'mini', 'slots': 0,
                'meshes': [{'name': 'm', 'axes': [{'name': 'tp', 'size': 1 if stage_allocation else len(allocation)}],
                            'chips': allocation[:1] if stage_allocation else allocation}],
                'stages': [{'id': 0, 'mesh': 'm', 'mode': mode}]}
        if stage_allocation: plan['stages'][0]['chips'] = list(allocation)
        original = deepcopy(plan)
        def compile_stage(*args, work_dir, **kwargs):
            directory = Path(work_dir)/'tmpl_0'; directory.mkdir()
            (directory/'stage.l0.mlir').write_text('controlled compiled source')
            return SimpleNamespace(stages=[SimpleNamespace(stage_id=0, template_id=0,
                manifest={'chips': actual}, canon_arg_specs=[], sym_remap={},
                stage_io={'in_keys': [], 'out_keys': [], 'out_returns': [], 'out_specs': []})])
        with tempfile.TemporaryDirectory() as root:
            with patch.object(staged, '_run_checked', return_value=SimpleNamespace(stdout='')), \
                 patch.object(staged, 'compile_staged', side_effect=compile_stage), \
                 patch.object(staged, 'write_deployment') as publish:
                try:
                    staged.compile_deployment('', plan, '', '', '', work_dir=root, model_id='test', vocab_size=1, layers=1)
                except Exception:
                    publish.assert_not_called()
                    self.assertFalse((Path(root)/'deployment.json').exists())
                    self.assertEqual(plan, original)
                    raise
                compiled = publish.call_args.args[0]
                self.assertEqual(plan, original)
                return compiled['stages'][0]['phys_chips'], list(Path(root).glob('artifacts-*/plan.json'))[0].read_text()

    def test_realized_overallocation_cannot_be_published(self):
        with self.assertRaisesRegex(ValueError, 'realized 2 chips.*allocation.*1'):
            self.compile_fake(2, [0])

    def test_cutter_uses_realized_prefix_and_preserves_requested_plan(self):
        import json
        physical, written = self.compile_fake(2, [4, 6, 7], stage_allocation=True)
        self.assertEqual(physical, [4, 6])
        self.assertEqual(json.loads(written)['stages'][0]['chips'], [4, 6, 7])

    def test_explicit_mesh_allocation_cannot_change_size(self):
        with self.assertRaisesRegex(ValueError, 'explicit.*allocation'):
            self.compile_fake(1, [0, 1], 'explicit')


if __name__ == '__main__': unittest.main()
