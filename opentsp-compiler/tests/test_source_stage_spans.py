"""Explicit source operation spans must survive legalization and extraction."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native compiler')
class SourceStageSpans(unittest.TestCase):
    source = '''module {
      func.func @main(%x: tensor<1x3xf32> {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x5xf32> {
        %zero = stablehlo.constant dense<0.0> : tensor<f32>
        %pad = stablehlo.pad %x, %zero, low = [0, 1], high = [0, 1], interior = [0, 0]
          : (tensor<1x3xf32>, tensor<f32>) -> tensor<1x5xf32>
        %reverse = stablehlo.reverse %pad, dims = [1] : tensor<1x5xf32>
        %result = stablehlo.add %reverse, %reverse : tensor<1x5xf32>
        return %result : tensor<1x5xf32>
      } }'''

    def partition(self, ranges):
        plan = {'version': 1, 'profile': 'mini',
                'meshes': [{'name': f'm{i}', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [i]}
                           for i in range(2)],
                'stages': [dict(id=i, mesh=f'm{i}', mode='explicit', **span)
                           for i, span in enumerate(ranges)]}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'plan.json'
            path.write_text(json.dumps(plan))
            return subprocess.run([os.environ['TSPC_OPT'], '--tspc-machine=mini',
                f'--tspc-partition=plan={path} machine=mini', '--mlir-print-op-generic'],
                input=self.source, text=True, capture_output=True)

    def test_spans_survive_expansion_and_extract(self):
        from mlir import ir
        from mlir.dialects import stablehlo
        result = self.partition([dict(first_op=0, end_op=3), dict(first_op=3, end_op=4)])
        self.assertEqual(result.returncode, 0, result.stderr)
        with ir.Context() as context:
            stablehlo.register_dialect(context)
            context.allow_unregistered_dialects = True
            module = ir.Module.parse(result.stdout)
            main = next(op for op in module.body.operations if op.operation.name == 'func.func'
                        and ir.StringAttr(op.attributes['sym_name']).value == 'main')
            stages = []
            for op in main.regions[0].blocks[0].operations:
                if op.operation.name == 'func.return': continue
                stage = ir.IntegerAttr(op.attributes['tsp_part.stage']).value
                stages.append(stage)
                self.assertEqual(stage, 1 if op.operation.name == 'stablehlo.add' else 0)
            self.assertEqual(set(stages), {0, 1})
        for stage in (0, 1):
            extracted = subprocess.run([os.environ['TSPC_OPT'], f'--tspc-extract-stage=stage={stage}'],
                                       input=result.stdout, text=True, capture_output=True)
            self.assertEqual(extracted.returncode, 0, extracted.stderr)

    def test_incomplete_overlapping_empty_or_outside_spans_reject(self):
        cases = [
            [dict(first_op=0, end_op=3), dict(first_op=2, end_op=4)],
            [dict(first_op=0, end_op=2), dict(first_op=3, end_op=4)],
            [dict(first_op=0, end_op=3), dict(first_op=3, end_op=5)],
            [dict(first_op=0, end_op=3), {}],
            [dict(first_op=0, end_op=0), dict(first_op=0, end_op=4)],
        ]
        for ranges in cases:
            with self.subTest(ranges=ranges):
                result = self.partition(ranges)
                self.assertGreater(result.returncode, 0)
                self.assertIn('source op spans', result.stderr)
