"""Serving model semantics must match the graph, including after calibration."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from tspc.faults import AdmissionError
from opentsp_models.spec import ModelSpec


class ModelBinding(unittest.TestCase):
    def test_binding_preserves_only_declared_timing_mutability(self):
        from tspc.model_binding import write_binding, validate_binding
        spec = ModelSpec('gpt2', 2, 16, 2, 2, 8, 64, 20, 32,
                         'layernorm', 1e-5, 'learned')
        data = {'templates': {'one': {'run_cycles': None, 'schedule_end': 7}},
                'timing_summary': {'calibrated': False}, 'weight_dtype': 'f16',
                'artifacts': {'stage.mlir': 'abc'}, 'layers': 2}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(AdmissionError): validate_binding(root, data, spec)
            write_binding(root, data, spec)
            validate_binding(root, data, spec)
            calibrated = deepcopy(data)
            calibrated['templates']['one']['run_cycles'] = 10
            calibrated['timing_summary'] = {'calibrated': True, 'predicted_cycles': 10}
            validate_binding(root, calibrated, spec)
            with self.assertRaises(AdmissionError):
                validate_binding(root, data, replace(spec, norm_eps=1e-3))
            for key, value in (('layers', 1), ('weight_dtype', 'fp8'),
                               ('artifacts', {'stage.mlir': 'changed'})):
                changed = dict(data, **{key: value})
                with self.subTest(key=key), self.assertRaises(AdmissionError):
                    validate_binding(root, changed, spec)
            calibrated['templates']['one']['schedule_end'] = 8
            with self.assertRaises(AdmissionError): validate_binding(root, calibrated, spec)
            outside = root.parent/(root.name+'-binding.json')
            outside.write_bytes((root/'serving-model.json').read_bytes())
            try:
                (root/'serving-model.json').unlink()
                (root/'serving-model.json').symlink_to(outside)
                with self.assertRaises(AdmissionError): validate_binding(root, data, spec)
                (root/'serving-model.json').unlink()
            finally:
                outside.unlink(missing_ok=True)
            (root/'serving-model.json').write_text('{}')
            with self.assertRaises(AdmissionError): validate_binding(root, data, spec)


if __name__ == '__main__': unittest.main()
