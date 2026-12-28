"""Precision is a versioned compiled contract, not an admission enum alone."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import test_bundle_admission as fixture
from tspc.faults import AdmissionError
from tspc.quantization import QuantizationSpec


class QuantizedAdmission(unittest.TestCase):
    setUp = fixture.BundleAdmissionTest.setUp
    write_json = fixture.BundleAdmissionTest.write_json
    admit = fixture.BundleAdmissionTest.admit

    def declare(self, spec):
        self.data.update(contract_version='0.2', weight_dtype='w4a8', quantization=spec.to_json(),
                         required_capabilities=[f'quantized_w4a8_v{spec.version}'])

    def test_dtype_string_cannot_promote_an_unquantized_compilation(self):
        self.declare(QuantizationSpec())
        with self.assertRaisesRegex(AdmissionError, 'compiled.*precision|compiled.*quantization'):
            self.admit()

    def test_quantized_dtype_requires_the_complete_descriptor(self):
        self.declare(QuantizationSpec())
        self.data.pop('quantization')
        with self.assertRaisesRegex(AdmissionError, 'quantization'):
            self.admit()

    def test_dynamic_variant_requires_its_own_capability(self):
        for version, activation in ((2, 'dynamic_symmetric_per_row'), (3, 'dynamic_symmetric_per_input_group')):
            spec = QuantizationSpec(version=version, activation=activation, activation_scaling='square_rsqrt_f32')
            self.declare(spec)
            self.data['required_capabilities'] = ['quantized_w4a8_v1']
            with self.subTest(version=version), self.assertRaisesRegex(AdmissionError, 'quantization capability'):
                self.admit()


@unittest.skipUnless(os.environ.get('TSPC_OPT'), 'requires native compiler')
class QuantizedPlan(unittest.TestCase):
    def test_descriptor_roundtrip_and_adverse_versions(self):
        source = '''module { func.func @main(%x: tensor<1x4xf32>
          {opentsp.name="x", opentsp.role="runtime"}) -> tensor<1x4xf32> {
          return %x : tensor<1x4xf32> } }'''
        base = {'version': 1, 'profile': 'ref', 'weight_dtype': 'w4a8',
                'meshes': [{'name': 'm', 'axes': [{'name': 'tp', 'size': 1}], 'chips': [0]}],
                'stages': [{'id': 0, 'mesh': 'm', 'mode': 'cutter'}]}
        specs = [QuantizationSpec(), QuantizationSpec(version=2, activation='dynamic_symmetric_per_row',
                                                     activation_scaling='square_rsqrt_f32'),
                 QuantizationSpec(version=3, activation='dynamic_symmetric_per_input_group',
                                  activation_scaling='square_rsqrt_f32')]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'plan.json'
            for spec in specs:
                for change in (None, {'version': 4}, {'version': spec.version % 3+1}, {'group_size': 0}, {'group_size': True}, {'extra': 1}):
                    plan = deepcopy(base)
                    plan['quantization'] = {**spec.to_json(), **(change or {})}
                    path.write_text(json.dumps(plan))
                    result = subprocess.run([os.environ['TSPC_OPT'], f'--tspc-attach-plan=plan={path}'],
                                            input=source, text=True, capture_output=True)
                    with self.subTest(version=spec.version, change=change):
                        if change is None:
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertIn('quantization', result.stdout)
                        else:
                            self.assertNotEqual(result.returncode, 0)
                            self.assertIn('quantization', result.stderr)


if __name__ == '__main__':
    unittest.main()
