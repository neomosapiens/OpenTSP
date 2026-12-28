"""Importer inventory and typed DAG fixtures must stay in sync mechanically."""
import os
import json
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest

import numpy as np

from onnx_contract_cases import OPERATORS, corpus


class ContractInventory(unittest.TestCase):
    def test_half_transcendental_oracle_rounds_wide_math_once(self):
        import math
        from onnx_contract_cases import source_reference, case
        for name, function in [('Exp', math.exp), ('Log', math.log), ('Tanh', math.tanh)]:
            fixture = case(name, np.float16)
            expected = np.array([function(float(x)) for x in fixture.feeds['x'].flat],
                                np.float64).reshape(2, 3).astype(np.float16)*np.float16(2)
            np.testing.assert_array_equal(source_reference(fixture.model, fixture.feeds)[0], expected)

    def test_constant_half_math_does_not_depend_on_a_low_precision_numpy_fast_path(self):
        import re
        from onnx import helper as H, numpy_helper as NH, TensorProto as T
        from tspc.onnx import import_onnx
        model = H.make_model(H.make_graph([
            H.make_node('Constant', [], ['x'], value=NH.from_array(np.array([.75], np.float16))),
            H.make_node('Exp', ['x'], ['y'])], 'constant_half_exp', [],
            [H.make_tensor_value_info('y', T.FLOAT16, [1])]), opset_imports=[H.make_opsetid('', 18)])
        original = np.exp
        def bad_half(value, *a, **kw):
            return np.zeros_like(value) if value.dtype == np.float16 else original(value, *a, **kw)
        with patch('numpy.exp', bad_half):
            program = import_onnx(model)
        literals = re.findall(r'stablehlo.constant dense<"0x([0-9a-f]+)"> : tensor<1xf16>', program.source)
        actual = np.frombuffer(bytes.fromhex(literals[-1]), np.float16)
        np.testing.assert_array_equal(actual, original(np.array([.75], np.float64)).astype(np.float16))

    def test_every_declared_importer_operator_has_independent_source_fixture(self):
        from tspc.onnx import _ATTRIBUTES, import_onnx
        from onnx_breadth_cases import models
        extensions = {node.op_type for _, model, _, _ in models() for node in model.graph.node} - {'Clip'}
        self.assertEqual(set(OPERATORS) | extensions, set(_ATTRIBUTES))
        seen = set()
        for case in corpus():
            with self.subTest(case=case.identity):
                self.assertNotIn(case.identity, seen)
                seen.add(case.identity)
                program = import_onnx(case.model)
                self.assertIn(case.op, [node['op_type'] for node in program.nodes])
                self.assertEqual(program.output_names, ('out',))
        from onnx_contract_cases import INTEGER_OPS, HALF_OPS
        expected = {op+'/float32' for op in OPERATORS}
        expected |= {op+'/int32' for op in INTEGER_OPS}
        expected |= {op+'/float16' for op in HALF_OPS}
        public = ('bool', 'int8', 'int32', 'float16', 'float32')
        expected |= {op+'/'+source+'_to_'+target for op in ('Cast', 'CastLike')
                     for source in public for target in public}
        self.assertEqual(seen, expected, 'declared typed operator cases were omitted or duplicated')


@unittest.skipUnless(all(os.environ.get(n) for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class NativeContractCorpus(unittest.TestCase):
    def test_all_public_tensor_cast_pairs_have_a_functional_path(self):
        from onnx_contract_cases import cast_pairs
        fixtures = list(cast_pairs())
        public = ('bool', 'int8', 'int32', 'float16', 'float32')
        expected = {op+'/'+source+'_to_'+target for op in ('Cast', 'CastLike')
                    for source in public for target in public}
        self.assertEqual({fixture.identity for fixture in fixtures}, expected)
        self.assertEqual(len(fixtures), len(expected))
        for fixture in fixtures:
            with self.subTest(case=fixture.identity):
                self._exact_fixture(fixture)

    def test_half_power_preserves_single_source_rounding(self):
        from onnx_contract_cases import case
        self._exact_fixture(case('Pow', np.float16))

    def test_half_sigmoid_preserves_finite_negative_tail(self):
        from onnx_contract_cases import case
        from onnx.reference import ReferenceEvaluator
        fixture = case('Sigmoid', np.float16)
        fixture.feeds['x'] = np.array([[-12., -20., -0.], [.5, 12., 20.]], np.float16)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            fixture.expected = ReferenceEvaluator(fixture.model).run(None, fixture.feeds)[0]
        self._exact_fixture(fixture)

    def test_integer_concat_keeps_singleton_operand_type_and_full_range(self):
        from onnx_contract_cases import case
        from onnx.reference import ReferenceEvaluator
        fixture = case('Concat', np.int32)
        fixture.feeds['x'] = np.array([[2**24+1, 2**31-1, -2**31], [-16, 0, 17]], np.int32)
        fixture.feeds['other'] = fixture.feeds['x'][:, :1].copy()
        fixture.expected = ReferenceEvaluator(fixture.model).run(None, fixture.feeds)[0]
        self._exact_fixture(fixture)

    def test_half_integer_casts_truncate_fractional_values_toward_zero(self):
        from onnx_contract_cases import case
        from onnx.reference import ReferenceEvaluator
        for op in ('Cast', 'CastLike'):
            with self.subTest(op=op):
                fixture = case(op, np.float16)
                fixture.feeds['x'] = np.array([[-1.75, -.5, .5], [1.75, 32752., -32752.]], np.float16)
                fixture.expected = ReferenceEvaluator(fixture.model).run(None, fixture.feeds)[0]
                self._exact_fixture(fixture)

    def _exact_fixture(self, fixture):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        with tempfile.TemporaryDirectory() as work:
            program = import_onnx(fixture.model)
            manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work,
                profile='mini', compilation_mode='functional'))
            cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, [0], manifest.topology()),
                                                   program.weights.__getitem__)
            try:
                result = cluster.invoke_replica(0, fixture.feeds).outputs['out']
                np.testing.assert_array_equal(result, fixture.expected)
            finally:
                cluster.close()

    def test_every_typed_fixture_composes_through_functional_device_execution(self):
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[n] for n in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        cases = list(corpus())
        expected_ids = [case.identity+'/'+profile for case in cases for profile in ('mini', 'ref')]
        report = {'version': 1, 'passed': False, 'scope': 'typed_onnx_contract_corpus',
                  'expected_case_ids': expected_ids, 'cases': []}
        from hashlib import sha256
        import onnx_contract_cases
        import onnx
        report.update(numpy_version=np.__version__, onnx_version=onnx.__version__,
            oracle_policy='onnx_reference_with_f64_half_exp_log_tanh_v1',
            oracle_helper_sha256=sha256(Path(onnx_contract_cases.__file__).read_bytes()).hexdigest(),
            harness_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        destination = os.environ.get('TSPC_ONNX_CASE_RECEIPT')
        def publish():
            if destination:
                Path(destination).write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')
        publish()
        try:
            for case in cases:
                for profile in ('mini', 'ref'):
                    with self.subTest(case=case.identity, profile=profile), tempfile.TemporaryDirectory() as work:
                        program = import_onnx(case.model)
                        manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile,
                                                                          compilation_mode='functional', chip_budget=3))
                        topology = manifest.topology()
                        cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                               program.weights.__getitem__)
                        try:
                            def forbidden(*args, **kwargs):
                                self.fail('online ONNX reference execution')
                            with patch('onnx.reference.ReferenceEvaluator.run', forbidden):
                                result = cluster.invoke_replica(0, case.feeds)
                            got = result.outputs['out']
                            identity_forward = manifest.data.get('nodes') == []
                            if identity_forward:
                                self.assertEqual(result.cycles, 0)
                            else:
                                self.assertGreater(result.cycles, 0)
                            self.assertEqual(got.dtype, case.expected.dtype)
                            if got.dtype.kind in 'iu': np.testing.assert_array_equal(got, case.expected)
                            else: np.testing.assert_allclose(got, case.expected, rtol=5.e-4, atol=1.e-5)
                            measured = {'id': case.identity+'/'+profile, 'outcome': 'passed',
                                'operator': case.op, 'profile': profile, 'shape': list(got.shape),
                                'dtype': str(got.dtype), 'native_cycles': result.cycles, 'chips': topology['chips'],
                                'execution': 'identity_forward' if identity_forward else 'native_iss'}
                        finally:
                            cluster.close()
                        # A failed close is suppressed by unittest's subTest
                        # context, so record success only after cleanup succeeds.
                        report['cases'].append(measured)
                        publish()
            report['passed'] = [case['id'] for case in report['cases']] == expected_ids
        finally:
            publish()
        self.assertTrue(report['passed'], 'native operator/profile case matrix is incomplete')


class CorpusPublication(unittest.TestCase):
    def test_cleanup_failure_cannot_publish_complete_native_case_coverage(self):
        import io
        from types import SimpleNamespace
        from unittest.mock import Mock

        fixture = SimpleNamespace(identity='publication-control', model=None, feeds={},
                                  expected=np.ones((1,), np.float32), op='Add')
        program = SimpleNamespace(compile=Mock(return_value='unused'), weights={})
        manifest = SimpleNamespace(data={'nodes': [{}]}, topology=lambda: {'chips': 1})
        for cleanup_fails in (False, True):
            with self.subTest(cleanup_fails=cleanup_fails), tempfile.TemporaryDirectory() as work:
                destination = Path(work)/'receipt.json'
                cluster = SimpleNamespace(invoke_replica=Mock(return_value=SimpleNamespace(
                    outputs={'out': fixture.expected}, cycles=1)), close=Mock(
                        side_effect=RuntimeError('injected cleanup failure') if cleanup_fails else None))
                environment = {name: 'unused' for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')}
                environment['TSPC_ONNX_CASE_RECEIPT'] = str(destination)
                with patch.dict(os.environ, environment), \
                     patch(__name__+'.corpus', return_value=[fixture]), \
                     patch('tspc.onnx.import_onnx', return_value=program), \
                     patch('tspc.loader.DeploymentManifest.read', return_value=manifest), \
                     patch('tspc.loader.admit_cluster', return_value=None), \
                     patch('tspc.loader.BundleLoader', return_value=SimpleNamespace(load=lambda *a: cluster)), \
                     patch.object(NativeContractCorpus, '__unittest_skip__', False, create=True):
                    suite = unittest.TestSuite([NativeContractCorpus(
                        'test_every_typed_fixture_composes_through_functional_device_execution')])
                    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
                self.assertEqual(result.wasSuccessful(), not cleanup_fails)
                report = json.loads(destination.read_text())
                self.assertEqual(report['passed'], not cleanup_fails,
                                 'a complete case-ID list cannot hide a cleanup failure')
                self.assertEqual(len(report['cases']), 0 if cleanup_fails else 2)
                self.assertEqual(cluster.close.call_count, 2)


if __name__ == '__main__':
    unittest.main()
