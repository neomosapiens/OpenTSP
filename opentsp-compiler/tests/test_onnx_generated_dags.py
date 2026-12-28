"""Compatible generated graph coverage and native semantic campaigns."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from onnx_generated_dags import corpus, preserved_case, SHAPES, DTYPES, SEEDS


@contextmanager
def case_workspace(case, profile, report, publish, receipt):
    with tempfile.TemporaryDirectory() as work:
        try:
            yield work
        except Exception as error:
            failure = {'id': case.identity+'/'+profile, 'outcome': 'failed',
                       'error': f'{type(error).__name__}: {error}'}
            if receipt:
                parent = Path(receipt).parent/'failed-generated-dags'
                parent.mkdir(parents=True, exist_ok=True)
                retained = Path(tempfile.mkdtemp(prefix=sha256(failure['id'].encode()).hexdigest()[:12]+'-', dir=parent))
                (retained/'case.onnx').write_bytes(case.model.SerializeToString(deterministic=True))
                np.savez(retained/'feeds.npz', **case.feeds)
                np.savez(retained/'expected.npz', **case.expected)
                (retained/'error.txt').write_text(failure['error']+'\n')
                for path in Path(work).rglob('*'):
                    if path.is_file() and path.suffix in ('.mlir', '.json', '.log'):
                        target = retained/'build'/path.relative_to(work)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)
                failure['retained'] = str(retained)
            report['cases'].append(failure)
            publish()
            raise


class GenerationChecks(unittest.TestCase):
    def test_inventory_determinism_and_import_are_complete(self):
        from tspc.onnx import import_onnx
        fixtures = list(corpus())
        expected = {f'{np.dtype(dtype).name}/{rows}x{width}/seed-{seed}'
                    for rows, width in SHAPES for dtype in DTYPES for seed in SEEDS}
        self.assertEqual(len(fixtures), len(expected))
        self.assertEqual({case.identity for case in fixtures}, expected)
        second = list(corpus())
        for case, again in zip(fixtures, second, strict=True):
            with self.subTest(case=case.identity):
                self.assertEqual(case.model.SerializeToString(), again.model.SerializeToString())
                program = import_onnx(case.model)
                self.assertEqual(set(program.output_names), set(case.expected))
                self.assertGreater(len(program.nodes), 20)
                for name in case.expected:
                    np.testing.assert_array_equal(case.expected[name], again.expected[name])

    def test_preserved_original_failure_case_is_unchanged_and_has_an_independent_oracle(self):
        from onnx.reference import ReferenceEvaluator
        case = preserved_case()
        self.assertEqual(sha256(case.model.SerializeToString(deterministic=True)).hexdigest(),
                         '68359a0aadc64b9907e60db34ca958c66f03879dc7dccac5fe757e47bc28d4c8')
        got = ReferenceEvaluator(case.model).run(None, case.feeds)
        self.assertEqual(set(case.expected), {value.name for value in case.model.graph.output})
        for value, actual in zip(case.model.graph.output, got, strict=True):
            np.testing.assert_array_equal(actual, case.expected[value.name])

    def test_floating_reduction_oracle_is_exact_under_any_reassociation(self):
        for case in corpus():
            values = case.expected['out/concatenated'][3:-3]
            if values.dtype.kind != 'f':
                continue
            denominator = max(float(x).as_integer_ratio()[1] for x in values.flat)
            scaled = values.astype(np.float64)*denominator
            self.assertTrue(np.equal(scaled, np.floor(scaled)).all())
            # All partial sums fit the F32 significand in these common units.
            self.assertLess(np.abs(scaled).sum(axis=-1).max(), 2**24)
            np.testing.assert_array_equal(case.expected['out/reduced'], values.astype(np.float64).sum(-1))
            self.assertEqual(case.expected['out/reduced'].dtype, np.float32)

    def test_failure_preserves_reproduction_and_cannot_be_reported_as_a_pass(self):
        case = next(corpus())
        report, publications = {'cases': []}, []
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(AssertionError, 'injected'):
                with case_workspace(case, 'mini', report, lambda: publications.append(True), Path(root)/'receipt.json') as work:
                    (Path(work)/'lowered.mlir').write_text('source retained')
                    raise AssertionError('injected wrong native output')
            failed = report['cases'][0]
            self.assertEqual(failed['outcome'], 'failed')
            retained = Path(failed['retained'])
            self.assertEqual((retained/'case.onnx').read_bytes(), case.model.SerializeToString(deterministic=True))
            self.assertTrue((retained/'feeds.npz').is_file())
            self.assertTrue((retained/'expected.npz').is_file())
            self.assertEqual((retained/'build/lowered.mlir').read_text(), 'source retained')
            self.assertTrue(publications)

    def test_wrong_graph_edge_or_reference_output_is_detectable(self):
        from copy import deepcopy
        from onnx.reference import ReferenceEvaluator
        fixtures = list(corpus())
        differences = 0
        for case in fixtures:
            altered = deepcopy(case.model)
            # Replace the final numeric join with subtraction while leaving its
            # shapes, names and metadata intact.
            altered.graph.node[12].op_type = 'Sub'
            got = ReferenceEvaluator(altered).run(None, case.feeds)
            differences += any(not np.array_equal(left, right)
                               for left, right in zip(got, case.expected.values(), strict=True))
        self.assertGreaterEqual(differences, len(fixtures)//2)


@unittest.skipUnless(all(os.environ.get(name) for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class NativeGeneratedDags(unittest.TestCase):
    def test_generated_compatible_dags_compile_and_execute_without_model_registration(self):
        from tspc.compilation import file_digest, python_identity
        from tspc.onnx import import_onnx
        from tspc.loader import DeploymentManifest, BundleLoader, admit_cluster
        tools = [os.environ[name] for name in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')]
        fixtures = [*corpus(), preserved_case()]
        expected_ids = [case.identity+'/'+profile for case in fixtures for profile in ('mini', 'ref')]
        report = {'passed': False, 'scope': 'generated_compatible_onnx_dags', 'expected_case_ids': expected_ids,
                  'cases': [], 'python_compiler': python_identity(), 'harness_sha256': file_digest(__file__),
                  'generator_sha256': file_digest(Path(__file__).with_name('onnx_generated_dags.py')),
                  'tools': {str(Path(tool).name): file_digest(tool) for tool in tools}}
        output = os.environ.get('TSPC_GENERATED_DAG_RECEIPT')
        def publish():
            if output: Path(output).write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+'\n')
        publish()
        try:
            for case in fixtures:
                for profile in ('mini', 'ref'):
                    with self.subTest(case=case.identity, profile=profile), case_workspace(case, profile, report, publish, output) as work:
                        program = import_onnx(case.model)
                        manifest = DeploymentManifest.read(program.compile(*tools, work_dir=work, profile=profile,
                                                                           chip_budget=3, compilation_mode='auto'))
                        topology = manifest.topology()
                        cluster = BundleLoader(tools[-1]).load(admit_cluster(manifest, range(topology['chips']), topology),
                                                               program.weights.__getitem__)
                        try:
                            with patch('onnx.reference.ReferenceEvaluator.run', side_effect=AssertionError('host model work')):
                                result = cluster.invoke_replica(0, case.feeds)
                            self.assertGreater(result.cycles, 0)
                            self.assertEqual(set(result.outputs), set(case.expected))
                            errors = {}
                            for name, expected in case.expected.items():
                                got = result.outputs[name]
                                self.assertEqual(got.shape, expected.shape)
                                self.assertEqual(got.dtype, expected.dtype)
                                # Dyadic arithmetic keeps this finite corpus exact
                                # at the chosen source rounding boundaries.
                                np.testing.assert_array_equal(got, expected, err_msg=name)
                                errors[name] = float(np.abs(got.astype(np.float64)-expected).max(initial=0))
                            report['cases'].append({'id': case.identity+'/'+profile, 'outcome': 'passed',
                                'execution': 'native_iss', 'cycles': result.cycles, 'chips': topology['chips'],
                                'onnx_sha256': sha256(case.model.SerializeToString(deterministic=True)).hexdigest(),
                                'execution_kind': manifest.data.get('execution_kind', 'tensor'), 'max_abs_errors': errors})
                            publish()
                        finally: cluster.close()
            report['passed'] = ([case['id'] for case in report['cases']] == expected_ids and
                                all(case['outcome'] == 'passed' for case in report['cases']))
        finally: publish()
        self.assertTrue(report['passed'], 'generated graph campaign is incomplete')


if __name__ == '__main__': unittest.main()
