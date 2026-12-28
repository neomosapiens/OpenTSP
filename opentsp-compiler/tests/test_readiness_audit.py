"""Readiness cannot be inferred from partial, stale, skipped or mislabeled evidence."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True)+'\n')
    return digest(path)


class ReadinessAudit(unittest.TestCase):
    def fixture(self, root):
        from tspc.readiness import CRITERIA
        (root/'source.py').write_text('# Synthetic validator fixture; not readiness evidence.\n')
        candidate = {'version': 1, 'files': {'source.py': digest(root/'source.py')}}
        write(root/'candidate.json', candidate)
        cases = [{'id': kind, 'kind': kind, 'execution': 'actual_engine', 'harness': 'source.py',
                  'harness_sha256': digest(root/'source.py'), 'outcome': 'passed'} for kind in ('positive', 'adverse')]
        facts = {'chips': 16, 'profile': 'declared-profile', 'checkpoint_identity': 'a'*64,
                 'layers': 24, 'vocabulary': 248320, 'actual_iss_chips': 16,
                 'engine': 'actual-engine', 'host_model_numerics': False}
        requirements = {'version': 1, 'criteria': {key: {'cases': [{k: v for k, v in case.items()
                           if k != 'outcome'} for case in cases], 'facts': facts} for key in CRITERIA}}
        write(root/'requirements.json', requirements)
        receipt = {'version': 1, 'kind': 'test_campaign', 'passed': True,
                   'candidate_sha256': digest(root/'candidate.json'),
                   'requirements_sha256': digest(root/'requirements.json'),
                   'counts': {'discovered': 2, 'executed': 2, 'passed': 2, 'skipped': 0, 'errors': 0, 'failures': 0},
                   'cases': cases, 'facts': facts}
        write(root/'receipt.json', receipt)
        audit = {'version': 1, 'candidate_sha256': digest(root/'candidate.json'),
                 'requirements_sha256': digest(root/'requirements.json'),
                 'criteria': {key: {'status': 'verified', 'evidence': [
                     {'path': 'receipt.json', 'sha256': digest(root/'receipt.json')}]} for key in CRITERIA}}
        write(root/'audit.json', audit)
        return audit, receipt

    def evaluate(self, root):
        from tspc.readiness import evaluate_audit
        return evaluate_audit(root/'audit.json', candidate=root/'candidate.json',
                              requirements=root/'requirements.json')

    def test_complete_synthetic_validator_fixture_and_unverified_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audit, _ = self.fixture(root)
            self.assertTrue(self.evaluate(root)['passed'])
            first = next(iter(audit['criteria']))
            audit['criteria'][first]['status'] = 'implemented_unverified'
            write(root/'audit.json', audit)
            result = self.evaluate(root)
            self.assertFalse(result['passed'])
            self.assertIn(first, result['blockers'])

    def test_resealed_bad_receipts_cannot_qualify_readiness(self):
        mutations = [lambda r: r.update(passed='true'),
                     lambda r: r['counts'].update(skipped=1),
                     lambda r: r['counts'].update(discovered=3),
                     lambda r: r['counts'].update(executed=True),
                     lambda r: r['counts'].update(errors=1),
                     lambda r: r['cases'][0].update(outcome='skipped'),
                     lambda r: r['cases'][0].update(execution='static'),
                     lambda r: r['cases'][0].update(harness_sha256='b'*64),
                     lambda r: r['cases'][1].update(id='positive'),
                     lambda r: r.update(candidate_sha256='c'*64),
                     lambda r: r.update(requirements_sha256='d'*64),
                     lambda r: r['facts'].update(chips=15),
                     lambda r: r['facts'].update(chips=True),
                     lambda r: r['facts'].update(layers=1),
                     lambda r: r['facts'].update(profile='larger-profile'),
                     lambda r: r['facts'].update(engine='adapter-stand-in'),
                     lambda r: r['facts'].update(host_model_numerics=True),
                     lambda r: r['facts'].update(checkpoint_identity='e'*64)]
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                audit, receipt = self.fixture(root)
                mutate(receipt)
                new_digest = write(root/'receipt.json', receipt)
                for item in audit['criteria'].values():
                    item['evidence'][0]['sha256'] = new_digest
                write(root/'audit.json', audit)
                result = self.evaluate(root)
                self.assertFalse(result['passed'])
                self.assertTrue(result['blockers'])

    def test_current_files_missing_criteria_scope_reduction_and_path_escape(self):
        for mutation in ('source', 'missing', 'unknown', 'outside', 'missing_file', 'path', 'digest'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                audit, _ = self.fixture(root)
                key = next(iter(audit['criteria']))
                if mutation == 'source': (root/'source.py').write_text('changed\n')
                elif mutation == 'missing': del audit['criteria'][key]
                elif mutation == 'unknown': audit['criteria']['invented'] = deepcopy(audit['criteria'][key])
                elif mutation == 'outside': audit['criteria'][key]['status'] = 'outside_scope'
                elif mutation == 'missing_file': (root/'receipt.json').unlink()
                elif mutation == 'path': audit['criteria'][key]['evidence'][0]['path'] = '../receipt.json'
                elif mutation == 'digest': audit['criteria'][key]['evidence'][0]['sha256'] = 'f'*64
                write(root/'audit.json', audit)
                self.assertFalse(self.evaluate(root)['passed'])

    def test_requirements_need_positive_and_adverse_cases_for_every_fixed_criterion(self):
        for mutation in ('missing', 'empty', 'adverse', 'duplicate'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                audit, receipt = self.fixture(root)
                requirements = json.loads((root/'requirements.json').read_text())
                key = next(iter(requirements['criteria']))
                if mutation == 'missing': del requirements['criteria'][key]
                elif mutation == 'empty': requirements['criteria'][key]['cases'] = []
                elif mutation == 'adverse': requirements['criteria'][key]['cases'].pop()
                else: requirements['criteria'][key]['cases'].append(requirements['criteria'][key]['cases'][0])
                new_digest = write(root/'requirements.json', requirements)
                audit['requirements_sha256'] = receipt['requirements_sha256'] = new_digest
                new_digest = write(root/'receipt.json', receipt)
                for item in audit['criteria'].values(): item['evidence'][0]['sha256'] = new_digest
                write(root/'audit.json', audit)
                self.assertFalse(self.evaluate(root)['passed'])

    def test_malformed_roots_duplicate_json_and_nonfinite_values_fail_closed(self):
        for filename in ('candidate.json', 'requirements.json', 'audit.json', 'receipt.json'):
            for contents in ('null', '[]', '{"version":1,"version":1}', '{"value":NaN}'):
                with self.subTest(file=filename, data=contents), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    audit, _ = self.fixture(root)
                    (root/filename).write_text(contents)
                    if filename == 'receipt.json':
                        for item in audit['criteria'].values():
                            item['evidence'][0]['sha256'] = digest(root/filename)
                        write(root/'audit.json', audit)
                    self.assertFalse(self.evaluate(root)['passed'])

    def test_cli_invalidates_earlier_success_before_missing_input_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root/'result.json', {'passed': True})
            result = subprocess.run([sys.executable, '-O', '-m', 'tspc.readiness',
                '--audit', str(root/'missing-audit'), '--candidate', str(root/'missing-candidate'),
                '--requirements', str(root/'missing-requirements'), '--out', str(root/'result.json')],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIs(json.loads((root/'result.json').read_text())['passed'], False)

    def test_symlink_loop_in_input_cannot_leave_an_earlier_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            (root/'audit.json').unlink()
            (root/'audit.json').symlink_to('audit.json')
            write(root/'result.json', {'passed': True})
            result = subprocess.run([sys.executable, '-m', 'tspc.readiness',
                '--audit', str(root/'audit.json'), '--candidate', str(root/'candidate.json'),
                '--requirements', str(root/'requirements.json'), '--out', str(root/'result.json')],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIs(json.loads((root/'result.json').read_text())['passed'], False)
            self.assertFalse(self.evaluate(root)['passed'])

    def test_cli_refuses_output_aliasing_an_input_without_clobbering_evidence(self):
        for name in ('audit.json', 'candidate.json', 'requirements.json'):
            with self.subTest(input=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                self.fixture(root)
                previous = (root/name).read_bytes()
                result = subprocess.run([sys.executable, '-m', 'tspc.readiness',
                    '--audit', str(root/'audit.json'), '--candidate', str(root/'candidate.json'),
                    '--requirements', str(root/'requirements.json'), '--out', str(root/name)],
                    capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual((root/name).read_bytes(), previous)

    def test_weak_requirements_cannot_replace_actual_execution_or_full_workload_facts(self):
        for mutation in ('static_only', 'adapter_only', 'no_facts', 'chip_budget', 'host_compute'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                audit, receipt = self.fixture(root)
                required = json.loads((root/'requirements.json').read_text())
                if mutation in ('static_only', 'adapter_only'):
                    for criterion in required['criteria'].values():
                        for case in criterion['cases']:
                            case['execution'] = 'static' if mutation == 'static_only' else 'iss'
                elif mutation == 'no_facts': required['criteria']['full_workload']['facts'] = {}
                elif mutation == 'chip_budget':
                    required['criteria']['full_workload']['facts'].pop('actual_iss_chips')
                else: required['criteria']['full_workload']['facts']['host_model_numerics'] = True
                value = write(root/'requirements.json', required)
                audit['requirements_sha256'] = receipt['requirements_sha256'] = value
                value = write(root/'receipt.json', receipt)
                for item in audit['criteria'].values(): item['evidence'][0]['sha256'] = value
                write(root/'audit.json', audit)
                self.assertFalse(self.evaluate(root)['passed'])


if __name__ == '__main__':
    unittest.main()
