"""Whole-deployment claims require loaded stages, state checks and repeated steps."""
from copy import deepcopy
import hashlib
import unittest
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from full_deployment_check import forged_receipts, read_expectation, validate_complete_evidence


def _make_valid_report(*, chips=289, stages=37, steps=3, stateful_stages=36, states_per_stage=2):
    fingerprints = [
        hashlib.sha256(f'stage-weight-{sid}'.encode()).hexdigest()
        for sid in range(stages)
    ]
    records = []
    for step in range(steps):
        prev_sha = None
        for sid in range(stages):
            if chips == 289 and stages == 37:
                phys = list(range(8 * sid, 8 * (sid + 1))) if sid < 36 else [288]
            else:
                phys = [sid]
            out_sha = hashlib.sha256(f'out-{step}-{sid}'.encode()).hexdigest()
            sc = states_per_stage if sid < stateful_stages else 0
            records.append({
                'step': step,
                'stage_id': sid,
                'phys_chips': phys,
                'weight_fingerprint': fingerprints[sid],
                'output_compared': True,
                'output_sha256': out_sha,
                'input_source': 'external' if sid == 0 else 'predecessor_device_output',
                'predecessor_stage_id': None if sid == 0 else sid - 1,
                'predecessor_output_sha256': prev_sha,
                'state_comparisons': sc,
                'cycles': 1000,
            })
            prev_sha = out_sha
    return {
        'chips': chips,
        'stages': stages,
        'steps': steps,
        'loaded_stages': stages,
        'stage_executions': stages * steps,
        'stage_output_comparisons': stages * steps,
        'state_comparisons': stateful_stages * states_per_stage * steps,
        'device_cycles': stages * steps * 1000,
        'weight_fingerprints': fingerprints,
        'instance_records': records,
        'boundary_transport': 'host_mediated',
        'hardware_rack_crossings': 0,
        'persistent_state_verified': True,
        'distinct_stage_weights': True,
        'relocated_bundle': True,
        'full_deployment_execution': True,
        'passed': True,
    }


def _expectation(**changes):
    from tspc.evidence import DeploymentExpectation

    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()
    return DeploymentExpectation(**{**dict(
        placement=tuple(tuple(range(8 * s, 8 * s + 8)) for s in range(36)) + ((288,),),
        weight_fingerprints=tuple(sha(f'stage-weight-{s}') for s in range(37)),
        state_tensors=(2,) * 36 + (0,),
        stage_cycles=(1000,) * 37,
        output_sha256=tuple(tuple(sha(f'out-{step}-{s}') for s in range(37)) for step in range(3))), **changes})


class FullDeploymentEvidence(unittest.TestCase):
    def test_accepts_actual_repeated_loaded_deployment_evidence(self):
        report = _make_valid_report()
        validate_complete_evidence(report, required_chips=289, expected=_expectation())

    def test_refuses_self_consistent_forgeries(self):
        import json
        from tspc.evidence import DeploymentExpectation
        report, expected = _make_valid_report(), _expectation()
        self.assertEqual(DeploymentExpectation.from_dict(json.loads(json.dumps(expected.to_dict()))), expected)
        names = []
        for name, forged in forged_receipts(report):
            names.append(name)
            with self.subTest(name), self.assertRaises(ValueError):
                validate_complete_evidence(forged, required_chips=289, expected=expected)
        self.assertEqual(len(names), 6)
        with self.assertRaisesRegex(ValueError, 'cannot certify itself'):
            validate_complete_evidence(report, required_chips=289, expected=None)

    def test_hardware_transport_joins_verified_routes(self):
        hop = dict(from_chip=0, from_link=11, to_chip=256, to_link=11, from_rack=0, to_rack=1)
        expected = _expectation(hardware_transfers=(hop,))
        report = _make_valid_report()
        with self.assertRaises(ValueError):
            validate_complete_evidence(report, required_chips=289, expected=expected)
        report.update(boundary_transport='hardware_c2c', cross_rack_transfers=[hop], hardware_rack_crossings=1)
        validate_complete_evidence(report, required_chips=289, expected=expected)
        for change in (dict(cross_rack_transfers=[None]), dict(cross_rack_transfers=[dict(hop, to_link=12)]),
                       dict(hardware_rack_crossings=0), dict(cross_rack_transfers=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_complete_evidence(dict(report, **change), required_chips=289, expected=expected)
        with self.assertRaises(ValueError):
            validate_complete_evidence(report, required_chips=289, expected=_expectation())

    def test_refuses_template_only_skipped_incomplete_or_single_step_claims(self):
        base = _make_valid_report()
        for key, value in (('loaded_stages', 2), ('stage_executions', 2),
                           ('stage_output_comparisons', 110), ('steps', 1),
                           ('state_comparisons', 0), ('state_comparisons', 1),
                           ('persistent_state_verified', False),
                           ('distinct_stage_weights', False), ('relocated_bundle', False),
                           ('full_deployment_execution', False), ('passed', False),
                           ('chips', 288), ('skipped', ['stage_0']),
                           ('rack_crossings', 1), ('hardware_rack_crossings', 1)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                bad = deepcopy(base)
                bad[key] = value
                validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        # Per-instance negative controls:
        with self.subTest(case='missing_instance_records'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            del bad['instance_records']
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        with self.subTest(case='omitted_instance_record'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            bad['instance_records'] = bad['instance_records'][:-1]
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        with self.subTest(case='duplicate_step_stage_id'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            bad['instance_records'][-1] = deepcopy(bad['instance_records'][0])
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        with self.subTest(case='wrong_physical_chip_union'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            for rec in bad['instance_records']:
                if rec['stage_id'] == 36:
                    rec['phys_chips'] = [0]
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        with self.subTest(case='duplicate_weight_fingerprint'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            bad['weight_fingerprints'][1] = bad['weight_fingerprints'][0]
            for rec in bad['instance_records']:
                if rec['stage_id'] == 1:
                    rec['weight_fingerprint'] = bad['weight_fingerprints'][0]
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        with self.subTest(case='reference_input_source'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            bad['instance_records'][1]['input_source'] = 'reference'
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        with self.subTest(case='tampered_predecessor_digest'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            bad['instance_records'][1]['predecessor_output_sha256'] = '0' * 64
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())

        with self.subTest(case='missing_boundary_transport'), self.assertRaises(ValueError):
            bad = deepcopy(base)
            del bad['boundary_transport']
            validate_complete_evidence(bad, required_chips=289, expected=_expectation())


@unittest.skipUnless(all(os.environ.get(k) for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')),
                     'requires native compiler and ISS')
class LoadedDeployment(unittest.TestCase):
    def test_loaded_stage_outputs_state_and_adverse_output_control(self):
        from full_deployment_check import qualify_loaded_deployment
        import opentsp_models
        from tspc import staged
        from tspc.loader import BundleLoader
        from opentsp_models.spec import ModelSpec
        spec = ModelSpec(family='llama', layers=2, hidden=32, heads=2, kv_heads=2,
                         head_dim=16, ffn=64, vocab=32, max_positions=64,
                         norm='rmsnorm', norm_eps=1e-6, positions='rope',
                         rope_theta=10000., mlp='swiglu', tied_head=False)
        provider = opentsp_models.ModelLayers.from_spec('dense', spec, weight_dtype='fp8')
        plan = dict(version=1, profile='ref', meshes=[
            dict(name=f'm{i}', axes=[dict(name='tp', size=1)], chips=[i]) for i in range(2)],
            stages=[dict(id=i, mesh=f'm{i}', mode='explicit', first_layer=i, end_layer=i+1,
                         shared_head=(i == 1)) for i in range(2)])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            compiled = staged.compile_plan_compositional(provider, plan, os.environ['TSPC_OPT'],
                os.environ['TSPC_SCHED'], os.environ['OTS_ASM'], slots=32, work_dir=root/'build')
            report = qualify_loaded_deployment(compiled['deployment_manifest'], os.environ['OTS_ASM'],
                                               work_dir=root/'good', steps=3, required_chips=2)
            self.assertEqual(report['stage_executions'], 6)
            self.assertEqual(len(report['instance_records']), 6)
            stage1_recs = [r for r in report['instance_records'] if r['stage_id'] == 1]
            self.assertTrue(all(r['input_source'] == 'predecessor_device_output' for r in stage1_recs))
            self.assertGreater(report['state_comparisons'], 0)
            validate_complete_evidence(report, required_chips=2,
                                       expected=read_expectation(root/'good/expectation.json'))

            original_load = BundleLoader.load
            def corrupted(loader, *args, **kwargs):
                cluster = original_load(loader, *args, **kwargs)
                stage = cluster.replicas[0].program.stages[0].runtime
                original_step = stage.step
                def wrong(*args, **kwargs):
                    outputs, cycles = original_step(*args, **kwargs)
                    outputs[0] = outputs[0] + 1
                    return outputs, cycles
                stage.step = wrong
                return cluster
            with patch.object(BundleLoader, 'load', corrupted), self.assertRaisesRegex(AssertionError, 'stage'):
                qualify_loaded_deployment(compiled['deployment_manifest'], os.environ['OTS_ASM'],
                                          work_dir=root/'bad', steps=3, required_chips=2)

            def bad_cleanup(loader, *args, **kwargs):
                cluster = original_load(loader, *args, **kwargs)
                original_close = cluster.close
                def fail_close():
                    original_close()
                    raise RuntimeError('intentional cleanup failure')
                cluster.close = fail_close
                return cluster
            import json
            with patch.object(BundleLoader, 'load', bad_cleanup), self.assertRaisesRegex(RuntimeError, 'cleanup failure'):
                qualify_loaded_deployment(compiled['deployment_manifest'], os.environ['OTS_ASM'],
                                          work_dir=root/'cleanup', steps=3, required_chips=2)
            self.assertFalse(json.loads((root/'cleanup/evidence.json').read_text())['passed'])


if __name__ == '__main__':
    unittest.main()
