"""Regression checks for the boundary between deployment metadata and compiled state."""
import hashlib
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tspc.loader import AdmissionError, DeploymentManifest, admit_cluster


class BundleAdmissionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.topology = {"chips": 2, "links": [{"a": [0, 0], "b": [1, 0]}]}
        self.data = {
            "version": 1, "contract_version": "0.1", "profile": "ref", "rows": 1, "groups": 1,
            "slots": 32, "state_slots": 0, "page_size": 16, "capacity": {}, "dp_replicas": 1,
            "model_id": "test", "weight_dtype": "f16", "input_mode": "hidden_states",
            "output_mode": "full_logits", "executes": [], "layers": 1, "vocab_size": 4,
            "topology": "topology.json",
            "templates": {"t": {
                "tmpl_id": 0, "chips": 1, "system_manifest": "stage.json",
                "l1_mlir": "stage.l1.mlir", "stage_plan": "stage_plan.json",
                "arg_specs": [["x", [1, 4], "f32", "runtime"]], "out_specs": [[[1, 4], "f32"]],
            }},
            "stages": [{"dp_rank": 0, "stage_id": 0, "phys_chips": [0], "tmpl_key": "t",
                        "template_id": 0, "sym_remap": {},
                        "stage_io": {"in_keys": ["arg:x"], "out_keys": ["out:0"], "out_returns": [0]}}],
            "boundaries": [],
        }
        self.system = {
            "chips": 1, "chip": [{"ots": "stage.ots", "pools": [{"sym": "kv", "rows": 32, "cols": 4}],
                                   "runtime": [{"kind": "vmap", "sym": "kv", "row": 0}]}],
            "machine": {"profile": "ref"}, "topology": [],
            "state_layout": {"version": 1, "machine_profile": "ref", "vl": 320, "tensors": [{
                "origin": "kv", "logical_shape": [32, 1, 4], "placements": [{
                    "storage": "kv_pool", "chip": 0, "sym": "kv", "rows": 32, "cols": 4,
                    "slot_start": 0, "slot_count": 32, "total_slots": 32,
                    "head_start": 0, "head_count": 1, "total_heads": 1, "head_dim": 4,
                }],
            }]},
        }
        self.write_json("topology.json", self.topology)
        self.write_json("stage_plan.json", {"profile": "ref", "version": 1, "rows": 1,
                                            "meshes": [{"name": "m"}], "stages": [{"id": 0}]})
        (self.root / "stage.ots").write_text("compiled assembly")
        (self.root / "stage.l1.mlir").touch()

    def write_json(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def admit(self):
        self.write_json("stage.json", self.system)
        return admit_cluster(DeploymentManifest(self.root, self.data), [0], self.topology)

    def test_caller_allocation_requires_unique_nonnegative_integer_chip_ids(self):
        expected = self.admit().manifest.data
        manifest = DeploymentManifest(self.root, self.data)
        self.assertEqual(admit_cluster(manifest, iter([0]), self.topology).manifest.data, expected)
        for chips in ([False], [0.0], [0, 0], [], [-1]):
            with self.subTest(chips=chips), self.assertRaises(AdmissionError):
                admit_cluster(manifest, chips, self.topology)

    def test_shared_template_does_not_require_decoder_precision_metadata(self):
        from tspc import loader, machine
        from tspc.quantization import QuantizationSpec
        self.system['state_layout']['tensors'] = []
        self.write_json('stage.json', self.system)
        bundle = DeploymentManifest(self.root, {'artifact_kind': 'collective', 'rows': 1, 'page_size': 16})
        template, config = self.data['templates']['t'], machine.load('ref')
        with self.assertRaises(TypeError):
            loader._load_template(bundle, template, config)
        loaded = loader._load_template(bundle, template, config, quantization=None)
        self.assertEqual(loaded.arg_specs, template['arg_specs'])
        policy = QuantizationSpec()
        precision = policy.to_json()
        with self.assertRaisesRegex(AdmissionError, 'compiled precision'):
            loader._load_template(bundle, template, config, quantization=policy)
        self.system.update(quantization=precision, quantized_projection_count=1, quantized_integer_mxm_count=1)
        self.write_json('stage.json', self.system)
        plan = json.loads((self.root/'stage_plan.json').read_text())
        plan.update(weight_dtype='w4a8', quantization=precision)
        self.write_json('stage_plan.json', plan)
        loader._load_template(bundle, template, config, quantization=policy)
        with self.assertRaisesRegex(AdmissionError, 'precision|quantization'):
            loader._load_template(bundle, template, config, quantization=None)
        self.system.pop('quantization')
        self.write_json('stage.json', self.system)
        with self.assertRaisesRegex(AdmissionError, 'precision|quantization'):
            loader._load_template(bundle, template, config, quantization=None)
        self.system['quantization'] = {**precision, 'group_axis': True}
        self.write_json('stage.json', self.system)
        with self.assertRaisesRegex(AdmissionError, 'compiled precision'):
            loader._load_template(bundle, template, config, quantization=policy)
        self.system['quantization'] = precision
        self.write_json('stage.json', self.system)
        plan['quantization'] = {**precision, 'version': True}
        self.write_json('stage_plan.json', plan)
        with self.assertRaisesRegex(AdmissionError, 'PlanSpec precision'):
            loader._load_template(bundle, template, config, quantization=policy)
        plan['quantization'] = {**precision, 'group_size': 8}
        self.write_json('stage_plan.json', plan)
        with self.assertRaisesRegex(AdmissionError, 'PlanSpec precision'):
            loader._load_template(bundle, template, config, quantization=policy)
        self.data.pop('weight_dtype')
        with self.assertRaisesRegex(AdmissionError, 'weight_dtype'):
            self.admit()

    def test_native_template_versions_and_geometry_require_integers(self):
        from copy import deepcopy
        from tspc import loader, machine
        plan = json.loads((self.root/'stage_plan.json').read_text())
        mutations = [('system', ('version',), value) for value in (True, 1.0)]
        mutations += [('system', ('chips',), value) for value in (True, 1.0)]
        mutations += [('system', ('state_layout', 'version'), value) for value in (True, 1.0)]
        mutations.append(('system', ('state_layout', 'vl'), 320.0))
        mutations += [('plan', ('rows',), value) for value in (True, 1.0)]
        mutations.append(('plan', ('page_size',), 16.0))
        for target, path, value in mutations:
            with self.subTest(target=target, path=path, value=repr(value)):
                system, stage_plan = deepcopy(self.system), deepcopy(plan)
                current = system if target == 'system' else stage_plan
                for key in path[:-1]: current = current[key]
                current[path[-1]] = value
                self.write_json('stage.json', system)
                self.write_json('stage_plan.json', stage_plan)
                with self.assertRaises(AdmissionError):
                    loader._load_template(DeploymentManifest(self.root, self.data),
                        self.data['templates']['t'], machine.load('ref'), quantization=None)

    def test_reports_slot_capacity_from_compiled_state(self):
        self.admit()
        self.data["slots"] = self.data["capacity"]["context"] = 64
        with self.assertRaisesRegex(AdmissionError, "compiled.*capacity|compiled.*slots"):
            self.admit()

    def test_requires_capabilities_before_provisioning(self):
        self.data['contract_version'] = '0.2'
        self.data['required_capabilities'] = ['static_schedule', 'decoder_batch']
        self.admit()
        for required in (['unknown_feature'], ['named_tensor_io'], ['static_schedule', 'static_schedule'], 'static_schedule'):
            self.data['required_capabilities'] = required
            with self.assertRaisesRegex(AdmissionError, 'capabilities'):
                self.admit()

    def test_tensor_signature_matches_compiled_inputs_and_outputs(self):
        self.data.update(contract_version='0.2', execution_kind='tensor', tensor_signature={
            'inputs': [{'name': 'x', 'shape': [2, 2], 'dtype': 'f32'}],
            'outputs': [{'name': 'y', 'shape': [4], 'dtype': 'f32'}],
        })
        self.admit()
        self.data['tensor_signature']['inputs'][0]['shape'] = [5]
        with self.assertRaisesRegex(AdmissionError, 'compiled inputs'):
            self.admit()
        self.data['tensor_signature']['inputs'][0]['shape'] = [4]
        self.data['tensor_signature']['outputs'][0]['shape'] = [5]
        with self.assertRaisesRegex(AdmissionError, 'compiled results'):
            self.admit()

    def test_tensor_signature_resolves_canonical_argument_names(self):
        self.data.update(contract_version='0.2', execution_kind='tensor', tensor_signature={
            'inputs': [{'name': 'x', 'shape': [2, 2], 'dtype': 'f32'}],
            'outputs': [{'name': 'y', 'shape': [4], 'dtype': 'f32'}],
        })
        self.data['templates']['t']['arg_specs'][0][0] = 'stage_in_0'
        self.data['stages'][0]['sym_remap'] = {'stage_in_0': 'x'}
        self.admit()

    def test_extended_contract_semantics_cannot_claim_legacy_version(self):
        for field, value in (('execution_kind', 'tensor'), ('required_capabilities', ['static_schedule'])):
            with self.subTest(field=field):
                self.data[field] = value
                with self.assertRaisesRegex(AdmissionError, 'need contract 0.2'):
                    self.admit()
                self.data.pop(field)

    def test_declared_addressing_cannot_hide_compiled_token_pool(self):
        self.data["stages"][0]["state_addressing"] = {"kv": {"granularity": "explicit"}}
        self.data["slots"] = 64
        for has_binding in (False, True):
            with self.subTest(has_binding=has_binding):
                if has_binding:
                    self.system["arg_listing"] = [["slots", "0"]]
                    self.system["chip"][0]["runtime"][0]["arg"] = 0
                with self.assertRaisesRegex(AdmissionError, "compiled.*token"):
                    self.admit()

    def test_context_cannot_exceed_usable_slots(self):
        self.data["capacity"]["context"] = 64
        with self.assertRaisesRegex(AdmissionError, "context capacity"):
            self.admit()

    def test_rejects_holes_in_physical_kv_slot_coverage(self):
        placement = self.system["state_layout"]["tensors"][0]["placements"][0]
        placement.update(slot_count=31, rows=31)
        self.system["chip"][0]["pools"][0]["rows"] = 31
        with self.assertRaisesRegex(AdmissionError, "compiled.*capacity|compiled.*slots"):
            self.admit()

    def test_rejects_machine_skew_before_provisioning(self):
        self.system["state_layout"]["vl"] = 128
        with self.assertRaisesRegex(AdmissionError, "lane width"):
            self.admit()
        self.system["state_layout"]["vl"] = 320
        self.system["machine"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(AdmissionError, "machine.*digest"):
            self.admit()

    def test_admitted_metadata_cannot_be_changed_through_public_results(self):
        admission = self.admit()
        self.data["stages"][0]["phys_chips"][0] = 1
        admission.manifest.data["stages"][0]["phys_chips"][0] = 1
        admission.templates["t"].manifest["chip"][0]["ots"] = "different.ots"
        self.assertEqual(admission.manifest.data["stages"][0]["phys_chips"], [0])
        self.assertEqual(admission.templates["t"].manifest["chip"][0]["ots"], str(self.root / "stage.ots"))

    def test_rejects_changed_indexed_artifact_before_loading(self):
        self.write_json("stage.json", self.system)
        self.data["artifacts"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()
        }
        self.admit()
        (self.root / "stage.ots").write_text("different assembly")
        with self.assertRaisesRegex(AdmissionError, "artifact digest"):
            self.admit()

    def test_binds_legacy_assembly_at_admission(self):
        import tspc
        from tspc.loader import BundleLoader
        admission = self.admit()
        (self.root / "stage.ots").write_text("different assembly")
        # Admission's artifact check must precede the assembly side effect. An
        # assembly sentinel keeps this boundary test runnable without the SDK.
        assemble = Mock(side_effect=AssertionError("assembly must not be reached"))
        binding = SimpleNamespace(assemble=assemble)
        with patch.dict(sys.modules, {"tspc.iss": binding}), patch.object(tspc, "iss", binding, create=True):
            with self.assertRaisesRegex(AdmissionError, "artifact digest"):
                BundleLoader("ots-asm")._assemble(admission.manifest, admission.templates["t"])
        assemble.assert_not_called()


class StateStorageAdmission(unittest.TestCase):
    def test_semantic_storage_and_sequence_stride_must_agree(self):
        from copy import deepcopy
        from tspc.loader import _validate_state_addressing
        data = {'slots': 16, 'state_slots': 2, 'page_size': 4, 'profile': 'mini'}
        placement = {'sym': 'memory', 'storage': 'kv_pool', 'chip': 0,
                     'rows': 3, 'cols': 4, 'slot_start': 0, 'slot_count': 3, 'total_slots': 3,
                     'head_start': 0, 'head_count': 1, 'total_heads': 1, 'head_dim': 4}
        system = {'chip': [{'runtime': [], 'pools': [{'sym': 'memory', 'rows': 3, 'cols': 4}]}],
                  'state_layout': {'vl': 16, 'tensors': [{'origin': 'memory', 'kind': 'state_dim',
                      'logical_shape': [3, 4], 'placements': [placement]}]}}
        cases = [system]
        wrong_kind = deepcopy(system)
        wrong_kind['state_layout']['tensors'][0]['kind'] = 'kv_pool'
        wrong_kind['state_layout']['tensors'][0]['placements'][0].update(storage='spool', stride=1)
        cases.append(wrong_kind)
        wrong_stride = deepcopy(wrong_kind)
        wrong_stride['state_layout']['tensors'][0].update(kind='state_dim', logical_shape=[3, 19])
        wrong_stride['state_layout']['tensors'][0]['placements'][0].update(cols=16)
        cases.append(wrong_stride)
        unknown_kind = deepcopy(wrong_kind)
        unknown_kind['state_layout']['tensors'][0]['kind'] = 'future_state'
        cases.append(unknown_kind)
        for index, manifest in enumerate(cases):
            with self.subTest(index=index), self.assertRaisesRegex(AdmissionError, 'state layout'):
                _validate_state_addressing(data, {}, manifest)

    def test_valid_sequence_shape_matches_physical_layout(self):
        from tspc.loader import _validate_state_addressing
        data = {'slots': 16, 'state_slots': 2, 'page_size': 4, 'profile': 'mini'}
        for width in (4, 19):
            with self.subTest(width=width):
                stride = (width + 15) // 16
                placement = {'sym': 'memory', 'storage': 'spool', 'chip': 0,
                             'rows': 3*stride, 'cols': min(16, width), 'stride': stride}
                system = {'chip': [{'runtime': []}], 'state_layout': {'vl': 16, 'tensors': [
                    {'origin': 'memory', 'kind': 'state_dim', 'logical_shape': [3, width],
                     'placements': [placement]}]}}
                stage = {}
                _validate_state_addressing(data, stage, system)
                self.assertEqual(stage['state_addressing']['memory'], {'granularity': 'sequence'})


if __name__ == "__main__":
    unittest.main()
