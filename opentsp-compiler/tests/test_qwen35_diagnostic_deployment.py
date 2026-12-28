"""Public index reconstruction checks; native diagnostic qualification is separate."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from qwen35_diagnostic_deployment import restored_prefix


class DiagnosticPrefix(unittest.TestCase):
    def fixture(self, root):
        folder = root/'artifacts'/'template'
        folder.mkdir(parents=True)
        payloads = {'stage.json': json.dumps({'chip': [{'ots': 'stage.ots'}]}).encode(),
                    'stage.ots': b'assembly', 'stage.l1.mlir': b'lowered', 'stage_plan.json': b'{}'}
        for name, payload in payloads.items(): (folder/name).write_bytes(payload)
        return {'artifacts': {f'artifacts/template/{name}': sha256(payload).hexdigest()
                              for name, payload in payloads.items()},
                'templates': {'prefix': {'system_manifest': 'artifacts/template/stage.json',
                    'l1_mlir': 'artifacts/template/stage.l1.mlir', 'stage_plan': 'artifacts/template/stage_plan.json',
                    'tmpl_id': 0, 'sha256': 'a'*64, 'compile_s': 1.,
                    'arg_specs': [['l0_rec', [2, 4], 'f32', 'state']], 'out_specs': [[[2, 4], 'f32']]}},
                'stages': [{'tmpl_key': 'prefix', 'first_layer': 0, 'stage_io': {}, 'sym_remap': {},
                            'dp_rank': 0, 'rack_ids': [0], 'template_id': 0}, {'is_head': True}]}

    def test_restore_preserves_bytes_and_typed_state_matching_without_serialized_ssa_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root, dest = Path(temp)/'parent', Path(temp)/'diagnostic'
            data = self.fixture(root)
            templates, stages, copied = restored_prefix(root, data, dest)
            self.assertEqual(copied, data['artifacts'])
            self.assertEqual(templates['prefix']['out_specs'][0], ([2, 4], 'f32'))
            self.assertIsInstance(templates['prefix']['out_specs'][0], tuple)
            self.assertEqual(stages, [{'tmpl_key': 'prefix', 'first_layer': 0}])
            self.assertIn('stage_io', data['stages'][0])
            self.assertEqual(templates['prefix']['manifest']['chip'][0]['ots'],
                             str(dest/'artifacts/template/stage.ots'))
            for relative, digest in copied.items():
                self.assertEqual(sha256((dest/relative).read_bytes()).hexdigest(), digest)
                self.assertEqual((root/relative).read_bytes(), (dest/relative).read_bytes())

    def test_changed_or_escaping_parent_assembly_cannot_be_reused(self):
        for mutation in ('digest', 'escape'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                root, dest = Path(temp)/'parent', Path(temp)/'diagnostic'
                data = self.fixture(root)
                if mutation == 'digest': (root/'artifacts/template/stage.ots').write_bytes(b'changed')
                else:
                    path = root/'artifacts/template/stage.json'
                    path.write_text(json.dumps({'chip': [{'ots': '../../../outside.ots'}]}))
                    data['artifacts']['artifacts/template/stage.json'] = sha256(path.read_bytes()).hexdigest()
                with self.assertRaises(ValueError): restored_prefix(root, data, dest)


if __name__ == '__main__': unittest.main()
