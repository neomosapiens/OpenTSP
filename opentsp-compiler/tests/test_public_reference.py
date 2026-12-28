"""Packaged public reference consistency without optional/native dependencies."""
import json
from importlib.resources import files
from pathlib import Path
import re
import unittest

from tspc.driver import DEVICE_PROTOCOL


PACKAGE = Path(str(files('tspc')))
DOCS = PACKAGE / 'docs'
TESTS = Path(__file__).resolve().parent


class PublicReference(unittest.TestCase):
    def test_all_relative_document_links_resolve(self):
        self.assertTrue(DOCS.is_dir(), f"missing docs directory: {DOCS}")
        sources = sorted(DOCS.rglob("*.md"))
        self.assertTrue(sources, f"no markdown documents found under {DOCS}")
        for source in sources:
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.strip(), f"empty markdown document: {source}")
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                if "://" in target:
                    continue
                with self.subTest(source=source.relative_to(DOCS).as_posix(), target=target):
                    path, _, anchor = target.partition('#')
                    file = source.parent/path if path else source
                    self.assertTrue(file.is_file())
                    if anchor and file.suffix == '.md':
                        headings = re.findall(r'^#+ (.+)$', file.read_text(encoding="utf-8"), re.M)
                        self.assertIn(anchor, {re.sub(r'[^\w -]', '', h.lower()).replace(' ', '-') for h in headings})

    def test_support_inventory_has_constraints_and_real_entry_points(self):
        data = json.loads((DOCS / "support.json").read_text())
        self.assertEqual(data["inventory_version"], 1)
        required = set(('''            named_f32_tensors selected_elementwise divide_sqrt resident_dot
            shape_and_constants static_pad_reverse static_convolution_pooling aten_static_windows
            constant_index_gather reductions decoder_composites static_collectives
            profiles outside_release_scope sequence_state_semantics tile_half_select
            general_dot_normalization selected_nondecoder_kernels bounded_shape_families pretrained_gpt2_fixed_corpus
            actual_sdk_vllm i32_tensor_data functional_tensor_graph onnx_standard_functions''').split())
        self.assertEqual({entry['id'] for entry in data['entries']}, required)
        from tspc.onnx_contract import signatures
        self.assertEqual(json.loads((DOCS/'onnx-opset18.json').read_text()), signatures())
        ids = [entry["id"] for entry in data["entries"]]
        self.assertEqual(len(ids), len(set(ids)))
        fields = {"source_ops", "legalized_ops", "dtype_by_role", "shape_constraints",
                  "layout_constraints", "profile_constraints", "numerical_policy",
                  "evidence_level", "test_entry_points"}
        for entry in data["entries"]:
            with self.subTest(entry=entry["id"]):
                self.assertTrue(fields <= entry.keys())
                for field in fields:
                    if entry['id'] == 'outside_release_scope' and field in (
                            'legalized_ops', 'dtype_by_role', 'test_entry_points'):
                        continue
                    value = entry[field]
                    self.assertTrue(value.strip() if isinstance(value, str) else value, field)
                    if isinstance(value, dict):
                        self.assertTrue(all(k.strip() and v for k, v in value.items()))
                    if isinstance(value, list):
                        self.assertTrue(all(isinstance(v, str) and v.strip() for v in value))
                for command in entry["test_entry_points"]:
                    relative = command.split()[0]
                    if relative.startswith('tests/'):
                        target = TESTS / relative.removeprefix('tests/')
                    else:
                        self.assertTrue(relative.startswith('tspc/'), command)
                        target = PACKAGE / relative.removeprefix('tspc/')
                    self.assertTrue(target.is_file(), command)

    def test_schema_references_and_contract_constants(self):
        schemas = {p.name: json.loads(p.read_text()) for p in (DOCS / "schemas").glob("*.json")}
        self.assertGreaterEqual(len(schemas), 3)

        def refs(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key == "$ref" and not item.startswith("#"):
                        self.assertIn(item.split("#")[0], schemas)
                    refs(item)
            elif isinstance(value, list):
                for item in value:
                    refs(item)

        for schema in schemas.values():
            self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
            refs(schema)
        props = schemas["deployment-v1.schema.json"]["properties"]
        self.assertEqual(props["version"]["const"], 1)
        self.assertEqual(set(props["contract_version"]["enum"]), {"0.1", "0.2"})
        self.assertEqual(set(props["execution_kind"]["enum"]), {"decoder", "tensor"})

    def test_driver_descriptor_matches_published_schema(self):
        schema = json.loads((DOCS / "schemas/driver-capabilities-v1.schema.json").read_text())
        self.assertTrue(set(schema["required"]) <= DEVICE_PROTOCOL.keys())
        for field, spec in schema["properties"].items():
            if "const" in spec:
                self.assertEqual(DEVICE_PROTOCOL[field], spec["const"])
        methods = {item["contains"]["const"] for item in schema["properties"]["methods"]["allOf"]}
        self.assertEqual(set(DEVICE_PROTOCOL["methods"]), methods)
        # The descriptor is deliberately metadata, not device attestation.
        self.assertIn("reference descriptor", schema["$comment"])


if __name__ == "__main__":
    unittest.main()
