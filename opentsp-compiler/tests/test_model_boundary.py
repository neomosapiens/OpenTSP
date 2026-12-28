"""The compiler and the planner know no model: a model enters through tspc.workloads only."""
import ast
import importlib.util
from pathlib import Path
import re
import unittest

import sys

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from tspc_layout import candidate_site_root  # noqa: E402
FAMILIES = re.compile(r"gpt-?2|llama|mistral|mixtral|gemma|qwen|kimi|deepseek|engram", re.I)
HAS_TORCH = importlib.util.find_spec("torch") is not None


class Boundary(unittest.TestCase):
    def test_no_code_of_the_compiler_names_a_model(self):
        files = sorted((candidate_site_root(TESTS) / "tspc").glob("*.py"))
        self.assertGreater(len(files), 50)
        for path in files:
            tree = ast.parse(path.read_text())
            comments = {id(node.body[0].value) for node in ast.walk(tree)
                        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body
                        and isinstance(node.body[0], ast.Expr)}
            for node in ast.walk(tree):
                names = [getattr(node, field, None) for field in ("id", "attr", "name", "arg", "module")]
                if isinstance(node, ast.Constant) and id(node) not in comments:
                    names.append(node.value)
                for name in names:
                    if isinstance(name, str):
                        self.assertIsNone(FAMILIES.search(name), f"{path.name}:{getattr(node, 'lineno', 0)}: {name[:80]}")

    def test_the_compiler_does_not_import_the_models(self):
        files = sorted((candidate_site_root(TESTS) / "tspc").glob("*.py"))
        self.assertGreater(len(files), 50)
        for path in files:
            for node in ast.walk(ast.parse(path.read_text())):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                self.assertFalse([m for m in modules if m.split(".")[0] == "opentsp_models"], path.name)

    def test_splits(self):
        from tspc.workloads import Split
        degrees = [1, 2, 4, 8, 16]
        self.assertEqual([d for d in degrees if Split(4).allows(d)], [1, 2, 4])
        self.assertEqual([d for d in degrees if Split(4, shared=True).allows(d)], degrees)
        self.assertEqual([d for d in degrees if Split(4, 8).allows(d)], [1, 2, 4, 8])
        self.assertEqual([d for d in degrees if Split(6, shared=True).allows(d)], [1, 2])

    def test_a_provider_is_loaded_by_name(self):
        import sys
        import tempfile
        from tspc import plan_cli

        with tempfile.TemporaryDirectory() as tmp:
            mod_name = "_tspc_test_boundary_provider"
            Path(tmp, f"{mod_name}.py").write_text(
                "from types import SimpleNamespace\n"
                "def open_provider(model, **options):\n"
                "    return SimpleNamespace(model=model, **options)\n"
            )
            sys.path.insert(0, tmp)
            self.addCleanup(sys.path.remove, tmp)
            self.addCleanup(sys.modules.pop, mod_name, None)
            sentinel = object()
            opened = plan_cli.load_provider(f"{mod_name}:open_provider", sentinel, dict(layers=2, extra=[1]))
            self.assertIs(opened.model, sentinel)
            self.assertEqual((opened.layers, opened.extra), (2, [1]))
        self.assertEqual(plan_cli._option("deep=true"), ("deep", True))
        self.assertEqual(plan_cli._option("name=plain text"), ("name", "plain text"))
        self.assertEqual(plan_cli._option("raw={not json"), ("raw", "{not json"))
        # Genuine non-JSON object/dataclass passed through kwargs stays intact as an object failure if serialized.
        import json
        from dataclasses import dataclass
        @dataclass
        class _Opaque:
            value: int
        with self.assertRaises(TypeError):
            json.dumps(_Opaque(1))
        for name in ("no_such_module:X", "types:NoSuchClass", "types", ":X"):
            with self.subTest(name), self.assertRaisesRegex(SystemExit, "cannot be imported"):
                plan_cli.load_provider(name, "", {})


class ForeignModel(unittest.TestCase):
    """A model that this repository does not have: a gated layer with a recurrent state, and a layer of experts."""

    @classmethod
    def setUpClass(cls):
        if not HAS_TORCH:
            raise AssertionError("missing required dependency: torch")

    def workload(self, **options):
        import torch
        from tspc.workloads import ChainWorkload, Split

        class Step(torch.nn.Module):
            def __init__(self, kinds, rows, slots, state_slots, head):
                super().__init__()
                self.kinds, self.head = kinds, head
                self.specs = [("x", [rows, 32], "f32", "runtime"), ("slot", [1], "i32", "runtime")]
                for i, kind in enumerate(kinds):
                    if kind == "gated":
                        self.specs += [(f"l{i}_memory", [state_slots, 32], "f32", "state"),
                                       (f"l{i}_up", [64, 32], "f16", "weight"), (f"l{i}_down", [32, 64], "f16", "weight")]
                    else:
                        self.specs += [(f"l{i}_pages", [slots, 32], "f16", "state"),
                                       (f"l{i}_stack", [4, 32, 32], "f16", "weight")]
                if head:
                    self.specs.append(("out", [48, 32], "f16", "weight"))

            def forward(self, x, slot, *rest):
                rest, states = list(rest), []
                for kind in self.kinds:
                    state = rest.pop(0)
                    states.append(state + 1)
                    if kind == "gated":
                        x = (x @ rest.pop(0).float().T).tanh() @ rest.pop(0).float().T
                    else:
                        x = x @ rest.pop(0).float().sum(0).T
                return (x @ rest.pop(0).float().T if self.head else x, *states)

        class Source:
            signature, layer_types = "foreign|1", ["gated", "experts", "experts", "gated"]
            handoff_width = head_handoff_width = 32
            vocab, experts = 48, 4
            expert_weights, replicated_weights = frozenset(["stack"]), frozenset(["down"])

            def splits(self, layer_type):
                return (Split(64),) if layer_type == "gated" else (Split(2, 32),)

            def layer_step(self, layer_type, n_layers, rows, pages, slots, state_slots):
                return Step([layer_type] * n_layers, rows, slots, state_slots, False)

            def head_step(self, rows, vocab_argmax):
                return Step([], rows, 1, 1, True)

            def stage_step(self, first, end, rows, pages, slots, state_slots, include_head, vocab_argmax):
                return Step(self.layer_types[first:end], rows, slots, state_slots, include_head)

            def repeats_layer(self, first, end):
                return len(set(self.layer_types[first:end])) == 1

        return ChainWorkload(Source(), **options)

    def test_facts_come_from_the_arguments(self):
        work = self.workload()
        self.assertEqual((work.layers, work.unique_types, work.is_moe_model), (4, ["gated", "experts"], True))
        self.assertEqual([work.layer_has_moe(t) for t in work.unique_types], [False, True])
        self.assertEqual(work.layer_weight_bytes("gated", 1, 4), 2 * 64 * 32 // 4 + 2 * 32 * 64)
        self.assertEqual(work.layer_weight_bytes("experts", 2, 4), 2 * 2 * (32 * 32 // 4))
        self.assertEqual(self.workload(weight_dtype="fp8").layer_weight_bytes("experts", 1, 1), 4 * 32 * 32)
        self.assertNotEqual(self.workload(weight_dtype="fp8").arch_sig, work.arch_sig)
        self.assertEqual({c[0] for c in work.valid_layer_configs("gated", ep_max=4)}, {1})
        self.assertEqual({c[0] for c in work.valid_layer_configs("experts", ep_max=4)}, {1, 2, 4})

    def test_only_paged_state_requires_a_split_of_the_context(self):
        work = self.workload()
        for layer_type, degrees in (("gated", {1, 2, 4}), ("experts", {2, 4})):
            configs = work.valid_layer_configs(layer_type, cp_max=4, cp_min=2)
            self.assertEqual({c[2] for c in configs}, degrees, layer_type)

    def test_programs_of_stages(self):
        work = self.workload()
        self.assertEqual(work.make_stage_l0(1, 3, 1, 1, 16, 2), work.get_layer_l0("experts", 2, 1, 1, 16, 2))
        self.assertEqual(work.make_stage_l0(4, 4, 1, 1, 16, 2, include_head=True), work.get_head_l0(1))
        self.assertIn("tensor<48x32xf16>", work.make_stage_l0(0, 4, 1, 1, 16, 2, include_head=True))
        for first, end in ((2, 2), (3, 2), (0, 5), (-1, 2)):
            with self.subTest((first, end)), self.assertRaisesRegex(ValueError, "stage layer interval"):
                work.make_stage_l0(first, end, 1, 1, 16, 2)


class BuiltInModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAS_TORCH:
            raise AssertionError("missing required dependency: torch")

    def test_context_split_of_a_dense_decoder(self):
        from opentsp_models import ModelLayers
        from opentsp_models.spec import ModelSpec
        spec = ModelSpec(family="llama", layers=1, hidden=32, heads=2, kv_heads=1, head_dim=16, ffn=64, vocab=32,
                         max_positions=64, norm="rmsnorm", norm_eps=1e-6, positions="rope", mlp="swiglu", tied_head=False)
        configs = ModelLayers.from_spec("dense", spec).valid_layer_configs("decoder", cp_max=4, cp_min=2)
        self.assertEqual({c[2] for c in configs}, {2, 4})

    def test_an_option_that_a_source_lacks_is_refused_by_name(self):
        from opentsp_models import ModelLayers
        with self.assertRaisesRegex(ValueError, "dense does not support include_engram"):
            ModelLayers.from_spec("dense", None, include_engram=True)


if __name__ == "__main__":
    unittest.main()
