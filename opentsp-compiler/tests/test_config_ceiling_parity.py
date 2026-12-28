"""Offline CPU regression tests for optional S1 ceiling serialization and route admission."""
import ast
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest

from onnx import TensorProto, helper as h

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import machine  # noqa: E402
from tspc.compatibility import build as compat_build  # noqa: E402
from tspc.contracts import CompilationError, DeploymentConfig, canonical, config_dict, digest  # noqa: E402
from tspc.deployment import _validate  # noqa: E402
from tspc.pipeline import compile_onnx, compile_program  # noqa: E402
from tspc.semantic import import_program  # noqa: E402
if __package__:
    from .tspc_layout import candidate_site_root
else:
    from tspc_layout import candidate_site_root


def _tiny_neg_onnx():
    return h.make_model(
        h.make_graph(
            [h.make_node("Neg", ["x"], ["y"], name="n0")],
            "g",
            [h.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
            [h.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        ),
        opset_imports=[h.make_opsetid("", 17)],
    )


class ConfigCeilingParityTests(unittest.TestCase):
    def test_config_dict_matches_dataclass_digest_across_all_cap_combinations(self):
        cases = (
            DeploymentConfig(profile="mini"),
            DeploymentConfig(profile="ref"),
            DeploymentConfig(profile="mini", scratch_slots=4),
            DeploymentConfig(profile="ref", policy="host-transfer"),
            DeploymentConfig(profile="ref", ranks=2),
            DeploymentConfig(profile="mini", image_limit=4),
            DeploymentConfig(profile="mini", sram_words=1024),
            DeploymentConfig(profile="ref", image_limit=4, sram_words=1024),
            DeploymentConfig(profile="ref", image_limit=0x7FFFFFFF, sram_words=0x7FFFFFFF),
        )
        for cfg in cases:
            with self.subTest(cfg=cfg):
                cd = config_dict(cfg)
                self.assertEqual(canonical(cd), canonical(cfg))
                self.assertEqual(digest(cd), digest(cfg))
                if cfg.image_limit is None:
                    self.assertNotIn("image_limit", cd)
                else:
                    self.assertEqual(cd["image_limit"], cfg.image_limit)
                if cfg.sram_words is None:
                    self.assertNotIn("sram_words", cd)
                else:
                    self.assertEqual(cd["sram_words"], cfg.sram_words)

    def test_deployment_validate_accepts_config_dict_and_rejects_raw_asdict_with_null_caps(self):
        for cfg in (
            DeploymentConfig(profile="mini"),
            DeploymentConfig(profile="ref", policy="host-transfer"),
            DeploymentConfig(profile="mini", scratch_slots=4),
            DeploymentConfig(profile="ref", ranks=2),
            DeploymentConfig(profile="mini", image_limit=4),
            DeploymentConfig(profile="mini", sram_words=1024),
        ):
            m_sha = machine.load(cfg.profile).sha256
            features = ["static-system", "quiescent-run"] + (["observe-c2c"] if cfg.ranks > 1 else [])
            if cfg.policy == "host-transfer":
                features = ["private-iss-v1", "quiescent-run"]
            snap = {
                "version": 2,
                "ranks": cfg.ranks,
                "profile": cfg.profile,
                "machine": m_sha,
                "features": features,
                "latency": None,
            }

            def mk_rec(cfg_obj):
                route = "compatibility" if cfg.policy == "host-transfer" else "reference"
                return {
                    "version": 2,
                    "route": route,
                    "source": "0" * 64,
                    "profile": cfg.profile,
                    "machine": m_sha,
                    "config": cfg_obj,
                    "plan": {"source": "0" * 64, "config": digest(cfg), "kind": "local"},
                    "binding": list(range(cfg.ranks)),
                    "objects": {str(i): "AA==" for i in range(cfg.ranks)},
                    "requires": list(features),
                    "cycles": 10,
                    "envelope": {"max_inflight": 1, "group": "synchronous", "issue": "serial"},
                }

            with self.subTest(cfg=cfg, form="asdict"):
                with self.assertRaises(ValueError) as caught:
                    _validate(mk_rec(asdict(cfg)), snap)
                self.assertIn("source, plan or target mismatch", str(caught.exception))

            with self.subTest(cfg=cfg, form="config_dict"):
                # Normalized config_dict passes config/plan/target/driver/execution-class checks;
                # only validate_payload remains because this CPU-only header has no compiled objects.
                with self.assertRaises((KeyError, ValueError)) as caught:
                    _validate(mk_rec(config_dict(cfg)), snap)
                self.assertNotIn("source, plan or target mismatch", str(caught.exception))

    def test_invalid_integer_ceilings_rejected(self):
        for field in ("image_limit", "sram_words"):
            for bad in (0, -1, True, False, 0x80000000, 1.0, "1"):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError):
                        DeploymentConfig(**{field: bad})

    def test_pipeline_and_compatibility_never_emit_raw_asdict_config(self):
        for rel in ("tspc/pipeline.py", "tspc/compatibility.py"):
            tree = ast.parse((candidate_site_root(Path(__file__).resolve().parent) / rel).read_text())
            producers = []
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg == "config" and isinstance(node.value, ast.Call):
                    expr = ast.unparse(node.value)
                    producers.append((node.lineno, expr))
                    self.assertNotEqual(expr, "asdict(config)", f"{rel}:{node.lineno} emits raw asdict(config)")
            self.assertTrue(producers, f"no config= call producers found in {rel}")

    def test_non_native_routes_reject_explicit_resource_ceilings_honestly(self):
        model = _tiny_neg_onnx()
        prog, store = import_program(model)
        with tempfile.TemporaryDirectory() as td:
            for kw in ({"image_limit": 1}, {"sram_words": 4}):
                with self.subTest(entry="compile_program", kw=kw):
                    with self.assertRaises(CompilationError) as caught:
                        compile_program(
                            prog, store, config=DeploymentConfig(profile="mini", **kw),
                            tools=(None, None, None), work_dir=td,
                        )
                    self.assertEqual(caught.exception.verdict, "ConflictingConstraints")

                for compat_kw in (
                    {"policy": "host-transfer"},
                    {"route": "compatibility", "policy": "host-transfer"},
                    {"route": "kernel"},
                    {"route": "linked", "ranks": 2, "stages": 2},
                ):
                    with self.subTest(entry="compatibility.build", compat_kw=compat_kw, kw=kw):
                        with self.assertRaises(CompilationError) as caught:
                            compat_build(
                                model,
                                DeploymentConfig(profile="mini", **compat_kw, **kw),
                                (None, None, None),
                                None,
                                kernel=compat_kw.get("route") in ("kernel", "linked"),
                            )
                        self.assertEqual(caught.exception.verdict, "ConflictingConstraints")

                for onnx_kw in (
                    {"route": "reference"},
                    {"scratch_slots": 4},
                    {"route": "compatibility", "policy": "host-transfer"},
                    {"route": "kernel"},
                    {"route": "linked", "ranks": 2, "stages": 2},
                ):
                    with self.subTest(entry="compile_onnx", onnx_kw=onnx_kw, kw=kw):
                        with self.assertRaises(CompilationError) as caught:
                            compile_onnx(
                                model,
                                work_dir=td,
                                config=DeploymentConfig(profile="mini", **onnx_kw, **kw),
                                tools=(None, None, None),
                            )
                        self.assertEqual(caught.exception.verdict, "ConflictingConstraints")


if __name__ == "__main__":
    unittest.main()
