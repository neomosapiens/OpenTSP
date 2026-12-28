"""Public API regression tests for opentsp.image-sequence.v1 image_limit agreement."""

import copy
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from tspc import coordinator, deployment, machine
from tspc.contracts import (
    CompilationError,
    DeploymentConfig,
    build_seal,
    canonical,
    config_dict,
)
from tspc.deployment import AdmissionError, ISSDriver
from tspc.pipeline import compile_onnx
from tspc.session import Session


def _chain_i32(lanes):
    graph = h.make_graph(
        [h.make_node("Add", ["a", "b"], ["t"]), h.make_node("Sub", ["t", "c"], ["y"])],
        "chain",
        [
            h.make_tensor_value_info("a", T.INT32, [lanes]),
            h.make_tensor_value_info("b", T.INT32, [lanes]),
            h.make_tensor_value_info("c", T.INT32, [lanes]),
        ],
        [h.make_tensor_value_info("y", T.INT32, [lanes])],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def _uncapped_image_sequence_model():
    # Reuse the real public state recurrence that partitions into multiple images on mini/ref.
    import test_device_state as tds

    return tds.recurrence(64, layers=2)


class TestImageLimitAgreement(unittest.TestCase):
    def test_01_uncapped_image_sequence_omits_limit_and_executes(self):
        model, pairs, initial, feeds, step = _uncapped_image_sequence_model()
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    cfg = DeploymentConfig(profile=profile, optimize=optimize, state=pairs)
                    self.assertNotIn("image_limit", config_dict(cfg))
                    with tempfile.TemporaryDirectory() as folder:
                        compiled = compile_onnx(model, work_dir=folder, config=cfg)
                        doc = json.loads(compiled.path.read_text())
                        self.assertNotIn("image_limit", doc["config"])
                        self.assertNotIn("image_limit", doc["plan"])
                        nm = doc["native_manifest"]
                        self.assertNotIn("image_limit", nm)
                        if profile == "mini":
                            self.assertEqual(nm["format"], "opentsp.image-sequence.v1")
                            self.assertGreater(len(doc["objects"]), 1)
                        else:
                            self.assertNotIn("format", nm)
                            self.assertEqual(len(doc["objects"]), 1)
                        state = initial
                        with Session(compiled, f"{folder}/{compiled.identity}", initial=initial) as session:
                            cursor = session.cursor
                            for feed in feeds[:2]:
                                cursor, outputs = session.step(cursor, feed)
                                exp_out, state = step(state, feed)
                                self.assertEqual(set(outputs), set(exp_out))
                                for k, exp in exp_out.items():
                                    np.testing.assert_allclose(outputs[k], exp, rtol=2e-5, atol=2e-5)

    def test_02_explicit_cap_agrees_across_all_tiers_and_matches_bytes(self):
        for profile in ("mini", "ref"):
            lanes = machine.load(profile).vlanes
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    cfg = DeploymentConfig(profile=profile, optimize=optimize, image_limit=1, sram_words=4)
                    with tempfile.TemporaryDirectory() as folder:
                        compiled = compile_onnx(_chain_i32(lanes), work_dir=folder, config=cfg)
                        doc = json.loads(compiled.path.read_text())
                        self.assertEqual(doc["config"]["image_limit"], 1)
                        self.assertEqual(doc["plan"]["image_limit"], 1)
                        nm = doc["native_manifest"]
                        self.assertEqual(nm["format"], "opentsp.image-sequence.v1")
                        self.assertEqual(nm["image_limit"], 1)
                        self.assertEqual(len(doc["objects"]), 2)
                        for frame in nm["images"]:
                            self.assertLessEqual(frame["end_op"] - frame["begin_op"], 1)
                        a = np.arange(lanes, dtype=np.int32) + 3
                        b = np.arange(lanes, dtype=np.int32) * 2 - 5
                        c = np.arange(lanes, dtype=np.int32) + 1
                        drv = ISSDriver(profile, 1)
                        with deployment.load(compiled, driver=drv) as handle:
                            out = handle.invoke({"a": a, "b": b, "c": c})
                            self.assertEqual(out.cycles, doc["cycles"])
                            self.assertEqual(out.outputs["y"].tobytes(), ((a + b) - c).tobytes())

    def test_03_admission_rejects_zero_bool_mismatch_digest_and_machine_tampers(self):
        model, pairs, _, _, _ = _uncapped_image_sequence_model()
        uncap_cfg = DeploymentConfig(profile="mini", state=pairs)
        cap_lanes = machine.load("mini").vlanes
        cap_cfg = DeploymentConfig(profile="mini", image_limit=1, sram_words=4)
        with tempfile.TemporaryDirectory() as folder:
            uncap_compiled = compile_onnx(model, work_dir=folder, config=uncap_cfg)
            uncap_base = json.loads(uncap_compiled.path.read_text())
            self.assertEqual(uncap_base["native_manifest"]["format"], "opentsp.image-sequence.v1")
            self.assertNotIn("image_limit", uncap_base["native_manifest"])
            uncap_drv = ISSDriver("mini", 1)
            for label, expected, mut in (
                ("uncapped nm image_limit=0", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", 0)),
                ("uncapped nm image_limit=False", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", False)),
                ("uncapped nm image_limit=True", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", True)),
                ("uncapped nm image_limit=5", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", 5)),
                ("uncapped nm image_limit=-1", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", -1)),
                ("uncapped wrong machine sha", "image-sequence image_limit differs from config", lambda d: d["native_manifest"]["machine"].__setitem__("sha256", "0" * 64)),
                ("uncapped plan image_limit=0", "plan image_limit differs from config", lambda d: d["plan"].__setitem__("image_limit", 0)),
            ):
                with self.subTest(label=label):
                    rec = copy.deepcopy(uncap_base)
                    mut(rec)
                    rec["provenance"]["build"] = build_seal(rec)
                    payload = canonical(rec)
                    p = Path(folder) / "tamper_uncap.json"
                    p.write_bytes(payload)
                    with self.assertRaises(AdmissionError) as caught:
                        deployment.admit(p, expected_identity=sha256(payload).hexdigest(), driver=uncap_drv)
                    self.assertIn(expected, str(caught.exception))

            # Tamper without re-sealing must fail build seal/digest check.
            rec = copy.deepcopy(uncap_base)
            rec["native_manifest"]["image_limit"] = 0
            payload = canonical(rec)
            p = Path(folder) / "tamper_noseal.json"
            p.write_bytes(payload)
            with self.assertRaises(AdmissionError):
                deployment.admit(p, expected_identity=sha256(payload).hexdigest(), driver=uncap_drv)

            cap_compiled = compile_onnx(_chain_i32(cap_lanes), work_dir=folder, config=cap_cfg)
            cap_base = json.loads(cap_compiled.path.read_text())
            cap_drv = ISSDriver("mini", 1)
            for label, expected, mut in (
                ("capped nm image_limit=0", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", 0)),
                ("capped nm image_limit=None", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", None)),
                ("capped nm image_limit=True", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", True)),
                ("capped nm image_limit=2", "image-sequence image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", 2)),
                ("capped plan omit image_limit", "plan image_limit differs from config", lambda d: d["plan"].pop("image_limit")),
                ("capped frame exceeds limit", "image-sequence image_limit differs from config", lambda d: d["native_manifest"]["images"][-1].__setitem__("end_op", d["native_manifest"]["images"][-1]["begin_op"] + 2)),
            ):
                with self.subTest(label=label):
                    rec = copy.deepcopy(cap_base)
                    mut(rec)
                    rec["provenance"]["build"] = build_seal(rec)
                    payload = canonical(rec)
                    p = Path(folder) / "tamper_cap.json"
                    p.write_bytes(payload)
                    with self.assertRaises(AdmissionError) as caught:
                        deployment.admit(p, expected_identity=sha256(payload).hexdigest(), driver=cap_drv)
                    self.assertIn(expected, str(caught.exception))

    def test_04_qualify_native_rejects_contradictory_manifest_limits(self):
        target = machine.load("mini")
        uncap_cfg = DeploymentConfig(profile="mini")
        cap_cfg = DeploymentConfig(profile="mini", image_limit=1)
        for label, cfg, bad_val in (
            ("uncap bool False", uncap_cfg, False),
            ("uncap bool True", uncap_cfg, True),
            ("uncap str 0", uncap_cfg, "0"),
            ("uncap float 0.0", uncap_cfg, 0.0),
            ("uncap neg -1", uncap_cfg, -1),
            ("uncap pos 4", uncap_cfg, 4),
            ("cap zero 0", cap_cfg, 0),
            ("cap bool True", cap_cfg, True),
            ("cap mismatch 2", cap_cfg, 2),
        ):
            with self.subTest(label=label):
                man = {"format": "opentsp.image-sequence.v1", "image_limit": bad_val, "images": []}
                with self.assertRaises(CompilationError):
                    coordinator.qualify_native({}, [], man, "0" * 64, (), cfg, target, "ots-asm")
        with self.subTest(label="cap absent"):
            man = {"format": "opentsp.image-sequence.v1", "images": []}
            with self.assertRaises(CompilationError):
                coordinator.qualify_native({}, [], man, "0" * 64, (), cap_cfg, target, "ots-asm")


if __name__ == "__main__":
    unittest.main()
