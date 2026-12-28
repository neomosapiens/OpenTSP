"""End-to-end public compile_onnx/load/invoke tests for DeploymentConfig image_limit and sram_words."""

import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from tspc import deployment, machine
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, config_dict, digest
from tspc.deployment import AdmissionError, ISSDriver
from tspc.pipeline import compile_onnx


def _make_model(nodes, inputs, outputs):
    graph = h.make_graph(nodes, "g", inputs, outputs)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def _five_add_sub_i32(lanes):
    nodes, ins, outs = [], [], []
    for j in range(5):
        nodes.append(h.make_node("Add", [f"a{j}", f"b{j}"], [f"t{j}"]))
        nodes.append(h.make_node("Sub", [f"t{j}", f"d{j}"], [f"y{j}"]))
        ins.extend([
            h.make_tensor_value_info(f"a{j}", T.INT32, [lanes]),
            h.make_tensor_value_info(f"b{j}", T.INT32, [lanes]),
            h.make_tensor_value_info(f"d{j}", T.INT32, [lanes]),
        ])
        outs.append(h.make_tensor_value_info(f"y{j}", T.INT32, [lanes]))
    return _make_model(nodes, ins, outs)


def _mixed_flat_and_nested(lanes):
    nodes = [
        h.make_node("Neg", ["x0"], ["y0"]),
        h.make_node("Neg", ["x1"], ["y1"]),
        h.make_node("Neg", ["x2"], ["y2"]),
        h.make_node("Add", ["a0", "b0"], ["t0"]),
        h.make_node("Sub", ["t0", "d0"], ["y3"]),
        h.make_node("Add", ["a1", "b1"], ["t1"]),
        h.make_node("Sub", ["t1", "d1"], ["y4"]),
    ]
    ins = [
        h.make_tensor_value_info("x0", T.FLOAT, [lanes]),
        h.make_tensor_value_info("x1", T.FLOAT, [lanes]),
        h.make_tensor_value_info("x2", T.FLOAT, [lanes]),
        h.make_tensor_value_info("a0", T.INT32, [lanes]),
        h.make_tensor_value_info("b0", T.INT32, [lanes]),
        h.make_tensor_value_info("d0", T.INT32, [lanes]),
        h.make_tensor_value_info("a1", T.INT32, [lanes]),
        h.make_tensor_value_info("b1", T.INT32, [lanes]),
        h.make_tensor_value_info("d1", T.INT32, [lanes]),
    ]
    outs = [
        h.make_tensor_value_info("y0", T.FLOAT, [lanes]),
        h.make_tensor_value_info("y1", T.FLOAT, [lanes]),
        h.make_tensor_value_info("y2", T.FLOAT, [lanes]),
        h.make_tensor_value_info("y3", T.INT32, [lanes]),
        h.make_tensor_value_info("y4", T.INT32, [lanes]),
    ]
    return _make_model(nodes, ins, outs)


def _single_chain_i32(lanes):
    return _make_model(
        [h.make_node("Add", ["a", "b"], ["t"]), h.make_node("Sub", ["t", "c"], ["y"])],
        [
            h.make_tensor_value_info("a", T.INT32, [lanes]),
            h.make_tensor_value_info("b", T.INT32, [lanes]),
            h.make_tensor_value_info("c", T.INT32, [lanes]),
        ],
        [h.make_tensor_value_info("y", T.INT32, [lanes])],
    )


def _five_neg_f32(lanes):
    return _make_model(
        [h.make_node("Neg", [f"x{j}"], [f"y{j}"]) for j in range(5)],
        [h.make_tensor_value_info(f"x{j}", T.FLOAT, [lanes]) for j in range(5)],
        [h.make_tensor_value_info(f"y{j}", T.FLOAT, [lanes]) for j in range(5)],
    )


class TestPublicApiCaps(unittest.TestCase):
    def test_01_legacy_unset_config_serialization_unchanged(self):
        cfg = DeploymentConfig()
        d = config_dict(cfg)
        self.assertNotIn("image_limit", d)
        self.assertNotIn("sram_words", d)
        legacy = asdict(cfg)
        legacy.pop("image_limit")
        legacy.pop("sram_words")
        self.assertEqual(digest(cfg), digest(legacy))
        self.assertEqual(canonical(cfg), canonical(legacy))

        capped = DeploymentConfig(image_limit=1, sram_words=4)
        self.assertNotEqual(digest(capped), digest(cfg))
        cd = config_dict(capped)
        self.assertEqual(cd["image_limit"], 1)
        self.assertEqual(cd["sram_words"], 4)

    def test_02_invalid_caps_rejected_honestly(self):
        for bad in (True, False, 0, -1, 2**31, 1.5, "1"):
            with self.subTest(field="image_limit", bad=bad):
                with self.assertRaises(ValueError):
                    DeploymentConfig(image_limit=bad)
            with self.subTest(field="sram_words", bad=bad):
                with self.assertRaises(ValueError):
                    DeploymentConfig(sram_words=bad)

        # > physical SRAM rejected honestly by compile_onnx
        target = machine.load("mini")
        m = _five_neg_f32(target.vlanes)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(CompilationError) as caught:
                compile_onnx(m, work_dir=folder, config=DeploymentConfig(profile="mini", sram_words=target.words + 1))
            self.assertEqual(caught.exception.verdict, "UnsupportedSignature")

        # Physically impossible sram_words=1 rejected honestly (no silent cap lift)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(CompilationError):
                compile_onnx(
                    _single_chain_i32(target.vlanes),
                    work_dir=folder,
                    config=DeploymentConfig(profile="mini", sram_words=1, image_limit=1),
                )

    def test_03_compile_onnx_nested_stream_standard_profiles_and_modes(self):
        for profile in ("mini", "ref", "tang138k"):
            lanes = machine.load(profile).vlanes
            m = _five_add_sub_i32(lanes)
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    cfg = DeploymentConfig(profile=profile, optimize=optimize, image_limit=1, sram_words=4)
                    with tempfile.TemporaryDirectory() as folder:
                        compiled = compile_onnx(m, work_dir=folder, config=cfg)
                        doc = json.loads(compiled.path.read_text())
                        self.assertEqual(doc["config"]["image_limit"], 1)
                        self.assertEqual(doc["config"]["sram_words"], 4)
                        self.assertEqual(doc["plan"]["image_limit"], 1)
                        self.assertEqual(doc["plan"]["sram_words"], 4)
                        nm = doc["native_manifest"]
                        self.assertEqual(nm["format"], "opentsp.stream-sequence.v1")
                        self.assertEqual(nm["image_limit"], 1)
                        self.assertEqual(len(nm["launches"]), 5)
                        self.assertEqual(len(doc["objects"]), 10)
                        for launch in nm["launches"]:
                            self.assertEqual(launch["format"], "opentsp.image-sequence.v1")
                            self.assertEqual(launch["image_limit"], 1)
                            for img in launch["images"]:
                                self.assertNotIn("assembly", img)
                                self.assertLessEqual(img["end_op"] - img["begin_op"], 1)
                        drv = ISSDriver(profile, 1)
                        with deployment.load(compiled, driver=drv) as handle:
                            f1, r1 = {}, {}
                            for j in range(5):
                                a = np.arange(lanes, dtype=np.int32) * (j + 1) + 7
                                b = np.arange(lanes, dtype=np.int32) * 3 - (j * 5 + 1)
                                dd = np.arange(lanes, dtype=np.int32) * 2 + j
                                f1[f"a{j}"], f1[f"b{j}"], f1[f"d{j}"] = a, b, dd
                                r1[f"y{j}"] = (a + b) - dd
                            out = handle.invoke(f1)
                            self.assertEqual(out.cycles, doc["cycles"])
                            for name, exp in r1.items():
                                self.assertEqual(out.outputs[name].tobytes(), exp.tobytes())

    def test_04_compile_onnx_mixed_and_image_sequence_and_flat(self):
        for profile in ("mini", "ref", "tang138k"):
            lanes = machine.load(profile).vlanes
            cfg = DeploymentConfig(profile=profile, image_limit=1, sram_words=4)
            drv = ISSDriver(profile, 1)
            with self.subTest(profile=profile, kind="mixed"):
                with tempfile.TemporaryDirectory() as folder:
                    compiled = compile_onnx(_mixed_flat_and_nested(lanes), work_dir=folder, config=cfg)
                    doc = json.loads(compiled.path.read_text())
                    self.assertEqual(len(doc["objects"]), 7)
                    fmts = [l.get("format") for l in doc["native_manifest"]["launches"]]
                    self.assertIn(None, fmts)
                    self.assertIn("opentsp.image-sequence.v1", fmts)
                    feeds = {
                        "x0": np.arange(lanes, dtype=np.float32) - 3.5,
                        "x1": np.arange(lanes, dtype=np.float32) * 2.0 + 1.0,
                        "x2": -np.arange(lanes, dtype=np.float32),
                        "a0": np.arange(lanes, dtype=np.int32) + 5,
                        "b0": np.arange(lanes, dtype=np.int32) * 2 - 7,
                        "d0": np.arange(lanes, dtype=np.int32) + 3,
                        "a1": np.arange(lanes, dtype=np.int32) * 3 - 1,
                        "b1": np.arange(lanes, dtype=np.int32) + 9,
                        "d1": np.arange(lanes, dtype=np.int32) * 4,
                    }
                    refs = {
                        "y0": -feeds["x0"],
                        "y1": -feeds["x1"],
                        "y2": -feeds["x2"],
                        "y3": (feeds["a0"] + feeds["b0"]) - feeds["d0"],
                        "y4": (feeds["a1"] + feeds["b1"]) - feeds["d1"],
                    }
                    with deployment.load(compiled, driver=drv) as handle:
                        out = handle.invoke(feeds)
                        self.assertEqual(out.cycles, doc["cycles"])
                        for k, exp in refs.items():
                            self.assertEqual(out.outputs[k].tobytes(), exp.tobytes())

            with self.subTest(profile=profile, kind="image_sequence"):
                with tempfile.TemporaryDirectory() as folder:
                    compiled = compile_onnx(_single_chain_i32(lanes), work_dir=folder, config=cfg)
                    doc = json.loads(compiled.path.read_text())
                    self.assertEqual(doc["native_manifest"]["format"], "opentsp.image-sequence.v1")
                    self.assertEqual(doc["native_manifest"]["image_limit"], 1)
                    self.assertEqual(len(doc["objects"]), 2)
                    a = np.arange(lanes, dtype=np.int32) + 3
                    b = np.arange(lanes, dtype=np.int32) * 2 - 5
                    c = np.arange(lanes, dtype=np.int32) + 1
                    with deployment.load(compiled, driver=drv) as handle:
                        out = handle.invoke({"a": a, "b": b, "c": c})
                        self.assertEqual(out.outputs["y"].tobytes(), ((a + b) - c).tobytes())

            with self.subTest(profile=profile, kind="flat_stream"):
                with tempfile.TemporaryDirectory() as folder:
                    compiled = compile_onnx(_five_neg_f32(lanes), work_dir=folder, config=cfg)
                    doc = json.loads(compiled.path.read_text())
                    self.assertEqual(doc["native_manifest"]["format"], "opentsp.stream-sequence.v1")
                    self.assertEqual(doc["native_manifest"]["image_limit"], 1)
                    self.assertEqual(len(doc["objects"]), 5)
                    feeds = {f"x{j}": np.arange(lanes, dtype=np.float32) * (j + 1) - 11.5 for j in range(5)}
                    with deployment.load(compiled, driver=drv) as handle:
                        out = handle.invoke(feeds)
                        for j in range(5):
                            self.assertEqual(out.outputs[f"y{j}"].tobytes(), (-feeds[f"x{j}"]).tobytes())

    def test_05_tampered_plan_or_manifest_cap_rejected(self):
        lanes = machine.load("mini").vlanes
        cfg = DeploymentConfig(profile="mini", image_limit=1, sram_words=4)
        drv = ISSDriver("mini", 1)
        with tempfile.TemporaryDirectory() as folder:
            compiled = compile_onnx(_five_add_sub_i32(lanes), work_dir=folder, config=cfg)
            base = json.loads(compiled.path.read_text())
            for label, expected, mut in (
                ("omit plan image_limit", "plan image_limit differs from config", lambda d: d["plan"].pop("image_limit")),
                ("omit plan sram_words", "plan sram_words differs from config", lambda d: d["plan"].pop("sram_words")),
                ("raise manifest image_limit", "stream image_limit differs from config", lambda d: d["native_manifest"].__setitem__("image_limit", 2)),
            ):
                with self.subTest(label=label):
                    rec = copy.deepcopy(base)
                    mut(rec)
                    rec["provenance"]["build"] = build_seal(rec)
                    payload = canonical(rec)
                    p = Path(folder) / "tampered.json"
                    p.write_bytes(payload)
                    with self.assertRaises(AdmissionError) as caught:
                        deployment.admit(p, expected_identity=sha256(payload).hexdigest(), driver=drv)
                    self.assertIn(expected, str(caught.exception))


    def test_06_demand_loaded_stream_reuses_local_homes_across_images(self):
        target = machine.load("tang138k")
        # One more i32 vector than all four-slice homes below paged text.
        homes = 2 * (target.slices_per_hemisphere // 4) * (target.words - target.words // 8)
        size = (homes + 1) * target.vlanes
        model = _make_model(
            [h.make_node("ReduceSum", ["x"], ["r"], keepdims=0), h.make_node("Add", ["y", "r"], ["z"])],
            [h.make_tensor_value_info(k, T.INT32, [size]) for k in ("x", "y")],
            [h.make_tensor_value_info("z", T.INT32, [size])],
        )
        for optimize, cap in ((False, None), (True, 64)):
            with self.subTest(optimize=optimize), tempfile.TemporaryDirectory() as folder:
                cfg = DeploymentConfig(profile=target.profile, optimize=optimize, image_limit=cap)
                compiled = compile_onnx(model, work_dir=folder, config=cfg)
                doc = json.loads(compiled.path.read_text())
                streams = doc["native_manifest"]["launches"]
                self.assertGreater(len(streams), 1)
                for launch in streams:
                    self.assertIs(launch["demand_args"], True)
                    self.assertEqual(launch["args"], [])
                    inputs = [a["index"] for image in launch["images"] for a in image["args"]]
                    self.assertEqual(sorted(inputs), list(range(len(launch["arg_indices"]))))
                    if cap is not None:
                        self.assertEqual(launch["image_limit"], cap)
                driver = ISSDriver(target.profile, 1)
                with deployment.load(compiled, driver=driver) as handle:
                    for i in (-3, 5):
                        x = np.arange(size, dtype=np.int32) % 7 + i
                        y = (np.arange(size, dtype=np.int32) - 100) * i
                        out = handle.invoke({"x": x, "y": y})
                        self.assertEqual(out.cycles, doc["cycles"])
                        np.testing.assert_array_equal(out.outputs["z"], y + x.sum(dtype=np.int32))

                # A duplicated global index must not silently replace another input.
                indices = streams[-1]["arg_indices"]
                indices[0] = indices[-1]
                doc["provenance"]["build"] = build_seal(doc)
                payload = canonical(doc)
                path = Path(folder) / "duplicated-input.json"
                path.write_bytes(payload)
                with self.assertRaisesRegex(AdmissionError, "invalid demand-loaded stream launch"):
                    deployment.admit(path, expected_identity=sha256(payload).hexdigest(), driver=driver)


if __name__ == "__main__":
    unittest.main()
