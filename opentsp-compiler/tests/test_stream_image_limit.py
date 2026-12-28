"""Regression tests for stream-sequence image-limit enforcement and nested continuation launches."""

import argparse
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor

ARGS = argparse.Namespace(
    driver=Path(os.environ["TSPC_IMPORT"]),
    opt=Path(os.environ["TSPC_OPT"]),
    sched=Path(os.environ["TSPC_SCHED"]),
)


def _five_add_sub_i32(lanes):
    nodes, inputs, outputs = [], [], []
    for j in range(5):
        nodes.append(h.make_node("Add", [f"a{j}", f"b{j}"], [f"t{j}"]))
        nodes.append(h.make_node("Sub", [f"t{j}", f"d{j}"], [f"y{j}"]))
        inputs.extend([
            tensor(f"a{j}", [lanes], T.INT32),
            tensor(f"b{j}", [lanes], T.INT32),
            tensor(f"d{j}", [lanes], T.INT32),
        ])
        outputs.append(tensor(f"y{j}", [lanes], T.INT32))
    return model(nodes, inputs, outputs)


def _five_neg_i32(lanes):
    nodes, inputs, outputs = [], [], []
    for j in range(5):
        nodes.append(h.make_node("Neg", [f"x{j}"], [f"y{j}"]))
        inputs.append(tensor(f"x{j}", [lanes], T.INT32))
        outputs.append(tensor(f"y{j}", [lanes], T.INT32))
    return model(nodes, inputs, outputs)


def _compile_ir4(profile, mode, raw, schedule_opts):
    with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
        f.write(raw)
        f.flush()
        imp = subprocess.run([str(ARGS.driver), "--format=onnx", f.name], capture_output=True, check=True, timeout=30)
    flags = [
        f"--tspc-machine={profile}",
        "--tsp-semantics",
        "--tsp-structure",
        *(["--tsp-merge"] if mode == "selected" else []),
        "--tsp-distribute",
        "--tsp-tile",
        f"--tsp-schedule={schedule_opts}",
    ]
    return subprocess.run([str(ARGS.opt), *flags], input=imp.stdout, capture_output=True, timeout=60)


def _roundtrip(profile, ir4_text):
    return subprocess.run(
        [str(ARGS.opt), f"--tspc-machine={profile}", "--verify-roundtrip"],
        input=ir4_text.encode(),
        capture_output=True,
        timeout=30,
    )


class TestStreamImageLimit(unittest.TestCase):
    def test_01_five_chains_under_sram4_image_limit1(self):
        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            raw = _five_add_sub_i32(lanes).SerializeToString(deterministic=True)
            feeds, refs = {}, {}
            for j in range(5):
                a = np.arange(lanes, dtype=np.int32) * (j + 1) + 7
                b = np.arange(lanes, dtype=np.int32) * 3 - (j * 5 + 1)
                dd = np.arange(lanes, dtype=np.int32) * 2 + j
                feeds[f"a{j}"], feeds[f"b{j}"], feeds[f"d{j}"] = a, b, dd
                refs[f"y{j}"] = (a + b) - dd
            for mode in ("mandatory", "selected"):
                opts = "sram-words=4 image-limit=1" + (" mandatory-only=true" if mode == "mandatory" else "")
                with self.subTest(profile=profile, mode=mode):
                    elf, man, _ = d.compile_program(ARGS, profile, mode, raw, schedule_opts=opts)
                    self.assertEqual(man.get("format"), "opentsp.stream-sequence.v1")
                    self.assertEqual(man.get("image_limit"), 1)
                    launches = man["launches"]
                    self.assertEqual(len(launches), 5)
                    for idx, launch in enumerate(launches):
                        self.assertEqual(launch["ordinal"], idx)
                        self.assertEqual(launch["format"], "opentsp.image-sequence.v1")
                        self.assertEqual(launch["image_limit"], 1)
                        self.assertEqual(len(launch["op_indices"]), 2)
                        self.assertEqual(len(launch["images"]), 2)
                        for img in launch["images"]:
                            self.assertLessEqual(img["end_op"] - img["begin_op"], 1)
                    res = d.execute(
                        profile,
                        elf,
                        man,
                        feeds,
                        refs,
                        comparator=lambda _, a, b: self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes()),
                    )
                    self.assertGreater(res["cycles"], 0)

    def test_02_five_neg_f32_flat_stream_under_sram4_image_limit1(self):
        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            nodes = [h.make_node("Neg", [f"x{j}"], [f"y{j}"]) for j in range(5)]
            inputs = [tensor(f"x{j}", [lanes], T.FLOAT) for j in range(5)]
            outputs = [tensor(f"y{j}", [lanes], T.FLOAT) for j in range(5)]
            raw = model(nodes, inputs, outputs).SerializeToString(deterministic=True)
            feeds = {f"x{j}": (np.arange(lanes, dtype=np.float32) * (j + 1) - 11.5) for j in range(5)}
            refs = {f"y{j}": -feeds[f"x{j}"] for j in range(5)}
            opts = "sram-words=4 image-limit=1 mandatory-only=true"
            with self.subTest(profile=profile):
                elf, man, _ = d.compile_program(ARGS, profile, "mandatory", raw, schedule_opts=opts)
                self.assertEqual(man.get("format"), "opentsp.stream-sequence.v1")
                self.assertEqual(man.get("image_limit"), 1)
                self.assertEqual(len(man["launches"]), 5)
                for launch in man["launches"]:
                    self.assertNotEqual(launch.get("format"), "opentsp.image-sequence.v1")
                    self.assertEqual(len(launch["op_indices"]), 1)
                res = d.execute(
                    profile,
                    elf,
                    man,
                    feeds,
                    refs,
                    comparator=lambda _, a, b: self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes()),
                )
                self.assertGreater(res["cycles"], 0)

    def test_02b_mixed_flat_and_nested_stream_under_sram4_image_limit1(self):
        lanes = d.PROFILES["mini"]
        nodes = [
            h.make_node("Neg", ["x0"], ["y0"]),
            h.make_node("Neg", ["x1"], ["y1"]),
            h.make_node("Neg", ["x2"], ["y2"]),
            h.make_node("Add", ["a0", "b0"], ["t0"]),
            h.make_node("Sub", ["t0", "d0"], ["y3"]),
            h.make_node("Add", ["a1", "b1"], ["t1"]),
            h.make_node("Sub", ["t1", "d1"], ["y4"]),
        ]
        inputs = [
            tensor("x0", [lanes], T.FLOAT), tensor("x1", [lanes], T.FLOAT), tensor("x2", [lanes], T.FLOAT),
            tensor("a0", [lanes], T.INT32), tensor("b0", [lanes], T.INT32), tensor("d0", [lanes], T.INT32),
            tensor("a1", [lanes], T.INT32), tensor("b1", [lanes], T.INT32), tensor("d1", [lanes], T.INT32),
        ]
        outputs = [
            tensor("y0", [lanes], T.FLOAT), tensor("y1", [lanes], T.FLOAT), tensor("y2", [lanes], T.FLOAT),
            tensor("y3", [lanes], T.INT32), tensor("y4", [lanes], T.INT32),
        ]
        raw = model(nodes, inputs, outputs).SerializeToString(deterministic=True)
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
        opts = "sram-words=4 image-limit=1 mandatory-only=true"
        elf, man, _ = d.compile_program(ARGS, "mini", "mandatory", raw, schedule_opts=opts)
        self.assertEqual(man.get("format"), "opentsp.stream-sequence.v1")
        self.assertEqual(man.get("image_limit"), 1)
        self.assertEqual(len(man["launches"]), 5)
        fmts = [l.get("format") for l in man["launches"]]
        self.assertIn(None, fmts)
        self.assertIn("opentsp.image-sequence.v1", fmts)
        res = d.execute(
            "mini", elf, man, feeds, refs,
            comparator=lambda _, a, b: self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes()),
        )
        self.assertGreater(res["cycles"], 0)

    def test_03_single_field_tampering_rejected(self):
        raw_chain = _five_add_sub_i32(d.PROFILES["mini"]).SerializeToString(deterministic=True)
        ir4 = _compile_ir4("mini", "mandatory", raw_chain, "sram-words=4 image-limit=1 mandatory-only=true")
        self.assertEqual(ir4.returncode, 0, ir4.stderr.decode(errors="replace")[:400])
        src = ir4.stdout.decode()
        self.assertEqual(_roundtrip("mini", src).returncode, 0)

        # (a) Drop top-level image_limit (while nested launches still have images)
        pos = src.find("tsp.schedule = {")
        self.assertGreater(pos, 0)
        head = src[:pos]
        tail = src[pos:]
        drop_top_lim = head + tail.replace("image_limit = 1 : i64, ", "", 1)
        self.assertNotEqual(drop_top_lim, src)
        self.assertNotEqual(_roundtrip("mini", drop_top_lim).returncode, 0)

        # (b) Raise top-level image_limit to 2 (mismatch with nested launch image_limit = 1)
        raise_top_lim = head + tail.replace("image_limit = 1 : i64", "image_limit = 2 : i64", 1)
        self.assertNotEqual(raise_top_lim, src)
        self.assertNotEqual(_roundtrip("mini", raise_top_lim).returncode, 0)

        # (c) Mismatch single launch image_limit = 2
        idx_l = tail.find("launches = [")
        self.assertGreater(idx_l, 0)
        mismatch_launch_lim = (
            head
            + tail[:idx_l]
            + tail[idx_l:].replace("image_limit = 1 : i64", "image_limit = 2 : i64", 1)
        )
        self.assertNotEqual(mismatch_launch_lim, src)
        self.assertNotEqual(_roundtrip("mini", mismatch_launch_lim).returncode, 0)

        # (d) Mismatch single launch sram_words = 3
        mismatch_sram = (
            head
            + tail[:idx_l]
            + tail[idx_l:].replace("sram_words = 4 : i64", "sram_words = 3 : i64", 1)
        )
        self.assertNotEqual(mismatch_sram, src)
        self.assertNotEqual(_roundtrip("mini", mismatch_sram).returncode, 0)

        # (e) Negative/zero image_limit
        zero_lim = head + tail.replace("image_limit = 1 : i64", "image_limit = 0 : i64", 1)
        self.assertNotEqual(zero_lim, src)
        self.assertNotEqual(_roundtrip("mini", zero_lim).returncode, 0)

        # (f) Oversized flat stream launch rejected when image_limit=1 is injected
        raw_unlim = _five_add_sub_i32(d.PROFILES["mini"]).SerializeToString(deterministic=True)
        ir4_unlim = _compile_ir4("mini", "mandatory", raw_unlim, "sram-words=4 mandatory-only=true")
        self.assertEqual(ir4_unlim.returncode, 0, ir4_unlim.stderr.decode(errors="replace")[:400])
        src_u = ir4_unlim.stdout.decode()
        pos_u = src_u.find('format = "stream"')
        self.assertGreater(pos_u, 0)
        injected = src_u[:pos_u] + 'format = "stream", image_limit = 1 : i64' + src_u[pos_u + len('format = "stream"'):]
        self.assertNotEqual(_roundtrip("mini", injected).returncode, 0)


if __name__ == "__main__":
    unittest.main()
