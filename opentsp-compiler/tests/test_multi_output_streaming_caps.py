"""Regression tests for multi-output streaming under explicit sram-words cap and i64 cap bounds."""

import argparse
import os
import re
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


def _three_neg_model(lanes):
    return model(
        [
            h.make_node("Neg", ["x0"], ["y0"]),
            h.make_node("Neg", ["x1"], ["y1"]),
            h.make_node("Neg", ["x2"], ["y2"]),
        ],
        [tensor("x0", [lanes], T.FLOAT), tensor("x1", [lanes], T.FLOAT), tensor("x2", [lanes], T.FLOAT)],
        [tensor("y0", [lanes], T.FLOAT), tensor("y1", [lanes], T.FLOAT), tensor("y2", [lanes], T.FLOAT)],
    )


def _diamond_i32_model(lanes):
    return model(
        [
            h.make_node("Add", ["a", "b"], ["t0"]),
            h.make_node("Sub", ["t0", "b"], ["t1"]),
            h.make_node("Add", ["t0", "t1"], ["t2"]),
            h.make_node("Sub", ["t0", "t2"], ["t3"]),
            h.make_node("Add", ["t1", "t3"], ["t4"]),
        ],
        [tensor("a", [1, lanes], T.INT32), tensor("b", [1, lanes], T.INT32)],
        [tensor("t4", [1, lanes], T.INT32)],
    )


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


class TestStage4Streaming(unittest.TestCase):
    def test_01_three_independent_outputs_stream_under_cap2(self):
        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            m = _three_neg_model(lanes)
            raw = m.SerializeToString(deterministic=True)
            feeds = {f"x{i}": (np.arange(lanes, dtype=np.float32) * (i + 1) - 3.5) for i in range(3)}
            refs = {f"y{i}": -feeds[f"x{i}"] for i in range(3)}

            for mode in ("mandatory", "selected"):
                opts = "sram-words=2" + (" mandatory-only=true" if mode == "mandatory" else "")
                with self.subTest(profile=profile, mode=mode):
                    elf, man, _ = d.compile_program(ARGS, profile, mode, raw, schedule_opts=opts)
                    self.assertEqual(man.get("format"), "opentsp.stream-sequence.v1")
                    self.assertEqual(len(man.get("launches", [])), 3)
                    res = d.execute(
                        profile,
                        elf,
                        man,
                        feeds,
                        refs,
                        comparator=lambda _, a, b: self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes()),
                    )
                    self.assertGreater(res["cycles"], 0)

                    # Every launch in IR-4 must carry sram_words = 2.
                    ir4_proc = _compile_ir4(profile, mode, raw, opts)
                    self.assertEqual(ir4_proc.returncode, 0, ir4_proc.stderr.decode(errors="replace")[:400])
                    ir4_txt = ir4_proc.stdout.decode()
                    self.assertEqual(re.findall(r"sram_words = (\d+) : i64", ir4_txt), ["2", "2", "2"])

    def test_02_single_output_diamond_still_refuses_cap2(self):
        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            raw = _diamond_i32_model(lanes).SerializeToString(deterministic=True)
            with self.subTest(profile=profile):
                proc = _compile_ir4(profile, "selected", raw, "sram-words=2")
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("PhysicalImpossibility", proc.stderr.decode(errors="replace"))

    def test_03_oversized_i64_sram_words_rejected(self):
        raw = _three_neg_model(d.PROFILES["mini"]).SerializeToString(deterministic=True)
        for bad_cap in (2147483648, 4294967302):  # INT_MAX + 1, (1<<32) + 6
            with self.subTest(bad_cap=bad_cap):
                proc = _compile_ir4("mini", "mandatory", raw, f"sram-words={bad_cap} mandatory-only=true")
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("invalid schedule option", proc.stderr.decode(errors="replace"))

    def test_04_roundtrip_single_field_cap_tampering_rejected(self):
        raw = _three_neg_model(d.PROFILES["mini"]).SerializeToString(deterministic=True)
        ir4_proc = _compile_ir4("mini", "mandatory", raw, "sram-words=2 mandatory-only=true")
        self.assertEqual(ir4_proc.returncode, 0, ir4_proc.stderr.decode(errors="replace")[:400])
        source = ir4_proc.stdout.decode()
        self.assertIn("sram_words = 2 : i64", source)
        for replacement in ("sram_words = 3 : i64", "sram_words = 4294967302 : i64", "sram_words = 0 : i64"):
            with self.subTest(replacement=replacement):
                mutated = source.replace("sram_words = 2 : i64", replacement, 1)
                self.assertNotEqual(mutated, source)
                chk = subprocess.run(
                    [str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"],
                    input=mutated.encode(),
                    capture_output=True,
                    timeout=30,
                )
                self.assertNotEqual(chk.returncode, 0, f"tampered {replacement!r} unexpectedly passed roundtrip")


if __name__ == "__main__":
    unittest.main()
