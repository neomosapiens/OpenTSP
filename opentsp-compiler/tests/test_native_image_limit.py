"""Native boundary regression tests for opentsp.image-sequence.v1 image_limit emission.

Verifies raw tspc-sched emitted JSON (independent of Python coordinator filtering) AND
public compile_onnx -> load / Session -> invoke against real ISS (no mocks, no skips).
"""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper as h

from tspc import coordinator, deployment, machine
from tspc.contracts import DeploymentConfig, build_seal, canonical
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
    import test_device_state as tds

    return tds.recurrence(64, layers=2)


def _capture_raw_sched_manifest(model, config, work_dir):
    orig = coordinator.invoke_tool
    captured = {}

    def spy(args, *a, **kw):
        if args and Path(str(args[0])).name == "tspc-sched":
            cmd = [str(x) for x in args]
            captured["cmd"] = cmd
            man_p = Path(cmd[cmd.index("--manifest") + 1])
            ir_p = Path(cmd[1])
            captured["ir4_bytes"] = ir_p.read_bytes()
            out = orig(args, *a, **kw)
            captured["raw_man"] = json.loads(man_p.read_text())
            return out
        return orig(args, *a, **kw)

    coordinator.invoke_tool = spy
    try:
        compiled = compile_onnx(model, work_dir=work_dir, config=config)
    finally:
        coordinator.invoke_tool = orig
    assert "raw_man" in captured, "did not capture tspc-sched manifest"
    return compiled, captured["raw_man"], captured["ir4_bytes"], captured["cmd"]


class TestNativeImageLimit(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._old_hook = sys.unraisablehook
        sys.unraisablehook = self._unraisables.append

    def tearDown(self):
        sys.unraisablehook = self._old_hook
        self.assertEqual(self._unraisables, [])

    def test_01_raw_native_uncapped_omits_image_limit_and_executes(self):
        model, pairs, initial, feeds, step = _uncapped_image_sequence_model()
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    cfg = DeploymentConfig(profile=profile, optimize=optimize, state=pairs)
                    with tempfile.TemporaryDirectory() as td:
                        compiled, raw_man, _, _ = _capture_raw_sched_manifest(model, cfg, td)
                        self.assertNotIn("image_limit", raw_man)
                        if profile == "mini":
                            self.assertEqual(raw_man.get("format"), "opentsp.image-sequence.v1")
                            self.assertGreater(len(raw_man.get("images", [])), 1)
                        state = initial
                        with Session(compiled, f"{td}/{compiled.identity}", initial=initial) as session:
                            cursor = session.cursor
                            for feed in feeds[:2]:
                                cursor, outputs = session.step(cursor, feed)
                                exp_out, state = step(state, feed)
                                self.assertEqual(set(outputs), set(exp_out))
                                for k, exp in exp_out.items():
                                    np.testing.assert_allclose(outputs[k], exp, rtol=2e-5, atol=2e-5)

    def test_02_raw_native_explicit_cap_exact_and_iss_bits_with_bare_ots_asm(self):
        raw_asm = os.environ["OTS_ASM"]
        asm_src = Path(shutil.which(raw_asm) if "/" not in raw_asm else raw_asm).resolve()
        for profile in ("mini", "ref"):
            lanes = machine.load(profile).vlanes
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    cfg = DeploymentConfig(profile=profile, optimize=optimize, image_limit=1, sram_words=4)
                    with tempfile.TemporaryDirectory() as td:
                        pb = Path(td) / "pathbin"
                        pb.mkdir()
                        shutil.copy2(asm_src, pb / "ots-asm")
                        old_asm = os.environ.get("OTS_ASM")
                        old_path = os.environ.get("PATH")
                        old_cwd = Path.cwd()
                        try:
                            os.environ["OTS_ASM"] = "ots-asm"
                            os.environ["PATH"] = f"{pb}:/usr/bin:/bin"
                            os.chdir(td)
                            compiled, raw_man, _, _ = _capture_raw_sched_manifest(_chain_i32(lanes), cfg, td)
                            self.assertEqual(raw_man.get("format"), "opentsp.image-sequence.v1")
                            self.assertIs(type(raw_man.get("image_limit")), int)
                            self.assertEqual(raw_man["image_limit"], 1)
                            for frame in raw_man["images"]:
                                self.assertLessEqual(frame["end_op"] - frame["begin_op"], 1)
                            a = np.arange(lanes, dtype=np.int32) + 3
                            b = np.arange(lanes, dtype=np.int32) * 2 - 5
                            c = np.arange(lanes, dtype=np.int32) + 1
                            with deployment.load(compiled, driver=ISSDriver(profile, 1)) as handle:
                                out = handle.invoke({"a": a, "b": b, "c": c})
                                self.assertEqual(out.outputs["y"].tobytes(), ((a + b) - c).tobytes())
                        finally:
                            os.chdir(old_cwd)
                            if old_asm is None:
                                os.environ.pop("OTS_ASM", None)
                            else:
                                os.environ["OTS_ASM"] = old_asm
                            if old_path is None:
                                os.environ.pop("PATH", None)
                            else:
                                os.environ["PATH"] = old_path

    def test_03_native_rejects_invalid_and_contradictory_image_limit_ir(self):
        lanes = machine.load("mini").vlanes
        cfg = DeploymentConfig(profile="mini", image_limit=1, sram_words=4)
        with tempfile.TemporaryDirectory() as td:
            _, _, ir4_bytes, _ = _capture_raw_sched_manifest(_chain_i32(lanes), cfg, td)
            ir4_text = subprocess.run(
                [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--mlir-print-op-generic"],
                input=ir4_bytes,
                capture_output=True,
                check=True,
                timeout=30,
            ).stdout.decode("utf-8")
            self.assertIn("image_limit = 1 : i64", ir4_text)
            for label, repl in (
                ("negative_i64", "image_limit = -1 : i64"),
                ("wrong_width_i32", "image_limit = 1 : i32"),
                ("bool_true", "image_limit = true"),
                ("string_type", 'image_limit = "1"'),
                ("contradictory_cap_2", "image_limit = 2 : i64"),
                ("sentinel_0_on_capped_plan", "image_limit = 0 : i64"),
            ):
                with self.subTest(label=label):
                    mutated = re.sub(r"image_limit = 1 : i64", repl, ir4_text, count=1)
                    self.assertNotEqual(mutated, ir4_text)
                    in_p = Path(td) / f"bad_{label}.mlir"
                    out_p = Path(td) / f"bad_{label}.ots"
                    man_p = Path(td) / f"bad_{label}.json"
                    in_p.write_text(mutated)
                    r = subprocess.run(
                        [
                            os.environ["TSPC_SCHED"],
                            str(in_p),
                            "--machine=mini",
                            "-o",
                            str(out_p),
                            "--ots-asm",
                            os.environ["OTS_ASM"],
                            "--manifest",
                            str(man_p),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if label == "contradictory_cap_2":
                        # Verify both possible outcomes strictly: either rejected with no manifest,
                        # or if accepted by IR verifier on 1-op frames, emitted JSON preserves exact 2.
                        if r.returncode != 0:
                            self.assertFalse(man_p.exists())
                        else:
                            self.assertEqual(json.loads(man_p.read_text()).get("image_limit"), 2)
                    else:
                        self.assertNotEqual(r.returncode, 0, r.stderr)
                        self.assertFalse(man_p.exists())
                        self.assertRegex(r.stderr, r"(image[ _]limit|inconsistent schedule images)")

    def test_04_loader_remains_strict_on_zero_sentinel_tamper(self):
        model, pairs, _, _, _ = _uncapped_image_sequence_model()
        cfg = DeploymentConfig(profile="mini", state=pairs)
        with tempfile.TemporaryDirectory() as td:
            compiled = compile_onnx(model, work_dir=td, config=cfg)
            base = json.loads(compiled.path.read_text())
            self.assertNotIn("image_limit", base["native_manifest"])
            rec = copy.deepcopy(base)
            rec["native_manifest"]["image_limit"] = 0
            rec["provenance"]["build"] = build_seal(rec)
            payload = canonical(rec)
            p = Path(td) / "tamper.json"
            p.write_bytes(payload)
            with self.assertRaises(AdmissionError) as caught:
                deployment.admit(p, expected_identity=sha256(payload).hexdigest(), driver=ISSDriver("mini", 1))
            self.assertIn("image-sequence image_limit differs from config", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
