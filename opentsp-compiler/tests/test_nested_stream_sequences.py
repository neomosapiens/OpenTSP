"""End-to-end public admission/load/invoke tests for nested and mixed stream sequences."""

import argparse
import base64
import copy
import os
import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor
from tspc import _native_abi, deployment, iss, machine
from tspc.contracts import CompiledDeployment, DeploymentConfig, build_seal, canonical, config_dict, digest
from tspc.deployment import AdmissionError, ISSDriver
from tspc.faults import DeviceFault
from tspc.session import Session
from tspc._execution import Static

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
    inputs = [
        tensor("x0", [lanes], T.FLOAT), tensor("x1", [lanes], T.FLOAT), tensor("x2", [lanes], T.FLOAT),
        tensor("a0", [lanes], T.INT32), tensor("b0", [lanes], T.INT32), tensor("d0", [lanes], T.INT32),
        tensor("a1", [lanes], T.INT32), tensor("b1", [lanes], T.INT32), tensor("d1", [lanes], T.INT32),
    ]
    outputs = [
        tensor("y0", [lanes], T.FLOAT), tensor("y1", [lanes], T.FLOAT), tensor("y2", [lanes], T.FLOAT),
        tensor("y3", [lanes], T.INT32), tensor("y4", [lanes], T.INT32),
    ]
    return model(nodes, inputs, outputs)


def _five_neg_f32(lanes):
    nodes = [h.make_node("Neg", [f"x{j}"], [f"y{j}"]) for j in range(5)]
    inputs = [tensor(f"x{j}", [lanes], T.FLOAT) for j in range(5)]
    outputs = [tensor(f"y{j}", [lanes], T.FLOAT) for j in range(5)]
    return model(nodes, inputs, outputs)


def build_stream_bundle(profile, mode, onnx_model, schedule_opts, *, policy="device-resident", state=()):
    """Compile real ONNX via A/combo ec0b1135 CLI and package a genuine version-2 sealed deployment record."""
    raw = onnx_model.SerializeToString(deterministic=True)
    elf_tree, manifest, compiled_meta = d.compile_program(ARGS, profile, mode, raw, schedule_opts=schedule_opts)
    target = machine.load(profile)
    config = DeploymentConfig(profile=profile, ranks=1, stages=1, policy=policy, state=state)

    flat_objs = []
    flat_texts = []
    native_manifest = deepcopy(manifest)
    native_manifest["ir_sha256"] = compiled_meta["physical"]
    for launch, launch_elf in zip(native_manifest["launches"], elf_tree, strict=True):
        if launch.get("format") == "opentsp.image-sequence.v1":
            assert isinstance(launch_elf, list)
            for img, frame_elf in zip(launch["images"], launch_elf, strict=True):
                flat_texts.append(img.pop("assembly"))
                flat_objs.append(frame_elf)
        else:
            flat_texts.append(launch.pop("assembly"))
            flat_objs.append(launch_elf)

    abi = manifest["vector_abi"]
    dtype_map = {"f32": "float32", "i32": "int32", "f16": "float16", "i1": "bool"}
    in_ports = [
        {"name": p["name"], "dtype": dtype_map.get(p["dtype"], p["dtype"]), "shape": p["shape"]}
        for p in abi["input_types"]
    ]
    out_ports = [
        {"name": p["name"], "dtype": dtype_map.get(p["dtype"], p["dtype"]), "shape": p["shape"]}
        for p in abi["output_types"]
    ]
    src_hash = sha256(raw).hexdigest()
    plan_doc = {
        "kind": "native-ir0-ir4",
        "source": src_hash,
        "config": digest(config),
        "ranks": 1,
        "stages": 1,
    }
    tool_digests = [
        sha256(Path(p).read_bytes()).hexdigest()
        for p in (ARGS.driver, ARGS.opt, ARGS.sched, os.environ["OTS_ASM"])
    ]
    record = {
        "version": 2,
        "route": "static",
        "profile": profile,
        "machine": target.sha256,
        "source": src_hash,
        "semantics": {"format": "onnx", "ir_sha256": compiled_meta["physical"]},
        "config": config_dict(config),
        "plan": plan_doc,
        "inputs": in_ports,
        "outputs": out_ports,
        "vector_abi": deepcopy(abi),
        "native_manifest": native_manifest,
        "system": None,
        "layout": {"width": target.vlanes, "packed": True},
        "binding": [0],
        "requires": ["static-system", "quiescent-run", "replace-objects"],
        "receives": [],
        "peak_fifo": 0,
        "envelope": {"max_inflight": 1, "group": "synchronous", "issue": "serial"},
        "objects": [base64.b64encode(o).decode() for o in flat_objs],
        "object_digests": [sha256(o).hexdigest() for o in flat_objs],
        "image_bytes": sum(len(o) for o in flat_objs),
        "assembly": [sha256(t.encode()).hexdigest() for t in flat_texts],
        "provenance": {
            "pipeline": "native-ir0-ir4",
            "departure": None,
            "ir_sha256": compiled_meta["physical"],
            "compiler": tool_digests[1],
            "tools": tool_digests,
        },
    }
    record["port_binding"] = _native_abi.bind_ports(abi, native_manifest, in_ports, out_ports)

    # Calibrate real cycles through Static on real ISS.
    zero_feed = {p["name"]: np.zeros(p["shape"], dtype=np.dtype(p["dtype"])) for p in in_ports}
    dev = iss.create_system(target.asm_name, 1)
    eng = None
    try:
        eng = Static(record, dev)
        cal = eng.invoke(zero_feed, check_status=False)
        record["cycles"] = cal.cycles
    finally:
        if eng is not None:
            eng.close()
        if hasattr(dev, "close"):
            dev.close()
    record["provenance"]["build"] = build_seal(record)
    return record


def _write_bundle(record, folder):
    payload = canonical(record)
    path = Path(folder) / "bundle.json"
    path.write_bytes(payload)
    identity = sha256(payload).hexdigest()
    return path, identity


def _write_and_admit(record, folder, driver):
    path, identity = _write_bundle(record, folder)
    return deployment.admit(
        path,
        expected_identity=identity,
        driver=driver,
        expected_source=record["source"],
        expected_plan=digest(record["plan"]),
        expected_machine=record["machine"],
        expected_objects=tuple(record["object_digests"]),
    )


def _write_compiled(record, folder):
    path, identity = _write_bundle(record, folder)
    return CompiledDeployment(
        path=path,
        identity=identity,
        source=record["source"],
        plan=digest(record["plan"]),
        cycles=record["cycles"],
        route=record["route"],
        pipeline="native-ir0-ir4",
    )


def _reseal(record):
    record["plan"]["config"] = digest(record["config"])
    record["provenance"]["build"] = build_seal(record)
    return record


class TestConsumeNestedStream(unittest.TestCase):
    def test_01_nested_five_chains_public_load_invoke_and_recovery(self):
        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            m = _five_add_sub_i32(lanes)
            for mode in ("mandatory", "selected"):
                opts = "sram-words=4 image-limit=1" + (" mandatory-only=true" if mode == "mandatory" else "")
                with self.subTest(profile=profile, mode=mode):
                    record = build_stream_bundle(profile, mode, m, opts)
                    self.assertEqual(record["native_manifest"]["format"], "opentsp.stream-sequence.v1")
                    self.assertEqual(record["native_manifest"]["image_limit"], 1)
                    self.assertEqual(len(record["native_manifest"]["launches"]), 5)
                    self.assertEqual(len(record["objects"]), 10)

                    drv = ISSDriver(profile, 1)
                    with tempfile.TemporaryDirectory() as folder:
                        _write_and_admit(record, folder, drv)
                        compiled = _write_compiled(record, folder)
                        with deployment.load(compiled, driver=drv) as handle:
                            # First invoke with distinct non-zero inputs
                            f1, r1 = {}, {}
                            for j in range(5):
                                a = np.arange(lanes, dtype=np.int32) * (j + 1) + 7
                                b = np.arange(lanes, dtype=np.int32) * 3 - (j * 5 + 1)
                                dd = np.arange(lanes, dtype=np.int32) * 2 + j
                                f1[f"a{j}"], f1[f"b{j}"], f1[f"d{j}"] = a, b, dd
                                r1[f"y{j}"] = (a + b) - dd
                            out1 = handle.invoke(f1)
                            self.assertEqual(out1.cycles, record["cycles"])
                            for name, exp in r1.items():
                                self.assertEqual(out1.outputs[name].tobytes(), exp.tobytes())

                            # Second invoke with completely different values (incl negative & wrap)
                            f2, r2 = {}, {}
                            for j in range(5):
                                a = np.arange(lanes, dtype=np.int32) * (-2) + (j * 100 - 50)
                                b = np.arange(lanes, dtype=np.int32) * 5 + 19
                                dd = np.arange(lanes, dtype=np.int32) - (j + 3) * 13
                                f2[f"a{j}"], f2[f"b{j}"], f2[f"d{j}"] = a, b, dd
                                r2[f"y{j}"] = (a + b) - dd
                            out2 = handle.invoke(f2)
                            self.assertEqual(out2.cycles, record["cycles"])
                            for name, exp in r2.items():
                                self.assertEqual(out2.outputs[name].tobytes(), exp.tobytes())

                        # Stateless deployments must be rejected by Session without relaxing the guard.
                        journal = Path(folder) / f"stateless-{profile}-{mode}.db"
                        with self.assertRaisesRegex(AdmissionError, "checkpoint deployments require Session"):
                            Session(compiled, journal, initial={}, driver=drv)

                        # Supplemental stateless fault-injection control (never credited as public execution):
                        # mirrors compiler_runtime_authority_check.py _invoke(..., _max_cycles=1) to verify fencing & reload.
                        with deployment.load(compiled, driver=drv) as fenced_handle:
                            with self.assertRaises(DeviceFault) as fault_ctx:
                                fenced_handle._invoke(f1, None, _max_cycles=1)
                            fault = fault_ctx.exception
                            self.assertEqual(fault.code, "EXECUTION_FAILED")
                            self.assertEqual(fault.scope, "allocation")
                            self.assertFalse(fault.recoverable)
                            self.assertFalse(fault.pre_side_effect)
                            self.assertIn("stopped:", str(fault))
                            self.assertEqual(fenced_handle.status, "fenced")
                            with self.assertRaisesRegex(AdmissionError, "fenced"):
                                fenced_handle.invoke(f2)
                        # Fresh public load after fenced handle cleanly runs again with raw IEEE bytes.
                        with deployment.load(compiled, driver=drv) as handle2:
                            out3 = handle2.invoke(f2)
                            self.assertEqual(out3.cycles, record["cycles"])
                            for name, exp in r2.items():
                                self.assertEqual(out3.outputs[name].tobytes(), exp.tobytes())

    def test_05_nested_five_chains_checkpoint_session_recovery(self):
        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            m = _five_add_sub_i32(lanes)
            for mode in ("mandatory", "selected"):
                opts = "sram-words=4 image-limit=1" + (" mandatory-only=true" if mode == "mandatory" else "")
                with self.subTest(profile=profile, mode=mode):
                    record = build_stream_bundle(
                        profile,
                        mode,
                        m,
                        opts,
                        policy="host-checkpoint",
                        state=(("a0", "y0"),),
                    )
                    self.assertEqual(record["native_manifest"]["format"], "opentsp.stream-sequence.v1")
                    self.assertEqual(record["native_manifest"]["image_limit"], 1)
                    self.assertEqual(len(record["native_manifest"]["launches"]), 5)
                    self.assertEqual(len(record["objects"]), 10)
                    self.assertEqual(record["config"]["policy"], "host-checkpoint")
                    self.assertEqual(record["config"]["state"], (("a0", "y0"),))

                    drv = ISSDriver(profile, 1)
                    with tempfile.TemporaryDirectory() as folder:
                        _write_and_admit(record, folder, drv)
                        compiled = _write_compiled(record, folder)

                        # Checkpoint-bearing deployment must be rejected by stateless deployment.load().
                        with self.assertRaisesRegex(AdmissionError, "checkpoint deployments require Session"):
                            deployment.load(compiled, driver=drv)

                        def make_step(seed_off, s_val):
                            feeds, refs = {}, {}
                            for j in range(5):
                                a = s_val if j == 0 else (np.arange(lanes, dtype=np.int32) * (j + 1) + seed_off)
                                b = np.arange(lanes, dtype=np.int32) * 3 - (j * 5 + seed_off)
                                c = np.arange(lanes, dtype=np.int32) * (j + 2) + (seed_off - 3)
                                if j > 0:
                                    feeds[f"a{j}"] = a
                                feeds[f"b{j}"] = b
                                feeds[f"d{j}"] = c
                                refs[f"y{j}"] = (a + b) - c
                            return feeds, refs

                        s0 = np.arange(lanes, dtype=np.int32) + 11
                        s_reset = -np.arange(lanes, dtype=np.int32) * 2 + 23
                        f0, r0 = make_step(7, s0)
                        f_fault, _ = make_step(13, r0["y0"])
                        f_rec, r_rec = make_step(19, s_reset)
                        f_reopen, r_reopen = make_step(29, r_rec["y0"])

                        journal = Path(folder) / f"checkpoint-{profile}-{mode}.db"
                        with Session(compiled, journal, initial={"a0": s0}, driver=drv) as sess:
                            cur0 = sess.cursor
                            issued0 = sess.issued
                            # Step 0: clean public step using initial checkpoint state.
                            cur1, out1 = sess.step(cur0, f0)
                            self.assertEqual(cur1.ordinal, 1)
                            self.assertEqual(sess.issued, issued0 + 1)
                            for name, exp in r0.items():
                                self.assertEqual(out1[name].dtype, exp.dtype)
                                self.assertEqual(out1[name].shape, exp.shape)
                                self.assertEqual(out1[name].tobytes(), exp.tobytes())

                            # Step 1: genuine in-flight failure via tight cycle budget on feedback state.
                            with self.assertRaises(DeviceFault) as fault_ctx:
                                sess.step(cur1, f_fault, _max_cycles=1)
                            fault = fault_ctx.exception
                            self.assertEqual(fault.code, "EXECUTION_FAILED")
                            self.assertEqual(fault.scope, "allocation")
                            self.assertFalse(fault.recoverable)
                            self.assertFalse(fault.pre_side_effect)
                            self.assertIn("stopped:", str(fault))
                            self.assertEqual(sess.issued, issued0 + 2)
                            self.assertEqual(sess.cursor, cur1)
                            self.assertEqual(sess.phase, "prepared")
                            self.assertTrue(sess.uncertain)
                            self.assertEqual(sess._device.status, "fenced")

                            with self.assertRaisesRegex(AdmissionError, "uncertain launch requires reset"):
                                sess.step(cur1, f_rec)

                            # Public reset restores idle ready state with incremented term and incarnation.
                            cur_reset = sess.reset(cur1, {"a0": s_reset})
                            self.assertEqual(cur_reset.term, cur1.term + 1)
                            self.assertEqual(cur_reset.incarnation, cur1.incarnation + 1)
                            self.assertEqual(cur_reset.ordinal, 0)
                            self.assertEqual(sess.phase, "idle")
                            self.assertFalse(sess.uncertain)
                            self.assertEqual(sess._device.status, "ready")

                            # Clean public step after reset produces exact raw IEEE bytes from s_reset.
                            cur_ok, out_rec = sess.step(cur_reset, f_rec)
                            self.assertEqual(cur_ok.ordinal, 1)
                            self.assertEqual(sess.issued, issued0 + 3)
                            for name, exp in r_rec.items():
                                self.assertEqual(out_rec[name].dtype, exp.dtype)
                                self.assertEqual(out_rec[name].shape, exp.shape)
                                self.assertEqual(out_rec[name].tobytes(), exp.tobytes())

                        # Reopen persisted checkpoint journal without initial and confirm state feedback order.
                        with Session(compiled, journal, driver=drv) as sess2:
                            self.assertEqual(sess2.cursor.ordinal, 1)
                            self.assertGreater(sess2.cursor.term, cur_ok.term)
                            cur2, out2 = sess2.step(sess2.cursor, f_reopen)
                            self.assertEqual(cur2.ordinal, 2)
                            for name, exp in r_reopen.items():
                                self.assertEqual(out2[name].dtype, exp.dtype)
                                self.assertEqual(out2[name].shape, exp.shape)
                                self.assertEqual(out2[name].tobytes(), exp.tobytes())

    def test_02_mixed_flat_and_nested_public_load_invoke(self):
        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            m = _mixed_flat_and_nested(lanes)
            opts = "sram-words=4 image-limit=1 mandatory-only=true"
            with self.subTest(profile=profile):
                record = build_stream_bundle(profile, "mandatory", m, opts)
                fmts = [l.get("format") for l in record["native_manifest"]["launches"]]
                self.assertIn(None, fmts)
                self.assertIn("opentsp.image-sequence.v1", fmts)
                self.assertEqual(len(record["objects"]), 7)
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
                drv = ISSDriver(profile, 1)
                with tempfile.TemporaryDirectory() as folder:
                    _write_and_admit(record, folder, drv)
                    compiled = _write_compiled(record, folder)
                    with deployment.load(compiled, driver=drv) as handle:
                        out = handle.invoke(feeds)
                        self.assertEqual(out.cycles, record["cycles"])
                        for name, exp in refs.items():
                            self.assertEqual(out.outputs[name].tobytes(), exp.tobytes())

    def test_03_flat_stream_with_image_limit_compatible(self):
        lanes = d.PROFILES["mini"]
        m = _five_neg_f32(lanes)
        record = build_stream_bundle("mini", "mandatory", m, "sram-words=4 image-limit=1 mandatory-only=true")
        self.assertEqual(record["native_manifest"]["image_limit"], 1)
        self.assertEqual(len(record["objects"]), 5)
        feeds = {f"x{j}": np.arange(lanes, dtype=np.float32) * (j + 1) - 11.5 for j in range(5)}
        drv = ISSDriver("mini", 1)
        with tempfile.TemporaryDirectory() as folder:
            _write_and_admit(record, folder, drv)
            compiled = _write_compiled(record, folder)
            with deployment.load(compiled, driver=drv) as handle:
                out = handle.invoke(feeds)
                self.assertEqual(out.cycles, record["cycles"])
                for j in range(5):
                    self.assertEqual(out.outputs[f"y{j}"].tobytes(), (-feeds[f"x{j}"]).tobytes())

    def test_04_tampered_nested_stream_rejected_before_launch(self):
        lanes = d.PROFILES["mini"]
        base = build_stream_bundle(
            "mini", "mandatory", _five_add_sub_i32(lanes), "sram-words=4 image-limit=1 mandatory-only=true"
        )
        drv = ISSDriver("mini", 1)

        def drop_last_frame(doc):
            doc["objects"] = doc["objects"][:-1]
            doc["object_digests"] = doc["object_digests"][:-1]
            doc["assembly"] = doc["assembly"][:-1]
            doc["image_bytes"] = sum(len(base64.b64decode(o)) for o in doc["objects"])

        def drop_top_limit(doc):
            doc["native_manifest"].pop("image_limit")

        def raise_top_limit(doc):
            doc["native_manifest"]["image_limit"] = 2

        def mismatch_launch_limit(doc):
            doc["native_manifest"]["launches"][0]["image_limit"] = 2

        def lie_both_limits_over_frame(doc):
            doc["native_manifest"]["image_limit"] = 1
            doc["native_manifest"]["launches"][0]["image_limit"] = 1
            doc["native_manifest"]["launches"][0]["images"][0]["end_op"] = 2
            doc["native_manifest"]["launches"][0]["images"][1]["begin_op"] = 2
            doc["native_manifest"]["launches"][0]["images"][1]["end_op"] = 3

        def reorder_launch(doc):
            doc["native_manifest"]["launches"][0]["ordinal"] = 1
            doc["native_manifest"]["launches"][1]["ordinal"] = 0

        def duplicate_result(doc):
            doc["native_manifest"]["launches"][1]["result_indices"] = [0]

        def invalid_upload_overlap(doc):
            img0 = doc["native_manifest"]["launches"][0]["images"][0]
            arg_home = img0["args"][0]["home"]
            img0["preload"].append({
                "kind": "bytes",
                "home": arg_home,
                "planes": ["00" * lanes for _ in arg_home["slices"]],
            })

        def bad_frame_live_out(doc):
            doc["native_manifest"]["launches"][0]["images"][0]["live_out"] = []

        def combined_cap_lie_flat_in_nested(doc):
            doc["native_manifest"]["launches"][0]["format"] = "single"

        cases = [
            ("missing frame object", "stream frame object count mismatch", drop_last_frame),
            ("dropped top image_limit", "invalid nested stream image-sequence", drop_top_limit),
            ("raised top image_limit", "invalid nested stream image-sequence", raise_top_limit),
            ("mismatched launch image_limit", "invalid nested stream image-sequence", mismatch_launch_limit),
            ("combined cap lie", "nested stream image exceeds cap", lie_both_limits_over_frame),
            ("reordered launch ordinal", "invalid stream launch metadata", reorder_launch),
            ("duplicate result index", "duplicate stream result index", duplicate_result),
            ("overlapping upload", "image load overlaps live data or another load", invalid_upload_overlap),
            ("broken live_in/live_out", "missing or moved live value", bad_frame_live_out),
            ("flat launch hiding images", "stream launch exceeds image_limit", combined_cap_lie_flat_in_nested),
        ]
        for label, expected, mutate in cases:
            with self.subTest(label=label):
                rec = _reseal(copy.deepcopy(base))
                mutate(rec)
                _reseal(rec)
                with tempfile.TemporaryDirectory() as folder:
                    with self.assertRaises(AdmissionError) as caught:
                        _write_and_admit(rec, folder, drv)
                    self.assertIn(expected, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
