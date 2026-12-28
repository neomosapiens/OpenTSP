"""Regression tests for runtime authority, lifecycle wiring, cancellation, and page leases."""

from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
import unittest.mock as mock

import numpy as np
from onnx import TensorProto as T, helper as h

from tspc import machine
from tspc.runtime_authority import AllocationRegistry, FencedDevice, _BoundDeviceSystem
from tspc.contracts import DeploymentConfig as Config, canonical, decode
from tspc.deployment import ISSDriver, Loaded, admit, load
from tspc.executor import StepBatch
from tspc.faults import AdmissionError, DeviceFault
from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
from tspc.pipeline import compile_onnx
from tspc.session import Session


def _tensor(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _stateful_chain_onnx(shape):
    nodes = [
        h.make_node("Add", ["x0", "delta"], ["x1"]),
        h.make_node("Add", ["x1", "delta"], ["x2"]),
    ]
    return h.make_model(
        h.make_graph(
            nodes,
            "runtime_state_chain",
            [_tensor("x0", shape), _tensor("delta", shape)],
            [_tensor("x2", shape)],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )


def _feed(shape, value):
    return np.full(shape, value, dtype=np.float32)


def _mock_device():
    dev = mock.Mock()
    dev.run.return_value = {"reason": "done"}
    dev.cycles.return_value = 10
    dev.read_words.return_value = bytes(64)
    return dev


def _make_kv_bundle(root: Path, *, num_stages: int = 1, include_run_cycles: bool = False):
    root.mkdir(parents=True, exist_ok=True)
    profile = "mini"
    slots = 32
    page_size = 16
    state_slots = 2
    m = machine.load(profile)
    vl = m.vlanes
    head_dim = min(16, vl)
    links = [{"a": [0, 0], "b": [1, 0]}] if num_stages == 2 else []
    (root / "topology.json").write_text(json.dumps({"chips": num_stages, "links": links}))
    (root / "stage_plan.json").write_text(
        json.dumps(
            {
                "profile": profile,
                "version": 1,
                "rows": 1,
                "page_size": page_size,
                "meshes": [{"name": "m"}],
                "stages": [{"id": i} for i in range(num_stages)],
            }
        )
    )
    (root / "stage.l1.mlir").write_text("module {}\n")
    cyc = 24
    q0 = "\n  ".join(f"MEM[{k}]: read 0x40, E:{k}, 0x0" for k in range(4))
    q1 = "\n  ".join(f"MEM[{4 + k}]: read 0x40, E:{4 + k}, 0x0" for k in range(4))
    wr = "\n  ".join(f"MEM[{k}]: write 0x40, W:{k}, 0x0" for k in range(4))
    ots_body = (
        f".arch opentsp-tsa\n.profile {profile}\n.section text\n"
        f"bundle @cycle={cyc - 7} {{\n  {q1}\n}}\n"
        f"bundle @cycle={cyc - 6} {{\n  {q0}\n}}\n"
        f"bundle @cycle={cyc} {{\n  VXM[0]: add.f32 W:0, E:0, E:4\n}}\n"
        f"bundle @cycle={cyc + 8} {{\n  {wr}\n}}\n"
    )
    (root / "stage.ots").write_text(ots_body)

    timing_table = {"schedule_end": 1, "chip_end": [1], "profile": profile}
    if include_run_cycles:
        timing_table["run_cycles"] = 34

    stage0_manifest = {
        "version": 1,
        "chips": 1,
        "machine": {"profile": profile, "sha256": m.sha256},
        "topology": [],
        "timing_table": dict(timing_table),
        "results": [{"chip": 0, "home": {"slices": [8, 9, 10, 11], "addr": 0, "dtype": "f32"}}],
        "arg_listing": [["slots", "0"], ["sslots", "0"]],
        "chip": [
            {
                "ots": "stage.ots",
                "last": 1,
                "instructions": 1,
                "stats": {},
                "args": [{"index": 0, "home": None}, {"index": 1, "home": None}],
                "results": [],
                "preload": [],
                "text_words": [],
                "paged_words": [],
                "pools": [
                    {
                        "sym": "kv_pool",
                        "rows": slots,
                        "cols": head_dim,
                        "v": {
                            "0": {
                                "pair": [0, 1],
                                "base": 0,
                                "sink": slots,
                                "map": {"slices": [4, 5, 6, 7], "addr": 0, "dtype": "i32"},
                            }
                        },
                        "k": {},
                    }
                ],
                "spools": [],
                "runtime": [
                    {
                        "kind": "vmap",
                        "sym": "kv_pool",
                        "chunk": 0,
                        "row": 0,
                        "arg": 0,
                        "home": {"slices": [4, 5, 6, 7], "addr": 0, "dtype": "i32"},
                    }
                ],
            }
        ],
        "state_layout": {
            "version": 1,
            "machine_profile": profile,
            "vl": vl,
            "argument_bounds": [
                {"arg": 0, "limit": slots, "write": True},
                {"arg": 1, "limit": state_slots + 1, "write": False},
            ],
            "tensors": [
                {
                    "origin": "kv_pool",
                    "kind": "kv_pool",
                    "logical_shape": [slots, 1, head_dim],
                    "placements": [
                        {
                            "storage": "kv_pool",
                            "chip": 0,
                            "sym": "kv_pool",
                            "rows": slots,
                            "cols": head_dim,
                            "slot_start": 0,
                            "slot_count": slots,
                            "total_slots": slots,
                            "head_start": 0,
                            "head_count": 1,
                            "total_heads": 1,
                            "head_dim": head_dim,
                            "v_chunks": [{"chunk": 0, "pair": [0, 1], "base": 0}],
                        }
                    ],
                }
            ],
        },
    }
    (root / "stage0.json").write_text(json.dumps(stage0_manifest))

    templates = {
        "t0": {
            "tmpl_id": 0,
            "chips": 1,
            "system_manifest": "stage0.json",
            "l1_mlir": "stage.l1.mlir",
            "stage_plan": "stage_plan.json",
            "arg_specs": [
                ["x", [1, vl], "f32", "runtime"],
                ["slots", [1], "i32", "runtime"],
                ["sslots", [1], "i32", "runtime"],
                ["kv_pool", [slots, 1, head_dim], "f16", "state"],
            ],
            "out_specs": [[[1, 4], "f32"]],
        }
    }
    if num_stages == 1:
        stages = [
            {
                "dp_rank": 0,
                "stage_id": 0,
                "phys_chips": [0],
                "tmpl_key": "t0",
                "template_id": 0,
                "sym_remap": {},
                "stage_io": {
                    "in_keys": ["arg:x", "arg:slots", "arg:sslots", "state:kv_pool"],
                    "out_keys": ["out:0"],
                    "out_returns": [0],
                },
            }
        ]
        boundaries = []
    elif num_stages == 2:
        stage1_manifest = {
            "version": 1,
            "chips": 1,
            "machine": {"profile": profile, "sha256": m.sha256},
            "topology": [],
            "timing_table": dict(timing_table),
            "results": [{"chip": 0, "home": {"slices": [8, 9, 10, 11], "addr": 0, "dtype": "f32"}}],
            "arg_listing": [],
            "chip": [
                {
                    "ots": "stage.ots",
                    "last": 1,
                    "instructions": 1,
                    "stats": {},
                    "args": [],
                    "results": [],
                    "preload": [],
                    "text_words": [],
                    "paged_words": [],
                    "pools": [],
                    "spools": [],
                    "runtime": [],
                }
            ],
            "state_layout": {
                "version": 1,
                "machine_profile": profile,
                "vl": vl,
                "argument_bounds": [],
                "tensors": [],
            },
        }
        (root / "stage1.json").write_text(json.dumps(stage1_manifest))
        templates["t1"] = {
            "tmpl_id": 1,
            "chips": 1,
            "system_manifest": "stage1.json",
            "l1_mlir": "stage.l1.mlir",
            "stage_plan": "stage_plan.json",
            "arg_specs": [["h", [1, 4], "f32", "runtime"]],
            "out_specs": [[[1, 4], "f32"]],
        }
        stages = [
            {
                "dp_rank": 0,
                "stage_id": 0,
                "phys_chips": [0],
                "tmpl_key": "t0",
                "template_id": 0,
                "sym_remap": {},
                "stage_io": {
                    "in_keys": ["arg:x", "arg:slots", "arg:sslots", "state:kv_pool"],
                    "out_keys": ["ssa:h"],
                    "out_returns": [-1],
                },
            },
            {
                "dp_rank": 0,
                "stage_id": 1,
                "phys_chips": [1],
                "tmpl_key": "t1",
                "template_id": 1,
                "sym_remap": {},
                "stage_io": {"in_keys": ["ssa:h"], "out_keys": ["out:0"], "out_returns": [0]},
            },
        ]
        boundaries = [
            {
                "dp_rank": 0,
                "src_stage": 0,
                "dst_stage": 1,
                "out_key": "ssa:h",
                "in_key": "ssa:h",
                "shape": [1, 4],
                "dtype": "f32",
                "src_chip": 0,
                "dst_chip": 1,
            }
        ]
    else:
        raise ValueError(num_stages)

    data = {
        "version": 1,
        "contract_version": "0.1",
        "profile": profile,
        "rows": 1,
        "groups": 1,
        "slots": slots,
        "state_slots": state_slots,
        "page_size": page_size,
        "capacity": {"context": slots},
        "dp_replicas": 1,
        "model_id": "kv_lease_model",
        "weight_dtype": "f16",
        "input_mode": "hidden_states",
        "output_mode": "full_logits",
        "executes": ["decoder_layer"],
        "layers": 1,
        "vocab_size": 4,
        "window": 0,
        "topology": "topology.json",
        "templates": templates,
        "stages": stages,
        "boundaries": boundaries,
    }
    data["artifacts"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.iterdir())
        if p.is_file() and p.name != "deployment.json"
    }
    (root / "deployment.json").write_text(json.dumps(data))
    return DeploymentManifest.read(root / "deployment.json")


def _kv_batch(vl):
    return StepBatch(
        inputs={"x": np.zeros((1, vl), np.float32)},
        slot_mapping=np.array([2], np.int32),
        page_table=np.array([[1, 0]], np.int32),
        visible_lens=np.array([2], np.int32),
        cu_seqlens_q=np.array([0, 1], np.int32),
        state_slot_ids=np.array([0], np.int32),
        logits_rows=np.array([0], np.int32),
    )


class RuntimeAuthorityRegressionTest(unittest.TestCase):
    def test_bound_device_view_pins_issued_term(self):
        mock_dev = _mock_device()
        f = FencedDevice(mock_dev, chips=1)
        f.arm(1)
        v1 = f.device_view()
        f.revoke()
        f.arm(2)

        for action in (
            lambda: v1.write_words(0, 0, 0, b"1234"),
            lambda: v1.load_object(0, b"elf"),
            lambda: v1.restart(),
            lambda: v1.run(),
            lambda: v1.replace_objects([b"elf"]),
        ):
            with self.assertRaises(DeviceFault) as ctx:
                action()
            self.assertEqual(ctx.exception.code, "STALE_WRITER")

        self.assertEqual(mock_dev.write_words.call_count, 0)
        self.assertEqual(mock_dev.load_object.call_count, 0)
        self.assertEqual(mock_dev.restart.call_count, 0)
        self.assertEqual(mock_dev.run.call_count, 0)
        self.assertEqual(mock_dev.replace_objects.call_count, 0)
        self.assertEqual(f.issued_commands, [])

        v2 = f.device_view()
        v2.write_words(0, 0, 0, b"5678")
        self.assertEqual(mock_dev.write_words.call_count, 1)
        self.assertEqual(f.issued_commands, [("write_words", 2, 0, 0, 0)])

        f.revoke()
        for bad_term in (2, 1):
            with self.assertRaises(DeviceFault) as ctx:
                f.arm(bad_term)
            self.assertEqual(ctx.exception.code, "STALE_WRITER")

    def test_stale_reservation_release_cannot_close_new_owner_or_active_invocation(self):
        r = AllocationRegistry()
        a = r.reserve("mini", [0])
        a.release()
        b = r.reserve("mini", [0])

        a.release()
        a.release(force=True)
        self.assertEqual(b.status, "admitted")
        self.assertEqual(r.status("mini", 0), "admitted")
        with self.assertRaises(ValueError):
            r.reserve("mini", [0])

        b.transition("provisioning")
        b.transition("ready")
        b.transition("in-flight")
        b.active_invocations.add("inv-1")
        with self.assertRaises(DeviceFault) as ctx:
            b.release(force=False)
        self.assertEqual(ctx.exception.code, "UNDRAINED_DEVICE")
        self.assertEqual(b.status, "in-flight")
        self.assertEqual(r.status("mini", 0), "in-flight")

        c1 = r.reserve("mini", [1])
        c2 = r.reserve("mini", [2])
        c2.transition("fenced")
        with self.assertRaises(DeviceFault) as ctx:
            r.release("mini", [1, 2], force=False)
        self.assertEqual(ctx.exception.code, "QUARANTINED_DEVICE")
        self.assertEqual(c1.status, "admitted")
        self.assertEqual(r.status("mini", 1), "admitted")
        self.assertEqual(r.status("mini", 2), "fenced")

    def test_admit_cluster_and_bundle_loader_enforce_registry_and_fenced_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man1 = _make_kv_bundle(root / "one", num_stages=1, include_run_cycles=False)
            reg = AllocationRegistry()
            adm = admit_cluster(man1, [0], {"chips": 1, "links": []}, registry=reg)
            self.assertIsNotNone(getattr(adm, "reservation", None))
            self.assertEqual(reg.status("mini", 0), "admitted")
            with self.assertRaises(AdmissionError):
                admit_cluster(man1, [0], {"chips": 1, "links": []}, registry=reg)

            cluster = BundleLoader(os.environ["OTS_ASM"]).load(adm, lambda _: np.zeros(1))
            try:
                self.assertEqual(reg.status("mini", 0), "ready")
                sys_dev = cluster.replicas[0].program.stages[0].runtime.sys
                self.assertIsInstance(sys_dev, _BoundDeviceSystem)
            finally:
                cluster.close()
            self.assertIsNone(reg.status("mini", 0))
            adm_again = admit_cluster(man1, [0], {"chips": 1, "links": []}, registry=reg)
            adm_again.reservation.release(force=True)

            man2 = _make_kv_bundle(root / "two", num_stages=2, include_run_cycles=True)
            reg2 = AllocationRegistry()
            adm2 = admit_cluster(
                man2,
                [0, 1],
                {"chips": 2, "links": [{"a": [0, 0], "b": [1, 0]}]},
                registry=reg2,
            )
            closed_flags = []

            def partial_driver(asm_name, phys_chips, topology, **opts):
                if tuple(phys_chips) == (1,):
                    raise RuntimeError("injected stage 1 driver failure")
                dev = _mock_device()
                dev.close.side_effect = lambda: closed_flags.append(tuple(phys_chips))
                return dev

            with self.assertRaises(DeviceFault):
                BundleLoader(os.environ["OTS_ASM"]).load(
                    adm2, lambda _: np.zeros(1), device_driver=partial_driver
                )
            self.assertEqual(closed_flags, [(0,)])
            self.assertEqual(reg2.status("mini", 0), "fenced")
            self.assertEqual(reg2.status("mini", 1), "fenced")

    def test_prepared_step_consumed_and_cancelled_by_session_step(self):
        shape = (2, 16)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dep = compile_onnx(
                _stateful_chain_onnx(shape),
                config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
                work_dir=root / "dep",
            )
            with Session(dep, root / "prep.db", initial={"x0": _feed(shape, 2.0)}) as s:
                prep = s.prepare_step(s.cursor, {"delta": _feed(shape, 1.0)})
                s.cancel(prep)
                with self.assertRaises(AdmissionError):
                    s.step(prep)
                self.assertEqual(s.issued, 0)
                self.assertEqual(s.cursor.ordinal, 0)

                prep2 = s.prepare_step(s.cursor, {"delta": _feed(shape, 2.0)})
                c1, out1 = s.step(prep2)
                self.assertEqual(c1.ordinal, 1)
                self.assertEqual(s.issued, 1)
                self.assertTrue(prep2.consumed)
                np.testing.assert_allclose(out1["x2"], _feed(shape, 6.0))

                with self.assertRaises(AdmissionError):
                    s.cancel(prep2)
                with self.assertRaises(AdmissionError):
                    s.step(prep2)
                self.assertEqual(s.issued, 1)

                prep3 = s.prepare_step(s.cursor, {"delta": _feed(shape, 1.0)})
                c2, _ = s.step(s.cursor, {"delta": _feed(shape, 1.0)})
                self.assertEqual(c2.ordinal, 2)
                with self.assertRaises(AdmissionError):
                    s.step(prep3)

    def test_concurrent_cancel_inflight_preempts_live_step_commit(self):
        shape = (2, 16)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dep = compile_onnx(
                _stateful_chain_onnx(shape),
                config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
                work_dir=root / "dep",
            )
            with Session(dep, root / "race.db", initial={"x0": _feed(shape, 2.0)}) as s:
                c0 = s.cursor
                entered = threading.Event()
                unblock = threading.Event()
                t1_outcome = []
                t2_outcome = []

                def pause_at_input0(stage_name):
                    if stage_name == "input0":
                        entered.set()
                        unblock.wait(timeout=10)

                def run_step():
                    try:
                        res = s.step(c0, {"delta": _feed(shape, 3.0)}, _hook=pause_at_input0)
                        t1_outcome.append(("ok", res))
                    except BaseException as exc:
                        t1_outcome.append(("err", exc))

                def run_cancel():
                    try:
                        s.cancel_inflight()
                        t2_outcome.append(("ok", None))
                    except BaseException as exc:
                        t2_outcome.append(("err", exc))

                t1 = threading.Thread(target=run_step)
                t1.start()
                self.assertTrue(entered.wait(timeout=10))
                t2 = threading.Thread(target=run_cancel)
                t2.start()
                threading.Event().wait(0.15)
                unblock.set()
                t1.join(timeout=10)
                t2.join(timeout=10)

                self.assertEqual(len(t2_outcome), 1)
                self.assertEqual(t2_outcome[0][0], "ok", t2_outcome)
                self.assertEqual(len(t1_outcome), 1)
                self.assertEqual(t1_outcome[0][0], "err", t1_outcome)
                self.assertIsInstance(t1_outcome[0][1], (AdmissionError, DeviceFault))
                self.assertEqual(s.phase, "failed")
                self.assertTrue(s.uncertain)
                self.assertEqual(s.cursor.ordinal, 0)

                cur = s.reset(s.cursor, {"x0": _feed(shape, 2.0)})
                _, out = s.step(cur, {"delta": _feed(shape, 1.0)})
                np.testing.assert_allclose(out["x2"], _feed(shape, 4.0))

    def test_failed_migrate_does_not_leave_idle_session_with_fenced_device(self):
        s_small = (2, 16)
        s_grown = (4, 16)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dep_small = compile_onnx(
                _stateful_chain_onnx(s_small),
                config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
                work_dir=root / "small",
            )
            dep_grown = compile_onnx(
                _stateful_chain_onnx(s_grown),
                config=Config(profile="ref", ranks=2, stages=2, policy="host-checkpoint", state=(("x0", "x2"),)),
                work_dir=root / "grown",
            )
            with Session(dep_small, root / "mig.db", initial={"x0": _feed(s_small, 2.0)}) as s:
                c1, out1 = s.step(s.cursor, {"delta": _feed(s_small, 1.0)})
                np.testing.assert_allclose(out1["x2"], _feed(s_small, 4.0))
                old_term_cursor = c1

                def fail_copy1(stage_name):
                    if stage_name == "copy1":
                        raise RuntimeError("injected target rank 1 failure")

                with self.assertRaises((DeviceFault, AdmissionError, RuntimeError)):
                    s.migrate(
                        c1,
                        dep_grown,
                        state_transform=lambda st: {
                            "x0": np.concatenate([st["x0"], _feed((2, 16), 0.0)], axis=0)
                        },
                        state_capacity=6,
                        _hook=fail_copy1,
                    )

                self.assertEqual(s.phase, "idle")
                self.assertGreater(s.cursor.term, 1)
                with self.assertRaises(AdmissionError):
                    s.step(old_term_cursor, {"delta": _feed(s_small, 2.0)})

                c2, out2 = s.step(s.cursor, {"delta": _feed(s_small, 2.0)})
                self.assertEqual(c2.ordinal, 2)
                np.testing.assert_allclose(out2["x2"], _feed(s_small, 8.0))

    def test_session_reset_rebinds_device_view_and_fences_old_view(self):
        shape = (2, 16)
        vl = machine.load("mini").vlanes
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dep = compile_onnx(
                _stateful_chain_onnx(shape),
                config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
                work_dir=root / "dep",
            )
            with Session(dep, root / "reset_view.db", initial={"x0": _feed(shape, 2.0)}) as s:
                old_view = s._device._engine.device
                c1, out1 = s.step(s.cursor, {"delta": _feed(shape, 1.0)})
                np.testing.assert_allclose(out1["x2"], _feed(shape, 4.0))

                c_reset = s.reset(c1, {"x0": _feed(shape, 2.0)})
                self.assertGreater(c_reset.term, c1.term)
                with self.assertRaises(DeviceFault) as ctx:
                    s._device._worker.submit(
                        lambda: old_view.write_words(0, 0, 0, bytes(vl * 4))
                    ).result()
                self.assertEqual(ctx.exception.code, "STALE_WRITER")

                _, out2 = s.step(c_reset, {"delta": _feed(shape, 2.0)})
                np.testing.assert_allclose(out2["x2"], _feed(shape, 6.0))

    def test_replica_executor_live_page_leases_pin_and_advance_version(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = _make_kv_bundle(root, num_stages=1, include_run_cycles=False)
            adm = admit_cluster(man, [0], {"chips": 1, "links": []})
            cluster = BundleLoader(os.environ["OTS_ASM"]).load(adm, lambda _: np.zeros(1))
            try:
                rep = cluster.replicas[0]
                rt = rep.program.stages[0].runtime
                vl = rt.machine.vlanes
                self.assertEqual(rep.page_leases.version(0), 0)
                self.assertEqual(rep.page_leases.version(1), 0)

                rep.zero_pages([0])
                self.assertEqual(rep.page_leases.version(0), 1)
                rep.copy_pages([0], [1])
                self.assertEqual(rep.page_leases.version(1), 1)
                self.assertEqual(rep.page_leases.version(0), 1)

                orig_step = rt.step
                observed = {}

                def wrapped_step(args, slot, max_cycles=None, *, step_hook=None):
                    p0 = rep.page_leases._pages[0]
                    p1 = rep.page_leases._pages[1]
                    observed["p0_pins"] = set(p0.pins)
                    observed["p1_pins"] = set(p1.pins)
                    observed["p0_writer"] = p0.writer
                    observed["p1_readers"] = set(p1.readers)
                    with self.assertRaises(DeviceFault) as c_zero:
                        rep.zero_pages([1])
                    observed["zero_err"] = c_zero.exception.code
                    with self.assertRaises(DeviceFault) as c_copy:
                        rep.copy_pages([0], [1])
                    observed["copy_err"] = c_copy.exception.code
                    return orig_step(args, slot, max_cycles=max_cycles, step_hook=step_hook)

                rt.step = wrapped_step
                batch = StepBatch(
                    inputs={"x": np.zeros((1, vl), np.float32)},
                    slot_mapping=np.array([2], np.int32),
                    page_table=np.array([[1, 0]], np.int32),
                    visible_lens=np.array([2], np.int32),
                    cu_seqlens_q=np.array([0, 1], np.int32),
                    state_slot_ids=np.array([0], np.int32),
                    logits_rows=np.array([0], np.int32),
                )
                rep.step(batch)

                self.assertTrue(observed["p0_pins"])
                self.assertTrue(observed["p1_pins"])
                self.assertIsNotNone(observed["p0_writer"])
                self.assertTrue(observed["p1_readers"])
                self.assertEqual(observed["zero_err"], "EARLY_PAGE_REUSE")
                self.assertEqual(observed["copy_err"], "EARLY_PAGE_REUSE")

                self.assertEqual(rep.page_leases._pages[0].pins, set())
                self.assertEqual(rep.page_leases._pages[1].pins, set())
                self.assertIsNone(rep.page_leases._pages[0].writer)
                self.assertEqual(rep.page_leases._pages[1].readers, set())
                self.assertEqual(rep.page_leases.version(0), 2)
                self.assertEqual(rep.page_leases.version(1), 1)
            finally:
                cluster.close()

    def test_superseded_view_cannot_wind_down_its_successor(self):
        dev = _mock_device()
        f = FencedDevice(dev, chips=1)
        f.arm(1)
        old = f.device_view()
        f.revoke()
        f.arm(2)
        new = f.device_view()
        for action in (old.drain, old.close, old.observe_link_receives, lambda: old.drain_link_receives(0)):
            with self.assertRaises(DeviceFault) as ctx:
                action()
            self.assertEqual(ctx.exception.code, "STALE_WRITER")
            self.assertEqual(f.armed_term, 2)
        self.assertEqual((dev.close.call_count, dev.drain_link_receives.call_count), (0, 0))
        new.write_words(0, 0, 0, b"live")

        # The latest writer still winds down its own term, also once revoked.
        f.revoke()
        self.assertTrue(new.drain()["drained"])
        new.close()
        self.assertEqual(dev.close.call_count, 1)

    def test_admission_loads_once_and_only_while_it_owns_its_chips(self):
        with tempfile.TemporaryDirectory() as td:
            man = _make_kv_bundle(Path(td), num_stages=1, include_run_cycles=False)
            topology = {"chips": 1, "links": []}
            reg = AllocationRegistry()
            loader = BundleLoader(os.environ["OTS_ASM"])
            created = []

            def driver(*args, **options):
                created.append(args)
                raise AssertionError("a refused admission must not create a device")

            adm = admit_cluster(man, [0], topology, registry=reg)
            first = loader.load(adm, lambda _: np.zeros(1))
            batch = _kv_batch(first.replicas[0].program.stages[0].runtime.machine.vlanes)
            with self.assertRaises(AdmissionError):
                loader.load(adm, lambda _: np.zeros(1), device_driver=driver)
            self.assertEqual(reg.status("mini", 0), "ready")

            # Releasing or closing inside a step cannot hand its chips to someone else.
            rt, seen = first.replicas[0].program.stages[0].runtime, []
            step = rt.step

            def reentrant(*args, **kwargs):
                seen.append(reg.status("mini", 0))
                for action in (adm.reservation.release, first.close):
                    with self.assertRaises(DeviceFault) as ctx:
                        action()
                    self.assertEqual(ctx.exception.code, "UNDRAINED_DEVICE")
                with self.assertRaises(AdmissionError):
                    admit_cluster(man, [0], topology, registry=reg)
                return step(*args, **kwargs)

            rt.step = reentrant
            first.replicas[0].step(batch)
            rt.step = step
            self.assertEqual(seen, ["in-flight"])
            self.assertEqual(reg.status("mini", 0), "ready")

            # Once released, neither the old cluster nor its admission can reach the chip.
            adm.reservation.release()
            second = admit_cluster(man, [0], topology, registry=reg)
            replica = first.replicas[0]
            for action in (lambda: replica.step(batch), replica.reset_state, lambda: replica.zero_pages([0])):
                with self.assertRaises(DeviceFault) as ctx:
                    action()
                self.assertEqual(ctx.exception.code, "STALE_WRITER")
            with self.assertRaises(AdmissionError):
                loader.load(adm, lambda _: np.zeros(1), device_driver=driver)
            first.close()
            self.assertEqual(reg.status("mini", 0), "admitted")
            self.assertEqual(created, [])
            with closing(loader.load(second, lambda _: np.zeros(1))) as cluster:
                cluster.replicas[0].step(batch)
            self.assertIsNone(reg.status("mini", 0))

    def test_public_load_and_session_reserve_chips(self):
        shape = (2, 16)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plain = compile_onnx(_stateful_chain_onnx(shape), config=Config(profile="mini", ranks=2, stages=1),
                                 work_dir=root / "plain")
            stateful = compile_onnx(
                _stateful_chain_onnx(shape),
                config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
                work_dir=root / "stateful")
            reg = AllocationRegistry()
            feeds = {"x0": _feed(shape, 1.0), "delta": _feed(shape, 1.0)}
            with load(plain, registry=reg) as handle:
                np.testing.assert_array_equal(handle.invoke(feeds).outputs["x2"], _feed(shape, 3.0))
                with self.assertRaises(AdmissionError):
                    load(plain, registry=reg)
                with self.assertRaises(AdmissionError):
                    Loaded(handle._admission, handle._driver)
                self.assertEqual(reg.status("mini", 0), "ready")
                handle.invoke(feeds)
                # A second replica takes the next partition of the same machine.
                with load(plain, registry=reg, chips=(2, 3)) as other:
                    np.testing.assert_array_equal(other.invoke(feeds).outputs["x2"], _feed(shape, 3.0))
                    self.assertEqual([reg.status("mini", c) for c in range(4)], ["ready"] * 4)
                self.assertEqual([reg.status("mini", c) for c in range(4)], ["ready"] * 2 + [None] * 2)
                for bad in ((1, 2), (2,), (2, 2), (2, -1)):
                    with self.subTest(chips=bad), self.assertRaises(AdmissionError):
                        load(plain, registry=reg, chips=bad)
                with self.assertRaises(AdmissionError):
                    load(plain, chips=(2, 3))
            self.assertIsNone(reg.status("mini", 0))
            driver = ISSDriver("mini", 2)
            driver.registry = reg
            with Session(stateful, root / "s.db", initial={"x0": _feed(shape, 2.0)}, driver=driver) as s:
                with self.assertRaises(AdmissionError):
                    load(plain, registry=reg)
                s.cancel_inflight()
                cursor = s.reset(s.cursor, {"x0": _feed(shape, 2.0)})
                self.assertEqual(reg.status("mini", 0), "ready")
                _, out = s.step(cursor, {"delta": _feed(shape, 1.0)})
                np.testing.assert_array_equal(out["x2"], _feed(shape, 4.0))
            self.assertIsNone(reg.status("mini", 0))

    def test_every_state_write_respects_a_live_step(self):
        with tempfile.TemporaryDirectory() as td:
            man = _make_kv_bundle(Path(td), num_stages=1, include_run_cycles=False)
            adm = admit_cluster(man, [0], {"chips": 1, "links": []})
            with closing(BundleLoader(os.environ["OTS_ASM"]).load(adm, lambda _: np.zeros(1))) as cluster:
                rep = cluster.replicas[0]
                rt = rep.program.stages[0].runtime
                (stage, name), full = next((key, shape) for key, shape in rep.state_tensors.items()
                                           if rep._layout[key][1]["placements"][0]["storage"] == "kv_pool")
                rep.import_state(stage, 0, name, (0, full[0]), np.ones(full, np.float16))
                before = {k: v.copy() for k, v in rt.pools().items()}
                versions = [rep.page_leases.version(p) for p in range(rep.total_pages)]
                snapshot = rep.read_state_slot(0)
                writes = {
                    "reset": rep.reset_state,
                    "import live": lambda: rep.import_state(stage, 0, name, (16, 1), np.zeros((1, *full[1:]), np.float16)),
                    "write slot": lambda: rep.write_state_slot(0, snapshot),
                    "copy slot": lambda: rep.copy_state_slot(1, 0),
                }
                codes, step = {}, rt.step

                def paused(*args, **kwargs):
                    for label, write in writes.items():
                        with self.assertRaises(DeviceFault, msg=label) as ctx:
                            write()
                        self.assertTrue(ctx.exception.pre_side_effect)
                        codes[label] = ctx.exception.code
                    for sym, value in rt.pools().items():
                        self.assertEqual(value.tobytes(), before[sym].tobytes(), sym)
                    return step(*args, **kwargs)

                rt.step = paused
                rep.step(_kv_batch(rt.machine.vlanes))
                rt.step = step
                self.assertEqual(codes, dict.fromkeys(writes, "EARLY_PAGE_REUSE"))
                self.assertFalse(rep.busy)

                # A page another request still reads blocks a reset, an unshared one does not.
                rep.page_leases.acquire_read("prefix", [1])
                with self.assertRaises(DeviceFault):
                    rep.reset_state()
                with self.assertRaises(DeviceFault):
                    writes["import live"]()
                rep.page_leases.release_read("prefix", [1])
                for write in writes.values():
                    write()
                self.assertGreater(rep.page_leases.version(1), versions[1])

    def test_missing_object_digests_rejected_on_v2_static_deployment(self):
        shape = (2, 16)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dep = compile_onnx(
                _stateful_chain_onnx(shape),
                config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
                work_dir=root / "dep",
            )
            rec = deepcopy(decode(dep.path.read_bytes()))
            self.assertIn("object_digests", rec)
            del rec["object_digests"]
            payload = canonical(rec)
            tampered = root / "missing_object_digests.json"
            tampered.write_bytes(payload)
            ident = sha256(payload).hexdigest()
            with self.assertRaises(AdmissionError):
                admit(tampered, expected_identity=ident, driver=ISSDriver("mini", 2))


if __name__ == "__main__":
    unittest.main()
