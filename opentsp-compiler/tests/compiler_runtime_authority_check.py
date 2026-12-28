"""Runtime artifact verification, exclusive admission, 16-crash-cut recovery, drain, and negative controls."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest.mock as mock

import numpy as np
from onnx import TensorProto as T, helper as h

from tspc import iss, machine
from tspc.contracts import DeploymentConfig as Config, canonical, decode
from tspc.deployment import AdmissionError, ISSDriver, Loaded, admit
from tspc.executor import StepBatch
from tspc.faults import DeviceFault
from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster
from tspc.pipeline import compile_onnx
from tspc.session import Cursor, Session

STEP_CUTS = (
    "before",
    "prepared",
    "input0",
    "input1",
    "partial",
    "written",
    "transaction",
    "committed",
    "delivered",
)
MOVE_CUTS = (
    "moving",
    "revoked",
    "copy0",
    "copy1",
    "ready",
    "transaction",
    "published",
)

N = h.make_node


def _tensor(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _stateful_chain_onnx(shape):
    nodes = [
        N("Add", ["x0", "delta"], ["x1"]),
        N("Add", ["x1", "delta"], ["x2"]),
    ]
    return h.make_model(
        h.make_graph(
            nodes,
            "c8_state_chain",
            [_tensor("x0", shape), _tensor("delta", shape)],
            [_tensor("x2", shape)],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )


def _feed(shape, value):
    return np.full(shape, value, dtype=np.float32)


def _deserialize_deployment(info):
    from tspc.contracts import CompiledDeployment

    return CompiledDeployment(
        path=Path(info["path"]),
        identity=info["identity"],
        source=info["source"],
        plan=info["plan"],
        cycles=info["cycles"],
        route=info["route"],
    )


def _serialize_deployment(dep):
    return {
        "path": str(dep.path),
        "identity": dep.identity,
        "source": dep.source,
        "plan": dep.plan,
        "cycles": dep.cycles,
        "route": dep.route,
    }


def _crash_child(op, dep_info, target_info, journal_path, cut_name, feeds, env_tools):
    """Execute one runtime session operation inside an isolated spawned process and terminate at cut_name."""
    os.environ.update(env_tools)
    dep = _deserialize_deployment(dep_info)

    def hook(stage_name):
        if stage_name == cut_name:
            os._exit(86)

    with Session(dep, journal_path) as s:
        if op == "step":
            s.step(s.cursor, feeds, _hook=hook, _max_cycles=10 if cut_name == "partial" else None)
        else:
            assert op == "migrate"
            target = _deserialize_deployment(target_info)
            s.migrate(
                s.cursor,
                target,
                state_transform=lambda st: {
                    "x0": np.concatenate([st["x0"], _feed((2, 16), 0.0)], axis=0)
                },
                state_capacity=6,
                _hook=hook,
            )


def _copy_sqlite_db(src: Path, dst: Path) -> None:
    """Copy a crashed SQLite checkpoint together with any rollback/WAL sidecars."""
    shutil.copy2(src, dst)
    for suffix in ("-journal", "-wal", "-shm"):
        sidecar = Path(str(src) + suffix)
        dst_sidecar = Path(str(dst) + suffix)
        if sidecar.exists():
            shutil.copy2(sidecar, dst_sidecar)
        elif dst_sidecar.exists():
            dst_sidecar.unlink()


def _run_crash_cut(ctx, op, dep, target, journal_path, cut_name, feeds, env_tools):
    proc = ctx.Process(
        target=_crash_child,
        args=(
            op,
            _serialize_deployment(dep),
            _serialize_deployment(target) if target is not None else None,
            journal_path,
            cut_name,
            feeds,
            env_tools,
        ),
    )
    proc.start()
    proc.join(60)
    assert proc.exitcode == 86, (op, cut_name, proc.exitcode)


class IndependentLifecycleOracle:
    """Pure finite-state reference model for runtime allocations, sessions, and page leases."""

    def __init__(self, initial_state):
        self.allocations = {}
        self.incarnation = 1
        self.term = 1
        self.ordinal = 0
        self.phase = "idle"
        self.state = initial_state.copy()
        self.retained = {}
        self.evicted_before = 0
        self.revoked = set()
        self.pages_shared = set()
        self.pages_pinned = set()

    def admit_alloc(self, aid):
        assert aid not in self.allocations
        self.allocations[aid] = "admitted"

    def finish_load(self, aid, ok=True):
        assert self.allocations[aid] == "admitted"
        self.allocations[aid] = "ready" if ok else "fenced"

    def close_alloc(self, aid):
        self.allocations[aid] = "closed"

    def step(self, cursor, delta, *, cancel_before=False):
        assert cursor == (self.term, self.incarnation, self.ordinal) or (
            cursor[0] == self.term and cursor[1] == self.incarnation and cursor[2] < self.ordinal
        )
        assert self.phase == "idle"
        if cursor[2] < self.ordinal:
            if cursor[2] < self.evicted_before:
                return "stale"
            if cursor[2] != self.ordinal - 1:
                return "stale"
            exp_delta, exp_out = self.retained[cursor[2]]
            return ("replay", exp_out) if delta == exp_delta else "conflict"
        if cancel_before:
            return "cancelled"
        self.ordinal += 1
        self.state = self.state + 2.0 * delta
        out = self.state.copy()
        self.retained[cursor[2]] = (delta, out)
        return ("commit", out)

    def reclaim(self, keep=1):
        cutoff = max(0, self.ordinal - keep)
        self.evicted_before = max(self.evicted_before, cutoff)
        for k in [k for k in self.retained if k < cutoff]:
            del self.retained[k]

    def migrate_grow(self, old_dep_id):
        assert self.phase == "idle"
        self.revoked.add(old_dep_id)
        self.term += 1
        self.state = np.concatenate([self.state, np.zeros((2, self.state.shape[1]), np.float32)], axis=0)
        return self.term, self.state.copy()

    def reset(self, initial_state):
        self.incarnation += 1
        self.ordinal = 0
        self.phase = "idle"
        self.state = initial_state.copy()
        self.retained.clear()
        self.evicted_before = 0

    @staticmethod
    def expected_recovery_action(cut):
        if cut in ("before", "moving", "revoked", "copy0", "copy1", "ready", "move_transaction"):
            return "idle_old_serviceable"
        if cut in ("prepared", "input0", "input1", "partial", "written", "step_transaction"):
            return "failed_require_reset"
        if cut in ("committed", "delivered"):
            return "idle_replay_committed"
        if cut == "published":
            return "idle_new_serviceable"
        raise AssertionError(cut)


def _build_two_row_drain_device(target_profile="mini"):
    from tspc.runtime_authority import FencedDevice

    raw = iss.load_binding().System(target_profile, 2)
    vl = machine.load(target_profile).vlanes
    body = f".arch opentsp-tsa\n.profile {target_profile}\n.section text\n"
    for row in range(2):
        cyc = 24 + 36 * row
        q0_lines = [f"MEM[{k}]: read {row:#x}, E:{k}, 0x0" for k in range(4)]
        q1_lines = [f"MEM[{4+k}]: read {row:#x}, E:{4+k}, 0x0" for k in range(4)]
        body += f"bundle @cycle={cyc - 7} {{\n  " + "\n  ".join(q1_lines) + "\n}\n"
        body += f"bundle @cycle={cyc - 6} {{\n  " + "\n  ".join(q0_lines) + "\n}\n"
        body += f"bundle @cycle={cyc} {{\n  VXM[0]: add.f32 W:0, E:0, E:4\n}}\n"
        wlines = [f"MEM[{k}]: write {row:#x}, W:{k}, 0x0" for k in range(4)]
        body += f"bundle @cycle={cyc + 8} {{\n  " + "\n  ".join(wlines) + "\n}\n"
    elf = iss.assemble(body, os.environ["OTS_ASM"])
    fenced = FencedDevice(raw, chips=2, generation="drain-test")
    fenced.arm(1)
    for chip in range(2):
        fenced.load_object(1, chip, elf)
    return fenced, vl


def _write_state_rows(fenced, vl, vals, quad):
    rows = len(vals) // 2
    for row in range(rows):
        for chip in range(2):
            vec = np.full(vl, vals[row * 2 + chip], dtype=np.float32)
            for k, pl in enumerate(iss.planes(vec)):
                fenced.write_words(1, chip, 4 * quad + k, row, pl)


def _read_state_rows(fenced, vl):
    out = []
    for row in range(2):
        for chip in range(2):
            vec = iss.from_planes([fenced.read_words(chip, k, row, 1) for k in range(4)], np.float32)
            out.append(float(vec[0]))
    return out


def check_16_crash_cuts(env_tools):
    ctx = mp.get_context("spawn")
    small_shape = (2, 16)
    grown_shape = (4, 16)
    small_init = _feed(small_shape, 2.0)
    migrate_tx = lambda st: {
        "x0": np.concatenate([st["x0"], _feed((2, 16), 0.0)], axis=0)
    }

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dep_small = compile_onnx(
            _stateful_chain_onnx(small_shape),
            config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "small",
        )
        dep_grown = compile_onnx(
            _stateful_chain_onnx(grown_shape),
            config=Config(profile="ref", ranks=2, stages=2, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "grown",
        )

        def probe_and_verify(key: str, jpath: Path, before_term: int) -> dict:
            probe_obs = root / f"probe_obs_{key}.db"
            probe_a = root / f"probe_a_{key}.db"
            probe_b = root / f"probe_b_{key}.db"
            _copy_sqlite_db(jpath, probe_obs)
            _copy_sqlite_db(jpath, probe_a)
            _copy_sqlite_db(jpath, probe_b)

            old_dep_rejected = False
            try:
                sess = Session(dep_small, probe_obs)
                reopen_dep = "small"
            except AdmissionError:
                old_dep_rejected = True
                sess = Session(dep_grown, probe_obs)
                reopen_dep = "grown"
            with sess as s:
                assert s.cursor.term > before_term
                assert s.issued == 0
                stale_old_term = Cursor(s.cursor.stream, before_term, s.cursor.incarnation, s.cursor.ordinal)
                try:
                    s.step(stale_old_term, {"delta": _feed(small_shape if reopen_dep == "small" else grown_shape, 3.0)})
                    raise AssertionError("stale term accepted after crash recovery")
                except AdmissionError:
                    pass
                sig = (
                    reopen_dep,
                    s.phase,
                    s.uncertain,
                    s.cursor.ordinal,
                    bool(s._doc.get("intent")),
                    old_dep_rejected,
                )

            if sig == ("small", "idle", False, 1, False, False):
                with Session(dep_small, probe_a) as s:
                    _, rep = s.step(
                        Cursor(s.cursor.stream, s.cursor.term, s.cursor.incarnation, 0),
                        {"delta": _feed(small_shape, 1.0)},
                    )
                    np.testing.assert_allclose(rep["x2"], _feed(small_shape, 4.0))
                    assert s.issued == 0
                    c2, out2 = s.step(s.cursor, {"delta": _feed(small_shape, 3.0)})
                    assert c2.ordinal == 2
                    np.testing.assert_allclose(out2["x2"], _feed(small_shape, 10.0))
                with Session(dep_small, probe_b) as s:
                    moved = s.migrate(
                        s.cursor,
                        dep_grown,
                        state_transform=migrate_tx,
                        state_capacity=6,
                    )
                    c2, out2 = s.step(moved, {"delta": _feed(grown_shape, 2.0)})
                    assert c2.ordinal == 2
                    exp_grown = np.concatenate([_feed((2, 16), 8.0), _feed((2, 16), 4.0)], axis=0)
                    np.testing.assert_allclose(out2["x2"], exp_grown)
                verified_class = "idle_old_serviceable"
            elif sig == ("small", "failed", True, 1, True, False):
                with Session(dep_small, probe_a) as s:
                    for blocked in (
                        lambda: s.step(s.cursor, {"delta": _feed(small_shape, 3.0)}),
                        lambda: s.migrate(s.cursor, dep_grown, state_transform=migrate_tx, state_capacity=6),
                    ):
                        try:
                            blocked()
                            raise AssertionError("terminal session permitted step or migrate")
                        except AdmissionError:
                            pass
                    assert s.issued == 0
                    cur = s.reset(s.cursor, {"x0": small_init})
                    assert cur.incarnation == 2 and cur.ordinal == 0
                    _, out2 = s.step(cur, {"delta": _feed(small_shape, 2.0)})
                    np.testing.assert_allclose(out2["x2"], _feed(small_shape, 6.0))
                verified_class = "failed_require_reset"
            elif sig == ("small", "idle", False, 2, False, False):
                with Session(dep_small, probe_a) as s:
                    replay_cur = Cursor(s.cursor.stream, s.cursor.term, s.cursor.incarnation, 1)
                    _, rep = s.step(replay_cur, {"delta": _feed(small_shape, 3.0)})
                    np.testing.assert_allclose(rep["x2"], _feed(small_shape, 10.0))
                    assert s.issued == 0
                    try:
                        s.step(replay_cur, {"delta": _feed(small_shape, 9.0)})
                        raise AssertionError("conflicting retry accepted")
                    except AdmissionError:
                        pass
                    c3, out3 = s.step(s.cursor, {"delta": _feed(small_shape, 1.0)})
                    assert c3.ordinal == 3
                    np.testing.assert_allclose(out3["x2"], _feed(small_shape, 12.0))
                verified_class = "idle_replay_committed"
            elif sig == ("grown", "idle", False, 1, False, True):
                with Session(dep_grown, probe_a) as s:
                    _, rep = s.step(
                        Cursor(s.cursor.stream, s.cursor.term, s.cursor.incarnation, 0),
                        {"delta": _feed(small_shape, 1.0)},
                    )
                    np.testing.assert_allclose(rep["x2"], _feed(small_shape, 4.0))
                    assert s.issued == 0
                    c2, out2 = s.step(s.cursor, {"delta": _feed(grown_shape, 2.0)})
                    assert c2.ordinal == 2
                    exp_grown = np.concatenate([_feed((2, 16), 8.0), _feed((2, 16), 4.0)], axis=0)
                    np.testing.assert_allclose(out2["x2"], exp_grown)
                verified_class = "idle_new_serviceable"
            else:
                raise AssertionError(f"unexpected dispatcher signature for {key}: {sig!r}")
            return {"signature": list(sig), "verified_class": verified_class}

        # Verify all 9 step crash cuts on real 2-chip compiled ISS deployment.
        step_results = {}
        cut_observations = {}
        for cut in STEP_CUTS:
            jpath = root / f"step_{cut}.db"
            with Session(dep_small, jpath, initial={"x0": small_init}) as s:
                c1, out1 = s.step(s.cursor, {"delta": _feed(small_shape, 1.0)})
                before_term = c1.term
                np.testing.assert_allclose(out1["x2"], _feed(small_shape, 4.0))

            _run_crash_cut(ctx, "step", dep_small, None, jpath, cut, {"delta": _feed(small_shape, 3.0)}, env_tools)

            key = "step_transaction" if cut == "transaction" else cut
            obs = probe_and_verify(key, jpath, before_term)
            assert obs["verified_class"] == IndependentLifecycleOracle.expected_recovery_action(key)
            step_results[cut] = obs["verified_class"]
            cut_observations[key] = obs

        # Verify all 7 migration crash cuts with real (2,16) -> (4,16) shape + profile growth.
        move_results = {}
        for cut in MOVE_CUTS:
            jpath = root / f"move_{cut}.db"
            with Session(dep_small, jpath, initial={"x0": small_init}) as s:
                c1, out1 = s.step(s.cursor, {"delta": _feed(small_shape, 1.0)})
                before_term = c1.term
                np.testing.assert_allclose(out1["x2"], _feed(small_shape, 4.0))

            _run_crash_cut(ctx, "migrate", dep_small, dep_grown, jpath, cut, None, env_tools)

            key = "move_transaction" if cut == "transaction" else cut
            obs = probe_and_verify(key, jpath, before_term)
            assert obs["verified_class"] == IndependentLifecycleOracle.expected_recovery_action(key)
            move_results[cut] = obs["verified_class"]
            cut_observations[key] = obs

    return {
        "step_cuts": len(step_results),
        "move_cuts": len(move_results),
        "total": len(step_results) + len(move_results),
        "cut_observations": cut_observations,
    }


def check_concurrency_drain_eviction_and_capacity(env_tools):
    from tspc.runtime_authority import AllocationRegistry

    small_shape = (2, 16)
    grown_shape = (4, 16)
    small_init = _feed(small_shape, 2.0)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dep_small = compile_onnx(
            _stateful_chain_onnx(small_shape),
            config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "small",
        )
        dep_grown = compile_onnx(
            _stateful_chain_onnx(grown_shape),
            config=Config(profile="ref", ranks=2, stages=2, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "grown",
        )

        # 1. Exclusive allocation & exclusive journal ownership + 4-client retry/conflict race.
        reg = AllocationRegistry()
        created = []
        base_drv = ISSDriver("mini", 2)
        orig_create = base_drv.create
        with mock.patch.object(base_drv, "create", side_effect=lambda: created.append(1) or orig_create()):
            adm1 = admit(dep_small.path, expected_identity=dep_small.identity, registry=reg, driver=base_drv)
            assert created == [], "admit must not create devices"
            try:
                admit(dep_small.path, expected_identity=dep_small.identity, registry=reg, driver=base_drv)
                raise AssertionError("overlapping allocation admitted")
            except AdmissionError:
                pass
            assert created == [], "failed exclusive admit touched device"
            with Loaded(adm1, base_drv, _owner=object(), _registry=reg):
                pass
        # Released cleanly after close; re-admitting same chips now succeeds.
        adm2 = admit(dep_small.path, expected_identity=dep_small.identity, registry=reg, driver=base_drv)
        with Loaded(adm2, base_drv, _owner=object(), _registry=reg):
            pass

        jpath = root / "race.db"
        with Session(dep_small, jpath, initial={"x0": small_init}) as s:
            try:
                Session(dep_small, jpath)
                raise AssertionError("second writer opened locked journal")
            except AdmissionError:
                pass

            cur0 = s.cursor
            from concurrent.futures import ThreadPoolExecutor

            barrier = threading.Barrier(4)

            def racer(val):
                barrier.wait(timeout=15)
                try:
                    _, out = s.step(cur0, {"delta": _feed(small_shape, float(val))})
                    return ("ok", float(out["x2"][0, 0]))
                except AdmissionError as exc:
                    return ("conflict", str(exc))

            with ThreadPoolExecutor(max_workers=4) as pool:
                outcomes = list(pool.map(racer, [3, 3, 5, 5]))
            kinds = sorted("commit_or_replay" if k == "ok" else "conflict" for k, _ in outcomes)
            assert kinds == ["commit_or_replay", "commit_or_replay", "conflict", "conflict"], outcomes
            assert s.issued == 1 and s.cursor.ordinal == 1
            ok_vals = {v for k, v in outcomes if k == "ok"}
            assert ok_vals in ({8.0}, {12.0}), outcomes  # 2 + 2*3 == 8 or 2 + 2*5 == 12 depending on race winner
            win_val = next(iter(ok_vals))
            win_delta = 3.0 if win_val == 8.0 else 5.0

            # 2. Pre-issue cancellation & eviction anti-double-commit.
            prep = s.prepare_step(s.cursor, {"delta": _feed(small_shape, 1.0)})
            s.cancel(prep)
            try:
                s.step(prep)
                raise AssertionError("cancelled PreparedStep accepted by Session.step")
            except AdmissionError:
                pass
            assert s.issued == 1 and s.cursor.ordinal == 1  # untouched
            prep2 = s.prepare_step(s.cursor, {"delta": _feed(small_shape, 1.0)})
            c2, out2 = s.step(prep2)
            assert prep2.consumed is True
            assert c2.ordinal == 2 and s.issued == 2
            np.testing.assert_allclose(out2["x2"], _feed(small_shape, win_val + 2.0))

            s.reclaim_results(keep=1)  # evicts ordinal 0
            try:
                s.step(cur0, {"delta": _feed(small_shape, win_delta)})
                raise AssertionError("evicted ordinal replayed")
            except AdmissionError:
                pass
            assert s.issued == 2

            # 3. Over-capacity migration refusal leaves live state & allocation intact.
            snap_cur = s.cursor
            try:
                s.migrate(
                    snap_cur,
                    dep_grown,
                    state_transform=lambda st: {
                        "x0": np.concatenate([st["x0"], _feed((2, 16), 0.0)], axis=0)
                    },
                    state_capacity=5,
                )
                raise AssertionError("over-capacity migration admitted")
            except AdmissionError:
                pass
            assert s.cursor == snap_cur and s.phase == "idle"

            # 4. In-flight cancellation -> revoke + drain + reset, including concurrent cancel against live step().
            s.cancel_inflight()
            assert s.phase == "failed" and s.uncertain
            res_cur = s.reset(s.cursor, {"x0": small_init})
            assert res_cur.incarnation == 2 and res_cur.ordinal == 0

        with Session(dep_small, root / "concurrent_cancel.db", initial={"x0": small_init}) as sc:
            cur_live = sc.cursor
            entered = threading.Event()
            unblock = threading.Event()
            step_outcomes = []
            cancel_outcomes = []

            def pause_step(stage_name):
                if stage_name == "input0":
                    entered.set()
                    unblock.wait(timeout=10)

            def live_runner():
                try:
                    step_outcomes.append(("ok", sc.step(cur_live, {"delta": _feed(small_shape, 3.0)}, _hook=pause_step)))
                except BaseException as exc:
                    step_outcomes.append(("err", exc))

            def cancel_runner():
                try:
                    sc.cancel_inflight()
                    cancel_outcomes.append(("ok", None))
                except BaseException as exc:
                    cancel_outcomes.append(("err", exc))

            t_live = threading.Thread(target=live_runner)
            t_live.start()
            assert entered.wait(timeout=10)
            t_cancel = threading.Thread(target=cancel_runner)
            t_cancel.start()
            threading.Event().wait(0.15)
            unblock.set()
            t_live.join(timeout=10)
            t_cancel.join(timeout=10)
            assert cancel_outcomes == [("ok", None)], cancel_outcomes
            assert len(step_outcomes) == 1 and step_outcomes[0][0] == "err", step_outcomes
            assert isinstance(step_outcomes[0][1], (AdmissionError, DeviceFault)), step_outcomes[0][1]
            assert sc.phase == "failed" and sc.uncertain and sc.cursor.ordinal == 0
            cur_rec = sc.reset(sc.cursor, {"x0": small_init})
            _, out_rec = sc.step(cur_rec, {"delta": _feed(small_shape, 1.0)})
            np.testing.assert_allclose(out_rec["x2"], _feed(small_shape, 4.0))

        # 5. Delayed writes & physical drain on real 2-chip mini ISS (FencedDevice).
        fenced, vl = _build_two_row_drain_device("mini")
        _write_state_rows(fenced, vl, [2.0, 3.0, 0.0, 0.0], quad=0)
        _write_state_rows(fenced, vl, [5.0, 6.0, 6.0, 7.0], quad=1)
        fenced.restart(1)
        stop = fenced.run(1, max_cycles=42)
        assert stop["reason"] == "limit", stop
        partial = _read_state_rows(fenced, vl)
        assert partial == [7.0, 9.0, 0.0, 0.0], partial
        try:
            fenced.revoke()
            raise AssertionError("released undrained device")
        except DeviceFault as err:
            assert err.code == "UNDRAINED_DEVICE"
        for bad_term in (0, 2, -1, True, False):
            try:
                fenced.check_writer(bad_term)
                raise AssertionError(f"accepted bad writer token {bad_term!r}")
            except DeviceFault as err:
                assert err.code == "STALE_WRITER"
        assert fenced.drain(max_cycles=1000)["reason"] == "done"
        after_drain = _read_state_rows(fenced, vl)
        assert after_drain == [7.0, 9.0, 6.0, 7.0], after_drain
        fenced.close()

        # 6. Physical drain on compiled multi-chip Loaded deployment after watchdog stop.
        adm_drain = admit(dep_small.path, expected_identity=dep_small.identity, driver=ISSDriver("mini", 2))
        tok_drain = object()
        with Loaded(adm_drain, ISSDriver("mini", 2), _owner=tok_drain) as loaded:
            try:
                loaded._invoke({"x0": small_init, "delta": _feed(small_shape, 1.0)}, tok_drain, _max_cycles=10)
                raise AssertionError("watchdog stop did not raise DeviceFault")
            except DeviceFault:
                pass
            loaded.drain(max_cycles=50_000_000)

    return {
        "race_outcomes": 4,
        "partial_drain_state": partial,
        "final_drain_state": after_drain,
        "eviction_and_cancel_verified": True,
        "capacity_refusal_verified": True,
    }


def check_lifecycle_model_and_stateless_family(env_tools, *, cut_observations=None):
    s_small = (2, 16)
    s_grown = (4, 16)
    init = _feed(s_small, 1.0)
    oracle = IndependentLifecycleOracle(init)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dep_small = compile_onnx(
            _stateful_chain_onnx(s_small),
            config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "s",
        )
        dep_grown = compile_onnx(
            _stateful_chain_onnx(s_grown),
            config=Config(profile="ref", ranks=2, stages=2, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "g",
        )

        # Replay multi-step lifecycle + shape migration + retries + eviction against IndependentLifecycleOracle.
        with Session(dep_small, root / "life.db", initial={"x0": init}) as s:
            oracle.admit_alloc("stage0")
            oracle.finish_load("stage0", ok=True)
            for dval in (2.0, -1.0):
                cur = (s.cursor.term, s.cursor.incarnation, s.cursor.ordinal)
                _, out = s.step(s.cursor, {"delta": _feed(s_small, dval)})
                res_kind, exp = oracle.step(cur, dval)
                assert res_kind == "commit"
                np.testing.assert_allclose(out["x2"], exp)

            # Evict ordinal 0, verify ordinal 1 still replays identically and matches oracle.
            s.reclaim_results(keep=1)
            oracle.reclaim(keep=1)
            c_prev = Cursor(s.cursor.stream, s.cursor.term, s.cursor.incarnation, 1)
            _, rep = s.step(c_prev, {"delta": _feed(s_small, -1.0)})
            o_res, o_exp = oracle.step((s.cursor.term, s.cursor.incarnation, 1), -1.0)
            assert o_res == "replay"
            np.testing.assert_allclose(rep["x2"], o_exp)

            # Migrate shape (2,16) -> (4,16) and step on grown allocation.
            new_cur = s.migrate(
                s.cursor,
                dep_grown,
                state_transform=lambda st: {
                    "x0": np.concatenate([st["x0"], _feed((2, 16), 0.0)], axis=0)
                },
                state_capacity=6,
            )
            o_term, o_state = oracle.migrate_grow(dep_small.identity)
            assert new_cur.term == o_term
            _, out_g = s.step(new_cur, {"delta": _feed(s_grown, 3.0)})
            o_kind, o_out_g = oracle.step((new_cur.term, new_cur.incarnation, new_cur.ordinal), 3.0)
            assert o_kind == "commit"
            np.testing.assert_allclose(out_g["x2"], o_out_g)

            # Reset and confirm oracle equivalence.
            res_c = s.reset(s.cursor, {"x0": _feed(s_grown, 0.5)})
            oracle.reset(_feed(s_grown, 0.5))
            assert res_c.incarnation == oracle.incarnation and res_c.ordinal == oracle.ordinal == 0
            oracle.close_alloc("stage0")

        # Dispatcher-derived indistinguishable history equivalence classes over all 16 crash cuts.
        if cut_observations is None:
            cut_observations = check_16_crash_cuts(env_tools)["cut_observations"]
        observed_groups = {}
        for cut_key, obs in cut_observations.items():
            assert obs["verified_class"] == oracle.expected_recovery_action(cut_key), (cut_key, obs)
            observed_groups.setdefault(tuple(obs["signature"]), []).append((cut_key, obs))
        assert sum(len(members) for members in observed_groups.values()) == 16
        assert len(observed_groups) == 4, observed_groups
        assert all(
            len({obs["verified_class"] for _, obs in members}) == 1
            for members in observed_groups.values()
        ), observed_groups

        # Stateless variant Family switch drain/reload verification.
        from tspc.variants import Family, compile_family
        # Parameterized shape inputs using dim_param so compile_family compiles two disjoint shapes across 2 ranks.
        dyn = h.make_model(
            h.make_graph(
                [N("Add", ["a", "b"], ["s"]), N("Mul", ["s", "b"], ["z"])],
                "dyn_add_mul",
                [_tensor("a", ["R", 16]), _tensor("b", ["R", 16])],
                [_tensor("z", ["R", 16])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        fam_path, fam_id = compile_family(
            dyn,
            [{"a": (2, 16), "b": (2, 16)}, {"a": (4, 16), "b": (4, 16)}],
            work_dir=root / "fam",
            config=Config(profile="mini", ranks=2),
        )
        with Family(fam_path, expected_identity=fam_id) as fam:
            r2 = fam.invoke({"a": _feed((2, 16), 2.0), "b": _feed((2, 16), 3.0)})
            np.testing.assert_allclose(r2.outputs["z"], _feed((2, 16), 15.0))
            r4 = fam.invoke({"a": _feed((4, 16), -1.0), "b": _feed((4, 16), 6.0)})
            np.testing.assert_allclose(r4.outputs["z"], _feed((4, 16), 30.0))
            try:
                fam.invoke({"a": _feed((3, 16), 1.0), "b": _feed((3, 16), 1.0)})
                raise AssertionError("unadmitted variant shape succeeded")
            except AdmissionError:
                pass

    return {"equivalence_classes": len(observed_groups), "family_variants": 2, "oracle_matched": True}


def _make_kv_bundle_and_weights(root, profile="mini", slots=32, page_size=16, state_slots=2):
    m = machine.load(profile)
    vl = m.vlanes
    head_dim = min(16, vl)
    # Build minimal valid native manifest + bundle files accepted by admit_cluster & BundleLoader.
    (root / "topology.json").write_text(json.dumps({"chips": 1, "links": []}))
    (root / "stage_plan.json").write_text(
        json.dumps({"profile": profile, "version": 1, "rows": 1, "page_size": page_size, "meshes": [{"name": "m"}], "stages": [{"id": 0}]})
    )
    (root / "stage.l1.mlir").write_text("module {}\n")
    ots_body = f".arch opentsp-tsa\n.profile {profile}\n.section text\nbundle @cycle=16 {{\n  VXM[0]: add.f32 W:0, E:0, E:0\n}}\n"
    (root / "stage.ots").write_text(ots_body)
    sys_man = {
        "version": 1,
        "chips": 1,
        "machine": {"profile": profile, "sha256": m.sha256},
        "topology": [],
        "timing_table": {"schedule_end": 1, "chip_end": [1], "run_cycles": 1, "profile": profile},
        "results": [{"chip": 0, "home": {"slices": [8, 9, 10, 11], "addr": 0, "dtype": "f32"}}],
        "arg_listing": [["slots", "0"], ["sslots", "0"]],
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
                "pools": [
                    {
                        "sym": "kv_pool",
                        "rows": slots,
                        "cols": head_dim,
                        "v": {"0": {"pair": [0, 1], "base": 0, "sink": slots, "map": {"slices": [4, 5, 6, 7], "addr": 0, "dtype": "i32"}}},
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
    (root / "stage.json").write_text(json.dumps(sys_man))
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
        "model_id": "kv_lease_test",
        "weight_dtype": "f16",
        "input_mode": "hidden_states",
        "output_mode": "full_logits",
        "executes": ["decoder_layer"],
        "layers": 1,
        "vocab_size": 4,
        "window": 0,
        "topology": "topology.json",
        "templates": {
            "t": {
                "tmpl_id": 0,
                "chips": 1,
                "system_manifest": "stage.json",
                "l1_mlir": "stage.l1.mlir",
                "stage_plan": "stage_plan.json",
                "arg_specs": [["x", [1, vl], "f32", "runtime"], ["kv_pool", [slots, 1, head_dim], "f16", "state"]],
                "out_specs": [[[1, 4], "f32"]],
            }
        },
        "stages": [
            {
                "dp_rank": 0,
                "stage_id": 0,
                "phys_chips": [0],
                "tmpl_key": "t",
                "template_id": 0,
                "sym_remap": {},
                "stage_io": {"in_keys": ["arg:x", "state:kv_pool"], "out_keys": ["out:0"], "out_returns": [0]},
            }
        ],
        "boundaries": [],
    }
    artifacts = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.iterdir())
        if p.is_file() and p.name != "deployment.json"
    }
    data["artifacts"] = artifacts
    (root / "deployment.json").write_text(json.dumps(data))
    return DeploymentManifest.read(root / "deployment.json")


def check_negative_controls_5(env_tools):
    from tspc.runtime_authority import AllocationRegistry

    s_small = (2, 16)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dep_a = compile_onnx(
            _stateful_chain_onnx(s_small),
            config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "dep_a",
        )
        dep_other = compile_onnx(
            _stateful_chain_onnx((3, 16)),
            config=Config(profile="mini", ranks=2, stages=1, policy="host-checkpoint", state=(("x0", "x2"),)),
            work_dir=root / "dep_other",
        )

        # Control 1: Resealed stale image (swapped ELF / stale source + recomputed payload SHA-256).
        drv1 = ISSDriver("mini", 2)
        with mock.patch.object(drv1, "create", side_effect=AssertionError("must not create device")):
            # 1a. Swap ELF bytes in objects without updating object_digests, or reseal object_digests & check expected_objects.
            rec = decode(dep_a.path.read_bytes())
            import base64

            rec["objects"][0] = base64.b64encode(b"stale-elf-bytes").decode()
            tampered_p = root / "tampered_elf.json"
            tampered_p.write_bytes(canonical(rec))
            try:
                admit(tampered_p, expected_identity=sha256(tampered_p.read_bytes()).hexdigest(), driver=drv1)
                raise AssertionError("tampered ELF object admitted despite object_digests mismatch")
            except AdmissionError:
                pass

            # 1b. Completely resealed stale image (source/objects substituted and outer digest recomputed).
            decode(dep_other.path.read_bytes())
            try:
                admit(
                    dep_other.path,
                    expected_identity=dep_other.identity,
                    expected_source=dep_a.source,
                    driver=drv1,
                )
                raise AssertionError("resealed stale source image admitted")
            except AdmissionError:
                pass

            # 1c. Resealed stale v1/0.2 bundle (.ots modified + artifacts digest resealed).
            kv_root = root / "kv_bundle"
            kv_root.mkdir()
            manifest = _make_kv_bundle_and_weights(kv_root)
            trusted_exec_sha = sha256(
                json.dumps(manifest.data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            (kv_root / "stage.ots").write_text(".arch opentsp-tsa\n.profile mini\n.section text\n")
            res_data = deepcopy(manifest.data)
            res_data["artifacts"]["stage.ots"] = sha256((kv_root / "stage.ots").read_bytes()).hexdigest()
            resealed_manifest = DeploymentManifest(kv_root, res_data)
            try:
                admit_cluster(
                    resealed_manifest,
                    [0],
                    {"chips": 1, "links": []},
                    expected_execution_sha256=trusted_exec_sha,
                )
                raise AssertionError("resealed v1 bundle admitted")
            except AdmissionError:
                pass

        # Control 2: Partial load published as ready -> fence & cleanup, never expose capabilities!
        hook_events = []
        observed_statuses = []
        closed_devices = []
        reg2 = AllocationRegistry()
        adm_partial = admit(dep_a.path, expected_identity=dep_a.identity, registry=reg2, driver=ISSDriver("mini", 2))
        orig_transition = adm_partial.reservation.transition

        def tracked_transition(new_status):
            observed_statuses.append(new_status)
            return orig_transition(new_status)

        adm_partial.reservation.transition = tracked_transition
        drv_partial = ISSDriver("mini", 2)
        orig_create = drv_partial.create

        def tracked_create():
            dev = orig_create()

            class CloseTrackingDevice:
                def __init__(self, inner):
                    self._inner = inner

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def close(self):
                    closed_devices.append(True)
                    inner, self._inner = self._inner, None
                    close = getattr(inner, "close", None)
                    if close is not None:
                        close()

            return CloseTrackingDevice(dev)

        drv_partial.create = tracked_create

        def fail_on_rank1(stage_name):
            hook_events.append(stage_name)
            if stage_name == "load_chip1":
                raise RuntimeError("injected rank 1 load failure")

        caught_err = None
        try:
            Loaded(adm_partial, drv_partial, _owner=object(), _load_hook=fail_on_rank1, _registry=reg2)
            raise AssertionError("partial load succeeded")
        except (DeviceFault, AdmissionError) as exc:
            caught_err = exc
        assert hook_events == ["load_chip0", "load_chip1"], hook_events
        assert "injected rank 1 load failure" in str(caught_err), caught_err
        assert closed_devices == [True], closed_devices
        assert "ready" not in observed_statuses, observed_statuses
        assert reg2.status("mini", 0) == "fenced" and reg2.status("mini", 1) == "fenced", (
            reg2.status("mini", 0),
            reg2.status("mini", 1),
        )
        try:
            reg2.reserve("mini", [0])
            raise AssertionError("fenced chip 0 reserved after partial load")
        except ValueError:
            pass
        reg2.release("mini", (0, 1), force=True)

        # Control 3: Double commit prevented (FencedDevice issues only 1 run across identical retry & evicted retry).
        with Session(dep_a, root / "dbl.db", initial={"x0": _feed(s_small, 2.0)}) as s:
            c0 = s.cursor
            c1, out1 = s.step(c0, {"delta": _feed(s_small, 1.0)})
            run_count_before = s.issued
            _, out_rep = s.step(c0, {"delta": _feed(s_small, 1.0)})
            assert s.issued == run_count_before
            np.testing.assert_allclose(out_rep["x2"], out1["x2"])

        # Control 4: Stale writer (including held device_view) blocked at FencedDevice without touching backing SRAM.
        fenced, vl = _build_two_row_drain_device("mini")
        _write_state_rows(fenced, vl, [4.0, 5.0, 6.0, 7.0], quad=0)
        snap_before = _read_state_rows(fenced, vl)
        old_view = fenced.device_view()
        fenced.revoke()
        fenced.arm(2)
        for bad in (1, 0, -1, True, False, "2"):
            try:
                fenced.write_words(bad, 0, 0, 0, bytes(vl * 4))
                raise AssertionError(f"stale writer {bad!r} wrote SRAM")
            except DeviceFault as err:
                assert err.code == "STALE_WRITER"
        try:
            old_view.write_words(0, 0, 0, bytes(vl * 4))
            raise AssertionError("held device_view from term 1 wrote SRAM under term 2")
        except DeviceFault as err:
            assert err.code == "STALE_WRITER"
        assert _read_state_rows(fenced, vl) == snap_before
        fenced.close()

        # Control 6: Stale Reservation.release() cannot close a newer owner on the same chip.
        reg6 = AllocationRegistry()
        res_a = reg6.reserve("mini", [0])
        res_a.release()
        res_b = reg6.reserve("mini", [0])
        res_a.release()
        assert res_b.status == "admitted" and reg6.status("mini", 0) == "admitted"
        try:
            reg6.reserve("mini", [0])
            raise AssertionError("stale release freed active reservation b")
        except ValueError:
            pass
        res_b.release(force=True)

        # Control 5: Early page reuse blocked on shared/pinned pages before device writes, SRAM untouched.
        kv_root2 = root / "kv_live"
        kv_root2.mkdir()
        man_kv = _make_kv_bundle_and_weights(kv_root2)
        adm_kv = admit_cluster(man_kv, [0], {"chips": 1, "links": []})
        cluster = BundleLoader(os.environ["OTS_ASM"]).load(adm_kv, lambda _: np.zeros(1))
        try:
            rep = cluster.replicas[0]
            rt = rep.program.stages[0].runtime
            machine.activate(rt.machine)
            pool = rt.views[0].pools["kv_pool"]
            sentinel = np.full((pool["rows"], pool["cols"]), 3.5, dtype=np.float16)
            sentinel[16:, :] = -1.25
            rt.write_pool(0, pool, sentinel)

            # Acquire shared read lease on page 0 -> zero_pages(0), copy_pages(1->0), StepBatch into slot 2 must ALL reject!
            rep.page_leases.acquire_read("reqA", [0])
            for op in (
                lambda: rep.zero_pages([0]),
                lambda: rep.copy_pages([1], [0]),
                lambda: rep._prepare(
                    StepBatch(
                        inputs={"x": np.zeros((1, rt.machine.vlanes), np.float32)},
                        slot_mapping=np.array([2], np.int32),
                        page_table=np.array([[0, 1]], np.int32),
                        visible_lens=np.array([2], np.int32),
                        cu_seqlens_q=np.array([0, 1], np.int32),
                        state_slot_ids=np.array([0], np.int32),
                        logits_rows=np.array([0], np.int32),
                    )
                ),
            ):
                try:
                    op()
                    raise AssertionError("early page reuse permitted on shared page 0")
                except DeviceFault as err:
                    assert err.code == "EARLY_PAGE_REUSE" and err.pre_side_effect, err

            # Verify backing ISS SRAM is bit-for-bit untouched.
            np.testing.assert_array_equal(rt.read_pool(0, pool), sentinel)

            # Copy-on-write to unshared page 1 succeeds; then releasing page 0 allows safe reuse!
            rep.copy_pages([0], [1])
            np.testing.assert_array_equal(rt.read_pool(0, pool)[16:], sentinel[:16])
            rep.page_leases.release_read("reqA", [0])
            rep.zero_pages([0])
            np.testing.assert_array_equal(rt.read_pool(0, pool)[:16], np.zeros((16, pool["cols"]), np.float16))
        finally:
            cluster.close()

    return {"negative_controls_verified": 6}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    env_tools = {
        "TSPC_IMPORT": str(args.driver),
        "TSPC_OPT": str(args.opt),
        "TSPC_SCHED": str(args.sched),
        "OTS_ASM": os.environ["OTS_ASM"],
    }
    os.environ.update(env_tools)

    crash_report = check_16_crash_cuts(env_tools)
    cut_observations = crash_report.pop("cut_observations")
    report = {
        "crash_cuts_16": crash_report,
        "concurrency_drain_eviction_capacity": check_concurrency_drain_eviction_and_capacity(env_tools),
        "lifecycle_model_and_family": check_lifecycle_model_and_stateless_family(
            env_tools, cut_observations=cut_observations
        ),
        "negative_controls": check_negative_controls_5(env_tools),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
