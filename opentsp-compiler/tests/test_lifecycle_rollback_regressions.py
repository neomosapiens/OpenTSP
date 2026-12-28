"""Lifecycle serializability, rollback, and quarantine regressions.

Uses real compiled deployments, real AllocationRegistry, real FencedDevice, and thin
delegating ISSDriver / DeviceSystem wrappers around real ISS devices (no stubs/mocks/monkeypatches).
"""

import gc
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from tspc.runtime_authority import AllocationRegistry, FencedDevice
from tspc.contracts import DeploymentConfig
from tspc.deployment import ISSDriver, Loaded, load
from tspc.faults import AdmissionError, DeviceFault
from tspc.pipeline import compile_onnx


class _DelegatingDevice:
    """Thin wrapper forwarding every call to a real ISS DeviceSystem."""

    def __init__(self, inner, *, on_run=None, on_close=None):
        self._inner = inner
        self._on_run = on_run
        self._on_close = on_close
        self.run_count = 0
        self.close_count = 0

    def load_object(self, chip: int, elf: bytes) -> None:
        self._inner.load_object(chip, elf)

    def write_words(self, chip: int, slice: int, address: int, data: bytes) -> None:
        self._inner.write_words(chip, slice, address, data)

    def read_words(self, chip: int, slice: int, address: int, count: int) -> bytes:
        return self._inner.read_words(chip, slice, address, count)

    def restart(self) -> None:
        self._inner.restart()

    def run(self, *, max_cycles: int = 50_000_000):
        self.run_count += 1
        if self._on_run is not None:
            return self._on_run(self._inner, self.run_count, max_cycles)
        return self._inner.run(max_cycles=max_cycles)

    def cycles(self, chip: int) -> int:
        return self._inner.cycles(chip)

    def observe_link_receives(self) -> None:
        self._inner.observe_link_receives()

    def drain_link_receives(self, chip: int):
        return self._inner.drain_link_receives(chip)

    def replace_objects(self, objects) -> None:
        self._inner.replace_objects(objects)

    def close(self) -> None:
        self.close_count += 1
        inner, self._inner = self._inner, None
        try:
            if self._on_close is not None:
                self._on_close(inner, self.close_count)
                return
            close = getattr(inner, "close", None)
            if close is not None:
                close()
        finally:
            inner = None


class _LeaseChangingDriver(ISSDriver):
    """Real ISSDriver whose capability snapshot changes between admit() and _live()."""

    def __init__(self, profile: str, ranks: int = 1):
        super().__init__(profile, ranks)
        self.describe_calls = 0
        self.create_calls = 0

    def describe(self) -> dict:
        self.describe_calls += 1
        info = dict(super().describe())
        if self.describe_calls >= 2:
            info["lease_epoch"] = self.describe_calls
        return info

    def create(self):
        self.create_calls += 1
        return super().create()


class _WrappedISSDriver(ISSDriver):
    """Real ISSDriver wrapping the created real ISS device in _DelegatingDevice."""

    def __init__(self, profile: str, ranks: int = 1, *, on_run=None, on_close=None):
        super().__init__(profile, ranks)
        self._on_run = on_run
        self._on_close = on_close
        self.close_counts: list[int] = []

    def create(self):
        idx = len(self.close_counts)
        self.close_counts.append(0)

        def wrapped_close(inner, count):
            self.close_counts[idx] = count
            if self._on_close is not None:
                self._on_close(inner, count)
                return
            close = getattr(inner, "close", None)
            if close is not None:
                close()

        return _DelegatingDevice(super().create(), on_run=self._on_run, on_close=wrapped_close)


class _CustomBaseException(BaseException):
    pass


def _simple_mul_model():
    m = h.make_model(
        h.make_graph(
            [h.make_node("Mul", ["x", "w"], ["y"])],
            "mul_r01",
            [h.make_tensor_value_info("x", T.FLOAT, [2, 2]), h.make_tensor_value_info("w", T.FLOAT, [2])],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 2])],
            [nh.from_array(np.array([3.0, -1.0], np.float32), "w")],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


class LifecycleRollbackTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._old_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(args)

    def tearDown(self):
        sys.unraisablehook = self._old_hook
        self.assertEqual(self._unraisables, [], f"unexpected unraisables: {self._unraisables}")

    def test_pre_create_lease_change_rolls_back_without_fencing(self):
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                dep = compile_onnx(
                    _simple_mul_model(),
                    work_dir=td,
                    config=DeploymentConfig(profile=profile),
                )
                reg = AllocationRegistry()
                drv = _LeaseChangingDriver(profile, 1)
                with self.assertRaises(AdmissionError) as caught:
                    load(dep, driver=drv, registry=reg, chips=[3])
                self.assertIn("capability lease changed", str(caught.exception))
                self.assertEqual(drv.create_calls, 0)
                # Pre-create failure MUST release its own reservation, NOT quarantine the chip.
                self.assertIsNone(reg.status(profile, 3))

                # Chip 3 must be immediately reusable and produce exact bytes.
                with load(dep, registry=reg, chips=[3]) as handle:
                    self.assertEqual(reg.status(profile, 3), "ready")
                    got = handle.invoke({"x": np.ones((2, 2), np.float32)}).outputs["y"]
                    self.assertEqual(
                        got.tobytes(),
                        np.array([[3.0, -1.0], [3.0, -1.0]], np.float32).tobytes(),
                    )
                self.assertIsNone(reg.status(profile, 3))

    def test_unsuccessful_claim_preserves_live_handle(self):
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            reg = AllocationRegistry()
            with load(dep, registry=reg, chips=[4]) as live:
                self.assertEqual(reg.status("mini", 4), "ready")
                # Attempting to construct a second Loaded handle on the same reservation must fail
                # cleanly without disturbing the live handle.
                with self.assertRaises(AdmissionError):
                    Loaded(live._admission, ISSDriver("mini", 1))
                self.assertEqual(reg.status("mini", 4), "ready")
                got = live.invoke({"x": np.ones((2, 2), np.float32)}).outputs["y"]
                self.assertEqual(
                    got.tobytes(),
                    np.array([[3.0, -1.0], [3.0, -1.0]], np.float32).tobytes(),
                )
            self.assertIsNone(reg.status("mini", 4))

    def test_concurrent_close_during_inflight_run_no_deadlock_and_quarantines(self):
        for mode in ("nondone", "raise", "late_done"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                dep = compile_onnx(
                    _simple_mul_model(),
                    work_dir=td,
                    config=DeploymentConfig(profile="mini"),
                )
                reg = AllocationRegistry()
                entered = threading.Event()
                release = threading.Event()

                def on_run(inner, count, max_cycles):
                    if count == 1:
                        # Calibration run during load().
                        return inner.run(max_cycles=max_cycles)
                    entered.set()
                    if not release.wait(timeout=10):
                        raise TimeoutError("barrier not released")
                    if mode == "nondone":
                        return {"reason": "timeout", "cycles": max_cycles}
                    if mode == "raise":
                        raise RuntimeError("injected device fault")
                    return inner.run(max_cycles=max_cycles)

                drv = _WrappedISSDriver("mini", 1, on_run=on_run)
                handle = load(dep, driver=drv, registry=reg, chips=[5])
                self.assertEqual(reg.status("mini", 5), "ready")

                inv_errors = []

                def run_invoke():
                    try:
                        handle.invoke({"x": np.ones((2, 2), np.float32)})
                    except BaseException as exc:
                        inv_errors.append(exc)

                t_inv = threading.Thread(target=run_invoke)
                t_inv.start()
                self.assertTrue(entered.wait(timeout=10), "invoke did not enter device run")
                self.assertEqual(reg.status("mini", 5), "in-flight")

                close_done = threading.Event()
                close_errors = []

                def run_close():
                    try:
                        handle.close()
                    except BaseException as exc:
                        close_errors.append(exc)
                    finally:
                        close_done.set()

                t_close = threading.Thread(target=run_close)
                t_close.start()
                # Close must wait for the in-flight run to finish rather than releasing underneath it.
                self.assertFalse(close_done.wait(timeout=0.1), "close returned while run was still in flight")
                release.set()

                t_inv.join(timeout=10)
                t_close.join(timeout=10)
                self.assertFalse(t_inv.is_alive(), "invoke thread deadlocked")
                self.assertFalse(t_close.is_alive(), "close thread deadlocked")
                self.assertTrue(len(inv_errors) >= 1, f"expected invoke failure in mode={mode}")
                # Fenced/failed/non-done in-flight work MUST stay quarantined (never force-released).
                self.assertEqual(reg.status("mini", 5), "fenced")
                with self.assertRaises(AdmissionError):
                    load(dep, registry=reg, chips=[5])

    def test_failed_driver_close_quarantines_chip(self):
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            reg = AllocationRegistry()

            def on_close(inner, count):
                if count == 1:
                    raise OSError("hw close failed")
                close = getattr(inner, "close", None)
                if close is not None:
                    close()

            drv = _WrappedISSDriver("mini", 1, on_close=on_close)
            handle = load(dep, driver=drv, registry=reg, chips=[6])
            got = handle.invoke({"x": np.ones((2, 2), np.float32)}).outputs["y"]
            self.assertEqual(
                got.tobytes(),
                np.array([[3.0, -1.0], [3.0, -1.0]], np.float32).tobytes(),
            )
            with self.assertRaises(OSError):
                handle.close()
            self.assertEqual(reg.status("mini", 6), "fenced")
            with self.assertRaises(AdmissionError):
                load(dep, registry=reg, chips=[6])

    def test_repeated_and_concurrent_close_waits_for_teardown(self):
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            reg = AllocationRegistry()
            entered_close = threading.Event()
            release_close = threading.Event()

            def on_close(inner, count):
                entered_close.set()
                release_close.wait(timeout=10)
                close = getattr(inner, "close", None)
                if close is not None:
                    close()

            drv = _WrappedISSDriver("mini", 1, on_close=on_close)
            handle = load(dep, driver=drv, registry=reg, chips=[8])
            done1 = threading.Event()
            done2 = threading.Event()

            t1 = threading.Thread(target=lambda: (handle.close(), done1.set()))
            t1.start()
            self.assertTrue(entered_close.wait(timeout=10))
            t2 = threading.Thread(target=lambda: (handle.close(), done2.set()))
            t2.start()
            self.assertFalse(done2.wait(timeout=0.1), "second close returned before teardown completed")
            release_close.set()
            t1.join(timeout=10)
            t2.join(timeout=10)
            self.assertTrue(done1.is_set() and done2.is_set())
            self.assertIsNone(reg.status("mini", 8))
            handle.close()  # idempotent 3rd close
            self.assertEqual(drv.close_counts, [1])

    def test_fenced_device_base_exception_nondict_failed_close_and_drain(self):
        # 1. Non-dict result from run() quarantines and leaves busy.
        raw1 = ISSDriver("mini", 1).create()
        f1 = FencedDevice(_DelegatingDevice(raw1, on_run=lambda inner, c, mc: "bad"), chips=1)
        f1.arm(1)
        f1.run(1)
        self.assertTrue(f1.busy)
        self.assertTrue(f1.quarantined)
        f1.close()
        self.assertTrue(f1.quarantined)
        with self.assertRaises(DeviceFault):
            f1.drain()

        # 2. BaseException from run() quarantines and leaves busy.
        raw2 = ISSDriver("mini", 1).create()

        def boom_base(inner, c, mc):
            raise _CustomBaseException("fatal")

        f2 = FencedDevice(_DelegatingDevice(raw2, on_run=boom_base), chips=1)
        f2.arm(1)
        with self.assertRaises(_CustomBaseException):
            f2.run(1)
        self.assertTrue(f2.busy)
        self.assertTrue(f2.quarantined)
        f2.close()
        self.assertTrue(f2.quarantined)

        # 3. Failing close() keeps quarantined.
        raw3 = ISSDriver("mini", 1).create()

        def boom_close(inner, c):
            raise OSError("close failed")

        f3 = FencedDevice(_DelegatingDevice(raw3, on_close=boom_close), chips=1)
        f3.arm(1)
        with self.assertRaises(OSError):
            f3.close()
        self.assertTrue(f3.quarantined)

        # 4. Concurrent arm/request_fence/drain stress completes cleanly.
        raw4 = ISSDriver("mini", 1).create()
        f4 = FencedDevice(raw4, chips=1)
        raw4 = None
        errs = []

        def worker_arm_fence():
            try:
                for term in range(1, 51):
                    try:
                        f4.arm(term)
                    except DeviceFault:
                        pass
                    f4.request_fence()
            except BaseException as exc:
                errs.append(exc)

        def worker_drain():
            try:
                for _ in range(50):
                    try:
                        f4.drain()
                    except DeviceFault:
                        pass
            except BaseException as exc:
                errs.append(exc)

        ta = threading.Thread(target=worker_arm_fence)
        td = threading.Thread(target=worker_drain)
        ta.start()
        td.start()
        ta.join(timeout=10)
        td.join(timeout=10)
        self.assertFalse(ta.is_alive() or td.is_alive(), "FencedDevice lock deadlock")
        self.assertEqual(errs, [])
        f4.close()

    def test_nested_cause_context_and_exception_group_preserve_traceback(self):
        for kind in ("cause", "context", "group"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as td:
                dep = compile_onnx(
                    _simple_mul_model(),
                    work_dir=td,
                    config=DeploymentConfig(profile="mini"),
                )
                reg = AllocationRegistry()

                def on_run(inner, count, max_cycles):
                    if count == 1:
                        return inner.run(max_cycles=max_cycles)
                    if kind == "cause":
                        raise RuntimeError("outer fault") from ValueError("inner cause")
                    if kind == "context":
                        try:
                            raise ValueError("implicit context")
                        except ValueError:
                            raise RuntimeError("outer after context")
                    raise BaseExceptionGroup(
                        "grouped faults",
                        [ValueError("group leaf a"), RuntimeError("group leaf b")],
                    )

                drv = _WrappedISSDriver("mini", 1, on_run=on_run)
                handle = load(dep, driver=drv, registry=reg, chips=[11])
                caught_exc = None
                try:
                    handle.invoke({"x": np.ones((2, 2), np.float32)})
                except BaseException as exc:
                    caught_exc = exc
                self.assertIsNotNone(caught_exc)
                formatted = "".join(traceback.format_exception(caught_exc))
                self.assertIn("on_run", formatted)
                if kind == "cause":
                    self.assertIn("outer fault", formatted)
                    self.assertIn("inner cause", formatted)
                    outer = caught_exc.__cause__ if isinstance(caught_exc, DeviceFault) else caught_exc
                    self.assertIsInstance(outer, RuntimeError)
                    self.assertIsInstance(outer.__cause__, ValueError)
                elif kind == "context":
                    self.assertIn("outer after context", formatted)
                    self.assertIn("implicit context", formatted)
                    outer = caught_exc.__cause__ if isinstance(caught_exc, DeviceFault) else caught_exc
                    self.assertIsInstance(outer, RuntimeError)
                    self.assertIsInstance(outer.__context__, ValueError)
                else:
                    self.assertIn("grouped faults", formatted)
                    self.assertIn("group leaf a", formatted)
                    self.assertIn("group leaf b", formatted)
                handle.close()
                self.assertEqual(reg.status("mini", 11), "fenced")
                gc.collect()

    def test_self_close_from_worker_hook_and_drain_during_close(self):
        # 1. Self-close inside a step_hook running on the affine worker thread.
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            reg = AllocationRegistry()
            handle = load(dep, registry=reg, chips=[10])
            closed_in_hook = []

            def hook(step_info):
                if not closed_in_hook:
                    closed_in_hook.append(threading.get_ident())
                    handle.close()

            with self.assertRaises((DeviceFault, AdmissionError)):
                handle._invoke({"x": np.ones((2, 2), np.float32)}, None, _hook=hook)
            self.assertTrue(closed_in_hook)
            self.assertEqual(reg.status("mini", 10), "fenced")

        # 2. Drain during concurrent close never deadlocks and never falsely reports drained=True.
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            reg = AllocationRegistry()
            entered = threading.Event()
            release = threading.Event()

            def on_run(inner, count, max_cycles):
                if count == 1:
                    return inner.run(max_cycles=max_cycles)
                entered.set()
                release.wait(timeout=10)
                return inner.run(max_cycles=max_cycles)

            drv = _WrappedISSDriver("mini", 1, on_run=on_run)
            handle = load(dep, driver=drv, registry=reg, chips=[12])
            inv_err = []
            drain_res = []
            drain_err = []

            ti = threading.Thread(
                target=lambda: _capture(lambda: handle.invoke({"x": np.ones((2, 2), np.float32)}), inv_err)
            )
            ti.start()
            self.assertTrue(entered.wait(timeout=10))
            tc = threading.Thread(target=handle.close)
            tdr = threading.Thread(target=lambda: _capture(handle.drain, drain_err, drain_res))
            tc.start()
            tdr.start()
            time.sleep(0.05)
            release.set()
            ti.join(timeout=10)
            tc.join(timeout=10)
            tdr.join(timeout=10)
            self.assertFalse(ti.is_alive() or tc.is_alive() or tdr.is_alive())
            self.assertEqual(reg.status("mini", 12), "fenced")
            self.assertTrue(drain_err or (drain_res and drain_res[0].get("drained") is not True))

    def test_idle_quarantine_requires_active_reservation_proof_and_early_submit_rollback(self):
        # 1. Idle quarantine without active owner cannot be cleared via release(force=False) or drain().
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            reg = AllocationRegistry()
            with load(dep, registry=reg, chips=[13]) as h1:
                reg._quarantined.add(("mini", 13))
                # Simulate loss of active ownership before drain() runs.
                with reg._lock:
                    reg._active.pop(("mini", 13), None)
                with self.assertRaises(DeviceFault) as caught:
                    h1.drain()
                self.assertEqual(caught.exception.code, "STALE_WRITER")
                self.assertIn(("mini", 13), reg._quarantined)
                with self.assertRaises(DeviceFault) as rel_caught:
                    reg.release("mini", [13], force=False)
                self.assertEqual(rel_caught.exception.code, "QUARANTINED_DEVICE")
                self.assertIn(("mini", 13), reg._quarantined)

        # 2. Early submit failure in _invoke rolls back status and active_invocations cleanly.
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            reg = AllocationRegistry()
            handle = load(dep, registry=reg, chips=[14])
            res = handle._reservation
            # Close the underlying unsendable ISS device on its owning worker thread first
            # so shutting down the worker to force early submit() failure cannot strand it.
            handle._worker.submit(handle._state.fenced.close).result()
            handle._worker.shutdown(wait=True)
            with self.assertRaises(RuntimeError):
                handle.invoke({"x": np.ones((2, 2), np.float32)})
            self.assertEqual(handle.status, "ready")
            self.assertEqual(res.active_invocations, set())
            self.assertEqual(reg.status("mini", 14), "ready")
            with self.assertRaises(RuntimeError):
                handle.close()
            self.assertEqual(reg.status("mini", 14), "fenced")

    def test_isolated_child_rlimit_as_thread_start_failure_rolls_back_provisioning(self):
        # Disposable isolated child applies a process-local RLIMIT_AS cap right before load()
        # so real threading.Thread.start() fails inside _AffineExecutor.__init__.
        with tempfile.TemporaryDirectory() as td:
            dep = compile_onnx(
                _simple_mul_model(),
                work_dir=td,
                config=DeploymentConfig(profile="mini"),
            )
            script = (
                "import resource, sys, pathlib\n"
                "from tspc.runtime_authority import AllocationRegistry\n"
                "from tspc.contracts import CompiledDeployment\n"
                "from tspc.deployment import ISSDriver, load\n"
                "import json\n"
                "meta = json.loads(sys.argv[1])\n"
                "dep = CompiledDeployment(\n"
                "    path=pathlib.Path(meta['path']),\n"
                "    identity=meta['identity'],\n"
                "    source=meta['source'],\n"
                "    plan=meta['plan'],\n"
                "    route=meta['route'],\n"
                "    cycles=meta['cycles'],\n"
                ")\n"
                "drv = ISSDriver('mini', 1)\n"
                "drv.describe()\n"  # ensure _tsp_iss shared object is mapped before capping RLIMIT_AS
                "reg = AllocationRegistry()\n"
                "vm_kb = next(int(line.split()[1]) for line in open('/proc/self/status') if line.startswith('VmSize:'))\n"
                "cap = vm_kb * 1024 + 4 * 1024 * 1024\n"  # room for admit/claim (< 8 MiB pthread stack mmap)
                "resource.setrlimit(resource.RLIMIT_AS, (cap, cap))\n"
                "err = None\n"
                "try:\n"
                "    load(dep, driver=drv, registry=reg, chips=[9])\n"
                "except BaseException as exc:\n"
                "    err = f'{type(exc).__name__}:{exc}'\n"
                "status = reg.status('mini', 9)\n"
                "print(f'ERR={err}|STATUS={status}')\n"
                "assert err is not None and 'thread' in err.lower(), err\n"
                "assert status is None, f'stranded in {status}'\n"
            )
            import json
            meta = json.dumps({
                "path": str(dep.path),
                "identity": dep.identity,
                "source": dep.source,
                "plan": dep.plan,
                "route": dep.route,
                "cycles": dep.cycles,
            })
            proc = subprocess.run(
                [sys.executable, "-u", "-c", script, meta],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}")
            self.assertIn("STATUS=None", proc.stdout)


def _capture(fn, errs, out=None):
    try:
        res = fn()
        if out is not None:
            out.append(res)
    except BaseException as exc:
        errs.append(exc)


if __name__ == "__main__":
    unittest.main()
