"""Independent host/device instrumentation, authentication, taint tracking, and ledger reconciliation.

Pure Python stdlib + numpy; never imports serving frameworks or heavy compiler modules at import time.
"""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import numpy as np

POLICY_CODES = frozenset({
    "ENGINE_STUB_DETECTED",
    "ABSENT_WORKER_TRACE",
    "UNDECLARED_HOST_READ",
    "HOST_MODEL_ARITHMETIC",
    "UNAUTHORIZED_DATA_DEPENDENT_DISPATCH",
})

_GUARD_LOCK = threading.Lock()
_ACTIVE_GUARDS = []
_PATCH_REFCOUNT = 0
_SAVED_PATCHES = {}
_TLS = threading.local()
_TRACE_LOCK = threading.Lock()
_ACTIVE_LEDGER_TRACES: dict[str, list[str]] = {}
_TAINTED_ARRAY_IDS = {}
_SEQ_LOCK = threading.Lock()
_SEQ_COUNTER = 0
_STEP_COUNTS: dict[tuple[int, str], int] = {}


def _next_seq():
    global _SEQ_COUNTER
    with _SEQ_LOCK:
        _SEQ_COUNTER += 1
        return _SEQ_COUNTER


class HostPolicyViolation(RuntimeError):
    """Fail-closed violation raised on stub detection, missing trace, undeclared reads,
    unauthorized host model arithmetic, or unauthorized data-dependent dispatch.
    """

    def __init__(self, code: str, message: str, *, details: dict | None = None):
        if code not in POLICY_CODES:
            raise ValueError(f"unknown policy violation code: {code!r}")
        self.code = code
        self.message = message
        self.details = dict(details or {})
        super().__init__(f"{code}: {message}")


def _digest_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


class HostDeviceLedger:
    """Process- and thread-safe append-only JSONL ledger reconciling host calls with ISS device runs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = threading.Lock()

    @classmethod
    def from_env(cls, env_var: str = "OPENTSP_OBSERVATION_LOG"):
        raw = os.environ.get(env_var)
        if not raw:
            return None
        return cls(raw)

    @staticmethod
    def digest_arrays(arrays) -> str:
        h = sha256()
        if isinstance(arrays, dict):
            items = sorted(arrays.items())
            for k, v in items:
                arr = np.ascontiguousarray(np.asarray(v))
                h.update(str(k).encode())
                h.update(str(arr.dtype).encode())
                h.update(str(arr.shape).encode())
                h.update(arr.tobytes())
        else:
            for idx, v in enumerate(arrays):
                arr = np.ascontiguousarray(np.asarray(v))
                h.update(str(idx).encode())
                h.update(str(arr.dtype).encode())
                h.update(str(arr.shape).encode())
                h.update(arr.tobytes())
        return h.hexdigest()

    @classmethod
    def digest_tokens(cls, tokens, logit_rows) -> str:
        return cls.digest_arrays((np.asarray(tokens, np.int64).reshape(-1, 3), np.asarray(logit_rows, np.int64)))

    @classmethod
    def digest_outputs(cls, output_ids) -> str:
        return cls.digest_arrays((np.asarray(output_ids, np.int64),))

    def record(self, event: str, **fields) -> dict:
        entry = {
            "seq": _next_seq(),
            "ts_ns": time.time_ns(),
            "pid": os.getpid(),
            "tid": threading.get_ident(),
            "event": event,
            **fields,
        }
        line = (json.dumps(entry, sort_keys=True, default=str) + "\n").encode("utf-8")
        with self._thread_lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    os.write(fd, line)
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        return entry

    def current_trace_id(self=None) -> str | None:
        stack = getattr(_TLS, "trace_stack", None)
        if stack:
            return stack[-1]
        if self is not None:
            ledger_key = str(self.path.resolve())
            with _TRACE_LOCK:
                active = _ACTIVE_LEDGER_TRACES.get(ledger_key)
                if active:
                    return active[-1]
        return None

    @contextmanager
    def trace_step(self, engine: str, *, input_digest: str | None = None, batch_info: dict | None = None,
                   source_digest: str | None = None, expected_chips: int | None = None,
                   tokens=None, logit_rows=(), row_req_ids=None, row_dp_ranks=None,
                   row_placement=None, row_prefix_digests=None, row_chain_digests=None):
        """Record one host step around its device runs.

        A token step passes `tokens`, one [replica, position, token] per row, and the rows whose next
        token it selects. The caller then sets `output_ids` on the yielded context, in that order.
        """
        extra = {}
        if tokens is not None:
            tokens = [[int(v) for v in row] for row in tokens]
            logit_rows = [int(row) for row in logit_rows]
            input_digest = self.digest_tokens(tokens, logit_rows)
        if row_req_ids is not None:
            extra["row_req_ids"] = [str(r) for r in row_req_ids]
        if row_dp_ranks is not None:
            extra["row_dp_ranks"] = [int(d) for d in row_dp_ranks]
        if row_placement is not None:
            extra["row_placement"] = [int(r) for r in row_placement]
        if row_prefix_digests is not None:
            extra["row_prefix_digests"] = [str(d) for d in row_prefix_digests]
        if row_chain_digests is not None:
            extra["row_chain_digests"] = [str(d) for d in row_chain_digests]
        trace_id = f"{os.getpid()}-{threading.get_ident()}-{_next_seq()}-{uuid4().hex[:8]}"
        self.record_host_step(
            engine,
            input_digest=input_digest,
            output_digest=None,
            batch_info=batch_info or {},
            trace_id=trace_id,
            source_digest=source_digest,
            expected_chips=expected_chips,
            **({} if tokens is None else {"tokens": tokens, "logit_rows": logit_rows}),
            **extra,
        )
        stack = getattr(_TLS, "trace_stack", None)
        if stack is None:
            stack = []
            _TLS.trace_stack = stack
        stack.append(trace_id)
        ledger_key = str(self.path.resolve())
        with _TRACE_LOCK:
            _ACTIVE_LEDGER_TRACES.setdefault(ledger_key, []).append(trace_id)
        ctx = {"trace_id": trace_id, "output_digest": None}
        try:
            yield ctx
        finally:
            if stack and stack[-1] is trace_id:
                stack.pop()
            elif trace_id in stack:
                stack.remove(trace_id)
            with _TRACE_LOCK:
                active = _ACTIVE_LEDGER_TRACES.get(ledger_key)
                if active:
                    if active[-1] is trace_id:
                        active.pop()
                    elif trace_id in active:
                        active.remove(trace_id)
                    if not active:
                        _ACTIVE_LEDGER_TRACES.pop(ledger_key, None)
            fields = {}
            if ctx.get("output_ids") is not None:
                fields["output_ids"] = [int(v) for v in ctx["output_ids"]]
                ctx["output_digest"] = self.digest_outputs(fields["output_ids"])
            if ctx.get("output_digest") is not None:
                if source_digest is not None:
                    fields["source_digest"] = source_digest
                self.record("host_step_complete", trace_id=trace_id, output_digest=ctx["output_digest"], **fields)

    def record_worker_dispatch(self, *, trace_id: str, worker_pid: int, engine: str = "worker") -> dict:
        return self.record(
            "worker_dispatch",
            trace_id=trace_id,
            parent_pid=os.getpid(),
            worker_pid=int(worker_pid),
            engine=engine,
        )

    def record_host_step(self, engine: str, *, input_digest: str, output_digest: str | None = None,
                         batch_info: dict | None = None, trace_id: str | None = None,
                         source_digest: str | None = None, expected_chips: int | None = None, **fields) -> dict:
        key = (os.getpid(), str(self.path.resolve()))
        with _SEQ_LOCK:
            step = _STEP_COUNTS.get(key, 0)
            _STEP_COUNTS[key] = step + 1
        return self.record(
            "host_step",
            step=step,
            engine=engine,
            input_digest=input_digest,
            output_digest=output_digest,
            batch_info=batch_info or {},
            trace_id=trace_id,
            source_digest=source_digest,
            expected_chips=expected_chips,
            **fields,
        )

    def record_device_run(self, profile: str, *, chips: int, cycles: int, link_receives: int = 0,
                          device_class: str = "iss.System", device_id: int = 0,
                          trace_id: str | None = None, source_digest: str | None = None,
                          ranks: list[int] | None = None, phase: str = "execution",
                          run_id: str | None = None) -> dict:
        rid = run_id or f"run-{os.getpid()}-{threading.get_ident()}-{_next_seq()}-{uuid4().hex[:8]}"
        return self.record(
            "device_run",
            profile=profile,
            chips=int(chips),
            cycles=int(cycles),
            link_receives=int(link_receives),
            device_class=device_class,
            device_id=int(device_id),
            trace_id=trace_id,
            source_digest=source_digest,
            ranks=list(ranks) if ranks is not None else list(range(int(chips))),
            phase=phase,
            run_id=rid,
        )

    def record_host_read(self, target: str, *, reason: str, size_bytes: int = 0) -> dict:
        return self.record("host_read", target=target, reason=reason, size_bytes=int(size_bytes))

    def record_dispatch(self, decision: str, *, authorized: bool = True, details: dict | None = None) -> dict:
        return self.record("dispatch", decision=decision, authorized=bool(authorized), details=details or {})

    def record_breach(self, code: str, message: str, **details) -> dict:
        return self.record("breach", code=code, message=message, details=details)

    def read_events(self) -> list[dict]:
        if not self.path.is_file():
            return []
        events = []
        with self._thread_lock:
            text = self.path.read_text(encoding="utf-8")
        for line in text.splitlines():
            line = line.strip()
            if line:
                events.append(json.loads(line))
        return events


def _is_mock_or_stub(obj) -> bool:
    if obj is None or isinstance(obj, SimpleNamespace):
        return True
    mod = getattr(type(obj), "__module__", "") or getattr(obj, "__module__", "") or ""
    name = getattr(type(obj), "__name__", "")
    if "unittest.mock" in mod or "SimpleNamespace" in name:
        return True
    lower = f"{mod}.{name}".lower()
    if any(tok in lower for tok in ("mock", "fake", "stub", "synth")) and "opentsp" not in lower:
        return True
    return False


def _file_sha(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def authenticate_engine(name: str, target=None, *, ledger: HostDeviceLedger | None = None) -> dict:
    """Verify a genuine serving engine or native runtime, rejecting stubs/mocks with ENGINE_STUB_DETECTED."""
    def _fail(msg):
        if ledger is not None:
            ledger.record_breach("ENGINE_STUB_DETECTED", msg, engine=name)
        raise HostPolicyViolation("ENGINE_STUB_DETECTED", msg, details={"engine": name})

    if target is not None:
        items = target if isinstance(target, (tuple, list)) else (target,)
        for item in items:
            if not isinstance(item, ModuleType) and isinstance(item, type) is False:
                if _is_mock_or_stub(item):
                    _fail(f"synthetic or mock object supplied for {name}: {type(item).__name__}")
            elif isinstance(item, ModuleType):
                mfile = getattr(item, "__file__", None)
                if not mfile or not Path(mfile).is_file():
                    _fail(f"module for {name} has no backing file on disk: {item!r}")

    info = {"engine": name, "verified": True}
    if name == "vllm":
        if target is not None and not isinstance(target, ModuleType):
            if _is_mock_or_stub(target):
                _fail("stub object supplied for vllm")
        mod = target if isinstance(target, ModuleType) else importlib.import_module("vllm")
        llm_cls = getattr(mod, "LLM", None)
        if not isinstance(mod, ModuleType) or not getattr(mod, "__file__", None) or _is_mock_or_stub(llm_cls):
            _fail("vllm.LLM is absent or stubbed")
        from opentsp_vllm.worker import TspWorker
        from opentsp_vllm.model_runner import TspModelRunner
        if not Path(mod.__file__).is_file() or not hasattr(TspWorker, "execute_model"):
            _fail("vllm / opentsp_vllm installation is incomplete or synthetic")
        iss_mod = _verified_iss_binding(ledger)
        info.update(
            version=getattr(mod, "__version__", "unknown"),
            module_file=str(Path(mod.__file__).resolve()),
            module_sha256=_file_sha(mod.__file__),
            worker_file=str(Path(TspWorker.__module__ and sys.modules[TspWorker.__module__].__file__).resolve()),
            runner_file=str(Path(sys.modules[TspModelRunner.__module__].__file__).resolve()),
            iss_file=str(Path(iss_mod.__file__).resolve()),
        )
    elif name == "sglang":
        mod = target if isinstance(target, ModuleType) else importlib.import_module("sglang")
        if not isinstance(mod, ModuleType) or not getattr(mod, "__file__", None) or not Path(mod.__file__).is_file():
            _fail("sglang module is missing or synthetic")
        from sglang.srt.entrypoints.engine import Engine as SglEngine
        from sglang.srt.managers.scheduler import Scheduler as SglScheduler
        if _is_mock_or_stub(SglEngine) or _is_mock_or_stub(SglScheduler):
            _fail("sglang Engine/Scheduler is stubbed")
        iss_mod = _verified_iss_binding(ledger)
        info.update(
            version=getattr(mod, "__version__", "unknown"),
            module_file=str(Path(mod.__file__).resolve()),
            module_sha256=_file_sha(mod.__file__),
            engine_file=str(Path(sys.modules[SglEngine.__module__].__file__).resolve()),
            scheduler_file=str(Path(sys.modules[SglScheduler.__module__].__file__).resolve()),
            iss_file=str(Path(iss_mod.__file__).resolve()),
        )
    elif name == "porbeagle":
        if target is not None and not isinstance(target, (tuple, list, ModuleType)):
            if _is_mock_or_stub(target):
                _fail("stub object supplied for porbeagle")
        import engine as pb_engine
        import cp_core
        import tspc_backend
        cp_file = getattr(cp_core, "__file__", None)
        if not cp_file or not Path(cp_file).is_file() or not any(cp_file.endswith(s) for s in (".so", ".pyd")):
            _fail("cp_core is not a compiled native extension module")
        if _is_mock_or_stub(getattr(pb_engine, "Engine", None)) or _is_mock_or_stub(getattr(tspc_backend, "TspcBackend", None)):
            _fail("Porbeagle Engine or TspcBackend is stubbed")
        iss_mod = _verified_iss_binding(ledger)
        info.update(
            engine_file=str(Path(pb_engine.__file__).resolve()),
            cp_core_file=str(Path(cp_file).resolve()),
            cp_core_sha256=_file_sha(cp_file),
            backend_file=str(Path(tspc_backend.__file__).resolve()),
            iss_file=str(Path(iss_mod.__file__).resolve()),
        )
    elif name in ("direct", "collective"):
        iss_mod = _verified_iss_binding(ledger)
        info.update(iss_file=str(Path(iss_mod.__file__).resolve()))
    else:
        _fail(f"unsupported engine name {name!r}")

    if ledger is not None:
        ledger.record("engine_authenticated", **{k: v for k, v in info.items() if k != "verified"})
    return info


def _verified_iss_binding(ledger: HostDeviceLedger | None = None):
    from tspc import iss

    mod = iss.load_binding()
    sys_cls = getattr(mod, "System", None)
    if sys_cls is None or _is_mock_or_stub(sys_cls) or not getattr(mod, "__file__", None):
        msg = f"ISS binding is missing or synthetic: {mod!r}"
        if ledger is not None:
            ledger.record_breach("ENGINE_STUB_DETECTED", msg)
        raise HostPolicyViolation("ENGINE_STUB_DETECTED", msg)
    return mod


def _is_read_guard_active() -> bool:
    if os.environ.get("OPENTSP_HOST_GUARD") == "1" and os.environ.get("OPENTSP_DISALLOW_UNDECLARED_READS") == "1":
        return True
    with _GUARD_LOCK:
        return any(g.disallow_undeclared_reads for g in _ACTIVE_GUARDS)


def _is_strict_math_active() -> bool:
    if os.environ.get("OPENTSP_HOST_GUARD") == "1":
        return True
    with _GUARD_LOCK:
        return any(g.strict_math for g in _ACTIVE_GUARDS)


def _breach(code, message, **details):
    for ledger in _active_ledgers():
        ledger.record_breach(code, message, **details)
    raise HostPolicyViolation(code, message, details=details)


def check_host_model_work(what: str):
    """Refuse model work on the host while a device-only guard is active."""
    with _GUARD_LOCK:
        fenced = any(g.disallow_model_helpers for g in _ACTIVE_GUARDS)
    if fenced or os.environ.get("OPENTSP_DISALLOW_HELPERS") == "1":
        _breach("HOST_MODEL_ARITHMETIC", f"{what} on the host is outside device-only serving", helper=what)


def check_host_state_transfer(what: str):
    """Refuse to move request state through the host under a read guard, unless the caller declared it."""
    if getattr(_TLS, "state_transfer", None) is None:
        if _is_read_guard_active():
            _breach("UNDECLARED_HOST_READ", f"{what} moves device state through the host undeclared", transfer=what)
        return
    for ledger in _active_ledgers():
        ledger.record_host_read(what, reason=_TLS.state_transfer)


def _active_ledgers() -> list[HostDeviceLedger]:
    with _GUARD_LOCK:
        ledgers = [g.ledger for g in _ACTIVE_GUARDS if g.ledger is not None]
    if not ledgers:
        env_l = HostDeviceLedger.from_env()
        if env_l is not None:
            ledgers.append(env_l)
    return ledgers


def _is_authorized_read_frame() -> bool:
    if getattr(_TLS, "allow_read_depth", 0) > 0:
        return True
    try:
        frame = sys._getframe(2)
    except ValueError:
        return False
    depth = 0
    while frame is not None and depth < 12:
        code = frame.f_code
        fname = code.co_filename
        cname = code.co_name
        # Runtime.step return value extraction reads output slots via Runtime.read_vec.
        if cname == "read_vec":
            caller = frame.f_back
            if caller is not None and caller.f_code.co_name == "step" and caller.f_code.co_filename.endswith(("runtime.py",)):
                return True
        if cname == "_read_vec" and fname.endswith(("_execution.py",)):
            ancestor = frame.f_back
            for _ in range(6):
                if ancestor is None:
                    break
                if ancestor.f_code.co_name == "_invoke_native" and ancestor.f_code.co_filename.endswith(("_execution.py",)):
                    return True
                ancestor = ancestor.f_back
        if cname == "_zero_state_slot":
            return True
        frame = frame.f_back
        depth += 1
    return False


class ObservedDevice:
    """DeviceSystem wrapper verifying a real native _tsp_iss.System and logging every run."""

    def __init__(self, raw, *, ledger: HostDeviceLedger | None = None, profile: str = "ref",
                 chips: int | None = None, ranks=None, source_digest: str | None = None):
        from tspc import iss
        from tspc.runtime_authority import FencedDevice, _BoundDeviceSystem

        iss_mod = _verified_iss_binding(ledger)
        real_sys = getattr(iss_mod, "_real_System", iss_mod.System)
        delegate = raw
        for _ in range(6):
            if type(delegate) is ObservedDevice:
                delegate = delegate._raw
            else:
                break
        unwrapped = delegate
        for _ in range(6):
            if type(unwrapped) is _BoundDeviceSystem:
                unwrapped = unwrapped._fenced
            elif type(unwrapped) is FencedDevice:
                unwrapped = unwrapped._sys
            elif type(unwrapped) is ObservedDevice:
                unwrapped = unwrapped._raw
            elif type(unwrapped) is iss._ThreadBoundSystem:
                unwrapped = unwrapped._state.raw
            else:
                break
        if type(unwrapped) is not real_sys:
            msg = f"expected native {real_sys!r}, got {type(raw)!r}"
            if ledger is not None:
                ledger.record_breach("ENGINE_STUB_DETECTED", msg)
            raise HostPolicyViolation("ENGINE_STUB_DETECTED", msg)
        self._raw = delegate
        self._ledger = ledger or HostDeviceLedger.from_env()
        self._profile = profile
        self._chips = chips
        self._ranks = [int(r) for r in ranks] if ranks is not None else None
        self._source_digest = source_digest
        self._link_observing = False
        self._last_link_receives = 0

    @property
    def raw(self):
        return self._raw

    def load_object(self, chip: int, elf: bytes):
        return self._raw.load_object(chip, elf)

    def write_words(self, chip: int, slc: int, addr: int, data: bytes):
        return self._raw.write_words(chip, slc, addr, data)

    def read_words(self, chip: int, slc: int, addr: int, count: int) -> bytes:
        if _is_read_guard_active() and not _is_authorized_read_frame():
            msg = f"undeclared host read on chip={chip} slice={slc} addr={addr} count={count}"
            if self._ledger is not None:
                self._ledger.record_breach("UNDECLARED_HOST_READ", msg, chip=chip, slice=slc, addr=addr, count=count)
            raise HostPolicyViolation("UNDECLARED_HOST_READ", msg)
        if self._ledger is not None and getattr(_TLS, "allow_read_depth", 0) > 0 and not getattr(_TLS, "allow_read_logged", False):
            _TLS.allow_read_logged = True
            self._ledger.record_host_read(
                f"sram_chip{chip}_s{slc}_a{addr}",
                reason=getattr(_TLS, "allow_read_reason", "declared"),
                size_bytes=int(count) * 4,
            )
        return self._raw.read_words(chip, slc, addr, count)

    def restart(self):
        return self._raw.restart()

    def _infer_chips(self) -> int:
        if self._chips is not None:
            return self._chips
        count = 0
        while True:
            try:
                self._raw.cycles(count)
                count += 1
            except Exception:
                break
        self._chips = max(1, count)
        return self._chips

    def observe_link_receives(self):
        self._link_observing = True
        return self._raw.observe_link_receives()

    def drain_link_receives(self, *args):
        drained = self._raw.drain_link_receives(*args)
        self._last_link_receives += len(drained) if isinstance(drained, (list, tuple)) else int(drained or 0)
        return drained

    def run(self, *, max_cycles: int):
        from tspc import iss

        res = self._raw.run(max_cycles=max_cycles)
        chips = self._infer_chips()
        cycles = max(int(self._raw.cycles(c)) for c in range(chips))
        if self._ledger is not None:
            trace_id = self._ledger.current_trace_id()
            if trace_id is not None:
                phase = "execution"
            elif iss.is_calibrating():
                phase = "calibration"
            else:
                phase = "untraced"
            self._ledger.record_device_run(
                self._profile,
                chips=chips,
                cycles=cycles,
                link_receives=self._last_link_receives,
                device_class="iss.System",
                device_id=id(self._raw),
                trace_id=trace_id,
                source_digest=self._source_digest,
                ranks=self._ranks,
                phase=phase,
            )
            self._last_link_receives = 0
        return res

    def cycles(self, chip: int) -> int:
        return self._raw.cycles(chip)

    def close(self):
        close = getattr(self._raw, "close", None)
        if close is not None:
            close()

    def __getattr__(self, name: str):
        if name in (
            "replace_objects",
            "observe_link_receives",
            "drain_link_receives",
            "read_dram",
            "write_dram",
            "chips",
            "set_activity_counting",
            "activity_issued",
        ):
            return getattr(self._raw, name)
        raise AttributeError(name)


class ObservedDriverFactory:
    """Device-driver factory compatible with BundleLoader, CollectiveLibrary, and TspcBackend."""

    def __init__(self, ledger: HostDeviceLedger | None = None, *, profile: str | None = None,
                 source_digest: str | None = None):
        self.ledger = ledger or HostDeviceLedger.from_env()
        self.profile = profile
        self.source_digest = source_digest

    @classmethod
    def from_env(cls, *, profile: str | None = None, source_digest: str | None = None):
        return cls(HostDeviceLedger.from_env(), profile=profile, source_digest=source_digest)

    def __call__(self, asm_name, allocated_chips, topology=None, **options):
        iss_mod = _verified_iss_binding(self.ledger)
        chip_list = (
            [int(c) for c in allocated_chips]
            if hasattr(allocated_chips, "__iter__") and not isinstance(allocated_chips, (str, bytes))
            else None
        )
        chips = (
            len(chip_list)
            if chip_list is not None
            else (len(allocated_chips) if hasattr(allocated_chips, "__len__") else int(topology["chips"]))
        )
        raw = iss_mod.System(asm_name, chips, **options)
        return ObservedDevice(
            raw,
            ledger=self.ledger,
            profile=self.profile or asm_name,
            chips=chips,
            ranks=chip_list,
            source_digest=self.source_digest,
        )


@contextmanager
def observe_iss_binding(ledger: HostDeviceLedger | None = None):
    """Temporarily wrap iss.load_binding().System construction with ObservedDevice.

    Supports callers that require exact `type(driver) is ISSDriver` (such as
    deployment.load on kernel/compatibility routes).
    """
    from tspc import iss

    active_ledger = ledger or HostDeviceLedger.from_env()
    real_load_binding = iss.load_binding

    class _ObservedBindingProxy:
        def __init__(self, real_mod):
            self._real_mod = real_mod

        def __getattr__(self, name):
            if name == "System":
                real_sys_cls = self._real_mod.System

                def _ctor(profile_or_asm, ranks, **opts):
                    raw = real_sys_cls(profile_or_asm, ranks, **opts)
                    return ObservedDevice(raw, ledger=active_ledger, profile=str(profile_or_asm), chips=int(ranks))

                return _ctor
            return getattr(self._real_mod, name)

    # Note: deployment._validate calls hasattr(iss.load_binding().System, "replace_objects"),
    # so keep the wrapped class/callable attributes accurate when possible.
    def _wrapped_load_binding():
        real_mod = real_load_binding()
        proxy = _ObservedBindingProxy(real_mod)
        proxy.__file__ = getattr(real_mod, "__file__", None)
        real_sys = real_mod.System
        proxy._real_System = real_sys

        class _SystemFactory:
            def __new__(cls, profile_or_asm, ranks, **opts):
                raw = real_sys(profile_or_asm, ranks, **opts)
                return ObservedDevice(raw, ledger=active_ledger, profile=str(profile_or_asm), chips=int(ranks))

        for attr in ("replace_objects", "observe_link_receives", "drain_link_receives"):
            if hasattr(real_sys, attr):
                setattr(_SystemFactory, attr, getattr(real_sys, attr))
        proxy.System = _SystemFactory
        return proxy

    iss.load_binding = _wrapped_load_binding
    try:
        yield active_ledger
    finally:
        iss.load_binding = real_load_binding


class TaintedArray(np.ndarray):
    """NumPy array subclass carrying taint provenance that traps unauthorized host math."""

    _MATH_UFUNCS = frozenset({
        "add", "subtract", "multiply", "divide", "true_divide", "matmul", "dot",
        "exp", "log", "tanh", "sqrt", "rsqrt", "maximum", "minimum", "sin", "cos",
    })

    def __new__(cls, input_array, source: str = "model_value", digest: str = ""):
        obj = np.asarray(input_array).view(cls)
        obj._taint_source = source
        obj._taint_digest = digest
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self._taint_source = getattr(obj, "_taint_source", "model_value")
        self._taint_digest = getattr(obj, "_taint_digest", "")

    def _trap(self, op_name: str):
        msg = f"host arithmetic {op_name!r} attempted on tainted array ({self._taint_source}) under HostExecutionGuard"
        for ledger in _active_ledgers():
            ledger.record_breach("HOST_MODEL_ARITHMETIC", msg, source=self._taint_source, op=op_name)
        raise HostPolicyViolation("HOST_MODEL_ARITHMETIC", msg, details={"source": self._taint_source, "op": op_name})

    def __matmul__(self, other):
        if _is_strict_math_active():
            self._trap("matmul")
        return super().__matmul__(other)

    def __rmatmul__(self, other):
        if _is_strict_math_active():
            self._trap("rmatmul")
        return super().__rmatmul__(other)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if _is_strict_math_active() and getattr(ufunc, "__name__", "") in self._MATH_UFUNCS:
            self._trap(f"numpy.{ufunc.__name__}")
        out = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if isinstance(out, TaintedArray):
            out._taint_source = self._taint_source
        return out


class ModelValueTaint:
    """Tracks model inputs/outputs across preprocessing and device boundaries."""

    @staticmethod
    def taint_array(arr, *, source: str = "model_value", ledger: HostDeviceLedger | None = None) -> TaintedArray:
        arr_np = np.ascontiguousarray(arr)
        dig = _digest_bytes(arr_np.tobytes())
        tainted = TaintedArray(arr_np, source=source, digest=dig)
        _TAINTED_ARRAY_IDS[id(tainted)] = (source, dig)
        if ledger is not None:
            ledger.record("taint", source=source, digest=dig, shape=list(arr_np.shape), dtype=str(arr_np.dtype))
        return tainted

    @staticmethod
    def is_tainted(value) -> bool:
        return isinstance(value, TaintedArray) or id(value) in _TAINTED_ARRAY_IDS

    @staticmethod
    def metadata(value) -> dict | None:
        if isinstance(value, TaintedArray):
            return {"source": value._taint_source, "digest": value._taint_digest}
        entry = _TAINTED_ARRAY_IDS.get(id(value))
        if entry is not None:
            return {"source": entry[0], "digest": entry[1]}
        return None


def _raise_host_math(op: str, *, source: str = "guarded_helper"):
    msg = f"unauthorized host model arithmetic/helper invoked: {op}"
    for ledger in _active_ledgers():
        ledger.record_breach("HOST_MODEL_ARITHMETIC", msg, op=op, source=source)
    raise HostPolicyViolation("HOST_MODEL_ARITHMETIC", msg, details={"op": op, "source": source})


def _install_math_patches():
    global _PATCH_REFCOUNT
    if _PATCH_REFCOUNT == 0:
        # Patch weights/qwen3_5 helpers only if already loaded (or lazily when installed).
        if "opentsp_models.weights" in sys.modules:
            wmod = sys.modules["opentsp_models.weights"]
            for fn_name in ("row_inputs", "embed_row", "rope_rows"):
                if hasattr(wmod, fn_name):
                    orig_fn = getattr(wmod, fn_name)
                    _SAVED_PATCHES[("opentsp_models.weights", fn_name)] = (wmod, orig_fn)

                    def _guarded_weight_helper(*args, _orig=orig_fn, _op=f"opentsp_models.weights.{fn_name}", **kwargs):
                        if _is_model_helper_disallowed():
                            _raise_host_math(_op)
                        return _orig(*args, **kwargs)

                    setattr(wmod, fn_name, _guarded_weight_helper)
        if "opentsp_models.qwen3_5" in sys.modules:
            qmod = sys.modules["opentsp_models.qwen3_5"]
            if hasattr(qmod, "rope_rows_np"):
                orig_rope_rows = qmod.rope_rows_np
                _SAVED_PATCHES[("opentsp_models.qwen3_5", "rope_rows_np")] = (qmod, orig_rope_rows)

                def _guarded_rope_rows(*args, _orig=orig_rope_rows, **kwargs):
                    if _is_model_helper_disallowed():
                        _raise_host_math("opentsp_models.qwen3_5.rope_rows_np")
                    return _orig(*args, **kwargs)

                qmod.rope_rows_np = _guarded_rope_rows
        if "torch" in sys.modules:
            torch_mod = sys.modules["torch"]
            for attr in ("matmul",):
                if hasattr(torch_mod, attr):
                    orig = getattr(torch_mod, attr)
                    _SAVED_PATCHES[("torch", attr)] = (torch_mod, orig)

                    def _guarded_torch_matmul(a, b, *args, _orig=orig, **kwargs):
                        # Detect explicitly guarded host matmuls inside HostExecutionGuard when
                        # caller holds tainted input or strict torch guard is enabled.
                        if _is_torch_math_guarded(a, b):
                            _raise_host_math("torch.matmul")
                        return _orig(a, b, *args, **kwargs)

                    setattr(torch_mod, attr, _guarded_torch_matmul)
    _PATCH_REFCOUNT += 1


def _uninstall_math_patches():
    global _PATCH_REFCOUNT
    _PATCH_REFCOUNT = max(0, _PATCH_REFCOUNT - 1)
    if _PATCH_REFCOUNT == 0:
        for (_, attr), (mod, orig) in list(_SAVED_PATCHES.items()):
            setattr(mod, attr, orig)
        _SAVED_PATCHES.clear()


def _is_model_helper_disallowed() -> bool:
    if os.environ.get("OPENTSP_HOST_GUARD") == "1" and os.environ.get("OPENTSP_DISALLOW_HELPERS") == "1":
        return True
    with _GUARD_LOCK:
        return any(g.disallow_model_helpers for g in _ACTIVE_GUARDS)


def _is_torch_math_guarded(a, b) -> bool:
    if ModelValueTaint.is_tainted(a) or ModelValueTaint.is_tainted(b):
        return _is_strict_math_active()
    if hasattr(a, "_opentsp_taint") or hasattr(b, "_opentsp_taint"):
        return _is_strict_math_active()
    return False


class HostExecutionGuard:
    """Process- and thread-wide guard blocking host model arithmetic and undeclared host reads."""

    def __init__(self, *, ledger: HostDeviceLedger | None = None, strict_math: bool = True,
                 disallow_undeclared_reads: bool = False, disallow_model_helpers: bool = False):
        self.ledger = ledger or HostDeviceLedger.from_env()
        self.strict_math = strict_math
        self.disallow_undeclared_reads = disallow_undeclared_reads
        self.disallow_model_helpers = disallow_model_helpers

    @classmethod
    def from_env(cls, *, ledger: HostDeviceLedger | None = None):
        step_strict = os.environ.get("OPENTSP_STRICT_STEP_GUARD", "0") == "1"
        strict = os.environ.get("OPENTSP_HOST_GUARD", "0") == "1" or step_strict
        helpers = os.environ.get("OPENTSP_DISALLOW_HELPERS", "0") == "1" or step_strict
        reads = os.environ.get("OPENTSP_DISALLOW_UNDECLARED_READS", "0") == "1" or step_strict
        return cls(
            ledger=ledger or HostDeviceLedger.from_env(),
            strict_math=strict or True,
            disallow_undeclared_reads=reads,
            disallow_model_helpers=helpers,
        )

    def __enter__(self):
        with _GUARD_LOCK:
            _ACTIVE_GUARDS.append(self)
            _install_math_patches()
        return self

    def __exit__(self, *args):
        with _GUARD_LOCK:
            if self in _ACTIVE_GUARDS:
                _ACTIVE_GUARDS.remove(self)
            _uninstall_math_patches()

    @staticmethod
    @contextmanager
    def allow_state_transfer(reason: str):
        """Declare that the caller hands request state to another replica through the host."""
        previous = getattr(_TLS, "state_transfer", None)
        _TLS.state_transfer = reason
        try:
            yield
        finally:
            _TLS.state_transfer = previous

    @staticmethod
    @contextmanager
    def allow_host_read(reason: str = "declared_export"):
        prev_depth = getattr(_TLS, "allow_read_depth", 0)
        prev_reason = getattr(_TLS, "allow_read_reason", "")
        prev_logged = getattr(_TLS, "allow_read_logged", False)
        _TLS.allow_read_depth = prev_depth + 1
        _TLS.allow_read_reason = reason
        if prev_depth == 0:
            _TLS.allow_read_logged = False
        try:
            yield
        finally:
            _TLS.allow_read_depth = prev_depth
            _TLS.allow_read_reason = prev_reason
            _TLS.allow_read_logged = prev_logged


class DispatchAudit:
    """Enforces static dispatch discipline; blocks unauthorized branching on tainted model values."""

    def __init__(self, *, ledger: HostDeviceLedger | None = None):
        self.ledger = ledger or HostDeviceLedger.from_env()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def select(self, decision: str, *, condition_value=None, authorized: bool = False):
        if condition_value is not None and not authorized and ModelValueTaint.is_tainted(condition_value):
            msg = f"data-dependent dispatch {decision!r} driven by tainted model value"
            if self.ledger is not None:
                self.ledger.record_breach("UNAUTHORIZED_DATA_DEPENDENT_DISPATCH", msg, decision=decision)
            raise HostPolicyViolation("UNAUTHORIZED_DATA_DEPENDENT_DISPATCH", msg, details={"decision": decision})
        if self.ledger is not None:
            self.ledger.record_dispatch(decision, authorized=True)
        return decision


@dataclass(frozen=True)
class LedgerExpectation:
    """What a complete token-serving log must show, from the compiled bundle and the engine's results.

    `runs` maps each replica to the device runs one wave makes: their chips, inter-chip receives and
    cycles. `requests` holds every prompt with the tokens the engine returned for it. Optional
    `request_ids` pins exact per-request engine IDs when supplied by the caller.
    """

    source_digest: str
    rows: int
    runs: dict
    requests: tuple
    request_ids: tuple | None = None
    dp_size: int = 1

    @classmethod
    def from_bundle(cls, manifest, requests, *, request_ids=None, dp_size: int | None = None):
        from tspc.loader import admit_cluster
        from tspc.model_binding import execution_identity

        data = manifest.data
        topology = manifest.topology()
        templates = admit_cluster(manifest, range(topology["chips"]), topology).templates
        runs = {}
        detected_dp = 1
        for stage in data["stages"]:
            template = templates[stage["tmpl_key"]].manifest
            table = {**template.get("timing_table", {}), **data["templates"][stage["tmpl_key"]]}
            for tensor in (template.get("state_layout") or {}).get("tensors", ()):
                for placement in tensor.get("placements", ()):
                    d = int(placement.get("dp_size", 1))
                    if d > detected_dp:
                        detected_dp = d
            runs.setdefault(stage["dp_rank"], []).append((
                tuple(stage["phys_chips"]), len(template.get("expected_receives") or ()),
                table.get("run_cycles"), table.get("schedule_end") or 1,
            ))
        reqs = tuple((tuple(map(int, prompt)), tuple(map(int, tokens))) for prompt, tokens in requests)
        ids = None if request_ids is None else tuple(str(r) for r in request_ids)
        if ids is not None and len(ids) != len(reqs):
            raise ValueError("request_ids length must match requests length")
        return cls(execution_identity(data), data["rows"], runs, reqs, request_ids=ids,
                   dp_size=detected_dp if dp_size is None else int(dp_size))

    def expected_rows(self):
        """Every (position, input token) the device must consume and every token it must select.

        Requests can share a consumed row through the prefix cache. Every returned token has a selection of its
        own, so selections are counted: two requests can select the same token at the same position.
        """
        consumed, selected = set(), Counter()
        for prompt, tokens in self.requests:
            sequence = prompt + tokens[:-1]
            consumed.update(enumerate(sequence))
            selected.update((len(prompt) - 1 + k, sequence[len(prompt) - 1 + k], token) for k, token in enumerate(tokens))
        return consumed, selected


_GENUINE_ISS_CLASSES = frozenset({"iss.System", "ISS"})


def _token_prefix_digest(tokens) -> str:
    """Canonical SHA-256 hex digest of an ordered token prefix (length-prefixed int64 LE)."""
    import hashlib
    h = hashlib.sha256()
    seq = tuple(int(t) for t in tokens)
    h.update(len(seq).to_bytes(8, "little", signed=False))
    for t in seq:
        h.update(t.to_bytes(8, "little", signed=True))
    return h.hexdigest()


def _extract_row_req_ids(host, n_tokens):
    """Extract per-row request IDs for a host_step, checking internal consistency."""
    tr = host["trace_id"]
    batch_info = host.get("batch_info")
    if batch_info is None:
        batch_info = {}
    elif not isinstance(batch_info, dict):
        _absent(f"host_step trace_id={tr!r} has invalid batch_info")
    if "rows" in batch_info and type(batch_info["rows"]) is not int:
        _absent(f"host_step trace_id={tr!r} has invalid batch_info.rows")
    raw_row = host.get("row_req_ids")
    bi_list = batch_info.get("req_ids")
    bi_single = batch_info.get("req_id")
    if raw_row is not None:
        if not isinstance(raw_row, list) or len(raw_row) != n_tokens or any(not isinstance(r, str) or not r for r in raw_row):
            _absent(f"host_step trace_id={tr!r} has invalid row_req_ids")
        if bi_list is not None:
            if (not isinstance(bi_list, list) or any(not isinstance(r, str) or not r for r in bi_list)
                    or (bi_list != raw_row and bi_list != list(dict.fromkeys(raw_row)))):
                _absent(f"host_step trace_id={tr!r} batch_info.req_ids disagrees with row_req_ids")
        if bi_single is not None and (n_tokens != 1 or bi_single != raw_row[0]):
            _absent(f"host_step trace_id={tr!r} batch_info.req_id disagrees with row_req_ids")
        return list(raw_row)
    if bi_list is not None:
        if not isinstance(bi_list, list) or any(not isinstance(r, str) or not r for r in bi_list):
            _absent(f"host_step trace_id={tr!r} has invalid batch_info.req_ids")
        if len(bi_list) == n_tokens:
            return list(bi_list)
        if len(bi_list) == 1 and type(batch_info.get("rows")) is int and batch_info.get("rows") == n_tokens:
            return [bi_list[0]] * n_tokens
        _absent(f"host_step trace_id={tr!r} batch_info.req_ids length {len(bi_list)} does not match {n_tokens} rows")
    if bi_single is not None:
        if not isinstance(bi_single, str) or not bi_single or n_tokens != 1:
            _absent(f"host_step trace_id={tr!r} has invalid batch_info.req_id")
        return [bi_single]
    return None


def _verify_per_request_histories(ordered_steps, completions, row_req_ids_by_tr, expected):
    """Reconcile full ordered token history and output ownership per request against `expected`."""
    exp_entries = []
    for prompt, outs in expected.requests:
        full_seq = tuple(prompt) + tuple(outs[:-1])
        exp_outs = tuple((len(prompt) - 1 + k, full_seq[len(prompt) - 1 + k], outs[k]) for k in range(len(outs)))
        exp_entries.append((full_seq, exp_outs))

    req_prefix = {}
    req_history = {}
    req_dp = {}
    req_replica = {}
    req_has_dp = {}
    req_last_done = {}
    committed_by_digest = {}  # (replica, dp_rank_or_None, prefix_digest) -> (full_tokens, [done_events])
    per_dp_cap = max(1, expected.rows // expected.dp_size)

    for h in ordered_steps:
        tr = h["trace_id"]
        tokens = h["tokens"]
        logit_rows = h["logit_rows"]
        done = completions[tr]
        outputs = done["output_ids"]
        row_ids = row_req_ids_by_tr[tr]
        row_dp = h.get("row_dp_ranks")
        row_place = h.get("row_placement")
        row_prefix_d = h.get("row_prefix_digests")
        row_chain_d = h.get("row_chain_digests")
        bi = h.get("batch_info") if isinstance(h.get("batch_info"), dict) else {}
        if row_dp is not None:
            if (not isinstance(row_dp, list) or len(row_dp) != len(tokens)
                    or any(type(d) is not int or d < 0 for d in row_dp)):
                _absent(f"host_step trace_id={tr!r} has invalid row_dp_ranks")
            if "row_dp_ranks" in bi and bi["row_dp_ranks"] != row_dp:
                _absent(f"host_step trace_id={tr!r} batch_info.row_dp_ranks disagrees with row_dp_ranks")
            for rank_d, cnt in Counter(row_dp).items():
                if rank_d >= expected.dp_size or cnt > per_dp_cap:
                    _absent(f"host_step trace_id={tr!r} exceeded DP shard {rank_d} row capacity")
        if row_place is not None:
            if (not isinstance(row_place, list) or len(row_place) != len(tokens)
                    or any(type(r) is not int or not 0 <= r < expected.rows for r in row_place)
                    or len(set(row_place)) != len(row_place)):
                _absent(f"host_step trace_id={tr!r} has invalid row_placement")
            if "row_placement" in bi and bi["row_placement"] != row_place:
                _absent(f"host_step trace_id={tr!r} batch_info.row_placement disagrees with row_placement")
            if row_dp is not None and expected.dp_size > 1:
                for p_row, r_dp in zip(row_place, row_dp, strict=True):
                    if p_row // per_dp_cap != r_dp:
                        _absent(f"host_step trace_id={tr!r} row_placement {p_row} outside DP shard {r_dp}")
        if row_prefix_d is not None and (not isinstance(row_prefix_d, list) or len(row_prefix_d) != len(tokens)):
            _absent(f"host_step trace_id={tr!r} has invalid row_prefix_digests")
        if row_chain_d is not None and (not isinstance(row_chain_d, list) or len(row_chain_d) != len(tokens)):
            _absent(f"host_step trace_id={tr!r} has invalid row_chain_digests")
        out_by_row = dict(zip(logit_rows, outputs, strict=True))
        step_commits = []
        step_seen_rids = set()
        for i, (row_tok, rid) in enumerate(zip(tokens, row_ids, strict=True)):
            replica, pos, tok = row_tok
            out_tok = out_by_row.get(i)
            dp_key = row_dp[i] if row_dp is not None else None
            if rid in req_has_dp and req_has_dp[rid] != (row_dp is not None):
                _absent(f"request {rid!r} mixed attributed and unattributed row_dp_ranks")
            req_has_dp[rid] = row_dp is not None
            prev_rep = req_replica.get(rid)
            if prev_rep is not None and prev_rep != replica:
                _absent(f"request {rid!r} migrated across replicas ({prev_rep} -> {replica})")
            req_replica[rid] = replica
            if row_dp is not None:
                prev_dp = req_dp.get(rid)
                if prev_dp is not None and prev_dp != row_dp[i]:
                    _absent(f"request {rid!r} migrated across DP ranks ({prev_dp} -> {row_dp[i]})")
                req_dp[rid] = row_dp[i]
            if rid not in req_history:
                if pos == 0:
                    req_prefix[rid] = ()
                    req_history[rid] = []
                else:
                    # Legitimate prefix-cache reuse requires a causally completed prior step on the same replica & DP shard.
                    pd = row_prefix_d[i] if row_prefix_d is not None else None
                    commit_entry = committed_by_digest.get((replica, dp_key, pd)) if pd is not None else None
                    if commit_entry is None or len(commit_entry[0]) != pos:
                        _absent(f"request {rid!r} starts at pos={pos} without a matching prior causal prefix")
                    matched_prefix, prod_dones = commit_entry
                    if not any(_event_after(prod_done, h) for prod_done in prod_dones):
                        _absent(f"request {rid!r} reuses prefix at pos={pos} before producer completion")
                    req_prefix[rid] = matched_prefix
                    req_history[rid] = []
            else:
                if rid not in step_seen_rids:
                    prev_done = req_last_done.get(rid)
                    if prev_done is not None and not _event_after(prev_done, h):
                        _absent(f"request {rid!r} continues in trace_id={tr!r} before prior step completion")
                expected_pos = len(req_prefix[rid]) + len(req_history[rid])
                if pos != expected_pos:
                    _absent(f"request {rid!r} position discontinuity: got {pos}, expected {expected_pos}")
            step_seen_rids.add(rid)
            if row_prefix_d is not None:
                so_far = req_prefix[rid] + tuple(t for _, t, _ in req_history[rid])
                if row_prefix_d[i] != _token_prefix_digest(so_far):
                    _absent(f"request {rid!r} causal prefix digest mismatch at pos={pos}")
            req_history[rid].append((pos, tok, out_tok))
            full_now = req_prefix[rid] + tuple(t for _, t, _ in req_history[rid])
            cur_digest = _token_prefix_digest(full_now)
            if row_chain_d is not None and row_chain_d[i] != cur_digest:
                _absent(f"request {rid!r} causal chain digest mismatch at pos={pos}")
            step_commits.append(((replica, dp_key, cur_digest), full_now))
        # Commit prefixes only after the entire host_step completes so intra-step reuse is forbidden.
        for key, full_now in step_commits:
            if key in committed_by_digest:
                committed_by_digest[key][1].append(done)
            else:
                committed_by_digest[key] = (full_now, [done])
        for rid in step_seen_rids:
            req_last_done[rid] = done

    obs_by_id = {
        rid: (
            req_prefix[rid] + tuple(t for _, t, _ in hist),
            tuple((p, t, o) for p, t, o in hist if o is not None),
        )
        for rid, hist in req_history.items()
    }
    if expected.request_ids is not None:
        exp_by_id = dict(zip(expected.request_ids, exp_entries, strict=True))
        if set(obs_by_id) != set(exp_by_id) or any(obs_by_id[k] != v for k, v in exp_by_id.items()):
            _absent("the recorded per-request traces do not match the pinned expected requests")
    elif Counter(obs_by_id.values()) != Counter(exp_entries):
        _absent("the recorded steps are not the ones that serve the requested tokens")


def _absent(message):
    raise HostPolicyViolation("ABSENT_WORKER_TRACE", message)


def _event_after(earlier, later):
    """Whether two recorded events are in causal order. Sequence numbers are per process."""
    if earlier["pid"] == later["pid"] and earlier["seq"] >= later["seq"]:
        return False
    return "ts_ns" not in earlier or "ts_ns" not in later or earlier["ts_ns"] <= later["ts_ns"]


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _check_token_step(host, done, runs, expected, run_cycles):
    """Join one token step to the bundle's launches and to its own recorded inputs and outputs."""
    tr = host["trace_id"]
    if any(type(k) is not int for k in expected.runs):
        _absent("expected.runs keys must be exact ints")
    tokens, logit_rows, outputs = host.get("tokens"), host.get("logit_rows"), (done or {}).get("output_ids")
    if (not isinstance(tokens, list) or not tokens or not isinstance(logit_rows, list) or not isinstance(outputs, list)
            or any(type(v) is not int for v in [*logit_rows, *outputs])
            or len(set(logit_rows)) != len(logit_rows)
            or any(not isinstance(row, list) or len(row) != 3 or any(type(v) is not int for v in row) for row in tokens)
            or any(not 0 <= row < len(tokens) for row in logit_rows)):
        _absent(f"host_step trace_id={tr!r} has no valid token rows and outputs")
    if host.get("input_digest") != HostDeviceLedger.digest_tokens(tokens, logit_rows):
        _absent(f"input digest mismatch for trace_id={tr!r}")
    if len(outputs) != len(logit_rows) or done.get("output_digest") != HostDeviceLedger.digest_outputs(outputs):
        _absent(f"output digest mismatch for trace_id={tr!r}")
    due = Counter()
    active_ranks = Counter(row[0] for row in tokens)
    for rank, count in active_ranks.items():
        if rank not in expected.runs:
            _absent(f"unknown replica {rank} for trace_id={tr!r}")
        for chips, *_ in expected.runs[rank]:
            due[chips] += -(-count // expected.rows)
    if Counter(tuple(run["ranks"]) for run in runs) != due:
        _absent(f"chip coverage mismatch for trace_id={tr!r}: expected {dict(due)}")
    # Verify causal stage ordering per replica when stage chip tuples are unambiguous.
    ordered_runs = sorted(runs, key=lambda e: (e["ts_ns"] if "ts_ns" in e else 0, e["pid"], e["seq"]))
    chips_to_replicas = Counter(chips for rank in active_ranks for chips, *_ in expected.runs[rank])
    for rank in active_ranks:
        stage_chips = [chips for chips, *_ in expected.runs[rank]]
        if len(stage_chips) <= 1 or len(set(stage_chips)) != len(stage_chips):
            continue
        if any(chips_to_replicas[chips] != 1 for chips in stage_chips):
            continue
        stage_index = {chips: idx for idx, chips in enumerate(stage_chips)}
        seen_stage = Counter()
        for run in ordered_runs:
            idx = stage_index.get(tuple(run["ranks"]))
            if idx is None:
                continue
            if idx > 0 and seen_stage[idx] >= seen_stage[idx - 1]:
                _absent(f"device runs out of stage order for trace_id={tr!r}: stage {idx} ran before stage {idx - 1}")
            seen_stage[idx] += 1
    facts = {chips: rest for stages in expected.runs.values() for chips, *rest in stages}
    for run in runs:
        chips = tuple(run["ranks"])
        receives, cycles, minimum = facts[chips]
        lr = run.get("link_receives")
        if type(lr) is not int or lr != receives:
            _absent(f"device run {run['run_id']!r} received {lr!r} vectors, expected {receives}")
        # An uncalibrated bundle records no cycle count. A static program still always takes the same one.
        cycles = run_cycles.setdefault(chips, run["cycles"]) if cycles is None else cycles
        if run["cycles"] != cycles or cycles < minimum:
            _absent(f"device run {run['run_id']!r} took {run['cycles']} cycles, expected {max(cycles, minimum)}")
    consumed = {(position, token) for _, position, token in tokens}
    selected = Counter((*tokens[row][1:], output) for row, output in zip(logit_rows, outputs, strict=True))
    return consumed, selected


def reconcile_ledger(path: str | Path, *, min_host_steps: int = 1, min_device_runs: int = 1,
                     require_pids=None, require_subprocesses: bool = False,
                     expected_source_digest: str | None = None,
                     expected_chips: int | None = None,
                     require_output_digest: bool = False,
                     expected: LedgerExpectation | None = None) -> dict:
    """Join host steps, completions and ISS runs one to one, in causal order, with nothing left over.

    A log alone cannot show that a step is missing at its end or that its facts are the program's own.
    `expected` supplies those facts, and a claim about a served token deployment needs it.
    """
    events = HostDeviceLedger(path).read_events()
    if not events:
        _absent(f"observation ledger is empty or missing: {path}")

    breaches = [e for e in events if e.get("event") == "breach"]
    if breaches:
        first = breaches[0]
        raise HostPolicyViolation(first["code"], first.get("message", "recorded policy breach"), details=first)
    if expected is not None:
        expected_source_digest = expected.source_digest
        require_output_digest = True

    seen_seq_keys = set()
    for e in events:
        if "ts_ns" in e and type(e["ts_ns"]) is not int:
            _absent(f"non-integer ts_ns in ledger event: {e!r}")
        if "seq" in e and "pid" in e and "tid" in e:
            seq_val, pid_val, tid_val = e["seq"], e["pid"], e["tid"]
            if type(seq_val) is not int or type(pid_val) is not int or type(tid_val) is not int:
                _absent(f"non-integer seq/pid/tid in ledger event: {e!r}")
            key = (pid_val, tid_val, seq_val)
            if key in seen_seq_keys:
                _absent(f"duplicate (pid, tid, seq) in ledger: {key}")
            seen_seq_keys.add(key)

    def of(kind):
        rows = [e for e in events if e.get("event") == kind]
        for e in rows:
            if type(e.get("seq")) is not int or type(e.get("pid")) is not int or type(e.get("tid")) is not int:
                _absent(f"{kind} missing seq/pid/tid: {e!r}")
        return rows

    steps = {}
    for h in of("host_step"):
        tr = h.get("trace_id")
        if not isinstance(tr, str) or not tr:
            _absent(f"host_step missing trace_id: {h!r}")
        if tr in steps:
            _absent(f"duplicate host_step trace_id: {tr!r}")
        steps[tr] = h
    completions = {}
    for e in of("host_step_complete"):
        tr = e.get("trace_id")
        if tr not in steps or tr in completions:
            _absent(f"completion without exactly one host_step: trace_id={tr!r}")
        completions[tr] = e
    dispatches = {}
    for e in of("worker_dispatch"):
        if (isinstance(e.get("trace_id"), str) and type(e.get("parent_pid")) is int
                and type(e.get("worker_pid")) is int):
            dispatches.setdefault((e["trace_id"], e["parent_pid"]), {})[e["worker_pid"]] = e

    calibration_runs, exec_device_runs, runs_by_trace, seen_run_ids = [], [], {}, set()
    for e in of("device_run"):
        if e.get("phase") == "calibration":
            calibration_runs.append(e)
            continue
        rid, tr = e.get("run_id"), e.get("trace_id")
        if type(e.get("cycles")) is not int or e["cycles"] <= 0 or e.get("device_class") not in _GENUINE_ISS_CLASSES:
            _absent(f"device_run without positive ISS cycles: {e!r}")
        if not isinstance(rid, str) or not rid:
            _absent(f"device_run missing run_id: {e!r}")
        if rid in seen_run_ids:
            _absent(f"duplicate device run_id: {rid!r}")
        seen_run_ids.add(rid)
        if not isinstance(tr, str) or not tr:
            _absent(f"execution device_run missing trace_id: {e!r}")
        if tr not in steps:
            _absent(f"device run {rid!r} belongs to no host_step: trace_id={tr!r}")
        exec_device_runs.append(e)
        runs_by_trace.setdefault(tr, []).append(e)

    after = _event_after

    output_digests_matched = 0
    any_complete_source_digest = any("source_digest" in c for c in completions.values())
    consumed, selected, run_cycles = set(), Counter(), {}
    for tr, h in steps.items():
        matched = runs_by_trace.get(tr, [])
        if not matched:
            _absent(f"host_step trace_id={tr!r} has no matching ISS device_run")
        h_pid = int(h["pid"])
        done = completions.get(tr)
        if done is not None and (done["pid"], done["tid"]) != (h["pid"], h["tid"]):
            _absent(f"trace_id={tr!r} was started and completed by different workers")
        h_src = h.get("source_digest")
        covered_ranks = set()
        for r in matched:
            r_pid = int(r["pid"])
            dispatch = h if r_pid == h_pid else dispatches.get((tr, h_pid), {}).get(r_pid)
            if dispatch is None:
                _absent(f"device_run pid={r_pid} lacks causal dispatch from host_step pid={h_pid} for trace_id={tr!r}")
            r_src = r.get("source_digest")
            d_src = done.get("source_digest") if done is not None else None
            if expected_source_digest is not None:
                if (h_src != expected_source_digest or r_src != expected_source_digest
                        or (done is not None and ("source_digest" in done or any_complete_source_digest)
                            and d_src != expected_source_digest)):
                    _absent(f"source_digest mismatch for trace_id={tr!r}: "
                            f"host={h_src!r}, device={r_src!r}, complete={d_src!r}, expected={expected_source_digest!r}")
            else:
                if h_src is not None and r_src is not None and h_src != r_src:
                    _absent(f"host/device source_digest disagreement for trace_id={tr!r}: {h_src!r} vs {r_src!r}")
                if h_src is not None and d_src is not None and h_src != d_src:
                    _absent(f"host/complete source_digest disagreement for trace_id={tr!r}: {h_src!r} vs {d_src!r}")
            if not after(h, dispatch) and dispatch is not h or not after(dispatch, r) or done and not after(r, done):
                _absent(f"device run {r['run_id']!r} is outside its step for trace_id={tr!r}")
            ranks = r.get("ranks")
            if (not isinstance(ranks, list) or not ranks or any(type(x) is not int or x < 0 for x in ranks)
                    or len(set(ranks)) != len(ranks) or type(r.get("chips")) is not int or r["chips"] != len(ranks)):
                _absent(f"device run {r['run_id']!r} does not name its chips: {ranks!r}")
            covered_ranks.update(ranks)

        target_chips = expected_chips if expected_chips is not None else h.get("expected_chips")
        if target_chips is not None and (type(target_chips) is not int or len(covered_ranks) != target_chips):
            _absent(f"chip coverage mismatch for trace_id={tr!r}: covered {sorted(covered_ranks)}, "
                    f"expected {target_chips!r}")
        if done is not None and _is_digest(done.get("output_digest")):
            output_digests_matched += 1
        elif require_output_digest:
            _absent(f"host_step trace_id={tr!r} missing output_digest")
        if expected is not None:
            step_consumed, step_selected = _check_token_step(h, done, matched, expected, run_cycles)
            consumed |= step_consumed
            selected += step_selected

    if len(steps) < min_host_steps:
        _absent(f"expected >= {min_host_steps} host steps, observed {len(steps)}")
    if len(exec_device_runs) < min_device_runs:
        _absent(f"expected >= {min_device_runs} ISS execution runs, observed {len(exec_device_runs)}")
    by_pid = {}
    for h in steps.values():
        by_pid.setdefault(int(h["pid"]), []).append(h)
    for pid, group in by_pid.items():
        group.sort(key=lambda e: int(e["seq"]))
        found = [e.get("step") for e in group]
        if any(type(n) is not int for n in found) or found != list(range(len(found))):
            _absent(f"worker pid={pid} host steps are missing or out of causal order")
    if expected is not None:
        ordered_steps = sorted(
            steps.values(),
            key=lambda e: (int(e["ts_ns"]) if "ts_ns" in e else 0, int(e["pid"]), int(e["seq"])),
        )
        row_req_ids_by_tr = {
            h["trace_id"]: _extract_row_req_ids(h, len(h["tokens"])) for h in ordered_steps
        }
        has_any_id = any(v is not None for v in row_req_ids_by_tr.values())
        if has_any_id:
            if any(v is None for v in row_req_ids_by_tr.values()):
                _absent("mixed attributed and unattributed host_step events in ledger")
            _verify_per_request_histories(ordered_steps, completions, row_req_ids_by_tr, expected)
        else:
            if expected.request_ids is not None:
                _absent("explicit request_ids require per-row req_id attribution in ledger")
            if (consumed, selected) != expected.expected_rows():
                _absent("the recorded steps are not the ones that serve the requested tokens")

    device_pids = {int(e["pid"]) for e in exec_device_runs}
    tids = {int(e["tid"]) for e in exec_device_runs} | {int(e["tid"]) for e in steps.values()}
    if require_pids:
        missing = [int(p) for p in require_pids if int(p) not in device_pids]
        if missing:
            _absent(f"required worker PID(s) missing real ISS device trace: {missing}")
    if require_subprocesses:
        current_pid = os.getpid()
        if not any(pid != current_pid for pid in device_pids):
            _absent(f"expected child subprocess ISS device runs outside parent PID {current_pid}")

    return {
        "host_steps": len(steps),
        "device_runs": len(exec_device_runs),
        "calibration_runs": len(calibration_runs),
        "trace_ids_matched": len(steps),
        "output_digests_matched": output_digests_matched,
        "total_cycles": sum(int(e["cycles"]) for e in exec_device_runs),
        "device_pids": sorted(device_pids),
        "tids": sorted(tids),
        "engines": sorted({str(e.get("engine", "")) for e in steps.values() if e.get("engine")}),
    }
