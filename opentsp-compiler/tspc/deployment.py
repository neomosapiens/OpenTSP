"""Admit immutable execution snapshots and issue on a serial, thread-affine owner."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import threading
from threading import Lock
from uuid import uuid4
import weakref

from . import _native_abi, iss, machine
from ._execution import Static, checked_run, prepare, resident_state, zero_call, zeros
from .runtime_authority import AllocationRegistry, FencedDevice
from .contracts import DeploymentConfig, RuntimeCapabilities, decode, digest
from .faults import AdmissionError, DeviceFault, request_fault


@dataclass(frozen=True)
class Admission:
    payload: bytes
    identity: str
    config: DeploymentConfig
    snapshot: str
    reservation: object = None
    chips: tuple[int, ...] = ()
    expected_objects: tuple[str, ...] = ()


class ISSDriver:
    """Every handle owns a private System. No remote, asynchronous or shared writes."""

    def __init__(self, profile, ranks, *, link_latency=None):
        self.profile = profile
        self.ranks = ranks
        self.link_latency = link_latency

    def describe(self):
        target = machine.load(self.profile)
        features = ["static-system", "quiescent-run"]
        if type(self) is ISSDriver and self.link_latency is None:
            features.extend(("private-iss-v1", "persistent-sram"))
        cls = iss.load_binding().System
        if hasattr(cls, "replace_objects"):
            features.append("replace-objects")
        if all(hasattr(cls, k) for k in ("observe_link_receives", "drain_link_receives")):
            features.append("observe-c2c")
        return dict(
            version=2,
            profile=self.profile,
            machine=target.sha256,
            ranks=self.ranks,
            features=features,
            latency=self.link_latency,
            driver="private-iss",
        )

    def create(self):
        options = {} if self.link_latency is None else dict(link_latency=self.link_latency)
        return iss.load_binding().System(machine.load(self.profile).asm_name, self.ranks, **options)


def _validate(record, snapshot):
    if type(record["version"]) is not int or record["version"] != 2:
        raise ValueError("deployment version")
    fields = dict(record["config"])
    for k in ("binding", "owners"):
        fields[k] = tuple(fields[k])
    fields["state"] = tuple(tuple(p) for p in fields["state"])
    config = DeploymentConfig(**fields)
    if (
        digest(record["config"]) != record["plan"]["config"]
        or record["plan"]["source"] != record["source"]
        or record["profile"] != config.profile
        or record["profile"] != snapshot["profile"]
        or record["machine"] != snapshot["machine"]
        or snapshot["machine"] != machine.load(config.profile).sha256
    ):
        raise ValueError("source, plan or target mismatch")
    legacy = record["route"] in ("compatibility", "kernel", "linked")
    nm = record.get("native_manifest")
    native_multi = isinstance(nm, dict) and nm.get("format") in (
        "opentsp.image-sequence.v1",
        "opentsp.stream-sequence.v1",
    )
    if (
        type(snapshot["version"]) is not int
        or snapshot["version"] != 2
        or type(snapshot["ranks"]) is not int
        or config.ranks != snapshot["ranks"]
        or (not legacy and not native_multi and len(record["objects"]) != config.ranks)
        or (native_multi and (config.ranks != 1 or record["route"] != "static" or not record["objects"]))
        or sorted(record["binding"]) != list(range(config.ranks))
        or any(type(c) is not int for c in record["binding"])
        or (config.binding and tuple(record["binding"]) != config.binding)
    ):
        raise ValueError("driver or binding mismatch")
    expected = ["static-system", "quiescent-run"] + (["observe-c2c"] if config.ranks > 1 else [])
    if config.state and config.policy == "device-resident":
        if "native_manifest" not in record and (
            record["route"] != "reference"
            or len(config.state) != 1
            or record["layout"].get("resident") != config.state[0][0]
            or record["inputs"][record["layout"]["state_quad"]]["name"] != config.state[0][0]
            or record["outputs"][-1]["name"] != config.state[0][1]
        ):
            raise ValueError("resident placement")
        expected.append("persistent-sram")
    if "launches" in record or native_multi:
        if record["route"] != "static" or config.ranks != 1:
            raise ValueError("invalid launch class")
        expected.append("replace-objects")
    if legacy:
        if record["route"] == "kernel" and (
            config.ranks != 1 or record["plan"]["kind"] != "tensor"
        ):
            raise ValueError("kernel constraints")
        if (
            (record["route"] == "compatibility" and config.policy != "host-transfer")
            or config.state
            or config.owners
            or config.binding
            or (config.stages != 1 and record["route"] != "linked")
        ):
            raise ValueError("compatibility constraints")
        expected = ["private-iss-v1", "quiescent-run"]
        if record["route"] == "linked":
            expected.append("observe-c2c")
    features = snapshot["features"]
    if (
        record["requires"] != expected
        or type(features) is not list
        or any(type(f) is not str or not f for f in features)
        or len(set(features)) != len(features)
        or not set(expected) <= set(features)
    ):
        raise ValueError("missing or invalid driver capabilities")
    if snapshot["latency"] is not None:
        t = snapshot["latency"]
        bounds = machine.load(config.profile).c2c
        if type(t) is not int or not bounds["link_latency_min"] <= t <= bounds["link_latency_max"]:
            raise ValueError("link latency")
    if (
        record["route"] not in ("reference", "static", "compatibility", "kernel", "linked")
        or config.route not in ("auto", record["route"])
        or type(record["cycles"]) is not int
        or record["cycles"] <= 0
        or digest(record["envelope"])
        != digest(dict(max_inflight=1, group="synchronous", issue="serial"))
    ):
        raise ValueError("execution class")
    from ._deployment_contract import validate_payload

    validate_payload(record, config, machine.load(config.profile))
    return config


def admit(
    path,
    *,
    expected_identity,
    driver,
    expected_source=None,
    expected_plan=None,
    expected_machine=None,
    expected_objects=None,
    registry: AllocationRegistry | None = None,
    chips=None,
):
    """Preflight without constructing a device. Retain the checked bytes, never reread the path.

    `chips` names the physical chips behind the driver's chips 0, 1, ... for the registry. They default to
    the same numbers.
    """
    reservation = None
    try:
        payload = Path(path).read_bytes()
        if sha256(payload).hexdigest() != expected_identity:
            raise ValueError("unexpected execution identity")
        record = decode(payload)
        snapshot = driver.describe()
        config = _validate(record, snapshot)
        if expected_source is not None and record["source"] != expected_source:
            raise ValueError("unexpected deployment source digest")
        if expected_plan is not None and digest(record["plan"]) != expected_plan:
            raise ValueError("unexpected deployment plan digest")
        if expected_machine is not None and record["machine"] != expected_machine:
            raise ValueError("unexpected deployment machine digest")
        obj_digests = tuple(record.get("object_digests", ()))
        if expected_objects is not None:
            if not obj_digests or tuple(expected_objects) != obj_digests:
                raise ValueError("unexpected deployment object digests")
        local = tuple(record.get("binding") or range(config.ranks))
        if chips is None:
            chips = local
        else:
            placed = tuple(chips)
            if registry is None:
                raise ValueError("naming physical chips requires a registry")
            if len(placed) != config.ranks:
                raise ValueError(f"deployment needs {config.ranks} chips, got {len(placed)}")
            chips = tuple(placed[chip] for chip in local)
        if registry is not None:
            reservation = registry.reserve(config.profile, chips)
        return Admission(
            payload,
            expected_identity,
            config,
            digest(snapshot),
            reservation=reservation,
            chips=chips,
            expected_objects=obj_digests,
        )
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError, DeviceFault) as exc:
        if reservation is not None:
            reservation.release(force=True)
        raise AdmissionError(str(exc)) from exc


class _LoadedState:
    __slots__ = (
        "lock",
        "cond",
        "worker",
        "status",
        "fenced",
        "engine",
        "reservation",
        "claimed_chips",
        "drained",
        "inflight_future",
        "device_created",
        "close_failed",
        "work_uncertain",
    )

    def __init__(self, reservation, claimed_chips=None):
        self.lock = Lock()
        self.cond = threading.Condition(self.lock)
        self.worker = iss._AffineExecutor()
        self.status = "loading"
        self.fenced = None
        self.engine = None
        self.reservation = reservation
        self.claimed_chips = claimed_chips
        self.drained = False
        self.inflight_future = None
        self.device_created = False
        self.close_failed = False
        self.work_uncertain = False


def _release_state(state: _LoadedState) -> None:
    engine, state.engine = state.engine, None
    fenced, state.fenced = state.fenced, None
    if fenced is not None and (fenced.busy or fenced.quarantined) and not state.drained:
        state.work_uncertain = True
    first_err = None
    try:
        if engine is not None and hasattr(engine, "close"):
            engine.close()
    except BaseException as exc:
        state.close_failed = True
        iss._clear_exception_frames(exc)
        first_err = exc
    finally:
        try:
            if fenced is not None:
                fenced.close()
        except BaseException as exc:
            state.close_failed = True
            iss._clear_exception_frames(exc)
            if first_err is None:
                first_err = exc
        finally:
            # Drop the last private ISS references on the owning worker thread.
            engine = None
            fenced = None
    if first_err is not None:
        raise first_err


def _finalize_loaded(state: _LoadedState) -> None:
    owns_worker = state.worker.owns_current_thread()
    with state.lock:
        if state.status == "closed":
            return
        if state.status == "closing":
            if not owns_worker:
                while state.status == "closing":
                    state.cond.wait()
            return
        prev_status = state.status
        if prev_status == "in-flight" and not state.drained:
            state.work_uncertain = True
        state.status = "closing"
        if state.fenced is not None:
            state.fenced.request_fence()
        fut = state.inflight_future
        state.cond.notify_all()

    if fut is not None and not owns_worker:
        try:
            fut.result()
        except BaseException:
            with state.lock:
                if not state.drained:
                    state.work_uncertain = True

    with state.lock:
        if not owns_worker:
            while state.inflight_future is not None:
                state.cond.wait()

    close_err = None
    try:
        if owns_worker:
            _release_state(state)
        else:
            state.worker.submit(_release_state, state).result()
    except BaseException as exc:
        close_err = exc
        with state.lock:
            state.close_failed = True
    finally:
        state.worker.shutdown(wait=True)
        with state.lock:
            res = state.reservation
            state.reservation = None
            if res is not None:
                has_active = False
                with res.registry._lock:
                    has_active = bool(res.active_invocations)
                    res_status = res.status
                should_quarantine = (
                    state.close_failed
                    or state.work_uncertain
                    or has_active
                    or (res_status == "fenced" and not state.drained)
                )
                if should_quarantine:
                    try:
                        if res_status != "fenced":
                            res.transition("fenced")
                    except Exception:
                        with res.registry._lock:
                            for chip in res.chips:
                                res.registry._quarantined.add((res.profile, chip))
                elif state.claimed_chips is not None:
                    res.unclaim(state.claimed_chips)
                else:
                    res.release(force=True)
            state.status = "closed"
            state.cond.notify_all()
    if close_err is not None:
        raise close_err


class Loaded:
    def __init__(self, admission, driver, *, _owner=None, _term=1, _load_hook=None, _registry=None):
        if bool(admission.config.state) != (_owner is not None):
            raise AdmissionError("checkpoint deployments require Session")
        self._owner = _owner
        self._term = _term
        self._load_hook = _load_hook
        self._driver = driver
        self._admission = admission
        self._loaded_ranks = set()
        reservation = admission.reservation
        reserved_here = None
        if reservation is None and _registry is not None:
            chips = admission.chips or tuple(range(admission.config.ranks))
            reservation = _registry.reserve(admission.config.profile, chips)
            reserved_here = reservation
        claimed_chips = None
        if reservation is not None:
            # A closed or already loaded admission fails here, before this handle can
            # fence or release chips that now belong to another one.
            try:
                claimed_chips = reservation.claim()
            except (DeviceFault, ValueError) as exc:
                if reserved_here is not None and reserved_here.status == "admitted":
                    reserved_here.release(force=True)
                raise AdmissionError(f"admission cannot be loaded: {exc}") from exc
        try:
            self._state = _LoadedState(reservation, claimed_chips)
        except BaseException:
            # Roll back pre-worker claim so thread-start failure never strands "provisioning".
            if reservation is not None:
                try:
                    reservation.unclaim(claimed_chips or reservation.chips)
                except Exception:
                    pass
            raise
        self._finalizer = weakref.finalize(self, _finalize_loaded, self._state)
        try:
            self._state.worker.submit(self._load).result()
        except BaseException:
            if self._state.device_created:
                if reservation is not None:
                    try:
                        reservation.transition("fenced")
                    except Exception:
                        pass
                with self._state.lock:
                    self._state.status = "fenced"
                    self._state.work_uncertain = True
            self.close()
            raise

    @property
    def _lock(self):
        return self._state.lock

    @property
    def _cond(self):
        return self._state.cond

    @property
    def _worker(self):
        return self._state.worker

    @property
    def _status(self):
        return self._state.status

    @_status.setter
    def _status(self, value):
        self._state.status = value

    @property
    def _fenced(self):
        return self._state.fenced

    @_fenced.setter
    def _fenced(self, value):
        self._state.fenced = value

    @property
    def _engine(self):
        return self._state.engine

    @_engine.setter
    def _engine(self, value):
        self._state.engine = value

    @property
    def _reservation(self):
        return self._state.reservation

    @property
    def _inflight_future(self):
        return self._state.inflight_future

    @_inflight_future.setter
    def _inflight_future(self, value):
        self._state.inflight_future = value

    @property
    def status(self):
        with self._lock:
            return self._status

    def _live(self):
        if self._admission.snapshot != digest(self._driver.describe()):
            raise AdmissionError("driver capability lease changed")

    def _arm(self, term):
        with self._lock:
            self._term = term
            if self._fenced is not None:
                def arm_and_rebind():
                    self._fenced.arm(term)
                    if self._engine is not None and hasattr(self._engine, "rebind_device"):
                        self._engine.rebind_device(self._fenced.device_view(term))

                self._worker.submit(arm_and_rebind).result()

    def _revoke_writer(self):
        with self._lock:
            if self._fenced is not None:
                self._worker.submit(self._fenced.revoke).result()

    @iss.calibration()
    def _load(self):
        a = self._admission
        self._live()
        record = decode(a.payload)
        if digest(record) != a.identity or _validate(record, self._driver.describe()) != a.config:
            raise AdmissionError("admission mismatch")
        self._defaults = _native_abi.decode_defaults(record)
        if record["route"] in ("compatibility", "kernel", "linked"):
            from ._compatibility import Compatibility

            if type(self._driver) is not ISSDriver:
                raise AdmissionError("legacy private ISS required")
            self._engine = Compatibility(record, a.config)
            self._loaded_ranks = set(range(a.config.ranks))
            checked_run(self._engine, prepare(record["inputs"], zeros(record)))
        else:
            self._state.device_created = True
            raw_dev = self._driver.create()
            try:
                self._state.fenced = FencedDevice(raw_dev, chips=a.config.ranks, generation=a.identity)
            except BaseException:
                close = getattr(raw_dev, "close", None)
                if close is not None:
                    try:
                        close()
                    except Exception:
                        pass
                raise
            finally:
                raw_dev = None
            self._fenced.arm(self._term)

            def on_chip_load(tag):
                if tag.startswith("load_chip"):
                    self._loaded_ranks.add(int(tag[len("load_chip") :]))
                if self._load_hook is not None:
                    self._load_hook(tag)

            try:
                self._engine = Static(record, self._fenced.device_view(self._term), load_hook=on_chip_load)
                if not hasattr(self._engine, "images"):
                    self._loaded_ranks = set(range(a.config.ranks))
                if hasattr(self._engine, "images") and len(self._loaded_ranks) != a.config.ranks:
                    raise AdmissionError("partial rank load")
                checked_run(
                    self._engine,
                    zero_call(self._engine),
                    check_status=False,
                )
            except BaseException as exc:
                self._release()
                if isinstance(exc, AdmissionError):
                    raise AdmissionError(exc.message) from None
                if isinstance(exc, DeviceFault):
                    raise DeviceFault(
                        exc.code,
                        exc.message,
                        scope=exc.scope,
                        recoverable=exc.recoverable,
                        pre_side_effect=exc.pre_side_effect,
                        failing_chips=exc.failing_chips,
                    ) from None
                raise DeviceFault(
                    "CHIP_EXECUTION_ERROR",
                    str(exc),
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                ) from None
        self._caps = RuntimeCapabilities(
            a.identity,
            uuid4().hex,
            self._fenced.generation if self._fenced is not None else uuid4().hex,
            a.config.profile,
            tuple(record["binding"]),
            a.config.policy,
            tuple(record["requires"]),
        )
        if self._reservation is not None and self._reservation.status == "provisioning":
            self._reservation.transition("ready")
        self._status = "ready"

    @property
    def capabilities(self):
        with self._lock:
            if self._status != "ready":
                raise AdmissionError(self._status)
            return self._caps

    def _execute(self, args, step_hook=None, max_cycles=None):
        self._live()
        return checked_run(self._engine, args, step_hook=step_hook, max_cycles=max_cycles)

    def _initialize(self, values, owner, _hook=None):
        with self._lock:
            if owner is None or owner is not self._owner or self._status != "ready":
                raise AdmissionError("wrong state owner or fenced")
            try:
                self._live()
                self._worker.submit(lambda: self._engine.initialize(values, load_hook=_hook)).result()
            except BaseException:
                self._status = "fenced"
                if self._reservation is not None:
                    try:
                        self._reservation.transition("fenced")
                    except Exception:
                        pass
                raise

    def invoke(self, feeds):
        return self._invoke(feeds, None)

    def _invoke(self, feeds, owner, *, _hook=None, _max_cycles=None):
        if owner is not self._owner:
            raise AdmissionError("wrong state owner")
        with self._lock:
            while self._status == "in-flight":
                self._cond.wait()
            if self._status != "ready":
                raise AdmissionError(self._status)
            hidden = {src for src, _ in resident_state(self._engine.record)}
            if self._defaults and isinstance(feeds, dict):
                public_defaults = {k: v for k, v in self._defaults.items() if k not in hidden}
                if public_defaults:
                    feeds = {**public_defaults, **feeds}
            aliases = {
                **(self._engine.record.get("input_aliases") or {}),
                **(self._engine.record.get("state_aliases") or {}),
            } or None
            args = prepare(
                [v for v in self._engine.record["inputs"] if v["name"] not in hidden],
                feeds,
                vector_abi=self._engine.record.get("vector_abi"),
                hidden=hidden,
                input_aliases=aliases,
            )
            inv_id = uuid4().hex
            if self._reservation is not None:
                self._reservation.begin_invocation(inv_id)
            self._status = "in-flight"
            try:
                fut = self._worker.submit(self._execute, args, _hook, _max_cycles)
            except BaseException:
                # Early submission failure before any worker execution: roll back cleanly.
                if self._reservation is not None:
                    self._reservation.end_invocation(inv_id)
                self._status = "ready"
                self._cond.notify_all()
                raise
            self._inflight_future = fut

        err = None
        res = None
        try:
            res = fut.result()
        except BaseException as exc:
            err = exc

        with self._lock:
            try:
                self._inflight_future = None
                if self._reservation is not None:
                    with self._reservation.registry._lock:
                        self._reservation.active_invocations.discard(inv_id)
                fenced_in_flight = self._status != "in-flight"
                if request_fault(err) and not fenced_in_flight:
                    self._status = "ready"
                    if self._reservation is not None:
                        self._reservation.end_invocation(inv_id)
                    raise err
                if err is not None or fenced_in_flight:
                    if self._status not in ("closed", "closing"):
                        self._status = "fenced"
                    if not self._state.drained:
                        self._state.work_uncertain = True
                    if self._reservation is not None:
                        try:
                            self._reservation.transition("fenced")
                        except Exception:
                            pass
                    if err is not None:
                        raise err
                    raise DeviceFault(
                        "STALE_WRITER",
                        "invocation fenced in flight",
                        scope="replica",
                        recoverable=False,
                        pre_side_effect=False,
                    )
                self._status = "ready"
                if self._reservation is not None:
                    self._reservation.end_invocation(inv_id)
                return res
            finally:
                self._cond.notify_all()

    def _request_fence(self):
        with self._lock:
            if self._fenced is not None:
                self._fenced.request_fence()
            fut = self._inflight_future
            if self._status == "in-flight":
                self._status = "draining"
            self._cond.notify_all()
        if fut is not None:
            try:
                fut.result()
            except BaseException:
                pass

    def drain(self, *, max_cycles: int = 50_000_000):
        """Revoke active writes and drain any previously issued work on the owning thread."""
        self._request_fence()
        with self._lock:
            if self._status == "closed":
                if not self._state.drained and (self._state.close_failed or self._state.work_uncertain):
                    raise DeviceFault(
                        "QUARANTINED_DEVICE",
                        "device closed while quarantined or undrained",
                        scope="replica",
                        recoverable=False,
                        pre_side_effect=False,
                    )
                self._cond.notify_all()
                return {"reason": "closed", "drained": True}
            if self._status == "closing":
                raise DeviceFault(
                    "UNDRAINED_DEVICE",
                    "device is closing concurrently",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                )
            if self._status == "ready" and self._reservation is not None:
                self._reservation.transition("draining")
            self._status = "draining"
            res = {"reason": "done", "drained": True}
            if self._fenced is not None:
                try:
                    res = self._worker.submit(self._fenced.drain, max_cycles).result()
                except BaseException:
                    self._status = "fenced"
                    self._state.work_uncertain = True
                    if self._reservation is not None:
                        try:
                            self._reservation.transition("fenced")
                        except Exception:
                            pass
                    self._cond.notify_all()
                    raise
            if self._reservation is not None:
                r = self._reservation
                with r.registry._lock:
                    owns_all = all(r.registry._active.get((r.profile, c)) is r for c in r.chips)
                    if not owns_all:
                        self._status = "fenced"
                        self._state.work_uncertain = True
                        self._cond.notify_all()
                        raise DeviceFault(
                            "STALE_WRITER",
                            f"allocation {r.allocation_id} no longer owns its chips",
                            scope="cluster",
                            recoverable=False,
                            pre_side_effect=False,
                            failing_chips=r.chips,
                        )
                    if r.status in ("draining", "fenced") and not r.active_invocations:
                        r.registry._quarantined.difference_update((r.profile, c) for c in r.chips)
            self._status = "fenced"
            self._state.drained = True
            self._cond.notify_all()
            return res

    def _release(self):
        _release_state(self._state)

    def close(self):
        try:
            _finalize_loaded(self._state)
        finally:
            self._finalizer.detach()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _open(deployment, driver, owner, *, term=1, load_hook=None, registry=None, chips=None):
    """Admit and load. Drivers for shared hardware carry the `registry` that owns its chips."""
    if not all(hasattr(deployment, key) for key in ("path", "identity", "source", "plan")):
        raise TypeError(
            "expected the CompiledDeployment that a compile function returned, not "
            f"{type(deployment).__name__}: a bundle path alone does not say which program it must hold"
        )
    if registry is None:
        registry = getattr(driver, "registry", None)
    if driver is None:
        payload = deployment.path.read_bytes()
        if sha256(payload).hexdigest() != deployment.identity:
            raise AdmissionError("unexpected execution identity")
        record = decode(payload)
        driver = ISSDriver(record["profile"], record["config"]["ranks"])
    admission = admit(
        deployment.path,
        expected_identity=deployment.identity,
        expected_source=deployment.source,
        expected_plan=deployment.plan,
        driver=driver,
        registry=registry,
        chips=chips,
    )
    transferred = False
    try:
        record = decode(admission.payload)
        if (
            deployment.source != record["source"]
            or deployment.plan != digest(record["plan"])
            or deployment.route != record["route"]
            or deployment.cycles != record["cycles"]
        ):
            raise AdmissionError("deployment descriptor disagrees with the artifact")
        handle = Loaded(admission, driver, _owner=owner, _term=term, _load_hook=load_hook, _registry=registry)
        transferred = True
        return handle
    finally:
        if (
            not transferred
            and admission.reservation is not None
            and admission.reservation.status == "admitted"
        ):
            admission.reservation.release(force=True)


def _reopen(admission, driver, owner, *, term):
    """Load a closed handle's checked bytes again, under a new reservation of the same chips."""
    old = admission.reservation
    new_res = None
    if old is not None:
        try:
            new_res = old.registry.reserve(old.profile, old.chips)
            admission = replace(admission, reservation=new_res)
        except ValueError as exc:
            raise AdmissionError(str(exc)) from exc
    transferred = False
    try:
        handle = Loaded(admission, driver, _owner=owner, _term=term)
        transferred = True
        return handle
    finally:
        if not transferred and new_res is not None and new_res.status == "admitted":
            new_res.release(force=True)


def load(deployment, *, driver=None, registry=None, chips=None):
    """Load a stateless deployment.

    With a registry its chips are exclusively reserved until the handle closes. `chips` names
    them when the driver's system is one partition of a larger one. Without a registry, and
    without one on the driver, each handle runs on a private simulated system.
    """
    return _open(deployment, driver, None, registry=registry, chips=chips)
