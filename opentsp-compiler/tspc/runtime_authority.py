"""Runtime authority: exclusive allocations, fenced device issuing, and page leases."""

from dataclasses import dataclass, field
from threading import Lock, RLock
import traceback
from uuid import uuid4

from .driver import validate_cycle_limit, validate_device
from .faults import DeviceFault


ALLOWED_ALLOCATION_TRANSITIONS = {
    "admitted": frozenset({"provisioning", "closed", "fenced"}),
    "provisioning": frozenset({"ready", "fenced", "closed"}),
    "ready": frozenset({"in-flight", "draining", "fenced", "closed"}),
    "in-flight": frozenset({"ready", "draining", "fenced", "closed"}),
    "draining": frozenset({"closed", "fenced"}),
    "fenced": frozenset({"closed"}),
    "closed": frozenset(),
}


def _valid_writer_term(term) -> bool:
    return type(term) is int and term > 0


class _BoundDeviceSystem:
    """Adapter exposing a `FencedDevice` behind the synchronous `DeviceSystem` protocol."""

    def __init__(self, fenced: "FencedDevice", term: int):
        self._fenced = fenced
        self._term = term

    @property
    def term(self) -> int:
        return self._term

    def load_object(self, chip: int, elf: bytes) -> None:
        self._fenced.load_object(self._term, chip, elf)

    def write_words(self, chip: int, slice: int, address: int, data: bytes) -> None:
        self._fenced.write_words(self._term, chip, slice, address, data)

    def read_words(self, chip: int, slice: int, address: int, count: int) -> bytes:
        return self._fenced.read_words(chip, slice, address, count)

    def restart(self) -> None:
        self._fenced.restart(self._term)

    def run(self, *, max_cycles: int = 50_000_000):
        return self._fenced.run(self._term, max_cycles=max_cycles)

    def cycles(self, chip: int) -> int:
        return self._fenced.cycles(chip)

    def observe_link_receives(self) -> None:
        self._fenced.observe_link_receives(term=self._term)

    def drain_link_receives(self, chip: int):
        return self._fenced.drain_link_receives(chip, term=self._term)

    def replace_objects(self, objects) -> None:
        self._fenced.replace_objects(self._term, objects)

    def drain(self, max_cycles: int = 50_000_000):
        return self._fenced.drain(max_cycles=max_cycles, term=self._term)

    def close(self) -> None:
        self._fenced.close(term=self._term)


class FencedDevice:
    """Final issuing-boundary gate enforcing writer terms, quiescence, and physical drain."""

    def __init__(self, device, *, chips: int = 1, generation: str | None = None):
        validate_device(device)
        if type(chips) is not int or chips < 1:
            raise ValueError("chips must be a positive integer")
        self._sys = device
        self.chips = chips
        self.generation = generation or uuid4().hex
        self._lock = Lock()
        # Orders term changes against a cancel, which cannot wait for `_lock` behind a run.
        self._term_lock = Lock()
        self._armed_term: int | None = None
        self._max_term: int = 0
        self._cancel_requested: bool = False
        self._busy = False
        self._quarantined = False
        self._closed = False
        self.runs_issued = 0
        self.issued_commands: list[tuple] = []

    @property
    def armed_term(self) -> int | None:
        with self._term_lock:
            return None if self._cancel_requested else self._armed_term

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    @property
    def quarantined(self) -> bool:
        with self._lock:
            return self._quarantined

    def request_fence(self) -> None:
        """Immediately invalidate active writer views without waiting behind an in-flight run."""
        with self._term_lock:
            self._cancel_requested = True
            self._armed_term = None

    def _require_latest(self, term) -> None:
        """A bound view may wind down its own term, even after revocation, but never a successor's."""
        if term is not None and term != self._max_term:
            raise DeviceFault(
                "STALE_WRITER",
                f"writer term {term!r} was superseded by term {self._max_term}",
                scope="replica",
                recoverable=False,
                pre_side_effect=True,
            )

    def device_view(self, term: int | None = None) -> _BoundDeviceSystem:
        with self._lock:
            pinned = self._armed_term if term is None else term
            self._require_writer(pinned)
            return _BoundDeviceSystem(self, pinned)

    def _require_writer(self, term, *, pre_side_effect: bool = True) -> None:
        if (
            self._cancel_requested
            or not _valid_writer_term(term)
            or self._armed_term is None
            or term != self._armed_term
        ):
            raise DeviceFault(
                "STALE_WRITER",
                f"stale or invalid writer term {term!r} (armed={self._armed_term!r})",
                scope="replica",
                recoverable=False,
                pre_side_effect=pre_side_effect,
            )
        if self._closed:
            raise DeviceFault(
                "STALE_WRITER",
                "device allocation is closed",
                scope="replica",
                recoverable=False,
                pre_side_effect=pre_side_effect,
            )
        if self._quarantined:
            raise DeviceFault(
                "QUARANTINED_DEVICE",
                "device allocation is quarantined until physical drain completes",
                scope="replica",
                recoverable=False,
                pre_side_effect=False,
            )

    def check_writer(self, term) -> None:
        with self._lock:
            self._require_writer(term)

    def arm(self, term: int) -> None:
        with self._lock:
            if not _valid_writer_term(term) or term <= self._max_term:
                raise DeviceFault(
                    "STALE_WRITER",
                    f"writer term must strictly advance beyond {self._max_term}, got {term!r}",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=True,
                )
            if self._quarantined or self._busy:
                raise DeviceFault(
                    "UNDRAINED_DEVICE",
                    "cannot arm undrained or quarantined device",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                )
            if self._closed:
                raise DeviceFault(
                    "STALE_WRITER",
                    "cannot arm closed device",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=True,
                )
            with self._term_lock:
                self._cancel_requested = False
                self._max_term = term
                self._armed_term = term

    def revoke(self) -> None:
        with self._lock:
            if self._busy:
                raise DeviceFault(
                    "UNDRAINED_DEVICE",
                    "cannot revoke busy device before physical drain completes",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                )
            with self._term_lock:
                self._cancel_requested = True
                self._armed_term = None

    def load_object(self, term: int, chip: int, elf: bytes) -> None:
        with self._lock:
            self._require_writer(term)
            self.issued_commands.append(("load_object", term, chip))
            self._sys.load_object(chip, elf)

    def replace_objects(self, term: int, objects) -> None:
        with self._lock:
            self._require_writer(term)
            if self._busy:
                raise DeviceFault(
                    "UNDRAINED_DEVICE",
                    "cannot replace objects while device is busy",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                )
            self.issued_commands.append(("replace_objects", term, len(objects)))
            self._sys.replace_objects(objects)

    def write_words(self, term: int, chip: int, slice: int, address: int, data: bytes) -> None:
        with self._lock:
            self._require_writer(term)
            self.issued_commands.append(("write_words", term, chip, slice, address))
            self._sys.write_words(chip, slice, address, data)

    def read_words(self, chip: int, slice: int, address: int, count: int) -> bytes:
        with self._lock:
            if self._closed:
                raise DeviceFault(
                    "CHIP_EXECUTION_ERROR",
                    "cannot read from closed device",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=True,
                )
            return self._sys.read_words(chip, slice, address, count)

    def restart(self, term: int) -> None:
        with self._lock:
            self._require_writer(term)
            if self._busy:
                raise DeviceFault(
                    "UNDRAINED_DEVICE",
                    "cannot restart undrained device",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                )
            self.issued_commands.append(("restart", term))
            self._sys.restart()

    def run(self, term: int, *, max_cycles: int = 50_000_000):
        validate_cycle_limit(max_cycles)
        with self._lock:
            self._require_writer(term)
            if self._busy:
                raise DeviceFault(
                    "UNDRAINED_DEVICE",
                    "concurrent device run rejected",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                )
            self._busy = True
            self.runs_issued += 1
            self.issued_commands.append(("run", term, max_cycles))
            try:
                result = self._sys.run(max_cycles=max_cycles)
            except BaseException:
                self._quarantined = True
                raise
            if isinstance(result, dict) and result.get("reason") == "done":
                self._busy = False
            else:
                self._quarantined = True
            return result

    def drain(self, max_cycles: int = 50_000_000, *, term: int | None = None):
        """Revoke future writes and complete any previously submitted device work.

        `term` limits the call to that writer's own work. The allocation owner passes none.
        """
        validate_cycle_limit(max_cycles)
        with self._term_lock:
            self._require_latest(term)
            self._cancel_requested = True
            self._armed_term = None
        with self._lock:
            self._require_latest(term)
            with self._term_lock:
                self._cancel_requested = True
                self._armed_term = None
            if self._closed:
                if self._busy or self._quarantined:
                    raise DeviceFault(
                        "QUARANTINED_DEVICE",
                        "device was closed while busy or quarantined without physical drain",
                        scope="replica",
                        recoverable=False,
                        pre_side_effect=False,
                    )
                with self._term_lock:
                    self._cancel_requested = False
                return {"reason": "closed", "drained": True}
            if not self._busy:
                self._quarantined = False
                with self._term_lock:
                    self._cancel_requested = False
                return {"reason": "done", "drained": True}
            self.issued_commands.append(("drain", max_cycles))
            try:
                result = self._sys.run(max_cycles=max_cycles)
            except BaseException:
                self._quarantined = True
                raise
            if not isinstance(result, dict) or result.get("reason") != "done":
                self._quarantined = True
                raise DeviceFault(
                    "UNDRAINED_DEVICE",
                    f"device failed to drain cleanly: {result}",
                    scope="replica",
                    recoverable=False,
                    pre_side_effect=False,
                )
            self._busy = False
            self._quarantined = False
            with self._term_lock:
                self._cancel_requested = False
            return result

    def cycles(self, chip: int) -> int:
        return self._sys.cycles(chip)

    def observe_link_receives(self, *, term: int | None = None) -> None:
        self._require_latest(term)
        self._sys.observe_link_receives()

    def drain_link_receives(self, chip: int, *, term: int | None = None):
        self._require_latest(term)
        return self._sys.drain_link_receives(chip)

    def close(self, *, term: int | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            self._require_latest(term)
            with self._term_lock:
                self._armed_term = None
                self._cancel_requested = True
            if self._busy:
                # Closing an undrained device does not physically drain it.
                self._quarantined = True
            self._closed = True
            sys_obj, self._sys = self._sys, None
            close = getattr(sys_obj, "close", None)
            if close is not None:
                try:
                    close()
                except BaseException as exc:
                    self._quarantined = True
                    # Clear unwound frame locals on this thread so an unsendable
                    # device handle cannot escape in the exception traceback.
                    seen: set[int] = set()
                    stack: list[BaseException] = [exc]
                    while stack:
                        cur = stack.pop()
                        if id(cur) in seen:
                            continue
                        seen.add(id(cur))
                        if cur.__traceback__ is not None:
                            traceback.clear_frames(cur.__traceback__)
                        if cur.__cause__ is not None:
                            stack.append(cur.__cause__)
                        if cur.__context__ is not None:
                            stack.append(cur.__context__)
                        if isinstance(cur, BaseExceptionGroup):
                            stack.extend(cur.exceptions)
                    raise
                finally:
                    sys_obj = None
                    close = None


@dataclass
class Reservation:
    registry: "AllocationRegistry"
    profile: str
    chips: tuple[int, ...]
    generation: str
    allocation_id: str = field(default_factory=lambda: uuid4().hex)
    status: str = "admitted"
    active_invocations: set[str] = field(default_factory=set)
    claimed: set[int] = field(default_factory=set)

    def _require_owned(self, statuses) -> None:
        active = self.registry._active
        if self.status not in statuses or any(active.get((self.profile, c)) is not self for c in self.chips):
            raise DeviceFault(
                "STALE_WRITER",
                f"allocation {self.allocation_id} no longer owns its chips (status {self.status!r})",
                scope="cluster",
                recoverable=False,
                pre_side_effect=True,
                failing_chips=self.chips,
            )

    def claim(self, chips=None) -> tuple[int, ...]:
        """Take chips for one loaded program. A chip backs at most one, and only while reserved."""
        with self.registry._lock:
            self._require_owned(("admitted", "provisioning", "ready", "in-flight"))
            wanted = tuple(self.chips if chips is None else dict.fromkeys(chips))
            if not wanted or not set(wanted) <= set(self.chips):
                raise ValueError(f"chips {wanted} are outside the reservation")
            taken = self.claimed & set(wanted)
            if taken:
                raise ValueError(f"chips {sorted(taken)} already back a loaded program")
            if self.status == "admitted":
                self.transition("provisioning")
            self.claimed.update(wanted)
            return wanted

    def unclaim(self, chips) -> None:
        """Return the chips of a closed program. The last one ends the reservation."""
        with self.registry._lock:
            self.claimed.difference_update(chips)
            if not self.claimed and self.status != "fenced":
                self.release(force=True)

    def begin_invocation(self, invocation: str) -> None:
        with self.registry._lock:
            self._require_owned(("ready", "in-flight"))
            if self.status == "ready":
                self.transition("in-flight")
            self.active_invocations.add(invocation)

    def end_invocation(self, invocation: str) -> None:
        with self.registry._lock:
            self.active_invocations.discard(invocation)
            if self.status == "in-flight" and not self.active_invocations:
                self.transition("ready")

    def transition(self, new_status: str) -> None:
        with self.registry._lock:
            allowed = ALLOWED_ALLOCATION_TRANSITIONS.get(self.status, frozenset())
            if new_status not in allowed:
                raise ValueError(f"illegal lifecycle transition {self.status!r} -> {new_status!r}")
            self.status = new_status
            if new_status == "fenced":
                for chip in self.chips:
                    self.registry._quarantined.add((self.profile, chip))

    def release(self, *, force: bool = False) -> None:
        self.registry.release(
            self.profile,
            self.chips,
            force=force,
            allocation_id=self.allocation_id,
            generation=self.generation,
        )


class AllocationRegistry:
    """Thread-safe exclusive physical chip reservation & lifecycle state tracker."""

    def __init__(self):
        self._lock = RLock()
        self._active: dict[tuple[str, int], Reservation] = {}
        self._quarantined: set[tuple[str, int]] = set()

    def status(self, profile: str, chip: int) -> str | None:
        with self._lock:
            key = (profile, chip)
            res = self._active.get(key)
            if res is not None:
                return res.status
            if key in self._quarantined:
                return "fenced"
            return None

    def reserve(self, profile: str, chips, *, generation: str | None = None) -> Reservation:
        chip_tuple = tuple(chips)
        if not chip_tuple or any(type(c) is not int or c < 0 for c in chip_tuple) or len(set(chip_tuple)) != len(chip_tuple):
            raise ValueError(f"invalid allocation chip set: {chips!r}")
        with self._lock:
            for c in chip_tuple:
                key = (profile, c)
                if key in self._active or key in self._quarantined:
                    raise ValueError(f"chip {key} is already reserved or quarantined")
            res = Reservation(self, profile, chip_tuple, generation or uuid4().hex)
            for c in chip_tuple:
                self._active[(profile, c)] = res
            return res

    def release(
        self,
        profile: str,
        chips,
        *,
        force: bool = False,
        allocation_id: str | None = None,
        generation: str | None = None,
    ) -> None:
        keys = list(dict.fromkeys((profile, c) for c in chips))
        with self._lock:
            to_release = []
            for key in keys:
                cur = self._active.get(key)
                if allocation_id is not None:
                    if cur is None or cur.allocation_id != allocation_id or (
                        generation is not None and cur.generation != generation
                    ):
                        continue
                if cur is not None:
                    if cur.active_invocations and not force:
                        raise DeviceFault(
                            "UNDRAINED_DEVICE",
                            f"chip {key} has active invocations",
                            scope="cluster",
                            recoverable=False,
                            pre_side_effect=False,
                        )
                    if cur.status == "fenced" and not force:
                        raise DeviceFault(
                            "QUARANTINED_DEVICE",
                            f"chip {key} is fenced until physical drain clears quarantine",
                            scope="cluster",
                            recoverable=False,
                            pre_side_effect=False,
                        )
                    to_release.append((key, cur))
                elif key in self._quarantined and not force:
                    raise DeviceFault(
                        "QUARANTINED_DEVICE",
                        f"chip {key} remains quarantined",
                        scope="cluster",
                        recoverable=False,
                        pre_side_effect=False,
                    )
                elif force:
                    to_release.append((key, None))

            for key, cur in to_release:
                if cur is not None:
                    self._active.pop(key, None)
                    if cur.status != "closed":
                        cur.status = "closed"
                if force:
                    self._quarantined.discard(key)


@dataclass
class _PageEntry:
    readers: set[str] = field(default_factory=set)
    writer: str | None = None
    pins: set[str] = field(default_factory=set)
    version: int = 0
    quarantined: bool = False


class PageLeaseTable:
    """Enforces exclusive write / shared read / in-flight pin rules on physical KV pages.

    `name` maps an index to its description in faults, for tables that lease other state.
    """

    def __init__(self, total_pages: int, *, name="page {}".format):
        if type(total_pages) is not int or total_pages < 0:
            raise ValueError("total_pages must be nonnegative")
        self.total_pages = total_pages
        self._name = name
        self._lock = Lock()
        self._pages = {p: _PageEntry() for p in range(total_pages)}

    def _valid(self, pages):
        pts = tuple(int(p) for p in pages)
        for p in pts:
            if p < 0 or p >= self.total_pages:
                raise DeviceFault(
                    "PAGE_OUT_OF_RANGE",
                    f"{self._name(p)} out of range [0, {self.total_pages})",
                    scope="request",
                    recoverable=True,
                    pre_side_effect=True,
                )
        return pts

    def acquire_read(self, holder: str, pages) -> None:
        with self._lock:
            pts = self._valid(pages)
            for p in pts:
                entry = self._pages[p]
                if entry.quarantined or (entry.writer is not None and entry.writer != holder):
                    raise DeviceFault(
                        "EARLY_PAGE_REUSE",
                        f"{self._name(p)} is held by writer {entry.writer!r} or quarantined",
                        scope="request",
                        recoverable=True,
                        pre_side_effect=True,
                    )
            for p in pts:
                self._pages[p].readers.add(holder)

    def release_read(self, holder: str, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                self._pages[p].readers.discard(holder)

    def acquire_write(self, writer: str, pages) -> None:
        with self._lock:
            pts = self._valid(pages)
            for p in pts:
                entry = self._pages[p]
                other_readers = entry.readers - {writer}
                other_pins = entry.pins - {writer}
                if entry.quarantined or other_readers or other_pins or (entry.writer not in (None, writer)):
                    raise DeviceFault(
                        "EARLY_PAGE_REUSE",
                        f"cannot acquire exclusive write lease on {self._name(p)}",
                        scope="request",
                        recoverable=True,
                        pre_side_effect=True,
                    )
            for p in pts:
                self._pages[p].writer = writer

    def release_write(self, writer: str, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                entry = self._pages[p]
                if entry.writer == writer:
                    entry.writer = None

    def pin_invocation(self, inv_id: str, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                self._pages[p].pins.add(inv_id)

    def unpin_invocation(self, inv_id: str, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                self._pages[p].pins.discard(inv_id)

    def quarantine(self, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                self._pages[p].quarantined = True

    def clear_quarantine(self, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                self._pages[p].quarantined = False

    def check_mutable_pages(self, pages, *, writer: str | None = None) -> None:
        with self._lock:
            for p in self._valid(pages):
                entry = self._pages[p]
                other_readers = entry.readers - ({writer} if writer else set())
                other_pins = entry.pins - ({writer} if writer else set())
                if (
                    entry.quarantined
                    or other_readers
                    or other_pins
                    or (entry.writer is not None and entry.writer != writer)
                ):
                    raise DeviceFault(
                        "EARLY_PAGE_REUSE",
                        f"{self._name(p)} cannot be overwritten while shared, pinned, or quarantined",
                        scope="request",
                        recoverable=True,
                        pre_side_effect=True,
                    )

    def check_readable_pages(self, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                if self._pages[p].quarantined:
                    raise DeviceFault(
                        "EARLY_PAGE_REUSE",
                        f"{self._name(p)} is quarantined",
                        scope="request",
                        recoverable=True,
                        pre_side_effect=True,
                    )

    def held(self, page: int) -> bool:
        with self._lock:
            (p,) = self._valid((page,))
            entry = self._pages[p]
            return bool(entry.readers or entry.pins or entry.writer is not None)

    def advance_version(self, pages) -> None:
        with self._lock:
            for p in self._valid(pages):
                self._pages[p].version += 1

    def version(self, page: int) -> int:
        with self._lock:
            (p,) = self._valid((page,))
            return self._pages[p].version
