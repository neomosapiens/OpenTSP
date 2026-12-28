"""Run an assembled tspc program on OpenTSP's ISS.

Values live in SRAM as byte-plane words (topology.md §3, assembly.md "Tensor layout"): an f32 vector
is four words (planes 0..3) in the four slices of one MEM quad at one address, an f16 vector two
words in two slices. The host writes inputs and residents as words before the run and reads results
after it.
"""
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
import importlib
import os
import queue
import subprocess
import tempfile
import threading
import traceback
import weakref

import numpy as np

_CALIBRATING = ContextVar("tspc_calibrating", default=False)


@contextmanager
def calibration():
    """Declare that device runs in this context measure a program, and serve nobody."""
    token = _CALIBRATING.set(True)
    try:
        yield
    finally:
        _CALIBRATING.reset(token)


def is_calibrating() -> bool:
    return _CALIBRATING.get()


def load_binding():
    module = os.environ.get("OPENTSP_ISS_MODULE")
    if module:
        return importlib.import_module(module)
    try:
        return importlib.import_module("opentsp_iss")
    except ModuleNotFoundError as exc:
        if exc.name != "opentsp_iss":
            raise
    return importlib.import_module("opentsp_vllm._tsp_iss")


VL = 320


def planes(v):
    """A vector (float32 or float16 numpy array of 320 lanes) as its byte-plane words."""
    b = np.ascontiguousarray(v).view(np.uint8).reshape(len(v), v.dtype.itemsize)
    return [bytes(b[:, k]) for k in range(v.dtype.itemsize)]


def from_planes(words, dtype):
    w = np.dtype(dtype).itemsize
    b = np.stack([np.frombuffer(words[k], np.uint8) for k in range(w)], axis=1)
    return np.ascontiguousarray(b).view(dtype).reshape(-1)


def fast_temp_root(min_bytes=64 * 1024 * 1024):
    shm = "/dev/shm"
    if hasattr(os, "statvfs") and os.path.isdir(shm) and os.access(shm, os.W_OK):
        try:
            st = os.statvfs(shm)
            if st.f_bavail * st.f_frsize >= min_bytes:
                return shm
        except OSError:
            pass
    return os.environ.get("TMPDIR", "/tmp")


def assemble(ots_text, asm, folder=None):
    if folder is None:
        with tempfile.TemporaryDirectory(dir=fast_temp_root()) as d:
            return assemble(ots_text, asm, d)
    src, out = os.path.join(folder, "p.ots"), os.path.join(folder, "p.elf")
    with open(src, "w") as source:
        source.write(ots_text)
    r = subprocess.run([asm, "asm", "-o", out, src], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ots-asm: {r.stderr.strip()[:2000]}")
    with open(out, "rb") as artifact:
        return artifact.read()


def _clear_exception_frames(exc: BaseException) -> None:
    """Drop dead frame locals on the owning thread while keeping traceback semantics."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        tb = cur.__traceback__
        if tb is not None:
            traceback.clear_frames(tb)
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
        if isinstance(cur, BaseExceptionGroup):
            stack.extend(cur.exceptions)


class _AffineExecutor:
    """Single-thread daemon executor keeping PyO3 unsendable handles affine to one thread.

    Each call runs in its caller's context."""

    def __init__(self):
        self._lock = threading.Lock()
        self._shutdown = False
        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            fut, context, fn, args, kwargs = item
            try:
                res = context.run(fn, *args, **kwargs)
            except BaseException as exc:
                # Unsendable PyO3 handles (e.g. _tsp_iss::System) must drop on this
                # owning thread before the exception crosses to the caller's thread.
                _clear_exception_frames(exc)
                fut.set_exception(exc)
            else:
                fut.set_result(res)
                del res
            finally:
                del item, fut, context, fn, args, kwargs

    def owns_current_thread(self) -> bool:
        return threading.current_thread() is self._thread

    def submit(self, fn, *args, **kwargs) -> Future:
        with self._lock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")
            fut = Future()
            self._queue.put((fut, copy_context(), fn, args, kwargs))
            return fut

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            if not self._shutdown:
                self._shutdown = True
                self._queue.put(None)
        if wait and self._thread.is_alive() and not self.owns_current_thread():
            self._thread.join()


class _ThreadBoundState:
    __slots__ = ("worker", "raw", "closed", "lock", "label")

    def __init__(self, worker: _AffineExecutor, label: str):
        self.worker = worker
        self.raw = None
        self.closed = False
        self.lock = threading.Lock()
        self.label = label


def _release_raw(state: _ThreadBoundState) -> None:
    raw = state.raw
    state.raw = None
    try:
        close = getattr(raw, "close", None)
        if close is not None:
            close()
    finally:
        raw = None


def _finalize_thread_bound(state: _ThreadBoundState) -> None:
    with state.lock:
        if state.closed:
            return
        state.closed = True
        try:
            if state.raw is not None:
                if state.worker.owns_current_thread():
                    _release_raw(state)
                else:
                    state.worker.submit(_release_raw, state).result()
        finally:
            state.worker.shutdown(wait=True)


def _invoke_raw(state: _ThreadBoundState, name: str, args: tuple, kwargs: dict):
    if state.raw is None:
        raise RuntimeError(f"ISS {state.label} is closed")
    return getattr(state.raw, name)(*args, **kwargs)


def _lookup_attr(state: _ThreadBoundState, name: str):
    if state.raw is None:
        raise AttributeError(name)
    attr = getattr(state.raw, name)
    return callable(attr), None if callable(attr) else attr


class _ThreadBoundBase:
    """Proxy an unsendable PyO3 ISS object so every call and drop stays on one worker thread."""

    def __init__(self, factory, label: str):
        worker = _AffineExecutor()
        state = _ThreadBoundState(worker, label)
        self._state = state
        self._finalizer = weakref.finalize(self, _finalize_thread_bound, state)
        try:
            def _init():
                state.raw = factory()

            worker.submit(_init).result()
        except BaseException:
            self._finalizer()
            raise

    def _call(self, name: str, *args, **kwargs):
        state = self._state
        with state.lock:
            if state.closed or state.raw is None:
                raise RuntimeError(f"ISS {state.label} is closed")
            if state.worker.owns_current_thread():
                return _invoke_raw(state, name, args, kwargs)
            fut = state.worker.submit(_invoke_raw, state, name, args, kwargs)
        return fut.result()

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        state = self._state
        with state.lock:
            if state.closed or state.raw is None:
                raise AttributeError(name)
            if state.worker.owns_current_thread():
                is_callable, value = _lookup_attr(state, name)
                fut = None
            else:
                fut = state.worker.submit(_lookup_attr, state, name)
        if fut is not None:
            is_callable, value = fut.result()
        if not is_callable:
            return value

        def _proxy(*args, **kwargs):
            return self._call(name, *args, **kwargs)

        _proxy.__name__ = name
        return _proxy

    def close(self) -> None:
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _ThreadBoundSystem(_ThreadBoundBase):
    def __init__(self, asm_name, chips, **options):
        super().__init__(lambda: load_binding().System(asm_name, chips, **options), "system")

    def load_object(self, *args, **kwargs):
        return self._call("load_object", *args, **kwargs)

    def write_words(self, *args, **kwargs):
        return self._call("write_words", *args, **kwargs)

    def read_words(self, *args, **kwargs):
        return self._call("read_words", *args, **kwargs)

    def restart(self, *args, **kwargs):
        return self._call("restart", *args, **kwargs)

    def run(self, *args, **kwargs):
        return self._call("run", *args, **kwargs)

    def cycles(self, *args, **kwargs):
        return self._call("cycles", *args, **kwargs)


class _ThreadBoundChip(_ThreadBoundBase):
    def __init__(self, profile="ref"):
        super().__init__(lambda: load_binding().Chip(profile), "chip")

    def write_words(self, *args, **kwargs):
        return self._call("write_words", *args, **kwargs)

    def read_words(self, *args, **kwargs):
        return self._call("read_words", *args, **kwargs)

    def load_program(self, *args, **kwargs):
        return self._call("load_program", *args, **kwargs)

    def step(self, *args, **kwargs):
        return self._call("step", *args, **kwargs)


def create_system(asm_name, chips, *, always_thread_bound=True, **options):
    """Create a thread-affine ISS System wrapped so GC teardown runs on its owning thread."""
    del always_thread_bound
    return _ThreadBoundSystem(asm_name, chips, **options)


class Machine:
    """One chip: load a program, write vectors at (quad slices, address), run, read vectors."""

    def __init__(self, profile="ref"):
        self.profile = profile
        self.chip = _ThreadBoundChip(profile)

    def close(self):
        self.chip.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def write_vec(self, slices, addr, v):
        for s, w in zip(slices, planes(v)):
            self.chip.write_words(s, addr, w)

    def read_vec(self, slices, addr, dtype):
        return from_planes([self.chip.read_words(s, addr, 1) for s in slices], dtype)

    def write_words(self, s, addr, data):
        self.chip.write_words(s, addr, data)

    def run(self, elf, name="p", max_cycles=10_000_000):
        self.chip.load_program(name, elf)
        return self.chip.step(name, None, max_cycles)


    def run_images(self, binaries, manifest, max_cycles=10_000_000, *, arg_vectors=None):
        """Run a fixed sequence on a single chip. Model data never leaves SRAM."""
        transfers = image_transfers(manifest, self.profile, len(binaries))
        demand_args = bool(manifest.get("demand_args", False))
        if demand_args and arg_vectors is None:
            raise ValueError("demand-loaded image sequence requires arg_vectors")
        outcomes = []
        frames = manifest["images"]
        for i, (binary, uploads, frame) in enumerate(zip(binaries, transfers, frames, strict=True)):
            for slot, address, payload in uploads:
                self.write_words(slot, address, payload)
            if demand_args:
                for arg_spec in frame["args"]:
                    home = arg_spec["home"]
                    self.write_vec(home["slices"], home["addr"], arg_vectors[arg_spec["index"]])
            result = self.run(binary, f"image-{i}", max_cycles)
            if isinstance(result, tuple) and len(result) > 2 and result[2]:
                raise RuntimeError(f"ISS reported a failure in image {i} {result[2]}")
            outcomes.append(result)
        return outcomes


def image_transfers(manifest, profile, count, *, max_words=None):
    """Validate the entire static sequence before copying its first byte."""
    if manifest.get("format") != "opentsp.image-sequence.v1" or manifest["machine"]["profile"] != profile:
        raise ValueError("image format or profile mismatch")
    frames = manifest["images"]
    lanes = manifest["vector_abi"]["lanes"]
    if type(count) is not int or not count or len(frames) != count or type(lanes) is not int or lanes <= 0:
        raise ValueError("image count or geometry mismatch")
    if max_words is not None and (type(max_words) is not int or max_words <= 0):
        raise ValueError("image max_words mismatch")
    demand_args = bool(manifest.get("demand_args", False))
    if demand_args:
        if manifest["args"] or frames[-1]["results"] != manifest["results"]:
            raise ValueError("image endpoint mismatch")
    elif frames[0]["args"] != manifest["args"] or frames[-1]["results"] != manifest["results"]:
        raise ValueError("image endpoint mismatch")
    previous, end, plans = [], 0, []
    seen_demand_args = set()
    for i, frame in enumerate(frames):
        if (type(frame["ordinal"]) is not int or frame["ordinal"] != i
                or type(frame["begin_op"]) is not int or frame["begin_op"] != end
                or type(frame["end_op"]) is not int or end >= frame["end_op"]):
            raise ValueError("image order or operation gap")
        if frame["live_in"] != previous:
            raise ValueError("missing or moved live value")
        frame_arg_map = {}
        arg_cells = set()
        if demand_args:
            if i + 1 < count and frame["results"]:
                raise ValueError("unexpected public binding inside image sequence")
            for a in frame["args"]:
                idx = a["index"]
                if type(idx) is not int or idx < 0 or idx in frame_arg_map or idx in seen_demand_args:
                    raise ValueError("duplicate or reloaded demand arg in image sequence")
                home = a["home"]
                frame_arg_map[idx] = home
                if home is not None:
                    for slot in home["slices"]:
                        if type(slot) is not int or type(home["addr"]) is not int:
                            raise ValueError("invalid image input binding")
                        arg_cells.add((slot, home["addr"]))
            seen_demand_args.update(frame_arg_map)
        elif (i and frame["args"]) or (i + 1 < count and frame["results"]):
            raise ValueError("unexpected public binding inside image sequence")
        elif i == 0:
            for a in frame["args"]:
                idx = a["index"]
                if type(idx) is not int or idx < 0 or idx in frame_arg_map:
                    raise ValueError("invalid image input binding")
                home = a["home"]
                frame_arg_map[idx] = home
                if home is not None:
                    for slot in home["slices"]:
                        if type(slot) is not int or type(home["addr"]) is not int:
                            raise ValueError("invalid image input binding")
                        arg_cells.add((slot, home["addr"]))
        occupied = set()
        for _, address, *slices in previous:
            for slot in slices:
                occupied.add((slot, address))
        uploads = []

        def reserve(slot, address, data):
            if (not data or len(data) % lanes or type(address) is not int or address < 0
                    or type(slot) is not int or slot < 0):
                raise ValueError("invalid image upload")
            words = len(data) // lanes
            if max_words is not None and address + words > max_words:
                raise ValueError("image upload exceeds chip SRAM")
            for offset in range(words):
                cell = (slot, address + offset)
                if cell in occupied or cell in arg_cells:
                    raise ValueError("image load overlaps live data or another load")
                occupied.add(cell)
            uploads.append((slot, address, data))

        for item in frame["text_words"]:
            reserve(item["slice"], item["addr"], bytes.fromhex(item["hex"]))
        seen_arg_preloads = set()
        for item in frame["preload"]:
            home = item["home"]
            slices, address = home["slices"], home["addr"]
            if item["kind"] == "arg":
                idx = item["index"]
                if type(idx) is not int or idx < 0 or idx in seen_arg_preloads:
                    raise ValueError("invalid image input binding")
                if frame_arg_map.get(idx) != home:
                    raise ValueError("invalid image input binding")
                if max_words is not None and (type(address) is not int or address < 0 or address >= max_words):
                    raise ValueError("image input exceeds chip SRAM")
                seen_arg_preloads.add(idx)
                for slot in slices:
                    if type(slot) is not int or slot < 0 or (slot, address) in occupied:
                        raise ValueError("image input overlaps a load")
                    occupied.add((slot, address))
                continue
            if item["kind"] == "const":
                data = bytes.fromhex(item["hex"])
                if len(data) != lanes * len(slices):
                    raise ValueError("invalid image constant size")
                planes = [data[k::len(slices)] for k in range(len(slices))]
            elif item["kind"] == "bytes":
                planes = [bytes.fromhex(data) for data in item["planes"]]
            else:
                raise ValueError("unknown image preload")
            for slot, data in zip(slices, planes, strict=True):
                reserve(slot, address, data)
        expected_live_args = {idx for idx, home in frame_arg_map.items() if home is not None}
        if seen_arg_preloads != expected_live_args:
            raise ValueError("missing image arg preload")
        previous, end = frame["live_out"], frame["end_op"]
        plans.append(uploads)
    if previous:
        raise ValueError("missing final image")
    return plans
