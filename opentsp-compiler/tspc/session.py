"""Single-host runtime owner for explicit host-checkpoint deployments on private ISS systems."""

from dataclasses import dataclass
import fcntl
from hashlib import sha256
import math
import os
from pathlib import Path
import sqlite3
import threading
from threading import Lock
from uuid import uuid4

import numpy as np

from . import _native_abi
from ._execution import prepare
from .contracts import canonical, decode, digest, positive
from .deployment import _open, _reopen
from .faults import AdmissionError, request_fault


def _resolve_dtype(name):
    if name in ("bfloat16", "int2", "uint2", "int4", "uint4") or name.startswith(("float4_", "float8_")):
        import importlib
        importlib.import_module("ml_dtypes")  # registers custom numpy dtypes lazily

    return np.dtype(name)


def _dtype_tag(dt):
    # Preserve dtype.str (e.g. "<f4", ">f4", "|S4", "<U2") for standard NumPy dtypes so existing
    # journal retry digests stay identical; use dtype.name for user-defined dtypes (ml_dtypes:
    # bfloat16, float8_e5m2 whose str is "<f1", float8_e4m3fn, int4, ...).
    if dt.isbuiltin == 2 or (dt.kind == "V" and dt.name != f"void{dt.itemsize * 8}"):
        return dt.name
    return dt.str


def _is_valid_hex_string(s):
    if type(s) is not str or len(s) % 2 != 0:
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in s)


def _pack_string_element(item):
    if isinstance(item, (bytes, bytearray, np.bytes_)):
        return bytes(item).hex()
    if isinstance(item, (str, np.str_)):
        return str(item).encode("utf-8").hex()
    raise ValueError(f"unsupported string element type in session tensor: {type(item).__name__}")


def _pack_value(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return {"container": "sequence", "items": [_pack_value(item) for item in v]}
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "O":
            # Canonical value-based string encoding (native-structure/README.md:106): never serialize object addresses.
            strings = [_pack_string_element(item) for item in v.ravel(order="C")]
            return {"shape": v.shape, "dtype": "string", "strings": strings}
        return {"shape": v.shape, "dtype": _dtype_tag(v.dtype), "data": v.tobytes().hex()}
    raise ValueError(f"unsupported session tensor value type: {type(v).__name__}")


def _unpack_string_value(v):
    if "data" in v:
        raise AdmissionError("invalid string tensor payload in journal: unexpected 'data' field")
    if "shape" not in v or "strings" not in v:
        raise AdmissionError("invalid string tensor payload in journal: missing 'shape' or 'strings'")
    raw_shape = v["shape"]
    raw_strings = v["strings"]
    if not isinstance(raw_shape, (list, tuple)) or any(type(d) is not int or d < 0 for d in raw_shape):
        raise AdmissionError("invalid string tensor shape in journal")
    if not isinstance(raw_strings, (list, tuple)):
        raise AdmissionError("invalid string tensor records in journal")
    expected = 1
    for d in raw_shape:
        expected *= d
    if len(raw_strings) != expected:
        raise AdmissionError(
            f"string tensor record count mismatch in journal: got {len(raw_strings)}, expected {expected}"
        )
    out = np.empty(tuple(raw_shape), dtype=object)
    for idx, entry in enumerate(raw_strings):
        if not _is_valid_hex_string(entry):
            raise AdmissionError("invalid hexadecimal string record in journal")
        out.flat[idx] = bytes.fromhex(entry)
    return out


def _legacy_spec_dtype(spec, tree_node, port_types):
    if tree_node is not None and port_types is not None:
        leaf = tree_node
        while leaf is not None and leaf[0] == "optional" and leaf[2]:
            leaf = leaf[2][0]
        if leaf is not None and leaf[0] == "leaf":
            abi_code = port_types[leaf[1]].get("dtype")
            if abi_code not in (None, "none", "string"):
                return _native_abi.abi_dtype_to_public_name(abi_code)
    elif spec is not None:
        cand_dt = spec.get("dtype")
        if cand_dt and cand_dt not in ("none", "string", "sequence", "optional"):
            return cand_dt
    return None


def _decode_public_strings(value):
    if isinstance(value, list):
        return [_decode_public_strings(item) for item in value]
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        out = np.empty(value.shape, dtype=object)
        for idx, item in enumerate(value.flat):
            if isinstance(item, bytes):
                try:
                    out.flat[idx] = item.decode("utf-8")
                except UnicodeDecodeError:
                    out.flat[idx] = item
            else:
                out.flat[idx] = item
        return out
    return value


def _unpack_value(v, spec=None, tree_node=None, port_types=None):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise AdmissionError(f"invalid journal tensor payload type: {type(v).__name__}")
    if "container" in v:
        if v["container"] != "sequence":
            raise AdmissionError(f"unknown container type in journal: {v['container']!r}")
        if "items" not in v or not isinstance(v["items"], (list, tuple)):
            raise AdmissionError("invalid sequence container payload in journal: missing or invalid 'items'")
        seq_node = tree_node
        while seq_node is not None and seq_node[0] == "optional" and seq_node[2]:
            seq_node = seq_node[2][0]
        child_nodes = seq_node[2] if seq_node and seq_node[0] == "sequence" else ()
        return [
            _unpack_value(
                item,
                spec=None,
                tree_node=child_nodes[i] if i < len(child_nodes) else None,
                port_types=port_types,
            )
            for i, item in enumerate(v["items"])
        ]
    if "dtype" not in v:
        raise AdmissionError("invalid journal tensor payload: missing 'dtype'")
    dt_name = v["dtype"]
    if type(dt_name) is not str:
        raise AdmissionError("invalid journal tensor dtype")
    if dt_name == "string":
        return _unpack_string_value(v)
    if "strings" in v:
        raise AdmissionError("invalid journal tensor payload: unexpected 'strings' for non-string dtype")
    if dt_name in ("O", "|O", "<O", ">O", "object"):
        raise AdmissionError("unsupported legacy object-pointer journal payload")
    if "data" not in v or "shape" not in v:
        raise AdmissionError("invalid journal tensor payload: missing 'data' or 'shape'")
    raw_shape = v["shape"]
    if not isinstance(raw_shape, (list, tuple)) or any(type(d) is not int or d < 0 for d in raw_shape):
        raise AdmissionError("invalid journal tensor shape")
    raw_data = v["data"]
    if not _is_valid_hex_string(raw_data):
        raise AdmissionError("invalid hexadecimal tensor data in journal")
    # Explicit compatibility decoding for journals written before bfloat16/compact dtypes used dtype.name.
    try:
        if dt_name.startswith(("|V", "<V", ">V")):
            spec_dt = _legacy_spec_dtype(spec, tree_node, port_types)
            if spec_dt is not None:
                cand = _resolve_dtype(spec_dt)
                dt = cand if cand.itemsize == np.dtype(dt_name).itemsize else _resolve_dtype(dt_name)
            else:
                dt = _resolve_dtype(dt_name)
        elif dt_name in ("|f1", "<f1", ">f1"):
            spec_dt = _legacy_spec_dtype(spec, tree_node, port_types)
            cand = _resolve_dtype(spec_dt) if spec_dt is not None else None
            if cand is not None and cand.itemsize == 1 and cand.kind == "f":
                dt = cand
            else:
                dt = _resolve_dtype(dt_name)
        else:
            dt = _resolve_dtype(dt_name)
    except (TypeError, ValueError) as exc:
        raise AdmissionError(f"invalid journal tensor dtype {dt_name!r}") from exc
    raw_bytes = bytes.fromhex(raw_data)
    expected_bytes = math.prod(raw_shape) * dt.itemsize
    if len(raw_bytes) != expected_bytes:
        raise AdmissionError(
            f"journal tensor byte length mismatch: got {len(raw_bytes)}, expected {expected_bytes}"
        )
    return np.frombuffer(raw_bytes, dt).reshape(tuple(raw_shape)).copy()


def _pack(values):
    return {k: _pack_value(v) for k, v in values.items()}


def _unpack(values, sig_by_name=None, output_trees=None, port_types=None):
    if sig_by_name or output_trees:
        return {
            k: _unpack_value(
                v,
                sig_by_name.get(k) if sig_by_name else None,
                tree_node=output_trees.get(k) if output_trees else None,
                port_types=port_types,
            )
            for k, v in values.items()
        }
    return {k: _unpack_value(v) for k, v in values.items()}


def _restore_output_values(
    packed,
    output_sig=None,
    *,
    output_trees=None,
    port_types=None,
    output_order=None,
    vector_abi=None,
):
    unpacked = _unpack(
        packed,
        output_sig,
        output_trees=output_trees,
        port_types=port_types,
    )
    if vector_abi is not None:
        unpacked = {k: _decode_public_strings(v) for k, v in unpacked.items()}
    if output_order and set(output_order) == set(unpacked):
        return {k: unpacked[k] for k in output_order}
    return unpacked


def _validate(signature, feed, *, vector_abi=None, hidden=None, input_aliases=None):
    if vector_abi is not None:
        return prepare(
            signature,
            feed,
            vector_abi=vector_abi,
            hidden=hidden,
            input_aliases=input_aliases,
        )
    values = prepare(signature, feed)
    return {v["name"]: values[v["name"]].reshape(v["shape"]) for v in signature}


@dataclass(frozen=True)
class Cursor:
    stream: str
    term: int
    incarnation: int
    ordinal: int


@dataclass
class PreparedStep:
    cursor: Cursor
    feeds: dict
    public: dict
    key: str
    cancelled: bool = False
    consumed: bool = False
    _session_id: str = ""


class Session:
    """One journal per stream. Restart discards the entire private device after an uncertain launch.

    The journal keeps the results of the last `retain` steps, so that a step can be repeated with the same answer.
    An older step is refused. `retain=None` keeps all results until `reclaim_results`.
    """

    def __init__(self, deployment, journal, *, initial=None, driver=None, registry=None, retain=1024):
        if retain is not None and (type(retain) is not int or retain < 1):
            raise ValueError("retain must be a positive integer or None")
        self._retain = retain
        self._registry = registry
        self._pid = os.getpid()
        self._token = object()
        self._session_id = uuid4().hex
        self._lock = Lock()
        self._cond = threading.Condition(self._lock)
        self._in_flight = False
        self._cancel_requested = False
        self._device = None
        self._doc = None
        self._db = None
        self._closed = False
        self._issued = 0
        path = Path(journal).resolve()
        self._fd = path.open("ab")
        try:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AdmissionError("stream already owned") from exc
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK(id=1), payload BLOB, checksum TEXT)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS result (ordinal INTEGER PRIMARY KEY, payload BLOB, checksum TEXT)"
            )
            row = self._db.execute("SELECT payload,checksum FROM checkpoint WHERE id=1").fetchone()
            if row:
                doc = decode(row[0])
                revoked = set(doc.get("revoked_deployments", ()))
                if (
                    digest(doc) != row[1]
                    or doc["version"] != 2
                    or deployment.identity in revoked
                    or doc["deployment"] != deployment.identity
                    or initial is not None
                ):
                    raise AdmissionError("wrong checkpoint, deployment or unexpected initializer")
                # Journals of earlier versions hold all results in the checkpoint.
                earlier = [(int(k), v) for k, v in doc.pop("retained", {}).items()]
                with self._db:
                    self._db.executemany("INSERT OR REPLACE INTO result VALUES (?,?,?)",
                                         [(k, canonical(v), digest(v)) for k, v in earlier])
                doc["term"] += 1
                prev_phase = doc.get("phase")
                if prev_phase == "moving":
                    doc["phase"] = "idle"
                    doc["intent"] = None
                elif prev_phase in ("prepared", "failed") or doc.get("intent") is not None:
                    doc["phase"] = "failed"
                else:
                    doc["phase"] = "idle"
            elif initial is None:
                raise AdmissionError("new streams require initial state")
            term = 1 if not row else doc["term"]
            self._device = _open(deployment, driver, self._token, term=term, registry=registry)
            self._sync_signature(self._device)
            if not row:
                doc = dict(
                    version=2,
                    deployment=deployment.identity,
                    revoked_deployments=[],
                    stream=uuid4().hex,
                    term=1,
                    incarnation=1,
                    ordinal=0,
                    min_retained=0,
                    phase="idle",
                    state=_pack(self._validate_hidden(initial)),
                    intent=None,
                    key=None,
                    outputs=None,
                )
                if self._resident:
                    self._device._initialize(_unpack(doc["state"], self._hidden_sig), self._token)
                    doc["state"] = {}
            elif self._resident:
                # A new private ISS cannot inherit SRAM. Never silently replay
                # from a stale initial value, even following a clean shutdown.
                doc["intent"] = "allocation-lost"
                doc["phase"] = "failed"
            else:
                self._validate_hidden(_unpack(doc["state"], self._hidden_sig))
            self._save(doc)
        except BaseException:
            self.close()
            raise

    def _sync_signature(self, loaded):
        record = decode(loaded._admission.payload)
        self._resident = record["config"]["policy"] == "device-resident"
        self._pairs = dict(record["config"]["state"])
        self._hidden = [v for v in record["inputs"] if v["name"] in self._pairs]
        self._public = [v for v in record["inputs"] if v["name"] not in self._pairs]
        self._hidden_sig = {v["name"]: v for v in self._hidden}
        self._public_names = {v["name"] for v in self._public}
        self._output_sig = {v["name"]: v for v in record["outputs"]}
        resident_out = set(self._pairs.values()) if self._resident else set()
        self._output_order = [v["name"] for v in record["outputs"] if v["name"] not in resident_out]
        self._vector_abi = record.get("vector_abi")
        self._input_aliases = {
            **(record.get("input_aliases") or {}),
            **(record.get("state_aliases") or {}),
        } or None
        self._output_port_types = None
        self._output_trees = None
        if self._vector_abi is not None:
            out_types = self._vector_abi.get("output_types", ())
            roots = _native_abi.parse_tree(
                self._vector_abi.get("output_tree"), out_types, allow_empty_optional=True
            )
            self._output_port_types = out_types
            self._output_trees = {
                name: node
                for name, node in zip(
                    [v["name"] for v in record["outputs"]], roots, strict=True
                )
            }
        all_defaults = _native_abi.decode_defaults(record) if record.get("defaults") else {}
        self._defaults = {k: v for k, v in all_defaults.items() if k not in self._pairs}

    def _validate_public(self, feeds):
        if self._defaults and isinstance(feeds, dict):
            feeds = {**self._defaults, **feeds}
        return _validate(
            self._public,
            feeds,
            vector_abi=self._vector_abi,
            hidden=set(self._pairs),
            input_aliases=self._input_aliases,
        )

    def _validate_hidden(self, feeds):
        return _validate(
            self._hidden,
            feeds,
            vector_abi=self._vector_abi,
            hidden=self._public_names,
        )

    def _restore_outputs(self, packed, saved_order=None):
        return _restore_output_values(
            packed,
            self._output_sig,
            output_trees=self._output_trees,
            port_types=self._output_port_types,
            output_order=saved_order if saved_order is not None else self._output_order,
            vector_abi=self._vector_abi,
        )

    def _result(self, ordinal):
        row = self._db.execute("SELECT payload,checksum FROM result WHERE ordinal=?", (ordinal,)).fetchone()
        if row is None:
            return None
        entry = decode(row[0])
        if digest(entry) != row[1]:
            raise AdmissionError("damaged result in the journal")
        return entry

    def _save(self, doc, *, _hook=None):
        """Write the checkpoint and the result of a new step, and drop the results before the window."""
        try:
            with self._db:
                before = self._doc["ordinal"] if self._doc else doc["ordinal"]
                if doc["ordinal"] == before + 1:
                    entry = {
                        k: doc[k]
                        for k in ("key", "outputs", "public_sig", "output_order")
                        if k in doc
                    }
                    self._db.execute(
                        "INSERT OR REPLACE INTO result VALUES (?,?,?)", (before, canonical(entry), digest(entry))
                    )
                if not doc["ordinal"]:
                    self._db.execute("DELETE FROM result")
                elif doc["min_retained"]:
                    self._db.execute("DELETE FROM result WHERE ordinal<?", (doc["min_retained"],))
                self._db.execute(
                    "INSERT OR REPLACE INTO checkpoint VALUES (1,?,?)",
                    (canonical(doc), digest(doc)),
                )
                if _hook is not None:
                    _hook("transaction")
            self._doc = doc
        except BaseException:
            self._closed = True
            raise

    def _wait_idle_locked(self):
        while self._in_flight:
            self._cond.wait()

    def _check(self):
        if os.getpid() != self._pid or self._closed:
            raise AdmissionError("stale session")

    def _cursor(self):
        return Cursor(*(self._doc[k] for k in ("stream", "term", "incarnation", "ordinal")))

    @property
    def cursor(self):
        with self._lock:
            self._check()
            return self._cursor()

    @property
    def phase(self):
        with self._lock:
            self._check()
            return self._doc.get("phase", "idle")

    @property
    def issued(self):
        with self._lock:
            self._check()
            return self._issued

    @property
    def uncertain(self):
        with self._lock:
            self._check()
            return self._doc.get("phase") == "failed" or self._doc["intent"] is not None

    def _match(self, cursor, *, retry=False):
        self._check()
        now = self._cursor()
        if (
            type(cursor) is not Cursor
            or not positive(cursor.term)
            or not positive(cursor.incarnation)
            or type(cursor.ordinal) is not int
            or cursor.ordinal < 0
            or cursor.stream != now.stream
            or cursor.incarnation != now.incarnation
            or cursor.term != now.term
            or (cursor.ordinal > now.ordinal)
            or (not retry and cursor.ordinal != now.ordinal)
        ):
            raise AdmissionError("stale or invalid cursor")

    def prepare_step(self, cursor, feeds):
        """Preflight and reserve a forward step without mutating device state or advancing ordinals."""
        with self._lock:
            self._wait_idle_locked()
            self._match(cursor, retry=False)
            if self._doc.get("phase", "idle") != "idle" or self._doc["intent"] is not None:
                raise AdmissionError("uncertain launch requires reset")
            public = self._validate_public(feeds)
            key = digest([cursor.stream, cursor.incarnation, cursor.ordinal, _pack(public)])
            return PreparedStep(
                cursor=cursor,
                feeds=feeds,
                public=public,
                key=key,
                _session_id=self._session_id,
            )

    def cancel(self, prepared: PreparedStep):
        """Cancel a pre-issue prepared step cleanly without touching hardware."""
        with self._lock:
            self._wait_idle_locked()
            self._check()
            if not isinstance(prepared, PreparedStep) or prepared._session_id != self._session_id:
                raise AdmissionError("foreign prepared step")
            if prepared.consumed:
                raise AdmissionError("cannot cleanly cancel already issued step")
            prepared.cancelled = True

    def cancel_inflight(self):
        """Fence an uncertain/in-flight stream, drain the device, and require explicit reset."""
        with self._lock:
            self._check()
            self._cancel_requested = True
            dev = self._device
            was_in_flight = self._in_flight
        if was_in_flight and dev is not None:
            dev._request_fence()
        with self._lock:
            self._wait_idle_locked()
            self._check()
            if self._device is not None:
                self._device._revoke_writer()
                self._device.drain()
            self._save(dict(self._doc, phase="failed", intent="cancelled"))
            self._cancel_requested = False
            self._cond.notify_all()

    def drain(self, max_cycles: int = 50_000_000):
        with self._lock:
            self._wait_idle_locked()
            self._check()
            return self._device.drain(max_cycles=max_cycles)

    def reclaim_results(self, *, keep: int = 1):
        """Retire committed replay entries beyond the retention window."""
        if type(keep) is not int or keep < 0:
            raise ValueError("keep must be a nonnegative integer")
        with self._lock:
            self._wait_idle_locked()
            self._check()
            old = self._doc
            cutoff = max(old.get("min_retained", 0), old["ordinal"] - keep)
            self._save(dict(old, min_retained=cutoff))

    def step(self, cursor, feeds=None, *, _hook=None, _max_cycles=None):
        """Commit exactly the successor of cursor. Retained prior ordinals replay identically or conflict."""
        with self._lock:
            self._wait_idle_locked()
            prepared = None
            if isinstance(cursor, PreparedStep):
                prepared = cursor
                if (
                    prepared._session_id != self._session_id
                    or prepared.cancelled
                    or prepared.consumed
                    or feeds is not None
                ):
                    raise AdmissionError("cancelled, consumed, or foreign prepared step")
                self._match(prepared.cursor, retry=False)
                cursor = prepared.cursor
                feeds = prepared.feeds
            elif feeds is None:
                raise TypeError("Session.step() missing required positional argument: 'feeds'")
            else:
                self._match(cursor, retry=True)

            old = self._doc
            if cursor.ordinal < old["ordinal"]:
                if old.get("phase") == "failed" or old["intent"] is not None:
                    raise AdmissionError("uncertain launch requires reset")
                min_ret = old.get("min_retained", 0)
                if cursor.ordinal < min_ret:
                    raise AdmissionError("evicted ordinal; stale cursor")
                entry = self._result(cursor.ordinal)
                if entry is not None:
                    try:
                        if self._vector_abi is not None and entry["public_sig"] == self._public:
                            public_old = self._validate_public(feeds)
                        else:
                            public_old = _validate(entry["public_sig"], feeds)
                    except (ValueError, KeyError) as exc:
                        raise AdmissionError("conflicting retry") from exc
                    rkey = digest([cursor.stream, cursor.incarnation, cursor.ordinal, _pack(public_old)])
                    if entry["key"] != rkey:
                        raise AdmissionError("conflicting retry")
                    return self._cursor(), self._restore_outputs(entry["outputs"], entry.get("output_order"))
                if old["ordinal"] - cursor.ordinal == 1 and old.get("key") is not None:
                    try:
                        public = self._validate_public(feeds)
                    except (ValueError, KeyError) as exc:
                        raise AdmissionError("conflicting retry") from exc
                    key = digest([cursor.stream, cursor.incarnation, cursor.ordinal, _pack(public)])
                    if old["key"] != key:
                        raise AdmissionError("conflicting retry")
                    return self._cursor(), self._restore_outputs(old["outputs"], old.get("output_order"))
                raise AdmissionError("stale or evicted cursor")

            if old.get("phase", "idle") != "idle" or old["intent"] is not None:
                raise AdmissionError("uncertain launch requires reset")
            public = self._validate_public(feeds)
            key = digest([cursor.stream, cursor.incarnation, cursor.ordinal, _pack(public)])
            if prepared is not None:
                if prepared.key != key:
                    raise AdmissionError("prepared step digest mismatch")
                prepared.consumed = True
            if _hook is not None:
                _hook("before")
            feed = {**public, **_unpack(old["state"], self._hidden_sig)}
            self._save(dict(old, phase="prepared", intent=key))
            if _hook is not None:
                _hook("prepared")
            self._issued += 1
            self._in_flight = True
            self._cancel_requested = False
            dev = self._device
            token = self._token
            resident = self._resident
            hidden = self._hidden
            pairs = self._pairs
            public_sig = self._public
            vector_abi = self._vector_abi
            public_names = self._public_names

        invoke_err = None
        result = None
        try:
            result = dev._invoke(feed, token, _hook=_hook, _max_cycles=_max_cycles)
        except BaseException as exc:
            invoke_err = exc

        with self._lock:
            try:
                if invoke_err is not None:
                    if request_fault(invoke_err) and not (self._cancel_requested or self._closed):
                        self._save(old)  # the step changed nothing, so the stream can go on
                    raise invoke_err
                if self._cancel_requested or self._closed:
                    raise AdmissionError("step cancelled in flight")
                state = (
                    {}
                    if resident
                    else _validate(
                        hidden,
                        {src: result.outputs[dst] for src, dst in pairs.items()},
                        vector_abi=vector_abi,
                        hidden=public_names,
                    )
                )
                packed_outs = _pack(result.outputs)
                output_order = list(result.outputs)
                cutoff = old.get("min_retained", 0)
                if self._retain is not None:
                    cutoff = max(cutoff, cursor.ordinal + 1 - self._retain)
                commit_doc = dict(
                    old,
                    phase="idle",
                    intent=None,
                    key=key,
                    ordinal=cursor.ordinal + 1,
                    state=_pack(state),
                    outputs=packed_outs,
                    output_order=output_order,
                    public_sig=public_sig,
                    min_retained=cutoff,
                )
                if _hook is not None:
                    self._save(commit_doc, _hook=_hook)
                else:
                    self._save(commit_doc)
                if _hook is not None:
                    _hook("committed")
                    _hook("delivered")
                return self._cursor(), result.outputs
            finally:
                self._in_flight = False
                self._cond.notify_all()

    def reset(self, cursor, initial):
        with self._lock:
            self._wait_idle_locked()
            self._match(cursor)
            values = _pack(self._validate_hidden(initial))
            new_term = cursor.term + 1
            # Device failures are terminal for that allocation unless re-armed/reloaded.
            if self._device.status == "fenced":
                self._device.drain()
                adm = self._device._admission
                drv = self._device._driver
                self._device.close()
                self._device = _reopen(adm, drv, self._token, term=new_term)
                self._sync_signature(self._device)
            elif self._device.status == "ready":
                self._device._arm(new_term)
            _ = self._device.capabilities
            if self._resident:
                self._save(dict(self._doc, phase="prepared", intent="reset"))
                self._device._initialize(_unpack(values, self._hidden_sig), self._token)
                values = {}
            self._save(
                dict(
                    self._doc,
                    term=new_term,
                    incarnation=cursor.incarnation + 1,
                    ordinal=0,
                    min_retained=0,
                    phase="idle",
                    intent=None,
                    key=None,
                    outputs=None,
                    output_order=None,
                    state=values,
                )
            )
            return self._cursor()

    def migrate(
        self,
        cursor,
        deployment,
        *,
        state_transform=None,
        state_capacity=None,
        driver=None,
        _hook=None,
    ):
        """Rebind the stream to another compatible deployment atomically across crash cuts."""
        with self._lock:
            self._wait_idle_locked()
            self._match(cursor)
            old_doc = self._doc
            if old_doc.get("phase", "idle") != "idle" or old_doc["intent"] is not None:
                raise AdmissionError("uncertain launch requires reset")
            if self._resident:
                raise AdmissionError("resident migration requires direct transport")
            revoked = list(old_doc.get("revoked_deployments", ()))
            if deployment.identity in revoked:
                raise AdmissionError("cannot migrate to revoked deployment")

            cur_state = _unpack(old_doc["state"], self._hidden_sig)
            if state_transform is not None:
                next_state = state_transform(cur_state)
            else:
                next_state = cur_state

            if state_capacity is not None:
                if type(state_capacity) is not int or state_capacity < 0:
                    raise AdmissionError("invalid state_capacity")
                cur_rows = sum(int(v.shape[0]) for v in cur_state.values())
                nxt_rows = sum(int(v.shape[0]) for v in next_state.values())
                if cur_rows + nxt_rows > state_capacity:
                    raise AdmissionError("migration exceeds available state capacity")

            # Preflight destination compatibility pre-side-effect before revoking or mutating device state.
            try:
                cand_payload = Path(deployment.path).read_bytes()
                if sha256(cand_payload).hexdigest() != deployment.identity:
                    raise AdmissionError("unexpected execution identity")
                b = decode(cand_payload)
            except (OSError, ValueError) as exc:
                raise AdmissionError(f"invalid migration target: {exc}") from exc
            a = decode(self._device._admission.payload)
            if state_transform is None:
                if (
                    any(a[k] != b[k] for k in ("semantics", "inputs", "outputs"))
                    or a["config"]["state"] != b["config"]["state"]
                    or a["config"]["policy"] != b["config"]["policy"]
                ):
                    raise AdmissionError("migration changes semantics")
            else:
                if (
                    [n["kind"] for n in a["program"]["nodes"]] != [n["kind"] for n in b["program"]["nodes"]]
                    or a["config"]["state"] != b["config"]["state"]
                    or a["config"]["policy"] != b["config"]["policy"]
                ):
                    raise AdmissionError("migration changes model operators or state contract")
            target_pairs = dict(b["config"]["state"])
            target_hidden = [v for v in b["inputs"] if v["name"] in target_pairs]
            target_public_names = {v["name"] for v in b["inputs"] if v["name"] not in target_pairs}
            validated_next = _validate(
                target_hidden,
                next_state,
                vector_abi=b.get("vector_abi"),
                hidden=target_public_names,
            )

            self._save(dict(old_doc, phase="moving", intent="move"))
            if _hook is not None:
                _hook("moving")

            def copy_hook(tag):
                if _hook is not None:
                    if tag.startswith("load_chip"):
                        _hook("copy" + tag[len("load_chip") :])
                    else:
                        _hook(tag)

            target = None
            revoked_old = False
            try:
                revoked_old = True
                self._device._revoke_writer()
                self._device.drain()
                if _hook is not None:
                    _hook("revoked")
                target = _open(deployment, driver, self._token, term=cursor.term + 1, load_hook=copy_hook,
                               registry=self._registry)
                if _hook is not None:
                    _hook("ready")
                new_revoked = revoked + [old_doc["deployment"]]
                new_doc = dict(
                    old_doc,
                    deployment=deployment.identity,
                    revoked_deployments=new_revoked,
                    term=cursor.term + 1,
                    phase="idle",
                    intent=None,
                    state=_pack(validated_next),
                )
                if _hook is not None:
                    self._save(new_doc, _hook=_hook)
                else:
                    self._save(new_doc)
                self._device.close()
                self._device = target
                self._sync_signature(target)
                if _hook is not None:
                    _hook("published")
                return self._cursor()
            except BaseException:
                if target is not None:
                    target.close()
                # Restore serviceable old device with an advanced term so idle SQLite never pairs with a fenced device.
                if not self._closed and self._doc.get("phase") == "moving":
                    if revoked_old:
                        new_term = old_doc["term"] + 1
                        try:
                            adm = self._device._admission
                            drv = self._device._driver
                            self._device.close()
                            self._device = _reopen(adm, drv, self._token, term=new_term)
                            self._sync_signature(self._device)
                            self._save(dict(old_doc, term=new_term, phase="idle", intent=None))
                        except BaseException:
                            self._save(
                                dict(
                                    old_doc,
                                    term=new_term,
                                    phase="failed",
                                    intent="migrate-rollback-failed",
                                )
                            )
                    else:
                        self._save(dict(old_doc, phase="idle", intent=None))
                raise

    def close(self):
        if os.getpid() != self._pid:
            raise AdmissionError("foreign process")
        with self._lock:
            self._wait_idle_locked()
            self._closed = True
            try:
                if self._device:
                    self._device.close()
            finally:
                if self._db:
                    self._db.close()
                self._fd.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
