"""Portable finite stateless variant selection with exact disjoint shape guards."""

from pathlib import Path
from threading import Lock

from .contracts import CompiledDeployment, DeploymentConfig, decode, digest
from .deployment import load
from .faults import AdmissionError


def _guard(inputs):
    return tuple(sorted((s["name"], s["dtype"], tuple(s["shape"])) for s in inputs))


def compile_family(source, specializations, *, work_dir, config=DeploymentConfig(), tools=None):
    from .pipeline import _write, compile_onnx

    if config.state:
        raise ValueError("state transitions require Session")
    records = []
    guards = set()
    for shapes in specializations:
        d = compile_onnx(source, work_dir=work_dir, config=config, input_shapes=shapes, tools=tools)
        record = decode(d.path.read_bytes())
        key = _guard(record["inputs"])
        if key in guards:
            raise ValueError("overlapping shape guards")
        records.append(dict(id=d.identity, guard=key))
        guards.add(key)
    if not records:
        raise ValueError("empty family")
    return _write(dict(version=2, variants=records), work_dir)


class Family:
    """The lock covers guard selection, replacement, execution and retirement."""

    def __init__(self, path, *, expected_identity):
        self._lock = Lock()
        self._members = {}
        self._active = None
        self._closed = False
        data = decode(Path(path).read_bytes())
        if digest(data) != expected_identity or data["version"] != 2 or not data["variants"]:
            raise AdmissionError("invalid family identity or version")
        for member in data["variants"]:
            key = member["id"]
            if (
                type(key) is not str
                or len(key) != 64
                or any(x not in "0123456789abcdef" for x in key)
            ):
                raise AdmissionError("invalid member identity")
            p = Path(path).parent / (key + ".json")
            record = decode(p.read_bytes())
            guard = _guard(record["inputs"])
            if (
                digest(record) != key
                or record["config"]["state"]
                or guard in self._members
                or digest(guard) != digest(member["guard"])
            ):
                raise AdmissionError("overlapping or invalid member")
            self._members[guard] = CompiledDeployment(
                p, key, record["source"], digest(record["plan"]), record["cycles"], record["route"]
            )

    def invoke(self, feeds):
        with self._lock:
            if self._closed:
                raise AdmissionError("closed family")
            key = tuple(sorted((k, a.dtype.name, a.shape) for k, a in feeds.items()))
            if key not in self._members:
                raise AdmissionError("shape or type outside compiled family")
            if self._active is None or key != self._active[0]:
                if self._active:
                    self._active[1].close()
                    self._active = None
                self._active = key, load(self._members[key])
            return self._active[1].invoke(feeds)

    def close(self):
        with self._lock:
            self._closed = True
            if self._active:
                self._active[1].close()
                self._active = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
