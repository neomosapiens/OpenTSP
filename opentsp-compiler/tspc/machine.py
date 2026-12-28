"""The OpenTSP machine tspc compiles for, on the Python side: the same description the C++ tools load
(compiler/machines/<profile>.json, generated from OpenTSP's tables by tools/gen_machine.py).

`use(profile)` makes it current: the L1 interpreter's lane count (tile_ref.VL), the weight packer and the runtime
follow it. A system manifest names its machine, and the runtime switches to it. OpenTSP's own tools load a profile
other than ref and mini from $OTS_SPEC_DIR/config/<asm_name>.json (tools/spec_overlay.sh builds that tree).
"""
from contextvars import ContextVar
import json
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
MACHINES = os.path.normpath(os.path.join(HERE, "..", "compiler", "machines"))
if not os.path.isdir(MACHINES):
    MACHINES = os.path.normpath(os.path.join(HERE, "..", "opentsp_machine_specs"))

_current = ContextVar("opentsp_machine", default=None)


def path_of(profile):
    raw = os.fspath(profile)
    if raw.endswith(".json"):
        return raw
    filename = raw.replace("/", "_") + ".json"
    # Match compiler/lib/Machine/Machine.cpp:defaultMachinePath (std::getenv != nullptr).
    if "TSPC_MACHINES_DIR" in os.environ:
        return os.path.join(os.environ["TSPC_MACHINES_DIR"], filename)
    return os.path.join(MACHINES, filename)


def _validate_descriptor(m, target):
    if not isinstance(m, dict):
        raise ValueError(f"machine descriptor must be an object: {target}")
    prof = m.get("profile")
    if type(prof) is not str or not prof:
        raise ValueError(f"machine descriptor missing non-empty profile: {target}")
    vl = m.get("vlanes")
    if type(vl) is not int or vl <= 0:
        raise ValueError(f"machine descriptor requires positive integer vlanes: {target}")
    if "superlanes" in m:
        sl = m["superlanes"]
        if type(sl) is not int or sl <= 0 or vl != sl * 16:
            raise ValueError(f"machine descriptor vlanes ({vl}) != superlanes * 16 ({sl!r}): {target}")
    if not isinstance(m.get("c2c"), dict) or not isinstance(m.get("mxm"), dict):
        raise ValueError(f"machine descriptor requires c2c and mxm objects: {target}")


def supports_placement(slices):
    """A 16-way matrix read plus one full quad on either side for operands."""
    return slices >= 16 or (slices % 4 == 0 and 2 * (slices - 4) >= 16)


def load(profile="ref"):
    """The machine description of a profile name ("ref", "mini", "test/sl8") or a description file."""
    raw = os.fspath(profile)
    target = os.path.abspath(path_of(raw))
    source = Path(target).read_bytes()
    m = json.loads(source)
    _validate_descriptor(m, target)
    if not raw.endswith(".json") and m["profile"].replace("/", "_") != raw.replace("/", "_"):
        raise ValueError(f"machine descriptor profile {m['profile']!r} does not match requested {raw!r}: {target}")
    c2c = dict(m["c2c"])
    timing = m.get("timing", {})
    if "send_skew" not in c2c and isinstance(timing.get("send"), (list, tuple)) and len(timing["send"]) >= 2:
        c2c["send_skew"] = int(timing["send"][1])
    if "receive_skew" not in c2c and isinstance(timing.get("receive"), (list, tuple)) and len(timing["receive"]) >= 2:
        c2c["receive_skew"] = int(timing["receive"][1])
    m["c2c"] = c2c
    return SimpleNamespace(**m, f16_rows=m["mxm"]["f16_rows"], mxm_rows=m["mxm"]["rows"],
                           planes_per_hemisphere=m["mxm"]["planes_per_hemisphere"], raw=m,
                           sha256=sha256(source).hexdigest(), source_path=target)


def use(profile="ref"):
    """Make `profile` current for the interpreter, the packer and the runtime; returns it."""
    raw = os.fspath(profile)
    target = os.path.abspath(path_of(raw))
    current = _current.get()
    if (
        not raw.endswith(".json")
        and "TSPC_MACHINES_DIR" not in os.environ
        and current is not None
        and getattr(current, "source_path", None) == target
    ):
        return current
    return activate(load(raw))


def activate(m):
    """Switch the packing geometry in the caller's execution context."""
    _current.set(m)
    return m


def get():
    return _current.get() or use("ref")


def lower_flag(window=0, profile=None):
    """The tspc-opt flag of the L0 -> L1 lowering for the current (or the given) machine."""
    m = load(profile) if profile else get()
    opts = [f"machine={m.profile}"] + ([f"window={window}"] if window else [])
    return "--tspc-lower-general=" + " ".join(opts)
