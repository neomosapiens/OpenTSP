"""Every numeric upstream ONNX graph through compile_onnx, load and invoke.

The device outputs are compared with the stored results. The rules are those of
compiler_upstream_execution. A graph that fails for any reason, or that leaves the
native pipeline, fails this check.

Pipeline mode guarantees:
- `mode="mandatory"` uses real `DeploymentConfig(profile=profile, optimize=False)`.
- `mode="selected"` uses real `DeploymentConfig(profile=profile, optimize=True)` with NO
  `pipeline.compile_group` monkeypatch.
- `mode="merge"` preserves the legacy `--tsp-merge` diagnostic explicitly labeled as
  `pipeline_mode="legacy_merge_diagnostic"` and `is_public_optimize=False` (never
  masquerading as `selected`).
- Joins real producer attempts, requested passes, winning plan, schedule cycles, binding,
  native IR-0, mandatory IR-1, selected IR-1 (directly via `TSPC_IMPORT`/`TSPC_OPT`/
  `TSPC_IR_CHECK`, without hook metadata), and real ISS byte-oriented agreement.
- Distinguishes refusal, silent_opt_fallback, equal_winner, selected_cheaper,
  selected_more_expensive, detached_candidate, duplicate_attempt_plan, and unqualified.
- Enforces bijective per-ID inventory, strict UTF-8/zero-NUL stderr hygiene,
  `sys.unraisablehook` checks, and closed shard merging/verification.
"""
import argparse
from collections import Counter
from functools import partial
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

import math

from compiler_upstream_execution import (
    FOUR_DECIMAL_GOLDEN_CASES,
    _matches_4dec_stored,
    comparison,
    equal,
    inventory,
    pack,
)
from test_pipeline_native_unification import _refined_output_ports, _to_python_value
from tspc import pipeline
from tspc.contracts import CompilationError, DeploymentConfig, decode, digest
from tspc.deployment import load

POPULATION = 3467
HEX64 = frozenset("0123456789abcdef")
HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
REQUIRED_TOOL_VARS = ("TSPC_IMPORT", "TSPC_OPT", "TSPC_SCHED", "TSPC_IR_CHECK")
ALLOWED_AGREEMENTS = ("bits", "nan", "tolerance", "decimals")
ALLOWED_PROFILES = ("mini", "ref")
ALLOWED_MODES = ("mandatory", "selected", "merge")
ORACLE_ALLOWED_AGREEMENTS = {
    "exact": ("bits",),
    "cast": ("bits", "nan"),
    "decimals": ("bits", "decimals"),
    "tolerance": ("bits", "nan", "tolerance"),
}
UNOPTIMIZED_ROLES = ("mandatory", "source_placement_functional")
VALID_ATTEMPT_ROLES = ("mandatory", "source_placement_functional", "optimized")

REQUESTED_PASSES = {
    "mandatory": ["--tsp-semantics", "--tsp-structure"],
    "selected": ["--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all"],
    "merge": ["--tsp-semantics", "--tsp-structure", "--tsp-merge"],
}

NUMPY_DTYPE_TO_IR_CHECK = {
    "float32": "float32",
    "float64": "float64",
    "float16": "float16",
    "bfloat16": "bfloat16",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
    "bool": "bool",
}


def population():
    # Media codecs are outside this check.
    rows = [
        (n, g, d)
        for n, kind, g, d in inventory()
        if kind == "numeric" and g.graph.node[0].op_type != "ImageDecoder"
    ]
    assert len(rows) == len({n for n, _, _ in rows}) == POPULATION, len(rows)
    return rows


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in HEX64 for c in value)


def _is_pos_int(value):
    return type(value) is int and value > 0


def _oracle_kind(name, graph):
    case_name = name.split("/", 1)[1] if "/" in name else name
    if case_name in FOUR_DECIMAL_GOLDEN_CASES:
        return "decimals"
    exact = comparison(graph.graph.node[0].op_type)
    if exact == "cast":
        return "cast"
    if exact:
        return "exact"
    return "tolerance"


def build_source_binding(name, graph, dataset):
    """Build an independent predeclared source-occurrence binding from exact generator inputs."""
    ports_in = list(graph.graph.input)
    ports_out = list(graph.graph.output)
    return {
        "id": name,
        "op_type": graph.graph.node[0].op_type,
        "model_sha256": hashlib.sha256(graph.SerializeToString(deterministic=True)).hexdigest(),
        "feeds_sha256": digest([pack(p.type, v) for p, v in zip(ports_in, dataset[0], strict=True)]),
        "expected_sha256": digest([pack(p.type, v) for p, v in zip(ports_out, dataset[1], strict=True)]),
        "oracle": _oracle_kind(name, graph),
        "feed_count": len(ports_in),
        "output_count": len(ports_out),
        "output_ports": [p.name for p in ports_out],
    }


def build_expected_manifest(entries):
    """Build {id: source_binding} manifest for an authorized population list [(name, graph, dataset), ...]."""
    manifest = {}
    for name, graph, dataset in entries:
        assert name not in manifest, f"duplicate_id_in_manifest:{name}"
        manifest[name] = build_source_binding(name, graph, dataset)
    return manifest


def _is_valid_elapsed(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
def _is_nonneg_int(value):
    return type(value) is int and value >= 0


def _is_int_seq(value):
    return isinstance(value, (list, tuple)) and all(type(x) is int for x in value)


def check_stderr_hygiene(raw_bytes):
    """Return strict UTF-8 and zero-NUL diagnostics for a raw stderr byte buffer."""
    nul_bytes = raw_bytes.count(b"\x00")
    utf8_ok = True
    utf8_error = None
    try:
        raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        utf8_ok = False
        utf8_error = str(exc)
    return {
        "bytes": len(raw_bytes),
        "nul_bytes": nul_bytes,
        "utf8_ok": utf8_ok,
        "utf8_error": utf8_error,
    }


def collect_tool_provenance():
    """Resolve and hash active native tool binaries from the environment."""
    out = {}
    for var, default in (
        ("TSPC_IMPORT", "tspc-import"),
        ("TSPC_OPT", "tspc-opt"),
        ("TSPC_SCHED", "tspc-sched"),
        ("TSPC_IR_CHECK", "tspc-ir-check"),
    ):
        raw = os.environ.get(var, default)
        resolved = raw if os.path.isabs(raw) else (shutil.which(raw) or raw)
        real = os.path.realpath(resolved) if os.path.exists(resolved) else resolved
        sha = None
        if os.path.isfile(real):
            h = hashlib.sha256()
            with open(real, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            sha = h.hexdigest()
        out[var] = {"configured": raw, "realpath": real, "sha256": sha}
    return out


def agreement_of(name, graph, ports, dataset, outputs_by_name):
    """Return exact source agreement category using compiler_upstream_execution rules."""
    stored = [pack(p.type, v) for p, v in zip(ports, dataset[1], strict=True)]
    got = [pack(p.type, outputs_by_name[p.name]) for p in ports]
    if stored == got:
        return "bits"
    exact = comparison(graph.graph.node[0].op_type)
    if name.split("/", 1)[1] in FOUR_DECIMAL_GOLDEN_CASES:
        feeds = {p.name: _to_python_value(v) for p, v in zip(graph.graph.input, dataset[0], strict=True)}
        computed = ReferenceEvaluator(graph).run(None, feeds)
        if not equal([pack(p.type, np.asarray(v)) for p, v in zip(ports, computed, strict=True)], got, exact):
            raise AssertionError("evaluator")
        if not _matches_4dec_stored(stored, got):
            raise AssertionError("stored decimals")
        return "decimals"
    if not equal(stored, got, exact):
        raise AssertionError("values")
    return "nan" if equal(stored, got, "cast") else "tolerance"


def _is_strict_hex(value):
    return isinstance(value, str) and len(value) % 2 == 0 and all(c in HEX_DIGITS for c in value)


def _validate_ir_payload(payload, port_type=None):
    """Validate a packed JSON payload against tspc-ir-check Tensor::decode ABI without float roundtrips."""
    if not isinstance(payload, dict):
        raise ValueError(f"ir_payload_not_dict:{type(payload).__name__}")
    keys = set(payload.keys())
    if port_type is not None and port_type.HasField("sequence_type"):
        if keys != {"sequence"} or not isinstance(payload["sequence"], list):
            raise ValueError("missing_sequence_members")
        elem = port_type.sequence_type.elem_type
        for item in payload["sequence"]:
            _validate_ir_payload(item, elem)
        return
    if port_type is not None and port_type.HasField("optional_type"):
        if keys != {"optional"}:
            raise ValueError("missing_optional_payload")
        if payload["optional"] is not None:
            _validate_ir_payload(payload["optional"], port_type.optional_type.elem_type)
        return
    if "sequence" in keys or "optional" in keys:
        if keys == {"sequence"}:
            if not isinstance(payload["sequence"], list):
                raise ValueError("invalid_sequence_members")
            for item in payload["sequence"]:
                _validate_ir_payload(item, None)
            return
        if keys == {"optional"}:
            if payload["optional"] is not None:
                _validate_ir_payload(payload["optional"], None)
            return
        raise ValueError(f"ambiguous_or_mixed_ir_payload_keys:{sorted(keys)}")
    dt = payload.get("dtype")
    shape = payload.get("shape")
    if not isinstance(dt, str) or not dt or dt == "object":
        raise ValueError(f"unsupported_feed_dtype:{dt}")
    if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
        raise ValueError(f"invalid_shape:{shape!r}")
    count = math.prod(shape) if shape else 1
    if dt == "string":
        if keys != {"dtype", "shape", "strings"}:
            raise ValueError(f"invalid_tensor_string_keys:{sorted(keys)}")
        items = payload.get("strings")
        if not isinstance(items, list) or len(items) != count:
            raise ValueError("invalid_tensor_string_representation")
        for s in items:
            if not _is_strict_hex(s):
                raise ValueError("invalid_tensor_string_hex")
        return
    if not ({"dtype", "shape", "bytes"} <= keys <= {"dtype", "shape", "bytes", "quantization"}):
        raise ValueError(f"invalid_tensor_keys:{sorted(keys)}")
    if "quantization" in keys and not isinstance(payload["quantization"], str):
        raise ValueError("invalid_quantization_spec")
    width = _ir_check_elem_width(dt)
    if width is None:
        raise ValueError(f"unsupported_feed_dtype:{dt}")
    hex_bytes = payload.get("bytes")
    if not _is_strict_hex(hex_bytes):
        raise ValueError("invalid_tensor_byte_representation")
    # Strict byte length check without any float conversion.
    if len(hex_bytes) != 2 * count * width:
        raise ValueError(f"tensor_byte_length_mismatch:{dt}:got={len(hex_bytes) // 2},want={count * width}")


def _ir_check_elem_width(dt):
    """Unpacked byte width per element matching Reference/Tensor.cpp ((bitWidth + 7) / 8)."""
    widths = {
        "bool": 1,
        "int2": 1, "uint2": 1, "int4": 1, "uint4": 1, "int8": 1, "uint8": 1,
        "int16": 2, "uint16": 2, "int32": 4, "uint32": 4, "int64": 8, "uint64": 8,
        "float4_e2m1fn": 1, "float6_e2m3fn": 1, "float6_e3m2fn": 1,
        "float8_e3m4": 1, "float8_e4m3": 1, "float8_e4m3b11fnuz": 1,
        "float8_e5m3fnu": 1, "float8_e4m3fn": 1, "float8_e4m3fnuz": 1,
        "float8_e5m2": 1, "float8_e5m2fnuz": 1, "float8_e8m0fnu": 1,
        "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
        "complex64": 8, "complex128": 16,
    }
    return widths.get(dt)


def _encode_ir_check_feeds(arrays, input_ports=None):
    """Encode feeds for tspc-ir-check using pack(port.type, value) with zero float roundtrip.

    When `input_ports` is provided, preserves exact sequence/optional nesting, raw TensorProto
    unpacking (FP8/FP4/BF16/E8M0/INT4/UINT4 incl. odd packed tail nibbles), strings (incl. empty
    and embedded NUL), scalar ranks, and zero extents.
    """
    if input_ports is not None:
        if len(input_ports) != len(arrays):
            return None, f"feed_arity_mismatch:{len(arrays)}!={len(input_ports)}"
        items = []
        for port, value in zip(input_ports, arrays, strict=True):
            try:
                packed = pack(port.type, value)
                _validate_ir_payload(packed, port.type)
            except Exception as exc:
                return None, f"{type(exc).__name__}:{exc}"
            items.append(packed)
        return items, None
    # Legacy portless fallback (strict: still rejects object/TensorProto and validates schema).
    items = []
    for arr in arrays:
        if isinstance(arr, onnx.TensorProto):
            arr = onnx.numpy_helper.to_array(arr)
        np_arr = np.asarray(arr)
        dt = str(np.dtype(np_arr.dtype))
        if dt not in NUMPY_DTYPE_TO_IR_CHECK:
            return None, f"unsupported_feed_dtype:{dt}"
        item = {
            "dtype": NUMPY_DTYPE_TO_IR_CHECK[dt],
            "shape": list(np_arr.shape),
            "bytes": np_arr.tobytes(order="C").hex(),
        }
        try:
            _validate_ir_payload(item, None)
        except Exception as exc:
            return None, f"{type(exc).__name__}:{exc}"
        items.append(item)
    return items, None


def agreement_of_packed(name, graph, ports, dataset, got_packed):
    """Compare raw tspc-ir-check JSON outputs directly against packed stored goldens (no float roundtrip)."""
    stored = [pack(p.type, v) for p, v in zip(ports, dataset[1], strict=True)]
    if not isinstance(got_packed, list) or len(got_packed) != len(stored):
        raise AssertionError(f"ir_check_output_arity:{len(got_packed) if isinstance(got_packed, list) else type(got_packed).__name__}!={len(stored)}")
    for port, item in zip(ports, got_packed, strict=True):
        _validate_ir_payload(item, port.type)
    if stored == got_packed:
        return "bits"
    exact = comparison(graph.graph.node[0].op_type)
    if name.split("/", 1)[1] in FOUR_DECIMAL_GOLDEN_CASES:
        feeds = {p.name: _to_python_value(v) for p, v in zip(graph.graph.input, dataset[0], strict=True)}
        computed = ReferenceEvaluator(graph).run(None, feeds)
        if not equal([pack(p.type, np.asarray(v)) for p, v in zip(ports, computed, strict=True)], got_packed, exact):
            raise AssertionError("evaluator")
        if not _matches_4dec_stored(stored, got_packed):
            raise AssertionError("stored decimals")
        return "decimals"
    if not equal(stored, got_packed, exact):
        raise AssertionError("values")
    return "nan" if equal(stored, got_packed, "cast") else "tolerance"


def _decode_ir_check_outputs(obs_json, ports):
    outs = obs_json.get("outputs")
    if not isinstance(outs, list) or len(outs) != len(ports):
        raise ValueError(f"ir_check_output_arity:{len(outs) if isinstance(outs, list) else type(outs).__name__}!={len(ports)}")
    for port, item in zip(ports, outs, strict=True):
        _validate_ir_payload(item, port.type)
    return outs


def _run_ir_check_stage(ir_check_bin, ir_bytes, feed_path, work_dir, check_mode, timeout_s, *, trap=False):
    env = dict(os.environ)
    env["TSPC_CHECK_MODE"] = check_mode
    if trap:
        env["TSPC_CHECK_TRAP"] = "1"
    else:
        env.pop("TSPC_CHECK_TRAP", None)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [ir_check_bin, str(feed_path), str(work_dir)],
            input=ir_bytes,
            capture_output=True,
            env=env,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        err_bytes = exc.stderr or b""
        return {
            "rc": 124,
            "elapsed_s": round(time.monotonic() - t0, 4),
            "stderr_hygiene": check_stderr_hygiene(err_bytes),
            "error": f"TimeoutExpired:{timeout_s}s",
            "json": None,
        }
    elapsed = round(time.monotonic() - t0, 4)
    hygiene = check_stderr_hygiene(proc.stderr)
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace")[-300:]
        return {
            "rc": proc.returncode,
            "elapsed_s": elapsed,
            "stderr_hygiene": hygiene,
            "error": err_text,
            "json": None,
        }
    try:
        payload = json.loads(proc.stdout)
    except Exception as exc:
        return {
            "rc": proc.returncode,
            "elapsed_s": elapsed,
            "stderr_hygiene": hygiene,
            "error": f"invalid_json:{type(exc).__name__}:{exc}",
            "json": None,
        }
    return {
        "rc": 0,
        "elapsed_s": elapsed,
        "stderr_hygiene": hygiene,
        "error": None,
        "json": payload,
    }


def observe_native_ir(name, graph, ports, dataset, model_path, profile, mode, tools_prov, timeout_s=30):
    """Observe IR-0, mandatory IR-1, and (for selected) selected IR-1 directly via native tools."""
    imp = tools_prov["TSPC_IMPORT"]["realpath"]
    opt = tools_prov["TSPC_OPT"]["realpath"]
    ir_check = tools_prov["TSPC_IR_CHECK"]["realpath"]
    stages = {}
    overall_hygiene = {"bytes": 0, "nul_bytes": 0, "utf8_ok": True}

    def _merge_hyg(h):
        overall_hygiene["bytes"] += h["bytes"]
        overall_hygiene["nul_bytes"] += h["nul_bytes"]
        if not h["utf8_ok"]:
            overall_hygiene["utf8_ok"] = False

    feeds_json, feed_err = _encode_ir_check_feeds(dataset[0], input_ports=list(graph.graph.input))
    if feed_err is not None:
        return {
            "status": "unsupported_feed_dtype",
            "detail": feed_err,
            "stages": stages,
            "stderr_hygiene": overall_hygiene,
        }

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        feed_path = td_path / "feed.json"
        feed_path.write_text(json.dumps(feeds_json))

        # 1. IR-0 via TSPC_IMPORT
        t0 = time.monotonic()
        try:
            imp_proc = subprocess.run(
                [imp, "--format=onnx", "--constant-buffers", str(model_path)],
                capture_output=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            h = check_stderr_hygiene(exc.stderr or b"")
            _merge_hyg(h)
            stages["ir0_import"] = {"rc": 124, "error": f"TimeoutExpired:{timeout_s}s", "stderr_hygiene": h}
            return {"status": "import_timeout", "stages": stages, "stderr_hygiene": overall_hygiene}
        h = check_stderr_hygiene(imp_proc.stderr)
        _merge_hyg(h)
        if imp_proc.returncode != 0:
            stages["ir0_import"] = {
                "rc": imp_proc.returncode,
                "elapsed_s": round(time.monotonic() - t0, 4),
                "stderr_hygiene": h,
                "error": imp_proc.stderr.decode("utf-8", errors="replace")[-300:],
            }
            return {"status": "import_failed", "stages": stages, "stderr_hygiene": overall_hygiene}
        ir0 = imp_proc.stdout
        stages["ir0_import"] = {
            "rc": 0,
            "elapsed_s": round(time.monotonic() - t0, 4),
            "sha256": hashlib.sha256(ir0).hexdigest(),
            "stderr_hygiene": h,
        }

        # 2. IR-0 observation (trap optional providers on mandatory IR-0 too)
        r0 = _run_ir_check_stage(ir_check, ir0, feed_path, td_path, "mandatory", timeout_s, trap=True)
        _merge_hyg(r0["stderr_hygiene"])
        s0 = {"rc": r0["rc"], "elapsed_s": r0["elapsed_s"], "trap": True, "stderr_hygiene": r0["stderr_hygiene"]}
        if r0["rc"] == 0 and r0["json"] is not None:
            try:
                j0 = r0["json"]
                out0 = _decode_ir_check_outputs(j0, ports)
                s0["level"] = j0.get("level")
                s0["mode"] = j0.get("mode")
                s0["agreement"] = agreement_of_packed(name, graph, ports, dataset, out0)
                s0["output_sha256"] = [digest(x) for x in out0]
            except Exception as exc:
                s0["agreement"] = "mismatch"
                s0["error"] = f"{type(exc).__name__}:{exc}"[-300:]
        else:
            s0["error"] = r0["error"]
        stages["ir0"] = s0

        # 3. Lower IR-1 mandatory (with TSPC_CHECK_TRAP=1) and selected / merge if requested
        ir1_specs = [("ir1_mandatory", ["--tspc-machine=" + profile, "--tsp-semantics", "--tsp-structure"], "mandatory", True)]
        if mode == "selected":
            ir1_specs.append(
                (
                    "ir1_selected",
                    ["--tspc-machine=" + profile, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all"],
                    "selected",
                    False,
                )
            )
        elif mode == "merge":
            ir1_specs.append(
                (
                    "ir1_merge_legacy",
                    ["--tspc-machine=" + profile, "--tsp-semantics", "--tsp-structure", "--tsp-merge"],
                    "mandatory",
                    True,
                )
            )

        for label, flags, check_mode, use_trap in ir1_specs:
            t1 = time.monotonic()
            try:
                opt_proc = subprocess.run([opt, *flags], input=ir0, capture_output=True, timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                h_opt = check_stderr_hygiene(exc.stderr or b"")
                _merge_hyg(h_opt)
                stages[label] = {"rc": 124, "opt_rc": 124, "error": f"TimeoutExpired:{timeout_s}s", "stderr_hygiene": h_opt}
                continue
            h_opt = check_stderr_hygiene(opt_proc.stderr)
            _merge_hyg(h_opt)
            if opt_proc.returncode != 0:
                stages[label] = {
                    "rc": opt_proc.returncode,
                    "opt_rc": opt_proc.returncode,
                    "elapsed_s": round(time.monotonic() - t1, 4),
                    "stderr_hygiene": h_opt,
                    "error": opt_proc.stderr.decode("utf-8", errors="replace")[-300:],
                }
                continue
            ir1 = opt_proc.stdout
            obs = _run_ir_check_stage(ir_check, ir1, feed_path, td_path, check_mode, timeout_s, trap=use_trap)
            _merge_hyg(obs["stderr_hygiene"])
            entry = {
                "opt_rc": 0,
                "ir_sha256": hashlib.sha256(ir1).hexdigest(),
                "rc": obs["rc"],
                "trap": use_trap,
                "elapsed_s": round(time.monotonic() - t1, 4),
                "stderr_hygiene": obs["stderr_hygiene"],
            }
            if obs["rc"] == 0 and obs["json"] is not None:
                try:
                    js = obs["json"]
                    out1 = _decode_ir_check_outputs(js, ports)
                    if not isinstance(js.get("trace"), list) or not isinstance(js.get("dispatch"), list):
                        raise AssertionError("missing_trace_or_dispatch")
                    trace = js["trace"]
                    dispatch = js["dispatch"]
                    entry["level"] = js.get("level")
                    entry["mode"] = js.get("mode")
                    entry["trace_present"] = True
                    entry["dispatch_present"] = True
                    entry["trace_count"] = len(trace)
                    entry["dispatch_count"] = len(dispatch)
                    entry["all_mandatory_dispatch"] = all(
                        isinstance(r, dict) and r.get("provider") == "mandatory" and not r.get("optional")
                        for r in dispatch
                    )
                    if js.get("level") != 1 or js.get("mode") != check_mode:
                        raise AssertionError(f"unexpected_observer_header:level={js.get('level')},mode={js.get('mode')}")
                    if bool(trace) != bool(dispatch):
                        raise AssertionError(f"inconsistent_trace_dispatch:trace={len(trace)},dispatch={len(dispatch)}")
                    if trace:
                        if trace[-1].get("results") != out1:
                            raise AssertionError("trace_results_mismatch")
                    elif use_trap:
                        raise AssertionError("empty_trace_in_mandatory_mode")
                    if use_trap and not entry["all_mandatory_dispatch"]:
                        raise AssertionError("optional_provider_in_mandatory_mode")
                    entry["agreement"] = agreement_of_packed(name, graph, ports, dataset, out1)
                    if not trace:
                        # Only accept zero-op pass-through folding in selected mode when output equals golden bits.
                        if entry["agreement"] != "bits":
                            raise AssertionError("empty_trace_without_exact_bits")
                        entry["folded_identity"] = True
                    entry["output_sha256"] = [digest(x) for x in out1]
                    entry["has_fused_map"] = any(
                        isinstance(t, dict) and t.get("op") == "fused_map" for t in trace
                    )
                except Exception as exc:
                    entry["agreement"] = "mismatch"
                    entry["error"] = f"{type(exc).__name__}:{exc}"[-300:]
            else:
                entry["error"] = obs["error"]
            stages[label] = entry

    all_ok = True
    for k in ("ir0", "ir1_mandatory") + (("ir1_selected",) if mode == "selected" else (("ir1_merge_legacy",) if mode == "merge" else ())):
        st = stages.get(k)
        if not st or st.get("rc") != 0 or st.get("agreement") not in ("bits", "nan", "tolerance", "decimals"):
            all_ok = False
    if not overall_hygiene["utf8_ok"] or overall_hygiene["nul_bytes"] != 0:
        all_ok = False
    return {
        "status": "ok" if all_ok else "ir_mismatch_or_failure",
        "stages": stages,
        "stderr_hygiene": overall_hygiene,
    }


def verify_attempts_and_plan(record, *, built_plan, built_cycles, result_cycles, profile, mode):
    """Strictly verify real producer attempts, winning plan, cycles, binding, and opt outcome.

    Returns a dict with:
      - `ok`: bool
      - `opt_outcome`: one of `mandatory_only`, `legacy_merge_only`, `equal_winner`,
        `selected_cheaper`, `selected_more_expensive`, `silent_opt_fallback`,
        `mandatory_failed_selected_won`, `detached_candidate`, `duplicate_attempt_plan`,
        `unqualified`
      - `reasons`: list[str]
      - `winner_digest`, `winner_optimized`, `winner_cycles`, `binding`,
        `attempt_count`, `ok_attempt_count`, `failed_attempt_count`, `other_cycles`
    """
    reasons = []
    if not isinstance(record, dict):
        return {"ok": False, "opt_outcome": "unqualified", "reasons": ["record_not_dict"]}

    prov = record.get("provenance")
    if not isinstance(prov, dict) or prov.get("pipeline") != "native-ir0-ir4":
        reasons.append("non_native_pipeline")
    elif prov.get("departure") is not None:
        reasons.append(f"departure:{prov.get('departure')}")

    if record.get("profile") != profile:
        reasons.append(f"profile_mismatch:{record.get('profile')}!={profile}")

    cfg = record.get("config")
    expected_cfg_opt = mode == "selected"
    if not isinstance(cfg, dict) or cfg.get("optimize") is not expected_cfg_opt:
        reasons.append(f"config_optimize_mismatch:{cfg.get('optimize') if isinstance(cfg, dict) else None}!={expected_cfg_opt}")

    plan = record.get("plan")
    if not isinstance(plan, dict):
        return {"ok": False, "opt_outcome": "unqualified", "reasons": reasons + ["plan_not_dict"]}
    win_digest = digest(plan)
    if win_digest != built_plan:
        reasons.append("built_plan_digest_mismatch")
    if "optimized" in plan:
        win_opt = plan.get("optimized")
        if type(win_opt) is not bool:
            reasons.append("plan_optimized_not_bool")
    elif (
        plan.get("kind") != "native-ir0-ir4"
        and all(k in plan for k in ("owners", "operand_ranks", "result_ranks", "stage"))
    ):
        # Placement search over source ops (pipeline.py:930-1031) emits the functional form
        # without an explicit `optimized` field.
        win_opt = False
    else:
        win_opt = plan.get("optimized")
        reasons.append("plan_optimized_not_bool")

    rec_cycles = record.get("cycles")
    if not _is_pos_int(rec_cycles):
        reasons.append("record_cycles_invalid")
    if not _is_pos_int(built_cycles) or not _is_pos_int(result_cycles):
        reasons.append("cycles_invalid")
    if result_cycles != built_cycles or built_cycles != rec_cycles:
        reasons.append(f"cycles_mismatch:result={result_cycles},built={built_cycles},record={rec_cycles}")

    rec_binding = record.get("binding")
    if not _is_int_seq(rec_binding) or len(rec_binding) == 0:
        reasons.append("record_binding_invalid")

    rec_image_bytes = record.get("image_bytes")
    if not _is_pos_int(rec_image_bytes):
        reasons.append("record_image_bytes_invalid")

    attempts = record.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        return {"ok": False, "opt_outcome": "unqualified", "reasons": reasons + ["attempts_missing_or_empty"]}

    ok_attempts = []
    failed_attempts = []
    seen_ok_plans = {}
    for idx, att in enumerate(attempts):
        if not isinstance(att, dict):
            reasons.append(f"attempt_{idx}_not_dict")
            continue
        route = att.get("route")
        binding = att.get("binding")
        plan_id = att.get("plan")
        if not isinstance(route, str) or not route:
            reasons.append(f"attempt_{idx}_missing_route")
        if not _is_int_seq(binding) or len(binding) == 0:
            reasons.append(f"attempt_{idx}_invalid_binding")
        is_failed = "verdict" in att or "reason" in att
        is_ok = "cycles" in att or "image_bytes" in att or "transfers" in att
        if is_failed and is_ok:
            reasons.append(f"attempt_{idx}_mixed_ok_and_failed_fields")
            continue
        if is_failed:
            for fk in ("verdict", "phase", "reason"):
                if not isinstance(att.get(fk), str) or not att.get(fk):
                    reasons.append(f"attempt_{idx}_missing_{fk}")
            if not isinstance(plan_id, str) or not plan_id:
                reasons.append(f"attempt_{idx}_missing_plan")
            failed_attempts.append((idx, att))
        elif is_ok:
            if not _is_hex64(plan_id):
                reasons.append(f"attempt_{idx}_invalid_plan_digest")
            if not _is_pos_int(att.get("cycles")):
                reasons.append(f"attempt_{idx}_invalid_cycles")
            if not _is_pos_int(att.get("image_bytes")):
                reasons.append(f"attempt_{idx}_invalid_image_bytes")
            if not _is_nonneg_int(att.get("transfers")):
                reasons.append(f"attempt_{idx}_invalid_transfers")
            if _is_hex64(plan_id):
                seen_ok_plans.setdefault(plan_id, []).append(idx)
            ok_attempts.append((idx, att))
        else:
            reasons.append(f"attempt_{idx}_empty_outcome")

    duplicate_plans = [p for p, idxs in seen_ok_plans.items() if len(idxs) > 1]
    if duplicate_plans:
        return {
            "ok": False,
            "opt_outcome": "duplicate_attempt_plan",
            "reasons": reasons + [f"duplicate_attempt_plan:{duplicate_plans[0][:12]}"],
            "winner_digest": win_digest,
            "winner_optimized": win_opt,
            "winner_cycles": rec_cycles,
            "attempt_count": len(attempts),
            "ok_attempt_count": len(ok_attempts),
            "failed_attempt_count": len(failed_attempts),
        }

    matching_winners = [(i, a) for i, a in ok_attempts if a.get("plan") == win_digest]
    if len(matching_winners) != 1:
        return {
            "ok": False,
            "opt_outcome": "detached_candidate",
            "reasons": reasons + [f"winner_match_count:{len(matching_winners)}"],
            "winner_digest": win_digest,
            "winner_optimized": win_opt,
            "winner_cycles": rec_cycles,
            "attempt_count": len(attempts),
            "ok_attempt_count": len(ok_attempts),
            "failed_attempt_count": len(failed_attempts),
        }

    win_idx, win_att = matching_winners[0]
    if win_att.get("cycles") != built_cycles:
        reasons.append(f"winner_attempt_cycles_mismatch:{win_att.get('cycles')}!={built_cycles}")
    if _is_int_seq(win_att.get("binding")) and _is_int_seq(rec_binding):
        if list(win_att["binding"]) != list(rec_binding):
            reasons.append("winner_attempt_binding_mismatch")
    if win_att.get("image_bytes") != rec_image_bytes:
        reasons.append("winner_attempt_image_bytes_mismatch")

    other_ok = [(i, a) for i, a in ok_attempts if i != win_idx and _is_pos_int(a.get("cycles"))]
    other_cycles = [a["cycles"] for _, a in other_ok]
    all_ok_cycles = [a["cycles"] for _, a in ok_attempts if _is_pos_int(a.get("cycles"))]
    if all_ok_cycles and _is_pos_int(built_cycles) and built_cycles > min(all_ok_cycles):
        return {
            "ok": False,
            "opt_outcome": "detached_candidate",
            "reasons": reasons + [f"winner_not_minimum:{built_cycles}>{min(all_ok_cycles)}"],
            "winner_digest": win_digest,
            "winner_optimized": win_opt,
            "winner_cycles": rec_cycles,
            "binding": list(rec_binding) if _is_int_seq(rec_binding) else None,
            "attempt_count": len(attempts),
            "ok_attempt_count": len(ok_attempts),
            "failed_attempt_count": len(failed_attempts),
            "other_cycles": other_cycles,
        }

    opt_outcome = "unqualified"
    if mode == "mandatory":
        if win_opt is not False:
            reasons.append("mandatory_mode_got_optimized_plan")
        if len(attempts) != 1 or len(ok_attempts) != 1 or failed_attempts:
            reasons.append(f"mandatory_expected_single_ok_attempt:got={len(attempts)},ok={len(ok_attempts)},fail={len(failed_attempts)}")
        opt_outcome = "mandatory_only" if not reasons else "unqualified"
    elif mode == "merge":
        if win_opt is not False:
            reasons.append("merge_legacy_mode_got_optimized_plan")
        if len(attempts) != 1 or len(ok_attempts) != 1 or failed_attempts:
            reasons.append(f"merge_expected_single_ok_attempt:got={len(attempts)},ok={len(ok_attempts)},fail={len(failed_attempts)}")
        opt_outcome = "legacy_merge_only" if not reasons else "unqualified"
    elif mode == "selected":
        if len(attempts) < 2:
            reasons.append(f"selected_expected_at_least_2_attempts:got={len(attempts)}")
            opt_outcome = "unqualified"
        elif failed_attempts and len(ok_attempts) == 1:
            if win_opt is False:
                opt_outcome = "silent_opt_fallback"
                reasons.append("selected_attempt_failed_fell_back_to_mandatory")
            else:
                opt_outcome = "mandatory_failed_selected_won"
        elif other_cycles:
            min_other = min(other_cycles)
            if built_cycles == min_other:
                opt_outcome = "equal_winner"
            elif win_opt is True and built_cycles < min_other:
                opt_outcome = "selected_cheaper"
            elif win_opt is False and built_cycles < min_other:
                opt_outcome = "selected_more_expensive"
            else:
                opt_outcome = "unqualified"
                reasons.append("unexpected_cost_relation")
        else:
            opt_outcome = "unqualified"
            reasons.append("incomplete_selected_evidence")
    else:
        reasons.append(f"unknown_mode:{mode}")

    # `silent_opt_fallback` is a distinct reported outcome, not an unqualified metadata error.
    structurally_ok = not [r for r in reasons if r != "selected_attempt_failed_fell_back_to_mandatory"]
    ok = structurally_ok and opt_outcome not in (
        "unqualified",
        "detached_candidate",
        "duplicate_attempt_plan",
        "silent_opt_fallback",
    )
    is_placement_func = (
        plan.get("kind") != "native-ir0-ir4"
        and all(k in plan for k in ("owners", "operand_ranks", "result_ranks", "stage"))
    )
    win_role = "optimized" if win_opt is True else ("source_placement_functional" if is_placement_func else "mandatory")
    attempt_roles = []
    if mode in ("mandatory", "merge"):
        attempt_roles = [win_role for _ in attempts]
    elif mode == "selected":
        for i in range(len(attempts)):
            if i == win_idx:
                attempt_roles.append(win_role)
            elif i == len(attempts) - 1 and win_opt is False:
                attempt_roles.append("optimized")
            else:
                attempt_roles.append("source_placement_functional" if is_placement_func else "mandatory")
    return {
        "ok": ok,
        "opt_outcome": opt_outcome,
        "reasons": reasons,
        "winner_digest": win_digest,
        "winner_optimized": win_opt,
        "winner_role": win_role,
        "winner_ordinal": win_idx,
        "winner_plan_digest": win_digest,
        "tie_break_rule": "first_min_cycles",
        "attempt_roles": attempt_roles,
        "winner_cycles": rec_cycles,
        "binding": list(rec_binding) if _is_int_seq(rec_binding) else None,
        "image_bytes": rec_image_bytes,
        "attempt_count": len(attempts),
        "ok_attempt_count": len(ok_attempts),
        "failed_attempt_count": len(failed_attempts),
        "other_cycles": other_cycles,
    }


def _evaluate_one(name, graph, dataset, profile, mode, *, run_ir_checks=True, ir_timeout=30, tools_prov=None):
    """Run one graph end-to-end and return a structured JSON-serializable row."""
    t_start = time.monotonic()
    unraisables = []
    prev_hook = sys.unraisablehook

    def _capture_unraisable(unraisable):
        unraisables.append(f"{type(unraisable.exc_value).__name__}: {unraisable.exc_value}")

    sys.unraisablehook = _capture_unraisable
    tools_prov = tools_prov or collect_tool_provenance()
    row = {
        "id": name,
        "profile": profile,
        "mode": mode,
        "pipeline_mode": "legacy_merge_diagnostic" if mode == "merge" else "public_deployment_config",
        "is_public_optimize": mode == "selected",
        "requested_passes": list(REQUESTED_PASSES[mode]),
        "tool_sha256": {k: v["sha256"] for k, v in tools_prov.items()},
        "source_binding": build_source_binding(name, graph, dataset),
    }
    native = pipeline.compile_group
    if mode == "merge":
        # Explicit legacy diagnostic only; never used for mode="selected".
        pipeline.compile_group = lambda ir0, target, tools, options: native(ir0, target, tools, dict(options, merge=True))
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graph.onnx"
            onnx.save(graph, path)
            config = DeploymentConfig(profile=profile, optimize=(mode == "selected"))
            try:
                built = pipeline.compile_onnx(path, work_dir=Path(folder) / "out", config=config)
            except CompilationError as exc:
                row["status"] = "refusal"
                row["verdict"] = exc.verdict
                row["phase"] = exc.phase
                row["error"] = f"{type(exc).__name__}: {exc.reason}"[-400:]
                row["attempts"] = exc.evidence.get("attempts")
                return row
            record = decode(built.path.read_bytes())
            feeds = {p.name: _to_python_value(v) for p, v in zip(graph.graph.input, dataset[0], strict=True)}
            with load(built) as handle:
                result = handle.invoke(feeds)
            ports = _refined_output_ports(graph)
            if set(result.outputs) != {p.name for p in ports}:
                raise AssertionError(f"output_ports:{sorted(result.outputs)}")
            iss_agreement = agreement_of(name, graph, ports, dataset, result.outputs)
            row["agreement"] = iss_agreement
            row["iss_output_sha256"] = [digest(pack(p.type, result.outputs[p.name])) for p in ports]
            row["iss_cycles"] = result.cycles
            row["built_cycles"] = built.cycles
            row["built_plan"] = built.plan

            att_check = verify_attempts_and_plan(
                record,
                built_plan=built.plan,
                built_cycles=built.cycles,
                result_cycles=result.cycles,
                profile=profile,
                mode=mode,
            )
            row["attempt_check"] = att_check
            row["opt_outcome"] = att_check["opt_outcome"]
            row["binding"] = att_check.get("binding")
            row["attempts"] = record.get("attempts")

            if run_ir_checks:
                ir_obs = observe_native_ir(
                    name, graph, ports, dataset, path, profile, mode, tools_prov, timeout_s=ir_timeout
                )
                row["ir_check"] = ir_obs
                ir_ok = ir_obs["status"] == "ok"
            else:
                row["ir_check"] = {"status": "not_run"}
                ir_ok = True

            if att_check["ok"] and ir_ok and not unraisables:
                row["status"] = "ok"
            else:
                if not att_check["ok"]:
                    row["status"] = att_check["opt_outcome"]
                    row["error"] = ";".join(att_check["reasons"])[-400:]
                elif not ir_ok:
                    row["status"] = "ir_mismatch_or_failure"
                    row["error"] = f"ir_check:{ir_obs['status']}"
                else:
                    row["status"] = "unraisable"
                    row["error"] = f"unraisables:{len(unraisables)}"
    except Exception as error:
        row["status"] = "error"
        row["error"] = f"{type(error).__name__}: {error}"[-400:]
    finally:
        pipeline.compile_group = native
        sys.unraisablehook = prev_hook
        row["unraisables"] = unraisables
        row["elapsed_s"] = round(time.monotonic() - t_start, 4)
    return row


def run(name, graph, dataset, profile, mode):
    """Legacy API: return how the outputs agree (bits, nan, tolerance or decimals). Raise otherwise."""
    row = _evaluate_one(name, graph, dataset, profile, mode, run_ir_checks=False)
    if row["status"] != "ok":
        raise AssertionError(row.get("error") or row["status"])
    return row["agreement"]


def _check_hygiene_obj(hyg, label):
    """Return list of error strings if a stderr_hygiene record is missing, non-UTF-8, or contains NUL bytes."""
    if not isinstance(hyg, dict):
        return [f"{label}:missing_hygiene"]
    errs = []
    b = hyg.get("bytes")
    if type(b) is not int or b < 0:
        errs.append(f"{label}:invalid_hygiene_bytes")
    nul = hyg.get("nul_bytes")
    if type(nul) is not int or nul != 0:
        errs.append(f"{label}:hygiene_nul_bytes")
    if hyg.get("utf8_ok") is not True:
        errs.append(f"{label}:hygiene_bad_utf8")
    return errs


def _verify_raw_attempts_for_row(row):
    """Re-derive winner, cost ordering, and opt_outcome directly from raw row['attempts'] and row['attempt_check']."""
    errs = []
    mode = row.get("mode")
    built_plan = row.get("built_plan")
    built_cycles = row.get("built_cycles")
    iss_cycles = row.get("iss_cycles")
    binding = row.get("binding")
    attempts = row.get("attempts")
    att_check = row.get("attempt_check")

    if not _is_hex64(built_plan):
        errs.append("invalid_built_plan")
    if not _is_pos_int(built_cycles):
        errs.append("invalid_built_cycles")
    if not _is_pos_int(iss_cycles):
        errs.append("invalid_iss_cycles")
    if _is_pos_int(built_cycles) and _is_pos_int(iss_cycles) and built_cycles != iss_cycles:
        errs.append(f"cycles_mismatch:iss={iss_cycles},built={built_cycles}")
    if not _is_int_seq(binding) or len(binding) == 0:
        errs.append("invalid_binding")
    if not isinstance(attempts, list) or not attempts:
        return errs + ["attempts_missing_or_empty"]
    if not isinstance(att_check, dict):
        return errs + ["attempt_check_missing_or_not_dict"]

    ok_attempts = []
    failed_attempts = []
    seen_ok_plans = {}
    for idx, att in enumerate(attempts):
        if not isinstance(att, dict):
            errs.append(f"attempt_{idx}_not_dict")
            continue
        if not isinstance(att.get("route"), str) or not att.get("route"):
            errs.append(f"attempt_{idx}_missing_route")
        if not _is_int_seq(att.get("binding")) or len(att.get("binding")) == 0:
            errs.append(f"attempt_{idx}_invalid_binding")
        is_failed = "verdict" in att or "reason" in att
        is_ok = "cycles" in att or "image_bytes" in att or "transfers" in att
        if is_failed and is_ok:
            errs.append(f"attempt_{idx}_mixed_ok_and_failed_fields")
            continue
        if is_failed:
            for fk in ("verdict", "phase", "reason", "plan"):
                if not isinstance(att.get(fk), str) or not att.get(fk):
                    errs.append(f"attempt_{idx}_missing_{fk}")
            failed_attempts.append((idx, att))
        elif is_ok:
            pid = att.get("plan")
            if not _is_hex64(pid):
                errs.append(f"attempt_{idx}_invalid_plan_digest")
            else:
                seen_ok_plans.setdefault(pid, []).append(idx)
            if not _is_pos_int(att.get("cycles")):
                errs.append(f"attempt_{idx}_invalid_cycles")
            if not _is_pos_int(att.get("image_bytes")):
                errs.append(f"attempt_{idx}_invalid_image_bytes")
            if not _is_nonneg_int(att.get("transfers")):
                errs.append(f"attempt_{idx}_invalid_transfers")
            ok_attempts.append((idx, att))
        else:
            errs.append(f"attempt_{idx}_empty_outcome")

    dup_plans = [p for p, idxs in seen_ok_plans.items() if len(idxs) > 1]
    if dup_plans:
        errs.append(f"duplicate_attempt_plan:{dup_plans[0][:12]}")
        return errs

    winners = [(i, a) for i, a in ok_attempts if a.get("plan") == built_plan]
    if len(winners) != 1:
        errs.append(f"detached_candidate:match_count={len(winners)}")
        return errs

    win_idx, win_att = winners[0]
    if _is_pos_int(built_cycles) and win_att.get("cycles") != built_cycles:
        errs.append(f"winner_attempt_cycles_mismatch:{win_att.get('cycles')}!={built_cycles}")
    if _is_int_seq(binding) and _is_int_seq(win_att.get("binding")) and list(win_att["binding"]) != list(binding):
        errs.append("winner_attempt_binding_mismatch")

    all_ok_cycles = [a["cycles"] for _, a in ok_attempts if _is_pos_int(a.get("cycles"))]
    other_cycles = [a["cycles"] for i, a in ok_attempts if i != win_idx and _is_pos_int(a.get("cycles"))]
    min_ok_cycles = min(all_ok_cycles) if all_ok_cycles else None
    first_min_idx = next((i for i, a in ok_attempts if a.get("cycles") == min_ok_cycles), None) if min_ok_cycles is not None else None
    if min_ok_cycles is not None and _is_pos_int(built_cycles) and built_cycles > min_ok_cycles:
        errs.append(f"winner_not_minimum:{built_cycles}>{min_ok_cycles}")

    if att_check.get("ok") is not True:
        errs.append("attempt_check_not_ok")
    if att_check.get("reasons") != []:
        errs.append("attempt_check_reasons_nonempty")
    if att_check.get("winner_digest") != built_plan:
        errs.append("attempt_check_winner_digest_mismatch")
    if att_check.get("winner_cycles") != built_cycles:
        errs.append("attempt_check_winner_cycles_mismatch")
    if _is_int_seq(binding) and (
        not _is_int_seq(att_check.get("binding")) or list(att_check["binding"]) != list(binding)
    ):
        errs.append("attempt_check_binding_mismatch")
    if att_check.get("image_bytes") != win_att.get("image_bytes"):
        errs.append("attempt_check_image_bytes_mismatch")
    if att_check.get("attempt_count") != len(attempts):
        errs.append("attempt_check_count_mismatch")
    if att_check.get("ok_attempt_count") != len(ok_attempts):
        errs.append("attempt_check_ok_count_mismatch")
    if att_check.get("failed_attempt_count") != len(failed_attempts):
        errs.append("attempt_check_failed_count_mismatch")
    ac_other = att_check.get("other_cycles")
    if not isinstance(ac_other, list) or sorted(ac_other) != sorted(other_cycles):
        errs.append("attempt_check_other_cycles_mismatch")

    win_opt = att_check.get("winner_optimized")
    if type(win_opt) is not bool:
        errs.append("attempt_check_winner_optimized_not_bool")

    # Tie-break & winner-role verification (prevents flipping winner_optimized on ties).
    unqual_reasons = []
    has_role_evidence = all(k in att_check for k in ("winner_role", "winner_ordinal", "winner_plan_digest", "tie_break_rule", "attempt_roles"))
    if has_role_evidence:
        if att_check.get("tie_break_rule") != "first_min_cycles":
            errs.append("invalid_tie_break_rule")
        w_ord = att_check.get("winner_ordinal")
        if type(w_ord) is not int or w_ord != win_idx:
            errs.append(f"winner_ordinal_mismatch:{w_ord!r}!={win_idx}")
        if first_min_idx is not None and type(w_ord) is int and w_ord != first_min_idx:
            errs.append(f"tie_break_not_first_min:{w_ord}!={first_min_idx}")
        if att_check.get("winner_plan_digest") != built_plan:
            errs.append("winner_plan_digest_mismatch")
        roles = att_check.get("attempt_roles")
        if not isinstance(roles, list) or len(roles) != len(attempts) or not all(r in VALID_ATTEMPT_ROLES for r in roles):
            errs.append("attempt_roles_invalid")
        else:
            w_role = att_check.get("winner_role")
            if w_role not in VALID_ATTEMPT_ROLES or w_role != roles[win_idx]:
                errs.append("winner_role_mismatch_attempt_roles")
            if (w_role == "optimized") != (win_opt is True):
                errs.append("winner_role_contradicts_winner_optimized")
            if mode in ("mandatory", "merge") and any(r == "optimized" for r in roles):
                errs.append("optimized_role_in_unoptimized_mode")
            if mode == "selected":
                if not any(r in UNOPTIMIZED_ROLES for r in roles) or "optimized" not in roles:
                    errs.append("selected_missing_mandatory_or_optimized_role")
    else:
        unqual_reasons.append("missing_winner_role_evidence")
        # Even in legacy diagnostic rows, pipeline.py always emits unoptimized first and selects
        # via stable min(), so winning ordinal 0 on a tie with winner_optimized=True is contradictory.
        if (
            mode == "selected"
            and len(ok_attempts) >= 2
            and win_idx == 0
            and other_cycles
            and built_cycles == min(other_cycles)
            and win_opt is True
        ):
            errs.append("tie_winner_role_contradiction_ordinal0_optimized")

    expected_outcome = None
    if mode == "mandatory":
        if win_opt is not False:
            errs.append("mandatory_got_optimized_winner")
        if len(attempts) != 1 or len(ok_attempts) != 1 or failed_attempts:
            errs.append("mandatory_expected_single_ok_attempt")
        else:
            expected_outcome = "mandatory_only"
    elif mode == "merge":
        if win_opt is not False:
            errs.append("merge_got_optimized_winner")
        if len(attempts) != 1 or len(ok_attempts) != 1 or failed_attempts:
            errs.append("merge_expected_single_ok_attempt")
        else:
            expected_outcome = "legacy_merge_only"
    elif mode == "selected":
        if len(attempts) < 2:
            errs.append(f"selected_expected_at_least_2_attempts:got={len(attempts)}")
        elif failed_attempts:
            errs.append("selected_has_failed_attempt_or_fallback")
        elif other_cycles and _is_pos_int(built_cycles) and type(win_opt) is bool:
            min_other = min(other_cycles)
            if built_cycles == min_other:
                expected_outcome = "equal_winner"
            elif win_opt is True and built_cycles < min_other:
                expected_outcome = "selected_cheaper"
            elif win_opt is False and built_cycles < min_other:
                expected_outcome = "selected_more_expensive"
            else:
                errs.append("unexpected_selected_cost_relation")
        else:
            errs.append("incomplete_selected_evidence")

    if expected_outcome is not None:
        if att_check.get("opt_outcome") != expected_outcome:
            errs.append(f"attempt_check_opt_outcome_mismatch:{att_check.get('opt_outcome')}!={expected_outcome}")
        if row.get("opt_outcome") != expected_outcome:
            errs.append(f"row_opt_outcome_mismatch:{row.get('opt_outcome')}!={expected_outcome}")
    return errs + [f"unqualified:{u}" for u in unqual_reasons]


def verify_row_evidence(
    row,
    *,
    require_ir_checks=False,
    expected_profile=None,
    expected_mode=None,
    expected_tool_sha256=None,
    expected_source_binding=None,
    allow_legacy_diagnostic=False,
):
    """Rederive row validity strictly from raw per-ID evidence (never trusting outer status labels).

    Returns list of error/unqualified strings; entries prefixed with `unqualified:` denote missing
    qualification-grade binding evidence (preserved distinctly when `allow_legacy_diagnostic=True`).
    """
    errs = []
    if not isinstance(row, dict):
        return ["row_not_dict"]

    profile = row.get("profile")
    mode = row.get("mode")
    if profile not in ALLOWED_PROFILES:
        errs.append(f"invalid_profile:{profile!r}")
    if expected_profile is not None and profile != expected_profile:
        errs.append(f"profile_mismatch:{profile!r}!={expected_profile!r}")
    if mode not in ALLOWED_MODES:
        errs.append(f"invalid_mode:{mode!r}")
    if expected_mode is not None and mode != expected_mode:
        errs.append(f"mode_mismatch:{mode!r}!={expected_mode!r}")

    if mode in ALLOWED_MODES:
        exp_pm = "legacy_merge_diagnostic" if mode == "merge" else "public_deployment_config"
        if row.get("pipeline_mode") != exp_pm:
            errs.append(f"pipeline_mode_mismatch:{row.get('pipeline_mode')!r}!={exp_pm!r}")
        exp_pub_opt = mode == "selected"
        if row.get("is_public_optimize") is not exp_pub_opt:
            errs.append(f"is_public_optimize_mismatch:{row.get('is_public_optimize')!r}!={exp_pub_opt!r}")
        if row.get("requested_passes") != REQUESTED_PASSES[mode]:
            errs.append("requested_passes_mismatch")

    tools = row.get("tool_sha256")
    if not isinstance(tools, dict):
        errs.append("tool_sha256_missing_or_not_dict")
    else:
        for var in REQUIRED_TOOL_VARS:
            if not _is_hex64(tools.get(var)):
                errs.append(f"tool_sha256_invalid:{var}")
        if expected_tool_sha256 is not None:
            if tools != expected_tool_sha256:
                errs.append("tool_sha256_mismatch_expected")
        elif not allow_legacy_diagnostic:
            errs.append("unqualified:missing_expected_tool_sha256_pin")

    # Source occurrence binding (prevents reusing Gather row/digests for Reshape).
    sb = row.get("source_binding")
    oracle = None
    if isinstance(sb, dict):
        if sb.get("id") != row.get("id"):
            errs.append("source_binding_id_mismatch")
        for hk in ("model_sha256", "feeds_sha256", "expected_sha256"):
            if not _is_hex64(sb.get(hk)):
                errs.append(f"source_binding_invalid_{hk}")
        if not isinstance(sb.get("op_type"), str) or not sb.get("op_type"):
            errs.append("source_binding_invalid_op_type")
        oracle = sb.get("oracle")
        if oracle not in ORACLE_ALLOWED_AGREEMENTS:
            errs.append(f"source_binding_invalid_oracle:{oracle!r}")
        if not _is_nonneg_int(sb.get("feed_count")) or not _is_pos_int(sb.get("output_count")):
            errs.append("source_binding_invalid_counts")
        out_ports = sb.get("output_ports")
        if not isinstance(out_ports, list) or len(out_ports) != sb.get("output_count") or not all(isinstance(p, str) and p for p in out_ports):
            errs.append("source_binding_invalid_output_ports")
        if expected_source_binding is not None:
            for fk in ("id", "op_type", "model_sha256", "feeds_sha256", "expected_sha256", "oracle", "feed_count", "output_count", "output_ports"):
                if sb.get(fk) != expected_source_binding.get(fk):
                    errs.append(f"source_binding_mismatch_expected:{fk}")
        elif not allow_legacy_diagnostic:
            errs.append("unqualified:missing_expected_source_manifest_pin")
    else:
        if expected_source_binding is not None:
            errs.append("source_binding_missing_for_expected_manifest")
        else:
            errs.append("unqualified:missing_source_binding")

    unraisables = row.get("unraisables")
    if not isinstance(unraisables, list) or unraisables:
        errs.append("unraisables_invalid_or_nonempty")

    if "elapsed_s" in row and not _is_valid_elapsed(row.get("elapsed_s")):
        errs.append("elapsed_s_invalid")

    status = row.get("status")
    if status == "refusal":
        # Legitimate refusal is distinct from missing capture, and never counts as ok.
        for fk in ("verdict", "phase", "error"):
            if not isinstance(row.get(fk), str) or not row.get(fk):
                errs.append(f"refusal_missing_{fk}")
        errs.append("status_refusal")
        return errs
    if status != "ok":
        errs.append(f"status_not_ok:{status!r}")

    agreement = row.get("agreement")
    if agreement not in ALLOWED_AGREEMENTS:
        errs.append(f"invalid_agreement:{agreement!r}")
    elif oracle in ORACLE_ALLOWED_AGREEMENTS and agreement not in ORACLE_ALLOWED_AGREEMENTS[oracle]:
        errs.append(f"agreement_disallowed_by_oracle:{agreement}:{oracle}")

    iss_digests = row.get("iss_output_sha256")
    if not isinstance(iss_digests, list) or not iss_digests or not all(_is_hex64(h) for h in iss_digests):
        errs.append("invalid_iss_output_sha256")
    elif isinstance(sb, dict) and _is_pos_int(sb.get("output_count")) and len(iss_digests) != sb["output_count"]:
        errs.append("iss_output_arity_mismatch_source_binding")

    errs.extend(_verify_raw_attempts_for_row(row))

    ir = row.get("ir_check")
    if not require_ir_checks:
        # In ISS-only mode, still reject corrupt/bad hygiene if ir_check metadata is present.
        if isinstance(ir, dict):
            ir_st = ir.get("status")
            if ir_st not in ("not_run", "ok"):
                errs.append(f"invalid_ir_check_status:{ir_st!r}")
            if ir_st == "ok":
                errs.extend(_check_hygiene_obj(ir.get("stderr_hygiene"), "ir_check"))
        return errs

    if not isinstance(ir, dict) or ir.get("status") != "ok":
        return errs + ["ir_check_missing_or_not_ok"]
    errs.extend(_check_hygiene_obj(ir.get("stderr_hygiene"), "ir_check"))
    stages = ir.get("stages")
    if not isinstance(stages, dict):
        return errs + ["ir_check_stages_missing"]

    req_stages = ["ir0_import", "ir0", "ir1_mandatory"]
    if mode == "selected":
        req_stages.append("ir1_selected")
    elif mode == "merge":
        req_stages.append("ir1_merge_legacy")

    stage_byte_sum = 0
    stage_bytes_valid = True
    for sk in req_stages:
        st = stages.get(sk)
        if not isinstance(st, dict):
            errs.append(f"stage_missing:{sk}")
            stage_bytes_valid = False
            continue
        sh_errs = _check_hygiene_obj(st.get("stderr_hygiene"), f"stage:{sk}")
        errs.extend(sh_errs)
        if not sh_errs:
            stage_byte_sum += st["stderr_hygiene"]["bytes"]
        else:
            stage_bytes_valid = False
        if "elapsed_s" in st and not _is_valid_elapsed(st.get("elapsed_s")):
            errs.append(f"stage_elapsed_s_invalid:{sk}")
        if "error" in st and st["error"] is not None:
            errs.append(f"stage_has_error:{sk}")
        if type(st.get("rc")) is not int or st.get("rc") != 0:
            errs.append(f"stage_rc_nonzero:{sk}")

        if sk == "ir0_import":
            if not _is_hex64(st.get("sha256")):
                errs.append("stage_ir0_import_invalid_sha256")
            elif isinstance(expected_source_binding, dict) and expected_source_binding.get("ir0_import_sha256"):
                if st.get("sha256") != expected_source_binding["ir0_import_sha256"]:
                    errs.append("stage_ir0_import_sha256_mismatch_expected")
            continue

        st_agr = st.get("agreement")
        if st_agr not in ALLOWED_AGREEMENTS:
            errs.append(f"stage_invalid_agreement:{sk}:{st_agr!r}")
        elif oracle in ORACLE_ALLOWED_AGREEMENTS and st_agr not in ORACLE_ALLOWED_AGREEMENTS[oracle]:
            errs.append(f"stage_agreement_disallowed_by_oracle:{sk}:{st_agr}:{oracle}")
        st_outs = st.get("output_sha256")
        if not isinstance(st_outs, list) or not st_outs or not all(_is_hex64(h) for h in st_outs):
            errs.append(f"stage_invalid_output_sha256:{sk}")
        elif isinstance(iss_digests, list) and iss_digests:
            if len(st_outs) != len(iss_digests):
                errs.append(f"stage_output_arity_mismatch:{sk}")
            elif agreement == "bits" and st_outs == iss_digests and st_agr != "bits":
                # Output bytes are bit-identical to a `bits`-passing ISS output; tolerance/nan label contradicts evidence.
                errs.append(f"stage_agreement_contradicts_iss_bits:{sk}:{st_agr}")
            elif agreement == "bits" and st_agr == "bits" and st_outs != iss_digests:
                errs.append(f"stage_output_sha256_mismatch_iss:{sk}")

        if sk == "ir0":
            if st.get("trap") is not True:
                errs.append("stage_ir0_trap_not_true")
        elif sk in ("ir1_mandatory", "ir1_merge_legacy"):
            if type(st.get("opt_rc")) is not int or st.get("opt_rc") != 0:
                errs.append(f"stage_opt_rc_nonzero:{sk}")
            if not _is_hex64(st.get("ir_sha256")):
                errs.append(f"stage_invalid_ir_sha256:{sk}")
            if st.get("trap") is not True:
                errs.append(f"stage_trap_not_true:{sk}")
            if type(st.get("level")) is not int or st.get("level") != 1:
                errs.append(f"stage_invalid_level:{sk}")
            if st.get("mode") != "mandatory":
                errs.append(f"stage_invalid_mode:{sk}")
            if st.get("all_mandatory_dispatch") is not True:
                errs.append(f"stage_optional_dispatch_in_mandatory:{sk}")
            if not _is_pos_int(st.get("dispatch_count")):
                errs.append(f"stage_invalid_dispatch_count:{sk}")
            if st.get("folded_identity"):
                errs.append(f"stage_folded_identity_in_mandatory:{sk}")
            if "trace_present" in st or "dispatch_present" in st:
                if st.get("trace_present") is not True or st.get("dispatch_present") is not True:
                    errs.append(f"stage_missing_trace_or_dispatch_flag:{sk}")
                if not _is_pos_int(st.get("trace_count")):
                    errs.append(f"stage_invalid_trace_count:{sk}")
            else:
                errs.append(f"unqualified:missing_trace_dispatch_presence:{sk}")
        elif sk == "ir1_selected":
            if type(st.get("opt_rc")) is not int or st.get("opt_rc") != 0:
                errs.append("stage_opt_rc_nonzero:ir1_selected")
            if not _is_hex64(st.get("ir_sha256")):
                errs.append("stage_invalid_ir_sha256:ir1_selected")
            if st.get("trap") is not False:
                errs.append("stage_trap_not_false:ir1_selected")
            if type(st.get("level")) is not int or st.get("level") != 1:
                errs.append("stage_invalid_level:ir1_selected")
            if st.get("mode") != "selected":
                errs.append("stage_invalid_mode:ir1_selected")
            if "trace_present" in st or "dispatch_present" in st:
                if st.get("trace_present") is not True or st.get("dispatch_present") is not True:
                    errs.append("stage_missing_trace_or_dispatch_flag:ir1_selected")
                tc = st.get("trace_count")
                if not _is_nonneg_int(tc) or (bool(tc) != bool(st.get("dispatch_count"))):
                    errs.append("stage_inconsistent_trace_dispatch_count:ir1_selected")
            else:
                errs.append("unqualified:missing_trace_dispatch_presence:ir1_selected")
            dc = st.get("dispatch_count")
            if st.get("folded_identity"):
                if dc != 0 or type(dc) is not int:
                    errs.append("stage_folded_identity_nonzero_dispatch")
                if st_agr != "bits":
                    errs.append("stage_folded_identity_not_bits")
                m_outs = (stages.get("ir1_mandatory") or {}).get("output_sha256")
                if isinstance(st_outs, list) and isinstance(m_outs, list) and st_outs != m_outs:
                    errs.append("stage_folded_identity_mismatch_mandatory")
                if isinstance(st_outs, list) and isinstance(iss_digests, list) and st_outs != iss_digests:
                    errs.append("stage_folded_identity_mismatch_iss")
            elif not _is_pos_int(dc):
                errs.append("stage_invalid_dispatch_count:ir1_selected")

    # Reject any unexpected extra stage keys (e.g. failed auxiliary stage).
    for sk, st in stages.items():
        if sk not in req_stages:
            errs.append(f"stage_unexpected:{sk}")
            if isinstance(st, dict):
                if "rc" in st and (type(st.get("rc")) is not int or st.get("rc") != 0):
                    errs.append(f"stage_rc_nonzero:{sk}")
                if "error" in st and st["error"] is not None:
                    errs.append(f"stage_has_error:{sk}")
                if "elapsed_s" in st and not _is_valid_elapsed(st.get("elapsed_s")):
                    errs.append(f"stage_elapsed_s_invalid:{sk}")
                sh_errs = _check_hygiene_obj(st.get("stderr_hygiene"), f"stage:{sk}")
                errs.extend(sh_errs)
                if not sh_errs:
                    stage_byte_sum += st["stderr_hygiene"]["bytes"]
                else:
                    stage_bytes_valid = False

    if stage_bytes_valid and isinstance(ir.get("stderr_hygiene"), dict):
        top_b = ir["stderr_hygiene"].get("bytes")
        if type(top_b) is int and top_b != stage_byte_sum:
            errs.append(f"ir_check_hygiene_bytes_mismatch:{top_b}!={stage_byte_sum}")
    return errs


def verify_and_merge_reports(
    report_paths,
    expected_ids,
    *,
    require_ir_checks=False,
    expected_profile=None,
    expected_mode=None,
    expected_tool_sha256=None,
    expected_source_manifest=None,
    allow_legacy_diagnostic=False,
):
    """Verify closed bijective per-ID coverage, raw evidence, source binding, and provenance across shards.

    Distinguishes three explicit `qualification_status` states:
      - `"verified"`: all structural, raw-evidence, source-binding, role, and pinned-tool checks pass.
      - `"legacy_diagnostic_unqualified"`: structural/raw checks pass, but qualification-grade
        binding fields (`source_binding`, `expected_tool_sha256`, `winner_role`, or
        `trace_present`/`dispatch_present`) are missing.
      - `"failed"`: any structural, contradiction, hygiene, duplicate, missing, extra, or refusal error.
    `summary["ok"]` is `True` ONLY when `qualification_status == "verified"`.
    """
    expected_set = set(expected_ids)
    assert expected_ids and len(expected_ids) == len(expected_set), "expected_ids empty or contains duplicates"
    if expected_source_manifest is not None:
        assert set(expected_source_manifest.keys()) >= expected_set, "expected_source_manifest missing expected IDs"
    rows = []
    seen_ids = {}
    duplicates = []
    profiles = set()
    modes = set()
    tool_digests = set()
    parse_errors = []
    for path in report_paths:
        p = Path(path)
        raw_bytes = p.read_bytes()
        if b"\x00" in raw_bytes:
            parse_errors.append(f"{p.name}:nul_byte_in_shard")
            continue
        try:
            text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            parse_errors.append(f"{p.name}:invalid_utf8:{exc}")
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                parse_errors.append(f"{p.name}:{lineno}:{exc}")
                continue
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                parse_errors.append(f"{p.name}:{lineno}:missing_id")
                continue
            rid = row["id"]
            if rid in seen_ids:
                duplicates.append(rid)
            else:
                seen_ids[rid] = row
            rows.append(row)
            if isinstance(row.get("profile"), str):
                profiles.add(row["profile"])
            if isinstance(row.get("mode"), str):
                modes.add(row["mode"])
            if isinstance(row.get("tool_sha256"), dict) and row["tool_sha256"]:
                tool_digests.add(tuple(sorted(row["tool_sha256"].items())))

    missing = sorted(expected_set - set(seen_ids))
    extra = sorted(set(seen_ids) - expected_set)
    refusal_ids = sorted(r["id"] for r in rows if r.get("status") == "refusal")
    unraisable_rows = [r for r in rows if not isinstance(r.get("unraisables"), list) or r.get("unraisables")]
    bad_hygiene = []
    row_errors = []
    unqualified_entries = []
    failed_ids = set()

    # Cross-row check: ir0_import.sha256 depends on the imported model, NOT feed values or oracle.
    # Repeated occurrences of the same model_sha256 with differing feeds/oracles are valid;
    # distinct models (or legacy rows with distinct graph names) sharing ir0_import.sha256 are rejected.
    import_owners = {}
    for r in rows:
        rid = r["id"]
        exp_sb = expected_source_manifest.get(rid) if expected_source_manifest is not None else None
        all_errs = verify_row_evidence(
            r,
            require_ir_checks=require_ir_checks,
            expected_profile=expected_profile,
            expected_mode=expected_mode,
            expected_tool_sha256=expected_tool_sha256,
            expected_source_binding=exp_sb,
            allow_legacy_diagnostic=allow_legacy_diagnostic,
        )
        hard_errs = [e for e in all_errs if not e.startswith("unqualified:")]
        unqual_errs = [e[len("unqualified:"):] for e in all_errs if e.startswith("unqualified:")]

        ir_imp_sha = (((r.get("ir_check") or {}).get("stages") or {}).get("ir0_import") or {}).get("sha256")
        if _is_hex64(ir_imp_sha):
            sb = r.get("source_binding") if isinstance(r.get("source_binding"), dict) else {}
            model_key = sb.get("model_sha256") or rid.split("/", 1)[-1]
            prev = import_owners.get(ir_imp_sha)
            if prev is None:
                import_owners[ir_imp_sha] = (rid, model_key)
            elif prev[1] != model_key:
                hard_errs.append(f"duplicate_ir0_import_across_distinct_models:{prev[0]}")

        if any("hygiene_" in e for e in hard_errs):
            bad_hygiene.append(rid)
        if hard_errs:
            row_errors.append({"id": rid, "reasons": hard_errs})
            failed_ids.add(rid)
        elif r.get("status") != "ok":
            failed_ids.add(rid)
        if unqual_errs:
            unqualified_entries.append({"id": rid, "reasons": unqual_errs})

    structural_ok = (
        not parse_errors
        and not duplicates
        and not missing
        and not extra
        and len(profiles) == 1
        and (expected_profile is None or profiles == {expected_profile})
        and len(modes) == 1
        and (expected_mode is None or modes == {expected_mode})
        and len(tool_digests) == 1
        and not unraisable_rows
        and not bad_hygiene
        and not row_errors
        and not failed_ids
    )
    if not structural_ok:
        qual_status = "failed"
    elif unqualified_entries:
        qual_status = "legacy_diagnostic_unqualified"
    else:
        qual_status = "verified"

    summary = {
        "total_expected": len(expected_ids),
        "total_rows": len(rows),
        "unique_ids": len(seen_ids),
        "profiles": sorted(profiles),
        "modes": sorted(modes),
        "distinct_tool_sets": len(tool_digests),
        "parse_errors": parse_errors,
        "duplicates": sorted(set(duplicates)),
        "missing": missing,
        "extra": extra,
        "refusal_ids": refusal_ids,
        "agreement_counts": dict(Counter(r.get("agreement", "none") for r in rows)),
        "status_counts": dict(Counter(r.get("status", "missing_status") for r in rows)),
        "opt_outcome_counts": dict(Counter(r.get("opt_outcome", "none") for r in rows)),
        "ir_status_counts": dict(Counter((r.get("ir_check") or {}).get("status", "none") for r in rows)),
        "unraisable_ids": [r["id"] for r in unraisable_rows],
        "bad_hygiene_ids": sorted(set(bad_hygiene)),
        "row_errors": row_errors,
        "unqualified_ids": [e["id"] for e in unqualified_entries],
        "unqualified_entries": unqualified_entries,
        "failed_count": len(failed_ids),
        "structural_ok": structural_ok,
        "qualification_status": qual_status,
        "ok": qual_status == "verified",
    }
    return summary, rows


def work(names, profile, mode, lines, lock, run_ir_checks, ir_timeout, tools_prov):
    warnings.simplefilter("ignore")
    graphs = {n: (g, d) for n, g, d in population()}
    while True:
        with lock:
            name = names.pop(0) if names else None
        if name is None:
            return
        row = _evaluate_one(
            name,
            *graphs[name],
            profile,
            mode,
            run_ir_checks=run_ir_checks,
            ir_timeout=ir_timeout,
            tools_prov=tools_prov,
        )
        with lock, open(lines, "a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("mini", "ref"))
    parser.add_argument("--mode", choices=("mandatory", "selected", "merge"))
    parser.add_argument("--report", required=True, help="JSON lines, one for each graph.")
    parser.add_argument("--jobs", type=int, default=min(4, max(1, (os.cpu_count() or 1) // 2)))
    parser.add_argument("--names", help="File with graph names. Local diagnostic subset. Qualification omits this option.")
    parser.add_argument("--skip-ir-checks", action="store_true", help="Skip direct TSPC_IR_CHECK stages (recorded as not_run).")
    parser.add_argument("--ir-timeout", type=int, default=30, help="Per-stage timeout seconds for native IR tools.")
    parser.add_argument("--merge-shards", nargs="+", help="Merge and verify disjoint shard JSONL reports into --report.")
    parser.add_argument("--verify-report", help="Verify an existing JSONL report without executing graphs.")
    parser.add_argument("--summary-out", help="Optional path to write JSON summary.")
    parser.add_argument("--expected-profile", choices=("mini", "ref"), help="Require exact profile in --merge-shards/--verify-report.")
    parser.add_argument("--expected-mode", choices=("mandatory", "selected", "merge"), help="Require exact mode in --merge-shards/--verify-report.")
    parser.add_argument("--expected-tool-sha256", help="JSON file pinning all 4 required tool SHA-256 digests.")
    parser.add_argument("--expected-source-manifest", help="JSON file mapping each ID to its predeclared source_binding dict.")
    parser.add_argument("--write-source-manifest", help="Write predeclared source_binding manifest for selected population and exit.")
    parser.add_argument("--allow-legacy-diagnostic", action="store_true", help="Classify valid legacy rows without full binding as legacy_diagnostic_unqualified.")
    args = parser.parse_args()

    pop_rows = population()
    wanted = [n for n, _, _ in pop_rows]
    if args.names:
        chosen = Path(args.names).read_text(encoding="utf-8").split()
        assert chosen and len(chosen) == len(set(chosen)), "empty or duplicate names in --names"
        assert set(chosen) <= set(wanted), set(chosen) - set(wanted)
        wanted = [n for n in wanted if n in set(chosen)]

    if args.write_source_manifest:
        wanted_set = set(wanted)
        manifest = build_expected_manifest([r for r in pop_rows if r[0] in wanted_set])
        Path(args.write_source_manifest).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(len(manifest), "source bindings written to", args.write_source_manifest)
        sys.exit(0)

    if args.merge_shards or args.verify_report:
        sources = args.merge_shards if args.merge_shards else [args.verify_report]
        exp_tools = json.loads(Path(args.expected_tool_sha256).read_text(encoding="utf-8")) if args.expected_tool_sha256 else None
        exp_manifest = json.loads(Path(args.expected_source_manifest).read_text(encoding="utf-8")) if args.expected_source_manifest else None
        summary, rows = verify_and_merge_reports(
            sources,
            wanted,
            require_ir_checks=not args.skip_ir_checks,
            expected_profile=args.expected_profile,
            expected_mode=args.expected_mode,
            expected_tool_sha256=exp_tools,
            expected_source_manifest=exp_manifest,
            allow_legacy_diagnostic=args.allow_legacy_diagnostic,
        )
        if args.merge_shards:
            with open(args.report, "w", encoding="utf-8") as out:
                for r in rows:
                    out.write(json.dumps(r) + "\n")
        if args.summary_out:
            Path(args.summary_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        sys.exit(0 if summary["ok"] else 1)

    if not args.profile or not args.mode:
        parser.error("--profile and --mode are required unless --merge-shards or --verify-report is used")

    tools_prov = collect_tool_provenance()
    Path(args.report).write_text("", encoding="utf-8")
    context = get_context("spawn")
    worker_rcs = []
    with context.Manager() as manager:
        names, lock = manager.list(wanted), manager.Lock()
        target = partial(
            work,
            names,
            args.profile,
            args.mode,
            args.report,
            lock,
            not args.skip_ir_checks,
            args.ir_timeout,
            tools_prov,
        )
        workers = [context.Process(target=target) for _ in range(args.jobs)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
            worker_rcs.append(w.exitcode)

    wanted_set = set(wanted)
    expected_manifest = build_expected_manifest([r for r in pop_rows if r[0] in wanted_set])
    summary, _ = verify_and_merge_reports(
        [args.report],
        wanted,
        require_ir_checks=not args.skip_ir_checks,
        expected_profile=args.profile,
        expected_mode=args.mode,
        expected_tool_sha256={k: v["sha256"] for k, v in tools_prov.items()},
        expected_source_manifest=expected_manifest,
    )
    summary["worker_exitcodes"] = worker_rcs
    summary["tool_provenance"] = tools_prov
    if any(rc != 0 for rc in worker_rcs):
        summary["ok"] = False
    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        summary["total_rows"],
        "of",
        summary["total_expected"],
        summary["agreement_counts"],
        "status=",
        summary["status_counts"],
        "opt=",
        summary["opt_outcome_counts"],
        "worker_rcs=",
        worker_rcs,
    )
    assert summary["ok"], json.dumps(summary, indent=2)[:2000]


if __name__ == "__main__":
    main()
