#!/usr/bin/env python3
"""Performance comparison verifier against the rebuilt incumbent revision (4aea5c1)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import dataclasses
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import resource
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Sequence

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
_IMPORT_CWD = Path.cwd().resolve()
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from tspc_layout import candidate_site_root, is_source_root, native_source_root  # noqa: E402
if is_source_root(ROOT) and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _candidate_site() -> Path:
    return candidate_site_root(TESTS, resolve_empty_path_as=_IMPORT_CWD)

import compiler_device_execution as d  # noqa: E402
import onnx_generated_dags  # noqa: E402
from compiler_onnx_import_check import model, tensor  # noqa: E402
from tspc import perf_metrics  # noqa: E402
from tspc import machine, runtime, step_args, tile_interp  # noqa: E402
from opentsp_models import spec  # noqa: E402


DEFAULT_INCUMBENT_DIRS = tuple(p for p in os.environ.get("TSPC_Q7_INCUMBENT_BINS", "").split(os.pathsep) if p)

DEFAULT_INCUMBENT_SITE_DIRS = tuple(p for p in os.environ.get("TSPC_Q7_INCUMBENT_SITES", "").split(os.pathsep) if p)

INCUMBENT_TENSOR_PY_SHA256 = "c5ec440d0a4b21a2e806860a08efea24d67de4da0d4d6c1ca223a2537937a6d0"
INCUMBENT_COMMIT = "4aea5c1751d9ffda6b2c7504fdfe7233a0bb411d"


def _file_sha256(path: Path) -> str:
    hsh = sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            hsh.update(chunk)
    return hsh.hexdigest()


def resolve_incumbent(args, cohorts: dict) -> dict:
    """Verify 4aea5c1 binaries, selftest-links, and authentic 4aea5c1 Python site."""
    cand_dir = getattr(args, "incumbent_dir", "") or os.environ.get("TSPC_Q7_INCUMBENT_BIN")
    chosen = None
    if cand_dir:
        p = Path(cand_dir)
        if p.is_dir():
            chosen = p
    if chosen is None:
        for raw in DEFAULT_INCUMBENT_DIRS:
            p = Path(raw)
            if p.is_dir():
                chosen = p
                break
    assert chosen is not None, (
        "Incumbent 4aea5c1 binaries not found; pass --incumbent-dir or set TSPC_Q7_INCUMBENT_BIN"
    )
    bins = {
        "driver": chosen / "tspc-import",
        "opt": chosen / "tspc-opt",
        "sched": chosen / "tspc-sched",
    }
    expected_sha = cohorts["incumbent"]["sha256"]
    for b in bins.values():
        assert b.is_file(), f"missing incumbent binary {b}"
    actual = {
        "tspc-import": _file_sha256(bins["driver"]),
        "tspc-opt": _file_sha256(bins["opt"]),
        "tspc-sched": _file_sha256(bins["sched"]),
    }
    for name, exp in expected_sha.items():
        assert actual[name] == exp, f"incumbent {name} sha256 mismatch: {actual[name]} != {exp}"

    link = subprocess.run([str(bins["sched"]), "--selftest-links"], capture_output=True, text=True)
    assert link.returncode == 0, f"incumbent selftest-links failed: {link.stderr}"

    site_dir = getattr(args, "incumbent_site", "") or os.environ.get("TSPC_Q7_INCUMBENT_SITE")
    site_path = Path(site_dir) if site_dir else None
    if site_path is None or not (site_path / "tspc" / "tensor.py").is_file():
        site_path = None
        for raw in DEFAULT_INCUMBENT_SITE_DIRS:
            p = Path(raw)
            if (p / "tspc" / "tensor.py").is_file():
                site_path = p
                break
    assert site_path is not None and (site_path / "tspc" / "tensor.py").is_file(), (
        "Incumbent 4aea5c1 Python site not found; pass --incumbent-site or set TSPC_Q7_INCUMBENT_SITE"
    )
    tensor_sha = _file_sha256(site_path / "tspc" / "tensor.py")
    assert tensor_sha == INCUMBENT_TENSOR_PY_SHA256, (
        f"incumbent tspc/tensor.py sha256 mismatch: {tensor_sha} != {INCUMBENT_TENSOR_PY_SHA256}"
    )
    return {**bins, "sha256": actual, "site": site_path, "tensor_py_sha256": tensor_sha}


def _run_timed(cmd: list[str], stdin_bytes: bytes | None = None, *, env: dict | None = None) -> tuple[int, bytes, str, float, int]:
    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-v", *cmd], input=stdin_bytes, capture_output=True, env=env)
    dt = time.perf_counter() - t0
    rss_kb = 0
    err = proc.stderr.decode(errors="replace")
    for line in err.splitlines():
        if "Maximum resident set size" in line:
            try:
                rss_kb = int(line.split(":")[-1].strip())
            except ValueError:
                pass
    return proc.returncode, proc.stdout, err.split("\tCommand being timed")[0].strip(), dt, rss_kb


def _make_pipeline_mlir(n_matvecs: int, heavy: bool) -> bytes:
    lines = [
        "module {",
        f'  tsp_tile.resident @w : tensor<{n_matvecs * 16}x16xi8> role "weight" arg 0',
        "  func.func @tile(%x: vector<16xi8>) -> vector<16xi32> {",
    ]
    for i in range(n_matvecs):
        lines.append(
            f"    %m{i} = tsp_tile.matvec @w[{i * 16} len 16, 0 len 16], %x : vector<16xi8> -> vector<16xi32>"
        )
        if heavy and i < n_matvecs // 4:
            prev = f"%m{i}"
            for k in range(6):
                nxt = f"%e{i}_{k}"
                lines.append(f"    {nxt} = arith.addi {prev}, %m{i} : vector<16xi32>")
                prev = nxt
            lines.append(f"    %u{i} = arith.addi {prev}, %m{i} : vector<16xi32>")
        else:
            lines.append(f"    %u{i} = arith.addi %m{i}, %m{i} : vector<16xi32>")
    for i in range(1, n_matvecs):
        lhs = "%u0" if i == 1 else f"%s{i - 1}"
        lines.append(f"    %s{i} = arith.addi {lhs}, %u{i} : vector<16xi32>")
    lines.append(f"    return %s{n_matvecs - 1} : vector<16xi32>")
    lines.append("  }")
    lines.append("}")
    return ("\n".join(lines) + "\n").encode()


def _transformer_specs(cfg_dict: dict, layers: int, rows: int, slots: int) -> tuple[bytes, list]:
    from opentsp_models import transformer
    from tspc import fx

    with TemporaryDirectory(prefix="tspc-perf-cfg-") as td:
        (Path(td) / "config.json").write_text(json.dumps(cfg_dict))
        s = dataclasses.replace(spec.from_hf(td), layers=layers)
    pages = slots // 16
    dec = transformer.Step(s, rows, pages, slots)
    specs = transformer.arg_specs(s, rows, pages, slots)
    l0 = fx.module(dec, specs, fx.dummy_args(specs)).encode()
    return l0, specs


def _hybrid_specs(cfg_dict: dict, rows: int, slots: int, state_slots: int) -> tuple[bytes, list]:
    import torch
    from opentsp_models import qwen3_5 as Q
    from tspc import fx
    from tspc.quantization import QuantizationSpec

    cfg = Q.Config(cfg_dict)
    precision = QuantizationSpec(
        version=2, group_size=16, activation="dynamic_symmetric_per_row", activation_scaling="square_rsqrt_f32"
    )
    step = Q.Step(
        cfg, rows, slots // 16, slots, state_slots,
        quantization=precision, precision_exceptions={"wte": "f16"},
        input_mode="token_ids", context_bound=48, vocab_argmax=True,
    )
    types = {"f32": torch.float32, "f16": torch.float16, "i8": torch.int8, "i32": torch.int32}
    args = [torch.empty(shape, device="meta", dtype=types[t]) for _, shape, t, _ in step.specs]
    return fx.module(step, step.specs, args).encode(), step.specs


def _build_transformer_l0(cfg_dict: dict, layers: int, rows: int, slots: int) -> bytes:
    return _transformer_specs(cfg_dict, layers, rows, slots)[0]


def _build_hybrid_l0(cfg_dict: dict, rows: int, slots: int, state_slots: int) -> bytes:
    return _hybrid_specs(cfg_dict, rows, slots, state_slots)[0]


def _build_unfamiliar_onnx() -> tuple[bytes, dict, dict]:
    rng = np.random.default_rng(707)
    x_val = rng.normal(0.0, 0.5, (2, 37)).astype(np.float32)
    g_val = rng.normal(1.0, 0.1, (1, 37)).astype(np.float32)
    w_val = rng.normal(0.0, 0.2, (37, 19)).astype(np.float32)
    b_val = rng.normal(0.0, 0.1, (1, 19)).astype(np.float32)
    eps = np.array([1e-5], dtype=np.float32)
    two = np.array([2.0], dtype=np.float32)
    three = np.array([3.0], dtype=np.float32)

    g = model(
        [
            h.make_node("Add", ["c2", "c3"], ["k5"]),
            h.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
            h.make_node("Transpose", ["xt"], ["xid"], perm=[1, 0]),
            h.make_node("Mul", ["xid", "xid"], ["xsq"]),
            h.make_node("ReduceMean", ["xsq", "rm_axes"], ["mean"], keepdims=1),
            h.make_node("Add", ["mean", "eps"], ["meps"]),
            h.make_node("Sqrt", ["meps"], ["rms"]),
            h.make_node("Div", ["xid", "rms"], ["normed"]),
            h.make_node("Mul", ["normed", "gamma"], ["scaled"]),
            h.make_node("MatMul", ["scaled", "w"], ["proj1"]),
            h.make_node("MatMul", ["scaled", "w"], ["proj2"]),
            h.make_node("Add", ["proj1", "bias"], ["lin1"]),
            h.make_node("Add", ["proj2", "bias"], ["lin2"]),
            h.make_node("Sigmoid", ["lin1"], ["sig"]),
            h.make_node("Mul", ["lin1", "sig"], ["swish"]),
            h.make_node("Add", ["swish", "lin2"], ["out_sum"]),
        ],
        [
            tensor("x", [2, 37], T.FLOAT),
            tensor("gamma", [1, 37], T.FLOAT),
            tensor("w", [37, 19], T.FLOAT),
            tensor("bias", [1, 19], T.FLOAT),
        ],
        [tensor("out_sum", [2, 19], T.FLOAT), tensor("proj1", [2, 19], T.FLOAT)],
        [
            nh.from_array(np.array([1], dtype=np.int64), "rm_axes"),
            nh.from_array(eps, "eps"),
            nh.from_array(two, "c2"),
            nh.from_array(three, "c3"),
        ],
        version=18,
    )
    feeds = {"x": x_val, "gamma": g_val, "w": w_val, "bias": b_val}
    ref_vals = ReferenceEvaluator(g).run(None, feeds)
    return g.SerializeToString(deterministic=True), feeds, {"out_sum": ref_vals[0], "proj1": ref_vals[1]}


def _build_redundant_onnx() -> tuple[bytes, dict, dict]:
    rng = np.random.default_rng(709)
    x_val = rng.normal(0.0, 0.5, (4, 64)).astype(np.float32)
    w_val = rng.normal(0.0, 0.2, (64, 64)).astype(np.float32)
    g = model(
        [
            h.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
            h.make_node("Transpose", ["xt"], ["xid"], perm=[1, 0]),
            h.make_node("MatMul", ["xid", "w"], ["p1"]),
            h.make_node("MatMul", ["xid", "w"], ["p2"]),
            h.make_node("Add", ["p1", "p2"], ["s1"]),
            h.make_node("Mul", ["s1", "xid"], ["y"]),
        ],
        [tensor("x", [4, 64], T.FLOAT)],
        [tensor("y", [4, 64], T.FLOAT)],
        [nh.from_array(w_val, "w")],
        version=18,
    )
    feeds = {"x": x_val}
    ref_vals = ReferenceEvaluator(g).run(None, feeds)
    return g.SerializeToString(deterministic=True), feeds, {"y": ref_vals[0]}


def _compare_f32(_, actual, ref):
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5, equal_nan=True)


K_EXEC = 4  # consecutive measured invocations of every deployment


def _residents(specs: list, seed: int = 7021) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for name, shp, dt, role in specs:
        if role == "state":
            out[name] = np.zeros(shp, dtype=np.dtype({"f32": "f4", "f16": "f2", "i8": "i1"}[dt]))
        elif role == "weight" and dt == "i8":
            out[name] = rng.integers(-8, 8, size=shp, dtype=np.int8)
        elif role == "weight":
            out[name] = rng.normal(0, 0.02, shp).astype(np.float16 if dt == "f16" else np.float32)
    return out


def _token_args(specs: list, token: int, seed: int = 7021) -> dict:
    """Runtime arguments of token `token` of one request per row: row r owns KV page r and state slot r."""
    rng = np.random.default_rng([seed, token])
    out = {}
    for name, shp, dt, role in specs:
        if role in ("weight", "state"):
            continue
        rows = np.arange(shp[0])
        if name == "slots":
            out[name] = (16 * rows + token).astype(np.int32)
        elif name in ("sslots", "state_slots"):
            out[name] = rows.astype(np.int32)
        elif name == "tables":
            out[name] = np.zeros(shp, dtype=np.int32)
            out[name][:, 0] = rows
        elif name == "lens":
            out[name] = np.full(shp, token + 1, dtype=np.int32)
        elif name == "pos":
            out[name] = np.full(shp, token, dtype=np.int32)
        elif name == "token_ids":
            out[name] = ((1 + rows + 5 * token) % 16).astype(np.int32)
        elif dt in ("f16", "f32"):
            out[name] = rng.normal(0, 0.05, shp).astype(np.float16 if dt == "f16" else np.float32)
        else:
            raise ValueError(f"no input rule for {name}: {dt}")
    slots = next((shp[0] for name, shp, *_ in specs if name.endswith("_kpool")), None)
    if slots is not None:
        assert int(out["slots"].max()) < slots and len(set(out["slots"])) == len(out["slots"]), "incoherent KV slots"
        assert token < 16, "one page per request"
    return out


def _run_system_on_iss(
    man_path: Path, l1_bytes: bytes, specs: list, prof: str, ots_asm: str, seed: int = 7021, reference: bool = False
) -> dict:
    """Generate K_EXEC tokens. Returns outputs, every state pool after each token, and cycles.

    With `reference`, L1's interpreter runs next to the device, and outputs and state must equal its bytes.
    """
    machine.use(prof)
    vl = int(machine.get().vlanes)
    l1_text = l1_bytes.decode()
    base = _residents(specs, seed)
    desc = step_args.arg_listing(l1_text)
    residents = step_args.residents(specs, {**base, **_token_args(specs, 0, seed)}, vl, l1_text=l1_text)
    rt = runtime.Runtime(json.loads(man_path.read_text()), {k: v.copy() for k, v in residents.items()}, ots_asm)
    ref_state = {k: v.copy() for k, v in residents.items()}
    outputs, states, cycles = [], [], []
    try:
        for token in range(K_EXEC):
            args = {**base, **_token_args(specs, token, seed)}
            la = step_args.l1_args(desc, args, vl, lambda row, n=token + 1: [16 * row + k for k in range(n)])
            outs, cyc = rt.step(la, [int(x) for x in args["slots"]])
            pools = rt.pools()
            if reference:
                want = tile_interp.run(l1_text, ref_state, la)
                assert [np.asarray(v).tobytes() for v in outs] == [np.asarray(v).tobytes() for v in want], "output"
                assert pools and all(pools[k].tobytes() == ref_state[k].tobytes() for k in pools), "state"
            outputs.append([np.asarray(v).copy() for v in outs])
            states.append({k: v.copy() for k, v in pools.items()})
            cycles.append(int(cyc))
    finally:
        rt.close()
    return {"outputs": outputs, "states": states, "cycles": cycles,
            "resident_bytes": sum(int(np.asarray(v).nbytes) for v in residents.values())}


def _pipeline_rows(n_matvecs: int, heavy: bool) -> np.ndarray:
    return np.where(np.arange(n_matvecs) < (n_matvecs // 4 if heavy else 0), 8, 2)


def _run_pipeline_on_iss(man_path: Path, n_matvecs: int, heavy: bool, prof: str, ots_asm: str) -> dict:
    """Distinct int8 inputs against the matrix-vector sums computed here."""
    machine.use(prof)
    rng = np.random.default_rng(7031)
    w = rng.integers(-128, 128, (n_matvecs * 16, 16), dtype=np.int8)
    rt = runtime.Runtime(json.loads(man_path.read_text()), {"w": w}, ots_asm)
    outputs, cycles = [], []
    try:
        for _ in range(K_EXEC):
            x = rng.integers(-128, 128, 16, dtype=np.int8)
            (got,), cyc = rt.step([x], [None])
            want = ((w.astype(np.int64) @ x).reshape(n_matvecs, 16) * _pipeline_rows(n_matvecs, heavy)[:, None]).sum(0)
            assert np.asarray(got).tobytes() == want.astype(np.int32).tobytes(), "pipeline result"
            outputs.append([np.asarray(got).copy()])
            cycles.append(int(cyc))
    finally:
        rt.close()
    return {"outputs": outputs, "states": [], "cycles": cycles, "resident_bytes": int(w.nbytes)}


@dataclasses.dataclass(frozen=True)
class RunExpectation:
    """Externally fixed step/output/state expectations for a paired ISS run."""
    steps: int
    expect_state: bool
    state_pool_names: tuple[str, ...] | None = None
    output_count: int | None = None
    output_dtypes: tuple[str, ...] | None = None
    state_dtypes: dict[str, str] | None = None


_SPEC_NUMPY_DTYPES = {"f32": "float32", "f16": "float16", "i8": "int8", "i32": "int32", "i1": "bool"}


def _run_expectation_from_case(case: dict, source: dict) -> RunExpectation:
    """Derive typed expectations purely from externally fixed fixture metadata."""
    kind = case["kind"]
    if kind == "pipeline_mlir":
        return RunExpectation(
            steps=K_EXEC,
            expect_state=False,
            state_pool_names=(),
            output_count=1,
            output_dtypes=("int32",),
            state_dtypes={},
        )
    if kind in ("transformer_system", "hybrid_system"):
        specs = source["specs"]
        state_items = [(name, dt) for name, _, dt, role in specs if role == "state"]
        state_names = tuple(sorted(name for name, _ in state_items))
        state_dtypes = {name: _SPEC_NUMPY_DTYPES[dt] for name, dt in state_items}
        return RunExpectation(
            steps=K_EXEC,
            expect_state=bool(state_names),
            state_pool_names=state_names,
            state_dtypes=state_dtypes,
        )
    raise ValueError(f"unsupported run-comparison kind {kind!r}")


def _assert_outputs_match(
    inc_outs: Sequence[np.ndarray],
    cand_outs: Sequence[np.ndarray],
    *,
    label: str = "outputs",
    expected_dtypes: Sequence[str] | None = None,
) -> None:
    assert isinstance(inc_outs, (list, tuple)) and isinstance(cand_outs, (list, tuple)), (
        f"{label} must be ordered sequences"
    )
    assert len(inc_outs) == len(cand_outs), f"{label} count mismatch: {len(inc_outs)} != {len(cand_outs)}"
    if expected_dtypes is not None:
        assert len(expected_dtypes) == len(inc_outs), (
            f"{label} expected dtype count mismatch: {len(expected_dtypes)} != {len(inc_outs)}"
        )
    for idx, (o_inc, o_cand) in enumerate(zip(inc_outs, cand_outs, strict=True)):
        a_inc = np.asarray(o_inc)
        a_cand = np.asarray(o_cand)
        assert a_inc.dtype.kind != "O" and a_cand.dtype.kind != "O", f"{label}[{idx}] object dtype forbidden"
        assert a_cand.dtype == a_inc.dtype, f"{label}[{idx}] dtype mismatch: {a_cand.dtype} != {a_inc.dtype}"
        if expected_dtypes is not None:
            want_dt = np.dtype(expected_dtypes[idx])
            assert a_inc.dtype == want_dt and a_cand.dtype == want_dt, (
                f"{label}[{idx}] dtype {a_inc.dtype}/{a_cand.dtype} != expected {want_dt}"
            )
        assert a_cand.shape == a_inc.shape, f"{label}[{idx}] shape mismatch: {a_cand.shape} != {a_inc.shape}"
        if np.issubdtype(a_inc.dtype, np.integer) or a_inc.dtype == np.bool_:
            np.testing.assert_array_equal(a_cand, a_inc)
        elif np.issubdtype(a_inc.dtype, np.complexfloating):
            np.testing.assert_allclose(a_cand, a_inc, rtol=1e-4, atol=1e-5, equal_nan=True)
        elif np.issubdtype(a_inc.dtype, np.floating) and a_inc.dtype.itemsize > 4:
            np.testing.assert_allclose(a_cand, a_inc, rtol=1e-4, atol=1e-5, equal_nan=True)
        else:
            np.testing.assert_allclose(a_cand.astype(np.float32), a_inc.astype(np.float32), rtol=1e-4, atol=1e-5, equal_nan=True)


def _assert_runs_match(inc: dict, cand: dict, *, expected: RunExpectation | None = None) -> None:
    """Every token's outputs within the policy, and the same state pools and resident weights on both sides."""
    want_steps = int(expected.steps) if expected is not None else K_EXEC
    assert want_steps >= 1, f"invalid expected step count {want_steps}"
    if expected is not None:
        if not expected.expect_state:
            assert not expected.state_pool_names, "stateless expectation must not declare state_pool_names"
            assert not expected.state_dtypes, "stateless expectation must not declare state_dtypes"
        elif expected.state_pool_names is not None and expected.state_dtypes is not None:
            assert set(expected.state_pool_names) == set(expected.state_dtypes.keys()), (
                f"expectation state_dtypes keys {sorted(expected.state_dtypes.keys())} != "
                f"state_pool_names {sorted(expected.state_pool_names)}"
            )

    inc_outs = inc["outputs"]
    cand_outs = cand["outputs"]
    assert isinstance(inc_outs, (list, tuple)) and isinstance(cand_outs, (list, tuple)), (
        "outputs history must be an ordered sequence"
    )
    assert len(inc_outs) == len(cand_outs) == want_steps, (
        f"output step count mismatch: inc={len(inc_outs)} cand={len(cand_outs)} expected={want_steps}"
    )
    if "cycles" in inc or "cycles" in cand:
        inc_cyc = inc.get("cycles")
        cand_cyc = cand.get("cycles")
        assert isinstance(inc_cyc, (list, tuple)) and isinstance(cand_cyc, (list, tuple)), (
            "cycles history must be an ordered sequence"
        )
        assert len(inc_cyc) == len(cand_cyc) == want_steps, (
            f"cycles step count mismatch: inc={len(inc_cyc)} cand={len(cand_cyc)} expected={want_steps}"
        )
        for side_name, seq in (("inc", inc_cyc), ("cand", cand_cyc)):
            for c_idx, c_val in enumerate(seq):
                assert type(c_val) is int and c_val > 0, (
                    f"{side_name} cycles[{c_idx}] must be positive int, got {c_val!r}"
                )

    out_dtypes = expected.output_dtypes if expected is not None else None
    for step_idx, (a, b) in enumerate(zip(inc_outs, cand_outs, strict=True)):
        if expected is not None and expected.output_count is not None:
            assert len(a) == expected.output_count and len(b) == expected.output_count, (
                f"step {step_idx} output count mismatch: inc={len(a)} cand={len(b)} expected={expected.output_count}"
            )
        _assert_outputs_match(a, b, label=f"outputs[{step_idx}]", expected_dtypes=out_dtypes)

    inc_states = inc["states"]
    cand_states = cand["states"]
    assert isinstance(inc_states, (list, tuple)) and isinstance(cand_states, (list, tuple)), (
        "state history must be an ordered sequence"
    )
    assert len(inc_states) == len(cand_states), (
        f"state step count mismatch: inc={len(inc_states)} cand={len(cand_states)}"
    )

    want_keys: set[str] | None = None
    if expected is not None:
        if expected.expect_state:
            assert len(inc_states) == want_steps, (
                f"stateful run state step count {len(inc_states)} != expected {want_steps}"
            )
            if expected.state_pool_names is not None:
                assert len(expected.state_pool_names) > 0, "stateful expectation requires non-empty state_pool_names"
                want_keys = set(expected.state_pool_names)
        else:
            assert len(inc_states) == 0 and len(cand_states) == 0, (
                f"stateless run unexpectedly contains state steps: inc={len(inc_states)} cand={len(cand_states)}"
            )
    else:
        if inc.get("expect_state") or cand.get("expect_state"):
            assert len(inc_states) == want_steps, (
                f"stateful run state step count {len(inc_states)} != expected {want_steps}"
            )
        elif len(inc_states) != 0:
            assert len(inc_states) == want_steps, (
                f"state step count {len(inc_states)} != expected {want_steps}"
            )

    baseline_keys: set[str] | None = want_keys
    for step_idx, (a, b) in enumerate(zip(inc_states, cand_states, strict=True)):
        assert isinstance(a, dict) and isinstance(b, dict), f"states[{step_idx}] must be dicts"
        assert a and b, f"states[{step_idx}] must not be empty"
        assert a.keys() == b.keys(), "state pools"
        if baseline_keys is None:
            baseline_keys = set(a.keys())
        else:
            assert set(a.keys()) == baseline_keys, (
                f"states[{step_idx}] keys {sorted(a.keys())} != expected {sorted(baseline_keys)}"
            )
        sorted_keys = sorted(a.keys())
        state_dtypes = (
            [expected.state_dtypes[k] for k in sorted_keys]
            if expected is not None and expected.state_dtypes is not None
            else None
        )
        _assert_outputs_match(
            [a[k] for k in sorted_keys],
            [b[k] for k in sorted_keys],
            label=f"states[{step_idx}]",
            expected_dtypes=state_dtypes,
        )
    inc_res = inc["resident_bytes"]
    cand_res = cand["resident_bytes"]
    assert type(inc_res) is int and type(cand_res) is int and inc_res >= 0 and cand_res >= 0, (
        f"resident_bytes must be non-negative int, got inc={inc_res!r} cand={cand_res!r}"
    )
    assert cand_res == inc_res, "resident weights"


def _record_run(analyzed: dict, run: dict, rows: int, clock_hz: float) -> None:
    """Add what the ISS measured. Work is counted over consecutive invocations: no program here overlaps two."""
    cycles = run["cycles"]
    analyzed["iss_cycles"] = cycles[0]
    analyzed["iss_multi_run_cycles"] = cycles
    analyzed["schedule_end"] = cycles[0]
    analyzed["steady_work_per_device_s"] = (
        float(len(cycles) * rows) / (float(analyzed["chips"]) * (float(sum(cycles)) / clock_hz))
    )
    analyzed["rows"] = rows
    analyzed["resident_bytes"] = run["resident_bytes"]
    hsh = sha256()
    def _feed_bytes(tag: bytes, payload: bytes) -> None:
        hsh.update(tag + struct.pack("<Q", len(payload)) + payload)

    hsh.update(struct.pack("<Q", len(run["outputs"])))
    for step in run["outputs"]:
        hsh.update(struct.pack("<Q", len(step)))
        for value in step:
            arr = np.asarray(value)
            _feed_bytes(b"OD", str(arr.dtype).encode("utf-8"))
            _feed_bytes(b"OS", json.dumps(list(arr.shape)).encode("utf-8"))
            _feed_bytes(b"OV", arr.tobytes())
    hsh.update(struct.pack("<Q", len(run["states"])))
    for state in run["states"]:
        keys = sorted(state)
        hsh.update(struct.pack("<Q", len(keys)))
        for key in keys:
            arr = np.asarray(state[key])
            _feed_bytes(b"SK", key.encode("utf-8"))
            _feed_bytes(b"SD", str(arr.dtype).encode("utf-8"))
            _feed_bytes(b"SS", json.dumps(list(arr.shape)).encode("utf-8"))
            _feed_bytes(b"SV", arr.tobytes())
    analyzed["result_sha256"] = hsh.hexdigest()


# Paths, times and host measurements vary between two compilations of one program. Nothing else may.
_VARYING = {"timing", "ots", "work_dir", "compile_seconds", "elapsed_s", "peak_rss_kb"}
_VARYING_TIMING = {"page_cut_s", "page_plan_s", "parse_s", "schedule_s", "total_s", "peak_rss_kb"}
_RANDOM_DIR_RE = re.compile(r"^(artifacts|graph)-[a-z0-9_]{8}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _normalized(value):
    if isinstance(value, dict):
        return {k: _normalized(v) for k, v in value.items() if k not in _VARYING}
    return [_normalized(v) for v in value] if isinstance(value, list) else value


def _bytes_sha256(data: bytes) -> str:
    return sha256(data).hexdigest()


def _canonical_json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _strict_json_loads(raw: bytes | str, *, context: str):
    def _reject_dup_keys(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r} in {context}")
            out[k] = v
        return out

    def _reject_constant(token: str):
        raise ValueError(f"non-standard JSON constant {token!r} in {context}")

    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, object_pairs_hook=_reject_dup_keys, parse_constant=_reject_constant)


def _seal_deployment(data: dict) -> str:
    return _bytes_sha256(_canonical_json_bytes({k: v for k, v in data.items() if k != "contract_sha256"}))


def _safe_rel_path(root: Path, base: Path, rel: str, *, require_file: bool = True) -> Path:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel or rel.startswith("/"):
        raise ValueError(f"invalid relative artifact path: {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"non-canonical or escaping artifact path: {rel!r}")
    root_res = root.resolve()
    cur = base
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink forbidden in artifact tree: {rel!r}")
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_res):
        raise ValueError(f"artifact path escapes root: {rel!r}")
    if require_file and not resolved.is_file():
        raise ValueError(f"missing artifact file referenced as {rel!r}")
    return resolved


def _deployment_referenced_paths(dep: dict) -> list[str]:
    refs: list[str] = []
    artifacts = dep.get("artifacts")
    if isinstance(artifacts, dict):
        refs.extend(artifacts.keys())
    for key in ("topology", "source", "normalized", "execution_record", "optimized_failure"):
        val = dep.get(key)
        if isinstance(val, str):
            refs.append(val)
    templates = dep.get("templates")
    if isinstance(templates, dict):
        for tmpl in templates.values():
            if isinstance(tmpl, dict):
                for key in ("system_manifest", "l1_mlir", "stage_plan"):
                    val = tmpl.get(key)
                    if isinstance(val, str):
                        refs.append(val)
    nodes = dep.get("nodes")
    if isinstance(nodes, list):
        for node in nodes:
            if isinstance(node, dict):
                for key in ("deployment", "source"):
                    val = node.get(key)
                    if isinstance(val, str):
                        refs.append(val)
    return refs


def _verify_and_build_bijection(root: Path) -> tuple[list[Path], dict[Path, dict[str, str]], dict[Path, dict[str, str]]]:
    """Walk `root` without following symlinks, verify raw tree hygiene, and build exact per-parent random-dir bijections."""
    files: list[Path] = []
    dirs: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for dname in sorted(dirnames):
            cand = dp / dname
            if cand.is_symlink():
                raise ValueError(f"symlink directory forbidden in artifact tree: {cand.relative_to(root).as_posix()}")
            dirs.append(cand)
        for fname in sorted(filenames):
            cand = dp / fname
            if cand.is_symlink():
                raise ValueError(f"symlink file forbidden in artifact tree: {cand.relative_to(root).as_posix()}")
            if not cand.is_file():
                raise ValueError(f"non-regular file forbidden in artifact tree: {cand.relative_to(root).as_posix()}")
            files.append(cand)

    dep_files = sorted((p for p in files if p.name == "deployment.json"), key=lambda p: len(p.parts), reverse=True)
    dep_by_parent = {p.parent: _strict_json_loads(p.read_bytes(), context=p.relative_to(root).as_posix()) for p in dep_files}

    # Build direct child random-dir inventory per parent directory.
    rand_children: dict[Path, list[Path]] = defaultdict(list)
    for dpath in dirs:
        if _RANDOM_DIR_RE.match(dpath.name):
            rand_children[dpath.parent].append(dpath)

    # Every random dir must live under a directory owning a deployment.json that uniquely references it.
    for parent, children in rand_children.items():
        if parent not in dep_by_parent:
            names = [c.name for c in children]
            raise ValueError(
                f"unowned random directory(ies) under {parent.relative_to(root).as_posix()}: {names}"
            )

    rename_maps: dict[Path, dict[str, str]] = {}
    reverse_maps: dict[Path, dict[str, str]] = {}
    for parent, dep in dep_by_parent.items():
        on_disk = rand_children.get(parent, [])
        disk_by_prefix: dict[str, list[str]] = defaultdict(list)
        for c in on_disk:
            prefix = _RANDOM_DIR_RE.match(c.name).group(1)
            disk_by_prefix[prefix].append(c.name)
        for prefix, names in disk_by_prefix.items():
            if len(names) > 1:
                raise ValueError(
                    f"ambiguous/colliding {prefix}-* directories under {parent.relative_to(root).as_posix()}: {sorted(names)}"
                )

        refs = _deployment_referenced_paths(dep)
        ref_first_dirs: dict[str, set[str]] = defaultdict(set)
        for rel in refs:
            _safe_rel_path(root, parent, rel, require_file=True)
            first = rel.split("/", 1)[0]
            m = _RANDOM_DIR_RE.match(first)
            if m:
                ref_first_dirs[m.group(1)].add(first)
        for prefix, names in ref_first_dirs.items():
            if len(names) > 1:
                raise ValueError(
                    f"deployment.json references multiple {prefix}-* directories under {parent.relative_to(root).as_posix()}: {sorted(names)}"
                )

        disk_set = {c.name for c in on_disk}
        ref_set = {name for names in ref_first_dirs.values() for name in names}
        if disk_set != ref_set:
            raise ValueError(
                f"random-directory bijection failed under {parent.relative_to(root).as_posix()}: "
                f"on_disk={sorted(disk_set)} referenced={sorted(ref_set)}"
            )

        fwd: dict[str, str] = {}
        rev: dict[str, str] = {}
        for name in sorted(disk_set):
            prefix = _RANDOM_DIR_RE.match(name).group(1)
            canon = f"{prefix}-<CANON>"
            if canon in rev:
                raise ValueError(f"canonical name collision on {canon} under {parent.relative_to(root).as_posix()}")
            fwd[name] = canon
            rev[canon] = name
        rename_maps[parent] = fwd
        reverse_maps[parent] = rev

    return sorted(files), rename_maps, reverse_maps


def _map_rel_path(root: Path, base: Path, rel: str, rename_maps: dict[Path, dict[str, str]]) -> str:
    cur = base
    out_parts = []
    for part in rel.split("/"):
        mapping = rename_maps.get(cur)
        out_parts.append(mapping[part] if mapping and part in mapping else part)
        cur = cur / part
    return "/".join(out_parts)


def _normalize_leaf_json(
    obj,
    root: Path,
    root_str: str,
    file_dir: Path,
    rename_maps: dict[Path, dict[str, str]],
    *,
    depth: int = 0,
    in_timing: bool = False,
    parent_key: str | None = None,
):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if in_timing and k in _VARYING_TIMING:
                continue
            if depth == 0 and k in ("work_dir", "compile_seconds", "elapsed_s", "peak_rss_kb"):
                continue
            if depth == 0 and k == "timing" and isinstance(v, dict):
                out[k] = _normalize_leaf_json(v, root, root_str, file_dir, rename_maps, depth=depth + 1, in_timing=True, parent_key=k)
            else:
                out[k] = _normalize_leaf_json(v, root, root_str, file_dir, rename_maps, depth=depth + 1, in_timing=False, parent_key=k)
        return out
    if isinstance(obj, list):
        return [_normalize_leaf_json(v, root, root_str, file_dir, rename_maps, depth=depth + 1, in_timing=False, parent_key=parent_key) for v in obj]
    if isinstance(obj, str):
        if parent_key == "ots":
            if root_str and obj.startswith(root_str + "/"):
                rel = obj[len(root_str) + 1:]
                _safe_rel_path(root, root, rel, require_file=True)
                return "<ROOT>/" + _map_rel_path(root, root, rel, rename_maps)
            if root_str and root_str in obj:
                raise ValueError(f"unexpected unmapped root path substring in ots field: {obj!r}")
            _safe_rel_path(root, file_dir, obj, require_file=True)
            return obj
        if root_str and root_str in obj:
            raise ValueError(f"unexpected unmapped absolute root path in leaf JSON: {obj!r}")
    return obj


def _verify_raw_deployment_digests(root: Path, parent: Path, dep: dict) -> dict[str, str]:
    """Verify every declared digest in `dep` against actual on-disk bytes BEFORE any renaming."""
    if not isinstance(dep, dict):
        raise ValueError(f"deployment.json under {parent} is not an object")
    if "contract_sha256" in dep:
        want = dep["contract_sha256"]
        got = _seal_deployment(dep)
        if want != got:
            raise ValueError(
                f"deployment.json contract_sha256 mismatch under {parent.relative_to(root).as_posix()}: "
                f"declared={want} actual={got}"
            )

    artifacts = dep.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"deployment.json under {parent} missing artifacts dict")
    raw_artifact_shas: dict[str, str] = {}
    for rel, declared in artifacts.items():
        if not isinstance(declared, str) or not _SHA256_RE.match(declared):
            raise ValueError(f"invalid sha256 digest for {rel!r}: {declared!r}")
        target = _safe_rel_path(root, parent, rel, require_file=True)
        actual = _bytes_sha256(target.read_bytes())
        if actual != declared:
            raise ValueError(
                f"artifact digest mismatch for {rel!r} under {parent.relative_to(root).as_posix()}: "
                f"declared={declared} actual={actual}"
            )
        raw_artifact_shas[rel] = actual

    for key in ("source", "normalized"):
        sha_key = f"{key}_sha256"
        if key in dep and sha_key in dep:
            target = _safe_rel_path(root, parent, dep[key], require_file=True)
            actual = _bytes_sha256(target.read_bytes())
            if actual != dep[sha_key]:
                raise ValueError(
                    f"{sha_key} mismatch for {dep[key]!r}: declared={dep[sha_key]} actual={actual}"
                )

    templates = dep.get("templates")
    if isinstance(templates, dict):
        for tkey, tmpl in templates.items():
            if not isinstance(tmpl, dict):
                continue
            sys_man = tmpl.get("system_manifest")
            if isinstance(sys_man, str):
                man_path = _safe_rel_path(root, parent, sys_man, require_file=True)
                if sys_man in raw_artifact_shas and "sha256" in tmpl:
                    l0_path = man_path.parent / "stage.l0.mlir"
                    if l0_path.is_symlink() or not l0_path.is_file():
                        raise ValueError(
                            f"template {tkey} declares sha256 {tmpl['sha256']} but stage.l0.mlir is missing"
                        )
                    actual_l0 = _bytes_sha256(l0_path.read_bytes())
                    if actual_l0 != tmpl["sha256"]:
                        raise ValueError(
                            f"template {tkey} sha256 mismatch vs stage.l0.mlir: "
                            f"declared={tmpl['sha256']} actual={actual_l0}"
                        )

    if isinstance(dep.get("nodes"), list):
        seen_ids = set()
        for node in dep["nodes"]:
            if not isinstance(node, dict):
                raise ValueError("deployment.json node entry must be an object")
            nid = node.get("id")
            if nid in seen_ids:
                raise ValueError(f"duplicate node id {nid!r} in deployment.json")
            seen_ids.add(nid)

    if "execution_record" in dep:
        from tspc.artifact_cache import artifact_key

        ex_rel = dep["execution_record"]
        ex_path = _safe_rel_path(root, parent, ex_rel, require_file=True)
        ex = _strict_json_loads(ex_path.read_bytes(), context=ex_rel)
        if not isinstance(ex, dict) or set(ex.keys()) != {"abi", "kernels"}:
            raise ValueError(f"unexpected execution_record keys in {ex_rel!r}: {sorted(ex.keys()) if isinstance(ex, dict) else type(ex)}")
        want_abi = artifact_key({
            k: dep[k] for k in (
                "source_sha256", "normalized_sha256", "arguments",
                "output_names", "output_specs", "outputs", "nodes", "index_outputs",
            )
        })
        if ex["abi"] != want_abi:
            raise ValueError(f"execution_record abi mismatch in {ex_rel!r}: declared={ex['abi']} actual={want_abi}")
        want_kernels = []
        for node in dep["nodes"]:
            for key in ("source", "deployment"):
                if node.get(key) not in artifacts:
                    raise ValueError(f"node {node.get('id')!r} {key} {node.get(key)!r} missing from artifacts")
            want_kernels.append([artifacts[node["source"]], artifacts[node["deployment"]]])
        if ex["kernels"] != want_kernels:
            raise ValueError(f"execution_record kernels mismatch in {ex_rel!r}")

    return raw_artifact_shas


def _canonical_artifact_tree(directory: Path) -> tuple[str, dict[str, tuple[int, str]]]:
    """Verify every real digest against raw bytes, enforce strict random-dir bijections,
    and compute a recursive path-independent digest over ALL files under `directory`."""
    from tspc.artifact_cache import artifact_key

    root = directory.resolve()
    files, rename_maps, _ = _verify_and_build_bijection(root)
    root_str = str(root)

    # Track canonical bytes and sha256 by raw Path for bottom-up derived-digest recomputation.
    canon_bytes_by_path: dict[Path, bytes] = {}
    canon_sha_by_path: dict[Path, str] = {}

    dep_paths = {p for p in files if p.name == "deployment.json"}
    exec_paths: set[Path] = set()
    raw_deps: dict[Path, dict] = {}
    for dp in dep_paths:
        dep = _strict_json_loads(dp.read_bytes(), context=dp.relative_to(root).as_posix())
        raw_deps[dp] = dep
        _verify_raw_deployment_digests(root, dp.parent, dep)
        if "execution_record" in dep:
            ex_p = _safe_rel_path(root, dp.parent, dep["execution_record"], require_file=True)
            if ex_p in exec_paths:
                raise ValueError(f"execution_record {ex_p.relative_to(root).as_posix()} shared by multiple deployment.json files")
            exec_paths.add(ex_p)

    # 1. Canonicalize all leaf files (everything except deployment.json and linked execution.json).
    for p in files:
        if p in dep_paths or p in exec_paths:
            continue
        raw = p.read_bytes()
        if p.suffix == ".json":
            norm = _normalize_leaf_json(_strict_json_loads(raw, context=p.relative_to(root).as_posix()), root, root_str, p.parent, rename_maps)
            cbytes = _canonical_json_bytes(norm)
        else:
            cbytes = raw
        canon_bytes_by_path[p] = cbytes
        canon_sha_by_path[p] = _bytes_sha256(cbytes)

    # 2. Bottom-up: canonicalize deployment.json and linked execution.json deepest-first.
    for dp in sorted(dep_paths, key=lambda p: len(p.parts), reverse=True):
        parent = dp.parent
        dep = json.loads(json.dumps(raw_deps[dp]))  # deep copy
        cdep = dict(dep)

        # Rewrite referenced path fields strictly through the verified bijection.
        for key in ("topology", "source", "normalized", "execution_record", "optimized_failure"):
            if isinstance(cdep.get(key), str):
                cdep[key] = _map_rel_path(root, parent, cdep[key], rename_maps)
        if isinstance(cdep.get("templates"), dict):
            new_tmpls = {}
            for tkey, tmpl in cdep["templates"].items():
                nt = dict(tmpl)
                for key in ("system_manifest", "l1_mlir", "stage_plan"):
                    if isinstance(nt.get(key), str):
                        nt[key] = _map_rel_path(root, parent, nt[key], rename_maps)
                new_tmpls[tkey] = nt
            cdep["templates"] = new_tmpls
        if isinstance(cdep.get("nodes"), list):
            new_nodes = []
            for node in cdep["nodes"]:
                nn = dict(node)
                for key in ("deployment", "source"):
                    if isinstance(nn.get(key), str):
                        nn[key] = _map_rel_path(root, parent, nn[key], rename_maps)
                new_nodes.append(nn)
            cdep["nodes"] = new_nodes

        # Recompute execution_record using canonical node metadata and child canonical digests.
        ex_path: Path | None = None
        if "execution_record" in dep:
            ex_path = _safe_rel_path(root, parent, dep["execution_record"], require_file=True)
            canon_abi = artifact_key({
                k: cdep[k] for k in (
                    "source_sha256", "normalized_sha256", "arguments",
                    "output_names", "output_specs", "outputs", "nodes", "index_outputs",
                )
            })
            canon_kernels = []
            for node in dep["nodes"]:
                s_p = _safe_rel_path(root, parent, node["source"], require_file=True)
                d_p = _safe_rel_path(root, parent, node["deployment"], require_file=True)
                canon_kernels.append([canon_sha_by_path[s_p], canon_sha_by_path[d_p]])
            ex_cbytes = _canonical_json_bytes({"abi": canon_abi, "kernels": canon_kernels})
            canon_bytes_by_path[ex_path] = ex_cbytes
            canon_sha_by_path[ex_path] = _bytes_sha256(ex_cbytes)

        # Recompute artifacts mapping preserving every entry; reject any canonical key collision.
        new_artifacts: dict[str, str] = {}
        for rel in sorted(dep["artifacts"].keys()):
            crel = _map_rel_path(root, parent, rel, rename_maps)
            if crel in new_artifacts:
                raise ValueError(f"canonical artifacts key collision on {crel!r} under {parent.relative_to(root).as_posix()}")
            target = _safe_rel_path(root, parent, rel, require_file=True)
            if target not in canon_sha_by_path:
                raise ValueError(f"missing canonical digest for dependency {rel!r} of {dp.relative_to(root).as_posix()}")
            new_artifacts[crel] = canon_sha_by_path[target]
        cdep["artifacts"] = new_artifacts

        if "contract_sha256" in dep:
            cdep["contract_sha256"] = _seal_deployment(cdep)

        dep_cbytes = _canonical_json_bytes(cdep)
        canon_bytes_by_path[dp] = dep_cbytes
        canon_sha_by_path[dp] = _bytes_sha256(dep_cbytes)

    # 3. Assemble final sorted path-independent manifest across ALL files; reject any path collision.
    records: dict[str, tuple[int, str]] = {}
    for p in files:
        rel = p.relative_to(root).as_posix()
        crel = _map_rel_path(root, root, rel, rename_maps)
        if crel in records:
            raise ValueError(f"canonical file path collision on {crel!r} (from {rel!r})")
        cbytes = canon_bytes_by_path[p]
        records[crel] = (len(cbytes), canon_sha_by_path[p])

    hsh = sha256()
    for crel in sorted(records):
        size, digest = records[crel]
        hsh.update(_canonical_json_bytes([crel, size, digest]) + b"\n")
    return hsh.hexdigest(), records


def _artifact_sha256(directory: Path) -> str:
    """One verified, path-independent canonical digest over ALL files below `directory`."""
    digest, _ = _canonical_artifact_tree(directory)
    return digest


def _tensor_stage_manifest(dep_path: Path) -> Path:
    data = json.loads(dep_path.read_text())
    st0 = data["stages"][0]
    rel = data["templates"][st0["tmpl_key"]]["system_manifest"]
    return dep_path.parent / rel


def _common_tensor_metrics(dep_path: Path, prof: str, clock_hz: float, *, k_exec: int = 4, r_dim: int, c_dim: int, x_arr: np.ndarray, ots_asm: str) -> dict:
    """Measure common physical SRAM, decoded utilization, and K consecutive ISS runs."""
    data = json.loads(dep_path.read_text())
    dep_dir = dep_path.parent
    ek = data["execution_kind"]

    if ek != "tensor_graph":
        st_man = _tensor_stage_manifest(dep_path)
        analyzed = perf_metrics.analyze_emitted_deployment(st_man, profile=prof, ots_asm=ots_asm)
        peak_sram = int(analyzed["max_chip_peak_live_sram_bytes"])
        useful_cyc = int(analyzed["useful_compute_cycles"])
        denom_cyc = int(analyzed["chips"]) * max(1, int(analyzed["schedule_end"]))

        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

        man = DeploymentManifest.read(dep_path)
        topo = man.topology()
        adm = admit_cluster(man, range(topo["chips"]), topo, profile=prof)
        cli = BundleLoader(ots_asm).load(adm, lambda _: None)
        iss_list = []
        try:
            for _ in range(k_exec):
                res = cli.invoke_replica(0, {"x": x_arr})
                np.testing.assert_array_equal(res.outputs["y"], x_arr.T)
                iss_list.append(int(res.cycles))
        finally:
            cli.close()
        chips = int(topo["chips"])
        kernels = 1
    else:
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

        man = DeploymentManifest.read(dep_path)
        topo = man.topology()
        adm = admit_cluster(man, range(topo["chips"]), topo, profile=prof)
        chips = int(topo["chips"])
        dtypes = {"f32": np.float32, "f16": np.float16, "i32": np.int32, "i8": np.int8, "i1": np.bool_}

        # Device SRAM only: arrays that wait between two kernels are in host memory.
        peak_sram = 0
        useful_cyc = 0
        denom_cyc = 0
        prog_bytes = 0
        for node in data["nodes"]:
            kmp = dep_dir / node["deployment"]
            st_man = _tensor_stage_manifest(kmp)
            ka = perf_metrics.analyze_emitted_deployment(st_man, profile=prof, ots_asm=ots_asm)
            dev_sram = int(ka["max_chip_peak_live_sram_bytes"])
            useful_cyc += int(ka["useful_compute_cycles"])
            denom_cyc += int(ka["chips"]) * max(1, int(ka["schedule_end"]))
            prog_bytes += int(ka["program_bytes"])
            peak_sram = max(peak_sram, dev_sram)

        iss_list = []
        # Reuse loaded kernel clients across consecutive executions to measure steady ISS completion.
        clients = [BundleLoader(ots_asm).load(kernel, lambda _: None) for kernel in adm.kernels]
        try:
            for _ in range(k_exec):
                values = {
                    a["id"]: x_arr
                    for a in data["arguments"]
                    if a["role"] == "runtime" and a["name"] == "x"
                }
                k_cyc = 0
                for node, kcli in zip(data["nodes"], clients):
                    ports = {
                        item["name"]: values[item["value"]].astype(dtypes[item["transport_dtype"]], copy=False)
                        for item in node["input_specs"]
                        if item["role"] == "runtime"
                    }
                    kres = kcli.invoke_replica(0, ports)
                    k_cyc += int(kres.cycles)
                    for idx, (identity, spec_item) in enumerate(zip(node["outputs"], node["output_specs"])):
                        values[identity] = kres.outputs[f"output_{idx}"].astype(dtypes[spec_item["dtype"]], copy=False)
                y_out = values[data["outputs"][data["output_names"].index("y")]]
                np.testing.assert_array_equal(y_out, x_arr.T)
                iss_list.append(k_cyc)
        finally:
            for cli in clients:
                cli.close()
        kernels = len(data["nodes"])
        analyzed = {"chips": chips, "program_bytes": prog_bytes}

    iss_cyc = iss_list[0]
    steady_tp = float(k_exec) / (float(chips) * (float(sum(iss_list)) / clock_hz))
    useful_util = float(useful_cyc) / float(max(1, denom_cyc))
    prog_bytes = sum(p.stat().st_size for p in dep_dir.rglob("*.ots"))
    return {
        "chips": chips,
        "execution_kind": ek,
        "kernels": int(kernels),
        "schedule_end": int(iss_cyc),
        "iss_cycles": int(iss_cyc),
        "iss_multi_run_cycles": iss_list,
        "steady_work_per_device_s": steady_tp,
        "transferred_planes": 0,
        "plane_hops": 0,
        "physical_byte_hops": 0,
        "pipeline_utilization": useful_util,
        "useful_compute_utilization": useful_util,
        "max_chip_peak_live_sram_bytes": int(peak_sram),
        "total_peak_live_sram_bytes": int(peak_sram),
        "max_chip_peak_live_activation_sram_bytes": int(peak_sram),
        "program_bytes": int(prog_bytes),
        "rows": 1,
    }


def _python_path(site_dir: Path) -> str:
    """The import path for a `tspc` at `site_dir`: this process's own path without any other tspc on it."""
    known = [
        os.environ.get("STABLEHLO_PY_DIR", ""),
        os.path.join(os.environ["OPENTSP_ROOT"], "opentsp-sw-toolchain", "python") if os.environ.get("OPENTSP_ROOT") else "",
        os.path.join(os.environ["OPENTSP_ROOT"], "opentsp-arch-spec", "reference") if os.environ.get("OPENTSP_ROOT") else "",
        str(ROOT.parent.parent / "deps"),
        str(ROOT.parent.parent / "sdk-site"),
        *os.environ.get("PYTHONPATH", "").split(os.pathsep),
    ]
    return os.pathsep.join([str(site_dir), *(p for p in known if p and not (Path(p) / "tspc").exists())])


def _compile_tensor_subprocess(
    l0_text: str, site_dir: Path, bins: dict, prof: str, work_dir: Path, ots_asm: str
) -> tuple[Path, float, int]:
    """Run compile_tensor_program inside an isolated subprocess using the given site_dir & bins."""
    env = dict(os.environ, PYTHONPATH=_python_path(site_dir))
    code = (
        "import sys\n"
        "from tspc import tensor as tt\n"
        f"mp = tt.compile_tensor_program({l0_text!r}, {str(bins['opt'])!r}, {str(bins['sched'])!r}, "
        f"{ots_asm!r}, work_dir={str(work_dir)!r}, profile={prof!r}, output_names=['y'], compilation_mode='auto')\n"
        "print(*sorted(m.__file__ for n, m in sys.modules.items() if n.split('.')[0] == 'tspc' and getattr(m, '__file__', None)), sep='\\n')\n"
        "print(str(mp))\n"
    )
    # -P keeps the current directory out of the path: run from the component root it would shadow the site.
    rc, out, err, dt, rss = _run_timed([sys.executable, "-P", "-c", code], env=env)
    assert rc == 0, f"tensor compile failed ({site_dir}): {err}"
    for module in out.decode().split()[:-1]:
        assert Path(module).resolve().is_relative_to(Path(site_dir).resolve()), f"{module} is not from {site_dir}"
    dep_path = Path(out.decode().strip().splitlines()[-1])
    return dep_path, dt, rss


def _system_flags(case: dict, *, placed: bool = True) -> list[str]:
    flags = [f"--machine={case['profile']}"]
    if case["kind"] != "pipeline_mlir":
        flags.append(f"--weight-banks={case.get('weight_banks', 1)}")
    if placed and case.get("stages", 0) > 0:
        flags.append(f"--pipeline-stages={case['stages']}")
    if placed and case.get("groups", 1) > 1:
        flags.append(f"--groups={case['groups']}")
    return flags


def _case_source(case: dict, cfgs: dict) -> dict:
    """The input that both compilers get, with what is needed to run and check the result."""
    kind = case["kind"]
    if kind == "transformer_system":
        raw, specs = _transformer_specs(cfgs[case["cfg"]], case["layers"], case["rows"], case["slots"])
        return {"raw": raw, "specs": specs}
    if kind == "hybrid_system":
        raw, specs = _hybrid_specs(cfgs[case["cfg"]], case["rows"], case["slots"], case["state_slots"])
        return {"raw": raw, "specs": specs}
    if kind == "pipeline_mlir":
        return {"raw": _make_pipeline_mlir(case["n_matvecs"], case["heavy"])}
    if kind in ("onnx_iss", "onnx_system_iss"):
        raw, feeds, ref = (
            _build_unfamiliar_onnx() if case["id"] == "unfamiliar_rmsnorm_swiglu" else _build_redundant_onnx()
        )
        return {"raw": raw, "feeds": feeds, "ref": ref}
    if kind == "tensor_transpose_iss":
        r_dim, c_dim = case["shape"]
        return {"raw": (
            "module @tr {\n"
            f'  func.func @main(%x: tensor<{r_dim}x{c_dim}xf32> {{opentsp.name = "x", opentsp.role = "runtime"}}) -> tensor<{c_dim}x{r_dim}xf32> {{\n'
            f'    %y = "stablehlo.transpose"(%x) <{{permutation = array<i64: 1, 0>}}> : (tensor<{r_dim}x{c_dim}xf32>) -> tensor<{c_dim}x{r_dim}xf32>\n'
            f"    return %y : tensor<{c_dim}x{r_dim}xf32>\n"
            "  }\n}\n"
        )}
    raise ValueError(f"unknown cohort kind {kind!r}")


def _compile_case(case: dict, source: dict, side: str, bins: dict, out: Path, ots_asm: str) -> dict:
    """Compile one case from its source to assembled, paged programs in `out`, timing every process."""
    kind, prof = case["kind"], case["profile"]
    seconds, rss = [], []

    def tool(cmd, stdin):
        rc, text, err, dt, kb = _run_timed([str(c) for c in cmd], stdin)
        assert rc == 0, f"{case['id']} ({side}) {Path(cmd[0]).name} failed: {err[-2000:]}"
        seconds.append(dt)
        rss.append(kb)
        return text

    result = {"manifest": out / "man.json"}
    emit = ["-o", out / "prog.ots", "--manifest", result["manifest"], "--ots-asm", ots_asm]
    if kind in ("transformer_system", "hybrid_system"):
        result["l1"] = tool(
            [bins["opt"], f"--tspc-machine={prof}", "--tspc-lower-general", "--mlir-print-op-generic"], source["raw"]
        )
        tool([bins["sched"], "--system", "-", *_system_flags(case), *emit], result["l1"])
    elif kind == "pipeline_mlir":
        tool([bins["sched"], "--system", "-", *_system_flags(case), *emit], source["raw"])
    elif kind == "tensor_transpose_iss":
        site = bins["site"] if side == "incumbent" else _candidate_site()
        result["manifest"], dt, kb = _compile_tensor_subprocess(source["raw"], site, bins, prof, out, ots_asm)
        seconds.append(dt)
        rss.append(kb)
    else:
        flags = [f"--tspc-machine={prof}", "--tsp-semantics", "--tsp-structure"]
        if side == "candidate":
            flags.append("--tsp-optimize=passes=all")
        flags += ["--tsp-distribute", "--tsp-tile", "--tsp-schedule", "--emit-bytecode"]
        ir4 = tool([bins["opt"], *flags], tool([bins["driver"], "--format=onnx"], source["raw"]))
        tool([bins["sched"], "-", f"--machine={prof}", *emit], ir4)
    result.update(seconds=sum(seconds), peak_rss_kb=max(rss),
                  program_bytes=sum(p.stat().st_size for p in out.rglob("*.ots*")))
    return result


def _measure_case(case: dict, cfgs: dict, inc_bins: dict, cand_bins: dict, cache: dict, clock_hz: float) -> dict:
    """Compile a cohort item with both compilers, read the emitted programs, and run them on the ISS."""
    cid = case["id"]
    if cid in cache:
        return cache[cid]

    kind, prof = case["kind"], case["profile"]
    ots_asm = os.environ.get("OTS_ASM", "ots-asm")
    source = _case_source(case, cfgs)
    out: dict = {"id": cid, "kind": kind}
    runs = {}
    for side, bins in (("incumbent", inc_bins), ("candidate", cand_bins)):
        with TemporaryDirectory(prefix=f"tspc-perf-{cid}-{side}-") as td:
            tdp = Path(td).resolve()
            built = _compile_case(case, source, side, bins, tdp, ots_asm)
            if kind in ("transformer_system", "hybrid_system", "pipeline_mlir"):
                analyzed = perf_metrics.analyze_emitted_deployment(built["manifest"], profile=prof, ots_asm=ots_asm)
                assert analyzed["reconciled"], f"{cid} ({side}): the manifest has no topology"
                if kind == "pipeline_mlir":
                    run = _run_pipeline_on_iss(built["manifest"], case["n_matvecs"], case["heavy"], prof, ots_asm)
                else:
                    run = _run_system_on_iss(
                        built["manifest"], built["l1"], source["specs"], prof, ots_asm, reference=True
                    )
                assert run["cycles"][0] == analyzed["schedule_end"] + 1, (cid, side, run["cycles"], analyzed["schedule_end"])
                runs[side] = run
                _record_run(analyzed, run, int(case.get("rows", 1)), clock_hz)
            elif kind == "tensor_transpose_iss":
                r_dim, c_dim = case["shape"]
                x_arr = np.arange(r_dim * c_dim, dtype=np.float32).reshape(r_dim, c_dim)
                analyzed = _common_tensor_metrics(
                    built["manifest"], prof, clock_hz, k_exec=K_EXEC, r_dim=r_dim, c_dim=c_dim, x_arr=x_arr, ots_asm=ots_asm
                )
            else:
                # The device check compiles the same program again, verifies it against its schedule and runs it.
                manifest = json.loads(built["manifest"].read_text())
                analyzed = perf_metrics.analyze_image_sequence(manifest, profile=prof, ots_asm=ots_asm)
                tools = argparse.Namespace(**{k: str(bins[k]) for k in ("driver", "opt", "sched")})
                elf, checked, _ = d.compile_program(
                    tools, prof, "base", source["raw"], opt_arg=("passes=all" if side == "candidate" else None)
                )
                assert json.dumps(_normalized(checked), sort_keys=True) == json.dumps(
                    _normalized(manifest), sort_keys=True), f"{cid} ({side}): two compilations differ"
                run = {"outputs": [], "states": [], "resident_bytes": 0, "cycles": [
                    int(d.execute(prof, elf, checked, source["feeds"], source["ref"], comparator=_compare_f32)["cycles"])
                    for _ in range(K_EXEC)
                ]}
                assert run["cycles"][0] == analyzed["schedule_end"] + analyzed["images"], (cid, side)
                _record_run(analyzed, run, 1, clock_hz)
            analyzed["cold_compile_s"] = built["seconds"]
            analyzed["peak_rss_kb"] = built["peak_rss_kb"]
            analyzed["artifact_sha256"] = _artifact_sha256(tdp)
            out[side] = analyzed
    if runs:
        _assert_runs_match(runs["incumbent"], runs["candidate"], expected=_run_expectation_from_case(case, source))

    if kind in ("onnx_iss", "onnx_system_iss"):
        # Forced-reference vs selected check on candidate compiler:
        tools = argparse.Namespace(**{k: str(cand_bins[k]) for k in ("driver", "opt", "sched")})
        cycles = {}
        for mode, options in (("mandatory", None), ("selected", "passes=all")):
            elf, man, _ = d.compile_program(tools, prof, mode, source["raw"], opt_arg=options)
            cycles[mode] = int(
                d.execute(prof, elf, man, source["feeds"], source["ref"], comparator=_compare_f32)["cycles"]
            )
        out["candidate_mandatory_vs_selected"] = {f"{mode}_iss_cycles": cyc for mode, cyc in cycles.items()}
        assert cycles["selected"] <= cycles["mandatory"], f"{cid}: {cycles}"

    cache[cid] = out
    return out


# How tspc-sched says that a program needs more chips than it may use. Any other failure proves nothing.
_NEEDS_CHIPS = re.compile(r"placement: more than (\d+) chips")


def minimum_chips(case: dict, cfgs: dict, bins: dict, side: str) -> dict:
    """The fewest chips on which this compiler builds a system case, with the refusal below that number."""
    source = _case_source(case, cfgs)
    ots_asm = os.environ.get("OTS_ASM", "ots-asm")
    lowered = source["raw"]
    if case["kind"] != "pipeline_mlir":
        lowered = subprocess.run(
            [str(bins["opt"]), f"--tspc-machine={case['profile']}", "--tspc-lower-general", "--mlir-print-op-generic"],
            input=source["raw"], capture_output=True, check=True,
        ).stdout
    refusals = {}
    for chips in range(1, 17):
        with TemporaryDirectory(prefix=f"tspc-perf-min-{side}-") as td:
            done = subprocess.run(
                [str(bins["sched"]), "--system", "-", *_system_flags(case, placed=False), f"--max-chips={chips}",
                 "-o", f"{td}/p.ots", "--manifest", f"{td}/p.json", "--ots-asm", ots_asm],
                input=lowered, capture_output=True,
            )
            if done.returncode == 0:
                used = perf_metrics.analyze_emitted_deployment(f"{td}/p.json", profile=case["profile"], ots_asm=ots_asm)["chips"]
                assert used <= chips, (case["id"], used, chips)
                return {"chips": used, "refusals": refusals}
        text = done.stderr.decode("utf-8", "replace").strip()
        refused = _NEEDS_CHIPS.search(text)
        assert done.returncode == 1 and refused and int(refused[1]) == chips, (
            f"{case['id']} ({side}) failed on {chips} chips for another reason: {done.returncode} {text[-600:]}"
        )
        refusals[chips] = text[-300:]
    raise AssertionError(f"{case['id']} ({side}) needs more than 16 chips")


def verify_chip_reduction_on_iss(case: dict, cfgs: dict, inc_bins: dict, cand_bins: dict) -> dict:
    """Show that the incumbent cannot place the witness on the candidate's chips, and that both compute the same."""
    ots_asm = os.environ.get("OTS_ASM", "ots-asm")
    source = _case_source(case, cfgs)
    results, runs = {}, {}
    for side, bins in (("incumbent", inc_bins), ("candidate", cand_bins)):
        needed = minimum_chips(case, cfgs, bins, side)
        with TemporaryDirectory(prefix=f"tspc-perf-iss-{side}-") as wdir:
            built = _compile_case(case, source, side, bins, Path(wdir), ots_asm)
            read = perf_metrics.analyze_emitted_deployment(built["manifest"], profile=case["profile"], ots_asm=ots_asm)
            runs[side] = _run_system_on_iss(
                built["manifest"], built["l1"], source["specs"], case["profile"], ots_asm, reference=True
            )
            results[side] = {
                "chips": read["chips"],
                "minimum_chips": needed["chips"],
                "schedule_end": read["schedule_end"],
                "iss_cycles": runs[side]["cycles"][0],
                "plane_hops": read["plane_hops"],
            }
            if side == "incumbent":
                results["incumbent_1chip_rejected"] = 1 in needed["refusals"]
                results["incumbent_1chip_reason"] = needed["refusals"].get(1, "")
    _assert_runs_match(runs["incumbent"], runs["candidate"], expected=_run_expectation_from_case(case, source))
    results["reduced"] = (
        results["candidate"]["chips"] < results["incumbent"]["chips"]
        and results["candidate"]["minimum_chips"] < results["incumbent"]["minimum_chips"]
    )
    results["iss_output_parity"] = True
    return results


# Runs in the measured compiler's own Python package: stores finished builds in its artifact cache, then times hits.
# A hit reads the entry's index and checks every stored file against it, as a caller that uses the entry must.
_WARM_PROGRAM = """
import json, shutil, sys, time
from hashlib import sha256
from pathlib import Path
from tspc import artifact_cache
assert Path(artifact_cache.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), artifact_cache.__file__
root, repetitions, entries = Path(sys.argv[2]), int(sys.argv[3]), json.loads(sys.argv[4])
cache = artifact_cache.ArtifactCache(root, max_entries=len(entries))
def digest(path): return sha256(path.read_bytes()).hexdigest()
def check(index):
    for name, want in json.loads(index.read_text()).items():
        if digest(index.parent / name) != want: raise ValueError('changed cache entry ' + name)
def no_build(_): raise ValueError('cache miss')
out = {}
for case, built in entries.items():
    def store(folder, built=built):
        shutil.copytree(built, folder / 'program')
        files = sorted(p for p in (folder / 'program').rglob('*') if p.is_file())
        (folder / 'index.json').write_text(json.dumps({str(p.relative_to(folder)): digest(p) for p in files}))
    key = artifact_cache.artifact_key({'case': case, 'files': sorted(digest(p) for p in Path(built).rglob('*') if p.is_file())})
    start = time.perf_counter(); index = cache.get_or_build(key, 'index.json', store, check)
    stored, hits = time.perf_counter() - start, []
    for _ in range(repetitions):
        start = time.perf_counter(); cache.get_or_build(key, 'index.json', no_build, check)
        hits.append(time.perf_counter() - start)
    size = sum(p.stat().st_size for p in index.parent.rglob('*') if p.is_file())
    out[case] = {'store_s': stored, 'hit_s': hits, 'cache_bytes': size}
print(json.dumps(out))
"""


def _measure_compiler_scaling(scaling_cfg: dict, all_cases: dict, cfgs: dict, inc_bins: dict, cand_bins: dict) -> dict:
    """Paired cold compilations from source to assembled, paged programs, and paired warm reads of the results."""
    rng = random.Random(int(scaling_cfg["seed"]))
    case_ids = list(scaling_cfg["cases"])
    ots_asm = os.environ.get("OTS_ASM", "ots-asm")
    sources = {cid: _case_source(all_cases[cid], cfgs) for cid in case_ids}
    sides = {"incumbent": inc_bins, "candidate": cand_bins}
    sites = {"incumbent": inc_bins["site"], "candidate": _candidate_site()}
    reps = int(scaling_cfg["paired_repetitions"])
    assert reps >= 10, "Performance comparison requires at least 10 paired repetitions"

    trials: list[dict] = []
    with TemporaryDirectory(prefix="tspc-perf-warm-") as wd:
        finished: dict[str, dict] = {side: {} for side in sides}
        for trial in range(reps):
            row = {}
            for cid in case_ids:
                order = ["incumbent", "candidate"]
                rng.shuffle(order)
                row[cid] = {"order": order}
                for side in order:
                    kept = Path(wd) / side / cid
                    with TemporaryDirectory(prefix=f"tspc-perf-sc-{cid}-{side}-") as td:
                        built = _compile_case(all_cases[cid], sources[cid], side, sides[side], Path(td), ots_asm)
                        if trial == 0:
                            shutil.copytree(td, kept)
                            finished[side][cid] = str(kept)
                    row[cid][side] = {k: built[k] for k in ("seconds", "peak_rss_kb", "program_bytes")}
            trials.append(row)

        warm: dict[str, dict] = {}
        for side in rng.sample(list(sides), 2):
            cache_dir = Path(wd) / f"cache-{side}"
            cache_dir.mkdir()
            done = subprocess.run(
                [sys.executable, "-P", "-c", _WARM_PROGRAM, str(sites[side]), str(cache_dir), str(reps),
                 json.dumps(finished[side])],
                env=dict(os.environ, PYTHONPATH=_python_path(sites[side])), capture_output=True, text=True,
            )
            assert done.returncode == 0, f"warm {side}: {done.stderr[-2000:]}"
            warm[side] = json.loads(done.stdout)

    def pairs(field):
        return [[(float(row[c]["incumbent"][field]), float(row[c]["candidate"][field])) for c in case_ids] for row in trials]

    time_boot = perf_metrics.paired_ratio_median_bootstrap(pairs("seconds"), seed=int(scaling_cfg["seed"]) + 1)
    rss_boot = perf_metrics.paired_ratio_median_bootstrap(pairs("peak_rss_kb"), seed=int(scaling_cfg["seed"]) + 2)

    per_case = {}
    for cid in case_ids:
        def median(side, field, cid=cid):
            return float(np.median([row[cid][side][field] for row in trials]))

        def median_ratio(field, cid=cid):
            return float(np.median([row[cid]["candidate"][field] / row[cid]["incumbent"][field] for row in trials]))

        per_case[cid] = {"median_time_ratio": median_ratio("seconds"), "median_rss_ratio": median_ratio("peak_rss_kb")}
        for side in sides:
            per_case[cid][side] = {
                "cold_median_s": median(side, "seconds"),
                "peak_rss_median_kb": median(side, "peak_rss_kb"),
                "program_bytes": int(median(side, "program_bytes")),
                "warm_median_s": float(np.median(warm[side][cid]["hit_s"])),
                "cache_bytes": warm[side][cid]["cache_bytes"],
                "preparation_s": median(side, "seconds") + warm[side][cid]["store_s"],
            }
    return {
        "repetitions": reps,
        "scope": "source to assembled and paged programs",
        "paired_median_cold_time_ratio": time_boot["point"],
        "paired_median_cold_rss_ratio": rss_boot["point"],
        "cold_time_bootstrap": {k: v for k, v in time_boot.items() if k != "dist"},
        "cold_rss_bootstrap": {k: v for k, v in rss_boot.items() if k != "dist"},
        "_cold_time_boot_obj": time_boot,
        "_cold_rss_boot_obj": rss_boot,
        "cache_bytes": {side: sum(v["cache_bytes"] for v in warm[side].values()) for side in sides},
        "per_case_medians": per_case,
        "warm": warm,
        "trials": trials,
    }


def _verify_generated_graphs(inc_bins: dict, cand_bins: dict) -> dict:
    """Every generated graph that the incumbent compiles and runs correctly must still do so.

    A graph counts for a compiler when the device returns the reference's values.
    """
    profiles = ("mini", "ref")
    machines_dir = native_source_root(TESTS) / "compiler" / "machines"
    for profile in profiles:
        machine_path = machines_dir / f"{profile}.json"
        if not machine_path.is_file():
            raise FileNotFoundError(f"missing machine profile required for generated graphs: {machine_path}")
    result = {}
    for profile in profiles:
        for dag in onnx_generated_dags.corpus():
            outcome = {}
            for side, bins in (("incumbent", inc_bins), ("candidate", cand_bins)):
                tools = argparse.Namespace(**{k: str(bins[k]) for k in ("driver", "opt", "sched")})
                try:
                    elf, man, _ = d.compile_program(tools, profile, "base", dag.model.SerializeToString(),
                                                    opt_arg="passes=all" if side == "candidate" else None)
                    ran = d.execute(profile, elf, man, dag.feeds, dag.expected)
                    outcome[side] = {"ok": True, "iss_cycles": int(ran["cycles"])}
                except Exception as error:  # the failure itself is the measurement
                    outcome[side] = {"ok": False, "error": repr(error)[-500:]}
            result[f"{profile}:{dag.identity}"] = outcome
    return result


def _decoder_layer(rows, width):
    """Attention with one head, a normalization and an MLP, from operators that both routes have."""
    rng = np.random.default_rng(711)
    sizes = {"q": (width, width), "k": (width, width), "v": (width, width), "up": (width, 2 * width), "down": (2 * width, width)}
    constants = {name: (rng.normal(size=size) / 4).astype(np.float32) for name, size in sizes.items()}
    constants["root"] = np.array([width ** -.5], np.float32)
    constants["ones"] = np.ones(width, np.float32)
    return model(
        [
            h.make_node("LayerNormalization", ["x", "ones"], ["n1"], axis=-1),
            *(h.make_node("MatMul", ["n1", name], ["p" + name]) for name in "qkv"),
            h.make_node("Transpose", ["pk"], ["kt"], perm=[1, 0]),
            h.make_node("MatMul", ["pq", "kt"], ["s0"]),
            h.make_node("Mul", ["s0", "root"], ["s1"]),
            h.make_node("Softmax", ["s1"], ["s2"], axis=-1),
            h.make_node("MatMul", ["s2", "pv"], ["a"]),
            h.make_node("Add", ["x", "a"], ["r"]),
            h.make_node("LayerNormalization", ["r", "ones"], ["n2"], axis=-1),
            h.make_node("MatMul", ["n2", "up"], ["u"]),
            h.make_node("Relu", ["u"], ["w"]),
            h.make_node("MatMul", ["w", "down"], ["d"]),
            h.make_node("Add", ["r", "d"], ["y"]),
        ],
        [tensor("x", [rows, width], T.FLOAT)],
        [tensor("y", [rows, width], T.FLOAT)],
        [nh.from_array(value, name) for name, value in constants.items()],
        version=18,
    )


def _measure_public_operators(bins: dict) -> dict:
    """The default of the public API against `route="kernel"`, which was its default for such graphs in the incumbent.

    The baseline rounds some results less exactly. Its largest difference from the evaluator is recorded.
    """
    import test_cycle_limits as limits
    from tspc.contracts import CompilationError, DeploymentConfig
    from tspc.deployment import load
    from tspc.pipeline import compile_onnx

    graphs = {
        "softmax": limits.softmax(32, 320), "layer_norm": limits.layer_norm(32, 320),
        "reduce_sum": limits.reduce_sum(32, 320), "matmul": limits.matmul(32, 64), "divide": limits.divide(32, 320),
        "sqrt": limits.sqrt(32, 320), "decoder_layer": _decoder_layer(4, 32),
    }
    os.environ.update({name: str(bins[tool]) for name, tool in (
        ("TSPC_IMPORT", "driver"), ("TSPC_OPT", "opt"), ("TSPC_SCHED", "sched"))})
    rows = {}
    for name, graph in graphs.items():
        rng = np.random.default_rng(713)
        feeds = {v.name: rng.uniform(.1, 2, [x.dim_value for x in v.type.tensor_type.shape.dim]).astype(np.float32)
                 for v in graph.graph.input}
        want, = ReferenceEvaluator(graph).run(None, feeds)
        row = rows[name] = {}
        for side, route in (("candidate", "auto"), ("baseline", "kernel")):
            with TemporaryDirectory() as folder:
                try:
                    bundle = compile_onnx(graph, work_dir=folder, config=DeploymentConfig(profile="ref", route=route))
                except (CompilationError, ValueError) as error:
                    assert side == "baseline", f"{name}: {error}"
                    row[side] = {"refused": str(error)[:300]}
                    continue
                with load(bundle) as program:
                    run = program.invoke(feeds)
            got = run.outputs["y"]
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5 * max(1, np.abs(want).max()))
            row[side] = {"cycles": run.cycles, "largest_difference": float(np.max(np.abs(got - want)))}
        if "cycles" in row["baseline"]:
            row["ratio"] = row["candidate"]["cycles"] / row["baseline"]["cycles"]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--opt", required=True)
    ap.add_argument("--sched", required=True)
    ap.add_argument("--incumbent-dir", default="")
    ap.add_argument("--incumbent-site", default="")
    ap.add_argument("--cohorts", type=Path, default=TESTS / "fixtures" / "perf_cohorts.json")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    cohorts = json.loads(args.cohorts.read_text())
    inc_bins = resolve_incumbent(args, cohorts)
    cand_bins = {
        "driver": Path(args.driver),
        "opt": Path(args.opt),
        "sched": Path(args.sched),
    }
    cfgs = cohorts["model_configs"]
    dev = cohorts["development_cohorts"]
    clock_hz = float(cohorts["clock_hz"])

    # Verify repeat-build determinism across EVERY deterministic cohort item with two fresh builds.
    all_cases: dict[str, dict] = {}
    for bucket in ("latency_and_throughput", "memory_constrained", "traffic", "utilization"):
        for item in dev[bucket]:
            prev = all_cases.get(item["id"], {})
            all_cases[item["id"]] = {**prev, **item}

    measured: dict[str, dict] = {}
    for cid, case in all_cases.items():
        if "kind" in case:
            _measure_case(case, cfgs, inc_bins, cand_bins, measured, clock_hz)

    repeat_checks = {}
    for cid, case in all_cases.items():
        if "kind" not in case:
            continue
        again = _measure_case(case, cfgs, inc_bins, cand_bins, {}, clock_hz)
        repeat_checks[cid] = {}
        for side in ("incumbent", "candidate"):
            first, second = measured[cid][side], again[side]
            differing = sorted(
                k for k in (set(first) | set(second))
                if k not in ("cold_compile_s", "peak_rss_kb") and first.get(k) != second.get(k)
            )
            assert not differing, f"{cid} ({side}): two builds differ in {differing}"
            repeat_checks[cid][side] = first["artifact_sha256"]

    # Row 1: Latency & independent steady throughput (hierarchical geomean)
    lat_entries = dev["latency_and_throughput"]
    lat_weights = perf_metrics.hierarchical_weights(lat_entries)
    lat_ratios = [
        float(measured[e["id"]]["candidate"]["schedule_end"]) / float(measured[e["id"]]["incumbent"]["schedule_end"])
        for e in lat_entries
    ]
    tp_ratios = [
        float(measured[e["id"]]["candidate"]["steady_work_per_device_s"])
        / float(measured[e["id"]]["incumbent"]["steady_work_per_device_s"])
        for e in lat_entries
    ]
    lat_geomean = perf_metrics.weighted_geomean(lat_ratios, lat_weights)
    tp_geomean = perf_metrics.weighted_geomean(tp_ratios, lat_weights)

    # Row 2: Common physical SRAM & verified chip reduction + no loss of feasible min chips
    mem_entries = dev["memory_constrained"]
    mem_weights = perf_metrics.hierarchical_weights(mem_entries)
    mem_ratios = [
        float(measured[e["id"]]["candidate"]["max_chip_peak_live_sram_bytes"])
        / float(measured[e["id"]]["incumbent"]["max_chip_peak_live_sram_bytes"])
        for e in mem_entries
    ]
    mem_geomean = perf_metrics.weighted_geomean(mem_ratios, mem_weights)
    chip_red = verify_chip_reduction_on_iss(
        all_cases[dev["chip_reduction_witness"]["id"]], cfgs, inc_bins, cand_bins
    )
    # The fewest chips each compiler can use, not the number its default placement happens to choose.
    chip_minima = {}
    for cid in measured:
        if all_cases[cid]["kind"] in ("transformer_system", "hybrid_system", "pipeline_mlir"):
            chip_minima[cid] = {
                side: minimum_chips(all_cases[cid], cfgs, bins, side)["chips"]
                for side, bins in (("incumbent", inc_bins), ("candidate", cand_bins))
            }
        else:
            chip_minima[cid] = {side: measured[cid][side]["chips"] for side in ("incumbent", "candidate")}

    # Row 3: Real decoded traffic & useful-compute (MXM/VXM/SXM only) utilization
    tr_entries = dev["traffic"]
    tr_weights = perf_metrics.hierarchical_weights(tr_entries)
    tr_ratios = []
    pos_ratios, pos_weights = [], []
    vl = int(machine.load("ref").vlanes)
    tr_geomean_ratios = []
    for e, w in zip(tr_entries, tr_weights):
        inc_h = int(measured[e["id"]]["incumbent"]["physical_byte_hops"])
        cand_h = int(measured[e["id"]]["candidate"]["physical_byte_hops"])
        r = perf_metrics.compute_traffic_ratio(inc_h, cand_h)
        tr_ratios.append(r)
        if inc_h > 0 and cand_h > 0:
            pos_ratios.append(r)
            pos_weights.append(w)
            tr_geomean_ratios.append(r)
        elif inc_h > 0 and cand_h == 0:
            # Explicit 1-word minimum transport floor for full-cohort log-geomean summary only;
            # positive-only sub-cohort is checked independently below so zero elimination never hides regressions.
            tr_geomean_ratios.append(float(vl) / float(inc_h))
        else:
            tr_geomean_ratios.append(r)
    tr_geomean = perf_metrics.weighted_geomean(tr_geomean_ratios, tr_weights)
    tr_geomean_positive_only = perf_metrics.weighted_geomean(pos_ratios, pos_weights)

    ut_entries = dev["utilization"]
    ut_weights = perf_metrics.hierarchical_weights(ut_entries)
    ut_diffs = [
        float(measured[e["id"]]["candidate"]["useful_compute_utilization"])
        - float(measured[e["id"]]["incumbent"]["useful_compute_utilization"])
        for e in ut_entries
    ]
    ut_gain = perf_metrics.weighted_diff(ut_diffs, ut_weights)

    # Row 4: Full cold + warm paired compiler scaling
    scaling_res = _measure_compiler_scaling(dev["compiler_scaling"], all_cases, cfgs, inc_bins, cand_bins)

    # Row 5: Individual real-ISS deployments on frozen perf_cohorts.json load_grid_rps & SLOs with CRN + saturation extension
    srv = dev["serving"]
    dep_ids = srv["deployments"]
    frozen_rates = [float(r) for r in srv["load_grid_rps"]]
    ttft_slo = float(srv["ttft_slo_ms"])
    itl_slo = float(srv["itl_slo_ms"])
    e2e_slo = float(srv["e2e_slo_ms"])
    min_succ = float(srv["min_joint_success"])

    serving_deployments = {}
    all_boot_hypotheses = [
        {"name": "compiler:cold_time_median_ratio", "bootstrap": scaling_res["_cold_time_boot_obj"], "threshold": 0.90, "lower_is_better": True},
        {"name": "compiler:cold_rss_median_ratio", "bootstrap": scaling_res["_cold_rss_boot_obj"], "threshold": 0.90, "lower_is_better": True},
    ]
    serving_guard_pairs = []

    # Collect matched CRN window observations across individual deployments per regime
    for d_idx, d_id in enumerate(dep_ids):
        m_inc = measured[d_id]["incumbent"]
        m_cand = measured[d_id]["candidate"]
        services = {}
        for side, m in (("incumbent", m_inc), ("candidate", m_cand)):
            # One step at a time: no emitted program here overlaps two invocations, so none may be claimed.
            services[side] = perf_metrics.DeviceServiceModel(
                f"{d_id}:{side}",
                single_pass_cycles=max(m["iss_multi_run_cycles"]),
                initiation_interval=max(m["iss_multi_run_cycles"]),
                initiation_interval_proved=False,
                chips=int(m["chips"]),
                rows=int(m["rows"]),
                clock_hz=clock_hz,
                max_inflight=1,
                peak_live_sram_bytes=int(m["max_chip_peak_live_sram_bytes"]),
            )
        inc_svc, cand_svc = services["incumbent"], services["candidate"]
        serving_deployments[d_id] = {
            **{f"{side}_envelope": {"iss_cycles": v.single_pass_cycles, "ii": v.initiation_interval,
                                    "chips": v.chips, "rows": v.rows} for side, v in services.items()},
            "regimes": {},
        }
        for r_idx, regime in enumerate(srv["regimes"]):
            grid_res = perf_metrics.evaluate_load_grid(
                inc_svc, cand_svc,
                regime=regime,
                rates_rps=frozen_rates,
                ttft_slo_ms=ttft_slo,
                itl_slo_ms=itl_slo,
                e2e_slo_ms=e2e_slo,
                min_joint_success=min_succ,
                num_windows=srv["windows_per_regime"],
                arrivals_per_window=srv["arrivals_per_window"],
                seed_base=int(srv["bootstrap_seed"]) + 1000 + d_idx * 100 + r_idx * 500,
                extend_to_saturation=True,
                max_extension_steps=25,
            )
            serving_deployments[d_id]["regimes"][regime] = grid_res
            inc_gp = float(grid_res["incumbent_max_compliant_goodput_per_chip_s"])
            cand_gp = float(grid_res["candidate_max_compliant_goodput_per_chip_s"])
            serving_guard_pairs.append((f"serving:{d_id}:{regime}:goodput", cand_gp / max(1e-9, inc_gp), False))
            for used in (grid_res["_best_inc_row"], grid_res["_best_cand_row"]):
                assert used["offered_arrivals"] >= 1000, (d_id, regime, used["rate_rps"], used["offered_arrivals"])
            lat_row = next(
                row for row in grid_res["_raw_grid"] if abs(row["rate_rps"] - grid_res["matched_latency_rate_rps"]) < 1e-6
            )
            serving_guard_pairs.append((
                f"serving:{d_id}:{regime}:p95_ttft",
                lat_row["candidate_p95_ttft_ms"] / max(1e-9, lat_row["incumbent_p95_ttft_ms"]),
                True,
            ))
            serving_guard_pairs.append((
                f"serving:{d_id}:{regime}:p95_itl",
                lat_row["candidate_p95_itl_ms"] / max(1e-9, lat_row["incumbent_p95_itl_ms"]),
                True,
            ))

    # Pool equal-weight deployment windows by regime with matched CRN stream seeds for joint Holm-Bonferroni FWER.
    serving_summary = {}
    for r_idx, regime in enumerate(srv["regimes"]):
        n_win = int(srv["windows_per_regime"])
        gp_pairs, best_seeds = [], []
        ttft_window_samples = []
        itl_window_samples = []
        for w_idx in range(n_win):
            inc_gp_w = float(np.mean([
                serving_deployments[d_id]["regimes"][regime]["_best_inc_row"]["inc_res"][w_idx]["goodput_per_chip_s"]
                for d_id in dep_ids
            ]))
            cand_gp_w = float(np.mean([
                serving_deployments[d_id]["regimes"][regime]["_best_cand_row"]["cand_res"][w_idx]["goodput_per_chip_s"]
                for d_id in dep_ids
            ]))
            gp_pairs.append((inc_gp_w, cand_gp_w))
            best_seeds.append(tuple(
                int(serving_deployments[dep_ids[0]]["regimes"][regime][f"_best_{side}_row"][f"{side}_res"][w_idx]["stream_seed"])
                for side in ("inc", "cand")
            ))
            for d_id in dep_ids:
                reg = serving_deployments[d_id]["regimes"][regime]
                # CRN invariant check: best incumbent and best candidate windows share identical stream_seed
                assert (
                    reg["_best_inc_row"]["inc_res"][w_idx]["stream_seed"]
                    == reg["_best_cand_row"]["cand_res"][w_idx]["stream_seed"]
                )
                lr = next(row for row in reg["_raw_grid"] if abs(row["rate_rps"] - reg["matched_latency_rate_rps"]) < 1e-6)
                ttft_window_samples.append((lr["inc_res"][w_idx]["ttft_samples_ms"], lr["cand_res"][w_idx]["ttft_samples_ms"]))
                itl_window_samples.append((lr["inc_res"][w_idx]["itl_samples_ms"], lr["cand_res"][w_idx]["itl_samples_ms"]))

        gp_boot = perf_metrics.paired_block_bootstrap(
            gp_pairs, ratio=True, aggregator="mean", seed=int(srv["bootstrap_seed"]) + r_idx,
            replicates=int(srv["bootstrap_replicates"]), lower_is_better=False, stream_seeds=best_seeds,
        )
        ttft_boot = perf_metrics.paired_quantile_block_bootstrap(
            ttft_window_samples, quantile=0.95, seed=int(srv["bootstrap_seed"]) + 100 + r_idx,
            replicates=int(srv["bootstrap_replicates"]), lower_is_better=True,
        )
        itl_boot = perf_metrics.paired_quantile_block_bootstrap(
            itl_window_samples, quantile=0.95, seed=int(srv["bootstrap_seed"]) + 200 + r_idx,
            replicates=int(srv["bootstrap_replicates"]), lower_is_better=True,
        )
        all_boot_hypotheses.extend([
            {"name": f"{regime}:goodput_ratio", "bootstrap": gp_boot, "threshold": 1.10, "lower_is_better": False},
            {"name": f"{regime}:p95_ttft_ratio", "bootstrap": ttft_boot, "threshold": 0.95, "lower_is_better": True},
            {"name": f"{regime}:p95_itl_ratio", "bootstrap": itl_boot, "threshold": 0.95, "lower_is_better": True},
        ])
        serving_summary[regime] = {
            "offered_arrivals": {
                d_id: {
                    side: serving_deployments[d_id]["regimes"][regime][f"_best_{side}_row"]["offered_arrivals"]
                    for side in ("inc", "cand")
                }
                for d_id in dep_ids
            },
            "frozen_base_rates_rps": frozen_rates,
            "slos_ms": {"ttft": ttft_slo, "itl": itl_slo, "e2e": e2e_slo},
            "mean_incumbent_max_goodput_per_chip_s": float(np.mean([
                serving_deployments[d_id]["regimes"][regime]["incumbent_max_compliant_goodput_per_chip_s"] for d_id in dep_ids
            ])),
            "mean_candidate_max_goodput_per_chip_s": float(np.mean([
                serving_deployments[d_id]["regimes"][regime]["candidate_max_compliant_goodput_per_chip_s"] for d_id in dep_ids
            ])),
            "goodput_point_ratio": float(gp_boot["point"]),
            "p95_ttft_point_ratio": float(ttft_boot["point"]),
            "p95_itl_point_ratio": float(itl_boot["point"]),
        }

    holm_results = perf_metrics.holm_bonferroni_check(all_boot_hypotheses, alpha=0.05)

    public_operators = _measure_public_operators(cand_bins)

    # Row 6: Full regression guard across ALL cohorts & metrics + expanded negative controls
    guard_pairs = (
        [(f"latency:{e['id']}", r, True) for e, r in zip(lat_entries, lat_ratios)]
        + [(f"throughput:{e['id']}", r, False) for e, r in zip(lat_entries, tp_ratios)]
        + [(f"memory:{e['id']}", r, True) for e, r in zip(mem_entries, mem_ratios)]
        + [(f"traffic:{e['id']}", r, True) for e, r in zip(tr_entries, tr_ratios)]
        + [(f"compile_time:{cid}", row["median_time_ratio"], True) for cid, row in scaling_res["per_case_medians"].items()]
        + [(f"compile_rss:{cid}", row["median_rss_ratio"], True) for cid, row in scaling_res["per_case_medians"].items()]
        + serving_guard_pairs
        + [(f"public:{name}", row["ratio"], True) for name, row in public_operators.items() if "ratio" in row]
    )
    diff_guards = [(f"utilization:{e['id']}", d_val) for e, d_val in zip(ut_entries, ut_diffs)]
    controls_killed = perf_metrics.verify_q7_controls()
    generated = _verify_generated_graphs(inc_bins, cand_bins)

    perf_metrics_text = (_candidate_site() / "tspc" / "perf_metrics.py").read_text().lower()
    for pat in ("torch", "transformers", "opentsp_models", "qwen", "deepseek", "kimi", "mixtral", "gemma"):
        assert pat not in perf_metrics_text, f"isolation breach: {pat!r} found in tspc/perf_metrics.py"

    clean_deployments = {}
    for d_id, dep_obj in serving_deployments.items():
        clean_deployments[d_id] = {
            "incumbent_envelope": dep_obj["incumbent_envelope"],
            "candidate_envelope": dep_obj["candidate_envelope"],
            "regimes": {
                reg: {k: v for k, v in reg_obj.items() if not k.startswith("_")}
                for reg, reg_obj in dep_obj["regimes"].items()
            },
        }

    clean_scaling = {k: v for k, v in scaling_res.items() if not k.startswith("_")}

    report = {
        "gate": "7b",
        "incumbent_commit": INCUMBENT_COMMIT,
        "incumbent_sha256": {**inc_bins["sha256"], "tspc_tensor_py": inc_bins["tensor_py_sha256"]},
        "repeat_build_determinism": repeat_checks,
        "row1_latency_and_throughput": {
            "latency_geomean_ratio": lat_geomean,
            "throughput_geomean_ratio": tp_geomean,
            "items": [
                {"id": e["id"], "weight": w, "lat_ratio": lr, "tp_ratio": tr}
                for e, w, lr, tr in zip(lat_entries, lat_weights, lat_ratios, tp_ratios)
            ],
        },
        "row2_memory_and_scale": {
            "peak_live_sram_geomean_ratio": mem_geomean,
            "chip_reduction_witness": chip_red,
            "minimum_chips": chip_minima,
            "items": [{"id": e["id"], "weight": w, "sram_ratio": mr} for e, w, mr in zip(mem_entries, mem_weights, mem_ratios)],
        },
        "row3_communication_and_pipeline": {
            "byte_hops_geomean_ratio": tr_geomean,
            "byte_hops_geomean_positive_only_ratio": tr_geomean_positive_only,
            "utilization_gain": ut_gain,
            "traffic_items": [
                {"id": e["id"], "weight": w, "hops_ratio": tr, "inc_hops": measured[e["id"]]["incumbent"]["physical_byte_hops"], "cand_hops": measured[e["id"]]["candidate"]["physical_byte_hops"]}
                for e, w, tr in zip(tr_entries, tr_weights, tr_ratios)
            ],
            "util_items": [
                {"id": e["id"], "weight": w, "util_diff": ud, "inc_util": measured[e["id"]]["incumbent"]["useful_compute_utilization"], "cand_util": measured[e["id"]]["candidate"]["useful_compute_utilization"]}
                for e, w, ud in zip(ut_entries, ut_weights, ut_diffs)
            ],
        },
        "row4_compiler_scaling": clean_scaling,
        "row5_serving": {
            "evidence_domain": "modeled_service_from_real_ISS_cycles_per_deployment",
            "clock_domain": cohorts["clock_domain"],
            "individual_deployments": clean_deployments,
            "regimes": serving_summary,
            "holm_bonferroni_bootstrap": holm_results,
        },
        "row6_controls": controls_killed,
        "row6_generated_graphs": generated,
        "row6_public_operators": public_operators,
        "measured_cases": measured,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")

    failures = []
    if lat_geomean > 0.90:
        failures.append(f"Row 1 latency geomean {lat_geomean:.4f} > 0.90")
    if tp_geomean < 1.10:
        failures.append(f"Row 1 steady throughput geomean {tp_geomean:.4f} < 1.10")
    if mem_geomean > 0.90:
        failures.append(f"Row 2 peak live SRAM geomean {mem_geomean:.4f} > 0.90")
    if not chip_red["reduced"] or not chip_red.get("incumbent_1chip_rejected"):
        failures.append(f"Row 2 chip reduction failed: {chip_red}")
    for cid, chips in chip_minima.items():
        if chips["candidate"] > chips["incumbent"]:
            failures.append(f"Row 2 minimum-chip loss on {cid}: {chips}")
    for name, outcome in generated.items():
        if outcome["incumbent"]["ok"] and not outcome["candidate"]["ok"]:
            failures.append(f"Row 6 generated graph lost {name}: {outcome['candidate']['error']}")
    if tr_geomean_positive_only > 0.90:
        failures.append(f"Row 3 positive-only physical byte-hops geomean {tr_geomean_positive_only:.4f} > 0.90")
    if tr_geomean > 0.90:
        failures.append(f"Row 3 full physical byte-hops geomean {tr_geomean:.4f} > 0.90")
    if ut_gain < 0.05:
        failures.append(f"Row 3 useful-compute utilization gain {ut_gain:.4f} < 0.05")
    if scaling_res["paired_median_cold_time_ratio"] > 0.90:
        failures.append(f"Row 4 paired median cold compile ratio {scaling_res['paired_median_cold_time_ratio']:.4f} > 0.90")
    if scaling_res["paired_median_cold_rss_ratio"] > 0.90:
        failures.append(f"Row 4 paired median cold RSS ratio {scaling_res['paired_median_cold_rss_ratio']:.4f} > 0.90")
    for h_res in holm_results:
        if not h_res["passed"]:
            failures.append(f"Row 5/4 Holm-Bonferroni failed on {h_res['name']}: {h_res}")
    if len(controls_killed) < 10:
        failures.append(f"Row 6 negative controls < 10: {controls_killed}")
    try:
        perf_metrics.check_regression_guard(guard_pairs, diffs=diff_guards, max_regression=0.05)
    except ValueError as e:
        failures.append(str(e))

    if failures:
        raise AssertionError("Performance comparison check FAILED:\n  - " + "\n  - ".join(failures))

    print("Performance comparison checks PASSED across all 6 rows")


if __name__ == "__main__":
    main()
