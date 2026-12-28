#!/usr/bin/env python3
"""Historical defect reproduction and composition regression verification.

Reproduces historical compiler defects against exact git history revisions and
verifies general fixes on fresh multi-operator compositions across return
ordinals, concurrency, TopK/Gather, Select aliases, rematerialization,
balanced placement, link safety, and region-cache isolation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from worker_pool import available_jobs  # noqa: E402

HISTORICAL_DEFECTS = [
    {
        "id": "hist-repeated-return-449bad6",
        "gap_family": "repeated_returns",
        "origin_commit": "449bad6~1",
        "fix_commit": "449bad6",
        "path": "backends/opentsp/compiler/lib/Transforms/ExtractStage.cpp",
        "bug_pattern": "llvm::DenseMap<Value, int64_t> retIndexOfVal;",
        "fix_pattern": "llvm::DenseMap<Value, SmallVector<int64_t, 1>> returnsOf;",
        "summary": "Repeated public return ordinals collapsed during stage extraction.",
    },
    {
        "id": "hist-weightgroup-race-87c3cce",
        "gap_family": "concurrency",
        "origin_commit": "87c3cce~1",
        "fix_commit": "87c3cce",
        "path": "backends/opentsp/compiler/lib/Sched/Scheduler.cpp",
        "bug_pattern": "static std::map<std::pair<std::string, bool>, std::vector<SmallVector<int, 16>>> cache;",
        "fix_pattern": "Derive groups by value",
        "summary": "Concurrent workers mutated shared weightGroup table during Mixtral EP2/TP2 scheduling.",
    },
    {
        "id": "hist-topk-tie-suffix-8616a15",
        "gap_family": "topk_tie_suffix",
        "origin_commit": "8616a15~1",
        "fix_commit": "8616a15",
        "path": "backends/opentsp/tspc/_onnx_decompose.py",
        "bug_pattern": "better = _compare(b, direction, value, prev)",
        "fix_pattern": "better = _compare(b, direction, incoming, prev)",
        "summary": "TopK tie insertion re-compared displaced element instead of shifting suffix; misrouted Gather experts.",
    },
    {
        "id": "hist-edge-contract-6d4f17c",
        "gap_family": "edge_contracts",
        "origin_commit": "6d4f17c~1",
        "fix_commit": "6d4f17c",
        "path": "backends/opentsp/tspc/onnx.py",
        "bug_pattern": "def _Emitter",
        "fix_pattern": "def bind_results(self, node, value):",
        "summary": "Unchecked internal ONNX value_info edges dropped multi-result and index contracts.",
    },
    {
        "id": "hist-lastread-select-4aea5c1",
        "gap_family": "select_alias",
        "origin_commit": "4aea5c1~1",
        "fix_commit": "4aea5c1",
        "path": "backends/opentsp/compiler/lib/Sched/Scheduler.cpp",
        "bug_pattern": "uint64_t key = (uint64_t(x.h.slices[0]) << 16) | uint64_t(x.h.addr);",
        "fix_pattern": "for (int s : x.h.slices)",
        "summary": "SelectOp(I8) partial-slice alias overwrote live cmp.eq mask words prematurely in release().",
    },
    {
        "id": "hist-searchwindow-256-e821180",
        "gap_family": "pipeline_placement",
        "origin_commit": "e821180",
        "fix_commit": "a68cc6a",
        "path": "backends/opentsp/compiler/lib/Sched/System.cpp",
        "bug_pattern": "chips.back()->searchWindow = 256;",
        "fix_pattern": "chips.back()->searchWindow = opt.searchWindow;",
        "summary": "Forced searchWindow=256 and unweighted placement serialized long pipelines.",
    },
]


def verify_new_compositions(args):
    """Exercise general fixes on fresh, unseen multi-op compositions per regression family."""
    import numpy as np
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
    from onnx.reference import ReferenceEvaluator
    from compiler_onnx_import_check import model, tensor  # noqa: E402
    import compiler_device_execution as d
    from tspc import evaluation as E
    from tspc.artifact_cache import region_cache_key

    results = {}

    # Repeated public returns, CSE, and arithmetic fanout on ISS
    g7 = model(
        [
            h.make_node("Add", ["x", "y"], ["s1"]),
            h.make_node("Add", ["x", "y"], ["s2"]),
            h.make_node("Mul", ["s2", "z"], ["p"]),
        ],
        [tensor("x", [1, 16], T.FLOAT), tensor("y", [1, 16], T.FLOAT), tensor("z", [1, 16], T.FLOAT)],
        [tensor("s1", [1, 16], T.FLOAT), tensor("p", [1, 16], T.FLOAT), tensor("s2", [1, 16], T.FLOAT)],
    )
    rng = np.random.default_rng(77)
    f7 = {k: rng.normal(size=(1, 16)).astype(np.float32) for k in ("x", "y", "z")}
    r7 = ReferenceEvaluator(g7).run(None, f7)
    elf, man, _ = d.compile_program(args, "mini", "base", g7.SerializeToString(deterministic=True), opt_arg="passes=all")
    e7 = d.execute("mini", elf, man, f7, {"s1": r7[0], "p": r7[1], "s2": r7[2]})
    results["repeated_returns_cse"] = {"cycles": int(e7["cycles"]), "passed": True}

    # Fresh TopK tie-suffix and Gather expert composition on odd rows
    scores = np.array([[-1, -18, -1, 4, -1, -27], [-1, -1, -1, -1, -5, 0]], dtype=np.float32) / np.float32(64.0)
    experts = np.arange(24, dtype=np.float32).reshape(6, 4)
    g2 = model(
        [
            h.make_node("TopK", ["scores", "k"], ["vals", "idxs"], axis=1),
            h.make_node("Gather", ["experts", "idxs"], ["routed"], axis=0),
        ],
        [tensor("scores", [2, 6], T.FLOAT), tensor("experts", [6, 4], T.FLOAT)],
        [tensor("routed", [2, 3, 4], T.FLOAT), tensor("idxs", [2, 3], T.INT64)],
        [nh.from_array(np.array([3], dtype=np.int64), "k")],
    )
    f2 = {"scores": scores, "experts": experts}
    r2 = ReferenceEvaluator(g2).run(None, f2)
    elf2, man2, _ = d.compile_program(args, "mini", "selected", g2.SerializeToString(deterministic=True))
    e2 = d.execute(
        "mini",
        elf2,
        man2,
        f2,
        {"routed": r2[0], "idxs": r2[1]},
        required_status=0,
        codes={"success": 0, "index_out_of_range": 1, "invalid_shape": 2},
    )
    results["topk_tie_gather_fresh"] = {"cycles": int(e2["cycles"]), "passed": True}

    # Select / Where over I8 partial-slice alias mask under ISS execution
    g5 = model(
        [
            h.make_node("Equal", ["a", "b"], ["eq"]),
            h.make_node("Where", ["eq", "v_true", "v_false"], ["selected"]),
            h.make_node("Add", ["selected", "v_true"], ["after_reuse"]),
        ],
        [
            tensor("a", [2, 19], T.INT8),
            tensor("b", [2, 19], T.INT8),
            tensor("v_true", [2, 19], T.INT8),
            tensor("v_false", [2, 19], T.INT8),
        ],
        [tensor("selected", [2, 19], T.INT8), tensor("after_reuse", [2, 19], T.INT8)],
    )
    f5 = {
        "a": (np.arange(38, dtype=np.int8) % 5).reshape(2, 19),
        "b": np.zeros((2, 19), dtype=np.int8),
        "v_true": np.full((2, 19), 7, dtype=np.int8),
        "v_false": np.full((2, 19), -3, dtype=np.int8),
    }
    r5 = ReferenceEvaluator(g5).run(None, f5)
    elf5, man5, _ = d.compile_program(args, "mini", "base", g5.SerializeToString(deterministic=True), opt_arg="passes=all")
    e5 = d.execute("mini", elf5, man5, f5, {"selected": r5[0], "after_reuse": r5[1]})
    results["i8_select_alias_mask"] = {"cycles": int(e5["cycles"]), "passed": True}

    # Poisoned optional passes still compile tight-SRAM pure diamond via mandatory remat
    g10 = model(
        [
            h.make_node("Add", ["a", "b"], ["t0"]),
            h.make_node("Sub", ["t0", "b"], ["t1"]),
            h.make_node("Add", ["t0", "t1"], ["t2"]),
            h.make_node("Sub", ["t0", "t2"], ["t3"]),
            h.make_node("Mul", ["t1", "t3"], ["t4"]),
        ],
        [tensor("a", [1, 16], T.INT32), tensor("b", [1, 16], T.INT32)],
        [tensor("t4", [1, 16], T.INT32)],
    )
    raw10 = g10.SerializeToString(deterministic=True)
    root10 = d.invoke(args.driver, ["--format=onnx"], raw10)
    cmd10 = [
        args.opt,
        "--tspc-machine=mini",
        "--tsp-semantics",
        "--tsp-structure",
        "--tsp-optimize=poison-optional=true",
        "--tsp-distribute",
        "--tsp-tile",
        "--tsp-schedule=sram-words=3 mandatory-only=true",
    ]
    p10 = subprocess.run(cmd10, input=root10, capture_output=True)
    assert p10.returncode == 0, p10.stderr.decode(errors="replace")
    assert b"execution_plan = " in p10.stdout
    results["mandatory_poisoned_remat"] = {"passed": True}

    # Balanced pipeline placement and exact cursor search-window=0 vs legacy+256
    pipe_mlir = (
        "module { tsp_tile.resident @w : tensor<256x16xi8> role \"weight\" arg 0\n"
        "  func.func @tile(%x: vector<16xi8>) -> vector<16xi32> {\n"
        + "".join(
            f"    %m{i} = tsp_tile.matvec @w[{16*i} len 16, 0 len 16], %x : vector<16xi8> -> vector<16xi32>\n"
            for i in range(16)
        )
        + "".join(
            f"    %s{i} = arith.addi {'%m0' if i == 1 else f'%s{i-1}'}, %m{i} : vector<16xi32>\n"
            for i in range(1, 16)
        )
        + "    return %s15 : vector<16xi32>\n  }\n}\n"
    )
    leg = subprocess.run(
        [args.sched, "--system", "--cost-only", "-", "--machine=mini", "--pipeline-stages=4", "--search-window=256", "--place-mode=legacy"],
        input=pipe_mlir, capture_output=True, text=True, check=True,
    )
    bal = subprocess.run(
        [args.sched, "--system", "--cost-only", "-", "--machine=mini", "--pipeline-stages=4", "--search-window=0", "--place-mode=balanced"],
        input=pipe_mlir, capture_output=True, text=True, check=True,
    )
    leg_j = json.loads(leg.stdout)
    bal_j = json.loads(bal.stdout)
    assert bal_j["schedule_end"] <= leg_j["schedule_end"], (bal_j, leg_j)
    env_p = E.build_execution_envelope(
        program_identity="a" * 64,
        target_sha256="b" * 64,
        scheduler_policy="pipelined",
        credits={"stage0": 2, "stage1": 2},
        transfer_modes=("c2c",),
        variant_combination=("balanced",),
        population="repro",
        stage_durations=[12, 9],
        transfer_duration=3,
        independent_resources=True,
        max_inflight=2,
    )
    rep_p = E.replay_envelope_arrivals(env_p, [0, 6, 12, 18], deadline=32)
    assert rep_p["meeting_deadline"] == 2
    results["balanced_cursor_and_overlap"] = {
        "legacy_end": leg_j["schedule_end"],
        "balanced_end": bal_j["schedule_end"],
        "utilization": bal_j["pipeline_utilization"],
        "passed": True,
    }

    # Link-schedule safety checker fault-injection self-test
    link_chk = subprocess.run([args.sched, "--selftest-links"], capture_output=True, text=True)
    assert link_chk.returncode == 0, link_chk.stderr
    results["link_schedule_selftest"] = {"passed": True}

    # Region cache key isolation under numerical policy and target changes
    ka = region_cache_key("s", [("x", [1, 16], "f32", "data")], "c", "strict", "g", "d", "l", "p", "t", "tgt1", "tm1")
    kb = region_cache_key("s", [("x", [1, 16], "f32", "data")], "c", "strict", "g", "d", "l", "p", "t", "tgt2", "tm1")
    assert ka != kb
    results["region_key_isolation"] = {"passed": True}

    return results


def _is_git_repo(repo: Path) -> bool:
    if (repo / ".git").exists():
        return True
    if not repo.exists():
        return False
    p = subprocess.run(["git", "-C", str(repo), "rev-parse", "--git-dir"], capture_output=True, text=True)
    return p.returncode == 0


def _resolve_commit(repo: Path, rev: str) -> tuple[bool, str]:
    p = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{rev}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    return (p.returncode == 0, p.stdout.strip())


def _archive_subdir(repo: Path, commit: str, subpath: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    git_p = subprocess.run(
        ["git", "-C", str(repo), "archive", commit, "--", subpath],
        capture_output=True,
        check=True,
    )
    subprocess.run(["tar", "x", "-C", str(dest)], input=git_p.stdout, capture_output=True, check=True)


def _is_ancestor(repo: Path, older: str, newer: str) -> bool:
    return older != newer and subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer], capture_output=True
    ).returncode == 0


class Checkout:
    """One revision's compiler package, with the tools built from it when a probe needs them."""

    def __init__(self, package: Path, tools: Path | None = None):
        self.package, self.tools = package, tools

    def tool(self, name: str) -> str:
        path = self.tools / name
        if not path.is_file():
            raise RuntimeError(f"{name} was not built at {self.package}")
        return str(path)

    def python(self, *args, tests: Path, work: Path) -> subprocess.CompletedProcess:
        """Run Python against this package only: the caller's own checkout must not be importable."""
        inherited = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and "backends/opentsp" not in p]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(self.package), str(tests), *inherited]))
        if self.tools is not None:
            env.update(TSPC_OPT=self.tool("tspc-opt"), TSPC_SCHED=self.tool("tspc-sched"))
        located = subprocess.run(
            [sys.executable, "-B", "-c", "import tspc; print(tspc.__file__)"],
            env=env, cwd=work, capture_output=True, text=True, check=True,
        ).stdout.strip()
        if not Path(located).resolve().is_relative_to(self.package.resolve()):
            raise RuntimeError(f"replay imported {located}, not {self.package}")
        return subprocess.run([sys.executable, "-B", *args], env=env, cwd=work, capture_output=True, text=True)


class HistoryBuilder:
    """Build historical compilers with the LLVM and StableHLO of an existing build directory."""

    def __init__(self, build: Path, cache: Path, jobs: int):
        entries = dict(re.findall(r"^([\w-]+):\w+=(.*)$", (build / "CMakeCache.txt").read_text(), re.M))
        keep = ("CMAKE_BUILD_TYPE", "LLVM_ENABLE_ASSERTIONS", "MLIR_DIR", "STABLEHLO_SRC", "STABLEHLO_BUILD",
                "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_C_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER")
        self.settings = [f"-D{key}={entries[key]}" for key in keep if entries.get(key)]
        self.settings.append(f"-DPython3_EXECUTABLE={sys.executable}")
        self.current, self.cache, self.jobs = build / "bin", cache, jobs

    def __call__(self, package: Path, sha: str, targets: tuple) -> Path:
        out = self.cache / sha
        out.mkdir(parents=True, exist_ok=True)
        with (out / "build.log").open("a") as log:
            for command in (
                # Every replay unpacks its sources elsewhere, and two defects can need the same revision.
                ["cmake", "--fresh", "-GNinja", "-S", str(package / "compiler"), "-B", str(out), *self.settings],
                ["cmake", "--build", str(out), f"-j{self.jobs}", "--target", *targets],
            ):
                if subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode:
                    raise RuntimeError(f"cannot build {sha[:7]}, see {out / 'build.log'}")
        return out / "bin"


# A probe runs one revision and returns how badly it shows the defect: 0 is clean, except for cycles.
# It raises if the run says nothing about the defect, for example because an import failed.


def _unittest(checkout, tests, work, names, symptom):
    done = checkout.python("-m", "unittest", "-v", *names, tests=tests, work=work)
    if re.search(rf"^Ran {len(names)} tests? in ", done.stderr, re.M) and "skipped" not in done.stderr:
        if done.returncode == 0:
            return 0
        if re.search(symptom, done.stderr):
            return 1
    raise RuntimeError(f"replay failed for another reason: {done.stderr[-2000:]}")


def _probe_edge_contract(checkout, tests, work):
    return _unittest(checkout, tests, work, [
        "test_source_equivalence.Composition.test_inferred_contract_checks_decomposition_results",
        "test_source_equivalence.Composition.test_known_values_and_bounded_results",
    ], r"(?m)^(FAIL|ERROR): test_(inferred_contract|known_values)")


def _probe_repeated_returns(checkout, tests, work):
    name = "test_source_equivalence.PortMultiplicity.test_shared_ssa_values_preserve_each_public_output"
    return _unittest(checkout, tests, work, [name], r"Lists differ: \[0, 1, 3\] != \[0, 1, 2, 3, 4, 5\]")


def _probe_mask_reuse(checkout, tests, work):
    done = checkout.python(
        "-c",
        "import os, compiler_qwen_pp16_check as c\n"
        "r = c._check_indexed_rows_mask_reuse(*(os.environ[k] for k in ('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM')))\n"
        "assert r['probed'] == 64 and r['s3_hazards'] == 0, r",
        tests=tests, work=work,
    )
    if done.returncode == 0:
        return 0
    if "unread s3 mask overwrite hazards detected" in done.stderr:
        return 1
    raise RuntimeError(f"replay failed for another reason: {done.stderr[-2000:]}")


def _probe_weight_groups(checkout, tests, work):
    """The race needs luck, so count failures over many runs."""
    check = checkout.tool("tspc-immutable-allocation-check")
    return sum(subprocess.run([check], cwd=work, capture_output=True).returncode != 0 for _ in range(32))


def _probe_search_window(checkout, tests, work):
    """Cycles of a 16-term sum over four stages, with the revision's own default search."""
    done = subprocess.run(
        [checkout.tool("tspc-sched"), "--system", "--cost-only", "-", "--machine=mini", "--pipeline-stages=4"],
        input=_PIPELINE_TILE, capture_output=True, text=True, check=True,
    )
    return int(json.loads(done.stdout)["schedule_end"])


def _probe_topk_tie(checkout, tests, work):
    """Wrong rows over every tie pattern of four values."""
    done = checkout.python("-c", _TOPK_INTERPRETER_SCRIPT, tests=tests, work=work)
    if done.returncode:
        raise RuntimeError(f"replay failed for another reason: {done.stderr[-2000:]}")
    return int(done.stdout.split()[-1])


_PIPELINE_TILE = (
    "module { tsp_tile.resident @w : tensor<256x16xi8> role \"weight\" arg 0\n"
    "  func.func @tile(%x: vector<16xi8>) -> vector<16xi32> {\n"
    + "".join(
        f"    %m{i} = tsp_tile.matvec @w[{16*i} len 16, 0 len 16], %x : vector<16xi8> -> vector<16xi32>\n"
        for i in range(16)
    )
    + "".join(f"    %s{i} = arith.addi {'%m0' if i == 1 else f'%s{i-1}'}, %m{i} : vector<16xi32>\n" for i in range(1, 16))
    + "    return %s15 : vector<16xi32>\n  }\n}\n"
)

_TOPK_INTERPRETER_SCRIPT = r"""
from itertools import product
import re
import numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from tspc.onnx import import_onnx

table = np.array([23, 109, 5, 97], np.float32)
cases = np.array(list(product((-1., 0., 1.), repeat=4)), np.float32).reshape(-1, 9, 4)
total_wrong = 0
for largest in (0, 1):
    v = h.make_tensor_value_info
    model = h.make_model(
        h.make_graph(
            [
                h.make_node("TopK", ["x", "k"], ["scores", "ids"], largest=largest),
                h.make_node("Gather", ["table", "ids"], ["experts"]),
            ],
            "router",
            [v("x", T.FLOAT, [9, 4]), v("table", T.FLOAT, [4])],
            [v(name, ty, [9, 3]) for name, ty in [("experts", T.FLOAT), ("scores", T.FLOAT), ("ids", T.INT64)]],
            [nh.from_array(np.array([3], np.int64), "k")],
        ),
        opset_imports=[h.make_opsetid("", 18)],
    )
    text = import_onnx(model).source
    wrong = np.zeros(3, int)
    for x in cases:
        vals = {"%a0": x, "%a1": table}
        for line in text.split("func.func @main")[1].splitlines()[1:]:
            s = line.strip()
            if s.startswith("return"):
                got = [vals[k] for k in re.findall(r"%v\d+", s)]
                break
            key, expr = s.split(" = ", 1)
            op = re.search(r"stablehlo\.(\w+)", expr)[1]
            args = [vals[k] for k in re.findall(r"%[av]\d+", expr)]
            if op == "constant":
                if "0x03" in expr:
                    continue
                out = np.full((9, 1), int(re.search(r"dense<(\d+)>", expr)[1]))
            elif op == "slice":
                i = int(re.search(r"start_indices = array<i64: 0, (\d+)>", expr)[1])
                out = args[0][:, i : i + 1]
            elif op == "compare":
                out = (np.greater if " GT," in expr else np.less)(*args)
            elif op == "select":
                out = np.where(*args)
            elif op == "concatenate":
                out = np.concatenate(args, axis=1)
            elif op == "reshape":
                dims = [int(n) for n in expr.split("-> tensor<")[1].split("x")[:-1]]
                out = np.reshape(args[0], dims)
            elif op == "composite" and "opentsp.read_rows" in expr:
                out = args[0][args[1]]
            else:
                raise ValueError(expr)
            vals[key] = out
        ids = np.argsort(-x if largest else x, kind="stable")[:, :3]
        exp = [table[ids], np.take_along_axis(x, ids, 1), ids]
        wrong += [np.any(g != e, axis=1).sum() for g, e in zip(got, exp, strict=True)]
    total_wrong += int(wrong.sum())
print(total_wrong)
"""


# Each probe with the native targets it needs, and the file of the fix it runs at both revisions.
PROBES = {
    "hist-edge-contract-6d4f17c": (_probe_edge_contract, (), "tests/test_source_equivalence.py"),
    "hist-topk-tie-suffix-8616a15": (_probe_topk_tie, (), None),
    "hist-repeated-return-449bad6": (
        _probe_repeated_returns, ("tspc-opt", "tspc-sched"), "tests/test_source_equivalence.py"),
    "hist-weightgroup-race-87c3cce": (
        _probe_weight_groups, ("tspc-immutable-allocation-check",), "compiler/test/immutable-allocation.cpp"),
    "hist-lastread-select-4aea5c1": (
        _probe_mask_reuse, ("tspc-opt", "tspc-sched"), "tests/compiler_qwen_pp16_check.py"),
    "hist-searchwindow-256-e821180": (_probe_search_window, ("tspc-sched",), None),
}


def _replay(repo: Path, item: dict, origin: str, fix: str, builder) -> dict:
    """Run the defect's probe at its origin, at its fix and in this workspace."""
    probe, targets, shared = PROBES[item["id"]]
    measured = {}
    with TemporaryDirectory(prefix="tspc-history-") as td:
        for role, sha in (("origin", origin), ("fix", fix), ("workspace", None)):
            work = Path(td) / role
            work.mkdir()
            if sha is None:
                checkout, tests = Checkout(ROOT, builder and builder.current), TESTS
            else:
                _archive_subdir(repo, sha, "backends/opentsp", work)
                package = work / "backends/opentsp"
                if shared:  # the same test runs at both revisions, and only the fix has it
                    text = subprocess.run(
                        ["git", "-C", str(repo), "show", f"{fix}:backends/opentsp/{shared}"],
                        capture_output=True, check=True,
                    ).stdout
                    (package / shared).write_bytes(text)
                tests = package / "tests"
                checkout = Checkout(package, builder(package, sha, targets) if targets else None)
            run = work / "run"
            run.mkdir()
            measured[role] = probe(checkout, tests, run)
    return measured


def reproduce_from_git_commits(args, *, composition_results: dict | None = None):
    """Execute each historical defect at its origin and at its fix. A record without both runs is unverified."""
    repo = Path(args.repo_root).resolve()
    if not _is_git_repo(repo):
        return {"git_available": False, "note": f"Git repository unavailable at {repo} (pass --repo-root or set TSPC_REPO_ROOT)"}

    build = getattr(args, "build", None)
    cache = getattr(args, "history_cache", None)
    builder = None
    if build:
        builder = HistoryBuilder(Path(build), Path(cache or Path(build) / "history"), available_jobs(8))
    checks = []
    for item in HISTORICAL_DEFECTS:
        orig_ok, origin = _resolve_commit(repo, item["origin_commit"])
        fix_ok, fix = _resolve_commit(repo, item["fix_commit"])
        measured, detail = {}, ""
        if not (orig_ok and fix_ok):
            detail = "unresolved revision"
        elif not _is_ancestor(repo, origin, fix):
            detail = "the fix does not descend from its origin"
        elif PROBES[item["id"]][1] and builder is None:
            detail = "needs --build to compile the historical revisions; not executed"
        else:
            try:
                measured = _replay(repo, item, origin, fix, builder)
                detail = ", ".join(f"{role}={value}" for role, value in measured.items())
            except (RuntimeError, subprocess.CalledProcessError) as exc:
                detail = f"{exc}"
        before = measured.get("origin", 0)
        after = [measured.get(role) for role in ("fix", "workspace")]
        # Cycles only need to fall. Every other probe counts failures, and a fix leaves none.
        limit = before - 1 if item["id"] == "hist-searchwindow-256-e821180" else 0
        checks.append({
            "id": item["id"],
            "gap_family": item["gap_family"],
            "origin_commit": item["origin_commit"],
            "fix_commit": item["fix_commit"],
            "origin_commit_resolved": bool(orig_ok),
            "fix_commit_resolved": bool(fix_ok),
            "origin_executed": "origin" in measured,
            "fix_executed": "fix" in measured,
            "origin_bug_reproduced": bool(measured) and before > after[0],
            "fix_verified_in_workspace": bool(measured) and before > 0 and all(value <= limit for value in after),
            "measured": measured,
            "detail": detail,
        })
    return {"git_available": True, "records": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--opt", required=True)
    ap.add_argument("--sched", required=True)
    ap.add_argument("--repo-root", default=os.environ.get("TSPC_REPO_ROOT", str(ROOT.parents[1])))
    ap.add_argument("--require-git", action="store_true")
    ap.add_argument("--build", type=Path, help="CMake build directory whose LLVM compiles the historical revisions")
    ap.add_argument("--history-cache", type=Path, help="where historical builds are kept (default: BUILD/history)")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    compositions = verify_new_compositions(args)
    git_check = reproduce_from_git_commits(args, composition_results=compositions)
    out = {
        "historical_defects": HISTORICAL_DEFECTS,
        "git_check": git_check,
        "new_compositions": compositions,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(out, indent=2) + "\n")

    if args.require_git:
        assert git_check.get("git_available"), git_check
    if git_check.get("git_available"):
        for rec in git_check["records"]:
            assert rec["origin_commit_resolved"], f"unresolved origin commit: {rec}"
            assert rec["fix_commit_resolved"], f"unresolved fix commit: {rec}"
            assert rec["origin_executed"] and rec["origin_bug_reproduced"], f"origin bug not reproduced: {rec}"
            assert rec["fix_executed"] and rec["fix_verified_in_workspace"], f"unverified fix: {rec}"

    print("Historical defect composition verification passed")


if __name__ == "__main__":
    main()
