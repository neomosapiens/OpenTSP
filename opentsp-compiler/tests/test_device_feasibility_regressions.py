"""Regression tests for joint feasibility soundness, demand continuations, weighted slots, causal wiring, and remat."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator
import torch

HERE = Path(__file__).resolve().parent
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root
BASE = HERE.parent
REPO = BASE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor
from worker_pool import worker_pool


def _tool(env_name, name):
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for root in (REPO / "build" / "bin", BASE / "build" / "bin"):
        cand = root / name
        if cand.exists():
            return cand
    return REPO / "build" / "bin" / name


ARGS = argparse.Namespace(
    driver=_tool("TSPC_IMPORT", "tspc-import"),
    opt=_tool("TSPC_OPT", "tspc-opt"),
    sched=_tool("TSPC_SCHED", "tspc-sched"),
    checker=_tool("TSPC_FEASIBILITY_CHECK", "tspc-feasibility-check"),
)


def _load_machine(name):
    return json.loads((native_source_root(HERE) / "compiler" / "machines" / f"{name}.json").read_text())


def _call_checker(payload):
    proc = subprocess.run(
        [str(ARGS.checker)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"tspc-feasibility-check failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[:400]}"
        )
    return json.loads(proc.stdout.decode())


def _compile_onnx_ir3(graph, machine):
    raw = graph.SerializeToString(deterministic=True)
    root = d.invoke(ARGS.driver, ["--format=onnx"], raw)
    return d.invoke(
        ARGS.opt,
        [f"--tspc-machine={machine}", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile"],
        root,
    )


def _balanced_tree_graph_i32():
    nodes = []
    leaves = []
    counter = [0]

    def split_down(name, rows):
        if rows == 1:
            leaves.append(name)
            return
        idx = counter[0]
        counter[0] += 1
        left, right = f"s{idx}L", f"s{idx}R"
        nodes.append(h.make_node("Split", [name], [left, right], axis=0, num_outputs=2))
        split_down(left, rows // 2)
        split_down(right, rows // 2)

    split_down("x", 8192)
    level = leaves
    lvl_idx = 0
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            out_name = "y" if len(level) == 2 else f"t{lvl_idx}_{i // 2}"
            nodes.append(h.make_node("Add", [level[i], level[i + 1]], [out_name]))
            nxt.append(out_name)
        level = nxt
        lvl_idx += 1
    return model(nodes, [tensor("x", [8192, 16], T.INT32)], [tensor("y", [1, 16], T.INT32)])


def _reverse_sum_chain_i32(length):
    nodes = [h.make_node("Add", ["x", "x"], ["v0"])]
    for i in range(1, length):
        nodes.append(h.make_node("Add" if i % 2 else "Sub", [f"v{i - 1}", "x"], [f"v{i}"]))
    cur = f"v{length - 1}"
    for i in range(length - 2, -1, -1):
        nxt = f"s{i}" if i > 0 else "y"
        nodes.append(h.make_node("Add", [cur, f"v{i}"], [nxt]))
        cur = nxt
    return model(nodes, [tensor("x", [16], T.INT32)], [tensor("y", [16], T.INT32)])


def _adverse_dag_31_i32():
    nodes = []
    for i in range(8):
        src_a = "x" if i == 0 else f"a{i - 1}"
        src_b = "y" if i == 0 else f"b{i - 1}"
        nodes.append(h.make_node("Add" if i % 2 == 0 else "Sub", [src_a, "x"], [f"a{i}"]))
        nodes.append(h.make_node("Sub" if i % 2 == 0 else "Add", [src_b, "y"], [f"b{i}"]))
    cur_a = "a0"
    for i in range(1, 8):
        nxt = f"sa{i}"
        nodes.append(h.make_node("Add", [cur_a, f"a{i}"], [nxt]))
        cur_a = nxt
    cur_b = "b0"
    for i in range(1, 8):
        nxt = f"sb{i}"
        nodes.append(h.make_node("Add", [cur_b, f"b{i}"], [nxt]))
        cur_b = nxt
    nodes.append(h.make_node("Add", [cur_a, cur_b], ["z"]))
    return model(nodes, [tensor("x", [16], T.INT32), tensor("y", [16], T.INT32)], [tensor("z", [16], T.INT32)])


# The balanced tree of 8,192 rows is 13 additions deep, so 14 words hold every partial sum on mini. On ref a word
# holds 20 rows, which do not halve evenly: the lowest order found needs 19 words with the shifted parts.
CAP_WORDS = {"mini": 14, "ref": 24}


def _limited_program(name):
    if name == "sum":
        graph = model(
            [h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
            [tensor("x", [100000], T.FLOAT)], [tensor("y", [], T.FLOAT)],
            [h.make_tensor("axes", T.INT64, [1], [0])],
        )
        x = ((np.arange(100000) % 7) - 3).astype(np.float32)
        return graph, x, x.sum(dtype=np.float32)
    x = ((np.arange(8192 * 16, dtype=np.int32) % 19) - 9).reshape(8192, 16)
    return _balanced_tree_graph_i32(), x, x.sum(axis=0, keepdims=True, dtype=np.int32)


def _bank1_words(profile, manifest, elf_text, ir4):
    """Four-byte Bank-1 words every image writes or inherits, one count per image."""
    bank_bit = 1 << _load_machine(profile)["bank_bit"]
    counts = []
    # The listing of a paged image ends where its text pages begin. The schedule has every instruction.
    streams = re.split(r"begin_op = ", ir4)[:-1] if manifest.get("images") else [ir4]
    images = manifest.get("images") or [{"live_in": []}]
    assert len(streams) == len(images), (len(streams), len(images))
    for image, stream in zip(images, streams):
        planes = {(int(sl), int(addr, 16)) for sl, addr in
                  re.findall(r'queue = (\d+) : i64, text = "write (0x[0-9a-f]+)', stream)}
        planes |= {(sl, addr) for _, addr, *slices in image["live_in"] for sl in slices}
        planes = {p for p in planes if p[1] & bank_bit}
        assert len(planes) % 4 == 0, len(planes)
        counts.append(len(planes) // 4)
    return counts


def _run_limited(profile, name, mode, limit):
    """Compile and run one program under one limit. Returns what the caller checks."""
    graph, x, expected = _limited_program(name)
    raw = graph.SerializeToString(deterministic=True)
    with tempfile.TemporaryDirectory() as tmp:
        if limit in ("narrow", "wide"):
            spec = Path(tmp) / "causal.json"
            spec.write_text(json.dumps({"reveal_step": 1, "branches": [
                {"name": "only", "offline_masks": [1 if limit == "narrow" else 2],
                 "input_available_step": [0], "actions": []}]}))
            opts = f"causal-spec={spec}"
        else:
            opts = f"sram-words={limit}"
        if mode == "mandatory":
            opts += " mandatory-only=true"
        target = f"--tspc-machine={profile}"
        flags = [target, "--tsp-semantics", "--tsp-structure", *(["--tsp-merge"] if mode == "selected" else []),
                 "--tsp-distribute", "--tsp-tile", f"--tsp-schedule={opts}"]
        run = subprocess.run([str(ARGS.opt), *flags], input=d.invoke(ARGS.driver, ["--format=onnx"], raw),
                             capture_output=True, timeout=300)
        if run.returncode:
            return {"error": run.stderr.decode(errors="replace")[:400]}
        check = subprocess.run([str(ARGS.opt), target, "--verify-roundtrip"], input=run.stdout, capture_output=True,
                               timeout=300)
        text, meta = Path(tmp) / "run.ots", Path(tmp) / "run.json"
        d.invoke(ARGS.sched, ["-", f"--machine={profile}", "-o", text, "--ots-asm", os.environ["OTS_ASM"],
                              "--manifest", meta], run.stdout)
        manifest = json.loads(meta.read_text())
        images = manifest.get("images")
        elf = ([d.iss.assemble(image["assembly"], os.environ["OTS_ASM"]) for image in images] if images
               else d.iss.assemble(text.read_text(), os.environ["OTS_ASM"]))
        words = _bank1_words(profile, manifest, text.read_text(), run.stdout.decode())
        cycles = d.execute(profile, elf, manifest, {"x": x}, {"y": expected},
                           comparator=lambda _, got, want: np.testing.assert_array_equal(got, want, strict=True))["cycles"]
    ir4 = run.stdout.decode()
    return {"verified": check.returncode == 0, "images": len(images or [1]), "words": words, "cycles": cycles,
            "sram_words": sorted(set(re.findall(r"sram_words = (\d+)", ir4))),
            "layouts": sorted(set(re.findall(r'layout_policy = "(\w+)"', ir4))),
            "ir4": ir4 if (profile, name, mode, limit) == ("mini", "tree", "selected", CAP_WORDS["mini"]) else ""}


class TestDeviceFeasibilityRegressions(unittest.TestCase):
    def test_01_reducesum_100k_mini_streams_and_executes_iss(self):
        red = model(
            [h.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
            [tensor("x", [100000], T.FLOAT)],
            [tensor("y", [], T.FLOAT)],
            [h.make_tensor("axes", T.INT64, [1], [0])],
        )
        raw = red.SerializeToString(deterministic=True)
        x = ((np.arange(100000) % 7) - 3).astype(np.float32)
        expected = np.asarray(ReferenceEvaluator(red).run(None, {"x": x})[0], dtype=np.float32)

        for mode in ("mandatory", "selected"):
            elf, manifest, _ = d.compile_program(ARGS, "mini", mode, raw)
            self.assertEqual(manifest.get("format"), "opentsp.image-sequence.v1")
            self.assertIs(manifest.get("demand_args"), True)
            self.assertGreaterEqual(len(manifest["images"]), 2)
            for frame in manifest["images"][:-1]:
                self.assertEqual(frame["results"], [])
            res = d.execute("mini", elf, manifest, {"x": x}, {"y": expected})
            self.assertGreater(res["cycles"], 0)

    def test_02_oversized_balanced_tree_mini_executes_iss(self):
        tree = _balanced_tree_graph_i32()
        raw = tree.SerializeToString(deterministic=True)
        x = ((np.arange(8192 * 16, dtype=np.int32) % 19) - 9).reshape(8192, 16)
        expected = x.sum(axis=0, keepdims=True, dtype=np.int32)

        for mode in ("mandatory", "selected"):
            elf, manifest, _ = d.compile_program(ARGS, "mini", mode, raw)
            self.assertEqual(manifest.get("format"), "opentsp.image-sequence.v1")
            self.assertIs(manifest.get("demand_args"), True)
            self.assertGreaterEqual(len(manifest["images"]), 2)
            self.assertLessEqual(max(len(img["live_out"]) for img in manifest["images"]), 32)
            for frame in manifest["images"][:-1]:
                self.assertEqual(frame["results"], [])
            res = d.execute("mini", elf, manifest, {"x": x}, {"y": expected})
            self.assertGreater(res["cycles"], 0)

    def test_03_variable_width_memory_6_vs_9_orders(self):
        # Variable-width memory model:
        # 0=a(Neg, w=4), 1=c(Abs, w=4), 2=b(Sum(a), w=1), 3=d(Sum(c), w=1), 4=z(b+d, w=1).
        deps = [[], [], [0], [1], [2, 3]]
        weights = [4, 4, 1, 1, 1]

        masks6 = [63] * 5
        masks5 = [31] * 5
        feas = _call_checker(
            {
                "mode": "slot",
                "deps": deps,
                "masks": masks6,
                "weights": weights,
                "outputs": [4],
                "slots": 6,
                "allow_replay": False,
                "use_mandatory": True,
            }
        )
        self.assertEqual(feas["verdict"], "Feasible", feas)
        ver = _call_checker(
            {
                "mode": "verify_slot",
                "deps": deps,
                "masks": masks6,
                "weights": weights,
                "outputs": [4],
                "slots": 6,
                "steps": feas["steps"],
            }
        )
        self.assertTrue(ver["valid"], ver)
        emit_order = [st["node"] for st in feas["steps"] if st["op"] == "emit"]
        self.assertIn(emit_order, ([0, 2, 1, 3, 4], [1, 3, 0, 2, 4]), emit_order)

        infeas = _call_checker(
            {
                "mode": "slot",
                "deps": deps,
                "masks": masks5,
                "weights": weights,
                "outputs": [4],
                "slots": 5,
                "allow_replay": True,
                "use_mandatory": True,
            }
        )
        self.assertEqual(infeas["verdict"], "PhysicalImpossibility", infeas)

        # Explicitly verify both peak-6 schedules pass and all 4 peak-9 schedules fail under 6 word slots.
        abcdz_steps = [
            {"op": "emit", "node": 0, "slot": 0},
            {"op": "emit", "node": 2, "slot": 4},
            {"op": "drop", "node": 0, "slot": 0},
            {"op": "emit", "node": 1, "slot": 0},
            {"op": "emit", "node": 3, "slot": 5},
            {"op": "drop", "node": 1, "slot": 0},
            {"op": "emit", "node": 4, "slot": 0},
        ]
        cdabz_steps = [
            {"op": "emit", "node": 1, "slot": 0},
            {"op": "emit", "node": 3, "slot": 4},
            {"op": "drop", "node": 1, "slot": 0},
            {"op": "emit", "node": 0, "slot": 0},
            {"op": "emit", "node": 2, "slot": 5},
            {"op": "drop", "node": 0, "slot": 0},
            {"op": "emit", "node": 4, "slot": 0},
        ]
        for ok_steps in (abcdz_steps, cdabz_steps):
            ok = _call_checker(
                {"mode": "verify_slot", "deps": deps, "masks": masks6, "weights": weights,
                 "outputs": [4], "slots": 6, "steps": ok_steps}
            )
            self.assertTrue(ok["valid"], ok)

        peak9_orders = (
            [0, 1, 2, 3, 4],  # acbdz
            [0, 1, 3, 2, 4],  # acdbz
            [1, 0, 2, 3, 4],  # cabdz
            [1, 0, 3, 2, 4],  # cadbz
        )
        for ord_seq in peak9_orders:
            for second_slot in (4, 2):
                steps = [
                    {"op": "emit", "node": ord_seq[0], "slot": 0},
                    {"op": "emit", "node": ord_seq[1], "slot": second_slot},
                    {"op": "emit", "node": ord_seq[2], "slot": 4},
                    {"op": "emit", "node": ord_seq[3], "slot": 5},
                    {"op": "emit", "node": ord_seq[4], "slot": 0},
                ]
                bad = _call_checker(
                    {"mode": "verify_slot", "deps": deps, "masks": masks6, "weights": weights,
                     "outputs": [4], "slots": 6, "steps": steps}
                )
                self.assertFalse(bad["valid"], (ord_seq, second_slot, bad))

        # Native ONNX x:[4, 16] f32 execution on mini ISS across mandatory, selected, and sram-words=9. The sums add
        # neighbors first (tspc/docs/numerics/README.md), which keeps more partial sums alive than a running total did.
        mem64 = model(
            [
                h.make_node("Neg", ["x"], ["a"]),
                h.make_node("Abs", ["x"], ["c"]),
                h.make_node("ReduceSum", ["a", "ax"], ["b"], keepdims=0),
                h.make_node("ReduceSum", ["c", "ax"], ["d"], keepdims=0),
                h.make_node("Add", ["b", "d"], ["z"]),
            ],
            [tensor("x", [4, 16], T.FLOAT)],
            [tensor("z", [], T.FLOAT)],
            [h.make_tensor("ax", T.INT64, [2], [0, 1])],
        )
        raw = mem64.SerializeToString(deterministic=True)
        x = ((np.arange(64) % 9) - 4).reshape(4, 16).astype(np.float32)
        ref = np.asarray(ReferenceEvaluator(mem64).run(None, {"x": x})[0], dtype=np.float32)
        for mode, sched_opt in (("mandatory", None), ("selected", None), ("mandatory", "sram-words=9 mandatory-only=true")):
            elf, manifest, _ = d.compile_program(ARGS, "mini", mode, raw, schedule_opts=sched_opt)
            res = d.execute("mini", elf, manifest, {"x": x}, {"z": ref})
            self.assertGreater(res["cycles"], 0)

    def test_04_stage4_remat_above_60_slots_and_sram_words_zero(self):
        # Part A: 63-op reverse-summed chain under sram-words=61 (> 60 ceiling) -> Stage 4 remat + ISS.
        g63 = _reverse_sum_chain_i32(63)
        raw63 = g63.SerializeToString(deterministic=True)
        x63 = ((np.arange(16, dtype=np.int32) % 7) - 3)
        ref63 = np.asarray(ReferenceEvaluator(g63).run(None, {"x": x63})[0], dtype=np.int32)
        elf, manifest, _ = d.compile_program(ARGS, "mini", "selected", raw63, schedule_opts="sram-words=61")
        res = d.execute("mini", elf, manifest, {"x": x63}, {"y": ref63})
        self.assertGreater(res["cycles"], 0)

        # Part B: tspc-feasibility-check supports 65 slots cleanly (no 60-slot ceiling / uint64 mask limit).
        deps65 = [[] for _ in range(65)]
        outs65 = list(range(65))
        res65 = _call_checker(
            {
                "mode": "slot",
                "deps": deps65,
                "outputs": outs65,
                "slots": 65,
                "masks": [],
                "allow_replay": True,
                "use_mandatory": True,
            }
        )
        self.assertEqual(res65["verdict"], "Feasible", res65)
        self.assertTrue(any(st["op"] == "emit" and st["slot"] == 64 for st in res65["steps"]), res65["steps"])
        ver65 = _call_checker(
            {"mode": "verify_slot", "deps": deps65, "outputs": outs65, "slots": 65, "masks": [], "steps": res65["steps"]}
        )
        self.assertTrue(ver65["valid"], ver65)

        imp64 = _call_checker(
            {
                "mode": "slot",
                "deps": deps65,
                "outputs": outs65,
                "slots": 64,
                "masks": [],
                "allow_replay": True,
                "use_mandatory": True,
            }
        )
        self.assertEqual(imp64["verdict"], "PhysicalImpossibility", imp64)

        # Part C: Tight Bank-1 custom machine triggers Stage 4 pure recomputation with sram-words=0.
        mach = _load_machine("mini")
        mach["profile"] = "test_tight_bank1"
        mach["slices_per_hemisphere"] = 16
        mach["words"] = 8
        mach["bank_bit"] = 2
        g58 = _reverse_sum_chain_i32(58)
        raw58 = g58.SerializeToString(deterministic=True)
        root58 = d.invoke(ARGS.driver, ["--format=onnx"], raw58)
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "tight.json"
            mpath.write_text(json.dumps(mach))
            tile58 = d.invoke(
                ARGS.opt,
                [f"--tspc-machine={mpath}", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile"],
                root58,
            )
            sched_proc = subprocess.run(
                [str(ARGS.opt), f"--tspc-machine={mpath}", "--tsp-schedule"],
                input=tile58,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(
                sched_proc.returncode,
                0,
                sched_proc.stderr.decode(errors="replace")[:500],
            )
            ir4_58 = sched_proc.stdout.decode()
            m_ep = re.search(r"execution_plan = array<i64:\s*([^>]+)>", ir4_58)
            self.assertIsNotNone(m_ep, "expected Stage 4 execution_plan with sram-words=0")
            steps58 = [int(v.strip()) for v in m_ep.group(1).split(",")]
            self.assertTrue(any(v < 0 for v in steps58), ("expected rematerialization drop step", steps58))
            rt = subprocess.run(
                [str(ARGS.opt), f"--tspc-machine={mpath}", "--verify-roundtrip"],
                input=sched_proc.stdout,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(rt.returncode, 0, rt.stderr.decode(errors="replace")[:500])

    def test_05_mandatory_route_recovers_fetch_gap_stall(self):
        mach = _load_machine("mini")
        mach["profile"] = "test_fetch_gap_mand"
        mach["iq_units"] = 32
        mach["fetch_block"] = 8
        mach["fetch_rate"] = 1
        mach["fetch_latency"] = 48

        g = model(
            [h.make_node("Add", ["x", "y"], ["z"])],
            [tensor("x", [1, 16], T.INT32), tensor("y", [128, 16], T.INT32)],
            [tensor("z", [128, 16], T.INT32)],
        )
        root = d.invoke(ARGS.driver, ["--format=onnx"], g.SerializeToString(deterministic=True))
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "fg.json"
            mpath.write_text(json.dumps(mach))
            tile_ir = d.invoke(
                ARGS.opt,
                [f"--tspc-machine={mpath}", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile"],
                root,
            )
            for mand in ("false", "true"):
                res = subprocess.run(
                    [str(ARGS.opt), f"--tspc-machine={mpath}", f"--tsp-schedule=sram-words=128 mandatory-only={mand}"],
                    input=tile_ir,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(res.returncode, 0, (mand, res.stderr.decode(errors="replace")[:500]))
                out_text = res.stdout.decode()
                self.assertIn("fetch_gap = ", out_text, f"expected fetch_gap recovery for mandatory-only={mand}")
                rt = subprocess.run(
                    [str(ARGS.opt), f"--tspc-machine={mpath}", "--verify-roundtrip"],
                    input=res.stdout,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(rt.returncode, 0, rt.stderr.decode(errors="replace")[:500])

    def test_06_hardened_certificate_validation_and_production_causal_wiring(self):
        # Part A: validate_certificate hardening in tspc-feasibility-check.
        bad_cone = _call_checker(
            {
                "mode": "validate_certificate",
                "budget_exhausted": False,
                "certificate": {
                    "kind": "input_cone_exceeds_sram",
                    "required_bytes": 400000,
                    "available_bytes": 360448,
                    "explored_states": 0,
                    "detail": "cone",
                },
            }
        )
        self.assertFalse(bad_cone["valid"], bad_cone)

        for kind in (
            "empty_placement_domain",
            "necessary_byte_bound",
            "exhaustive_state_space",
            "no_common_causal_offline_layout",
        ):
            empty_det = _call_checker(
                {
                    "mode": "validate_certificate",
                    "budget_exhausted": False,
                    "certificate": {
                        "kind": kind,
                        "required_bytes": 384000,
                        "available_bytes": 360448,
                        "explored_states": 1,
                        "detail": "",
                    },
                }
            )
            self.assertFalse(empty_det["valid"], (kind, empty_det))

        feasible_slot_q = {"deps": [[]], "slots": 1, "masks": [1], "outputs": [0]}
        for kind in ("exhaustive_state_space", "empty_placement_domain"):
            bad_sq = _call_checker(
                {
                    "mode": "validate_certificate",
                    "budget_exhausted": False,
                    "slot_query": feasible_slot_q,
                    "certificate": {
                        "kind": kind,
                        "required_bytes": 0,
                        "available_bytes": 0,
                        "explored_states": 5,
                        "detail": "claimed impossible on feasible slot query",
                    },
                }
            )
            self.assertFalse(bad_sq["valid"], (kind, bad_sq))

        bad_cq = _call_checker(
            {
                "mode": "validate_certificate",
                "budget_exhausted": False,
                "causal_query": {
                    "reveal_step": 1,
                    "branches": [
                        {"name": "a", "offline_masks": [1, 2], "input_available_step": [], "actions": []},
                        {"name": "b", "offline_masks": [2], "input_available_step": [], "actions": []},
                    ],
                },
                "certificate": {
                    "kind": "no_common_causal_offline_layout",
                    "required_bytes": 2,
                    "available_bytes": 0,
                    "explored_states": 2,
                    "detail": "claimed disjoint when mask 2 is shared",
                },
            }
        )
        self.assertFalse(bad_cq["valid"], bad_cq)

        good_nb = _call_checker(
            {
                "mode": "validate_certificate",
                "budget_exhausted": False,
                "byte_query": {"machine": "mini", "pinned_bytes": [384000]},
                "certificate": {
                    "kind": "necessary_byte_bound",
                    "required_bytes": 384000,
                    "available_bytes": 360448,
                    "explored_states": 0,
                    "detail": "pinned persistent state exceeds physical SRAM",
                },
            }
        )
        self.assertTrue(good_nb["valid"], good_nb)

        good_cq = _call_checker(
            {
                "mode": "validate_certificate",
                "budget_exhausted": False,
                "causal_query": {
                    "reveal_step": 1,
                    "branches": [
                        {"name": "a", "offline_masks": [1], "input_available_step": [], "actions": []},
                        {"name": "b", "offline_masks": [2], "input_available_step": [], "actions": []},
                    ],
                },
                "certificate": {
                    "kind": "no_common_causal_offline_layout",
                    "required_bytes": 2,
                    "available_bytes": 0,
                    "explored_states": 1,
                    "detail": "disjoint branch masks",
                },
            }
        )
        self.assertTrue(good_cq["valid"], good_cq)

        # Part B: Production Schedule.cpp emits validated necessary_byte_bound on 384,000 B pinned state.
        class OversizedState(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(96000, dtype=torch.float32))

            def forward(self, x):
                self.state.add_(x)
                return self.state.clone()

        state_prog = torch.export.export(OversizedState(), (torch.ones(1, dtype=torch.float32),))
        state_blob = io.BytesIO()
        torch.export.save(state_prog, state_blob)
        state_root = d.invoke(ARGS.driver, ["--format=export"], state_blob.getvalue())
        state_res = subprocess.run(
            [str(ARGS.opt), "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute",
             "--tsp-tile", "--tsp-schedule"],
            input=state_root,
            capture_output=True,
            timeout=30,
        )
        self.assertNotEqual(state_res.returncode, 0)
        state_err = state_res.stderr.decode(errors="replace")
        for needle in ("PhysicalImpossibility", "necessary_byte_bound", "384000", "360448"):
            self.assertIn(needle, state_err, state_err[:500])

        # Part C: Production Schedule.cpp solveCausalStrategy wiring via --tsp-schedule=causal-spec=<json>.
        simple_ir3 = _compile_onnx_ir3(
            model([h.make_node("Add", ["x", "y"], ["z"])], [tensor("x", [16], T.INT32), tensor("y", [16], T.INT32)],
                  [tensor("z", [16], T.INT32)]),
            "mini",
        )
        with tempfile.TemporaryDirectory() as tmp:
            disjoint_p = Path(tmp) / "disjoint.json"
            disjoint_p.write_text(
                json.dumps(
                    {
                        "reveal_step": 1,
                        "branches": [
                            {"name": "left", "offline_masks": [1], "input_available_step": [0],
                             "actions": [{"step": 0, "required_inputs": [0]}]},
                            {"name": "right", "offline_masks": [2], "input_available_step": [0],
                             "actions": [{"step": 0, "required_inputs": [0]}]},
                        ],
                    }
                )
            )
            r_dis = subprocess.run(
                [str(ARGS.opt), "--tspc-machine=mini", f"--tsp-schedule=causal-spec={disjoint_p}"],
                input=simple_ir3,
                capture_output=True,
                timeout=30,
            )
            self.assertNotEqual(r_dis.returncode, 0)
            dis_err = r_dis.stderr.decode(errors="replace")
            self.assertIn("PhysicalImpossibility", dis_err)
            self.assertIn("no_common_causal_offline_layout", dis_err)

            future_p = Path(tmp) / "future.json"
            future_p.write_text(
                json.dumps(
                    {
                        "reveal_step": 1,
                        "branches": [
                            {"name": "future", "offline_masks": [1], "input_available_step": [2],
                             "actions": [{"step": 0, "required_inputs": [0]}]},
                        ],
                    }
                )
            )
            r_fut = subprocess.run(
                [str(ARGS.opt), "--tspc-machine=mini", f"--tsp-schedule=causal-spec={future_p}"],
                input=simple_ir3,
                capture_output=True,
                timeout=30,
            )
            self.assertNotEqual(r_fut.returncode, 0)
            fut_err = r_fut.stderr.decode(errors="replace")
            self.assertIn("PhysicalImpossibility", fut_err)
            self.assertIn("future_input_dependency", fut_err)

            common_p = Path(tmp) / "common.json"
            common_p.write_text(
                json.dumps(
                    {
                        "reveal_step": 1,
                        "branches": [
                            {"name": "b0", "offline_masks": [1, 2], "input_available_step": [0],
                             "actions": [{"step": 0, "required_inputs": [0]}]},
                            {"name": "b1", "offline_masks": [2], "input_available_step": [0],
                             "actions": [{"step": 0, "required_inputs": [0]}]},
                        ],
                    }
                )
            )
            r_ok = subprocess.run(
                [str(ARGS.opt), "--tspc-machine=mini", f"--tsp-schedule=causal-spec={common_p}"],
                input=simple_ir3,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr.decode(errors="replace")[:500])
            self.assertIn('layout_policy = "wide_banks"', r_ok.stdout.decode())
            rt = subprocess.run(
                [str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"],
                input=r_ok.stdout,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(rt.returncode, 0, rt.stderr.decode(errors="replace")[:500])

    def test_10_impossibility_needs_the_query_that_proves_it(self):
        """A bare claim, another query's proof and altered figures are all refused."""
        branch = {"input_available_step": [], "actions": []}
        proofs = {
            "necessary_byte_bound": ({"byte_query": {"machine": "mini", "pinned_bytes": [200000, 184000]}},
                                     (384000, 360448, 0)),
            "exhaustive_state_space": ({"slot_query": {"deps": [[], [], [0, 1]], "slots": 2, "masks": [3, 3, 3]}}, None),
            "empty_placement_domain": ({"slot_query": {"deps": [[]], "slots": 1, "masks": [0]}}, (1, 1, 0)),
            "output_arity_exceeds_slots": (
                {"slot_query": {"deps": [[], []], "slots": 1, "masks": [1, 1], "outputs": [0, 1]}}, (2, 1, 0)),
            "no_common_causal_offline_layout": ({"causal_query": {"reveal_step": 1, "branches": [
                {"name": "a", "offline_masks": [1], **branch}, {"name": "b", "offline_masks": [2], **branch}]}}, (2, 0, 1)),
            "future_input_dependency": ({"causal_query": {"reveal_step": 0, "branches": [
                {"name": "a", "offline_masks": [1], "input_available_step": [3],
                 "actions": [{"step": 1, "required_inputs": [0]}]}]}}, (1, 3, 0)),
        }
        fields = ("required_bytes", "available_bytes", "explored_states")
        feasible = {
            "byte_query": {"machine": "mini", "pinned_bytes": [360448]},
            "slot_query": {"deps": [[]], "slots": 1, "masks": [1], "outputs": [0]},
            "causal_query": {"reveal_step": 1, "branches": [{"name": "a", "offline_masks": [1], **branch}]},
        }

        def valid(certificate, **query):
            return _call_checker({"mode": "validate_certificate", "budget_exhausted": False,
                                  "certificate": certificate, **query})["valid"]

        for kind, (query, figures) in proofs.items():
            if figures is None:
                solved = _call_checker({"mode": "slot", **query["slot_query"]})
                self.assertEqual(solved["certificate"]["kind"], kind, solved)
                figures = tuple(solved["certificate"][f] for f in fields)
            certificate = {"kind": kind, "detail": "x", **dict(zip(fields, figures))}
            needed = next(iter(query))
            with self.subTest(kind=kind):
                self.assertTrue(valid(certificate, **query))
                self.assertFalse(valid(certificate))
                self.assertFalse(valid({"kind": kind, "detail": "x", **dict(zip(fields, (2, 1, 1)))}))
                self.assertFalse(valid(certificate, **{needed: feasible[needed]}))
                for other, control in feasible.items():
                    if other != needed:
                        self.assertFalse(valid(certificate, **{other: control}), other)
                for field in fields:
                    self.assertFalse(valid({**certificate, field: certificate[field] + 1}, **query), field)

    def test_09_continuations_honour_word_cap_and_layout(self):
        """Oversized sum and tree, under the limits that used to be dropped."""
        cases = [(profile, name, mode, limit) for profile in ("mini", "ref") for name in ("sum", "tree")
                 for mode in ("mandatory", "selected") for limit in (1, CAP_WORDS[profile], "narrow", "wide")]
        with worker_pool(2) as pool:
            results = {case: pool.submit(_run_limited, *case) for case in cases}
            for case, future in results.items():
                with self.subTest(case=case):
                    got, limit = future.result(), case[3]
                    if limit == 1:
                        # An addition of two partial sums needs more than one word.
                        self.assertRegex(got["error"], "PlanningUnresolved|PhysicalImpossibility")
                        continue
                    self.assertNotIn("error", got)
                    self.assertTrue(got["verified"])
                    self.assertGreater(got["cycles"], 0)
                    if isinstance(limit, int):
                        self.assertLessEqual(max(got["words"]), limit)
                        self.assertEqual(got["sram_words"], [str(limit)])
                    else:
                        # A schedule of one image names its layout only when that is not the default, narrow.
                        named = limit == "wide" or got["images"] > 1
                        self.assertEqual(got["layouts"], [f"{limit}_banks"] if named else [])
        cap = CAP_WORDS["mini"]
        source = results["mini", "tree", "selected", cap].result()["ir4"]
        for old, new in ((f"sram_words = {cap}", f"sram_words = {cap - 1}"), (f"sram_words = {cap}", "sram_words = 0"),
                         (f"sram_words = {cap} : i64", f"sram_wordz = {cap} : i64")):
            with self.subTest(new=new):
                self.assertIn(old, source)
                check = subprocess.run([str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"],
                                       input=source.replace(old, new).encode(), capture_output=True, timeout=300)
                self.assertNotEqual(check.returncode, 0)

    def test_11_branches_revealed_before_launch_dispatch_to_their_own_layout(self):
        """Disjoint layout domains give two schedules and a checked table, and each one runs."""
        rng = np.random.default_rng(411)
        for profile, lanes in d.PROFILES.items():
            graph = model([h.make_node("Add", ["x", "y"], ["t"]), h.make_node("Mul", ["t", "y"], ["z"])],
                          [tensor("x", [1, lanes], T.INT32), tensor("y", [1, lanes], T.INT32)],
                          [tensor("z", [1, lanes], T.INT32)])
            ir3 = _compile_onnx_ir3(graph, profile)
            feeds = {k: rng.integers(-9, 9, (1, lanes), dtype=np.int32) for k in ("x", "y")}
            want = {"z": ReferenceEvaluator(graph).run(None, feeds)[0]}
            target = f"--tspc-machine={profile}"

            def spec(folder, reveal, **domains):
                path = Path(folder) / "causal.json"
                path.write_text(json.dumps({"reveal_step": reveal, "branches": [
                    {"name": name, "offline_masks": masks, "input_available_step": [0, 0],
                     "actions": [{"step": 0, "required_inputs": [0, 1]}]} for name, masks in domains.items()]}))
                return f"--tsp-schedule=causal-spec={path}"

            def opt(flags, source):
                return subprocess.run([str(ARGS.opt), target, *flags], input=source, capture_output=True, timeout=60)

            def emit(ir4, folder, *flags):
                text, meta = Path(folder) / "run.ots", Path(folder) / "run.json"
                run = subprocess.run([str(ARGS.sched), "-", f"--machine={profile}", "-o", text, "--manifest", meta,
                                      "--ots-asm", os.environ["OTS_ASM"], *flags],
                                     input=ir4, capture_output=True, timeout=60)
                return run, text, meta

            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                for order in (("left", "right"), ("right", "left")):
                    domains = {"left": [1], "right": [2]}
                    run = opt([spec(tmp, 0, **{name: domains[name] for name in order})], ir3)
                    self.assertEqual(run.returncode, 0, run.stderr.decode()[:500])
                    ir4 = run.stdout
                    check = opt(["--verify-roundtrip"], ir4)
                    self.assertEqual(check.returncode, 0, check.stderr.decode()[:500])
                    listings = {}
                    for name in order:
                        out, text, meta = emit(ir4, tmp, f"--branch={name}")
                        self.assertEqual(out.returncode, 0, out.stderr.decode()[:500])
                        elf = d.iss.assemble(text.read_text(), os.environ["OTS_ASM"])
                        self.assertGreater(d.execute(profile, elf, json.loads(meta.read_text()), feeds, want)["cycles"], 0)
                        listings[name] = text.read_text()
                    for name, layout in domains.items():
                        alone = opt([spec(tmp, 0, only=layout)], ir3)
                        self.assertEqual(alone.returncode, 0, alone.stderr.decode()[:500])
                        out, text, _ = emit(alone.stdout, tmp)
                        self.assertEqual(out.returncode, 0, out.stderr.decode()[:500])
                        self.assertEqual(text.read_text(), listings[name], name)
                        self.assertNotEqual(emit(alone.stdout, tmp, "--branch=only")[0].returncode, 0)
                    for flags in ((), ("--branch=other",)):
                        out = emit(ir4, tmp, *flags)[0]
                        self.assertNotEqual(out.returncode, 0)
                        self.assertIn("--branch must name the revealed branch", out.stderr.decode())

                source = ir4.decode()
                changes = {
                    "variant": source.replace("variant = 0 : i64", "variant = 9 : i64"),
                    "same variant": source.replace("variant = 1 : i64", "variant = 0 : i64"),
                    "swapped": source.replace("variant = 0 : i64", "variant = 7 : i64").replace(
                        "variant = 1 : i64", "variant = 0 : i64").replace("variant = 7 : i64", "variant = 1 : i64"),
                    "domain": source.replace("offline_masks = array<i64: 1>", "offline_masks = array<i64: 2>"),
                    "name": source.replace('name = "left"', 'name = "right"'),
                }
                for change, text in changes.items():
                    self.assertNotEqual(text, source, change)
                    self.assertNotEqual(opt(["--verify-roundtrip"], text.encode()).returncode, 0, change)

                # A layout every branch allows needs no dispatch, and an unrevealed branch may not have one.
                shared = opt([spec(tmp, 0, a=[1, 2], b=[2])], ir3)
                self.assertEqual(shared.returncode, 0, shared.stderr.decode()[:500])
                self.assertNotIn("causal_dispatch", shared.stdout.decode())
                self.assertIn('layout_policy = "wide_banks"', shared.stdout.decode())
                late = opt([spec(tmp, 1, left=[1], right=[2])], ir3)
                self.assertNotEqual(late.returncode, 0)
                self.assertIn("no_common_causal_offline_layout", late.stderr.decode())
                self.assertNotEqual(opt([spec(tmp, 0, a=[4])], ir3).returncode, 0)

    def test_07_partition_images_supports_immutable_weight_residents(self):
        asm = os.environ["OTS_ASM"]
        mlir_pos = """module {
  tsp_tile.resident @w : tensor<16x16xf16> role "weight" arg 0
  func.func @tile(%x: vector<16xf16>) -> vector<16xf32> {
    %m0 = tsp_tile.matvec @w[0 len 8, 0 len 16], %x : vector<16xf16> -> vector<16xf32>
    %m1 = tsp_tile.matvec @w[8 len 8, 0 len 16], %x : vector<16xf16> -> vector<16xf32>
    %m2 = tsp_tile.matvec @w[0 len 8, 0 len 16], %x : vector<16xf16> -> vector<16xf32>
    %m3 = tsp_tile.matvec @w[8 len 8, 0 len 16], %x : vector<16xf16> -> vector<16xf32>
    %a0 = arith.addf %m0, %m1 : vector<16xf32>
    %a1 = arith.addf %m2, %m3 : vector<16xf32>
    %out = arith.addf %a0, %a1 : vector<16xf32>
    return %out : vector<16xf32>
  }
}
"""
        mlir_bad = """module {
  tsp_tile.resident @s : tensor<16x16xf16> role "state" arg 0
  func.func @tile(%x: vector<16xf16>, %slot: i32) -> vector<16xf16> {
    tsp_tile.write_row %x, @s[%slot, 0 len 16] : vector<16xf16>
    %y = arith.addf %x, %x : vector<16xf16>
    return %y : vector<16xf16>
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            opath = Path(tmp) / "out.ots"
            mpath = Path(tmp) / "out.json"
            res = subprocess.run(
                [str(ARGS.sched), "-", "--machine=mini", "--image-limit=3", "-o", str(opath),
                 "--ots-asm", asm, "--manifest", str(mpath)],
                input=mlir_pos,
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            manifest = json.loads(mpath.read_text())
            self.assertEqual(manifest.get("format"), "opentsp.image-sequence.v1")
            images = manifest["images"]
            self.assertGreaterEqual(len(images), 2)
            self.assertEqual(images[0]["assembly"], opath.read_text())
            previous = []
            end = 0
            for idx, img in enumerate(images):
                self.assertEqual(img["ordinal"], idx)
                self.assertEqual(img["begin_op"], end)
                self.assertGreater(img["end_op"], img["begin_op"])
                self.assertLessEqual(img["end_op"] - img["begin_op"], 3)
                self.assertEqual(img["live_in"], previous)
                pinned = {(sl, addr) for _, addr, *slots in previous for sl in slots}
                for item in img["preload"]:
                    if item.get("kind") == "block":
                        rows_per_lw = 8 if item.get("dtype", "f16") == "f16" else 16
                        lws = max(1, (item["rows"] + rows_per_lw - 1) // rows_per_lw)
                        for s in item["group"]:
                            for off in range(lws):
                                self.assertNotIn((s, item["base"] + off), pinned)
                    else:
                        h_loc = item["home"]
                        for s in h_loc["slices"]:
                            self.assertNotIn((s, h_loc["addr"]), pinned)
                for item in img["text_words"]:
                    nwords = len(bytes.fromhex(item["hex"])) // 16
                    for j in range(nwords):
                        self.assertNotIn((item["slice"], item["addr"] + j), pinned)
                elf = d.iss.assemble(img["assembly"], asm, tmp)
                self.assertGreater(len(elf), 0)
                end = img["end_op"]
                previous = img["live_out"]
            self.assertEqual(end, 7)
            self.assertEqual(previous, [])

            bad_o = Path(tmp) / "bad.ots"
            bad_m = Path(tmp) / "bad.json"
            res_bad = subprocess.run(
                [str(ARGS.sched), "-", "--machine=mini", "--image-limit=2", "-o", str(bad_o),
                 "--ots-asm", asm, "--manifest", str(bad_m)],
                input=mlir_bad,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertNotEqual(res_bad.returncode, 0, "expected partition_images to reject mutable state resident")
            self.assertNotIn("Unknown command line argument", res_bad.stderr, res_bad.stderr)

    def test_08_min_peak_order_exact_above_24_ops(self):
        g31 = _adverse_dag_31_i32()
        raw = g31.SerializeToString(deterministic=True)
        rng = np.random.default_rng(42)
        feeds = {
            "x": rng.integers(-10, 10, (16,), dtype=np.int32),
            "y": rng.integers(-10, 10, (16,), dtype=np.int32),
        }
        expected = np.asarray(ReferenceEvaluator(g31).run(None, feeds)[0], dtype=np.int32)
        opts = "sram-words=4 mandatory-only=true search-budget=1"
        elf, manifest, _ = d.compile_program(ARGS, "mini", "mandatory", raw, schedule_opts=opts)
        ir4 = d.invoke(
            ARGS.opt,
            ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute",
             "--tsp-tile", f"--tsp-schedule={opts}"],
            d.invoke(ARGS.driver, ["--format=onnx"], raw),
        ).decode()
        m_ep = re.search(r"execution_plan = array<i64:\s*([^>]+)>", ir4)
        self.assertIsNotNone(m_ep, "expected exact min-peak execution_plan for 31-op DAG")
        steps = [int(v.strip()) for v in m_ep.group(1).split(",")]
        self.assertEqual(sorted(steps), list(range(31)), ("expected pure min-peak topological permutation without remat", steps))
        res = d.execute("mini", elf, manifest, feeds, {"z": expected})
        self.assertGreater(res["cycles"], 0)


if __name__ == "__main__":
    unittest.main()
