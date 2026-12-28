"""Regression tests for distributed execution invariants."""
import argparse
from copy import deepcopy
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[1]
for path_entry in (HERE, BASE):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

import compiler_device_distributed as dist_base
import compiler_device_distributed_exec as dex
import compiler_device_execution as d
import profile_matrix_check
from tspc import iss, machine
from tspc._links import verify_links
from tspc.contracts import CompilationError


def _tool(env_name, name):
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for root in (REPO / "build" / "bin", BASE / "build" / "bin"):
        cand = root / name
        if cand.exists():
            return cand
    return REPO / "build" / "bin" / name


def _parse_args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--driver", type=Path, default=_tool("TSPC_IMPORT", "tspc-import"))
    p.add_argument("--opt", type=Path, default=_tool("TSPC_OPT", "tspc-opt"))
    p.add_argument("--sched", type=Path, default=_tool("TSPC_SCHED", "tspc-sched"))
    p.add_argument("--dist-check", type=Path, default=_tool("TSPC_DIST_CHECK", "tspc-dist-check"))
    p.add_argument("--evaluator", type=Path, default=_tool("TSPC_IR_CHECK", "tspc-ir-check"))
    known, rest = p.parse_known_args()
    return known, [sys.argv[0], *rest]


ARGS, UNITTEST_ARGV = _parse_args()


class DistributedExecRegressionTests(unittest.TestCase):
    def test_01_target_specific_floor_diagnostics_and_heldout_profiles(self):
        """30-profile parity, exact profile+field floor diagnostics, F16/FP8 dense, and 2+2 held-out custom targets."""
        supported, rejected = [], []
        discovered = {}
        for fn in sorted(os.listdir(machine.MACHINES)):
            if not fn.endswith(".json"):
                continue
            prof = ("test/" + fn[5:-5]) if fn.startswith("test_") else fn[:-5]
            m = machine.load(prof)
            discovered[prof] = m
            if m.planes_per_hemisphere >= 2 and machine.supports_placement(m.slices_per_hemisphere):
                supported.append((prof, m))
            else:
                rejected.append((prof, m))
        self.assertEqual(len(supported), 24)
        self.assertEqual(len(rejected), 6)

        baseline_raw = os.environ.get("OPENTSP_PROFILE_MATRIX_BASELINE", "").strip()
        if not baseline_raw:
            self.fail("missing profile matrix baseline JSON: set OPENTSP_PROFILE_MATRIX_BASELINE")
        baseline_path = Path(baseline_raw)
        if not baseline_path.is_file():
            self.fail(f"missing profile matrix baseline JSON at {baseline_path} (set OPENTSP_PROFILE_MATRIX_BASELINE)")
        baseline = json.loads(baseline_path.read_text())
        self.assertEqual({e["profile"] for e in baseline["supported"]}, {p for p, _ in supported})
        self.assertEqual({e["profile"] for e in baseline["rejected"]}, {p for p, _ in rejected})
        for entry in baseline["supported"]:
            m = discovered[entry["profile"]]
            self.assertEqual(entry["vlanes"], int(m.vlanes))
            self.assertEqual(entry["planes_per_hemisphere"], int(m.planes_per_hemisphere))
            self.assertEqual(entry["slices_per_hemisphere"], int(m.slices_per_hemisphere))
            self.assertEqual(entry["fp8_rate"], int(m.raw["mxm"].get("fp8_rate", 1)))
            self.assertEqual(entry["mxm_rows"], int(m.raw["mxm"]["rows"]))

        # All 6 rejected profiles must report BOTH exact profile and violated floor field in tspc-opt and tspc-sched.
        for prof, _ in rejected:
            expected_reason = dex.EXPECTED_FLOOR_REASONS[prof]
            m = discovered[prof]
            g = dist_base.diamond_onnx(int(m.vlanes))
            root = d.invoke(ARGS.driver, ["--format=onnx"], g.SerializeToString(deterministic=True))
            p_opt = subprocess.run(
                [ARGS.opt, f"--tspc-machine={prof}", "--tsp-semantics", "--tsp-structure",
                 "--tsp-distribute=mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0",
                 "--tsp-tile"],
                input=root, capture_output=True,
            )
            err = p_opt.stderr.decode("utf-8", errors="replace")
            self.assertGreater(p_opt.returncode, 0, f"{prof}: {err}")
            self.assertIn(prof, err, f"{prof} missing from tspc-opt floor error: {err}")
            self.assertIn(expected_reason, err, f"{expected_reason} missing from tspc-opt floor error: {err}")

            with tempfile.TemporaryDirectory(prefix="tspc-floor-") as td:
                p_sc = subprocess.run(
                    [ARGS.sched, "-", f"--machine={prof}", "-o", str(Path(td) / "unused.ots"),
                     "--ots-asm", os.environ["OTS_ASM"], "--manifest", str(Path(td) / "unused.json")],
                    input=b"", capture_output=True,
                )
            sc_err = p_sc.stderr.decode("utf-8", errors="replace")
            self.assertGreater(p_sc.returncode, 0)
            self.assertIn(prof, sc_err)
            self.assertIn(expected_reason, sc_err)

        # F16 + FP8 dense + fp8_pair_witness via profile_matrix_check on mini, ref, test/fp8_rate2.
        class _PMArgs:
            tspc_opt = str(ARGS.opt)
            tspc_sched = str(ARGS.sched)
            asm = os.environ["OTS_ASM"]

        with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as pm_work:
            for prof in ("mini", "ref", "test/fp8_rate2"):
                m = discovered[prof]
                info = {
                    "profile": prof,
                    "vlanes": int(m.vlanes),
                    "planes_per_hemisphere": int(m.planes_per_hemisphere),
                    "slices_per_hemisphere": int(m.slices_per_hemisphere),
                    "fp8_rate": int(m.raw["mxm"].get("fp8_rate", 1)),
                    "mxm_rows": int(m.raw["mxm"]["rows"]),
                }
                pm_res = profile_matrix_check._test_supported_profile(info, _PMArgs(), pm_work)
                self.assertIn("f16", pm_res)
                self.assertIn("fp8", pm_res)

        # 2 held-out unseen valid custom machine JSONs (mandatory + selected) & 2 boundary-invalid JSONs.
        mini_raw = json.loads((Path(machine.MACHINES) / "mini.json").read_text())
        with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as td:
            td = Path(td)
            for idx, (vname, mutate) in enumerate((
                ("heldout_s24_fp8r2", lambda o: (o.update({"profile": "heldout_s24_fp8r2", "asm_name": "mini", "slices_per_hemisphere": 24}), o["mxm"].update({"fp8_rate": 2}))),
                ("heldout_s32_lat", lambda o: o.update({"profile": "heldout_s32_lat", "asm_name": "mini", "slices_per_hemisphere": 32, "fetch_latency": int(o["fetch_latency"]) + 2})),
            )):
                obj = deepcopy(mini_raw)
                mutate(obj)
                p = td / f"{vname}.json"
                p.write_text(json.dumps(obj))
                lanes = int(obj["vlanes"])
                g = dist_base.diamond_onnx(lanes)
                raw = g.SerializeToString(deterministic=True)
                rng_v = np.random.default_rng(400 + idx)
                fd = {"a": rng_v.integers(-5, 6, (1, lanes)).astype(np.float32),
                      "b": rng_v.integers(-5, 6, (1, lanes)).astype(np.float32)}
                rf = {"z": ReferenceEvaluator(g).run(None, fd)[0]}
                for mode in ("mandatory", "selected"):
                    _, _, man = dex.compile_dist(
                        ARGS, str(p), mode, raw,
                        dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0 binding=2,0,3,1",
                    )
                    _, vecs = dist_base.encode_abi_vectors(man, fd, rf, lanes)
                    cyc, obs, _ = dex.reconcile_manifest_and_iss(
                        str(p), man, [rf], [vecs],
                        check_all_chips_compute=True, expected_hops=20,
                        check_host_io=True, bit_exact=True,
                    )
                    self.assertGreater(cyc, 0)
                    self.assertEqual(obs, [0, 1, 2, 3])

            for iname, reason, mutate in (
                ("heldout_bad_s15", "slices_per_hemisphere >= 16, got 15",
                 lambda o: o.update({"profile": "heldout_bad_s15", "asm_name": "mini", "slices_per_hemisphere": 15})),
                ("heldout_bad_p1", "mxm.planes_per_hemisphere >= 2, got 1",
                 lambda o: (o.update({"profile": "heldout_bad_p1", "asm_name": "mini"}), o["mxm"].update({"planes_per_hemisphere": 1}))),
            ):
                obj = deepcopy(mini_raw)
                mutate(obj)
                p = td / f"{iname}.json"
                p.write_text(json.dumps(obj))
                dex._assert_profile_floor_rejected(ARGS, str(p), iname, reason)

    def test_02_strict_link_binding_and_24_diamond_reconciliation(self):
        """Strict (chip, cycle, port) ISS reconciliation, all 24 permutations (mini+ref x mandatory+selected), and A->B->A reuse."""
        from tspc._links import audit_diamond_binding, reconcile_iss_receives

        perms = list(itertools.permutations(range(4)))
        self.assertEqual(len(perms), 24)

        # Compile & verify all 24 bindings on mini and ref in both modes, seeds 53 and 97, Observed host I/O, bit-exact.
        res_24 = dex.check_24_diamond_bindings_and_repeated_groups(ARGS)
        for key in ("mini/mandatory", "mini/selected", "ref/mandatory", "ref/selected"):
            self.assertEqual(res_24["combos"][key]["bindings_tested"], 24)
            self.assertEqual(res_24["combos"][key]["invocations"], 144)
        self.assertEqual(len(res_24["aba_group_reuse"]), 2)

        # Adverse mutations on reconcile_iss_receives and audit_diamond_binding.
        lanes = d.PROFILES["mini"]
        m_mini = machine.load("mini")
        g = dist_base.diamond_onnx(lanes)
        _, _, man = dex.compile_dist(
            ARGS, "mini", "selected", g.SerializeToString(deterministic=True),
            dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0 binding=2,0,3,1",
        )
        audit_diamond_binding(man, owners=(2, 0, 3, 1, 2), limits=m_mini.c2c)
        with self.assertRaises((CompilationError, AssertionError, ValueError)):
            audit_diamond_binding(man, owners=(0, 2, 3, 1, 0), limits=m_mini.c2c)

        exp_rx, _ = verify_links([ch["assembly"] for ch in man["chip"]], man["topology"], m_mini.c2c, man.get("link_dispatch"))
        by_chip = {c: [] for c in range(4)}
        for c, cyc, port in exp_rx:
            by_chip[c].append((cyc, port))
        reconcile_iss_receives(exp_rx, by_chip)

        shifted = deepcopy(by_chip)
        fc = next(c for c, evs in shifted.items() if evs)
        shifted[fc][0] = (shifted[fc][0][0] + 1, shifted[fc][0][1])
        with self.assertRaises((CompilationError, AssertionError, ValueError)):
            reconcile_iss_receives(exp_rx, shifted)

        wrong_port = deepcopy(by_chip)
        wrong_port[fc][0] = (wrong_port[fc][0][0], wrong_port[fc][0][1] ^ 1)
        with self.assertRaises((CompilationError, AssertionError, ValueError)):
            reconcile_iss_receives(exp_rx, wrong_port)

    def test_03_real_cross_rack_c2c_execution_on_tsp_iss(self):
        """296-chip Dragonfly cross-rack C2C execution (1-hop mini & ref, 2-hop relay mini) via tsp-iss --topology."""
        from tspc._links import verify_cross_rack_manifest

        res_xr = dex.check_296_cross_rack_c2c(ARGS)
        self.assertEqual(res_xr["direct_mini"]["racks_used"], [0, 1])
        self.assertGreaterEqual(res_xr["direct_mini"]["rack_crossings"], 1)
        self.assertEqual(res_xr["direct_ref"]["racks_used"], [0, 1])
        self.assertEqual(res_xr["relay_mini"]["relay_chips"], [1])
        self.assertEqual(res_xr["relay_mini"]["routes"][0]["path"], [0, 1, 257])

        # Adverse: intra-rack manifest claiming fabricated rack_crossings=1 must reject.
        g = dist_base.diamond_onnx(16)
        _, _, man = dex.compile_dist(
            ARGS, "mini", "selected", g.SerializeToString(deterministic=True),
            dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0",
        )
        man["rack_crossings"] = 1
        man["racks_used"] = [0, 1]
        with self.assertRaises((CompilationError, AssertionError, ValueError)):
            verify_cross_rack_manifest(man, {"chips": 4, "links": []})

    def test_link_payload_bytes_are_compared_on_every_hop(self):
        """The bytes that leave a chip are the bytes that enter the next. One changed byte on a real trace is caught."""
        from unittest import mock

        from tspc import _links

        for profile in ("mini", "ref"):
            lanes = d.PROFILES[profile]
            g = dist_base.diamond_onnx(lanes)
            _, _, man = dex.compile_dist(
                ARGS, profile, "selected", g.SerializeToString(deterministic=True),
                dist_opts="mode=explicit ranks=0,1,2,3 inputs=0,1 placement=0,1,2,3,0,0 outputs=0",
            )
            rng = np.random.default_rng(24)
            feeds = {k: rng.integers(-7, 8, (1, lanes)).astype(np.float32) for k in ("a", "b")}
            refs = {"z": ReferenceEvaluator(g).run(None, feeds)[0]}
            _, vecs = dist_base.encode_abi_vectors(man, feeds, refs, lanes)
            seen = []
            check = _links.reconcile_link_payloads
            with mock.patch.object(_links, "reconcile_link_payloads", lambda *a: seen.append(a) or check(*a)):
                dex.reconcile_manifest_and_iss(profile, man, [refs], [vecs], timing_specs=[{}], bit_exact=True)
            (dispatch, topology, streams, target), = seen
            records = check(dispatch, topology, streams, target)
            self.assertEqual(len(records), 20)
            self.assertGreater(len({r[-1] for r in records}), 1)

            rx_gap = target.raw["layout"]["c2c_rx_gap"]
            for chip in range(4):
                events = list(streams[chip])
                at = next(i for i, e in enumerate(events) if e[3] == rx_gap)
                cycle, row, stream, gap, data = events[at]
                changed = bytes([data[0] ^ 1]) + bytes(data[1:])
                for name, forged in (
                    ("one received bit", events[:at] + [(cycle, row, stream, gap, changed)] + events[at + 1:]),
                    ("no received vector", events[:at] + events[at + 1:]),
                ):
                    with self.subTest(profile=profile, chip=chip, forged=name), self.assertRaises(CompilationError):
                        check(dispatch, topology, [forged if c == chip else s for c, s in enumerate(streams)], target)

    def test_04_production_evidence_validator_and_real_289_chip_synth36L_fp8(self):
        """Production tspc.evidence.validate_complete_evidence + real 289-chip synth36L_fp8 dense decoder on ref."""
        from tspc.evidence import validate_complete_evidence

        base = dex._valid_289_evidence_report()
        expected = dex._valid_289_expectation()
        validate_complete_evidence(base, required_chips=289, expected=expected)

        for field, val in (
            ("state_comparisons", 1),
            ("rack_crossings", 1),
            ("hardware_rack_crossings", 1),
            ("loaded_stages", 36),
            ("stage_executions", 72),
            ("distinct_stage_weights", False),
            ("full_deployment_execution", False),
        ):
            with self.subTest(field=field, val=val), self.assertRaises(ValueError):
                bad = deepcopy(base)
                bad[field] = val
                validate_complete_evidence(bad, required_chips=289, expected=expected)

        for name, mut_fn in (
            ("missing_instance_records", lambda b: b.pop("instance_records")),
            ("omitted_instance_record", lambda b: b.__setitem__("instance_records", b["instance_records"][:-1])),
            ("duplicate_step_stage", lambda b: b["instance_records"].__setitem__(-1, deepcopy(b["instance_records"][0]))),
            ("wrong_phys_chip_union", lambda b: b["instance_records"][36].__setitem__("phys_chips", [0])),
            ("reference_input_source", lambda b: b["instance_records"][1].__setitem__("input_source", "reference")),
            ("broken_predecessor_sha", lambda b: b["instance_records"][1].__setitem__("predecessor_output_sha256", "a" * 64)),
            ("missing_boundary_transport", lambda b: b.pop("boundary_transport")),
        ):
            with self.subTest(case=name), self.assertRaises(ValueError):
                bad = deepcopy(base)
                mut_fn(bad)
                validate_complete_evidence(bad, required_chips=289, expected=expected)

        # Real 289-chip synth36L_fp8 on ref (36x8 + 1 = 289 chips, steps=2).
        res_289 = dex.check_289_chip_relocated(ARGS)
        self.assertEqual(res_289["profile"], "ref")
        self.assertEqual(res_289["chips"], 289)
        self.assertEqual(res_289["state_comparisons"], 2304)
        self.assertEqual(res_289["instance_records"], 74)
        self.assertEqual(res_289["boundary_transport"], "host_mediated")
        self.assertEqual(res_289["hardware_rack_crossings"], 0)

    def test_05_tiny_exhaustive_placement_oracle_and_known_witness(self):
        """Exhaustive 2/3-chip placement oracle parity + real SchedulePass recovery onto connected chips (topo_island)."""
        def eval_oracle_candidate(ops, num_ranks, assign, sram_bytes, hard_pins, conflicts, rx_depth):
            for op_id, rk in hard_pins:
                if assign[op_id] != rk:
                    return False
            for a, b in conflicts:
                if assign[a] == assign[b]:
                    return False
            n = len(ops)
            chip_weights = [0] * num_ranks
            for i, op in enumerate(ops):
                chip_weights[assign[i]] += op["weight_bytes"]
            last_consumer = [-1] * n
            for i, op in enumerate(ops):
                for p in op["operands"]:
                    if 0 <= p < i:
                        last_consumer[p] = max(last_consumer[p], i)
            live_on_chip = [set() for _ in range(num_ranks)]
            edge_burst = {}
            for i, op in enumerate(ops):
                c = assign[i]
                for p in op["operands"]:
                    if p not in live_on_chip[c]:
                        live_on_chip[c].add(p)
                        src = assign[p]
                        if src != c:
                            edge_burst[(src, c)] = edge_burst.get((src, c), 0) + 1
                live_on_chip[c].add(i)
                cur = chip_weights[c] + sum(ops[v]["result_bytes"] for v in live_on_chip[c])
                if sram_bytes > 0 and cur > sram_bytes:
                    return False
                for r in range(num_ranks):
                    live_on_chip[r] = {v for v in live_on_chip[r] if not (0 <= last_consumer[v] <= i)}
            if rx_depth > 0 and any(cnt > rx_depth for cnt in edge_burst.values()):
                return False
            return True

        def brute_oracle(ops, num_ranks, sram_bytes, hard_pins, conflicts, rx_depth):
            for assign in itertools.product(range(num_ranks), repeat=len(ops)):
                if eval_oracle_candidate(ops, num_ranks, assign, sram_bytes, hard_pins, conflicts, rx_depth):
                    return True, list(assign)
            return False, None

        # 1a. 192 two-chip exhaustive cases (including nonzero result_bytes + rx_depth) + 3-chip constrained cases.
        for sram in (8, 10, 12, 16):
            for weights in ((4, 4, 4, 4), (6, 4, 4, 6), (8, 2, 2, 8), (6, 6, 4, 2)):
                for conflicts in ([], [(0, 1)], [(0, 1), (2, 3)], [(0, 2), (1, 3)]):
                    for pins in ([], [(0, 0)], [(0, 0), (3, 1)]):
                        ops = [
                            {"id": 0, "operands": [], "result_bytes": 0, "weight_bytes": weights[0], "pinned_rank": -1},
                            {"id": 1, "operands": [0], "result_bytes": 0, "weight_bytes": weights[1], "pinned_rank": -1},
                            {"id": 2, "operands": [0], "result_bytes": 0, "weight_bytes": weights[2], "pinned_rank": -1},
                            {"id": 3, "operands": [1, 2], "result_bytes": 0, "weight_bytes": weights[3], "pinned_rank": -1},
                        ]
                        exp_ok, _ = brute_oracle(ops, 2, sram, pins, conflicts, 4)
                        q = {
                            "mode": "solve_feedback", "ops": ops, "num_ranks": 2,
                            "initial_placement": [0, 0, 0, 0], "chip_sram_bytes": sram,
                            "rx_depth": 4, "hard_pins": pins, "same_chip_conflicts": conflicts,
                            "mandatory_only": False, "search_budget": 0,
                        }
                        p = subprocess.run([ARGS.dist_check], input=json.dumps(q), text=True, capture_output=True, check=True)
                        res = json.loads(p.stdout)
                        self.assertEqual(res["verdict"] == "Feasible", exp_ok, (sram, weights, conflicts, pins, res))
                        if exp_ok:
                            self.assertTrue(eval_oracle_candidate(ops, 2, res["placement"], sram, pins, conflicts, 4))

        # 3-chip cases with result_bytes > 0 and rx_depth=1.
        for sram, rx_d, pins in ((10, 1, []), (10, 1, [(0, 0), (3, 2)]), (6, 2, [(0, 0)])):
            ops3 = [
                {"id": 0, "operands": [], "result_bytes": 2, "weight_bytes": 4, "pinned_rank": -1},
                {"id": 1, "operands": [0], "result_bytes": 2, "weight_bytes": 4, "pinned_rank": -1},
                {"id": 2, "operands": [0], "result_bytes": 2, "weight_bytes": 4, "pinned_rank": -1},
                {"id": 3, "operands": [1, 2], "result_bytes": 2, "weight_bytes": 2, "pinned_rank": -1},
            ]
            exp_ok, _ = brute_oracle(ops3, 3, sram, pins, [(1, 2)], rx_d)
            q3 = {
                "mode": "solve_feedback", "ops": ops3, "num_ranks": 3,
                "initial_placement": [0, 0, 0, 0], "chip_sram_bytes": sram,
                "rx_depth": rx_d, "hard_pins": pins, "same_chip_conflicts": [(1, 2)],
                "mandatory_only": False, "search_budget": 0,
            }
            p3 = subprocess.run([ARGS.dist_check], input=json.dumps(q3), text=True, capture_output=True, check=True)
            res3 = json.loads(p3.stdout)
            self.assertEqual(res3["verdict"] == "Feasible", exp_ok, (sram, rx_d, pins, res3))
            if exp_ok:
                self.assertTrue(eval_oracle_candidate(ops3, 3, res3["placement"], sram, pins, [(1, 2)], rx_d))

        # 1b. Real tight-SRAM 2-chip known witness vs provably impossible bound.
        lanes = d.PROFILES["mini"]
        g_tiny = h.make_model(
            h.make_graph(
                [
                    h.make_node("Add", ["a", "b"], ["o0"]),
                    h.make_node("Mul", ["o0", "a"], ["o1"]),
                    h.make_node("Sub", ["o0", "b"], ["o2"]),
                    h.make_node("Add", ["o1", "a"], ["o3"]),
                    h.make_node("Sub", ["o2", "b"], ["o4"]),
                    h.make_node("Add", ["o3", "o4"], ["z"]),
                ],
                "tiny6",
                [dist_base.tensor("a", [1, lanes], T.FLOAT), dist_base.tensor("b", [1, lanes], T.FLOAT)],
                [dist_base.tensor("z", [1, lanes], T.FLOAT)],
            ),
            opset_imports=[h.make_opsetid("", 18)],
        )
        root_tiny = d.invoke(ARGS.driver, ["--format=onnx"], g_tiny.SerializeToString(deterministic=True))
        d.invoke(
            ARGS.opt,
            ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-merge",
             "--tsp-distribute=mode=automatic auto-ranks=2", "--tsp-tile",
             "--tsp-schedule=sram-words=5", "--emit-bytecode"],
            root_tiny,
        )
        p_imp = subprocess.run(
            [ARGS.opt, "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-merge",
             "--tsp-distribute=mode=automatic auto-ranks=2", "--tsp-tile",
             "--tsp-schedule=sram-words=2"],
            input=root_tiny, capture_output=True,
        )
        self.assertGreater(p_imp.returncode, 0)
        self.assertIn("PhysicalImpossibility", p_imp.stderr.decode("utf-8", errors="replace"))

        # 2. Disconnected-island 3-chip topology where chip 2 is isolated (only 0 <-> 1 exists).
        # Initial auto distribution places ops across 0, 1, 2; SchedulePass MUST recover onto connected chips {0, 1}!
        g_dia = dist_base.diamond_onnx(lanes)
        raw_dia = g_dia.SerializeToString(deterministic=True)
        with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as td:
            tp = Path(td) / "topo_island.json"
            tp.write_text(json.dumps({"chips": 3, "links": [{"a": [0, 0], "b": [1, 1]}]}))
            bc, _, man = dex.compile_dist(
                ARGS, "mini", "selected", raw_dia,
                dist_opts="mode=automatic auto-ranks=3",
                topology_path=tp,
            )
            self.assertEqual(man["chips"], 3)
            self.assertNotIn(2, man["active_compute_chips"], f"isolated chip 2 cannot be active compute: {man}")
            rng_i = np.random.default_rng(505)
            fd = {"a": rng_i.integers(-4, 5, (1, lanes)).astype(np.float32),
                  "b": rng_i.integers(-4, 5, (1, lanes)).astype(np.float32)}
            rf = {"z": ReferenceEvaluator(g_dia).run(None, fd)[0]}
            _, vecs = dist_base.encode_abi_vectors(man, fd, rf, lanes)
            cyc, obs, _ = dex.reconcile_manifest_and_iss(
                "mini", man, [rf], [vecs],
                check_all_chips_compute=False, check_host_io=True, bit_exact=True,
            )
            self.assertGreater(cyc, 0)
            self.assertTrue(set(obs) <= {0, 1}, obs)


if __name__ == "__main__":
    unittest.main(argv=UNITTEST_ARGV)
