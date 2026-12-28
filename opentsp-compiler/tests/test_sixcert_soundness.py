"""Soundness regression tests for native Feasibility.cpp slot solver (sixcert21)."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "feasibility"))
import oracle  # independent oracle only

CHECKER = os.environ["TSPC_FEASIBILITY_CHECK"]


def _call(payload):
    proc = subprocess.run(
        [CHECKER],
        input=json.dumps(payload).encode(),
        capture_output=True,
        check=False,
        timeout=15,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"tspc-feasibility-check failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[:400]}"
        )
    return json.loads(proc.stdout.decode())


def _counterexample_32(n=32):
    """Feasible n-node, 4-slot DAG that falsely triggered the removed 2e4c36e9 arity-support shortcut."""
    deps = [[], [], [0, 1], [0, 1], [0, 2, 3], [2, 3], [4, 5]] + [[i - 1] for i in range(7, n)]
    steps = [
        ("emit", 0, 0), ("emit", 1, 1), ("emit", 2, 2), ("emit", 3, 3),
        ("drop", 1, 1), ("emit", 4, 1), ("drop", 0, 0), ("emit", 5, 0),
        ("drop", 2, 2), ("drop", 3, 3), ("emit", 6, 2), ("drop", 4, 1), ("drop", 5, 0),
    ]
    cur_slot, prev_node, prev_slot = 0, 6, 2
    for i in range(7, n):
        steps.append(("emit", i, cur_slot))
        steps.append(("drop", prev_node, prev_slot))
        prev_node, prev_slot = i, cur_slot
        cur_slot = 2 if cur_slot == 0 else 0
    return deps, [{"op": op, "node": node, "slot": s} for op, node, s in steps]


class TestSixcertSoundness(unittest.TestCase):
    def test_01_32node_counterexample_feasible_and_variants(self):
        for n in (31, 32, 33, 2048, 2049):
            deps, witness = _counterexample_32(n)
            for allow_replay in (False, True):
                q = {"deps": deps, "slots": 4, "outputs": [n - 1], "allow_replay": allow_replay}
                with self.subTest(n=n, allow_replay=allow_replay):
                    self.assertTrue(_call({"mode": "verify_slot", "steps": witness, **q})["valid"])
                    sol = _call({"mode": "slot", **q})
                    self.assertEqual(sol["verdict"], "Feasible", sol)
                    self.assertTrue(_call({"mode": "verify_slot", "steps": sol["steps"], **q})["valid"])

        # Duplicated operand variant of the 32-node graph.
        deps32, _ = _counterexample_32(32)
        deps_dup = [list(r) for r in deps32]
        deps_dup[4] = [0, 2, 2, 3]
        q_dup = {"deps": deps_dup, "slots": 4, "outputs": [31], "allow_replay": False}
        sol_dup = _call({"mode": "slot", **q_dup})
        self.assertEqual(sol_dup["verdict"], "Feasible", sol_dup)
        self.assertTrue(_call({"mode": "verify_slot", "steps": sol_dup["steps"], **q_dup})["valid"])

    def test_02_dead_pure_vertices_ignored_required_effects_refused(self):
        # Dead pure vertex with empty mask or overweight must NOT trigger false refusal.
        for name, q in (
            ("dead_mask", {"deps": [[], []], "slots": 1, "outputs": [0], "masks": [1, 0], "allow_replay": True}),
            ("dead_weight", {"deps": [[], []], "slots": 1, "outputs": [0], "weights": [1, 2], "allow_replay": True}),
            ("dead_mask_no_replay", {"deps": [[], []], "slots": 1, "outputs": [0], "masks": [1, 0], "allow_replay": False}),
        ):
            with self.subTest(case=name):
                self.assertTrue(_call({"mode": "verify_slot", "steps": [{"op": "emit", "node": 0, "slot": 0}], **q})["valid"])
                sol = _call({"mode": "slot", **q})
                self.assertEqual(sol["verdict"], "Feasible", sol)
                self.assertTrue(_call({"mode": "verify_slot", "steps": sol["steps"], **q})["valid"])

        # Required effectful vertex with empty mask or overweight MUST still refuse.
        for name, q in (
            ("eff_empty_mask", {"deps": [[], []], "slots": 1, "outputs": [0], "masks": [1, 0], "effectful": [False, True]}),
            ("eff_overweight", {"deps": [[], []], "slots": 1, "outputs": [0], "weights": [1, 2], "effectful": [False, True]}),
        ):
            with self.subTest(case=name):
                sol = _call({"mode": "slot", **q})
                self.assertEqual(sol["verdict"], "PhysicalImpossibility", sol)
                self.assertEqual(sol["certificate"]["kind"], "empty_placement_domain")

    def test_03_malformed_queries_never_claim_impossibility(self):
        for name, q in (
            ("neg_slots", {"deps": [[]], "slots": -1, "outputs": [0]}),
            ("oob_output", {"deps": [[]], "slots": 1, "outputs": [5]}),
            ("self_dep", {"deps": [[0]], "slots": 1, "outputs": [0]}),
            ("oob_dep", {"deps": [[3]], "slots": 1, "outputs": [0]}),
            ("nonpos_weight", {"deps": [[]], "slots": 1, "outputs": [0], "weights": [0]}),
            ("mask_mismatch", {"deps": [[]], "slots": 1, "outputs": [0], "masks": [1, 1]}),
            ("weight_mismatch", {"deps": [[]], "slots": 1, "outputs": [0], "weights": [1, 1]}),
        ):
            with self.subTest(case=name):
                sol = _call({"mode": "slot", **q})
                self.assertEqual(sol["verdict"], "PlanningUnresolved", (name, sol))

        # Overflow-safe output weight check (no UBSan signed overflow).
        q_ovf = {"deps": [[], []], "slots": (1 << 62), "outputs": [0, 1], "weights": [(1 << 62), (1 << 62)]}
        sol_ovf = _call({"mode": "slot", **q_ovf})
        self.assertEqual(sol_ovf["verdict"], "PhysicalImpossibility", sol_ovf)
        self.assertEqual(sol_ovf["certificate"]["kind"], "output_arity_exceeds_slots")

    def test_04_removed_shortcut_certificate_rejected(self):
        deps32, _ = _counterexample_32(32)
        q32 = {"deps": deps32, "slots": 4, "outputs": [31], "allow_replay": False}
        forged = {
            "kind": "disjoint_tree_pebble_exceeds_slots",
            "required_bytes": 5,
            "available_bytes": 4,
            "explored_states": 0,
            "detail": "non-overwriting black-pebbling lower bound at node 31 requires >= 5 simultaneous slots > 4",
        }
        res = _call({"mode": "validate_certificate", "budget_exhausted": False, "certificate": forged, "slot_query": q32})
        self.assertFalse(res["valid"], res)
        self.assertIn("unknown impossibility certificate kind", res["error"])

    def test_05_known_disjoint_tree_and_small_oracle_match(self):
        # Genuine disjoint binary tree T2: 7 nodes, requires 4 slots, infeasible at 3.
        t2 = [[], [], [0, 1], [], [], [3, 4], [2, 5]]
        for slots, expect in ((3, "PhysicalImpossibility"), (4, "Feasible")):
            sol = _call({"mode": "slot", "deps": t2, "slots": slots, "outputs": [6], "allow_replay": True})
            self.assertEqual(sol["verdict"], expect, (slots, sol))
            if expect == "Feasible":
                steps = [(s["op"], s["node"], s["slot"]) for s in sol["steps"]]
                oracle.verify(tuple(tuple(r) for r in t2), slots, tuple([(1 << slots) - 1] * len(t2)), steps)

        # Spot-check a disjoint DAG sample from the independent oracle inventory.
        inv = oracle.inventory()
        sample = inv[::40]
        payload = {
            "mode": "slot_batch",
            "cases": [
                {"deps": [list(r) for r in d], "slots": s, "masks": list(m), "allow_replay": True, "use_mandatory": True}
                for d, s, m, _ in sample
            ],
        }
        results = _call(payload)["results"]
        for (d, s, m, expected), res in zip(sample, results, strict=True):
            self.assertEqual(res["verdict"] == "Feasible", expected, (d, s, m, res))


if __name__ == "__main__":
    unittest.main()
