"""Cross-check native C++ joint feasibility and causal strategy solver against independent oracle."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "feasibility"))
import oracle  # independent oracle only (no planner imports)


def call_checker(checker, payload):
    proc = subprocess.run(
        [str(checker)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"tspc-feasibility-check failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[:400]}"
        )
    return json.loads(proc.stdout.decode())


def check_exhaustive(checker):
    frozen = oracle.inventory()
    inv_digest = sha256(json.dumps(frozen).encode()).hexdigest()
    assert inv_digest == "8cad7e3e61ce0961b6ff6c93c3d8220ec8db2e06ca4c259012ef1c7f09795fac", inv_digest
    assert len(frozen) == 1616

    cases_payload = [
        {
            "deps": [list(p) for p in d],
            "slots": s,
            "masks": list(m),
            "allow_replay": True,
            "use_mandatory": True,
        }
        for d, s, m, _ in frozen
    ]
    start = time.monotonic()
    resp = call_checker(checker, {"mode": "slot_batch", "cases": cases_payload})
    elapsed = time.monotonic() - start
    results = resp["results"]
    assert len(results) == 1616

    counts = Counter()
    for (d, s, m, expected), res in zip(frozen, results, strict=True):
        verdict = res["verdict"]
        if expected:
            assert verdict == "Feasible", (d, s, m, res)
            steps = [(st["op"], st["node"], st["slot"]) for st in res["steps"]]
            oracle.verify(d, s, m, steps)
            counts["feasible"] += 1
            if res.get("used_replay"):
                counts["replay_witnesses"] += 1
        else:
            assert verdict == "PhysicalImpossibility", (d, s, m, res)
            cert = res.get("certificate") or {}
            assert cert.get("kind") in ("exhaustive_state_space", "empty_placement_domain"), cert
            if cert["kind"] == "exhaustive_state_space":
                assert cert.get("explored_states", 0) >= 1, cert
            counts["infeasible"] += 1

    assert counts["feasible"] == 632 and counts["infeasible"] == 984, counts

    no_replay_payload = [dict(c, allow_replay=False) for c in cases_payload]
    nr_results = call_checker(checker, {"mode": "slot_batch", "cases": no_replay_payload})["results"]
    replay_required = sum(
        1 for (_, _, _, expected), res in zip(frozen, nr_results, strict=True)
        if expected and res["verdict"] == "PhysicalImpossibility"
    )
    assert replay_required == 20, f"expected 20 replay_required cases, got {replay_required}"
    return dict(counts, replay_required=replay_required, inventory=inv_digest, seconds=round(elapsed, 3))


def check_scale(checker):
    rows = []
    for n in (256, 4096, 65536):
        deps = [[]] + [[i - 1] for i in range(1, n)]
        masks = [3] * n
        start = time.monotonic()
        res = call_checker(
            checker,
            {
                "mode": "slot",
                "deps": deps,
                "slots": 2,
                "masks": masks,
                "allow_replay": True,
                "use_mandatory": True,
            },
        )
        elapsed = time.monotonic() - start
        assert res["verdict"] == "Feasible", (n, res)
        steps = [(st["op"], st["node"], st["slot"]) for st in res["steps"]]
        assert len(steps) == 2 * n - 1, (n, len(steps))
        oracle.verify(tuple(tuple(x) for x in deps), 2, tuple(masks), steps)
        assert elapsed < 5.0, (n, elapsed)
        rows.append({"vertices": n, "steps": len(steps), "seconds": round(elapsed, 4)})
    return rows


def check_adverse_reorder(checker):
    # Adverse declaration order fails in 3 scratch slots (naive serial 0,1,2,3 needs 4 slots),
    # whereas reordering finishes branch (1,2)->4 before (0)->3->5 to stay within 3 slots.
    deps = [[], [], [], [0], [1, 2], [3, 4]]
    masks = [7] * 6
    res = call_checker(
        checker,
        {
            "mode": "slot",
            "deps": deps,
            "slots": 3,
            "masks": masks,
            "allow_replay": False,
            "use_mandatory": True,
        },
    )
    assert res["verdict"] == "Feasible", res
    steps = [(st["op"], st["node"], st["slot"]) for st in res["steps"]]
    oracle.verify(tuple(tuple(x) for x in deps), 3, tuple(masks), steps)

    # Naive source order (0, 1, 2, 3) overflows 3 slots.
    bad_steps = [
        {"op": "emit", "node": 0, "slot": 0},
        {"op": "emit", "node": 1, "slot": 1},
        {"op": "emit", "node": 2, "slot": 2},
        {"op": "emit", "node": 3, "slot": 0},
    ]
    rej = call_checker(
        checker,
        {"mode": "verify_slot", "deps": deps, "slots": 3, "masks": masks, "steps": bad_steps},
    )
    assert not rej["valid"], rej
    return {"adverse_steps": len(steps), "naive_rejected": rej["error"]}


def check_mandatory_and_controls(checker):
    diamond = [[], [0], [0, 1], [0, 2], [1, 3]]
    masks3 = [7] * 5

    # Reject 1: optional stalls under optional_budget=1; without mandatory it must return
    # PlanningUnresolved (not PhysicalImpossibility), and with mandatory it must recover!
    opt_only = call_checker(
        checker,
        {
            "mode": "slot",
            "deps": diamond,
            "slots": 3,
            "masks": masks3,
            "allow_replay": True,
            "use_mandatory": False,
            "optional_budget": 1,
        },
    )
    assert opt_only["verdict"] == "PlanningUnresolved", opt_only
    assert opt_only.get("optional_stalled") is True, opt_only

    rescued = call_checker(
        checker,
        {
            "mode": "slot",
            "deps": diamond,
            "slots": 3,
            "masks": masks3,
            "allow_replay": True,
            "use_mandatory": True,
            "optional_budget": 1,
        },
    )
    assert rescued["verdict"] == "Feasible", rescued
    assert rescued.get("optional_stalled") is True and rescued.get("used_mandatory") is True, rescued
    assert rescued.get("used_replay") is True, rescued
    oracle.verify(
        tuple(tuple(x) for x in diamond),
        3,
        tuple(masks3),
        [(st["op"], st["node"], st["slot"]) for st in rescued["steps"]],
    )

    # Reject 2: effectful operation cannot be replayed or reordered.
    eff_3 = call_checker(
        checker,
        {
            "mode": "slot",
            "deps": diamond,
            "slots": 3,
            "masks": masks3,
            "effectful": [False, True, False, False, False],
            "allow_replay": True,
            "use_mandatory": True,
        },
    )
    assert eff_3["verdict"] == "PhysicalImpossibility", eff_3

    eff_4 = call_checker(
        checker,
        {
            "mode": "slot",
            "deps": diamond,
            "slots": 4,
            "masks": [15] * 5,
            "effectful": [False, True, False, False, False],
            "allow_replay": True,
            "use_mandatory": True,
        },
    )
    assert eff_4["verdict"] == "Feasible", eff_4
    assert sum(1 for st in eff_4["steps"] if st["op"] == "emit" and st["node"] == 1) == 1, eff_4

    replay_eff = call_checker(
        checker,
        {
            "mode": "verify_slot",
            "deps": diamond,
            "slots": 4,
            "masks": [15] * 5,
            "effectful": [False, True, False, False, False],
            "steps": [
                {"op": "emit", "node": 0, "slot": 0},
                {"op": "emit", "node": 1, "slot": 1},
                {"op": "drop", "node": 1, "slot": 1},
                {"op": "emit", "node": 1, "slot": 1},
            ],
        },
    )
    assert not replay_eff["valid"] and "replay effectful" in replay_eff["error"], replay_eff

    reorder_eff = call_checker(
        checker,
        {
            "mode": "verify_slot",
            "deps": [[], [], [0, 1]],
            "slots": 3,
            "masks": [7, 7, 7],
            "effectful": [True, True, False],
            "steps": [
                {"op": "emit", "node": 1, "slot": 1},
                {"op": "emit", "node": 0, "slot": 0},
                {"op": "emit", "node": 2, "slot": 2},
            ],
        },
    )
    assert not reorder_eff["valid"] and "reorder effectful" in reorder_eff["error"], reorder_eff

    # Reject 3: causal offline layout & future input rejection.
    causal_ok = call_checker(
        checker,
        {
            "mode": "causal",
            "reveal_step": 1,
            "branches": [
                {
                    "name": "A",
                    "offline_masks": [1, 2],
                    "actions": [{"step": 0, "required_inputs": [0]}, {"step": 1, "required_inputs": [1]}],
                    "input_available_step": [0, 1],
                },
                {
                    "name": "B",
                    "offline_masks": [2, 3],
                    "actions": [{"step": 0, "required_inputs": [0]}, {"step": 1, "required_inputs": [1]}],
                    "input_available_step": [0, 1],
                },
            ],
        },
    )
    assert causal_ok["verdict"] == "Feasible" and causal_ok["common_offline_layout"] == 2, causal_ok

    causal_imp = call_checker(
        checker,
        {
            "mode": "causal",
            "reveal_step": 1,
            "branches": [
                {"name": "A", "offline_masks": [1], "actions": [], "input_available_step": []},
                {"name": "B", "offline_masks": [2], "actions": [], "input_available_step": []},
            ],
        },
    )
    assert causal_imp["verdict"] == "PhysicalImpossibility", causal_imp
    assert causal_imp["certificate"]["kind"] == "no_common_causal_offline_layout", causal_imp

    bad_noncausal = call_checker(
        checker,
        {
            "mode": "verify_causal",
            "reveal_step": 1,
            "branches": [
                {"name": "A", "offline_masks": [1], "actions": [], "input_available_step": []},
                {"name": "B", "offline_masks": [2], "actions": [], "input_available_step": []},
            ],
            "chosen_offline_layouts": [1, 2],
        },
    )
    assert not bad_noncausal["valid"] and "non-causal offline layout" in bad_noncausal["error"], bad_noncausal

    bad_future = call_checker(
        checker,
        {
            "mode": "verify_causal",
            "reveal_step": 1,
            "branches": [
                {
                    "name": "A",
                    "offline_masks": [2],
                    "actions": [{"step": 0, "required_inputs": [0]}],
                    "input_available_step": [1],
                }
            ],
            "chosen_offline_layouts": [2],
        },
    )
    assert not bad_future["valid"] and "future input" in bad_future["error"], bad_future

    # Reject 5: hard budget exhaustion returns PlanningUnresolved (never PhysicalImpossibility).
    budget_out = call_checker(
        checker,
        {
            "mode": "slot",
            "deps": diamond,
            "slots": 2,
            "masks": [3] * 5,
            "allow_replay": True,
            "use_mandatory": True,
            "hard_budget": 2,
        },
    )
    assert budget_out["verdict"] == "PlanningUnresolved", budget_out
    assert budget_out.get("budget_exhausted") is True, budget_out

    forged_cert = call_checker(
        checker,
        {
            "mode": "validate_certificate",
            "budget_exhausted": True,
            "certificate": {"kind": "exhaustive_state_space", "required_bytes": 100, "available_bytes": 200, "explored_states": 5},
        },
    )
    assert not forged_cert["valid"], forged_cert
    return {"mandatory_rescued": True, "controls_verified": 5}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checker", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "exhaustive": check_exhaustive(args.checker),
        "scale": check_scale(args.checker),
        "adverse_reorder": check_adverse_reorder(args.checker),
        "controls": check_mandatory_and_controls(args.checker),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True))
