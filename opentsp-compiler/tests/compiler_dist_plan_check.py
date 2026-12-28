"""Native distributed planning, reconstruction, collective deadlock, and feedback checks."""
import argparse
import json
from pathlib import Path
import subprocess


def call_checker(checker, payload):
    proc = subprocess.run(
        [str(checker)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"tspc-dist-check failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[:400]}"
        )
    return json.loads(proc.stdout.decode())


def make_pp_tp_diamond_payload(mesh_axes, binding=None, include_revisit_aba=False):
    # Worked PP2xTP2 program:
    # H = ReLU(X . W), Y = H . U + X (two K-sharded partial producers combined before residual + X).
    # Optional A->B->A call schedule tests exclusive allocation reuse without cyclic stage collapse.
    total = 1
    for ax in mesh_axes:
        total *= ax["size"]
    ops = [
        {"id": 0, "kind": "matmul_shard_n", "operands": [0, 1], "results": [{"id": 3, "bytes": 24}], "pinned_rank": 0},
        {"id": 1, "kind": "matmul_shard_n", "operands": [0, 2], "results": [{"id": 4, "bytes": 24}], "pinned_rank": 1 % total},
        {"id": 2, "kind": "relu", "operands": [3], "results": [{"id": 5, "bytes": 24}], "pinned_rank": 0},
        {"id": 3, "kind": "relu", "operands": [4], "results": [{"id": 6, "bytes": 24}], "pinned_rank": 1 % total},
        {"id": 4, "kind": "matmul_shard_k", "operands": [5],
         "results": [{"id": 7, "bytes": 32, "sharding": {"kind": "partial", "combine": "add", "tree": "balanced", "remaining_axes": ["tp"]}}],
         "pinned_rank": 2 % total},
        {"id": 5, "kind": "matmul_shard_k", "operands": [6],
         "results": [{"id": 8, "bytes": 32, "sharding": {"kind": "partial", "combine": "add", "tree": "balanced", "remaining_axes": ["tp"]}}],
         "pinned_rank": 3 % total},
        {"id": 6, "kind": "all_reduce", "operands": [7, 8],
         "results": [{"id": 9, "bytes": 32, "sharding": {"kind": "replica", "equal": True}},
                     {"id": 10, "bytes": 32, "sharding": {"kind": "replica", "equal": True}}],
         "pinned_rank": 2 % total,
         "collective": {"op": "all_reduce", "communicator": 0, "sequence": 0,
                        "ranks": [2 % total, 3 % total] if total >= 4 else [0, 1 % total],
                        "kind": "add", "tree": "balanced", "algo": "auto"}},
        {"id": 7, "kind": "add", "operands": [9, 0], "results": [{"id": 11, "bytes": 32}],
         "pinned_rank": 0 if include_revisit_aba else (2 % total)},
    ]
    payload = {
        "mode": "plan_and_verify",
        "mesh": {"axes": mesh_axes},
        "inputs": [
            {"id": 0, "bytes": 32, "owner": 0, "replica": True},
            {"id": 1, "bytes": 24, "owner": 0},
            {"id": 2, "bytes": 24, "owner": 1 % total},
        ],
        "ops": ops,
        "outputs": [{"val_id": 11, "rank": 0 if include_revisit_aba else (2 % total)}],
        "hard_pins": [[op["id"], op["pinned_rank"]] for op in ops],
        "stages": next((ax["size"] for ax in mesh_axes if ax["name"] == "pp"), 1),
    }
    if binding is not None:
        payload["mesh"]["binding"] = binding
    if include_revisit_aba:
        payload["call_schedule"] = [
            {"call_id": 0, "region": "stage_a_pre", "alloc_id": 0, "state_gen": 0, "predecessor_calls": []},
            {"call_id": 1, "region": "stage_b_mid", "alloc_id": 1, "state_gen": 0, "predecessor_calls": [0]},
            {"call_id": 2, "region": "stage_a_post", "alloc_id": 0, "state_gen": 1, "predecessor_calls": [1]},
        ]
    return payload


def make_axis_aware_mesh_payload(mesh_axes, binding=None):
    total = 1
    names = [ax["name"] for ax in mesh_axes]
    for ax in mesh_axes:
        total *= ax["size"]
    ranks = list(range(total))
    inputs = [{"id": 0, "bytes": 64, "owner": 0, "replica": True}]
    ops = []
    next_val = 1
    op_id = 0
    for rk in ranks:
        ops.append({"id": op_id, "kind": "linear", "operands": [0],
                    "results": [{"id": next_val, "bytes": 64}], "pinned_rank": rk})
        op_id += 1
        next_val += 1
    stage_vals = list(range(1, 1 + total))
    if "tp" in names:
        part_vals = []
        for rk in ranks:
            ops.append({"id": op_id, "kind": "matmul_shard_k", "operands": [stage_vals[rk]],
                        "results": [{"id": next_val, "bytes": 64,
                                     "sharding": {"kind": "partial", "combine": "add", "tree": "balanced", "remaining_axes": ["tp"]}}],
                        "pinned_rank": rk})
            part_vals.append(next_val)
            op_id += 1
            next_val += 1
        red_out = next_val
        ops.append({"id": op_id, "kind": "all_reduce", "operands": part_vals,
                    "results": [{"id": red_out + i, "bytes": 64, "sharding": {"kind": "replica", "equal": True}}
                                for i in range(total)],
                    "pinned_rank": ranks[0],
                    "collective": {"op": "all_reduce", "communicator": 0, "sequence": 0,
                                   "ranks": ranks, "kind": "add", "tree": "balanced", "algo": "auto"}})
        op_id += 1
        next_val += total
        out_val = red_out
    elif "ep" in names:
        a2a_in = [stage_vals[s] for s in ranks for _ in ranks]
        a2a_out = next_val
        ops.append({"id": op_id, "kind": "all_to_all", "operands": a2a_in,
                    "results": [{"id": a2a_out + i, "bytes": 64} for i in range(total * total)],
                    "pinned_rank": ranks[0],
                    "collective": {"op": "all_to_all", "communicator": 0, "sequence": 0,
                                   "ranks": ranks, "algo": "auto"}})
        op_id += 1
        next_val += total * total
        out_val = a2a_out
    elif "cp" in names:
        ops.append({"id": op_id, "kind": "softmax_sharded", "operands": [stage_vals[-1]],
                    "results": [{"id": next_val, "bytes": 64,
                                 "sharding": {"kind": "complete", "ranks": ranks, "counts": [1] * total, "total": total}}],
                    "pinned_rank": ranks[-1], "softmax_axis": 0, "global_softmax_reduced": True})
        op_id += 1
        out_val = next_val
        next_val += 1
    else:
        ops.append({"id": op_id, "kind": "add", "operands": [stage_vals[0], stage_vals[-1]],
                    "results": [{"id": next_val, "bytes": 64}], "pinned_rank": ranks[-1]})
        op_id += 1
        out_val = next_val
        next_val += 1
    payload = {
        "mode": "plan_and_verify",
        "mesh": {"axes": mesh_axes},
        "inputs": inputs,
        "ops": ops,
        "outputs": [{"val_id": out_val, "rank": ranks[-1]}],
        "hard_pins": [[op["id"], op["pinned_rank"]] for op in ops],
        "stages": next((ax["size"] for ax in mesh_axes if ax["name"] == "pp"), 1),
    }
    if binding is not None:
        payload["mesh"]["binding"] = binding
    return payload


def check_mesh_combinations_and_ownership(checker):
    out = []
    # All 5 single axes, all 10 legal 2-axis pairs, and 3-axis mesh with every rank active.
    configs = [
        ("pp:4", [{"name": "pp", "size": 4}], [2, 0, 3, 1], 4),
        ("tp:4", [{"name": "tp", "size": 4}], [3, 1, 0, 2], 4),
        ("ep:4", [{"name": "ep", "size": 4}], [1, 3, 2, 0], 4),
        ("cp:2", [{"name": "cp", "size": 2}], [1, 0], 2),
        ("dp:2", [{"name": "dp", "size": 2}], [0, 1], 2),
        ("pp2_tp2", [{"name": "pp", "size": 2}, {"name": "tp", "size": 2}], [2, 0, 3, 1], 4),
        ("pp2_ep2", [{"name": "pp", "size": 2}, {"name": "ep", "size": 2}], [3, 2, 1, 0], 4),
        ("pp2_cp2", [{"name": "pp", "size": 2}, {"name": "cp", "size": 2}], [1, 3, 0, 2], 4),
        ("pp2_dp2", [{"name": "pp", "size": 2}, {"name": "dp", "size": 2}], [2, 3, 0, 1], 4),
        ("tp2_ep2", [{"name": "tp", "size": 2}, {"name": "ep", "size": 2}], [2, 3, 0, 1], 4),
        ("tp2_cp2", [{"name": "tp", "size": 2}, {"name": "cp", "size": 2}], [1, 0, 3, 2], 4),
        ("tp2_dp2", [{"name": "tp", "size": 2}, {"name": "dp", "size": 2}], [0, 2, 1, 3], 4),
        ("ep2_cp2", [{"name": "ep", "size": 2}, {"name": "cp", "size": 2}], [3, 1, 2, 0], 4),
        ("ep2_dp2", [{"name": "ep", "size": 2}, {"name": "dp", "size": 2}], [1, 2, 0, 3], 4),
        ("cp2_dp2", [{"name": "cp", "size": 2}, {"name": "dp", "size": 2}], [1, 0, 3, 2], 4),
        ("pp2_tp2_ep2", [{"name": "pp", "size": 2}, {"name": "tp", "size": 2}, {"name": "ep", "size": 2}],
         [7, 5, 3, 1, 6, 4, 2, 0], 8),
    ]
    for label, axes, binding, expected_chips in configs:
        req = make_axis_aware_mesh_payload(axes, binding=binding)
        res = call_checker(checker, req)
        assert res["verdict"] == "Feasible", (label, res)
        assert res["used_chips"] == expected_chips, (label, res["used_chips"], expected_chips)
        assert res["reconstruction_verified"] and res["communicator_verified"], (label, res)
        assert set(res["placement"]) == set(range(expected_chips)), (label, res["placement"])
        out.append({"id": label, "chips": res["used_chips"], "transfers": len(res["transfers"])})

    # Uneven & zero-count ownership with arbitrary rank permutation + state version tracking.
    # Ranks [2, 0, 1], counts [3, 0, 2] -> offsets [0, 3, 3, 5], rank 0 contributes 0 rows but stays in group.
    uneven_req = {
        "mode": "plan_and_verify",
        "mesh": {"axes": [{"name": "tp", "size": 3}], "binding": [2, 0, 1]},
        "inputs": [
            {"id": 0, "bytes": 60, "owner": 2,
             "sharding": {"kind": "complete", "ranks": [2, 0, 1], "counts": [3, 0, 2], "total": 5}},
            {"id": 1, "bytes": 40, "owner": 1},
        ],
        "ops": [
            {"id": 0, "kind": "reduce_scatter", "operands": [0],
             "results": [{"id": 2, "bytes": 60,
                          "sharding": {"kind": "complete", "ranks": [2, 0, 1], "counts": [3, 0, 2], "total": 5}}],
             "pinned_rank": 2,
             "collective": {"op": "reduce_scatter", "communicator": 0, "sequence": 0,
                            "ranks": [2, 0, 1], "counts": [3, 0, 2], "kind": "add", "tree": "balanced"}},
            {"id": 1, "kind": "all_gather", "operands": [2],
             "results": [{"id": 3, "bytes": 60, "sharding": {"kind": "replica", "equal": True}}],
             "pinned_rank": 0,
             "collective": {"op": "all_gather", "communicator": 0, "sequence": 1,
                            "ranks": [2, 0, 1], "counts": [3, 0, 2]}},
            {"id": 2, "kind": "all_to_all", "operands": [3],
             "results": [{"id": 4, "bytes": 60}],
             "pinned_rank": 1,
             "collective": {"op": "all_to_all", "communicator": 0, "sequence": 2,
                            "ranks": [2, 0, 1]}},
            {"id": 3, "kind": "state_update", "operands": [4, 1],
             "results": [{"id": 5, "bytes": 40}],
             "pinned_rank": 1, "state_resource": 0, "state_version": 1},
            {"id": 4, "kind": "softmax_sharded", "operands": [5],
             "results": [{"id": 6, "bytes": 40, "sharding": {"kind": "complete", "ranks": [1], "counts": [1], "total": 1}}],
             "pinned_rank": 1, "softmax_axis": 0, "global_softmax_reduced": True},
        ],
        "outputs": [{"val_id": 6, "rank": 1}, {"val_id": 2, "rank": 0}],
        "hard_pins": [[0, 2], [1, 0], [2, 1], [3, 1], [4, 1]],
    }
    uneven_res = call_checker(checker, uneven_req)
    assert uneven_res["verdict"] == "Feasible" and uneven_res["reconstruction_verified"], uneven_res
    assert uneven_res["communicator_verified"], uneven_res
    out.append({"id": "uneven_zero_owner_collectives", "transfers": len(uneven_res["transfers"])})

    # A->B->A exclusive owner revisit via distinct call ordinals and serialized effect generations.
    aba_res = call_checker(checker, make_pp_tp_diamond_payload(
        [{"name": "pp", "size": 2}, {"name": "tp", "size": 2}], binding=[2, 0, 3, 1], include_revisit_aba=True))
    assert aba_res["verdict"] == "Feasible" and len(aba_res["call_schedule"]) == 3, aba_res
    out.append({"id": "aba_revisit", "calls": len(aba_res["call_schedule"])})
    return out


def check_negative_controls(checker):
    base = make_pp_tp_diamond_payload([{"name": "pp", "size": 2}, {"name": "tp", "size": 2}])
    good = call_checker(checker, base)
    assert good["verdict"] == "Feasible" and good["reconstruction_verified"]

    results = {}

    # 1. Omitted transfer: drop a cross-rank transfer required by downstream op.
    omit_req = {
        "mode": "verify_reconstruction",
        "spec": base,
        "candidate": {
            "placement": good["placement"],
            "transfers": good["transfers"][1:],
            "outputs": base["outputs"],
        },
    }
    r1 = call_checker(checker, omit_req)
    assert not r1["valid"] and ("omitted transfer" in r1["reason"] or "missing transfer" in r1["reason"]), r1
    results["omitted_transfer"] = r1["reason"]

    # 2. Duplicated partial (P + 2X): replicated X added BEFORE reducing partial outputs (yields P + 2X).
    dup_spec = make_pp_tp_diamond_payload([{"name": "pp", "size": 2}, {"name": "tp", "size": 2}])
    # Add X directly onto op 4 (partial_k branch 0) BEFORE all_reduce op 6.
    dup_spec["ops"][4]["kind"] = "add_on_partial"
    dup_spec["ops"][4]["operands"] = [5, 0]
    r2 = call_checker(checker, {
        "mode": "verify_reconstruction",
        "spec": dup_spec,
        "candidate": {"placement": good["placement"], "transfers": good["transfers"], "outputs": dup_spec["outputs"]},
    })
    assert not r2["valid"] and "duplicated partial" in r2["reason"], r2
    results["duplicated_partial"] = r2["reason"]

    # 3. Reordered rank: permute ranks inside collective or reconstruction order vs requested order.
    bad_rank_spec = json.loads(json.dumps(base))
    cand_collectives = json.loads(json.dumps(good["collectives"]))
    cand_collectives[0]["ranks"] = list(reversed(cand_collectives[0]["ranks"]))
    r3 = call_checker(checker, {
        "mode": "verify_reconstruction",
        "spec": bad_rank_spec,
        "candidate": {"placement": good["placement"], "transfers": good["transfers"],
                      "collectives": cand_collectives, "outputs": base["outputs"]},
    })
    assert not r3["valid"] and ("reordered rank" in r3["reason"] or "rank order" in r3["reason"]), r3
    results["reordered_rank"] = r3["reason"]

    # 4. Relaxed placement constraint: ignore a hard pin or shrink requested stage/chip count.
    relaxed_place = list(good["placement"])
    relaxed_place[1] = base["ops"][1]["pinned_rank"] ^ 1
    r4 = call_checker(checker, {
        "mode": "verify_reconstruction",
        "spec": base,
        "candidate": {"placement": relaxed_place, "transfers": good["transfers"], "outputs": base["outputs"]},
    })
    assert not r4["valid"] and "placement constraint" in r4["reason"], r4
    results["relaxed_placement"] = r4["reason"]

    # 5. Individually valid communicators that deadlock together (AB / BA wait cycle).
    deadlock_req = {
        "mode": "verify_deadlock",
        "ranks": 2,
        "programs": [
            # Rank 0 calls comm 0 first, then comm 1 (both individually valid sequences).
            [{"communicator": 0, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]},
             {"communicator": 1, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]}],
            # Rank 1 calls comm 1 first, then comm 0 -> circular wait deadlock!
            [{"communicator": 1, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]},
             {"communicator": 0, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]}],
        ],
    }
    r5 = call_checker(checker, deadlock_req)
    assert not r5["valid"] and "communicator deadlock" in r5["reason"], r5
    results["communicator_deadlock"] = r5["reason"]

    # Positive control: matching order on both communicators passes.
    clean_comm = call_checker(checker, {
        "mode": "verify_deadlock",
        "ranks": 2,
        "programs": [
            [{"communicator": 0, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]},
             {"communicator": 1, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]}],
            [{"communicator": 0, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]},
             {"communicator": 1, "sequence": 0, "op": "all_reduce", "ranks": [0, 1]}],
        ],
    })
    assert clean_comm["valid"], clean_comm

    # 6. Two-hop call_schedule cycle (0 -> 1 -> 0) must be rejected.
    cyc_spec = make_pp_tp_diamond_payload([{"name": "pp", "size": 2}, {"name": "tp", "size": 2}])
    cyc_spec["call_schedule"] = [
        {"call_id": 0, "region": "stage_a", "alloc_id": 0, "state_gen": 0, "predecessor_calls": [1]},
        {"call_id": 1, "region": "stage_b", "alloc_id": 1, "state_gen": 0, "predecessor_calls": [0]},
    ]
    r6 = call_checker(checker, {
        "mode": "verify_reconstruction",
        "spec": cyc_spec,
        "candidate": {"placement": good["placement"], "transfers": good["transfers"], "outputs": cyc_spec["outputs"]},
    })
    assert not r6["valid"] and "cycl" in r6["reason"].lower(), r6
    results["call_schedule_2hop_cycle"] = r6["reason"]
    return results


def check_feedback_solver(checker):
    # 1. Repartitioning on physical conflict: op0 pinned to rank 0, op5 pinned to rank 1;
    # initial cut puts ops 0..3 on rank 0 (36B weights + 24B live = 60B > 56B chip SRAM -> overflow);
    # feedback repartitions to [0,0,0,1,1,1] (52B/48B <= 56B) or [0,0,1,0,1,1] (48B/52B <= 56B) in BOTH modes.
    ops = [
        {"id": 0, "operands": [], "result_bytes": 12, "weight_bytes": 8, "pinned_rank": 0},
        {"id": 1, "operands": [0], "result_bytes": 12, "weight_bytes": 8},
        {"id": 2, "operands": [1], "result_bytes": 12, "weight_bytes": 12},
        {"id": 3, "operands": [2], "result_bytes": 12, "weight_bytes": 8},
        {"id": 4, "operands": [3], "result_bytes": 12, "weight_bytes": 8},
        {"id": 5, "operands": [4], "result_bytes": 12, "weight_bytes": 8, "pinned_rank": 1},
    ]
    out = []
    for mandatory in (False, True):
        res = call_checker(checker, {
            "mode": "solve_feedback",
            "ops": ops,
            "num_ranks": 2,
            "initial_placement": [0, 0, 0, 0, 1, 1],
            "chip_sram_bytes": 56,
            "rx_depth": 4,
            "hard_pins": [[0, 0], [5, 1]],
            "mandatory_only": mandatory,
            "search_budget": 0,
        })
        assert res["verdict"] == "Feasible", (mandatory, res)
        assert res["repartition_rounds"] >= 1, res
        assert res["placement"][0] == 0 and res["placement"][5] == 1, res
        out.append({"id": f"feedback/mandatory={mandatory}", "rounds": res["repartition_rounds"],
                    "placement": res["placement"]})

    # 2. Cycle/oscillation avoidance + third feasible continuation:
    # initial [0,0,0,0,1,1] overflows Chip 0 SRAM; conflicting pair (3,4) on Chip 1 rejects [0,0,0,1,1,1];
    # [0,0,1,1,1,1] overflows Chip 1; memoization skips oscillation back to rejected cuts and finds [0,0,1,0,1,1].
    osc_res = call_checker(checker, {
        "mode": "solve_feedback",
        "ops": ops,
        "num_ranks": 2,
        "initial_placement": [0, 0, 0, 0, 1, 1],
        "chip_sram_bytes": 56,
        "rx_depth": 4,
        "hard_pins": [[0, 0], [5, 1]],
        "same_chip_conflicts": [[3, 4]],
        "mandatory_only": True,
        "search_budget": 0,
    })
    assert osc_res["verdict"] == "Feasible" and osc_res["memoized_conflicts"] >= 1, osc_res
    assert osc_res["placement"][3] != osc_res["placement"][4], osc_res
    out.append({"id": "feedback/cycle_avoidance", "placement": osc_res["placement"],
                "memoized": osc_res["memoized_conflicts"]})

    # 3. Budget exhaustion -> PlanningUnresolved (never PhysicalImpossibility).
    budget_res = call_checker(checker, {
        "mode": "solve_feedback",
        "ops": ops,
        "num_ranks": 2,
        "initial_placement": [0, 0, 0, 0, 1, 1],
        "chip_sram_bytes": 56,
        "rx_depth": 4,
        "hard_pins": [[0, 0], [5, 1]],
        "mandatory_only": True,
        "search_budget": 1,
    })
    assert budget_res["verdict"] == "PlanningUnresolved" and budget_res["budget_exhausted"], budget_res
    assert budget_res["certificate"] is None, budget_res

    # 4. Pinned op exceeding chip SRAM -> PhysicalImpossibility with sound certificate.
    imp_res = call_checker(checker, {
        "mode": "solve_feedback",
        "ops": [{"id": 0, "operands": [], "result_bytes": 64, "weight_bytes": 0, "pinned_rank": 0},
                {"id": 1, "operands": [0], "result_bytes": 8, "weight_bytes": 0, "pinned_rank": 1}],
        "num_ranks": 2,
        "initial_placement": [0, 1],
        "chip_sram_bytes": 56,
        "rx_depth": 4,
        "hard_pins": [[0, 0], [1, 1]],
        "mandatory_only": True,
        "search_budget": 0,
    })
    assert imp_res["verdict"] == "PhysicalImpossibility" and imp_res["certificate"], imp_res
    out.append({"id": "feedback/controls_ok", "budget_verdict": budget_res["verdict"],
                "imp_kind": imp_res["certificate"]["kind"]})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checker", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    report = {
        "meshes_and_ownership": check_mesh_combinations_and_ownership(args.checker),
        "negative_controls": check_negative_controls(args.checker),
        "feedback_solver": check_feedback_solver(args.checker),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
