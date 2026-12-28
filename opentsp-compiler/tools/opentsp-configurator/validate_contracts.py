#!/usr/bin/env python3
"""End-to-end configurator verification: real ISS exhaustive catalog, independent service replay,
offline compiler-absent recommendation parity, pipeline overlap replay, and adverse controls.

What is measured and what is computed: every request runs on the ISS through a loaded handle that holds its
chips in an AllocationRegistry, and its output and cycles are checked. Handles are invoked one after another.
Arrival, queueing and completion times are computed from those cycles, never observed on concurrent chips.
"""

from __future__ import annotations

from dataclasses import replace
import json
from math import ceil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from onnx import TensorProto as T, helper as h

from opentsp_configurator import (
    ArrivalEvent,
    CandidateEvaluation,
    HardConstraints,
    ObservationDefinition,
    ScenarioCost,
    SearchDomain,
    ServiceObjectives,
    ServiceRequirements,
    StageSpec,
    candidate_from_evaluation,
    capabilities_from_dict,
    configure,
    evaluate_held_out,
    validate,
)
from tspc import machine
from tspc.runtime_authority import AllocationRegistry
from tspc.contracts import DeploymentConfig
from tspc.deployment import ISSDriver, load
from tspc.faults import AdmissionError
from tspc.evaluation import estimate, evaluate, observe, runtime_capabilities_record
from tspc.pipeline import compile_onnx
from tspc.semantic import import_program


def _build_f32_graph(length: int = 47):
    def vec(name: str):
        return h.make_tensor_value_info(name, T.FLOAT, [length])

    nodes = [
        h.make_node("Mul", ["x", "y"], ["t0"]),
        h.make_node("Add", ["t0", "x"], ["t1"]),
        h.make_node("Sub", ["t1", "y"], ["t2"]),
        h.make_node("Add", ["t2", "t0"], ["z"]),
    ]
    return h.make_model(
        h.make_graph(nodes, "contract_dag", [vec("x"), vec("y")], [vec("z")]),
        opset_imports=[h.make_opsetid("", 18)],
    )


def _build_half_stage_graph(name: str, length: int = 47):
    def vec(v: str):
        return h.make_tensor_value_info(v, T.FLOAT, [length])

    if name == "a":
        nodes = [h.make_node("Mul", ["x", "y"], ["t0"]), h.make_node("Add", ["t0", "x"], ["out"])]
    else:
        nodes = [h.make_node("Sub", ["x", "y"], ["t0"]), h.make_node("Add", ["t0", "x"], ["out"])]
    return h.make_model(
        h.make_graph(nodes, f"stage_{name}", [vec("x"), vec("y")], [vec("out")]),
        opset_imports=[h.make_opsetid("", 18)],
    )


def _build_two_stage_graph(length: int = 47):
    """Stage A followed by stage B, as one program."""
    def vec(v: str):
        return h.make_tensor_value_info(v, T.FLOAT, [length])

    nodes = [
        h.make_node("Mul", ["x", "y"], ["t0"]),
        h.make_node("Add", ["t0", "x"], ["middle"]),
        h.make_node("Sub", ["middle", "y"], ["t1"]),
        h.make_node("Add", ["t1", "middle"], ["out"]),
    ]
    return h.make_model(
        h.make_graph(nodes, "stage_ab", [vec("x"), vec("y")], [vec("out")]),
        opset_imports=[h.make_opsetid("", 18)],
    )


def _expected(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    t0 = x * y
    t1 = t0 + x
    t2 = t1 - y
    return t2 + t0


def _assert_owned(registry, deployment, driver, handle, chips):
    """The registry sees this handle's chips as its own, and refuses them to anyone else."""
    assert handle._admission.reservation.chips == chips
    assert {registry.status("mini", chip) for chip in chips} == {"ready"}, chips
    try:
        load(deployment, driver=driver, registry=registry, chips=chips)
    except AdmissionError:
        return
    raise AssertionError(f"chips {chips} were given out twice")


def _independent_iss_replay(
    deployment,
    *,
    ranks: int,
    replicas: int,
    arrivals: list[ArrivalEvent],
    hidden_feeds: list[dict[str, np.ndarray]],
    completion_limit: int,
    min_success_fraction: float,
    window_duration: int,
    window_end_policy: str = "drain",
    startup_delay: int = 0,
    total_chips: int = 4,
    expected_receives: int | None = None,
):
    """Completely independent ISS replay engine using AllocationRegistry & per-replica Loaded handles."""
    registry = AllocationRegistry()
    driver = ISSDriver("mini", ranks)
    loaded = []
    assert ranks * replicas <= total_chips, f"{ranks * replicas} > {total_chips}"
    try:
        for r_idx in range(replicas):
            chips = tuple(range(r_idx * ranks, (r_idx + 1) * ranks))
            loaded.append(load(deployment, driver=driver, registry=registry, chips=chips))
            _assert_owned(registry, deployment, driver, loaded[-1], chips)

        replica_free = [startup_delay] * replicas
        replica_active = [0] * replicas
        latencies = []
        qualifying = 0
        n_failed = 0
        n_censored = 0
        observed_transfers = 0
        baseline_receives = None
        per_chip_sample = None

        # Dispatch every arrival onto its assigned replica's real Loaded ISS handle.
        for ev, feeds in zip(arrivals, hidden_feeds, strict=True):
            r_idx = min(range(replicas), key=lambda idx: (replica_free[idx], idx))
            start = max(ev.arrival_time, replica_free[r_idx])
            res = loaded[r_idx].invoke(feeds)
            expected = _expected(feeds["x"], feeds["y"])
            np.testing.assert_array_equal(res.outputs["z"], expected, strict=True)
            assert len(res.per_chip) == ranks, f"expected {ranks} per_chip entries, got {res.per_chip}"
            assert all(type(v) is int and v > 0 for v in res.per_chip), f"invalid per_chip: {res.per_chip}"
            if per_chip_sample is None:
                per_chip_sample = list(res.per_chip)
            if expected_receives is not None:
                assert len(res.receives) == expected_receives, (
                    f"expected {expected_receives} receives, got {len(res.receives)}"
                )
            if ranks > 1:
                assert len(res.receives) > 0, "multi-chip static deployment must observe C2C receives"
                for rec in res.receives:
                    assert isinstance(rec, tuple) and len(rec) == 3 and all(type(v) is int for v in rec), (
                        f"unexpected receive record structure: {rec!r}"
                    )
            sorted_receives = tuple(sorted(res.receives))
            if baseline_receives is None:
                baseline_receives = sorted_receives
            else:
                assert sorted_receives == baseline_receives, "non-deterministic receive records across invocations"
            observed_transfers += len(res.receives)
            dur = int(res.cycles)
            finish = start + dur
            replica_free[r_idx] = finish
            replica_active[r_idx] += dur
            lat = finish - ev.arrival_time
            latencies.append(lat)
            if ev.inject_failure:
                n_failed += 1
            timed_out = window_end_policy == "timeout" and finish > window_duration
            if timed_out:
                n_censored += 1
            if not ev.inject_failure and not timed_out and lat <= completion_limit:
                qualifying += 1

        s_lat = sorted(latencies)
        p95 = s_lat[ceil(0.95 * len(s_lat)) - 1]
        p99 = s_lat[ceil(0.99 * len(s_lat)) - 1]
        wall_end = window_duration if window_end_policy == "timeout" else max(max(replica_free), window_duration)
        util = (sum(replica_active) * ranks) / max(1, (replicas * ranks * max(1, max(replica_free))))
        goodput = (qualifying / window_duration) / (replicas * ranks)
        joint_rate = qualifying / len(arrivals)
        return {
            "replicas": replicas,
            "chips": replicas * ranks,
            "latencies": latencies,
            "p95": p95,
            "p99": p99,
            "qualifying": qualifying,
            "misses": len(arrivals) - qualifying,
            "n_failed": n_failed,
            "n_censored": n_censored,
            "wall_end": wall_end,
            "joint_success_rate": joint_rate,
            "slo_met": joint_rate >= min_success_fraction,
            "goodput": goodput,
            "utilization": min(1.0, util),
            "observed_transfers": observed_transfers,
            "per_chip_sample": per_chip_sample,
            "expected_receives_per_call": expected_receives,
        }
    finally:
        for hdl in loaded:
            hdl.close()
        assert all(registry.status("mini", chip) is None for chip in range(total_chips)), "closing leaked a chip"


def _independent_pipeline_stage_replay(stage_a_cycles: int, xfer_cycles: int, stage_b_cycles: int, arrivals: list[int], versions: int):
    """Independent reference discrete simulator for 2-stage pipeline (verify.py algorithm)."""
    release = [0] * versions
    free = [0, 0, 0]
    latencies = []
    for arrival in arrivals:
        slot = release.index(min(release))
        t = max(arrival, release[slot])
        for i, dur in enumerate((stage_a_cycles, xfer_cycles, stage_b_cycles)):
            t = max(t, free[i]) + dur
            free[i] = t
        release[slot] = t
        latencies.append(t - arrival)
    return latencies


def _two_stage_oracle(x: np.ndarray, y: np.ndarray):
    middle = x * y + x
    return middle, (middle - y) + middle


def _run_two_stage_pipeline(dep_a, dep_b, joint, requests, arrivals, *, xfer_cycles, versions):
    """Serve every request through both stages, handing stage A's own output to stage B.

    Both handles hold their chip in one registry for the whole run. Compute cycles are measured per
    request. The hand-over goes through the host, so its duration is the profile's link latency
    limit and not a measurement. `joint` is the same program on two linked chips.
    """
    registry = AllocationRegistry()
    single, pair = ISSDriver("mini", 1), ISSDriver("mini", 2)
    stages = []
    release, free, latencies, cycles = [0] * versions, [0, 0, 0], [], set()
    try:
        for chip, deployment in enumerate((dep_a, dep_b)):
            stages.append(load(deployment, driver=single, registry=registry, chips=(chip,)))
            _assert_owned(registry, deployment, single, stages[-1], (chip,))
        previous = None
        for arrival, feeds in zip(arrivals, requests, strict=True):
            middle, final = _two_stage_oracle(feeds["x"], feeds["y"])
            first = stages[0].invoke(feeds)
            payload = first.outputs["out"]
            assert payload.tobytes() == middle.tobytes(), "stage A sent a wrong payload"
            second = stages[1].invoke({"x": payload, "y": feeds["y"]})
            assert second.outputs["out"].tobytes() == final.tobytes(), "stage B did not compute on stage A's payload"
            if previous is not None:
                stale = stages[1].invoke({"x": previous, "y": feeds["y"]})
                assert stale.outputs["out"].tobytes() != final.tobytes(), "the payload does not reach the result"
            previous = payload
            slot = release.index(min(release))
            t = max(arrival, release[slot])
            for i, duration in enumerate((int(first.cycles), xfer_cycles, int(second.cycles))):
                t = max(t, free[i]) + duration
                free[i] = t
            release[slot] = t
            latencies.append(t - arrival)
            cycles.add((int(first.cycles), int(second.cycles)))
    finally:
        for handle in stages:
            handle.close()

    with load(joint, driver=pair, registry=registry) as handle:
        linked = [handle.invoke(feeds) for feeds in requests]
    for feeds, result in zip(requests, linked, strict=True):
        assert result.outputs["out"].tobytes() == _two_stage_oracle(feeds["x"], feeds["y"])[1].tobytes()
        assert result.receives, "the two-chip program sent nothing over its link"
    return {
        "latencies": latencies,
        "stage_cycles": sorted(cycles),
        "linked_two_chip_cycles": sorted({int(result.cycles) for result in linked}),
        "linked_two_chip_receives": len(linked[0].receives),
    }


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    model = _build_f32_graph(47)
    rng = np.random.default_rng(707)
    train_feeds = {
        "x": rng.standard_normal(47, dtype=np.float32),
        "y": rng.standard_normal(47, dtype=np.float32),
    }

    with TemporaryDirectory(prefix="cfg-val-") as td:
        td_path = Path(td)
        specs = [
            ("ref_1r", DeploymentConfig(profile="mini", ranks=1, stages=1, route="reference")),
            ("static_1r", DeploymentConfig(profile="mini", ranks=1, stages=1, route="static")),
            ("static_2r", DeploymentConfig(profile="mini", ranks=2, stages=2, route="static")),
        ]
        deployments = {}
        e2_map = {}
        e3_map = {}
        candidates = []

        program, _ = import_program(model)
        _ = estimate(program)
        for name, cfg in specs:
            _ = estimate(program, cfg)
            dep = compile_onnx(model, config=cfg, work_dir=td_path / name)
            deployments[name] = dep
            e2_map[name] = evaluate(dep)
            e3 = observe(dep, train_feeds, scenario="S0")
            e3_map[name] = e3
            candidates.append(candidate_from_evaluation(e3, pp_stages=cfg.stages, tp_per_stage=1))

        # Build canonical runtime capabilities from real live Loaded handle + ISSDriver.
        drv4 = ISSDriver("mini", 2)
        cap_rec = runtime_capabilities_record(
            drv4,
            available_chips=4,
            overlap=False,
            max_inflight=1,
            buffer_versions=1,
            input_signatures=e2_map["static_1r"]["input_signatures"],
            unit="device_cycles",
            clock_domain="device_cycles",
        )
        caps = capabilities_from_dict(cap_rec)

        # Regime 1: Bursty vs Steady arrivals on the real 10-entry exhaustive catalog (A*1..4, B*1..4, C*1..2)
        c_fast = e3_map["static_1r"]["cycles"]
        c_mid = e3_map["static_2r"]["cycles"]
        # Use an arrival burst spacing between c_fast and c_mid so concurrency & replicas matter!
        step = max(1, c_fast // 2)
        steady_arrivals = [ArrivalEvent(f"s{i}", i * step, scenario="S0") for i in range(16)]
        bursty_arrivals = [ArrivalEvent(f"b{i}", 0 if i < 8 else (8 * step) + (i - 8) * step, scenario="S0") for i in range(16)]
        deadline = int(c_fast * 2.5)
        window_dur = max(1, (16 * step))

        startup_fail_arrivals = [
            ArrivalEvent(f"f{i}", i * step, scenario="S0", inject_failure=(i == 3))
            for i in range(16)
        ]
        startup_fail_window = 16 * step + c_fast
        startup_fail_deadline = int(c_fast * 3.5)

        hidden_steady = [
            {"x": rng.standard_normal(47, dtype=np.float32), "y": rng.standard_normal(47, dtype=np.float32)}
            for _ in steady_arrivals
        ]
        hidden_bursty = [
            {"x": rng.standard_normal(47, dtype=np.float32), "y": rng.standard_normal(47, dtype=np.float32)}
            for _ in bursty_arrivals
        ]
        hidden_startup_fail = [
            {"x": rng.standard_normal(47, dtype=np.float32), "y": rng.standard_normal(47, dtype=np.float32)}
            for _ in startup_fail_arrivals
        ]
        caps_startup = replace(caps, startup_delay=c_fast, capabilities_digest="")
        assert caps_startup.capabilities_digest != caps.capabilities_digest

        regime_reports = {}
        for regime_name, arr_list, hid_list, reg_caps, reg_deadline, reg_window, reg_policy, reg_startup in (
            ("steady", steady_arrivals, hidden_steady, caps, deadline, window_dur, "drain", 0),
            ("bursty_same_mean", bursty_arrivals, hidden_bursty, caps, deadline, window_dur, "drain", 0),
            (
                "startup_and_failure_timeout",
                startup_fail_arrivals,
                hidden_startup_fail,
                caps_startup,
                startup_fail_deadline,
                startup_fail_window,
                "timeout",
                c_fast,
            ),
        ):
            req = ServiceRequirements(
                model="contract_exhaustive",
                arrivals=tuple(arr_list),
                objectives=ServiceObjectives(
                    population="all",
                    completion_obs=ObservationDefinition(
                        name="response_cycles",
                        start_event="arrival",
                        stop_event="completion",
                        unit="device_cycles",
                        clock_domain="device_cycles",
                        estimator="nearest_rank",
                    ),
                    completion_limit=reg_deadline,
                    min_success_fraction=0.75,
                    window_duration=reg_window,
                    window_end_policy=reg_policy,
                ),
                capabilities=reg_caps,
                domain=SearchDomain(bootstrap_replicates=100),
            )
            rec_inproc = configure(candidates, req)
            assert rec_inproc.recommendation is not None, f"expected recommendation for {regime_name}: {rec_inproc}"
            assert len(rec_inproc.candidates) == 10, f"expected 10 exhaustive entries, got {len(rec_inproc.candidates)}"

            # Offline compiler-absent subprocess parity test!
            req_file = td_path / f"req_{regime_name}.json"
            cat_file = td_path / f"cat_{regime_name}.json"
            off_file = td_path / f"off_{regime_name}.json"
            req_file.write_text(json.dumps(req.to_dict()))
            cat_file.write_text(json.dumps([c.to_dict() for c in candidates]))
            off_cmd = f"""
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('tspc', 'numpy', 'onnx', 'torch', 'mlir'):
            raise ModuleNotFoundError('offline configurator isolation: ' + fullname)
sys.meta_path.insert(0, Block())
from opentsp_configurator.cli import main
raise SystemExit(main(['--catalog', {str(cat_file)!r}, '--requirements', {str(req_file)!r}, '--out', {str(off_file)!r}]))
"""
            proc = subprocess.run([sys.executable, "-c", off_cmd], capture_output=True, text=True)
            assert proc.returncode == 0, proc.stderr
            off_json = json.loads(off_file.read_text())
            assert off_json["recommendation"] == rec_inproc.recommendation, "offline CLI diverged from in-process"

            # Execute ALL 10 exhaustive entries independently of rec_inproc.candidates!
            dep_by_id = {deployments[n].identity: (n, specs_d.ranks) for (n, specs_d) in specs}
            exhaustive_pairs = [(n, specs_d.ranks, r) for (n, specs_d) in specs for r in range(1, 4 // specs_d.ranks + 1)]
            ind_by_key = {}
            observed_map = {}
            for cname, ranks, replicas in exhaustive_pairs:
                key = f"{deployments[cname].identity}:r{replicas}:aggregated"
                ind = _independent_iss_replay(
                    deployments[cname],
                    ranks=ranks,
                    replicas=replicas,
                    arrivals=arr_list,
                    hidden_feeds=hid_list,
                    completion_limit=reg_deadline,
                    min_success_fraction=0.75,
                    window_duration=reg_window,
                    window_end_policy=reg_policy,
                    startup_delay=reg_startup,
                    expected_receives=e3_map[cname]["receives"],
                )
                ind_by_key[key] = ind
                observed_map[key] = {
                    "p99": ind["p99"],
                    "p95": ind["p95"],
                    "goodput": ind["goodput"],
                    "utilization": ind["utilization"],
                    "slo_met": ind["slo_met"],
                    "chips": ind["chips"],
                    "misses": ind["misses"],
                }

            assert set(observed_map) == {c.key for c in rec_inproc.candidates}
            pred_p99 = {}
            obs_p99 = {}
            max_lat_err = 0
            for c_rep in rec_inproc.candidates:
                cname, ranks = dep_by_id[c_rep.deployment_id]
                ind = ind_by_key[c_rep.key]
                assert c_rep.completion_latencies == ind["latencies"], (
                    f"{regime_name} {cname}x{c_rep.replicas}: pred {c_rep.completion_latencies} != obs {ind['latencies']}"
                )
                assert c_rep.p95_completion == ind["p95"]
                assert c_rep.p99_completion == ind["p99"]
                assert c_rep.misses == ind["misses"]
                assert c_rep.n_failed == ind["n_failed"]
                assert c_rep.n_censored == ind["n_censored"]
                assert c_rep.joint_success_rate == ind["joint_success_rate"]
                if regime_name == "startup_and_failure_timeout":
                    assert ind["n_failed"] == 1
                max_lat_err = max(max_lat_err, max(abs(a - b) for a, b in zip(c_rep.completion_latencies, ind["latencies"])))
                pred_p99[c_rep.key] = int(c_rep.p99_completion)
                obs_p99[c_rep.key] = int(ind["p99"])

            val_p99 = validate(pred_p99, obs_p99)
            assert not val_p99["reversals"] and val_p99["worst_error"] == 0, val_p99
            held = evaluate_held_out(rec_inproc, observed_metrics=observed_map)
            assert held.regret == 0.0, f"expected regret == 0, got {held.regret}"
            assert held.reversals == []
            assert held.worst_regression == 0.0
            assert held.worst_utilization_error < 1e-12

            if regime_name == "steady":
                rec_p99 = int(rec_inproc.recommendation["p99_completion"])
                rec_goodput = float(rec_inproc.recommendation["qualifying_arrivals_per_chip_window_unit"])
                held_ext = evaluate_held_out(
                    rec_inproc,
                    observed_metrics={
                        **observed_map,
                        "external_faster:r1:aggregated": {
                            "p99": max(1, rec_p99 // 2),
                            "goodput": rec_goodput * 2.0,
                            "utilization": 0.9,
                            "slo_met": True,
                            "chips": 1,
                            "misses": 0,
                        },
                    },
                )
                assert held_ext.measured_optimum_key == "external_faster:r1:aggregated"
                assert held_ext.regret > 0
                assert held_ext.recommended_dominated is True
                assert held_ext.provisional_after_calibration is True

                noncompliant_map = {
                    k: {
                        "p99": max(int(v["p99"]) * 2, int(reg_deadline) + 50),
                        "goodput": 0.0,
                        "slo_met": False,
                        "chips": v["chips"],
                        "misses": len(arr_list),
                    }
                    for k, v in observed_map.items()
                }
                held_fail = evaluate_held_out(rec_inproc, observed_metrics=noncompliant_map)
                assert held_fail.measured_optimum_key is None
                assert held_fail.regret is None
                assert held_fail.worst_utilization_error is None
                assert held_fail.provisional_after_calibration is True

            regime_reports[regime_name] = {
                "exhaustive_count": len(rec_inproc.candidates),
                "recommended": rec_inproc.recommendation,
                "max_request_latency_error": max_lat_err,
                "validate_p99": val_p99,
                "held_out_regret": held.regret,
                "worst_goodput_abs_err": held.worst_goodput_error,
                "worst_utilization_abs_err": held.worst_utilization_error,
                "provisional": rec_inproc.provisional,
            }

        # Real runtime fault control (separate from synthetic ArrivalEvent.inject_failure trace flag).
        with load(deployments["static_1r"]) as fault_hdl:
            fault_raised = False
            fault_error = ""
            try:
                fault_hdl.invoke({"x": np.zeros(5, dtype=np.float32), "y": train_feeds["y"]})
            except Exception as exc:
                fault_raised = True
                fault_error = f"{type(exc).__name__}: {exc}"
            assert fault_raised, "expected runtime failure on mismatched input shape"
            recovery_res = fault_hdl.invoke(train_feeds)
            np.testing.assert_array_equal(
                recovery_res.outputs["z"],
                _expected(train_feeds["x"], train_feeds["y"]),
                strict=True,
            )

        # Hard-Pin (realistic c_mid deadline met by static_2r x2 while static_2r x1 misses) + Downgrade + Direct Path.
        pin_arrivals = tuple(ArrivalEvent(f"p{i}", i * (c_mid // 2), scenario="S0") for i in range(8))
        pin_window = 8 * (c_mid // 2)
        req_pin2 = replace(
            req,
            arrivals=pin_arrivals,
            capabilities=caps,
            objectives=replace(
                req.objectives,
                completion_limit=int(c_mid * 1.25),
                window_end_policy="drain",
                window_duration=pin_window,
            ),
            hard=HardConstraints(ranks=2, pp_stages=2),
        )
        rec_pin2 = configure(candidates, req_pin2)
        assert rec_pin2.recommendation is not None and rec_pin2.recommendation["deployment_id"] == deployments["static_2r"].identity
        assert rec_pin2.recommendation["replicas"] == 2
        assert rec_pin2.recommendation["misses"] == 0
        pin2_r1 = [c for c in rec_pin2.candidates if c.deployment_id == deployments["static_2r"].identity and c.replicas == 1]
        assert len(pin2_r1) == 1 and pin2_r1[0].misses > 0
        assert any(
            entry["deployment_id"] == deployments["static_1r"].identity
            and any("HARD_CONSTRAINT_VIOLATION" in r for r in entry["reasons"])
            for entry in rec_pin2.excluded
        )

        # Remove observe-c2c from runtime_capabilities -> 2-rank static_2r MUST be rejected!
        caps_no_c2c = capabilities_from_dict(
            runtime_capabilities_record(
                {"profile": "mini", "machine": caps.machine, "features": ["static-system", "quiescent-run"]},
                available_chips=4,
                input_signatures=e2_map["static_1r"]["input_signatures"],
                unit="device_cycles",
                clock_domain="device_cycles",
            )
        )
        req_no_c2c = replace(req_pin2, capabilities=caps_no_c2c, hard=HardConstraints(ranks=2))
        rec_no_c2c = configure(candidates, req_no_c2c)
        assert rec_no_c2c.recommendation is None
        assert any("UNSUPPORTED_CAPABILITY" in r for entry in rec_no_c2c.excluded for r in entry["reasons"])

        # Direct configuration path check with opentsp_configurator explicitly blocked in subprocess!
        # Even under tight deadline where configurator rejects all candidates, direct path succeeds cleanly.
        req_impossible_slo = replace(req, objectives=replace(req.objectives, completion_limit=1))
        assert configure(candidates, req_impossible_slo).recommendation is None
        direct_code = f"""
import sys
class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('opentsp_configurator', 'torch', 'transformers', 'opentsp_models'):
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Blocker())
import numpy as np
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.evaluation import observe
dep_path = {str(deployments["static_1r"].path)!r}
import json
from pathlib import Path
from tspc.contracts import CompiledDeployment
raw = json.loads(Path(dep_path).read_text())
# Directly compile & invoke fresh config without configurator
from onnx import TensorProto as T, helper as h
from tspc.pipeline import compile_onnx
from tempfile import TemporaryDirectory
def vec(n): return h.make_tensor_value_info(n, T.FLOAT, [47])
g = h.make_model(h.make_graph([h.make_node('Add', ['x','y'], ['z'])], 'dir', [vec('x'), vec('y')], [vec('z')]), opset_imports=[h.make_opsetid('', 18)])
x = np.ones(47, np.float32); y = np.full(47, 3.0, np.float32)
with TemporaryDirectory() as d:
    c = compile_onnx(g, config=DeploymentConfig(profile='mini', ranks=1, route='static'), work_dir=d)
    with load(c) as hdl:
        res = hdl.invoke({{'x': x, 'y': y}})
        np.testing.assert_array_equal(res.outputs['z'], x + y)
        print(int(res.cycles))
"""
        dproc = subprocess.run([sys.executable, "-c", direct_code], capture_output=True, text=True)
        assert dproc.returncode == 0, dproc.stderr

        # Real-ISS-measured 2-stage pipeline overlap verification & class downgrade invalidation
        m_a = _build_half_stage_graph("a", 47)
        m_b = _build_half_stage_graph("b", 47)
        dep_a = compile_onnx(m_a, config=DeploymentConfig(profile="mini", ranks=1, route="static"), work_dir=td_path / "sa")
        dep_b = compile_onnx(m_b, config=DeploymentConfig(profile="mini", ranks=1, route="static"), work_dir=td_path / "sb")
        e3_a = observe(dep_a, train_feeds, scenario="P0")
        e3_b = observe(dep_b, train_feeds, scenario="P0")
        sa_cyc = int(e3_a["cycles"])
        sb_cyc = int(e3_b["cycles"])
        xfer_cyc = int(machine.load("mini").c2c["link_latency_max"])
        pipe_arr_t = [i * max(sa_cyc, sb_cyc, xfer_cyc) for i in range(6)]
        pipe_stages = (
            StageSpec("stage_a", sa_cyc, "chip_0_pool"),
            StageSpec("xfer", xfer_cyc, "c2c_link", chips=0),
            StageSpec("stage_b", sb_cyc, "chip_1_pool"),
        )
        pipe_ii = max(sa_cyc, sb_cyc, xfer_cyc)
        pipe_versions = ceil((sa_cyc + xfer_cyc + sb_cyc) / pipe_ii)
        pipe_cand = CandidateEvaluation(
            deployment_id="real_iss_two_stage",
            source="stage_ab",
            machine=caps.machine,
            profile="mini",
            attained_level="E3",
            evidence_domain="ISS",
            role="aggregated",
            ranks=2,
            pp_stages=2,
            tp_per_stage=1,
            policy="device-resident",
            route="static",
            requires=("static-system", "quiescent-run", "observe-c2c"),
            scenario_costs={"P0": ScenarioCost("P0", single_pass_duration=sa_cyc + xfer_cyc + sb_cyc, stages=pipe_stages)},
            stages=pipe_stages,
            overlap=True,
            max_inflight=pipe_versions,
            buffer_versions=pipe_versions,
            initiation_interval=pipe_ii,
        )
        pipe_arrivals = tuple(ArrivalEvent(f"p{i}", t, scenario="P0") for i, t in enumerate(pipe_arr_t))
        caps_pipe = capabilities_from_dict(
            runtime_capabilities_record(
                drv4,
                available_chips=2,
                overlap=True,
                max_inflight=pipe_versions,
                buffer_versions=pipe_versions,
                unit="device_cycles",
                clock_domain="device_cycles",
            )
        )
        req_pipe = ServiceRequirements(
            model="real_iss_pipeline",
            arrivals=pipe_arrivals,
            objectives=ServiceObjectives(
                population="all",
                completion_obs=ObservationDefinition("resp", "arrival", "done", "device_cycles", "device_cycles"),
                completion_limit=sa_cyc + xfer_cyc + sb_cyc + 2,
                min_success_fraction=0.99,
            ),
            capabilities=caps_pipe,
        )
        joint_model = _build_two_stage_graph(47)
        dep_joint = compile_onnx(
            joint_model, config=DeploymentConfig(profile="mini", ranks=2, stages=2, route="static"), work_dir=td_path / "sab"
        )
        pipe_requests = [
            {k: rng.standard_normal(47, dtype=np.float32) for k in ("x", "y")} for _ in pipe_arr_t
        ]
        pipe_run = _run_two_stage_pipeline(
            dep_a, dep_b, dep_joint, pipe_requests, pipe_arr_t, xfer_cycles=xfer_cyc, versions=pipe_versions
        )
        assert pipe_run["stage_cycles"] == [(sa_cyc, sb_cyc)], pipe_run
        rec_pipe = configure([pipe_cand], req_pipe)
        assert rec_pipe.recommendation is not None and rec_pipe.recommendation["misses"] == 0
        expected_pipe_lat = _independent_pipeline_stage_replay(
            sa_cyc, xfer_cyc, sb_cyc, pipe_arr_t, versions=pipe_versions
        )
        assert rec_pipe.candidates[0].completion_latencies == expected_pipe_lat == pipe_run["latencies"]

        # Under-provisioned buffer_versions=2 (< ceil(L/II)) MUST stall and fail SLO with exact replay parity.
        underprov_2buf_verified = False
        if pipe_versions > 2:
            pipe_2buf = replace(pipe_cand, deployment_id="real_iss_two_stage_2buf", max_inflight=2, buffer_versions=2)
            caps_2buf = capabilities_from_dict(
                runtime_capabilities_record(
                    drv4,
                    available_chips=2,
                    overlap=True,
                    max_inflight=2,
                    buffer_versions=2,
                    unit="device_cycles",
                    clock_domain="device_cycles",
                )
            )
            rec_2buf = configure([pipe_2buf], replace(req_pipe, capabilities=caps_2buf))
            expected_2buf_lat = _independent_pipeline_stage_replay(sa_cyc, xfer_cyc, sb_cyc, pipe_arr_t, versions=2)
            assert rec_2buf.recommendation is None
            assert rec_2buf.candidates[0].misses > 0
            assert rec_2buf.candidates[0].completion_latencies == expected_2buf_lat
            underprov_2buf_verified = True

        # Class downgrade (pipeline -> serial) MUST invalidate overlap candidate!
        caps_downgraded = capabilities_from_dict(
            runtime_capabilities_record(
                drv4,
                available_chips=2,
                overlap=False,
                max_inflight=1,
                buffer_versions=1,
                active_class="serial",
                unit="device_cycles",
                clock_domain="device_cycles",
            )
        )
        assert caps_downgraded.capabilities_digest != caps_pipe.capabilities_digest
        rec_down = configure([pipe_cand], replace(req_pipe, capabilities=caps_downgraded))
        assert rec_down.recommendation is None
        assert any("IMPOSSIBLE_OVERLAP" in r for entry in rec_down.excluded for r in entry["reasons"])

        # Controls on measured ISS stages: II and max_inflight must constrain replay.
        slow_ii = sa_cyc + xfer_cyc + sb_cyc
        pipe_slow_ii = replace(pipe_cand, deployment_id="real_iss_two_stage_slow_ii", initiation_interval=slow_ii)
        req_slow_ii = replace(
            req_pipe,
            arrivals=tuple(ArrivalEvent(f"pii{i}", 0, scenario="P0") for i in range(2)),
            objectives=replace(
                req_pipe.objectives,
                completion_limit=slow_ii + max(sa_cyc, xfer_cyc, sb_cyc) - 1,
                min_success_fraction=1.0,
                reject_on_slo_miss=True,
            ),
        )
        rec_slow_ii = configure([pipe_slow_ii], req_slow_ii)
        assert rec_slow_ii.recommendation is None
        assert rec_slow_ii.candidates[0].completion_latencies == [slow_ii, 2 * slow_ii]

        balanced_stages = (
            StageSpec("s0", sa_cyc, "pool_0"),
            StageSpec("s1", sa_cyc, "pool_1"),
            StageSpec("s2", sa_cyc, "pool_2"),
        )
        pipe_3buf = CandidateEvaluation(
            deployment_id="real_iss_3stage_inflight2",
            source="stage_ab",
            machine=caps.machine,
            profile="mini",
            attained_level="E3",
            evidence_domain="ISS",
            role="aggregated",
            ranks=3,
            pp_stages=3,
            tp_per_stage=1,
            policy="device-resident",
            route="static",
            requires=("static-system", "quiescent-run", "observe-c2c"),
            scenario_costs={"P0": ScenarioCost("P0", single_pass_duration=3 * sa_cyc, stages=balanced_stages)},
            stages=balanced_stages,
            overlap=True,
            max_inflight=2,
            buffer_versions=3,
            initiation_interval=sa_cyc,
        )
        caps_3buf = capabilities_from_dict(
            runtime_capabilities_record(
                drv4,
                available_chips=3,
                overlap=True,
                max_inflight=2,
                buffer_versions=3,
                unit="device_cycles",
                clock_domain="device_cycles",
            )
        )
        req_3buf = ServiceRequirements(
            model="real_iss_3stage_inflight2",
            arrivals=tuple(ArrivalEvent(f"mi{i}", 0, scenario="P0") for i in range(3)),
            objectives=ServiceObjectives(
                population="all",
                completion_obs=ObservationDefinition("resp", "arrival", "done", "device_cycles", "device_cycles"),
                completion_limit=5 * sa_cyc,
                min_success_fraction=1.0,
                reject_on_slo_miss=True,
            ),
            capabilities=caps_3buf,
        )
        rec_3buf = configure([pipe_3buf], req_3buf)
        assert rec_3buf.recommendation is None
        assert rec_3buf.candidates[0].completion_latencies == [3 * sa_cyc, 4 * sa_cyc, 6 * sa_cyc]

        summary = {
            "gate": "7c-end-to-end",
            "clock_basis": "ISS cycles per call; arrival and queueing times are computed from them",
            "regimes": regime_reports,
            "hard_pin_2r_selected": rec_pin2.recommendation["deployment_id"],
            "capability_downgrade_rejected_2r": True,
            "direct_path_isolated_cycles": int(dproc.stdout.strip().splitlines()[-1]),
            "real_runtime_fault_control": {
                "synthetic_trace_note": "ArrivalEvent(inject_failure=True) exercises trace accounting; live ISS validation failure/recovery is verified separately",
                "runtime_shape_fault_raised": fault_raised,
                "runtime_shape_fault_error": fault_error,
                "recovered_valid_invoke": True,
            },
            "real_two_chip_c2c_iss_observation": {
                "deployment_id": deployments["static_2r"].identity,
                "cycles": e3_map["static_2r"]["cycles"],
                "rank_cycles": e3_map["static_2r"]["rank_cycles"],
                "receives": e3_map["static_2r"]["receives"],
            },
            "discrete_overlap_replay_of_measured_iss_stages": {
                "stage_a_cycles": sa_cyc,
                "xfer_cycles": xfer_cyc,
                "stage_b_cycles": sb_cyc,
                "pipeline_buffer_versions": pipe_versions,
                "latencies": expected_pipe_lat,
                "stage_payloads": "stage A output bytes fed to stage B for every request",
                "xfer_cycles_basis": "profile link latency limit, not measured",
                "linked_two_chip_cycles": pipe_run["linked_two_chip_cycles"],
                "linked_two_chip_receives": pipe_run["linked_two_chip_receives"],
                "underprovisioned_2buf_stall_verified": underprov_2buf_verified,
                "downgrade_invalidated": True,
                "ii_enforced_rejected": True,
                "max_inflight_cap_enforced_rejected": True,
            },
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
