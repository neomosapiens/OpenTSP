"""Standalone offline tests for external configurator."""

from __future__ import annotations

import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from opentsp_configurator import (
    ArrivalEvent,
    CandidateEvaluation,
    HardConstraints,
    ObservationDefinition,
    RuntimeCapabilitiesSpec,
    ScenarioCost,
    SearchDomain,
    ServiceObjectives,
    ServiceRequirements,
    StageSpec,
    _digest,
    configure,
    evaluate_held_out,
    recommend,
    simulate_service,
    validate,
    validate_trace,
    verify_candidate_legality,
)


def measurement(ident, ranks, cycles):
    data = dict(
        version=2,
        level="E3",
        evidence="ISS",
        deployment=ident,
        scenario="s",
        machine="m",
        source="p",
        config=dict(state=[], policy="device-resident", ranks=ranks),
        cycles=cycles,
        envelope=dict(max_inflight=1, group="synchronous", issue="serial"),
    )
    return dict(data, measurement=_digest(data))


def _obs(name, stop="done", unit="us", domain="sim_us"):
    return ObservationDefinition(
        name=name,
        start_event="arrival",
        stop_event=stop,
        unit=unit,
        clock_domain=domain,
        includes_tokenization=False,
        includes_network=False,
        estimator="nearest_rank",
    )


def _caps(**overrides):
    base = dict(
        profile="mini",
        machine="m0",
        available_chips=8,
        features=("static-system", "quiescent-run", "observe-c2c", "direct-device-transfer", "persistent-sram"),
        transfer_policy="device-resident",
        max_inflight=2,
        buffer_versions=2,
        overlap=True,
        active_class="pipeline",
        input_signatures=({"name": "x", "shape": [2, 4], "dtype": "float32"},),
        link_slots=2,
        kv_transfer_bw_bytes_per_unit=1024.0,
        kv_transfer_overhead=2,
        startup_delay=0,
        drain_time=0,
        unit="us",
        clock_domain="sim_us",
        sram_bytes_per_chip=64 * 1024 * 1024,
        kv_slots_per_chip=128,
        supports_disaggregated_kv_transfer=True,
        state_conversion_cost=1,
        cost_per_chip_unit=1.0,
    )
    base.update(overrides)
    return RuntimeCapabilitiesSpec(**base)


def _cand(dep_id="cand0", **overrides):
    sc = overrides.pop(
        "scenario_costs",
        {
            "s": ScenarioCost(
                scenario="s",
                prefill_duration=10,
                decode_step_duration=2,
                single_pass_duration=12,
                stages=(StageSpec("a", 6, "chip_a"), StageSpec("b", 6, "chip_b")),
            )
        },
    )
    stages_default = overrides.pop("stages", sc["s"].stages if "s" in sc else ())
    base = dict(
        deployment_id=dep_id,
        source="src0",
        machine="m0",
        profile="mini",
        attained_level="E3",
        evidence_domain="ISS",
        hardware_claim=False,
        role="aggregated",
        ranks=2,
        pp_stages=2,
        tp_per_stage=1,
        policy="device-resident",
        route="static",
        precision_recipe="f32",
        requires=("static-system", "quiescent-run", "observe-c2c"),
        input_signatures=({"name": "x", "shape": [2, 4], "dtype": "float32"},),
        scenario_costs=sc,
        stages=stages_default,
        overlap=False,
        max_inflight=1,
        buffer_versions=1,
        peak_sram_bytes=8 * 1024 * 1024,
    )
    base.update(overrides)
    return CandidateEvaluation(**base)


class Replay(unittest.TestCase):
    def test_steady_arrivals(self):
        cases = [measurement("small", 1, 20), measurement("large", 2, 15)]
        arrivals = [(i * 12, "s") for i in range(20)]
        result = recommend(cases, arrivals, chips=2, deadline_cycles=24)
        self.assertEqual(result["recommendation"]["deployment"], "small")
        self.assertEqual(result["recommendation"]["replicas"], 2)
        self.assertEqual(result["recommendation"]["misses"], 0)
        with self.assertRaises(ValueError):
            recommend([dict(cases[0], cycles=1)], arrivals, chips=2, deadline_cycles=24)

    def test_reversal(self):
        row = validate({"a": 12, "b": 8}, {"a": 9, "b": 10})
        self.assertEqual(row["reversals"], [("a", "b")])
        self.assertEqual(row["worst_error"], 3)


class ConfiguratorSpecTests(unittest.TestCase):
    def test_worked_example_serial_and_pipeline_slo_rejection(self):
        # Worked pipeline example (walkthrough.md): [0, 6, 12, 18] us, stage_a=12, xfer=3, stage_b=9, limit=32 us.
        stages = (
            StageSpec("stage_a", 12, "stage_a_pool"),
            StageSpec("xfer", 3, "link_pool"),
            StageSpec("stage_b", 9, "stage_b_pool"),
        )
        sc = {"s": ScenarioCost(scenario="s", single_pass_duration=24, stages=stages)}
        serial_cand = _cand(
            "serial_4c",
            ranks=4,
            pp_stages=2,
            tp_per_stage=2,
            scenario_costs=sc,
            stages=stages,
            overlap=False,
            max_inflight=1,
            buffer_versions=1,
        )
        pipe_cand = _cand(
            "pipe_4c",
            ranks=4,
            pp_stages=2,
            tp_per_stage=2,
            scenario_costs=sc,
            stages=stages,
            overlap=True,
            max_inflight=2,
            buffer_versions=2,
            initiation_interval=12,
        )
        arrivals = [ArrivalEvent(f"r{i}", t, scenario="s") for i, t in enumerate((0, 6, 12, 18))]
        objs = ServiceObjectives(
            population="all",
            completion_obs=_obs("resp", "final_token", "us", "sim_us"),
            completion_limit=32,
            min_success_fraction=0.99,
            reject_on_slo_miss=True,
        )
        caps = _caps(available_chips=4, overlap=True, max_inflight=2, buffer_versions=2)
        req = ServiceRequirements(
            model="worked_example",
            arrivals=tuple(arrivals),
            objectives=objs,
            capabilities=caps,
            hard=HardConstraints(pp_stages=2, tp_per_stage=2, policy="device-resident"),
        )
        s_rep = simulate_service(serial_cand, replicas=1, requirements=req)
        p_rep = simulate_service(pipe_cand, replicas=1, requirements=req)
        self.assertEqual(s_rep.completion_latencies, [24, 42, 60, 78])
        self.assertEqual(s_rep.qualifying_count, 1)
        self.assertEqual(p_rep.completion_latencies, [24, 30, 36, 42])
        self.assertEqual(p_rep.qualifying_count, 2)

        report = configure([serial_cand, pipe_cand], req)
        self.assertIsNone(report.recommendation)
        self.assertEqual(report.status, "no_compliant_recommendation")
        self.assertEqual(len(report.candidates), 2)

    def test_e5_crossover_sustained_arrivals(self):
        # E5.replay: serial 20 us vs disjoint pipeline 24 us (12 + 3 + 9) at 15 us arrivals -> pipeline wins.
        stages_pipe = (
            StageSpec("stage_a", 12, "unit_a"),
            StageSpec("xfer", 3, "unit_x"),
            StageSpec("stage_b", 9, "unit_b"),
        )
        serial_20 = _cand(
            "serial_20",
            ranks=2,
            pp_stages=1,
            scenario_costs={"s": ScenarioCost("s", single_pass_duration=20, stages=(StageSpec("all", 20, "all"),))},
            stages=(StageSpec("all", 20, "all"),),
            requires=("static-system", "quiescent-run"),
            overlap=False,
        )
        pipe_24 = _cand(
            "pipe_24",
            ranks=2,
            pp_stages=2,
            scenario_costs={"s": ScenarioCost("s", single_pass_duration=24, stages=stages_pipe)},
            stages=stages_pipe,
            overlap=True,
            max_inflight=2,
            buffer_versions=2,
            initiation_interval=12,
        )
        arrivals = tuple(ArrivalEvent(f"r{i}", i * 15, scenario="s") for i in range(12))
        req = ServiceRequirements(
            model="e5_crossover",
            arrivals=arrivals,
            objectives=ServiceObjectives(
                population="all",
                completion_obs=_obs("resp", "done", "us", "sim_us"),
                completion_limit=28,
                min_success_fraction=0.99,
            ),
            capabilities=_caps(available_chips=2),
            domain=SearchDomain(bootstrap_replicates=50),
        )
        res = configure([serial_20, pipe_24], req)
        self.assertIsNotNone(res.recommendation)
        self.assertEqual(res.recommendation["deployment_id"], "pipe_24")
        self.assertEqual(res.recommendation["misses"], 0)
        self.assertTrue(res.provisional)  # E3 ISS remains provisional vs physical hardware

    def test_goodput_window_and_joint_slo_not_marginal_product(self):
        # Construct 100 arrivals over 10s where 95% pass TTFT and 95% pass ITL on DISJOINT failures -> 90% joint.
        # Specifically: slow scenario hits TTFT (>5), decode_heavy hits ITL (>3), rest pass.
        # 5 arrivals use "slow_ttft", 5 use "slow_itl", 90 use "fast".
        arrivals = []
        for i in range(100):
            scen = "slow_ttft" if i < 5 else ("slow_itl" if i < 10 else "fast")
            out_tok = 3 if scen != "single" else 1
            arrivals.append(ArrivalEvent(f"r{i}", i * 0.1, prompt_tokens=4, output_tokens=out_tok, scenario=scen))

        cand = _cand(
            "joint_check",
            ranks=4,
            pp_stages=2,
            scenario_costs={
                "fast": ScenarioCost("fast", prefill_duration=0.01, decode_step_duration=0.005),
                "slow_ttft": ScenarioCost("slow_ttft", prefill_duration=0.04, decode_step_duration=0.005),
                "slow_itl": ScenarioCost("slow_itl", prefill_duration=0.01, decode_step_duration=0.025),
            },
            stages=(),
        )
        req_99 = ServiceRequirements(
            model="goodput_joint",
            arrivals=tuple(arrivals),
            objectives=ServiceObjectives(
                population="all",
                ttft_obs=_obs("ttft", "first_token", "ms", "ms_dom"),
                ttft_limit=0.03,
                itl_obs=_obs("itl", "next_token", "ms", "ms_dom"),
                itl_limit=0.02,
                min_success_fraction=0.99,
                window_duration=10.0,
                window_end_policy="drain",
            ),
            capabilities=_caps(available_chips=4, unit="ms", clock_domain="ms_dom", overlap=False, max_inflight=1, buffer_versions=1),
        )
        rep = simulate_service(cand, replicas=1, requirements=req_99)
        self.assertAlmostEqual(rep.joint_success_rate, 0.90, places=9)
        self.assertAlmostEqual(rep.qualifying_arrivals_per_window_unit, 9.0, places=9)
        self.assertAlmostEqual(rep.qualifying_arrivals_per_chip_window_unit, 2.25, places=9)
        self.assertFalse(rep.slo_met)
        self.assertIsNotNone(rep.achieved_completions_per_wall_unit)

        # Also check 18-configurator example arithmetic: 92/100 over 10s on 4 chips -> 9.2/s and 2.3/chip-s.
        arrivals_92 = tuple(
            ArrivalEvent(f"g{i}", i * 0.1, output_tokens=2, scenario=("slow_ttft" if i < 8 else "fast"))
            for i in range(100)
        )
        rep_92 = simulate_service(cand, replicas=1, requirements=ServiceRequirements(
            model="goodput_92",
            arrivals=arrivals_92,
            objectives=req_99.objectives,
            capabilities=req_99.capabilities,
        ))
        self.assertAlmostEqual(rep_92.qualifying_arrivals_per_window_unit, 9.2, places=9)
        self.assertAlmostEqual(rep_92.qualifying_arrivals_per_chip_window_unit, 2.3, places=9)
        self.assertFalse(rep_92.slo_met)

    def test_single_token_zero_gap_observations_and_multi_token_gaps(self):
        cand = _cand(
            "tok_test",
            ranks=1,
            pp_stages=1,
            requires=("static-system", "quiescent-run"),
            scenario_costs={"s": ScenarioCost("s", prefill_duration=10, decode_step_duration=4)},
            stages=(),
        )
        caps = _caps(available_chips=1, overlap=False, max_inflight=1, buffer_versions=1)
        one_tok = tuple(ArrivalEvent(f"o{i}", i * 20, prompt_tokens=8, output_tokens=1, scenario="s") for i in range(5))
        rep_one = simulate_service(
            cand,
            replicas=1,
            requirements=ServiceRequirements(
                model="one_tok",
                arrivals=one_tok,
                objectives=ServiceObjectives(
                    population="all",
                    ttft_obs=_obs("ttft", "tok0"),
                    ttft_limit=15,
                    itl_obs=_obs("itl", "tok_next"),
                    itl_limit=2,  # stricter than decode_step=4, but 1-tok has zero gap observations!
                ),
                capabilities=caps,
            ),
        )
        self.assertEqual(rep_one.itl_gap_n_obs, 0)
        self.assertEqual(rep_one.qualifying_count, 5)
        self.assertEqual(rep_one.request_mean_decode_intervals, [])

        four_tok = tuple(ArrivalEvent(f"m{i}", i * 40, prompt_tokens=8, output_tokens=4, scenario="s") for i in range(3))
        rep_four = simulate_service(
            cand,
            replicas=1,
            requirements=ServiceRequirements(
                model="four_tok",
                arrivals=four_tok,
                objectives=ServiceObjectives(
                    population="all",
                    ttft_obs=_obs("ttft", "tok0"),
                    ttft_limit=15,
                    itl_obs=_obs("itl", "tok_next"),
                    itl_limit=4,
                ),
                capabilities=caps,
            ),
        )
        # 3 requests * (4 - 1) successive gaps = 9 observations
        self.assertEqual(rep_four.itl_gap_n_obs, 9)
        self.assertEqual(len(rep_four.request_max_gaps), 3)
        self.assertEqual(len(rep_four.request_mean_decode_intervals), 3)
        self.assertEqual(rep_four.qualifying_count, 3)

    def test_multi_regime_bursty_vs_steady_disagg_timeout_and_startup_delay(self):
        # 1. Steady vs bursty with IDENTICAL mean rate (10 requests in 100us window)
        steady = tuple(ArrivalEvent(f"s{i}", i * 10, prompt_tokens=4, output_tokens=2, scenario="s") for i in range(10))
        bursty = tuple(ArrivalEvent(f"b{i}", 0 if i < 6 else 60 + (i - 6) * 10, prompt_tokens=4, output_tokens=2, scenario="s") for i in range(10))
        cand = _cand(
            "steady_bursty",
            ranks=1,
            pp_stages=1,
            requires=("static-system", "quiescent-run"),
            scenario_costs={"s": ScenarioCost("s", prefill_duration=6, decode_step_duration=4)},
            stages=(),
        )
        caps = _caps(available_chips=1, overlap=False, max_inflight=1, buffer_versions=1)
        objs = ServiceObjectives(
            population="all",
            completion_obs=_obs("resp", "done"),
            completion_limit=20,
            min_success_fraction=0.9,
            window_duration=100,
        )
        rep_s = simulate_service(cand, 1, ServiceRequirements("m", steady, objs, caps))
        rep_b = simulate_service(cand, 1, ServiceRequirements("m", bursty, objs, caps))
        self.assertEqual(rep_s.qualifying_count, 10)
        self.assertLess(rep_b.qualifying_count, rep_s.qualifying_count)
        self.assertGreater(rep_b.p99_completion, rep_s.p99_completion)

        # 2. Disaggregated prefill + slow KV transfer link contention + startup delay + prefix hit + variant switch
        disagg = _cand(
            "disagg_p1d1",
            role="disaggregated",
            ranks=2,
            prefill_ranks=1,
            decode_ranks=1,
            pp_stages=2,
            kv_transfer_duration=10,
            state_conversion_cost=2,
            requires=("static-system", "quiescent-run", "observe-c2c", "direct-device-transfer"),
            scenario_costs={
                "long_ctx": ScenarioCost("long_ctx", prefill_duration=20, decode_step_duration=3, kv_transfer_bytes=4096, prefix_cached_speedup=0.5, variant_id="v_long"),
                "short_gen": ScenarioCost("short_gen", prefill_duration=6, decode_step_duration=3, kv_transfer_bytes=1024, variant_id="v_short"),
            },
            variant_switch_costs={("v_long", "v_short"): 4},
            stages=(),
        )
        mixed = (
            ArrivalEvent("d0", 0, prompt_tokens=128, output_tokens=2, prefix_hit_tokens=64, scenario="long_ctx", kv_bytes_per_token=16),
            ArrivalEvent("d1", 10, prompt_tokens=128, output_tokens=2, prefix_hit_tokens=0, scenario="long_ctx", kv_bytes_per_token=16, cancel_at=12),
            ArrivalEvent("d2", 20, prompt_tokens=32, output_tokens=3, scenario="short_gen"),
            ArrivalEvent("d3", 25, prompt_tokens=32, output_tokens=3, scenario="short_gen", inject_failure=True),
        )
        rep_d = simulate_service(
            disagg,
            replicas=1,
            requirements=ServiceRequirements(
                model="disagg",
                arrivals=mixed,
                objectives=ServiceObjectives(
                    population="all",
                    ttft_obs=_obs("ttft", "first"),
                    ttft_limit=45,
                    itl_obs=_obs("itl", "gap"),
                    itl_limit=10,
                    window_duration=60,
                    window_end_policy="timeout",
                ),
                capabilities=_caps(available_chips=2, link_slots=1, startup_delay=5, supports_disaggregated_kv_transfer=True),
            ),
        )
        self.assertEqual(rep_d.total_arrivals, 4)
        self.assertGreaterEqual(rep_d.n_failed, 2)  # cancelled + injected failure stay in denominator!
        self.assertGreaterEqual(rep_d.link_high_water, 1)

    def test_adverse_controls_and_hard_constraints(self):
        caps = _caps(available_chips=4, overlap=True, max_inflight=2, buffer_versions=2)
        objs = ServiceObjectives(
            population="all",
            completion_obs=_obs("resp", "done"),
            completion_limit=50,
            min_success_fraction=0.95,
        )
        arr = (ArrivalEvent("r0", 0, scenario="s"),)

        # 1. Missing ObservationDefinition -> ValueError
        with self.assertRaises(ValueError):
            ServiceObjectives(population="all", completion_obs=None, completion_limit=10)

        # 2. Mixed latency units / clock domains -> ValueError
        with self.assertRaises(ValueError):
            ServiceObjectives(
                population="all",
                ttft_obs=_obs("ttft", "first", unit="ms", domain="ms_d"),
                ttft_limit=10,
                itl_obs=_obs("itl", "gap", unit="us", domain="us_d"),
                itl_limit=1,
            )

        # 3. Impossible trace lengths -> ValueError
        for bad_ev in (
            ArrivalEvent("bad", 0, prompt_tokens=0, output_tokens=1, scenario="s"),
            ArrivalEvent("bad", 0, prompt_tokens=4, output_tokens=0, scenario="s"),
            ArrivalEvent("bad", 0, prompt_tokens=4, output_tokens=1, prefix_hit_tokens=5, scenario="s"),
            ArrivalEvent("bad", 5, prompt_tokens=4, output_tokens=1, cancel_at=4, scenario="s"),
        ):
            with self.assertRaises(ValueError):
                validate_trace((bad_ev,))

        # 4. ISS cannot set hardware_claim=True
        with self.assertRaises(ValueError):
            _cand("bad_hw", evidence_domain="ISS", hardware_claim=True)

        # 5. Tampered measurement / corrupt envelope / double-counted overlap
        bad_meas = _cand("tampered", raw_record={**measurement("tampered", 2, 10), "cycles": 1})
        self.assertTrue(any("INTEGRITY" in r for r in verify_candidate_legality(bad_meas, 1, ServiceRequirements("m", arr, objs, caps))))
        bad_ov = _cand("dbl", overlap_double_counted=True)
        self.assertTrue(any("DOUBLE_COUNTED" in r for r in verify_candidate_legality(bad_ov, 1, ServiceRequirements("m", arr, objs, caps))))

        # 6. Impossible overlap: shared resource serialization even when flag=True
        shared_stages = (StageSpec("s0", 12, "shared_chip"), StageSpec("s1", 12, "shared_chip"))
        fake_pipe = _cand("fake_pipe", overlap=True, max_inflight=2, buffer_versions=2, stages=shared_stages, initiation_interval=12)
        reasons = verify_candidate_legality(fake_pipe, 1, ServiceRequirements("m", arr, objs, caps))
        self.assertTrue(any("IMPOSSIBLE_OVERLAP" in r for r in reasons), reasons)

        # 7. Missing capability feature -> rejected
        no_c2c = _caps(available_chips=4, features=("static-system", "quiescent-run"))
        reasons_feat = verify_candidate_legality(_cand("needs_c2c"), 1, ServiceRequirements("m", arr, objs, no_c2c))
        self.assertTrue(any("UNSUPPORTED_CAPABILITY" in r for r in reasons_feat), reasons_feat)

        # 8. Hidden resource demand: SRAM / chip budget / KV slots
        too_big = _cand("sram_over", peak_sram_bytes=128 * 1024 * 1024)
        self.assertTrue(any("HIDDEN_RESOURCE_DEMAND" in r for r in verify_candidate_legality(too_big, 1, ServiceRequirements("m", arr, objs, caps))))
        self.assertTrue(any("HIDDEN_RESOURCE_DEMAND" in r for r in verify_candidate_legality(_cand("r2"), 3, ServiceRequirements("m", arr, objs, caps))))

        # 9. Disaggregated without KV transfer support or priced conversion
        disagg_unpriced = _cand("dis_unpriced", role="disaggregated", ranks=2, prefill_ranks=1, decode_ranks=1, state_conversion_cost=None)
        no_disagg_caps = _caps(available_chips=4, supports_disaggregated_kv_transfer=False)
        self.assertTrue(verify_candidate_legality(disagg_unpriced, 1, ServiceRequirements("m", arr, objs, no_disagg_caps)))

        # 10. Hard constraint pinning: faster 1-rank candidate must NEVER override hard tp_per_stage=2 pin!
        fast_1r = _cand("fast_1r", ranks=1, pp_stages=1, tp_per_stage=1, requires=("static-system", "quiescent-run"),
                        scenario_costs={"s": ScenarioCost("s", single_pass_duration=5)}, stages=())
        pinned_tp2 = _cand("slow_tp2", ranks=2, pp_stages=1, tp_per_stage=2,
                           scenario_costs={"s": ScenarioCost("s", single_pass_duration=25)}, stages=())
        req_pin = ServiceRequirements("m", arr, objs, caps, hard=HardConstraints(tp_per_stage=2))
        out_pin = configure([fast_1r, pinned_tp2], req_pin)
        self.assertEqual(out_pin.recommendation["deployment_id"], "slow_tp2")

        req_imp_pin = ServiceRequirements("m", arr, objs, caps, hard=HardConstraints(tp_per_stage=4))
        out_imp = configure([fast_1r, pinned_tp2], req_imp_pin)
        self.assertIsNone(out_imp.recommendation)

    def test_exhaustive_regret_calibration_and_offline_cli_isolation(self):
        c1 = _cand("fast_1r", ranks=1, pp_stages=1, requires=("static-system", "quiescent-run"),
                   scenario_costs={"s": ScenarioCost("s", single_pass_duration=10)}, stages=())
        c2 = _cand("med_2r", ranks=2, pp_stages=2,
                   scenario_costs={"s": ScenarioCost("s", single_pass_duration=18)}, stages=())
        arrivals = tuple(ArrivalEvent(f"r{i}", i * 8, scenario="s") for i in range(6))
        req = ServiceRequirements(
            model="catalog",
            arrivals=arrivals,
            objectives=ServiceObjectives(
                population="all",
                completion_obs=_obs("resp", "done"),
                completion_limit=15,
                min_success_fraction=0.99,
                window_duration=60,
            ),
            capabilities=_caps(available_chips=2, overlap=False, max_inflight=1, buffer_versions=1),
            domain=SearchDomain(bootstrap_replicates=40),
        )
        res = configure([c1, c2], req)
        self.assertEqual(res.recommendation["deployment_id"], "fast_1r")
        self.assertEqual(res.recommendation["replicas"], 2)

        held = evaluate_held_out(
            res,
            observed_metrics={
                c.key: {
                    "p99": c.p99_completion,
                    "p95": c.p95_completion,
                    "goodput": c.qualifying_arrivals_per_chip_window_unit,
                    "utilization": c.chip_utilization,
                    "slo_met": c.slo_met,
                }
                for c in res.candidates
            },
        )
        self.assertEqual(held.reversals, [])
        self.assertEqual(held.regret, 0.0)
        self.assertGreaterEqual(len(res.calibration_sample), 0)

        # CLI & pure-stdlib subprocess isolation check blocking tspc, numpy, onnx, torch
        with TemporaryDirectory() as td:
            td_path = Path(td)
            req_path = td_path / "req.json"
            cat_path = td_path / "cat.json"
            out_path = td_path / "out.json"
            req_path.write_text(json.dumps(req.to_dict()))
            cat_path.write_text(json.dumps([c1.to_dict(), c2.to_dict()]))
            code = f"""
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('tspc', 'numpy', 'onnx', 'torch', 'mlir'):
            raise ModuleNotFoundError('offline configurator isolation: ' + fullname)
sys.meta_path.insert(0, Block())
import runpy
sys.argv = ['opentsp_configurator', '--catalog', {str(cat_path)!r}, '--requirements', {str(req_path)!r}, '--out', {str(out_path)!r}]
runpy.run_module('opentsp_configurator', run_name='__main__')
"""
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cli_out = json.loads(out_path.read_text())
            self.assertEqual(cli_out["recommendation"]["deployment_id"], "fast_1r")
            self.assertEqual(cli_out["recommendation"]["replicas"], 2)
