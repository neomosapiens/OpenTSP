"""Regression tests for configurator replay, planner, and contract invariants.

Covers missing vs explicit-zero decode work, unpriced disaggregated KV transfer,
strict non-bool finite validation, quantile/replicas checks, candidate_from_evaluation,
held-out metric validation, and ordering/censoring/cancellation/failure controls.
"""
from __future__ import annotations

import unittest

from opentsp_configurator import (
    ArrivalEvent,
    CandidateEvaluation,
    ObservationDefinition,
    RuntimeCapabilitiesSpec,
    ScenarioCost,
    ServiceObjectives,
    ServiceRequirements,
    candidate_from_evaluation,
    configure,
    evaluate_held_out,
    simulate_service,
)
from opentsp_configurator.replay import quantile


def _obs(name: str = "resp", stop: str = "done") -> ObservationDefinition:
    return ObservationDefinition(name, "arrival", stop, unit="us", clock_domain="sim_us")


def _caps(**overrides) -> RuntimeCapabilitiesSpec:
    base = dict(
        profile="mini",
        machine="m0",
        available_chips=4,
        features=("static-system", "quiescent-run"),
        unit="us",
        clock_domain="sim_us",
        supports_disaggregated_kv_transfer=True,
    )
    base.update(overrides)
    return RuntimeCapabilitiesSpec(**base)


def _objs(**overrides) -> ServiceObjectives:
    base = dict(population="all", completion_obs=_obs(), completion_limit=100, min_success_fraction=1.0)
    base.update(overrides)
    return ServiceObjectives(**base)


class ConfiguratorReplayContractsTests(unittest.TestCase):
    def test_missing_decode_step_rejected_while_explicit_zero_allowed(self):
        req = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, prompt_tokens=4, output_tokens=3, scenario="s"),),
            objectives=_objs(),
            capabilities=_caps(),
        )
        missing = CandidateEvaluation(
            deployment_id="nodec",
            source="s",
            machine="m0",
            profile="mini",
            scenario_costs={"s": ScenarioCost("s", prefill_duration=10, decode_step_duration=None)},
        )
        with self.assertRaisesRegex(ValueError, "missing decode_step_duration"):
            simulate_service(missing, 1, req)

        explicit_zero = CandidateEvaluation(
            deployment_id="zero_dec",
            source="s",
            machine="m0",
            profile="mini",
            scenario_costs={"s": ScenarioCost("s", prefill_duration=10, decode_step_duration=0)},
        )
        rep = simulate_service(explicit_zero, 1, req)
        self.assertEqual(rep.finish_time, 10)
        self.assertEqual(rep.per_request_max_gap, [0])
        self.assertEqual(rep.itl_gap_n_obs, 2)

        # Single-token request with missing decode_step_duration remains legal (zero decode gaps).
        req_one = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, prompt_tokens=4, output_tokens=1, scenario="s"),),
            objectives=_objs(),
            capabilities=_caps(),
        )
        rep_one = simulate_service(missing, 1, req_one)
        self.assertEqual(rep_one.finish_time, 10)
        self.assertEqual(rep_one.per_request_max_gap, [None])
        self.assertEqual(rep_one.itl_gap_n_obs, 0)

    def test_disaggregated_unpriced_nonzero_kv_rejected_while_zero_bytes_or_priced_allowed(self):
        cand = CandidateEvaluation(
            deployment_id="dis",
            source="s",
            machine="m0",
            profile="mini",
            role="disaggregated",
            ranks=2,
            prefill_ranks=1,
            decode_ranks=1,
            scenario_costs={"s": ScenarioCost("s", prefill_duration=10, decode_step_duration=2, kv_transfer_bytes=0)},
        )
        req_unpriced = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, prompt_tokens=8, output_tokens=2, scenario="s", kv_bytes_per_token=64),),
            objectives=_objs(),
            capabilities=_caps(kv_transfer_bw_bytes_per_unit=None, kv_transfer_overhead=0),
        )
        with self.assertRaisesRegex(ValueError, "requires kv_transfer_duration or kv_transfer_bw_bytes_per_unit"):
            simulate_service(cand, 1, req_unpriced)

        # Priced via bandwidth uses ev.prompt_tokens * ev.kv_bytes_per_token = 512 bytes.
        req_bw = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, prompt_tokens=8, output_tokens=2, scenario="s", kv_bytes_per_token=64),),
            objectives=_objs(),
            capabilities=_caps(kv_transfer_bw_bytes_per_unit=128.0, kv_transfer_overhead=1),
        )
        rep_bw = simulate_service(cand, 1, req_bw)
        self.assertEqual(rep_bw.finish_time, 17.0)
        self.assertEqual(rep_bw.link_high_water, 1)

        # Legitimate zero-byte transfer charges overhead only.
        req_zero = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, prompt_tokens=8, output_tokens=2, scenario="s", kv_bytes_per_token=0),),
            objectives=_objs(),
            capabilities=_caps(kv_transfer_bw_bytes_per_unit=None, kv_transfer_overhead=2),
        )
        rep_zero = simulate_service(cand, 1, req_zero)
        self.assertEqual(rep_zero.finish_time, 14)
        self.assertEqual(rep_zero.link_high_water, 1)

    def test_quantile_and_replicas_strict_validation(self):
        with self.assertRaises(ValueError):
            quantile([1, 2, 3], float("nan"))
        with self.assertRaises(ValueError):
            quantile([1, 2, 3], 1.5)
        with self.assertRaises(ValueError):
            quantile([1, 2, 3], 0.0)
        with self.assertRaises(ValueError):
            quantile([1, 2, 3], True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            quantile([1, 2, 3], 0.5, estimator="bogus")
        self.assertEqual(quantile([10, 20, 30], 0.5, estimator="nearest_rank"), 20)
        self.assertEqual(quantile([10, 20, 30], 0.5, estimator="linear"), 20)

        cand = CandidateEvaluation(
            deployment_id="c",
            source="s",
            machine="m0",
            profile="mini",
            scenario_costs={"s": ScenarioCost("s", prefill_duration=10, decode_step_duration=2)},
        )
        req = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, prompt_tokens=4, output_tokens=2, scenario="s"),),
            objectives=_objs(),
            capabilities=_caps(),
        )
        for bad_rep in (True, 0, -1, 1.0):
            with self.subTest(bad_rep=bad_rep), self.assertRaises(ValueError):
                simulate_service(cand, bad_rep, req)  # type: ignore[arg-type]

    def test_contracts_strict_numeric_and_candidate_from_evaluation(self):
        for label, fn in (
            ("neg_kv_bytes", lambda: ScenarioCost("s", single_pass_duration=10, kv_transfer_bytes=-5)),
            ("bool_kv_bytes", lambda: ScenarioCost("s", single_pass_duration=10, kv_transfer_bytes=True)),  # type: ignore[arg-type]
            ("nan_speedup", lambda: ScenarioCost("s", single_pass_duration=10, prefix_cached_speedup=float("nan"))),
            ("gt1_speedup", lambda: ScenarioCost("s", single_pass_duration=10, prefix_cached_speedup=2.0)),
            ("neg_speedup", lambda: ScenarioCost("s", single_pass_duration=10, prefix_cached_speedup=-0.1)),
            ("neg_startup", lambda: _caps(startup_delay=-10)),
            ("neg_kv_overhead", lambda: _caps(kv_transfer_overhead=-5)),
            ("bool_drain", lambda: _caps(drain_time=True)),
            ("neg_state_conv_caps", lambda: _caps(state_conversion_cost=-1)),
            ("neg_state_conv_cand", lambda: CandidateEvaluation("d", "s", "m0", "mini", state_conversion_cost=-1)),
            ("neg_kv_tx_cand", lambda: CandidateEvaluation("d", "s", "m0", "mini", kv_transfer_duration=-1)),
            ("bool_ranks", lambda: CandidateEvaluation("d", "s", "m0", "mini", ranks=True)),  # type: ignore[arg-type]
            ("zero_ranks", lambda: CandidateEvaluation("d", "s", "m0", "mini", ranks=0)),
            ("neg_prefill_ranks", lambda: CandidateEvaluation("d", "s", "m0", "mini", prefill_ranks=-1)),
            (
                "eval_bool_cycles",
                lambda: candidate_from_evaluation({"deployment": "d", "source": "s", "machine": "m0", "cycles": True, "config": {"ranks": 1}}),
            ),
            (
                "eval_float_cycles",
                lambda: candidate_from_evaluation({"deployment": "d", "source": "s", "machine": "m0", "cycles": 10.5, "config": {"ranks": 1}}),
            ),
            (
                "eval_zero_cycles",
                lambda: candidate_from_evaluation({"deployment": "d", "source": "s", "machine": "m0", "cycles": 0, "config": {"ranks": 1}}),
            ),
            (
                "eval_bool_ranks",
                lambda: candidate_from_evaluation({"deployment": "d", "source": "s", "machine": "m0", "cycles": 10, "config": {"ranks": True}}),
            ),
            (
                "eval_bool_inflight",
                lambda: candidate_from_evaluation({"deployment": "d", "source": "s", "machine": "m0", "cycles": 10, "config": {"ranks": 1}, "envelope": {"max_inflight": True}}),
            ),
        ):
            with self.subTest(label), self.assertRaises(ValueError):
                fn()

        # Valid candidate_from_evaluation with envelope=None succeeds cleanly.
        cand_none = candidate_from_evaluation(
            {"deployment": "d", "source": "s", "machine": "m0", "cycles": 10, "config": {"ranks": 1}, "envelope": None}
        )
        self.assertIsNone(cand_none.envelope)
        self.assertEqual(cand_none.max_inflight, 1)
        self.assertFalse(cand_none.overlap)

    def test_evaluate_held_out_rejects_malformed_metrics(self):
        cand = CandidateEvaluation(
            deployment_id="ok",
            source="s",
            machine="m0",
            profile="mini",
            scenario_costs={"s": ScenarioCost("s", prefill_duration=10, decode_step_duration=2)},
        )
        req = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, prompt_tokens=4, output_tokens=2, scenario="s"),),
            objectives=_objs(),
            capabilities=_caps(),
        )
        rec = configure([cand], req)
        k = rec.candidates[0].key
        for label, row in (
            ("bool_p99", {"slo_met": True, "p99": False, "goodput": 1.0}),
            ("nan_p99", {"slo_met": True, "p99": float("nan"), "goodput": 1.0}),
            ("neg_p99", {"slo_met": True, "p99": -5.0, "goodput": 1.0}),
            ("bool_goodput", {"slo_met": True, "p99": 12.0, "goodput": True}),
            ("neg_misses", {"slo_met": True, "p99": 12.0, "goodput": 1.0, "misses": -1}),
            ("bool_chips", {"slo_met": True, "p99": 12.0, "goodput": 1.0, "chips": True}),
            ("nan_util", {"slo_met": True, "p99": 12.0, "goodput": 1.0, "utilization": float("nan")}),
        ):
            with self.subTest(label), self.assertRaises(ValueError):
                evaluate_held_out(rec, observed_metrics={k: row})

        valid_cal = evaluate_held_out(rec, observed_metrics={k: {"slo_met": True, "p99": 12.0, "goodput": 1.0, "utilization": 0.5}})
        self.assertEqual(valid_cal.worst_tail_abs_error, 0.0)

    def test_ordering_cancellation_failure_and_timeout_censoring_counts(self):
        cand = CandidateEvaluation(
            deployment_id="c",
            source="s",
            machine="m0",
            profile="mini",
            scenario_costs={"s": ScenarioCost("s", prefill_duration=10, decode_step_duration=2)},
        )
        arrivals = (
            ArrivalEvent("ok", 0, prompt_tokens=4, output_tokens=2, scenario="s"),
            ArrivalEvent("cancel", 12, prompt_tokens=4, output_tokens=2, scenario="s", cancel_at=15),
            ArrivalEvent("fail", 24, prompt_tokens=4, output_tokens=2, scenario="s", inject_failure=True),
            ArrivalEvent("censor", 36, prompt_tokens=4, output_tokens=2, scenario="s"),
        )
        req = ServiceRequirements(
            model="m",
            arrivals=arrivals,
            objectives=_objs(window_duration=45, window_end_policy="timeout", min_success_fraction=0.25),
            capabilities=_caps(),
        )
        rep = simulate_service(cand, 1, req)
        # finishes: ok=12, cancel=24 (>15), fail=36 (inject_failure), censor=48 (>45)
        self.assertEqual(rep.qualifying_count, 1)
        self.assertEqual(rep.misses, 3)
        self.assertEqual(rep.n_cancelled, 1)
        self.assertEqual(rep.n_failed, 2)
        self.assertEqual(rep.n_censored, 1)
        self.assertEqual(rep.joint_success_rate, 0.25)
        self.assertTrue(rep.slo_met)


if __name__ == "__main__":
    unittest.main()
