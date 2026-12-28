"""Regression tests for external configurator contracts and defects.

Covers scheduling, admission, digest integrity, and bootstrap safety invariants.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from opentsp_configurator import (  # noqa: E402
    ArrivalEvent,
    HardConstraints,
    ScenarioCost,
    SearchDomain,
    ServiceObjectives,
    ServiceRequirements,
    StageSpec,
    _digest,
    capabilities_from_dict,
    configure,
    evaluate_held_out,
    simulate_service,
    verify_candidate_legality,
)
from opentsp_configurator.admission import _envelope_digest_payload  # noqa: E402
import test_configurator as t  # noqa: E402


class ConfiguratorRegressionTests(unittest.TestCase):
    def test_initiation_interval_enforced(self):
        st = tuple(StageSpec(str(i), 6, str(i)) for i in range(2))
        cand = t._cand(
            ranks=2,
            pp_stages=2,
            stages=st,
            scenario_costs={"s": ScenarioCost("s", single_pass_duration=12, stages=st)},
            overlap=True,
            max_inflight=2,
            buffer_versions=2,
            initiation_interval=12,
        )
        arrivals = tuple(ArrivalEvent(str(i), 0, scenario="s") for i in range(2))
        caps = t._caps(available_chips=2, buffer_versions=2, max_inflight=2)
        req_tight = ServiceRequirements(
            model="p",
            arrivals=arrivals,
            objectives=ServiceObjectives(
                population="all",
                completion_obs=t._obs("resp"),
                completion_limit=18,
                min_success_fraction=1.0,
                reject_on_slo_miss=True,
            ),
            capabilities=caps,
        )
        rep = configure([cand], req_tight)
        self.assertEqual(rep.candidates[0].completion_latencies, [12, 24])
        self.assertEqual(rep.candidates[0].misses, 1)
        self.assertFalse(rep.candidates[0].slo_met)
        self.assertIsNone(rep.recommendation)
        self.assertEqual(rep.status, "no_compliant_recommendation")

        req_feasible = replace(
            req_tight,
            objectives=ServiceObjectives(
                population="all",
                completion_obs=t._obs("resp"),
                completion_limit=24,
                min_success_fraction=1.0,
                reject_on_slo_miss=True,
            ),
        )
        rep_ok = configure([cand], req_feasible)
        self.assertEqual(rep_ok.status, "recommended")
        self.assertIsNotNone(rep_ok.recommendation)
        self.assertEqual(rep_ok.recommendation["misses"], 0)
        self.assertEqual(rep_ok.candidates[0].completion_latencies, [12, 24])

    def test_max_inflight_caps_concurrency_below_buffer_versions(self):
        st = tuple(StageSpec(str(i), 6, str(i)) for i in range(3))
        cand = t._cand(
            ranks=3,
            pp_stages=3,
            stages=st,
            scenario_costs={"s": ScenarioCost("s", single_pass_duration=18, stages=st)},
            overlap=True,
            max_inflight=2,
            buffer_versions=3,
            initiation_interval=6,
        )
        arrivals = tuple(ArrivalEvent(str(i), 0, scenario="s") for i in range(3))
        objs = ServiceObjectives(
            population="all",
            completion_obs=t._obs("resp"),
            completion_limit=30,
            min_success_fraction=1.0,
            reject_on_slo_miss=True,
        )

        # Runtime caps max_inflight=2 while buffers=3.
        caps_rt2 = t._caps(available_chips=3, buffer_versions=3, max_inflight=2)
        rep = configure([cand], ServiceRequirements(model="p", arrivals=arrivals, objectives=objs, capabilities=caps_rt2))
        self.assertEqual(rep.candidates[0].completion_latencies, [18, 24, 36])
        self.assertEqual(rep.candidates[0].misses, 1)
        self.assertFalse(rep.candidates[0].slo_met)
        self.assertIsNone(rep.recommendation)
        self.assertEqual(rep.status, "no_compliant_recommendation")

        # Runtime allows max_inflight=3, candidate itself declares max_inflight=2.
        caps_rt3 = t._caps(available_chips=3, buffer_versions=3, max_inflight=3)
        rep_c2 = configure([cand], ServiceRequirements(model="p", arrivals=arrivals, objectives=objs, capabilities=caps_rt3))
        self.assertEqual(rep_c2.candidates[0].completion_latencies, [18, 24, 36])
        self.assertIsNone(rep_c2.recommendation)

    def test_kv_slots_cannot_exceed_runtime_chip_capacity(self):
        arr = (ArrivalEvent("r", 0, scenario="s", prompt_tokens=16, output_tokens=1),)
        caps = t._caps(available_chips=2, kv_slots_per_chip=1)
        objs = ServiceObjectives(
            population="all",
            completion_obs=t._obs("resp"),
            completion_limit=100,
            min_success_fraction=1.0,
            reject_on_slo_miss=True,
        )
        req = ServiceRequirements(model="p", arrivals=arr, objectives=objs, capabilities=caps)

        for kv in (None, 2, 17):
            cand = t._cand(kv_slots_capacity=kv)
            reasons = verify_candidate_legality(cand, 1, req)
            self.assertTrue(reasons, f"expected rejection for kv_slots_capacity={kv}")
            res = configure([cand], req)
            self.assertEqual(res.status, "no_eligible_candidates")
            self.assertIsNone(res.recommendation)
            if kv == 17:
                self.assertIn("HIDDEN_RESOURCE_DEMAND:kv_slots_exceed_runtime_capacity", reasons)
                self.assertIn("HIDDEN_RESOURCE_DEMAND:request_exceeds_replica_kv_slots", reasons)

        # Direct simulate_service control: candidate claims kv_slots_capacity=100 on a 2-slot runtime.
        st2 = (StageSpec("a", 6, "chip_a"), StageSpec("b", 6, "chip_b"))
        cand_ctrl = t._cand(
            ranks=2,
            pp_stages=2,
            stages=st2,
            scenario_costs={"s": ScenarioCost("s", single_pass_duration=12, stages=st2)},
            overlap=True,
            max_inflight=2,
            buffer_versions=2,
            initiation_interval=6,
            kv_slots_capacity=100,
        )
        caps_ctrl = t._caps(available_chips=2, kv_slots_per_chip=1, overlap=True, max_inflight=2, buffer_versions=2)
        arr_ctrl = (
            ArrivalEvent("r0", 0, prompt_tokens=1, output_tokens=1, scenario="s"),
            ArrivalEvent("r1", 0, prompt_tokens=1, output_tokens=1, scenario="s"),
        )
        req_ctrl = ServiceRequirements(model="kv_ctrl", arrivals=arr_ctrl, objectives=objs, capabilities=caps_ctrl)
        rep = simulate_service(cand_ctrl, 1, req_ctrl)
        self.assertEqual(rep.completion_latencies, [12, 24])
        self.assertEqual(rep.kv_pool_high_water, 2)

    def test_disaggregated_preserves_weakest_domain_precision_policy_and_integrity(self):
        arrivals = tuple(ArrivalEvent(str(i), i * 30, scenario="s", prompt_tokens=4, output_tokens=3) for i in range(10))
        objs = ServiceObjectives(
            population="all",
            completion_obs=t._obs("resp"),
            completion_limit=100,
            min_success_fraction=1.0,
            reject_on_slo_miss=True,
        )
        caps = t._caps(available_chips=4, calibrated_domain=("s",))
        req = ServiceRequirements(
            model="p",
            arrivals=arrivals,
            objectives=objs,
            capabilities=caps,
            hard=HardConstraints(precision_recipe="f32", role_mode="disaggregated"),
            domain=SearchDomain(allowed_role_modes=("disaggregated",), require_calibrated_hardware=True),
        )

        # Matrix of mixed-capability scheduling cases
        r_ok = configure(
            [
                t._cand("prefill", role="prefill", evidence_domain="hardware"),
                t._cand("decode", role="decode", evidence_domain="hardware", precision_recipe="f32"),
            ],
            req,
        )
        self.assertEqual(r_ok.status, "recommended")
        self.assertFalse(r_ok.provisional)
        self.assertEqual(r_ok.evidence_domain, "hardware")
        self.assertEqual(r_ok.recommendation["deployment_id"], "prefill+decode")

        for pf_dom, dc_dom in (("hardware", "ISS"), ("ISS", "hardware")):
            r_uncal = configure(
                [
                    t._cand("prefill", role="prefill", evidence_domain=pf_dom),
                    t._cand("decode", role="decode", evidence_domain=dc_dom, precision_recipe="f32"),
                ],
                req,
            )
            self.assertEqual(r_uncal.status, "no_eligible_candidates", (pf_dom, dc_dom))
            self.assertIsNone(r_uncal.recommendation)
            reasons = {reason for entry in r_uncal.excluded for reason in entry["reasons"]}
            self.assertIn("UNSUPPORTED_EVIDENCE:uncalibrated_for_hardware_claim", reasons)

        r_prec = configure(
            [
                t._cand("prefill", role="prefill", evidence_domain="hardware"),
                t._cand("decode", role="decode", evidence_domain="hardware", precision_recipe="f16"),
            ],
            req,
        )
        self.assertEqual(r_prec.status, "no_eligible_candidates")
        self.assertIsNone(r_prec.recommendation)
        reasons_prec = {reason for entry in r_prec.excluded for reason in entry["reasons"]}
        self.assertIn("HARD_CONSTRAINT_VIOLATION:precision_recipe", reasons_prec)

        # Unconstrained domain check: hardware + ISS must surface evidence_domain="ISS" and provisional=True.
        req_uncal_ok = ServiceRequirements(
            model="p",
            arrivals=arrivals,
            objectives=objs,
            capabilities=caps,
            hard=HardConstraints(role_mode="disaggregated"),
            domain=SearchDomain(allowed_role_modes=("disaggregated",), require_calibrated_hardware=False),
        )
        r_mixed_dom = configure(
            [
                t._cand("prefill", role="prefill", evidence_domain="hardware"),
                t._cand("decode", role="decode", evidence_domain="ISS"),
            ],
            req_uncal_ok,
        )
        self.assertEqual(r_mixed_dom.status, "recommended")
        self.assertTrue(r_mixed_dom.provisional)
        self.assertEqual(r_mixed_dom.evidence_domain, "ISS")

        # Decode policy mismatch must not disappear.
        r_pol = configure(
            [
                t._cand("prefill", role="prefill", policy="device-resident"),
                t._cand("decode", role="decode", policy="host-transfer"),
            ],
            req_uncal_ok,
        )
        self.assertIsNone(r_pol.recommendation)
        self.assertIn(
            "UNSUPPORTED_CAPABILITY:transfer_policy_mismatch",
            {reason for entry in r_pol.excluded for reason in entry["reasons"]},
        )

        # Decode unsupported signature must not disappear.
        r_sig = configure(
            [
                t._cand("prefill", role="prefill"),
                t._cand("decode", role="decode", input_signatures=({"name": "bad", "shape": [9], "dtype": "float32"},)),
            ],
            req_uncal_ok,
        )
        self.assertIsNone(r_sig.recommendation)
        self.assertIn(
            "UNSUPPORTED_INPUT_SIGNATURE:exceeds_runtime_capabilities",
            {reason for entry in r_sig.excluded for reason in entry["reasons"]},
        )

        # Decode tampered raw_record must not disappear.
        tampered = {**t.measurement("decode", 2, 10), "cycles": 1}
        r_raw = configure(
            [
                t._cand("prefill", role="prefill"),
                t._cand("decode", role="decode", raw_record=tampered),
            ],
            req_uncal_ok,
        )
        self.assertIsNone(r_raw.recommendation)
        self.assertIn(
            "INTEGRITY_TAMPERED_MEASUREMENT",
            {reason for entry in r_raw.excluded for reason in entry["reasons"]},
        )

        # Decode double-counted overlap must not disappear.
        r_dbl = configure(
            [
                t._cand("prefill", role="prefill"),
                t._cand("decode", role="decode", overlap_double_counted=True),
            ],
            req_uncal_ok,
        )
        self.assertIsNone(r_dbl.recommendation)
        self.assertIn(
            "DOUBLE_COUNTED_OVERLAP",
            {reason for entry in r_dbl.excluded for reason in entry["reasons"]},
        )

    def test_held_out_extra_optimum_noncompliant_rec_and_missing_utilization(self):
        arrivals = tuple(ArrivalEvent(str(i), i * 20, scenario="s") for i in range(10))
        req = ServiceRequirements(
            model="p",
            arrivals=arrivals,
            objectives=ServiceObjectives(
                population="all",
                completion_obs=t._obs("resp"),
                completion_limit=15,
                min_success_fraction=1.0,
                reject_on_slo_miss=True,
            ),
            capabilities=t._caps(available_chips=2, calibrated_domain=("s",)),
        )
        r = configure([t._cand("A", evidence_domain="hardware")], req)
        a = r.candidates[0]
        self.assertEqual(r.status, "recommended")
        self.assertFalse(r.provisional)
        self.assertEqual(a.p99_completion, 12)

        # Case 1a: extra observed better deployment 'other' WITH utilization supplied.
        held1a = evaluate_held_out(
            r,
            observed_metrics={
                a.key: dict(p99=12, goodput=0.02, utilization=0.5, slo_met=True, chips=2, misses=0),
                "other": dict(p99=6, goodput=0.04, utilization=0.5, slo_met=True, chips=2, misses=0),
            },
        )
        self.assertEqual(held1a.measured_optimum_key, "other")
        self.assertEqual(held1a.regret, 6.0)
        self.assertTrue(held1a.recommended_dominated)
        self.assertTrue(held1a.provisional_after_calibration)
        self.assertAlmostEqual(held1a.worst_utilization_error, abs(a.chip_utilization - 0.5))

        # Case 1b: dict omitting "utilization".
        held1b = evaluate_held_out(
            r,
            observed_metrics={
                a.key: dict(p99=12, goodput=0.02, slo_met=True, chips=2, misses=0),
                "other": dict(p99=6, goodput=0.04, slo_met=True, chips=2, misses=0),
            },
        )
        self.assertEqual(held1b.measured_optimum_key, "other")
        self.assertEqual(held1b.regret, 6.0)
        self.assertTrue(held1b.recommended_dominated)
        self.assertIsNone(held1b.worst_utilization_error)
        self.assertTrue(held1b.provisional_after_calibration)

        # Case 2a: noncompliant dict omitting "utilization".
        held2a = evaluate_held_out(
            r,
            observed_metrics={a.key: dict(p99=30, goodput=0, slo_met=False, chips=2, misses=10)},
        )
        self.assertIsNone(held2a.measured_optimum_key)
        self.assertIsNone(held2a.regret)
        self.assertEqual(held2a.worst_regression, 18.0)
        self.assertIsNone(held2a.worst_utilization_error)
        self.assertTrue(held2a.provisional_after_calibration)

        # Case 2b: noncompliant WITH explicit utilization.
        held2b = evaluate_held_out(
            r,
            observed_metrics={
                a.key: dict(p99=30, goodput=0, utilization=a.chip_utilization, slo_met=False, chips=2, misses=10)
            },
        )
        self.assertIsNone(held2b.measured_optimum_key)
        self.assertIsNone(held2b.regret)
        self.assertEqual(held2b.worst_regression, 18.0)
        self.assertEqual(held2b.worst_utilization_error, 0.0)
        self.assertTrue(held2b.provisional_after_calibration)

        # Case 3: compliant with regression (p99=14 > predicted 12).
        held3 = evaluate_held_out(
            r,
            observed_metrics={
                a.key: dict(
                    p99=14,
                    goodput=a.qualifying_arrivals_per_chip_window_unit,
                    utilization=a.chip_utilization,
                    slo_met=True,
                    chips=2,
                    misses=0,
                )
            },
        )
        self.assertEqual(held3.worst_regression, 2.0)
        self.assertTrue(held3.provisional_after_calibration)

    def test_held_out_rejects_missing_or_malformed_slo_met(self):
        arrivals = tuple(ArrivalEvent(str(i), i * 20, scenario="s") for i in range(10))
        req = ServiceRequirements(
            model="p",
            arrivals=arrivals,
            objectives=ServiceObjectives(
                population="all",
                completion_obs=t._obs("resp"),
                completion_limit=15,
                min_success_fraction=1.0,
                reject_on_slo_miss=True,
            ),
            capabilities=t._caps(available_chips=2, calibrated_domain=("s",)),
        )
        r = configure([t._cand("A", evidence_domain="hardware")], req)
        key = r.candidates[0].key
        good = dict(p99=12, goodput=0.02, utilization=0.5, slo_met=True, chips=2, misses=0)
        evaluate_held_out(r, observed_metrics={key: good, "other": good})

        # An unreported SLO outcome is unknown, never a pass; this holds for the
        # recommendation and for extra observed deployments alike.
        absent = {k: v for k, v in good.items() if k != "slo_met"}
        for target in (key, "other"):
            for row in (absent, *({**good, "slo_met": value} for value in (None, "false", 1))):
                with self.subTest(target=target, slo_met=row.get("slo_met", "absent")):
                    with self.assertRaisesRegex(ValueError, "slo_met"):
                        evaluate_held_out(r, observed_metrics={key: good, "other": good, target: row})

    def _disaggregated_request(self, *, hard=None, domain=None, **caps):
        return ServiceRequirements(
            model="p",
            arrivals=tuple(ArrivalEvent(str(i), i * 12, scenario="s", output_tokens=1) for i in range(4)),
            objectives=ServiceObjectives(
                population="all",
                completion_obs=t._obs("resp"),
                completion_limit=1000,
                min_success_fraction=1.0,
                reject_on_slo_miss=True,
            ),
            capabilities=t._caps(**{"available_chips": 8, **caps}),
            hard=hard or HardConstraints(),
            domain=domain or SearchDomain(),
        )

    def test_overlap_bounded_by_chip_time_across_named_resources(self):
        def reasons(shape, ranks, ii):
            st = tuple(StageSpec(f"s{i}", dur, f"pool{i}", chips=chips) for i, (dur, chips) in enumerate(shape))
            cand = t._cand(
                ranks=ranks,
                pp_stages=1,
                stages=st,
                scenario_costs={"s": ScenarioCost("s", single_pass_duration=sum(d for d, _ in shape), stages=st)},
                overlap=True,
                max_inflight=2,
                buffer_versions=2,
                initiation_interval=ii,
            )
            return verify_candidate_legality(cand, 1, self._disaggregated_request())

        over = "IMPOSSIBLE_OVERLAP:chip_time_exceeds_replica_capacity"
        # 2 stages x 12 cycles x 2 chips = 48 chip-cycles; 3 chips x II 12 supply only 36.
        self.assertIn(over, reasons(((12, 2), (12, 2)), 3, 12))
        self.assertIn(over, reasons(((12, 2), (12, 2)), 3, None))
        # II 16 supplies 48, but two 2-chip stages can never run side by side on 3 chips.
        self.assertIn(over, reasons(((12, 2), (12, 2)), 3, 16))
        # Enough chips, and a one-chip-per-stage pipeline with a short link stage, stay legal.
        self.assertEqual(reasons(((12, 2), (12, 2)), 4, 12), [])
        self.assertEqual(reasons(((12, 1), (3, 1), (9, 1)), 2, 12), [])
        # Measured pipeline: the transfer holds the link and no chip, so II 361 is enough on two chips.
        self.assertEqual(reasons(((361, 1), (228, 0), (361, 1)), 2, 361), [])
        self.assertIn(over, reasons(((361, 1), (228, 1), (361, 1)), 2, 361))
        self.assertIn("IMPOSSIBLE_OVERLAP:unproved_stage_resources", reasons(((361, 0), (228, 0)), 2, 361))

    def test_outer_claims_bound_to_measured_record(self):
        raw = t.measurement("A", 2, 12)
        measured = {"s": ScenarioCost("s", single_pass_duration=12, stages=(StageSpec("a", 12, "chip_a"),))}
        good = t._cand("A", source="p", machine="m", raw_record=raw, scenario_costs=measured)
        req = self._disaggregated_request(machine="m")
        self.assertEqual(verify_candidate_legality(good, 1, req), [])
        cheap = (StageSpec("a", 1, "chip_a"),)
        for field, forged in (
            ("evidence_domain", replace(good, evidence_domain="hardware")),
            ("attained_level", replace(good, raw_record=self._resigned(raw, level="E2"))),
            ("deployment", replace(good, deployment_id="B")),
            ("source", replace(good, source="q")),
            ("ranks", replace(good, ranks=1, pp_stages=1)),
            ("cost", replace(good, scenario_costs={"s": ScenarioCost("s", single_pass_duration=1)}, stages=())),
            ("cost", replace(good, scenario_costs={"s": ScenarioCost("s", single_pass_duration=12, stages=cheap)})),
            ("cost", replace(good, scenario_costs={"s": ScenarioCost("s", prefill_duration=1, single_pass_duration=12)}, stages=())),
            ("cost", replace(good, scenario_costs={"s": ScenarioCost("s", single_pass_duration=12)}, stages=cheap)),
            ("scenario", replace(good, scenario_costs={**good.scenario_costs, "z": ScenarioCost("z", single_pass_duration=1)})),
            ("measurement", replace(good, raw_record={k: v for k, v in raw.items() if k != "measurement"})),
        ):
            with self.subTest(field=field):
                self.assertIn(f"INTEGRITY_UNBOUND_EVIDENCE:{field}", verify_candidate_legality(forged, 1, req))

        # A forged role must not launder its evidence through disaggregated pairing.
        rep = configure(
            [
                t._cand("A", source="p", machine="m", role="prefill", evidence_domain="hardware", raw_record=raw),
                t._cand("D", source="p", machine="m", role="decode", evidence_domain="hardware"),
            ],
            self._disaggregated_request(machine="m", domain=SearchDomain(allowed_role_modes=("disaggregated",))),
        )
        self.assertIsNone(rep.recommendation)
        pair = [e for e in rep.excluded if e["deployment_id"] == "A+D"]
        self.assertTrue(pair)
        self.assertIn("INTEGRITY_UNBOUND_EVIDENCE:evidence_domain", pair[0]["reasons"])

    @staticmethod
    def _resigned(raw, **changes):
        row = {**{k: v for k, v in raw.items() if k != "measurement"}, **changes}
        return {**row, "measurement": _digest(row)}

    def test_disaggregated_pairing_keeps_parallelism_axes(self):
        def run(pf, dc, **pins):
            return configure(
                [
                    t._cand("P", role="prefill", **{"ranks": 2, "pp_stages": 1, **pf}),
                    t._cand("D", role="decode", **{"ranks": 2, "pp_stages": 1, **dc}),
                ],
                self._disaggregated_request(
                    hard=HardConstraints(role_mode="disaggregated", **pins),
                    domain=SearchDomain(allowed_role_modes=("disaggregated",)),
                ),
            )

        def pair_reasons(rep):
            return {r for e in rep.excluded if e["deployment_id"] == "P+D" for r in e["reasons"]}

        for axis in ("ep", "cp", "dp"):
            with self.subTest(axis=axis):
                self.assertEqual(run({axis: 2}, {axis: 2}, **{axis: 2}).status, "recommended")
                self.assertIn(f"HARD_CONSTRAINT_VIOLATION:{axis}", pair_reasons(run({axis: 2}, {axis: 2}, **{axis: 1})))
                self.assertIn(f"HARD_CONSTRAINT_VIOLATION:{axis}", pair_reasons(run({axis: 2}, {}, **{axis: 2})))
                # 2 x 2 needs four chips; each role owns two.
                self.assertIn(
                    "HIDDEN_RESOURCE_DEMAND:parallelism_exceeds_ranks",
                    pair_reasons(run({axis: 2, "tp_per_stage": 2}, {})),
                )

    def test_envelope_mixed_credits_uses_minimum_not_maximum(self):
        payload = {
            "program_identity": "p0",
            "target_sha256": "t0",
            "scheduler_policy": "interval",
            "credits": {"stage_a": 2, "stage_b": 1},
            "transfer_modes": ["c2c"],
            "variant_combination": ["default"],
            "population": "all",
            "single_pass_cycles": 12,
            "initiation_interval": 6,
            "initiation_interval_proved": True,
        }
        env = {**payload, "envelope_digest": _digest(_envelope_digest_payload(payload))}
        cand = t._cand(
            envelope=env,
            overlap=True,
            max_inflight=2,
            buffer_versions=2,
            initiation_interval=6,
        )
        req = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, scenario="s"),),
            objectives=ServiceObjectives(population="all", completion_obs=t._obs("resp"), completion_limit=50),
            capabilities=t._caps(available_chips=4, overlap=True, max_inflight=2, buffer_versions=2),
        )
        reasons = verify_candidate_legality(cand, 1, req)
        self.assertIn("IMPOSSIBLE_OVERLAP:unproved_envelope", reasons)

    def test_empty_candidate_input_signatures_rejected_when_runtime_declares_signatures(self):
        caps = t._caps()
        cand = t._cand(input_signatures=())
        req = ServiceRequirements(
            model="m",
            arrivals=(ArrivalEvent("r0", 0, scenario="s"),),
            objectives=ServiceObjectives(population="all", completion_obs=t._obs("resp"), completion_limit=50),
            capabilities=caps,
        )
        reasons = verify_candidate_legality(cand, 1, req)
        self.assertIn("UNSUPPORTED_INPUT_SIGNATURE:missing_candidate_signatures", reasons)

    def test_zero_peak_sram_rejected_when_sram_cap_configured(self):
        arr = (ArrivalEvent("r0", 0, scenario="s"),)
        objs = ServiceObjectives(population="all", completion_obs=t._obs("resp"), completion_limit=50)
        cand = t._cand(peak_sram_bytes=0)

        req_capped = ServiceRequirements(
            model="m",
            arrivals=arr,
            objectives=objs,
            capabilities=t._caps(sram_bytes_per_chip=64 * 1024 * 1024),
        )
        reasons_capped = verify_candidate_legality(cand, 1, req_capped)
        self.assertIn("HIDDEN_RESOURCE_DEMAND:missing_peak_sram_bytes", reasons_capped)

        req_uncapped = ServiceRequirements(
            model="m",
            arrivals=arr,
            objectives=objs,
            capabilities=t._caps(sram_bytes_per_chip=None),
            hard=HardConstraints(max_sram_bytes_per_chip=None),
        )
        reasons_uncapped = verify_candidate_legality(cand, 1, req_uncapped)
        self.assertFalse(any("sram" in r for r in reasons_uncapped), reasons_uncapped)

    def test_parallelism_product_and_stage_chips_cannot_exceed_declared_ranks(self):
        arr = (ArrivalEvent("r0", 0, scenario="s"),)
        objs = ServiceObjectives(population="all", completion_obs=t._obs("resp"), completion_limit=50)
        req = ServiceRequirements(model="m", arrivals=arr, objectives=objs, capabilities=t._caps(available_chips=8))

        cand_par = t._cand(ranks=2, pp_stages=2, tp_per_stage=2)
        reasons_par = verify_candidate_legality(cand_par, 1, req)
        self.assertIn("HIDDEN_RESOURCE_DEMAND:parallelism_exceeds_ranks", reasons_par)

        st_big = (StageSpec("big", 6, "r0", chips=2),)
        cand_st = t._cand(
            ranks=1,
            pp_stages=1,
            tp_per_stage=1,
            requires=("static-system", "quiescent-run"),
            stages=st_big,
            scenario_costs={"s": ScenarioCost("s", single_pass_duration=6, stages=st_big)},
        )
        reasons_st = verify_candidate_legality(cand_st, 1, req)
        self.assertIn("HIDDEN_RESOURCE_DEMAND:stage_chips_exceed_ranks", reasons_st)

    def test_capabilities_digest_tampering_rejected(self):
        caps = t._caps()
        raw = caps.to_dict()
        raw["available_chips"] = 999
        with self.assertRaises(ValueError):
            capabilities_from_dict(raw)
        with self.assertRaises(ValueError):
            t._caps(capabilities_digest="0" * 64)

    def test_bootstrap_with_explicit_stages_and_multitoken_arrivals_no_indexerror(self):
        stages = (StageSpec("a", 6, "r0"), StageSpec("b", 6, "r1"))
        cand = t._cand(
            ranks=2,
            pp_stages=2,
            stages=stages,
            scenario_costs={"s": ScenarioCost("s", single_pass_duration=12, stages=stages)},
        )
        arrivals = tuple(
            ArrivalEvent(f"m{i}", i * 20, prompt_tokens=4, output_tokens=4, scenario="s")
            for i in range(4)
        )
        objs = ServiceObjectives(
            population="all",
            completion_obs=t._obs("resp"),
            completion_limit=20,
            itl_obs=t._obs("itl", stop="next_tok"),
            itl_limit=10,
            min_success_fraction=1.0,
        )
        req = ServiceRequirements(
            model="stage_multitok",
            arrivals=arrivals,
            objectives=objs,
            capabilities=t._caps(available_chips=2),
        )
        rep = configure([cand], req)
        self.assertIsNotNone(rep.recommendation)
        ci = rep.uncertainty["joint_success_rate_ci95"]
        self.assertEqual(len(ci), 2)
        self.assertTrue(0.0 <= ci[0] <= ci[1] <= 1.0)

        # Mixed trace combining explicit-stage multi-token and decode-step multi-token scenarios.
        cand_mixed = t._cand(
            "mixed_stage_dec",
            ranks=2,
            pp_stages=2,
            stages=stages,
            scenario_costs={
                "s_dec": ScenarioCost("s_dec", prefill_duration=4, decode_step_duration=2),
                "s_stage": ScenarioCost("s_stage", single_pass_duration=12, stages=stages),
            },
        )
        arr_mixed = (
            ArrivalEvent("x0", 0, prompt_tokens=4, output_tokens=4, scenario="s_dec"),
            ArrivalEvent("x1", 20, prompt_tokens=4, output_tokens=4, scenario="s_stage"),
        )
        req_mixed = ServiceRequirements(
            model="mixed_stage_multitok",
            arrivals=arr_mixed,
            objectives=objs,
            capabilities=t._caps(available_chips=2),
        )
        rep_mixed = configure([cand_mixed], req_mixed)
        self.assertIsNotNone(rep_mixed.recommendation)
        ci_mixed = rep_mixed.uncertainty["joint_success_rate_ci95"]
        self.assertEqual(len(ci_mixed), 2)
        self.assertTrue(0.0 <= ci_mixed[0] <= ci_mixed[1] <= 1.0)

    def test_cli_end_to_end_rejects_invalid_configurations(self):
        with TemporaryDirectory() as td:
            td_path = Path(td)

            def run_cli(case_name: str, cats, req) -> dict:
                cat_path = td_path / f"cat_{case_name}.json"
                req_path = td_path / f"req_{case_name}.json"
                out_path = td_path / f"out_{case_name}.json"
                cat_path.write_text(json.dumps([c.to_dict() for c in cats]))
                req_path.write_text(json.dumps(req.to_dict()))
                code = f"""
import sys
sys.path.insert(0, {str(_THIS_DIR)!r})
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('tspc', 'numpy', 'onnx', 'torch', 'mlir'):
            raise ModuleNotFoundError('offline configurator isolation: ' + fullname)
sys.meta_path.insert(0, Block())
from opentsp_configurator.cli import main
raise SystemExit(main(['--catalog', {str(cat_path)!r}, '--requirements', {str(req_path)!r}, '--out', {str(out_path)!r}]))
"""
                proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                return json.loads(out_path.read_text())

            def obj(limit: int):
                return ServiceObjectives(
                    population="all",
                    completion_obs=t._obs("resp"),
                    completion_limit=limit,
                    min_success_fraction=1.0,
                    reject_on_slo_miss=True,
                )

            # 1 & 2: Impossible II=12 limit=18, and max_inflight=2 < buffer_versions=3 limit=30.
            for idx, (n, ii, limit) in enumerate(((2, 12, 18), (3, 6, 30)), start=1):
                st = tuple(StageSpec(str(i), 6, str(i)) for i in range(n))
                cand = t._cand(
                    ranks=n,
                    pp_stages=n,
                    stages=st,
                    scenario_costs={"s": ScenarioCost("s", single_pass_duration=6 * n, stages=st)},
                    overlap=True,
                    max_inflight=2,
                    buffer_versions=n,
                    initiation_interval=ii,
                )
                out = run_cli(
                    f"pipe_{idx}",
                    [cand],
                    ServiceRequirements(
                        model="p",
                        arrivals=tuple(ArrivalEvent(str(i), 0, scenario="s") for i in range(n)),
                        objectives=obj(limit),
                        capabilities=t._caps(available_chips=n, buffer_versions=n),
                    ),
                )
                self.assertIsNone(out["recommendation"])
                self.assertEqual(out["status"], "no_compliant_recommendation")

            # 3: KV capacity 17 > runtime capacity 2.
            out_kv = run_cli(
                "kv17",
                [t._cand(kv_slots_capacity=17)],
                ServiceRequirements(
                    model="p",
                    arrivals=(ArrivalEvent("r", 0, scenario="s", prompt_tokens=16, output_tokens=1),),
                    objectives=obj(100),
                    capabilities=t._caps(available_chips=2, kv_slots_per_chip=1),
                ),
            )
            self.assertIsNone(out_kv["recommendation"])
            self.assertEqual(out_kv["status"], "no_eligible_candidates")

            # 4 & 5: Disaggregated hardware+ISS with require_calibrated_hardware, and f32+f16 under hard f32 pin.
            for idx, (domain, prec) in enumerate((("ISS", "f32"), ("hardware", "f16")), start=4):
                out_dis = run_cli(
                    f"dis_{idx}",
                    [
                        t._cand("p", role="prefill", evidence_domain="hardware"),
                        t._cand("d", role="decode", evidence_domain=domain, precision_recipe=prec),
                    ],
                    ServiceRequirements(
                        model="p",
                        arrivals=tuple(ArrivalEvent(str(i), i * 30, scenario="s", prompt_tokens=4, output_tokens=3) for i in range(10)),
                        objectives=obj(100),
                        capabilities=t._caps(available_chips=4, calibrated_domain=("s",)),
                        hard=HardConstraints(precision_recipe="f32", role_mode="disaggregated"),
                        domain=SearchDomain(allowed_role_modes=("disaggregated",), require_calibrated_hardware=True),
                    ),
                )
                self.assertIsNone(out_dis["recommendation"])
                self.assertEqual(out_dis["status"], "no_eligible_candidates")
